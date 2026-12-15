"""Preflight plan resolution, Host `--profile --preflight-only` integration, and Board safety checks."""

from __future__ import annotations

import hashlib
import json
import os
import re
from board.contract import check_host_preflight_contract
from board.tree_handoff import u_local_root_for_artifact
from board.launcher import astra63
from board.quota import (
    DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
    DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
    DEFAULT_MONTHLY_SPRINT_DAYS,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    DEFAULT_QUOTA_CACHE_TTL_SEC,
    MAX_PERSONAL_RESERVE_CREDITS,
    POOL_LABELS,
    POOL_PERSONAL,
    POOL_RSI_API,
    POOL_SUBSCRIPTION,
    ROUTE_MODE_LABELS,
    ROUTE_PERSONAL_ONLY,
    ROUTE_PERSONAL_THEN_RSI,
    ROUTE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_RSI_ONLY,
    ROUTE_SUBSCRIPTION_ONLY,
    allowed_route_modes,
    canonical_model_id,
    reject_agy_identifier,
    resolve_route_legs,
)
import shlex
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from board.launcher.host import (
    LauncherHostMixin,
    _host_pf_error,
    _host_profile_payload,
    _probe_legacy_runner_capabilities,
    resolve_runner_capabilities,
)
from board.launcher.hooks import populate_resume_original_tree_path, resolve_kaggle_tree_for_preflight
from board.launcher.memory import (
    attach_memory_context_to_profile,
    extract_frozen_memory_context_locks,
    prepare_preflight_memory_context,
)
from board.launcher.schema import (
    _ACTIVE_PHASES,
    _ALLOWED_PREFLIGHT_KEYS,
    _CARRYOVER_MOUNT_TOKENS,
    _DARVIN_JUDGE_PRESET_SPECS,
    _DEFAULT_NO_PROXY,
    _DEFAULT_PROXY_URL,
    _DR_PROVIDER_ALIASES,
    _KAGGLE_MAIN_ACCOUNT,
    _L2_PROXY_PRESETS,
    _PARAM_BY_KEY,
    _PARAM_SCHEMA_LIST,
    _PLAN_TTL_SECONDS,
    _PRIVATE_PROFILE_KEYS,
    _PROFILE_SCHEMA_VERSION,
    _compute_inactive_param_keys,
    _compute_purity_tag,
    _contract_forbids_platform_submission,
    _normalize_dr_provider,
    _parse_domain_list,
    _redact_secrets,
    _resolve_task_timeouts,
    _stop_semantics_for_line,
    _strip_private_profile_keys,
    _validate_timeout_value,
    _borrow_default_min_free_gib,
    _build_borrow_gpu_checks,
    _check_darvin_judge_preset,
)
from board.launcher.store import (
    _GW_KEY_VARS,
    _atomic_write_json,
    _file_fingerprint,
    _flock_path,
    _input_fingerprint,
    _is_valid_image_id,
    _parse_iso_utc,
    _read_json_safe,
    _resolve_snapshot_script_under_run,
    _safe_resolve_under,
    _slugify_unit,
    _verify_input_fingerprints,
)


def _add_check(checks: List[Dict[str, Any]], cid: str, label: str, status: str, detail: str) -> None:
    checks.append({"id": cid, "label": label, "status": status, "detail": detail})


def _startpoint_timeout_defaults(target: Dict[str, Any], startpoint: Optional[Dict[str, Any]], line: str) -> Dict[str, int]:
    """Single source for selected-startpoint eval timeout defaults (NEW-P1-8)."""
    from board.launcher.registry import _extract_valid_task_timeout_defaults

    if isinstance(startpoint, dict):
        if isinstance(startpoint.get("eval_timeouts"), dict):
            return dict(startpoint["eval_timeouts"])
        if startpoint.get("contract_path"):
            return _extract_valid_task_timeout_defaults(_read_json_safe(Path(startpoint["contract_path"])))
    if line == "darvin":
        tdefs = target.get("defaults") or {}
        return {
            k: tdefs[k]
            for k in ("score_timeout", "delivery_timeout")
            if k in tdefs and tdefs[k] is not None
        }
    return {}


def _resolve_pool_routing_plan(
    *,
    line: str,
    resolved: Dict[str, Any],
    explicit_keys: Sequence[str] = (),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    """Validate and resolve unified 3-pool routing for preflight preview, profile JSON, and fail-closed checks."""
    explicit_set = set(explicit_keys or ())
    errors: List[str] = []

    for key in ("model", "subagent_model", "judge_preset", "subagent_route_mode", "judge_route_mode", "alt_worker_model"):
        val = resolved.get(key)
        if val:
            try:
                reject_agy_identifier(str(val), key)
            except ValueError as exc:
                errors.append(str(exc))

    raw_reserve = resolved.get("personal_reserve_credits")
    try:
        reserve = int(raw_reserve) if raw_reserve is not None else DEFAULT_PERSONAL_RESERVE_CREDITS
    except (TypeError, ValueError):
        reserve = DEFAULT_PERSONAL_RESERVE_CREDITS
        errors.append(f"invalid_personal_reserve_credits: {raw_reserve!r}")
    if reserve < 0 or reserve > MAX_PERSONAL_RESERVE_CREDITS:
        errors.append(
            f"personal_reserve_credits_out_of_range: 需在 0..{MAX_PERSONAL_RESERVE_CREDITS} 之间（当前 {reserve}）"
        )

    roles_profile: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    def _add_role(role: str, label: str, raw_model: str, route_mode: str, *, strict_mode: bool = True) -> None:
        if not raw_model:
            return
        try:
            canon = canonical_model_id(raw_model)
        except ValueError as exc:
            errors.append(str(exc))
            return
        eff_mode = route_mode
        if not strict_mode:
            allowed = allowed_route_modes(role, canon)
            if allowed and eff_mode not in allowed:
                eff_mode = allowed[0]
        try:
            legs = resolve_route_legs(role, canon, eff_mode)
        except ValueError as exc:
            errors.append(str(exc))
            return
        roles_profile[role] = {
            "model": canon,
            "route_mode": eff_mode,
        }
        summary_rows.append({
            "role": role,
            "role_label": label,
            "model": canon,
            "route_mode": eff_mode,
            "route_mode_label": ROUTE_MODE_LABELS.get(eff_mode, eff_mode),
            "legs": [
                {
                    "pool": leg["pool"],
                    "pool_label": POOL_LABELS.get(leg["pool"], leg["pool"]),
                    "upstream_model": leg["upstream_model"],
                }
                for leg in legs
            ],
        })

    auth_mode = str(resolved.get("auth_mode") or "gateway")
    dir_model = str(resolved.get("model") or "gpt-6.2-astra")
    has_director_fallback_gw = (
        auth_mode == "subscription"
        and str(resolved.get("quota_policy") or "").strip() == "fallback_gateway"
        and str(resolved.get("gateway_profile") or "").strip() not in ("", "none")
    )
    if has_director_fallback_gw:
        try:
            canon_dir = canonical_model_id(dir_model)
        except ValueError as exc:
            errors.append(str(exc))
            canon_dir = dir_model
        summary_rows.append({
            "role": "director",
            "role_label": "主控 Director",
            "model": canon_dir,
            "route_mode": "subscription_fallback_gateway",
            "route_mode_label": "Codex 订阅池 → 备用网关 (fallback_gateway)",
            "legs": [
                {
                    "pool": "subscription",
                    "pool_label": POOL_LABELS.get("subscription", "subscription"),
                    "upstream_model": canon_dir,
                },
                {
                    "pool": "rsi_api",
                    "pool_label": f"{POOL_LABELS.get('rsi_api', 'rsi_api')} (fallback)",
                    "upstream_model": canon_dir,
                },
            ],
        })
        dir_mode = ROUTE_SUBSCRIPTION_ONLY
    else:
        dir_mode = ROUTE_SUBSCRIPTION_ONLY if auth_mode == "subscription" else ROUTE_RSI_ONLY
        _add_role("director", "主控 Director", dir_model, dir_mode, strict_mode=False)

    if resolved.get("subagent_enabled") and str(resolved.get("subagent_model") or "").strip():
        sub_model = str(resolved.get("subagent_model")).strip()
        sub_mode = str(resolved.get("subagent_route_mode") or "").strip()
        if not sub_mode:
            sub_up = str(resolved.get("subagent_upstream") or "gateway")
            if sub_up == "subscription":
                sub_mode = ROUTE_SUBSCRIPTION_ONLY
            elif sub_up == "inherit":
                sub_mode = dir_mode
            else:
                sub_mode = ROUTE_PERSONAL_THEN_RSI
        _add_role(
            "subagent",
            "异步副手 Subagent",
            sub_model,
            sub_mode,
            strict_mode=("subagent_route_mode" in explicit_set),
        )

    if line == "darvin" and ("judge_preset" in resolved or "judge_route_mode" in resolved):
        jp_id = str(resolved.get("judge_preset") or "phanthy_gpt62_sol").strip()
        jp_spec = _DARVIN_JUDGE_PRESET_SPECS.get(jp_id)
        j_model = (jp_spec["model"] if jp_spec else "gpt-6.2-sol")
        j_mode = str(resolved.get("judge_route_mode") or "").strip()
        if "judge_route_mode" not in explicit_set:
            if jp_id == "phanthy_sonnet55":
                j_mode = ROUTE_PERSONAL_ONLY
            elif jp_id.startswith("gpu03_"):
                j_mode = ROUTE_RSI_ONLY
            elif not j_mode:
                j_mode = ROUTE_PERSONAL_THEN_RSI
        _add_role(
            "visual_judge",
            "视觉裁判 Visual Judge",
            j_model,
            j_mode or ROUTE_PERSONAL_THEN_RSI,
            strict_mode=("judge_route_mode" in explicit_set),
        )

    if resolved.get("alt_worker_enabled"):
        aw_model = str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip()
        _add_role("alt_worker", "异构智囊 Alt-Worker", aw_model, ROUTE_PERSONAL_ONLY, strict_mode=False)

    pool_routing_block: Dict[str, Any] = {
        "personal_reserve_credits": reserve,
        "quota_cache_ttl_sec": DEFAULT_QUOTA_CACHE_TTL_SEC,
        "monthly_daily_pacing_enabled": DEFAULT_MONTHLY_DAILY_PACING_ENABLED,
        "monthly_daily_pacing_multiplier": DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER,
        "monthly_sprint_days": DEFAULT_MONTHLY_SPRINT_DAYS,
        "roles": roles_profile,
    }
    return pool_routing_block, summary_rows, errors


class LauncherPreflightMixin(LauncherHostMixin):
    """Plan resolution, Host authoritative preflight, Board-unique guardrails, and TOCTOU verification."""

    def _reconstruct_kaggle_resume_locks(
        self,
        resume_target: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        *,
        line: str = "kaggle",
    ) -> Dict[str, Any]:
        """Reconstruct locked parameter values & original contract/profile/deadline from RUN.json + LAUNCH_POLICY.json + launch_profile.json."""
        locks: Dict[str, Any] = {}
        lp = resume_target.get("launch_policy")
        if not isinstance(lp, dict):
            lp = {}
        rid = str(resume_target.get("run_id") or "")
        priv_dir = self.gen2_state_dir / rid if rid else None
        run_json = _read_json_safe(priv_dir / "RUN.json") if (priv_dir and (priv_dir / "RUN.json").is_file()) else None
        judge_json = _read_json_safe(priv_dir / "JUDGE.json") if (priv_dir and (priv_dir / "JUDGE.json").is_file()) else None
        # Look for original frozen launch_profile.json in <run_dir>.meta/*/launch_profile.json
        orig_profile: Optional[Dict[str, Any]] = None
        if resume_target.get("run_dir"):
            rdir = Path(str(resume_target["run_dir"]))
            meta_root = rdir.parent / f"{rdir.name}.meta"
            if meta_root.is_dir():
                cands = sorted(meta_root.glob("*/launch_profile.json"), key=lambda p: p.stat().st_mtime)
                if cands:
                    orig_profile = _read_json_safe(cands[0])
        if isinstance(orig_profile, dict):
            ot = orig_profile.get("target") if isinstance(orig_profile.get("target"), dict) else {}
            routing = orig_profile.get("model_routing")
            if line == "kaggle" and isinstance(routing, dict) and routing.get("model") == astra63.MODEL:
                locks["model"] = astra63.MODEL
            if ot.get("contract_path"):
                resume_target["original_contract_path"] = str(ot["contract_path"])
            if ot.get("platform_config_path"):
                resume_target["original_platform_config_path"] = str(ot["platform_config_path"])
            if ot.get("rules_path"):
                resume_target["original_rules_path"] = str(ot["rules_path"])
            otb = orig_profile.get("timing_budget") if isinstance(orig_profile.get("timing_budget"), dict) else {}
            if isinstance(otb.get("seconds"), int):
                locks["seconds"] = int(otb["seconds"])
            if isinstance(otb.get("seal_buffer"), int):
                locks["seal_buffer"] = int(otb["seal_buffer"])
        elif isinstance(judge_json, dict) and isinstance(judge_json.get("kaggle"), dict):
            k_rid = str(judge_json["kaggle"].get("round_id") or "").strip()
            if k_rid and self.kaggle_tasks_dir.is_dir():
                orig_td = self.kaggle_tasks_dir / k_rid
                if (orig_td / "kaggle_contract.json").is_file():
                    resume_target["original_contract_path"] = str(orig_td / "kaggle_contract.json")
                    if (orig_td / "platform_config.json").is_file():
                        resume_target["original_platform_config_path"] = str(orig_td / "platform_config.json")
                    if (orig_td / "rules.md").is_file():
                        resume_target["original_rules_path"] = str(orig_td / "rules.md")
        if isinstance(run_json, dict):
            if run_json.get("research_end") is not None:
                resume_target["original_research_end"] = float(run_json["research_end"])
            if run_json.get("submission_end") is not None:
                resume_target["original_submission_end"] = float(run_json["submission_end"])
            snap_meta = run_json.get("host_snapshot") if isinstance(run_json.get("host_snapshot"), dict) else {}
            snap_path = snap_meta.get("snapshot_path")
            if snap_path:
                allowed_snap_roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
                rdir_raw = resume_target.get("run_dir")
                snap_res = (
                    _resolve_snapshot_script_under_run(snap_path, run_dir=Path(str(rdir_raw)), allowed_roots=allowed_snap_roots)
                    if rdir_raw
                    else None
                )
                if snap_res is not None:
                    resume_target["snapshot_dir"] = str(snap_res[0])
                    resume_target["snapshot_script"] = str(snap_res[1])
                else:
                    resume_target["snapshot_script_error"] = f"forbidden_or_missing_snapshot_script:{snap_path}"
        if not lp:
            return locks
        if resume_target.get("worker") or lp.get("worker"):
            locks["worker"] = str(resume_target.get("worker") or lp["worker"])
        prof_by_path = {str(p["path"]): pid for pid, p in env_profiles.items()}

        if line == "darvin":
            for field in ("model", "judge_preset", "min_free_gib", "max_cost_usd", "max_requests"):
                if lp.get(field) is not None:
                    locks[field] = lp[field]
        for k in ("auth_mode", "image_profile", "thinking", "quota_policy", "early_finish", "gpu_borrow_mode"):
            if lp.get(k):
                locks[k] = str(lp[k])
        for k_src, k_dst in (("gpu", "gpu_enabled"), ("default_skills", "default_skills"), ("gpu_borrow_allow_idle_serving", "gpu_borrow_allow_idle_serving")):
            if k_src in lp:
                locks[k_dst] = bool(lp[k_src])
        if isinstance(lp.get("gpus"), int):
            locks["gpus"] = int(lp["gpus"])
        if isinstance(lp.get("gpu_borrow_max_concurrent_jobs"), int) and not isinstance(lp.get("gpu_borrow_max_concurrent_jobs"), bool):
            locks["gpu_borrow_max_concurrent_jobs"] = int(lp["gpu_borrow_max_concurrent_jobs"])
        if isinstance(lp.get("gpu_indices"), list) and lp["gpu_indices"]:
            locks["gpu_indices"] = ",".join(str(x) for x in lp["gpu_indices"])
        elif lp.get("gpu_index") is not None:
            locks["gpu_indices"] = str(lp["gpu_index"])
        lim = lp.get("limits") if isinstance(lp.get("limits"), dict) else {}
        for k in ("cpus", "memory_gib", "shm_gib", "pids"):
            if isinstance(lim.get(k), int):
                locks[k] = int(lim[k])
        for k in ("score_timeout", "delivery_timeout", "eval_concurrency", "crash_limit", "final_slots"):
            if isinstance(lp.get(k), int):
                locks[k] = int(lp[k])
        sp_lp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}
        for k in ("tree_enabled", "tree_writeback_enabled", "isolate_cache"):
            if k in sp_lp:
                locks[k] = bool(sp_lp[k])
        populate_resume_original_tree_path(
            resume_target=resume_target, orig_profile=orig_profile, lp=lp, judge_json=judge_json,
            locks=locks, line=line, kaggle_memory_dir=self.kaggle_memory_dir,
        )
        sub_lp = lp.get("submission") if isinstance(lp.get("submission"), dict) else {}
        if line == "kaggle":
            asset_lp = lp.get("asset_policy")
            if isinstance(asset_lp, dict):
                locks["asset_policy"] = str(asset_lp.get("asset_policy_path") or "")
                locks["asset_auto_enabled"] = bool(asset_lp.get("automatic"))
                locks["asset_allow_remote_fetch"] = bool(asset_lp.get("allow_remote_fetch"))
            batch = lp.get("batch_llm")
            if isinstance(batch, dict):
                locks["batch_llm_enabled"] = bool(batch.get("enabled"))
                if batch.get("enabled"):
                    for source, key in (("model", "model"), ("endpoint_url", "endpoint"),
                                        ("max_requests_per_run", "max_requests"), ("max_cost_usd", "max_cost_usd")):
                        if source in batch:
                            locks["batch_llm_" + key] = batch[source]
            locks["disable_test_account_final"] = sub_lp.get("allow_test_account_final") is False
        if "effective_enabled" in sub_lp:
            locks["enable_platform"] = bool(sub_lp["effective_enabled"])
        elif "platform" in lp:
            locks["enable_platform"] = bool(lp["platform"])
        if isinstance(sub_lp.get("accounts"), list):
            locks["submission_accounts"] = [str(a).strip().lower() for a in sub_lp["accounts"] if str(a).strip()]
        if lp.get("quota_limit") is not None:
            locks["quota_limit"] = float(lp["quota_limit"])
        if "vision" in lp:
            locks["vision"] = ("on" if lp["vision"] else "off") if lp["vision"] is not None else "auto"
        if "subagent_model" in lp:
            if lp["subagent_model"]:
                locks["subagent_enabled"] = True
                locks["subagent_model"] = str(lp["subagent_model"])
                for k in ("subagent_thinking", "subagent_upstream"):
                    if lp.get(k):
                        locks[k] = str(lp[k])
                if lp.get("subagent_max_cost_usd") is not None:
                    try:
                        locks["subagent_max_cost_usd"] = float(lp["subagent_max_cost_usd"])
                    except (TypeError, ValueError):
                        pass
            else:
                locks["subagent_enabled"] = False
        for lp_key, param_key in (
            ("gateway_env_file", "gateway_profile"), ("fallback_gateway_env", "gateway_profile"),
            ("subagent_gateway_env", "subagent_gateway_profile"), ("search_env_file", "search_profile"),
        ):
            raw_p = lp.get(lp_key)
            if raw_p and str(raw_p) in prof_by_path:
                locks[param_key] = prof_by_path[str(raw_p)]

        # Restore frozen network_research (L1 / L2 / L3) & alt_worker settings for both v2 and legacy policies
        nr_lp = lp.get("network_research") or lp.get("network")
        nr_lp = nr_lp if isinstance(nr_lp, dict) else None
        if nr_lp is not None:
            for channel in ("fetch", "paper"):
                if isinstance(nr_lp.get(channel), dict):
                    locks[channel + "_enabled"] = bool(nr_lp[channel].get("enabled"))
            l1_lp = nr_lp.get("l1_search") if isinstance(nr_lp.get("l1_search"), dict) else {}
            if "enabled" in l1_lp:
                locks["l1_search_enabled"] = bool(l1_lp["enabled"])
            if isinstance(l1_lp.get("max_calls_per_run"), int):
                locks["l1_max_calls_per_run"] = int(l1_lp["max_calls_per_run"])
            if "search_env_file" in l1_lp:
                sf = l1_lp.get("search_env_file")
                locks["search_profile"] = prof_by_path[str(sf)] if (sf and str(sf) in prof_by_path) else ("none" if not sf else locks.get("search_profile", "none"))
            l2_lp = nr_lp.get("l2_egress") if isinstance(nr_lp.get("l2_egress"), dict) else {}
            for k_src, k_dst in (("enabled", "l2_egress_enabled"), ("allow_public", "l2_allow_public")):
                if k_src in l2_lp:
                    locks[k_dst] = bool(l2_lp[k_src])
            if "proxy_url" in l2_lp:
                locks["l2_proxy_url"] = str(l2_lp.get("proxy_url") or "")
            if isinstance(l2_lp.get("allowed_domains"), list):
                locks["l2_allowed_domains"] = ",".join(str(d).strip() for d in l2_lp["allowed_domains"] if str(d).strip())
            l3_lp = nr_lp.get("l3_dr") if isinstance(nr_lp.get("l3_dr"), dict) else {}
            if "enabled" in l3_lp:
                locks["enable_dr"] = bool(l3_lp["enabled"])
            if l3_lp.get("default_provider"):
                locks["dr_default_provider"] = _normalize_dr_provider(str(l3_lp["default_provider"]), "dr_default_provider")
            if isinstance(l3_lp.get("allowed_providers"), list):
                locks["dr_allowed_providers"] = self._coerce_param(_PARAM_BY_KEY["dr_allowed_providers"], l3_lp["allowed_providers"])
            elif "dr_default_provider" in locks:
                locks["dr_allowed_providers"] = [locks["dr_default_provider"]]
            if "allow_follow_up" in l3_lp:
                locks["dr_allow_follow_up"] = bool(l3_lp["allow_follow_up"])
            for k_src, k_dst in (("max_per_run", "dr_max_per_run"), ("max_per_day", "dr_max_per_day")):
                if isinstance(l3_lp.get(k_src), int):
                    locks[k_dst] = int(l3_lp[k_src])
            for k_src, k_dst in (("timeout_sec", "dr_timeout"), ("min_remaining_sec", "dr_min_remaining")):
                if l3_lp.get(k_src) is not None:
                    try:
                        locks[k_dst] = int(float(l3_lp[k_src]))
                    except (TypeError, ValueError):
                        pass
        else:
            # Legacy LAUNCH_POLICY.json without structured network_research block
            egress_lp = lp.get("egress") if isinstance(lp.get("egress"), dict) else None
            if egress_lp is not None:
                doms = egress_lp.get("allowed_domains") or egress_lp.get("domains") or []
                doms_clean = [str(d).strip() for d in doms if str(d).strip()] if isinstance(doms, list) else []
                allow_pub = bool(egress_lp.get("allow_public", False))
                explicit_en = egress_lp.get("enabled")
                eff_en = bool(explicit_en) if isinstance(explicit_en, bool) else bool(allow_pub or doms_clean)
                locks["l2_egress_enabled"], locks["l2_allow_public"] = eff_en, (allow_pub if eff_en else False)
                if egress_lp.get("proxy_url"):
                    locks["l2_proxy_url"] = str(egress_lp["proxy_url"])
                locks["l2_allowed_domains"] = ",".join(doms_clean)
            else:
                locks["l2_egress_enabled"], locks["l2_allow_public"] = False, False
            if "search_env_file" in lp and not lp.get("search_env_file"):
                locks["l1_search_enabled"], locks["search_profile"] = False, "none"
            elif lp.get("search_env_file") and str(lp["search_env_file"]) in prof_by_path:
                locks["l1_search_enabled"], locks["search_profile"] = True, prof_by_path[str(lp["search_env_file"])]
            # Pre-v0.1.2 legacy policy had no structured l3_dr: lock DR off so legacy Host never defaults dr_max=10/auto
            locks["enable_dr"], locks["dr_max_per_run"] = False, 0

        post = lp.get("post_run")
        if isinstance(post, dict):
            for source, key in (("auto_u_local", "post_run_auto_u_local"), ("notify_on_complete", "post_run_notify")):
                if source in post:
                    locks[key] = bool(post[source])
        locks.update(extract_frozen_memory_context_locks(lp, orig_profile, resume_target))
        alt_lp = lp.get("alt_worker") if isinstance(lp.get("alt_worker"), dict) else None
        if alt_lp is not None:
            locks["alt_worker_enabled"] = bool(alt_lp.get("enabled", False))
            if isinstance(alt_lp.get("model"), str) and alt_lp["model"].strip():
                locks["alt_worker_model"] = alt_lp["model"].strip()
            if isinstance(alt_lp.get("max_calls_per_run"), int):
                locks["alt_worker_max_calls"] = int(alt_lp["max_calls_per_run"])
        elif lp:
            locks["alt_worker_enabled"] = False
        return locks

    def _resolve_plan(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400

        # Reject unknown top-level keys strictly
        unknown_top = [k for k in payload.keys() if k not in _ALLOWED_PREFLIGHT_KEYS]
        if unknown_top:
            return None, f"unknown_field:{unknown_top[0]}", 400

        line_raw = payload.get("line")
        if not isinstance(line_raw, str):
            return None, "invalid_line", 400
        line = line_raw.strip().lower()
        if line in ("research", "rsi-research"):
            return None, "research_line_not_enabled", 400
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400

        target_id_raw = payload.get("target_id")
        if not isinstance(target_id_raw, str) or not target_id_raw.strip():
            return None, "unknown_target_id", 400
        target_id = target_id_raw.strip()

        mode_raw = payload.get("mode", "default")
        if not isinstance(mode_raw, str):
            return None, "invalid_mode", 400
        mode = mode_raw.strip().lower()
        if mode not in ("default", "manual"):
            return None, "invalid_mode", 400

        raw_values = payload.get("values")
        if raw_values is None:
            raw_values = {}
        elif not isinstance(raw_values, dict):
            return None, "invalid_values", 400

        raw_overrides = payload.get("overrides")
        if raw_overrides is None:
            raw_overrides = {}
        elif not isinstance(raw_overrides, dict):
            return None, "invalid_overrides", 400

        visible_raw = payload.get("visible_keys")
        if visible_raw is not None and not (isinstance(visible_raw, list) and all(isinstance(x, str) for x in visible_raw)):
            return None, "invalid_visible_keys", 400

        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        target = reg["targets"].get(target_id)
        if not target or target["line"] != line:
            return None, "unknown_target_id", 400

        env_profiles = reg["env_profiles"]
        caps = target.get("capabilities") or {}
        supported = set(target["supported_params"])
        visible_set = set(visible_raw) if isinstance(visible_raw, list) else set(supported)

        # Reject unknown keys, client-supplied private execution keys, AND target-unsupported keys strictly!
        for bag in (raw_values, raw_overrides):
            for k in bag.keys():
                if k in _PRIVATE_PROFILE_KEYS or k == "launch_profile":
                    return None, f"forbidden_private_key:{k}", 400
                if k not in _PARAM_BY_KEY:
                    return None, f"unknown_param:{k}", 400
                if k in ("gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs") and not caps.get("supports_dynamic_gpu_borrow", False):
                    return None, f"dynamic_gpu_borrow_not_supported:{k}", 400
                if k not in supported:
                    return None, f"unsupported_param:{k}", 400
                if k in ("dr_default_provider", "dr_allowed_providers"):
                    try:
                        self._coerce_param(_PARAM_BY_KEY[k], bag[k])
                    except ValueError as exc:
                        return None, str(exc), 400

        raw_borrow_mode = str(
            raw_overrides.get("gpu_borrow_mode")
            if "gpu_borrow_mode" in raw_overrides
            else (raw_values.get("gpu_borrow_mode") if mode == "manual" and "gpu_borrow_mode" in raw_values else target["defaults"].get("gpu_borrow_mode", "dedicated"))
            or "dedicated"
        ).strip()

        # Resolve effective values for all supported parameters
        resolved_map: Dict[str, Any] = {}
        explicit_keys: set[str] = set()
        for meta in _PARAM_SCHEMA_LIST:
            key = meta["key"]
            if key not in supported:
                continue
            default_val = target["defaults"].get(key, meta["default"])
            has_override = key in raw_overrides
            from_manual_values = (not has_override) and (mode == "manual") and (key in raw_values)
            candidate_raw = raw_overrides[key] if has_override else (raw_values[key] if from_manual_values else default_val)
            if line == "darvin" and key == "quota_limit" and not astra63.valid_quota(candidate_raw):
                return None, "invalid_integer:quota_limit", 400
            if key in ("score_timeout", "delivery_timeout"):
                # BASE-P2-1: Validate raw JSON type BEFORE generic int coercion (reject string ints like "300", bools, floats, <=0, out-of-bounds).
                try:
                    _validate_timeout_value(key, candidate_raw)
                except ValueError as exc:
                    return None, str(exc), 400
            if key == "gpus" and raw_borrow_mode == "cpu_dynamic_borrow" and candidate_raw in (0, "0"):
                eff_val = 0
            else:
                try:
                    eff_val = self._coerce_param(meta, candidate_raw)
                except ValueError as exc:
                    return None, str(exc), 400
            if has_override:
                explicit_keys.add(key)
            elif from_manual_values:
                try:
                    coerced_default = self._coerce_param(meta, default_val)
                except ValueError:
                    coerced_default = default_val
                if eff_val != coerced_default or key in ("gpu_borrow_max_concurrent_jobs", "submission_accounts"):
                    explicit_keys.add(key)
            resolved_map[key] = eff_val

        if resolved_map.get("batch_llm_enabled") and resolved_map.get("batch_llm_model") == astra63.MODEL:
            return None, "astra63_batch_forbidden", 400

        # Validate start_mode & apply 3-tier preset defaults (warm / greenfield / resume) before startpoint lookup
        resumable_by_id = {r["run_id"]: r for r in target.get("resumable_runs", ())}
        start_mode = str(resolved_map.get("start_mode") or "warm")
        if start_mode != "warm" and "dev_brief_id" not in explicit_keys and "dev_brief_id" in supported:
            resolved_map["dev_brief_id"] = "none"
        if start_mode == "greenfield":
            if caps.get("supports_greenfield") is False:
                return None, "greenfield_not_supported_for_wrapper_target", 400
            if "startpoint_id" not in explicit_keys and caps.get("clean_startpoint_id"):
                resolved_map["startpoint_id"] = caps["clean_startpoint_id"]
            if "tree_enabled" not in explicit_keys and not caps.get("tree_locked"):
                resolved_map["tree_enabled"] = False
            if "tree_writeback_enabled" not in explicit_keys:
                resolved_map["tree_writeback_enabled"] = False
            if "isolate_cache" not in explicit_keys and "isolate_cache" in supported:
                resolved_map["isolate_cache"] = True

        # Enforce locked early_finish capability (e.g., locked gen2_thin v0.1.0 wheel on generic Darvin)
        ef_locked = caps.get("early_finish_locked")
        if ef_locked and "early_finish" in resolved_map and str(resolved_map["early_finish"]) != str(ef_locked):
            return None, f"unsupported_option:early_finish_locked:{ef_locked}", 400

        # Validate dynamic whitelisted IDs
        sp_by_id = {sp["id"]: sp for sp in target["startpoints"]}
        sp_id = str(resolved_map.get("startpoint_id") or "")
        if sp_id not in sp_by_id:
            return None, f"invalid_startpoint_id:{sp_id}", 400
        startpoint = sp_by_id[sp_id]
        brief_by_id = {b["id"]: b for b in target.get("briefs", ())}
        bid = str(resolved_map.get("dev_brief_id") or "none")
        brief_obj = brief_by_id.get(bid)
        if line == "kaggle" and start_mode == "resume" and bid != "none":
            return None, "resume_uses_frozen_history: 原地续跑沿用冻结材料", 400
        if bid != "none" and not brief_obj:
            return None, f"invalid_dev_brief_id:{bid}", 400
        if start_mode != "resume" and resolved_map.get("tree_enabled"):
            tree_id = str(resolved_map.get("tree_source_id") or "none")
            if brief_obj:
                same_run = brief_obj["source_label"].split("/")[0]
                if tree_id not in ("none", same_run):
                    return None, "tree_source_mismatch: 结算单和经验树必须来自同一轮", 400
                tree_id = same_run
            if tree_id != "none":
                selected_tree = target.get("trees", {}).get(tree_id)
                if not selected_tree:
                    return None, "selected_run_has_no_verified_tree: 所选轮次无已核准的经验树", 400
                target = {**target, "tree_path": selected_tree["path"], "tree_next_meta": selected_tree}
            elif not target.get("tree_path"):
                return None, "explicit_tree_source_required: 请指定历史轮次", 400
        if line == "kaggle" and start_mode != "resume":
            for field, source in (("model", "model"), ("subagent_model", "contract_subagent")):
                if field not in explicit_keys and not (mode == "manual" and field in raw_values) and startpoint.get(source):
                    resolved_map[field] = startpoint[source]
            # NEW-P1-8: Resolve task timeouts from the ACTUAL selected startpoint's eval_timeouts / top-level fields
            # (never reading KaggleBridge stage `timeouts` and never clobbering with latest_doc defaults).
            eff_sp_tmo = _resolve_task_timeouts(
                target["slug"],
                line,
                task_defaults=_startpoint_timeout_defaults(target, startpoint, line),
                explicit_overrides={
                    k: resolved_map[k]
                    for k in ("score_timeout", "delivery_timeout")
                    if k in explicit_keys and k in resolved_map and resolved_map[k] is not None
                },
            )
            for tk in ("score_timeout", "delivery_timeout"):
                if tk in supported and tk not in explicit_keys:
                    resolved_map[tk] = eff_sp_tmo[tk]
        if resolved_map.get("asset_policy") == "auto":
            explicit_keys.discard("asset_policy")
            # A resume must use its original policy, even if the task has since acquired a default.
            resolved_map["asset_policy"] = (startpoint.get("asset_policy_path") or "") if start_mode != "resume" else ""
        if line == "kaggle" and not resolved_map.get("asset_policy") and start_mode != "resume":
            if raw_overrides.get("asset_auto_enabled") is True or raw_overrides.get("asset_allow_remote_fetch") is True:
                return None, "asset_policy_required: 此起点缺少资产许可策略", 400
            resolved_map.update(asset_auto_enabled=False, asset_allow_remote_fetch=False)
        if resolved_map.get("asset_policy"):
            asset_path = Path(resolved_map["asset_policy"])
            if asset_path.is_file():
                resolved_map["asset_policy"] = str(asset_path.resolve())

        # Validate image_profile against target's real supported options
        valid_img_profiles = {o["value"] for o in (target.get("image_profile_options") or ())}
        if "image_profile" in resolved_map:
            if valid_img_profiles and resolved_map["image_profile"] not in valid_img_profiles:
                return None, f"invalid_image_profile:{resolved_map['image_profile']}", 400

        resume_target: Optional[Dict[str, Any]] = None
        locks = {}
        resume_drift_errors: List[str] = []
        if start_mode == "resume":
            if "resume_run_id" not in supported:
                return None, "resume_not_supported_for_target", 400
            rid = str(resolved_map.get("resume_run_id") or "").strip()
            if not rid or rid not in resumable_by_id:
                return None, "invalid_or_sealed_resume_run_id", 400
            resume_target = resumable_by_id[rid]
            if line == "kaggle" or target["runner_kind"] == "darvin_ppt322_gen2":
                # Auto-reconstruct & lock original worker + frozen policy from RUN.json / LAUNCH_POLICY.json
                try:
                    locks = self._reconstruct_kaggle_resume_locks(resume_target, env_profiles, line=line)
                except ValueError as exc:
                    return None, str(exc), 400
                for lk, lval in locks.items():
                    if lk not in supported:
                        continue
                    if lk in explicit_keys and resolved_map.get(lk) != lval:
                        resume_drift_errors.append(f"{lk}: 请求={resolved_map.get(lk)} != 原冻结={lval}")
                    else:
                        resolved_map[lk] = lval
                if line == "darvin":
                    source_start = (resume_target.get("launch_policy") or {}).get("startpoint") or {}
                    original_id = source_start.get("startpoint_id")
                    if original_id in sp_by_id:
                        if "startpoint_id" in explicit_keys and sp_id != original_id:
                            resume_drift_errors.append("startpoint_id differs from the frozen launch")
                        else:
                            startpoint = sp_by_id[original_id]
                            resolved_map["startpoint_id"] = original_id

        if line == "darvin" and resolved_map.get("quota_limit") and (
                resolved_map.get("model") != astra63.MODEL or resolved_map.get("auth_mode") != "subscription"):
            return None, "quota_limit_requires_astra63_subscription", 400
        if (target["runner_kind"] == "darvin_word_delivery_gen2"
                and resolved_map.get("auth_mode") == "subscription"
                and resolved_map.get("model") != astra63.MODEL):
            return None, "word_subscription_model_not_declared", 400
        if resolved_map.get("model") == astra63.MODEL:
            if line == "darvin" and not astra63.subscription_target(target):
                return None, "astra63_subscription_unavailable", 400
            if resolved_map.get("auth_mode") != "subscription" or resolved_map.get("quota_policy", "pause") != "pause":
                return None, "astra63_requires_subscription_pause", 400
            if resolved_map.get("thinking") not in ("low", "medium", "high"):
                return None, "astra63_invalid_thinking", 400
            if start_mode == "resume" and (line == "darvin" or locks.get("model") != astra63.MODEL):
                return None, "astra63_resume_model_drift", 400

        # Enforce GPU capability rules strictly
        gpu_policy = caps.get("gpu_policy", "optional")
        is_cpu_dynamic_borrow = str(resolved_map.get("gpu_borrow_mode") or "dedicated") == "cpu_dynamic_borrow"
        if is_cpu_dynamic_borrow:
            if not caps.get("supports_dynamic_gpu_borrow", False):
                return None, "dynamic_gpu_borrow_not_supported:gpu_borrow_mode", 400
            # Pure-CPU main container + cross-host dynamic GPU borrowing (no whole-GPU lease)
            resolved_map["gpu_enabled"] = False
            if "gpus" in resolved_map:
                resolved_map["gpus"] = 0
            if "gpu_indices" in resolved_map:
                resolved_map["gpu_indices"] = ""
            if "min_free_gib" in resolved_map and "min_free_gib" not in explicit_keys:
                b_def = _borrow_default_min_free_gib()
                resolved_map["min_free_gib"] = int(b_def) if b_def.is_integer() else b_def
        else:
            if int(resolved_map.get("gpu_borrow_max_concurrent_jobs") or 1) > 1:
                return None, "gpu_borrow_max_concurrent_jobs_requires_cpu_dynamic_borrow", 400
            if gpu_policy == "required" and resolved_map.get("gpu_enabled") is False:
                return None, "kaggle_gpu_required", 400
            if gpu_policy == "disabled":
                if resolved_map.get("gpu_enabled") is True or resolved_map.get("gpu_indices"):
                    return None, "gpu_not_supported_for_target", 400
            if resolved_map.get("gpu_enabled") is False:
                if str(resolved_map.get("gpu_indices") or "").strip():
                    return None, "gpu_indices_conflict_with_cpu_mode", 400
            else:
                # Bidirectional GPU count / indices validation
                idx_raw = str(resolved_map.get("gpu_indices") or "").strip()
                if idx_raw:
                    idx_list = [int(x) for x in idx_raw.split(",")]
                    if not caps.get("multi_gpu", False) and len(idx_list) > 1:
                        return None, "darvin_single_gpu_only", 400
                    if "gpus" in resolved_map:
                        gpus_req = int(resolved_map["gpus"])
                        if len(idx_list) != gpus_req:
                            return None, f"gpu_count_indices_mismatch:gpus={gpus_req},indices={len(idx_list)}", 400

        if start_mode != "resume" and resolved_map.get("tree_writeback_enabled") and not resolved_map.get("post_run_auto_u_local"):
            if "tree_writeback_enabled" in explicit_keys:
                return None, "tree_publication_requires_auto_u_local: 发布本轮经验树需要开启完赛复盘", 400
            resolved_map["tree_writeback_enabled"] = False
        if start_mode != "resume" and resolved_map.get("post_run_save_assets") and not resolved_map.get("post_run_auto_u_local"):
            if "post_run_save_assets" in explicit_keys:
                return None, "save_assets_requires_auto_u_local: 保存可复用资产索引需要开启完赛复盘", 400
            resolved_map["post_run_save_assets"] = False

        if line == "kaggle" and start_mode == "resume" and resume_target:
            ruler_error = self._prepare_kaggle_snapshot_resume(str(target["python_path"]), resume_target)
            if ruler_error:
                return None, ruler_error, 409

        # Resolve effective Kaggle contract triplet & runner capabilities ONCE (zero .py reads on new contract path)
        eff_kaggle_contract: Dict[str, Any] = {}
        is_frozen_snapshot = bool(
            line == "kaggle" and start_mode == "resume" and resume_target is not None and resume_target.get("snapshot_script")
        )
        effective_script_path = (
            Path(str(resume_target["snapshot_script"]))
            if is_frozen_snapshot
            else Path(target["script_path"])
        )
        effective_workdir = (
            Path(str(resume_target.get("snapshot_dir") or effective_script_path.resolve().parent.parent))
            if is_frozen_snapshot
            else Path(target["workdir"])
        )
        eff_runner_caps = resolve_runner_capabilities(
            effective_script_path,
            workdir=effective_workdir,
            line=line,
            lock_file=Path(target["lock_file"]) if (not is_frozen_snapshot and target.get("lock_file")) else None,
            is_frozen_snapshot=is_frozen_snapshot,
        )
        if str(eff_runner_caps.get("source") or "").startswith("legacy") and (
            type(self)._script_supports_profile_flag is not LauncherPreflightMixin._script_supports_profile_flag
            or "_script_supports_profile_flag" in getattr(self, "__dict__", {})
        ):
            eff_runner_caps = {
                **eff_runner_caps,
                "supports_host_profile": bool(self._script_supports_profile_flag(effective_script_path)),
            }
        script_supports_profile = bool(eff_runner_caps["supports_host_profile"])
        snapshot_supports_dynamic_borrow = bool(eff_runner_caps["supports_dynamic_gpu_borrow"]) if is_frozen_snapshot else True
        snapshot_supports_dynamic_borrow_concurrency = bool(eff_runner_caps["supports_dynamic_gpu_borrow_concurrency"]) if is_frozen_snapshot else True
        if not snapshot_supports_dynamic_borrow and (str(resolved_map.get("gpu_borrow_mode") or "dedicated") != "dedicated" or bool(resolved_map.get("gpu_borrow_allow_idle_serving", False))):
            return None, "snapshot_unsupported_dynamic_gpu_borrow: 旧版冻结快照 profile.py 不支持 gpu_borrow_mode / gpu_borrow_allow_idle_serving，续跑时禁止开启非默认动态借卡参数", 400
        if not snapshot_supports_dynamic_borrow_concurrency and int(resolved_map.get("gpu_borrow_max_concurrent_jobs") or 1) > 1:
            return None, "snapshot_unsupported_gpu_borrow_max_concurrent_jobs: 旧版冻结快照 profile.py 不支持 gpu_borrow_max_concurrent_jobs > 1，续跑时禁止提高并发借卡上限", 400
        is_legacy_kaggle_resume = bool(is_frozen_snapshot and not script_supports_profile)
        if line == "kaggle":
            if start_mode == "resume" and resume_target is not None and resume_target.get("original_contract_path"):
                c_roots = [self.kaggle_tasks_dir]
                contract_roots = c_roots + ([astra63.ROOT] if locks.get("model") == astra63.MODEL else [])
                ec_p = _safe_resolve_under(Path(str(resume_target["original_contract_path"])), contract_roots, expect="file")
                ep_raw = resume_target.get("original_platform_config_path") or startpoint["platform_config_path"]
                er_raw = resume_target.get("original_rules_path") or startpoint["rules_path"]
                ep_p = _safe_resolve_under(Path(str(ep_raw)), c_roots, expect="file")
                er_p = _safe_resolve_under(Path(str(er_raw)), c_roots, expect="file")
                eff_task_name = ec_p.parent.name if ec_p else Path(str(resume_target["original_contract_path"])).parent.name
            else:
                td_p = Path(startpoint["task_dir"])
                ec_p = _safe_resolve_under(Path(startpoint["contract_path"]), [td_p], expect="file")
                ep_p = _safe_resolve_under(Path(startpoint["platform_config_path"]), [td_p], expect="file")
                er_p = _safe_resolve_under(Path(startpoint["rules_path"]), [td_p], expect="file")
                eff_task_name = td_p.name
            ec_doc = (_read_json_safe(ec_p) if ec_p else None) or {}
            if resolved_map.get("model") == astra63.MODEL:
                if start_mode == "resume":
                    if not resume_target.get("original_contract_path") or not astra63.valid(ec_doc):
                        return None, "astra63_resume_contract_mismatch", 400
                else:
                    ec_p = astra63.binding(ec_p, ec_doc)
                    if not ec_p:
                        return None, "astra63_binding_missing_or_conflicting", 400
                    ec_doc = _read_json_safe(ec_p)
                if resolved_map.get("subagent_enabled") and (
                    resolved_map.get("subagent_model") not in ec_doc["model_budget"]["allowed_models"]
                    or resolved_map.get("subagent_model") == astra63.MODEL
                ):
                    return None, "astra63_subagent_not_in_contract", 400
            if start_mode != "resume" and ec_doc.get("workspace_snapshot") is not None:
                if start_mode != "warm" or "startpoint_id" not in explicit_keys:
                    return None, "workspace_snapshot_requires_explicit_warm_task", 400
            ep_doc = (_read_json_safe(ep_p) if ep_p else None) or {}
            kt_res = resolve_kaggle_tree_for_preflight(
                start_mode=start_mode, tree_enabled=bool(resolved_map.get("tree_enabled")),
                tree_enabled_explicit=("tree_enabled" in explicit_keys),
                competition=str(ec_doc.get("competition") or target["slug"]), contract_doc=ec_doc,
                resume_target=resume_target, target_tree_path=target.get("tree_path"),
                kaggle_output_root=self.kaggle_output_root, kaggle_memory_dir=self.kaggle_memory_dir,
                gen2_state_dir=self.gen2_state_dir, gen2_runs=gen2_runs,
            )
            if bid.startswith("handoff:"):
                if not brief_obj or "handoff" not in brief_obj:
                    return None, "unknown_solver_handoff", 400
                h = brief_obj["handoff"]
                if start_mode != "warm" or sp_id != "task:" + h["task"]:
                    return None, "incompatible_solver_handoff: 资料包需要 warm 起点 " + h["task"], 400
                brief = Path(brief_obj["path"])
                if (brief.parent.parent.name != h["source_run"]
                        or hashlib.sha256(brief.read_bytes()).hexdigest() != h.get("brief_sha256")
                        or (kt_res.get("path") and hashlib.sha256(kt_res["path"].read_bytes()).hexdigest() != h.get("tree_sha256"))):
                    return None, "solver_handoff_source_changed", 400
                kt_res["fingerprinted_paths"].append(brief_obj["config_file"])
            eff_kaggle_contract = {"task_name": eff_task_name, "contract_p": ec_p, "plat_p": ep_p, "rules_p": er_p, "contract_doc": ec_doc, "plat_doc": ep_doc, "tree_res": kt_res}
            sp_online_tools = [
                str(x) for x in ((ec_doc.get("online_tools") if ec_doc else startpoint.get("online_tools")) or ())
                if isinstance(x, str)
            ]
            if "web_search" not in sp_online_tools:
                if "l1_search_enabled" in resolved_map and "l1_search_enabled" not in explicit_keys:
                    resolved_map["l1_search_enabled"] = False
                if "search_profile" in resolved_map and "search_profile" not in explicit_keys:
                    resolved_map["search_profile"] = "none"

        if line == "darvin" and (resolved_map.get("dr_allow_follow_up") or "gemini_chat" in resolved_map.get("dr_allowed_providers", [])):
            return None, "Darvin v0.1.4 不支持 gemini_chat 或网页追问", 400
        if "dr_allowed_providers" in resolved_map:
            allowed_providers = resolved_map["dr_allowed_providers"]
            if not allowed_providers:
                return None, "dr_allowed_providers_requires_at_least_one", 400
            if resolved_map["dr_default_provider"] not in allowed_providers:
                return None, "dr_default_provider_not_in_allowed_providers", 400

        for prof_key in ("gateway_profile", "subagent_gateway_profile", "search_profile"):
            if prof_key in resolved_map:
                pid = str(resolved_map[prof_key] or "").strip()
                if pid and pid != "none" and pid not in env_profiles:
                    return None, f"invalid_profile:{prof_key}:{pid}", 400

        # Kaggle submission accounts resolution & main-account detection + P0 contract write-ban gate (bound to effective contract!)
        legacy_acct_mismatch: Optional[str] = None
        if line == "kaggle":
            eff_c_doc = eff_kaggle_contract.get("contract_doc") or {}
            eff_p_doc = eff_kaggle_contract.get("plat_doc") or {}
            if start_mode == "resume":
                ban_reason = _contract_forbids_platform_submission(eff_c_doc, eff_kaggle_contract.get("rules_p"))
            else:
                ban_reason = startpoint.get("platform_submissions_disabled_reason")
            if ban_reason:
                if resolved_map.get("enable_platform") and (start_mode == "resume" or "enable_platform" in explicit_keys):
                    return None, f"platform_submissions_disabled_by_contract:{ban_reason}", 400
                resolved_map.update(enable_platform=False, submission_accounts=[], allow_main_account_explicit_ack=False)
            sub_enabled = bool(resolved_map.get("enable_platform"))
            sub_accounts = list(resolved_map.get("submission_accounts") or ())
            if is_legacy_kaggle_resume and sub_enabled:
                try:
                    leg_txt = effective_script_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    leg_txt = ""
                if "--submit-accounts" not in leg_txt:
                    leg_accts = [str(a).strip().lower() for a in (eff_p_doc.get("allowed_accounts") or ()) if str(a).strip()]
                    if not leg_accts:
                        sel_a = str((eff_c_doc.get("account_policy") or {}).get("selected_account") or "").strip().lower()
                        if sel_a:
                            leg_accts = [sel_a]
                    if "submission_accounts" in explicit_keys and sub_accounts != leg_accts:
                        legacy_acct_mismatch = f"旧冻结快照不支持 --submit-accounts，实际提交账号锁定为原配置 ({', '.join(leg_accts) or '无'})，不可改写为 ({', '.join(sub_accounts)})。"
                    sub_accounts = list(leg_accts)
                    resolved_map["submission_accounts"] = list(leg_accts)
            includes_main_account = bool(sub_enabled and (_KAGGLE_MAIN_ACCOUNT in sub_accounts))
            main_ack = bool(resolved_map.get("allow_main_account_explicit_ack", False))
        else:
            sub_enabled, sub_accounts, includes_main_account, main_ack = False, [], False, False

        # New runs publish under their own run_dir. Only legacy resumes can share a write target.
        active_same_runs = target.get("active_same_runs")
        if active_same_runs is None:
            active_same_runs = self._find_active_same_competition_runs(target, gen2_runs=gen2_runs, sd_states=reg["sd_states"])
        tree_holders = [r["run_id"] for r in active_same_runs if r.get("holds_tree_writeback")]
        tree_writeback_auto_downgraded = False
        tree_writeback_downgrade_reason: Optional[str] = None
        if start_mode == "resume" and tree_holders and resolved_map.get("tree_writeback_enabled"):
            resolved_map["tree_writeback_enabled"] = False
            tree_writeback_auto_downgraded = True
            tree_writeback_downgrade_reason = (
                f"检测到同赛题在跑轮次持有 TREE.md 回写（{', '.join(tree_holders[:3])}），"
                "已自动降级为只读挂载（tree_writeback_enabled=false / --no-tree-writeback），杜绝并发双写。"
            )

        # Compute canonical unique run_id, run_dir, attempt_id, meta_dir, unit_name
        now = self._clock()
        stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d-%H%M%S")
        attempt_id = f"att-{uuid.uuid4().hex[:8]}"
        suffix = f"-{resolved_map['run_label']}" if resolved_map.get("run_label") else ""
        from board.benchmarks import short_comp_slug

        short_slug = short_comp_slug(target["slug"], line=line)
        worker_tag = str(resolved_map.get("worker") or caps.get("fixed_worker") or target["defaults"].get("worker") or "auto")

        if start_mode == "resume" and resume_target is not None:
            if line == "kaggle" or resume_target.get("resume_kind") == "inplace_resume":
                run_id = resume_target["run_id"]
                allowed_res_roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
                run_dir = _safe_resolve_under(Path(resume_target["run_dir"]), allowed_res_roots, expect="dir")
                if run_dir is None:
                    return None, "forbidden_resume_run_dir", 400
            else:
                run_id = f"darvin-{short_slug}-cont-{stamp}-{attempt_id[-4:]}{suffix}"
                run_dir = _safe_resolve_under(
                    target["output_root"] / run_id,
                    [self.darvin_output_root],
                    expect="any",
                    allow_missing_leaf=True,
                )
                if run_dir is None:
                    return None, "forbidden_run_dir", 400
        else:
            if line == "kaggle":
                run_id = f"gen2-{short_slug}-{worker_tag}-{stamp}-{attempt_id[-4:]}{suffix}"
                out_root_allowed = [self.kaggle_output_root]
            else:
                run_id = f"darvin-{short_slug}-gen2-{stamp}-{attempt_id[-4:]}{suffix}"
                out_root_allowed = [self.darvin_output_root]
            run_dir = _safe_resolve_under(
                target["output_root"] / run_id,
                out_root_allowed,
                expect="any",
                allow_missing_leaf=True,
            )
            if run_dir is None:
                return None, "forbidden_run_dir", 400

        meta_root = run_dir.parent / f"{run_dir.name}.meta"
        meta_dir = meta_root / attempt_id
        unit_name = f"rsi-launch-{_slugify_unit(run_id)}-{attempt_id[-4:]}.service"
        profile_path = meta_dir / "launch_profile.json"

        # Determine which params are actually active/effective for this resolved config
        inactive_keys = self._compute_inactive_param_keys(target, resolved_map, startpoint)

        # Build exact real argv + masked preview argv + preflight checks + input fingerprints
        checks: List[Dict[str, Any]] = []
        if resume_drift_errors:
            _add_check(checks, "resume_policy_drift", "续跑冻结策略一致性", "fail", "请求参数与原 Run 的 LAUNCH_POLICY.json 冲突：" + "；".join(resume_drift_errors))
        if resume_target is not None and resume_target.get("snapshot_script_error"):
            _add_check(checks, "snapshot_script_validation", "冻结快照脚本路径安全校验", "fail", f"续跑目标的 host_snapshot 脚本路径非法或缺失（{resume_target['snapshot_script_error']}），fail-closed 阻断。")
        if legacy_acct_mismatch:
            _add_check(checks, "legacy_submit_accounts_mismatch", "旧快照提交账号一致性校验", "fail", legacy_acct_mismatch)
        # P1-2: Greenfield mode NEVER silently falls back to hot T0; require an isolated clean_skeleton seed!
        if start_mode == "greenfield":
            gf_sp_path = startpoint.get("startpoint_path")
            gf_kind = startpoint.get("startpoint_kind")
            if (
                gf_kind != "clean_skeleton"
                or not gf_sp_path
                or Path(str(gf_sp_path)).is_symlink()
                or not Path(str(gf_sp_path)).exists()
            ):
                _add_check(checks, "missing_clean_greenfield_seed", "绿地独立骨架完整性", "fail", (f"绿地模式必须绑定物理隔离的 clean_skeleton 起点（禁止静默回退复制热 T0）；" f"当前起点 '{startpoint.get('id')}' 缺少有效干净骨架（fail-closed）。"))

        # P1-4: Strict bidirectional env profile capability validation (gateway vs search roles never cross-wired)
        eff_auth_mode = str(resolved_map.get("auth_mode") or caps.get("auth_mode_locked") or "gateway")
        eff_quota_policy = str(resolved_map.get("quota_policy") or "pause")
        if (eff_auth_mode == "gateway" or (eff_auth_mode == "subscription" and eff_quota_policy == "fallback_gateway")) and "gateway_profile" in resolved_map:
            gw_pid = str(resolved_map.get("gateway_profile") or "").strip()
            gw_meta = env_profiles.get(gw_pid)
            if gw_meta is not None and not gw_meta.get("has_model_gateway"):
                _add_check(checks, "gateway_profile_capability", "模型网关 Profile 能力校验", "fail", (f"所选网关 Profile '{gw_pid}' 缺少模型网关配置（RSI_MODEL_BASE_URL / API KEY），" "不可用作模型主通道（搜索密钥请单独配置在 L1 快搜 Profile）。"))
        sub_on_check = bool(resolved_map.get("subagent_enabled", False))
        sub_up_check = str(resolved_map.get("subagent_upstream") or ("gateway" if line == "kaggle" else "inherit"))
        sub_rm_check = str(resolved_map.get("subagent_route_mode") or "")
        sub_needs_rsi_gw = (
            sub_rm_check in ("", ROUTE_PERSONAL_THEN_RSI, ROUTE_RSI_ONLY)
            and (line == "darvin" or sub_up_check not in ("subscription", "inherit"))
        )
        if sub_on_check and sub_needs_rsi_gw and (sub_up_check in ("gateway", "pool_routing") or line == "darvin") and "subagent_gateway_profile" in resolved_map:
            sub_gw_pid = str(resolved_map.get("subagent_gateway_profile") or "").strip()
            sub_gw_meta = env_profiles.get(sub_gw_pid)
            if sub_gw_meta is not None and not sub_gw_meta.get("has_model_gateway"):
                _add_check(checks, "subagent_gateway_profile_capability", "副手网关 Profile 能力校验", "fail", (f"所选副手网关 Profile '{sub_gw_pid}' 缺少模型网关配置（RSI_MODEL_BASE_URL / API KEY），" "不可用作副手模型通道（fail-closed）。"))

        # Item #385: Unified 3-pool routing validation (AGY block + role×model×route_mode matrix)
        pool_routing_doc, pool_routing_summary_rows, pool_routing_errors = _resolve_pool_routing_plan(
            line=line,
            resolved=resolved_map,
            explicit_keys=explicit_keys,
        )
        if not pool_routing_errors:
            # Propagate single-source-of-truth resolved route modes so preview, profile JSON, and CLI args never diverge
            _vj_role = (pool_routing_doc.get("roles") or {}).get("visual_judge")
            if isinstance(_vj_role, dict) and _vj_role.get("route_mode"):
                resolved_map["judge_route_mode"] = str(_vj_role["route_mode"])
            _sub_role = (pool_routing_doc.get("roles") or {}).get("subagent")
            if isinstance(_sub_role, dict) and _sub_role.get("route_mode"):
                resolved_map["subagent_route_mode"] = str(_sub_role["route_mode"])
        if pool_routing_errors:
            _add_check(
                checks,
                "pool_routing_compat",
                "通道池分流矩阵校验",
                "fail",
                "；".join(pool_routing_errors),
            )
        else:
            role_bits = [
                f"{row['role_label']}: {row['model']} ({row['route_mode']})"
                for row in pool_routing_summary_rows
            ]
            _add_check(
                checks,
                "pool_routing_compat",
                "通道池分流矩阵校验",
                "pass",
                f"个人池留底 {pool_routing_doc['personal_reserve_credits']} 分 · " + " | ".join(role_bits),
            )
            if sub_on_check and sub_rm_check in (ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_SUBSCRIPTION_ONLY):
                sub_tok = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
                if sub_tok is None:
                    _add_check(
                        checks,
                        "subagent_subscription_cred",
                        "副手 Codex 订阅池凭据",
                        "fail",
                        "副手选择了订阅池分流，但缺失 ~/.config/rsi-secrets/pi-chatgpt-subscription.json（fail-closed）。",
                    )
                else:
                    _add_check(
                        checks,
                        "subagent_subscription_cred",
                        "副手 Codex 订阅池凭据",
                        "pass",
                        "订阅凭据就绪，副手与主控共享唯一 Subscription 单例。",
                    )
        if "search_profile" in resolved_map:
            sp_pid = str(resolved_map.get("search_profile") or "none").strip()
            if sp_pid and sp_pid != "none":
                sp_meta = env_profiles.get(sp_pid)
                if sp_meta is not None and not sp_meta.get("has_search_keys"):
                    _add_check(checks, "search_profile_capability", "L1 快搜 Profile 能力校验", "fail", (f"所选搜索 Profile '{sp_pid}' 不含搜索密钥（TAVILY_API_KEY / SERPER_API_KEY），" "严禁将模型网关凭据误选为 L1 搜索通道（fail-closed）。"))

        if active_same_runs:
            summary_items = [
                f"{r['run_id']}@{r.get('worker') or '?'}(GPU:{r.get('gpu_indices') if r.get('gpu_indices') is not None else 'auto'})"
                for r in active_same_runs[:4]
            ]
            _add_check(checks, "duplicate_active_run", "同赛题并行多发告警", "warn", f"检测到同题已有 {len(active_same_runs)} 个在跑轮次：" + "；".join(summary_items) + "。确认空闲显卡与独立 run_dir 后可并行发车。")
        if active_same_runs or len(brief_by_id) > 1:
            _add_check(checks, "readonly_history_parallel", "历史快照与并行结算", "pass",
                       "TREE_NEXT.md 和 DEV_BRIEF_NEXT.md 以只读快照挂载，可供并行轮次共用。完赛后各轮写入各自的 u-local/。")
        if sub_enabled:
            test_accounts = set(sub_accounts) - {_KAGGLE_MAIN_ACCOUNT}
            collisions = [f"{r['run_id']}（{'、'.join(sorted(overlap))}）"
                          for r in active_same_runs if (overlap := test_accounts.intersection(r["submission_accounts"]))]
            if collisions:
                _add_check(checks, "parallel_submission_account", "并行测试账号占用", "warn",
                           f"同赛题已有轮次使用所选测试账号：{'；'.join(collisions)}。建议第二路切换账号，以免共用每日提交配额。")
        if tree_writeback_auto_downgraded and tree_writeback_downgrade_reason:
            _add_check(checks, "tree_writeback_downgraded", "TREE.md 自动防并发双写保护", "warn", tree_writeback_downgrade_reason)

        # L2 Egress allowlist fail-closed check (when l2_allow_public is False)
        l2_on = bool(resolved_map.get("l2_egress_enabled"))
        l2_allow_pub = bool(resolved_map.get("l2_allow_public", False))
        l2_domains = _parse_domain_list(resolved_map.get("l2_allowed_domains") or "")
        if l2_on:
            if not l2_allow_pub and not l2_domains:
                _add_check(checks, "l2_egress_allowlist", "L2 容器代理域名白名单", "fail", "已开启 L2 容器出网代理且关闭泛公网模式，但允许域名白名单为空（fail-closed 阻断）。")
            elif l2_allow_pub:
                px_txt = resolved_map.get("l2_proxy_url") or _DEFAULT_PROXY_URL
                _add_check(checks, "l2_egress_policy", "L2 容器泛公网代理", "pass", f"代理={px_txt} · 泛公网模式（私网/回环/本机 IP 与遥测黑名单 fail-closed）")
            else:
                px_txt = resolved_map.get("l2_proxy_url") or "直连出口"
                _add_check(checks, "l2_egress_policy", "L2 容器受控出网代理", "pass", f"代理={px_txt} · 白名单 {len(l2_domains)} 个域名 ({', '.join(l2_domains[:4])})")

        mem_ctx_prep, mem_ctx_err = prepare_preflight_memory_context(
            target=target, startpoint=startpoint, sp_by_id=sp_by_id, resume_target=resume_target,
            resolved_map=resolved_map, explicit_keys=explicit_keys, start_mode=start_mode,
            effective_script_path=effective_script_path, line=line, trajectory_ops_dir=self.trajectory_ops_dir,
            runner_caps=eff_runner_caps,
        )
        if mem_ctx_err or mem_ctx_prep is None:
            return None, mem_ctx_err or "memory_resolution_failed", 400
        target, startpoint = mem_ctx_prep["target"], mem_ctx_prep["startpoint"]
        emit_memory_context_keys = bool(mem_ctx_prep["emit_memory_context_keys"])
        has_non_default_memory_context = bool(mem_ctx_prep.get("has_non_default_memory_context", False))
        memory_plan = mem_ctx_prep["memory_plan"]
        ctx_auto_compact = bool(mem_ctx_prep["ctx_auto_compact"])

        # Resolve effective task timeouts ONCE for both Kaggle and Darvin before profile assembly
        eff_tmo_plan = _resolve_task_timeouts(
            target["slug"],
            line,
            task_defaults=_startpoint_timeout_defaults(target, startpoint, line),
            explicit_overrides={
                k: resolved_map[k]
                for k in ("score_timeout", "delivery_timeout")
                if k in resolved_map and resolved_map[k] is not None
            },
        )
        for tk in ("score_timeout", "delivery_timeout"):
            if tk in supported:
                resolved_map[tk] = eff_tmo_plan[tk]

        # Build unified gen2-profile/v1 JSON document AND single wire payload shared by preflight & start_run
        emit_dynamic_borrow_keys = bool(caps.get("supports_dynamic_gpu_borrow", False)) and snapshot_supports_dynamic_borrow
        emit_dynamic_borrow_concurrency = emit_dynamic_borrow_keys and snapshot_supports_dynamic_borrow_concurrency
        emit_pool_routing_keys = bool(eff_runner_caps["supports_pool_routing"])
        launch_profile = self._build_gen2_profile(
            target=target, startpoint=startpoint, resume_target=resume_target, brief_obj=brief_obj,
            resolved=resolved_map, env_profiles=env_profiles, run_id=run_id, run_dir=run_dir,
            profile_id=f"prof-{attempt_id}", tree_writeback_auto_downgraded=tree_writeback_auto_downgraded,
            eff_kaggle_contract=eff_kaggle_contract,
            emit_dynamic_borrow_keys=emit_dynamic_borrow_keys,
            emit_dynamic_borrow_concurrency=emit_dynamic_borrow_concurrency,
            emit_memory_context_keys=emit_memory_context_keys,
            emit_pool_routing_keys=emit_pool_routing_keys,
            pool_routing_doc=pool_routing_doc if not pool_routing_errors else None,
            memory_plan=memory_plan,
            meta_dir=meta_dir,
            effective_timeouts=eff_tmo_plan,
        )
        wire_profile = _host_profile_payload(launch_profile, supports_pool_routing=emit_pool_routing_keys)
        extra_profile_argv = self._build_runner_extra_argv(
            target=target, startpoint=startpoint, resume_target=resume_target, resolved=resolved_map,
            supports_pool_routing=emit_pool_routing_keys,
        )
        supports_host_profile = bool(caps.get("supports_host_profile")) and script_supports_profile

        argv_real, argv_masked, build_checks, fingerprints = self._build_command_and_checks(
            target=target, startpoint=startpoint, resume_target=resume_target, brief_obj=brief_obj,
            resolved=resolved_map, env_profiles=env_profiles, run_id=run_id, run_dir=run_dir,
            profile_path=profile_path, machines=machines, cockpit_available=cockpit_available,
            gen2_runs=gen2_runs, eff_kaggle_contract=eff_kaggle_contract,
            supports_host_profile=supports_host_profile,
            extra_profile_argv=extra_profile_argv,
        )
        if memory_plan and memory_plan.get("fingerprints"):
            seen_fp_keys = {(fp.get("path"), fp.get("kind", "file")) for fp in fingerprints}
            fingerprints = list(fingerprints)
            for mfp in memory_plan["fingerprints"]:
                fp_key = (mfp.get("path"), mfp.get("kind", "file"))
                if fp_key not in seen_fp_keys:
                    seen_fp_keys.add(fp_key)
                    fingerprints.append(mfp)
        if memory_plan:
            for mw in memory_plan["memory_summary"].get("warnings") or ():
                _add_check(checks, f"memory_warn_{len(checks)}", "记忆继承提示", "warn", str(mw))
            if not ctx_auto_compact:
                _add_check(checks, "context_auto_compact_off", "轮内自动压缩已关闭", "warn", "已关闭原生自动压缩，长上下文可能触发窗口溢出风险，建议配合自动或手动清空对话。")
        elif emit_memory_context_keys and not ctx_auto_compact:
            _add_check(checks, "context_auto_compact_off", "轮内自动压缩已关闭", "warn", "已关闭原生自动压缩，长上下文可能触发窗口溢出风险。")
        checks.extend(build_checks)

        # Authoritative Host `--profile --preflight-only` (legacy compat strictly scoped to Kaggle in-place resume)
        if supports_host_profile:
            host_pf = self._run_host_preflight(
                target=target, script_path=effective_script_path, launch_profile=launch_profile,
                default_skills=bool(resolved_map.get("default_skills", True)), extra_argv=extra_profile_argv,
                merged_bundle=memory_plan.get("merged_bundle") if memory_plan else None,
                wire_profile=wire_profile,
                supports_pool_routing=emit_pool_routing_keys,
            )
            preflight_mode = "host_profile"
        elif bool(caps.get("supports_host_profile")) and is_legacy_kaggle_resume:
            host_pf = self._build_legacy_snapshot_preflight(
                target=target, script_path=effective_script_path, resume_target=resume_target,
                launch_profile=launch_profile, resolved=resolved_map, run_dir=run_dir,
            )
            preflight_mode = "legacy_snapshot_compat"
        else:
            err_msg = (
                f"runner_missing_profile_support: {effective_script_path.name} 不支持统一 --profile/--preflight-only 协议"
                "（legacy 兼容仅限 Kaggle 冻结快照原地续跑，fail-closed 阻断）"
                if bool(caps.get("supports_host_profile")) and not script_supports_profile
                else f"host_profile_unsupported: target {target_id} requires unified --profile/--preflight-only"
            )
            host_pf = _host_pf_error(err_msg)
            preflight_mode = "host_profile"

        host_errors = list(host_pf.get("errors") or ())
        host_warnings = list(host_pf.get("warnings") or ())
        host_caps = host_pf.get("capabilities") if isinstance(host_pf.get("capabilities"), dict) else None
        contract_check = check_host_preflight_contract(
            host_pf,
            line=line,
            requires_pool_routing=bool(emit_pool_routing_keys and pool_routing_doc.get("roles")),
        )
        contract_warnings = list(contract_check.get("warnings") or ())
        contract_errors = list(contract_check.get("errors") or ())
        if (
            contract_check.get("mode") == "versioned"
            and host_caps is not None
            and has_non_default_memory_context
            and (
                not isinstance(host_caps.get("purity_memory_v2"), int)
                or isinstance(host_caps.get("purity_memory_v2"), bool)
                or int(host_caps["purity_memory_v2"]) < 1
            )
        ):
            contract_errors.append("host_capability_unsupported:purity_memory_v2")
        for idx_ce, cerr in enumerate(contract_errors[:5]):
            _add_check(checks, f"host_contract_error_{idx_ce}", "Host 静态契约版本/能力不兼容", "fail", str(cerr))
        for idx_cw, cwarn in enumerate(contract_warnings[:5]):
            _add_check(checks, f"host_contract_warn_{idx_cw}", "Host 静态契约版本告警", "warn", str(cwarn))
        if contract_warnings:
            host_warnings.extend(contract_warnings)
        if contract_errors:
            host_errors.extend(contract_errors)

        if host_pf.get("ok") is True and not host_errors:
            _add_check(checks, "host_preflight", "Host 权威预检 (--preflight-only)" if supports_host_profile else "Legacy 快照兼容预检", "pass", (f"gen2-profile/v1 校验通过 · purity_tag={host_pf.get('purity_tag')} · " f"已挂载只读项 {len(host_pf.get('mounted_readonly_files') or ())} 项"))
        else:
            for idx_e, herr in enumerate(host_errors[:10]):
                _add_check(checks, f"host_preflight_error_{idx_e}", "Host 权威预检阻断项" if supports_host_profile else "兼容预检阻断项", "fail", str(herr))
            if not host_errors:
                _add_check(checks, "host_preflight_error_0", "Host 权威预检阻断项", "fail", "Host 预检返回 ok!=True（fail-closed）")
        for idx_w, hwarn in enumerate(host_warnings[:10]):
            _add_check(checks, f"host_preflight_warn_{idx_w}", "Host 预检告警", "warn", str(hwarn))

        raw_host_purity = str(host_pf.get("purity_tag") or "").strip() or None
        sp_block = launch_profile.get("startpoint") if isinstance(launch_profile.get("startpoint"), dict) else {}
        mem_sources = (
            (launch_profile.get("memory") or {}).get("sources")
            if isinstance(launch_profile.get("memory"), dict)
            else ()
        )
        board_effective_purity, _purity_warns = _compute_purity_tag(
            mode=start_mode,
            tree_enabled=bool(sp_block.get("tree_enabled")),
            tree_path=sp_block.get("tree_path"),
            dev_brief_next_path=sp_block.get("dev_brief_next_path"),
            startpoint_id=sp_block.get("startpoint_id"),
            startpoint_kind=sp_block.get("startpoint_kind"),
            isolate_cache=bool(sp_block.get("isolate_cache")),
            has_memory_sources=bool(mem_sources),
        )
        purity_downgrade_warning: Optional[str] = None
        if raw_host_purity == "greenfield_pure" and board_effective_purity == "custom_hybrid":
            # Old Host (e.g., frozen Darvin wheel) reports pure despite non-empty memory.sources:
            # preserve original host purity_tag AND emit explicit effective downgrade warning.
            purity_tag = raw_host_purity
            effective_purity_tag = board_effective_purity
            purity_downgrade_warning = (
                "旧版 Host 预检报告 purity_tag=greenfield_pure，但已挂载历史 memory.sources，"
                "实际有效纯净度降级为 custom_hybrid（保留旧 Host 原值并告警）"
            )
            host_warnings.append(purity_downgrade_warning)
            _add_check(checks, "legacy_host_purity_downgrade", "旧 Host 纯净度有效降级告警", "warn", purity_downgrade_warning)
        else:
            purity_tag = raw_host_purity or board_effective_purity
            effective_purity_tag = purity_tag

        host_eff_timeouts = host_pf.get("effective_timeouts") if isinstance(host_pf.get("effective_timeouts"), dict) else None
        tb_doc = launch_profile.get("timing_budget") if isinstance(launch_profile.get("timing_budget"), dict) else {}
        effective_timeouts = {
            "score_timeout": int(
                host_eff_timeouts["score_timeout"]
                if (host_eff_timeouts and isinstance(host_eff_timeouts.get("score_timeout"), int) and not isinstance(host_eff_timeouts.get("score_timeout"), bool))
                else tb_doc.get("score_timeout")
            ),
            "delivery_timeout": int(
                host_eff_timeouts["delivery_timeout"]
                if (host_eff_timeouts and isinstance(host_eff_timeouts.get("delivery_timeout"), int) and not isinstance(host_eff_timeouts.get("delivery_timeout"), bool))
                else tb_doc.get("delivery_timeout")
            ),
            "source": "host_preflight" if host_eff_timeouts else "board_contract",
        }
        if host_eff_timeouts:
            for tk in ("score_timeout", "delivery_timeout"):
                if tk in supported:
                    resolved_map[tk] = effective_timeouts[tk]
        opening_md_preview = host_pf.get("opening_md_preview")
        if tree_writeback_auto_downgraded and isinstance(opening_md_preview, str) and opening_md_preview:
            notice_header = (
                "<!-- [BOARD PARALLEL GUARD] 同赛题已有在跑轮次持有 TREE.md 回写："
                "本轮 TREE.md 仅只读挂载，已自动关闭回写（tree_writeback_enabled=false / --no-tree-writeback）。 -->\n\n"
            )
            if "[BOARD PARALLEL GUARD]" not in opening_md_preview:
                opening_md_preview = notice_header + opening_md_preview

        mounted_readonly_files = list(host_pf.get("mounted_readonly_files") or ())
        resolved_policy = host_pf.get("resolved_policy")

        # Main account metadata for UI confirmation modal
        main_account_info = next(
            (a for a in (target.get("account_pool") or ()) if a.get("account") == _KAGGLE_MAIN_ACCOUNT),
            None,
        )

        # Build resolved_list with only genuinely active parameters marked active (and omitted/flagged accurately)
        resolved_list: List[Dict[str, Any]] = []
        diff_from_default: List[Dict[str, Any]] = []
        hidden_active_params: List[Dict[str, Any]] = []

        # Effective defaults for selected startpoint (e.g. Kaggle contract min_free_gib/auth_mode/model)
        eff_defaults = dict(target["defaults"])
        if line == "kaggle":
            eff_defaults["auth_mode"] = startpoint.get("auth_mode") or eff_defaults.get("auth_mode")
            eff_defaults["model"] = startpoint.get("model") or eff_defaults.get("model")
            if startpoint.get("contract_subagent"):
                eff_defaults["subagent_model"] = startpoint["contract_subagent"]
            if is_cpu_dynamic_borrow:
                b_def = _borrow_default_min_free_gib()
                eff_defaults["min_free_gib"] = int(b_def) if b_def.is_integer() else b_def
            elif startpoint.get("min_free_gib") is not None:
                mf = float(startpoint["min_free_gib"])
                eff_defaults["min_free_gib"] = int(mf) if mf.is_integer() else mf

        for meta in _PARAM_SCHEMA_LIST:
            key = meta["key"]
            if key not in supported or key in inactive_keys:
                continue
            default_val = eff_defaults.get(key, meta["default"])
            eff_val = resolved_map[key]
            has_override = key in explicit_keys
            is_changed = eff_val != default_val
            source = "override" if (has_override and is_changed) else "default"
            is_hidden = key not in visible_set
            entry = {
                "key": key,
                "label": meta["label"],
                "group": meta["group"],
                "tier": meta["tier"],
                "value": eff_val,
                "default": default_val,
                "source": source,
                "is_hidden": is_hidden,
                "cli_flag": meta["cli_flag"],
                "unit": meta.get("unit", ""),
            }
            resolved_list.append(entry)
            if source == "override":
                diff_from_default.append(entry)
            if is_hidden:
                hidden_active_params.append(entry)

        hidden_overrides = [x["label"] for x in hidden_active_params if x["source"] == "override"]
        if hidden_overrides:
            _add_check(checks, "hidden_overrides", "隐藏项包含手动覆盖参数", "warn", f"当前表单隐藏但已改写：{', '.join(hidden_overrides)}，请在下方完整参数表核对。")
        elif hidden_active_params:
            _add_check(checks, "hidden_defaults", "隐藏参数按默认值生效", "pass", f"有 {len(hidden_active_params)} 项隐藏参数已按安全默认值纳入运行计划，发车确认表已全量列出。")

        fail_count = sum(1 for c in checks if c["status"] == "fail")
        warn_count = sum(1 for c in checks if c["status"] == "warn")
        can_start = fail_count == 0

        hash_doc = {
            "line": line,
            "target_id": target_id,
            "mode": mode,
            "resolved": {e["key"]: e["value"] for e in resolved_list},
            "argv_masked": argv_masked,
            "purity_tag": purity_tag,
        }
        plan_hash = hashlib.sha256(
            json.dumps(hash_doc, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        plan_id = f"lplan-{uuid.uuid4().hex[:16]}"
        expires_at = round(now + _PLAN_TTL_SECONDS, 3)
        stop_sem = _stop_semantics_for_line(line)

        public_plan = {
            "ok": True, "plan_id": plan_id, "expires_at": expires_at, "attempt_id": attempt_id,
            "unit_name_preview": unit_name, "line": line, "target_id": target_id, "target_name": target["name"],
            "runner_kind": target["runner_kind"], "preflight_mode": preflight_mode, "mode": mode, "plan_hash": plan_hash,
            "run_id_preview": run_id, "run_dir_preview": str(run_dir), "meta_dir_preview": str(meta_dir),
            "profile_path_preview": str(profile_path), "purity_tag": purity_tag,
            "effective_purity_tag": effective_purity_tag,
            "host_purity_tag": raw_host_purity,
            "purity_downgrade_warning": purity_downgrade_warning,
            "effective_timeouts": effective_timeouts,
            "contract_version": contract_check.get("host_contract_version") or contract_check.get("local_contract_version"),
            "contract_warnings": contract_warnings,
            "capabilities_source": eff_runner_caps.get("source"),
            "host_capabilities": dict(host_caps) if host_caps is not None else None,
            "opening_md_preview": opening_md_preview, "mounted_readonly_files": mounted_readonly_files,
            "resolved_policy": _redact_secrets(resolved_policy) if resolved_policy is not None else None,
            "launch_profile_preview": _strip_private_profile_keys(launch_profile),
            "pool_routing_summary": {
                "personal_reserve_credits": pool_routing_doc["personal_reserve_credits"],
                "quota_cache_ttl_sec": pool_routing_doc["quota_cache_ttl_sec"],
                "monthly_daily_pacing_enabled": pool_routing_doc["monthly_daily_pacing_enabled"],
                "monthly_daily_pacing_multiplier": pool_routing_doc["monthly_daily_pacing_multiplier"],
                "monthly_sprint_days": pool_routing_doc["monthly_sprint_days"],
                "roles": pool_routing_summary_rows,
            },
            "warnings": host_warnings, "errors": host_errors,
            "memory_summary": (
                host_pf.get("memory_summary")
                if isinstance(host_pf.get("memory_summary"), dict)
                else (memory_plan["memory_summary"] if memory_plan else None)
            ),
            "context": (
                host_pf.get("context")
                if isinstance(host_pf.get("context"), dict)
                else launch_profile.get("context")
            ),
            "can_context_reset": bool(host_pf.get("can_context_reset", False)),
            "post_run_executor": "board_exec_stop_post_hook",
            "active_same_competition_runs": active_same_runs,
            "tree_writeback_auto_downgraded": tree_writeback_auto_downgraded,
            "tree_writeback_downgrade_reason": tree_writeback_downgrade_reason,
            "includes_main_account": includes_main_account,
            "requires_main_account_ack": bool(includes_main_account and not main_ack),
            "main_account_info": main_account_info, "post_run": dict(launch_profile["post_run"]),
            "stop_mode": stop_sem["stop_mode"], "stop_signal": stop_sem["stop_signal"],
            "stop_mode_label": stop_sem["stop_mode_label"], "stop_mode_detail": stop_sem["stop_mode_detail"],
            "can_start": can_start,
            "summary": {"pass": sum(1 for c in checks if c["status"] == "pass"), "warn": warn_count, "fail": fail_count},
            "checks": checks, "resolved_params": resolved_list,
            "diff_from_default": diff_from_default, "hidden_active_params": hidden_active_params,
            "command_preview": {
                "argv": argv_masked, "shell_preview": " ".join(shlex.quote(a) for a in argv_masked), "workdir": str(target["workdir"]),
            },
        }

        tree_src = launch_profile["startpoint"].get("tree_path")
        resolved_tree_path_norm = str(Path(str(tree_src)).resolve()) if tree_src else None
        tree_writeback_reserved = bool(launch_profile["startpoint"].get("tree_writeback_enabled"))
        tree_source_check = (eff_kaggle_contract.get("tree_res") or {}).get("validation_spec") if line == "kaggle" else (target.get("tree_next_meta") or {}).get("validation_spec")
        snap_dir_exec: Optional[str] = None
        snap_script_exec: Optional[str] = None
        if line == "kaggle" and start_mode == "resume" and resume_target is not None and resume_target.get("snapshot_script"):
            snap_dir_exec = str(resume_target.get("snapshot_dir") or Path(str(resume_target["snapshot_script"])).resolve().parent.parent)
            snap_script_exec = str(resume_target["snapshot_script"])

        plan_record = {
            "plan_id": plan_id, "plan_hash": plan_hash, "created_at": round(now, 3), "expires_at": expires_at,
            "consumed": False, "consumed_at": None, "can_start": can_start, "warn_count": warn_count, "public_plan": public_plan,
            "exec": {
                "argv_real": argv_real, "launch_profile": wire_profile, "wire_profile_frozen": True, "profile_path": str(profile_path),
                "supports_host_profile": supports_host_profile, "capabilities_source": eff_runner_caps.get("source"),
                "python_path": str(target["python_path"]),
                "workdir": snap_dir_exec or str(target["workdir"]), "snapshot_dir": snap_dir_exec, "snapshot_script": snap_script_exec,
                "run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir), "attempt_id": attempt_id,
                "unit_name": unit_name, "line": line, "target_id": target_id, "target_slug": str(target["slug"]),
                "target_name": target["name"], "runner_kind": target["runner_kind"], "mode": mode,
                "start_mode": start_mode, "purity_tag": purity_tag,
                "resume_run_id": resume_target["run_id"] if resume_target else None,
                "includes_main_account": includes_main_account, "submission_accounts": list(sub_accounts) if sub_enabled else [],
                "allow_main_account_explicit_ack": main_ack, "tree_path": resolved_tree_path_norm,
                "tree_source_check": tree_source_check, "tree_writeback_reserved": tree_writeback_reserved,
                "tree_writeback_auto_downgraded": tree_writeback_auto_downgraded, "post_run": dict(launch_profile["post_run"]),
                "stop_mode": stop_sem["stop_mode"], "stop_signal": stop_sem["stop_signal"],
                "input_fingerprints": fingerprints,
                "prior_u_local_dirs": list(memory_plan["prior_u_local_dirs"]) if memory_plan else [],
                "prior_sources": (
                    [
                        {
                            "source_id": str(entry.get("source_id") or ""),
                            "parts": list(entry.get("parts") or ()),
                            "u_local_dir": self._resolve_prior_source_u_local_dir(bnd, target),
                        }
                        for entry, bnd in zip(
                            (memory_plan.get("memory") or {}).get("sources") or (),
                            memory_plan.get("memory_bindings") or (),
                        )
                    ]
                    if memory_plan is not None
                    else None
                ),
                "merged_bundle": memory_plan.get("merged_bundle") if memory_plan else None,
                "frozen_memory_manifest_path": (
                    str((meta_dir / "merged_memory" / "MEMORY_MERGE_MANIFEST.json").resolve())
                    if (memory_plan and memory_plan.get("merged_bundle") is not None)
                    else None
                ),
                "explicit_prior_mode": bool(memory_plan is not None or emit_memory_context_keys),
                "explicit_memory_mode": bool(memory_plan is not None or emit_memory_context_keys),
            },
        }
        return plan_record, None, 200

    def _resolve_prior_source_u_local_dir(self, bnd: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
        """Resolve authoritative `<run_dir>/u-local` root for ANY run-backed binding (tree, brief, materials, delivery)."""
        if not isinstance(bnd, dict):
            return None
        for key in ("tree_path", "brief_path"):
            raw = bnd.get(key)
            if raw:
                u_root = u_local_root_for_artifact(Path(str(raw)))
                if u_root is not None:
                    try:
                        return str(u_root.resolve())
                    except OSError:
                        return None
        for mat in (bnd.get("materials") or ()):
            if isinstance(mat, dict) and mat.get("path"):
                u_root = u_local_root_for_artifact(Path(str(mat["path"])))
                if u_root is not None:
                    try:
                        return str(u_root.resolve())
                    except OSError:
                        return None
        rid = str(bnd.get("run_id") or "").strip()
        if not rid or "/" in rid or "\\" in rid or ".." in rid or rid.startswith("."):
            return None
        out_root = Path(str(target["output_root"])) if target.get("output_root") else (
            self.darvin_output_root if target.get("line") == "darvin" else self.kaggle_output_root
        )
        cand_u = _safe_resolve_under(out_root / rid / "u-local", [out_root], expect="dir")
        if cand_u is not None:
            return str(cand_u)
        run_json_p = self.gen2_state_dir / rid / "RUN.json"
        if run_json_p.is_file() and not run_json_p.is_symlink():
            rdoc = _read_json_safe(run_json_p)
            if isinstance(rdoc, dict) and isinstance(rdoc.get("run_path"), str) and rdoc["run_path"].strip():
                cand_u2 = _safe_resolve_under(Path(rdoc["run_path"]) / "u-local", [out_root], expect="dir")
                if cand_u2 is not None:
                    return str(cand_u2)
        return None

    def _build_gen2_profile(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        profile_id: str,
        tree_writeback_auto_downgraded: bool = False,
        eff_kaggle_contract: Optional[Dict[str, Any]] = None,
        emit_dynamic_borrow_keys: Optional[bool] = None,
        emit_dynamic_borrow_concurrency: Optional[bool] = None,
        emit_memory_context_keys: bool = False,
        emit_pool_routing_keys: bool = False,
        pool_routing_doc: Optional[Dict[str, Any]] = None,
        memory_plan: Optional[Dict[str, Any]] = None,
        meta_dir: Optional[Path] = None,
        effective_timeouts: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Build a schema-exact gen2-profile/v1 JSON document aligned with Phase 1 Host parsers."""
        line = target["line"]
        host_line = "kaggle-live" if line == "kaggle" else "darvin"
        start_mode = str(resolved.get("start_mode") or "warm")
        sp_kind = str(startpoint.get("startpoint_kind") or "history_carryover")

        tree_enabled = bool(resolved.get("tree_enabled", False))
        if line == "kaggle":
            kt_p = ((eff_kaggle_contract or {}).get("tree_res") or {}).get("path")
            tree_path_str = str(kt_p) if (tree_enabled and kt_p is not None) else None
            tree_writeback_enabled = bool(resolved.get("tree_writeback_enabled", False) and not tree_writeback_auto_downgraded)
        else:
            raw_tree = resume_target.get("original_tree_path") if (start_mode == "resume" and resume_target is not None and resume_target.get("original_tree_path")) else target.get("tree_path")
            tree_path_str = str(Path(str(raw_tree)).resolve()) if (tree_enabled and raw_tree and Path(str(raw_tree)).is_file()) else None
            tree_writeback_enabled = bool(resolved.get("tree_writeback_enabled", False) and not tree_writeback_auto_downgraded)

        brief_next_str: Optional[str] = None
        if brief_obj is not None and Path(brief_obj["path"]).name == "DEV_BRIEF_NEXT.md":
            brief_next_str = str(Path(brief_obj["path"]).resolve())

        isolate_cache = bool(resolved.get("isolate_cache", start_mode == "greenfield"))
        resume_run_dir_str = (
            str(Path(resume_target["run_dir"]).resolve())
            if (start_mode == "resume" and resume_target is not None and resume_target.get("run_dir"))
            else None
        )

        # Target block (unified validated contract triplet shared with checks, fingerprints & legacy argv)
        if line == "kaggle":
            ekc = eff_kaggle_contract or {}
            contract_p = ekc.get("contract_p") if ekc else Path(str(resume_target["original_contract_path"] if (start_mode == "resume" and resume_target and resume_target.get("original_contract_path")) else startpoint["contract_path"]))
            plat_p = ekc.get("plat_p") if ekc else Path(str(resume_target.get("original_platform_config_path") or startpoint["platform_config_path"]) if (start_mode == "resume" and resume_target and resume_target.get("original_contract_path")) else startpoint["platform_config_path"])
            rules_p = ekc.get("rules_p") if ekc else Path(str(resume_target.get("original_rules_path") or startpoint["rules_path"]) if (start_mode == "resume" and resume_target and resume_target.get("original_contract_path")) else startpoint["rules_path"])
            contract_doc = ekc.get("contract_doc") if ekc else (_read_json_safe(contract_p) if (contract_p and contract_p.is_file()) else {})
            target_block: Dict[str, Any] = {
                "competition_or_board": str(target["slug"]),
                "contract_path": str(contract_p) if (contract_p and contract_p.is_file()) else None,
                "platform_config_path": str(plat_p) if (plat_p and plat_p.is_file()) else None,
                "rules_path": str(rules_p) if (rules_p and rules_p.is_file()) else None,
                "task": "kaggle",
                "mode": "live",
                "competition_deadline_utc": str((contract_doc or {}).get("submission_deadline") or target.get("competition_deadline_utc") or "") or None,
                "final_slots": int(resolved.get("final_slots") or 2),
            }
            contract_pi_api = str((contract_doc or {}).get("pi_api") or startpoint.get("pi_api") or "openai-responses")
        else:
            target_block = {
                "competition_or_board": str(target["slug"]),
                "dev_dir": str(target["dev_dir"]) if target.get("dev_dir") else None,
                "truth_path": str(target["truth_path"]) if target.get("truth_path") else None,
                "lock_file": str(target["lock_file"]) if target.get("lock_file") else None,
            }
            rk_cur = str(target.get("runner_kind") or "")
            if rk_cur in ("darvin_ppt322_gen2", "darvin_word_delivery_gen2"):
                office_receipt = (target.get("image_receipts") or {}).get("office")
                if office_receipt and office_receipt.get("image_id"):
                    target_block["expected_image_id"] = str(office_receipt["image_id"])
            if rk_cur == "darvin_ppt322_gen2" and startpoint.get("baseline_manifest"):
                target_block["baseline_manifest"] = str(startpoint["baseline_manifest"])
            contract_pi_api = "openai-responses"

        # Resources block
        supports_dynamic_borrow = bool((target.get("capabilities") or {}).get("supports_dynamic_gpu_borrow", False))
        borrow_mode = str(resolved.get("gpu_borrow_mode") or "dedicated") if supports_dynamic_borrow else "dedicated"
        borrow_allow_idle = bool(resolved.get("gpu_borrow_allow_idle_serving", False)) if supports_dynamic_borrow else False
        is_cpu_dynamic_borrow = supports_dynamic_borrow and borrow_mode == "cpu_dynamic_borrow"
        borrow_max_conc = (
            int(resolved.get("gpu_borrow_max_concurrent_jobs") or 1)
            if is_cpu_dynamic_borrow
            else 1
        )
        if is_cpu_dynamic_borrow:
            gpu_enabled_val = False
            gpu_indices_list = None
            gpus_cnt = 0
        else:
            idx_raw = str(resolved.get("gpu_indices") or "").strip()
            gpu_indices_list = [int(x) for x in idx_raw.split(",") if x.strip()] if idx_raw else None
            gpu_enabled_val = bool(resolved.get("gpu_enabled", line == "kaggle"))
            gpus_cnt = int(resolved.get("gpus") or (len(gpu_indices_list) if gpu_indices_list else 1))
        img_prof = str(resolved.get("image_profile") or "full")
        # gen2-profile/v1 validates image_profile in ("full", "vllm"); office wrappers store image tag in resources.image
        profile_img_prof = img_prof if img_prof in ("full", "vllm") else "full"
        receipt = (target.get("image_receipts") or {}).get(img_prof)
        image_manifest_str = (
            str(receipt["receipt_path"])
            if (line == "kaggle" and receipt and receipt.get("receipt_path") and Path(receipt["receipt_path"]).is_file())
            else None
        )
        fs_raw = str(resolved.get("frozen_snapshot") or "auto")
        frozen_snap_val: Optional[bool] = True if fs_raw == "on" else (False if fs_raw == "off" else None)

        image_val = (
            str(receipt["tag"])
            if (receipt and receipt.get("tag") and img_prof == "office")
            else ("gen2-dev:office" if img_prof == "office" else None)
        )
        worker_val = str(resolved.get("worker") or (target.get("capabilities") or {}).get("fixed_worker") or "auto")
        default_min_free = _borrow_default_min_free_gib() if is_cpu_dynamic_borrow else 16.0
        resources_block: Dict[str, Any] = {
            "worker": worker_val,
            "gpu_enabled": gpu_enabled_val,
            "gpus": gpus_cnt,
            "gpu_indices": gpu_indices_list,
            "min_free_gib": float(resolved.get("min_free_gib") if resolved.get("min_free_gib") is not None else default_min_free),
            "cpus": int(resolved.get("cpus") or (16 if line == "kaggle" else 4)),
            "memory_gib": int(resolved.get("memory_gib") or (64 if line == "kaggle" else 16)),
            "shm_gib": int(resolved.get("shm_gib") or (16 if line == "kaggle" else 4)),
            "pids": int(resolved.get("pids") or (1024 if line == "kaggle" else 512)),
            "image_profile": profile_img_prof,
            "image": image_val,
            "image_manifest": image_manifest_str,
            "frozen_snapshot": frozen_snap_val if line == "kaggle" else None,
        }
        emit_borrow = supports_dynamic_borrow if emit_dynamic_borrow_keys is None else bool(emit_dynamic_borrow_keys)
        emit_borrow_conc = emit_borrow if emit_dynamic_borrow_concurrency is None else (emit_borrow and bool(emit_dynamic_borrow_concurrency))
        if emit_borrow:
            resources_block["gpu_borrow_mode"] = borrow_mode
            resources_block["gpu_borrow_allow_idle_serving"] = borrow_allow_idle
            if emit_borrow_conc:
                resources_block["gpu_borrow_max_concurrent_jobs"] = borrow_max_conc
        if line == "darvin":
            resources_block["default_skills"] = bool(resolved.get("default_skills", True))

        # Timing & budget block
        sub_enabled_flag = bool(resolved.get("subagent_enabled", False))
        sub_route_mode_val = str(resolved.get("subagent_route_mode") or "").strip()
        sub_upstream = str(resolved.get("subagent_upstream") or ("gateway" if line == "kaggle" else "inherit"))
        if emit_pool_routing_keys and sub_enabled_flag and sub_route_mode_val == ROUTE_SUBSCRIPTION_ONLY:
            sub_upstream = "subscription"
        elif emit_pool_routing_keys and sub_enabled_flag and sub_route_mode_val in (ROUTE_PERSONAL_THEN_RSI, ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_PERSONAL_ONLY):
            sub_upstream = "pool_routing"
        elif line == "darvin" and sub_enabled_flag:
            sub_upstream = "gateway"
        eff_tmo = (
            effective_timeouts
            if isinstance(effective_timeouts, dict) and "score_timeout" in effective_timeouts and "delivery_timeout" in effective_timeouts
            else _resolve_task_timeouts(
                target["slug"],
                line,
                task_defaults=_startpoint_timeout_defaults(target, startpoint, line),
                explicit_overrides={
                    k: resolved[k]
                    for k in ("score_timeout", "delivery_timeout")
                    if k in resolved and resolved[k] is not None
                },
            )
        )
        timing_budget_block: Dict[str, Any] = {
            "seconds": int(resolved.get("seconds") or 3600),
            "seal_buffer": int(resolved.get("seal_buffer") or 300),
            "early_finish": str(resolved.get("early_finish") or "deny"),
            "score_timeout": eff_tmo["score_timeout"],
            "delivery_timeout": eff_tmo["delivery_timeout"],
            "eval_concurrency": int(resolved.get("eval_concurrency") or 1),
            "crash_limit": int(resolved.get("crash_limit") if resolved.get("crash_limit") is not None else (2 if line == "kaggle" else 1)),
            "max_cost_usd": str(resolved["max_cost_usd"]) if resolved.get("max_cost_usd") is not None else None,
            "subagent_max_cost_usd": (
                float(resolved["subagent_max_cost_usd"])
                if (sub_enabled_flag and (line == "darvin" or sub_upstream in ("gateway", "pool_routing")) and resolved.get("subagent_max_cost_usd") is not None)
                else None
            ),
            "max_requests": int(resolved["max_requests"]) if resolved.get("max_requests") is not None else None,
        }

        # Model routing block
        auth_mode = str(resolved.get("auth_mode") or (target.get("capabilities") or {}).get("auth_mode_locked") or "gateway")
        gw_prof_id = str(resolved.get("gateway_profile") or "")
        gw_env_path = str(env_profiles[gw_prof_id]["path"]) if gw_prof_id in env_profiles else None
        quota_policy = str(resolved.get("quota_policy") or "pause")
        sub_gw_prof_id = str(resolved.get("subagent_gateway_profile") or "")
        sub_gw_env_path = (
            str(env_profiles[sub_gw_prof_id]["path"])
            if (
                sub_enabled_flag
                and (sub_upstream in ("gateway", "pool_routing") or line == "darvin")
                and sub_gw_prof_id in env_profiles
                and env_profiles[sub_gw_prof_id].get("has_model_gateway")
            )
            else None
        )
        vis_raw = str(resolved.get("vision") or "auto")
        vis_bool: Optional[bool] = True if vis_raw == "on" else (False if vis_raw == "off" else None)

        model_routing_block: Dict[str, Any] = {
            "auth_mode": auth_mode,
            "model": str(resolved.get("model") or target["defaults"].get("model") or "gpt-6.2-astra"),
            "pi_api": contract_pi_api,
            "thinking": str(resolved.get("thinking") or ("high" if line == "kaggle" else "medium")),
            "gateway_env_file": gw_env_path if auth_mode == "gateway" else None,
            "auth_header": "bearer",
            "fallback_gateway_env": gw_env_path if (auth_mode == "subscription" and quota_policy == "fallback_gateway") else None,
            "subagent_enabled": sub_enabled_flag,
            "subagent_model": str(resolved.get("subagent_model") or "") or None if sub_enabled_flag else None,
            "subagent_upstream": sub_upstream if sub_enabled_flag else "inherit",
            "subagent_gateway_env": sub_gw_env_path,
            "subagent_thinking": str(resolved.get("subagent_thinking") or "") or None if sub_enabled_flag else None,
            "quota_policy": quota_policy,
            "quota_limit": float(resolved.get("quota_limit") if resolved.get("quota_limit") is not None else 0.0),
            "vision": vis_bool,
        }

        # Network & Research (L1 / L2 / L3 / fetch / paper) — unified v0.1.2 across Kaggle & Darvin!
        l1_enabled = bool(resolved.get("l1_search_enabled", False))
        l1_max_calls = int(resolved.get("l1_max_calls_per_run", _PARAM_BY_KEY["l1_max_calls_per_run"]["default"]))
        sp_search_id = str(resolved.get("search_profile") or "none")
        search_env_path = str(env_profiles[sp_search_id]["path"]) if (sp_search_id != "none" and sp_search_id in env_profiles) else None

        l2_enabled = bool(resolved.get("l2_egress_enabled", False))
        l2_allow_public = bool(resolved.get("l2_allow_public", False)) if l2_enabled else False
        l2_proxy_url = str(resolved.get("l2_proxy_url") or "").strip() or None
        l2_domains = _parse_domain_list(resolved.get("l2_allowed_domains") or "")

        l3_raw_enabled = bool(resolved.get("enable_dr", False))
        l3_max_run = int(resolved.get("dr_max_per_run", _PARAM_BY_KEY["dr_max_per_run"]["default"]))
        l3_enabled = bool(l3_raw_enabled and l3_max_run > 0)
        l3_max_day = int(resolved.get("dr_max_per_day") or 50)
        l3_timeout = float(resolved.get("dr_timeout") or 2400.0)
        l3_min_rem = float(resolved.get("dr_min_remaining") if resolved.get("dr_min_remaining") is not None else 600.0)
        fetch_enabled = bool(resolved.get("fetch_enabled", l1_enabled))
        paper_enabled = bool(resolved.get("paper_enabled", l1_enabled))

        network_research_block: Dict[str, Any] = {
            "l1_search": {"enabled": l1_enabled, "max_calls_per_run": l1_max_calls if l1_enabled else 0, "search_env_file": search_env_path},
            "l2_egress": {"enabled": l2_enabled, "allow_public": l2_allow_public, "proxy_url": l2_proxy_url, "allowed_domains": l2_domains, "blocked_domains": [], "ports": [80, 443]},
            "l3_dr": {
                "enabled": l3_enabled,
                "default_provider": resolved.get("dr_default_provider", _PARAM_BY_KEY["dr_default_provider"]["default"]),
                "allowed_providers": list(resolved.get("dr_allowed_providers", _PARAM_BY_KEY["dr_allowed_providers"]["default"])),
                "allow_follow_up": bool(resolved.get("dr_allow_follow_up", True)),
                "max_per_run": l3_max_run if l3_enabled else 0, "max_per_day": l3_max_day,
                "timeout_sec": l3_timeout, "min_remaining_sec": l3_min_rem,
                "health_url": self.dr_health_url, "web_research_bin": str(self.web_research_bin),
            },
            "fetch": {"enabled": fetch_enabled}, "paper": {"enabled": paper_enabled},
        }
        alt_model = str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip()
        eff_reserve_credits = int(resolved.get("personal_reserve_credits") if resolved.get("personal_reserve_credits") is not None else DEFAULT_PERSONAL_RESERVE_CREDITS)
        alt_worker_block: Optional[Dict[str, Any]] = {
            "enabled": bool(resolved.get("alt_worker_enabled", True)), "name": "alt-worker",
            "caller_scope": "director_only", "upstream": "gateway", "origin": "http://127.0.0.1:8789",
            "endpoint": "/v1/messages", "pi_api": "anthropic-messages", "auth_header": "x-api-key",
            "key_file": "~/.config/phanthy-local-api/api-key", "model": alt_model,
            "accepted_upstream_models": [alt_model],
            "max_calls_per_run": int(resolved.get("alt_worker_max_calls", _PARAM_BY_KEY["alt_worker_max_calls"]["default"])),
            "max_concurrent_calls": 1, "min_remaining_total_credits": eff_reserve_credits,
            "quota_probe_url": "http://127.0.0.1:8789/v1/quota",
        }
        if line == "kaggle":
            sub_enabled = bool(resolved.get("enable_platform", False))
            sub_accounts = list(resolved.get("submission_accounts") or ()) if sub_enabled else []
            sub_ack = bool(resolved.get("allow_main_account_explicit_ack", False))
        else:
            sub_enabled, sub_accounts, sub_ack = False, [], False
        submission_block: Dict[str, Any] = {"enabled": sub_enabled and bool(sub_accounts), "accounts": sub_accounts, "allow_main_account_explicit_ack": sub_ack}
        if line == "kaggle" and resolved.get("disable_test_account_final"):
            submission_block["allow_test_account_final"] = False
        post_run_block: Dict[str, Any] = {
            "auto_u_local": bool(resolved.get("post_run_auto_u_local", True)),
            "update_tree_if_uncontested": bool(tree_writeback_enabled and not tree_writeback_auto_downgraded),
            "notify_on_complete": bool(resolved.get("post_run_notify", True)),
        }
        if emit_memory_context_keys:
            post_run_block["save_assets"] = bool(
                resolved.get("post_run_save_assets", True) and post_run_block["auto_u_local"]
            )
        if memory_plan is not None:
            brief_next_str = str(memory_plan["effective_brief_path"]) if memory_plan.get("effective_brief_path") else None
            if memory_plan.get("ordered_trees"):
                tree_enabled = True
                if len(memory_plan["ordered_trees"]) == 1:
                    tree_path_str = str(memory_plan["ordered_trees"][0]["path"])
                elif meta_dir is not None:
                    tree_path_str = str((meta_dir / "merged_memory" / "TREE.md").resolve())
            else:
                tree_enabled = False
                tree_path_str = None
        sp_path_val = str(startpoint["startpoint_path"]) if startpoint.get("startpoint_path") else None
        startpoint_block: Dict[str, Any] = {
            "mode": start_mode, "startpoint_id": str(startpoint["id"]), "startpoint_path": sp_path_val,
            "startpoint_kind": sp_kind, "resume_run_dir": resume_run_dir_str, "tree_enabled": tree_enabled,
            "tree_path": tree_path_str, "tree_writeback_enabled": tree_writeback_enabled,
            "dev_brief_next_path": brief_next_str, "isolate_cache": isolate_cache,
        }
        if line == "kaggle" and startpoint.get("public_data_allowlist") is not None:
            startpoint_block["public_data_allowlist"] = list(startpoint["public_data_allowlist"])
        rk_sp = str(target.get("runner_kind") or "")
        if rk_sp == "darvin_word_delivery_gen2":
            if startpoint.get("expected_sha256"):
                startpoint_block["expected_candidate_sha256"] = str(startpoint["expected_sha256"])
            if startpoint.get("receipt_path"):
                startpoint_block["startpoint_receipt_path"] = str(startpoint["receipt_path"])
        elif rk_sp == "darvin_ppt322_gen2":
            if startpoint.get("baseline_manifest"):
                startpoint_block["baseline_manifest"] = str(startpoint["baseline_manifest"])
            if start_mode == "resume" and resume_target is not None:
                startpoint_block["resume_from_run_id"] = str(resume_target["run_id"])
                startpoint_block["resume_from_run_dir"] = str(resume_target["run_dir"])
                startpoint_block["resume_from_private_dir"] = str(resume_target["private_dir"])
                if resume_target.get("session_id"):
                    startpoint_block["resume_session_id"] = str(resume_target["session_id"])

        profile_doc: Dict[str, Any] = {
            "schema_version": _PROFILE_SCHEMA_VERSION, "line": host_line, "profile_id": profile_id,
            "run_id": run_id, "run_dir": str(run_dir), "state_root": str(self.gen2_state_dir),
            "target": target_block, "startpoint": startpoint_block, "resources": resources_block,
            "timing_budget": timing_budget_block, "model_routing": model_routing_block,
            "network_research": network_research_block, "network": network_research_block,
            "submission": submission_block, "post_run": post_run_block,
        }
        if alt_worker_block is not None:
            profile_doc["alt_worker"] = alt_worker_block
        if emit_pool_routing_keys and isinstance(pool_routing_doc, dict) and pool_routing_doc.get("roles"):
            profile_doc["pool_routing"] = pool_routing_doc
        if line == "kaggle":
            profile_doc["batch_llm"] = {
                "enabled": bool(resolved.get("batch_llm_enabled")),
                "endpoint_url": resolved["batch_llm_endpoint"], "model": resolved["batch_llm_model"], "api_key_file": "",
                "max_requests_per_run": int(resolved["batch_llm_max_requests"]), "max_tokens_per_run": 2000000,
                "max_cost_usd": float(resolved["batch_llm_max_cost_usd"]), "max_concurrency": 4, "timeout_sec": 120,
            }
            profile_doc["asset_controls"] = {
                "automatic_enabled": bool(resolved.get("asset_policy") and resolved["asset_auto_enabled"]),
                "allow_remote_fetch": bool(resolved.get("asset_policy") and resolved["asset_auto_enabled"] and resolved["asset_allow_remote_fetch"]),
            }
            if resolved.get("asset_policy"):
                profile_doc["asset_policy"] = resolved["asset_policy"]
        if emit_memory_context_keys:
            attach_memory_context_to_profile(
                profile_doc, start_mode=start_mode, resume_target=resume_target,
                resolved=resolved, memory_plan=memory_plan, meta_dir=meta_dir,
            )
        return profile_doc

    @staticmethod
    def _script_supports_profile_flag(script_path: Path) -> bool:
        """Legacy compatibility helper delegating to isolated legacy capability probe."""
        return bool(_probe_legacy_runner_capabilities(script_path)["supports_host_profile"])

    def _build_legacy_snapshot_preflight(
        self,
        *,
        target: Dict[str, Any],
        script_path: Path,
        resume_target: Optional[Dict[str, Any]],
        launch_profile: Dict[str, Any],
        resolved: Dict[str, Any],
        run_dir: Path,
    ) -> Dict[str, Any]:
        """Compatibility preflight strictly for resuming pre-`--profile` frozen Kaggle host snapshots."""
        errors: List[str] = []
        warnings: List[str] = [
            f"frozen snapshot {script_path.name} predates --profile/--preflight-only; "
            "falling back to legacy CLI --resume launch compatibility mode"
        ]
        script_text = ""
        if not script_path.is_file():
            errors.append(f"legacy snapshot script missing: {script_path}")
        else:
            try:
                script_text = script_path.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                errors.append(f"legacy snapshot script unreadable: {exc}")
        # Fail-closed on unsupported dangerous combinations in pre-`--profile` snapshots
        if launch_profile.get("asset_policy") or launch_profile["submission"].get("allow_test_account_final") is False:
            errors.append("legacy_snapshot_unsupported_profile_policy: 旧快照无法应用统一 Profile 的资产策略或 FINAL 提交覆写。")
        dr_eff = bool(resolved.get("enable_dr")) and int(resolved.get("dr_max_per_run") or 0) > 0
        if dr_eff and "--dr-default-provider" not in script_text:
            errors.append("legacy_snapshot_unsupported_dr_provider: 旧冻结快照缺少 --dr-default-provider（无法锁定单通道 chatgpt，会回退默认 auto），请关闭 DR 后再续跑。")
        if bool(resolved.get("l2_egress_enabled")) and "--egress-allow-public" not in script_text:
            errors.append("legacy_snapshot_unsupported_l2_egress: 旧冻结快照缺少 --egress-allow-public/--egress-proxy-url，禁止在旧快照续跑中启用 L2 Egress。")
        if bool(resolved.get("alt_worker_enabled")) and "--alt-worker" not in script_text:
            errors.append("legacy_snapshot_unsupported_alt_worker: 旧冻结快照缺少 --alt-worker 支持，请关闭 alt_worker。")
        if (str(resolved.get("gpu_borrow_mode") or "dedicated") == "cpu_dynamic_borrow" or bool(resolved.get("gpu_borrow_allow_idle_serving"))) and "--gpu-borrow-mode" not in script_text:
            errors.append("legacy_snapshot_unsupported_gpu_borrow: 旧冻结快照缺少 --gpu-borrow-mode / 动态借卡支持，请切回整卡独占模式。")
        if int(resolved.get("gpu_borrow_max_concurrent_jobs") or 1) > 1 and "--gpu-borrow-max-concurrent-jobs" not in script_text:
            errors.append("legacy_snapshot_unsupported_gpu_borrow_max_concurrent_jobs: 旧冻结快照缺少 --gpu-borrow-max-concurrent-jobs 支持，请保持默认并发 1。")
        if resolved.get("subagent_enabled") and str(resolved.get("subagent_upstream") or "gateway") == "gateway":
            if str(resolved.get("subagent_model") or "").strip() == str(resolved.get("model") or "").strip():
                errors.append("subagent_model_conflict: subagent_upstream=gateway 时副手模型不能与主控模型相同。")
        if bool(resolved.get("alt_worker_enabled")) and resolved.get("subagent_enabled"):
            if str(resolved.get("subagent_model") or "").strip() == str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip():
                errors.append("alt_worker_subagent_model_conflict: 普通副手模型不能与 director_only alt-worker 模型相同。")
        opening_preview: Optional[str] = None
        opening_file = run_dir / "public-config" / "OPENING.md"
        if opening_file.is_file():
            try:
                opening_preview = opening_file.read_text(encoding="utf-8", errors="replace")[:20000]
            except OSError:
                opening_preview = None
        mounted: List[Dict[str, str]] = [
            {"container_path": "/inputs/gen2/OPENING.md", "host_path": str(opening_file), "kind": "opening"},
        ]
        lp_doc = _read_json_safe(Path(str(resume_target["launch_policy_path"]))) if (resume_target and resume_target.get("launch_policy_path")) else None
        if isinstance(lp_doc, dict) and isinstance(lp_doc.get("readonly_mounts"), dict):
            for key, src in sorted(lp_doc["readonly_mounts"].items()):
                mounted.append({"container_path": f"/inputs/{key}", "host_path": str(src), "kind": "public_data"})
        return {
            "ok": not errors, "errors": errors, "warnings": warnings,
            "schema_version": "gen2-launch-policy/v1", "line": target["line"], "purity_tag": "resume",
            "resolved_policy": _redact_secrets(lp_doc) if isinstance(lp_doc, dict) else None,
            "mounted_readonly_files": mounted, "opening_md_preview": opening_preview,
        }

    def _build_command_and_checks(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        profile_path: Optional[Path] = None,
        machines: Sequence[Dict[str, Any]],
        cockpit_available: bool,
        gen2_runs: Sequence[Dict[str, Any]],
        eff_kaggle_contract: Optional[Dict[str, Any]] = None,
        supports_host_profile: Optional[bool] = None,
        extra_profile_argv: Optional[Sequence[str]] = None,
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
        checks: List[Dict[str, Any]] = []
        fingerprints: List[Dict[str, Any]] = []
        seen_fp_paths: set[str] = set()

        def track_fp(p: Optional[Path]) -> None:
            if p is None:
                return
            fp = _file_fingerprint(p)
            if fp is not None:
                if fp["path"] not in seen_fp_paths:
                    seen_fp_paths.add(fp["path"])
                    fingerprints.append(fp)
                return
            if p.exists() or p.is_symlink():
                _add_check(
                    checks,
                    "input_fingerprint_failed",
                    "输入材料指纹校验",
                    "fail",
                    f"无法为已入选输入采集完整指纹（可能权限不足、含符号链接或读取失败）：{p.name}",
                )

        line = target["line"]
        rk = target["runner_kind"]
        py_path = Path(target["python_path"])
        is_kaggle_snap_resume = (
            line == "kaggle"
            and resolved.get("start_mode") == "resume"
            and resume_target is not None
            and bool(resume_target.get("snapshot_script"))
        )
        script_path = Path(str(resume_target["snapshot_script"])) if is_kaggle_snap_resume else Path(target["script_path"])

        # 1-3. Python >= 3.12 venv, systemd --user D-Bus, runner script
        py_probe = self._probe_python(py_path)
        _add_check(checks, "venv_python", "Python 3.12+ 真实 venv 解释器", "pass" if py_probe["ok"] else "fail", (f"{py_path} (Python {py_probe['version']}, venv=OK, file_digest=OK)" if py_probe["ok"] else f"{py_path} 不满足要求 ({py_probe.get('error') or 'unknown'})"))
        sd_health = self._probe_systemd_user()
        _add_check(checks, "systemd_user_dbus", "systemd --user D-Bus 可达性", "pass" if sd_health.get("ok") else "fail", (f"systemd --user 状态: {sd_health.get('state')}" if sd_health.get("ok") else f"systemd --user 不可用 ({sd_health.get('error') or sd_health.get('state')})"))
        _add_check(checks, "runner_script", "启动器脚本就绪", "pass" if script_path.is_file() else "fail", str(script_path) if script_path.is_file() else f"缺失启动脚本: {script_path}")
        track_fp(script_path)

        # 4. Time window & resource consistency (shm_gib <= memory_gib)
        seconds = int(resolved.get("seconds", 3600))
        seal_buffer = int(resolved.get("seal_buffer", 300))
        if seconds <= seal_buffer + 60:
            _add_check(checks, "time_window", "时间窗口合法性", "fail", f"运行时长 ({seconds}s) 必须大于封存缓冲 ({seal_buffer}s) 至少 60s。")
        else:
            _add_check(checks, "time_window", "时间窗口合法性", "pass", f"总时长 {seconds}s（{seconds / 3600:.2f}h），封存缓冲 {seal_buffer}s。")
        mem_gib, shm_gib = int(resolved.get("memory_gib", 16)), int(resolved.get("shm_gib", 4))
        if shm_gib > mem_gib:
            _add_check(checks, "shm_vs_memory", "共享内存 /dev/shm 与容器内存匹配", "fail", f"共享内存 shm_gib ({shm_gib} GiB) 不能大于容器内存 memory_gib ({mem_gib} GiB)。")
        if line == "kaggle" and seconds >= 1800 and resolved.get("frozen_snapshot") == "off":
            _add_check(checks, "frozen_snapshot_long_run", "长跑代码冻结快照提醒", "warn", f"运行时长 {seconds}s ≥ 1800s 但已关闭 --frozen-snapshot，建议改为 auto 或 on。")

        # 5-7. GPU, Deep Research health, output dir collision
        self._append_gpu_checks(checks, target=target, startpoint=startpoint, resolved=resolved, machines=machines, cockpit_available=cockpit_available)
        if bool(resolved.get("enable_dr")) and int(resolved.get("dr_max_per_run", 0)) > 0:
            cli_ok = self.web_research_bin.is_file() and os.access(self.web_research_bin, os.X_OK)
            _add_check(checks, "dr_cli_binary", "Deep Research CLI 可执行文件", "pass" if cli_ok else "warn", (f"{self.web_research_bin} 可执行" if cli_ok else f"已开启 Deep Research，但宿主机缺失可执行 CLI：{self.web_research_bin}（运行时失败自动降级不阻塞主跑轮）"))
            dr = self._dr_health_fetcher(self.dr_health_url, 2.0)
            if dr.get("ok"):
                usage = dr.get("daily_usage") or {}
                cg, gm = usage.get("chatgpt") or {}, usage.get("gemini") or {}
                _add_check(checks, "deep_research_health", "Deep Research 网关 (18795)", "pass", f"18795 网关在线 (ChatGPT {cg.get('used', '?')}/{cg.get('limit', '?')}, Gemini {gm.get('used', '?')}/{gm.get('limit', '?')})")
            else:
                _add_check(checks, "deep_research_health", "Deep Research 网关 (18795)", "warn", f"已开启 Deep Research，但 {self.dr_health_url} 不可达 ({dr.get('error') or 'offline'})。")
        if resolved.get("start_mode") != "resume" and run_dir.exists():
            _add_check(checks, "output_dir_conflict", "输出目录冲突检查", "fail", f"目标输出目录已存在：{run_dir}。")
        else:
            mode_note = "原地续跑目录" if (resolved.get("start_mode") == "resume" and line == "kaggle") else ("新建延续目录 (New Continuation)" if resolved.get("start_mode") == "resume" else "规范新目录")
            _add_check(checks, "output_dir_conflict", "输出目录路径检查", "pass", f"{mode_note}就绪：{run_dir}")

        # 8. Target-specific Board guardrails & TOCTOU input fingerprints
        ctx = self._collect_target_checks_and_fps(
            target=target, startpoint=startpoint, resume_target=resume_target, brief_obj=brief_obj,
            resolved=resolved, env_profiles=env_profiles, checks=checks, track_fp=track_fp,
            eff_kaggle_contract=eff_kaggle_contract,
        )

        # 9. Unified Host `--profile` argv (legacy compat strictly limited to Kaggle frozen snapshot in-place resume)
        use_host_profile = (
            bool(supports_host_profile)
            if supports_host_profile is not None
            else (bool((target.get("capabilities") or {}).get("supports_host_profile")) and self._script_supports_profile_flag(script_path))
        )
        if use_host_profile and profile_path is not None:
            prof_argv = [str(py_path), "-B", str(script_path), "--profile", str(profile_path)]
            prof_argv.extend(
                list(extra_profile_argv)
                if extra_profile_argv is not None
                else self._build_runner_extra_argv(target=target, startpoint=startpoint, resume_target=resume_target, resolved=resolved)
            )
            argv_real, argv_masked = list(prof_argv), list(prof_argv)
        elif rk == "kaggle_gen2_run" and is_kaggle_snap_resume:
            argv_real, argv_masked = self._assemble_legacy_kaggle_resume_argv(
                py_path=py_path, script_path=script_path, target=target, startpoint=startpoint,
                resolved=resolved, env_profiles=env_profiles, run_dir=run_dir, ctx=ctx,
            )
        else:
            _add_check(checks, "unsupported_runner_protocol", "启动器协议兼容性校验", "fail", f"脚本 {script_path.name} 不支持统一 --profile 协议，且当前不是 Kaggle 冻结快照原地续跑，禁止降级执行（fail-closed）。")
            argv_real = [str(py_path), "-B", str(script_path)]
            argv_masked = list(argv_real)

        return argv_real, argv_masked, checks, fingerprints

    def _collect_target_checks_and_fps(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        checks: List[Dict[str, Any]],
        track_fp: Callable[[Optional[Path]], None],
        eff_kaggle_contract: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run Board-unique target checks and record TOCTOU input fingerprints for every consumed input file."""
        rk = target["runner_kind"]
        ctx: Dict[str, Any] = {}

        def _gw_env_has_creds(gp: Optional[Dict[str, Any]]) -> bool:
            if not gp or not gp.get("path"):
                return False
            p = Path(str(gp["path"]))
            if p.is_symlink() or not p.is_file():
                return False
            vnames = self._inspect_env_var_names(p)
            return bool("RSI_MODEL_BASE_URL" in vnames and (vnames & _GW_KEY_VARS))

        if brief_obj is not None:
            bp = _safe_resolve_under(Path(brief_obj["path"]), [Path(brief_obj["owner_root"])], expect="file")
            if bp is not None and bp.name == "DEV_BRIEF_NEXT.md":
                track_fp(bp)
                ctx["brief_path"] = bp
            else:
                _add_check(checks, "dev_brief_exists", "只读 U-Local 简报校验", "fail", f"所选只读简报无效或已不存在：{brief_obj.get('source_label')}")

        if rk == "kaggle_gen2_run":
            ekc = eff_kaggle_contract or {}
            if ekc:
                contract_p, plat_p, rules_p = ekc.get("contract_p"), ekc.get("plat_p"), ekc.get("rules_p")
                task_name = str(ekc.get("task_name") or Path(startpoint["task_dir"]).name)
            else:
                task_dir = Path(startpoint["task_dir"])
                contract_p = _safe_resolve_under(Path(startpoint["contract_path"]), [task_dir], expect="file")
                plat_p = _safe_resolve_under(Path(startpoint["platform_config_path"]), [task_dir], expect="file")
                rules_p = _safe_resolve_under(Path(startpoint["rules_path"]), [task_dir], expect="file")
                task_name = task_dir.name
            missing_files = [n for n, p in (("kaggle_contract.json", contract_p), ("platform_config.json", plat_p), ("rules.md", rules_p)) if p is None]
            _add_check(checks, "contract_and_files", "Kaggle 契约与规则文件", "pass" if not missing_files else "fail", (f"契约 {task_name} 完整就绪" if not missing_files else f"缺失或越界文件: {', '.join(missing_files)}"))
            for p in (contract_p, plat_p, rules_p):
                track_fp(p)
            if resolved.get("asset_policy"):
                asset_path = Path(resolved["asset_policy"])
                if asset_path.is_file():
                    track_fp(asset_path)
                else:
                    _add_check(checks, "asset_policy_missing", "资产准入策略文件", "fail", f"策略文件缺失：{asset_path}")
            contract_doc = (ekc.get("contract_doc") if ekc else (_read_json_safe(contract_p) if contract_p else None)) or {}
            ctx.update({"contract_p": contract_p, "plat_p": plat_p, "rules_p": rules_p, "contract_doc": contract_doc})

            # Fingerprint resume state files or clean greenfield startpoint files
            if resolved.get("start_mode") == "resume" and resume_target is not None:
                priv_dir = self.gen2_state_dir / str(resume_target["run_id"])
                for fn in ("RUN.json", "LAUNCH_POLICY.json", "JUDGE.json"):
                    track_fp(priv_dir / fn)
            elif startpoint.get("startpoint_path"):
                sp_p = Path(str(startpoint["startpoint_path"]))
                if sp_p.is_file():
                    track_fp(sp_p)
                elif sp_p.is_dir():
                    try:
                        children = sorted(sp_p.iterdir())
                    except OSError:
                        _add_check(checks, "input_fingerprint_failed", "输入材料指纹校验", "fail", f"无法扫描起点目录：{sp_p.name}")
                        children = []
                    for child in children:
                        if child.is_file() and not child.is_symlink():
                            track_fp(child)

            # Main account (`zhitaoz`) explicit ack gate (fail-closed)
            sub_accts = [str(a).strip().lower() for a in (resolved.get("submission_accounts") or ()) if str(a).strip()]
            if resolved.get("enable_platform") and not sub_accts:
                _add_check(checks, "submission_accounts_required", "提交账号", "fail", "请至少选择一个获准账号或关闭平台提交。")
            touches_main = _KAGGLE_MAIN_ACCOUNT in sub_accts
            main_ack = bool(resolved.get("allow_main_account_explicit_ack", False))
            if resolved.get("enable_platform") and touches_main and not main_ack:
                _add_check(checks, "main_account_guard", "Kaggle 主号 zhitaoz 强确认门禁", "fail", f"本次发车包含主号 {_KAGGLE_MAIN_ACCOUNT}，必须通过高警示红框勾选确认声明并输入 {_KAGGLE_MAIN_ACCOUNT} 才允许放行（fail-closed）。")
            elif resolved.get("enable_platform") and touches_main and main_ack:
                _add_check(checks, "main_account_guard", "Kaggle 主号 zhitaoz 强确认门禁", "warn", f"已通过主号 {_KAGGLE_MAIN_ACCOUNT} 显式确认门禁（有序账号列表：{', '.join(sub_accts)}），发车时仍须再次确认。")
            else:
                _add_check(checks, "main_account_guard", "Kaggle 提交账号安全校验", "pass", (f"已开启测试小号有序切号提交 ({', '.join(sub_accts)})，主号 {_KAGGLE_MAIN_ACCOUNT} 未参与。" if (resolved.get("enable_platform") and sub_accts) else f"线上自动提交关闭，主号 {_KAGGLE_MAIN_ACCOUNT} 安全锁定。"))

            # P1-7 #1: Top-level model vs frozen contract model & model_budget.allowed_models
            req_model = str(resolved.get("model") or "").strip()
            contract_model = str(contract_doc.get("model") or "").strip()
            mb_doc = contract_doc.get("model_budget") if isinstance(contract_doc.get("model_budget"), dict) else {}
            allowed_models = [str(m).strip() for m in (mb_doc.get("allowed_models") or ()) if isinstance(m, str) and str(m).strip()]
            if resolved.get("subagent_enabled") and allowed_models and resolved.get("subagent_model") not in allowed_models:
                _add_check(checks, "contract_subagent", "副手模型许可", "fail", f"契约许可模型为 {allowed_models}")
            if req_model and ((contract_model and req_model != contract_model) or (allowed_models and req_model not in allowed_models)):
                _add_check(checks, "contract_model_parity", "契约模型与白名单一致性", "fail", f"所选主控模型 ({req_model}) 不符合冻结契约要求（contract.model={contract_model or '?'}，allowed_models={allowed_models or '[]'}，fail-closed）。")

            contract_auth_mode = str(contract_doc.get("auth_mode") or "subscription").strip()
            auth_mode = str(resolved.get("auth_mode") or contract_auth_mode)
            if contract_auth_mode and auth_mode != contract_auth_mode:
                _add_check(checks, "contract_auth_mode_lock", "契约鉴权路由锁定校验", "fail", f"所选鉴权路由 ({auth_mode}) 与所选契约锁定路由 ({contract_auth_mode}) 不一致。")

            contract_deadline_utc = str(contract_doc.get("submission_deadline") or "").strip() or None
            dl_epoch = _parse_iso_utc(contract_deadline_utc)
            now = self._clock()
            if dl_epoch is not None:
                if now >= dl_epoch:
                    _add_check(checks, "competition_deadline", "赛题截榜期限校验", "fail", f"契约截榜时间 ({contract_deadline_utc}) 已过，禁止发起新轮。")
                elif now + int(resolved.get("seconds", 21600)) > dl_epoch:
                    _add_check(checks, "competition_deadline", "赛题截榜期限校验", "warn", f"所选时长将超过截榜时间 {contract_deadline_utc}，gen2_run.py 会自动按截榜时间截断窗口。")
                else:
                    _add_check(checks, "competition_deadline", "赛题截榜期限校验", "pass", f"已锁定契约截榜时间 {contract_deadline_utc}。")

            sentinel_raw = contract_doc.get("data_ready_sentinel")
            if isinstance(sentinel_raw, str) and sentinel_raw.strip():
                sp = Path(sentinel_raw.strip())
                s_err: Optional[str] = None
                if not sp.is_absolute() or ".." in sp.parts or sp.is_symlink() or not sp.is_file() or sp.stat().st_size <= 0:
                    s_err = f"data_ready_sentinel_missing: {sentinel_raw.strip()}"
                elif sp.suffix.lower() == ".json":
                    sdoc = _read_json_safe(sp)
                    if not isinstance(sdoc, dict):
                        s_err = f"data_ready_sentinel_invalid: {sentinel_raw.strip()}"
                    elif "status" in sdoc and str(sdoc["status"]).strip().lower() not in {"complete", "completed", "ok", "ready"}:
                        s_err = f"data_ready_sentinel_missing: status={sdoc['status']!r} ({sentinel_raw.strip()})"
                if s_err:
                    _add_check(checks, "data_ready_sentinel", "数据就绪哨兵校验", "fail", s_err)
                else:
                    _add_check(checks, "data_ready_sentinel", "数据就绪哨兵校验", "pass", f"数据就绪哨兵已就绪：{sentinel_raw.strip()}")

            # P1-8: Require existing receipt JSON AND non-empty valid image_id
            img_prof = str(resolved.get("image_profile") or "full")
            receipt = (target.get("image_receipts") or {}).get(img_prof)
            if receipt and receipt.get("receipt_path") and Path(receipt["receipt_path"]).is_file() and _is_valid_image_id(receipt.get("image_id")):
                track_fp(Path(receipt["receipt_path"]))
                ctx["receipt_path"] = Path(receipt["receipt_path"])
                _add_check(checks, "image_receipt", "容器镜像回执校验", "pass", f"已绑定 {receipt.get('tag') or img_prof} ({str(receipt['image_id'])[:19]}...)")
            else:
                _add_check(checks, "image_receipt", "容器镜像回执校验", "fail", f"镜像档位 {img_prof} 缺失本地构建回执或有效 image_id（fail-closed）。")

            kt_res = (eff_kaggle_contract or {}).get("tree_res") or {}
            if kt_res.get("error"):
                _add_check(checks, "kaggle_tree_validation", "经验树冻结与来源校验", "fail", str(kt_res["error"]))
            for tfp in kt_res.get("fingerprinted_paths") or ():
                track_fp(Path(tfp))
            if kt_res.get("path") is not None:
                ctx["tree_path"] = Path(kt_res["path"])

            # P1-7 #3 + P1-6: Substantive gateway env var check & credential fingerprints
            if auth_mode == "subscription":
                sub_token = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
                track_fp(sub_token)
                _add_check(checks, "auth_credentials", "主通道鉴权凭据", "pass" if sub_token is not None else "fail", "订阅凭据文件存在 (已脱敏)" if sub_token is not None else "缺失 pi-chatgpt-subscription.json")
                if resolved.get("quota_policy") == "fallback_gateway":
                    gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
                    if gp and _gw_env_has_creds(gp):
                        track_fp(Path(gp["path"]))
                    else:
                        _add_check(checks, "fallback_gateway_cred", "备用网关密钥 Profile", "fail", "quota_policy=fallback_gateway 需要含非空 URL + API KEY 的有效 gateway_profile（fail-closed）。")
            else:
                gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
                gp_ok = _gw_env_has_creds(gp)
                if gp_ok and gp:
                    track_fp(Path(gp["path"]))
                _add_check(checks, "auth_credentials", "主通道网关凭据", "pass" if gp_ok else "fail", f"使用脱敏 Profile: {gp['id']}" if (gp_ok and gp) else "gateway 模式所选密钥 Profile 缺失有效 RSI_MODEL_BASE_URL 或 API KEY（fail-closed）。")

            if resolved.get("subagent_enabled"):
                sub_model = str(resolved.get("subagent_model") or "").strip()
                sub_up = str(resolved.get("subagent_upstream") or "gateway")
                if not sub_model:
                    _add_check(checks, "subagent_model_required", "副手模型完整性", "fail", "已开启副手但未选择 subagent_model。")
                elif sub_up == "gateway":
                    sgp = env_profiles.get(str(resolved.get("subagent_gateway_profile") or ""))
                    if sgp and _gw_env_has_creds(sgp):
                        track_fp(Path(sgp["path"]))
                    else:
                        _add_check(checks, "subagent_gateway_cred", "副手网关密钥 Profile", "fail", "subagent_upstream=gateway 需要含非空 URL + API KEY 的有效副手密钥 Profile（fail-closed）。")

            online_tools = [str(x) for x in (contract_doc.get("online_tools") or []) if isinstance(x, str)]
            sp_name = str(resolved.get("search_profile") or "none")
            l1_enabled = bool(resolved.get("l1_search_enabled"))
            if "web_search" not in online_tools and (l1_enabled or sp_name != "none"):
                _add_check(checks, "web_search_contract_guard", "Web Search 契约授权校验", "fail", "当前 Kaggle 契约 online_tools 未授权 web_search，不能启用 L1 或挂载 search_profile。")
            elif l1_enabled:
                sprof = env_profiles.get(sp_name)
                if not sprof or not Path(sprof["path"]).is_file() or int(resolved["l1_max_calls_per_run"]) <= 0:
                    _add_check(checks, "l1_search_inactive", "L1 快搜配置", "fail", "请选择有效的搜索凭据 Profile 并设置正数调用上限，或显式关闭 L1 快搜。")
                else:
                    track_fp(Path(sprof["path"]))
            return ctx

        # Darvin pack lock and startpoint fingerprints.
        lock_p = Path(target["lock_file"])
        track_fp(lock_p)
        label = "Darvin PPT #322 锁与基线" if rk == "darvin_ppt322_gen2" else "Darvin Word 锁与运行环境"
        detail = f"gen2_thin.lock.json 就绪 ({startpoint['label']})"
        _add_check(checks, "contract_and_files", label, "pass" if lock_p.is_file() else "fail",
                   detail if lock_p.is_file() else f"缺失锁文件: {lock_p}")
        for sp_key in ("baseline_manifest", "receipt_path", "public_receipt_path", "sealed_run_json_path"):
            if startpoint.get(sp_key):
                track_fp(Path(str(startpoint[sp_key])))
        if startpoint.get("startpoint_path"):
            sp_p = Path(str(startpoint["startpoint_path"]))
            if sp_p.is_file():
                track_fp(sp_p)
            elif sp_p.is_dir():
                for rel in ("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py"):
                    track_fp(sp_p / rel)
        if resolved.get("start_mode") == "resume" and resume_target is not None and resume_target.get("private_dir"):
            pdir = Path(str(resume_target["private_dir"]))
            track_fp(pdir / "RUN.json")
            track_fp(pdir / "LAUNCH_POLICY.json")
        tree_p = target.get("tree_path") if resolved.get("tree_enabled") else None
        if tree_p and Path(tree_p).is_file():
            track_fp(Path(tree_p))
        for fp in (target.get("tree_next_meta") or {}).get("fingerprinted_paths", ()):
            track_fp(fp)

        # P1-7 #2: PPT / Word forbid disabling vision (`vision=off`)
        if (target.get("capabilities") or {}).get("vision_can_disable") is False and str(resolved.get("vision") or "").lower() == "off":
            _add_check(checks, "vision_capability_conflict", "视觉开关与运行器能力一致", "fail", f"目标 {target['slug']} 禁止关闭视觉（vision_can_disable=false），请保持 vision=on 或 auto（fail-closed）。")

        # P1-7 #3 + P1-6: Substantive Darvin gateway/subagent/search env var checks & fingerprints
        auth_mode = str(resolved.get("auth_mode") or "gateway")
        if auth_mode == "gateway":
            gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
            gp_ok = _gw_env_has_creds(gp)
            if gp_ok and gp:
                track_fp(Path(gp["path"]))
            _add_check(checks, "auth_credentials", "Darvin 网关密钥 Profile", "pass" if gp_ok else "fail", f"使用脱敏 Profile: {gp['id']}" if (gp_ok and gp) else "gateway 模式所选密钥 Profile 缺失有效 RSI_MODEL_BASE_URL 或 API KEY（fail-closed）。")
        else:
            sub_token = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
            track_fp(sub_token)
            _add_check(checks, "auth_credentials", "Darvin 订阅凭据", "pass" if sub_token is not None else "fail", "订阅凭据文件存在 (主控订阅，副手与裁判单独计费)" if sub_token is not None else "缺失 pi-chatgpt-subscription.json")

        if resolved.get("subagent_enabled"):
            if rk in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"} and not str(resolved.get("subagent_model") or "").strip():
                _add_check(checks, "subagent_model_required", "副手模型完整性", "fail", "已开启副手但未指定 subagent_model。")
            if bool(resolved.get("alt_worker_enabled")):
                eff_alt_m = str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip()
                if str(resolved.get("subagent_model") or "").strip() == eff_alt_m:
                    _add_check(checks, "alt_worker_subagent_model_conflict", "副手与异构智囊模型隔离", "fail", f"普通副手模型 {eff_alt_m!r} 不能与 director_only alt-worker 共用同一模型。")
            if "subagent_gateway_profile" in resolved:
                sgp = env_profiles.get(str(resolved.get("subagent_gateway_profile") or ""))
                if sgp and _gw_env_has_creds(sgp):
                    track_fp(Path(sgp["path"]))
                else:
                    _add_check(checks, "subagent_gateway_cred", "副手网关密钥 Profile", "fail", "所选副手网关 Profile 缺失有效 RSI_MODEL_BASE_URL 或 API KEY（fail-closed）。")

        if resolved.get("l1_search_enabled"):
            sp_name = str(resolved.get("search_profile") or "none")
            if sp_name != "none" and sp_name in env_profiles:
                track_fp(Path(env_profiles[sp_name]["path"]))

        if rk in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"} and "judge_preset" in resolved:
            jp_chk, jp_kf = _check_darvin_judge_preset(resolved.get("judge_preset"), secrets_dir=self.secrets_dir, phanthy_api_key_file=getattr(self, "phanthy_api_key_file", None), inspect_env_var_names=self._inspect_env_var_names, gw_key_vars=_GW_KEY_VARS)
            checks.append(jp_chk)
            track_fp(jp_kf)

        # P1-8: Require valid image_id for ALL Darvin targets (Office for PPT/Word, image_profile for local)
        if rk in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"}:
            office_receipt = (target.get("image_receipts") or {}).get("office")
            if office_receipt and office_receipt.get("receipt_path") and Path(office_receipt["receipt_path"]).is_file() and _is_valid_image_id(office_receipt.get("image_id")):
                track_fp(Path(office_receipt["receipt_path"]))
                _add_check(checks, "office_image_receipt", "Office 容器镜像回执校验", "pass", f"已绑定 gen2-dev:office ({str(office_receipt['image_id'])[:19]}...)")
            else:
                _add_check(checks, "office_image_receipt", "Office 容器镜像回执校验", "fail", f"缺失 gen2-dev-office/BUILD_RECEIPT.json 或有效 image_id，{target['slug']} 运行器拒绝启动（fail-closed）。")
        else:
            img_prof = str(resolved.get("image_profile") or "full")
            receipt = (target.get("image_receipts") or {}).get(img_prof)
            if receipt and receipt.get("receipt_path") and Path(receipt["receipt_path"]).is_file() and _is_valid_image_id(receipt.get("image_id")):
                track_fp(Path(receipt["receipt_path"]))
                _add_check(checks, "image_receipt", "容器镜像回执校验", "pass", f"已绑定 {receipt.get('tag') or img_prof} ({str(receipt['image_id'])[:19]}...)")
            else:
                _add_check(checks, "image_receipt", "容器镜像回执校验", "fail", f"镜像档位 {img_prof} 缺失本地构建回执或有效 image_id（fail-closed）。")

        return ctx

    def _assemble_legacy_kaggle_resume_argv(
        self,
        *,
        py_path: Path,
        script_path: Path,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_dir: Path,
        ctx: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        """Full safe compatibility argv builder strictly for resuming pre-`--profile` frozen Kaggle snapshots."""
        argv_real: List[str] = [str(py_path), "-B", str(script_path)]
        argv_masked: List[str] = list(argv_real)
        try:
            script_text = script_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            script_text = ""

        def add_pair(flag: str, val: str, masked_val: Optional[str] = None) -> None:
            argv_real.extend([flag, val])
            argv_masked.extend([flag, val if masked_val is None else masked_val])

        def add_flag(flag: str) -> None:
            argv_real.append(flag)
            argv_masked.append(flag)

        contract_doc = ctx.get("contract_doc") or {}
        auth_mode = str(resolved.get("auth_mode") or contract_doc.get("auth_mode") or "subscription")
        add_pair("--task", "kaggle")
        add_pair("--mode", "live")
        add_pair("--state-root", str(self.gen2_state_dir))
        add_pair("--worker", str(resolved["worker"]))
        add_flag("--gpu")
        add_pair("--gpus", str(int(resolved.get("gpus") or 1)))
        idx_raw = str(resolved.get("gpu_indices") or "").strip()
        if idx_raw:
            add_pair("--gpu-indices" if "," in idx_raw else "--gpu-index", idx_raw)
        add_pair("--min-free-gib", str(resolved.get("min_free_gib", startpoint.get("min_free_gib", 16))))
        add_pair("--image-profile", str(resolved.get("image_profile") or "full"))
        if ctx.get("receipt_path"):
            add_pair("--image-manifest", str(ctx["receipt_path"]))
        add_pair("--run-dir", str(run_dir))
        add_flag("--resume")
        for flag, key in (("--kaggle-contract", "contract_p"), ("--platform-config", "plat_p"), ("--rules", "rules_p"), ("--dev-brief", "brief_path")):
            if ctx.get(key) is not None:
                add_pair(flag, str(ctx[key]))
        if resolved.get("enable_platform"):
            add_flag("--enable-platform")
            sub_accts = [str(a).strip().lower() for a in (resolved.get("submission_accounts") or ()) if str(a).strip()]
            if sub_accts and "--submit-accounts" in script_text:
                add_pair("--submit-accounts", ",".join(sub_accts))
            if resolved.get("allow_main_account_explicit_ack") and "--allow-main-account-explicit-ack" in script_text:
                add_flag("--allow-main-account-explicit-ack")
        # TREE writeback strictly aligned with ledger lock (`tree_writeback_enabled`)
        if ctx.get("tree_path") is not None:
            add_pair("--tree", str(ctx["tree_path"]))
            if resolved.get("tree_writeback_enabled"):
                add_pair("--tree-writeback", str(ctx["tree_path"]))
            elif "--no-tree-writeback" in script_text:
                add_flag("--no-tree-writeback")
        add_pair("--auth-mode", auth_mode)
        add_pair("--pi-api", str(contract_doc.get("pi_api") or "openai-responses"))
        if auth_mode == "subscription":
            add_pair("--quota-policy", str(resolved.get("quota_policy") or "pause"))
            add_pair("--quota-limit", str(resolved.get("quota_limit", 95)))
            if resolved.get("quota_policy") == "fallback_gateway":
                gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
                if gp:
                    add_pair("--fallback-gateway-env", str(gp["path"]), f"<env-profile:{gp['id']}>")
        else:
            gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
            if gp:
                add_pair("--gateway-env-file", str(gp["path"]), f"<env-profile:{gp['id']}>")
        if resolved.get("model"):
            add_pair("--model", str(resolved["model"]))
        add_pair("--thinking", str(resolved.get("thinking") or "high"))
        if resolved.get("subagent_enabled") and str(resolved.get("subagent_model") or "").strip():
            sub_up = str(resolved.get("subagent_upstream") or "gateway")
            add_pair("--subagent-model", str(resolved["subagent_model"]).strip())
            add_pair("--subagent-thinking", str(resolved.get("subagent_thinking") or resolved.get("thinking") or "high"))
            add_pair("--subagent-upstream", sub_up)
            if sub_up == "gateway":
                sgp = env_profiles.get(str(resolved.get("subagent_gateway_profile") or ""))
                if sgp:
                    add_pair("--subagent-gateway-env", str(sgp["path"]), f"<env-profile:{sgp['id']}>")
                    if resolved.get("subagent_max_cost_usd") is not None:
                        add_pair("--subagent-max-cost-usd", str(resolved["subagent_max_cost_usd"]))
        else:
            add_flag("--no-subagent")
        vis = str(resolved.get("vision") or "auto")
        if vis == "on":
            add_flag("--vision")
        elif vis == "off":
            add_flag("--no-vision")
        if not resolved.get("default_skills", True):
            add_flag("--no-default-skills")
        fs = str(resolved.get("frozen_snapshot") or "auto")
        if fs == "on":
            add_flag("--frozen-snapshot")
        elif fs == "off":
            add_flag("--no-frozen-snapshot")
        # Explicit DR bounds (NEVER allow legacy Host default dr_max=10 / auto provider)
        dr_max = int(resolved.get("dr_max_per_run") or 0) if resolved.get("enable_dr") else 0
        add_pair("--dr-max-per-run", str(dr_max))
        if dr_max == 0:
            if "--disable-dr" in script_text:
                add_flag("--disable-dr")
        else:
            if "--dr-default-provider" in script_text:
                legacy_provider = next((old for old, new in _DR_PROVIDER_ALIASES.items()
                                        if new == resolved.get("dr_default_provider")), "chatgpt")
                add_pair("--dr-default-provider", legacy_provider)
            add_pair("--dr-max-per-day", str(int(resolved.get("dr_max_per_day", 50))))
            add_pair("--dr-timeout", str(int(resolved.get("dr_timeout", 2400))))
            add_pair("--dr-min-remaining", str(int(resolved.get("dr_min_remaining", 600))))
            add_pair("--dr-health-url", self.dr_health_url)
            add_pair("--web-research-bin", str(self.web_research_bin))
        online_tools = [str(x) for x in (contract_doc.get("online_tools") or []) if isinstance(x, str)]
        sp_name = str(resolved.get("search_profile") or "none")
        if resolved.get("l1_search_enabled") and sp_name and sp_name != "none" and "web_search" in online_tools:
            sprof = env_profiles.get(sp_name)
            if sprof:
                add_pair("--search-env-file", str(sprof["path"]), f"<env-profile:{sprof['id']}>")
        add_pair("--early-finish", str(resolved.get("early_finish") or "deny"))
        for flg, k, dft in (
            ("--cpus", "cpus", 16), ("--memory-gib", "memory_gib", 64), ("--shm-gib", "shm_gib", 32), ("--pids", "pids", 1024),
            ("--score-timeout", "score_timeout", 2400), ("--delivery-timeout", "delivery_timeout", 300),
            ("--eval-concurrency", "eval_concurrency", 1), ("--crash-limit", "crash_limit", 2),
            ("--final-slots", "final_slots", 2), ("--seconds", "seconds", 21600), ("--seal-buffer", "seal_buffer", 1800),
        ):
            add_pair(flg, str(int(resolved.get(k, dft))))
        contract_deadline_utc = str(contract_doc.get("submission_deadline") or "").strip()
        if contract_deadline_utc:
            add_pair("--competition-deadline-utc", contract_deadline_utc)
        return argv_real, argv_masked

    def _append_gpu_checks(self, checks: List[Dict[str, Any]], *, target: Dict[str, Any], startpoint: Dict[str, Any], resolved: Dict[str, Any], machines: Sequence[Dict[str, Any]], cockpit_available: bool) -> None:
        caps = target.get("capabilities") or {}
        gpu_policy = caps.get("gpu_policy", "optional")
        if gpu_policy == "disabled":
            _add_check(checks, "gpu_capacity", "算力模式 (固定 CPU)", "pass", f"目标 {target['slug']} 固定运行于 {caps.get('fixed_worker', 'gpu16')} CPU 模式（不占用 GPU）。")
            return
        gpu_enabled = bool(resolved.get("gpu_enabled", gpu_policy == "required"))
        worker = str(resolved.get("worker") or target["defaults"].get("worker") or "auto").lower()
        gpu_indices_raw = str(resolved.get("gpu_indices") or "").strip()
        contract_min_free = float(startpoint.get("min_free_gib") or caps.get("min_free_gib_floor") or 16.0)
        min_free_gib = float(resolved.get("min_free_gib") or contract_min_free)
        gpus_needed = int(resolved.get("gpus") or 1)
        borrow_mode = str(resolved.get("gpu_borrow_mode") or "dedicated")
        allow_idle = bool(resolved.get("gpu_borrow_allow_idle_serving", False))
        borrow_max_conc = int(resolved.get("gpu_borrow_max_concurrent_jobs") or 1)
        if borrow_mode == "cpu_dynamic_borrow":
            checks.extend(_build_borrow_gpu_checks(worker=worker, allow_idle=allow_idle, min_free_gib=resolved.get("min_free_gib"), machines=machines, cockpit_available=cockpit_available, max_concurrent_jobs=borrow_max_conc))
            return

        if not gpu_enabled:
            _add_check(checks, "gpu_capacity", "算力模式 (CPU)", "pass", f"节点 {worker} · CPU 模式（不占用 GPU）。")
            return

        if target["line"] == "kaggle" and min_free_gib < contract_min_free:
            _add_check(checks, "gpu_min_free_contract", "显存门槛与契约一致性", "fail", f"所选最低显存门槛 ({min_free_gib:.0f} GiB) 低于所选契约要求 ({contract_min_free:.0f} GiB)。")

        if gpu_indices_raw and worker == "auto":
            _add_check(checks, "gpu_capacity", "显卡编号与节点匹配", "fail", f"已指定卡号 ({gpu_indices_raw})，必须同时选定具体目标节点，不能为 auto。")
            return

        idx_list = [int(x) for x in gpu_indices_raw.split(",") if x.strip()] if gpu_indices_raw else []
        if idx_list and "gpus" in resolved and len(idx_list) != gpus_needed:
            _add_check(checks, "gpu_capacity", "显卡数量匹配", "fail", f"指定卡号数量 ({len(idx_list)}) 与 --gpus ({gpus_needed}) 不一致。")
            return

        if not cockpit_available or not machines:
            _add_check(checks, "gpu_capacity", "目标机显存体检 (4016)", "warn", "Cockpit 4016 暂不可达，无法实时校验显存余量。")
            return

        def norm_host(m: Dict[str, Any]) -> str:
            mid = str(m.get("machine_id") or "").lower()
            name = str(m.get("name") or "").lower()
            if mid == "local" or name == "gpu16":
                return "gpu16"
            return name or mid

        by_host = {norm_host(m): m for m in machines if isinstance(m, dict)}

        if worker == "auto":
            eligible_hosts = []
            for h, m in by_host.items():
                if str(m.get("status") or "").lower() != "online":
                    continue
                free_cards = [
                    g
                    for g in (m.get("gpus") or [])
                    if ((float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0) >= min_free_gib
                ]
                if len(free_cards) >= gpus_needed:
                    eligible_hosts.append(f"{h}({len(free_cards)}卡空闲)")
            if eligible_hosts:
                _add_check(checks, "gpu_capacity", "集群显存余量 (auto)", "pass", f"满足 ≥{min_free_gib:.0f} GiB × {gpus_needed}：{', '.join(eligible_hosts)}。")
            else:
                _add_check(checks, "gpu_capacity", "集群显存余量 (auto)", "warn", f"当前无节点满足 ≥{min_free_gib:.0f} GiB × {gpus_needed} 空闲显存，启动可能排队或选卡失败。")
            return

        m = by_host.get(worker)
        if not m or str(m.get("status") or "").lower() != "online":
            _add_check(checks, "gpu_capacity", f"目标节点 {worker} 在线状态", "warn", f"Cockpit 4016 未发现 {worker} 在线。")
            return

        gpus = [g for g in (m.get("gpus") or []) if isinstance(g, dict)]
        by_idx = {int(g.get("index", pos)): g for pos, g in enumerate(gpus)}
        if idx_list:
            missing = [i for i in idx_list if i not in by_idx]
            if missing:
                _add_check(checks, "gpu_capacity", f"{worker} 卡号存在性", "fail", f"{worker} 不存在卡号 {missing}（共 {len(gpus)} 张卡）。")
                return
            tight = []
            ok_cards = []
            for i in idx_list:
                g = by_idx[i]
                free_gb = (float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0
                if free_gb < min_free_gib:
                    tight.append(f"#{i}(仅剩 {free_gb:.1f} GiB)")
                else:
                    ok_cards.append(f"#{i}(剩 {free_gb:.1f} GiB)")
            if tight:
                _add_check(checks, "gpu_capacity", f"{worker} 指定显卡显存", "warn", f"显存低于门槛 {min_free_gib:.0f} GiB：{', '.join(tight)}。")
            else:
                _add_check(checks, "gpu_capacity", f"{worker} 指定显卡显存", "pass", f"显存充足：{', '.join(ok_cards)}。")
        else:
            free_cards = [
                g
                for g in gpus
                if ((float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0) >= min_free_gib
            ]
            if len(free_cards) >= gpus_needed:
                _add_check(checks, "gpu_capacity", f"{worker} 显存余量", "pass", f"{worker} 有 {len(free_cards)}/{len(gpus)} 张卡满足 ≥{min_free_gib:.0f} GiB。")
            else:
                _add_check(checks, "gpu_capacity", f"{worker} 显存余量", "warn", f"{worker} 仅 {len(free_cards)} 张卡满足 ≥{min_free_gib:.0f} GiB（需 {gpus_needed} 张）。")

    # ── Public API: POST /api/launcher/preflight ─────────────────────────────

    def preflight(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        plan_record, err, code = self._resolve_plan(
            payload,
            machines=machines,
            cockpit_available=cockpit_available,
            gen2_runs=gen2_runs,
        )
        if err or plan_record is None:
            return None, err or "preflight_failed", code

        with self._lock, _flock_path(self.plans_path):
            self._load_plans_locked()
            self._plans[plan_record["plan_id"]] = plan_record
            self._save_plans_locked()

        return dict(plan_record["public_plan"]), None, 200

    # ── Public API: POST /api/launcher/start ─────────────────────────────────

    def _verify_fingerprints(self, fps: Sequence[Dict[str, Any]]) -> Optional[str]:
        return _verify_input_fingerprints(fps)

