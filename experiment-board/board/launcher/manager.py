"""Unified LauncherManager: catalog discovery, preflight/profile builder, systemd runtime, notes, context-reset, and stop."""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid
import zipfile

from board import quota as Q
from board.config import check_host_preflight_contract
from board.launcher import memory as M, schema as S, store as ST

_LOGGER = logging.getLogger(__name__)
_DARVIN_MANIFEST_SCHEMA_VERSION = "darvin-launcher-targets/v1"
_DISALLOWED_PATH_CHARS = frozenset("\x00\r\n")
_TOOL_DEFAULT_KEYS = ("l1_max_calls_per_run", "alt_worker_max_calls", "dr_max_per_run", "dr_default_provider", "dr_allowed_providers", "dr_allow_follow_up", "batch_llm_enabled", *S._BATCH_LLM_PARAMS)
_SP_PUB_KEYS = ("id", "label", "kind", "candidate_id", "expected_sha256", "t0_dev_score", "t0_entry", "metric", "direction", "direction_source", "direction_warning", "fixed_split", "competition_type", "round_id", "auth_mode", "contract_subagent", "allowed_models", "model", "min_free_gib", "online_tools", "submission_deadline", "account_allowlist", "test_pool", "platform_submissions_disabled_reason")
_CLEAN_SP_COPY_KEYS = ("metric", "direction", "direction_source", "direction_warning", "fixed_split", "competition_type", "task_dir", "contract_path", "platform_config_path", "asset_policy_path", "rules_path", "auth_mode", "pi_api", "model", "astra63", "contract_subagent", "allowed_models", "submission_deadline", "min_free_gib", "gpu_count", "eval_timeouts", "platform_submissions_disabled", "platform_submissions_disabled_reason", "test_pool", "account_allowlist")
_ACTIVE_SD = ("active", "activating", "reloading")


def _chk(checks: List[Dict[str, Any]], cid: str, label: str, status: str, detail: str) -> None:
    checks.append({"id": cid, "label": label, "status": status, "detail": detail})


def _first_err(guards: Sequence[Tuple[bool, str, int]]) -> Optional[Tuple[None, str, int]]:
    return next(((None, msg, code) for bad, msg, code in guards if bad), None)


def _extract_timeouts(doc: Any, *, frozen_field: Optional[str] = None) -> Any:
    if not isinstance(doc, dict):
        return None if frozen_field is not None else {}
    if frozen_field is not None:
        tb = doc.get("timing_budget") if isinstance(doc.get("timing_budget"), dict) else {}
        with contextlib.suppress(ValueError):
            return S._validate_timeout_value(frozen_field, tb[frozen_field] if frozen_field in tb else doc.get(frozen_field))
        return None
    sub, out = (doc.get("eval_timeouts") if isinstance(doc.get("eval_timeouts"), dict) else {}), {}
    for k in ("score_timeout", "delivery_timeout"):
        if k in sub or k in doc:
            with contextlib.suppress(ValueError):
                out[k] = S._validate_timeout_value(k, sub[k] if k in sub else doc[k])
    return out


def _resolve_kaggle_direction(doc: Dict[str, Any], task_dir: Path) -> Tuple[Optional[int], str, Optional[str]]:
    c_dir, vroot = M.normalize_trusted_direction(doc.get("direction", doc.get("metric_direction"))), doc.get("validation_root")
    cands = ([Path(vroot.strip()) / "VALIDATION_LOCK.json"] if isinstance(vroot, str) and vroot.strip() else []) + [task_dir / "VALIDATION_LOCK.json", task_dir / "validation" / "VALIDATION_LOCK.json"]
    l_dir = next((pd for p in cands if isinstance(ld := ST._read_json_safe(p), dict) and (pd := M.normalize_trusted_direction(ld.get("direction", ld.get("metric_direction")))) is not None), None)
    if c_dir is not None and l_dir is not None and c_dir != l_dir:
        return None, "conflict", f"赛题契约 direction ({c_dir}) 与 VALIDATION_LOCK direction ({l_dir}) 冲突，已关闭自动择优"
    return (l_dir, "validation_lock", None) if l_dir is not None else ((c_dir, "contract", None) if c_dir is not None else (None, "unknown", "赛题契约与 VALIDATION_LOCK 均缺少可信 direction 声明，已关闭自动择优，请手动选择起点"))


def _brief_score_summary(rep: Dict[str, Any], promo: Dict[str, Any]) -> Tuple[str, float]:
    act = rep.get("t0_promotion_action") or promo.get("action")
    lbl = {"keep_t0": "保留原 T0", "pending_calibration": "待校准", "promote": "升格"}.get(act)
    notes, sc, slbl = [lbl or ("降级结算" if rep.get("status") == "degraded" else "已结算")], rep.get("lockbox_score", rep.get("sealed_score")), "锁箱分"
    if sc is None and isinstance(cand := promo.get("prior_t0" if act == "keep_t0" else "promoted_candidate"), dict) and (act == "keep_t0" or lbl == "升格"):
        sc, slbl = cand.get("dev_score"), ("T0 Dev 分" if act == "keep_t0" else "升格 Dev 分")
    if isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(sc):
        return " · ".join([*notes, f"{slbl} {sc:.5g}"]), (-sc if promo.get("direction") == -1 else sc)
    return " · ".join(notes), -math.inf


def _has_unsafe_path(raw: str) -> bool:
    return not raw or any(ch in raw for ch in _DISALLOWED_PATH_CHARS) or ".." in Path(raw).parts


_DARVIN_DS_ERROR = "darvin_ds1214_unsupported: Darvin 当前锁定 gen2_thin v0.1.7"


def _uses_ds1214(values):
    return any(str(values.get(k) or "").lower() in (Q.DS1214, "phanrouter-" + Q.DS1214, "phanthy_ds1214")
               for k in ("model", "subagent_model", "judge_preset"))


def _resolve_pool_routing_plan(*, line: str, resolved: Dict[str, Any], explicit_keys: Sequence[str] = ()) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    exp_set, errors, roles, rows = set(explicit_keys or ()), [], {}, []
    if line == "darvin" and _uses_ds1214(resolved):
        errors.append(_DARVIN_DS_ERROR)
    for k in ("model", "subagent_model", "judge_preset", "subagent_route_mode", "judge_route_mode", "alt_worker_model"):
        if resolved.get(k):
            try:
                Q.reject_agy_identifier(str(resolved[k]), k)
            except ValueError as exc:
                errors.append(str(exc))
    try:
        reserve = int(resolved["personal_reserve_credits"]) if resolved.get("personal_reserve_credits") is not None else Q.DEFAULT_PERSONAL_RESERVE_CREDITS
    except (TypeError, ValueError):
        reserve = Q.DEFAULT_PERSONAL_RESERVE_CREDITS
        errors.append(f"invalid_personal_reserve_credits: {resolved.get('personal_reserve_credits')!r}")
    if not (0 <= reserve <= Q.MAX_PERSONAL_RESERVE_CREDITS):
        errors.append(f"personal_reserve_credits_out_of_range: 需在 0..{Q.MAX_PERSONAL_RESERVE_CREDITS} 之间（当前 {reserve}）")

    def _add(role: str, label: str, raw_m: str, rmode: str, *, strict: bool = True) -> None:
        if not raw_m:
            return
        try:
            canon = Q.canonical_model_id(raw_m)
            eff = rmode if strict else (rmode if (not (alw := Q.allowed_route_modes(role, canon)) or rmode in alw) else alw[0])
            legs = Q.resolve_route_legs(role, canon, eff)
        except ValueError as exc:
            errors.append(str(exc))
            return
        roles[role] = {"model": canon, "route_mode": eff}
        rows.append({"role": role, "role_label": label, "model": canon, "route_mode": eff, "route_mode_label": Q.ROUTE_MODE_LABELS.get(eff, eff), "legs": [{"pool": l["pool"], "pool_label": Q.POOL_LABELS.get(l["pool"], l["pool"]), "upstream_model": l["upstream_model"]} for l in legs]})

    amode, dir_m = str(resolved.get("auth_mode") or "gateway"), str(resolved.get("model") or "gpt-6.2-astra")
    if amode == "subscription" and str(resolved.get("quota_policy") or "").strip() == "fallback_gateway" and str(resolved.get("gateway_profile") or "").strip() not in ("", "none"):
        try:
            cd = Q.canonical_model_id(dir_m)
        except ValueError as exc:
            errors.append(str(exc))
            cd = dir_m
        rows.append({"role": "director", "role_label": "主控 Director", "model": cd, "route_mode": "subscription_fallback_gateway", "route_mode_label": "Codex 订阅池 → 备用网关 (fallback_gateway)", "legs": [{"pool": "subscription", "pool_label": Q.POOL_LABELS.get("subscription", "subscription"), "upstream_model": cd}, {"pool": "rsi_api", "pool_label": f"{Q.POOL_LABELS.get('rsi_api', 'rsi_api')} (fallback)", "upstream_model": cd}]})
        dir_mode = Q.ROUTE_SUBSCRIPTION_ONLY
    else:
        dir_mode = Q.ROUTE_SUBSCRIPTION_ONLY if amode == "subscription" else Q.ROUTE_RSI_ONLY
        _add("director", "主控 Director", dir_m, dir_mode, strict=False)
    if resolved.get("subagent_enabled") and str(resolved.get("subagent_model") or "").strip():
        up = str(resolved.get("subagent_upstream") or "gateway")
        sm = str(resolved.get("subagent_route_mode") or "").strip() or (Q.ROUTE_SUBSCRIPTION_ONLY if up == "subscription" else (dir_mode if up == "inherit" else Q.ROUTE_PERSONAL_THEN_RSI))
        _add("subagent", "异步副手 Subagent", str(resolved["subagent_model"]).strip(), sm, strict=("subagent_route_mode" in exp_set))
    if line == "darvin" and ("judge_preset" in resolved or "judge_route_mode" in resolved):
        jp_id = str(resolved.get("judge_preset") or "phanthy_gpt62_sol").strip()
        jm = (S._DARVIN_JUDGE_PRESET_SPECS.get(jp_id) or {}).get("model", "gpt-6.2-sol")
        jmode = str(resolved.get("judge_route_mode") or "").strip() if "judge_route_mode" in exp_set else (Q.ROUTE_PERSONAL_ONLY if jp_id == "phanthy_sonnet55" else (Q.ROUTE_RSI_ONLY if jp_id.startswith("gpu03_") else (str(resolved.get("judge_route_mode") or "").strip() or Q.ROUTE_PERSONAL_THEN_RSI)))
        _add("visual_judge", "视觉裁判 Visual Judge", jm, jmode or Q.ROUTE_PERSONAL_THEN_RSI, strict=("judge_route_mode" in exp_set))
    if resolved.get("alt_worker_enabled"):
        _add("alt_worker", "异构智囊 Alt-Worker", str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip(), Q.ROUTE_PERSONAL_ONLY, strict=False)
    return {"personal_reserve_credits": reserve, "quota_cache_ttl_sec": Q.DEFAULT_QUOTA_CACHE_TTL_SEC, "monthly_daily_pacing_enabled": Q.DEFAULT_MONTHLY_DAILY_PACING_ENABLED, "monthly_daily_pacing_multiplier": Q.DEFAULT_MONTHLY_DAILY_PACING_MULTIPLIER, "monthly_sprint_days": Q.DEFAULT_MONTHLY_SPRINT_DAYS, "roles": roles}, rows, errors


class LauncherManager(ST.LauncherStoreMixin, ST.LauncherHostMixin, ST.LauncherHooksMixin):
    """Server-side catalog, preflight plan store, systemd-run launch, live note, context-reset, and stop controller."""

    _coerce_param, _compute_inactive_param_keys, _verify_fingerprints = staticmethod(S._coerce_param), staticmethod(S._compute_inactive_param_keys), staticmethod(ST._verify_input_fingerprints)

    def __init__(
        self, *, jobs_path: Optional[Path], plans_path: Optional[Path] = None, views_path: Optional[Path] = None,
        templates_path: Optional[Path] = None, alerts_path: Optional[Path] = None,
        kaggle_pool_path: Optional[Path] = Path.home() / ".config/kaggle-pool/pool.json",
        kaggle_repo_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent"),
        kaggle_tasks_dir: Path = Path.home() / ".local/state/gen2-tasks",
        kaggle_output_root: Path = Path("/mnt/zt/disk4/rsi-competition-20261126"),
        kaggle_memory_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"),
        gen2_state_dir: Path = Path.home() / ".local/state/gen2-host", gen2_images_dir: Path = Path("/mnt/zt/disk4/runtimes/gen2-images"),
        disk4_root: Path = Path("/mnt/zt/disk4"), darvin_repo_dir: Path = Path("/mnt/disk1/zengzhitao/darvin-rsi"),
        darvin_workspace_root: Path = Path("/mnt/disk1/zengzhitao"), darvin_output_root: Path = Path("/mnt/zt/disk4/darvin-rsi"),
        darvin_targets_manifest: Optional[Path] = None, trajectory_ops_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops"),
        secrets_dir: Path = Path.home() / ".config/rsi-secrets", ppt_secrets_dir: Optional[Path] = None,
        dr_health_url: str = S._DEFAULT_DR_HEALTH_URL, web_research_bin: Path = S._DEFAULT_WEB_RESEARCH_BIN,
        gptr_python: Optional[Path] = None, gptr_api_key_file: Optional[Path] = None,
        dr_health_fetcher: Callable[[str, float], Dict[str, Any]] = ST._default_dr_health_fetcher,
        subprocess_runner: Callable[..., subprocess.CompletedProcess] = ST._default_subprocess_runner, clock: Callable[[], float] = time.time,
    ) -> None:
        self.jobs_path, base = (Path(jobs_path) if jobs_path is not None else None), (Path(jobs_path).parent if jobs_path is not None else None)
        _sp = lambda p, nm: Path(p) if p else (base / nm if base else None)
        self.plans_path, self.views_path, self.templates_path, self.alerts_path = _sp(plans_path, "launcher_plans.json"), _sp(views_path, "launcher_views.json"), _sp(templates_path, "launcher_templates.json"), _sp(alerts_path, "launcher_alerts.jsonl")
        self.kaggle_pool_path = Path(kaggle_pool_path) if kaggle_pool_path is not None else None
        self.kaggle_repo_dir, self.kaggle_tasks_dir, self.kaggle_output_root, self.kaggle_memory_dir = Path(kaggle_repo_dir), Path(kaggle_tasks_dir), Path(kaggle_output_root), Path(kaggle_memory_dir)
        self.gen2_state_dir, self.gen2_images_dir, self.disk4_root = Path(gen2_state_dir), Path(gen2_images_dir), Path(disk4_root)
        self.darvin_repo_dir, self.darvin_workspace_root, self.darvin_output_root = Path(darvin_repo_dir), Path(darvin_workspace_root), Path(darvin_output_root)
        self.darvin_targets_manifest, self.trajectory_ops_dir, self.secrets_dir, self.ppt_secrets_dir = (Path(darvin_targets_manifest) if darvin_targets_manifest else None), Path(trajectory_ops_dir), Path(secrets_dir), (Path(ppt_secrets_dir) if ppt_secrets_dir else None)
        self.dr_health_url, self.web_research_bin, self._dr_health_fetcher, self._runner, self._clock = dr_health_url, Path(web_research_bin), dr_health_fetcher, subprocess_runner, clock
        self.gptr_python = Path(gptr_python) if gptr_python else None
        self.gptr_api_key_file = Path(gptr_api_key_file) if gptr_api_key_file else None
        self._lock, self._python_probe_cache, self._jobs, self._plans, self._views_cache, self._templates_cache = threading.RLock(), {}, [], {}, self._default_views_doc(), []
        self._load_jobs_locked()
        with self._lock, ST._flock_path(self.plans_path):
            self._load_plans_locked()
        self._load_views_locked()
        self._load_templates_locked()

    def _record_audit(self, entry: Dict[str, Any]) -> None:
        with self._lock, ST._flock_path(self.jobs_path):
            self._load_jobs_locked()
            self._jobs.insert(0, entry)
            self._save_jobs_locked()

    @staticmethod
    def _competition_tokens(competition: str) -> List[str]:
        from board.benchmarks import competition_alias_tokens
        return competition_alias_tokens(competition)

    def _probe_python(self, py_path: Path) -> Dict[str, Any]:
        key, now = str(py_path), self._clock()
        if (c := self._python_probe_cache.get(key)) and (now - c[0]) < 60.0:
            return dict(c[1])
        self._python_probe_cache[key] = (now, res := ST._probe_python_binary(py_path, self._runner))
        return dict(res)

    def _probe_systemd_user(self) -> Dict[str, Any]:
        try:
            proc = self._runner(["systemctl", "--user", "is-system-running"], timeout=4.0)
            st = (proc.stdout or proc.stderr or "").strip().splitlines()[0] if (proc.stdout or proc.stderr) else ""
            ok = st in ("running", "degraded") or proc.returncode == 0
            return {"ok": ok, "state": st or f"rc={proc.returncode}", **({} if ok else {"error": (proc.stderr or st)[:120]})}
        except Exception as exc:
            return {"ok": False, "state": "unreachable", "error": str(exc)[:120]}

    @staticmethod
    def _inspect_env_var_names(path: Path) -> set[str]:
        names: set[str] = set()
        with contextlib.suppress(OSError):
            if path.is_file() and not path.is_symlink():
                for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if (s := ln.strip()) and not s.startswith("#"):
                        k, sep, v = s.removeprefix("export ").strip().partition("=")
                        if sep and re.match(r"^[A-Z][A-Z0-9_]*$", k.strip()) and v.strip().strip("'\""):
                            names.add(k.strip())
        return names

    def _discover_env_profiles(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for root, grp in ((self.secrets_dir, "rsi-secrets"), (self.ppt_secrets_dir, "ppt-darvin")):
            for p in (sorted(root.glob("*.env")) if (root and root.is_dir()) else ()):
                if (res := ST._safe_resolve_under(p, [root], expect="file")) is None:
                    continue
                pid, vn = (p.stem if grp == "rsi-secrets" else f"{grp}-{p.stem}"), self._inspect_env_var_names(res)
                gw, srch = bool("RSI_MODEL_BASE_URL" in vn and (vn & ST._GW_KEY_VARS)), bool(vn & ST._SEARCH_KEY_VARS)
                roles = (["gateway"] if gw else []) + (["search"] if srch else []) + (["service"] if "PPT_AGENT_BASE_URL" in vn else [])
                out[pid] = {"id": pid, "label": f"{pid} ({'+'.join(roles) or grp})", "group": grp, "roles": roles, "has_model_gateway": gw, "has_search_keys": srch, "path": res, "exists": True}
        return out

    def _discover_image_receipts(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if not self.gen2_images_dir.is_dir():
            return out
        for prof, pat, lbl, tag in (("full", "gen2-dev-full-*.json", "full (gen2-dev:full 标准全量镜像)", "gen2-dev:full"), ("vllm", "gen2-dev-vllm-*.json", "vllm (gen2-dev:vllm 推理镜像)", "gen2-dev:vllm")):
            if cands := [p for p in self.gen2_images_dir.glob(pat) if ST._safe_resolve_under(p, [self.gen2_images_dir], expect="file")]:
                newest = max(cands, key=lambda p: p.stat().st_mtime).resolve()
                doc = ST._read_json_safe(newest) or {}
                out[prof] = {"profile": prof, "label": lbl, "tag": str(doc.get("tag") or tag), "image_id": str(doc.get("image_id") or ""), "receipt_path": newest}
        if off := ST._safe_resolve_under(self.gen2_images_dir / "gen2-dev-office" / "BUILD_RECEIPT.json", [self.gen2_images_dir], expect="file"):
            doc = ST._read_json_safe(off) or {}
            im = doc.get("image") if isinstance(doc.get("image"), dict) else {}
            out["office"] = {"profile": "office", "label": "office (gen2-dev:office 文档/PPT专用)", "tag": str(im.get("tag") or doc.get("tag") or "gen2-dev:office"), "image_id": str(im.get("image_id") or doc.get("image_id") or ""), "receipt_path": off}
        return out

    def _discover_kaggle_accounts(self, *, competition: Optional[str] = None, task_accounts_file: Optional[Path] = None, daily_limit: int = 5, main_only: bool = False) -> List[Dict[str, Any]]:
        today, entries, pstate, task_set = datetime.fromtimestamp(self._clock(), tz=timezone.utc).strftime("%Y-%m-%d"), {}, {}, set()
        if self.kaggle_pool_path and self.kaggle_pool_path.is_file():
            pdoc, pstate = ST._read_json_safe(self.kaggle_pool_path) or {}, ST._read_json_safe(self.kaggle_pool_path.parent / "pool_state.json") or {}
            for it in (() if main_only else (pdoc.get("accounts") or ())):
                if isinstance(it, dict) and (ow := str(it.get("owner") or it.get("name") or "").strip().lower()) and S._SAFE_ACCOUNT_RE.match(ow):
                    excl = bool(competition and competition.lower() in [str(c).lower() for c in (it.get("exclude_competitions") or ()) if isinstance(c, str)])
                    entries[ow] = {"account": ow, "alias": str(it.get("name") or ow).strip(), "role": "main" if ow == S._KAGGLE_MAIN_ACCOUNT else "test", "is_main": ow == S._KAGGLE_MAIN_ACCOUNT, "enabled": bool(it.get("enabled", True)) and not excl, "priority": int(it.get("priority") or 50), "excluded": excl, "in_task": False}
        if task_accounts_file and task_accounts_file.is_file():
            for ak, inf in ((ST._read_json_safe(task_accounts_file) or {}).get("accounts") or {}).items():
                if (ow := str(ak).strip().lower()) and S._SAFE_ACCOUNT_RE.match(ow) and (not main_only or ow == S._KAGGLE_MAIN_ACCOUNT):
                    task_set.add(ow)
                    entries.setdefault(ow, {"account": ow, "alias": str((inf or {}).get("pool_alias") or ow) if isinstance(inf, dict) else ow, "role": "main" if ow == S._KAGGLE_MAIN_ACCOUNT else str((inf or {}).get("role") or "test"), "is_main": ow == S._KAGGLE_MAIN_ACCOUNT, "enabled": True, "priority": 99 if ow == S._KAGGLE_MAIN_ACCOUNT else 10, "excluded": False, "in_task": True})["in_task"] = True
        entries.setdefault(S._KAGGLE_MAIN_ACCOUNT, {"account": S._KAGGLE_MAIN_ACCOUNT, "alias": "main", "role": "main", "is_main": True, "enabled": True, "priority": 999, "excluded": False, "in_task": S._KAGGLE_MAIN_ACCOUNT in task_set})
        comp_day = ((pstate.get("days") or {}).get(today) or {}).get(competition) if competition and isinstance(pstate.get("days"), dict) else {}
        inf_comp = (pstate.get("type_c_inflight") or {}).get(competition) if competition and isinstance(pstate.get("type_c_inflight"), dict) else {}
        comp_day, inf_comp, lim, res = (comp_day if isinstance(comp_day, dict) else {}), (inf_comp if isinstance(inf_comp, dict) else {}), max(1, int(daily_limit or 5)), []
        for ow, r in sorted(entries.items(), key=lambda kv: (1 if kv[1]["is_main"] else 0, kv[1]["priority"], kv[0])):
            ps = comp_day.get(r["alias"]) or comp_day.get(ow) or {}
            exh, inel = (bool(ps.get("exhausted")), bool(ps.get("ineligible"))) if isinstance(ps, dict) else (False, False)
            used = max(len(ST._read_json_safe(self.gen2_state_dir / "_kaggle-accounts" / competition / ow / f"{today}.json") or {}) if competition else 0, len(ps.get("claims") or {}) if isinstance(ps, dict) and isinstance(ps.get("claims"), dict) else 0)
            inf, rem = (len(iv) if isinstance(iv := (inf_comp.get(r["alias"]) or inf_comp.get(ow)), dict) else 0), (0 if exh else max(0, lim - used))
            st = "ineligible" if (r["excluded"] or inel or not r["enabled"]) else ("exhausted" if (exh or rem <= 0) else ("inflight" if inf > 0 else "ready"))
            res.append({"account": ow, "alias": r["alias"], "role": r["role"], "is_main": r["is_main"], "enabled": r["enabled"], "priority": r["priority"], "daily_limit": lim, "used_today": used, "remaining_today": rem, "inflight_count": inf, "status": st, "in_task_accounts_file": bool(r["in_task"])})
        return res

    def _discover_readonly_briefs(self, competition: str, gen2_runs: Sequence[Dict[str, Any]] = (), *, line: str = "kaggle") -> List[Dict[str, Any]]:
        tokens, comp_low, root_res = self._competition_tokens(competition), (competition or "").strip().lower(), (self.darvin_output_root if line == "darvin" else self.kaggle_output_root).resolve()
        u_dirs = (list(root_res.glob("*/u-local")) if root_res.is_dir() else []) + [rd / "u-local" for r in gen2_runs if isinstance(r, dict) and str(r.get("run_dir") or "").strip() and (rd := ST._safe_resolve_under(Path(str(r["run_dir"]).strip()), [root_res], expect="dir")) and rd.parent == root_res and (rd / "u-local").is_dir() and not (rd / "u-local").is_symlink()]
        uniq = {str(ru): ru for uc in u_dirs if not uc.is_symlink() and uc.is_dir() and (ru := ST._safe_resolve_under(uc, [root_res], expect="dir")) and len(ru.relative_to(root_res).parts) == 2 and ru.name == "u-local"}
        _match = lambda val: bool((s := (val or "").strip().lower()) and (s in (comp_low, f"{line}:{comp_low}") or ((s.split(":", 1)[0] == line and (s.split(":", 1)[1] == comp_low or any(t in s.split(":", 1)[1] for t in tokens))) if ":" in s else any(t in s for t in tokens))))
        briefs, seen = [], set()
        for udir in sorted(uniq.values(), key=str):
            rid = udir.parent.name
            with M._shared_lock(udir.parent / ".u-local.publish.lock"):
                ust = M.resolve_u_local_dir_state(udir, lock_already_held=True)
                if not ust["ok"] or ust["payload_dir"] is None or M.u_local_part_revoked(ust["publish_state"], "brief") or (fp := ST._safe_resolve_under(Path(ust["payload_dir"]) / "DEV_BRIEF_NEXT.md", [root_res], expect="file")) is None:
                    continue
                pdir, matched = Path(ust["payload_dir"]), None
                if isinstance(pmeta := ST._read_json_safe(pdir / "PUBLISH_META.json"), dict):
                    if pmeta.get("line") not in (None, "", line) or str(pmeta.get("run_id") or "").strip() not in ("", rid):
                        continue
                    if pts := [str(pmeta.get(k) or "") for k in ("competition", "target_slug", "target_id") if str(pmeta.get(k) or "").strip()]:
                        matched = any(_match(x) for x in pts)
                udoc = ST._read_json_safe(pdir / "U_REPORT.json") or {}
                if udoc.get("run_id") not in (None, "", rid) or udoc.get("status") not in (None, "ok", "degraded"):
                    continue
                if matched is None and (uc := str(udoc.get("competition") or udoc.get("task") or "").strip()) and uc.lower() not in ("kaggle", "darvin"):
                    matched = _match(uc)
                promo = ST._read_json_safe(pdir / "T0_PROMOTION.json") or {}
                ssum, srank = _brief_score_summary(udoc, promo if promo.get("run_id") in (None, "", rid) else {})
                if matched is None and isinstance(jdoc := ST._read_json_safe(self.gen2_state_dir / rid / "JUDGE.json"), dict):
                    if jc := str(((jdoc.get("kaggle") or {}).get("competition") if isinstance(jdoc.get("kaggle"), dict) else "") or ((jdoc.get("darvin") or {}).get("slug") if isinstance(jdoc.get("darvin"), dict) else "")).strip():
                        matched = _match(jc)
                if matched is False or (matched is None and not _match(rid)):
                    continue
                with contextlib.suppress(OSError):
                    raw, st = fp.read_bytes(), fp.stat()
                    if raw.strip() and (key := (rid, hashlib.sha256(raw).hexdigest()[:16])) not in seen:
                        seen.add(key)
                        rel = f"{rid}/u-local/DEV_BRIEF_NEXT.md"
                        sz = f"{st.st_size / 1024:.1f} KB" if st.st_size >= 1024 else f"{st.st_size} B"
                        tm = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                        briefs.append({"id": "u-brief:" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10], "label": f"{rid} · {ssum} · {sz} · {tm}", "kind": "u_local_scheme_a", "source_label": rel, "path": fp, "owner_root": root_res, "mtime": st.st_mtime, "size_bytes": st.st_size, "degraded": udoc.get("status") == "degraded", "score_rank": srank})
        return sorted(briefs, key=lambda b: (not b["degraded"], b["mtime"], b["score_rank"]), reverse=True)

    def _discover_resumable_runs(self, line: str, comp_or_slug: str, *, gen2_runs: Sequence[Dict[str, Any]] = (), sd_states: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        out, low = [], comp_or_slug.lower()
        if not self.gen2_state_dir.is_dir():
            return out
        g2_map = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        for child in sorted(self.gen2_state_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if child.is_symlink() or not child.is_dir() or child.name.startswith(("_", ".")):
                continue
            rdoc, jdoc = ST._read_json_safe(child / "RUN.json"), ST._read_json_safe(child / "JUDGE.json") or {}
            if not rdoc or str(jdoc.get("task") or "").lower() != line or (line == "kaggle" and str((jdoc.get("kaggle") or {}).get("competition") or "").lower() != low) or (line == "darvin" and str((jdoc.get("darvin") or {}).get("slug") or "").lower() != low and low not in child.name.lower()):
                continue
            if not (st := self._assess_run_state(child.name, gen2_run=g2_map.get(child.name), sd_states=sd_states)) or not st["can_resume"]:
                continue
            hs = rdoc.get("host_snapshot") if isinstance(rdoc.get("host_snapshot"), dict) else None
            snap_sc = (ST._safe_resolve_under(Path(str(hs["snapshot_path"])) / "scripts/ouroboros_run.py", [Path(st["run_dir"])], expect="file") or ST._safe_resolve_under(Path(str(hs["snapshot_path"])) / "scripts/gen2_run.py", [Path(st["run_dir"])], expect="file")) if (hs and hs.get("snapshot_path")) else None
            if hs and hs.get("snapshot_path") and snap_sc is None:
                continue
            kl = "基于此轮新建延续目录 (New Continuation)" if st["resume_kind"] == "new_continuation" else "原地续跑"
            out.append({"run_id": child.name, "run_dir": st["run_dir"], "private_dir": str(child.resolve()), "phase": st["phase"], "worker": rdoc.get("host"), "session_id": rdoc.get("session_id"), "resumable": True, "resume_kind": st["resume_kind"], "launch_policy": ST._read_json_safe(child / "LAUNCH_POLICY.json"), "judge_doc": jdoc, "snapshot_script": str(snap_sc) if snap_sc else None, "label": f"{child.name} ({st['phase']}, {rdoc.get('host') or '?'} · {kl})"})
        return out[:20]

    def _find_active_same_competition_runs(self, target: Dict[str, Any], *, gen2_runs: Sequence[Dict[str, Any]] = (), sd_states: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        slug, tid, found = str(target.get("slug") or "").lower(), str(target.get("id") or ""), {}
        _accts = lambda lp: [a.strip().lower() for a in lp["submission"]["accounts"] if isinstance(a, str)] if (isinstance(lp.get("submission"), dict) and lp["submission"].get("effective_enabled", lp["submission"].get("enabled")) is not False and isinstance(lp["submission"].get("accounts"), list)) else []
        _wb = lambda lp, j=None: bool(lp["startpoint"]["tree_writeback_enabled"]) if isinstance(lp.get("startpoint"), dict) and "tree_writeback_enabled" in lp["startpoint"] else (bool(lp["tree_writeback"]) if "tree_writeback" in lp else (bool(lp["tree"]) if "tree" in lp else not bool(j and j.get("tree_writeback_auto_downgraded"))))
        for r in gen2_runs:
            if isinstance(r, dict) and str(r.get("effective_status") or "").lower() in ("running", "active") and (rid := str(r.get("run_id") or "").strip()) and ((comp := str(r.get("competition") or "").lower()) == slug or (not comp and slug and slug in rid.lower())):
                lp = ST._read_json_safe(self.gen2_state_dir / rid / "LAUNCH_POLICY.json") or {}
                found[rid] = {"run_id": rid, "worker": r.get("worker"), "gpu_indices": r.get("gpu_indices"), "phase": r.get("phase"), "holds_tree_writeback": _wb(lp), "submission_accounts": _accts(lp)}
        t_tree = str(Path(str(target["tree_path"])).resolve()) if target.get("tree_path") else None
        with self._lock:
            jsnap = list(self._jobs[:80])
        for j in jsnap:
            if j.get("action") != "start" or j.get("status") not in ("pending_start", "start_unknown", "launched"):
                continue
            jt = str(Path(str(j["tree_path"])).resolve()) if j.get("tree_path") else None
            if (str(j.get("target_id") or "") != tid and not (t_tree and jt and t_tree == jt)) or (j.get("status") == "launched" and sd_states and str(j.get("unit_name") or "") in sd_states and sd_states[str(j.get("unit_name") or "")].get("active_state") not in _ACTIVE_SD) or not (rid := str(j.get("run_id") or "").strip()):
                continue
            lp = ST._read_json_safe(self.gen2_state_dir / rid / "LAUNCH_POLICY.json") or {}
            accts = _accts(lp) if isinstance(lp.get("submission"), dict) else (j.get("submission_accounts") or (_accts(ST._read_json_safe(Path(j["launch_profile_path"])) or {}) if j.get("launch_profile_path") else []))
            found[rid]["submission_accounts"] = accts if rid in found else found.setdefault(rid, {"run_id": rid, "worker": j.get("worker"), "gpu_indices": j.get("gpu_indices"), "phase": j.get("status") or "starting", "holds_tree_writeback": bool(j["tree_writeback_reserved"]) if "tree_writeback_reserved" in j else _wb(lp, j), "submission_accounts": accts})["submission_accounts"]
        return list(found.values())

    def _ensure_kaggle_clean_seed(self, competition: str, t0_entry: str) -> Optional[Path]:
        if not (base_p := self.plans_path or self.jobs_path):
            return None
        sdir = base_p.parent / "clean-seeds" / f"kaggle-{re.sub(r'[^a-z0-9._-]+', '-', competition.lower()).strip('-') or 'kaggle'}"
        ef = sdir / (Path(t0_entry).name or "candidate.py")
        if sdir.is_dir() and ef.is_file():
            return sdir.resolve()
        with contextlib.suppress(OSError):
            sdir.mkdir(parents=True, exist_ok=True)
            sdir.chmod(0o755)
            if not (rm := sdir / "README.md").exists():
                rm.write_text(f"# Clean Greenfield Skeleton ({competition})\n\nProduce `{ef.name}` from scratch.\n", encoding="utf-8")
            if not ef.exists():
                if ef.suffix.lower() == ".zip":
                    with zipfile.ZipFile(ef, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr("README.txt", f"Clean skeleton for {competition}\n")
                else:
                    ef.write_text((json.dumps({"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}, indent=2) + "\n") if ef.suffix.lower() == ".ipynb" else (f"# Clean greenfield skeleton for {competition}\n" if ef.suffix.lower() == ".py" else ""), encoding="utf-8")
            rm.chmod(0o444)
            ef.chmod(0o444)
            sdir.chmod(0o555)
            return sdir.resolve()
        return None

    def _active_phanthy_window_kind(self) -> Optional[str]:
        if callable(prov := getattr(self, "phanthy_quota_provider", None)):
            with contextlib.suppress(Exception):
                if (svc := prov()) is not None and isinstance(snap := svc.get_snapshot(), dict) and snap.get("available"):
                    return str(snap.get("window_kind") or "").strip().lower() or None
        return None

    def _pi_ultra_snapshot(self) -> Optional[Dict[str, Any]]:
        if callable(prov := getattr(self, "pi_ultra_status_provider", None)):
            with contextlib.suppress(Exception):
                if (svc := prov()) is not None and isinstance(snap := svc.get_snapshot(), dict):
                    return snap
        return None

    def _discover_word_sealed_champions(self, *, glob_pattern: str, required_files: Sequence[str]) -> List[Dict[str, Any]]:
        out, seen = [], set()
        if not self.darvin_output_root.is_dir():
            return out
        with contextlib.suppress(OSError):
            for wr in sorted([p for p in self.darvin_output_root.glob(glob_pattern) if p.is_dir() and not p.is_symlink()], key=lambda p: p.stat().st_mtime, reverse=True):
                with contextlib.suppress(Exception):
                    prun, hrec = ST._safe_resolve_under(self.gen2_state_dir / wr.name / "RUN.json", [self.gen2_state_dir], expect="file"), ST._safe_resolve_under(self.gen2_state_dir / wr.name / "host" / "FINAL_SELECTION_RECEIPT.json", [self.gen2_state_dir], expect="file")
                    if not (prun and hrec):
                        continue
                    rdoc, hdoc = ST._read_json_safe(prun) or {}, ST._read_json_safe(hrec) or {}
                    cid = str(hdoc["refs"][0]).strip() if isinstance(hdoc.get("refs"), list) and hdoc["refs"] else ""
                    seat = (hdoc.get("seats") or {}).get(cid) if isinstance(hdoc.get("seats"), dict) else {}
                    sha = str((seat if isinstance(seat, dict) else {}).get("sha256") or (hdoc.get("artifact_sha256s") or {}).get(cid) or "").strip().lower()
                    if rdoc.get("phase") != "sealed" or not rdoc.get("writer_exited_at") or not cid or any(ch in cid for ch in ("/", "\\", "..")) or not sha or sha in seen:
                        continue
                    prec = ST._safe_resolve_under(wr / "FINAL_SELECTION_RECEIPT.json", [self.darvin_output_root], expect="file")
                    if pdoc := ((ST._read_json_safe(prec) or {}) if prec else {}):
                        pcid = str(pdoc["refs"][0]).strip() if isinstance(pdoc.get("refs"), list) and pdoc["refs"] else ""
                        ps = (pdoc.get("seats") or {}).get(pcid) if isinstance(pdoc.get("seats"), dict) else {}
                        if pcid != cid or str((ps if isinstance(ps, dict) else {}).get("sha256") or (pdoc.get("artifact_sha256s") or {}).get(pcid) or "").strip().lower() != sha:
                            continue
                    prom = ST._safe_resolve_under(self.gen2_state_dir / wr.name / "host" / "promoted" / cid, [self.gen2_state_dir], expect="dir")
                    if not prom or any(ST._safe_resolve_under(prom / rf, [prom], expect="file") is None for rf in required_files) or S._compute_gen2_artifact_hash(prom) != sha:
                        continue
                    seen.add(sha)
                    ds, dlv, dj = hdoc.get("dev_score"), (hdoc.get("delivery") if isinstance(hdoc.get("delivery"), dict) else {}), ((ST._read_json_safe(prun.parent / "JUDGE.json") or {}).get("darvin") or {})
                    cdirs = list(dict.fromkeys(d for raw in (hdoc.get("direction", hdoc.get("metric_direction")), dlv.get("direction", dlv.get("metric_direction")), dj.get("direction", dj.get("metric_direction")) if isinstance(dj, dict) else None, rdoc.get("direction")) if (d := M.normalize_trusted_direction(raw)) is not None))
                    sl = f"dev={float(ds):.6f}" if isinstance(ds, (int, float)) and not isinstance(ds, bool) else "dev=?"
                    hl = f" · {dlv['cases_hard_passed']}/{dlv['cases_total']} 硬通过" if (dlv.get("cases_hard_passed") is not None and dlv.get("cases_total") is not None) else ""
                    out.append({"id": f"word-champ:{wr.name}:{cid[:14]}", "label": f"封存冠军 · {cid[:14]} ({sl}{hl} · {wr.name})", "kind": "darvin_sealed_champion", "startpoint_kind": "history_carryover", "candidate_id": cid, "startpoint_path": str(prom), "expected_sha256": sha, "receipt_path": str(hrec), "public_receipt_path": str(prec) if prec else None, "sealed_run_json_path": str(prun), "t0_dev_score": float(ds) if isinstance(ds, (int, float)) and not isinstance(ds, bool) else None, "t0_entry": cid, "round_id": wr.name, "has_valid_seed": True, "direction": cdirs[0] if len(cdirs) == 1 else None, "raw_direction": cdirs[0] if len(cdirs) == 1 else None, "direction_conflict": len(cdirs) > 1})
        return out

    def _register_darvin_targets(self, targets: Dict[str, Dict[str, Any]], *, darvin_py: Path, gw_def: str, img_recs: Dict[str, Dict[str, Any]], off_opts: List[Dict[str, Any]], tb_params: Sequence[str], tb_defs: Dict[str, Any], stop_sem: Dict[str, Any], gen2_runs: Sequence[Dict[str, Any]], sd_states: Dict[str, Dict[str, Any]]) -> None:
        mp = self.darvin_targets_manifest or (self.darvin_repo_dir / "boards" / "launcher_targets.yaml")
        doc = ST._read_yaml_safe(mp) if (mp.is_file() and not mp.is_symlink()) else None
        specs = doc.get("targets") if (isinstance(doc, dict) and doc.get("schema_version") == _DARVIN_MANIFEST_SCHEMA_VERSION and isinstance(doc.get("targets"), list)) else []
        roots, seen = [self.darvin_repo_dir, self.darvin_workspace_root, self.disk4_root], set(targets)
        py_roots = [*roots, self.kaggle_repo_dir, Path("/mnt/zt/local/runtimes"), Path.home() / ".local/share/uv/python", Path("/usr/bin"), Path("/usr/local/bin")]
        dev_roots = [*roots, self.darvin_output_root, Path("/mnt/disk3/zengzhitao/darvin-rsi")]
        _mpath = lambda raw, base, expect, allowed=roots: ST._safe_resolve_under((Path(raw.strip()) if Path(raw.strip()).is_absolute() else base / raw.strip()), allowed, expect=expect, allow_dot_segments=True) if (isinstance(raw, str) and raw.strip() and not _has_unsafe_path(raw.strip()) and (Path(raw.strip()).is_absolute() or base is not None)) else None
        for spec in (s for s in specs if isinstance(s, dict)):
            try:
                tid, slug, rk = str(spec.get("id") or "").strip(), str(spec.get("slug") or "").strip(), str(spec.get("runner_kind") or "").strip()
                if not tid or tid in seen or not tid.startswith("darvin:") or not slug or rk not in ("darvin_ppt322_gen2", "darvin_word_delivery_gen2") or any(isinstance(v, str) and v.strip() and _has_unsafe_path(v.strip()) for v in [spec.get(k) for k in ("workdir", "runner_script", "fallback_workdir", "fallback_runner_script", "python_venv", "lock_file", "tree_path", "sealed_baselines_dir", "baseline_manifest_file", "default_t0_dir", "dev_dir")] + list(spec.get("fallback_python_venvs") or ())):
                    continue
                wd = _mpath(spec.get("workdir"), self.darvin_workspace_root, "dir")
                sc, used_pri = (_mpath(spec.get("runner_script"), wd, "file") if wd else None), True
                if sc is None and spec.get("fallback_workdir") and (fwd := _mpath(spec.get("fallback_workdir"), self.darvin_workspace_root, "dir")) and (fsc := _mpath(spec.get("fallback_runner_script") or spec.get("runner_script"), fwd, "file")):
                    wd, sc, used_pri = fwd, fsc, False
                if not (wd and sc):
                    continue
                tpy, py_bad = darvin_py, False
                for cp in [spec.get("python_venv"), *(spec.get("fallback_python_venvs") or ())]:
                    if isinstance(cp, str) and cp.strip() and ((p := Path(cp.strip()) if Path(cp.strip()).is_absolute() else self.darvin_workspace_root / cp.strip()).exists() or p.is_symlink()):
                        r = (p.resolve(strict=True) if (p.parent.exists() and not p.parent.is_symlink() and ST._safe_resolve_under(p.parent, [*roots, self.kaggle_repo_dir, Path("/mnt/zt/local/runtimes")], expect="dir", allow_dot_segments=True) is not None) else None) if p.is_symlink() else ST._safe_resolve_under(p, py_roots, expect="file", allow_dot_segments=True)
                        ok_py = r is not None and r.is_file() and os.access(r, os.X_OK) and p.name.startswith("python") and p.parent.name == "bin" and any(r == rt.resolve() or r.is_relative_to(rt.resolve()) for rt in py_roots if rt.exists())
                        py_bad, tpy = (False, p) if ok_py else (True, tpy)
                        break
                lf, dev_d, tp = _mpath(str(spec.get("lock_file") or "gen2_thin.lock.json").strip(), wd, "file"), (_mpath(spec.get("dev_dir"), self.darvin_workspace_root, "dir", dev_roots) if spec.get("dev_dir") else None), (_mpath(spec.get("tree_path"), wd, "file") if (spec.get("tree_path") and str(spec["tree_path"]).strip()) else None)
                if py_bad or lf is None or (spec.get("dev_dir") and dev_d is None) or (spec.get("tree_path") and str(spec["tree_path"]).strip() and tp is None):
                    continue
                sps, def_sp = [], spec.get("default_startpoint") or {}
                if rk == "darvin_ppt322_gen2":
                    sdir, mf = (_mpath(spec.get("sealed_baselines_dir"), wd, "dir") if spec.get("sealed_baselines_dir") else None), str(spec.get("baseline_manifest_file") or "H4_BASELINE_MANIFEST.json").strip()
                    h4m = ST._safe_resolve_under(sdir / mf, [sdir], expect="file") if (sdir and mf and not _has_unsafe_path(mf)) else None
                    if sdir and h4m and isinstance(h4d := ST._read_json_safe(h4m), dict) and str(h4d.get("gen2_artifact_sha256") or "").strip():
                        exp_n = Path(str(h4d["sealed_dir"])).name if isinstance(h4d.get("sealed_dir"), str) and h4d["sealed_dir"].strip() else None
                        sps.extend({"id": f"ppt-sealed:{rsp.name}", "label": f"封存基线 · {rsp.name[:32]}", "kind": "darvin_sealed_baseline", "startpoint_kind": "history_carryover", "startpoint_path": str(rsp), "baseline_dir": str(rsp), "baseline_manifest": str(h4m), "t0_entry": rsp.name} for ch in sorted(sdir.iterdir()) if (rsp := ST._safe_resolve_under(ch, [sdir], expect="dir")) and (not exp_n or rsp.name == exp_n))
                    sps.append({"id": str(def_sp.get("id") or "ppt-default"), "label": str(def_sp.get("label") or "PPT #322 默认冷启动基线 (clean_skeleton)"), "kind": str(def_sp.get("kind") or "darvin_default"), "startpoint_kind": str(def_sp.get("startpoint_kind") or "clean_skeleton"), "startpoint_path": None, "baseline_dir": "", "baseline_manifest": "", "t0_entry": "默认冷启动基线"})
                    resumable, extra_supp = self._discover_resumable_runs("darvin", slug, gen2_runs=gen2_runs, sd_states=sd_states), ["resume_run_id", "worker", "gpu_enabled", "gpu_indices", "min_free_gib", "auth_mode"]
                else:
                    cc = spec.get("champion_discovery") or {}
                    sps.extend(self._discover_word_sealed_champions(glob_pattern=str(cc.get("glob") or "darvin-word-*"), required_files=tuple(str(x) for x in (cc.get("required_files") or ("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py")))))
                    dt0 = _mpath(spec.get("default_t0_dir"), self.darvin_workspace_root, "dir") if spec.get("default_t0_dir") else None
                    sps.append({"id": str(def_sp.get("id") or "word-default"), "label": str(def_sp.get("label") or "Word Delivery 原始 T0 基线 (word-docx-dev T0 · 0.428571)"), "kind": str(def_sp.get("kind") or "darvin_default"), "startpoint_kind": str(def_sp.get("startpoint_kind") or "history_carryover"), "candidate_id": str(def_sp.get("candidate_id") or "word-t0"), "startpoint_path": str(dt0) if dt0 else None, "t0_dev_score": float(def_sp.get("t0_dev_score", 0.428571)), "t0_entry": str(def_sp.get("candidate_id") or "word-t0")})
                    resumable, extra_supp = [], []
                supp = list(dict.fromkeys([k for k in ("start_mode", "startpoint_id", *extra_supp, "dev_brief_id", "run_label", "tree_enabled", "tree_writeback_enabled", "isolate_cache", "image_profile", "seconds", "seal_buffer", "early_finish", "max_cost_usd", "subagent_max_cost_usd", "max_requests", "score_timeout", "delivery_timeout", "cpus", "memory_gib", "shm_gib", "pids", "model", "thinking", "gateway_profile", "judge_preset", "judge_route_mode", "subagent_enabled", "subagent_model", "subagent_route_mode", "personal_reserve_credits", "subagent_gateway_profile", "subagent_thinking", "vision", *tb_params, "post_run_notify", "tree_source_id", "memory_sources", "memory_delivery_mode", "context_auto_compact", "context_reset_interval_min", "context_reset_context_tokens", "post_run_save_assets") if not k.startswith("batch_llm_")] + (["auth_mode", "quota_limit"] if S.astra63.declared(spec) else [])))
                s_met, s_dir = str(spec.get("metric") or "case_mean_score"), M.normalize_trusted_direction(spec.get("direction", spec.get("metric_direction")))
                s_dsrc, s_dwarn = ("contract", None) if s_dir is not None else ("unknown", "Darvin 任务配置未声明可信 direction（仅在起点或同尺回执提供时可用），否则关闭自动择优")
                for sp in sps:
                    id_d = M.normalize_trusted_direction(sp.get("raw_direction") if sp.get("raw_direction") is not None else sp.get("direction", sp.get("metric_direction")))
                    if id_d is not None:
                        sp["raw_direction"] = id_d
                    if sp.get("direction_conflict") or (id_d is not None and s_dir is not None and id_d != s_dir):
                        sp.update({"direction": None, "direction_source": "conflict", "direction_conflict": True, "direction_warning": "Darvin 起点回执内部 direction 声明冲突，已关闭自动择优" if sp.get("direction_conflict") else f"Darvin 起点 direction ({id_d}) 与任务 direction ({s_dir}) 冲突，已关闭自动择优"})
                    else:
                        sp.update({"direction": id_d, "direction_source": "startpoint", "direction_warning": None} if id_d is not None else {"direction": s_dir, "direction_source": s_dsrc, "direction_warning": s_dwarn})
                    for dk, dv in (("metric", s_met), ("fixed_split", None), ("competition_type", rk), ("readonly_mounts", []), ("stripped_carryover_mounts", [])):
                        sp.setdefault(dk, dv)
                rdefs = dict(spec.get("defaults") or {})
                dtmo = S._resolve_task_timeouts(slug, "darvin", task_defaults=_extract_timeouts(rdefs) or _extract_timeouts(spec))
                defs = {k: v for k, v in {**rdefs, **tb_defs, "score_timeout": dtmo["score_timeout"], "delivery_timeout": dtmo["delivery_timeout"], "startpoint_id": sps[0]["id"], "gateway_profile": gw_def, "dev_brief_id": "none", "tree_enabled": False, "tree_source_id": "none", "dr_allowed_providers": ["chatgpt_dr"], "dr_allow_follow_up": False, "tree_writeback_enabled": False, "memory_sources": [], "memory_delivery_mode": "manual", "context_auto_compact": True, "context_reset_interval_min": 0, "context_reset_context_tokens": 0, "post_run_save_assets": True, "subagent_gateway_profile": gw_def, **({"resume_run_id": ""} if rk == "darvin_ppt322_gen2" else {})}.items() if not k.startswith("batch_llm_")}
                for dk, dv in (("judge_preset", S._DEFAULT_DARVIN_JUDGE_PRESET), ("judge_route_mode", Q.ROUTE_PERSONAL_THEN_RSI), ("subagent_route_mode", Q.ROUTE_PERSONAL_THEN_RSI), ("personal_reserve_credits", Q.default_reserve_for_window(self._active_phanthy_window_kind())), ("post_run_notify", True)):
                    defs.setdefault(dk, dv)
                dcaps = ST.resolve_runner_capabilities(sc, workdir=wd, line="darvin", lock_file=lf)
                caps = {"gpu_policy": str(spec.get("gpu_policy") or "optional"), "multi_gpu": False, "max_gpus": int(spec.get("max_gpus") if spec.get("max_gpus") is not None else (1 if rk == "darvin_ppt322_gen2" else 0)), "min_free_gib_floor": int(spec.get("min_free_gib_floor") if spec.get("min_free_gib_floor") is not None else (4 if rk == "darvin_ppt322_gen2" else 0)), "supports_dynamic_gpu_borrow": False, "dynamic_gpu_borrow_reason": "Darvin 服务包使用本机专用 GPU 或 CPU", "auth_mode_locked": spec.get("auth_mode_locked"), "astra63": S.astra63.declared(spec), "early_finish_locked": None, "web_search_authorized": True, "supports_l1_search": True, "supports_fetch": True, "supports_paper": True, "supports_l2_egress": True, "supports_l3_dr": True, "supported_dr_providers": list(dcaps["supported_dr_providers"]), "supports_dr_follow_up": bool(dcaps["supports_dr_follow_up"]), "supports_alt_worker": True, "supports_default_skills": True, "tree_locked": False, "vision_can_disable": bool(spec.get("vision_can_disable", False)), "supports_host_profile": True, "supports_greenfield": bool(spec.get("supports_greenfield", False)), "supports_resume": bool(spec.get("supports_resume", rk == "darvin_ppt322_gen2")), "supports_auto_u_local": True, "supports_memory_v2": dcaps["supports_memory_v2"], "supports_context_reset": dcaps["supports_context_reset"], "supports_pool_routing": dcaps["supports_pool_routing"], "capabilities_source": dcaps["source"], "preflight_mode": "host_profile", "clean_startpoint_id": None, "warm_startpoint_id": sps[0]["id"], "resume_mode_label": spec.get("resume_mode_label"), **stop_sem, **({"fixed_worker": str(spec["fixed_worker"])} if spec.get("fixed_worker") else {})}
                ent = {"id": tid, "line": "darvin", "name": str(spec.get("name") or tid), "slug": slug, "subnet_id": spec.get("subnet_id"), "metric": s_met, "direction": s_dir, "direction_source": s_dsrc, "direction_warning": s_dwarn, "online_submit_enabled": False, "runner_kind": rk, "pack": spec.get("pack"), "python_path": tpy, "script_path": sc, "workdir": wd, "lock_file": lf, "output_root": self.darvin_output_root, "image_receipts": img_recs, "image_profile_options": off_opts, "startpoints": sps, "briefs": self._discover_readonly_briefs(slug, gen2_runs=gen2_runs, line="darvin"), "trees": {e["run_id"]: e for e in M.discover_published_trees(competition=slug, output_root=self.darvin_output_root, gen2_state_dir=self.gen2_state_dir, gen2_runs=gen2_runs, line="darvin", expected_metric=s_met, expected_target_id=tid, agent_only=True)}, "resumable_runs": resumable, "defaults": defs, "supported_params": supp, "capabilities": caps, **({"dev_dir": dev_d} if dev_d else {}), **({"supports_dr": bool(spec.get("supports_dr_when_primary_workdir", True)) and used_pri} if rk == "darvin_word_delivery_gen2" else {})}
                if tp:
                    ent["tree_path"] = tp
                    for b in (wd, self.darvin_workspace_root):
                        with contextlib.suppress(OSError, ValueError):
                            ent["tree_source_label"] = str(tp.resolve().relative_to(b.resolve()))
                            break
                ent["memory_sources_internal"] = M.build_target_memory_sources(ent, gen2_runs=gen2_runs, gen2_state_dir=self.gen2_state_dir, output_root=self.darvin_output_root)
                targets[tid] = ent
                seen.add(tid)
            except Exception as exc:
                _LOGGER.warning("Skipping malformed Darvin target %r: %s", spec.get("id"), exc)

    def _build_internal_registry(self, *, gen2_runs: Sequence[Dict[str, Any]] = (), sd_states: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        env_profs, img_recs = self._discover_env_profiles(), self._discover_image_receipts()
        ksc = self.kaggle_repo_dir / ("scripts/ouroboros_run.py" if (self.kaggle_repo_dir / "scripts/ouroboros_run.py").is_file() else "scripts/gen2_run.py")
        kpy, dpy = self.kaggle_repo_dir / ".venv/bin/python", self.darvin_repo_dir / ".venv/bin/python"
        if sd_states is None:
            with self._lock:
                sd_states = self._query_systemd_units_batch([str(j.get("unit_name") or "") for j in self._jobs[:60] if j.get("action") == "start" and j.get("unit_name")])
        targets, by_comp = {}, {}
        kimg = [{"value": k, "label": img_recs[k]["label"]} for k in ("full", "vllm") if k in img_recs] or [{"value": "full", "label": "full (gen2-dev:full · 缺少本地回执)"}]
        for td in (sorted(self.kaggle_tasks_dir.iterdir()) if self.kaggle_tasks_dir.is_dir() else ()):
            if not td.name.startswith(("_", ".")) and (rtd := ST._safe_resolve_under(td, [self.kaggle_tasks_dir], expect="dir")) and (cp := ST._safe_resolve_under(rtd / "kaggle_contract.json", [rtd], expect="file")) and (doc := ST._read_json_safe(cp)) and doc.get("competition"):
                by_comp.setdefault(str(doc["competition"]).strip(), []).append((rtd, doc))
        k_stop, k_caps, k_supp = S._stop_semantics_for_line("kaggle"), ST.resolve_runner_capabilities(ksc, workdir=self.kaggle_repo_dir, line="kaggle"), [p["key"] for p in S._PARAM_SCHEMA_LIST if "kaggle" in p["lines"]]
        k_schema_defs = {k: (list(S._PARAM_BY_KEY[k]["default"]) if isinstance(S._PARAM_BY_KEY[k]["default"], list) else S._PARAM_BY_KEY[k]["default"]) for k in k_supp if k not in ("asset_policy", "disable_test_account_final")}
        def_gw = "rsi-lab-kaggle-provider" if env_profs.get("rsi-lab-kaggle-provider", {}).get("has_model_gateway") else next((pid for pid, p in env_profs.items() if p.get("has_model_gateway")), "")
        _seed_bad = lambda d: "T0 分数缺失或与 VALIDATION_LOCK 不符" if (d.get("type") == "type_c" and d.get("validation_root") and d.get("t0_dev_score") is not None and (not isinstance(tb := (ST._read_json_safe(Path(d["validation_root"]) / "VALIDATION_LOCK.json") or {}).get("t0_baseline"), dict) or type(sc := tb.get("dev_score")) not in (int, float) or not math.isfinite(sc) or sc != d["t0_dev_score"])) else None
        for comp, items in sorted(by_comp.items()):
            issues = {td: _seed_bad(doc) for td, doc in items}
            s_items = sorted(items, key=lambda x: (x[1].get("workspace_snapshot") is None, not issues[x[0]], x[0].stat().st_mtime, ST._natural_sort_key(x[0].name)), reverse=True)
            ldir, ldoc = s_items[0]
            if ldoc.get("workspace_snapshot") is not None:
                continue
            tid, pdoc = f"kaggle:{comp}", ST._read_json_safe(ldir / "platform_config.json") or {}
            apol = ldoc.get("account_policy") if isinstance(ldoc.get("account_policy"), dict) else {}
            ap_accts, alw_a = {str(k).strip().lower() for k in (apol.get("accounts") or {}) if str(k).strip()}, [str(x).strip().lower() for x in (pdoc.get("allowed_accounts") or []) if str(x).strip()]
            main_only = ap_accts == {S._KAGGLE_MAIN_ACCOUNT} and (not alw_a or set(alw_a) == {S._KAGGLE_MAIN_ACCOUNT})
            pool = self._discover_kaggle_accounts(competition=comp, task_accounts_file=Path(str(pdoc["accounts_file"])) if pdoc.get("accounts_file") else None, daily_limit=int(apol.get("daily_limit") or 5), main_only=main_only)
            sps = []
            for idx, (td, doc) in enumerate(s_items):
                t0s, gcfg, mb = doc.get("t0_dev_score"), (doc.get("gpu") if isinstance(doc.get("gpu"), dict) else {}), (doc.get("model_budget") if isinstance(doc.get("model_budget"), dict) else {})
                pr = mb.get("pricing") if isinstance(mb.get("pricing"), dict) else {}
                ban = "快照对照仅限本地，禁止平台提交" if doc.get("workspace_snapshot") is not None else M.contract_forbids_platform_submission(doc, td / "rules.md")
                pl = ST._read_json_safe(td / "platform_config.json") or {}
                sa, sal = {str(k).strip().lower() for k in ((doc.get("account_policy") or {}).get("accounts") or {}) if str(k).strip()}, [str(x).strip().lower() for x in (pl.get("allowed_accounts") or []) if str(x).strip()]
                sp_mo = sa == {S._KAGGLE_MAIN_ACCOUNT} and (not sal or set(sal) == {S._KAGGLE_MAIN_ACCOUNT})
                rom = doc.get("readonly") if isinstance(doc.get("readonly"), dict) else {}
                rok, (sd, sds, sdw) = sorted(str(k) for k in rom if str(k).strip()), _resolve_kaggle_direction(doc, td)
                sps.append({"id": f"task:{td.name}", "label": ("[快照恢复] " if doc.get("workspace_snapshot") is not None else "") + f"{td.name}{'（默认）' if idx == 0 else ''}{f' · T0={t0s:.5g}' if isinstance(t0s, (int, float)) else ''}{f' · {issues[td]}' if issues[td] else ''}", "kind": "kaggle_task_contract", "startpoint_kind": "history_carryover", "task_dir": str(td), "contract_path": str(td / "kaggle_contract.json"), "platform_config_path": str(td / "platform_config.json"), "asset_policy_path": str(td / "asset_policy.json") if (td / "asset_policy.json").is_file() else None, "rules_path": str(td / "rules.md"), "t0_dev_score": t0s, "t0_entry": str(doc.get("t0_entry") or "").strip() or None, "metric": str(doc.get("metric") or "").strip() or None, "direction": sd, "direction_source": sds, "direction_warning": sdw, "fixed_split": str(doc.get("fixed_split") or "").strip() or None, "competition_type": str(doc.get("type") or "").strip() or None, "readonly_mounts": rok, "carryover_mounts": [k for k in rok if any(tok in f"{k} {Path(str(rom[k])).name}".lower() for tok in S._CARRYOVER_MOUNT_TOKENS)], "stripped_carryover_mounts": [], "round_id": doc.get("round_id") or td.name, "auth_mode": str(doc.get("auth_mode") or "subscription"), "pi_api": str(doc.get("pi_api") or "openai-responses"), "model": str(pr.get("model") or doc.get("model") or "gpt-6.2-astra"), "contract_subagent": mb.get("subagent_model"), "allowed_models": list(mb.get("allowed_models") or ()), "astra63": bool(S.astra63.binding(td / "kaggle_contract.json", doc)), "submission_deadline": doc.get("submission_deadline"), "min_free_gib": float(gcfg.get("min_free_gib") or 16), "gpu_count": int(gcfg.get("gpu_count") or 1), "online_tools": [str(x) for x in (doc.get("online_tools") or []) if isinstance(x, str)], "account_allowlist": list(pl.get("allowed_accounts") or ()), "test_pool": (not ban and not sp_mo and doc.get("type") == "direct_zip"), "platform_submissions_disabled": ban is not None, "platform_submissions_disabled_reason": ban, "has_valid_seed": not issues[td], "snapshot": doc.get("workspace_snapshot") is not None, "eval_timeouts": _extract_timeouts(doc)})
            warm_id, clean_id, lsp = sps[0]["id"], f"clean:{ldir.name}", sps[0]
            t0e = str(ldoc.get("t0_entry") or "candidate.py").strip() or "candidate.py"
            cseed, rro = self._ensure_kaggle_clean_seed(comp, t0e), (ldoc.get("readonly") if isinstance(ldoc.get("readonly"), dict) else {})
            pub_alw = sorted(str(k) for k, v in rro.items() if not any(tok in f"{k} {Path(str(v)).name}".lower() for tok in S._CARRYOVER_MOUNT_TOKENS))
            sps.append({"id": clean_id, "label": f"空白起步骨架 · {comp}" if cseed else f"缺少空白骨架 · {ldir.name}（暂不可用）", "kind": "kaggle_clean_seed", "startpoint_kind": "clean_skeleton" if cseed else "missing_clean_skeleton", "startpoint_path": str(cseed) if cseed else None, "has_valid_seed": cseed is not None, "public_data_allowlist": pub_alw, "readonly_mounts": list(pub_alw), "stripped_carryover_mounts": [k for k in sorted(str(x) for x in rro if str(x).strip()) if k not in set(pub_alw)], "t0_entry": t0e, "t0_dev_score": None, "round_id": f"{ldir.name}-clean", "online_tools": list(lsp["online_tools"]), **{k: lsp.get(k) for k in _CLEAN_SP_COPY_KEYS}})
            briefs, trees = self._discover_readonly_briefs(comp, gen2_runs=gen2_runs), {}
            for td, doc in s_items:
                for tr in M.discover_published_trees(competition=comp, output_root=self.kaggle_output_root, gen2_state_dir=self.gen2_state_dir, gen2_runs=gen2_runs, expected_contract_doc=doc):
                    trees.setdefault(tr["run_id"], {**tr, "startpoint_ids": []})["startpoint_ids"].extend(["task:" + td.name] + ([clean_id] if td == ldir else []))
                if (hcfg := self.kaggle_tasks_dir / "_solver_handoffs" / f"{td.name}.json").is_file() and isinstance(h := ST._read_json_safe(hcfg), dict) and h.get("task") == td.name and all(isinstance(h.get(k), str) and h[k] for k in ("label", "source_run", "skill", "skills_dir")):
                    if b := next((x for x in briefs if x["source_label"] == f"{h['source_run']}/u-local/DEV_BRIEF_NEXT.md"), None):
                        briefs.append({**b, "id": "handoff:" + hashlib.sha256(hcfg.read_bytes()).hexdigest(), "label": h["label"], "handoff": h, "config_file": hcfg})
            mb, gc = (ldoc.get("model_budget") if isinstance(ldoc.get("model_budget"), dict) else {}), (ldoc.get("gpu") if isinstance(ldoc.get("gpu"), dict) else {})
            sub_m, cmf, ws_auth = str(mb.get("subagent_model") or "phanrouter-PR-O-6.2-sol"), float(gc.get("min_free_gib") or 16), "web_search" in lsp["online_tools"]
            def_srch = "rsi-lab-provider" if (ws_auth and env_profs.get("rsi-lab-provider", {}).get("has_search_keys")) else next((pid for pid, p in env_profs.items() if ws_auth and p.get("has_search_keys")), "none")
            ttmo = S._resolve_task_timeouts(comp, "kaggle", task_defaults=_extract_timeouts(ldoc))
            defs = {**k_schema_defs, "startpoint_id": warm_id, "isolate_cache": True, "image_profile": kimg[0]["value"], "seal_buffer": int(ldoc.get("seal_buffer_sec") or 1800), "subagent_max_cost_usd": float(mb.get("subagent_max_cost_usd") or 250.0), "score_timeout": ttmo["score_timeout"], "delivery_timeout": ttmo["delivery_timeout"], "gpus": int(gc.get("gpu_count") or 1), "min_free_gib": int(cmf) if cmf.is_integer() else cmf, "auth_mode": lsp["auth_mode"], "model": lsp["model"], "gateway_profile": def_gw, "subagent_enabled": bool(sub_m), "subagent_model": sub_m, "personal_reserve_credits": Q.default_reserve_for_window(self._active_phanthy_window_kind()), "subagent_gateway_profile": def_gw, "l1_search_enabled": ws_auth, "search_profile": def_srch}
            sel_a = str(apol.get("selected_account") or "").strip().lower()
            t_ent = {"id": tid, "line": "kaggle", "name": comp, "slug": comp, "metric": ldoc.get("metric"), "direction": lsp["direction"], "direction_source": lsp["direction_source"], "direction_warning": lsp["direction_warning"], "competition_type": str(ldoc.get("type") or "type_c"), "competition_deadline_utc": ldoc.get("submission_deadline"), "test_account": None if main_only else (sel_a or (alw_a[0] if alw_a else None)), "main_account_locked": S._KAGGLE_MAIN_ACCOUNT, "account_pool": pool, "online_submit_enabled": not lsp["platform_submissions_disabled"], "runner_kind": "kaggle_gen2_run", "python_path": kpy, "script_path": ksc, "workdir": self.kaggle_repo_dir, "output_root": self.kaggle_output_root, "image_receipts": img_recs, "image_profile_options": kimg, "startpoints": sps, "briefs": briefs, "trees": trees, "resumable_runs": self._discover_resumable_runs("kaggle", comp, gen2_runs=gen2_runs, sd_states=sd_states), "defaults": defs, "supported_params": k_supp, "capabilities": {"gpu_policy": "required", "multi_gpu": True, "max_gpus": 4, "min_free_gib_floor": cmf, "supports_dynamic_gpu_borrow": True, "dynamic_gpu_borrow_reason": None, "borrow_min_free_large_gib": S._BORROW_MIN_FREE_LARGE_GB, "borrow_min_free_small_gib": S._BORROW_MIN_FREE_SMALL_GB, "borrow_large_gpu_threshold_gib": S._BORROW_LARGE_GPU_THRESHOLD_GB, "borrow_max_util_pct": S._BORROW_MAX_UTIL_PCT, "auth_mode_locked": lsp["auth_mode"], "web_search_authorized": ws_auth, "platform_submissions_disabled": lsp["platform_submissions_disabled"], "platform_submissions_disabled_reason": lsp["platform_submissions_disabled_reason"], "tree_locked": False, "vision_can_disable": True, "supports_host_profile": True, "supports_greenfield": True, "supports_resume": True, "supports_memory_v2": k_caps["supports_memory_v2"], "supports_context_reset": k_caps["supports_context_reset"], "supports_pool_routing": k_caps["supports_pool_routing"], "supported_dr_providers": list(k_caps["supported_dr_providers"]), "supports_dr_follow_up": bool(k_caps["supports_dr_follow_up"]), "capabilities_source": k_caps["source"], "preflight_mode": "host_profile", "clean_startpoint_id": clean_id, "warm_startpoint_id": warm_id, "resume_mode_label": "原地续跑 (--resume · 锁定原策略)", **k_stop}}
            t_ent["memory_sources_internal"] = M.build_target_memory_sources(t_ent, gen2_runs=gen2_runs, gen2_state_dir=self.gen2_state_dir, output_root=self.kaggle_output_root)
            targets[tid] = t_ent
        for t in targets.values():
            t["active_same_runs"] = (aruns := self._find_active_same_competition_runs(t, gen2_runs=gen2_runs, sd_states=sd_states))
            for a in t["account_pool"]:
                a["active_runs"] = [r["run_id"] for r in aruns if a["account"] in r["submission_accounts"]]
        gwc, srch_c = [pid for pid, p in env_profs.items() if p.get("has_model_gateway")], [pid for pid, p in env_profs.items() if p.get("has_search_keys")]
        dgw = next((k for k in ("rsi-research-provider", "rsi-lab-kaggle-provider") if k in gwc), gwc[0] if gwc else next(iter(env_profs), ""))
        dsrch = "rsi-lab-provider" if "rsi-lab-provider" in srch_c else (srch_c[0] if srch_c else "none")
        off_opts = [{"value": "office", "label": img_recs["office"]["label"] if "office" in img_recs else "office (gen2-dev:office · 缺少本地回执)"}]
        tb_params = [*_TOOL_DEFAULT_KEYS, "default_skills", "l1_search_enabled", "search_profile", "fetch_enabled", "paper_enabled", "l2_egress_enabled", "l2_allow_public", "l2_proxy_url", "l2_allowed_domains", "enable_dr", "dr_max_per_day", "dr_timeout", "dr_min_remaining", "alt_worker_enabled", "alt_worker_model", "post_run_auto_u_local"]
        tb_defs = {**{k: S._PARAM_BY_KEY[k]["default"] for k in tb_params}, "l1_search_enabled": dsrch != "none", "search_profile": dsrch}
        self._register_darvin_targets(targets, darvin_py=dpy, gw_def=dgw, img_recs=img_recs, off_opts=off_opts, tb_params=tb_params, tb_defs=tb_defs, stop_sem=S._stop_semantics_for_line("darvin"), gen2_runs=gen2_runs, sd_states=sd_states)
        return {"targets": targets, "env_profiles": env_profs, "image_receipts": img_recs, "gen2_runs": list(gen2_runs), "sd_states": sd_states}

    def get_catalog(self, *, machines: Sequence[Dict[str, Any]] = (), cockpit_available: bool = False, gen2_runs: Sequence[Dict[str, Any]] = (), probe_dr: bool = False) -> Dict[str, Any]:
        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        plist = [{"id": p["id"], "label": p["label"], "group": p["group"], "roles": list(p.get("roles") or ()), "has_model_gateway": bool(p.get("has_model_gateway")), "has_search_keys": bool(p.get("has_search_keys")), "exists": True} for p in reg["env_profiles"].values()]
        gw_pl, srch_pl, alerts = [p for p in plist if p["has_model_gateway"]], [p for p in plist if p["has_search_keys"]], self.get_alerts()
        pub_targets = [
            {
                **{k: t.get(k) for k in ("id", "line", "name", "slug", "subnet_id", "metric", "direction", "direction_source", "direction_warning", "competition_type", "competition_deadline_utc", "test_account", "main_account_locked", "online_submit_enabled", "runner_kind", "tree_source_label")},
                **({"runner_script": Path(t["script_path"]).name, "pack": t.get("pack")} if t["line"] == "darvin" else {}),
                "account_pool": list(t.get("account_pool") or ()), "tree_source": t.get("tree_source") or "none", "tree_available": bool(t.get("tree_path") or t.get("trees")),
                "tree_sources": [{"id": rid, "label": f"来自 {e['source_label']}" + ("（保留原 T0）" if e.get("agent_tree_verified") and e.get("t0_promotion_action") != "promote" else ""), "startpoint_ids": e.get("startpoint_ids")} for rid, e in t.get("trees", {}).items()],
                "memory_sources": M.sanitize_public_memory_sources(t.get("memory_sources_internal") or ()), "capabilities": dict(t.get("capabilities") or {}), "defaults": dict(t["defaults"]), "supported_params": list(t["supported_params"]), "image_profile_options": list(t.get("image_profile_options") or ()),
                "startpoints": [{**{k: sp.get(k) for k in _SP_PUB_KEYS}, "startpoint_kind": sp.get("startpoint_kind") or "history_carryover", "readonly_mounts": list(sp.get("readonly_mounts") or ()), "stripped_carryover_mounts": list(sp.get("stripped_carryover_mounts") or ()), "astra63": bool(sp.get("astra63") or S.astra63.subscription_target(t)), "carryover_mounts": sp.get("carryover_mounts") or [], "asset_policy_available": bool(sp.get("asset_policy_path")), "platform_submissions_disabled": bool(sp.get("platform_submissions_disabled", False)), "snapshot": bool(sp.get("snapshot")), "has_valid_seed": sp.get("has_valid_seed", True)} for sp in t["startpoints"]],
                "dev_briefs": [{"id": b["id"], "label": b["label"], "kind": b["kind"], "source_label": b["source_label"], "size_bytes": b["size_bytes"], "has_tree": b["source_label"].split("/")[0] in t.get("trees", {}), "task_id": "task:" + b["handoff"]["task"] if b.get("handoff") else None, "mount": (b.get("handoff") or {}).get("mount_name"), "skill": Path(b["handoff"]["skill"]).name if b.get("handoff") else None} for b in t.get("briefs", ())],
                "resumable_runs": [{"run_id": r["run_id"], "phase": r["phase"], "worker": r.get("worker"), "resume_kind": r.get("resume_kind"), "label": r["label"], "score_timeout": _extract_timeouts(r.get("launch_policy"), frozen_field="score_timeout"), "delivery_timeout": _extract_timeouts(r.get("launch_policy"), frozen_field="delivery_timeout"), "gpu_borrow_mode": str((r.get("launch_policy") or {}).get("gpu_borrow_mode") or "dedicated"), "gpu_borrow_allow_idle_serving": bool((r.get("launch_policy") or {}).get("gpu_borrow_allow_idle_serving", False)), "gpu_borrow_max_concurrent_jobs": int((r.get("launch_policy") or {}).get("gpu_borrow_max_concurrent_jobs") or 1)} for r in t.get("resumable_runs", ())],
                "profiles": {"models": [m for m in S._KNOWN_MODELS if t["line"] != "darvin" or m["value"] != Q.DS1214] + ([S.astra63.OPTION] if (S.astra63.subscription_target(t) or any(sp.get("astra63") for sp in t["startpoints"])) else []), "gateway_profiles": gw_pl, "search_profiles": [{"id": "none", "label": "关闭 (默认)"}] + srch_pl},
            } for t in reg["targets"].values()
        ]
        return {"generated_at": round(self._clock(), 3), "lines": [{"id": "kaggle", "label": "Kaggle 实盘", "enabled": True, "reserved": False}, {"id": "darvin", "label": "Darvin 实盘", "enabled": True, "reserved": False}, {"id": "research", "label": "RSI 研究", "enabled": False, "reserved": True, "note": "架构已预留扩展位，本阶段先做 Kaggle + Darvin 双线实盘"}], "targets": pub_targets, "kaggle_accounts": self._discover_kaggle_accounts(), "l2_proxy_presets": list(S._L2_PROXY_PRESETS), "judge_presets": list(S._DARVIN_JUDGE_PRESET_OPTIONS), "pool_routing_catalog": Q.export_pool_routing_catalog(window_kind=self._active_phanthy_window_kind()), "views": self.get_views(), "templates": self.get_templates().get("templates", []), "alerts_summary": {"unread_count": alerts["unread_count"], "recent": alerts["alerts"][:8]}, "machines": {"cockpit_available": bool(cockpit_available), "items": list(machines)}, "services": {"deep_research": self._dr_health_fetcher(self.dr_health_url, 2.0) if probe_dr else {"ok": None, "probed": False, "url": self.dr_health_url, "detail": "on_demand_probe_only"}, "cockpit": {"ok": bool(cockpit_available)}, "systemd_user": self._probe_systemd_user(), "kaggle_python": self._probe_python(self.kaggle_repo_dir / ".venv/bin/python"), "darvin_python": self._probe_python(self.darvin_repo_dir / ".venv/bin/python"), "pi_ultra": self._pi_ultra_snapshot()}, "param_groups": list(S._PARAM_GROUPS), "param_schema": list(S._PARAM_SCHEMA_LIST), "view_presets": {"essential": [p["key"] for p in S._PARAM_SCHEMA_LIST if p["tier"] == "essential"], "standard": [p["key"] for p in S._PARAM_SCHEMA_LIST if p["tier"] in ("essential", "standard")], "all": [p["key"] for p in S._PARAM_SCHEMA_LIST]}}

    def _reconstruct_resume_locks(self, rt: Dict[str, Any], *, line: str = "kaggle") -> Dict[str, Any]:
        lp, jdoc = (rt.get("launch_policy") if isinstance(rt.get("launch_policy"), dict) else {}), (rt.get("judge_doc") if isinstance(rt.get("judge_doc"), dict) else {})
        rdoc = (ST._read_json_safe(Path(rt["private_dir"]) / "RUN.json") or {}) if rt.get("private_dir") else {}
        orig_prof = ST._read_json_safe(Path(str(rt["run_dir"])) / "public-config" / "launch_profile.json") if rt.get("run_dir") else None
        locks: Dict[str, Any] = {
            **({"worker": str(rt["worker"])} if rt.get("worker") else {}),
            **{k: str(v) for k in ("auth_mode", "model", "thinking", "quota_policy") if (v := lp.get(k) or ((orig_prof or {}).get("model_routing") or {}).get(k))},
            **{k: str(lp[k]) for k in ("image_profile", "gpu_borrow_mode") if lp.get(k)},
            **({"gpu_borrow_allow_idle_serving": bool(lp["gpu_borrow_allow_idle_serving"])} if "gpu_borrow_allow_idle_serving" in lp else {}),
            **({"gpu_borrow_max_concurrent_jobs": int(lp["gpu_borrow_max_concurrent_jobs"] or 1)} if "gpu_borrow_max_concurrent_jobs" in lp else {}),
            **{tk: fv for tk in ("score_timeout", "delivery_timeout") if (fv := _extract_timeouts(lp, frozen_field=tk)) is not None},
        }
        if line == "kaggle" and isinstance(jdoc.get("kaggle"), dict):
            rt.update({rk: str(jdoc["kaggle"][ck]) for ck, rk in (("contract_path", "original_contract_path"), ("platform_config_path", "original_platform_config_path"), ("rules_path", "original_rules_path")) if jdoc["kaggle"].get(ck)})
        if isinstance(hs := rdoc.get("host_snapshot"), dict) and hs.get("snapshot_path"):
            if sres := ST._resolve_snapshot_script_under_run(hs["snapshot_path"], run_dir=Path(str(rt["run_dir"])), allowed_roots=[self.kaggle_output_root if line == "kaggle" else self.darvin_output_root]):
                rt["snapshot_dir"], rt["snapshot_script"] = str(sres[0]), str(sres[1])
            else:
                rt["snapshot_script_error"] = "invalid_or_escaped_snapshot_path"
        M.populate_resume_original_tree_path(resume_target=rt, orig_profile=orig_prof, lp=lp, judge_json=jdoc, locks=locks, line=line, kaggle_memory_dir=self.kaggle_memory_dir)
        locks.update(M.extract_frozen_memory_context_locks(lp, orig_prof, rt))
        return locks

    def _build_gen2_profile(self, *, target: Dict[str, Any], startpoint: Dict[str, Any], resume_target: Optional[Dict[str, Any]], brief_obj: Optional[Dict[str, Any]], resolved: Dict[str, Any], env_profs: Dict[str, Dict[str, Any]], run_id: str, run_dir: Path, profile_id: str, wb_downgraded: bool, eff_kc: Dict[str, Any], emit_borrow: bool, emit_borrow_c: bool, emit_mem: bool, emit_pool: bool, pool_doc: Optional[Dict[str, Any]], mem_plan: Optional[Dict[str, Any]], meta_dir: Path, eff_tmo: Dict[str, int]) -> Dict[str, Any]:
        line, smode, caps = target["line"], str(resolved.get("start_mode") or "warm"), target.get("capabilities") or {}
        tree_en, wb_en = bool(resolved.get("tree_enabled", False)), bool(resolved.get("tree_writeback_enabled", False) and not wb_downgraded)
        if line == "kaggle":
            cp, pp, rp, cdoc = eff_kc.get("contract_p"), eff_kc.get("plat_p"), eff_kc.get("rules_p"), eff_kc.get("contract_doc") or {}
            tree_str = str(ktp) if (tree_en and (ktp := (eff_kc.get("tree_res") or {}).get("path"))) else None
            tblock = {"competition_or_board": str(target["slug"]), "contract_path": str(cp) if (cp and cp.is_file()) else None, "platform_config_path": str(pp) if (pp and pp.is_file()) else None, "rules_path": str(rp) if (rp and rp.is_file()) else None, "task": "kaggle", "mode": "live", "competition_deadline_utc": str(cdoc.get("submission_deadline") or target.get("competition_deadline_utc") or "") or None, "final_slots": int(resolved.get("final_slots") or 2)}
            pi_api = str(cdoc.get("pi_api") or startpoint.get("pi_api") or "openai-responses")
        else:
            rt_raw = resume_target.get("original_tree_path") if (smode == "resume" and resume_target and resume_target.get("original_tree_path")) else target.get("tree_path")
            tree_str = str(Path(str(rt_raw)).resolve()) if (tree_en and rt_raw and Path(str(rt_raw)).is_file()) else None
            off_id = ((target.get("image_receipts") or {}).get("office") or {}).get("image_id")
            tblock = {"competition_or_board": str(target["slug"]), "dev_dir": str(target["dev_dir"]) if target.get("dev_dir") else None, "truth_path": str(target["truth_path"]) if target.get("truth_path") else None, "lock_file": str(target["lock_file"]) if target.get("lock_file") else None, **({"expected_image_id": str(off_id)} if target.get("runner_kind") in ("darvin_ppt322_gen2", "darvin_word_delivery_gen2") and off_id else {}), **({"baseline_manifest": str(startpoint["baseline_manifest"])} if target.get("runner_kind") == "darvin_ppt322_gen2" and startpoint.get("baseline_manifest") else {})}
            pi_api = "openai-responses"
        brief_str = str(Path(brief_obj["path"]).resolve()) if (brief_obj and Path(brief_obj["path"]).name == "DEV_BRIEF_NEXT.md") else None
        bmode = str(resolved.get("gpu_borrow_mode") or "dedicated") if caps.get("supports_dynamic_gpu_borrow") else "dedicated"
        cpu_b, idx_raw = bool(caps.get("supports_dynamic_gpu_borrow")) and bmode == "cpu_dynamic_borrow", str(resolved.get("gpu_indices") or "").strip()
        g_idx = None if cpu_b else ([int(x) for x in idx_raw.split(",") if x.strip()] if idx_raw else None)
        img_p, fs_raw = str(resolved.get("image_profile") or "full"), str(resolved.get("frozen_snapshot") or "auto")
        rec = (target.get("image_receipts") or {}).get(img_p)
        rblock: Dict[str, Any] = {"worker": str(resolved.get("worker") or caps.get("fixed_worker") or "auto"), "gpu_enabled": False if cpu_b else bool(resolved.get("gpu_enabled", line == "kaggle")), "gpus": 0 if cpu_b else int(resolved.get("gpus") or (len(g_idx) if g_idx else 1)), "gpu_indices": g_idx, "min_free_gib": float(resolved.get("min_free_gib") if resolved.get("min_free_gib") is not None else (S._borrow_default_min_free_gib() if cpu_b else 16.0)), "cpus": int(resolved.get("cpus") or (16 if line == "kaggle" else 4)), "memory_gib": int(resolved.get("memory_gib") or (64 if line == "kaggle" else 16)), "shm_gib": int(resolved.get("shm_gib") or (16 if line == "kaggle" else 4)), "pids": int(resolved.get("pids") or (1024 if line == "kaggle" else 512)), "image_profile": img_p if img_p in ("full", "vllm") else "full", "image": (str(rec["tag"]) if (rec and rec.get("tag")) else "gen2-dev:office") if img_p == "office" else None, "image_manifest": str(rec["receipt_path"]) if (line == "kaggle" and rec and rec.get("receipt_path") and Path(rec["receipt_path"]).is_file()) else None, "frozen_snapshot": (True if fs_raw == "on" else (False if fs_raw == "off" else None)) if line == "kaggle" else None, **({"gpu_borrow_mode": bmode, "gpu_borrow_allow_idle_serving": bool(resolved.get("gpu_borrow_allow_idle_serving", False)), **({"gpu_borrow_max_concurrent_jobs": int(resolved.get("gpu_borrow_max_concurrent_jobs") or 1) if cpu_b else 1} if emit_borrow_c else {})} if emit_borrow else {}), **({"default_skills": bool(resolved.get("default_skills", True))} if line == "darvin" else {})}
        sub_on, srm = bool(resolved.get("subagent_enabled", False)), str(resolved.get("subagent_route_mode") or "").strip()
        sub_up = ("subscription" if (emit_pool and sub_on and srm == Q.ROUTE_SUBSCRIPTION_ONLY) else ("pool_routing" if (emit_pool and sub_on and srm in (Q.ROUTE_PERSONAL_THEN_RSI, Q.ROUTE_PERSONAL_THEN_SUBSCRIPTION, Q.ROUTE_PERSONAL_ONLY)) else ("gateway" if (line == "darvin" and sub_on) else str(resolved.get("subagent_upstream") or ("gateway" if line == "kaggle" else "inherit")))))
        amode, qpol = str(resolved.get("auth_mode") or caps.get("auth_mode_locked") or "gateway"), str(resolved.get("quota_policy") or "pause")
        gwp = str(env_profs[resolved["gateway_profile"]]["path"]) if str(resolved.get("gateway_profile") or "") in env_profs else None
        sgwp_id = str(resolved.get("subagent_gateway_profile") or "")
        sgwp = str(env_profs[sgwp_id]["path"]) if (sub_on and (sub_up in ("gateway", "pool_routing") or line == "darvin") and sgwp_id in env_profs and env_profs[sgwp_id].get("has_model_gateway")) else None
        vis_r, l1_on, l2_on, l3_on = str(resolved.get("vision") or "auto"), bool(resolved.get("l1_search_enabled", False)), bool(resolved.get("l2_egress_enabled", False)), bool(resolved.get("enable_dr", False) and int(resolved.get("dr_max_per_run", 0)) > 0)
        sp_id_s = str(resolved.get("search_profile") or "none")
        net_blk = {"l1_search": {"enabled": l1_on, "max_calls_per_run": int(resolved.get("l1_max_calls_per_run", 0)) if l1_on else 0, "search_env_file": str(env_profs[sp_id_s]["path"]) if (sp_id_s != "none" and sp_id_s in env_profs) else None}, "l2_egress": {"enabled": l2_on, "allow_public": bool(resolved.get("l2_allow_public", False)) if l2_on else False, "proxy_url": str(resolved.get("l2_proxy_url") or "").strip() or None, "allowed_domains": S._parse_domain_list(resolved.get("l2_allowed_domains") or ""), "blocked_domains": [], "ports": [80, 443]}, "l3_dr": {"enabled": l3_on, "default_provider": resolved.get("dr_default_provider", S._PARAM_BY_KEY["dr_default_provider"]["default"]), "allowed_providers": list(resolved.get("dr_allowed_providers", S._PARAM_BY_KEY["dr_allowed_providers"]["default"])), "allow_follow_up": bool(resolved.get("dr_allow_follow_up", True)), "max_per_run": int(resolved.get("dr_max_per_run", 0)) if l3_on else 0, "max_per_day": int(resolved.get("dr_max_per_day") or 50), "timeout_sec": float(resolved.get("dr_timeout") or 2400.0), "min_remaining_sec": float(resolved.get("dr_min_remaining") if resolved.get("dr_min_remaining") is not None else 600.0), "health_url": self.dr_health_url, "web_research_bin": str(self.web_research_bin)}, "fetch": {"enabled": bool(resolved.get("fetch_enabled", l1_on))}, "paper": {"enabled": bool(resolved.get("paper_enabled", l1_on))}}
        if mem_plan is not None:
            brief_str = str(mem_plan["effective_brief_path"]) if mem_plan.get("effective_brief_path") else None
            tree_en, tree_str = (True, str(mem_plan["ordered_trees"][0]["path"]) if len(mem_plan["ordered_trees"]) == 1 else str((meta_dir / "merged_memory" / "TREE.md").resolve())) if mem_plan.get("ordered_trees") else (False, None)
        sp_blk: Dict[str, Any] = {"mode": smode, "startpoint_id": str(startpoint["id"]), "startpoint_path": str(startpoint["startpoint_path"]) if startpoint.get("startpoint_path") else None, "startpoint_kind": str(startpoint.get("startpoint_kind") or "history_carryover"), "resume_run_dir": str(Path(resume_target["run_dir"]).resolve()) if (smode == "resume" and resume_target and resume_target.get("run_dir")) else None, "tree_enabled": tree_en, "tree_path": tree_str, "tree_writeback_enabled": wb_en, "dev_brief_next_path": brief_str, "isolate_cache": bool(resolved.get("isolate_cache", smode == "greenfield")), **({"public_data_allowlist": list(startpoint["public_data_allowlist"])} if (line == "kaggle" and startpoint.get("public_data_allowlist") is not None) else {})}
        if target.get("runner_kind") == "darvin_word_delivery_gen2":
            sp_blk.update({pk: str(startpoint[sk]) for sk, pk in (("expected_sha256", "expected_candidate_sha256"), ("receipt_path", "startpoint_receipt_path")) if startpoint.get(sk)})
        elif target.get("runner_kind") == "darvin_ppt322_gen2":
            sp_blk.update({**({"baseline_manifest": str(startpoint["baseline_manifest"])} if startpoint.get("baseline_manifest") else {}), **({pk: str(resume_target[rk]) for rk, pk in (("run_id", "resume_from_run_id"), ("run_dir", "resume_from_run_dir"), ("private_dir", "resume_from_private_dir"), ("session_id", "resume_session_id")) if resume_target.get(rk)} if (smode == "resume" and resume_target) else {})})
        sub_en = bool(resolved.get("enable_platform", False)) if line == "kaggle" else False
        sub_accts = list(resolved.get("submission_accounts") or ()) if sub_en else []
        alt_m = str(resolved.get("alt_worker_model") or "claude-opus-5-5").strip()
        prof: Dict[str, Any] = {"schema_version": S._PROFILE_SCHEMA_VERSION, "line": "kaggle-live" if line == "kaggle" else "darvin", "profile_id": profile_id, "run_id": run_id, "run_dir": str(run_dir), "state_root": str(self.gen2_state_dir), "target": tblock, "startpoint": sp_blk, "resources": rblock, "timing_budget": {"seconds": int(resolved.get("seconds") or 3600), "seal_buffer": int(resolved.get("seal_buffer") or 300), "early_finish": str(resolved.get("early_finish") or "deny"), "score_timeout": eff_tmo["score_timeout"], "delivery_timeout": eff_tmo["delivery_timeout"], "eval_concurrency": int(resolved.get("eval_concurrency") or 1), "crash_limit": int(resolved.get("crash_limit") if resolved.get("crash_limit") is not None else (2 if line == "kaggle" else 1)), "max_cost_usd": str(resolved["max_cost_usd"]) if resolved.get("max_cost_usd") is not None else None, "subagent_max_cost_usd": float(resolved["subagent_max_cost_usd"]) if (sub_on and (line == "darvin" or sub_up in ("gateway", "pool_routing")) and resolved.get("subagent_max_cost_usd") is not None) else None, "max_requests": int(resolved["max_requests"]) if resolved.get("max_requests") is not None else None}, "model_routing": {"auth_mode": amode, "model": str(resolved.get("model") or target["defaults"].get("model") or "gpt-6.2-astra"), "pi_api": pi_api, "thinking": str(resolved.get("thinking") or ("high" if line == "kaggle" else "medium")), "gateway_env_file": gwp if amode == "gateway" else None, "auth_header": "bearer", "fallback_gateway_env": gwp if (amode == "subscription" and qpol == "fallback_gateway") else None, "subagent_enabled": sub_on, "subagent_model": str(resolved.get("subagent_model") or "") or None if sub_on else None, "subagent_upstream": sub_up if sub_on else "inherit", "subagent_gateway_env": sgwp, "subagent_thinking": str(resolved.get("subagent_thinking") or "") or None if sub_on else None, "quota_policy": qpol, "quota_limit": float(resolved.get("quota_limit") or 0.0), "vision": True if vis_r == "on" else (False if vis_r == "off" else None)}, "network_research": net_blk, "network": net_blk, "submission": {"enabled": sub_en and bool(sub_accts), "accounts": sub_accts, "allow_main_account_explicit_ack": bool(resolved.get("allow_main_account_explicit_ack", False)) if line == "kaggle" else False, **({"allow_test_account_final": False} if (line == "kaggle" and resolved.get("disable_test_account_final")) else {})}, "post_run": {"auto_u_local": bool(resolved.get("post_run_auto_u_local", True)), "update_tree_if_uncontested": bool(wb_en and not wb_downgraded), "notify_on_complete": bool(resolved.get("post_run_notify", True)), **({"save_assets": bool(resolved.get("post_run_save_assets", True) and bool(resolved.get("post_run_auto_u_local", True)))} if emit_mem else {})}, "alt_worker": {"enabled": bool(resolved.get("alt_worker_enabled", True)), "name": "alt-worker", "caller_scope": "director_only", "upstream": "gateway", "origin": "http://127.0.0.1:8789", "endpoint": "/v1/messages", "pi_api": "anthropic-messages", "auth_header": "x-api-key", "key_file": "~/.config/phanthy-local-api/api-key", "model": alt_m, "accepted_upstream_models": [alt_m], "max_calls_per_run": int(resolved.get("alt_worker_max_calls", S._PARAM_BY_KEY["alt_worker_max_calls"]["default"])), "max_concurrent_calls": 1, "min_remaining_total_credits": int(resolved.get("personal_reserve_credits") if resolved.get("personal_reserve_credits") is not None else Q.DEFAULT_PERSONAL_RESERVE_CREDITS), "quota_probe_url": "http://127.0.0.1:8789/v1/quota"}, **({"pool_routing": pool_doc} if (emit_pool and isinstance(pool_doc, dict) and pool_doc.get("roles")) else {}), **({"batch_llm": {"enabled": bool(resolved.get("batch_llm_enabled")), "endpoint_url": resolved["batch_llm_endpoint"], "model": resolved["batch_llm_model"], "api_key_file": "", "max_requests_per_run": int(resolved["batch_llm_max_requests"]), "max_tokens_per_run": 2000000, "max_cost_usd": float(resolved["batch_llm_max_cost_usd"]), "max_concurrency": 4, "timeout_sec": 120}, "asset_controls": {"automatic_enabled": bool(resolved.get("asset_policy") and resolved["asset_auto_enabled"]), "allow_remote_fetch": bool(resolved.get("asset_policy") and resolved["asset_auto_enabled"] and resolved["asset_allow_remote_fetch"])}, **({"asset_policy": resolved["asset_policy"]} if resolved.get("asset_policy") else {})} if line == "kaggle" else {})}
        return M.attach_memory_context_to_profile(prof, start_mode=smode, resume_target=resume_target, resolved=resolved, memory_plan=mem_plan, meta_dir=meta_dir) if emit_mem else prof

    def _append_gpu_checks(self, checks: List[Dict[str, Any]], *, target: Dict[str, Any], startpoint: Dict[str, Any], resolved: Dict[str, Any], machines: Sequence[Dict[str, Any]], cockpit_available: bool) -> None:
        caps, gpol, worker = target.get("capabilities") or {}, (target.get("capabilities") or {}).get("gpu_policy", "optional"), str(resolved.get("worker") or target["defaults"].get("worker") or "auto").lower()
        if gpol == "disabled":
            return _chk(checks, "gpu_capacity", "算力模式 (固定 CPU)", "pass", f"目标 {target['slug']} 固定运行于 {caps.get('fixed_worker', 'gpu16')} CPU 模式（不占用 GPU）。")
        if str(resolved.get("gpu_borrow_mode") or "dedicated") == "cpu_dynamic_borrow":
            checks.extend(S._build_borrow_gpu_checks(worker=worker, allow_idle=bool(resolved.get("gpu_borrow_allow_idle_serving", False)), min_free_gib=resolved.get("min_free_gib"), machines=machines, cockpit_available=cockpit_available, max_concurrent_jobs=int(resolved.get("gpu_borrow_max_concurrent_jobs") or 1)))
            return
        if not bool(resolved.get("gpu_enabled", gpol == "required")):
            return _chk(checks, "gpu_capacity", "算力模式 (CPU)", "pass", f"节点 {worker} · CPU 模式（不占用 GPU）。")
        cmf = float(startpoint.get("min_free_gib") or caps.get("min_free_gib_floor") or 16.0)
        mf, gneed, idx_raw = float(resolved.get("min_free_gib") or cmf), int(resolved.get("gpus") or 1), str(resolved.get("gpu_indices") or "").strip()
        idx_list = [int(x) for x in idx_raw.split(",") if x.strip()] if idx_raw else []
        if target["line"] == "kaggle" and mf < cmf:
            _chk(checks, "gpu_min_free_contract", "显存门槛与契约一致性", "fail", f"所选最低显存门槛 ({mf:.0f} GiB) 低于所选契约要求 ({cmf:.0f} GiB)。")
        if idx_raw and worker == "auto":
            return _chk(checks, "gpu_capacity", "显卡编号与节点匹配", "fail", f"已指定卡号 ({idx_raw})，必须同时选定具体目标节点，不能为 auto。")
        if not cockpit_available or not machines:
            return _chk(checks, "gpu_capacity", "目标机显存体检 (4016)", "warn", "Cockpit 4016 暂不可达，无法实时校验显存余量。")
        by_h = {("gpu16" if str(m.get("machine_id") or "").lower() == "local" or str(m.get("name") or "").lower() == "gpu16" else (str(m.get("name") or "").lower() or str(m.get("machine_id") or "").lower())): m for m in machines if isinstance(m, dict)}
        _fg = lambda g: (float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0
        if worker == "auto":
            elig = [f"{h}({len(fc)}卡空闲)" for h, m in by_h.items() if str(m.get("status") or "").lower() == "online" and len(fc := [g for g in (m.get("gpus") or []) if _fg(g) >= mf]) >= gneed]
            return _chk(checks, "gpu_capacity", "集群显存余量 (auto)", "pass" if elig else "warn", f"满足 ≥{mf:.0f} GiB × {gneed}：{', '.join(elig)}。" if elig else f"当前无节点满足 ≥{mf:.0f} GiB × {gneed} 空闲显存，启动可能排队或选卡失败。")
        if not (m := by_h.get(worker)) or str(m.get("status") or "").lower() != "online":
            return _chk(checks, "gpu_capacity", f"目标节点 {worker} 在线状态", "warn", f"Cockpit 4016 未发现 {worker} 在线。")
        gpus = [g for g in (m.get("gpus") or []) if isinstance(g, dict)]
        by_i = {int(g.get("index", i)): g for i, g in enumerate(gpus)}
        if idx_list:
            if miss := [i for i in idx_list if i not in by_i]:
                return _chk(checks, "gpu_capacity", f"{worker} 卡号存在性", "fail", f"{worker} 不存在卡号 {miss}（共 {len(gpus)} 张卡）。")
            tight = [f"GPU{i}({_fg(by_i[i]):.1f}G)" for i in idx_list if _fg(by_i[i]) < mf]
            return _chk(checks, "gpu_capacity", f"{worker} 指定卡显存余量", "warn" if tight else "pass", f"以下指定卡空闲显存低于 {mf:.0f} GiB：{', '.join(tight)}。" if tight else f"{worker} 指定卡 {idx_list} 均满足 ≥{mf:.0f} GiB。")
        free = [g for g in gpus if _fg(g) >= mf]
        _chk(checks, "gpu_capacity", f"{worker} 显存余量", "pass" if len(free) >= gneed else "warn", f"{worker} 有 {len(free)} 张卡满足 ≥{mf:.0f} GiB（需求 {gneed} 张）。")

    def _resolve_plan(self, payload: Dict[str, Any], *, machines: Sequence[Dict[str, Any]] = (), cockpit_available: bool = False, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        unk = [k for k in payload if k not in S._ALLOWED_PREFLIGHT_KEYS]
        line = payload["line"].strip().lower() if isinstance(payload.get("line"), str) else ""
        target_id = payload["target_id"].strip() if isinstance(payload.get("target_id"), str) else ""
        mode = payload.get("mode", "default").strip().lower() if isinstance(payload.get("mode", "default"), str) else ""
        raw_v, raw_o, vis_raw = payload.get("values") or {}, payload.get("overrides") or {}, payload.get("visible_keys")
        if bad := _first_err(((bool(unk), f"unknown_field:{unk[0] if unk else ''}", 400), (line in ("research", "rsi-research"), "research_line_not_enabled", 400), (line not in ("kaggle", "darvin"), "invalid_line", 400), (not target_id, "unknown_target_id", 400), (mode not in ("default", "manual"), "invalid_mode", 400), (not isinstance(raw_v, dict), "invalid_values", 400), (not isinstance(raw_o, dict), "invalid_overrides", 400), (vis_raw is not None and not (isinstance(vis_raw, list) and all(isinstance(x, str) for x in vis_raw)), "invalid_visible_keys", 400))):
            return bad
        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        if not (target := reg["targets"].get(target_id)) or target["line"] != line:
            return None, "unknown_target_id", 400
        env_profs, caps, supported = reg["env_profiles"], target.get("capabilities") or {}, set(target["supported_params"])
        vis_set = set(vis_raw) if isinstance(vis_raw, list) else set(supported)
        if line == "darvin" and any(_uses_ds1214(bag) for bag in (raw_v, raw_o)):
            return None, _DARVIN_DS_ERROR, 400
        for k in (*raw_v, *raw_o):
            if bad := _first_err(((k in S._PRIVATE_PROFILE_KEYS or k == "launch_profile", f"forbidden_private_key:{k}", 400), (k not in S._PARAM_BY_KEY, f"unknown_param:{k}", 400), (k in ("gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs") and not caps.get("supports_dynamic_gpu_borrow"), f"dynamic_gpu_borrow_not_supported:{k}", 400), (k not in supported, f"unsupported_param:{k}", 400))):
                return bad
        raw_bm = str(raw_o.get("gpu_borrow_mode") if "gpu_borrow_mode" in raw_o else (raw_v.get("gpu_borrow_mode") if mode == "manual" and "gpu_borrow_mode" in raw_v else target["defaults"].get("gpu_borrow_mode", "dedicated")) or "dedicated").strip()
        rmap, exp_keys = {}, set()
        for meta in S._PARAM_SCHEMA_LIST:
            if (k := meta["key"]) not in supported:
                continue
            dval, has_o = target["defaults"].get(k, meta["default"]), k in raw_o
            from_m = (not has_o) and mode == "manual" and k in raw_v
            cand = raw_o[k] if has_o else (raw_v[k] if from_m else dval)
            if k in ("thinking", "subagent_thinking") and cand == "none":
                model_key = k.replace("thinking", "model")
                if Q.enforces_reasoning_effort(rmap.get(model_key)):
                    cand = "low"
            if line == "darvin" and k == "quota_limit" and not S.astra63.valid_quota(cand):
                return None, "invalid_integer:quota_limit", 400
            try:
                if k in ("score_timeout", "delivery_timeout"):
                    S._validate_timeout_value(k, cand)
                ev = 0 if (k == "gpus" and raw_bm == "cpu_dynamic_borrow" and cand in (0, "0")) else self._coerce_param(meta, cand)
            except ValueError as exc:
                return None, str(exc), 400
            if has_o or (from_m and (ev != dval or k in ("gpu_borrow_max_concurrent_jobs", "submission_accounts"))):
                exp_keys.add(k)
            rmap[k] = ev
        smode = str(rmap.get("start_mode") or "warm")
        if bad := _first_err(((bool(rmap.get("batch_llm_enabled") and rmap.get("batch_llm_model") == S.astra63.MODEL), "astra63_batch_forbidden", 400), (smode == "greenfield" and caps.get("supports_greenfield") is False, "greenfield_not_supported_for_wrapper_target", 400))):
            return bad
        if smode != "warm" and "dev_brief_id" not in exp_keys and "dev_brief_id" in supported:
            rmap["dev_brief_id"] = "none"
        if smode == "greenfield":
            for gk, gv in (("startpoint_id", caps.get("clean_startpoint_id")), ("tree_enabled", False if not caps.get("tree_locked") else None), ("tree_writeback_enabled", False), ("isolate_cache", True if "isolate_cache" in supported else None)):
                if gk not in exp_keys and gv is not None:
                    rmap[gk] = gv
        sp_by_id, sp_id, bid = {sp["id"]: sp for sp in target["startpoints"]}, str(rmap.get("startpoint_id") or ""), str(rmap.get("dev_brief_id") or "none")
        brief_obj = {b["id"]: b for b in target.get("briefs", ())}.get(bid)
        if bad := _first_err(((sp_id not in sp_by_id, f"invalid_startpoint_id:{sp_id}", 400), (line == "kaggle" and smode == "resume" and bid != "none", "resume_uses_frozen_history: 原地续跑沿用冻结材料", 400), (bid != "none" and not brief_obj, f"invalid_dev_brief_id:{bid}", 400))):
            return bad
        sp = sp_by_id[sp_id]
        if smode != "resume" and rmap.get("tree_enabled"):
            tid_tree = str(rmap.get("tree_source_id") or "none")
            if brief_obj:
                sr = brief_obj["source_label"].split("/")[0]
                if tid_tree not in ("none", sr):
                    return None, "tree_source_mismatch: 结算单和经验树必须来自同一轮", 400
                tid_tree = sr
            if tid_tree != "none":
                if not (st_t := target.get("trees", {}).get(tid_tree)):
                    return None, "selected_run_has_no_verified_tree: 所选轮次无已核准的经验树", 400
                target = {**target, "tree_path": st_t["path"], "tree_next_meta": st_t}
            elif not target.get("tree_path"):
                return None, "explicit_tree_source_required: 请指定历史轮次", 400
        if line == "kaggle" and smode != "resume":
            for fld, src_k in (("model", "model"), ("subagent_model", "contract_subagent")):
                if fld not in exp_keys and not (mode == "manual" and fld in raw_v) and sp.get(src_k):
                    rmap[fld] = sp[src_k]
            sp_tmo = S._resolve_task_timeouts(target["slug"], line, task_defaults=sp.get("eval_timeouts") or {}, explicit_overrides={k: rmap[k] for k in ("score_timeout", "delivery_timeout") if k in exp_keys and rmap.get(k) is not None})
            for tk in ("score_timeout", "delivery_timeout"):
                if tk in supported and tk not in exp_keys:
                    rmap[tk] = sp_tmo[tk]
        if rmap.get("asset_policy") == "auto":
            exp_keys.discard("asset_policy")
            rmap["asset_policy"] = (sp.get("asset_policy_path") or "") if smode != "resume" else ""
        if line == "kaggle" and not rmap.get("asset_policy") and smode != "resume":
            if raw_o.get("asset_auto_enabled") is True or raw_o.get("asset_allow_remote_fetch") is True:
                return None, "asset_policy_required: 此起点缺少资产许可策略", 400
            rmap.update(asset_auto_enabled=False, asset_allow_remote_fetch=False)
        if rmap.get("asset_policy") and Path(rmap["asset_policy"]).is_file():
            rmap["asset_policy"] = str(Path(rmap["asset_policy"]).resolve())
        if "image_profile" in rmap and (v_imgs := {o["value"] for o in (target.get("image_profile_options") or ())}) and rmap["image_profile"] not in v_imgs:
            return None, f"invalid_image_profile:{rmap['image_profile']}", 400
        res_tgt, locks, drift_errs = None, {}, []
        if smode == "resume":
            res_by_id = {r["run_id"]: r for r in target.get("resumable_runs", ())}
            if bad := _first_err((("resume_run_id" not in supported, "resume_not_supported_for_target", 400), ((rmap_id := str(rmap.get("resume_run_id") or "").strip()) not in res_by_id, "invalid_or_sealed_resume_run_id", 400))):
                return bad
            res_tgt = res_by_id[rmap_id]
            locks = self._reconstruct_resume_locks(res_tgt, line=line)
            for lk, lv in locks.items():
                if lk in supported:
                    (drift_errs.append(f"{lk}: 请求={rmap.get(lk)} != 原冻结={lv}") if (lk in exp_keys and rmap.get(lk) != lv) else rmap.__setitem__(lk, lv))
            if line == "darvin" and (oid := ((res_tgt.get("launch_policy") or {}).get("startpoint") or {}).get("startpoint_id")) in sp_by_id:
                if "startpoint_id" in exp_keys and sp_id != oid:
                    drift_errs.append("startpoint_id differs from the frozen launch")
                else:
                    sp, rmap["startpoint_id"] = sp_by_id[oid], oid
        if line == "darvin" and _uses_ds1214(rmap):
            return None, _DARVIN_DS_ERROR, 400
        if smode != "resume":
            for key in ("thinking", "subagent_thinking"):
                if key in rmap:
                    rmap[key] = Q.normalize_reasoning_effort(rmap.get(key.replace("thinking", "model")), rmap[key])
        if rmap.get("model") == S.astra63.MODEL:
            if bad := _first_err(((line == "darvin" and not S.astra63.subscription_target(target), "astra63_subscription_unavailable", 400), (rmap.get("auth_mode") != "subscription" or rmap.get("quota_policy", "pause") != "pause", "astra63_requires_subscription_pause", 400), (rmap.get("thinking") not in ("low", "medium", "high"), "astra63_invalid_thinking", 400), (smode == "resume" and (line == "darvin" or locks.get("model") != S.astra63.MODEL), "astra63_resume_model_drift", 400))):
                return bad
        gpol, cpu_b = caps.get("gpu_policy", "optional"), str(rmap.get("gpu_borrow_mode") or "dedicated") == "cpu_dynamic_borrow"
        if cpu_b:
            rmap.update({"gpu_enabled": False, **{k: v for k, v in (("gpus", 0), ("gpu_indices", "")) if k in rmap}})
            if "min_free_gib" in rmap and "min_free_gib" not in exp_keys:
                bd = S._borrow_default_min_free_gib()
                rmap["min_free_gib"] = int(bd) if bd.is_integer() else bd
        else:
            idx_s = str(rmap.get("gpu_indices") or "").strip()
            if bad := _first_err(((int(rmap.get("gpu_borrow_max_concurrent_jobs") or 1) > 1, "gpu_borrow_max_concurrent_jobs_requires_cpu_dynamic_borrow", 400), (gpol == "required" and rmap.get("gpu_enabled") is False, "kaggle_gpu_required", 400), (gpol == "disabled" and (rmap.get("gpu_enabled") is True or bool(idx_s)), "gpu_not_supported_for_target", 400), (rmap.get("gpu_enabled") is False and bool(idx_s), "gpu_indices_conflict_with_cpu_mode", 400), (bool(idx_s) and "gpus" in rmap and len(idx_s.split(",")) != int(rmap["gpus"]), f"gpu_count_indices_mismatch:gpus={int(rmap.get('gpus') or 0)},indices={len(idx_s.split(','))}", 400))):
                return bad
        for rk_a, err_a in (("tree_writeback_enabled", "tree_publication_requires_auto_u_local"), ("post_run_save_assets", "save_assets_requires_auto_u_local")):
            if smode != "resume" and rmap.get(rk_a) and not rmap.get("post_run_auto_u_local"):
                if rk_a in exp_keys:
                    return None, err_a, 400
                rmap[rk_a] = False
        if line == "kaggle" and smode == "resume" and res_tgt and res_tgt.get("snapshot_script"):
            use_snap, rerr = self._check_kaggle_resume_ruler(str(target["python_path"]), str(res_tgt["run_dir"]))
            if rerr:
                return None, rerr, 409
            if not use_snap:
                res_tgt.pop("snapshot_dir", None)
                res_tgt.pop("snapshot_script", None)
        is_snap = bool(line == "kaggle" and smode == "resume" and res_tgt and res_tgt.get("snapshot_script"))
        eff_sc = Path(str(res_tgt["snapshot_script"])) if is_snap else Path(target["script_path"])
        eff_wd = Path(str(res_tgt.get("snapshot_dir") or eff_sc.resolve().parent.parent)) if is_snap else Path(target["workdir"])
        eff_caps = ST.resolve_runner_capabilities(eff_sc, workdir=eff_wd, line=line, lock_file=Path(target["lock_file"]) if (not is_snap and target.get("lock_file")) else None, is_frozen_snapshot=is_snap)
        eff_kc: Dict[str, Any] = {}
        if line == "kaggle":
            if smode == "resume" and res_tgt and res_tgt.get("original_contract_path"):
                croots = [self.kaggle_tasks_dir] + ([S.astra63.ROOT] if locks.get("model") == S.astra63.MODEL else [])
                ec_p, ep_p, er_p = ST._safe_resolve_under(Path(str(res_tgt["original_contract_path"])), croots, expect="file"), ST._safe_resolve_under(Path(str(res_tgt.get("original_platform_config_path") or sp["platform_config_path"])), [self.kaggle_tasks_dir], expect="file"), ST._safe_resolve_under(Path(str(res_tgt.get("original_rules_path") or sp["rules_path"])), [self.kaggle_tasks_dir], expect="file")
                tname = ec_p.parent.name if ec_p else Path(str(res_tgt["original_contract_path"])).parent.name
            else:
                tdp = Path(sp["task_dir"])
                ec_p, ep_p, er_p, tname = ST._safe_resolve_under(Path(sp["contract_path"]), [tdp], expect="file"), ST._safe_resolve_under(Path(sp["platform_config_path"]), [tdp], expect="file"), ST._safe_resolve_under(Path(sp["rules_path"]), [tdp], expect="file"), tdp.name
            ec_doc, ep_doc = (ST._read_json_safe(ec_p) if ec_p else None) or {}, (ST._read_json_safe(ep_p) if ep_p else None) or {}
            if rmap.get("model") == S.astra63.MODEL:
                if smode == "resume" and (not res_tgt.get("original_contract_path") or not S.astra63.valid(ec_doc)):
                    return None, "astra63_resume_contract_mismatch", 400
                if smode != "resume":
                    if not (ec_p := S.astra63.binding(ec_p, ec_doc)):
                        return None, "astra63_binding_missing_or_conflicting", 400
                    ec_doc = ST._read_json_safe(ec_p) or {}
                if rmap.get("subagent_enabled") and (rmap.get("subagent_model") not in (ec_doc.get("model_budget") or {}).get("allowed_models", ()) or rmap.get("subagent_model") == S.astra63.MODEL):
                    return None, "astra63_subagent_not_in_contract", 400
            if smode != "resume" and ec_doc.get("workspace_snapshot") is not None and (smode != "warm" or "startpoint_id" not in exp_keys):
                return None, "workspace_snapshot_requires_explicit_warm_task", 400
            kt_res = M.resolve_kaggle_tree_for_preflight(start_mode=smode, tree_enabled=bool(rmap.get("tree_enabled")), tree_enabled_explicit=("tree_enabled" in exp_keys), competition=str(ec_doc.get("competition") or target["slug"]), contract_doc=ec_doc, resume_target=res_tgt, target_tree_path=target.get("tree_path"), kaggle_output_root=self.kaggle_output_root, kaggle_memory_dir=self.kaggle_memory_dir, gen2_state_dir=self.gen2_state_dir, gen2_runs=gen2_runs)
            if bid.startswith("handoff:"):
                h = (brief_obj or {}).get("handoff")
                if not h or smode != "warm" or sp_id != "task:" + h["task"]:
                    return None, "incompatible_solver_handoff", 400
                bp = Path(brief_obj["path"])
                if bp.parent.parent.name != h["source_run"] or hashlib.sha256(bp.read_bytes()).hexdigest() != h.get("brief_sha256") or (kt_res.get("path") and hashlib.sha256(kt_res["path"].read_bytes()).hexdigest() != h.get("tree_sha256")):
                    return None, "solver_handoff_source_changed", 400
                kt_res.setdefault("fingerprinted_paths", []).append(brief_obj["config_file"])
            eff_kc = {"task_name": tname, "contract_p": ec_p, "plat_p": ep_p, "rules_p": er_p, "contract_doc": ec_doc, "plat_doc": ep_doc, "tree_res": kt_res}
            if "web_search" not in [str(x) for x in ((ec_doc.get("online_tools") if ec_doc else sp.get("online_tools")) or ()) if isinstance(x, str)]:
                for k_ws, v_ws in (("l1_search_enabled", False), ("search_profile", "none")):
                    if k_ws in rmap and k_ws not in exp_keys:
                        rmap[k_ws] = v_ws
        bad_prof = next((f"invalid_profile:{pk}:{rmap[pk]}" for pk in ("gateway_profile", "subagent_gateway_profile", "search_profile") if pk in rmap and str(rmap[pk] or "").strip() not in ("", "none") and str(rmap[pk]).strip() not in env_profs), "")
        eff_dr_provs = list(eff_caps.get("supported_dr_providers") or S._DR_PROVIDERS)
        eff_dr_fu = bool(eff_caps.get("supports_dr_follow_up", True))
        bad_dr = [p for p in (rmap.get("dr_allowed_providers") or ()) if p not in eff_dr_provs]
        if (ddp := rmap.get("dr_default_provider")) and ddp not in eff_dr_provs and ddp not in bad_dr:
            bad_dr.append(ddp)
        if bad := _first_err(((bool(rmap.get("dr_allow_follow_up")) and not eff_dr_fu, "当前运行器能力不支持网页追问 (dr_allow_follow_up)", 400), (bool(bad_dr), f"当前运行器能力不支持 DR 通道: {', '.join(bad_dr)}", 400), ("dr_allowed_providers" in rmap and not rmap["dr_allowed_providers"], "dr_allowed_providers_requires_at_least_one", 400), ("dr_allowed_providers" in rmap and rmap["dr_default_provider"] not in rmap["dr_allowed_providers"], "dr_default_provider_not_in_allowed_providers", 400), (bool(bad_prof), bad_prof, 400))):
            return bad
        if line == "kaggle":
            if ban := (M.contract_forbids_platform_submission(eff_kc.get("contract_doc"), eff_kc.get("rules_p")) if smode == "resume" else sp.get("platform_submissions_disabled_reason")):
                if rmap.get("enable_platform") and (smode == "resume" or "enable_platform" in exp_keys):
                    return None, f"platform_submissions_disabled_by_contract:{ban}", 400
                rmap.update(enable_platform=False, submission_accounts=[], allow_main_account_explicit_ack=False)
            sub_en, sub_accts = bool(rmap.get("enable_platform")), list(rmap.get("submission_accounts") or ())
            inc_main, main_ack = bool(sub_en and S._KAGGLE_MAIN_ACCOUNT in sub_accts), bool(rmap.get("allow_main_account_explicit_ack", False))
        else:
            sub_en, sub_accts, inc_main, main_ack = False, [], False, False
        aruns = target.get("active_same_runs") if target.get("active_same_runs") is not None else self._find_active_same_competition_runs(target, gen2_runs=gen2_runs, sd_states=reg["sd_states"])
        thold = [r["run_id"] for r in aruns if r.get("holds_tree_writeback")]
        wb_dg = bool(smode == "resume" and thold and rmap.get("tree_writeback_enabled"))
        wb_dg_reason = f"检测到同赛题在跑轮次持有 TREE.md 回写（{', '.join(thold[:3])}），已自动降级为只读挂载。" if wb_dg else None
        if wb_dg:
            rmap["tree_writeback_enabled"] = False
        now = self._clock()
        stamp, att_id = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d-%H%M%S"), f"att-{uuid.uuid4().hex[:8]}"
        from board.benchmarks import short_comp_slug
        sslug, wtag, suf = short_comp_slug(target["slug"], line=line), str(rmap.get("worker") or caps.get("fixed_worker") or target["defaults"].get("worker") or "auto"), (f"-{rmap['run_label']}" if rmap.get("run_label") else "")
        out_root = self.kaggle_output_root if line == "kaggle" else self.darvin_output_root
        if smode == "resume" and res_tgt and (line == "kaggle" or res_tgt.get("resume_kind") == "inplace_resume"):
            run_id, run_dir = res_tgt["run_id"], ST._safe_resolve_under(Path(res_tgt["run_dir"]), [out_root], expect="dir")
        else:
            run_id = f"darvin-{sslug}-{'cont' if smode == 'resume' else 'gen2'}-{stamp}-{att_id[-4:]}{suf}" if line == "darvin" else f"gen2-{sslug}-{wtag}-{stamp}-{att_id[-4:]}{suf}"
            run_dir = ST._safe_resolve_under(target["output_root"] / run_id, [out_root], expect="any", allow_missing_leaf=True)
        if run_dir is None:
            return None, "forbidden_run_dir", 400
        meta_dir, unit_name = run_dir.parent / f"{run_dir.name}.meta" / att_id, f"rsi-launch-{ST._slugify_unit(run_id)}-{att_id[-4:]}.service"
        prof_path, checks, fps, seen_fp = meta_dir / "launch_profile.json", [], [], set()

        def track_fp(p: Optional[Path]) -> None:
            if p is None:
                return
            if (fp := ST._file_fingerprint(p)) and fp["path"] not in seen_fp:
                seen_fp.add(fp["path"])
                fps.append(fp)
            elif fp is None and (p.exists() or p.is_symlink()):
                _chk(checks, "input_fingerprint_failed", "输入材料指纹校验", "fail", f"无法采集输入指纹：{p.name}")

        pool_doc, pool_rows, pool_errs = _resolve_pool_routing_plan(line=line, resolved=rmap, explicit_keys=exp_keys)
        if not pool_errs:
            for rk_r, pk_r in (("visual_judge", "judge_route_mode"), ("subagent", "subagent_route_mode")):
                if isinstance((pool_doc.get("roles") or {}).get(rk_r), dict) and pool_doc["roles"][rk_r].get("route_mode"):
                    rmap[pk_r] = str(pool_doc["roles"][rk_r]["route_mode"])
        for cond, cid, lbl, st_v, det in (
            (bool(drift_errs), "resume_policy_drift", "续跑冻结策略一致性", "fail", "；".join(drift_errs)),
            (bool(res_tgt and res_tgt.get("snapshot_script_error")), "snapshot_script_validation", "冻结快照脚本路径安全校验", "fail", str((res_tgt or {}).get("snapshot_script_error") or "")),
            (smode == "greenfield" and (sp.get("startpoint_kind") != "clean_skeleton" or not sp.get("startpoint_path") or not Path(str(sp["startpoint_path"])).exists()), "missing_clean_greenfield_seed", "绿地独立骨架完整性", "fail", f"当前起点 '{sp.get('id')}' 缺少有效干净骨架（fail-closed）。"),
            (True, "pool_routing_compat", "通道池分流矩阵校验", "fail" if pool_errs else "pass", "；".join(pool_errs) if pool_errs else f"个人池留底 {pool_doc['personal_reserve_credits']} 分 · " + " | ".join(f"{r['role_label']}: {r['model']} ({r['route_mode']})" for r in pool_rows)),
            (bool(aruns), "duplicate_active_run", "同赛题并行多发告警", "warn", f"检测到同题已有 {len(aruns)} 个在跑轮次。"),
        ):
            if cond:
                _chk(checks, cid, lbl, st_v, det)
        if rmap.get("l2_egress_enabled"):
            l2d = S._parse_domain_list(rmap.get("l2_allowed_domains") or "")
            _chk(checks, "l2_egress_allowlist" if (not rmap.get("l2_allow_public", False) and not l2d) else "l2_egress_policy", "L2 容器代理域名白名单" if (not rmap.get("l2_allow_public", False) and not l2d) else ("L2 容器泛公网代理" if rmap.get("l2_allow_public") else "L2 容器受控出网代理"), "fail" if (not rmap.get("l2_allow_public", False) and not l2d) else "pass", "允许域名白名单为空（fail-closed）。" if (not rmap.get("l2_allow_public", False) and not l2d) else (f"代理={rmap.get('l2_proxy_url') or S._DEFAULT_PROXY_URL} · 泛公网模式（私网/回环/本机 IP 与遥测黑名单 fail-closed）" if rmap.get("l2_allow_public") else f"代理={rmap.get('l2_proxy_url') or '直连出口'} · 白名单 {len(l2d)} 个域名 ({', '.join(l2d[:4])})"))
        mprep, merr = M.prepare_preflight_memory_context(target=target, startpoint=sp, sp_by_id=sp_by_id, resume_target=res_tgt, resolved_map=rmap, explicit_keys=exp_keys, start_mode=smode, effective_script_path=eff_sc, line=line, trajectory_ops_dir=self.trajectory_ops_dir, runner_caps=eff_caps)
        if merr or mprep is None:
            return None, merr or "memory_resolution_failed", 400
        target, sp, emit_mem, mplan = mprep["target"], mprep["startpoint"], bool(mprep["emit_memory_context_keys"]), mprep["memory_plan"]
        eff_tmo = S._resolve_task_timeouts(target["slug"], line, task_defaults=sp.get("eval_timeouts") or {}, explicit_overrides={k: rmap[k] for k in ("score_timeout", "delivery_timeout") if rmap.get(k) is not None})
        rmap.update({tk: eff_tmo[tk] for tk in ("score_timeout", "delivery_timeout") if tk in supported})
        emit_b = bool(caps.get("supports_dynamic_gpu_borrow")) and (bool(eff_caps["supports_dynamic_gpu_borrow"]) if is_snap else True)
        emit_bc, emit_pool = emit_b and (bool(eff_caps["supports_dynamic_gpu_borrow_concurrency"]) if is_snap else True), bool(eff_caps["supports_pool_routing"])
        lprof = self._build_gen2_profile(target=target, startpoint=sp, resume_target=res_tgt, brief_obj=brief_obj, resolved=rmap, env_profs=env_profs, run_id=run_id, run_dir=run_dir, profile_id=f"prof-{att_id}", wb_downgraded=wb_dg, eff_kc=eff_kc, emit_borrow=emit_b, emit_borrow_c=emit_bc, emit_mem=emit_mem, emit_pool=emit_pool, pool_doc=pool_doc if not pool_errs else None, mem_plan=mplan, meta_dir=meta_dir, eff_tmo=eff_tmo)
        wprof, xargv, py_p = ST._host_profile_payload(lprof, supports_pool_routing=emit_pool), self._build_runner_extra_argv(target=target, startpoint=sp, resume_target=res_tgt, resolved=rmap, supports_pool_routing=emit_pool), Path(target["python_path"])
        py_pr, sd_h, sec, sb = self._probe_python(py_p), self._probe_systemd_user(), int(rmap.get("seconds", 3600)), int(rmap.get("seal_buffer", 300))
        track_fp(eff_sc)
        for cond, cid, lbl, st_v, det in (
            (True, "venv_python", "Python 3.12+ 真实 venv 解释器", "pass" if py_pr["ok"] else "fail", f"{py_p} (Python {py_pr['version']}, venv=OK, file_digest=OK)" if py_pr["ok"] else f"{py_p} 不满足要求 ({py_pr.get('error') or 'unknown'})"),
            (True, "systemd_user_dbus", "systemd --user D-Bus 可达性", "pass" if sd_h["ok"] else "fail", f"systemd --user 状态: {sd_h.get('state')}" if sd_h["ok"] else f"systemd --user 不可用 ({sd_h.get('error') or sd_h.get('state')})"),
            (True, "runner_script", "启动器脚本就绪", "pass" if eff_sc.is_file() else "fail", str(eff_sc) if eff_sc.is_file() else f"缺失启动脚本: {eff_sc}"),
            (True, "time_window", "时间窗口合法性", "fail" if sec <= sb + 60 else "pass", f"运行时长 ({sec}s) 必须大于封存缓冲 ({sb}s) 至少 60s。" if sec <= sb + 60 else f"总时长 {sec}s（{sec / 3600:.2f}h），封存缓冲 {sb}s。"),
            (int(rmap.get("shm_gib", 4)) > int(rmap.get("memory_gib", 16)), "shm_vs_memory", "共享内存与内存匹配", "fail", "shm_gib 不能大于 memory_gib。"),
        ):
            if cond:
                _chk(checks, cid, lbl, st_v, det)
        self._append_gpu_checks(checks, target=target, startpoint=sp, resolved=rmap, machines=machines, cockpit_available=cockpit_available)
        if bool(rmap.get("enable_dr")) and int(rmap.get("dr_max_per_run", 0)) > 0:
            allowed_dr = list(rmap.get("dr_allowed_providers") or ())
            has_gptr = "gpt_researcher" in allowed_dr
            has_web_dr = any(p != "gpt_researcher" for p in allowed_dr)
            if has_web_dr:
                cli_ok, dr = (self.web_research_bin.is_file() and os.access(self.web_research_bin, os.X_OK)), self._dr_health_fetcher(self.dr_health_url, 2.0)
                cg, gm = (dr.get("daily_usage") or {}).get("chatgpt") or {}, (dr.get("daily_usage") or {}).get("gemini") or {}
                _chk(checks, "dr_cli_binary", "Deep Research CLI 可执行文件", "pass" if cli_ok else "warn", f"{self.web_research_bin} 可执行" if cli_ok else f"已开启 Deep Research，但宿主机缺失可执行 CLI：{self.web_research_bin}（运行时失败自动降级不阻塞主跑轮）")
                _chk(checks, "deep_research_health", "Deep Research 网关 (18795)", "pass" if dr.get("ok") else "warn", f"18795 网关在线 (ChatGPT {cg.get('used', '?')}/{cg.get('limit', '?')}, Gemini {gm.get('used', '?')}/{gm.get('limit', '?')})" if dr.get("ok") else f"已开启 Deep Research，但 {self.dr_health_url} 不可达 ({dr.get('error') or 'offline'})。")
            if has_gptr:
                gptr_py = Path(self.gptr_python or os.environ.get("RSI_GPTR_PYTHON") or (Path.home() / ".local/share/rsi-runtime/gpt-researcher-venv/bin/python")).expanduser()
                gptr_worker = next((p for p in (eff_wd / "integrations/ouroboros_core/_gptr_worker.py", self.kaggle_repo_dir / "integrations/ouroboros_core/_gptr_worker.py") if p.is_file()), None)
                sp_id_g = str(rmap.get("search_profile") or "none")
                srch_p = Path(str(env_profs[sp_id_g]["path"])) if (sp_id_g != "none" and sp_id_g in env_profs) else (self.secrets_dir / "rsi-lab-provider.env")
                srch_ok = bool(srch_p.is_file() and (self._inspect_env_var_names(srch_p) & ST._SEARCH_KEY_VARS))
                key_p = Path(self.gptr_api_key_file or os.environ.get("RSI_GPTR_API_KEY_FILE") or (Path.home() / ".config/phanthy-local-api/api-key")).expanduser()
                key_ok = bool(str(os.environ.get("RSI_GPTR_API_KEY") or "").strip())
                if not key_ok and key_p.is_file() and not key_p.is_symlink():
                    with contextlib.suppress(OSError):
                        key_ok = any(ln.strip() and not ln.strip().startswith("#") for ln in key_p.read_text(encoding="utf-8", errors="replace").splitlines())
                miss_g = [code for ok, code in ((gptr_py.is_file() and os.access(gptr_py, os.X_OK), "missing_gptr_python"), (gptr_worker is not None, "missing_gptr_worker"), (srch_ok, "missing_search_key"), (key_ok, "missing_gptr_api_key")) if not ok]
                _chk(checks, "gptr_runtime", "GPT-Researcher 开源快深研就绪校验", "pass" if not miss_g else "warn", f"隔离 venv ({gptr_py.name})、worker、搜索凭据 ({srch_p.name}) 与 8789 密钥文件均就绪（已脱敏）" if not miss_g else f"已开放 gpt_researcher，但宿主机运行条件缺项：{', '.join(miss_g)}（已脱敏，不回传密钥）")
        mode_note = "原地续跑目录" if (smode == "resume" and line == "kaggle") else ("新建延续目录 (New Continuation)" if smode == "resume" else "规范新目录")
        _chk(checks, "output_dir_conflict", "输出目录冲突检查" if (smode != "resume" and run_dir.exists()) else "输出目录路径检查", "fail" if (smode != "resume" and run_dir.exists()) else "pass", f"目标输出目录已存在：{run_dir}。" if (smode != "resume" and run_dir.exists()) else f"{mode_note}就绪：{run_dir}")
        if brief_obj:
            bp = ST._safe_resolve_under(Path(brief_obj["path"]), [Path(brief_obj["owner_root"])], expect="file")
            track_fp(bp) if (bp and bp.name == "DEV_BRIEF_NEXT.md") else _chk(checks, "dev_brief_exists", "只读 U-Local 简报校验", "fail", f"简报无效：{brief_obj.get('source_label')}")
        if line == "kaggle":
            cp, pp, rp, cdoc = eff_kc.get("contract_p"), eff_kc.get("plat_p"), eff_kc.get("rules_p"), eff_kc.get("contract_doc") or {}
            miss = [n for n, p in (("kaggle_contract.json", cp), ("platform_config.json", pp), ("rules.md", rp)) if p is None]
            _chk(checks, "contract_and_files", "Kaggle 契约与规则文件", "fail" if miss else "pass", f"缺失或越界文件: {', '.join(miss)}" if miss else f"契约 {eff_kc.get('task_name')} 完整就绪")
            for p in (cp, pp, rp, Path(rmap["asset_policy"]) if rmap.get("asset_policy") else None, *(Path(x) for x in (eff_kc.get("tree_res") or {}).get("fingerprinted_paths") or ())):
                track_fp(p)
            if sub_en and not sub_accts:
                _chk(checks, "submission_accounts_required", "提交账号", "fail", "请至少选择一个获准账号或关闭平台提交。")
            _chk(checks, "main_account_guard", "Kaggle 主号 zhitaoz 强确认门禁" if (sub_en and inc_main) else "Kaggle 提交账号安全校验", "fail" if (sub_en and inc_main and not main_ack) else ("warn" if (sub_en and inc_main) else "pass"), f"包含主号 {S._KAGGLE_MAIN_ACCOUNT}" if (sub_en and inc_main) else (f"已开启测试小号有序切号提交 ({', '.join(sub_accts)})，主号 {S._KAGGLE_MAIN_ACCOUNT} 未参与。" if (sub_en and sub_accts) else f"线上自动提交关闭，主号 {S._KAGGLE_MAIN_ACCOUNT} 安全锁定。"))
            if (dl := ST._parse_iso_utc(cdoc.get("submission_deadline"))) is not None:
                _chk(checks, "competition_deadline", "赛题截榜期限校验", "fail" if now >= dl else ("warn" if now + sec > dl else "pass"), f"契约截榜时间 ({cdoc.get('submission_deadline')}) 已过，禁止发起新轮。" if now >= dl else (f"所选时长将超过截榜时间 {cdoc.get('submission_deadline')}，gen2_run.py 会自动按截榜时间截断窗口。" if now + sec > dl else f"已锁定契约截榜时间 {cdoc.get('submission_deadline')}。"))
            if (eff_kc.get("tree_res") or {}).get("error"):
                _chk(checks, "kaggle_tree_validation", "经验树冻结与来源校验", "fail", str(eff_kc["tree_res"]["error"]))
        else:
            track_fp(lf := Path(target["lock_file"]))
            _chk(checks, "contract_and_files", "Darvin 锁与基线", "pass" if lf.is_file() else "fail", str(lf))
            if target["runner_kind"] in ("darvin_ppt322_gen2", "darvin_word_delivery_gen2") and "judge_preset" in rmap:
                jchk, jkf = S._check_darvin_judge_preset(rmap.get("judge_preset"), secrets_dir=self.secrets_dir, phanthy_api_key_file=getattr(self, "phanthy_api_key_file", None), inspect_env_var_names=self._inspect_env_var_names, gw_key_vars=ST._GW_KEY_VARS)
                checks.append(jchk)
                track_fp(jkf)
        rec_k = str(rmap.get("image_profile") or "full") if line == "kaggle" else "office"
        rec = (target.get("image_receipts") or {}).get(rec_k)
        rec_ok = bool(rec and rec.get("receipt_path") and Path(rec["receipt_path"]).is_file() and ST._is_valid_image_id(rec.get("image_id")))
        if rec_ok:
            track_fp(Path(rec["receipt_path"]))
        _chk(checks, "image_receipt" if line == "kaggle" else "office_image_receipt", "容器镜像回执校验" if line == "kaggle" else "Office 容器镜像回执校验", "pass" if rec_ok else "fail", (f"已绑定 {rec.get('tag') or rec_k} ({str(rec['image_id'])[:19]}...)" if line == "kaggle" else "gen2-dev:office") if rec_ok else ("缺失有效镜像回执" if line == "kaggle" else "缺失 Office 回执"))
        if str(rmap.get("auth_mode") or ("subscription" if line == "kaggle" else "gateway")) == "subscription":
            track_fp(st_f := ST._safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file"))
            _chk(checks, "auth_credentials", "主通道鉴权凭据" if line == "kaggle" else "Darvin 订阅凭据", "pass" if st_f else "fail", "订阅凭据文件存在 (已脱敏)" if st_f else "缺失 pi-chatgpt-subscription.json")
        else:
            gp = env_profs.get(str(rmap.get("gateway_profile") or ""))
            gw_ok = bool(gp and (gpath := Path(str(gp["path"]))).is_file() and "RSI_MODEL_BASE_URL" in (vn := self._inspect_env_var_names(gpath)) and (vn & ST._GW_KEY_VARS))
            if gw_ok:
                track_fp(gpath)
            _chk(checks, "auth_credentials", "主通道网关凭据" if line == "kaggle" else "Darvin 网关密钥 Profile", "pass" if gw_ok else "fail", "gateway_profile")
        if mplan:
            for mfp in mplan.get("fingerprints") or ():
                if mfp.get("path") not in seen_fp:
                    seen_fp.add(mfp["path"])
                    fps.append(mfp)
            for mw in (mplan.get("memory_summary") or {}).get("warnings") or ():
                _chk(checks, f"memory_warn_{len(checks)}", "记忆继承提示", "warn", str(mw))
        argv_real = [str(py_p), "-B", str(eff_sc), "--profile", str(prof_path), *xargv]
        host_pf = self._run_host_preflight(target=target, script_path=eff_sc, launch_profile=lprof, default_skills=bool(rmap.get("default_skills", True)), extra_argv=xargv, merged_bundle=mplan.get("merged_bundle") if mplan else None, wire_profile=wprof, supports_pool_routing=emit_pool) if (caps.get("supports_host_profile") and eff_caps["supports_host_profile"]) else ST._host_pf_error("host_profile_unsupported")
        cc = check_host_preflight_contract(host_pf, line=line, requires_pool_routing=bool(emit_pool and pool_doc.get("roles")))
        h_errs, h_warns = list(host_pf.get("errors") or ()) + list(cc.get("errors") or ()), list(host_pf.get("warnings") or ()) + list(cc.get("warnings") or ())
        hcaps = host_pf.get("capabilities") if isinstance(host_pf.get("capabilities"), dict) else None
        if host_pf.get("ok") is True and not h_errs:
            _chk(checks, "host_preflight", "Host 权威预检 (--preflight-only)", "pass", f"purity_tag={host_pf.get('purity_tag')}")
        else:
            for i, he in enumerate((h_errs or ["Host 预检返回 ok!=True"])[:10]):
                _chk(checks, f"host_preflight_error_{i}", "Host 权威预检阻断项", "fail", str(he))
        for i, hw in enumerate(h_warns[:10]):
            _chk(checks, f"host_preflight_warn_{i}", "Host 预检告警", "warn", str(hw))
        raw_hp, sp_b = str(host_pf.get("purity_tag") or "").strip() or None, lprof["startpoint"]
        b_pur, _ = S._compute_purity_tag(mode=smode, tree_enabled=bool(sp_b.get("tree_enabled")), tree_path=sp_b.get("tree_path"), dev_brief_next_path=sp_b.get("dev_brief_next_path"), startpoint_id=sp_b.get("startpoint_id"), startpoint_kind=sp_b.get("startpoint_kind"), isolate_cache=bool(sp_b.get("isolate_cache")), has_memory_sources=bool((lprof.get("memory") or {}).get("sources")))
        pur_dg = "旧版 Host 预检报告 greenfield_pure，但已挂载历史 memory.sources，实际降级为 custom_hybrid" if (raw_hp == "greenfield_pure" and b_pur == "custom_hybrid") else None
        purity_tag, eff_purity = (raw_hp, b_pur) if pur_dg else (raw_hp or b_pur, raw_hp or b_pur)
        if pur_dg:
            h_warns.append(pur_dg)
            _chk(checks, "legacy_host_purity_downgrade", "旧 Host 纯净度有效降级告警", "warn", pur_dg)
        het = host_pf.get("effective_timeouts") if isinstance(host_pf.get("effective_timeouts"), dict) else None
        eff_tmo_out = {"score_timeout": int(het["score_timeout"]) if (het and isinstance(het.get("score_timeout"), int)) else eff_tmo["score_timeout"], "delivery_timeout": int(het["delivery_timeout"]) if (het and isinstance(het.get("delivery_timeout"), int)) else eff_tmo["delivery_timeout"], "source": "host_preflight" if het else "board_contract"}
        inactive, edefs = self._compute_inactive_param_keys(target, rmap, sp), dict(target["defaults"])
        if line == "kaggle":
            edefs.update({"auth_mode": sp.get("auth_mode") or edefs.get("auth_mode"), "model": sp.get("model") or edefs.get("model"), **({"subagent_model": sp["contract_subagent"]} if sp.get("contract_subagent") else {})})
        rlist = [{"key": m["key"], "label": m["label"], "group": m["group"], "tier": m["tier"], "value": rmap[m["key"]], "default": (dv := edefs.get(m["key"], m["default"])), "source": "override" if (m["key"] in exp_keys and rmap[m["key"]] != dv) else "default", "is_hidden": m["key"] not in vis_set, "cli_flag": m["cli_flag"], "unit": m.get("unit", "")} for m in S._PARAM_SCHEMA_LIST if m["key"] in supported and m["key"] not in inactive]
        fails, warns = sum(1 for c in checks if c["status"] == "fail"), sum(1 for c in checks if c["status"] == "warn")
        phash = hashlib.sha256(json.dumps({"line": line, "target_id": target_id, "mode": mode, "resolved": {e["key"]: e["value"] for e in rlist}, "argv_masked": argv_real, "purity_tag": purity_tag}, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        plan_id, exp_at, stop_sem, tsrc = f"lplan-{uuid.uuid4().hex[:16]}", round(now + S._PLAN_TTL_SECONDS, 3), S._stop_semantics_for_line(line), sp_b.get("tree_path")
        pub_plan = {"ok": True, "plan_id": plan_id, "expires_at": exp_at, "attempt_id": att_id, "unit_name_preview": unit_name, "line": line, "target_id": target_id, "target_name": target["name"], "runner_kind": target["runner_kind"], "preflight_mode": "host_profile", "mode": mode, "plan_hash": phash, "run_id_preview": run_id, "run_dir_preview": str(run_dir), "meta_dir_preview": str(meta_dir), "profile_path_preview": str(prof_path), "purity_tag": purity_tag, "effective_purity_tag": eff_purity, "host_purity_tag": raw_hp, "purity_downgrade_warning": pur_dg, "effective_timeouts": eff_tmo_out, "contract_version": cc.get("host_contract_version") or cc.get("local_contract_version"), "contract_warnings": list(cc.get("warnings") or ()), "capabilities_source": eff_caps.get("source"), "host_capabilities": dict(hcaps) if hcaps else None, "opening_md_preview": host_pf.get("opening_md_preview"), "mounted_readonly_files": list(host_pf.get("mounted_readonly_files") or ()), "resolved_policy": S._redact_secrets(host_pf["resolved_policy"]) if host_pf.get("resolved_policy") is not None else None, "launch_profile_preview": S._strip_private_profile_keys(lprof), "pool_routing_summary": {**{k: pool_doc[k] for k in ("personal_reserve_credits", "quota_cache_ttl_sec", "monthly_daily_pacing_enabled", "monthly_daily_pacing_multiplier", "monthly_sprint_days")}, "roles": pool_rows}, "warnings": h_warns, "errors": h_errs, "memory_summary": host_pf.get("memory_summary") if isinstance(host_pf.get("memory_summary"), dict) else (mplan["memory_summary"] if mplan else None), "context": host_pf.get("context") if isinstance(host_pf.get("context"), dict) else lprof.get("context"), "can_context_reset": bool(host_pf.get("can_context_reset", False)), "post_run_executor": "board_exec_stop_post_hook", "active_same_competition_runs": aruns, "tree_writeback_auto_downgraded": wb_dg, "tree_writeback_downgrade_reason": wb_dg_reason, "includes_main_account": inc_main, "requires_main_account_ack": bool(inc_main and not main_ack), "main_account_info": next((a for a in (target.get("account_pool") or ()) if a.get("account") == S._KAGGLE_MAIN_ACCOUNT), None), "post_run": dict(lprof["post_run"]), **stop_sem, "can_start": fails == 0, "summary": {"pass": sum(1 for c in checks if c["status"] == "pass"), "warn": warns, "fail": fails}, "checks": checks, "resolved_params": rlist, "diff_from_default": [e for e in rlist if e["source"] == "override"], "hidden_active_params": [e for e in rlist if e["is_hidden"]], "command_preview": {"argv": list(argv_real), "shell_preview": " ".join(shlex.quote(a) for a in argv_real), "workdir": str(target["workdir"])}}
        psrcs = [{"source_id": str(e.get("source_id") or ""), "parts": list(e.get("parts") or ()), "u_local_dir": str(ur.resolve()) if (ur := M.u_local_root_for_artifact(Path(str(b.get("tree_path") or b.get("brief_path") or "")))) else (str((Path(target["output_root"]) / str(b["run_id"]) / "u-local").resolve()) if b.get("run_id") else None)} for e, b in zip((mplan.get("memory") or {}).get("sources") or (), mplan.get("memory_bindings") or ())] if mplan else None
        return {"plan_id": plan_id, "plan_hash": phash, "created_at": round(now, 3), "expires_at": exp_at, "consumed": False, "consumed_at": None, "can_start": fails == 0, "warn_count": warns, "public_plan": pub_plan, "exec": {"argv_real": argv_real, "launch_profile": wprof, "wire_profile_frozen": True, "profile_path": str(prof_path), "supports_host_profile": True, "capabilities_source": eff_caps.get("source"), "python_path": str(py_p), "workdir": str(eff_wd), "snapshot_dir": str(eff_wd) if is_snap else None, "snapshot_script": str(eff_sc) if is_snap else None, "run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir), "attempt_id": att_id, "unit_name": unit_name, "line": line, "target_id": target_id, "target_slug": str(target["slug"]), "target_name": target["name"], "runner_kind": target["runner_kind"], "mode": mode, "start_mode": smode, "purity_tag": purity_tag, "resume_run_id": res_tgt["run_id"] if res_tgt else None, "includes_main_account": inc_main, "submission_accounts": list(sub_accts) if sub_en else [], "allow_main_account_explicit_ack": main_ack, "tree_path": str(Path(str(tsrc)).resolve()) if tsrc else None, "tree_source_check": (eff_kc.get("tree_res") or {}).get("validation_spec") if line == "kaggle" else (target.get("tree_next_meta") or {}).get("validation_spec"), "tree_writeback_reserved": bool(sp_b.get("tree_writeback_enabled")), "tree_writeback_auto_downgraded": wb_dg, "post_run": dict(lprof["post_run"]), "stop_mode": stop_sem["stop_mode"], "stop_signal": stop_sem["stop_signal"], "input_fingerprints": fps, "prior_u_local_dirs": list(mplan["prior_u_local_dirs"]) if mplan else [], "prior_sources": psrcs, "merged_bundle": mplan.get("merged_bundle") if mplan else None, "frozen_memory_manifest_path": str((meta_dir / "merged_memory" / "MEMORY_MERGE_MANIFEST.json").resolve()) if (mplan and mplan.get("merged_bundle")) else None, "explicit_prior_mode": bool(mplan is not None or emit_mem), "explicit_memory_mode": bool(mplan is not None or emit_mem)}}, None, 200

    def preflight(self, payload: Dict[str, Any], *, machines: Sequence[Dict[str, Any]] = (), cockpit_available: bool = False, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        rec, err, code = self._resolve_plan(payload, machines=machines, cockpit_available=cockpit_available, gen2_runs=gen2_runs)
        if err or rec is None:
            return None, err, code
        with self._lock, ST._flock_path(self.plans_path):
            self._load_plans_locked()
            self._plans[rec["plan_id"]] = rec
            self._save_plans_locked()
        return rec["public_plan"], None, 200

    def _check_kaggle_resume_ruler(self, py_p: str, run_dir: str) -> Tuple[bool, Optional[str]]:
        repo = self.kaggle_repo_dir
        try:
            proc = self._runner([py_p, "-B", str(repo / "scripts/gen2_run.py"), "--check-resume-ruler", run_dir, "--state-root", str(self.gen2_state_dir)], cwd=str(repo), env={**os.environ, "PYTHONPATH": f"{repo}:{repo / 'integrations'}"}, timeout=20.0)
            res = json.loads(proc.stdout or "null")
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return False, "resume_ruler_check_unavailable"
        if proc.returncode == 0 and isinstance(res, dict) and res.get("ok") is True and isinstance(res.get("use_frozen_snapshot"), bool):
            return res["use_frozen_snapshot"], None
        det = str(res.get("error") or "")[:250] if isinstance(res, dict) else ""
        return False, f"resume_ruler_check_failed:{det}" if det else "resume_ruler_check_unavailable"

    def _query_systemd_units_batch(self, unit_names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        clean = list(dict.fromkeys(s for u in unit_names if (s := str(u or "").strip()) and S._SAFE_UNIT_RE.match(s)))
        out = {u: {"active_state": "unknown", "sub_state": "unknown", "main_pid": 0, "kill_signal": "", "result": "", "exec_main_status": None, "exec_main_code": None} for u in clean}
        if clean:
            with contextlib.suppress(Exception):
                proc = self._runner(["systemctl", "--user", "show", *clean, "-p", "Id,ActiveState,SubState,MainPID,KillSignal,Result,ExecMainStatus,ExecMainCode"], timeout=5.0)
                if proc.returncode == 0:
                    for idx, blk in enumerate(re.split(r"\n\s*\n", (proc.stdout or "").strip())):
                        kv = dict(ln.partition("=")[::2] for ln in blk.splitlines() if "=" in ln)
                        uid = kv.get("Id", "").strip()
                        uid = uid if uid in out else (clean[idx] if idx < len(clean) else "")
                        if uid in out:
                            ems = kv.get("ExecMainStatus", "").strip()
                            out[uid] = {"active_state": kv.get("ActiveState", "unknown").strip(), "sub_state": kv.get("SubState", "unknown").strip(), "main_pid": int(kv.get("MainPID") or 0) if kv.get("MainPID", "").strip().isdigit() else 0, "kill_signal": kv.get("KillSignal", "").strip(), "result": kv.get("Result", "").strip(), "exec_main_status": int(ems) if ems.lstrip("-").isdigit() else None, "exec_main_code": kv.get("ExecMainCode", "").strip()}
        return out

    def _find_managed_start_job(self, run_id: str, *, run_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            snap = list(self._jobs)
        for j in snap:
            un, jd = str(j.get("unit_name") or "").strip(), str(j.get("run_dir") or "").strip()
            if j.get("action") == "start" and str(j.get("run_id") or "") == run_id and un and S._SAFE_UNIT_RE.match(un) and jd:
                if run_dir is None:
                    return dict(j)
                with contextlib.suppress(OSError):
                    if Path(jd).resolve() == run_dir.resolve():
                        return dict(j)
        return None

    def _reconcile_jobs_locked(self, sd_states: Dict[str, Dict[str, Any]]) -> bool:
        changed, now = False, round(self._clock(), 3)
        for j in self._jobs:
            if j.get("action") != "start" or (un := str(j.get("unit_name") or "").strip()) not in sd_states:
                continue
            sd, st = sd_states[un], str(j.get("status") or "")
            act, res, ems = str(sd.get("active_state") or "unknown"), str(sd.get("result") or ""), sd.get("exec_main_status")
            new_st = ("launched" if act in _ACTIVE_SD else ("failed" if (act == "failed" or (res and res != "success")) else (("exited" if ems == 0 and res in ("", "success") else "failed") if act == "inactive" else None))) if st in ("pending_start", "start_unknown") else (("failed" if (act == "failed" or (res and res != "success")) else (("exited" if ems in (None, 0) and res in ("", "success") else "failed") if act == "inactive" else None)) if st == "launched" else None)
            if new_st:
                j.update({"status": new_st, "reconciled_at": now})
                changed = True
        return changed

    def _assess_run_state(self, run_id: str, *, gen2_run: Optional[Dict[str, Any]] = None, managed_job: Optional[Dict[str, Any]] = None, sd_states: Optional[Dict[str, Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        if not run_id or not S._SAFE_RUN_ID_RE.match(run_id):
            return None
        priv = ST._safe_resolve_under(self.gen2_state_dir / run_id, [self.gen2_state_dir], expect="dir")
        rdoc, jdoc = (ST._read_json_safe(priv / "RUN.json"), ST._read_json_safe(priv / "JUDGE.json")) if priv else (None, None)
        cm = managed_job if managed_job is not None else self._find_managed_start_job(run_id)
        raw_d = Path(str(gen2_run["run_dir"])) if (isinstance(gen2_run, dict) and gen2_run.get("run_dir")) else (Path(str(rdoc["run_path"])) if (rdoc and rdoc.get("run_path")) else (Path(str(cm["run_dir"])) if (cm and cm.get("run_dir")) else None))
        if raw_d is None:
            return None
        from board.ouroboros import classify_gen2_line
        exp_l = str(cm["line"]) if (cm and cm.get("line") in ("kaggle", "darvin")) else (str(gen2_run.get("line") or "").lower() if isinstance(gen2_run, dict) and str(gen2_run.get("line") or "").lower() in ("kaggle", "darvin", "research") else None)
        line = classify_gen2_line(run_id, task=str((jdoc or {}).get("task") or (gen2_run or {}).get("task") or "") or None, competition=(gen2_run or {}).get("competition"), run_dir=raw_d, explicit_line=exp_l)
        roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
        if (rdir := ST._safe_resolve_under(raw_d, roots, expect="any", allow_missing_leaf=True)) is None:
            return None
        mjob = self._find_managed_start_job(run_id, run_dir=rdir)
        un = str(mjob.get("unit_name") or "").strip() if mjob else ""
        sd = (sd_states[un] if (sd_states is not None and un in sd_states) else self._query_systemd_units_batch([un]).get(un)) if un else None
        sd_act = bool(sd and sd.get("active_state") in _ACTIVE_SD)
        rp, gp = str((rdoc or {}).get("phase") or "").strip().lower(), str((gen2_run or {}).get("phase") or "").strip().lower()
        phase = "sealed" if "sealed" in (rp, gp) else (gp if gp in S._TERMINAL_PHASES else (rp if (rp and rp != "starting") else (gp or rp or ("starting" if sd_act else "unknown"))))
        w_exit = (rdoc or {}).get("writer_exited_at")
        exited = (w_exit is not None) or ((rdoc or {}).get("box_stopped") is True and phase in ("fault", "exited", "expired", "stopped"))
        if phase == "sealed":
            is_run, eff_st = False, "completed"
        elif un and sd and sd.get("active_state") != "unknown":
            is_run, eff_st = sd_act, ("running" if sd_act else ("crashed" if sd.get("active_state") == "failed" else "exited"))
        else:
            re_st = str((gen2_run or {}).get("effective_status") or "").lower()
            is_run, eff_st = (False, "crashed" if phase in ("fault", "expired") else (re_st or "exited")) if (exited or phase in S._TERMINAL_PHASES or re_st in ("completed", "crashed", "exited")) else ((True, "running") if (phase in S._ACTIVE_PHASES or re_st == "running") else (False, re_st or "unknown"))
        if not is_run and phase in S._ACTIVE_PHASES:
            phase = "sealed" if eff_st == "completed" else ("exited" if eff_st in ("crashed", "exited") else phase)
        upd = (gen2_run or {}).get("updated_at") or (mjob.get("created_at") if mjob else None)
        hba, fresh, tnote = ST._telemetry_freshness(upd, self._clock())
        if not is_run:
            fresh, tnote = "ended", None
        can_stop = bool(is_run and un and sd_act)
        mdoc, cdoc = (ST._read_json_safe(rdir / "RUN_MANIFEST.json") if rdir.is_dir() else None), (ST._read_json_safe(priv / "CONTEXT.json") if priv else None)
        can_rst = bool(can_stop and ((isinstance(mdoc, dict) and mdoc.get("can_context_reset") is True) or (isinstance(cdoc, dict) and cdoc.get("can_context_reset") is True)))
        ctx_st = None
        if isinstance(cdoc, dict):
            hl = cdoc.get("events") if isinstance(cdoc.get("events"), list) else (cdoc.get("history") if isinstance(cdoc.get("history"), list) else [])
            ctx_st = {"generation": int(cdoc.get("generation") or 0), "state": str(cdoc.get("state") or "idle"), "request_id": str(cdoc["request_id"]) if cdoc.get("request_id") else None, "ready": bool(cdoc.get("ready", False)), "stop": bool(cdoc.get("stop", False)), "blocked_reason": str(cdoc["blocked_reason"]) if cdoc.get("blocked_reason") else None, "token_warning": cdoc.get("token_warning"), "can_context_reset": can_rst, "session_id": str(cdoc["session_id"]) if cdoc.get("session_id") else None, "reasons": [str(x) for x in (cdoc.get("reasons") or ()) if str(x)], "tokens": int(cdoc["tokens"]) if isinstance(cdoc.get("tokens"), int) and not isinstance(cdoc.get("tokens"), bool) else None, "requested_at": cdoc.get("requested_at"), "history_count": len(hl), "history": [{"generation": h.get("generation"), "request_id": h.get("request_id"), "state": h.get("state"), "reason": h.get("reason") or h.get("blocked_reason"), "requested_at": h.get("requested_at") or h.get("time") or h.get("ts"), "completed_at": h.get("completed_at")} for h in hl[-8:] if isinstance(h, dict)]}
        can_res = bool((not is_run) and phase != "sealed" and exited and priv and rdir.is_dir() and ST._read_json_safe(priv / "LAUNCH_POLICY.json") and jdoc)
        rkind = ("inplace_resume" if line == "kaggle" else ("new_continuation" if (str((jdoc.get("darvin") or {}).get("slug") or "").lower() == "ppt322" or "ppt322" in run_id.lower()) else "inplace_resume")) if can_res else None
        return {"run_id": run_id, "run_dir": str(rdir), "private_dir": str(priv) if priv else None, "line": line, "competition": (gen2_run or {}).get("competition") or ((jdoc or {}).get("kaggle") or {}).get("competition") or (mjob.get("target_name") if mjob else ""), "phase": phase, "effective_status": eff_st, "is_running": is_run, "worker": (gen2_run or {}).get("worker") or ((rdoc or {}).get("host")), "gpu_indices": (gen2_run or {}).get("gpu_indices"), "remaining_sec": (gen2_run or {}).get("remaining_sec") if is_run else None, "updated_at": upd, "heartbeat_age_sec": hba, "telemetry_freshness": fresh, "telemetry_note": tnote, "dev_score": ((gen2_run or {}).get("dev_champion") or {}).get("dev_score") if isinstance((gen2_run or {}).get("dev_champion"), dict) else None, "managed": bool(un), "unit_name": un or None, "systemd": sd, **S._stop_semantics_for_line(line), "can_note": bool(is_run and ST._safe_resolve_under(rdir / "inbox", roots, expect="dir")), "can_stop": can_stop, "stop_disabled_reason": None if can_stop else ("运行未处于活动状态" if not is_run else ("非面板托管运行，为防误杀暂不支持前端停机" if not un else "托管 systemd unit 当前非活动状态")), "can_context_reset": can_rst, "context_reset_disabled_reason": None if can_rst else ("运行未处于活动状态" if not is_run else ("仅支持本面板托管且活动中的运行执行清空对话" if not (un and sd_act) else "该轮由旧版运行器启动（无 can_context_reset 能力位），不支持手动清空对话")), "context_status": ctx_st, "can_resume": can_res, "resume_kind": rkind, "writer_exited_at": w_exit}

    def start_run(self, payload: Dict[str, Any], *, machines: Sequence[Dict[str, Any]] = (), cockpit_available: bool = False, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        _ = (machines, cockpit_available, gen2_runs)
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        unk = [k for k in payload if k not in S._ALLOWED_START_KEYS]
        pid = payload["plan_id"].strip() if isinstance(payload.get("plan_id"), str) else ""
        allow_w, allow_mack, mtxt = payload.get("allow_warnings", False), payload.get("allow_main_account_explicit_ack", False), payload.get("main_account_confirm_text")
        if bad := _first_err(((bool(unk), f"unknown_field:{unk[0] if unk else ''}", 400), (not pid, "missing_plan_id", 400), (not S._SAFE_PLAN_ID_RE.match(pid), "invalid_plan_id", 400), (not isinstance(allow_w, bool), "invalid_boolean:allow_warnings", 400), (not isinstance(allow_mack, bool), "invalid_boolean:allow_main_account_explicit_ack", 400), (mtxt is not None and not isinstance(mtxt, str), "invalid_string:main_account_confirm_text", 400))):
            return bad
        exp_h, now = (payload["plan_hash"].strip() if isinstance(payload.get("plan_hash"), str) else ""), self._clock()
        with self._lock, ST._flock_path(self.plans_path), ST._flock_path(self.jobs_path):
            self._load_plans_locked()
            self._load_jobs_locked()
            if (rec := self._plans.get(pid)) is None:
                return None, "unknown_plan_id", 409
            if rec.get("consumed") or now > float(rec.get("expires_at") or 0.0):
                return None, ("plan_already_consumed" if rec.get("consumed") else "plan_expired"), 409
            ex, pub = rec["exec"], rec["public_plan"]
            sub_a = [str(a).strip().lower() for a in (ex.get("submission_accounts") or ((pub.get("launch_profile_preview") or {}).get("submission") or {}).get("accounts") or ()) if str(a).strip()]
            inc_m = bool(ex.get("includes_main_account")) or (S._KAGGLE_MAIN_ACCOUNT in sub_a)
            for cond, err, code in ((bool(exp_h and exp_h != rec.get("plan_hash")), "plan_hash_mismatch", 409), (not rec.get("can_start"), "preflight_failed", 400), (inc_m and (not allow_mack or not ex.get("allow_main_account_explicit_ack")), "main_account_requires_explicit_ack", 400), (inc_m and not (mtxt and mtxt.strip()), "main_account_confirm_text_required", 400), (inc_m and (mtxt or "").strip().lower() != S._KAGGLE_MAIN_ACCOUNT, "main_account_confirm_text_mismatch", 400), (int(rec.get("warn_count") or 0) > 0 and not allow_w, "warnings_require_confirmation", 409)):
                if cond:
                    return {"preflight": pub}, err, code
            if drift := self._verify_fingerprints(ex.get("input_fingerprints") or ()):
                return {"preflight": pub}, f"plan_inputs_drifted:{drift}", 409
            if isinstance(tsc := ex.get("tree_source_check"), dict) and tsc.get("path") and M.verify_published_tree_next_candidate(fp=Path(str(tsc["path"])), output_root=Path(str(tsc.get("output_root") or self.kaggle_output_root)), gen2_state_dir=self.gen2_state_dir, competition=str(tsc.get("competition") or ex.get("target_slug") or ""), line=str(tsc.get("line") or ex.get("line") or "kaggle"), expected_ruler=tsc.get("expected_ruler")) is None:
                return {"preflight": pub}, "tree_source_no_longer_eligible", 409
            for ps in ex.get("prior_sources") or ():
                if isinstance(ps, dict) and ps.get("u_local_dir"):
                    ust = M.resolve_u_local_dir_state(Path(str(ps["u_local_dir"])))
                    if not ust["ok"] or any(M.u_local_part_revoked(ust["publish_state"], str(pt)) for pt in (ps.get("parts") or ())):
                        return {"preflight": pub}, "memory_source_no_longer_eligible", 409
            if ex.get("snapshot_dir") or ex.get("snapshot_script"):
                sres = ST._resolve_snapshot_script_under_run(ex.get("snapshot_dir") or str(Path(str(ex["snapshot_script"])).parent.parent), run_dir=Path(str(ex["run_dir"])), allowed_roots=[self.kaggle_output_root if str(ex["line"]) == "kaggle" else self.darvin_output_root])
                if sres is None or str(sres[0]) != str(ex.get("workdir") or ""):
                    return {"preflight": pub}, "forbidden_snapshot_script", 409
                if ex["line"] == "kaggle":
                    us, rerr = self._check_kaggle_resume_ruler(str(ex["python_path"]), str(ex["run_dir"]))
                    if rerr or not us:
                        return {"preflight": pub}, rerr or "resume_ruler_requires_current_host", 409
            run_id, run_dir, meta_dir = str(ex["run_id"]), Path(str(ex["run_dir"])), Path(str(ex["meta_dir"]))
            att_id, unit_name, line, smode = str(ex["attempt_id"]), str(ex["unit_name"]), str(ex["line"]), str(ex["start_mode"])
            if bad := _first_err(((smode != "resume" and run_dir.exists() and any(run_dir.iterdir()), "run_dir_already_exists", 409), (smode == "resume" and not ((st := self._assess_run_state(str(ex.get("resume_run_id") or ""))) and st["can_resume"]), "resume_target_no_longer_eligible", 409), (any(j.get("action") == "start" and j.get("status") in ("pending_start", "start_unknown", "launched") and (str(j.get("run_dir") or "") == str(run_dir) or str(j.get("unit_name") or "") == unit_name or (smode == "resume" and str(j.get("run_id") or "") == run_id)) for j in self._jobs), "concurrent_launch_in_progress", 409))):
                return bad
            rec.update({"consumed": True, "consumed_at": round(now, 3)})
            self._save_plans_locked()
            job_id, out_l, err_l, man_p = f"ljob-{uuid.uuid4().hex[:10]}", meta_dir / "stdout.log", meta_dir / "stderr.log", meta_dir / "launch_manifest.json"
            prof_p, pr_cfg = Path(str(ex.get("profile_path") or (meta_dir / "launch_profile.json"))), (ex.get("post_run") if isinstance(ex.get("post_run"), dict) else {})
            hook_p = (meta_dir / "post_run_hook.py") if (pr_cfg.get("auto_u_local") or pr_cfg.get("notify_on_complete")) else None
            job = {"job_id": job_id, "attempt_id": att_id, "plan_id": pid, "action": "start", "status": "pending_start", "unit_name": unit_name, "stop_mode": ex["stop_mode"], "stop_signal": ex["stop_signal"], "line": line, "target_id": ex["target_id"], "target_name": ex["target_name"], "runner_kind": ex["runner_kind"], "mode": ex["mode"], "purity_tag": ex.get("purity_tag"), "includes_main_account": bool(ex.get("includes_main_account")), "submission_accounts": sub_a, "tree_path": ex.get("tree_path"), "tree_writeback_reserved": bool(ex.get("tree_writeback_reserved")), "tree_writeback_auto_downgraded": bool(ex.get("tree_writeback_auto_downgraded")), "post_run": dict(pr_cfg), "run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir), "manifest_path": str(man_p), "launch_profile_path": str(prof_p), "post_run_hook_path": str(hook_p) if hook_p else None, "stdout_log": str(out_l), "stderr_log": str(err_l), "plan_hash": rec["plan_hash"], "command_preview": pub["command_preview"], "diff_from_default": pub["diff_from_default"], "created_at": round(now, 3), "notes": [], "stop_events": []}
            self._jobs.insert(0, job)
            self._save_jobs_locked()
        lctx_p = meta_dir / "u_local_launch.json"
        try:
            meta_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(ex.get("merged_bundle"), dict):
                _, merr = M.materialize_merged_bundle_via_t(ex["merged_bundle"], meta_dir / "merged_memory", trajectory_ops_dir=self.trajectory_ops_dir)
                if merr:
                    raise OSError(merr)
            if isinstance(ex.get("launch_profile"), dict):
                ST._atomic_write_json(prof_p, ex["launch_profile"] if ex.get("wire_profile_frozen") else ST._host_profile_payload(ex["launch_profile"]), mode=0o600)
            M.ensure_gen_lock_file(run_dir.parent / f"{run_dir.name}.meta")
            ucfg = self._build_post_run_cfg(run_id=run_id, run_dir=run_dir, meta_dir=meta_dir, attempt_id=att_id, unit_name=unit_name, line=line, target_id=str(ex["target_id"]), target_name=str(ex["target_name"]), post_run=pr_cfg, tree_path=ex.get("tree_path"), tree_writeback_reserved=bool(ex.get("tree_writeback_reserved")), python_path=str(ex.get("python_path") or ""), target_slug=str(ex.get("target_slug") or ""), prior_u_local_dirs=list(ex.get("prior_u_local_dirs") or ()), prior_sources=ex.get("prior_sources"), explicit_prior_mode=bool(ex.get("explicit_prior_mode", ex.get("explicit_memory_mode"))), frozen_memory_manifest_path=ex.get("frozen_memory_manifest_path"))
            lctx = M.build_u_local_launch_context(ucfg, launch_status="pending_start")
            ST._atomic_write_json(lctx_p, lctx, mode=0o600)
            ucfg["launch_cfg_digest"] = lctx["launch_cfg_digest"]
            if hook_p is not None:
                tmp_h = hook_p.with_suffix(".py.tmp")
                with os.fdopen(os.open(str(tmp_h), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700), "w", encoding="utf-8") as fh:
                    fh.write(M.render_post_run_hook_script(ucfg))
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_h, hook_p)
            ST._atomic_write_json(man_p, {"schema": "rsi-board-launch-manifest-v3", **{k: job[k] for k in ("job_id", "attempt_id", "plan_id", "unit_name", "stop_mode", "stop_signal", "line", "target_id", "target_name", "runner_kind", "mode", "purity_tag", "includes_main_account", "tree_path", "tree_writeback_reserved", "tree_writeback_auto_downgraded", "post_run", "run_id", "run_dir", "meta_dir", "launch_profile_path", "post_run_hook_path", "stdout_log", "stderr_log", "plan_hash", "command_preview", "diff_from_default", "created_at")}, "allow_warnings": allow_w, "resolved_params": pub["resolved_params"], "checks": pub["checks"]}, mode=0o644)
        except OSError as exc:
            return self._finish_job_status(job_id, "failed", f"meta_dir_write_failed:{str(exc)[:160]}", 500)
        wd = str(ex["workdir"])
        scmd = ["systemd-run", "--user", f"--unit={unit_name}", f"--description=RSI Board {line} {ex['target_name']} ({run_id})", f"--property=WorkingDirectory={wd}", f"--property=KillSignal={ex['stop_signal']}", "--property=KillMode=mixed", "--property=TimeoutStopSec=360", f"--property=StandardOutput=append:{out_l}", f"--property=StandardError=append:{err_l}", "--setenv=PYTHONUNBUFFERED=1", f"--setenv=http_proxy={S._DEFAULT_PROXY_URL}", f"--setenv=https_proxy={S._DEFAULT_PROXY_URL}", f"--setenv=NO_PROXY={S._DEFAULT_NO_PROXY}", f"--setenv=no_proxy={S._DEFAULT_NO_PROXY}"] + ([f"--property=ExecStopPost=-{self._systemd_quote('/usr/bin/python3' if Path('/usr/bin/python3').is_file() else 'python3')} -B {self._systemd_quote(str(hook_p))}"] if hook_p is not None else []) + ((["--setenv=PYTHONPATH=.:integrations"] + (["--setenv=GEN2_FROZEN_SNAPSHOT_ACTIVE=1"] if ex.get("snapshot_dir") else [])) if line == "kaggle" else []) + ["--", *ex["argv_real"]]
        try:
            proc = self._runner(scmd, cwd=wd, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            M.update_u_local_launch_status(lctx_p, "start_unknown")
            return self._finish_job_status(job_id, "start_unknown", f"systemd_run_uncertain:{str(exc)[:180]}", 500, sd=self._query_systemd_units_batch([unit_name]).get(unit_name))
        if proc.returncode != 0:
            M.update_u_local_launch_status(lctx_p, "failed")
            return self._finish_job_status(job_id, "failed", f"systemd_run_failed:{(proc.stderr or proc.stdout or f'rc={proc.returncode}').strip()[:240]}", 500)
        sd = self._query_systemd_units_batch([unit_name]).get(unit_name) or {}
        act, res, ems = str(sd.get("active_state") or "unknown"), str(sd.get("result") or ""), sd.get("exec_main_status")
        fst, ferr, code = ("launched", None, 200) if act in _ACTIVE_SD else (("exited", None, 200) if (act == "inactive" and ems in (None, 0) and res in ("", "success")) else ("failed" if act in ("failed", "inactive") else "start_unknown", f"unit_exited_immediately:{act}/{res}/rc={ems}", 500))
        M.update_u_local_launch_status(lctx_p, fst)
        return self._finish_job_status(job_id, fst, ferr, code, sd=sd)

    def _finish_job_status(self, job_id: str, status: str, err: Optional[str], code: int, *, sd: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        job = None
        with self._lock, ST._flock_path(self.jobs_path):
            self._load_jobs_locked()
            for r in self._jobs:
                if r.get("job_id") == job_id:
                    r.update({"status": status, **({"systemd": sd} if sd is not None else {}), **({"error": err} if err else {})})
                    job = dict(r)
                    break
            self._save_jobs_locked()
        return job, err, code

    def get_jobs(self, *, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
        with self._lock, ST._flock_path(self.jobs_path):
            self._load_jobs_locked()
            jsnap = [dict(j) for j in self._jobs[:50]]
        sd_st = self._query_systemd_units_batch([str(j.get("unit_name") or "") for j in jsnap if j.get("action") == "start" and j.get("unit_name")])
        with self._lock, ST._flock_path(self.jobs_path):
            self._load_jobs_locked()
            if self._reconcile_jobs_locked(sd_st):
                self._save_jobs_locked()
            jcopy = [{**j, **({"systemd": sd_st[j["unit_name"]]} if j.get("unit_name") in sd_st else {})} for j in self._jobs[:50]]
        runs, seen = [], set()
        for r in gen2_runs:
            if isinstance(r, dict) and (rid := str(r.get("run_id") or "")) and rid not in seen and (st := self._assess_run_state(rid, gen2_run=r, sd_states=sd_st)) and st["line"] in ("kaggle", "darvin"):
                seen.add(rid)
                runs.append(st)
        for j in jcopy:
            if j.get("action") == "start" and (rid := str(j.get("run_id") or "")) and rid not in seen and (j.get("systemd") or {}).get("active_state") in _ACTIVE_SD and (st := self._assess_run_state(rid, managed_job=j, sd_states=sd_st)):
                seen.add(rid)
                runs.insert(0, st)
        return {"generated_at": round(self._clock(), 3), "jobs": jcopy, "runs": runs[:40]}

    def _lookup_run(self, raw_rid: Any, gen2_runs: Sequence[Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]], Optional[Tuple[None, str, int]]]:
        if not (rid := str(raw_rid or "").strip()) or not S._SAFE_RUN_ID_RE.match(rid):
            return "", None, (None, "invalid_run_id", 400)
        st = self._assess_run_state(rid, gen2_run={str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}.get(rid))
        return (rid, st, None) if st is not None else (rid, None, (None, "run_not_found", 404))

    def send_note(self, *, run_id: str, text: str, sender: str = "owner", gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        _ = sender
        body = str(text or "").strip()
        rid, st, err = self._lookup_run(run_id, gen2_runs)
        if bad := err or _first_err(((not body, "empty_note_text", 400), (len(body) > 4000, "note_too_long", 400), (not st["is_running"] or st["phase"] == "sealed", "run_not_active", 400), (not st["can_note"], "inbox_not_supported_for_run", 400))):
            return bad
        kpy, ksc = self.kaggle_repo_dir / ".venv/bin/python", self.kaggle_repo_dir / "scripts/gen2_run.py"
        if not kpy.is_file() or not ksc.is_file():
            return None, "note_helper_unavailable", 500
        tdir = Path(tempfile.mkdtemp(prefix="rsi-board-note-"))
        os.chmod(tdir, 0o700)
        try:
            with os.fdopen(os.open(str(nf := tdir / "note.txt"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
                fh.write(body)
            proc = self._runner([str(kpy), "-B", str(ksc), "--state-root", str(self.gen2_state_dir), "--note", str(st["run_dir"]), "--note-file", str(nf), "--sender", "owner"], cwd=str(self.kaggle_repo_dir), env={**os.environ, "PYTHONPATH": f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"}, timeout=15.0)
        finally:
            shutil.rmtree(tdir, ignore_errors=True)
        if proc.returncode != 0:
            return None, f"note_failed:rc={proc.returncode}", 500
        raw = {}
        with contextlib.suppress(ValueError):
            if (proc.stdout or "").strip() and isinstance(p := json.loads(proc.stdout), dict):
                raw = p
        now = self._clock()
        rec = {"ok": True, "run_id": rid, "note_id": str(raw.get("note_id") or raw.get("id")) if (raw.get("note_id") or raw.get("id")) is not None else None, "seq": raw["seq"] if isinstance(raw.get("seq"), int) and not isinstance(raw.get("seq"), bool) else None, "timestamp": raw.get("ts") or raw.get("timestamp") or round(now, 3), "chars": len(body)}
        audit = {"job_id": f"lnote-{uuid.uuid4().hex[:8]}", "action": "note", "status": "sent", "run_id": rid, "line": st["line"], "sender": "owner", "note_id": rec["note_id"], "seq": rec["seq"], "chars": len(body), "created_at": round(now, 3)}
        self._record_audit(audit)
        return {**rec, "receipt": rec, "audit": audit}, None, 200

    def context_reset(self, *, run_id: str, action: str, request_id: Optional[str] = None, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        act, req_id = str(action or "").strip().lower(), str(request_id or "").strip() or None
        rid, st, err = self._lookup_run(run_id, gen2_runs)
        if bad := _first_err(((act not in ("request", "cancel", "status"), "invalid_context_reset_action", 400), (bool(req_id and not S._SAFE_RUN_ID_RE.match(req_id)), "invalid_request_id", 400))) or err:
            return bad
        if act == "status" and (not st["is_running"] or not st.get("can_context_reset")):
            cs = st.get("context_status") or {}
            return {"ok": True, "run_id": rid, "action": "status", "can_context_reset": bool(st.get("can_context_reset")), "disabled_reason": st.get("context_reset_disabled_reason"), "generation": cs.get("generation", 0), "state": cs.get("state", "idle"), "request_id": cs.get("request_id"), "ready": bool(cs.get("ready", False)), "stop": bool(cs.get("stop", False)), "blocked_reason": cs.get("blocked_reason"), "session_id": cs.get("session_id"), "reasons": list(cs.get("reasons") or ()), "tokens": cs.get("tokens"), "requested_at": cs.get("requested_at"), "history": list(cs.get("history") or ())}, None, 200
        if act != "status":
            if bad := _first_err(((not st["is_running"] or st["phase"] == "sealed", "run_not_active", 409), (not st.get("managed"), "external_run_context_reset_unsupported", 409), (not st.get("can_context_reset"), "context_reset_not_supported_for_run", 409))):
                return bad
            req_id = (req_id or f"ctxreq-{uuid.uuid4().hex[:12]}") if act == "request" else (req_id or (st.get("context_status") or {}).get("request_id"))
            if act == "cancel" and not req_id:
                return None, "missing_pending_request_id", 400
        wd = self.kaggle_repo_dir if st["line"] == "kaggle" else (self.darvin_repo_dir if (self.darvin_repo_dir / "darvin_service_runner.py").is_file() else self.darvin_workspace_root / "darvin-rsi")
        py_b, sc_p = wd / ".venv/bin/python", wd / ("scripts/gen2_run.py" if st["line"] == "kaggle" else "darvin_service_runner.py")
        if not py_b.is_file() or not sc_p.is_file():
            return None, "context_reset_helper_unavailable", 500
        proc = self._runner([str(py_b), "-B", str(sc_p), "--context-reset", act, "--run-dir", str(st["run_dir"]), "--state-root", str(self.gen2_state_dir), *(["--request-id", req_id] if req_id else [])], cwd=str(wd), env={**os.environ, "PYTHONPATH": f"{wd}:{wd / 'integrations'}" if st["line"] == "kaggle" else str(wd)}, timeout=15.0)
        lines, raw = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()], {}
        with contextlib.suppress(ValueError):
            if lines and isinstance(p := json.loads(lines[-1]), dict):
                raw = p
        if proc.returncode != 0 or raw.get("ok") is False:
            em = str(raw.get("error") or raw.get("blocked_reason") or f"context_reset_{act}_failed:rc={proc.returncode}")
            return None, em, 409 if (act == "cancel" and "switching" in em.lower()) else 500
        hist = list((st.get("context_status") or {}).get("history") or ())
        resp = {"ok": True, "run_id": rid, "action": act, "can_context_reset": bool(raw.get("can_context_reset", st.get("can_context_reset"))), "generation": int(raw.get("generation") or 0), "state": str(raw.get("state") or "idle"), "request_id": str(raw["request_id"]) if raw.get("request_id") else req_id, "ready": bool(raw.get("ready", False)), "stop": bool(raw.get("stop", False)), "blocked_reason": str(raw["blocked_reason"]) if raw.get("blocked_reason") else None, "token_warning": raw.get("token_warning"), "session_id": str(raw["session_id"]) if raw.get("session_id") else None, "reasons": [str(x) for x in (raw.get("reasons") or ()) if str(x)], "tokens": raw.get("tokens") if isinstance(raw.get("tokens"), int) and not isinstance(raw.get("tokens"), bool) else None, "requested_at": raw.get("requested_at"), "history_count": int(raw["history_count"]) if isinstance(raw.get("history_count"), int) else len(hist), "history": hist}
        if act in ("request", "cancel"):
            audit = {"job_id": f"lctx-{uuid.uuid4().hex[:8]}", "action": f"context_reset_{act}", "status": resp["state"], "run_id": rid, "line": st["line"], "request_id": resp["request_id"], "generation": resp["generation"], "created_at": round(self._clock(), 3)}
            self._record_audit(audit)
            resp["audit"] = audit
        return resp, None, 200

    def stop_run(self, *, run_id: str, confirm: bool, reason: str = "owner_board_stop", gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if confirm is not True:
            return None, "confirm_required", 400
        rid, st, err = self._lookup_run(run_id, gen2_runs)
        if err:
            return err
        un = str(st["unit_name"] or "").strip()
        if bad := _first_err(((not st["managed"], "external_run_stop_unsupported", 409), (not st["is_running"] or st["phase"] == "sealed" or not st["can_stop"], "managed_unit_not_active", 409), (not un or not S._SAFE_UNIT_RE.match(un) or not (mjob := self._find_managed_start_job(rid, run_dir=Path(st["run_dir"]))) or str(mjob.get("unit_name") or "") != un, "external_run_stop_unsupported", 409), ((self._query_systemd_units_batch([un]).get(un) or {}).get("active_state") not in _ACTIVE_SD, "managed_unit_not_active", 409))):
            return bad
        if (proc := self._runner(["systemctl", "--user", "stop", "--no-block", un], timeout=10.0)).returncode != 0:
            return None, f"systemctl_stop_failed:{(proc.stderr or proc.stdout or f'rc={proc.returncode}').strip()[:160]}", 500
        sem = S._stop_semantics_for_line(st["line"])
        method, det = f"systemctl_stop_{sem['stop_signal'].lower()}", f"已向托管单元 {un} 发送 {sem['stop_signal']}（{sem['stop_mode_label']}）"
        audit = {"job_id": f"lstop-{uuid.uuid4().hex[:8]}", "action": "stop", "status": "stop_requested", "run_id": rid, "run_dir": st["run_dir"], "line": st["line"], "unit_name": un, "stop_mode": sem["stop_mode"], "stop_signal": sem["stop_signal"], "method": method, "reason": re.sub(r"[\r\n]+", " ", str(reason or "owner_board_stop")).strip()[:160], "detail": det, "created_at": round(self._clock(), 3)}
        self._record_audit(audit)
        return {"ok": True, "run_id": rid, "unit_name": un, "stop_mode": sem["stop_mode"], "stop_mode_label": sem["stop_mode_label"], "method": method, "detail": det, "audit": audit}, None, 200

    def render_template_profile(self, name_or_id: str, *, machines: Sequence[Dict[str, Any]] = (), cockpit_available: bool = False, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not (needle := str(name_or_id or "").strip()):
            return None, "missing_template_name"
        if (tpl := next((t for t in self.get_templates().get("templates", []) if needle in (t.get("name"), t.get("id"))), None)) is None:
            return None, f"template_not_found:{needle}"
        vals, ovrs = dict(tpl.get("values") or {}), dict(tpl.get("overrides") or {})
        vals.pop("allow_main_account_explicit_ack", None)
        ovrs.pop("allow_main_account_explicit_ack", None)
        rec, err, _ = self._resolve_plan({"line": tpl.get("line"), "target_id": tpl.get("target_id"), "mode": tpl.get("mode") or "default", "values": vals, "overrides": ovrs}, machines=machines, cockpit_available=cockpit_available, gen2_runs=gen2_runs)
        return (None, err or "preflight_failed") if (err or rec is None) else ({"template": tpl, "plan": rec["public_plan"], "profile": rec["exec"]["launch_profile"], "argv_real": rec["exec"]["argv_real"], "includes_main_account": bool(rec["exec"].get("includes_main_account"))}, None)
