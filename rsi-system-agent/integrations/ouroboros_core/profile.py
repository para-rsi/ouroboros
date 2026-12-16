"""Versioned declarative launch profile (gen2-profile/v1) parser, validator, and policy helpers."""
from __future__ import annotations
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any
from ._host import chk_num
from .batch_llm import resolve_batch_llm
from .box import IMAGE_PROFILES
from .context import normalize_context, normalize_memory
from .deep_research import DEFAULT_GATEWAY_HEALTH_URL, DEFAULT_JOB_TIMEOUT_SEC, DEFAULT_MAX_DR_PER_DAY, DEFAULT_MAX_DR_PER_RUN, DEFAULT_MIN_REMAINING_SEC, DR_PROVIDERS, LIVE_DEFAULT_DR_PROVIDER, resolve_dr_providers
from .egress_gate import DEFAULT_BLOCKED_DOMAINS, DEFAULT_DIRECT_DOMAINS, DEFAULT_PROXY_URL, _validate_domain_list, parse_proxy_url
from .executor import THINKING_LEVELS
from .quota_routing import parse_pool_routing_block, reject_agy_identifier
from .service import EARLY_FINISH_MODES

SCHEMA_VERSION, MAIN_ACCOUNT_NAME = "gen2-profile/v1", "zhitaoz"
VALID_LINES, STARTPOINT_MODES, STARTPOINT_KINDS = ("kaggle-live", "darvin", "rsi-research"), ("warm", "greenfield", "resume"), ("clean_skeleton", "history_carryover")
PURITY_TAGS, GPU_BORROW_MODES = ("greenfield_pure", "custom_hybrid", "warm_carryover", "warm_stripped_clean", "resume"), ("dedicated", "cpu_dynamic_borrow")
DEFAULT_ALT_WORKER_ORIGIN, DEFAULT_ALT_WORKER_QUOTA_URL, DEFAULT_ALT_WORKER_KEY_FILE = "http://127.0.0.1:8789", "http://127.0.0.1:8789/v1/quota", "~/.config/phanthy-local-api/api-key"
DEFAULT_ALT_WORKER_MODEL, KAGGLE_DEFAULT_ALT_WORKER_MODEL = "claude-fable-5-2", "claude-opus-5-5"
ALLOWED_ALT_WORKER_MODELS = (DEFAULT_ALT_WORKER_MODEL, KAGGLE_DEFAULT_ALT_WORKER_MODEL)
DEFAULT_ALT_WORKER_MAX_CALLS, DEFAULT_L1_MAX_CALLS, DEFAULT_ALT_WORKER_MAX_CONCURRENT, DEFAULT_ALT_WORKER_MIN_CREDITS, DEFAULT_MAX_CONCURRENT_SUBAGENTS = 10, 200, 1, 3000, 6
ALLOWED_ALT_WORKER_KEY_DIRS = ("~/.config/phanthy-local-api", "~/.config/rsi-secrets")
CARRYOVER_MOUNT_TOKENS = ("carryover", "pre-pause", "prior", "history", "prev-round", "archive", "checkpoint", "warm", "resume", "solution", "baseline")
DEFAULT_LINE_TIMEOUTS = {"kaggle-live": {"score_timeout": 600, "delivery_timeout": 240}, "darvin": {"score_timeout": 60, "delivery_timeout": 30}, "rsi-research": {"score_timeout": 600, "delivery_timeout": 240}}
TIMEOUT_BOUNDS = {"score_timeout": (1, 14400), "delivery_timeout": (1, 3600)}
TASK_TIMEOUT_TABLE: dict[str, dict[str, int]] = {}
_REGISTERED_TASK_TIMEOUT_DEFAULTS: dict[str, dict[str, int]] = {}
def validate_alt_worker_key_file_path(raw_key_file: str) -> str:
    p = Path(str(raw_key_file)).expanduser()
    if p.is_symlink():
        raise ValueError(f"alt_worker.key_file must not be a symlink: {raw_key_file}")
    parent, roots = p.parent.resolve(strict=False), [Path(d).expanduser().resolve(strict=False) for d in ALLOWED_ALT_WORKER_KEY_DIRS]
    if not any(parent == r or parent.is_relative_to(r) for r in roots):
        raise ValueError(f"alt_worker.key_file outside controlled dirs: {raw_key_file!r}")
    if len(roots) > 1 and parent == roots[1] and "alt-worker" not in p.name.lower() and "phanthy" not in p.name.lower():
        raise ValueError(f"alt_worker.key_file under rsi-secrets must be dedicated alt-worker file: {p.name!r}")
    return str(raw_key_file)
def validate_timeout_seconds(value: Any, field: str, *, allow_none: bool = False) -> int | None:
    lo, hi = TIMEOUT_BOUNDS["delivery_timeout" if field.endswith("delivery_timeout") else "score_timeout"]
    return None if (value is None and allow_none) else chk_num(value, field, lo, hi)
def register_task_timeout_defaults(table: Mapping[str, Mapping[str, int]]) -> None:
    _REGISTERED_TASK_TIMEOUT_DEFAULTS.clear()
    for rk, vals in table.items():
        if (k := str(rk or "").strip().casefold()) and isinstance(vals, Mapping):
            _REGISTERED_TASK_TIMEOUT_DEFAULTS[k] = {f: validate_timeout_seconds(vals.get(f), f"task_overrides.{k}.{f}") for f in ("score_timeout", "delivery_timeout")}
def resolve_task_timeouts(competition_or_board: str, line: str = "kaggle-live", *, task_overrides=None, task_defaults=None, explicit=None, frozen=None) -> dict[str, int]:
    key, base = str(competition_or_board or "").strip().casefold(), dict(DEFAULT_LINE_TIMEOUTS.get(line, DEFAULT_LINE_TIMEOUTS["kaggle-live"]))
    for tbl in (_REGISTERED_TASK_TIMEOUT_DEFAULTS, task_overrides or {}):
        for k, v in tbl.items():
            if str(k).strip().casefold() == key and isinstance(v, Mapping):
                base.update({f: int(v[f]) for f in ("score_timeout", "delivery_timeout") if v.get(f) is not None})
    for src in (task_defaults, frozen, explicit):
        if isinstance(src, Mapping):
            base.update({f: validate_timeout_seconds(src[f], f) for f in ("score_timeout", "delivery_timeout") if src.get(f) is not None})
    return base
def is_carryover_mount(mount_key: str, source_path: str | Path) -> bool:
    return any(tok in f"{mount_key} {source_path}".lower() for tok in CARRYOVER_MOUNT_TOKENS)
def filter_greenfield_readonly(readonly: dict[str, str] | None, *, public_data_allowlist=None) -> tuple[dict[str, str], list[str]]:
    allow, kept, dropped = set(public_data_allowlist or ()), {}, []
    for k, v in (readonly or {}).items():
        (dropped.append(k) if (k not in allow and is_carryover_mount(k, v)) else kept.__setitem__(k, v))
    return kept, dropped
def validate_dev_brief_next_path(raw_path: str | Path | None) -> str | None:
    if not raw_path:
        return None
    p = Path(str(raw_path)).expanduser()
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"dev_brief_next_path missing or symlink: {raw_path!r}")
    return str(p.resolve())
def _strict_bool(value: Any, field: str, *, default: bool = False) -> bool:
    if value is None or isinstance(value, bool):
        return default if value is None else value
    raise ValueError(f"{field} must be a boolean, got {value!r}")
def validate_submission_accounts(accounts, *, enabled: bool, allow_main_account_explicit_ack: bool = False, line: str = "kaggle-live") -> dict[str, Any]:
    en, ack, norm = _strict_bool(enabled, "submission.enabled"), _strict_bool(allow_main_account_explicit_ack, "submission.allow_main_account_explicit_ack"), [str(a).strip().lower() for a in (accounts or ()) if str(a).strip()]
    includes_main = MAIN_ACCOUNT_NAME in norm
    if en and includes_main and ack is not True:
        raise ValueError(f"main account {MAIN_ACCOUNT_NAME!r} requires allow_main_account_explicit_ack=True")
    return {"enabled": en, "effective_enabled": bool(en and norm and line != "rsi-research"), "accounts": norm, "includes_main_account": includes_main, "allow_main_account_explicit_ack": ack}
def compute_purity_tag(startpoint: dict[str, Any], *, memory=None, has_memory_sources=None) -> str:
    mode = str(startpoint.get("mode") or "greenfield").strip().lower()
    if mode == "resume":
        return "resume"
    has_mem = bool(has_memory_sources) if has_memory_sources is not None else bool(isinstance(memory, dict) and memory.get("enabled") and memory.get("sources"))
    kind = str(startpoint.get("startpoint_kind") or "clean_skeleton").strip().lower()
    if mode == "greenfield":
        return "greenfield_pure" if (kind == "clean_skeleton" and not has_mem and not startpoint.get("tree_enabled") and not startpoint.get("dev_brief_next_path")) else "custom_hybrid"
    return "warm_stripped_clean" if kind == "clean_skeleton" and not has_mem else "warm_carryover"
def resolve_asset_controls(raw) -> dict[str, Any]:
    d = dict(raw) if isinstance(raw, dict) else {}
    return {"automatic_enabled": d.get("automatic_enabled"), "allow_remote_fetch": d.get("allow_remote_fetch"), "remote_cache_dir": d.get("remote_cache_dir")}
def parse_profile(raw: dict[str, Any], *, task_timeout_overrides=None, task_defaults=None, frozen_timeouts=None) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("schema_version") not in (None, SCHEMA_VERSION) or (line := str(raw.get("line") or "").strip()) not in VALID_LINES:
        raise ValueError("invalid profile, schema_version, or line")
    rt, rsp, rres, rtb, rmr, ralt, rnet, rsub, rpr = (dict(raw.get(k) or {}) for k in ("target", "startpoint", "resources", "timing_budget", "model_routing", "alt_worker", "network_research", "submission", "post_run"))
    comp, is_live, sp_mode = str(rt.get("competition_or_board") or rt.get("task") or "").strip(), str(rt.get("mode") or ("replay" if line == "rsi-research" else "live")).strip().lower() == "live", str(rsp.get("mode") or "greenfield").strip().lower()
    sp_kind = str(rsp.get("startpoint_kind") or ("history_carryover" if (sp_mode == "warm" or rsp.get("startpoint_path") or rsp.get("startpoint_id")) else "clean_skeleton"))
    if sp_mode not in STARTPOINT_MODES or sp_kind not in STARTPOINT_KINDS:
        raise ValueError("invalid startpoint mode or kind")
    startpoint = {**rsp, "mode": sp_mode, "startpoint_kind": sp_kind, "dev_brief_next_path": validate_dev_brief_next_path(rsp.get("dev_brief_next_path")), "tree_enabled": bool(rsp.get("tree_enabled", False)), "tree_writeback_enabled": bool(rsp.get("tree_writeback_enabled", sp_mode != "greenfield")), "isolate_cache": bool(rsp.get("isolate_cache", sp_mode == "greenfield"))}
    memory, context = normalize_memory(raw), (normalize_context(raw["context"]) if raw.get("context") is not None else None)
    startpoint["purity_tag"] = (purity_tag := compute_purity_tag(startpoint, memory=memory))
    pool_routing = parse_pool_routing_block(raw["pool_routing"], is_research_offline=(line == "rsi-research")) if raw.get("pool_routing") is not None else None
    model, thinking = str(rmr.get("model") or "gpt-6.2-sol").strip(), str(rmr.get("thinking") or "medium").strip()
    reject_agy_identifier(model, "model_routing.model")
    if thinking not in THINKING_LEVELS:
        raise ValueError(f"invalid thinking level: {thinking!r}")
    alt_en, alt_model = bool(ralt.get("enabled", False)), str(ralt.get("model") or (KAGGLE_DEFAULT_ALT_WORKER_MODEL if line == "kaggle-live" else DEFAULT_ALT_WORKER_MODEL)).strip()
    reject_agy_identifier(alt_model, "alt_worker.model")
    if alt_en and alt_model not in ALLOWED_ALT_WORKER_MODELS:
        raise ValueError(f"alt_worker.model locked to {ALLOWED_ALT_WORKER_MODELS}, got {alt_model!r}")
    alt_worker = {**ralt, "enabled": alt_en, "upstream": str(ralt.get("upstream") or "gateway"), "model": alt_model, "key_file": validate_alt_worker_key_file_path(ralt["key_file"]) if (alt_en and ralt.get("key_file")) else ralt.get("key_file", DEFAULT_ALT_WORKER_KEY_FILE), "origin": str(ralt.get("origin") or DEFAULT_ALT_WORKER_ORIGIN), "quota_probe_url": str(ralt.get("quota_probe_url") or DEFAULT_ALT_WORKER_QUOTA_URL), "max_calls_per_run": int(ralt.get("max_calls_per_run", DEFAULT_ALT_WORKER_MAX_CALLS)), "max_concurrent_calls": int(ralt.get("max_concurrent_calls", DEFAULT_ALT_WORKER_MAX_CONCURRENT)), "min_remaining_total_credits": int(ralt.get("min_remaining_total_credits", DEFAULT_ALT_WORKER_MIN_CREDITS))}
    l1, l2, l3 = dict(rnet.get("l1_search") or {}), dict(rnet.get("l2_egress") or {}), dict(rnet.get("l3_dr") or {})
    if l1.get("enabled") and is_live and not l1.get("search_env_file"):
        raise ValueError("network_research.l1_search.search_env_file required in live mode")
    l2_proxy = str(l2.get("proxy_url") or DEFAULT_PROXY_URL)
    if l2.get("enabled"):
        parse_proxy_url(l2_proxy)
    l2_blk, (l3_provs, l3_def), l3_eff = list(_validate_domain_list(l2.get("blocked_domains") or (), "blocked_domains")), resolve_dr_providers(l3.get("default_provider", LIVE_DEFAULT_DR_PROVIDER), l3.get("allowed_providers", DR_PROVIDERS)), bool(l3.get("enabled", False) and is_live)
    net = {"l1_search": {**l1, "enabled": bool(l1.get("enabled", False)), "max_calls_per_run": int(l1.get("max_calls_per_run", DEFAULT_L1_MAX_CALLS))}, "l2_egress": {**l2, "enabled": bool(l2.get("enabled", False)), "allow_public": bool(l2.get("allow_public", False)), "proxy_url": l2_proxy, "allowed_domains": list(_validate_domain_list(l2.get("allowed_domains") or (), "allowed_domains")), "blocked_domains": l2_blk, "effective_blocked_domains": sorted(set(DEFAULT_BLOCKED_DOMAINS) | set(l2_blk)), "direct_domains": list(_validate_domain_list(l2.get("direct_domains") or DEFAULT_DIRECT_DOMAINS, "direct_domains")), "ports": sorted(set(l2.get("ports") or (80, 443)))}, "l3_dr": {**l3, "enabled": bool(l3.get("enabled", False)), "effective_enabled": l3_eff, "adapter": "DeepResearchManager" if l3_eff else "DisabledDRAdapter", "default_provider": l3_def, "allowed_providers": list(l3_provs), "allow_follow_up": bool(l3.get("allow_follow_up", True)), "max_per_run": int(l3.get("max_per_run", DEFAULT_MAX_DR_PER_RUN)), "max_per_day": int(l3.get("max_per_day", DEFAULT_MAX_DR_PER_DAY)), "timeout_sec": float(l3.get("timeout_sec", DEFAULT_JOB_TIMEOUT_SEC)), "min_remaining_sec": float(l3.get("min_remaining_sec", DEFAULT_MIN_REMAINING_SEC)), "health_url": str(l3.get("health_url") or DEFAULT_GATEWAY_HEALTH_URL)}, "fetch": {**(rnet.get("fetch") or {}), "enabled": bool((rnet.get("fetch") or {}).get("enabled", False) and is_live)}, "paper": {**(rnet.get("paper") or {}), "enabled": bool((rnet.get("paper") or {}).get("enabled", False) and is_live)}}
    timeouts, ef, gbm, imgp = resolve_task_timeouts(comp, line, task_overrides=task_timeout_overrides, task_defaults=task_defaults, explicit=rtb, frozen=frozen_timeouts), str(rtb.get("early_finish") or "allow"), str(rres.get("gpu_borrow_mode") or "dedicated"), str(rres.get("image_profile") or "full")
    if ef not in EARLY_FINISH_MODES or gbm not in GPU_BORROW_MODES or imgp not in IMAGE_PROFILES:
        raise ValueError("invalid early_finish, gpu_borrow_mode, or image_profile")
    sub = {**rsub, **validate_submission_accounts(rsub.get("accounts"), enabled=_strict_bool(rsub.get("enabled"), "submission.enabled", default=False), allow_main_account_explicit_ack=_strict_bool(rsub.get("allow_main_account_explicit_ack"), "submission.allow_main_account_explicit_ack", default=False), line=line)}
    sub_en = bool(rmr.get("subagent_enabled", False))
    return {"schema_version": SCHEMA_VERSION, "line": line, "profile_id": raw.get("profile_id"), "run_id": raw.get("run_id"), "run_dir": raw.get("run_dir"), "state_root": raw.get("state_root"), "notes": raw.get("notes"), "asset_policy": raw.get("asset_policy"), "asset_controls": resolve_asset_controls(raw.get("asset_controls")), "batch_llm": resolve_batch_llm(raw.get("batch_llm")), "purity_tag": purity_tag, "warnings": [], "target": {**rt, "task": str(rt.get("task") or ("kaggle" if line == "kaggle-live" else comp)), "competition_or_board": comp, "mode": "live" if is_live else "replay"}, "startpoint": startpoint, "context": context, "pool_routing": pool_routing, "resources": {**rres, "gpu_borrow_mode": gbm, "image_profile": imgp, "gpu_enabled": False if gbm == "cpu_dynamic_borrow" else bool(rres.get("gpu_enabled", line == "kaggle-live")), "gpus": 0 if gbm == "cpu_dynamic_borrow" else int(rres.get("gpus", 1))}, "timing_budget": {**rtb, **timeouts, "early_finish": ef}, "model_routing": {**rmr, "model": model, "thinking": thinking, "subagent_enabled": sub_en, "subagent_upstream": str(rmr.get("subagent_upstream") or "inherit") if sub_en else "inherit", "quota_limit": float(rmr["quota_limit"]) if rmr.get("quota_limit") is not None else 0.0, "max_concurrent_subagents": int(rmr.get("max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS))}, "alt_worker": alt_worker, "network_research": net, "submission": sub, "post_run": {**rpr, "auto_u_local": bool(rpr.get("auto_u_local", True))}, **({"memory": memory} if memory is not None else {}), **({"memory_bindings": [dict(b) for b in raw["memory_bindings"]]} if raw.get("memory_bindings") is not None else {}), **({"memory_tree_path": str(raw["memory_tree_path"])} if raw.get("memory_tree_path") is not None else {})}
def load_profile(path: str | Path, *, task_timeout_overrides=None, task_defaults=None, frozen_timeouts=None) -> dict[str, Any]:
    return parse_profile(json.loads(Path(path).read_text(encoding="utf-8")), task_timeout_overrides=task_timeout_overrides, task_defaults=task_defaults, frozen_timeouts=frozen_timeouts)
def redact_policy_for_output(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if ((kl := str(k).lower()) != "max_tokens_per_run" and not (kl == "reset_context_tokens" and type(v) is int) and not kl.endswith(("_file", "_path", "_dir", "_var", "_url")) and any(t in kl for t in ("api_key", "secret", "token", "password"))) else redact_policy_for_output(v)) for k, v in obj.items()}
    return [redact_policy_for_output(x) for x in obj] if isinstance(obj, list) else obj
def _normalize_for_resume_compare(policy: dict[str, Any]) -> dict[str, Any]:
    cp = json.loads(json.dumps(policy or {}))
    for k, d in (("gpu_borrow_mode", "dedicated"), ("gpu_borrow_allow_idle_serving", False), ("gpu_borrow_max_concurrent_jobs", 1), ("max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS)):
        cp.setdefault(k, d)
    cp.setdefault("gpu_borrow_share_scope", "idle_serving_only" if bool(cp.get("gpu_borrow_allow_idle_serving")) else "empty_only")
    if isinstance(cp.get("adapters"), dict) and "gpu_borrow" not in cp["adapters"]:
        cp["adapters"]["gpu_borrow"] = "GpuJobRunner" if (cp.get("mode") == "live" and not cp.get("dry_run")) else "Disabled"
    not (cp.get("batch_llm") or {}).get("enabled") and cp.pop("batch_llm", None)
    cp.get("pool_routing") is None and cp.pop("pool_routing", None)
    if isinstance(dr := (cp.get("network_research") or {}).get("l3_dr"), dict):
        if dr.get("default_provider") == "chatgpt":
            dr["default_provider"] = LIVE_DEFAULT_DR_PROVIDER
        if dr.get("effective_enabled"):
            dr["allowed_providers"] = sorted(dr.get("allowed_providers") or ["chatgpt_dr", "chatgpt_pro", "gemini_chat"])
            dr.setdefault("allow_follow_up", False)
        else:
            dr.pop("allowed_providers", None)
            dr.pop("allow_follow_up", None)
    if isinstance(ap := cp.get("asset_policy"), dict) and ap.get("automatic") and not ap.setdefault("allow_remote_fetch", False):
        ap.pop("remote_cache_dir", None)
    if isinstance(sp := cp.get("startpoint"), dict):
        [sp.pop(k, None) for k in ("mode", "resume_run_dir", "purity_tag")]
    return cp
def validate_resume_policy(frozen: dict[str, Any], current: dict[str, Any]) -> None:
    left, right = _normalize_for_resume_compare(frozen), _normalize_for_resume_compare(current)
    if diffs := [k for k in sorted(set(left) | set(right)) if left.get(k) != right.get(k)]:
        raise ValueError("resume policy differs from the frozen launch (drifted field(s): " + ", ".join(diffs) + ")")
