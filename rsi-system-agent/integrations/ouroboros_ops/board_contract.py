"""Ops-layer authoritative board contract, task timeout resolver, and JSON exporter."""
from collections.abc import Mapping
from contextlib import suppress
import argparse, json, os, sys
from pathlib import Path
from integrations.ouroboros_ops._host import identifier, read_object, write_object
from integrations.ouroboros_ops._task_timeouts import TASK_TIMEOUT_COMPAT_TABLE
from integrations.ouroboros_ops.kaggle_task import CONTRACT_EVAL_TIMEOUT_FIELDS, extract_contract_eval_timeouts, load_contract
from integrations.ouroboros_ops.run_routing import DEFAULT_SKILLS_2_0_DIR
from integrations.ouroboros_core import __version__ as GEN2_THIN_VERSION
from integrations.ouroboros_core.board_adapter import ACTIVE_PHASES, FINAL_SELECTION_CRITICAL_HOURS, FINAL_SELECTION_STATUSES, FINAL_SELECTION_URGENT_HOURS, HEARTBEAT_STALE_WARN_SEC, TERMINAL_PHASES, URGENT_FINAL_SELECTION_STATUSES, WAITING_PHASES, classify_lifecycle
from integrations.ouroboros_core.boundary import DISK4, STATE
from integrations.ouroboros_core.deep_research import DR_PROVIDERS
from integrations.ouroboros_core.profile import CARRYOVER_MOUNT_TOKENS, DEFAULT_LINE_TIMEOUTS, PURITY_TAGS, TIMEOUT_BOUNDS, resolve_task_timeouts
from integrations.ouroboros_core.quota_routing import AGY_FORBIDDEN_PATTERN, CUSTOM_MODEL_ALLOWED_ROUTE_MODES, DEFAULT_PERSONAL_HYSTERESIS_CREDITS, DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS, DEFAULT_PERSONAL_RESERVE_CREDITS, MAX_PERSONAL_RESERVE_CREDITS, POOL_MODEL_MAP, ROLE_COMPAT_MATRIX, ROUTE_MODES, VALID_POOLS, VALID_ROLES, _MODEL_ALIASES, route_mode_pools
CONTRACT_SCHEMA, CONTRACT_VERSION, PRODUCER_NAME = "rsi-board-contract/v1", "1.1.0", "rsi-system-agent"
DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "packaging" / "board_contract.v1.json"
CAPABILITIES = {k: 1 for k in ("lifecycle_v2", "quota_routing_v2", "purity_memory_v2", "timeouts_v2", "live_board_precedence_v2", "final_selection_v2")}
DEFAULT_SKILLS_DIR_BY_LINE = {"kaggle-live": str(DEFAULT_SKILLS_2_0_DIR), "darvin": str(DISK4 / "runtimes/rsi-skills-2.0.1/skills"), "rsi-research": str(DEFAULT_SKILLS_2_0_DIR)}
preflight_contract_metadata = lambda: {"contract_schema": CONTRACT_SCHEMA, "contract_version": CONTRACT_VERSION, "producer_version": GEN2_THIN_VERSION, "capabilities": dict(CAPABILITIES)}
def extract_profile_timeout_context(raw_doc, *, default_state_root=STATE):
    if not isinstance(raw_doc, Mapping):
        return None, None
    tdef = fto = None
    cp_raw = (raw_doc.get("target") or {}).get("contract_path") if isinstance(raw_doc.get("target"), Mapping) else None
    if isinstance(cp_raw, str) and cp_raw.strip() and Path(cp_raw.strip()).is_file():
        with suppress(OSError, ValueError):
            tdef = extract_contract_eval_timeouts(load_contract(Path(cp_raw.strip()))) or None
    if isinstance(sp := raw_doc.get("startpoint"), Mapping) and str(sp.get("mode") or "").strip() == "resume" and isinstance(rdir := sp.get("resume_run_dir") or raw_doc.get("run_dir"), str) and rdir.strip():
        sroot = Path(str(raw_doc["state_root"])) if isinstance(raw_doc.get("state_root"), str) and raw_doc["state_root"].strip() else Path(default_state_root)
        with suppress(OSError, ValueError):
            if (lp := sroot / identifier(Path(rdir.strip()).name) / "LAUNCH_POLICY.json").is_file():
                fdoc = read_object(lp, "frozen launch policy")
                ftb = fdoc.get("timing_budget") if isinstance(fdoc.get("timing_budget"), Mapping) else {}
                fto = {k: v for k in CONTRACT_EVAL_TIMEOUT_FIELDS if (v := fdoc[k] if fdoc.get(k) is not None else ftb.get(k)) is not None} or None
    return tdef, fto
resolve_ops_task_timeouts = lambda comp, line="kaggle-live", *, task_defaults=None, explicit=None, frozen=None: resolve_task_timeouts(comp, line, task_overrides=TASK_TIMEOUT_COMPAT_TABLE, task_defaults=task_defaults, explicit=explicit, frozen=frozen)
build_board_contract = lambda: {"schema": CONTRACT_SCHEMA, "contract_version": CONTRACT_VERSION, "producer": PRODUCER_NAME, "producer_version": GEN2_THIN_VERSION, "capabilities": dict(CAPABILITIES), "lifecycle": {"active_phases": list(ACTIVE_PHASES), "waiting_phases": list(WAITING_PHASES), "terminal_phases": list(TERMINAL_PHASES), "heartbeat_stale_warn_sec": int(HEARTBEAT_STALE_WARN_SEC), "phase_to_effective_status": {**{p: classify_lifecycle(p)["effective_status"] for p in (*ACTIVE_PHASES, "sealed", "fault", "exited")}, "sealed_with_error": classify_lifecycle("sealed", last_error="error")["effective_status"]}, "phase_to_lifecycle_state": {p: classify_lifecycle(p)["lifecycle_state"] for p in (*ACTIVE_PHASES, "sealed", "fault", "exited")}, "followup_stopped_box_active_no_gpu": True, "unverified_container_removal_keeps_gpu_lease": True, "crashed_with_unverified_box_keeps_gpu_lease": True, "authoritative_terminal_overrides_stale_live": True}, "quota_routing": {"valid_pools": list(VALID_POOLS), "valid_roles": list(VALID_ROLES), "route_modes": list(ROUTE_MODES), "route_mode_pools": {m: list(route_mode_pools(m)) for m in ROUTE_MODES}, "pool_model_map": {m: dict(ps) for m, ps in POOL_MODEL_MAP.items()}, "model_aliases": dict(sorted(_MODEL_ALIASES.items())), "role_compat_matrix": {r: {m: list(ms) for m, ms in mods.items()} for r, mods in ROLE_COMPAT_MATRIX.items()}, "custom_model_allowed_route_modes": {r: list(ms) for r, ms in CUSTOM_MODEL_ALLOWED_ROUTE_MODES.items()}, "agy_forbidden_regex": AGY_FORBIDDEN_PATTERN, "reserves": {"default_daily_or_unknown": int(DEFAULT_PERSONAL_RESERVE_CREDITS), "default_monthly": int(DEFAULT_PERSONAL_MONTHLY_RESERVE_CREDITS), "hysteresis_credits": int(DEFAULT_PERSONAL_HYSTERESIS_CREDITS), "max_reserve_credits": int(MAX_PERSONAL_RESERVE_CREDITS)}, "window_conflict_policy": "monthly_wins", "collect_empty_bucket_window_kind": True, "payload_precedence": ["environment_quotas_valid_buckets", "total_remaining_credits", "remaining_credits"], "missing_credits_available_value": None, "probe_error_available_value": False, "valid_zero_available_value": True}, "timeouts": {"bounds": {f: {"min": int(lo), "max": int(hi)} for f, (lo, hi) in TIMEOUT_BOUNDS.items()}, "strict_int_no_bool_no_str": True, "contract_eval_timeout_keys": ["eval_timeouts", *CONTRACT_EVAL_TIMEOUT_FIELDS], "excluded_contract_stage_timeout_key": "timeouts", "precedence": ["resume_frozen_if_omitted", "explicit_per_field", "task_defaults", "task_compat_overrides", "line_defaults"], "line_defaults": {k: dict(v) for k, v in DEFAULT_LINE_TIMEOUTS.items()}, "task_overrides": {k: dict(v) for k, v in TASK_TIMEOUT_COMPAT_TABLE.items()}}, "purity": {"carryover_mount_tokens": list(CARRYOVER_MOUNT_TOKENS), "tags": list(PURITY_TAGS), "memory_sources_count_as_carryover": True}, "live_board_fields": {"dev_champion": {"type": "object_or_null", "source_rule": "live_key_presence_wins"}, "public_lb_verified": {"type": "object_or_null", "source_rule": "newer_verified_board_receipt_else_live_key_presence"}, "public_lb_pending": {"type": "mapping_candidate_to_list", "source_rule": "board_primary"}, "subscription_quota": {"type": "object_or_null", "source_rule": "board_primary"}, "eval_queue": {"type": "count_dict", "source_rule": "live_key_presence_empty_clears"}, "tool_errors": {"type": "count_dict", "source_rule": "live_key_presence_empty_clears"}, "budget": {"type": "object_or_null", "source_rule": "live_key_presence_never_overrides_cost_summary"}, "final_selection_status": {"type": "derived_string", "source_rule": "recompute_final_selection"}}, "final_selection": {"critical_hours": float(FINAL_SELECTION_CRITICAL_HOURS), "urgent_hours": float(FINAL_SELECTION_URGENT_HOURS), "authoritative_relpath": "host/PLATFORM_FINAL_CONFIRMATION.json", "compat_run_root_relpath": "PLATFORM_FINAL_CONFIRMATION.json", "legacy_private_root_hint_only_relpath": "PLATFORM_FINAL_CONFIRMATION.json", "statuses": list(FINAL_SELECTION_STATUSES), "missing_deadline_kaggle_status": "unknown", "preserve_existing_urgent_on_missing_deadline": list(URGENT_FINAL_SELECTION_STATUSES), "conflict_never_cancels_alert": True, "require_non_empty_refs": True, "compare_account_and_refs_on_dual_confirmed": True}, "skills": {"default_skills_dir_by_line": dict(DEFAULT_SKILLS_DIR_BY_LINE)}, "deep_research": {"supported_providers": [p for p in DR_PROVIDERS if p != "auto"], "allow_follow_up": True}}
render_board_contract_json = lambda contract=None: json.dumps(build_board_contract() if contract is None else dict(contract), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
def export_board_contract(output_path=DEFAULT_CONTRACT_PATH):
    doc, tgt = build_board_contract(), Path(output_path).resolve()
    tgt.parent.mkdir(parents=True, exist_ok=True)
    write_object(tgt, doc), os.chmod(tgt, 0o644)
    return doc
diff_board_contract = lambda a, e, *, prefix="": [prefix or "<root>"] if type(a) is not type(e) else ([d for k in sorted(set(a) | set(e)) for d in ([f"{prefix}.{k}" if prefix else str(k)] if k not in a or k not in e else diff_board_contract(a[k], e[k], prefix=f"{prefix}.{k}" if prefix else str(k)))] if isinstance(e, dict) else ([prefix or "<root>"] if a != e else []))
def check_board_contract(path=DEFAULT_CONTRACT_PATH):
    try:
        return not (diffs := diff_board_contract(json.loads(Path(path).read_text("utf-8")), build_board_contract())), diffs
    except (OSError, ValueError) as exc:
        return False, [f"invalid_contract_json:{exc}"]
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--output", type=Path), g.add_argument("--check", type=Path), g.add_argument("--print", action="store_true", dest="print_json")
    a = p.parse_args(argv)
    if a.output is not None:
        doc = export_board_contract(a.output)
        return print(json.dumps({"ok": True, "path": str(a.output.resolve()), **{k: doc[k] for k in ("schema", "contract_version", "producer_version")}}, indent=2)) or 0
    if a.check is not None:
        ok, diffs = check_board_contract(a.check)
        return print(json.dumps({"ok": ok, "path": str(a.check), "diffs": diffs}, indent=2)) or (0 if ok else 1)
    return sys.stdout.write(render_board_contract_json()) and 0
if __name__ == "__main__":
    raise SystemExit(main())
