"""Kaggle runtime helpers: resume ruler, account pools, judging, mounts, memory/handoff, and late reconciliation."""

from copy import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from gen2_harness.contracts import copy_artifact, stored_path
from integrations.gen2_ops import launch_memory
from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.control_plane import gpu16_only, private_file
from integrations.gen2_ops.kaggle_bridge import KaggleBridge
from integrations.gen2_ops.kaggle_public_fetch import (
    DEFAULT_KAGGLE_POOL_PATH,
    _entry_is_enabled,
    _entry_is_main_account,
    _load_private_pool_entries,
)
from integrations.gen2_ops.kaggle_task import KaggleTask
from integrations.gen2_ops.public_asset import automatic_rules
from integrations.gen2_thin import turn0_probe
from integrations.gen2_thin.assets import AssetDelivery
from integrations.gen2_thin.board import board_summary, publish_board, write_late_scores
from integrations.gen2_thin.boundary import (
    DISK4,
    disjoint,
    private_directory,
    private_directory_readonly,
    writer,
)
from integrations.gen2_thin.platform import Submissions, check_deployment_parity, kaggle_platform
from integrations.gen2_thin.profile import MAIN_ACCOUNT_NAME, filter_greenfield_readonly
from integrations.gen2_thin.progress import is_clean_greenfield_seed


_RULES_WRITE_BAN_PATTERNS = (
    "platform submission disabled",
    "do not attempt platform writes",
    "auto-submission is disabled",
    "禁止线上提交",
    "禁止平台提交",
    "禁用平台提交",
)

_NTL_LEGACY_SUBMISSION_REASON = (
    "Default online_submit=false for ntl-oot15-v2; requires explicit owner approval before enabling lilac1996."
)
_NTL_LEGACY_WRITE_RULE = (
    "- **Online Submission Default**: `enable_platform=false` / `online_submit_allowed=false` by default in this "
    "task contract (do not attempt platform writes until explicitly authorized by owner)."
)


def _extract_mapping_or_attr(obj, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_published_tree_next_path(path: Path | str | None) -> bool:
    """Return True when path refers to a Scheme A published TREE_NEXT.md (strictly read-only input)."""
    if not path:
        return False
    return Path(path).name == "TREE_NEXT.md"


def _normalize_judge_config_for_resume(doc: dict) -> dict:
    """Normalize optional None aliases (such as KaggleTask.enable_platform=None) for legacy JUDGE.json parity."""
    out = json.loads(json.dumps(doc))
    kag = out.get("kaggle")
    if isinstance(kag, dict) and kag.get("enable_platform") is None:
        kag.pop("enable_platform", None)
    return out


def _frozen_seed_is_isolated(state: dict) -> bool:
    anchor = state.get("evaluation_anchor") or {}
    return is_clean_greenfield_seed(state["t0"]) or anchor.get("work_startpoint_isolated") is True


def _validate_resume_type_c_ruler(state: dict, locked_score: float | None) -> None:
    seed = state["t0"]
    expected_seed_score = None if _frozen_seed_is_isolated(state) else locked_score
    inherited = seed.get("inherited_delivery")
    if inherited:
        if (seed["identity"]["sha256"] != inherited["artifact_sha"] or
                seed["identity"]["entry_sha256"] != inherited["entry_sha256"]):
            raise ValueError("resume_t0_ruler_mismatch: inherited artifact changed")
        expected_seed_score = inherited["dev_score"]
    if seed.get("dev_score") != expected_seed_score:
        raise ValueError(f"resume_t0_ruler_mismatch: seed T0 {seed.get('dev_score')} differs from expected {expected_seed_score}")
    for anchor in (state.get("evaluation_anchor"), seed.get("evaluation_anchor")):
        if anchor is not None and anchor["t0_dev_score"] != locked_score:
            raise ValueError(f"resume_t0_ruler_mismatch: evaluation anchor {anchor['t0_dev_score']} differs from lock T0 {locked_score}")


def check_resume_ruler(run_dir: Path, state_root: Path) -> bool:
    """Check a frozen run before dispatch. Return whether its old Host code can handle the resume."""
    run_dir = run_dir.resolve(strict=True)
    private = private_directory_readonly(state_root / identifier(run_dir.name))
    state = read_object(private / "RUN.json", "frozen run state")
    if state.get("run_path") != str(run_dir):
        raise ValueError("resume state does not belong to the requested run path")
    config = read_object(private / "JUDGE.json", "frozen judge policy")
    if config["task"] != "kaggle" or config["kaggle"]["type"] != "type_c":
        return True
    task = KaggleTask(**config["kaggle"])
    lock, document = task.validation_lock(validate_private=private_directory_readonly)
    locked_score = task.locked_type_c_t0(document)
    _validate_resume_type_c_ruler(state, locked_score)
    if config.get("validation_lock_sha256") not in (None, lock.version):
        raise ValueError("resume_t0_ruler_mismatch: validation lock differs from the frozen judge policy")
    # Old runners promote against the seed's score. They are safe to resume only
    # with a scored seed on the locked ruler. The maintained runner handles unscored seeds.
    return locked_score is not None and not _frozen_seed_is_isolated(state)


def _uses_ntl_online_test_pool(task, profile) -> bool:
    """Apply the Route B owner authorization to the legacy NTL launch pack."""
    return bool(
        _extract_mapping_or_attr(task, "workspace_snapshot") is None
        and _extract_mapping_or_attr(task, "competition", "") == "name-that-llm"
        and _extract_mapping_or_attr(task, "round_id", "") in ("ntl-oot15-v2.1", "ntl-oot15-v2-pack")
        and _extract_mapping_or_attr(task, "platform_submissions_disabled_reason", "") == _NTL_LEGACY_SUBMISSION_REASON
        and isinstance(profile, dict)
        and profile.get("line") == "kaggle-live"
        and profile["startpoint"]["mode"] in ("warm", "greenfield")
        and profile["submission"]["effective_enabled"]
        and profile["submission"]["accounts"]
    )


def _pool_rules(rules, ordered_accounts, *, legacy):
    """Render only the current test account order, leaving historical score provenance intact."""
    if legacy:
        rules = _without_ntl_legacy_write_rule(rules)
    order = " → ".join(ordered_accounts)
    rules = re.sub(r"Live Kaggle submissions use test account `[^`]+` only",
                   f"Live Kaggle submissions use the authorized account order `{order}`", rules)
    return re.sub(r"\(test account `[^`]+`, daily cap", f"(authorized accounts `{order}`, daily cap", rules)


def _without_ntl_legacy_write_rule(rules: str) -> str:
    return "".join(line for line in rules.splitlines(keepends=True) if line.strip() != _NTL_LEGACY_WRITE_RULE)


def _contract_forbids_platform_submission(
    task,
    *,
    profile: dict | None = None,
    rules_path: Path | str | None = None,
    rules_text: str | None = None,
) -> str | None:
    """Return a non-empty reason when canonical contract/profile JSON flags (or legacy rules.md) forbid online submissions."""
    # 1. Canonical top-level Kaggle contract fields (accepted by KaggleTask):
    #    platform_submissions_disabled, online_submit_allowed, enable_platform, platform_submissions_disabled_reason
    if _extract_mapping_or_attr(task, "workspace_snapshot") is not None:
        return "workspace snapshot forbids platform submissions"
    ntl_online_pool = task is not None and _uses_ntl_online_test_pool(task, profile)
    if task is not None and not ntl_online_pool:
        if (
            _extract_mapping_or_attr(task, "platform_submissions_disabled", False) is True
            or _extract_mapping_or_attr(task, "online_submit_allowed", None) is False
            or _extract_mapping_or_attr(task, "enable_platform", None) is False
        ):
            reason = str(_extract_mapping_or_attr(task, "platform_submissions_disabled_reason", "") or "").strip()
            return reason or "contract marks platform_submissions_disabled=true / enable_platform=false"

    # 2. Canonical profile submission block fields (accepted by profile.py _SUBMISSION_KEYS):
    #    submission.platform_submissions_disabled, submission.enable_platform, submission.platform_submissions_disabled_reason
    if isinstance(profile, dict):
        prof_sub = profile.get("submission")
        if isinstance(prof_sub, dict) and (
            prof_sub.get("platform_submissions_disabled") is True
            or prof_sub.get("enable_platform") is False
        ):
            reason = str(prof_sub.get("platform_submissions_disabled_reason") or "").strip()
            return reason or "profile submission block disables platform submissions"

    # 3. Read-only fallback compatibility for legacy task packages whose write ban lives only in rules.md.
    text = rules_text
    if text is None and rules_path:
        try:
            rp = Path(rules_path)
            if rp.is_file() and not rp.is_symlink():
                text = rp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = None
    if isinstance(text, str) and text:
        low = (_without_ntl_legacy_write_rule(text) if ntl_online_pool else text).lower()
        for pat in _RULES_WRITE_BAN_PATTERNS:
            if pat in low:
                return f"rules.md declares platform submission disabled ({pat})"
    return None


def _resolve_verified_t0_lb(binding, *, isolated_clean_seed: bool) -> float | None:
    """Resolve an optional verified T0 Public LB baseline from structured task metadata (never fabricated)."""
    if isolated_clean_seed or binding is None:
        return None
    task = getattr(binding, "task", None)
    candidates = [
        getattr(task, "verified_t0_lb", None),
        getattr(task, "t0_verified_lb", None),
        getattr(task, "baseline_public_lb", None),
    ]
    schema_doc = getattr(getattr(binding, "schema", None), "document", None)
    if isinstance(schema_doc, dict):
        candidates.extend((schema_doc.get("t0_verified_lb"), schema_doc.get("verified_t0_lb")))
    for val in candidates:
        if type(val) in (int, float) and math.isfinite(val):
            return float(val)
    return None


def _bind_submission_pool(task, profile, judge_config, ordered_accounts):
    """Use the test pool for explicit fresh Direct ZIP choices and approved legacy packs."""
    if not ordered_accounts or not profile or profile.get("line") != "kaggle-live":
        return None
    if not _uses_ntl_online_test_pool(task, profile):
        acct_policy = _extract_mapping_or_attr(task, "account_policy") or {}
        policy_accts = {str(k).strip().lower() for k in (acct_policy.get("accounts") or {}).keys() if str(k).strip()}
        if (_extract_mapping_or_attr(task, "type") != "direct_zip"
                or policy_accts == {MAIN_ACCOUNT_NAME}
                or profile["startpoint"]["mode"] not in ("warm", "greenfield")
                or not profile["submission"]["effective_enabled"]
                or _contract_forbids_platform_submission(task, profile=profile)
                or not judge_config.get("accounts_file") or not judge_config.get("allowed_accounts")
                or set(ordered_accounts) <= set(judge_config["allowed_accounts"])):
            return None
    competition = _extract_mapping_or_attr(task, "competition")
    profiles = _submission_pool(judge_config, ordered_accounts, competition)
    judge_config["allowed_accounts"] = list(profiles)
    return profiles


def _submission_pool(judge_config: dict, ordered_accounts: list[str], competition: str) -> dict[str, dict]:
    """Bind the chosen eligible accounts without reading token contents."""
    pool = _load_private_pool_entries(DEFAULT_KAGGLE_POOL_PATH)
    if pool is None:
        raise ValueError("Test submission requires a readable private Kaggle account pool")
    locked_main = str(judge_config.get("locked_main_account") or MAIN_ACCOUNT_NAME).strip().lower()
    eligible = {}
    for entry in pool:
        owner = str(entry.get("owner") or entry.get("name") or "").strip().lower()
        excluded = {str(comp).lower() for comp in (entry.get("exclude_competitions") or ())}
        if not owner or not _entry_is_enabled(entry) or competition.lower() in excluded:
            continue
        if _entry_is_main_account(entry, main_names={locked_main, MAIN_ACCOUNT_NAME}):
            continue
        eligible[owner] = {"role": "test", "owner": owner, "token_file": entry.get("token_file")}
    # A main account must already be provisioned by the pack, and still passes the existing owner/ack gate.
    if locked_main in ordered_accounts and locked_main in (judge_config.get("allowed_accounts") or ()):
        profiles = read_object(private_file(judge_config["accounts_file"]), "GPU16 Kaggle account profiles")["accounts"]
        if locked_main in profiles:
            eligible[locked_main] = profiles[locked_main]
    selected = {}
    for acct in ordered_accounts:
        if acct not in eligible:
            raise ValueError(f"kaggle_account_not_allowed:{acct}")
        entry = eligible[acct]
        if not entry.get("token_file"):
            raise ValueError(f"token_file missing for account {acct!r}")
        private_file(entry["token_file"])
        selected[acct] = entry
    return selected


def _apply_account_order_to_task_dict(
    task_dict: dict,
    ordered_accounts: list[str],
    *,
    judge_config: dict | None = None,
    allow_main_account_explicit_ack: bool = False,
    account_profiles: dict[str, dict] | None = None,
) -> dict:
    """Bind ordered_accounts onto a KaggleTask dict (preserving zhitaoz='main' & real-owner gate)."""
    if not ordered_accounts:
        return task_dict
    updated = dict(task_dict)
    ap = dict(updated.get("account_policy") or {})
    accounts_map = {str(k).lower(): v for k, v in dict(ap.get("accounts") or {}).items()}
    locked_main = str((judge_config or {}).get("locked_main_account") or "zhitaoz").strip().lower()
    accounts_map.setdefault(locked_main, "main")
    allowed_cfg = (judge_config or {}).get("allowed_accounts")
    allowed_set = (
        {str(a).strip().lower() for a in allowed_cfg if str(a).strip()}
        if isinstance(allowed_cfg, (list, tuple, set, frozenset))
        else None
    )
    configured_profiles = account_profiles
    if configured_profiles is None and isinstance(judge_config, dict) and judge_config.get("accounts_file"):
        acct_file = Path(judge_config["accounts_file"])
        if acct_file.is_file():
            try:
                raw_accts = read_object(acct_file, "GPU16 Kaggle account profiles").get("accounts") or {}
                configured_profiles = {
                    str(k).strip().lower(): (v if isinstance(v, dict) else {})
                    for k, v in raw_accts.items()
                }
            except (OSError, ValueError):
                configured_profiles = None
    for raw_acct in ordered_accounts:
        acct = str(raw_acct).strip().lower()
        if allowed_set is not None and acct not in allowed_set:
            raise ValueError(f"kaggle_account_not_allowed:{acct}")
        entry = configured_profiles.get(acct) if configured_profiles is not None else None
        if configured_profiles is not None and entry is None and acct != locked_main:
            raise ValueError(f"submission account {acct!r} is missing from accounts_file")
        resolved_owner = acct
        entry_role = None
        if isinstance(entry, dict):
            for key in ("owner", "username", "kaggle_username", "account"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    resolved_owner = val.strip().lower()
                    break
            if isinstance(entry.get("role"), str):
                entry_role = entry["role"].strip().lower()
        is_main = (acct == locked_main or resolved_owner == locked_main or entry_role == "main")
        if is_main:
            accounts_map[acct] = "main"
            if not allow_main_account_explicit_ack:
                raise ValueError(
                    f"main_account_requires_explicit_ack: account {acct!r} resolves to main owner {locked_main!r}"
                )
        else:
            accounts_map.setdefault(acct, "test")
    ap["accounts"] = accounts_map
    ap["selected_account"] = str(ordered_accounts[0]).strip().lower()
    updated["account_policy"] = ap
    return updated


def _resolve_type_c_require_baseline_sources(type_c_cfg: dict | None, *, frozen_policy: dict | None = None) -> bool:
    """Resolve effective Type C baseline-source lock: False by default for new runs, True for legacy resumes lacking the frozen field."""
    cfg = type_c_cfg if isinstance(type_c_cfg, dict) else {}
    if frozen_policy is not None:
        if "type_c_require_baseline_sources" in frozen_policy:
            return bool(frozen_policy["type_c_require_baseline_sources"])
        return True
    return bool(cfg.get("require_baseline_sources", False))


def judge_job(private, cid, stage):
    gpu16_only()
    private_directory(private)
    row = read_object(private / "host/eval" / f"{identifier(cid)}.json", "eval job")
    config = read_object(private / "JUDGE.json", "judge job policy")
    artifact = stored_path(private / "host", cid, row["identity"])
    if config.get("task") != "kaggle":
        raise ValueError(f"unsupported judge_job task: {config.get('task')!r}")
    task = KaggleTask(**config["kaggle"])
    binding = task.binding(validate_private=private_directory)
    if task.type == "type_c" and config.get("validation_lock_sha256") != binding.lock.version:
        raise ValueError("Type C validation lock differs from the frozen launch")
    if stage == "score":
        if task.type == "direct_zip":
            result = binding.score_direct_zip(artifact, row["identity"].get("entry"))
        else:
            evaluator = binding.evaluator()
            evidence = evaluator.measure(artifact, None, row["identity"]["entry"], "target",
                                         oof_path=private / "host" / row["oof"] if row["oof"] else None,
                                         test_pred_path=private / "host" / row["test_pred"] if row["test_pred"] else None)
            result = {"dev_score": evidence.target, "proxy_score": evidence.proxy}
            if row["oof"]:
                try:
                    sample_count = binding.schema.check(private / "host" / row["oof"], development=True)
                    result["sample_count"] = sample_count
                except ValueError:
                    pass
    elif task.type == "direct_zip":
        result = binding.validate_direct_zip_delivery(artifact, row["identity"].get("entry"))
    elif task.type == "csv":
        try:
            binding.schema.check(private / "host" / row["test_pred"], development=False, submission=True)
        except (ValueError, OSError, csv.Error, UnicodeDecodeError):
            from integrations.gen2_ops.kaggle_bridge import PlatformRejected
            raise PlatformRejected("csv_schema_invalid", public_detail="csv_schema_invalid") from None
        result = {"delivery_ready": True, "csv_schema_passed": True}
    else:
        check_deployment_parity(binding)
        lp_path = private / "LAUNCH_POLICY.json"
        lp_doc = read_object(lp_path, "launch policy") if lp_path.is_file() else None
        delivery = None
        if (lp_doc and lp_doc.get("mode") == "live" and lp_doc.get("line") in ("kaggle", "kaggle-live")
                and lp_doc.get("asset_policy", {}).get("automatic") is True):
            run_state = read_object(private / "RUN.json", "run state")
            delivery = AssetDelivery(Path(run_state["run_path"]), private, automatic_rules(lp_doc["assets"]),
                                     run_state["research_end"], create=False)
        platform = kaggle_platform(private, config["platform"], asset_delivery=delivery)
        eff_req_baseline = _resolve_type_c_require_baseline_sources(task.type_c, frozen_policy=lp_doc)
        prepared = platform.stage(
            {"id": cid, "artifact_path": str(artifact), "artifact_sha": row["identity"]["sha256"],
             "account": task.accounts.selected_account, "filename": task.submission_filename,
             "competition": task.competition, "require_baseline_sources": eff_req_baseline}, binding)
        result = {"delivery_ready": True, "type_c_static_and_staged_smoke": True, **prepared["smoke_checks"]}
    print(json.dumps(result, allow_nan=False))


def _resolve_kaggle_readonly_mounts(
    raw_readonly: dict | None,
    sp_ctrl: dict,
    *,
    frozen_policy_doc: dict | None = None,
    explicit_memory=False,
) -> tuple[dict[str, str], list[str]]:
    """Resolve Kaggle readonly mounts with greenfield isolation + resume preservation."""
    source_map = dict(raw_readonly or {})
    if sp_ctrl.get("mode") == "resume" and isinstance(frozen_policy_doc, dict):
        frozen_mounts = frozen_policy_doc.get("readonly_mounts")
        if isinstance(frozen_mounts, dict):
            kept = {str(k): str(v) for k, v in frozen_mounts.items()}
            excluded = [str(k) for k in source_map.keys() if str(k) not in kept]
            return kept, excluded
        frozen_sp = frozen_policy_doc.get("startpoint") if isinstance(frozen_policy_doc.get("startpoint"), dict) else {}
        if frozen_sp.get("mode") == "greenfield" and bool(frozen_sp.get("isolate_cache", False)):
            return filter_greenfield_readonly(
                source_map,
                public_data_allowlist=frozen_sp.get("public_data_allowlist"),
            )
    if sp_ctrl.get("mode") in ("warm", "greenfield") and (explicit_memory or sp_ctrl.get("isolate_cache")):
        return filter_greenfield_readonly(
            source_map,
            public_data_allowlist=sp_ctrl.get("public_data_allowlist"),
        )
    return source_map, []


def _enforce_kaggle_greenfield_seed(
    sp_ctrl: dict,
    binding,
    *,
    warnings: list[str] | None = None,
    existing: dict | None = None,
) -> tuple[Path | None, bool]:
    """Fail-closed verification that Kaggle greenfield binds an isolated clean seed (NEVER falls back to hot T0)."""
    if existing is not None and _frozen_seed_is_isolated(existing):
        return Path(existing["baseline_source"]), True
    sp_mode = sp_ctrl.get("mode")
    raw_sp_path = sp_ctrl.get("startpoint_path")
    if raw_sp_path:
        raw_p = Path(raw_sp_path)
        if raw_p.is_symlink():
            raise ValueError(f"kaggle_greenfield_symlink_startpoint_forbidden: {raw_sp_path}")
        seed_path = raw_p.resolve(strict=True)
        if sp_mode == "greenfield" and binding is not None:
            t0_res = binding.t0.resolve()
            root_res = binding.root.resolve()
            if seed_path == t0_res or seed_path.is_relative_to(t0_res) or seed_path.is_relative_to(root_res):
                raise ValueError(
                    "kaggle_greenfield_startpoint_inside_hot_t0: greenfield startpoint_path must be isolated from hot contract T0"
                )
            return seed_path, True
        return seed_path, False

    if sp_mode == "greenfield":
        raise ValueError(
            "kaggle_greenfield_missing_independent_clean_seed: greenfield mode requires an isolated clean skeleton startpoint_path (silent fallback to hot contract T0 is forbidden)"
        )
    return (binding.t0 if binding is not None else None), False


def _validate_public_mount_paths(inputs: dict[str, str], run: Path | None, private: Path | None, *, box=None) -> dict[str, Path]:
    """Shared read-only validator for public disk4 mounts used by both --preflight-only and run()."""
    mounts: dict[str, Path] = {}
    for target, source in inputs.items():
        identifier(target)
        path = Path(source).resolve(strict=True)
        if run is not None and private is not None:
            disjoint(run, private, path)
        if not path.is_relative_to(DISK4) or path == DISK4:
            raise ValueError("Kaggle inputs must name individual frozen public disk4 resources")
        if {"grader", "truth", "private", "host", "kaggle-outbox"} & set(path.parts):
            raise ValueError("a private path cannot be a public mount")
        if box is not None and box.read(("test", "-e", str(path))).returncode:
            raise ValueError("public input is inaccessible on the selected worker")
        mounts["/inputs/" + target] = path
    return mounts


def public_mounts(inputs, run, private, box):
    return _validate_public_mount_paths(inputs, run, private, box=box)


def _kaggle_runtime_mounts(task, public):
    section = getattr(task, "type_c", None) or getattr(task, "direct_zip", None) or {}
    spec = section.get("turn0")
    if spec is None:
        return {}, None
    if not isinstance(spec, dict):
        raise ValueError("Task turn0 must be a mapping")
    aliases = turn0_probe.runtime_aliases(spec, public)
    return aliases, turn0_probe.probe_plan(section, {**public, **aliases})


def seed_work(source, work):
    target = work / ("candidate" if source.is_dir() else source.name)
    copy_artifact(source, target)
    for path in (target, *target.rglob("*")):
        path.chmod(path.stat().st_mode | 0o200)
    return target.name


def platform_consumer_join_timeout(bridge, *, now=None) -> float:
    """Compute bounded join timeout covering in-flight CSV, direct-ZIP, or Type C operations."""
    if bridge is None:
        return 30.0
    now_ts = time.time() if now is None else float(now)
    active_deadline = getattr(bridge, "active_op_deadline", None)
    if type(active_deadline) in (int, float) and math.isfinite(active_deadline):
        return max(60.0, max(0.0, float(active_deadline) - now_ts) + 30.0)
    task_type = getattr(getattr(bridge, "task", None), "type", None)
    plat = getattr(bridge, "platform", None)
    if task_type == "direct_zip":
        op_limit = float(getattr(plat, "direct_zip_submit_timeout", 300.0))
    elif task_type == "type_c":
        op_limit = max(
            float(getattr(plat, "create_dataset_timeout", 900.0)),
            float(getattr(plat, "push_kernel_timeout", 180.0)),
            float(getattr(plat, "csv_submit_timeout", 120.0)),
        )
        submission_end = getattr(bridge, "submission_end", None)
        if type(submission_end) in (int, float) and math.isfinite(submission_end) and now_ts < float(submission_end):
            op_limit = min(op_limit, max(5.0, float(submission_end) - now_ts) + 30.0)
    else:
        op_limit = float(getattr(plat, "csv_submit_timeout", 120.0))
    return max(60.0, op_limit + 30.0)


def reconcile_platform(run_id, args):
    gpu16_only()
    private = private_directory(args.state_root / identifier(run_id))
    with writer(private):
        state = read_object(private / "RUN.json", "thin run")
        if state["phase"] != "sealed" or not state.get("writer_exited_at") or state.get("box_stopped") is not True:
            raise ValueError("late platform reconciliation requires a stopped, sealed run")
        config = read_object(private / "JUDGE.json", "judge policy")
        launch_policy = read_object(private / "LAUNCH_POLICY.json", "launch policy")
        if config["task"] != "kaggle" or not launch_policy.get("platform"):
            raise ValueError("no platform consumer belongs to this run")
        reconcile_task = KaggleTask(**config["kaggle"])
        ban_reason = _contract_forbids_platform_submission(reconcile_task)
        if ban_reason is not None:
            raise ValueError(f"platform_submissions_disabled_by_contract: {ban_reason}")
        binding = reconcile_task.binding(validate_private=private_directory, reconcile_only=True)
        sub_policy = launch_policy.get("submission") if isinstance(launch_policy.get("submission"), dict) else {}
        allow_main_ack = bool(
            getattr(args, "allow_main_account_explicit_ack", False)
            or sub_policy.get("allow_main_account_explicit_ack", False)
            or config["platform"].get("allow_main_account_explicit_ack", False)
        )
        plat = kaggle_platform(
            private,
            config["platform"],
            allow_main_account_explicit_ack=allow_main_ack,
        )
        reconcile_accounts = list(sub_policy.get("accounts") or [binding.task.accounts.selected_account])
        for acct in reconcile_accounts:
            plat.resolved_owner(acct)
        bridge = KaggleBridge(
            private, binding, plat,
            approvals=config["platform"].get("approvals"),
            account_state=private_directory(args.state_root / "_kaggle-accounts"),
            allow_test_account_final=bool(config["platform"].get("allow_test_account_final", False)),
            research_end=state.get("research_end"),
            submission_end=state.get("submission_end"),
        )
        def _publish_reconcile_summary():
            scores = bridge.public_results()
            verified = [{"candidate_id": cid, **row["public_lb_verified"]} for cid, row in scores.items()
                        if row["public_lb_verified"]]
            summary = board_summary(private / "BOARD_SUMMARY.json")
            for key in ("schema", "summary"):
                summary.pop(key)
            platform = Submissions(private, None, state["research_end"], state["submission_end"], bridge=bridge)
            summary.update(heartbeat=time.time(), submissions=platform.status(),
                           public_lb_pending={cid: row["public_lb_pending"] for cid, row in scores.items()
                                              if row["public_lb_pending"]},
                           public_lb_verified=max(verified, default=None,
                                                  key=lambda row: state["direction"] * row["score"]))
            publish_board(private / "BOARD_SUMMARY.json", summary)
            publish_board(Path(state["run_path"]) / "BOARD_SUMMARY.json", summary)
            return summary, scores

        release_item_id = getattr(args, "release_pending_upload", None)
        if release_item_id:
            try:
                release_result = bridge.release_pending_upload(release_item_id)
            except ValueError as exc:
                if str(exc) == "pending_upload_already_confirmed_on_platform":
                    _publish_reconcile_summary()
                raise
            summary, _ = _publish_reconcile_summary()
            return {**summary, "release_pending_upload": release_result}

        bridge.reconcile_only()
        summary, scores = _publish_reconcile_summary()
        if args.tree_writeback and not _is_published_tree_next_path(args.tree_writeback):
            sp_pol = launch_policy.get("startpoint") if isinstance(launch_policy.get("startpoint"), dict) else {}
            if "memory" in launch_policy or (sp_pol and sp_pol.get("tree_writeback_enabled") is False):
                raise PermissionError("tree_writeback_forbidden_by_launch_policy")
            frozen_tree = sp_pol.get("tree_path") if isinstance(sp_pol, dict) else None
            if frozen_tree and Path(args.tree_writeback).resolve() != Path(frozen_tree).resolve():
                raise PermissionError("tree_writeback_path_mismatch_with_launch_policy")
            write_late_scores(args.tree_writeback, run_id, scores, binding.task.metric)
        return summary


def _memory_handoff(args, item, u):
    # Use the original pinned task-local inventory, even when only one part is exposed.
    request = copy(args)
    request.solver_handoff = item["handoff_id"]
    request.dev_brief = u / "DEV_BRIEF_NEXT.md"
    request.tree = u / "TREE_NEXT.md" if item.get("tree_path") else None
    request.skill = None
    return _load_solver_handoff(request, registered=True)


def _resolve_memory(args, binding):
    if not (getattr(args, "_profile", None) or {}).get("memory"):
        return launch_memory.Memory()
    if args.solver_handoff or args.skill:
        raise ValueError("explicit memory cannot also supply legacy handoff or skills")
    if args.resume:
        frozen = read_object(Path(args.state_root) / args.run_dir.name / "LAUNCH_POLICY.json", "launch policy")
        memory = launch_memory.restore(args, frozen)
    else:
        memory = launch_memory.resolve(args, binding, _memory_handoff)
    args._memory_summary = memory.summary
    args._memory_cli = (memory.handoff or {}).get("cli")
    return memory


def _memory_mounts(memory, existing, run=None, private=None, docker=None):
    extra = _validate_public_mount_paths({k.removeprefix("/inputs/"): str(v) for k, v in memory.mounts.items()},
                                         run, private, box=docker)
    for dest in list(extra):
        if isinstance(existing, dict) and existing.get(dest) == extra[dest]:
            del extra[dest]
        elif any(Path(k).is_relative_to(dest) or Path(dest).is_relative_to(k) for k in existing):
            raise ValueError("memory mount collision: " + dest)
    return extra


def _load_solver_handoff(args, *, registered=False):
    """Only task-local configuration may name extra read-only content and the optional CLI."""
    if not getattr(args, "solver_handoff", None):
        return None
    if (not args.profile or args.task != "kaggle" or args.resume or not args.rules
            or args._startpoint_mode != "warm" or not args.dev_brief):
        raise ValueError("incompatible_solver_handoff: requires an explicit warm task and published brief")
    td = args.rules.parent
    path = td.parent / "_solver_handoffs" / (td.name + ".json")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.solver_handoff:
        raise ValueError("solver_handoff_changed")
    h = json.loads(raw)
    if (not isinstance(h, dict) or not isinstance(h.get("pins"), dict)
            or not all(isinstance(h.get(k), str) and h[k] for k in
                       ("task", "source_run", "tree_sha256", "brief_sha256",
                        "skills_dir", "skill", "public_dir", "mount_name", "cli", "note"))):
        raise ValueError("invalid_solver_handoff")
    if registered:
        args.skill = [Path(h["skill"])]
    if (td.name != h["task"] or args._startpoint_id != "task:" + td.name
            or args.dev_brief.name != "DEV_BRIEF_NEXT.md" or args.dev_brief.parent.name != "u-local"
            or args.dev_brief.parent.parent.name != h["source_run"]
            or (args.tree and args.tree != args.dev_brief.with_name("TREE_NEXT.md"))
            or args.skill != [Path(h["skill"])]):
        raise ValueError("solver_handoff_mismatch")
    folder, cli = Path(h["public_dir"]), Path(h["cli"])
    if not folder.is_dir() or not os.access(cli, os.X_OK) or not cli.is_file():
        raise ValueError("solver_handoff_unavailable")
    files = {str(p) for p in folder.iterdir()} | {str(cli), str(args.skill[0] / "SKILL.md"),
            str(Path(h["skills_dir"]).parent / "GOAL.md")}
    files.update(str(p) for p in Path(h["skills_dir"]).glob("*/SKILL.md"))
    if files != set(h["pins"]):
        raise ValueError("solver_handoff_inventory_changed")
    files_to_check = [*h["pins"].items(), (args.dev_brief, h["brief_sha256"])]
    if args.tree:
        files_to_check.append((args.tree, h["tree_sha256"]))
    else:
        h["note"] = "本轮未挂载经验树，材料中的树引用仅描述原发布记录。\n" + h["note"]
    for f, expected in files_to_check:
        if not Path(f).is_file() or hashlib.sha256(Path(f).read_bytes()).hexdigest() != expected:
            raise ValueError("solver_handoff_file_changed")
    return h


def _handoff_mounts(args, existing):
    h = getattr(args, "_handoff", None)
    if not h:
        return {}
    extra = _validate_public_mount_paths({h["mount_name"]: h["public_dir"]}, None, None)
    dst = Path(next(iter(extra)))
    if dst == Path("/inputs/gen2") or any(dst.is_relative_to(k) or Path(k).is_relative_to(dst) for k in existing):
        raise ValueError("solver_handoff_mount_conflict")
    return extra
