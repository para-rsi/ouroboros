"""Launch profile projection, policy guardrails, OPENING.md single-source rendering, and LAUNCH_POLICY.json freezing."""

from dataclasses import asdict
from pathlib import Path

from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.control_plane import private_file
from integrations.gen2_ops.kaggle_runtime import (
    _contract_forbids_platform_submission,
    _is_published_tree_next_path,
)
from integrations.gen2_ops.public_asset import automatic_rules
from integrations.gen2_ops.run_routing import (
    KAGGLE_DEFAULT_ALT_WORKER_MODEL,
    _effective_pool_routing,
    _enforce_locked_alt_worker_cfg,
    _validate_alt_worker_max_calls,
)
from integrations.gen2_thin.batch_llm import DEFAULT_BATCH_LLM, resolve_batch_llm
from integrations.gen2_thin.boundary import STATE, private_directory_readonly
from integrations.gen2_thin.box import Limits
from integrations.gen2_thin.deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MAX_DR_PER_RUN,
    DEFAULT_MIN_REMAINING_SEC,
    DR_PROVIDERS,
    LIVE_DEFAULT_DR_PROVIDER,
    resolve_dr_providers,
)
from integrations.gen2_thin.egress_gate import (
    DEFAULT_BLOCKED_DOMAINS,
    DEFAULT_DIRECT_DOMAINS,
    DEFAULT_PROXY_URL,
    format_proxy_url,
    parse_proxy_url,
)
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.service import _has_authorized_final_account
from integrations.gen2_thin.model_budget import Pricing, decimal
from integrations.gen2_thin.profile import (
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_ALT_WORKER_MAX_CONCURRENT,
    DEFAULT_ALT_WORKER_MIN_CREDITS,
    DEFAULT_ALT_WORKER_MODEL,
    DEFAULT_ALT_WORKER_ORIGIN,
    DEFAULT_ALT_WORKER_QUOTA_URL,
    DEFAULT_L1_MAX_CALLS,
    DEFAULT_MAX_CONCURRENT_SUBAGENTS,
    MAIN_ACCOUNT_NAME,
    SCHEMA_VERSION as PROFILE_SCHEMA_VERSION,
    redact_policy_for_output,
    resolve_asset_controls,
    validate_alt_worker_key_file_path,
    validate_resume_policy,
    validate_submission_accounts,
)


def _validate_gpu_borrow_max_concurrent_jobs(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 8:
        raise ValueError(
            f"gpu_borrow_max_concurrent_jobs must be an integer between 1 and 8, got {val!r}"
        )
    return val


def _build_platform_policy(
    *,
    has_platform: bool,
    task=None,
    account_order=(),
    allow_test_account_final: bool = False,
    allow_main_account_explicit_ack: bool = False,
    research_end: float | None = None,
    submission_end: float | None = None,
) -> dict:
    """Single source of truth for frozen platform submission capabilities (OPENING.md, Host.status, Submissions)."""
    mid_allowed = bool(has_platform)
    task_accounts = getattr(task, "accounts", None) if task is not None else None
    selected_account = getattr(task_accounts, "selected_account", None) if task_accounts is not None else None
    policy_accounts = getattr(task_accounts, "accounts", None) if task_accounts is not None else None
    ordered = [str(a).strip().lower() for a in (account_order or ()) if str(a).strip()]
    if mid_allowed and not ordered and selected_account:
        ordered = [str(selected_account).strip().lower()]
    reserve_final = 0
    if mid_allowed:
        if task_accounts is not None and getattr(task_accounts, "reserve_final", None) is not None:
            reserve_final = int(task_accounts.reserve_final)
        else:
            reserve_final = 1
    task_type = getattr(task, "type", None) if task is not None else None
    final_allowed = bool(
        mid_allowed
        and _has_authorized_final_account(
            ordered,
            policy_accounts,
            selected_account=selected_account,
            allow_test_account_final=allow_test_account_final,
            allow_main_account_explicit_ack=allow_main_account_explicit_ack,
            locked_main_account=MAIN_ACCOUNT_NAME,
        )
    )
    return {
        "mid_allowed": mid_allowed,
        "final_allowed": final_allowed,
        "account_order": ordered if mid_allowed else [],
        "reserve_final": reserve_final,
        "research_end": research_end,
        "submission_end": submission_end,
        "type_c_preview_submits": bool(task_type == "type_c"),
    }


def _apply_final_submission_override(platform_config: dict, submission: dict) -> None:
    if submission.get("allow_test_account_final") is False:
        platform_config["allow_test_account_final"] = False


def _apply_resume_gpu_borrow_share_scope(args, frozen_lp: dict | None) -> None:
    """Keep legacy resume gpu_borrow_share_scope aligned with frozen LAUNCH_POLICY.json before policy build."""
    if not isinstance(frozen_lp, dict) or not bool(getattr(args, "gpu_borrow_allow_idle_serving", False)):
        return
    if "gpu_borrow_share_scope" not in frozen_lp and bool(frozen_lp.get("gpu_borrow_allow_idle_serving", False)):
        args._gpu_borrow_share_scope = "idle_serving_only"
    elif "gpu_borrow_share_scope" in frozen_lp:
        args._gpu_borrow_share_scope = str(frozen_lp["gpu_borrow_share_scope"])


def extract_launch_feature_flags(
    args,
    controls: dict,
    *,
    task=None,
    rules_text: str = "",
    has_target: bool = False,
    alt_worker_route=None,
) -> dict:
    """Single source of truth for runtime feature booleans shared by preflight_only and _run_impl."""
    nr_ctrl = controls["network_research"]
    sub_ctrl = controls["submission"]
    has_platform = bool(has_target and sub_ctrl["effective_enabled"])
    if has_platform and _contract_forbids_platform_submission(
        task,
        profile=getattr(args, "_profile", None),
        rules_path=getattr(args, "rules", None),
        rules_text=rules_text,
    ) is not None:
        has_platform = False
    is_table_or_type_c = bool(task is not None and task.type in ("csv", "type_c"))
    return {
        "has_search": bool(nr_ctrl["l1_search"]["effective_enabled"]),
        "has_egress": bool(nr_ctrl["l2_egress"]["enabled"]),
        "egress_allow_public": bool(nr_ctrl["l2_egress"].get("allow_public", False)),
        "has_dr": bool(nr_ctrl["l3_dr"]["effective_enabled"]),
        "has_fetch": bool((nr_ctrl.get("fetch") or {}).get("enabled", False)),
        "has_paper": bool((nr_ctrl.get("paper") or {}).get("enabled", False)),
        "has_assets": bool(controls["asset_enabled"]),
        "auto_assets": controls["automatic_asset_rules"] is not None,
        "has_gpu_borrow": bool(args.mode == "live" and not getattr(args, "dry_run", False)),
        "has_platform": has_platform,
        "eval_needs_oof": is_table_or_type_c,
        "eval_needs_test_pred": is_table_or_type_c,
        "alt_worker_info": (
            (alt_worker_route["name"], alt_worker_route["model"], alt_worker_route["max_calls_per_run"])
            if alt_worker_route is not None
            else None
        ),
    }


def render_opening_from_controls(
    args,
    controls: dict,
    flags: dict,
    sk_bundle,
    *,
    task,
    rules: str,
    deadline: float,
    has_tree: bool,
    has_prior_notes: bool,
    artifact: str,
    entry: str,
    has_dev_brief: bool,
    subagent_model,
    platform_policy: dict,
    restored: bool,
    started_at: float,
    gpu_borrow_mode: str,
    gpu_borrow_allow_idle_serving: bool,
    gpu_borrow_max_concurrent_jobs: int,
) -> str:
    """Assemble OPENING.md from resolved controls + feature flags identically for preflight and live launch."""
    nr_ctrl = controls["network_research"]
    asset_rules = controls["automatic_asset_rules"]
    return render_run_opening(
        handoff=getattr(args, "_handoff", None),
        rules=rules,
        deadline=deadline,
        has_tree=has_tree,
        has_prior_notes=has_prior_notes,
        has_platform=flags["has_platform"],
        artifact=artifact,
        entry=entry,
        has_gm_memo=False,
        has_dev_brief=has_dev_brief,
        subagent_info=(args.subagent_name, subagent_model) if (subagent_model and sk_bundle.subagent_extensions) else None,
        has_async_runtime=bool(sk_bundle.runtime_extensions),
        early_finish=args.early_finish,
        has_search=flags["has_search"],
        has_fetch=flags["has_fetch"],
        has_paper=flags["has_paper"],
        has_assets=flags["has_assets"],
        automatic_assets=flags["auto_assets"],
        remote_assets=bool(asset_rules and asset_rules["allow_remote_fetch"]),
        has_batch_llm=controls["batch_llm"]["enabled"],
        has_prior_art=sk_bundle.has_prior_art,
        has_dr=flags["has_dr"],
        dr_providers=nr_ctrl["l3_dr"]["allowed_providers"],
        dr_default_provider=nr_ctrl["l3_dr"]["default_provider"],
        dr_allow_follow_up=nr_ctrl["l3_dr"]["allow_follow_up"],
        has_egress=flags["has_egress"],
        egress_allow_public=flags["egress_allow_public"],
        goal_text=sk_bundle.goal_text,
        alt_worker_info=flags["alt_worker_info"],
        has_gpu_borrow=flags["has_gpu_borrow"],
        gpu_borrow_mode=gpu_borrow_mode,
        gpu_borrow_allow_idle_serving=gpu_borrow_allow_idle_serving,
        gpu_borrow_max_concurrent_jobs=gpu_borrow_max_concurrent_jobs,
        eval_needs_oof=flags["eval_needs_oof"],
        eval_needs_test_pred=flags["eval_needs_test_pred"],
        platform_policy=platform_policy,
        type_c=task.type_c if task else None,
        restored=restored,
        started_at=started_at,
    )


def render_run_opening(
    *,
    rules,
    platform_policy=None,
    type_c=None,
    handoff=None,
    restored=False,
    **opening_kwargs,
):
    """Single source of truth for OPENING.md (used identically by --preflight-only and actual launch)."""
    if type_c:
        rules = rules.replace(str(STATE.parent), "the private Host state directory")
        if MAIN_ACCOUNT_NAME not in (platform_policy or {}).get("account_order", ()):
            rules = rules.replace(f" `{MAIN_ACCOUNT_NAME}`", "")
    if restored:
        rules += "\n本轮从科研文件快照开启新会话。原轮客观评测见 /inputs/gen2/history.json，历史成绩不计入本轮。\n"
    return opening(
        rules=rules,
        platform_policy=platform_policy,
        type_c_source_bytes=int(type_c.get("max_kernel_source_bytes", 950_000)) if type_c else None,
        **opening_kwargs,
    ) + ("\n\n" + handoff["note"] + "\n" if handoff else "")


def _parse_submit_accounts_arg(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def apply_profile_to_args(args, profile: dict):
    """Apply a validated gen2-profile/v1 dict onto parsed CLI args (profile is authoritative)."""
    if profile["line"] != "kaggle-live":
        raise ValueError(
            f"gen2_run.py handles line='kaggle-live' only; got line={profile['line']!r} "
            "(use darvin_gen2_runner.py for line='darvin')"
        )
    args._profile = profile
    args._context = profile.get("context")
    target = profile["target"]
    sp = profile["startpoint"]
    res = profile["resources"]
    tb = profile["timing_budget"]
    mr = profile["model_routing"]
    nr = profile["network_research"]
    sub = profile["submission"]

    args.task = target["task"]
    args.mode = target["mode"]
    if target.get("contract_path"):
        args.kaggle_contract = Path(target["contract_path"])
    if target.get("platform_config_path"):
        args.platform_config = Path(target["platform_config_path"])
    if target.get("rules_path"):
        args.rules = Path(target["rules_path"])
    if target.get("competition_deadline_utc"):
        args.competition_deadline_utc = target["competition_deadline_utc"]
    if target.get("final_slots") is not None:
        args.final_slots = target["final_slots"]
    if profile.get("asset_policy") is not None:
        args.asset_policy = Path(profile["asset_policy"])

    if profile.get("state_root") and args.state_root == STATE:
        args.state_root = Path(profile["state_root"])
    if sp["mode"] == "resume":
        args.resume = True
        if args.run_dir is None and sp.get("resume_run_dir"):
            args.run_dir = Path(sp["resume_run_dir"])
    elif args.run_dir is None and profile.get("run_dir"):
        args.run_dir = Path(profile["run_dir"])

    # Startpoint & TREE & DEV_BRIEF_NEXT isolation
    args._startpoint_mode = sp["mode"]
    args._purity_tag = sp["purity_tag"]
    args._isolate_cache = bool(sp["isolate_cache"])
    args._startpoint_path = sp.get("startpoint_path")
    args._startpoint_id = sp.get("startpoint_id")
    args._startpoint_kind = sp.get("startpoint_kind")
    args._tree_enabled = bool(sp["tree_enabled"])
    args._tree_writeback_enabled = bool(sp["tree_writeback_enabled"]) and not bool(getattr(args, "no_tree_writeback", False))
    args.tree = Path(sp["tree_path"]) if (sp["tree_enabled"] and sp.get("tree_path")) else None
    # Explicit memory inputs stay read-only, including merged trees on resume.
    args.tree_writeback = args.tree if args._tree_writeback_enabled and (args.task != "kaggle" or (args.resume and "memory" not in profile)) else None
    args.dev_brief = Path(sp["dev_brief_next_path"]) if sp.get("dev_brief_next_path") else None

    # Resources
    args.worker = res["worker"]
    args.gpu_borrow_mode = str(res.get("gpu_borrow_mode") or "dedicated")
    args.gpu_borrow_allow_idle_serving = bool(res.get("gpu_borrow_allow_idle_serving", False))
    args.gpu_borrow_max_concurrent_jobs = _validate_gpu_borrow_max_concurrent_jobs(
        res.get("gpu_borrow_max_concurrent_jobs", 1)
    )
    if args.gpu_borrow_mode == "cpu_dynamic_borrow":
        args.gpu = False
        args.gpus = 0
        args.gpu_indices = None
        args.gpu_index = None
    else:
        args.gpu = bool(res["gpu_enabled"])
        args.gpus = int(res["gpus"])
        args.gpu_indices = tuple(res["gpu_indices"]) if res.get("gpu_indices") else None
        args.gpu_index = args.gpu_indices[0] if (args.gpu_indices and len(args.gpu_indices) == 1) else None
    args.min_free_gib = float(res["min_free_gib"])
    args.cpus = int(res["cpus"])
    args.memory_gib = int(res["memory_gib"])
    args.shm_gib = int(res["shm_gib"])
    args.pids = int(res["pids"])
    args.image_profile = res["image_profile"]
    if res.get("image"):
        args.image = res["image"]
    if res.get("image_manifest"):
        args.image_manifest = Path(res["image_manifest"])
    if res.get("python_env"):
        args.python_env = Path(res["python_env"])
    args.frozen_snapshot = res.get("frozen_snapshot")

    # Timing & budget
    args.seconds = int(tb["seconds"])
    args.seal_buffer = int(tb["seal_buffer"])
    args.early_finish = tb["early_finish"]
    args.score_timeout = int(tb["score_timeout"])
    args.delivery_timeout = int(tb["delivery_timeout"])
    args.eval_concurrency = int(tb["eval_concurrency"])
    args.eval_intake_margin = float(tb["eval_intake_margin"])
    args.crash_limit = int(tb["crash_limit"])
    args.subagent_max_cost_usd = tb.get("subagent_max_cost_usd")
    args._profile_max_cost_usd = tb.get("max_cost_usd")
    args._profile_account_max_cost_usd = tb.get("account_max_cost_usd")
    args._profile_max_requests = tb.get("max_requests")
    args.max_platform_waits = int(tb.get("max_platform_waits", 1))
    args.platform_wait_min_remaining_sec = float(tb.get("platform_wait_min_remaining_sec", 600.0))
    args.platform_wait_max_timeout_sec = tb.get("platform_wait_max_timeout_sec")

    # Model routing
    args.auth_mode = mr["auth_mode"]
    args.model = mr["model"]
    if mr.get("pi_api"):
        args.pi_api = mr["pi_api"]
    args.thinking = mr["thinking"]
    args.gateway_env_file = Path(mr["gateway_env_file"]) if mr.get("gateway_env_file") else None
    args.auth_header = mr["auth_header"]
    args.fallback_gateway_env = Path(mr["fallback_gateway_env"]) if mr.get("fallback_gateway_env") else None
    args.no_subagent = not bool(mr["subagent_enabled"])
    args.subagent_model = mr.get("subagent_model") if mr["subagent_enabled"] else None
    args.subagent_upstream = mr["subagent_upstream"] if mr["subagent_enabled"] else "inherit"
    args.subagent_gateway_env = Path(mr["subagent_gateway_env"]) if (mr["subagent_enabled"] and mr.get("subagent_gateway_env")) else None
    args.subagent_auth_header = mr["subagent_auth_header"]
    args.subagent_api_style = mr["subagent_api_style"]
    args.subagent_thinking = mr.get("subagent_thinking")
    args.subagent_name = mr["subagent_name"]
    args.max_concurrent_subagents = int(mr.get("max_concurrent_subagents") or DEFAULT_MAX_CONCURRENT_SUBAGENTS)
    args.quota_policy = mr["quota_policy"]
    args.quota_limit = float(mr["quota_limit"])
    args.vision = mr.get("vision")

    # Network research (L1/L2/L3 + fetch/paper) & alt_worker
    l1 = nr["l1_search"]
    l2 = nr["l2_egress"]
    l3 = nr["l3_dr"]
    args._l1_search_cfg = dict(l1)
    args.search_env_file = Path(l1["search_env_file"]) if l1.get("search_env_file") else None
    args._l2_egress_cfg = dict(l2)
    args.egress_proxy_url = l2.get("proxy_url")
    args.egress_allow_public = bool(l2.get("allow_public", False))
    args._l3_dr_cfg = dict(l3)
    args.disable_dr = not bool(l3["effective_enabled"])
    args.dr_default_provider = l3["default_provider"]
    args.dr_allowed_providers = l3["allowed_providers"]
    args.dr_allow_follow_up = l3["allow_follow_up"]
    args.max_dr_per_run = int(l3["max_per_run"]) if l3["enabled"] else 0
    args.max_dr_per_day = int(l3["max_per_day"])
    args.dr_timeout = float(l3["timeout_sec"])
    args.dr_min_remaining = float(l3["min_remaining_sec"])
    args.dr_health_url = l3["health_url"]
    if l3.get("web_research_bin"):
        args.web_research_bin = Path(l3["web_research_bin"])
    args._fetch_cfg = dict(nr.get("fetch") or {})
    args._paper_cfg = dict(nr.get("paper") or {})
    args._alt_worker_cfg = dict(profile.get("alt_worker") or {})
    args.alt_worker = bool(args._alt_worker_cfg.get("enabled", False))
    args.alt_worker_model = str(args._alt_worker_cfg.get("model") or KAGGLE_DEFAULT_ALT_WORKER_MODEL)
    args.alt_worker_max_calls = int(args._alt_worker_cfg.get("max_calls_per_run", DEFAULT_ALT_WORKER_MAX_CALLS))
    args.alt_worker_key_file = str(args._alt_worker_cfg.get("key_file") or DEFAULT_ALT_WORKER_KEY_FILE)
    args._pool_routing = dict(profile["pool_routing"]) if profile.get("pool_routing") else None

    # Submission accounts & zhitaoz gate
    args.enable_platform = bool(sub["effective_enabled"])
    args.submit_accounts = list(sub["accounts"])
    args.allow_main_account_explicit_ack = bool(sub["allow_main_account_explicit_ack"])
    args._post_run = dict(profile["post_run"])
    return args


def _validate_resume_model_consistency(args, task) -> None:
    """Generic fail-closed resume check: frozen JUDGE.json model must match current task contract."""
    if task is None or not getattr(args, "resume", False) or getattr(args, "task", None) != "kaggle":
        return
    if not args.run_dir:
        raise ValueError("resume requires run_dir")
    profile = getattr(args, "_profile", None) or {}
    directory = Path(args.run_dir).resolve()
    original = (profile.get("startpoint") or {}).get("resume_run_dir")
    if original and Path(original).resolve() != directory:
        raise ValueError("resume_run_dir_mismatch")
    private = private_directory_readonly(Path(args.state_root) / identifier(directory.name))
    frozen = read_object(private / "JUDGE.json", "frozen judge policy").get("kaggle")
    if not isinstance(frozen, dict) or not frozen.get("model") or frozen["model"] != task.model:
        raise ValueError("resume_model_mismatch: frozen JUDGE and current contract differ")
    req_model = getattr(args, "model", None)
    if req_model and str(req_model).strip() != frozen["model"]:
        raise ValueError("resume_model_mismatch: requested model differs from frozen JUDGE")


def _validate_astra63(args, task):
    """Check gpt-6.3-astra director guardrails on both preflight and live paths before any GPU lease."""
    model = "gpt-6.3-astra"
    profile = getattr(args, "_profile", None) or {}
    batch = profile.get("batch_llm") or {}
    if (batch.get("enabled", getattr(args, "batch_llm_enabled", False))
            and str(batch.get("model", getattr(args, "batch_llm_model", ""))).strip() == model):
        raise ValueError("astra63_batch_forbidden")
    if task is not None and getattr(args, "subagent_model", None) == model:
        raise ValueError("astra63_primary_only")
    if task is None or model not in (getattr(args, "model", None), getattr(task, "model", None)):
        return
    budget = task.model_budget
    if not isinstance(budget, dict) or not isinstance(budget.get("pricing"), dict):
        raise ValueError("astra63_missing_pricing")
    allowed = budget.get("allowed_models")
    if not (isinstance(allowed, list) and allowed.count(model) == 1
            and all(isinstance(item, str) and item for item in allowed)):
        raise ValueError("astra63_contract_allowlist")
    rates = ("input_per_million", "output_per_million", "cached_input_per_million", "cache_write_per_million")
    if not all(budget["pricing"].get(key) is not None for key in rates):
        raise ValueError("astra63_missing_rate")
    pricing = Pricing(**budget["pricing"])
    if not (args.model == task.model == pricing.model == model
            and task.auth_mode == args.auth_mode == "subscription"
            and task.pi_api == args.pi_api == "openai-responses"
            and args.thinking in ("low", "medium", "high")
            and args.quota_policy == "pause" and not args.fallback_gateway_env
            and not args.gateway_env_file and not any(pricing.rates)
            and not pricing.allowed_models and not pricing.accepted_models
            and task.context_window == pricing.context_window == 272000
            and pricing.max_output_tokens == 32768):
        raise ValueError("astra63_route_or_pricing_mismatch")
    for sub in (budget.get("subagent_model"), args.subagent_model):
        if sub and (sub == model or sub not in allowed):
            raise ValueError("astra63_subagent_not_in_contract")


def resolve_launch_controls(args, *, binding=None, task=None):
    """Resolve authoritative L1/L2/L3, startpoint, tree writeback, and submission account controls."""
    profile = getattr(args, "_profile", None)
    eff_task = task or (binding.task if binding is not None else None)
    _validate_resume_model_consistency(args, eff_task)
    _validate_astra63(args, eff_task)
    is_research_line = bool(
        (profile is not None and profile.get("line") == "rsi-research")
        or getattr(args, "task", "") == "research"
    )
    external_allowed = args.mode == "live" and not is_research_line

    # 1. Startpoint & TREE writeback (S1: published TREE_NEXT.md is strictly read-only mount input, NEVER mutated!)
    no_writeback_flag = bool(getattr(args, "no_tree_writeback", False))
    if profile is not None:
        sp = dict(profile["startpoint"])
        sp["tree_writeback_enabled"] = bool(sp["tree_writeback_enabled"]) and not no_writeback_flag
        raw_tree_wb = sp.get("tree_path") if sp["tree_writeback_enabled"] else None
        if args.task == "kaggle" and ("memory" in profile or not getattr(args, "resume", False)):
            raw_tree_wb = None
        effective_tree_writeback = (
            Path(raw_tree_wb).resolve()
            if (raw_tree_wb and not _is_published_tree_next_path(raw_tree_wb))
            else None
        )
    else:
        tree_enabled = bool(getattr(args, "tree", None))
        wb_path = None if no_writeback_flag else getattr(args, "tree_writeback", None)
        sp_mode = "resume" if getattr(args, "resume", False) else "warm"
        sp = {
            "mode": sp_mode,
            "startpoint_id": None,
            "startpoint_path": None,
            "startpoint_kind": None,
            "resume_run_dir": str(Path(args.run_dir).resolve()) if (sp_mode == "resume" and args.run_dir) else None,
            "tree_enabled": tree_enabled,
            "tree_path": str(Path(args.tree).resolve()) if getattr(args, "tree", None) else None,
            "tree_writeback_enabled": bool(wb_path),
            "dev_brief_next_path": str(Path(args.dev_brief).resolve()) if getattr(args, "dev_brief", None) else None,
            "isolate_cache": False,
            "purity_tag": "resume" if sp_mode == "resume" else "warm_carryover",
        }
        effective_tree_writeback = (
            Path(wb_path).resolve()
            if (wb_path and not _is_published_tree_next_path(wb_path))
            else None
        )

    # 2. L1 search
    if profile is not None:
        l1 = dict(profile["network_research"]["l1_search"])
        search_env = Path(l1["search_env_file"]).resolve() if l1.get("search_env_file") else None
        contract_allows = True if eff_task is None else ("web_search" in (eff_task.online_tools or ()))
        l1_effective = bool(
            l1["enabled"]
            and external_allowed
            and l1["max_calls_per_run"] > 0
            and search_env is not None
            and contract_allows
        )
        l1_resolved = {
            "enabled": bool(l1["enabled"]),
            "effective_enabled": l1_effective,
            "contract_allows_web_search": contract_allows,
            "max_calls_per_run": int(l1["max_calls_per_run"]),
            "search_env_file": str(search_env) if search_env else None,
        }
    else:
        search_env = Path(args.search_env_file).resolve() if getattr(args, "search_env_file", None) else None
        contract_allows = bool(eff_task is not None and "web_search" in (eff_task.online_tools or ()))
        l1_max = getattr(args, "l1_max_calls_per_run", DEFAULT_L1_MAX_CALLS)
        if not 0 <= l1_max <= 1000:
            raise ValueError("l1_max_calls_per_run must be between 0 and 1000")
        l1_effective = bool(search_env is not None and external_allowed and contract_allows and l1_max)
        l1_resolved = {
            "enabled": l1_effective,
            "effective_enabled": l1_effective,
            "contract_allows_web_search": contract_allows,
            "max_calls_per_run": l1_max,
            "search_env_file": str(search_env) if search_env else None,
        }

    # 3. L2 egress
    if profile is not None:
        l2 = dict(profile["network_research"]["l2_egress"])
        l2_enabled = bool(l2["enabled"] and external_allowed)
        l2_resolved = {
            "enabled": l2_enabled,
            "allow_public": bool(l2.get("allow_public", False)) if l2_enabled else False,
            "socket_created": l2_enabled,
            "proxy_url": l2.get("proxy_url"),
            "allowed_domains": list(l2.get("allowed_domains") or ()),
            "blocked_domains": list(l2.get("blocked_domains") or ()),
            "effective_blocked_domains": list(l2.get("effective_blocked_domains") or DEFAULT_BLOCKED_DOMAINS),
            "direct_domains": (
                list(l2["direct_domains"])
                if "direct_domains" in l2 and l2["direct_domains"] is not None
                else list(DEFAULT_DIRECT_DOMAINS)
            ),
            "ports": list(l2.get("ports") or (80, 443)),
        }
    elif external_allowed and getattr(args, "egress_allow_public", False):
        proxy_url = getattr(args, "egress_proxy_url", None) or DEFAULT_PROXY_URL
        scheme, host, port = parse_proxy_url(proxy_url)
        proxy_url = format_proxy_url(scheme, host, port)
        l2_resolved = {
            "enabled": True,
            "allow_public": True,
            "socket_created": True,
            "proxy_url": proxy_url,
            "allowed_domains": [],
            "blocked_domains": [],
            "effective_blocked_domains": list(DEFAULT_BLOCKED_DOMAINS),
            "direct_domains": list(DEFAULT_DIRECT_DOMAINS),
            "ports": [80, 443],
        }
    elif external_allowed and getattr(args, "egress_policy", None):
        raw_egress = read_object(private_file(args.egress_policy), "egress policy")
        raw_allow_public = bool(raw_egress.get("allow_public", False))
        if "allowed_domains" in raw_egress:
            raw_allowed = raw_egress["allowed_domains"]
            if not isinstance(raw_allowed, list):
                raise ValueError("egress policy allowed_domains must be a list")
            allowed = list(raw_allowed)
        else:
            raw_domains = raw_egress.get("domains")
            allowed = list(raw_domains) if isinstance(raw_domains, list) else []
        if not raw_allow_public and not allowed:
            raise ValueError("egress policy must specify a non-empty domains/allowed_domains allowlist (fail-closed)")
        blocked = list(raw_egress.get("blocked_domains") or ())
        effective_blocked = list(dict.fromkeys((*DEFAULT_BLOCKED_DOMAINS, *blocked)))
        proxy_url = getattr(args, "egress_proxy_url", None) or raw_egress.get("proxy_url")
        if proxy_url is not None:
            scheme, host, port = parse_proxy_url(proxy_url)
            proxy_url = format_proxy_url(scheme, host, port)
        l2_resolved = {
            "enabled": True,
            "allow_public": raw_allow_public,
            "socket_created": True,
            "proxy_url": proxy_url,
            "allowed_domains": allowed,
            "blocked_domains": blocked,
            "effective_blocked_domains": effective_blocked,
            "direct_domains": (
                list(raw_egress["direct_domains"])
                if "direct_domains" in raw_egress and raw_egress["direct_domains"] is not None
                else list(DEFAULT_DIRECT_DOMAINS)
            ),
            "ports": list(raw_egress.get("ports") or (80, 443)),
        }
    else:
        l2_resolved = {
            "enabled": False,
            "allow_public": False,
            "socket_created": False,
            "proxy_url": None,
            "allowed_domains": [],
            "blocked_domains": [],
            "effective_blocked_domains": list(DEFAULT_BLOCKED_DOMAINS),
            "direct_domains": list(DEFAULT_DIRECT_DOMAINS),
            "ports": [80, 443],
        }

    # 4. L3 Deep Research
    if profile is not None:
        l3 = profile["network_research"]["l3_dr"]
    else:
        l3 = {
            "enabled": not getattr(args, "disable_dr", False),
            "default_provider": getattr(args, "dr_default_provider", LIVE_DEFAULT_DR_PROVIDER),
            "allowed_providers": getattr(args, "dr_allowed_providers", DR_PROVIDERS),
            "allow_follow_up": getattr(args, "dr_allow_follow_up", True),
            "max_per_run": getattr(args, "max_dr_per_run", DEFAULT_MAX_DR_PER_RUN),
            "max_per_day": getattr(args, "max_dr_per_day", DEFAULT_MAX_DR_PER_DAY),
            "timeout_sec": getattr(args, "dr_timeout", DEFAULT_JOB_TIMEOUT_SEC),
            "min_remaining_sec": getattr(args, "dr_min_remaining", DEFAULT_MIN_REMAINING_SEC),
            "health_url": getattr(args, "dr_health_url", DEFAULT_GATEWAY_HEALTH_URL),
        }
    l3_provider, l3_providers = resolve_dr_providers(l3["default_provider"], l3["allowed_providers"])
    max_dr_run = l3["max_per_run"]
    if not 0 <= max_dr_run <= 50:
        raise ValueError("dr_max_per_run must be between 0 and 50")
    l3_effective = bool(external_allowed and l3["enabled"] and max_dr_run > 0)
    l3_resolved = {
        "enabled": bool(l3["enabled"] and external_allowed),
        "effective_enabled": l3_effective,
        "adapter": "DeepResearchManager" if l3_effective else "DisabledDRAdapter",
        "default_provider": l3_provider,
        "allowed_providers": l3_providers,
        "allow_follow_up": l3["allow_follow_up"],
        "max_per_run": max_dr_run if l3["enabled"] and external_allowed else 0,
        "max_per_day": l3["max_per_day"],
        "timeout_sec": l3["timeout_sec"],
        "min_remaining_sec": l3["min_remaining_sec"],
        "health_url": l3["health_url"] if l3_effective else None,
    }

    # 4b. Host primary-source fetch & scholarly paper search
    if profile is not None:
        raw_fetch = dict(profile["network_research"].get("fetch") or {})
        raw_paper = dict(profile["network_research"].get("paper") or {})
        fetch_resolved = {
            "enabled": bool(raw_fetch.get("enabled", False) and external_allowed),
            "max_bytes": int(raw_fetch.get("max_bytes", 2 * 1024 * 1024)),
            "timeout_sec": float(raw_fetch.get("timeout_sec", 25.0)),
        }
        paper_resolved = {
            "enabled": bool(raw_paper.get("enabled", False) and external_allowed),
            "timeout_sec": float(raw_paper.get("timeout_sec", 25.0)),
        }
    else:
        any_live_net = bool(
            external_allowed
            and (l1_resolved["effective_enabled"] or l2_resolved["enabled"] or l3_resolved["effective_enabled"])
        )
        fetch_resolved = {"enabled": any_live_net, "max_bytes": 2 * 1024 * 1024, "timeout_sec": 25.0}
        paper_resolved = {"enabled": any_live_net, "timeout_sec": 25.0}

    # 4c. Director-only heterogeneous alt-worker (Phanthy 8789 Pro half-credit claude-opus-5-5 default, strictly locked to Phanthy 8789)
    if profile is not None:
        raw_alt = _enforce_locked_alt_worker_cfg(dict(profile.get("alt_worker") or {}), check_key_dir=True)
        alt_resolved = {
            **raw_alt,
            "enabled": bool(raw_alt.get("enabled", False) and external_allowed),
        }
    else:
        alt_flag = getattr(args, "alt_worker", None)
        enable_alt_flag = bool(getattr(args, "enable_alt_worker", False))
        if enable_alt_flag and alt_flag is False:
            raise ValueError("conflicting_alt_worker_flags: cannot pass both --enable-alt-worker and --no-alt-worker")
        if enable_alt_flag:
            alt_flag = True
        if is_research_line and alt_flag is True:
            raise ValueError("rsi_research_forbids_alt_worker: alt_worker must be disabled in rsi-research")
        alt_key_file = validate_alt_worker_key_file_path(
            str(getattr(args, "alt_worker_key_file", DEFAULT_ALT_WORKER_KEY_FILE) or DEFAULT_ALT_WORKER_KEY_FILE)
        )
        alt_enabled = bool(
            external_allowed
            and (alt_flag is True or (alt_flag is None and Path(alt_key_file).expanduser().is_file()))
        )
        explicit_alt_model = getattr(args, "alt_worker_model", None)
        default_alt_model = KAGGLE_DEFAULT_ALT_WORKER_MODEL if alt_enabled else DEFAULT_ALT_WORKER_MODEL
        alt_model = str(explicit_alt_model or default_alt_model).strip()
        raw_alt_max_calls = getattr(args, "alt_worker_max_calls", DEFAULT_ALT_WORKER_MAX_CALLS)
        alt_max_calls = _validate_alt_worker_max_calls(
            DEFAULT_ALT_WORKER_MAX_CALLS if raw_alt_max_calls is None else raw_alt_max_calls
        )
        alt_resolved = _enforce_locked_alt_worker_cfg(
            {
                "enabled": alt_enabled,
                "name": "alt-worker",
                "caller_scope": "director_only",
                "upstream": "gateway",
                "origin": DEFAULT_ALT_WORKER_ORIGIN,
                "endpoint": "/v1/messages",
                "pi_api": "anthropic-messages",
                "auth_header": "x-api-key",
                "anthropic_version": "2023-06-01",
                "key_file": alt_key_file,
                "model": alt_model,
                "accepted_upstream_models": [alt_model],
                "context_window": 1000000,
                "max_output_tokens": 16384,
                "effort": "high",
                "max_calls_per_run": alt_max_calls,
                "max_concurrent_calls": DEFAULT_ALT_WORKER_MAX_CONCURRENT,
                "min_remaining_total_credits": DEFAULT_ALT_WORKER_MIN_CREDITS,
                "quota_probe_url": DEFAULT_ALT_WORKER_QUOTA_URL,
                "forbidden_endpoints": ["/v1/messages/count_tokens"],
            },
            check_key_dir=True,
        )

    # 4d. Public research skill & offline prior-art mount gate
    # Automatically hidden when mode != live, line == rsi-research, or all public research channels are off.
    public_research_allowed = bool(
        args.mode == "live"
        and not is_research_line
        and (l1_resolved["effective_enabled"] or l2_resolved["enabled"] or l3_resolved["effective_enabled"]
             or fetch_resolved["enabled"] or paper_resolved["enabled"])
    )

    # 5. Submission accounts & zhitaoz gate + contract write-ban fail-closed enforcement (P0)
    if profile is not None:
        sub_resolved = dict(profile["submission"])
    else:
        raw_accts = _parse_submit_accounts_arg(getattr(args, "submit_accounts", None))
        if not raw_accts and getattr(args, "enable_platform", False) and eff_task is not None:
            raw_accts = [eff_task.accounts.selected_account]
        sub_resolved = validate_submission_accounts(
            raw_accts,
            enabled=bool(getattr(args, "enable_platform", False)),
            allow_main_account_explicit_ack=bool(getattr(args, "allow_main_account_explicit_ack", False)),
            line="kaggle-live",
        )
    sub_ban_reason = _contract_forbids_platform_submission(
        eff_task, profile=profile, rules_path=getattr(args, "rules", None)
    )
    if sub_ban_reason is not None:
        if sub_resolved.get("effective_enabled") or sub_resolved.get("enabled"):
            raise ValueError(f"platform_submissions_disabled_by_contract: {sub_ban_reason}")
        sub_resolved["effective_enabled"] = False
        sub_resolved["enabled"] = False
        sub_resolved["accounts"] = []
        sub_resolved["platform_submissions_disabled"] = True
        sub_resolved["platform_submissions_disabled_reason"] = sub_ban_reason

    post_run = (
        dict(profile["post_run"])
        if profile is not None
        else {"auto_u_local": True, "update_tree_if_uncontested": True, "notify_on_complete": True}
    )

    asset_path = getattr(args, "asset_policy", None)
    asset_controls = profile.get("asset_controls", {}) if profile is not None else resolve_asset_controls({
        "automatic_enabled": getattr(args, "asset_auto_enabled", None),
        "allow_remote_fetch": getattr(args, "asset_allow_remote_fetch", None),
        "remote_cache_dir": getattr(args, "asset_remote_cache_dir", None),
    })
    batch_config = (profile.get("batch_llm", DEFAULT_BATCH_LLM) if profile is not None else resolve_batch_llm({
        key: getattr(args, f"batch_llm_{key}", default) for key, default in DEFAULT_BATCH_LLM.items()
    }))
    batch_config = {**batch_config, "enabled": bool(batch_config["enabled"] and external_allowed)}
    assets = {}
    auto_assets = None
    kaggle_live = getattr(args, "task", None) == "kaggle" and external_allowed
    if asset_path is not None:
        try:
            asset_path = private_file(asset_path)
            assets = read_object(asset_path, "asset policy")
            if kaggle_live:
                auto_assets = automatic_rules(assets, asset_controls)
        except (OSError, ValueError) as exc:
            raise ValueError(f"asset_policy invalid: {asset_path}: {exc}") from None

    asset_binding = {"enabled": asset_path is not None, "asset_policy_path": str(asset_path) if asset_path else None}
    if auto_assets is not None:
        asset_binding.update(automatic=True, allow_remote_fetch=auto_assets["allow_remote_fetch"],
                             remote_cache_dir=auto_assets["remote_cache_dir"])
    return {
        "startpoint": sp,
        "effective_tree_writeback": effective_tree_writeback,
        "network_research": {
            "l1_search": l1_resolved,
            "l2_egress": l2_resolved,
            "l3_dr": l3_resolved,
            "fetch": fetch_resolved,
            "paper": paper_resolved,
        },
        "alt_worker": alt_resolved,
        "public_research_allowed": public_research_allowed,
        "submission": sub_resolved,
        "post_run": post_run,
        "asset_policy": asset_binding,
        "asset_enabled": bool(kaggle_live and (auto_assets or assets.get("approved"))),
        "automatic_asset_rules": auto_assets,
        "batch_llm": batch_config,
        "is_research_line": is_research_line,
        "assets": assets,
    }


def _live_network_errors(args, network_research: dict) -> list[str]:
    if args.mode != "live":
        return []

    l1 = network_research["l1_search"]
    l2 = network_research["l2_egress"]
    errors = []
    if getattr(args, "_profile", None) is not None:
        if l1["enabled"] and l1["max_calls_per_run"] and not l1["effective_enabled"]:
            if not l1["contract_allows_web_search"]:
                reason = "the contract does not authorize web_search"
            else:
                reason = "search_env_file is missing"
            errors.append(f"L1 search: {reason}; fix network_research.l1_search or set enabled=false in the profile")
    elif l1["contract_allows_web_search"]:
        prefer_profile = "Prefer --profile or the 24020 launcher."
        if l1["max_calls_per_run"] and not l1["effective_enabled"] and not getattr(args, "disable_search", False):
            errors.append(f"L1 search: provide --search-env-file or explicitly set --disable-search. {prefer_profile}")
        if not l2["enabled"] and not getattr(args, "disable_egress", False):
            errors.append(f"L2 egress: provide --egress-allow-public or --egress-policy, or explicitly set --disable-egress. {prefer_profile}")

    if l1["effective_enabled"] and not Path(l1["search_env_file"]).is_file():
        errors.append(f"L1 search: search_env_file not found: {l1['search_env_file']}")
    return errors


def _require_live_network(args, task) -> None:
    if args.mode == "live":
        controls = resolve_launch_controls(args, task=task)
        errors = _live_network_errors(args, controls["network_research"])
        if errors:
            raise ValueError("\n".join(errors))


def _apply_profile_budget_caps(budget_config: dict, args) -> dict:
    """Enforce profile timing_budget caps (max_requests, max_cost_usd, account_max_cost_usd) without loosening contract."""
    updated = dict(budget_config or {})
    if getattr(args, "_profile", None) and args.task == "kaggle" and not args.resume and updated.get("pricing"):
        # Contract alternatives are a selection menu, not extra live relay routes.
        selected = None if args.no_subagent else args.subagent_model
        if selected and updated.get("allowed_models") and selected not in updated["allowed_models"]:
            raise ValueError("subagent_model_not_in_contract")
        updated["subagent_model"] = selected
        updated["allowed_models"] = [updated["pricing"]["model"]]
        if updated["pricing"].get("allowed_models"):
            updated["pricing"] = {**updated["pricing"], "allowed_models": []}
    prof_reqs = getattr(args, "_profile_max_requests", None)
    if prof_reqs is not None:
        req_val = int(prof_reqs)
        if req_val < 1:
            raise ValueError("profile max_requests must be >= 1")
        if updated.get("max_requests") is not None:
            updated["max_requests"] = min(int(updated["max_requests"]), req_val)
        else:
            updated["max_requests"] = req_val
    for attr_name, key_name in (
        ("_profile_max_cost_usd", "max_cost_usd"),
        ("_profile_account_max_cost_usd", "account_max_cost_usd"),
    ):
        raw_cap = getattr(args, attr_name, None)
        if raw_cap is None:
            continue
        cap_dec = decimal(raw_cap)
        if updated.get(key_name) is not None:
            eff_dec = min(decimal(updated[key_name]), cap_dec)
        else:
            eff_dec = cap_dec
        updated[key_name] = str(eff_dec)
    return updated


def _apply_subagent_capacity(args, task, frozen_policy=None):
    if getattr(args, "_explicit_max_concurrent_subagents", False):
        return
    saved = (frozen_policy or {}).get("max_concurrent_subagents")
    task_default = getattr(task, "max_concurrent_subagents", None)
    args.max_concurrent_subagents = saved or task_default or getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS)


def _compare_resume_launch_policy(frozen_lp: dict, candidate_policy: dict) -> None:
    """Compare frozen and candidate launch policies, keeping legacy disabled-alt-worker and Type C defaults compatible."""
    frozen_for_cmp = frozen_lp
    candidate_for_cmp = candidate_policy
    if "asset_policy" in candidate_policy and "asset_policy" not in frozen_lp:
        # Older receipts already freeze the asset policy contents in `assets`.
        candidate_for_cmp = {k: v for k, v in candidate_policy.items() if k != "asset_policy"}
    if "pool_routing" in candidate_for_cmp and "pool_routing" not in frozen_lp:
        candidate_for_cmp = {k: v for k, v in candidate_for_cmp.items() if k != "pool_routing"}
    if "subagent_auth_fallback" in candidate_for_cmp and "subagent_auth_fallback" not in frozen_lp:
        candidate_for_cmp = {k: v for k, v in candidate_for_cmp.items() if k != "subagent_auth_fallback"}
    if (
        "subagent_auth_fallback" in frozen_for_cmp
        and "subagent_auth_fallback" not in candidate_for_cmp
        and "pool_routing" not in frozen_for_cmp
    ):
        frozen_for_cmp = {k: v for k, v in frozen_for_cmp.items() if k != "subagent_auth_fallback"}
    if "type_c_require_baseline_sources" in candidate_policy and "type_c_require_baseline_sources" not in frozen_lp:
        frozen_for_cmp = {**frozen_for_cmp, "type_c_require_baseline_sources": True}
    if frozen_for_cmp.get("traffic_dev_public") is None and "traffic_dev_public" not in candidate_for_cmp:
        frozen_for_cmp = {k: v for k, v in frozen_for_cmp.items() if k != "traffic_dev_public"}
    frozen_alt = frozen_for_cmp.get("alt_worker")
    cand_alt = candidate_for_cmp.get("alt_worker")
    if (
        isinstance(frozen_alt, dict)
        and isinstance(cand_alt, dict)
        and frozen_alt.get("enabled") is False
        and cand_alt.get("enabled") is False
    ):
        norm_alt = dict(cand_alt)
        if "model" in frozen_alt:
            norm_alt["model"] = frozen_alt["model"]
        if "accepted_upstream_models" in frozen_alt:
            norm_alt["accepted_upstream_models"] = frozen_alt["accepted_upstream_models"]
        candidate_for_cmp = {**candidate_for_cmp, "alt_worker": norm_alt}
    validate_resume_policy(frozen_for_cmp, candidate_for_cmp)


def build_launch_policy(
    args,
    *,
    resolved_vision,
    resolved_skills=(),
    subagent_model=None,
    subagent_thinking=None,
    extensions=(),
    subagent_route=None,
    controls=None,
):
    ctrl = controls if controls is not None else resolve_launch_controls(args)
    nr = ctrl["network_research"]
    l2 = nr["l2_egress"]
    if l2["enabled"]:
        domains = {
            "enabled": True,
            "allow_public": bool(l2.get("allow_public", False)),
            "domains": list(l2["allowed_domains"]),
            "allowed_domains": list(l2["allowed_domains"]),
            "blocked_domains": list(l2["blocked_domains"]),
            "effective_blocked_domains": list(l2["effective_blocked_domains"]),
            "direct_domains": list(l2["direct_domains"]),
            "ports": list(l2["ports"]),
            "proxy_url": l2.get("proxy_url"),
        }
    else:
        domains = {}
    policy = {
        "schema_version": PROFILE_SCHEMA_VERSION if getattr(args, "_profile", None) else "gen2-launch-policy/v1",
        "line": "kaggle-live" if getattr(args, "_profile", None) else args.task,
        "worker": args.worker,
        "mode": args.mode,
        "auth_mode": args.auth_mode,
        "pi_api": args.pi_api,
        "vision": resolved_vision,
        "thinking": args.thinking,
        "subagent_model": subagent_model,
        "subagent_thinking": subagent_thinking,
        "subagent_name": args.subagent_name if subagent_model else None,
        "max_concurrent_subagents": int(getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS) or DEFAULT_MAX_CONCURRENT_SUBAGENTS),
        "extensions": list(extensions),
        "auth_header": args.auth_header,
        "quota_policy": args.quota_policy,
        "quota_limit": args.quota_limit,
        "egress": domains,
        "assets": ctrl["assets"],
        "asset_policy": ctrl["asset_policy"],
        "batch_llm": ctrl["batch_llm"],
        "preload_assets": list(args.preload_asset or ()),
        "skills": [str(Path(p).resolve()) for p in resolved_skills],
        "default_skills": not bool(args.no_default_skills),
        "image_profile": args.image_profile,
        "python_env": str(args.python_env.resolve()) if args.python_env else None,
        "platform": bool(ctrl["submission"]["effective_enabled"]),
        "gpu": args.gpu,
        "gpu_index": args.gpu_index,
        "gpus": args.gpus,
        "gpu_indices": list(args.gpu_indices) if args.gpu_indices else None,
        "gpu_borrow_mode": str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated"),
        "gpu_borrow_allow_idle_serving": bool(getattr(args, "gpu_borrow_allow_idle_serving", False)),
        "gpu_borrow_max_concurrent_jobs": _validate_gpu_borrow_max_concurrent_jobs(
            getattr(args, "gpu_borrow_max_concurrent_jobs", 1)
        ),
        "gpu_borrow_share_scope": str(
            getattr(args, "_gpu_borrow_share_scope", None)
            or ("wide_tier" if bool(getattr(args, "gpu_borrow_allow_idle_serving", False)) else "empty_only")
        ),
        "crash_limit": args.crash_limit,
        "score_timeout": args.score_timeout,
        "delivery_timeout": args.delivery_timeout,
        "final_slots": int(args.final_slots) if getattr(args, "final_slots", None) is not None else (2 if args.task == "kaggle" else 1),
        "eval_concurrency": args.eval_concurrency,
        "eval_intake_margin": getattr(args, "eval_intake_margin", 30.0),
        "limits": asdict(Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids)),
        "startpoint": dict(ctrl["startpoint"]),
        "readonly_mounts": dict(getattr(args, "_effective_readonly_mounts", {}) or {}),
        "network_research": nr,
        "alt_worker": dict(ctrl.get("alt_worker") or {}),
        "public_research_allowed": bool(ctrl.get("public_research_allowed", False)),
        "submission": dict(ctrl["submission"]),
        "post_run": dict(ctrl["post_run"]),
        "sockets": {
            "host_sock": True,
            "model_sock": True,
            "egress_sock": bool(l2["socket_created"]),
        },
        "adapters": {
            "l1_search": "BoundedWebSearch" if nr["l1_search"]["effective_enabled"] else "Disabled",
            "l2_egress": "EgressGate" if l2["enabled"] else "Disabled",
            "l3_dr": nr["l3_dr"]["adapter"],
            "fetch": "WebFetch" if (nr.get("fetch") or {}).get("enabled") else "Disabled",
            "paper": "PaperSearch" if (nr.get("paper") or {}).get("enabled") else "Disabled",
            "alt_worker": (
                ("PhanthyOpus55" if (ctrl.get("alt_worker") or {}).get("model") == "claude-opus-5-5" else "PhanthyFable52")
                if (ctrl.get("alt_worker") or {}).get("enabled")
                else "Disabled"
            ),
            "gpu_borrow": "GpuJobRunner" if (args.mode == "live" and not getattr(args, "dry_run", False)) else "Disabled",
            "submission": "KaggleBridge" if ctrl["submission"]["effective_enabled"] else "Disabled",
        },
    }
    profile = getattr(args, "_profile", None) or {}
    for key in ("memory", "memory_bindings", "memory_tree_path", "context"):
        if key in profile:
            policy[key] = profile[key]
    if getattr(args, "_memory_summary", None):
        policy["memory_summary"] = args._memory_summary
        if getattr(args, "_memory_cli", None):
            policy["memory_cli"] = args._memory_cli
    if getattr(args, "_gpu_borrow_exclude", None):
        policy["gpu_borrow_exclude"] = args._gpu_borrow_exclude
    if getattr(args, "_workspace_snapshot", None):
        policy["workspace_snapshot"] = args._workspace_snapshot
    for name in ("gateway_env_file", "fallback_gateway_env", "search_env_file"):
        path = getattr(args, name, None)
        policy[name] = str(path.resolve()) if path else None
    if getattr(args, "_type_c_require_baseline_sources", None) is not None:
        policy["type_c_require_baseline_sources"] = bool(args._type_c_require_baseline_sources)
    if getattr(args, "early_finish", "allow") != "allow":
        policy["early_finish"] = args.early_finish
    if getattr(args, "max_platform_waits", 1) != 1:
        policy["max_platform_waits"] = int(args.max_platform_waits)
    if float(getattr(args, "platform_wait_min_remaining_sec", 600.0)) != 600.0:
        policy["platform_wait_min_remaining_sec"] = float(args.platform_wait_min_remaining_sec)
    if getattr(args, "platform_wait_max_timeout_sec", None) is not None:
        policy["platform_wait_max_timeout_sec"] = float(args.platform_wait_max_timeout_sec)
    if subagent_route is not None:
        policy["subagent_upstream"] = subagent_route["upstream"]
        policy["subagent_gateway_env"] = (
            str(subagent_route["gateway_env"].resolve())
            if subagent_route.get("gateway_env") is not None
            else None
        )
        policy["subagent_auth_header"] = subagent_route["auth_header"]
        policy["subagent_api_style"] = subagent_route["api_style"]
        policy["subagent_max_cost_usd"] = subagent_route["max_cost_usd"]
    eff_pr = _effective_pool_routing(args)
    if eff_pr is not None:
        policy["pool_routing"] = eff_pr
    if getattr(args, "_handoff", None):
        policy["solver_handoff"] = args.solver_handoff
    return redact_policy_for_output(policy)


def frozen_policy(
    args,
    private,
    *,
    resume,
    resolved_vision,
    resolved_skills=(),
    subagent_model=None,
    subagent_thinking=None,
    extensions=(),
    subagent_route=None,
    controls=None,
):
    policy = build_launch_policy(
        args,
        resolved_vision=resolved_vision,
        resolved_skills=resolved_skills,
        subagent_model=subagent_model,
        subagent_thinking=subagent_thinking,
        extensions=extensions,
        subagent_route=subagent_route,
        controls=controls,
    )
    receipt = private / "LAUNCH_POLICY.json"
    if resume:
        frozen_lp = read_object(receipt, "frozen launch policy")
        if (
            isinstance(frozen_lp, dict)
            and isinstance(frozen_lp.get("subagent_auth_fallback"), dict)
            and "pool_routing" not in frozen_lp
            and isinstance(subagent_route, dict)
            and not subagent_route.get("pool_routing_role")
        ):
            subagent_route["legacy_auth_fallback"] = dict(frozen_lp["subagent_auth_fallback"])
        _compare_resume_launch_policy(frozen_lp, policy)
    else:
        write_object(receipt, policy)
    return policy
