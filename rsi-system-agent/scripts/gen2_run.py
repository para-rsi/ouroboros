#!/usr/bin/env python3
"""Run the Gen 2 Docker Pi arm with GPU16-only judging and platform state."""

import argparse
from contextlib import ExitStack, suppress
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from threading import Event
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.host_handoff import SITES
from integrations.gen2_ops import (
    kaggle_runtime as _kaggle_runtime,
    launch_memory,
    run_policy as _run_policy,
    run_preflight as _run_preflight,
    run_routing as _run_routing,
    workspace_restore,
)
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.control_plane import gpu16_only, private_file, thin_box_sockets
from integrations.gen2_ops.kaggle_bridge import KaggleBridge
from integrations.gen2_ops.kaggle_task import KaggleTask, load_contract
from integrations.gen2_ops.public_asset import PublicAssetVerifier
from integrations.gen2_ops.research_tools import PaperSearch, WebFetch
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_thin.assets import AssetDelivery, Assets, record_public_asset
from integrations.gen2_thin.batch_llm import BatchLLM, DEFAULT_BATCH_LLM
from integrations.gen2_thin.boundary import DISK4, LOCAL, STATE, private_directory, run_paths, writer
from integrations.gen2_thin.box import IMAGE_PROFILES, Docker, Limits
from integrations.gen2_thin.context import context_command
from integrations.gen2_thin.deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MIN_REMAINING_SEC,
    DEFAULT_WEB_RESEARCH_BIN,
    DR_PROVIDERS,
    LIVE_DEFAULT_DR_PROVIDER,
    LIVE_DEFAULT_MAX_DR_PER_RUN,
    DeepResearchManager,
    DisabledDRAdapter,
    ensure_dr_dir,
    resolve_dr_providers,
)
from integrations.gen2_thin.egress_gate import DEFAULT_DIRECT_DOMAINS, EgressGate, parse_proxy_url
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.executor import (
    ENDPOINT,
    PI_EXTENSIONS_DIR,
    SUBAGENT_EXTENSION,
    THINKING_LEVELS,
    pi_extensions_sha256,
)
from integrations.gen2_thin.gpu_runner import is_shared_disk_path
from integrations.gen2_thin.inbox import append_note, ensure_inbox_dir
from integrations.gen2_thin.model_relay import ModelRelay, serve
from integrations.gen2_thin.platform import Submissions, closeout_platform, kaggle_platform
from integrations.gen2_thin.profile import (
    ALLOWED_ALT_WORKER_MODELS,
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_L1_MAX_CALLS,
    DEFAULT_MAX_CONCURRENT_SUBAGENTS,
    GPU_BORROW_MODES,
    SCHEMA_VERSION as PROFILE_SCHEMA_VERSION,
    load_profile,
    validate_dev_brief_next_path,
)
from integrations.gen2_thin.progress import list_runs, resolve_run_dir, watch_run
from integrations.gen2_thin.quota_routing import (
    DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    ROUTE_MODES,
)
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import EARLY_FINISH_MODES, Host, HostSocket
from integrations.gen2_thin.snapshot import create_host_snapshot, snapshot_env
from integrations.gen2_thin.telemetry_export import default_telemetry_dir

# Thin compatibility re-exports from extracted gen2_ops modules (Plan 4A)
from integrations.gen2_ops.kaggle_runtime import (  # noqa: F401
    DEFAULT_KAGGLE_POOL_PATH,
    _NTL_LEGACY_SUBMISSION_REASON, _NTL_LEGACY_WRITE_RULE, _RULES_WRITE_BAN_PATTERNS,
    _apply_account_order_to_task_dict, _bind_submission_pool, _contract_forbids_platform_submission,
    _enforce_kaggle_greenfield_seed, _extract_mapping_or_attr, _frozen_seed_is_isolated,
    _handoff_mounts, _is_published_tree_next_path, _kaggle_runtime_mounts, _load_solver_handoff,
    _memory_handoff, _memory_mounts, _normalize_judge_config_for_resume, _pool_rules,
    _resolve_kaggle_readonly_mounts, _resolve_memory, _resolve_type_c_require_baseline_sources,
    _resolve_verified_t0_lb, _submission_pool, _uses_ntl_online_test_pool,
    _validate_public_mount_paths, _validate_resume_type_c_ruler, _without_ntl_legacy_write_rule,
    check_resume_ruler, judge_job, platform_consumer_join_timeout, public_mounts,
    reconcile_platform, seed_work,
)
from integrations.gen2_ops.run_routing import (  # noqa: F401
    BoundedWebSearch, DEFAULT_CORE_SKILLS, DEFAULT_CORE_SKILLS_1_0, DEFAULT_CORE_SKILLS_2_0,
    DEFAULT_DISCUSSIONS_2026_SQLITE, DEFAULT_GOAL_PATH, DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV,
    DEFAULT_PRIOR_ART_DIR, DEFAULT_SKILLS_1_0_DIR, DEFAULT_SKILLS_2_0_DIR, DEFAULT_SKILLS_2_0_ROOT,
    DEFAULT_SKILLS_DIR, DEFAULT_SUBAGENT_GATEWAY_PRICING, DEFAULT_SUBAGENT_MAX_COST_USD,
    KAGGLE_DEFAULT_ALT_WORKER_MODEL, SUBAGENT_API_STYLES, _build_personal_transport, _build_pi,
    _director, _effective_pool_routing, _enforce_locked_alt_worker_cfg,
    _load_or_create_alt_worker_state, _prior_art_mounts, _prior_notes_dir, _skills_runtime_assets,
    _validate_alt_worker_max_calls, _validate_alt_worker_model_disjoint, _zero_rate_pricing,
    budget_route, fixture_budget, gateway, infer_frozen_default_skills_dir, is_using_skills_v2,
    load_goal_text, prepare_hybrid_budget_config, relay_only, resolve_alt_worker_route,
    resolve_effective_default_skills_dir, resolve_runtime_extensions, resolve_skill_paths,
    resolve_subagent_config, resolve_subagent_upstream, resolve_vision, stage_extensions,
    stage_skills,
)
from integrations.gen2_ops.run_policy import (  # noqa: F401
    _apply_final_submission_override, _apply_kaggle_alt_worker_profile_default,
    _apply_profile_budget_caps, _apply_subagent_capacity, _build_platform_policy,
    _compare_resume_launch_policy, _live_network_errors, _parse_submit_accounts_arg,
    _require_live_network, _validate_astra63, _validate_gpu_borrow_max_concurrent_jobs,
    apply_profile_to_args, build_launch_policy, frozen_policy, render_run_opening,
    resolve_launch_controls,
)
from integrations.gen2_ops.run_preflight import (  # noqa: F401
    _DOCKER_NOT_FOUND_RE, _docker_cmd, _finalize_outer_container_cleanup,
    _probe_container_removed, _resolve_gpu_contract, _translate_argv_for_frozen_snapshot,
    _validate_workspace_shared_disk, _verify_container_stopped_and_removed, preflight_only,
    resolve_worker, run_turn0_smoke, setup, verify_worker_image,
)


def run(args):
    gpu16_only()
    stop_event = Event()
    prev_sigterm = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread():
        def _handle_host_sigterm(_signum, _frame):
            stop_event.set()

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_host_sigterm)
        installed_sigterm = True
    try:
        return _run_impl(args, stop_event=stop_event)
    finally:
        if installed_sigterm:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sigterm)


def _run_impl(args, *, stop_event: Event):
    is_cpu_dynamic_borrow = getattr(args, "gpu_borrow_mode", "dedicated") == "cpu_dynamic_borrow"
    pre_gpu = False if is_cpu_dynamic_borrow else bool(args.gpu or args.task == "kaggle" or (args.gpus or 0) > 1 or args.gpu_indices)
    if args.task == "kaggle" and getattr(args, "kaggle_contract", None):
        task = KaggleTask(**load_contract(private_file(args.kaggle_contract)))
        _validate_astra63(args, task)
        _require_live_network(args, task)
        pre_contract = _resolve_gpu_contract(task.gpu_contract, args)
    else:
        pre_contract = _resolve_gpu_contract(None, args)
    run, work, private = run_paths(args.run_dir, args.state_root)
    ledger = GpuLedger()
    args.worker = _run_preflight.resolve_worker(args.worker, contract=pre_contract, gpu=pre_gpu, ledger=ledger)
    image_name = args.image or IMAGE_PROFILES[args.image_profile]
    docker = Docker(
        image_name, cli_source=(getattr(args, "_handoff", None) or {}).get("cli"),
        ssh=() if args.worker == "gpu16" else SITES[args.worker].ssh,
        python_env=args.python_env,
        image_profile=args.image_profile,
    )
    expected_manifest = read_object(args.image_manifest, "image manifest") if args.image_manifest else None
    image_id = _run_preflight.verify_worker_image(docker, expected_manifest, worker=args.worker)
    gpu_borrow_mode_early = str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")
    _run_preflight._validate_workspace_shared_disk(run, worker=args.worker, gpu_borrow_mode=gpu_borrow_mode_early)
    with writer(private), ExitStack() as stack:
        state_path = private / "RUN.json"
        existing = read_object(state_path, "thin run") if state_path.exists() else None
        if bool(existing) != args.resume or (existing and existing.get("phase") == "sealed"):
            raise ValueError("run ID is already used or cannot be resumed")
        if existing and (existing["run_path"] != str(run) or existing["host"] != args.worker or existing["image_id"] != image_id):
            raise ValueError("resumed run ownership or image differs")
        (private / "host").mkdir(mode=0o700, exist_ok=True)
        launch_started_at = time.time()
        config, mounts, source, entry, direction, ruler, research_end, submission_end, rules, budget_config, binding = _run_preflight.setup(
            args, run, private, docker, existing=existing)
        memory = _resolve_memory(args, binding)
        if memory.champion:
            source = memory.champion
        if memory.handoff:
            docker.cli_source = Path(memory.handoff["cli"])
        if existing:
            research_end, submission_end = existing["research_end"], existing["submission_end"]
            if _normalize_judge_config_for_resume(config) != _normalize_judge_config_for_resume(
                read_object(private / "JUDGE.json", "judge policy")
            ):
                raise ValueError("resume judge policy differs from the frozen launch")
            if binding is not None and binding.task.type == "type_c":
                _validate_resume_type_c_ruler(existing, binding.t0_dev_score)
        else:
            if run.exists() and any(child.name != "_host_snapshot" for child in run.iterdir()):
                raise ValueError("run output directory already exists")
        if time.time() >= research_end and not existing:
            raise ValueError("research deadline already passed")
        budget_config = _apply_profile_budget_caps(budget_config, args)
        model = budget_config["pricing"]
        if binding and (model["model"] != binding.task.model or model["context_window"] != binding.task.context_window):
            raise ValueError("Kaggle Pi and model budget bindings differ")
        if getattr(args, "model", None) and args.model != model["model"]:
            raise ValueError("CLI --model differs from the frozen contract/budget model")
        subagent_model, subagent_thinking, extra_models, subagent_extensions = resolve_subagent_config(args, budget_config)
        resolved_vision = resolve_vision(args, model, binding, subagent_model=subagent_model)
        if subagent_model or (resolved_vision and model.get("image_tokens_upper", 0) <= 0):
            budget_config = dict(budget_config)
            if subagent_model:
                budget_config["subagent_model"] = subagent_model
            if resolved_vision and model.get("image_tokens_upper", 0) <= 0:
                pricing_copy = dict(model)
                pricing_copy["image_tokens_upper"] = 2048
                budget_config["pricing"] = pricing_copy
                model = pricing_copy
        subagent_route = resolve_subagent_upstream(
            args, budget_config, primary_model=model["model"], subagent_model=subagent_model, run_id=run.name,
        )
        controls = resolve_launch_controls(args, binding=binding)
        asset_rules = controls["automatic_asset_rules"]
        if asset_rules is not None and (binding is None or not is_shared_disk_path(run)):
            raise ValueError("automatic assets require a live Kaggle run on shared disk4")
        sp_ctrl = controls["startpoint"]
        workspace = None
        if binding is not None:
            args._gpu_borrow_exclude = binding.task.gpu_borrow_exclude
            if binding.task.workspace_snapshot is not None:
                args._workspace_snapshot = binding.task.workspace_snapshot
                if not existing:
                    workspace = workspace_restore.resolve(args, binding.task, controls)
            _enforce_kaggle_greenfield_seed(sp_ctrl, binding)
        nr_ctrl = controls["network_research"]
        sub_ctrl = controls["submission"]
        has_search = bool(nr_ctrl["l1_search"]["effective_enabled"])
        has_egress = bool(nr_ctrl["l2_egress"]["enabled"])
        egress_allow_public = bool(nr_ctrl["l2_egress"].get("allow_public", False))
        has_dr = bool(nr_ctrl["l3_dr"]["effective_enabled"])
        has_fetch = bool((nr_ctrl.get("fetch") or {}).get("enabled", False))
        has_paper = bool((nr_ctrl.get("paper") or {}).get("enabled", False))
        public_research_allowed = bool(controls.get("public_research_allowed", False))
        has_platform = bool(binding and sub_ctrl["effective_enabled"])
        if has_platform and _contract_forbids_platform_submission(
            binding.task if binding else None,
            profile=getattr(args, "_profile", None),
            rules_path=getattr(args, "rules", None),
            rules_text=rules,
        ) is not None:
            has_platform = False
        alt_worker_warnings: list[str] = []
        alt_worker_route = resolve_alt_worker_route(controls, run_id=run.name, warnings=alt_worker_warnings)
        if alt_worker_route is not None:
            _validate_alt_worker_model_disjoint(
                alt_worker_route,
                primary_model=model.get("model") if isinstance(model, dict) else None,
                subagent_model=subagent_model,
            )
        if alt_worker_route is None and (controls.get("alt_worker") or {}).get("enabled"):
            controls["alt_worker"] = {
                **controls["alt_worker"],
                "enabled": False,
                "disabled_reason": alt_worker_warnings[0] if alt_worker_warnings else "alt_worker_key_invalid",
            }
            for w in alt_worker_warnings:
                print(f"[WARN] {w}", file=sys.stderr)
        budget_config = prepare_hybrid_budget_config(
            budget_config, subagent_route, alt_worker_route=alt_worker_route,
        )
        frozen_lp = read_object(private / "LAUNCH_POLICY.json", "frozen launch policy") if args.resume else None
        eff_default_skills_dir = _run_routing.resolve_effective_default_skills_dir(args, frozen_lp)
        eff_goal_path, eff_prior_art_dir = _run_routing._skills_runtime_assets(eff_default_skills_dir)
        resolved_skills = _run_routing.resolve_skill_paths(
            [*(args.skill or []), *memory.skills],
            default_skills_dir=eff_default_skills_dir,
            use_default_skills=not args.no_default_skills,
            include_public_research=public_research_allowed,
        )
        using_skills_v2 = _run_routing.is_using_skills_v2(resolved_skills)
        write_gm_memo = False
        goal_text = _run_routing.load_goal_text(using_skills_v2, goal_path=eff_goal_path)
        prior_art_mounts = _run_routing._prior_art_mounts(eff_prior_art_dir, public_research_allowed=public_research_allowed)
        has_prior_art = bool(prior_art_mounts)
        if alt_worker_route is not None and not subagent_extensions and Path(SUBAGENT_EXTENSION).is_file():
            subagent_extensions = (str(Path(SUBAGENT_EXTENSION)),)
        runtime_extensions = _run_routing.resolve_runtime_extensions()
        all_ext_sources = tuple(dict.fromkeys((*runtime_extensions, *subagent_extensions)))

        # Compute deterministic container extension paths and verify resume drift BEFORE mutating disk!
        preview_ext_paths = tuple(
            str(Path(raw).resolve()) if Path(raw).resolve().is_relative_to(_run_routing.DISK4 / "runtimes")
            else f"/inputs/pi-extensions/{Path(raw).name}"
            for raw in all_ext_sources
        )
        if args.resume:
            assert frozen_lp is not None
            if bool(getattr(args, "gpu_borrow_allow_idle_serving", False)):
                if "gpu_borrow_share_scope" not in frozen_lp and bool(frozen_lp.get("gpu_borrow_allow_idle_serving", False)):
                    args._gpu_borrow_share_scope = "idle_serving_only"
                elif "gpu_borrow_share_scope" in frozen_lp:
                    args._gpu_borrow_share_scope = str(frozen_lp["gpu_borrow_share_scope"])
            candidate_policy = build_launch_policy(
                args,
                resolved_vision=resolved_vision,
                resolved_skills=resolved_skills,
                subagent_model=subagent_model,
                subagent_thinking=subagent_thinking,
                extensions=preview_ext_paths,
                subagent_route=subagent_route,
                controls=controls,
            )
            _compare_resume_launch_policy(frozen_lp, candidate_policy)
        if not existing:
            work.mkdir(mode=0o700, parents=True)
            seed_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=private))) if workspace else work
            seed = seed_work(source, seed_dir)
            write_object(private / "JUDGE.json", config)
        driver = _director(args, run)
        staged = (*all_ext_sources, driver) if driver else all_ext_sources
        ext_dir, extensions = stage_extensions(staged, run)
        if driver:
            extensions = extensions[:-1]
        ext_hashes = pi_extensions_sha256(staged)

        policy = frozen_policy(
            args, private, resume=args.resume, resolved_vision=resolved_vision,
            resolved_skills=resolved_skills, subagent_model=subagent_model,
            subagent_thinking=subagent_thinking, extensions=extensions,
            subagent_route=subagent_route, controls=controls,
        )
        public = run / "public-config"
        public.mkdir(mode=0o755, exist_ok=True)
        (public / "inbox").mkdir(mode=0o755, exist_ok=True)
        inbox_dir = ensure_inbox_dir(run)
        mounts["/inputs/gen2"] = public
        mounts["/inputs/gen2/inbox"] = inbox_dir
        if has_dr:
            (public / "dr").mkdir(mode=0o755, exist_ok=True)
            dr_dir = ensure_dr_dir(run)
            mounts["/inputs/gen2/dr"] = dr_dir
        has_dev_brief = False
        if args.dev_brief and memory.summary and existing:
            has_dev_brief = (public / "DEV_BRIEF.md").is_file()
        elif args.dev_brief:
            validated_brief = validate_dev_brief_next_path(args.dev_brief)
            if validated_brief and Path(validated_brief).is_file():
                brief_dest = public / "DEV_BRIEF.md"
                if not brief_dest.exists():
                    shutil.copy2(validated_brief, brief_dest)
                    brief_dest.chmod(0o444)
                has_dev_brief = True
        skills_dir, container_skills = stage_skills(resolved_skills, run)
        if skills_dir is not None:
            mounts["/inputs/skills"] = skills_dir
        mounts.update(prior_art_mounts)
        if ext_dir is not None:
            mounts["/inputs/pi-extensions"] = ext_dir
        pi = _build_pi(
            args, model, resolved_vision=resolved_vision,
            subagent_model=subagent_model, subagent_thinking=subagent_thinking,
            subagent_route=subagent_route, alt_worker_route=alt_worker_route,
            extra_models=extra_models, skills=container_skills, extensions=extensions,
        )
        if pi.context and pi.context["reset_context_tokens"] > pi.context_window:
            raise ValueError("context.reset_context_tokens exceeds Director window")
        if args.auth_mode == "subscription" and pi.api != "openai-responses":
            raise ValueError("subscription routes only the Responses protocol")
        has_tree = bool(sp_ctrl["tree_enabled"] and args.tree and
                        (memory.summary and existing or Path(args.tree).is_file()))
        prior_notes = None if memory.summary else _prior_notes_dir(Path(args.tree) if has_tree else None)
        if prior_notes is not None:
            (public / "prior-notes").mkdir(mode=0o755, exist_ok=True)
            mounts["/inputs/gen2/prior-notes"] = prior_notes
        mounts.update(_handoff_mounts(args, mounts))
        if not existing:
            _memory_mounts(memory, mounts, run, private, docker)
        mounts.update(memory.frozen_mounts(run, resume=bool(existing)))
        has_assets = controls["asset_enabled"]
        has_gpu_borrow = bool(args.mode == "live" and not args.dry_run)
        gpu_borrow_mode = str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")
        gpu_borrow_allow_idle = bool(getattr(args, "gpu_borrow_allow_idle_serving", False))
        gpu_borrow_max_conc = _validate_gpu_borrow_max_concurrent_jobs(
            getattr(args, "gpu_borrow_max_concurrent_jobs", 1)
        )
        alt_worker_info = (
            (alt_worker_route["name"], alt_worker_route["model"], alt_worker_route["max_calls_per_run"])
            if alt_worker_route is not None
            else None
        )
        eval_needs_oof = bool(binding is not None and binding.task.type in ("csv", "type_c"))
        eval_needs_test_pred = bool(binding is not None and binding.task.type in ("csv", "type_c"))
        allow_test_account_final_cfg = bool((config.get("platform") or {}).get("allow_test_account_final", False))
        opening_accounts = list(sub_ctrl["accounts"]) if has_platform else []
        platform_policy = _build_platform_policy(
            has_platform=has_platform,
            task=binding.task if binding else None,
            account_order=opening_accounts,
            allow_test_account_final=allow_test_account_final_cfg,
            research_end=research_end,
            submission_end=submission_end,
        )
        if not existing:
            if has_tree:
                shutil.copy2(args.tree, public / "TREE.md")
                (public / "TREE.md").chmod(0o444)
            memory.stage(public)
            pi.configure(
                public,
                render_run_opening(
                    rules=rules, deadline=research_end, has_tree=has_tree,
                    handoff=getattr(args, "_handoff", None),
                    has_prior_notes=prior_notes is not None,
                    has_platform=has_platform, artifact=seed, entry=entry,
                    has_gm_memo=write_gm_memo, has_dev_brief=has_dev_brief,
                    subagent_info=(args.subagent_name, subagent_model) if (subagent_model and subagent_extensions) else None,
                    has_async_runtime=bool(runtime_extensions),
                    early_finish=args.early_finish,
                    has_search=has_search,
                    has_fetch=has_fetch,
                    has_paper=has_paper,
                    has_assets=has_assets,
                    automatic_assets=asset_rules is not None,
                    remote_assets=bool(asset_rules and asset_rules["allow_remote_fetch"]),
                    has_batch_llm=controls["batch_llm"]["enabled"],
                    has_prior_art=has_prior_art,
                    has_dr=has_dr,
                    dr_providers=nr_ctrl["l3_dr"]["allowed_providers"],
                    dr_default_provider=nr_ctrl["l3_dr"]["default_provider"],
                    dr_allow_follow_up=nr_ctrl["l3_dr"]["allow_follow_up"],
                    has_egress=has_egress,
                    egress_allow_public=egress_allow_public,
                    goal_text=goal_text,
                    alt_worker_info=alt_worker_info,
                    has_gpu_borrow=has_gpu_borrow,
                    gpu_borrow_mode=gpu_borrow_mode,
                    gpu_borrow_allow_idle_serving=gpu_borrow_allow_idle,
                    gpu_borrow_max_concurrent_jobs=gpu_borrow_max_conc,
                    eval_needs_oof=eval_needs_oof,
                    eval_needs_test_pred=eval_needs_test_pred,
                    platform_policy=platform_policy,
                    type_c=binding.task.type_c if binding else None,
                    task_round_id=binding.task.round_id if binding else None,
                    restored=bool(workspace), started_at=launch_started_at,
                ) + memory.opening(),
                write_gm_memo=write_gm_memo,
                goal_text=goal_text,
                rules_summary=rules,
            )
        session = existing["session_id"] if existing else str(uuid4())
        sockets = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="gen2-thin-", dir="/tmp")))
        stages = [(stage, limit, (lambda row, _, stage=stage:
                   [sys.executable, "-B", str(Path(__file__)), "--judge-job", str(private), row["id"], stage]))
                  for stage, limit in (("score", args.score_timeout), ("delivery", args.delivery_timeout))]
        snapshot_meta = None
        if os.environ.get("GEN2_FROZEN_SNAPSHOT_META"):
            try:
                snapshot_meta = json.loads(os.environ["GEN2_FROZEN_SNAPSHOT_META"])
            except ValueError:
                snapshot_meta = None
        comp_deadline_utc = args.competition_deadline_utc or (binding.task.submission_deadline if binding else None)
        manifest_doc = {
            "schema": "gen2-run-manifest-v1",
            "run_id": run.name,
            "task": args.task,
            "competition": binding.task.competition if binding else args.task,
            "mode": args.mode,
            "worker": args.worker,
            "image": image_name,
            "image_id": image_id,
            "model": model["model"],
            "thinking_level": args.thinking,
            "subagent_model": subagent_model,
            "subagent_thinking": subagent_thinking,
            "subagent_name": args.subagent_name if subagent_model else None,
            "max_concurrent_subagents": int(getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS) or DEFAULT_MAX_CONCURRENT_SUBAGENTS),
            "subagent_upstream": subagent_route["upstream"] if subagent_route else "inherit",
            "subagent_api": subagent_route["api"] if subagent_route else None,
            "allowed_models": list(pi.configured_models()),
            "extensions": list(extensions),
            "gen2_thin_version": GEN2_THIN_VERSION,
            "early_finish": args.early_finish,
            "quota_limit": args.quota_limit,
            "pi_extensions_sha256": ext_hashes,
            "skills": list(container_skills),
            "skills_v2": using_skills_v2,
            "has_gm_memo": write_gm_memo,
            "has_tree": has_tree,
            "has_dev_brief": has_dev_brief,
            "has_search": has_search,
            "has_fetch": has_fetch,
            "has_paper": has_paper,
            "has_prior_art": has_prior_art,
            "has_dr": has_dr,
            "has_egress": has_egress,
            "egress_allow_public": egress_allow_public,
            "asset_policy": {"enabled": policy["asset_policy"]["enabled"]},
            "alt_worker_enabled": bool(alt_worker_route),
            "alt_worker_model": alt_worker_route["model"] if alt_worker_route else None,
            "alt_worker_max_calls": alt_worker_route["max_calls_per_run"] if alt_worker_route else None,
            "non_terminal_4xx_isolated_routes": ["alt_worker"] if alt_worker_route is not None else [],
            "startpoint_mode": sp_ctrl["mode"],
            "purity_tag": sp_ctrl["purity_tag"],
            "isolate_cache": bool(sp_ctrl["isolate_cache"]),
            "tree_writeback_enabled": bool(sp_ctrl["tree_writeback_enabled"]),
            "excluded_carryover_mounts": list(getattr(args, "_excluded_carryover_mounts", [])),
            "submission_accounts": list(sub_ctrl["accounts"]) if sub_ctrl["effective_enabled"] else [],
            "gpus": args.gpus,
            "gpu_indices": list(args.gpu_indices) if args.gpu_indices else None,
            "gpu_borrow_mode": gpu_borrow_mode,
            "gpu_borrow_allow_idle_serving": gpu_borrow_allow_idle,
            "gpu_borrow_max_concurrent_jobs": gpu_borrow_max_conc,
            "competition_deadline_utc": comp_deadline_utc,
            "host_snapshot": snapshot_meta,
            "created_at": round(time.time(), 3),
        }
        if "workspace_snapshot" in policy:
            manifest_doc["workspace_snapshot"] = policy["workspace_snapshot"]
        if policy.get("pool_routing") is not None:
            manifest_doc["pool_routing"] = policy["pool_routing"]
        if memory.summary:
            manifest_doc.update(memory=args._profile["memory"], memory_summary=memory.summary)
        if memory.summary or driver or "save_assets" in policy["post_run"]:
            manifest_doc["post_run"] = policy["post_run"]
        if driver:
            manifest_doc.update(context=args._context, can_context_reset=True)
        write_object(run / "RUN_MANIFEST.json", manifest_doc)

        host_ref = {"host": None}

        def _vram_sampler():
            h = host_ref["host"]
            if h is None or not h.lease:
                return None
            stats = docker.lease_gpu_stats(h.lease)
            if stats is None:
                return None
            return stats.get("used_mib"), stats.get("total_mib")

        telemetry_cfg = {
            "expose_val_residuals": bool(binding.task.expose_val_residuals) if binding else False,
            "full_test_samples": binding.task.full_test_samples if binding else None,
            "full_test_scale": binding.task.full_test_scale if binding else None,
            "inference_budget_sec": binding.task.inference_budget_sec if binding else None,
            "vram_sampler": _vram_sampler,
        }
        evals = EvalQueue(private / "host", work, ruler, research_end, stages,
                          concurrency=args.eval_concurrency, telemetry_config=telemetry_cfg,
                          submission_end=submission_end, eval_intake_margin=args.eval_intake_margin,
                          companion_stage_seconds=900 if binding and binding.task.type == "type_c" else 0)
        stack.callback(evals.close)
        isolated_clean_seed = bool(getattr(args, "_isolated_clean_seed", False))
        t0_verified_lb = _resolve_verified_t0_lb(binding, isolated_clean_seed=isolated_clean_seed)
        evaluation_anchor = (
            {
                "anchor_kind": "frozen_t0_reference",
                "t0_source_path": str(binding.t0.resolve()),
                "t0_entry": binding.task.t0_entry,
                "t0_dev_score": binding.t0_dev_score,
                "t0_verified_lb": t0_verified_lb,
                "work_startpoint_isolated": isolated_clean_seed,
            }
            if binding is not None
            else None
        )
        t0_dev_score = (
            None
            if isolated_clean_seed
            else (binding.t0_dev_score if binding else None)
        )
        if not existing:
            t0 = evals.artifacts.capture(seed_dir, {"artifact": seed, "entry": entry}, ruler, float("inf"))
            t0.update(
                dev_score=t0_dev_score,
                delivery={"baseline": "clean_greenfield_skeleton" if isolated_clean_seed else "frozen_t0", "prior_delivery": False},
                artifact_role="clean_greenfield_seed" if isolated_clean_seed else "frozen_t0_baseline",
                is_clean_greenfield_seed=isolated_clean_seed,
            )
            if memory.champion:
                launch_memory.bind_champion(t0, memory.summary["delivery"])
                t0_verified_lb = t0["verified_lb"]
            if t0_verified_lb is not None:
                t0["verified_lb"] = t0_verified_lb
            if evaluation_anchor is not None:
                t0["evaluation_anchor"] = evaluation_anchor
            restored = {}
            if workspace:
                restored["scratch"] = str(workspace_restore.restore(workspace, run, docker, image_id))
            write_object(state_path, dict(**restored, run_id=run.name, run_path=str(run), host=args.worker, image_id=image_id,
                                          session_id=session, research_end=research_end, submission_end=submission_end,
                                          direction=direction, box_stopped=True, phase="starting", t0=t0,
                                          evaluation_anchor=evaluation_anchor,
                                          baseline_source=str(source.resolve()),
                                          gen2_thin_version=GEN2_THIN_VERSION,
                                          early_finish=args.early_finish,
                                          quota_limit=args.quota_limit,
                                          pi_extensions_sha256=ext_hashes,
                                          competition_deadline_utc=comp_deadline_utc, host_snapshot=snapshot_meta))
        else:
            t0 = existing["t0"]
            if t0.get("inherited_delivery") and t0["inherited_delivery"] != memory.summary.get("delivery"):
                raise ValueError("inherited delivery differs from frozen policy")
            if evaluation_anchor is not None:
                t0 = {**t0, "evaluation_anchor": evaluation_anchor, "is_clean_greenfield_seed": isolated_clean_seed}
            if t0.get("dev_score") is None and t0_dev_score is not None:
                t0 = {**t0, "dev_score": t0_dev_score}
            if t0.get("verified_lb") is None and t0_verified_lb is not None:
                t0 = {**t0, "verified_lb": t0_verified_lb}
        bridge = None
        platform = None
        asset_delivery = asset_verifier = None
        if asset_rules is not None:
            asset_delivery = AssetDelivery(run, private, asset_rules, research_end)
        allow_test_account_final = False
        sub_ban_reason = _contract_forbids_platform_submission(
            binding.task if binding else None,
            profile=getattr(args, "_profile", None),
            rules_path=getattr(args, "rules", None),
            rules_text=rules,
        )
        if sub_ban_reason is not None and (sub_ctrl["effective_enabled"] or getattr(args, "enable_platform", False)):
            raise ValueError(f"platform_submissions_disabled_by_contract: {sub_ban_reason}")
        ordered_accounts = list(sub_ctrl["accounts"]) if (sub_ctrl["effective_enabled"] and sub_ban_reason is None) else []
        allow_main_ack = bool(sub_ctrl.get("allow_main_account_explicit_ack", False))
        locked_main = str((config.get("platform") or {}).get("locked_main_account") or "zhitaoz").strip().lower()
        if binding and sub_ctrl["effective_enabled"] and sub_ban_reason is None:
            platform = kaggle_platform(
                private,
                config["platform"],
                allow_main_account_explicit_ack=allow_main_ack,
                asset_delivery=asset_delivery,
            )
            for acct in (ordered_accounts or [binding.task.accounts.selected_account]):
                platform.resolved_owner(acct)
                platform.preflight(acct)
            allow_test_account_final = bool(config["platform"].get("allow_test_account_final", False))
            bridge = KaggleBridge(
                private, binding, platform,
                approvals=config["platform"].get("approvals"),
                account_state=private_directory(args.state_root / "_kaggle-accounts"),
                allow_test_account_final=allow_test_account_final,
                research_end=research_end,
                submission_end=submission_end,
            )
        submissions = Submissions(
            private,
            evals,
            research_end,
            submission_end,
            bridge=bridge,
            fixture=args.dry_run,
            tree=controls["effective_tree_writeback"],
            run_dir=run,
            platform_policy=platform_policy,
            account_order=ordered_accounts or None,
            allow_main_account_explicit_ack=allow_main_ack,
            locked_main_account=locked_main,
        )
        alt_worker_state_path = None
        alt_worker_token = None
        if alt_worker_route is not None:
            alt_worker_state_path, alt_worker_token = _load_or_create_alt_worker_state(private)
        budget, transport, subscription, fallback, model_gateways = _run_routing.budget_route(
            args, run.name, research_end, budget_config, fixture=None,
            subagent_route=subagent_route, alt_worker_route=alt_worker_route,
            alt_worker_token=alt_worker_token,
            warnings=alt_worker_warnings,
        )
        if asset_delivery is not None:
            task = binding.task
            acct = task.accounts.selected_account
            type_c = task.type_c or {}
            visibility = None
            plat_cfg = config.get("platform", {})
            if (task.type == "type_c" and task.accounts.accounts.get(acct) == "test" and acct != locked_main
                    and all(plat_cfg.get(key) for key in ("platform_python", "accounts_file"))):
                reader = platform or kaggle_platform(private, plat_cfg, allowed_accounts=[acct])
                visibility = lambda account, kind, ref, timeout: reader.asset_visibility(
                    task.competition, account, kind, ref, timeout)
            asset_verifier = PublicAssetVerifier(
                policy["assets"], asset_rules, competition=task.competition, mounts=mounts,
                approved_sources=type_c.get("approved_sources"), account=acct, visibility=visibility,
                python=Path(task.env_root) / "bin/python", forbid_patterns=type_c.get("forbid_patterns") or (),
            )
            stack.callback(asset_verifier.close)
        assets = Assets(private, args.worker, policy["assets"], enabled=has_assets,
                        delivery=asset_delivery, verifier=asset_verifier)
        for asset_id in policy.get("preload_assets", ()) if has_assets else ():
            assets.request(asset_id)
        search = (
            _run_routing.BoundedWebSearch(
                nr_ctrl["l1_search"]["search_env_file"],
                max_calls_per_run=nr_ctrl["l1_search"]["max_calls_per_run"],
            ).search
            if has_search
            else None
        )
        research_audit_log = private / "research-audit.jsonl"
        platform_cfg = config.get("platform") if isinstance(config.get("platform"), dict) else {}
        kaggle_accounts_file = platform_cfg.get("accounts_file") or None
        kaggle_main_accounts = {locked_main}
        if binding is not None and getattr(binding.task, "accounts", None) is not None:
            for acct_name, acct_role in (getattr(binding.task.accounts, "accounts", None) or {}).items():
                if str(acct_role or "").strip().lower() == "main":
                    kaggle_main_accounts.add(str(acct_name).strip().lower())
        web_fetch = (
            WebFetch(
                max_bytes=int((nr_ctrl.get("fetch") or {}).get("max_bytes", 2 * 1024 * 1024)),
                timeout=float((nr_ctrl.get("fetch") or {}).get("timeout_sec", 25.0)),
                audit_log=research_audit_log,
                kaggle_pool_path=_kaggle_runtime.DEFAULT_KAGGLE_POOL_PATH if args.mode == "live" else None,
                kaggle_accounts_file=kaggle_accounts_file if args.mode == "live" else None,
                kaggle_main_accounts=kaggle_main_accounts if args.mode == "live" else None,
            )
            if has_fetch
            else None
        )
        if web_fetch is not None:
            stack.callback(web_fetch.close)
        fetch_handler = web_fetch.fetch if web_fetch is not None else None
        paper_handler = (
            PaperSearch(
                timeout=float((nr_ctrl.get("paper") or {}).get("timeout_sec", 25.0)),
                audit_log=research_audit_log,
            ).search
            if has_paper
            else None
        )
        if has_dr:
            dr_manager = DeepResearchManager(
                run,
                private,
                live=(args.mode == "live"),
                web_research_bin=args.web_research_bin,
                max_per_run=nr_ctrl["l3_dr"]["max_per_run"],
                max_per_day=nr_ctrl["l3_dr"]["max_per_day"],
                default_provider=nr_ctrl["l3_dr"]["default_provider"],
                allowed_providers=nr_ctrl["l3_dr"]["allowed_providers"],
                allow_follow_up=nr_ctrl["l3_dr"]["allow_follow_up"],
                daily_ledger_path=args.state_root / "_dr-daily-ledger.json",
                gateway_health_url=nr_ctrl["l3_dr"]["health_url"],
                job_timeout_sec=nr_ctrl["l3_dr"]["timeout_sec"],
                research_end=research_end,
                min_remaining_sec=nr_ctrl["l3_dr"]["min_remaining_sec"],
            )
        else:
            dr_manager = DisabledDRAdapter(run, private, reason="l3_dr_disabled_by_launch_policy")
        stack.callback(dr_manager.close)
        batch_llm = (BatchLLM(run, work, controls["batch_llm"], deadline=research_end)
                     if controls["batch_llm"]["enabled"] else None)
        host = Host(run, private, evals, submissions, assets, research_end, direction,
                    is_research_line=controls["is_research_line"], batch_llm=batch_llm,
                    live=args.mode == "live", search=search, fetch=fetch_handler, paper=paper_handler,
                    budget=budget, submission_end=submission_end,
                    dr=dr_manager, competition_deadline_utc=comp_deadline_utc, host_snapshot=snapshot_meta,
                    early_finish=args.early_finish,
                    gpu_borrow_mode=gpu_borrow_mode,
                    gpu_borrow_allow_idle_serving=gpu_borrow_allow_idle,
                    gpu_borrow_max_concurrent_jobs=gpu_borrow_max_conc,
                    platform_policy=platform_policy,
                    max_platform_waits=int(getattr(args, "max_platform_waits", 1)),
                    platform_wait_min_remaining_sec=float(getattr(args, "platform_wait_min_remaining_sec", 600.0)),
                    platform_wait_max_timeout_sec=getattr(args, "platform_wait_max_timeout_sec", None))
        if policy.get("gpu_borrow_exclude"):
            host.gpu_runner.run_exclusions = tuple(policy["gpu_borrow_exclude"])
        host.gpu_runner.configure_runtime(
            enabled=has_gpu_borrow,
            default_allow_idle_serving=gpu_borrow_allow_idle,
            min_free_gib=float(args.min_free_gib) if is_cpu_dynamic_borrow else None,
            legacy_idle_serving_only=(policy.get("gpu_borrow_share_scope") == "idle_serving_only"),
            max_concurrent_jobs=gpu_borrow_max_conc,
            image=image_name,
            image_profile=args.image_profile,
            public_mounts=mounts,
            ledger=ledger,
        )
        stack.callback(host.gpu_runner.close)
        host.task_type = binding.task.type if binding else args.task
        host_ref["host"] = host
        dr_manager.on_error = host.record_tool_error
        dr_manager.on_log = host._append_live_log
        submissions.on_circuit_breaker = host.record_circuit_breaker
        submissions.on_terminal_result = host.notify_platform_terminal
        host.subscription = subscription
        relay_extras = getattr(args, "_relay_pool_extras", None) or {}
        effective_route_state_path = alt_worker_state_path or (private / "route-state.json")
        relay = ModelRelay(sockets / "model.sock", transport, private / "model-relay.jsonl",
                           budget=budget, subscription=subscription, fallback=fallback,
                           endpoint=ENDPOINT[pi.api], session=session,
                           cost_summary_path=run / "COST_SUMMARY.json",
                           model_gateways=model_gateways,
                           telemetry_export_dir=None if args.dry_run else default_telemetry_dir(),
                           run_id=run.name,
                           run_dir=run,
                           route_state_path=effective_route_state_path,
                           quota_cache=relay_extras.get("quota_cache"),
                           director_pool_legs=relay_extras.get("director_pool_legs") or (),
                           director_route_mode=relay_extras.get("director_route_mode"),
                           director_reserve_credits=relay_extras.get("director_reserve_credits"),
                           director_hysteresis_credits=relay_extras.get("director_hysteresis_credits", DEFAULT_PERSONAL_HYSTERESIS_CREDITS),
                           pool_routing_meta=relay_extras.get("pool_routing_meta"))
        host.cost_relay = relay
        for w in alt_worker_warnings:
            host._append_live_log("WARN", w)
        stack.enter_context(serve(HostSocket(sockets / "host.sock", host)))
        stack.enter_context(serve(relay))
        if has_egress:
            egress_cfg = policy["egress"]
            stack.enter_context(serve(EgressGate(
                sockets / "egress.sock",
                egress_cfg.get("allowed_domains") or egress_cfg.get("domains"),
                allow_public=bool(egress_cfg.get("allow_public", False)),
                blocked_domains=egress_cfg.get("blocked_domains", ()),
                direct_domains=egress_cfg.get("direct_domains", DEFAULT_DIRECT_DOMAINS),
                ports=egress_cfg.get("ports", [80, 443]),
                proxy_url=egress_cfg.get("proxy_url"),
                audit_log=private / "egress-audit.jsonl",
                on_error=host.record_tool_error,
            )))
        args.owner_pid = os.getpid()
        args.limits = Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids)
        if is_cpu_dynamic_borrow:
            args.gpu = False
            args.gpus = 0
            args.gpu_indices = None
            args.gpu_index = None
        else:
            args.gpu = args.gpu or bool(binding) or (args.gpus or 0) > 1 or bool(args.gpu_indices)
        args.final_slots = args.final_slots if args.final_slots is not None else (2 if args.task == "kaggle" else 1)
        contract = _resolve_gpu_contract(binding.task.gpu_contract if binding else None, args)
        resolve_worker(args.worker, contract=contract, gpu=args.gpu, ledger=ledger)
        consumer = submissions.start()
        max_conc_subagents = int(getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS) or DEFAULT_MAX_CONCURRENT_SUBAGENTS)
        director_extra_env = {"GEN2_MAX_CONCURRENT_SUBAGENTS": str(max_conc_subagents)}
        if alt_worker_token:
            director_extra_env["GEN2_ALT_WORKER_TOKEN"] = alt_worker_token
        runner = None
        try:
            with thin_box_sockets(sockets, args.worker) as (worker_sockets, tunnel):
                runner = Runner(host, docker, args.task, pi, worker_sockets, tunnel, args, mounts, ledger=ledger,
                                gpu_contract=contract, stop_event=stop_event, extra_env=director_extra_env)
                result = runner.run(t0)
            closeout = None
            if bridge:
                result, closeout = closeout_platform(
                    host,
                    bridge,
                    submissions,
                    t0,
                    args.task,
                    final_slots=args.final_slots,
                    submission_end=submission_end,
                    allow_test_account_final=allow_test_account_final,
                    stop_event=stop_event,
                    t0_verified_lb=t0.get("verified_lb"),
                )
            summary = {"run": str(run), "private_state": str(private), "session_id": session,
                       "image_id": image_id, "seal": result, "status": host.status()}
            if closeout is not None:
                summary["closeout"] = closeout
            return summary
        finally:
            join_timeout = 10.0 if stop_event.is_set() else platform_consumer_join_timeout(bridge)
            submissions.stopped.set()
            consumer.join(timeout=join_timeout)
            _run_preflight._finalize_outer_container_cleanup(
                docker=docker,
                ledger=ledger,
                state_path=state_path,
                runner=runner,
                host=host,
                run_name=run.name,
                worker_host=args.worker,
                consumer_alive=consumer.is_alive(),
            )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=None,
                        help="Path to declarative gen2-profile/v1 JSON launch profile")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Run full read-only preflight validation and print sanitized JSON (no container/GPU/disk mutations)")
    parser.add_argument("--turn0-smoke", action="store_true",
                        help="With --preflight-only, probe the declared Type C runtime in two disposable CPU containers")
    parser.add_argument("--check-resume-ruler", type=Path, metavar="RUN_DIR",
                        help="Check the frozen evaluation ruler before handing off a resume")
    parser.add_argument("--task", choices=("kaggle",), default=None,
                        help="Target task (required unless supplied by --profile)")
    parser.add_argument("--mode", choices=("live", "replay"), default="replay")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--state-root", type=Path, default=STATE)
    parser.add_argument("--worker", choices=(*SITES, "auto"), default="gpu16")
    parser.add_argument("--image", default=None)
    parser.add_argument("--image-profile", choices=tuple(IMAGE_PROFILES), default="full")
    parser.add_argument("--python-env", type=Path)
    parser.add_argument("--image-manifest", type=Path)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--seal-buffer", type=int, default=600)
    parser.add_argument("--score-timeout", type=int, default=600)
    parser.add_argument("--delivery-timeout", type=int, default=240)
    parser.add_argument("--eval-intake-margin", type=float, default=30.0,
                        help="Seconds before research_end when new eval intake closes (default: 30.0)")
    parser.add_argument("--eval-concurrency", type=int, default=2)
    parser.add_argument("--crash-limit", type=int, default=2)
    parser.add_argument("--early-finish", choices=EARLY_FINISH_MODES, default="allow",
                        help="Session early-finish contract: 'allow' (default) or 'deny' (ignore rsi finish and record finish_anchor)")
    parser.add_argument("--max-platform-waits", type=int, default=1,
                        help="Max in-process platform_wait pauses per run (default: 1)")
    parser.add_argument("--platform-wait-min-remaining", dest="platform_wait_min_remaining_sec", type=float, default=600.0,
                        help="Minimum remaining seconds before research_end required to enter platform_wait (default: 600.0)")
    parser.add_argument("--platform-wait-max-timeout", dest="platform_wait_max_timeout_sec", type=float, default=None,
                        help="Optional per-wait timeout ceiling in seconds for platform_wait")
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--memory-gib", type=int, default=64)
    parser.add_argument("--shm-gib", type=int, default=16)
    parser.add_argument("--pids", type=int, default=1024)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--gpus", type=int, default=None, help="Number of whole GPUs to lease atomically on one host")
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--gpu-indices", default=None, help="Explicit comma-separated GPU indices, e.g. 0,1")
    parser.add_argument("--min-free-gib", type=float, default=16)
    parser.add_argument("--gpu-borrow-mode", choices=GPU_BORROW_MODES, default="dedicated",
                        help="GPU allocation mode: 'dedicated' (whole-GPU lease) or 'cpu_dynamic_borrow' (CPU-only main container + cross-host rsi gpu run)")
    parser.add_argument("--gpu-borrow-allow-idle-serving", action=argparse.BooleanOptionalAction, default=False,
                        help="Default shared-borrow policy for host GpuJobRunner / rsi gpu run (False: Tier 1 empty only; True: wide-tier Tier 2 self_shared + Tier 3 other_shared under all guardrails)")
    parser.add_argument("--gpu-borrow-max-concurrent-jobs", type=int, default=1,
                        help="Maximum concurrent cross-host dynamic GPU borrow jobs in cpu_dynamic_borrow mode (1..8, default: 1)")
    parser.add_argument("--frozen-snapshot", action=argparse.BooleanOptionalAction, default=None,
                        help="Run Host from a frozen read-only code snapshot (default: auto when --seconds >= 1800)")
    parser.add_argument("--competition-deadline-utc", default=None, help="ISO8601 UTC competition deadline for manual final-selection alerts")
    parser.add_argument("--final-slots", type=int, default=None, help="Max distinct artifact final selection slots (default: 2 for kaggle, 1 otherwise)")
    parser.add_argument("--l1-max-calls-per-run", type=int, default=DEFAULT_L1_MAX_CALLS,
                        help="Per-run search calls (0..1000, default: 200)")
    parser.add_argument("--dr-max-per-run", "--max-dr-per-run", dest="max_dr_per_run", type=int, default=LIVE_DEFAULT_MAX_DR_PER_RUN,
                        help="Logical web research jobs per run (0..50, default: 10)")
    parser.add_argument("--dr-default-provider", default=LIVE_DEFAULT_DR_PROVIDER,
                        help=f"Default web research channel ({', '.join(DR_PROVIDERS)}; default: chatgpt_dr)")
    parser.add_argument("--dr-allowed-providers", type=lambda value: [item.strip() for item in value.split(",")],
                        default=DR_PROVIDERS, help="Comma-separated web research channels enabled for the run")
    parser.add_argument("--dr-allow-follow-up", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable retained research conversations and follow-ups")
    parser.add_argument("--dr-max-per-day", "--max-dr-per-day", dest="max_dr_per_day", type=int, default=DEFAULT_MAX_DR_PER_DAY,
                        help="Max logical Deep Research jobs per UTC day across runs (default: 50)")
    parser.add_argument("--dr-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_SEC,
                        help="Hard subprocess timeout in seconds per Deep Research sub-provider (default: 2400.0)")
    parser.add_argument("--dr-min-remaining", type=float, default=DEFAULT_MIN_REMAINING_SEC,
                        help="Minimum seconds before research_end required to start Deep Research (default: 600.0)")
    parser.add_argument("--dr-health-url", default=DEFAULT_GATEWAY_HEALTH_URL,
                        help="Deep Research gateway /health endpoint URL (default: http://127.0.0.1:18795/health)")
    parser.add_argument("--disable-dr", action="store_true",
                        help="Explicitly disable L3 Deep Research (use DisabledDRAdapter without touching /health)")
    parser.add_argument("--web-research-bin", type=Path, default=DEFAULT_WEB_RESEARCH_BIN)
    parser.add_argument("--context-reset", choices=("request", "cancel", "status"))
    parser.add_argument("--request-id")
    parser.add_argument("--note", nargs="+", metavar="RUN_DIR_OR_ID [TEXT]",
                        help="Append a live steering owner note to a running Gen 2 box without restart")
    parser.add_argument("--note-file", type=Path, default=None, help="Read owner note text from a UTF-8 file")
    parser.add_argument("--sender", default="owner", help="Sender label for --note (default: owner)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--auth-mode", choices=("gateway", "subscription"), default="gateway")
    parser.add_argument("--auth-header", choices=("bearer", "x-api-key"), default="bearer")
    parser.add_argument("--gateway-env-file", type=Path)
    parser.add_argument("--fallback-gateway-env", type=Path)
    parser.add_argument("--quota-policy", choices=("pause", "fallback_gateway"), default="pause")
    parser.add_argument("--quota-limit", type=float, default=95,
                        help="Preemptive subscription used-percent brake in (0, 100], or 0 to disable percentage brake (429-only)")
    parser.add_argument("--pi-api", choices=tuple(ENDPOINT))
    parser.add_argument("--model", default=None,
                        help="Optional primary Director model ID verification (defaults to model_budget/contract)")
    parser.add_argument("--thinking", choices=THINKING_LEVELS, default="high",
                        help="Pi reasoning/thinking level (default: high)")
    parser.add_argument("--subagent-model", default=None,
                        help="Optional secondary model ID for Pi's curated subagent extension (e.g. phanrouter-PR-O-6.2-sol)")
    parser.add_argument("--subagent-upstream", choices=("inherit", "gateway", "subscription", "pool_routing"), default="inherit",
                        help="Subagent upstream routing: 'inherit', 'gateway', 'subscription', or 'pool_routing'")
    parser.add_argument("--subagent-route-mode", choices=ROUTE_MODES, default=None,
                        help="Unified 3-pool route_mode for subagent (e.g. personal_then_rsi, personal_then_subscription, subscription_only)")
    parser.add_argument("--personal-reserve-credits", type=int, default=None,
                        help=f"Personal PhanthyCode 8789 credit reserve floor (default: {DEFAULT_PERSONAL_RESERVE_CREDITS})")
    parser.add_argument("--subagent-gateway-env", type=Path, default=None,
                        help="Protected dotenv file (RSI_MODEL_BASE_URL + KAGGLE_PHANROUTER_API_KEY) required when --subagent-upstream gateway")
    parser.add_argument("--subagent-auth-header", choices=("bearer", "x-api-key"), default="bearer",
                        help="Auth header style for --subagent-gateway-env (default: bearer -> Authorization: Bearer)")
    parser.add_argument("--subagent-max-cost-usd", type=float, default=None,
                        help="Optional USD spend cap for gateway-routed subagent API calls")
    parser.add_argument("--subagent-api-style", choices=tuple(SUBAGENT_API_STYLES), default="auto",
                        help="Streaming API style for gateway-routed subagent model (default: auto -> openai-responses)")
    parser.add_argument("--subagent-thinking", choices=THINKING_LEVELS, default=None,
                        help="Thinking level for preconfigured subagent worker (defaults to --thinking)")
    parser.add_argument("--subagent-name", default="sol-worker",
                        help="Preconfigured Pi subagent profile name (default: sol-worker)")
    parser.add_argument("--max-concurrent-subagents", type=int,
                        help=f"Maximum concurrent Pi subagents allowed by async-subagent extension (default: {DEFAULT_MAX_CONCURRENT_SUBAGENTS})")
    parser.add_argument("--no-subagent", action="store_true",
                        help="Disable Pi subagent extension even if model_budget specifies subagent_model")
    parser.add_argument("--alt-worker", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable Director-only heterogeneous advisor alt-worker (default: on in live mode, off in replay/research)")
    parser.add_argument("--enable-alt-worker", action="store_true", default=False,
                        help="Alias for --alt-worker: enable Director-only Phanthy 8789 heterogeneous advisor")
    parser.add_argument("--alt-worker-model", choices=list(ALLOWED_ALT_WORKER_MODELS), default=None,
                        help=f"Controlled Phanthy 8789 model ID for alt-worker (default when enabled: {KAGGLE_DEFAULT_ALT_WORKER_MODEL})")
    parser.add_argument("--alt-worker-max-calls", type=int, default=DEFAULT_ALT_WORKER_MAX_CALLS,
                        help="Hard per-run call cap for alt-worker (1..30, default: 10)")
    parser.add_argument("--alt-worker-key-file", default=DEFAULT_ALT_WORKER_KEY_FILE,
                        help="Path to single-line Phanthy local API key file")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--solver-handoff", help="Digest of an explicit task-local warm handoff")
    parser.add_argument("--skill", type=Path, action="append", default=[])
    parser.add_argument("--no-default-skills", action="store_true",
                        help="Disable auto-loading default rsi-skills-2.0.2 core methodology skills")
    parser.add_argument("--default-skills-dir", type=Path, default=None,
                        help="Override directory for core skills (rsi-skills-2.0.2/skills for new runs, frozen skills dir on --resume)")
    parser.add_argument("--dev-brief", type=Path, default=None,
                        help="Optional read-only DEV_BRIEF.md path to mount at /inputs/gen2/DEV_BRIEF.md")
    parser.add_argument("--asset-auto-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--asset-allow-remote-fetch", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--asset-remote-cache-dir")
    parser.add_argument("--enable-batch-llm", dest="batch_llm_enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--batch-llm-endpoint", dest="batch_llm_endpoint_url", default=DEFAULT_BATCH_LLM["endpoint_url"])
    parser.add_argument("--batch-llm-model", default=DEFAULT_BATCH_LLM["model"])
    parser.add_argument("--batch-llm-key-file", dest="batch_llm_api_key_file", default=DEFAULT_BATCH_LLM["api_key_file"])
    parser.add_argument("--batch-llm-max-requests", dest="batch_llm_max_requests_per_run", type=int,
                        default=DEFAULT_BATCH_LLM["max_requests_per_run"])
    parser.add_argument("--batch-llm-max-tokens", dest="batch_llm_max_tokens_per_run", type=int,
                        default=DEFAULT_BATCH_LLM["max_tokens_per_run"])
    parser.add_argument("--batch-llm-max-cost-usd", type=float, default=DEFAULT_BATCH_LLM["max_cost_usd"])
    parser.add_argument("--preload-asset", action="append", default=[])
    parser.add_argument("--watch", metavar="RUN_DIR_OR_ID")
    parser.add_argument("--no-follow", action="store_true")
    parser.add_argument("--tail", type=int, default=40)
    parser.add_argument("--list-runs", action="store_true")
    parser.add_argument("--model-budget", type=Path)
    parser.add_argument("--egress-policy", type=Path)
    parser.add_argument("--egress-allow-public", action="store_true",
                        help="Enable L2 public egress via 17891 with private/LAN/telemetry fail-closed wall (no static allowlist)")
    parser.add_argument("--egress-proxy-url", default=None,
                        help="Explicit upstream HTTP(S) proxy URL for L2 egress gate (e.g. http://127.0.0.1:17891)")
    parser.add_argument("--asset-policy", type=Path)
    parser.add_argument("--search-env-file", type=Path)
    parser.add_argument("--disable-search", action="store_true", help="Explicitly disable L1 search on a bare live CLI launch")
    parser.add_argument("--disable-egress", action="store_true", help="Explicitly disable L2 egress on a bare live CLI launch")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--tree-writeback", type=Path)
    parser.add_argument("--no-tree-writeback", action="store_true",
                        help="Mount TREE.md read-only without writing back scores (prevents dual-write across parallel runs)")
    parser.add_argument("--kaggle-contract", type=Path)
    parser.add_argument("--platform-config", type=Path)
    parser.add_argument("--enable-platform", action="store_true")
    parser.add_argument("--submit-accounts", default=None,
                        help="Ordered comma-separated Kaggle submission accounts (e.g. maqiancheng93,aodiwang)")
    parser.add_argument("--allow-main-account-explicit-ack", action="store_true",
                        help="Explicitly acknowledge main Kaggle account (zhitaoz) usage when included in submission accounts")
    parser.add_argument("--reconcile-platform", metavar="RUN_ID")
    parser.add_argument("--release-pending-upload", metavar="ITEM_ID",
                        help="With --reconcile-platform RUN_ID, release one unconfirmed pending outbox item ONLY with platform proof of absence and quota_consumed=False")
    parser.add_argument("--relay-socket", type=Path)
    parser.add_argument("--relay-id")
    parser.add_argument("--judge-job", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--record-asset", nargs=5, metavar=("NAME", "KIND", "SOURCE", "LICENSE", "PATH"))
    return parser


def parse_and_validate_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.turn0_smoke and not args.preflight_only:
        parser.error("--turn0-smoke requires --preflight-only")
    if args.release_pending_upload and not args.reconcile_platform:
        parser.error("--release-pending-upload requires --reconcile-platform")
    cli_capacity = args.max_concurrent_subagents
    args._explicit_max_concurrent_subagents = cli_capacity is not None
    if args.solver_handoff and args.profile is None:
        parser.error("--solver-handoff requires --profile")
    if args.profile is not None:
        try:
            raw_profile_doc = json.loads(Path(args.profile).read_text(encoding="utf-8"))
            profile = load_profile(args.profile)
            profile = _apply_kaggle_alt_worker_profile_default(profile, raw_profile_doc)
            apply_profile_to_args(args, profile)
            args._handoff = _load_solver_handoff(args)
            args._explicit_max_concurrent_subagents |= "max_concurrent_subagents" in (raw_profile_doc.get("model_routing") or {})
        except (OSError, ValueError) as exc:
            if args.preflight_only:
                args._profile_load_error = str(exc)
                return parser, args
            parser.error(str(exc))
    try:
        if args.profile is not None and (args.disable_search or args.disable_egress):
            raise ValueError("with --profile, set network_research.l1_search.enabled or l2_egress.enabled to false in the profile")
        if args.disable_search and args.search_env_file is not None:
            raise ValueError("--disable-search conflicts with --search-env-file")
        if args.disable_egress and (args.egress_allow_public or args.egress_policy is not None):
            raise ValueError("--disable-egress conflicts with --egress-allow-public / --egress-policy")
        _validate_alt_worker_max_calls(args.alt_worker_max_calls)
        _validate_gpu_borrow_max_concurrent_jobs(args.gpu_borrow_max_concurrent_jobs)
    except ValueError as exc:
        if args.preflight_only:
            args._profile_load_error = str(exc)
            return parser, args
        parser.error(str(exc))
    if args.gpu_borrow_mode == "cpu_dynamic_borrow":
        if args.mode != "live":
            msg = "dynamic_gpu_borrow_requires_live_mode: --gpu-borrow-mode cpu_dynamic_borrow requires --mode live"
            if args.preflight_only:
                args._profile_load_error = msg
                return parser, args
            parser.error(msg)
        if args.gpu or args.gpu_index is not None or args.gpu_indices or (args.gpus is not None and args.gpus > 0):
            msg = "--gpu-borrow-mode cpu_dynamic_borrow conflicts with --gpu / --gpus > 0 / --gpu-index / --gpu-indices"
            if args.preflight_only:
                args._profile_load_error = msg
                return parser, args
            parser.error(msg)
        args.gpu = False
        args.gpus = 0
        args.gpu_indices = None
        args.gpu_index = None
    else:
        if args.gpu_borrow_max_concurrent_jobs > 1:
            msg = "--gpu-borrow-max-concurrent-jobs > 1 requires --gpu-borrow-mode cpu_dynamic_borrow"
            if args.preflight_only:
                args._profile_load_error = msg
                return parser, args
            parser.error(msg)
        if args.gpu_borrow_allow_idle_serving and args.mode != "live":
            msg = "dynamic_gpu_borrow_requires_live_mode: --gpu-borrow-allow-idle-serving requires --mode live"
            if args.preflight_only:
                args._profile_load_error = msg
                return parser, args
            parser.error(msg)
        if args.gpus is None:
            args.gpus = 1
        if args.gpu_indices is not None and not isinstance(args.gpu_indices, tuple):
            raw_parts = [p.strip() for p in str(args.gpu_indices).split(",") if p.strip()]
            if not raw_parts or not all(p.isdecimal() for p in raw_parts):
                parser.error("--gpu-indices must be a comma-separated list of nonnegative integers")
            args.gpu_indices = tuple(int(p) for p in raw_parts)
            if args.gpus == 1 and len(args.gpu_indices) > 1:
                args.gpus = len(args.gpu_indices)
            elif len(args.gpu_indices) != args.gpus:
                parser.error("--gpu-indices count must match --gpus")
        if args.gpus < 1 or args.gpus > 8:
            parser.error("--gpus must be between 1 and 8")
    if args.egress_proxy_url is not None:
        try:
            parse_proxy_url(args.egress_proxy_url)
        except ValueError as exc:
            if args.preflight_only:
                args._profile_load_error = str(exc)
                return parser, args
            parser.error(str(exc))
    if args.no_tree_writeback:
        args.tree_writeback = None
    if not math.isfinite(args.quota_limit) or not (0 <= args.quota_limit <= 100):
        parser.error("--quota-limit must be 0 (disable percentage brake) or in (0, 100]")
    if args.eval_intake_margin < 0:
        parser.error("--eval-intake-margin must be nonnegative")
    if args.dr_timeout <= 0:
        parser.error("--dr-timeout must be positive")
    if args.dr_min_remaining < 0:
        parser.error("--dr-min-remaining must be nonnegative")
    if args.max_platform_waits < 0:
        parser.error("--max-platform-waits must be nonnegative")
    if args.platform_wait_min_remaining_sec < 60:
        parser.error("--platform-wait-min-remaining must be at least 60")
    if args.platform_wait_max_timeout_sec is not None and args.platform_wait_max_timeout_sec < 60:
        parser.error("--platform-wait-max-timeout must be at least 60")
    if cli_capacity is not None:
        args.max_concurrent_subagents = cli_capacity
    if args.max_concurrent_subagents is None:
        args.max_concurrent_subagents = DEFAULT_MAX_CONCURRENT_SUBAGENTS
    if not 1 <= args.max_concurrent_subagents <= 64:
        parser.error("--max-concurrent-subagents must be an integer between 1 and 64")
    if args.subagent_upstream == "gateway":
        if args.no_subagent:
            parser.error("--subagent-upstream gateway cannot be combined with --no-subagent")
        if args.subagent_gateway_env is None and not getattr(args, "subagent_route_mode", None):
            parser.error("--subagent-upstream gateway requires --subagent-gateway-env")
    elif args.subagent_upstream in ("subscription", "pool_routing"):
        if args.no_subagent:
            parser.error(f"--subagent-upstream {args.subagent_upstream} cannot be combined with --no-subagent")
    else:
        if args.subagent_gateway_env is not None and not getattr(args, "subagent_route_mode", None):
            parser.error("--subagent-gateway-env requires --subagent-upstream gateway")
        if args.subagent_max_cost_usd is not None and not getattr(args, "subagent_route_mode", None):
            parser.error("--subagent-max-cost-usd requires --subagent-upstream gateway")
    if args.subagent_max_cost_usd is not None and (
        not math.isfinite(args.subagent_max_cost_usd) or args.subagent_max_cost_usd <= 0
    ):
        parser.error("--subagent-max-cost-usd must be a positive finite number")
    return parser, args


def main():
    parser, args = parse_and_validate_args()
    os.umask(0o077)
    try:
        if args.context_reset:
            try:
                if not args.run_dir or args.profile:
                    raise ValueError("context action requires --run-dir without --profile")
                print(json.dumps(context_command(args.context_reset, args.run_dir, args.state_root, args.request_id)))
            except (OSError, ValueError) as exc:
                print(json.dumps({"ok": False, "error": str(exc) if isinstance(exc, ValueError) else "run unavailable"}))
                raise SystemExit(1) from None
            return
        if args.check_resume_ruler:
            try:
                use_frozen_snapshot = check_resume_ruler(args.check_resume_ruler, args.state_root)
            except (OSError, TypeError, ValueError, KeyError) as exc:
                detail = str(exc) if type(exc) is ValueError else type(exc).__name__
                print(json.dumps({"ok": False, "error": detail}))
                raise SystemExit(1) from None
            print(json.dumps({"ok": True, "use_frozen_snapshot": use_frozen_snapshot}))
            return
        if args.preflight_only:
            if getattr(args, "_profile_load_error", None):
                out = {
                    "ok": False,
                    "errors": [args._profile_load_error],
                    "warnings": [],
                    "schema_version": PROFILE_SCHEMA_VERSION,
                    "line": None,
                    "purity_tag": None,
                    "resolved_policy": None,
                    "mounted_readonly_files": [],
                    "opening_md_preview": None,
                }
            else:
                out = preflight_only(args)
                if out["ok"] and args.turn0_smoke:
                    try:
                        smoke = run_turn0_smoke(args)
                        out["turn0_smoke"] = smoke
                        if not smoke["ok"]:
                            out["errors"].extend(
                                f"Turn-0 {role}: {error}" for role, receipt in smoke["roles"].items()
                                for error in receipt["errors"]
                            )
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        out["errors"].append(f"Turn-0 smoke failed: {exc}")
                    out["ok"] = not out["errors"]
            print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))
            raise SystemExit(0 if out["ok"] else 1)
        if args.judge_job:
            private, cid, stage = args.judge_job
            judge_job(Path(private), cid, stage)
        elif args.note:
            target = args.note[0]
            if len(args.note) == 2 and args.note_file is None:
                note_text = args.note[1]
            elif len(args.note) == 1 and args.note_file is not None:
                note_text = args.note_file.read_text(encoding="utf-8")
            else:
                raise ValueError("--note expects <run_dir_or_id> \"<text>\" or <run_dir_or_id> --note-file <path>")
            run_dir = resolve_run_dir(target, state_root=args.state_root)
            entry = append_note(run_dir, note_text, sender=args.sender)
            print(json.dumps({"ok": True, "run_dir": str(run_dir), **entry}, indent=2, ensure_ascii=False))
        elif args.list_runs:
            print(json.dumps(list_runs(state_root=args.state_root), indent=2, ensure_ascii=False))
        elif args.watch:
            watch_run(args.watch, state_root=args.state_root, follow=not args.no_follow, tail=args.tail)
        elif args.record_asset:
            gpu16_only()
            name, kind, source, license_id, path = args.record_asset
            print(record_public_asset(private_directory(args.state_root / "_asset-intake"),
                                      name=name, kind=kind, source=source, license_id=license_id, path=path))
        elif args.reconcile_platform:
            print(json.dumps(reconcile_platform(args.reconcile_platform, args), indent=2))
        elif args.relay_socket:
            if not all((args.relay_id, args.model_budget, args.gateway_env_file)) or args.seconds <= 0:
                raise ValueError("relay requires an ID, budget, gateway and positive deadline")
            relay_only(args)
        else:
            if not args.task:
                raise ValueError("run requires --task (or --profile)")
            if not args.run_dir or not 0 < args.seal_buffer < args.seconds or args.crash_limit < 0:
                raise ValueError("run requires an output path and positive research window")
            if args.dry_run:
                raise ValueError("--dry-run fixture mode is retired; use --preflight-only or an explicit live contract")
            use_snapshot = (
                args.frozen_snapshot is True
                or (args.frozen_snapshot is None and args.seconds >= 1800 and not args.dry_run)
            )
            if use_snapshot and os.environ.get("GEN2_FROZEN_SNAPSHOT_ACTIVE") != "1":
                if args.task == "kaggle" and args.mode == "live" and args.kaggle_contract is not None:
                    task = KaggleTask(**load_contract(private_file(args.kaggle_contract)))
                    _validate_astra63(args, task)
                    _require_live_network(args, task)
                run_dir_resolved = Path(args.run_dir).resolve()
                snap_root = run_dir_resolved / "_host_snapshot"
                this_script = Path(__file__).resolve()
                if snap_root.exists() and this_script.is_relative_to(snap_root):
                    # Already executing from inside target _host_snapshot: NEVER delete/overwrite own source!
                    os.environ["GEN2_FROZEN_SNAPSHOT_ACTIVE"] = "1"
                    meta_file = snap_root / "SNAPSHOT_META.json"
                    if meta_file.is_file() and not os.environ.get("GEN2_FROZEN_SNAPSHOT_META"):
                        os.environ["GEN2_FROZEN_SNAPSHOT_META"] = meta_file.read_text(encoding="utf-8")
                elif args.resume and (snap_root / "scripts/gen2_run.py").is_file():
                    # Resume directly from the original frozen snapshot without overwriting it.
                    if args.task != "kaggle" or check_resume_ruler(run_dir_resolved, args.state_root):
                        meta_file = snap_root / "SNAPSHOT_META.json"
                        meta = (
                            json.loads(meta_file.read_text(encoding="utf-8"))
                            if meta_file.is_file()
                            else {"snapshot_path": str(snap_root), "reused_existing_snapshot": True}
                        )
                        env = snapshot_env(snap_root, meta)
                        snap_script = snap_root / "scripts/gen2_run.py"
                        forwarded_argv = _translate_argv_for_frozen_snapshot(sys.argv[1:], snap_script)
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os.execve(sys.executable, [sys.executable, "-B", str(snap_script), *forwarded_argv], env)
                else:
                    meta = create_host_snapshot(REPO, args.run_dir)
                    snap_dir = Path(meta["snapshot_path"])
                    env = snapshot_env(snap_dir, meta)
                    snap_script = snap_dir / "scripts/gen2_run.py"
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os.execve(sys.executable, [sys.executable, "-B", str(snap_script), *sys.argv[1:]], env)
            print(json.dumps(run(args), indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        # Never print a provider body, account file, or subprocess command containing credentials.
        from integrations.gen2_ops.kaggle_bridge import PlatformRejected
        from integrations.gen2_thin.eval_queue import DELIVERY_DIAGNOSTIC_PREFIX, parse_public_delivery_diagnostic

        is_delivery_job = bool(
            locals().get("args") is not None
            and getattr(args, "judge_job", None)
            and len(args.judge_job) == 3
            and args.judge_job[2] == "delivery"
        )
        if is_delivery_job:
            if isinstance(error, PlatformRejected):
                safe_diag = parse_public_delivery_diagnostic(getattr(error, "public_detail", None) or str(error))
                parser.exit(1, f"{DELIVERY_DIAGNOSTIC_PREFIX}{safe_diag or 'delivery_rejected'}\nGen2 failed: {error}\n")
            parser.exit(1, f"{DELIVERY_DIAGNOSTIC_PREFIX}delivery_rejected\nGen2 failed: {type(error).__name__}\n")
        if isinstance(error, PlatformRejected):
            parser.exit(1, f"Gen2 failed: {error}\n")
        parser.exit(1, f"Gen2 failed: {error if type(error) is ValueError else type(error).__name__}\n")


if __name__ == "__main__":
    main()
