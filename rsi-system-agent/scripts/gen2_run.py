#!/usr/bin/env python3
"""Run the Gen 2 Docker Pi arm with GPU16-only judging and platform state."""

from contextlib import ExitStack
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import argparse

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.cluster_probe import COCKPIT
from gen2_harness.contracts import copy_artifact, stored_path
from gen2_harness.host_handoff import (
    SITES,
    choose_worker_site,
    cockpit_probe,
    site_matches_gpu_contract,
    site_probe,
)
from gen2_harness.resources import ResourceLimits
from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.control_plane import auth_preflight, gpu16_only, private_file
from integrations.gen2_ops.gpu_ledger import GpuContract, GpuLedger
from integrations.gen2_ops.kaggle_bridge import KaggleBridge
from integrations.gen2_ops.kaggle_task import KaggleTask, load_contract
from integrations.gen2_ops.research_tools import WebSearch
from integrations.gen2_ops.subscription_auth import Subscription, TokenStore, TOKEN_STORE
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin.assets import Assets, record_public_asset
from integrations.gen2_thin.boundary import DISK4, STATE, disjoint, local_private, private_directory, run_paths, writer
from integrations.gen2_thin.board import board_summary, publish_board, write_late_scores
from integrations.gen2_thin.box import DEFAULT_IMAGE, IMAGE_PROFILES, Docker, Limits
from integrations.gen2_thin.deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MAX_DR_PER_RUN,
    DEFAULT_MIN_REMAINING_SEC,
    DEFAULT_WEB_RESEARCH_BIN,
    DeepResearchManager,
    ensure_dr_dir,
)
from integrations.gen2_thin.egress_gate import DEFAULT_DIRECT_DOMAINS, EgressGate
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.executor import (
    DEFAULT_RUNTIME_EXTENSIONS,
    ENDPOINT,
    SUBAGENT_EXTENSION,
    THINKING_LEVELS,
    Pi,
    is_vision_capable_model,
    opening,
    pi_extensions_sha256,
)
from integrations.gen2_thin.inbox import append_note, ensure_inbox_dir
from integrations.gen2_thin.model_budget import Pricing, decimal, default_accepted_upstream_models
from integrations.gen2_thin.model_relay import (
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    RequestBudget,
    SocketTransport,
    serve,
)
from integrations.gen2_thin.telemetry_export import default_telemetry_dir
from integrations.gen2_thin.platform import Submissions, check_deployment_parity, closeout_platform, kaggle_platform
from integrations.gen2_thin.progress import list_runs, resolve_run_dir, watch_run
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import EARLY_FINISH_MODES, Host, HostSocket
from integrations.gen2_thin.snapshot import create_host_snapshot, snapshot_env
from integrations.gen2_thin import traffic
from scripts.gen2_cluster_supervisor import thin_box_sockets


def gateway(path, header):
    route = auth_preflight("gateway", path, header=header)
    return GatewayTransport(route.origin, route.key, route.header)


def judge_job(private, cid, stage):
    gpu16_only()
    private_directory(private)
    row = read_object(private / "host/eval" / f"{identifier(cid)}.json", "eval job")
    config = read_object(private / "JUDGE.json", "judge job policy")
    artifact = stored_path(private / "host", cid, row["identity"])
    if config["task"] == "traffic":
        result = traffic.judge_job(config, row, artifact, stage, private)
    else:
        task = KaggleTask(**config["kaggle"])
        binding = task.binding(validate_private=private_directory)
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
            binding.schema.check(private / "host" / row["test_pred"], development=False, submission=True)
            result = {"delivery_ready": True, "csv_schema_passed": True}
        else:
            check_deployment_parity(binding)
            platform = kaggle_platform(private, config["platform"])
            platform.stage({"id": cid, "artifact_path": str(artifact), "artifact_sha": row["identity"]["sha256"],
                            "account": task.accounts.selected_account, "filename": task.submission_filename,
                            "competition": task.competition}, binding)
            result = {"delivery_ready": True, "type_c_static_and_staged_smoke": True}
    print(json.dumps(result, allow_nan=False))


def fixtures(stack, work):
    from scripts.gen2_native_precheck import fake_gateway, traffic_fixture

    traffic_fixture(work, stream=False)
    bash = """
set -euo pipefail
printf 'Traffic fixture evaluation\n' > NOTES.md
j=$(rsi eval submit --artifact candidate --entry replay.py)
id=$(jq -r .eval_id <<< "$j")
rsi eval status "$id"
rsi eval submit --artifact candidate --entry replay.py | jq -e '.deduplicated'
rsi asset search whisper | jq -e '.matches > 0'
rsi help --reason 'local fixture request' | jq -e '.state == "open"'
rsi status | jq -e '.notes.exists'
rsi eval wait "$id" | jq -e '.state == "scored" and .delivery.blackout_rows_checked > 0 and .delivery.probe_ok == true'
rsi submit --candidate "$id" --kind mid | jq -e '.job_id'
rsi finish --reason 'local fixture completed' | jq -e '.finish_requested == true'
"""
    folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="gen2-mock-", dir="/tmp"))
    raw = Path(folder) / "mock.sock"
    stack.enter_context(fake_gateway(raw, steps=[("bash", {"command": bash, "timeout": 180})],
                                     terminal_text="Traffic fixture completed"))
    return SocketTransport(raw)


def fixture_budget():
    return {"max_requests": 12, "max_cost_usd": "1", "account": "local-probe",
            "account_max_cost_usd": "8", "max_in_flight": 2, "account_max_in_flight": 2,
            "pricing": {"model": "gen2-fixture", "context_window": 32000, "max_output_tokens": 2048,
                        "input_per_million": "2", "output_per_million": "10"}}


def public_mounts(inputs, run, private, box):
    mounts = {}
    for target, source in inputs.items():
        identifier(target)
        path = Path(source).resolve(strict=True)
        disjoint(run, private, path)
        if not path.is_relative_to(DISK4) or path == DISK4:
            raise ValueError("Kaggle inputs must name individual frozen public disk4 resources")
        if {"grader", "truth", "private", "host", "kaggle-outbox"} & set(path.parts):
            raise ValueError("a private path cannot be a public mount")
        if box.read(("test", "-e", str(path))).returncode:
            raise ValueError("public input is inaccessible on the selected worker")
        mounts["/inputs/" + target] = path
    return mounts


def setup(args, run, private, box):
    now = time.time()
    config = {"task": args.task}
    if args.task == "traffic":
        if args.mode == "live":
            raise ValueError("Traffic requires replay mode")
        case = args.judge_case.resolve(strict=True)
        disjoint(case, run, private)
        lock, source, _ = traffic.contract(case)
        deadline = now + args.seconds
        research_end, submission_end = deadline - args.seal_buffer, deadline
        t0, entry = source.t0_artifact, source.t0_entry
        rules = traffic.task_briefing(case)
        dev = case / "development/data"
        if args.worker != "gpu16":
            if not args.traffic_dev_public or not args.traffic_dev_public.resolve().is_relative_to(DISK4):
                raise ValueError("remote Traffic requires the frozen shared public development view")
            dev = args.traffic_dev_public.resolve()
        mounts = {"/development": dev}
        limits = ResourceLimits(memory_gib=args.memory_gib, cpu_cores=args.cpus, shm_gib=min(2, args.shm_gib))
        config.update(case=str(case), resources=asdict(limits))
        budget = fixture_budget() if args.dry_run else read_object(private_file(args.model_budget), "model budget")
        return config, mounts, t0, entry, lock.direction, traffic.RULER, research_end, submission_end, rules, budget, None

    if args.dry_run or args.mode != "live":
        raise ValueError("Kaggle launch requires the explicit live contract")
    task = KaggleTask(**load_contract(private_file(args.kaggle_contract)))
    binding = task.binding(validate_private=private_directory)
    check_deployment_parity(binding)
    if args.pi_api != task.pi_api and args.pi_api is not None:
        raise ValueError("Kaggle Pi API differs from the frozen contract")
    args.pi_api, args.auth_mode = task.pi_api, task.auth_mode
    mounts = public_mounts(task.readonly or {}, run, private, box)
    rules = Path(private_file(args.rules)).read_text() if args.rules else ""
    if not rules:
        raise ValueError("Kaggle requires frozen competition rules")
    judge_config = read_object(private_file(args.platform_config), "platform config")
    pts = ("accounts_file", "selection_evidence", "approvals")
    for name in pts:
        if judge_config.get(name):
            local_private(judge_config[name])
    config.update(kaggle=asdict(task), platform=judge_config)
    ruler = (task.metric, binding.schema.document["fold"], binding.schema.document["seed"])
    round_submission_end = min(task.submission_end, now + args.seconds)
    effective_seal = max(args.seal_buffer, task.seal_buffer_sec)
    round_research_end = min(task.research_end, round_submission_end - effective_seal)
    return (config, mounts, binding.t0, task.t0_entry, binding.lock.direction, ruler, round_research_end,
            round_submission_end, rules, task.model_budget, binding)


def budget_route(args, run_id, until, config, *, fixture=None, subagent_route=None):
    account = private_directory(args.state_root / "_model-accounts")
    budget = RequestBudget(account / "budget.sqlite", run_id, until, **config)
    subscription, fallback, model_gateways = None, None, None
    if fixture:
        transport = fixture
    elif args.auth_mode == "subscription":
        local_private(TOKEN_STORE)
        store = TokenStore()
        # Validate the file and account claim locally. Refresh happens on the first admitted request.
        store.validate()
        subscription = Subscription(store, policy=args.quota_policy, used_percent_limit=args.quota_limit)
        transport = None
        if args.quota_policy == "fallback_gateway":
            fallback = gateway(args.fallback_gateway_env, args.auth_header)
    else:
        transport = gateway(args.gateway_env_file, args.auth_header)
    if subagent_route is not None:
        sub_transport = gateway(subagent_route["gateway_env"], subagent_route["auth_header"])
        model_gateways = {
            subagent_route["model"]: ModelGatewayRoute(
                transport=sub_transport,
                pricing=subagent_route["pricing"],
                account=subagent_route["account"],
                endpoint=subagent_route["endpoint"],
            )
        }
    return budget, transport, subscription, fallback, model_gateways


def seed_work(source, work):
    target = work / ("candidate" if source.is_dir() else source.name)
    copy_artifact(source, target)
    for path in (target, *target.rglob("*")):
        path.chmod(path.stat().st_mode | 0o200)
    return target.name


DEFAULT_SKILLS_DIR = DISK4 / "runtimes/rsi-skills-1.0.0/skills"
DEFAULT_CORE_SKILLS = (
    "entry/rsi-using-skills",
    "atomic/rsi-error-analysis",
    "atomic/rsi-experiment-review",
    "atomic/rsi-tabular-modeling",
    "atomic/rsi-validation-design",
    "atomic/rsi-artifact-check",
    "composite/rsi-improve-solution",
)


def resolve_skill_paths(explicit_skills, *, default_skills_dir=DEFAULT_SKILLS_DIR, use_default_skills=True):
    """Combine default core methodology skills (when present) with explicit --skill paths, deduplicated in order."""
    resolved = []
    seen = set()
    if use_default_skills and default_skills_dir is not None:
        root = Path(default_skills_dir)
        if root.is_dir():
            for rel in DEFAULT_CORE_SKILLS:
                cand = root / rel
                if (cand / "SKILL.md").is_file():
                    canon = cand.resolve()
                    if canon not in seen:
                        seen.add(canon)
                        resolved.append(canon)
    for raw in explicit_skills or ():
        canon = Path(raw).resolve(strict=True)
        if canon not in seen:
            seen.add(canon)
            resolved.append(canon)
    return tuple(resolved)


SUBAGENT_API_STYLES = {
    "auto": "openai-responses",
    "responses": "openai-responses",
    "completions": "openai-completions",
}
DEFAULT_SUBAGENT_MAX_COST_USD = "25"
DEFAULT_SUBAGENT_GATEWAY_PRICING = {
    "input_per_million": "2.50",
    "output_per_million": "15.00",
    "cached_input_per_million": "0.25",
    "cache_write_per_million": "2.50",
}


def resolve_subagent_config(args, budget_config):
    """Resolve optional Pi subagent model & async extension (pure runtime wiring, zero steering)."""
    if getattr(args, "no_subagent", False):
        return None, None, (), ()
    sub_model = getattr(args, "subagent_model", None) or (
        budget_config.get("subagent_model") if isinstance(budget_config, dict) else None
    )
    if not sub_model:
        return None, None, (), ()
    sub_thinking = getattr(args, "subagent_thinking", None) or getattr(args, "thinking", "high")
    ext_path = Path(SUBAGENT_EXTENSION)
    extensions = (str(ext_path),) if ext_path.is_file() else ()
    extra_models = (sub_model,)
    return sub_model, sub_thinking, extra_models, extensions


def resolve_subagent_upstream(args, budget_config, *, primary_model, subagent_model, run_id=None):
    """Resolve optional dedicated gateway upstream for the subagent model (hybrid mode)."""
    upstream = getattr(args, "subagent_upstream", "inherit") or "inherit"
    if upstream not in ("inherit", "gateway"):
        raise ValueError(f"unsupported --subagent-upstream: {upstream!r}")
    gateway_env = getattr(args, "subagent_gateway_env", None)
    explicit_cap = getattr(args, "subagent_max_cost_usd", None)
    if upstream == "inherit":
        if gateway_env is not None:
            raise ValueError("--subagent-gateway-env requires --subagent-upstream gateway")
        if explicit_cap is not None:
            raise ValueError("--subagent-max-cost-usd requires --subagent-upstream gateway")
        return None
    if getattr(args, "no_subagent", False):
        raise ValueError("--subagent-upstream gateway cannot be combined with --no-subagent")
    if not subagent_model:
        raise ValueError("--subagent-upstream gateway requires --subagent-model")
    if subagent_model == primary_model:
        raise ValueError("--subagent-upstream gateway requires --subagent-model to differ from the primary model")
    if gateway_env is None:
        raise ValueError("--subagent-upstream gateway requires --subagent-gateway-env")
    auth_header = getattr(args, "subagent_auth_header", "bearer") or "bearer"
    if auth_header not in ("bearer", "x-api-key"):
        raise ValueError(f"unsupported --subagent-auth-header: {auth_header!r}")
    api_style = getattr(args, "subagent_api_style", "auto") or "auto"
    if api_style not in SUBAGENT_API_STYLES:
        raise ValueError(f"unsupported --subagent-api-style: {api_style!r}")
    sub_api = SUBAGENT_API_STYLES[api_style]
    sub_endpoint = ENDPOINT[sub_api]

    if explicit_cap is not None:
        if not isinstance(explicit_cap, (int, float)) or isinstance(explicit_cap, bool) or not math.isfinite(explicit_cap) or explicit_cap <= 0:
            raise ValueError("--subagent-max-cost-usd must be a positive finite number")
        sub_max_cost = decimal(str(explicit_cap))
    elif isinstance(budget_config, dict) and budget_config.get("subagent_max_cost_usd") is not None:
        sub_max_cost = decimal(budget_config["subagent_max_cost_usd"])
        if sub_max_cost <= 0:
            raise ValueError("subagent_max_cost_usd must be positive")
    elif isinstance(budget_config, dict) and decimal(budget_config.get("max_cost_usd", "0")) > 0:
        sub_max_cost = decimal(budget_config["max_cost_usd"])
    else:
        sub_max_cost = decimal(DEFAULT_SUBAGENT_MAX_COST_USD)

    primary_pricing = dict(budget_config["pricing"])
    explicit_pricing = budget_config.get("subagent_pricing") if isinstance(budget_config, dict) else None
    if isinstance(explicit_pricing, dict):
        pricing_doc = dict(explicit_pricing)
        pricing_doc.setdefault("model", subagent_model)
        if pricing_doc["model"] != subagent_model:
            raise ValueError("subagent_pricing.model must match --subagent-model")
        accepted = list(pricing_doc.get("accepted_models") or ())
        for alias in default_accepted_upstream_models(subagent_model):
            if alias not in accepted:
                accepted.append(alias)
        if accepted:
            pricing_doc["accepted_models"] = tuple(accepted)
    else:
        pricing_doc = {
            "model": subagent_model,
            "context_window": primary_pricing["context_window"],
            "max_output_tokens": primary_pricing["max_output_tokens"],
            "input_per_million": primary_pricing["input_per_million"],
            "output_per_million": primary_pricing["output_per_million"],
            "cached_input_per_million": primary_pricing.get("cached_input_per_million"),
            "cache_write_per_million": primary_pricing.get("cache_write_per_million"),
            "image_tokens_upper": primary_pricing.get("image_tokens_upper", 0),
            "max_body_bytes": primary_pricing.get("max_body_bytes", 16 * 1024 * 1024),
            "service_tier": primary_pricing.get("service_tier", "default"),
            "accepted_models": default_accepted_upstream_models(subagent_model),
        }
        if decimal(pricing_doc["input_per_million"]) == 0 and decimal(pricing_doc["output_per_million"]) == 0:
            pricing_doc.update(DEFAULT_SUBAGENT_GATEWAY_PRICING)
    sub_pricing = Pricing(**pricing_doc)

    if isinstance(budget_config, dict) and budget_config.get("subagent_account"):
        sub_account = str(budget_config["subagent_account"])
        sub_account_cap = str(budget_config.get("subagent_account_max_cost_usd", sub_max_cost))
    else:
        sub_account = f"subagent-gw:{run_id or 'run'}"
        sub_account_cap = str(sub_max_cost)

    return {
        "upstream": "gateway",
        "model": subagent_model,
        "gateway_env": Path(gateway_env).expanduser(),
        "auth_header": auth_header,
        "api_style": api_style,
        "api": sub_api,
        "endpoint": sub_endpoint,
        "pricing": sub_pricing,
        "max_cost_usd": str(sub_max_cost),
        "account": sub_account,
        "account_max_cost_usd": sub_account_cap,
    }


def prepare_hybrid_budget_config(budget_config, subagent_route):
    """Strip non-RequestBudget helper keys and register the subagent gateway account when hybrid routing is active."""
    clean = {k: v for k, v in budget_config.items() if k not in ("subagent_pricing", "subagent_max_cost_usd")}
    if subagent_route is None:
        return clean
    clean["subagent_account"] = subagent_route["account"]
    clean["subagent_account_max_cost_usd"] = subagent_route["account_max_cost_usd"]
    if decimal(clean.get("max_cost_usd", "0")) == 0:
        clean["max_cost_usd"] = subagent_route["max_cost_usd"]
    return clean


def resolve_runtime_extensions():
    """Return built-in repo-local headless Pi runtime extensions (async-runtime, truncation, compaction)."""
    return tuple(str(Path(p)) for p in DEFAULT_RUNTIME_EXTENSIONS if Path(p).is_file())


def stage_extensions(extension_paths, run_dir):
    """Stage repo-local TypeScript extensions read-only into run_dir/public-extensions and return container paths."""
    if not extension_paths:
        return None, ()
    ext_root = None
    container_paths = []
    seen_names = set()
    for raw in extension_paths:
        src = Path(raw).resolve(strict=True)
        if not src.is_file():
            raise ValueError(f"Pi extension file not found: {src}")
        # Frozen extensions already inside shared disk4 Pi runtime can be referenced directly.
        if src.is_relative_to(DISK4 / "runtimes"):
            container_paths.append(str(src))
            continue
        if ext_root is None:
            ext_root = Path(run_dir) / "public-extensions"
            ext_root.mkdir(mode=0o755, parents=True, exist_ok=True)
        dest_name = src.name
        if dest_name in seen_names:
            dest_name = f"{len(seen_names):02d}-{src.name}"
        seen_names.add(dest_name)
        dest = ext_root / dest_name
        if not dest.exists():
            shutil.copy2(src, dest)
            dest.chmod(0o444)
        container_paths.append(f"/inputs/pi-extensions/{dest_name}")
    if ext_root is not None:
        ext_root.chmod(0o555)
    return ext_root, tuple(container_paths)


def stage_skills(skill_paths, run_dir):
    """Copy vetted SKILL.md files/directories read-only into run_dir/public-skills and return container paths."""
    if not skill_paths:
        return None, ()
    skills_root = run_dir / "public-skills"
    skills_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    container_paths = []
    for idx, raw in enumerate(skill_paths):
        src = Path(raw).resolve(strict=True)
        if src.is_dir():
            if not (src / "SKILL.md").is_file():
                raise ValueError(f"skill directory missing SKILL.md: {src}")
            dest_name = f"{idx:02d}-{identifier(src.name)}"
            dest = skills_root / dest_name
            if not dest.exists():
                shutil.copytree(src, dest, symlinks=False)
                for item in (dest, *dest.rglob("*")):
                    item.chmod(0o555 if item.is_dir() else 0o444)
            container_paths.append(f"/inputs/skills/{dest_name}/SKILL.md")
        elif src.is_file():
            if src.name != "SKILL.md" and src.suffix.lower() != ".md":
                raise ValueError(f"skill file must be a Markdown SKILL.md file: {src}")
            dest_name = f"{idx:02d}-{identifier(src.parent.name if src.name == 'SKILL.md' else src.stem)}"
            dest_dir = skills_root / dest_name
            dest_dir.mkdir(mode=0o755, exist_ok=True)
            dest_file = dest_dir / src.name
            if not dest_file.exists():
                shutil.copy2(src, dest_file)
                dest_file.chmod(0o444)
                dest_dir.chmod(0o555)
            container_paths.append(f"/inputs/skills/{dest_name}/{src.name}")
        else:
            raise ValueError(f"invalid skill path: {src}")
    return skills_root, tuple(container_paths)


def resolve_vision(args, model, binding, *, subagent_model=None):
    if args.vision is not None:
        return bool(args.vision)
    if binding is not None and binding.task.vision_input:
        return True
    if isinstance(model, dict) and model.get("image_tokens_upper", 0) > 0:
        return True
    if isinstance(model, dict) and is_vision_capable_model(model.get("model")):
        return True
    if subagent_model and is_vision_capable_model(subagent_model):
        return True
    return False


def frozen_policy(args, private, *, resume, resolved_vision, resolved_skills=(), subagent_model=None, subagent_thinking=None, extensions=(), subagent_route=None):
    if args.mode == "live":
        domains = (read_object(private_file(args.egress_policy), "egress policy")
                   if args.egress_policy else {"domains": None, "blocked_domains": [], "ports": [80, 443]})
    else:
        domains = {}
    assets = read_object(private_file(args.asset_policy), "frozen assets") if args.asset_policy else {}
    policy = {"worker": args.worker, "mode": args.mode, "auth_mode": args.auth_mode, "pi_api": args.pi_api,
              "vision": resolved_vision, "thinking": args.thinking,
              "subagent_model": subagent_model, "subagent_thinking": subagent_thinking,
              "subagent_name": args.subagent_name if subagent_model else None,
              "extensions": list(extensions),
              "auth_header": args.auth_header, "quota_policy": args.quota_policy,
              "quota_limit": args.quota_limit, "egress": domains, "assets": assets,
              "preload_assets": list(args.preload_asset or ()),
              "skills": [str(Path(p).resolve()) for p in resolved_skills],
              "default_skills": not bool(args.no_default_skills),
              "image_profile": args.image_profile,
              "python_env": str(args.python_env.resolve()) if args.python_env else None,
              "platform": args.enable_platform, "gpu": args.gpu, "gpu_index": args.gpu_index,
              "gpus": args.gpus, "gpu_indices": list(args.gpu_indices) if args.gpu_indices else None,
              "crash_limit": args.crash_limit, "score_timeout": args.score_timeout,
              "delivery_timeout": args.delivery_timeout, "eval_concurrency": args.eval_concurrency,
              "eval_intake_margin": getattr(args, "eval_intake_margin", 30.0),
              "limits": asdict(Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids))}
    for name in ("gateway_env_file", "fallback_gateway_env", "search_env_file", "traffic_dev_public"):
        path = getattr(args, name)
        policy[name] = str(path.resolve()) if path else None
    if getattr(args, "early_finish", "allow") != "allow":
        policy["early_finish"] = args.early_finish
    if subagent_route is not None:
        policy["subagent_upstream"] = subagent_route["upstream"]
        policy["subagent_gateway_env"] = str(subagent_route["gateway_env"].resolve())
        policy["subagent_auth_header"] = subagent_route["auth_header"]
        policy["subagent_api_style"] = subagent_route["api_style"]
        policy["subagent_max_cost_usd"] = subagent_route["max_cost_usd"]
    receipt = private / "LAUNCH_POLICY.json"
    if resume:
        if policy != read_object(receipt, "frozen launch policy"):
            raise ValueError("resume policy differs from the frozen launch")
    else:
        write_object(receipt, policy)
    return policy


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
        if config["task"] != "kaggle" or not read_object(private / "LAUNCH_POLICY.json", "launch policy")["platform"]:
            raise ValueError("no platform consumer belongs to this run")
        binding = KaggleTask(**config["kaggle"]).binding(validate_private=private_directory)
        bridge = KaggleBridge(
            private, binding, kaggle_platform(private, config["platform"]),
            approvals=config["platform"].get("approvals"),
            account_state=private_directory(args.state_root / "_kaggle-accounts"),
            allow_test_account_final=bool(config["platform"].get("allow_test_account_final", False)),
            research_end=state.get("research_end"),
            submission_end=state.get("submission_end"),
        )
        bridge.reconcile_only()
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
        if args.tree_writeback:
            write_late_scores(args.tree_writeback, run_id, scores, binding.task.metric)
        return summary


def verify_worker_image(docker, expected_manifest, *, worker, local_docker=None):
    """Verify worker image against a frozen manifest, handling Docker 29 OCI vs Docker 24 config IDs."""
    image_id = docker.verify_image()
    expected = expected_manifest["image_id"] if expected_manifest else None
    if worker != "gpu16" and not expected:
        raise ValueError("worker image does not match the frozen image receipt")
    if not expected or image_id == expected:
        return image_id
    config_id = expected_manifest.get("config_id")
    if config_id and image_id == config_id:
        return image_id
    if worker != "gpu16" and hasattr(docker, "image_rootfs_layers"):
        ref = local_docker if local_docker is not None else Docker(docker.image, ssh=(), image_profile=docker.image_profile)
        try:
            if ref.verify_image() == expected:
                remote_layers = docker.image_rootfs_layers()
                local_layers = ref.image_rootfs_layers()
                if remote_layers and remote_layers == local_layers:
                    return image_id
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
    raise ValueError("worker image does not match the frozen image receipt")


def resolve_worker(worker, *, contract, gpu, ledger=None, probe=None):
    """Validate an explicit worker against the GPU tier contract or auto-select an eligible host."""
    if worker != "auto":
        site = SITES[worker]
        if gpu and not site_matches_gpu_contract(
            site,
            min_free_gib=contract.min_free_gib,
            gpu_model_allowlist=contract.gpu_model_allowlist,
            gpu_count=contract.gpu_count,
        ):
            raise ValueError(
                f"worker {site.hostname} ({site.gpu_count}x {site.gpu_model} {site.vram_gib} GiB, "
                f"tier={site.vram_tier}) does not satisfy GPU contract "
                f"(min_free_gib={contract.min_free_gib}, gpu_count={contract.gpu_count})"
            )
        return worker
    if probe is not None:
        inventory = probe()
    else:
        try:
            inventory = cockpit_probe(COCKPIT)
        except (OSError, ValueError):
            inventory = dict(site_probe(None))
    reservations = ()
    if ledger is not None:
        try:
            reservations = tuple(ledger._load()["reservations"].values())
        except (OSError, ValueError):
            reservations = ()
    chosen = choose_worker_site(
        inventory,
        min_free_gib=contract.min_free_gib,
        gpu_count=contract.gpu_count,
        gpu_model_allowlist=contract.gpu_model_allowlist,
        reservations=reservations,
        gpu=gpu,
    )
    if not chosen:
        raise ValueError(
            f"no eligible worker available for GPU contract "
            f"(min_free_gib={contract.min_free_gib}, gpu_count={contract.gpu_count})"
        )
    return chosen


def run(args):
    gpu16_only()
    run, work, private = run_paths(args.run_dir, args.state_root)
    pre_gpu = bool(args.gpu or args.task == "kaggle" or args.gpus > 1 or args.gpu_indices)
    if args.task == "kaggle" and getattr(args, "kaggle_contract", None):
        pre_contract = KaggleTask(**load_contract(private_file(args.kaggle_contract))).gpu_contract
    else:
        pre_contract = GpuContract(args.min_free_gib, gpu_count=args.gpus)
    ledger = GpuLedger()
    args.worker = resolve_worker(args.worker, contract=pre_contract, gpu=pre_gpu, ledger=ledger)
    image_name = args.image or IMAGE_PROFILES[args.image_profile]
    docker = Docker(
        image_name,
        ssh=() if args.worker == "gpu16" else SITES[args.worker].ssh,
        python_env=args.python_env,
        image_profile=args.image_profile,
    )
    expected_manifest = read_object(args.image_manifest, "image manifest") if args.image_manifest else None
    image_id = verify_worker_image(docker, expected_manifest, worker=args.worker)
    if args.worker != "gpu16" and not run.is_relative_to(DISK4):
        raise ValueError("remote workspaces must be on shared disk4")
    with writer(private), ExitStack() as stack:
        state_path = private / "RUN.json"
        existing = read_object(state_path, "thin run") if state_path.exists() else None
        if bool(existing) != args.resume or (existing and existing.get("phase") == "sealed"):
            raise ValueError("run ID is already used or cannot be resumed")
        if existing and (existing["run_path"] != str(run) or existing["host"] != args.worker or existing["image_id"] != image_id):
            raise ValueError("resumed run ownership or image differs")
        (private / "host").mkdir(mode=0o700, exist_ok=True)
        config, mounts, source, entry, direction, ruler, research_end, submission_end, rules, budget_config, binding = setup(
            args, run, private, docker)
        if existing:
            research_end, submission_end = existing["research_end"], existing["submission_end"]
            if config != read_object(private / "JUDGE.json", "judge policy"):
                raise ValueError("resume judge policy differs from the frozen launch")
        else:
            if run.exists() and any(child.name != "_host_snapshot" for child in run.iterdir()):
                raise ValueError("run output directory already exists")
            work.mkdir(mode=0o700, parents=True)
            seed = seed_work(source, work)
            write_object(private / "JUDGE.json", config)
        if time.time() >= research_end and not existing:
            raise ValueError("research deadline already passed")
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
        budget_config = prepare_hybrid_budget_config(budget_config, subagent_route)
        resolved_skills = resolve_skill_paths(
            args.skill,
            default_skills_dir=args.default_skills_dir,
            use_default_skills=not args.no_default_skills,
        )
        runtime_extensions = resolve_runtime_extensions()
        all_ext_sources = tuple(dict.fromkeys((*runtime_extensions, *subagent_extensions)))
        ext_dir, extensions = stage_extensions(all_ext_sources, run)
        ext_hashes = pi_extensions_sha256(all_ext_sources)
        policy = frozen_policy(
            args, private, resume=args.resume, resolved_vision=resolved_vision,
            resolved_skills=resolved_skills, subagent_model=subagent_model,
            subagent_thinking=subagent_thinking, extensions=extensions,
            subagent_route=subagent_route,
        )
        public = run / "public-config"
        public.mkdir(mode=0o755, exist_ok=True)
        (public / "inbox").mkdir(mode=0o755, exist_ok=True)
        (public / "dr").mkdir(mode=0o755, exist_ok=True)
        inbox_dir = ensure_inbox_dir(run)
        dr_dir = ensure_dr_dir(run)
        mounts["/inputs/gen2"] = public
        mounts["/inputs/gen2/inbox"] = inbox_dir
        mounts["/inputs/gen2/dr"] = dr_dir
        has_dev_brief = False
        if args.task == "traffic":
            contract_copy = public / "CANDIDATE_CONTRACT.md"
            if not contract_copy.exists():
                shutil.copy2(Path(config["case"]) / "CANDIDATE_CONTRACT.md", contract_copy)
                contract_copy.chmod(0o444)
            mounts["/inputs/CANDIDATE_CONTRACT.md"] = contract_copy
            staged_brief = traffic.stage_dev_brief(Path(config["case"]), public, source_brief=args.dev_brief)
            has_dev_brief = staged_brief is not None
        elif args.dev_brief and Path(args.dev_brief).is_file():
            brief_dest = public / "DEV_BRIEF.md"
            if not brief_dest.exists():
                shutil.copy2(args.dev_brief, brief_dest)
                brief_dest.chmod(0o444)
            has_dev_brief = True
        skills_dir, container_skills = stage_skills(resolved_skills, run)
        if skills_dir is not None:
            mounts["/inputs/skills"] = skills_dir
        if ext_dir is not None:
            mounts["/inputs/pi-extensions"] = ext_dir
        pi = Pi(
            model["model"], args.pi_api or "openai-responses", model["context_window"], model["max_output_tokens"],
            resolved_vision, skills=container_skills, thinking=args.thinking,
            extra_models=extra_models, extensions=extensions,
            subagent_model=subagent_model, subagent_thinking=subagent_thinking,
            subagent_name=args.subagent_name,
            subagent_api=subagent_route["api"] if subagent_route else None,
            subagent_context_window=subagent_route["pricing"].context_window if subagent_route else None,
            subagent_max_output_tokens=subagent_route["pricing"].max_output_tokens if subagent_route else None,
        )
        if args.auth_mode == "subscription" and pi.api != "openai-responses":
            raise ValueError("subscription routes only the Responses protocol")
        if not existing:
            if args.tree:
                shutil.copy2(args.tree, public / "TREE.md")
            pi.configure(
                public,
                opening(
                    rules=rules, deadline=research_end, has_tree=bool(args.tree),
                    has_platform=bool(binding), artifact=seed, entry=entry,
                    has_gm_memo=True, has_dev_brief=has_dev_brief,
                    subagent_info=(args.subagent_name, subagent_model) if (subagent_model and subagent_extensions) else None,
                    has_async_runtime=bool(runtime_extensions),
                    early_finish=args.early_finish,
                ),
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
            "subagent_upstream": subagent_route["upstream"] if subagent_route else "inherit",
            "subagent_api": subagent_route["api"] if subagent_route else None,
            "allowed_models": list(pi.configured_models()),
            "extensions": list(extensions),
            "gen2_thin_version": GEN2_THIN_VERSION,
            "early_finish": args.early_finish,
            "quota_limit": args.quota_limit,
            "pi_extensions_sha256": ext_hashes,
            "skills": list(container_skills),
            "has_gm_memo": True,
            "has_dev_brief": has_dev_brief,
            "gpus": args.gpus,
            "gpu_indices": list(args.gpu_indices) if args.gpu_indices else None,
            "competition_deadline_utc": comp_deadline_utc,
            "host_snapshot": snapshot_meta,
            "created_at": round(time.time(), 3),
        }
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
                          submission_end=submission_end, eval_intake_margin=args.eval_intake_margin)
        stack.callback(evals.close)
        t0_dev_score = binding.task.verified_t0_dev_score if binding else None
        if not existing:
            t0 = evals.artifacts.capture(work, {"artifact": seed, "entry": entry}, ruler, float("inf"))
            t0.update(dev_score=t0_dev_score, delivery={"baseline": "frozen_t0", "prior_delivery": args.task == "traffic"})
            write_object(state_path, dict(run_id=run.name, run_path=str(run), host=args.worker, image_id=image_id,
                                          session_id=session, research_end=research_end, submission_end=submission_end,
                                          direction=direction, box_stopped=True, phase="starting", t0=t0,
                                          baseline_source=str(source.resolve()),
                                          gen2_thin_version=GEN2_THIN_VERSION,
                                          early_finish=args.early_finish,
                                          quota_limit=args.quota_limit,
                                          pi_extensions_sha256=ext_hashes,
                                          competition_deadline_utc=comp_deadline_utc, host_snapshot=snapshot_meta))
        else:
            t0 = existing["t0"]
            if t0.get("dev_score") is None and t0_dev_score is not None:
                t0 = {**t0, "dev_score": t0_dev_score}
        bridge = None
        allow_test_account_final = False
        if binding and args.enable_platform:
            platform = kaggle_platform(private, config["platform"])
            platform.preflight(binding.task.accounts.selected_account)
            allow_test_account_final = bool(config["platform"].get("allow_test_account_final", False))
            bridge = KaggleBridge(
                private, binding, platform,
                approvals=config["platform"].get("approvals"),
                account_state=private_directory(args.state_root / "_kaggle-accounts"),
                allow_test_account_final=allow_test_account_final,
                research_end=research_end,
                submission_end=submission_end,
            )
        submissions = Submissions(private, evals, research_end, submission_end, bridge=bridge,
                                  fixture=args.dry_run, tree=args.tree_writeback)
        fixture = fixtures(stack, work) if args.dry_run else None
        budget, transport, subscription, fallback, model_gateways = budget_route(
            args, run.name, research_end, budget_config, fixture=fixture, subagent_route=subagent_route,
        )
        assets = Assets(private, args.worker, policy["assets"])
        for asset_id in policy.get("preload_assets", ()):
            assets.request(asset_id)
        search = (WebSearch(args.search_env_file).search if args.search_env_file and args.mode == "live"
                  and binding and "web_search" in binding.task.online_tools else None)
        dr_manager = DeepResearchManager(
            run,
            private,
            live=(args.mode == "live"),
            web_research_bin=args.web_research_bin,
            max_per_run=args.max_dr_per_run,
            max_per_day=args.max_dr_per_day,
            daily_ledger_path=args.state_root / "_dr-daily-ledger.json",
            gateway_health_url=args.dr_health_url,
            job_timeout_sec=args.dr_timeout,
            research_end=research_end,
            min_remaining_sec=args.dr_min_remaining,
        )
        stack.callback(dr_manager.close)
        host = Host(run, private, evals, submissions, assets, research_end, direction,
                    live=args.mode == "live", search=search, budget=budget, submission_end=submission_end,
                    dr=dr_manager, competition_deadline_utc=comp_deadline_utc, host_snapshot=snapshot_meta,
                    early_finish=args.early_finish)
        host.task_type = binding.task.type if binding else args.task
        host_ref["host"] = host
        dr_manager.on_error = host.record_tool_error
        dr_manager.on_log = host._append_live_log
        submissions.on_circuit_breaker = host.record_circuit_breaker
        host.subscription = subscription
        relay = ModelRelay(sockets / "model.sock", transport, private / "model-relay.jsonl",
                           budget=budget, subscription=subscription, fallback=fallback,
                           endpoint=ENDPOINT[pi.api], session=session,
                           cost_summary_path=run / "COST_SUMMARY.json",
                           model_gateways=model_gateways,
                           telemetry_export_dir=None if args.dry_run else default_telemetry_dir(),
                           run_id=run.name,
                           run_dir=run)
        host.cost_relay = relay
        stack.enter_context(serve(HostSocket(sockets / "host.sock", host)))
        stack.enter_context(serve(relay))
        if args.mode == "live":
            egress_cfg = policy["egress"]
            stack.enter_context(serve(EgressGate(
                sockets / "egress.sock",
                egress_cfg.get("domains"),
                blocked_domains=egress_cfg.get("blocked_domains", ()),
                direct_domains=egress_cfg.get("direct_domains", DEFAULT_DIRECT_DOMAINS),
                ports=egress_cfg.get("ports", [80, 443]),
                audit_log=private / "egress-audit.jsonl",
                on_error=host.record_tool_error,
            )))
        args.owner_pid = os.getpid()
        args.limits = Limits(args.cpus, args.memory_gib, args.shm_gib, args.pids)
        args.gpu = args.gpu or bool(binding) or args.gpus > 1 or bool(args.gpu_indices)
        args.final_slots = args.final_slots if args.final_slots is not None else (2 if args.task == "kaggle" else 1)
        contract = binding.task.gpu_contract if binding else GpuContract(args.min_free_gib, gpu_count=args.gpus)
        resolve_worker(args.worker, contract=contract, gpu=args.gpu, ledger=ledger)
        consumer = submissions.start()
        try:
            with thin_box_sockets(sockets, args.worker) as (worker_sockets, tunnel):
                runner = Runner(host, docker, args.task, pi, worker_sockets, tunnel, args, mounts, ledger=ledger,
                                gpu_contract=contract)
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
                )
            if args.dry_run and result["reason"].startswith("t0_fallback"):
                raise RuntimeError("Traffic Docker fixture did not deliver a candidate")
            summary = {"run": str(run), "private_state": str(private), "session_id": session,
                       "image_id": image_id, "seal": result, "status": host.status()}
            if closeout is not None:
                summary["closeout"] = closeout
            return summary
        finally:
            join_timeout = platform_consumer_join_timeout(bridge)
            submissions.stopped.set()
            consumer.join(timeout=join_timeout)
            if not consumer.is_alive():
                state = read_object(state_path, "thin run state")
                write_object(state_path, {**state, "writer_exited_at": time.time()})


def relay_only(args):
    gpu16_only()
    account = private_directory(args.state_root / "_model-accounts")
    path = local_private(args.relay_socket)
    private_directory(path.parent)
    if path.exists():
        raise ValueError("model relay socket already exists")
    end = time.time() + args.seconds
    config = read_object(private_file(args.model_budget), "model budget")
    budget = RequestBudget(account / "budget.sqlite", identifier(args.relay_id), end, **config)
    with serve(ModelRelay(path, gateway(args.gateway_env_file, args.auth_header), path.with_suffix(".relay.jsonl"),
                          budget=budget, endpoint=ENDPOINT[args.pi_api or "openai-responses"],
                          telemetry_export_dir=default_telemetry_dir(),
                          run_id=args.relay_id)):
        try:
            while time.time() < end and not budget.status()["terminal"]:
                time.sleep(.5)
        finally:
            path.unlink(missing_ok=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("traffic", "kaggle"), default="traffic")
    parser.add_argument("--mode", choices=("live", "replay"), default="replay")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--state-root", type=Path, default=STATE)
    parser.add_argument("--worker", choices=(*SITES, "auto"), default="gpu16")
    parser.add_argument("--image", default=None)
    parser.add_argument("--image-profile", choices=tuple(IMAGE_PROFILES), default="full")
    parser.add_argument("--python-env", type=Path)
    parser.add_argument("--image-manifest", type=Path)
    parser.add_argument("--judge-case", type=Path, default=traffic.JUDGE_CASE)
    parser.add_argument("--traffic-dev-public", type=Path)
    parser.add_argument("--prepare-traffic", type=Path, metavar="FROZEN_CASE")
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
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--memory-gib", type=int, default=64)
    parser.add_argument("--shm-gib", type=int, default=16)
    parser.add_argument("--pids", type=int, default=1024)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--gpus", type=int, default=1, help="Number of whole GPUs to lease atomically on one host")
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--gpu-indices", default=None, help="Explicit comma-separated GPU indices, e.g. 0,1")
    parser.add_argument("--min-free-gib", type=float, default=16)
    parser.add_argument("--frozen-snapshot", action=argparse.BooleanOptionalAction, default=None,
                        help="Run Host from a frozen read-only code snapshot (default: auto when --seconds >= 1800)")
    parser.add_argument("--competition-deadline-utc", default=None, help="ISO8601 UTC competition deadline for manual final-selection alerts")
    parser.add_argument("--final-slots", type=int, default=None, help="Max distinct artifact final selection slots (default: 2 kaggle, 1 traffic)")
    parser.add_argument("--dr-max-per-run", "--max-dr-per-run", dest="max_dr_per_run", type=int, default=DEFAULT_MAX_DR_PER_RUN,
                        help="Max logical Deep Research jobs per run (default: 10)")
    parser.add_argument("--dr-max-per-day", "--max-dr-per-day", dest="max_dr_per_day", type=int, default=DEFAULT_MAX_DR_PER_DAY,
                        help="Max logical Deep Research jobs per UTC day across runs (default: 50)")
    parser.add_argument("--dr-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_SEC,
                        help="Hard subprocess timeout in seconds per Deep Research sub-provider (default: 2400.0)")
    parser.add_argument("--dr-min-remaining", type=float, default=DEFAULT_MIN_REMAINING_SEC,
                        help="Minimum seconds before research_end required to start Deep Research (default: 600.0)")
    parser.add_argument("--dr-health-url", default=DEFAULT_GATEWAY_HEALTH_URL,
                        help="Deep Research gateway /health endpoint URL (default: http://127.0.0.1:18795/health)")
    parser.add_argument("--web-research-bin", type=Path, default=DEFAULT_WEB_RESEARCH_BIN)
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
    parser.add_argument("--subagent-upstream", choices=("inherit", "gateway"), default="inherit",
                        help="Subagent upstream routing: 'inherit' uses primary upstream, 'gateway' routes subagent calls to a dedicated API gateway")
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
    parser.add_argument("--no-subagent", action="store_true",
                        help="Disable Pi subagent extension even if model_budget specifies subagent_model")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skill", type=Path, action="append", default=[])
    parser.add_argument("--no-default-skills", action="store_true",
                        help="Disable auto-loading default rsi-skills-1.0.0 core methodology skills")
    parser.add_argument("--default-skills-dir", type=Path, default=DEFAULT_SKILLS_DIR,
                        help="Override directory for default core methodology skills")
    parser.add_argument("--dev-brief", type=Path, default=None,
                        help="Optional read-only DEV_BRIEF.md path to mount at /inputs/gen2/DEV_BRIEF.md")
    parser.add_argument("--preload-asset", action="append", default=[])
    parser.add_argument("--watch", metavar="RUN_DIR_OR_ID")
    parser.add_argument("--no-follow", action="store_true")
    parser.add_argument("--tail", type=int, default=40)
    parser.add_argument("--list-runs", action="store_true")
    parser.add_argument("--model-budget", type=Path)
    parser.add_argument("--egress-policy", type=Path)
    parser.add_argument("--asset-policy", type=Path)
    parser.add_argument("--search-env-file", type=Path)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--tree-writeback", type=Path)
    parser.add_argument("--kaggle-contract", type=Path)
    parser.add_argument("--platform-config", type=Path)
    parser.add_argument("--enable-platform", action="store_true")
    parser.add_argument("--reconcile-platform", metavar="RUN_ID")
    parser.add_argument("--relay-socket", type=Path)
    parser.add_argument("--relay-id")
    parser.add_argument("--judge-job", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--record-asset", nargs=5, metavar=("NAME", "KIND", "SOURCE", "LICENSE", "PATH"))
    return parser


def parse_and_validate_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gpu_indices is not None:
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
    if not math.isfinite(args.quota_limit) or not (0 <= args.quota_limit <= 100):
        parser.error("--quota-limit must be 0 (disable percentage brake) or in (0, 100]")
    if args.eval_intake_margin < 0:
        parser.error("--eval-intake-margin must be nonnegative")
    if args.dr_timeout <= 0:
        parser.error("--dr-timeout must be positive")
    if args.dr_min_remaining < 0:
        parser.error("--dr-min-remaining must be nonnegative")
    if args.subagent_upstream == "gateway":
        if args.no_subagent:
            parser.error("--subagent-upstream gateway cannot be combined with --no-subagent")
        if args.subagent_gateway_env is None:
            parser.error("--subagent-upstream gateway requires --subagent-gateway-env")
    else:
        if args.subagent_gateway_env is not None:
            parser.error("--subagent-gateway-env requires --subagent-upstream gateway")
        if args.subagent_max_cost_usd is not None:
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
        elif args.prepare_traffic:
            gpu16_only()
            print(traffic.prepare_case(args.prepare_traffic, args.judge_case))
        elif args.reconcile_platform:
            print(json.dumps(reconcile_platform(args.reconcile_platform, args), indent=2))
        elif args.relay_socket:
            if not all((args.relay_id, args.model_budget, args.gateway_env_file)) or args.seconds <= 0:
                raise ValueError("relay requires an ID, budget, gateway and positive deadline")
            relay_only(args)
        else:
            if not args.run_dir or not 0 < args.seal_buffer < args.seconds or args.crash_limit < 0:
                raise ValueError("run requires an output path and positive research window")
            if args.dry_run and (args.gpu or args.gpus > 1 or args.gpu_indices or args.worker != "gpu16"
                                 or args.enable_platform or args.task != "traffic" or args.resume):
                raise ValueError("fixture is local, fresh, CPU-only and has no platform writes")
            if not args.dry_run and args.task == "traffic" and not args.model_budget:
                raise ValueError("Traffic needs a model budget")
            use_snapshot = (
                args.frozen_snapshot is True
                or (args.frozen_snapshot is None and args.seconds >= 1800 and not args.dry_run)
            )
            if use_snapshot and os.environ.get("GEN2_FROZEN_SNAPSHOT_ACTIVE") != "1":
                meta = create_host_snapshot(REPO, args.run_dir)
                snap_dir = Path(meta["snapshot_path"])
                env = snapshot_env(snap_dir, meta)
                snap_script = snap_dir / "scripts/gen2_run.py"
                proc = subprocess.run([sys.executable, "-B", str(snap_script), *sys.argv[1:]], env=env, check=False)
                raise SystemExit(proc.returncode)
            print(json.dumps(run(args), indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        # Never print a provider body, account file, or subprocess command containing credentials.
        parser.exit(1, f"Gen2 failed: {error if type(error) is ValueError else type(error).__name__}\n")


if __name__ == "__main__":
    main()
