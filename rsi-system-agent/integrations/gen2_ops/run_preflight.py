"""Preflight gate, snapshot argv translation, worker/GPU resolution, outer Docker cleanup, live setup, and Turn-0 smoke."""

from contextlib import suppress
from dataclasses import asdict
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from uuid import uuid4

from gen2_harness.cluster_probe import COCKPIT
from gen2_harness.host_handoff import (
    SITES,
    choose_worker_site,
    cockpit_probe,
    site_matches_gpu_contract,
    site_probe,
)
from integrations.gen2_ops import launch_memory, workspace_restore
from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.control_plane import private_file
from integrations.gen2_ops.kaggle_runtime import (
    _apply_account_order_to_task_dict,
    _bind_submission_pool,
    _contract_forbids_platform_submission,
    _enforce_kaggle_greenfield_seed,
    _handoff_mounts,
    _kaggle_runtime_mounts,
    _memory_mounts,
    _pool_rules,
    _resolve_kaggle_readonly_mounts,
    _resolve_memory,
    _uses_ntl_online_test_pool,
    _validate_public_mount_paths,
    _validate_resume_type_c_ruler,
    public_mounts,
)
from integrations.gen2_ops.kaggle_task import KaggleTask, check_data_ready_sentinel, load_contract
from integrations.gen2_ops.run_policy import (
    _apply_final_submission_override,
    _apply_profile_budget_caps,
    _apply_subagent_capacity,
    _build_platform_policy,
    _compare_resume_launch_policy,
    _live_network_errors,
    _validate_gpu_borrow_max_concurrent_jobs,
    build_launch_policy,
    render_run_opening,
    resolve_launch_controls,
)
from integrations.gen2_ops.run_routing import (
    _build_pi,
    _director,
    _effective_pool_routing,
    _prior_art_mounts,
    _prior_notes_dir,
    _skills_runtime_assets,
    _validate_alt_worker_model_disjoint,
    is_using_skills_v2,
    load_goal_text,
    resolve_alt_worker_route,
    resolve_effective_default_skills_dir,
    resolve_runtime_extensions,
    resolve_skill_paths,
    resolve_subagent_config,
    resolve_subagent_upstream,
    resolve_vision,
)
from integrations.gen2_thin import turn0_probe
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_thin.boundary import (
    DISK4,
    LOCAL,
    local_private,
    private_directory,
    private_directory_readonly,
)
from integrations.gen2_thin.box import IMAGE_PROFILES, Docker, Limits
from integrations.gen2_thin.executor import SUBAGENT_EXTENSION
from integrations.gen2_thin.gpu_runner import GpuJobRunner, is_shared_disk_path, remove_container_fail_closed
from integrations.gen2_thin.platform import check_deployment_parity
from integrations.gen2_thin.profile import (
    SCHEMA_VERSION as PROFILE_SCHEMA_VERSION,
    redact_policy_for_output,
    validate_dev_brief_next_path,
)
from integrations.gen2_thin.quota_routing import ROLE_SUBAGENT


def _translate_argv_for_frozen_snapshot(argv: list[str], snap_script: Path) -> list[str]:
    """Translate or fail-closed guard new CLI flags & profile fields before execve into an older frozen snapshot."""
    snap_text = snap_script.read_text(encoding="utf-8", errors="ignore")
    snap_profile_py = snap_script.resolve().parent.parent / "integrations" / "gen2_thin" / "profile.py"
    snap_profile_text = (
        snap_profile_py.read_text(encoding="utf-8", errors="ignore")
        if snap_profile_py.is_file()
        else None
    )
    has_enable_alt = "--enable-alt-worker" in snap_text
    has_alt_worker = "--alt-worker" in snap_text
    has_alt_model = "--alt-worker-model" in snap_text
    has_alt_max_calls = "--alt-worker-max-calls" in snap_text
    has_alt_key_file = "--alt-worker-key-file" in snap_text
    has_gpu_borrow_max_conc = "--gpu-borrow-max-concurrent-jobs" in snap_text
    has_profile_gpu_borrow_max_conc = (
        ("gpu_borrow_max_concurrent_jobs" in snap_profile_text)
        if snap_profile_text is not None
        else has_gpu_borrow_max_conc
    )
    disabling_alt = "--no-alt-worker" in argv
    flag_support = {
        "--alt-worker-model": has_alt_model,
        "--alt-worker-max-calls": has_alt_max_calls,
        "--alt-worker-key-file": has_alt_key_file,
    }
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if (tok == "--profile" or tok.startswith("--profile=")) and not has_profile_gpu_borrow_max_conc:
            has_inline = tok.startswith("--profile=")
            raw_prof = tok.split("=", 1)[1] if has_inline else (argv[i + 1] if i + 1 < len(argv) else "")
            prof_path = Path(raw_prof) if raw_prof else None
            sanitized_prof: Path | None = None
            if prof_path is not None and prof_path.is_file():
                try:
                    prof_doc = json.loads(prof_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    prof_doc = None
                if isinstance(prof_doc, dict) and isinstance(prof_doc.get("resources"), dict):
                    res_block = prof_doc["resources"]
                    if "gpu_borrow_max_concurrent_jobs" in res_block:
                        conc_val = res_block["gpu_borrow_max_concurrent_jobs"]
                        if conc_val is not None and conc_val != 1:
                            raise ValueError(
                                "frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs: "
                                f"frozen run snapshot does not support resources.gpu_borrow_max_concurrent_jobs={conc_val!r} > 1"
                            )
                        sanitized_doc = json.loads(json.dumps(prof_doc))
                        sanitized_doc["resources"].pop("gpu_borrow_max_concurrent_jobs", None)
                        compat_candidate = prof_path.with_name(f"{prof_path.stem}.compat-snap.json")
                        try:
                            compat_candidate.write_text(
                                json.dumps(sanitized_doc, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8",
                            )
                            sanitized_prof = compat_candidate
                        except OSError:
                            with tempfile.NamedTemporaryFile(
                                mode="w",
                                encoding="utf-8",
                                prefix="gen2-profile-compat-",
                                suffix=".json",
                                delete=False,
                            ) as tf:
                                json.dump(sanitized_doc, tf, indent=2, ensure_ascii=False)
                                tf.write("\n")
                                sanitized_prof = Path(tf.name)
            if sanitized_prof is not None:
                if has_inline:
                    out.append(f"--profile={sanitized_prof}")
                    i += 1
                else:
                    out.extend(["--profile", str(sanitized_prof)])
                    i += 2
            else:
                out.append(tok)
                if not has_inline and i + 1 < len(argv):
                    out.append(argv[i + 1])
                    i += 2
                else:
                    i += 1
            continue
        if tok == "--gpu-borrow-max-concurrent-jobs" or tok.startswith("--gpu-borrow-max-concurrent-jobs="):
            has_inline = tok.startswith("--gpu-borrow-max-concurrent-jobs=")
            raw_val = tok.split("=", 1)[1] if has_inline else (argv[i + 1] if i + 1 < len(argv) else "")
            if has_gpu_borrow_max_conc:
                out.append(tok)
                if not has_inline and i + 1 < len(argv):
                    out.append(argv[i + 1])
                    i += 2
                else:
                    i += 1
            elif str(raw_val).strip() == "1":
                i += 1 if has_inline else 2
            else:
                raise ValueError(
                    "frozen_snapshot_unsupported_gpu_borrow_max_concurrent_jobs: "
                    "frozen run snapshot does not support --gpu-borrow-max-concurrent-jobs > 1"
                )
            continue
        if tok == "--enable-alt-worker":
            if has_enable_alt:
                out.append(tok)
            elif has_alt_worker:
                out.append("--alt-worker")
            else:
                raise ValueError(
                    "frozen_snapshot_unsupported_alt_worker: frozen run snapshot does not support --enable-alt-worker / --alt-worker"
                )
            i += 1
            continue
        if tok == "--alt-worker":
            if not has_alt_worker:
                raise ValueError(
                    "frozen_snapshot_unsupported_alt_worker: frozen run snapshot does not support --alt-worker"
                )
            out.append(tok)
            i += 1
            continue
        if tok == "--no-alt-worker":
            if has_alt_worker:
                out.append(tok)
            i += 1
            continue
        if tok in ("--disable-search", "--disable-egress") and tok not in snap_text:
            # These controls already defaulted to off in bare CLI invocations of older snapshots.
            i += 1
            continue
        matched_flag = None
        has_inline_val = False
        for flag in flag_support:
            if tok == flag:
                matched_flag = flag
                break
            if tok.startswith(flag + "="):
                matched_flag = flag
                has_inline_val = True
                break
        if matched_flag is not None:
            if flag_support[matched_flag]:
                out.append(tok)
                if not has_inline_val and i + 1 < len(argv):
                    out.append(argv[i + 1])
                    i += 2
                else:
                    i += 1
            elif disabling_alt:
                i += 1 if has_inline_val else 2
            else:
                raise ValueError(
                    f"frozen_snapshot_unsupported_alt_worker_flag: frozen run snapshot does not support {matched_flag}"
                )
            continue
        out.append(tok)
        i += 1
    return out


_DOCKER_NOT_FOUND_RE = re.compile(r"No such (?:container|object)\b", re.IGNORECASE)


def _docker_cmd(docker, *args: str) -> list[str]:
    command_fn = getattr(docker, "command", None)
    if callable(command_fn):
        return list(command_fn(args))
    ssh = tuple(getattr(docker, "ssh", ()))
    return [*ssh, shlex.join(args)] if ssh else list(args)


def _probe_container_removed(docker, container_name: str) -> str:
    """Return 'removed', 'exists', or 'unknown' (fail-closed on SSH 255, timeout, or daemon error)."""
    cmd = _docker_cmd(docker, "docker", "inspect", container_name)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if res.returncode == 0:
        return "exists"
    if res.returncode == 255:
        return "unknown"
    if _DOCKER_NOT_FOUND_RE.search(res.stderr or ""):
        return "removed"
    return "unknown"


def _verify_container_stopped_and_removed(docker, container_name: str | None) -> bool:
    """Verify container is stopped & removed on teardown (fail-closed on SSH 255 / timeout / unknown)."""
    if not container_name:
        return True
    try:
        docker.stop(container_name)
    except Exception:
        pass
    state = _probe_container_removed(docker, container_name)
    if state == "removed":
        return True
    if state == "unknown":
        return False
    # Confirmed still exists — force remove and re-verify fail-closed
    rm_cmd = _docker_cmd(docker, "docker", "rm", "-f", container_name)
    try:
        rm_res = subprocess.run(
            rm_cmd,
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if rm_res.returncode == 255:
        return False
    if rm_res.returncode != 0 and not _DOCKER_NOT_FOUND_RE.search(rm_res.stderr or ""):
        return False
    return _probe_container_removed(docker, container_name) == "removed"


def _finalize_outer_container_cleanup(
    *,
    docker,
    ledger,
    state_path: Path,
    runner,
    host,
    run_name: str,
    worker_host: str,
    consumer_alive: bool,
) -> dict | None:
    """Verify container removal on exit, release any active GPU lease before clearing identity, and persist RUN.json."""
    cname = getattr(runner, "name", None) or getattr(host, "container", None)
    saved_state = {}
    if state_path.is_file():
        with suppress(Exception):
            saved_state = read_object(state_path, "thin run state")
    target_container = cname or saved_state.get("container_name") or saved_state.get("container_id")
    cleaned = _verify_container_stopped_and_removed(docker, target_container)

    lease = getattr(runner, "lease", None) or getattr(host, "lease", None) or saved_state.get("lease")
    lookup_name = cname or saved_state.get("container_name")
    if lease is None and ledger is not None and lookup_name:
        with suppress(Exception):
            lease = ledger.for_container(saved_state.get("host") or worker_host, run_name, lookup_name)

    lease_released = True
    if lease and ledger is not None:
        if cleaned:
            inspect_fn = (
                docker.inspect
                if callable(getattr(docker, "inspect", None))
                else (lambda cid: _probe_container_removed(docker, cid))
            )
            release_reason = str(saved_state.get("research_stop") or "outer_cleanup_verified")
            try:
                lease_released = bool(ledger.release_container(lease, inspect_fn, reason=release_reason))
            except Exception:
                lease_released = False
            if lease_released:
                if runner is not None:
                    runner.lease = None
                if host is not None:
                    host.lease = None
        else:
            lease_released = False

    if not consumer_alive and state_path.is_file():
        state = read_object(state_path, "thin run state")
        box_stopped = bool(cleaned and lease_released) if target_container else bool(state.get("box_stopped", True))
        updated = {
            **state,
            "box_stopped": box_stopped,
            "container_name": None if box_stopped else (cname or state.get("container_name")),
            "container_id": None if box_stopped else state.get("container_id"),
            "lease": None if (box_stopped and lease_released) else (lease or state.get("lease")),
            "writer_exited_at": time.time(),
        }
        if box_stopped and state.get("cleanup_error"):
            updated["cleanup_verified_by_outer"] = True
        write_object(state_path, updated)
        return updated
    return None


def _validate_workspace_shared_disk(run_dir: Path | None, *, worker: str, gpu_borrow_mode: str) -> None:
    """Shared workspace location validator used identically by --preflight-only and run()."""
    if run_dir is None:
        return
    if is_shared_disk_path(run_dir, shared_root=DISK4):
        return
    if worker != "gpu16":
        raise ValueError("remote workspaces must be on shared disk4")
    if gpu_borrow_mode == "cpu_dynamic_borrow":
        raise ValueError(
            f"cross_host_gpu_borrow_requires_shared_disk4: cpu_dynamic_borrow run_dir must be under shared disk4 ({DISK4})"
        )


def _resolve_gpu_contract(base_contract: GpuContract | None, args) -> GpuContract:
    """Merge contract GPU floor with profile/CLI min_free_gib & gpus (never looser than contract)."""
    req_min_free = float(getattr(args, "min_free_gib", 16.0))
    if getattr(args, "gpu_borrow_mode", "dedicated") == "cpu_dynamic_borrow":
        if base_contract is not None:
            return base_contract
        return GpuContract(max(req_min_free, 1.0), gpu_count=1)
    req_gpus = int(getattr(args, "gpus", 1) or 1)
    if base_contract is None:
        return GpuContract(req_min_free, gpu_count=req_gpus)
    if req_gpus < int(base_contract.gpu_count):
        raise ValueError(
            f"requested gpus={req_gpus} is below frozen contract requirement gpu_count={base_contract.gpu_count}"
        )
    return GpuContract(
        min_free_gib=max(float(base_contract.min_free_gib), req_min_free),
        gpu_model_allowlist=base_contract.gpu_model_allowlist,
        gpu_count=max(int(base_contract.gpu_count), req_gpus),
    )


def setup(args, run, private, box, *, existing=None):
    now = time.time()
    config = {"task": args.task}
    if args.task != "kaggle":
        raise ValueError(f"unsupported task: {args.task!r}")
    if args.dry_run or args.mode != "live":
        raise ValueError("Kaggle launch requires the explicit live contract")
    raw_contract = load_contract(private_file(args.kaggle_contract))
    judge_config = (
        read_object(private_file(args.platform_config), "platform config")
        if args.platform_config
        else {}
    )
    pts = ("accounts_file", "selection_evidence", "approvals")
    for name in pts:
        if judge_config.get(name):
            local_private(judge_config[name])
    controls_pre = resolve_launch_controls(args, task=KaggleTask(**raw_contract))
    ntl_online_pool = _uses_ntl_online_test_pool(raw_contract, getattr(args, "_profile", None))
    _apply_final_submission_override(judge_config, controls_pre["submission"])
    ordered_accounts = controls_pre["submission"]["accounts"]
    if controls_pre["submission"]["effective_enabled"] and not args.platform_config:
        raise ValueError("platform_config is required when submission is enabled")
    account_profiles = _bind_submission_pool(raw_contract, getattr(args, "_profile", None), judge_config, ordered_accounts)
    if ordered_accounts:
        raw_contract = _apply_account_order_to_task_dict(
            raw_contract,
            ordered_accounts,
            judge_config=judge_config,
            allow_main_account_explicit_ack=bool(controls_pre["submission"].get("allow_main_account_explicit_ack", False)),
            account_profiles=account_profiles,
        )
    task = KaggleTask(**raw_contract)
    sentinel_ok, sentinel_err = check_data_ready_sentinel(task.data_ready_sentinel)
    if not sentinel_ok:
        raise ValueError(sentinel_err)
    binding = task.binding(validate_private=private_directory)
    check_deployment_parity(binding)
    if args.pi_api != task.pi_api and args.pi_api is not None:
        raise ValueError("Kaggle Pi API differs from the frozen contract")
    args.pi_api = task.pi_api
    if args.auth_mode != task.auth_mode:
        raise ValueError(
            f"auth_mode mismatch: profile/CLI auth_mode={args.auth_mode!r} != contract auth_mode={task.auth_mode!r}"
        )
    frozen_policy_doc = None
    if getattr(args, "resume", False) and (private / "LAUNCH_POLICY.json").is_file():
        frozen_policy_doc = read_object(private / "LAUNCH_POLICY.json", "frozen launch policy")
    _apply_subagent_capacity(args, task, frozen_policy_doc)
    if task.type == "type_c":
        if frozen_policy_doc is not None and "type_c_require_baseline_sources" not in frozen_policy_doc:
            if isinstance(task.type_c, dict) and "require_baseline_sources" in task.type_c:
                args._type_c_require_baseline_sources = bool(task.type_c["require_baseline_sources"])
            else:
                args._type_c_require_baseline_sources = True
        else:
            args._type_c_require_baseline_sources = bool((task.type_c or {}).get("require_baseline_sources", False))
    else:
        args._type_c_require_baseline_sources = None
    raw_readonly, excluded_carryover = _resolve_kaggle_readonly_mounts(
        task.readonly or {},
        controls_pre["startpoint"],
        frozen_policy_doc=frozen_policy_doc,
        explicit_memory="memory" in (getattr(args, "_profile", None) or {}),
    )
    args._excluded_carryover_mounts = excluded_carryover
    args._effective_readonly_mounts = {k: str(Path(v).resolve()) for k, v in sorted(raw_readonly.items())}
    mounts = public_mounts(raw_readonly, run, private, box)
    runtime_aliases, _ = _kaggle_runtime_mounts(task, mounts)
    mounts.update(runtime_aliases)
    rules = Path(private_file(args.rules)).read_text() if args.rules else ""
    if not rules:
        raise ValueError("Kaggle requires frozen competition rules")
    ban_reason = _contract_forbids_platform_submission(
        task, profile=getattr(args, "_profile", None), rules_path=args.rules, rules_text=rules
    )
    if ban_reason is not None and (controls_pre["submission"]["effective_enabled"] or getattr(args, "enable_platform", False)):
        raise ValueError(f"platform_submissions_disabled_by_contract: {ban_reason}")
    if account_profiles is not None:
        accounts_path = private / "KAGGLE_ACCOUNTS.json"
        write_object(accounts_path, {"accounts": account_profiles})
        judge_config["accounts_file"] = str(accounts_path)
        rules = _pool_rules(rules, ordered_accounts, legacy=ntl_online_pool)
    platform_cfg_out = dict(judge_config)
    platform_cfg_out["allow_main_account_explicit_ack"] = bool(
        controls_pre["submission"].get("allow_main_account_explicit_ack", False)
    )
    kaggle_dict = asdict(task)
    for optional in ("workspace_snapshot", "gpu_borrow_exclude"):
        if kaggle_dict.get(optional) is None:
            kaggle_dict.pop(optional, None)
    if ntl_online_pool:
        kaggle_dict.update(platform_submissions_disabled=False, online_submit_allowed=True, enable_platform=True)
        kaggle_dict.pop("platform_submissions_disabled_reason", None)
    if kaggle_dict.get("enable_platform") is None:
        kaggle_dict.pop("enable_platform", None)
    if kaggle_dict.get("max_concurrent_subagents") is None:
        kaggle_dict.pop("max_concurrent_subagents", None)
    config.update(kaggle=kaggle_dict, platform=platform_cfg_out)
    if task.type == "type_c":
        config["validation_lock_sha256"] = binding.lock.version
    ruler = (task.metric, binding.schema.document["fold"], binding.schema.document["seed"])
    round_submission_end = min(task.submission_end, now + args.seconds)
    effective_seal = max(args.seal_buffer, task.seal_buffer_sec)
    round_research_end = min(task.research_end, round_submission_end - effective_seal)
    seed_source, isolated_clean_seed = _enforce_kaggle_greenfield_seed(controls_pre["startpoint"], binding, existing=existing)
    args._isolated_clean_seed = isolated_clean_seed
    return (config, mounts, seed_source, task.t0_entry, binding.lock.direction, ruler, round_research_end,
            round_submission_end, rules, task.model_budget, binding)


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
            if hasattr(ledger, "snapshot"):
                active_res, borrow_slots = ledger.snapshot()
            else:
                state = ledger._load()
                active_res = [r for r in state.get("reservations", {}).values() if r.get("active")]
                borrow_slots = list(state.get("borrow_slots", {}).values())
            reservations = tuple(active_res) + tuple(
                {
                    **slot,
                    "active": slot.get("active", True) is not False,
                    "host": str(slot.get("host") or "").lower(),
                    "index": slot.get("gpu_index", slot.get("index")),
                    "uuid": slot.get("gpu_uuid", slot.get("uuid")),
                }
                for slot in borrow_slots
            )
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


def preflight_only(args, *, clock=time.time) -> dict:
    """Strictly read-only launch preflight (no Docker, no GPU lease, no disk state mutation, no secrets)."""
    profile = getattr(args, "_profile", None)
    errors: list[str] = []
    warnings: list[str] = list(profile.get("warnings", ())) if isinstance(profile, dict) else []
    now = float(clock())
    schema_version = PROFILE_SCHEMA_VERSION if profile is not None else "gen2-launch-policy/v1"
    line = profile["line"] if profile is not None else ("kaggle-live" if args.task == "kaggle" else args.task)

    task = None
    binding = None
    judge_config: dict = {}
    rules = ""
    budget_config: dict = {}
    seed_artifact = "candidate"
    entry = ""
    research_end = now + max(1, int(args.seconds) - int(args.seal_buffer))
    submission_end = now + int(args.seconds)
    mounted_readonly: list[dict] = []
    excluded_carryover: list[str] = []

    if args.task == "kaggle":
        if args.mode != "live":
            errors.append("Kaggle launch requires mode='live'")
        if not args.kaggle_contract:
            errors.append("missing kaggle_contract path")
        else:
            try:
                raw_contract = load_contract(private_file(args.kaggle_contract))
                task = KaggleTask(**raw_contract)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append(f"kaggle_contract invalid: {exc}")
        if args.platform_config:
            try:
                judge_config = read_object(private_file(args.platform_config), "platform config")
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"platform_config invalid: {exc}")
        if args.rules:
            try:
                rules = Path(private_file(args.rules)).read_text(encoding="utf-8")
                if not rules.strip():
                    errors.append("rules file is empty")
            except (OSError, ValueError) as exc:
                errors.append(f"rules invalid: {exc}")
        else:
            errors.append("Kaggle requires frozen competition rules")
    elif not args.task:
        errors.append("missing --task (specify --task kaggle or provide --profile)")
    else:
        errors.append(f"unsupported task: {args.task!r}")

    try:
        controls = resolve_launch_controls(args, task=task)
    except (OSError, ValueError, TypeError) as exc:
        return redact_policy_for_output({
            "ok": False,
            "errors": [*errors, str(exc)],
            "warnings": warnings,
            "schema_version": schema_version,
            "line": line,
            "purity_tag": profile["purity_tag"] if profile is not None else None,
            "resolved_policy": None,
            "mounted_readonly_files": [],
            "opening_md_preview": None,
        })

    sp_ctrl = controls["startpoint"]
    nr_ctrl = controls["network_research"]
    sub_ctrl = controls["submission"]
    errors.extend(_live_network_errors(args, nr_ctrl))
    _apply_final_submission_override(judge_config, sub_ctrl)
    is_resume = bool(sp_ctrl["mode"] == "resume" or getattr(args, "resume", False))
    args._gpu_borrow_exclude = task.gpu_borrow_exclude if task else None
    if task and task.workspace_snapshot is not None:
        args._workspace_snapshot = task.workspace_snapshot
        if not is_resume:
            try:
                workspace_restore.resolve(args, task, controls)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"workspace snapshot invalid: {exc}")

    frozen_doc: dict | None = None
    frozen_run_state: dict | None = None
    frozen_opening_text: str | None = None
    if is_resume:
        resume_dir = Path(sp_ctrl["resume_run_dir"]) if sp_ctrl.get("resume_run_dir") else args.run_dir
        if resume_dir is None:
            errors.append("resume requires run_dir or startpoint.resume_run_dir")
        else:
            resume_priv = Path(args.state_root) / identifier(Path(resume_dir).name)
            priv_receipt = resume_priv / "LAUNCH_POLICY.json"
            if not priv_receipt.is_file():
                errors.append(f"resume LAUNCH_POLICY.json not found: {priv_receipt}")
            else:
                try:
                    frozen_doc = read_object(priv_receipt, "frozen launch policy")
                except (OSError, ValueError) as exc:
                    errors.append(f"resume LAUNCH_POLICY.json invalid: {exc}")
            run_json = resume_priv / "RUN.json"
            if run_json.is_file():
                try:
                    frozen_run_state = read_object(run_json, "frozen run state")
                    if frozen_run_state.get("phase") == "sealed":
                        errors.append("resume target run is already sealed")
                    if frozen_run_state.get("research_end") is not None:
                        research_end = float(frozen_run_state["research_end"])
                    if frozen_run_state.get("submission_end") is not None:
                        submission_end = float(frozen_run_state["submission_end"])
                except (OSError, ValueError, TypeError) as exc:
                    errors.append(f"resume RUN.json invalid: {exc}")
            frozen_opening_file = Path(resume_dir) / "public-config" / "OPENING.md"
            if frozen_opening_file.is_file():
                try:
                    frozen_opening_text = frozen_opening_file.read_text(encoding="utf-8")
                except OSError:
                    frozen_opening_text = None

    # Validate explicit worker against effective GPU contract (read-only, shared with run())
    is_cpu_dynamic_borrow = getattr(args, "gpu_borrow_mode", "dedicated") == "cpu_dynamic_borrow"
    gpu_borrow_mode = str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")
    gpu_borrow_allow_idle = bool(getattr(args, "gpu_borrow_allow_idle_serving", False))
    try:
        gpu_borrow_max_conc = _validate_gpu_borrow_max_concurrent_jobs(
            getattr(args, "gpu_borrow_max_concurrent_jobs", 1)
        )
    except ValueError as exc:
        errors.append(str(exc))
        gpu_borrow_max_conc = 1
    if (is_cpu_dynamic_borrow or gpu_borrow_allow_idle or gpu_borrow_max_conc > 1) and (args.mode != "live" or getattr(args, "dry_run", False)):
        errors.append("dynamic_gpu_borrow_requires_live_mode: dynamic GPU borrow requires live mode (non-dry-run)")
    if gpu_borrow_max_conc > 1 and not is_cpu_dynamic_borrow:
        errors.append("gpu_borrow_max_concurrent_jobs > 1 requires gpu_borrow_mode='cpu_dynamic_borrow'")
    try:
        pre_gpu = False if is_cpu_dynamic_borrow else bool(args.gpu or args.task == "kaggle" or (args.gpus or 0) > 1 or args.gpu_indices)
        gpu_contract = _resolve_gpu_contract(task.gpu_contract if task is not None else None, args)
        if args.worker != "auto":
            resolve_worker(args.worker, contract=gpu_contract, gpu=pre_gpu)
        _validate_workspace_shared_disk(args.run_dir, worker=args.worker, gpu_borrow_mode=gpu_borrow_mode)
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"worker/gpu check failed: {exc}")

    account_profiles = None
    ntl_online_pool = task is not None and _uses_ntl_online_test_pool(task, profile)
    if task is not None:
        sub_ban_reason = _contract_forbids_platform_submission(
            task, profile=getattr(args, "_profile", None), rules_path=args.rules, rules_text=rules
        )
        if sub_ban_reason is not None and (sub_ctrl["effective_enabled"] or sub_ctrl.get("enabled") or getattr(args, "enable_platform", False)):
            errors.append(f"platform_submissions_disabled_by_contract: {sub_ban_reason}")
        ordered_accounts = list(sub_ctrl["accounts"]) if (sub_ctrl["effective_enabled"] and sub_ban_reason is None) else []
        if sub_ctrl["effective_enabled"] and sub_ban_reason is None and not args.platform_config:
            errors.append("platform_config is required when submission is enabled")
        if task.type not in ("csv", "direct_zip"):
            missing_plat_keys = [k for k in ("platform_python", "accounts_file") if not judge_config.get(k)]
            if not args.platform_config or missing_plat_keys:
                msg = (
                    "type_c_staged_smoke_requires_platform_config: Type C delivery validation requires platform_config "
                    "(platform_python, accounts_file) for staged smoke"
                )
                if is_cpu_dynamic_borrow:
                    errors.append(msg)
                else:
                    warnings.append(msg)
        if ordered_accounts:
            try:
                account_profiles = _bind_submission_pool(task, profile, judge_config, ordered_accounts)
                updated_dict = _apply_account_order_to_task_dict(
                    asdict(task),
                    ordered_accounts,
                    judge_config=judge_config,
                    allow_main_account_explicit_ack=bool(sub_ctrl.get("allow_main_account_explicit_ack", False)),
                    account_profiles=account_profiles,
                )
                task = KaggleTask(**updated_dict)
            except (OSError, ValueError, TypeError) as exc:
                errors.append(str(exc))
        try:
            # Strictly read-only private directory check (never calls mkdir!)
            binding = task.binding(validate_private=private_directory_readonly)
            check_deployment_parity(binding)
            if frozen_run_state is not None and task.type == "type_c":
                _validate_resume_type_c_ruler(frozen_run_state, binding.t0_dev_score)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"task binding/parity failed: {exc}")
        sentinel_ok, sentinel_err = check_data_ready_sentinel(task.data_ready_sentinel)
        if not sentinel_ok:
            errors.append(sentinel_err)
        _apply_subagent_capacity(args, task, frozen_doc)
        if args.pi_api is not None and args.pi_api != task.pi_api:
            errors.append(f"pi_api mismatch: {args.pi_api!r} != contract {task.pi_api!r}")
        else:
            args.pi_api = task.pi_api
        if args.auth_mode != task.auth_mode:
            errors.append(f"auth_mode mismatch: profile/CLI auth_mode={args.auth_mode!r} != contract auth_mode={task.auth_mode!r}")
        try:
            budget_config = _apply_profile_budget_caps(dict(task.model_budget), args)
        except (ValueError, TypeError) as exc:
            errors.append(f"budget cap invalid: {exc}")
            budget_config = dict(task.model_budget)
        model_info = budget_config.get("pricing") or {}
        if getattr(args, "model", None) and model_info.get("model") and args.model != model_info["model"]:
            errors.append(f"model mismatch: {args.model!r} != contract/budget {model_info['model']!r}")
        if frozen_run_state is None:
            round_submission_end = min(task.submission_end, now + int(args.seconds))
            effective_seal = max(int(args.seal_buffer), int(task.seal_buffer_sec))
            research_end = min(task.research_end, round_submission_end - effective_seal)
            submission_end = round_submission_end
        if now >= research_end and not is_resume:
            errors.append("research deadline already passed")
        try:
            t0_source, isolated_clean = _enforce_kaggle_greenfield_seed(
                sp_ctrl, binding, warnings=warnings, existing=frozen_run_state,
            )
        except (OSError, ValueError, KeyError) as exc:
            t0_source = None
            errors.append(f"startpoint invalid: {exc}")
        if t0_source is not None and not (frozen_run_state is not None and isolated_clean):
            if not t0_source.exists():
                errors.append(f"startpoint path not found: {t0_source}")
            else:
                seed_artifact = "candidate" if t0_source.is_dir() else t0_source.name
        entry = task.t0_entry
        raw_readonly, excluded_carryover = _resolve_kaggle_readonly_mounts(
            task.readonly or {},
            sp_ctrl,
            frozen_policy_doc=frozen_doc,
            explicit_memory="memory" in (profile or {}),
        )
        args._excluded_carryover_mounts = excluded_carryover
        args._effective_readonly_mounts = {
            k: (str(Path(v).resolve()) if Path(v).exists() else str(v))
            for k, v in sorted(raw_readonly.items())
        }
        try:
            run_p = Path(args.run_dir).resolve() if args.run_dir else None
            priv_p = (Path(args.state_root) / identifier(run_p.name)).resolve() if run_p is not None else None
            public = _validate_public_mount_paths(raw_readonly, run_p, priv_p, box=None)
            aliases, args._turn0_plan = _kaggle_runtime_mounts(task, public)
            args._turn0_mounts = {**public, **aliases}
            mounted_readonly.extend({"container_path": target, "host_path": str(source), "kind": "public_data"}
                                    for target, source in sorted(aliases.items()))
        except (OSError, ValueError) as exc:
            errors.append(f"readonly mount invalid: {exc}")
        for key, src in sorted(raw_readonly.items()):
            src_path = Path(src)
            if not src_path.exists():
                errors.append(f"readonly mount {key!r} does not exist: {src}")
            mounted_readonly.append({
                "container_path": f"/inputs/{key}",
                "host_path": str(src_path.resolve()) if src_path.exists() else str(src),
                "kind": "public_data",
            })
        if account_profiles is None and sub_ctrl["effective_enabled"] and judge_config.get("accounts_file"):
            acct_file = Path(judge_config["accounts_file"])
            if not acct_file.is_file():
                errors.append(f"accounts_file not found: {acct_file}")
            else:
                try:
                    acct_doc = read_object(private_file(acct_file), "GPU16 Kaggle account profiles")
                    profiles_map = {str(k).lower(): v for k, v in (acct_doc.get("accounts") or {}).items()}
                    for acct in ordered_accounts:
                        if acct not in profiles_map:
                            errors.append(f"account {acct!r} missing from accounts_file")
                        else:
                            tf = Path(profiles_map[acct].get("token_file") or "")
                            if not tf.is_absolute() or not tf.is_file():
                                errors.append(f"token_file missing for account {acct!r}")
                except (OSError, ValueError, TypeError) as exc:
                    errors.append(f"accounts_file check failed: {exc}")
    else:
        try:
            budget_config = _apply_profile_budget_caps(budget_config, args)
        except (ValueError, TypeError) as exc:
            errors.append(f"budget cap invalid: {exc}")

    # Validate gateway env files existence (read-only, zero key values emitted)
    if args.auth_mode == "gateway" and not getattr(args, "dry_run", False):
        if not args.gateway_env_file or not Path(args.gateway_env_file).is_file():
            errors.append(f"gateway_env_file not found: {args.gateway_env_file}")
    if args.subagent_upstream == "gateway":
        if not args.subagent_gateway_env or not Path(args.subagent_gateway_env).is_file():
            errors.append(f"subagent_gateway_env not found: {args.subagent_gateway_env}")

    memory = launch_memory.Memory()
    if binding is not None:
        try:
            memory = _resolve_memory(args, binding)
            warnings.extend(memory.summary.get("warnings", ()))
            if memory.champion:
                seed_artifact = "candidate" if memory.champion.is_dir() else memory.champion.name
        except (OSError, TypeError, ValueError, KeyError) as exc:
            errors.append(f"invalid launch memory: {exc}")
    elif (profile or {}).get("memory") is not None:
        errors.append("launch memory requires a validated task binding")

    # Validate TREE & DEV_BRIEF_NEXT paths
    tree_path = None
    if sp_ctrl["tree_enabled"]:
        if not sp_ctrl.get("tree_path"):
            warnings.append("startpoint.tree_enabled=true but tree_path is unset")
        elif is_resume and memory.summary:
            tree_path = Path(args.run_dir) / "public-config/TREE.md"
        elif not Path(sp_ctrl["tree_path"]).is_file():
            errors.append(f"tree_path not found: {sp_ctrl['tree_path']}")
        else:
            tree_path = Path(sp_ctrl["tree_path"])
    has_tree = tree_path is not None
    prior_notes = None if memory.summary else _prior_notes_dir(tree_path)
    has_dev_brief = False
    dev_brief_host_path: str | None = None
    if is_resume and memory.summary and args.dev_brief:
        has_dev_brief = True
        dev_brief_host_path = str(Path(args.run_dir) / "public-config/DEV_BRIEF.md")
    elif sp_ctrl.get("dev_brief_next_path"):
        try:
            validated_brief = validate_dev_brief_next_path(sp_ctrl["dev_brief_next_path"])
            if validated_brief:
                if not Path(validated_brief).is_file():
                    errors.append(f"dev_brief_next_path not found: {validated_brief}")
                else:
                    has_dev_brief = True
                    dev_brief_host_path = str(Path(validated_brief).resolve())
        except ValueError as exc:
            errors.append(str(exc))

    # Resolve model, vision, subagent, skills, extensions (read-only)
    model_doc = budget_config.get("pricing") if isinstance(budget_config, dict) else {}
    if not isinstance(model_doc, dict):
        model_doc = {}
    subagent_model, subagent_thinking, _extra_models, subagent_extensions = resolve_subagent_config(args, budget_config)
    resolved_vision = resolve_vision(args, model_doc, binding, subagent_model=subagent_model)
    subagent_route = None
    if subagent_model and (
        args.subagent_upstream in ("gateway", "subscription", "pool_routing")
        or (_effective_pool_routing(args) and ROLE_SUBAGENT in (_effective_pool_routing(args).get("roles") or {}))
    ) and model_doc.get("model"):
        try:
            subagent_route = resolve_subagent_upstream(
                args, budget_config, primary_model=model_doc["model"], subagent_model=subagent_model,
                run_id=Path(args.run_dir).name if args.run_dir else "preflight",
            )
        except ValueError as exc:
            errors.append(str(exc))
    public_research_allowed = bool(controls.get("public_research_allowed", False))
    alt_worker_route = resolve_alt_worker_route(
        controls, run_id=Path(args.run_dir).name if args.run_dir else "preflight", warnings=warnings,
    )
    if alt_worker_route is not None:
        try:
            _validate_alt_worker_model_disjoint(
                alt_worker_route,
                primary_model=model_doc.get("model") or getattr(args, "model", None),
                subagent_model=subagent_model,
            )
        except ValueError as exc:
            errors.append(str(exc))
    if alt_worker_route is None and (controls.get("alt_worker") or {}).get("enabled"):
        controls["alt_worker"] = {
            **controls["alt_worker"],
            "enabled": False,
            "disabled_reason": "alt_worker_key_invalid",
        }
    if alt_worker_route is not None:
        if not subagent_extensions and Path(SUBAGENT_EXTENSION).is_file():
            subagent_extensions = (str(Path(SUBAGENT_EXTENSION)),)
    eff_default_skills_dir = resolve_effective_default_skills_dir(args, frozen_doc if is_resume else None)
    eff_goal_path, eff_prior_art_dir = _skills_runtime_assets(eff_default_skills_dir)
    try:
        resolved_skills = resolve_skill_paths(
            [*(args.skill or []), *memory.skills],
            default_skills_dir=eff_default_skills_dir,
            use_default_skills=not args.no_default_skills,
            include_public_research=public_research_allowed,
        )
    except (OSError, ValueError) as exc:
        errors.append(f"skills invalid: {exc}")
        resolved_skills = ()
    using_skills_v2 = is_using_skills_v2(resolved_skills)
    write_gm_memo = False
    goal_text = load_goal_text(using_skills_v2, goal_path=eff_goal_path)
    prior_art_mounts = _prior_art_mounts(eff_prior_art_dir, public_research_allowed=public_research_allowed)
    has_prior_art = bool(prior_art_mounts)
    runtime_extensions = resolve_runtime_extensions()
    all_ext_sources = tuple(dict.fromkeys((*runtime_extensions, *subagent_extensions)))
    ext_container_paths = tuple(
        str(Path(raw).resolve()) if Path(raw).resolve().is_relative_to(DISK4 / "runtimes")
        else f"/inputs/pi-extensions/{Path(raw).name}"
        for raw in all_ext_sources
    )

    has_search = bool(nr_ctrl["l1_search"]["effective_enabled"])
    has_egress = bool(nr_ctrl["l2_egress"]["enabled"])
    egress_allow_public = bool(nr_ctrl["l2_egress"].get("allow_public", False))
    has_dr = bool(nr_ctrl["l3_dr"]["effective_enabled"])
    has_fetch = bool((nr_ctrl.get("fetch") or {}).get("enabled", False))
    has_paper = bool((nr_ctrl.get("paper") or {}).get("enabled", False))
    has_assets = controls["asset_enabled"]
    auto_assets = controls["automatic_asset_rules"] is not None
    if auto_assets:
        if args.run_dir is None or not is_shared_disk_path(args.run_dir):
            errors.append("automatic assets require a live Kaggle run on shared disk4")
        mounted_readonly.append({"container_path": "/assets", "host_path": "<run>/_asset_delivery/visible",
                                 "kind": "shared_public_assets"})
    has_gpu_borrow = bool(args.mode == "live" and not getattr(args, "dry_run", False))
    if account_profiles is not None:
        rules = _pool_rules(rules, ordered_accounts, legacy=ntl_online_pool)
    preflight_sub_ban = _contract_forbids_platform_submission(
        task, profile=getattr(args, "_profile", None), rules_path=args.rules, rules_text=rules
    )
    has_platform = bool((binding is not None or task is not None) and sub_ctrl["effective_enabled"] and preflight_sub_ban is None)
    eval_needs_oof = bool(task is not None and task.type in ("csv", "type_c"))
    eval_needs_test_pred = bool(task is not None and task.type in ("csv", "type_c"))
    alt_worker_info = (
        (alt_worker_route["name"], alt_worker_route["model"], alt_worker_route["max_calls_per_run"])
        if alt_worker_route is not None
        else None
    )
    agent_cards_preview = {}
    if not is_resume and model_doc and (subagent_model or alt_worker_route is not None):
        try:
            pi = _build_pi(
                args, model_doc, resolved_vision=resolved_vision,
                subagent_model=subagent_model, subagent_thinking=subagent_thinking,
                subagent_route=subagent_route, alt_worker_route=alt_worker_route,
            )
            agent_cards_preview = pi.render_agent_profiles(goal_text=goal_text, rules_summary=rules)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Pi agent profiles invalid: {exc}")

    # Readonly files manifest
    mounted_readonly.append({"container_path": "/inputs/gen2/OPENING.md", "host_path": "<generated>", "kind": "opening"})
    if write_gm_memo:
        mounted_readonly.append({"container_path": "/inputs/gen2/GM_MEMO.md", "host_path": "<generated>", "kind": "gm_memo"})
    mounted_readonly.append({"container_path": "/inputs/gen2/models.json", "host_path": "<generated>", "kind": "pi_config"})
    mounted_readonly.append({"container_path": "/inputs/gen2/settings.json", "host_path": "<generated>", "kind": "pi_config"})
    agent_files = []
    if subagent_model:
        agent_files.append(f"{args.subagent_name}.md")
    if alt_worker_route is not None:
        agent_files.append(f"{alt_worker_route['name']}.md")
    for filename in agent_files:
        mounted_readonly.append({
            "container_path": f"/inputs/gen2/agents/{filename}",
            "host_path": "<generated>",
            "kind": "agent_card",
        })
    if has_tree:
        mounted_readonly.append({
            "container_path": "/inputs/gen2/TREE.md",
            "host_path": str(tree_path.resolve()),
            "kind": "tree",
        })
    if prior_notes is not None:
        mounted_readonly.append({
            "container_path": "/inputs/gen2/prior-notes",
            "host_path": str(prior_notes),
            "kind": "prior_notes",
        })
    if has_dev_brief and dev_brief_host_path:
        mounted_readonly.append({
            "container_path": "/inputs/gen2/DEV_BRIEF.md",
            "host_path": dev_brief_host_path,
            "kind": "dev_brief_next" if args.task == "kaggle" else "dev_brief",
        })
    mounted_readonly.append({"container_path": "/inputs/gen2/inbox", "host_path": "<run>/inbox", "kind": "inbox"})
    if has_dr:
        mounted_readonly.append({"container_path": "/inputs/gen2/dr", "host_path": "<run>/dr", "kind": "deep_research"})
    mounted_readonly.extend(
        {"container_path": target, "host_path": str(source.resolve()), "kind": "prior_art"}
        for target, source in prior_art_mounts.items()
    )
    for idx, sk in enumerate(resolved_skills):
        mounted_readonly.append({
            "container_path": f"/inputs/skills/{idx:02d}-{sk.name}/SKILL.md",
            "host_path": str(sk),
            "kind": "skill",
        })
    driver = None
    try:
        driver = _director(args, args.run_dir)
        if driver:
            mounted_readonly.append(dict(container_path="/inputs/pi-extensions/director.mjs",
                                         host_path=str(driver), kind="pi_director"))
            window = model_doc.get("context_window") or (task.context_window if task else None)
            if window and args._context["reset_context_tokens"] > window:
                errors.append("context.reset_context_tokens exceeds Director window")
    except (OSError, ValueError, TypeError) as exc:
        errors.append(str(exc))
    for src, cpath in zip(all_ext_sources, ext_container_paths):
        mounted_readonly.append({
            "container_path": cpath,
            "host_path": str(Path(src).resolve()),
            "kind": "pi_extension",
        })

    if task is not None and task.type == "type_c":
        if is_resume and frozen_doc is not None and "type_c_require_baseline_sources" not in frozen_doc:
            if isinstance(task.type_c, dict) and "require_baseline_sources" in task.type_c:
                args._type_c_require_baseline_sources = bool(task.type_c["require_baseline_sources"])
            else:
                args._type_c_require_baseline_sources = True
        else:
            args._type_c_require_baseline_sources = bool((task.type_c or {}).get("require_baseline_sources", False))
    else:
        args._type_c_require_baseline_sources = None

    resolved_policy = build_launch_policy(
        args,
        resolved_vision=resolved_vision,
        resolved_skills=resolved_skills,
        subagent_model=subagent_model,
        subagent_thinking=subagent_thinking,
        extensions=ext_container_paths,
        subagent_route=subagent_route,
        controls=controls,
    )
    allowed_models: list[str] = []
    primary_model_name = str(model_doc.get("model") or getattr(args, "model", "") or "").strip()
    if primary_model_name:
        allowed_models.append(primary_model_name)
    for m in _extra_models:
        m_name = str(m.get("model") or "").strip() if isinstance(m, dict) else ""
        if m_name and m_name not in allowed_models:
            allowed_models.append(m_name)
    if subagent_model and subagent_model not in allowed_models:
        allowed_models.append(subagent_model)
    if alt_worker_route is not None:
        alt_m = str(alt_worker_route["model"]).strip()
        if alt_m and alt_m not in allowed_models:
            allowed_models.append(alt_m)
    non_terminal_4xx_isolated_routes = ["alt_worker"] if alt_worker_route is not None else []
    resolved_policy["allowed_models"] = allowed_models
    resolved_policy["non_terminal_4xx_isolated_routes"] = list(non_terminal_4xx_isolated_routes)
    resolved_policy["retry_policy"] = {
        "non_terminal_4xx_isolated_routes": list(non_terminal_4xx_isolated_routes),
    }
    resolved_policy["excluded_carryover_mounts"] = excluded_carryover
    resolved_policy["timing_budget"] = {
        "seconds": int(args.seconds),
        "seal_buffer": int(args.seal_buffer),
        "score_timeout": int(args.score_timeout),
        "delivery_timeout": int(args.delivery_timeout),
        "final_slots": int(resolved_policy["final_slots"]),
        "eval_concurrency": int(args.eval_concurrency),
        "early_finish": args.early_finish,
        "research_end": round(research_end, 3),
        "submission_end": round(submission_end, 3),
    }

    # On resume preflight, verify LAUNCH_POLICY.json drift read-only
    if is_resume and frozen_doc is not None:
        if bool(getattr(args, "gpu_borrow_allow_idle_serving", False)):
            if "gpu_borrow_share_scope" not in frozen_doc and bool(frozen_doc.get("gpu_borrow_allow_idle_serving", False)):
                resolved_policy["gpu_borrow_share_scope"] = "idle_serving_only"
            elif "gpu_borrow_share_scope" in frozen_doc:
                resolved_policy["gpu_borrow_share_scope"] = str(frozen_doc["gpu_borrow_share_scope"])
        try:
            compare_policy = {
                k: v for k, v in resolved_policy.items()
                if k not in ("excluded_carryover_mounts", "timing_budget", "allowed_models", "non_terminal_4xx_isolated_routes", "retry_policy")
            }
            _compare_resume_launch_policy(frozen_doc, compare_policy)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))

    preflight_platform_policy = _build_platform_policy(
        has_platform=has_platform,
        task=task,
        account_order=list(sub_ctrl["accounts"]) if has_platform else [],
        allow_test_account_final=bool(judge_config.get("allow_test_account_final", False)),
        research_end=research_end,
        submission_end=submission_end,
    )
    resolved_policy["platform_policy"] = preflight_platform_policy
    if is_resume and frozen_opening_text is not None:
        opening_preview = frozen_opening_text
    else:
        opening_preview = render_run_opening(
            handoff=getattr(args, "_handoff", None),
            rules=rules,
            deadline=research_end,
            has_tree=has_tree,
            has_prior_notes=prior_notes is not None,
            has_platform=has_platform,
            artifact=seed_artifact,
            entry=entry or "candidate",
            has_gm_memo=write_gm_memo,
            has_dev_brief=has_dev_brief,
            subagent_info=(args.subagent_name, subagent_model) if (subagent_model and subagent_extensions) else None,
            has_async_runtime=bool(runtime_extensions),
            early_finish=args.early_finish,
            has_search=has_search,
            has_fetch=has_fetch,
            has_paper=has_paper,
            has_assets=has_assets,
            automatic_assets=auto_assets,
            remote_assets=auto_assets and controls["automatic_asset_rules"]["allow_remote_fetch"],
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
            platform_policy=preflight_platform_policy,
            type_c=task.type_c if task else None,
            task_round_id=task.round_id if task else None,
            restored=bool(getattr(args, "_workspace_snapshot", None)), started_at=now,
        ) + memory.opening()

    if getattr(args, "_handoff", None):
        try:
            extra = _handoff_mounts(args, [m["container_path"] for m in mounted_readonly])
            for target, source in [*extra.items(), ("/usr/local/bin/rsi", args._handoff["cli"])]:
                mounted_readonly.append({"container_path": target, "host_path": str(source), "kind": "solver_handoff"})
        except ValueError as exc:
            errors.append(str(exc))
    if memory.summary:
        try:
            extra = memory.frozen_mounts(Path(args.run_dir), resume=True) if is_resume else _memory_mounts(
                memory, {m["container_path"]: Path(m["host_path"]) for m in mounted_readonly})
            extra.update({"/inputs/gen2/" + rel: path for rel, path in memory.files.items()})
            if memory.handoff:
                extra["/usr/local/bin/rsi"] = memory.handoff["cli"]
            mounted_readonly.extend(dict(container_path=k, host_path=str(v), kind="memory") for k, v in extra.items())
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    for key in ("memory_bindings", "memory_tree_path", "memory_cli"):
        resolved_policy.pop(key, None)
    return redact_policy_for_output({
        "memory_summary": memory.summary,
        "post_run_executor": "external_caller_not_scheduled_by_kaggle_runner",
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "schema_version": schema_version,
        "line": line,
        "purity_tag": sp_ctrl["purity_tag"],
        "resolved_policy": resolved_policy,
        "mounted_readonly_files": mounted_readonly,
        "opening_md_preview": opening_preview,
        "agent_cards_preview": agent_cards_preview,
        "can_context_reset": bool(driver and not errors),
        "context": getattr(args, "_context", None),
    })


def run_turn0_smoke(args):
    plan = getattr(args, "_turn0_plan", None)
    if plan is None or args.worker == "auto":
        raise ValueError("Turn-0 smoke requires a declared Type C environment and an explicit worker")
    image = args.image or IMAGE_PROFILES[args.image_profile]
    site = SITES[args.worker]
    primary = Docker(image, ssh=() if args.worker == "gpu16" else site.ssh,
                     python_env=args.python_env, image_profile=args.image_profile)
    expected = read_object(args.image_manifest, "image manifest") if args.image_manifest else None
    image_id = verify_worker_image(primary, expected, worker=args.worker)
    limits = Limits(cpus=2, memory_gib=4, shm_gib=1, pids=128)
    source = Path(turn0_probe.__file__).read_text(encoding="utf-8")
    command = ["python", "-B", "-c", source, json.dumps(plan)]
    mounts = args._turn0_mounts
    results = {}
    with tempfile.TemporaryDirectory(prefix="gen2-turn0-", dir=DISK4 if primary.ssh else LOCAL) as tmp:
        root = Path(tmp)
        for directory in ("work", "primary", "borrow", "sockets"):
            (root / directory).mkdir()
        borrower = GpuJobRunner(root, root / "private", enabled=False, public_mounts=mounts, limits=limits,
                                image=image, image_profile=args.image_profile, local_host="gpu16",
                                ledger=GpuLedger(root / "unused-ledger.json"))
        borrowed = borrower._make_docker(args.worker)
        for role, docker in (("primary", primary), ("borrow", borrowed)):
            name = "rsi-turn0-" + role + "-" + uuid4().hex[:12]
            start = time.monotonic()
            try:
                if role == "primary":
                    container = docker.create(name, command, work=root / "work", scratch=root / role,
                                              sockets=root / "sockets", public=mounts, assets={}, limits=limits)
                else:
                    container = borrower._create_ephemeral_container(
                        docker, host=args.worker, container_name=name, command=command,
                        scratch=root / role, card=None, timeout_sec=90,
                    )
                finished = docker.read(("docker", "start", "-a", container), timeout=95)
                if finished.returncode or not finished.stdout.strip():
                    raise RuntimeError(f"Turn-0 {role} container failed before returning an environment receipt")
                receipt = json.loads(finished.stdout.strip().splitlines()[-1])
                results[role] = {**receipt, "wall_sec": round(time.monotonic() - start, 3)}
            finally:
                removed, detail = remove_container_fail_closed(docker, name)
                if not removed:
                    raise RuntimeError(f"Turn-0 {role} container cleanup unverified ({name}): {detail}")
    return {"worker": args.worker, "image_id": image_id, "gpu_devices_requested": 0,
            "ok": all(receipt["ok"] for receipt in results.values()), "roles": results}
