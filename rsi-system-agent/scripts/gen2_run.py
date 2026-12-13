#!/usr/bin/env python3
"""Run the Gen 2 Docker Pi arm with GPU16-only judging and platform state."""

from contextlib import ExitStack, suppress
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from threading import Event, Lock
import time
from uuid import uuid4
import argparse
import hashlib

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
from integrations.gen2_ops.kaggle_bridge import KaggleBridge
from integrations.gen2_ops.kaggle_public_fetch import (
    DEFAULT_KAGGLE_POOL_PATH,
    _entry_is_enabled,
    _entry_is_main_account,
    _load_private_pool_entries,
    resolve_kaggle_read_token_file,
)
from integrations.gen2_ops.kaggle_task import KaggleTask, load_contract
from integrations.gen2_ops import launch_memory, workspace_restore
from integrations.gen2_ops.public_asset import PublicAssetVerifier, automatic_rules
from integrations.gen2_ops.research_tools import PaperSearch, WebFetch, WebSearch
from integrations.gen2_ops.subscription_auth import Subscription, TokenStore, TOKEN_STORE
from integrations.gen2_thin import __version__ as GEN2_THIN_VERSION
from integrations.gen2_thin._gpu import GpuContract, GpuLedger
from integrations.gen2_thin.assets import AssetDelivery, Assets, record_public_asset
from integrations.gen2_thin.boundary import (
    DISK4,
    LOCAL,
    STATE,
    disjoint,
    local_private,
    private_directory,
    private_directory_readonly,
    run_paths,
    writer,
)
from integrations.gen2_thin.batch_llm import BatchLLM, DEFAULT_BATCH_LLM, resolve_batch_llm
from integrations.gen2_thin.board import board_summary, publish_board, write_late_scores
from integrations.gen2_thin.box import DEFAULT_IMAGE, IMAGE_PROFILES, Docker, Limits
from integrations.gen2_thin.deep_research import (
    DEFAULT_GATEWAY_HEALTH_URL,
    DEFAULT_JOB_TIMEOUT_SEC,
    DEFAULT_MAX_DR_PER_DAY,
    DEFAULT_MAX_DR_PER_RUN,
    DEFAULT_MIN_REMAINING_SEC,
    DEFAULT_WEB_RESEARCH_BIN,
    LIVE_DEFAULT_DR_PROVIDER,
    LIVE_DEFAULT_MAX_DR_PER_RUN,
    DeepResearchManager,
    DisabledDRAdapter,
    ensure_dr_dir,
    DR_PROVIDERS,
    resolve_dr_providers,
)
from integrations.gen2_thin.egress_gate import (
    DEFAULT_BLOCKED_DOMAINS,
    DEFAULT_DIRECT_DOMAINS,
    DEFAULT_PROXY_URL,
    EgressGate,
    format_proxy_url,
    parse_proxy_url,
)
from integrations.gen2_thin.eval_queue import EvalQueue
from integrations.gen2_thin.context import context_command
from integrations.gen2_thin.executor import (
    PI_EXTENSIONS_DIR,
    DEFAULT_GOAL_TEXT,
    DEFAULT_RUNTIME_EXTENSIONS,
    ENDPOINT,
    SUBAGENT_EXTENSION,
    THINKING_LEVELS,
    Pi,
    is_vision_capable_model,
    opening,
    pi_extensions_sha256,
)
from integrations.gen2_thin.gpu_runner import GpuJobRunner, is_shared_disk_path, remove_container_fail_closed
from integrations.gen2_thin import turn0_probe
from integrations.gen2_thin.inbox import append_note, ensure_inbox_dir
from integrations.gen2_thin.model_budget import Pricing, decimal, default_accepted_upstream_models
from integrations.gen2_thin.model_relay import (
    GatewayAuthFallback,
    GatewayTransport,
    ModelGatewayRoute,
    ModelRelay,
    RequestBudget,
    SocketTransport,
    is_same_transport_route,
    read_single_line_key_file,
    serve,
)
from integrations.gen2_thin.profile import (
    ALLOWED_ALT_WORKER_MODELS,
    DEFAULT_ALT_WORKER_KEY_FILE,
    DEFAULT_ALT_WORKER_MAX_CALLS,
    DEFAULT_ALT_WORKER_MAX_CONCURRENT,
    DEFAULT_ALT_WORKER_MIN_CREDITS,
    DEFAULT_ALT_WORKER_MODEL,
    DEFAULT_ALT_WORKER_ORIGIN,
    DEFAULT_ALT_WORKER_QUOTA_URL,
    DEFAULT_MAX_CONCURRENT_SUBAGENTS,
    GPU_BORROW_MODES,
    DEFAULT_L1_MAX_CALLS,
    MAIN_ACCOUNT_NAME,
    SCHEMA_VERSION as PROFILE_SCHEMA_VERSION,
    filter_greenfield_readonly,
    load_profile,
    redact_policy_for_output,
    resolve_task_timeouts,
    resolve_asset_controls,
    validate_alt_worker_key_file_path,
    validate_dev_brief_next_path,
    validate_resume_policy,
    validate_submission_accounts,
)
from integrations.gen2_thin.telemetry_export import default_telemetry_dir

KAGGLE_DEFAULT_ALT_WORKER_MODEL = "claude-opus-5-5"
assert KAGGLE_DEFAULT_ALT_WORKER_MODEL in ALLOWED_ALT_WORKER_MODELS
DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV = Path("~/.config/rsi-secrets/rsi-lab-kaggle-provider.env")
KAGGLE_SOL_SUBAGENT_FALLBACK_MODELS = frozenset({
    "gpt-6.2-sol",
    "phanrouter-PR-O-6.2-sol",
})
KAGGLE_SOL_FALLBACK_UPSTREAM_MODEL = "gpt-6.2-sol"
DEFAULT_SOL_FALLBACK_ORIGIN = DEFAULT_ALT_WORKER_ORIGIN
DEFAULT_SOL_FALLBACK_KEY_FILE = DEFAULT_ALT_WORKER_KEY_FILE
DEFAULT_SOL_FALLBACK_QUOTA_URL = DEFAULT_ALT_WORKER_QUOTA_URL
DEFAULT_SOL_FALLBACK_MIN_CREDITS = DEFAULT_ALT_WORKER_MIN_CREDITS
from integrations.gen2_thin.platform import Submissions, check_deployment_parity, closeout_platform, kaggle_platform
from integrations.gen2_thin.progress import is_clean_greenfield_seed, list_runs, resolve_run_dir, watch_run
from integrations.gen2_thin.runner import Runner
from integrations.gen2_thin.service import EARLY_FINISH_MODES, Host, HostSocket
from integrations.gen2_thin.snapshot import create_host_snapshot, snapshot_env
from integrations.gen2_thin import traffic
from scripts.gen2_cluster_supervisor import thin_box_sockets


class BoundedWebSearch:
    """Thread-safe call-limited wrapper over Host WebSearch (L1 research)."""

    def __init__(self, env_path, *, max_calls_per_run=None, fetch=None):
        self._inner = WebSearch(env_path, fetch=fetch)
        self.max_calls_per_run = int(max_calls_per_run) if max_calls_per_run is not None else None
        self._lock = Lock()
        self.calls = 0

    def search(self, provider, query, limit=5):
        with self._lock:
            if self.max_calls_per_run is not None and self.calls >= self.max_calls_per_run:
                return {
                    "ok": False,
                    "provider": provider,
                    "status": "search_quota_exhausted",
                    "error_code": "search_quota_exhausted",
                    "http_status": 429,
                    "message": f"L1 search call budget exhausted ({self.max_calls_per_run} calls/run)",
                    "results": [],
                }
            self.calls += 1
        return self._inner.search(provider, query, limit=limit)


_RULES_WRITE_BAN_PATTERNS = (
    "platform submission disabled",
    "do not attempt platform writes",
    "auto-submission is disabled",
    "禁止线上提交",
    "禁止平台提交",
    "禁用平台提交",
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


_NTL_LEGACY_SUBMISSION_REASON = (
    "Default online_submit=false for ntl-oot15-v2; requires explicit owner approval before enabling lilac1996."
)
_NTL_LEGACY_WRITE_RULE = (
    "- **Online Submission Default**: `enable_platform=false` / `online_submit_allowed=false` by default in this "
    "task contract (do not attempt platform writes until explicitly authorized by owner)."
)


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


def _validate_alt_worker_max_calls(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 30:
        raise ValueError(f"alt_worker.max_calls_per_run must be an integer between 1 and 30, got {val!r}")
    return val


def _validate_gpu_borrow_max_concurrent_jobs(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 8:
        raise ValueError(
            f"gpu_borrow_max_concurrent_jobs must be an integer between 1 and 8, got {val!r}"
        )
    return val


def _apply_kaggle_alt_worker_profile_default(profile: dict, raw_doc: dict | None = None) -> dict:
    """For kaggle-live profiles with alt_worker.enabled=true and no explicit model, default to claude-opus-5-5."""
    if not isinstance(profile, dict) or profile.get("line") != "kaggle-live":
        return profile
    alt = profile.get("alt_worker")
    if not isinstance(alt, dict) or not alt.get("enabled"):
        return profile
    raw_alt: dict = {}
    if isinstance(raw_doc, dict):
        if isinstance(raw_doc.get("alt_worker"), dict):
            raw_alt = raw_doc["alt_worker"]
        elif isinstance(raw_doc.get("model_routing"), dict) and isinstance(raw_doc["model_routing"].get("alt_worker"), dict):
            raw_alt = raw_doc["model_routing"]["alt_worker"]
        explicit_model = str(raw_alt.get("model") or "").strip()
        explicit_accepted = raw_alt.get("accepted_upstream_models")
    else:
        explicit_model = str(alt.get("model") or "").strip()
        explicit_accepted = alt.get("accepted_upstream_models")
    if not explicit_model and not explicit_accepted:
        alt = dict(alt)
        alt["model"] = KAGGLE_DEFAULT_ALT_WORKER_MODEL
        alt["accepted_upstream_models"] = [KAGGLE_DEFAULT_ALT_WORKER_MODEL]
        profile = dict(profile)
        profile["alt_worker"] = alt
    return profile


def _validate_alt_worker_model_disjoint(alt_worker_route, *, primary_model=None, subagent_model=None) -> None:
    """Prevent normal primary/subagent routing from colliding with director_only alt_worker model_gateways."""
    if alt_worker_route is None:
        return
    alt_model = str(alt_worker_route.get("model") or "").strip()
    if not alt_model:
        return
    if subagent_model and str(subagent_model).strip() == alt_model:
        raise ValueError(
            f"alt_worker_subagent_model_conflict: subagent_model {subagent_model!r} cannot share "
            f"director_only alt_worker model {alt_model!r}; choose a different --subagent-model or "
            f"--alt-worker-model, or disable alt_worker with --no-alt-worker"
        )
    if primary_model and str(primary_model).strip() == alt_model:
        raise ValueError(
            f"alt_worker_primary_model_conflict: primary model {primary_model!r} cannot share "
            f"director_only alt_worker model {alt_model!r}"
        )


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


def _enforce_locked_alt_worker_cfg(cfg: dict, *, check_key_dir: bool = True) -> dict:
    """Fail-closed enforcement of locked Phanthy 8789 alt-worker configuration."""
    out = dict(cfg or {})
    out.pop("max_turns_per_session", None)
    if isinstance(out.get("rate_limits"), dict) and "max_turns_per_session" in out["rate_limits"]:
        out["rate_limits"] = {k: v for k, v in out["rate_limits"].items() if k != "max_turns_per_session"}
    origin = str(out.get("origin") or DEFAULT_ALT_WORKER_ORIGIN).strip()
    if origin.rstrip("/") != DEFAULT_ALT_WORKER_ORIGIN.rstrip("/"):
        raise ValueError(
            f"alt_worker.origin is locked to controlled Phanthy 8789 gateway {DEFAULT_ALT_WORKER_ORIGIN!r}, got {origin!r}"
        )
    out["origin"] = DEFAULT_ALT_WORKER_ORIGIN
    upstream = str(out.get("upstream") or "gateway").strip()
    if upstream != "gateway":
        raise ValueError(f"alt_worker.upstream must be 'gateway', got {upstream!r}")
    out["upstream"] = "gateway"
    endpoint = str(out.get("endpoint") or "/v1/messages").strip()
    if endpoint != "/v1/messages":
        raise ValueError(f"alt_worker.endpoint must be '/v1/messages', got {endpoint!r}")
    out["endpoint"] = "/v1/messages"
    pi_api = str(out.get("pi_api") or "anthropic-messages").strip()
    if pi_api != "anthropic-messages":
        raise ValueError(f"alt_worker.pi_api must be 'anthropic-messages', got {pi_api!r}")
    out["pi_api"] = "anthropic-messages"
    model = str(out.get("model") or DEFAULT_ALT_WORKER_MODEL).strip()
    if model not in ALLOWED_ALT_WORKER_MODELS:
        raise ValueError(
            f"alt_worker.model is locked to controlled Phanthy models {ALLOWED_ALT_WORKER_MODELS!r} (never AGY/custom), got {model!r}"
        )
    out["model"] = model
    accepted = list(out.get("accepted_upstream_models") or [model])
    if any(str(m).strip() != model for m in accepted):
        raise ValueError(
            f"alt_worker.accepted_upstream_models is locked to [{model!r}], got {accepted!r}"
        )
    out["accepted_upstream_models"] = [model]
    quota_url = str(out.get("quota_probe_url") or DEFAULT_ALT_WORKER_QUOTA_URL).strip()
    if quota_url.rstrip("/") != DEFAULT_ALT_WORKER_QUOTA_URL.rstrip("/"):
        raise ValueError(
            f"alt_worker.quota_probe_url is locked to {DEFAULT_ALT_WORKER_QUOTA_URL!r}, got {quota_url!r}"
        )
    out["quota_probe_url"] = DEFAULT_ALT_WORKER_QUOTA_URL
    key_file = str(out.get("key_file") or DEFAULT_ALT_WORKER_KEY_FILE).strip()
    if check_key_dir:
        validate_alt_worker_key_file_path(key_file)
    elif Path(key_file).expanduser().is_symlink():
        raise ValueError(f"alt_worker.key_file must not be a symlink: {key_file}")
    out["key_file"] = key_file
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


def _build_platform_policy(
    *,
    has_platform: bool,
    task=None,
    account_order=(),
    allow_test_account_final: bool = False,
    research_end: float | None = None,
    submission_end: float | None = None,
) -> dict:
    """Single source of truth for frozen platform submission capabilities (OPENING.md, Host.status, Submissions)."""
    mid_allowed = bool(has_platform)
    ordered = [str(a).strip().lower() for a in (account_order or ()) if str(a).strip()]
    if mid_allowed and not ordered and task is not None and getattr(task, "accounts", None) is not None:
        sel = getattr(task.accounts, "selected_account", None)
        if sel:
            ordered = [str(sel).strip().lower()]
    reserve_final = 0
    if mid_allowed:
        if task is not None and getattr(task, "accounts", None) is not None and getattr(task.accounts, "reserve_final", None) is not None:
            reserve_final = int(task.accounts.reserve_final)
        else:
            reserve_final = 1
    task_type = getattr(task, "type", None) if task is not None else None
    return {
        "mid_allowed": mid_allowed,
        "final_allowed": bool(mid_allowed and allow_test_account_final),
        "account_order": ordered if mid_allowed else [],
        "reserve_final": reserve_final,
        "research_end": research_end,
        "submission_end": submission_end,
        "type_c_preview_submits": bool(task_type == "type_c"),
    }


def _apply_final_submission_override(platform_config: dict, submission: dict) -> None:
    if submission.get("allow_test_account_final") is False:
        platform_config["allow_test_account_final"] = False


def render_run_opening(
    *,
    rules,
    deadline,
    has_tree,
    has_platform,
    artifact,
    entry,
    has_prior_notes: bool = False,
    has_gm_memo=False,
    has_dev_brief=False,
    subagent_info=None,
    has_async_runtime=True,
    early_finish="allow",
    has_search=False,
    has_fetch=False,
    has_paper=False,
    has_assets=False,
    automatic_assets=False,
    has_prior_art=False,
    has_dr=False,
    dr_providers=DR_PROVIDERS,
    dr_default_provider=LIVE_DEFAULT_DR_PROVIDER,
    dr_allow_follow_up=True,
    remote_assets=False,
    has_batch_llm=False,
    has_egress=False,
    egress_allow_public=False,
    goal_text=None,
    alt_worker_info=None,
    has_gpu_borrow=False,
    gpu_borrow_mode="dedicated",
    gpu_borrow_allow_idle_serving=False,
    gpu_borrow_max_concurrent_jobs=1,
    eval_needs_oof=False,
    eval_needs_test_pred=False,
    platform_policy=None,
    type_c=None,
    task_round_id=None,
    handoff=None,
    restored=False,
    started_at=None,
):
    """Single source of truth for OPENING.md (used identically by --preflight-only and actual launch)."""
    if task_round_id == "ntl-oot15-v2.1":
        # The validation lock still binds the original rules. Launch policy supplies all platform authorization text.
        rules = (
            "## 赛题规则\n"
            "- `name-that-llm` 是 18 类文本来源分类。主分为 `ba15_per_row`，"
            "辅分为 `f1_18_per_row`，概率护栏为 `ll18_per_row`。\n"
            "- `oof.csv` 须逐篇独立推理。盲测数据仅用于评测，"
            "禁止跨样本耦合、用盲测数据训练、微调、校准或选择阈值。\n"
            "- 同时交付 `test_pred.csv`。笔记本须在 Kaggle 双 T4 离线运行，输出 `submission.parquet`（列为 `id,model`）。\n"
            "- 禁止探查或泄露宿主真值、私有路径、账号标识及凭据。"
            "数据与文件细则见 `/inputs/ntl-oot15-v2-pack/DEV_BRIEF.md`。"
        )
    elif type_c:
        rules = rules.replace(str(STATE.parent), "the private Host state directory")
        if MAIN_ACCOUNT_NAME not in (platform_policy or {}).get("account_order", ()):
            rules = rules.replace(f" `{MAIN_ACCOUNT_NAME}`", "")
    if restored:
        rules += "\n本轮从科研文件快照开启新会话。原轮客观评测见 /inputs/gen2/history.json，历史成绩不计入本轮。\n"
    return opening(
        rules=rules,
        deadline=deadline,
        has_tree=has_tree,
        has_prior_notes=has_prior_notes,
        has_platform=has_platform,
        artifact=artifact,
        entry=entry,
        has_gm_memo=has_gm_memo,
        has_dev_brief=has_dev_brief,
        subagent_info=subagent_info,
        has_async_runtime=has_async_runtime,
        early_finish=early_finish,
        has_search=has_search,
        has_fetch=has_fetch,
        has_paper=has_paper,
        has_assets=has_assets,
        automatic_assets=automatic_assets,
        has_prior_art=has_prior_art,
        has_dr=has_dr,
        dr_providers=dr_providers,
        dr_default_provider=dr_default_provider,
        dr_allow_follow_up=dr_allow_follow_up,
        remote_assets=remote_assets,
        has_batch_llm=has_batch_llm,
        has_egress=has_egress,
        egress_allow_public=egress_allow_public,
        goal_text=goal_text,
        alt_worker_info=alt_worker_info,
        has_gpu_borrow=has_gpu_borrow,
        gpu_borrow_mode=gpu_borrow_mode,
        gpu_borrow_allow_idle_serving=gpu_borrow_allow_idle_serving,
        gpu_borrow_max_concurrent_jobs=gpu_borrow_max_concurrent_jobs,
        eval_needs_oof=eval_needs_oof,
        eval_needs_test_pred=eval_needs_test_pred,
        platform_policy=platform_policy,
        type_c_source_bytes=int(type_c.get("max_kernel_source_bytes", 950_000)) if type_c else None,
        started_at=started_at,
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

    # Submission accounts & zhitaoz gate
    args.enable_platform = bool(sub["effective_enabled"])
    args.submit_accounts = list(sub["accounts"])
    args.allow_main_account_explicit_ack = bool(sub["allow_main_account_explicit_ack"])
    args._post_run = dict(profile["post_run"])
    return args


def _validate_astra63(args, task):
    """Check the director on both preflight and live paths before any GPU lease."""
    model = "gpt-6.3-astra"
    profile = getattr(args, "_profile", None) or {}
    batch = profile.get("batch_llm") or {}
    if (batch.get("enabled", getattr(args, "batch_llm_enabled", False))
            and str(batch.get("model", getattr(args, "batch_llm_model", ""))).strip() == model):
        raise ValueError("astra63_batch_forbidden")
    if task is not None and getattr(args, "resume", False) and args.task == "kaggle":
        if not args.run_dir:
            raise ValueError("resume requires run_dir")
        directory = Path(args.run_dir).resolve()
        original = (profile.get("startpoint") or {}).get("resume_run_dir")
        if original and Path(original).resolve() != directory:
            raise ValueError("resume_run_dir_mismatch")
        private = private_directory_readonly(Path(args.state_root) / identifier(directory.name))
        frozen = read_object(private / "JUDGE.json", "frozen judge policy").get("kaggle")
        if not isinstance(frozen, dict) or not frozen.get("model") or frozen["model"] != task.model:
            raise ValueError("resume_model_mismatch: frozen JUDGE and current contract differ")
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
        eff_profile = _apply_kaggle_alt_worker_profile_default(profile)
        raw_alt = _enforce_locked_alt_worker_cfg(dict(eff_profile.get("alt_worker") or {}), check_key_dir=True)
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


def _bind_submission_pool(task, profile, judge_config, ordered_accounts):
    """Use the test pool for explicit fresh Direct ZIP choices and approved legacy packs."""
    if not ordered_accounts or not profile or profile.get("line") != "kaggle-live":
        return None
    if not _uses_ntl_online_test_pool(task, profile):
        if (_extract_mapping_or_attr(task, "type") != "direct_zip"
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


def _apply_subagent_capacity(args, task, frozen_policy=None):
    if getattr(args, "_explicit_max_concurrent_subagents", False):
        return
    saved = (frozen_policy or {}).get("max_concurrent_subagents")
    task_default = getattr(task, "max_concurrent_subagents", None)
    args.max_concurrent_subagents = saved or task_default or getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS)


def _kaggle_runtime_mounts(task, public):
    type_c = getattr(task, "type_c", None) or {}
    spec = type_c.get("turn0")
    if spec is None:
        return {}, None
    if not isinstance(spec, dict):
        raise ValueError("Type C turn0 must be a mapping")
    aliases = turn0_probe.runtime_aliases(spec, public)
    return aliases, turn0_probe.probe_plan(type_c, {**public, **aliases})


def setup(args, run, private, box, *, existing=None):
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


def budget_route(args, run_id, until, config, *, fixture=None, subagent_route=None, alt_worker_route=None, alt_worker_token=None, warnings=None):
    account = private_directory(args.state_root / "_model-accounts")
    budget = RequestBudget(account / "budget.sqlite", run_id, until, **config)
    subscription, fallback, model_gateways = None, None, {}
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
        fb_spec = subagent_route.get("auth_fallback")
        auth_fallback = None
        auth_fallback_error = None
        service_label = None
        if isinstance(fb_spec, dict) and fb_spec.get("enabled"):
            service_label = "primary_gateway"
            try:
                fb_key_path = validate_alt_worker_key_file_path(str(fb_spec.get("key_file") or DEFAULT_SOL_FALLBACK_KEY_FILE))
                fb_key = read_single_line_key_file(fb_key_path)
                fb_transport = GatewayTransport(
                    str(fb_spec["origin"]),
                    fb_key,
                    auth_header=str(fb_spec.get("auth_header") or "bearer"),
                )
            except (OSError, ValueError):
                auth_fallback_error = "subagent_fallback_unauthorized"
                msg = (
                    f"sol subagent auth_fallback unauthorized: key_file unavailable or invalid "
                    f"({fb_spec.get('key_file')})"
                )
                if isinstance(warnings, list):
                    warnings.append(msg)
                else:
                    print(f"[WARN] {msg}", file=sys.stderr)
            else:
                if is_same_transport_route(sub_transport, fb_transport):
                    auth_fallback_error = "subagent_fallback_same_route"
                    msg = (
                        f"sol subagent auth_fallback rejected: fallback origin {fb_spec['origin']!r} "
                        "matches primary subagent gateway"
                    )
                    if isinstance(warnings, list):
                        warnings.append(msg)
                    else:
                        print(f"[WARN] {msg}", file=sys.stderr)
                else:
                    auth_fallback = GatewayAuthFallback(
                        transport=fb_transport,
                        service_label=str(fb_spec.get("service_label") or "phanthy_local_api"),
                        upstream_model=str(fb_spec.get("upstream_model") or KAGGLE_SOL_FALLBACK_UPSTREAM_MODEL),
                        pricing=fb_spec["pricing"],
                        account=fb_spec["account"],
                        endpoint=fb_spec["endpoint"],
                        max_concurrent_calls=fb_spec.get("max_concurrent_calls"),
                        min_remaining_total_credits=fb_spec.get("min_remaining_total_credits"),
                        quota_probe_url=fb_spec.get("quota_probe_url"),
                    )
        model_gateways[subagent_route["model"]] = ModelGatewayRoute(
            transport=sub_transport,
            pricing=subagent_route["pricing"],
            account=subagent_route["account"],
            endpoint=subagent_route["endpoint"],
            service_label=service_label,
            auth_fallback=auth_fallback,
            auth_fallback_error=auth_fallback_error,
        )
    if alt_worker_route is not None:
        _validate_alt_worker_model_disjoint(
            alt_worker_route,
            primary_model=(config.get("pricing") or {}).get("model") if isinstance(config, dict) else None,
            subagent_model=subagent_route["model"] if subagent_route is not None else getattr(args, "subagent_model", None),
        )
        try:
            alt_key = read_single_line_key_file(alt_worker_route["key_file"])
            alt_transport = GatewayTransport(
                alt_worker_route["origin"],
                alt_key,
                auth_header=alt_worker_route["auth_header"],
            )
        except (OSError, ValueError) as exc:
            msg = f"alt_worker disabled (invalid key/origin for {alt_worker_route.get('key_file')}): {exc}"
            if isinstance(warnings, list):
                warnings.append(msg)
            else:
                print(f"[WARN] {msg}", file=sys.stderr)
        else:
            model_gateways[alt_worker_route["model"]] = ModelGatewayRoute(
                transport=alt_transport,
                pricing=alt_worker_route["pricing"],
                account=alt_worker_route["account"],
                endpoint=alt_worker_route["endpoint"],
                caller_scope=alt_worker_route["caller_scope"],
                max_calls_per_run=alt_worker_route["max_calls_per_run"],
                max_concurrent_calls=alt_worker_route["max_concurrent_calls"],
                min_remaining_total_credits=alt_worker_route["min_remaining_total_credits"],
                quota_probe_url=alt_worker_route["quota_probe_url"],
                forbidden_endpoints=tuple(alt_worker_route["forbidden_endpoints"]),
                non_terminal_on_failure=True,
                is_alt_worker=True,
                director_token=alt_worker_token,
            )
    return budget, transport, subscription, fallback, (model_gateways or None)


def seed_work(source, work):
    target = work / ("candidate" if source.is_dir() else source.name)
    copy_artifact(source, target)
    for path in (target, *target.rglob("*")):
        path.chmod(path.stat().st_mode | 0o200)
    return target.name


DEFAULT_SKILLS_2_0_ROOT = DISK4 / "runtimes/rsi-skills-2.0.2"
DEFAULT_SKILLS_2_0_DIR = DEFAULT_SKILLS_2_0_ROOT / "skills"
DEFAULT_SKILLS_1_0_DIR = DISK4 / "runtimes/rsi-skills-1.0.0/skills"
DEFAULT_PRIOR_ART_DIR = DEFAULT_SKILLS_2_0_ROOT / "tools/prior-art"
DEFAULT_DISCUSSIONS_2026_SQLITE = DISK4 / "prior-art-corpora/kaggle-medal-discussions-2026/index/kaggle_medal_discussions_2026.sqlite"
DEFAULT_GOAL_PATH = DEFAULT_SKILLS_2_0_ROOT / "GOAL.md"
DEFAULT_SKILLS_DIR = DEFAULT_SKILLS_2_0_DIR
DEFAULT_CORE_SKILLS_2_0 = (
    "rsi-breakthrough",
    "rsi-public-research",
    "rsi-verify-deliver",
)
DEFAULT_CORE_SKILLS_1_0 = (
    "entry/rsi-using-skills",
    "atomic/rsi-error-analysis",
    "atomic/rsi-experiment-review",
    "atomic/rsi-tabular-modeling",
    "atomic/rsi-validation-design",
    "atomic/rsi-artifact-check",
    "composite/rsi-improve-solution",
)
DEFAULT_CORE_SKILLS = DEFAULT_CORE_SKILLS_2_0


def resolve_skill_paths(
    explicit_skills,
    *,
    default_skills_dir=DEFAULT_SKILLS_DIR,
    use_default_skills=True,
    include_public_research=True,
):
    """Combine default core methodology skills (v2.0 auto-detected, v1.0 rollback compatible) with explicit --skill paths."""
    resolved = []
    seen = set()
    if use_default_skills and default_skills_dir is not None:
        root = Path(default_skills_dir)
        if root.is_dir():
            has_v2 = any((root / rel / "SKILL.md").is_file() for rel in DEFAULT_CORE_SKILLS_2_0)
            core_list = DEFAULT_CORE_SKILLS_2_0 if has_v2 else DEFAULT_CORE_SKILLS_1_0
            for rel in core_list:
                if not include_public_research and Path(rel).name == "rsi-public-research":
                    continue
                cand = root / rel
                if (cand / "SKILL.md").is_file():
                    canon = cand.resolve()
                    if canon not in seen:
                        seen.add(canon)
                        resolved.append(canon)
    for raw in explicit_skills or ():
        canon = Path(raw).resolve(strict=True)
        skill_name = canon.parent.name if canon.is_file() and canon.name == "SKILL.md" else canon.name
        if not include_public_research and skill_name == "rsi-public-research":
            continue
        if canon not in seen:
            seen.add(canon)
            resolved.append(canon)
    return tuple(resolved)


def infer_frozen_default_skills_dir(frozen_policy_doc: dict | None) -> Path | None:
    """Infer the frozen default skills directory from LAUNCH_POLICY.json for --resume compatibility."""
    if not isinstance(frozen_policy_doc, dict):
        return None
    if frozen_policy_doc.get("default_skills") is False:
        return None
    raw_skills = frozen_policy_doc.get("skills")
    if not isinstance(raw_skills, list) or not raw_skills:
        return None
    for raw in raw_skills:
        if not isinstance(raw, str) or not raw.strip():
            continue
        p = Path(raw)
        if p.name in DEFAULT_CORE_SKILLS_2_0 and p.parent.is_dir():
            return p.parent
        rel_two = f"{p.parent.name}/{p.name}"
        if rel_two in DEFAULT_CORE_SKILLS_1_0 and p.parent.parent.is_dir():
            return p.parent.parent
    return None


def resolve_effective_default_skills_dir(args, frozen_policy_doc: dict | None = None) -> Path:
    """Resolve default skills dir: explicit CLI override > frozen resume binding > DEFAULT_SKILLS_DIR."""
    explicit_dir = getattr(args, "default_skills_dir", None)
    if explicit_dir is not None:
        return Path(explicit_dir)
    if not getattr(args, "no_default_skills", False) and frozen_policy_doc is not None:
        inferred = infer_frozen_default_skills_dir(frozen_policy_doc)
        if inferred is not None:
            return inferred
    return DEFAULT_SKILLS_DIR


def _skills_runtime_assets(default_skills_dir: Path) -> tuple[Path, Path]:
    """Return (goal_path, prior_art_dir) aligned with the active skills runtime when present."""
    root = default_skills_dir.parent if default_skills_dir.name == "skills" else DEFAULT_SKILLS_2_0_ROOT
    goal_path = (root / "GOAL.md") if (root / "GOAL.md").is_file() else DEFAULT_GOAL_PATH
    prior_art_dir = (root / "tools/prior-art") if (root / "tools/prior-art").is_dir() else DEFAULT_PRIOR_ART_DIR
    return goal_path, prior_art_dir


def _prior_notes_dir(tree: Path | None) -> Path | None:
    if tree is None:
        return None
    notes = tree.resolve().parent / "readonly_notes_bundle"
    return notes if notes.is_dir() else None


def _prior_art_mounts(prior_art_dir: Path, *, public_research_allowed: bool) -> dict[str, Path]:
    if not public_research_allowed or not prior_art_dir.is_dir():
        return {}
    target = "/inputs/tools/prior-art"
    if not DEFAULT_DISCUSSIONS_2026_SQLITE.is_file():
        return {target: prior_art_dir}

    # A read-only parent bind prevents Docker from creating the database mount point.
    mounts = {}
    for source in sorted(prior_art_dir.iterdir()):
        if source.name == "data" and source.is_dir():
            mounts.update({f"{target}/data/{item.name}": item for item in sorted(source.iterdir())})
        elif source.name != "data":
            mounts[f"{target}/{source.name}"] = source
    mounts[f"{target}/data/discussions2026.sqlite"] = DEFAULT_DISCUSSIONS_2026_SQLITE
    return mounts


def is_using_skills_v2(resolved_skills) -> bool:
    for p in resolved_skills or ():
        path = Path(p)
        if any(part.startswith("rsi-skills-2.") for part in path.parts):
            return True
        name = path.parent.name if path.is_file() and path.name == "SKILL.md" else path.name
        if name in DEFAULT_CORE_SKILLS_2_0:
            return True
    return False


def load_goal_text(using_v2: bool, *, goal_path: Path = DEFAULT_GOAL_PATH) -> str | None:
    if not using_v2:
        return None
    if goal_path.is_file():
        return goal_path.read_text(encoding="utf-8").strip()
    return DEFAULT_GOAL_TEXT.strip()


SUBAGENT_API_STYLES = {
    "auto": "openai-responses",
    "responses": "openai-responses",
    "completions": "openai-completions",
    "anthropic": "anthropic-messages",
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

    route_doc = {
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
    sol_fallback = _resolve_sol_subagent_auth_fallback(args, route_doc)
    if sol_fallback is not None:
        route_doc["auth_fallback"] = sol_fallback
    return route_doc


def _resolve_sol_subagent_auth_fallback(args, subagent_route: dict) -> dict | None:
    """Resolve scoped Phanthy 8789 401-only fallback strictly for Kaggle live default Sol subagent."""
    profile = getattr(args, "_profile", None)
    if isinstance(profile, dict) and profile.get("line") != "kaggle-live":
        return None
    if getattr(args, "task", None) != "kaggle" or getattr(args, "mode", None) != "live":
        return None
    if not isinstance(subagent_route, dict) or subagent_route.get("upstream") != "gateway":
        return None
    if subagent_route.get("model") not in KAGGLE_SOL_SUBAGENT_FALLBACK_MODELS:
        return None
    if subagent_route.get("endpoint") != "/v1/responses":
        return None
    gw_env = subagent_route.get("gateway_env")
    if not gw_env:
        return None
    default_env = Path(DEFAULT_KAGGLE_SUBAGENT_GATEWAY_ENV).expanduser().resolve(strict=False)
    resolved_env = Path(gw_env).expanduser().resolve(strict=False)
    if resolved_env != default_env:
        return None
    key_ready = False
    unavailable_reason = None
    validated_key_ref = DEFAULT_SOL_FALLBACK_KEY_FILE
    try:
        validated_key_ref = validate_alt_worker_key_file_path(DEFAULT_SOL_FALLBACK_KEY_FILE)
        key_path = Path(validated_key_ref).expanduser()
        if key_path.is_symlink():
            unavailable_reason = "key_file_symlink_forbidden"
        elif not key_path.is_file():
            unavailable_reason = "key_file_not_found"
        elif not os.access(key_path, os.R_OK):
            unavailable_reason = "key_file_unreadable"
        elif key_path.stat().st_size <= 0:
            unavailable_reason = "key_file_empty"
        else:
            key_ready = True
    except (OSError, ValueError):
        unavailable_reason = "key_file_invalid"
    sub_pricing = subagent_route["pricing"]
    fallback_pricing = Pricing(
        model=KAGGLE_SOL_FALLBACK_UPSTREAM_MODEL,
        context_window=sub_pricing.context_window,
        max_output_tokens=sub_pricing.max_output_tokens,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        image_tokens_upper=sub_pricing.image_tokens_upper,
        max_body_bytes=sub_pricing.max_body_bytes,
        accepted_models=(KAGGLE_SOL_FALLBACK_UPSTREAM_MODEL,),
        service_tier=sub_pricing.service_tier,
    )
    max_conc = int(
        getattr(args, "max_concurrent_subagents", DEFAULT_MAX_CONCURRENT_SUBAGENTS)
        or DEFAULT_MAX_CONCURRENT_SUBAGENTS
    )
    return {
        "enabled": True,
        "trigger": "primary_http_401_or_quota_exhausted_pre_output",
        "service_label": "phanthy_local_api",
        "origin": DEFAULT_SOL_FALLBACK_ORIGIN,
        "endpoint": "/v1/responses",
        "auth_header": "bearer",
        "key_file": str(Path(validated_key_ref).expanduser()),
        "key_file_ready": key_ready,
        "unavailable_reason": unavailable_reason,
        "upstream_model": KAGGLE_SOL_FALLBACK_UPSTREAM_MODEL,
        "pricing": fallback_pricing,
        "account": subagent_route["account"],
        "max_concurrent_calls": max_conc,
        "min_remaining_total_credits": DEFAULT_SOL_FALLBACK_MIN_CREDITS,
        "quota_probe_url": DEFAULT_SOL_FALLBACK_QUOTA_URL,
    }


def _public_subagent_auth_fallback_summary(subagent_route: dict | None) -> dict | None:
    if not isinstance(subagent_route, dict):
        return None
    fb = subagent_route.get("auth_fallback")
    if not isinstance(fb, dict) or not fb.get("enabled"):
        return None
    summary = {
        "enabled": True,
        "trigger": fb["trigger"],
        "service_label": fb["service_label"],
        "origin": fb["origin"],
        "endpoint": fb["endpoint"],
        "upstream_model": fb["upstream_model"],
        "key_file": fb["key_file"],
        "key_file_ready": bool(fb.get("key_file_ready", False)),
        "max_concurrent_calls": int(fb["max_concurrent_calls"]),
        "min_remaining_total_credits": int(fb["min_remaining_total_credits"]),
        "quota_probe_url": fb["quota_probe_url"],
    }
    if fb.get("unavailable_reason"):
        summary["unavailable_reason"] = str(fb["unavailable_reason"])
    return summary


def _load_or_create_alt_worker_state(private: Path) -> tuple[Path, str]:
    """Persist per-run Director-only alt-worker token and call counters in 0600 private state."""
    state_path = private / "alt-worker-state.json"
    doc: dict = {}
    if state_path.is_file():
        with suppress(OSError, ValueError):
            parsed = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                doc = parsed
    token = doc.get("token")
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_hex(24)
        doc["token"] = token
        if not isinstance(doc.get("calls"), dict):
            doc["calls"] = {}
        doc["updated_at"] = round(time.time(), 3)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_object(state_path, doc)
        with suppress(OSError):
            os.chmod(state_path, 0o600)
    return state_path, token


def resolve_alt_worker_route(controls, *, run_id=None, warnings=None):
    """Resolve Director-only strictly rate-limited alt-worker route (controlled Phanthy gateway model).

    Gracefully returns None (with a warning, never crashing the main run) if the local key file
    is missing, empty, or malformed.
    """
    alt_cfg = (controls or {}).get("alt_worker") or {}
    if not alt_cfg.get("enabled"):
        return None
    alt_cfg = _enforce_locked_alt_worker_cfg(alt_cfg, check_key_dir=False)
    key_file = Path(str(alt_cfg.get("key_file") or DEFAULT_ALT_WORKER_KEY_FILE)).expanduser()
    try:
        read_single_line_key_file(key_file)
    except (OSError, ValueError) as exc:
        msg = f"alt_worker disabled gracefully: key_file unreadable or invalid ({key_file}): {exc}"
        if isinstance(warnings, list):
            warnings.append(msg)
        else:
            print(f"[WARN] {msg}", file=sys.stderr)
        return None
    model_id = str(alt_cfg.get("model") or DEFAULT_ALT_WORKER_MODEL).strip()
    ctx_win = int(alt_cfg.get("context_window") or 1000000)
    max_out = int(alt_cfg.get("max_output_tokens") or 16384)
    accepted = (model_id,)
    pricing = Pricing(
        model=model_id,
        context_window=ctx_win,
        max_output_tokens=max_out,
        input_per_million="0",
        output_per_million="0",
        cached_input_per_million="0",
        cache_write_per_million="0",
        accepted_models=accepted,
    )
    raw_max_calls = alt_cfg.get("max_calls_per_run", DEFAULT_ALT_WORKER_MAX_CALLS)
    max_calls_per_run = _validate_alt_worker_max_calls(
        DEFAULT_ALT_WORKER_MAX_CALLS if raw_max_calls is None else raw_max_calls
    )
    return {
        "enabled": True,
        "name": str(alt_cfg.get("name") or "alt-worker"),
        "caller_scope": "director_only",
        "upstream": str(alt_cfg.get("upstream") or "gateway"),
        "origin": str(alt_cfg.get("origin") or DEFAULT_ALT_WORKER_ORIGIN),
        "endpoint": str(alt_cfg.get("endpoint") or "/v1/messages"),
        "api": str(alt_cfg.get("pi_api") or "anthropic-messages"),
        "auth_header": str(alt_cfg.get("auth_header") or "x-api-key"),
        "key_file": key_file,
        "model": model_id,
        "effort": str(alt_cfg.get("effort") or "high"),
        "pricing": pricing,
        "account": f"alt-worker-gw:{run_id or 'run'}",
        "account_max_cost_usd": "0",
        "max_calls_per_run": max_calls_per_run,
        "max_concurrent_calls": int(alt_cfg.get("max_concurrent_calls") or DEFAULT_ALT_WORKER_MAX_CONCURRENT),
        "min_remaining_total_credits": int(alt_cfg.get("min_remaining_total_credits", DEFAULT_ALT_WORKER_MIN_CREDITS)),
        "quota_probe_url": str(alt_cfg.get("quota_probe_url") or DEFAULT_ALT_WORKER_QUOTA_URL),
        "forbidden_endpoints": list(alt_cfg.get("forbidden_endpoints") or ("/v1/messages/count_tokens",)),
    }


def prepare_hybrid_budget_config(budget_config, subagent_route, *, alt_worker_route=None):
    """Strip non-RequestBudget helper keys and register subagent / alt-worker gateway accounts."""
    clean = {k: v for k, v in budget_config.items() if k not in ("subagent_pricing", "subagent_max_cost_usd")}
    if subagent_route is not None:
        clean["subagent_account"] = subagent_route["account"]
        clean["subagent_account_max_cost_usd"] = subagent_route["account_max_cost_usd"]
        if decimal(clean.get("max_cost_usd", "0")) == 0:
            clean["max_cost_usd"] = subagent_route["max_cost_usd"]
    if alt_worker_route is not None:
        clean["alt_worker_model"] = alt_worker_route["model"]
        clean["alt_worker_account"] = alt_worker_route["account"]
        clean["alt_worker_account_max_cost_usd"] = alt_worker_route["account_max_cost_usd"]
    return clean


def _director(args, run):
    if getattr(args, "_context", None) is None:
        return None
    if args.task != "kaggle" or args.mode != "live":
        raise ValueError("Director requires Kaggle live")
    src = (Path(run) / "public-extensions" if args.resume else PI_EXTENSIONS_DIR) / "director.mjs"
    if not src.is_file():
        raise ValueError("missing Pi SDK director.mjs")
    return src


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


def _resolve_type_c_require_baseline_sources(type_c_cfg: dict | None, *, frozen_policy: dict | None = None) -> bool:
    """Resolve effective Type C baseline-source lock: False by default for new runs, True for legacy resumes lacking the frozen field."""
    cfg = type_c_cfg if isinstance(type_c_cfg, dict) else {}
    if frozen_policy is not None:
        if "type_c_require_baseline_sources" in frozen_policy:
            return bool(frozen_policy["type_c_require_baseline_sources"])
        return True
    return bool(cfg.get("require_baseline_sources", False))


def _compare_resume_launch_policy(frozen_lp: dict, candidate_policy: dict) -> None:
    """Compare frozen and candidate launch policies, keeping legacy disabled-alt-worker and Type C defaults compatible."""
    frozen_for_cmp = frozen_lp
    candidate_for_cmp = candidate_policy
    if "asset_policy" in candidate_policy and "asset_policy" not in frozen_lp:
        # Older receipts already freeze the asset policy contents in `assets`.
        candidate_for_cmp = {k: v for k, v in candidate_policy.items() if k != "asset_policy"}
    if "subagent_auth_fallback" in candidate_for_cmp and "subagent_auth_fallback" not in frozen_lp:
        candidate_for_cmp = {k: v for k, v in candidate_for_cmp.items() if k != "subagent_auth_fallback"}
    if "type_c_require_baseline_sources" in candidate_policy and "type_c_require_baseline_sources" not in frozen_lp:
        frozen_for_cmp = {**frozen_lp, "type_c_require_baseline_sources": True}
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
    for name in ("gateway_env_file", "fallback_gateway_env", "search_env_file", "traffic_dev_public"):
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
        policy["subagent_gateway_env"] = str(subagent_route["gateway_env"].resolve())
        policy["subagent_auth_header"] = subagent_route["auth_header"]
        policy["subagent_api_style"] = subagent_route["api_style"]
        policy["subagent_max_cost_usd"] = subagent_route["max_cost_usd"]
        fb_summary = _public_subagent_auth_fallback_summary(subagent_route)
        if fb_summary is not None:
            policy["subagent_auth_fallback"] = fb_summary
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
        _compare_resume_launch_policy(read_object(receipt, "frozen launch policy"), policy)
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
        if args.tree_writeback and not _is_published_tree_next_path(args.tree_writeback):
            sp_pol = launch_policy.get("startpoint") if isinstance(launch_policy.get("startpoint"), dict) else {}
            if "memory" in launch_policy or (sp_pol and sp_pol.get("tree_writeback_enabled") is False):
                raise PermissionError("tree_writeback_forbidden_by_launch_policy")
            frozen_tree = sp_pol.get("tree_path") if isinstance(sp_pol, dict) else None
            if frozen_tree and Path(args.tree_writeback).resolve() != Path(frozen_tree).resolve():
                raise PermissionError("tree_writeback_path_mismatch_with_launch_policy")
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


def _build_pi(
    args, model, *, resolved_vision, subagent_model, subagent_thinking, subagent_route,
    alt_worker_route, extra_models=(), skills=(), extensions=(),
):
    return Pi(
        model["model"], args.pi_api or "openai-responses", model["context_window"], model["max_output_tokens"],
        resolved_vision, skills=skills, thinking=args.thinking, context=getattr(args, "_context", None),
        extra_models=extra_models, extensions=extensions,
        subagent_model=subagent_model, subagent_thinking=subagent_thinking,
        subagent_name=args.subagent_name,
        subagent_api=subagent_route["api"] if subagent_route else None,
        subagent_context_window=subagent_route["pricing"].context_window if subagent_route else None,
        subagent_max_output_tokens=subagent_route["pricing"].max_output_tokens if subagent_route else None,
        alt_worker_model=alt_worker_route["model"] if alt_worker_route else None,
        alt_worker_name=alt_worker_route["name"] if alt_worker_route else "alt-worker",
        alt_worker_api=alt_worker_route["api"] if alt_worker_route else None,
        alt_worker_context_window=alt_worker_route["pricing"].context_window if alt_worker_route else None,
        alt_worker_max_output_tokens=alt_worker_route["pricing"].max_output_tokens if alt_worker_route else None,
        alt_worker_thinking=alt_worker_route["effort"] if alt_worker_route else None,
        alt_worker_max_calls=alt_worker_route["max_calls_per_run"] if alt_worker_route else None,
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
    args.worker = resolve_worker(args.worker, contract=pre_contract, gpu=pre_gpu, ledger=ledger)
    image_name = args.image or IMAGE_PROFILES[args.image_profile]
    docker = Docker(
        image_name, cli_source=(getattr(args, "_handoff", None) or {}).get("cli"),
        ssh=() if args.worker == "gpu16" else SITES[args.worker].ssh,
        python_env=args.python_env,
        image_profile=args.image_profile,
    )
    expected_manifest = read_object(args.image_manifest, "image manifest") if args.image_manifest else None
    image_id = verify_worker_image(docker, expected_manifest, worker=args.worker)
    gpu_borrow_mode_early = str(getattr(args, "gpu_borrow_mode", "dedicated") or "dedicated")
    _validate_workspace_shared_disk(run, worker=args.worker, gpu_borrow_mode=gpu_borrow_mode_early)
    with writer(private), ExitStack() as stack:
        state_path = private / "RUN.json"
        existing = read_object(state_path, "thin run") if state_path.exists() else None
        if bool(existing) != args.resume or (existing and existing.get("phase") == "sealed"):
            raise ValueError("run ID is already used or cannot be resumed")
        if existing and (existing["run_path"] != str(run) or existing["host"] != args.worker or existing["image_id"] != image_id):
            raise ValueError("resumed run ownership or image differs")
        (private / "host").mkdir(mode=0o700, exist_ok=True)
        launch_started_at = time.time()
        config, mounts, source, entry, direction, ruler, research_end, submission_end, rules, budget_config, binding = setup(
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
        eff_default_skills_dir = resolve_effective_default_skills_dir(args, frozen_lp)
        eff_goal_path, eff_prior_art_dir = _skills_runtime_assets(eff_default_skills_dir)
        resolved_skills = resolve_skill_paths(
            [*(args.skill or []), *memory.skills],
            default_skills_dir=eff_default_skills_dir,
            use_default_skills=not args.no_default_skills,
            include_public_research=public_research_allowed,
        )
        using_skills_v2 = is_using_skills_v2(resolved_skills)
        write_gm_memo = False
        goal_text = load_goal_text(using_skills_v2, goal_path=eff_goal_path)
        prior_art_mounts = _prior_art_mounts(eff_prior_art_dir, public_research_allowed=public_research_allowed)
        has_prior_art = bool(prior_art_mounts)
        if alt_worker_route is not None and not subagent_extensions and Path(SUBAGENT_EXTENSION).is_file():
            subagent_extensions = (str(Path(SUBAGENT_EXTENSION)),)
        runtime_extensions = resolve_runtime_extensions()
        all_ext_sources = tuple(dict.fromkeys((*runtime_extensions, *subagent_extensions)))

        # Compute deterministic container extension paths and verify resume drift BEFORE mutating disk!
        preview_ext_paths = tuple(
            str(Path(raw).resolve()) if Path(raw).resolve().is_relative_to(DISK4 / "runtimes")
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
        if args.task == "traffic":
            contract_copy = public / "CANDIDATE_CONTRACT.md"
            if not contract_copy.exists():
                shutil.copy2(Path(config["case"]) / "CANDIDATE_CONTRACT.md", contract_copy)
                contract_copy.chmod(0o444)
            mounts["/inputs/CANDIDATE_CONTRACT.md"] = contract_copy
            staged_brief = traffic.stage_dev_brief(Path(config["case"]), public, source_brief=args.dev_brief)
            has_dev_brief = staged_brief is not None
        elif args.dev_brief and memory.summary and existing:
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
        fb_manifest = _public_subagent_auth_fallback_summary(subagent_route)
        if fb_manifest is not None:
            manifest_doc["subagent_auth_fallback"] = fb_manifest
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
                delivery={"baseline": "clean_greenfield_skeleton" if isolated_clean_seed else "frozen_t0", "prior_delivery": args.task == "traffic"},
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
        fixture = fixtures(stack, work) if args.dry_run else None
        budget, transport, subscription, fallback, model_gateways = budget_route(
            args, run.name, research_end, budget_config, fixture=fixture,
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
                    and all(plat_cfg.get(key) for key in ("platform_python", "research_host", "accounts_file"))):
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
            BoundedWebSearch(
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
                kaggle_pool_path=DEFAULT_KAGGLE_POOL_PATH if args.mode == "live" else None,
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
        relay = ModelRelay(sockets / "model.sock", transport, private / "model-relay.jsonl",
                           budget=budget, subscription=subscription, fallback=fallback,
                           endpoint=ENDPOINT[pi.api], session=session,
                           cost_summary_path=run / "COST_SUMMARY.json",
                           model_gateways=model_gateways,
                           telemetry_export_dir=None if args.dry_run else default_telemetry_dir(),
                           run_id=run.name,
                           run_dir=run,
                           route_state_path=alt_worker_state_path)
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
            if args.dry_run and result["reason"].startswith("t0_fallback"):
                raise RuntimeError("Traffic Docker fixture did not deliver a candidate")
            summary = {"run": str(run), "private_state": str(private), "session_id": session,
                       "image_id": image_id, "seal": result, "status": host.status()}
            if closeout is not None:
                summary["closeout"] = closeout
            return summary
        finally:
            join_timeout = 10.0 if stop_event.is_set() else platform_consumer_join_timeout(bridge)
            submissions.stopped.set()
            consumer.join(timeout=join_timeout)
            _finalize_outer_container_cleanup(
                docker=docker,
                ledger=ledger,
                state_path=state_path,
                runner=runner,
                host=host,
                run_name=run.name,
                worker_host=args.worker,
                consumer_alive=consumer.is_alive(),
            )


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
    else:
        try:
            case = args.judge_case.resolve(strict=True)
            _lock, source, _ = traffic.contract(case)
            seed_artifact = "candidate" if source.t0_artifact.is_dir() else source.t0_artifact.name
            entry = source.t0_entry
            rules = traffic.task_briefing(case)
            mounted_readonly.append({
                "container_path": "/development",
                "host_path": str((case / "development/data").resolve()),
                "kind": "public_data",
            })
            mounted_readonly.append({
                "container_path": "/inputs/CANDIDATE_CONTRACT.md",
                "host_path": str((case / "CANDIDATE_CONTRACT.md").resolve()),
                "kind": "contract",
            })
            budget_config = fixture_budget() if args.dry_run else (
                read_object(private_file(args.model_budget), "model budget") if args.model_budget else {}
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"traffic setup invalid: {exc}")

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
            missing_plat_keys = [k for k in ("platform_python", "research_host", "accounts_file") if not judge_config.get(k)]
            if not args.platform_config or missing_plat_keys:
                msg = (
                    "type_c_staged_smoke_requires_platform_config: Type C delivery validation requires platform_config "
                    "(platform_python, research_host, accounts_file) for staged smoke"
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

    # Validate TREE & DEV_BRIEF_NEXT paths (including Traffic built-in DEV_BRIEF.md parity with run())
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
    if args.task == "traffic":
        candidate_brief = args.dev_brief if args.dev_brief else (args.judge_case.resolve() / "DEV_BRIEF.md")
        if candidate_brief and Path(candidate_brief).is_file():
            has_dev_brief = True
            dev_brief_host_path = str(Path(candidate_brief).resolve())
    elif is_resume and memory.summary and args.dev_brief:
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
    if subagent_model and args.subagent_upstream == "gateway" and model_doc.get("model"):
        try:
            subagent_route = resolve_subagent_upstream(
                args, budget_config, primary_model=model_doc["model"], subagent_model=subagent_model,
                run_id=Path(args.run_dir).name if args.run_dir else "preflight",
            )
            fb_pre = _public_subagent_auth_fallback_summary(subagent_route)
            if fb_pre is not None and not fb_pre.get("key_file_ready"):
                warnings.append(
                    f"sol subagent auth_fallback key_file not ready ({fb_pre.get('unavailable_reason') or 'unreadable'}): {fb_pre.get('key_file')}"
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
    parser.add_argument("--profile", type=Path, default=None,
                        help="Path to declarative gen2-profile/v1 JSON launch profile")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Run full read-only preflight validation and print sanitized JSON (no container/GPU/disk mutations)")
    parser.add_argument("--turn0-smoke", action="store_true",
                        help="With --preflight-only, probe the declared Type C runtime in two disposable CPU containers")
    parser.add_argument("--check-resume-ruler", type=Path, metavar="RUN_DIR",
                        help="Check the frozen evaluation ruler before handing off a resume")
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
    parser.add_argument("--final-slots", type=int, default=None, help="Max distinct artifact final selection slots (default: 2 kaggle, 1 traffic)")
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
    parser.add_argument("--relay-socket", type=Path)
    parser.add_argument("--relay-id")
    parser.add_argument("--judge-job", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--record-asset", nargs=5, metavar=("NAME", "KIND", "SOURCE", "LICENSE", "PATH"))
    return parser


def _memory_handoff(args, item, u):
    # Use the original pinned task-local inventory, even when only one part is exposed.
    from copy import copy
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


def parse_and_validate_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.turn0_smoke and not args.preflight_only:
        parser.error("--turn0-smoke requires --preflight-only")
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
