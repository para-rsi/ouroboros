"""Module 7: Low-priority Background Auto-Housekeeper & 7-Day SHA-Verified Safe Cleanup Engine (post-Codex hardened).

Hardening implemented (Codex Must-Fix #1-#7, #11):
- MF #1: Hard 7.0-day minimum age floor enforced in execution layer & CLI (rejects NaN/Infinity/<7.0);
  strict timezone-aware ISO-8601 timestamp parsing for `archived_at_utc` (rejects bare dates & naive datetimes).
- MF #2: `ARCHIVED.json` must bind exact `source_host` & canonical `source_scratch`; rejects empty/missing `subagents`;
  requires strict 1:1 equivalence between ALL source entries (zero extra top-level files/dirs, zero extra subagents
  entries, zero non-regular/symlink entries) and verified shared-disk archive.
- MF #3: Ancestor-by-ancestor symlink checks on local scratch, remote scratch, AND shared lake L0 dirs; re-verifies
  whitelist + forbidden blacklist on resolved canonical `realpath`; never blindly assumes current host is `gpu16`.
- MF #4: Live active-occupancy checks cover Docker container `Mounts` (`docker inspect`) AND host processes
  (`/proc/*/cmdline`, `/proc/*/cwd`, `/proc/*/fd/*` best-effort; probe failure -> fail-closed); lane & active-run
  protection runs BEFORE reading any `RUN_MANIFEST.json`; immediate live re-check inside the canonical source lock
  right before deletion.
- MF #5: Strict strong proof contracts (`sealed_ready_for_rescue` schema+ready+run_id+exit_ts+container_absent,
  `sealed_closeout`, `superseded_and_stopped` requiring `box_stopped=True` + valid `writer_exited_at` + absent container).
- MF #6: Global canonical per-source lock keyed by `sha256(f"{host}:{canonical_scratch}")` under shared
  `cleanup_lock_root` (independent of caller `--lake-root`/`--lock-path`).
- MF #7: Two-phase crash-safe audit: append & `fsync` `event="delete_intent"` BEFORE deleting, then append & `fsync`
  explicit terminal `event="delete_result"` (`deleted` | `already_absent` | `uncertain_needs_verify` | `failed`);
  NEVER counts `already_absent` in `deleted_count`.
- MF #11: Zero absolute host paths or raw exception strings in `HOUSEKEEPER_STATUS.json`, `CLEANUP_AUDIT.jsonl`,
  or CLI stdout; full Scanner A + Scanner B 0/0 verification on emitted status & audit records.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from typing import Any, Callable, Iterator

from .common import (
    DEFAULT_ALLOWED_SCRATCH_ROOTS,
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    assert_confined_to,
    atomic_write_json,
    bounded_file_lock,
    ensure_private_dir,
    extract_darvin_judge_config,
    file_lock,
    infer_lane,
    norm_abs_path_str,
    parse_exit_fact_protocol,
    paths_overlap,
    publish_lock_path,
    read_json_object,
    sha256_file,
    validate_exit_fact,
    validate_lane,
    validate_launch_context,
    validate_no_symlink_ancestors,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .post_run_ledger import (
    publish_state_block_reason,
    read_publish_state,
    readonly_shared_lock,
    resolve_u_local_generation,
    resolve_u_local_root_for_artifact,
)
from .receipts import inspect_darvin_receipts, inspect_run_receipts, resolve_resumed_from_chain
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
)
from .rulers import backtrack_run_eval_rulers
from .schemas import RULER_ALERT_SCHEMA_VERSION, validate_ruler_alert
from .sidecar import (
    ARCHIVE_SCHEMA_VERSION,
    RESERVED_ARCHIVE_FILENAME,
    SEALED_READY_MARKER_SCHEMA,
    LocalAndSshTransport,
    RunDiscoveryRecord,
    WorkerTransport,
    _find_bound_closeout_receipts,
    _find_bound_sealed_ready_marker,
    _verify_exact_directory_fileset,
    discover_runs,
    run_sidecar_archive,
)
from .u_local import (
    _extract_judge_target_slug,
    compute_expected_v2_prior_sources_digest,
    compute_external_receipt_fingerprint,
    discover_protected_darvin_online_receipt,
    ensure_shared_u_local_candidate,
    is_v2_save_assets_authorized,
    run_u_local,
    verify_u_local_candidate_certification,
)

HOUSEKEEPER_STATUS_SCHEMA_VERSION = "stage-b-housekeeper-status-v1"
CLEANUP_AUDIT_SCHEMA_VERSION = "stage-b-cleanup-audit-v1"

DEFAULT_WORKER_HOSTS: tuple[str, ...] = ("gpu16", "gpu03", "gpu52", "gpu81")
DEFAULT_CLEANUP_LOCK_ROOT: Path = DEFAULT_LIVE_LAKE_ROOT / ".locks/cleanup_sources"
HARD_MIN_CLEANUP_AGE_DAYS: float = 7.0
STRONG_CLEANUP_EXIT_PROOFS: frozenset[str] = frozenset(
    {"sealed_closeout", "superseded_and_stopped", "sealed_ready_for_rescue"}
)

FORBIDDEN_CLEANUP_PREFIXES: tuple[str, ...] = (
    "/mnt/disk0",
    "/mnt/disk0/zzt",
    "/mnt/disk1",
    "/mnt/disk3",
    "/mnt/zt/disk4",
)
_ACTIVE_PROC_KEYWORDS: tuple[str, ...] = (
    "gen2_run.py",
    "darvin_gen2_runner.py",
    "gen2-host",
)


def validate_cleanup_min_age_days(min_age_days: float) -> float:
    """MF #1: Hard 7.0-day floor; rejects bool, NaN, Infinity, or any value < 7.0."""
    if isinstance(min_age_days, bool) or not isinstance(min_age_days, (int, float)):
        raise ValueError("cleanup_min_age_days_not_numeric")
    val = float(min_age_days)
    if not math.isfinite(val):
        raise ValueError("cleanup_min_age_days_non_finite")
    if val < HARD_MIN_CLEANUP_AGE_DAYS:
        raise ValueError(f"cleanup_min_age_days_below_hard_floor_{HARD_MIN_CLEANUP_AGE_DAYS}")
    return val


@contextmanager
def nonblocking_file_lock(
    lock_path: Path,
    *,
    confined_root: Path | None = None,
    chmod_parent: bool = True,
) -> Iterator[bool]:
    """Acquire non-blocking exclusive `flock` (`LOCK_EX | LOCK_NB`). Yields True if acquired, False if busy."""
    with bounded_file_lock(
        lock_path,
        timeout_sec=0.0,
        confined_root=confined_root,
        chmod_parent=chmod_parent,
    ) as acquired:
        yield acquired


def _append_audit_jsonl(
    audit_path: Path,
    records: list[dict[str, Any]],
    *,
    confined_root: Path | None = None,
) -> None:
    """Append immutable JSONL audit lines with 0600 perms, flock serialization, and fsync (MF #7)."""
    if not records:
        return
    target = Path(audit_path)
    ensure_private_dir(target.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    lock_p = target.parent / f".{target.name}.lock"
    with file_lock(lock_p, confined_root=confined_root):
        fd = os.open(target, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise


def _parse_strict_iso_tz_epoch(raw: Any) -> float | None:
    """MF #1: Require full timezone-aware ISO-8601 datetime (rejects bare dates & naive timestamps)."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if ("T" not in s and " " not in s) or ":" not in s:
        return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    val = dt.timestamp()
    return val if math.isfinite(val) and val > 0 else None


def _safe_scratch_ref(scratch_path: str | None) -> str | None:
    """MF #11: Return non-path basename label for reports/audits (zero absolute host paths!)."""
    if not isinstance(scratch_path, str) or not scratch_path.strip():
        return None
    base = Path(os.path.normpath(scratch_path.strip())).name
    return base if base else None


def _scan_payload_dual_zero(payload: Any, *, lane: str, label: str) -> dict[str, Any]:
    """MF #11: Verify zero Scanner A + independent Scanner B hits on emitted status/audit docs."""
    ctx = ChainRedactionContext(lane=lane, lane_salt=f"housekeeper-audit-{lane}-v1", chain_root=label)
    deny = ctx.resolve_deny_list()
    sa = RuleStructuredScanner(deny_list=deny)
    sb = IndependentByteEntropyScanner(deny_list=deny)
    ah = sa.scan_record(payload, root_location=f"{label}[0]")
    bh = sb.scan_record(payload, root_location=f"{label}[0]")
    return {
        "scanner_a_hits": len(ah),
        "scanner_b_hits": len(bh),
        "passed": len(ah) == 0 and len(bh) == 0,
    }


def list_local_process_cmdlines() -> list[str]:
    """Read `/proc/<pid>/cmdline` for active Linux processes (read-only, zero shell invocation)."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    cmdlines: list[str] = []
    my_pid = str(os.getpid())
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or entry.name == my_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if parts:
            cmdlines.append(" ".join(parts))
    return cmdlines


def _local_proc_uses_path(target_norm: str, run_id: str) -> bool:
    """MF #4: Inspect `/proc/*/cmdline`, `/proc/*/cwd`, and `/proc/*/fd/*` for live references to `target_norm`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False
    my_pid = str(os.getpid())
    prefix = target_norm.rstrip("/") + "/"
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or entry.name == my_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            if raw:
                cmd = raw.decode("utf-8", errors="replace").replace("\x00", " ")
                if target_norm in cmd or (run_id and run_id in cmd):
                    return True
        except OSError:
            pass
        try:
            cwd = os.readlink(entry / "cwd")
            if cwd == target_norm or cwd.startswith(prefix):
                return True
        except OSError:
            pass
        fd_dir = entry / "fd"
        try:
            for fd_entry in fd_dir.iterdir():
                try:
                    link = os.readlink(fd_entry)
                    if link == target_norm or link.startswith(prefix):
                        return True
                except OSError:
                    continue
        except OSError:
            pass
    return False


def _extract_run_ids_from_cmdlines(cmdlines: list[str], known_state_dirs: set[str]) -> set[str]:
    found: set[str] = set()
    for cmd in cmdlines:
        if not any(kw in cmd for kw in _ACTIVE_PROC_KEYWORDS):
            continue
        for m in re.finditer(r"--run-id(?:=|\s+)([A-Za-z0-9][A-Za-z0-9_.-]{1,127})", cmd):
            found.add(m.group(1))
        for m in re.finditer(r"gen2-host/([A-Za-z0-9][A-Za-z0-9_.-]{1,127})", cmd):
            found.add(m.group(1))
        for rid in known_state_dirs:
            if rid in cmd:
                found.add(rid)
    return found


def _mount_overlaps_path(mount_sources: set[str], target_path: str | None) -> bool:
    if not target_path or not mount_sources:
        return False
    tn = os.path.normpath(target_path)
    tp = tn.rstrip("/") + "/"
    for ms in mount_sources:
        mn = os.path.normpath(ms)
        mp = mn.rstrip("/") + "/"
        if tn == mn or tn.startswith(mp) or mn.startswith(tp):
            return True
    return False


def _is_published_handoff_mount(mount_source: str, run_path_raw: str) -> bool:
    """Return True ONLY when `mount_source` targets `<run_path>/u-local...` or `<run_path>/DEV_BRIEF_NEXT.md` (BASE-P1-2)."""
    mn = os.path.normpath(mount_source)
    rn = os.path.normpath(run_path_raw)
    u_local_p = os.path.normpath(os.path.join(rn, "u-local"))
    u_local_pref = u_local_p.rstrip("/") + "/"
    brief_p = os.path.normpath(os.path.join(rn, "DEV_BRIEF_NEXT.md"))
    return mn == u_local_p or mn.startswith(u_local_pref) or mn == brief_p


def _mount_overlaps_run_body(mount_sources: set[str], run_path_raw: str | None) -> bool:
    """Return True when any active container mount overlaps `run_path` body (excluding successor handoff mounts)."""
    if not run_path_raw or not mount_sources:
        return False
    rn = os.path.normpath(run_path_raw)
    rp = rn.rstrip("/") + "/"
    for ms in mount_sources:
        mn = os.path.normpath(ms)
        mp = mn.rstrip("/") + "/"
        if not (rn == mn or rn.startswith(mp) or mn.startswith(rp)):
            continue
        if _is_published_handoff_mount(mn, rn):
            continue
        return True
    return False


def discover_active_protected_run_ids(
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    transport: WorkerTransport,
    worker_hosts: tuple[str, ...] = DEFAULT_WORKER_HOSTS,
    lane_filter: str | None = None,
    extra_protected_run_ids: set[str] | frozenset[str] = frozenset(),
    process_inspector: Callable[[], list[str]] | None = None,
) -> dict[str, Any]:
    """MF #4: Dynamically enumerate ALL active or unsealed runs BEFORE reading any RUN_MANIFEST.json or source dir.

    Order:
    1. Explicit protection + active host process cmdlines (0 read on matched dirs),
    2. Live uncached Docker containers AND Docker container Mounts across worker hosts (fail-closed if unavailable),
    3. Protect opposite-lane runs (when lane_filter given), active container name/ID/mount matches, & unsealed dirs,
    4. ONLY for non-active candidates, check downstream `RUN_MANIFEST.json` `resumed_from` for `superseded_and_stopped`.
    """
    if lane_filter is not None:
        validate_lane(lane_filter)
    state_root = Path(state_root)
    known_dirs: set[str] = set()
    if state_root.is_dir():
        for child in state_root.iterdir():
            if child.is_dir() and not child.is_symlink() and not child.name.startswith("_"):
                known_dirs.add(child.name)

    protected: set[str] = set(extra_protected_run_ids)
    reasons: dict[str, list[str]] = {rid: ["explicitly_protected"] for rid in protected}

    def _add_protect(rid: str, reason: str) -> None:
        protected.add(rid)
        reasons.setdefault(rid, [])
        if reason not in reasons[rid]:
            reasons[rid].append(reason)

    # Step 1: Active host processes FIRST (zero read on protected runs!)
    proc_fn = process_inspector if process_inspector is not None else list_local_process_cmdlines
    cmdlines = proc_fn()
    proc_rids = _extract_run_ids_from_cmdlines(cmdlines, known_dirs)
    for rid in proc_rids:
        _add_protect(rid, "active_host_process")

    # Step 2: Read ONLY minimal state RUN.json / JUDGE.json for dirs NOT already protected by processes
    hosts_to_probe: list[str] = list(dict.fromkeys(worker_hosts))
    run_meta: dict[str, dict[str, Any]] = {}
    if state_root.is_dir():
        for child in sorted(state_root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.is_symlink() or child.name.startswith("_"):
                continue
            if child.name in protected:
                continue
            rj_p = child / "RUN.json"
            if not rj_p.is_file() or rj_p.is_symlink():
                _add_protect(child.name, "missing_run_json")
                continue
            try:
                rdoc = read_json_object(rj_p)
            except Exception:
                _add_protect(child.name, "invalid_run_json")
                continue
            jj_p = child / "JUDGE.json"
            jdoc = None
            if jj_p.is_file() and not jj_p.is_symlink():
                try:
                    jdoc = read_json_object(jj_p)
                except Exception:
                    jdoc = None
            rid = str(rdoc.get("run_id") or child.name)
            if rid in protected:
                _add_protect(child.name, "active_host_process")
                continue
            rlane = infer_lane(rid, jdoc, rdoc)
            if lane_filter is not None and rlane != lane_filter:
                # Never inspect opposite-lane RUN_MANIFEST.json or source dirs!
                continue
            h = str(rdoc.get("host") or "") or None
            if h and h not in hosts_to_probe and (not isinstance(transport, LocalAndSshTransport) or h in transport.sites):
                hosts_to_probe.append(h)
            run_meta[rid] = {"state_dir": child, "run_doc": rdoc, "judge_doc": jdoc, "lane": rlane}

    # Step 3: Live uncached Docker containers AND Mounts across worker hosts BEFORE reading any RUN_MANIFEST.json!
    containers_by_host: dict[str, set[str] | None] = {}
    mounts_by_host: dict[str, set[str] | None] = {}
    unreachable_hosts: set[str] = set()
    for host in hosts_to_probe:
        running = transport.list_running_containers(host)
        containers_by_host[host] = running
        mount_map = transport.list_container_mount_sources(host)
        if running is None or mount_map is None:
            unreachable_hosts.add(host)
            mounts_by_host[host] = None
        else:
            all_m: set[str] = set()
            for mset in mount_map.values():
                all_m.update(mset)
            mounts_by_host[host] = all_m

    all_running_tokens: set[str] = set()
    for cset in containers_by_host.values():
        if cset:
            all_running_tokens.update(cset)

    # First pass: protect ALL live container / mount / unreachable-host runs BEFORE touching any RUN_MANIFEST.json!
    inactive_meta: dict[str, dict[str, Any]] = {}
    for rid, info in run_meta.items():
        rdoc = info["run_doc"]
        host = str(rdoc.get("host") or "") or None
        cname = str(rdoc.get("container_name") or "") or None
        cid = str(rdoc.get("container_id") or "") or None
        scratch_raw = str(rdoc.get("scratch") or "") or None
        run_path_raw = str(rdoc.get("run_path") or "") or None

        if host and host in unreachable_hosts:
            _add_protect(rid, f"worker_host_docker_probe_unreachable:{host}")
            continue
        host_running = containers_by_host.get(host) if host else set()
        host_mounts = mounts_by_host.get(host) if host else set()
        if host_running is None or host_mounts is None:
            _add_protect(rid, f"worker_host_docker_probe_unreachable:{host}")
            continue

        container_active = bool(
            (cname and cname in host_running)
            or (cid and (cid in host_running or cid[:12] in host_running))
            or any(rid in tok for tok in all_running_tokens)
        )
        if container_active:
            _add_protect(rid, "active_worker_container")
            continue

        mount_active = _mount_overlaps_path(host_mounts, scratch_raw) or _mount_overlaps_run_body(
            host_mounts, run_path_raw
        )
        if mount_active:
            _add_protect(rid, "active_worker_container_mount")
            continue

        inactive_meta[rid] = info

    # Step 4: ONLY for non-active same-lane runs, inspect RUN_MANIFEST.json for superseding lineage
    superseded_ids: set[str] = set()
    for rid, info in inactive_meta.items():
        rp_raw = info["run_doc"].get("run_path")
        if isinstance(rp_raw, str) and rp_raw:
            mp = Path(rp_raw) / "RUN_MANIFEST.json"
            if mp.is_file() and not mp.is_symlink():
                try:
                    mdoc = read_json_object(mp)
                    rf = mdoc.get("resumed_from")
                    if isinstance(rf, dict) and isinstance(rf.get("prior_run_id"), str) and rf["prior_run_id"]:
                        superseded_ids.add(rf["prior_run_id"])
                except Exception:
                    pass

    for rid, info in inactive_meta.items():
        state_dir: Path = info["state_dir"]
        rdoc: dict[str, Any] = info["run_doc"]
        cname = str(rdoc.get("container_name") or "") or None
        cid = str(rdoc.get("container_id") or "") or None
        wexit = rdoc.get("writer_exited_at")
        has_valid_exit = isinstance(wexit, (int, float)) and not isinstance(wexit, bool) and math.isfinite(wexit) and wexit > 0
        box_stopped = rdoc.get("box_stopped") is True
        phase = str(rdoc.get("phase") or "")
        run_path = Path(rdoc["run_path"]) if isinstance(rdoc.get("run_path"), str) and rdoc.get("run_path") else None

        has_v012_marker = (
            _find_bound_sealed_ready_marker(
                rid,
                run_path,
                state_dir,
                expected_writer_exited_at=float(wexit) if has_valid_exit else None,
            )
            is not None
            and bool(cname or cid)
        )
        closeout_receipts = _find_bound_closeout_receipts(rid, run_path, state_dir)
        is_strong_sealed = bool(
            box_stopped and has_valid_exit and (has_v012_marker or (phase == "sealed" and bool(closeout_receipts)))
        )
        # MF #5: superseded_and_stopped requires box_stopped + locatable container identity (live absent verified above)
        is_strong_superseded = bool(rid in superseded_ids and box_stopped and bool(cname or cid))

        if not (is_strong_sealed or is_strong_superseded):
            if not has_valid_exit:
                _add_protect(rid, "missing_writer_exited_at_unsealed")
            elif not box_stopped:
                _add_protect(rid, "box_not_stopped_unsealed")
            else:
                _add_protect(rid, "missing_complete_sealed_receipts")

    all_active_mount_sources: set[str] = set()
    for mset in mounts_by_host.values():
        if mset:
            all_active_mount_sources.update(mset)

    return {
        "protected_run_ids": protected,
        "protection_reasons": {k: reasons[k] for k in sorted(reasons)},
        "probed_worker_hosts": hosts_to_probe,
        "unreachable_worker_hosts": sorted(unreachable_hosts),
        "active_process_run_ids": sorted(proc_rids),
        "_active_cmdlines": list(cmdlines),
        "_active_mount_sources": all_active_mount_sources,
    }


def _problem_identity_key(judge_doc: dict[str, Any]) -> tuple[str, str] | None:
    task = str(judge_doc.get("task") or "")
    if task == "kaggle":
        kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
        comp = str(kcfg.get("competition") or "").strip()
        return ("kaggle", comp) if comp else None
    if task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        for key in ("problem_id", "task_id", "slug", "name"):
            val = str(dcfg.get(key) or "").strip()
            if val:
                return ("darvin", val)
        extra_keys = [k for k, v in judge_doc.items() if k not in ("task", "platform") and isinstance(v, dict)]
        if len(extra_keys) == 1:
            return ("darvin", extra_keys[0])
        return None
    if task == "rsi_research":
        rcfg = judge_doc.get("research") if isinstance(judge_doc.get("research"), dict) else {}
        slug = str(rcfg.get("slug") or "").strip()
        return ("rsi_research", slug) if slug else None
    return None


def resolve_run_explicit_memory_policy(
    run_id: str,
    *,
    state_root: Path,
    u_local_root: Path,
) -> dict[str, Any]:
    """Read frozen `#357` explicit memory & post_run policy from RUN/LAUNCH_POLICY/RUN_MANIFEST (read-only).

    - When explicit `memory` policy is present (including `sources: []`), housekeeper MUST NOT auto-backfill
      recent runs via `find_prior_u_local_dir`.
    - Legacy runs without `memory`/`post_run` keys return `explicit_memory=False` so existing behavior stays intact.
    """
    state_dir = Path(state_root) / run_id
    docs: list[dict[str, Any]] = []
    run_path: Path | None = None
    for candidate in (
        state_dir / "LAUNCH_POLICY.json",
        state_dir / "host" / "LAUNCH_POLICY.json",
        state_dir / "RUN.json",
    ):
        if candidate.is_file() and not candidate.is_symlink():
            try:
                d = read_json_object(candidate)
                docs.append(d)
                if run_path is None and isinstance(d.get("run_path"), str) and d["run_path"]:
                    run_path = Path(d["run_path"])
            except Exception:
                pass
    if run_path is not None and run_path.is_dir() and not run_path.is_symlink():
        for candidate in (run_path / "RUN_MANIFEST.json", run_path / "LAUNCH_POLICY.json"):
            if candidate.is_file() and not candidate.is_symlink():
                try:
                    docs.append(read_json_object(candidate))
                except Exception:
                    pass

    memory_cfg: dict[str, Any] | None = None
    memory_bindings: list[dict[str, Any]] | None = None
    post_run_cfg: dict[str, Any] | None = None
    frozen_tree_path: Path | None = None

    for d in docs:
        if memory_cfg is None and isinstance(d.get("memory"), dict):
            memory_cfg = d["memory"]
        if memory_bindings is None and isinstance(d.get("memory_bindings"), list):
            memory_bindings = [x for x in d["memory_bindings"] if isinstance(x, dict)]
        if post_run_cfg is None and isinstance(d.get("post_run"), dict):
            post_run_cfg = d["post_run"]
        if frozen_tree_path is None and isinstance(d.get("memory_tree_path"), str) and d["memory_tree_path"].strip():
            cand_tp = Path(d["memory_tree_path"].strip())
            if cand_tp.is_file() and not cand_tp.is_symlink():
                frozen_tree_path = cand_tp

    explicit_memory = bool(
        (isinstance(memory_cfg, dict) and "sources" in memory_cfg and isinstance(memory_cfg["sources"], list))
        or memory_bindings is not None
    )
    prior_dirs: list[Path] = []
    allowed_roots: list[Path] = [Path(u_local_root)]
    if explicit_memory:
        if memory_bindings is not None:
            for b in memory_bindings:
                tp = b.get("tree_path")
                if isinstance(tp, str) and tp.strip():
                    p = Path(tp.strip())
                    if p.name == "TREE_NEXT.md" and p.parent.is_dir() and not p.parent.is_symlink():
                        owner_u = resolve_u_local_root_for_artifact(p)
                        if owner_u not in prior_dirs:
                            prior_dirs.append(owner_u)
                            if owner_u.parent not in allowed_roots:
                                allowed_roots.append(owner_u.parent)
                        continue
                rid_b = b.get("run_id")
                if isinstance(rid_b, str) and rid_b.strip():
                    cand_u = Path(u_local_root) / rid_b.strip()
                    if resolve_u_local_generation(cand_u, allow_legacy_flat=True)["ok"] and cand_u not in prior_dirs:
                        prior_dirs.append(cand_u)
        elif isinstance(memory_cfg, dict):
            for s in memory_cfg.get("sources") or []:
                if not isinstance(s, dict):
                    continue
                parts = s.get("parts")
                if isinstance(parts, list) and "tree" not in parts:
                    continue
                sid = str(s.get("run_id") or s.get("source_id") or "").strip()
                if not sid:
                    continue
                cand_u = Path(u_local_root) / sid
                if resolve_u_local_generation(cand_u, allow_legacy_flat=True)["ok"] and cand_u not in prior_dirs:
                    prior_dirs.append(cand_u)

    explicit_auto_u_local: bool | None = None
    explicit_save_assets: bool | None = None
    if isinstance(post_run_cfg, dict):
        if "auto_u_local" in post_run_cfg and isinstance(post_run_cfg["auto_u_local"], bool):
            explicit_auto_u_local = post_run_cfg["auto_u_local"]
        if "save_assets" in post_run_cfg and isinstance(post_run_cfg["save_assets"], bool):
            explicit_save_assets = post_run_cfg["save_assets"]

    return {
        "explicit_memory": explicit_memory,
        "prior_u_local_dirs": prior_dirs,
        "allowed_prior_roots": allowed_roots,
        "frozen_tree_path": frozen_tree_path,
        "explicit_auto_u_local": explicit_auto_u_local,
        "explicit_save_assets": explicit_save_assets,
    }


def find_prior_u_local_dir(
    run_id: str,
    *,
    lane: str,
    state_root: Path,
    u_local_root: Path,
) -> Path | None:
    """Automatically find the nearest prior round's U-Local dir for the same problem to carry forward dead ends."""
    state_root = Path(state_root)
    u_local_root = Path(u_local_root)
    if not u_local_root.is_dir():
        return None

    chain = resolve_resumed_from_chain(run_id, state_root=state_root)
    for anc in reversed(chain[:-1]):
        cand_dir = u_local_root / anc
        if resolve_u_local_generation(cand_dir, allow_legacy_flat=True)["ok"]:
            return cand_dir

    cur_state = state_root / run_id
    try:
        cur_run = read_json_object(cur_state / "RUN.json")
        cur_judge = read_json_object(cur_state / "JUDGE.json")
    except Exception:
        return None
    cur_prob = _problem_identity_key(cur_judge)
    cur_exit = cur_run.get("writer_exited_at")
    if cur_prob is None or not isinstance(cur_exit, (int, float)) or isinstance(cur_exit, bool):
        return None

    best_prior: tuple[float, Path] | None = None
    for sib in sorted(state_root.iterdir(), key=lambda p: p.name):
        if not sib.is_dir() or sib.is_symlink() or sib.name == run_id or sib.name.startswith("_"):
            continue
        u_dir = u_local_root / sib.name
        if not resolve_u_local_generation(u_dir, allow_legacy_flat=True)["ok"]:
            continue
        try:
            s_run = read_json_object(sib / "RUN.json")
            s_judge = read_json_object(sib / "JUDGE.json")
        except Exception:
            continue
        if infer_lane(sib.name, s_judge, s_run) != lane:
            continue
        if _problem_identity_key(s_judge) != cur_prob:
            continue
        s_exit = s_run.get("writer_exited_at")
        if not isinstance(s_exit, (int, float)) or isinstance(s_exit, bool) or float(s_exit) >= float(cur_exit):
            continue
        if best_prior is None or float(s_exit) > best_prior[0]:
            best_prior = (float(s_exit), u_dir)

    return best_prior[1] if best_prior is not None else None


# ---------------------------------------------------------------------------
# 7-Day SHA-Verified Safe Cleanup Engine (6 Iron Gates, Post-Codex Hardened)
# ---------------------------------------------------------------------------


def validate_cleanup_scratch_path(
    scratch_path: str,
    *,
    allowed_scratch_roots: tuple[Path, ...] = DEFAULT_ALLOWED_SCRATCH_ROOTS,
    check_local_fs: bool = False,
) -> tuple[bool, str | None]:
    """Gate 5 (MF #3): Strict whitelist (`<allowed_root>/gen2-*`) + forbidden blacklist + ancestor-by-ancestor symlink ban."""
    if not isinstance(scratch_path, str) or not scratch_path.strip():
        return False, "path_empty"
    if any(ch in scratch_path for ch in ("*", "?", "[", "]", "\x00", "\n", "\r")):
        return False, "path_contains_forbidden_chars"
    p = Path(scratch_path)
    if not p.is_absolute():
        return False, "path_not_absolute"
    if ".." in p.parts:
        return False, "path_contains_parent_traversal"

    norm_str = os.path.normpath(scratch_path)
    norm_p = Path(norm_str)

    if norm_str == "/" or norm_str.rstrip("/") == "":
        return False, "path_forbidden_root"
    if "runtime" in norm_p.parts:
        return False, "path_forbidden_runtime_segment"
    for forb in FORBIDDEN_CLEANUP_PREFIXES:
        fn = forb.rstrip("/")
        if norm_str == fn or norm_str.startswith(fn + "/"):
            return False, "path_forbidden_prefix"

    matched_root: Path | None = None
    for root in allowed_scratch_roots:
        r_norm = Path(os.path.normpath(str(root)))
        if norm_p.parent == r_norm:
            matched_root = r_norm
            break
    if matched_root is None:
        return False, "path_outside_whitelist_direct_child"
    if not norm_p.name.startswith("gen2-"):
        return False, "path_basename_must_start_with_gen2"
    try:
        validate_single_segment(norm_p.name, "scratch_dir_name")
    except ValueError:
        return False, "path_invalid_single_segment"

    if check_local_fs:
        # MF #3: Walk EVERY ancestor component from `/` down to norm_p rejecting ANY intermediate or leaf symlink!
        try:
            validate_no_symlink_ancestors(norm_p)
        except ValueError:
            return False, "path_or_ancestor_is_symlink"
        if norm_p.exists():
            real_p = norm_p.resolve()
            real_root = matched_root.resolve()
            real_str = str(real_p)
            if real_str == "/" or "runtime" in real_p.parts:
                return False, "realpath_forbidden_runtime_segment"
            for forb in FORBIDDEN_CLEANUP_PREFIXES:
                fn = forb.rstrip("/")
                if real_str == fn or real_str.startswith(fn + "/"):
                    return False, "realpath_forbidden_prefix"
            if real_p.parent != real_root or not real_p.name.startswith("gen2-"):
                return False, "realpath_escapes_whitelist"
            if not real_p.is_dir():
                return False, "path_not_directory"

    return True, None


_REMOTE_USAGE_CHECK_SCRIPT = r"""
import json, os, sys

scratch = os.path.normpath(sys.argv[1])
run_id = sys.argv[2]
prefix = scratch.rstrip("/") + "/"

# Check every ancestor symlink from `/` down to scratch (MF #3)
walk = "/"
for part in [p for p in scratch.split(os.sep) if p]:
    walk = os.path.join(walk, part)
    if os.path.islink(walk):
        print(json.dumps({"ok": True, "in_use": True, "reasons": ["scratch_or_ancestor_symlink"]}))
        sys.exit(0)

in_use = False
reasons = []

if os.path.isdir("/proc"):
    my_pid = str(os.getpid())
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or pid == my_pid:
            continue
        pdir = f"/proc/{pid}"
        try:
            raw = open(f"{pdir}/cmdline", "rb").read()
            if raw:
                cmd = raw.decode("utf-8", errors="replace").replace("\x00", " ")
                if scratch in cmd or (run_id and run_id in cmd):
                    in_use = True
                    reasons.append("active_process_cmdline")
                    break
        except OSError:
            pass
        try:
            cwd = os.readlink(f"{pdir}/cwd")
            if cwd == scratch or cwd.startswith(prefix):
                in_use = True
                reasons.append("active_process_cwd")
                break
        except OSError:
            pass
        try:
            for fdname in os.listdir(f"{pdir}/fd"):
                try:
                    lnk = os.readlink(f"{pdir}/fd/{fdname}")
                    if lnk == scratch or lnk.startswith(prefix):
                        in_use = True
                        reasons.append("active_process_open_fd")
                        break
                except OSError:
                    continue
            if in_use:
                break
        except OSError:
            pass

print(json.dumps({"ok": True, "in_use": in_use, "reasons": reasons}))
""".strip()


_REMOTE_SAFE_DELETE_SCRIPT = r"""
import json, os, shutil, sys

scratch = sys.argv[1]
allowed_roots = json.loads(sys.argv[2])
forbidden = ["/mnt/disk0", "/mnt/disk0/zzt", "/mnt/disk1", "/mnt/disk3", "/mnt/zt/disk4"]

if not os.path.isabs(scratch) or ".." in scratch.split(os.sep):
    print(json.dumps({"outcome": "failed", "error": "invalid_path", "freed_bytes": 0}))
    sys.exit(2)

norm = os.path.normpath(scratch)
parts = [p for p in norm.split(os.sep) if p]
if not parts or "runtime" in parts:
    print(json.dumps({"outcome": "failed", "error": "forbidden_segment", "freed_bytes": 0}))
    sys.exit(2)
for f in forbidden:
    if norm == f or norm.startswith(f + "/"):
        print(json.dumps({"outcome": "failed", "error": "forbidden_prefix", "freed_bytes": 0}))
        sys.exit(2)

matched = None
for r in allowed_roots:
    rn = os.path.normpath(r)
    if os.path.dirname(norm) == rn and os.path.basename(norm).startswith("gen2-"):
        matched = rn
        break
if matched is None:
    print(json.dumps({"outcome": "failed", "error": "outside_whitelist", "freed_bytes": 0}))
    sys.exit(2)

# MF #3: Reject symlinks at EVERY ancestor component from `/` down to norm!
walk = "/"
for part in parts:
    walk = os.path.join(walk, part)
    if os.path.islink(walk):
        print(json.dumps({"outcome": "failed", "error": "ancestor_or_target_symlink_rejected", "freed_bytes": 0}))
        sys.exit(2)

if not os.path.exists(norm):
    print(json.dumps({"outcome": "already_absent", "freed_bytes": 0}))
    sys.exit(0)

real_p = os.path.realpath(norm)
real_r = os.path.realpath(matched)
real_parts = [p for p in real_p.split(os.sep) if p]
if not real_parts or "runtime" in real_parts:
    print(json.dumps({"outcome": "failed", "error": "realpath_forbidden_segment", "freed_bytes": 0}))
    sys.exit(2)
for f in forbidden:
    if real_p == f or real_p.startswith(f + "/"):
        print(json.dumps({"outcome": "failed", "error": "realpath_forbidden_prefix", "freed_bytes": 0}))
        sys.exit(2)
if os.path.dirname(real_p) != real_r or not os.path.basename(real_p).startswith("gen2-"):
    print(json.dumps({"outcome": "failed", "error": "realpath_escape", "freed_bytes": 0}))
    sys.exit(2)
if not os.path.isdir(real_p):
    print(json.dumps({"outcome": "failed", "error": "not_directory", "freed_bytes": 0}))
    sys.exit(2)

total_bytes = 0
for dp, _dns, fns in os.walk(real_p, followlinks=False):
    for fn in fns:
        try:
            total_bytes += os.lstat(os.path.join(dp, fn)).st_size
        except OSError:
            pass

shutil.rmtree(real_p)
print(json.dumps({"outcome": "deleted", "freed_bytes": total_bytes}))
""".strip()


def _default_host_scratch_in_use_check(
    transport: WorkerTransport,
    host: str,
    scratch_path: str,
    run_id: str,
) -> bool | None:
    """MF #4: Live uncached check whether any process on `host` has cmdline/cwd/fd touching `scratch_path` or `run_id`."""
    if not isinstance(transport, LocalAndSshTransport):
        return False
    if transport._is_local(host):
        norm = os.path.normpath(scratch_path)
        try:
            validate_no_symlink_ancestors(Path(norm))
        except ValueError:
            return True
        return _local_proc_uses_path(norm, run_id)
    try:
        proc = transport._run_host_cmd(
            host,
            ["python3", "-c", _REMOTE_USAGE_CHECK_SCRIPT, scratch_path, run_id],
            timeout=30,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    try:
        doc = json.loads(proc.stdout)
        if not doc.get("ok"):
            return None
        return bool(doc.get("in_use", True))
    except ValueError:
        return None


def _default_scratch_deleter(
    transport: WorkerTransport,
    host: str,
    scratch_path: str,
    allowed_scratch_roots: tuple[Path, ...],
) -> tuple[str, int, str | None]:
    """MF #3 & #7: Safely delete verified scratch dir; returns (outcome, freed_bytes, error_code).

    `outcome` is strictly one of: `"deleted"`, `"already_absent"`, `"uncertain_needs_verify"`, `"failed"`.
    """
    is_local = isinstance(transport, LocalAndSshTransport) and transport._is_local(host)
    ok_path, path_err = validate_cleanup_scratch_path(
        scratch_path,
        allowed_scratch_roots=allowed_scratch_roots,
        check_local_fs=is_local,
    )
    if not ok_path:
        return "failed", 0, f"gate5_delete_refused:{path_err}"

    if is_local:
        target = Path(os.path.normpath(scratch_path))
        if not target.exists():
            return "already_absent", 0, None
        total_bytes = 0
        for dp, _dns, fns in os.walk(target, followlinks=False):
            for fn in fns:
                try:
                    total_bytes += os.lstat(os.path.join(dp, fn)).st_size
                except OSError:
                    pass
        try:
            shutil.rmtree(target)
            return "deleted", total_bytes, None
        except OSError:
            return "uncertain_needs_verify", 0, "local_rmtree_oserror"

    if isinstance(transport, LocalAndSshTransport):
        try:
            proc = transport._run_host_cmd(
                host,
                [
                    "python3",
                    "-c",
                    _REMOTE_SAFE_DELETE_SCRIPT,
                    scratch_path,
                    json.dumps([str(r) for r in allowed_scratch_roots]),
                ],
                timeout=120,
            )
        except Exception:
            return "uncertain_needs_verify", 0, "remote_delete_transport_error"
        if proc.returncode != 0:
            return "failed", 0, f"remote_delete_failed_rc_{proc.returncode}"
        try:
            res = json.loads(proc.stdout)
            outcome = str(res.get("outcome") or "failed")
            if outcome in ("deleted", "already_absent"):
                return outcome, int(res.get("freed_bytes") or 0), None
            return "failed", 0, str(res.get("error") or "remote_delete_unknown_error")
        except ValueError:
            return "uncertain_needs_verify", 0, "remote_delete_invalid_json"

    return "failed", 0, "unsupported_transport_for_delete"


def _verify_shared_archive_live(
    *,
    lake_root: Path,
    lane: str,
    run_id: str,
    transport: WorkerTransport,
    host: str,
    scratch_path: str,
    now_epoch: float,
    min_age_seconds: float,
) -> dict[str, Any]:
    """MF #1, #2, #3: Strict TZ archive age + ancestor-symlink-free L0 + host/scratch binding + 1:1 exact source equivalence."""
    l0_run_dir = Path(lake_root) / "l0/subagents" / lane / run_id
    try:
        validate_no_symlink_ancestors(l0_run_dir)
    except ValueError:
        return {"ok": False, "reasons": ["shared_lake_l0_ancestor_symlink_rejected"], "archived_job_shas": {}}
    if not l0_run_dir.is_dir():
        return {"ok": False, "reasons": ["shared_lake_l0_run_dir_missing"], "archived_job_shas": {}}

    job_dirs = sorted(p for p in l0_run_dir.iterdir() if not p.name.startswith("."))
    if not job_dirs:
        return {"ok": False, "reasons": ["no_archived_jobs_on_shared_lake"], "archived_job_shas": {}}

    reasons: list[str] = []
    archived_job_shas: dict[str, dict[str, str]] = {}
    archived_epochs: list[float] = []
    archived_iso_list: list[str] = []
    norm_scratch = os.path.normpath(scratch_path)

    for jdir in job_dirs:
        if jdir.is_symlink() or not jdir.is_dir():
            reasons.append("non_dir_or_symlink_in_l0_run")
            continue
        jid = jdir.name
        rec_p = jdir / RESERVED_ARCHIVE_FILENAME
        if not rec_p.is_file() or rec_p.is_symlink():
            reasons.append("missing_archived_json")
            continue
        try:
            rec = read_json_object(rec_p)
        except Exception:
            reasons.append("invalid_archived_json")
            continue
        # MF #2: Bind source_host AND canonical source_scratch in ARCHIVED.json!
        rec_src_host = rec.get("source_host")
        rec_src_scratch = rec.get("source_scratch")
        if (
            rec.get("schema") != ARCHIVE_SCHEMA_VERSION
            or rec.get("lane") != lane
            or rec.get("run_id") != run_id
            or rec.get("job_id") != jid
            or rec.get("sha_all_matched") is not True
            or rec_src_host != host
            or not isinstance(rec_src_scratch, str)
            or not rec_src_scratch.strip()
            or os.path.normpath(rec_src_scratch) != norm_scratch
        ):
            reasons.append("archived_receipt_identity_or_source_binding_mismatch")
            continue

        # MF #1: Strict timezone-aware ISO-8601 timestamp >= 7d
        arch_iso = rec.get("archived_at_utc")
        arch_ep = _parse_strict_iso_tz_epoch(arch_iso)
        if arch_ep is None:
            reasons.append("missing_or_naive_archived_at_utc")
        else:
            archived_epochs.append(arch_ep)
            archived_iso_list.append(str(arch_iso))
            if (now_epoch - arch_ep) < min_age_seconds:
                reasons.append("archive_age_below_min_days")

        rec_files = rec.get("files")
        if not isinstance(rec_files, dict) or not rec_files:
            reasons.append("archived_files_map_empty")
            continue
        expected_on_disk = set(rec_files.keys()) | {RESERVED_ARCHIVE_FILENAME}
        try:
            _verify_exact_directory_fileset(jdir, expected_on_disk)
        except Exception:
            reasons.append("shared_disk_fileset_mismatch")
            continue

        job_shas: dict[str, str] = {}
        file_ok = True
        for fname, finfo in sorted(rec_files.items()):
            if not isinstance(finfo, dict):
                reasons.append("invalid_file_meta")
                file_ok = False
                break
            fp = jdir / fname
            expected_sha = finfo.get("sha256")
            expected_size = finfo.get("size")
            try:
                actual_size = fp.stat().st_size
                actual_sha = sha256_file(fp)
            except OSError:
                reasons.append("shared_disk_read_error")
                file_ok = False
                break
            if actual_size != expected_size or actual_sha != expected_sha:
                reasons.append("shared_disk_sha_or_size_mismatch")
                file_ok = False
                break
            job_shas[fname] = actual_sha
        if file_ok:
            archived_job_shas[jid] = job_shas

    # MF #2: Live 1:1 exact equivalence against FULL source scratch inventory!
    estimated_bytes = 0
    source_already_absent = False
    try:
        scan = transport.inspect_scratch_jobs(host, scratch_path)
    except Exception:
        reasons.append("source_scratch_scan_failed")
        scan = None

    if scan is not None:
        if scan.error:
            reasons.append("source_scratch_scan_error")
        elif not scan.exists:
            source_already_absent = True
            reasons.append("source_scratch_already_absent")
        else:
            if scan.extra_top_level_entries:
                reasons.append("source_scratch_has_unarchived_top_level_entries")
            if not scan.has_subagents_dir:
                reasons.append("source_scratch_missing_subagents_dir")
            if scan.extra_subagents_entries:
                reasons.append("source_scratch_has_extra_subagents_entries")
            if scan.non_regular_job_entries:
                reasons.append("source_scratch_has_non_regular_job_entries")
            if not scan.jobs:
                reasons.append("source_scratch_subagents_empty")
            else:
                if set(scan.jobs.keys()) != set(archived_job_shas.keys()):
                    reasons.append("source_vs_archive_job_set_mismatch")
                for src_jid, src_job in sorted(scan.jobs.items()):
                    estimated_bytes += sum(f.size for f in src_job.files.values())
                    if src_jid not in archived_job_shas:
                        reasons.append("source_job_missing_from_shared_archive")
                        continue
                    arch_map = archived_job_shas[src_jid]
                    if set(src_job.files.keys()) != set(arch_map.keys()):
                        reasons.append("source_vs_archive_fileset_mismatch")
                        continue
                    for fname, fspec in src_job.files.items():
                        if arch_map.get(fname) != fspec.sha256:
                            reasons.append("source_vs_archive_sha_mismatch")
                            break

    return {
        "ok": len(reasons) == 0 and len(archived_job_shas) > 0,
        "reasons": sorted(set(reasons)),
        "archived_job_shas": archived_job_shas,
        "oldest_archived_at_utc": min(archived_iso_list) if archived_iso_list else None,
        "newest_archived_at_utc": max(archived_iso_list) if archived_iso_list else None,
        "min_archive_age_days": (
            round((now_epoch - max(archived_epochs)) / 86400.0, 3) if archived_epochs else None
        ),
        "estimated_bytes": estimated_bytes,
        "source_already_absent": source_already_absent,
    }


def _live_host_occupancy_check(
    *,
    rec: RunDiscoveryRecord,
    scratch_str: str,
    transport: WorkerTransport,
    host_scratch_in_use_checker: Callable[[str, str, str], bool | None] | None,
) -> list[str]:
    """MF #4: Live uncached Docker container + Mounts + host process check on `rec.host`."""
    reasons: list[str] = []
    if not rec.host:
        return ["gate4_missing_host"]
    live_containers = transport.list_running_containers(rec.host)
    live_mounts_map = transport.list_container_mount_sources(rec.host)
    if live_containers is None or live_mounts_map is None:
        reasons.append("gate4_live_docker_probe_failed")
    else:
        if (
            (rec.container_name and rec.container_name in live_containers)
            or (rec.container_id and (rec.container_id in live_containers or rec.container_id[:12] in live_containers))
            or any(rec.run_id in tok for tok in live_containers)
        ):
            reasons.append("gate4_live_container_still_running")
        all_mounts: set[str] = set()
        for mset in live_mounts_map.values():
            all_mounts.update(mset)
        if _mount_overlaps_path(all_mounts, scratch_str):
            reasons.append("gate4_live_container_mounts_scratch")

    if host_scratch_in_use_checker is not None:
        in_use = host_scratch_in_use_checker(rec.host, scratch_str, rec.run_id)
    else:
        in_use = _default_host_scratch_in_use_check(transport, rec.host, scratch_str, rec.run_id)
    if in_use is None:
        reasons.append("gate4_live_process_check_failed")
    elif in_use:
        reasons.append("gate4_scratch_in_use_by_process")
    return reasons


def evaluate_and_run_7day_cleanup(
    *,
    discovered_runs: list[RunDiscoveryRecord],
    lane: str,
    lake_root: Path,
    transport: WorkerTransport,
    protected_run_ids: set[str] | frozenset[str],
    allowed_scratch_roots: tuple[Path, ...] = DEFAULT_ALLOWED_SCRATCH_ROOTS,
    min_age_days: float = HARD_MIN_CLEANUP_AGE_DAYS,
    execute_cleanup: bool = False,
    dry_run: bool = False,
    now_epoch: float | None = None,
    audit_log_path: Path | None = None,
    audit_confined_root: Path | None = None,
    cleanup_lock_root: Path | None = None,
    host_scratch_in_use_checker: Callable[[str, str, str], bool | None] | None = None,
    scratch_deleter: Callable[[str, str, tuple[Path, ...]], tuple[str, int, str | None]] | None = None,
) -> dict[str, Any]:
    """Evaluate every run's scratch dir against ALL 6 iron gates; two-phase crash-safe audit & canonical source lock."""
    validate_lane(lane)
    validated_days = validate_cleanup_min_age_days(min_age_days)
    now_ts = float(now_epoch) if now_epoch is not None else time.time()
    min_age_sec = validated_days * 86400.0
    effective_execute = bool(execute_cleanup and not dry_run)

    eff_audit_path: Path | None
    eff_audit_confined: Path | None
    if audit_log_path is not None:
        eff_audit_path = Path(audit_log_path)
        eff_audit_confined = Path(audit_confined_root) if audit_confined_root is not None else eff_audit_path.parent
    elif not dry_run:
        eff_audit_path = Path(lake_root) / "CLEANUP_AUDIT.jsonl"
        eff_audit_confined = Path(lake_root)
    else:
        eff_audit_path = None
        eff_audit_confined = None

    # MF #6: Global canonical source lock root (NOT tied to caller's --lake-root or --lock-path!)
    eff_cleanup_lock_root = Path(cleanup_lock_root) if cleanup_lock_root is not None else DEFAULT_CLEANUP_LOCK_ROOT

    summary_candidates: list[dict[str, Any]] = []
    batch_audit_records: list[dict[str, Any]] = []
    eligible_count = 0
    deleted_count = 0
    already_absent_count = 0
    skipped_count = 0
    total_freed_bytes = 0

    for rec in discovered_runs:
        if rec.lane != lane:
            continue
        blocking_reasons: list[str] = []

        # Gate 3 (MF #5): Strong exit proof & box_stopped & not protected
        if rec.run_id in protected_run_ids or rec.status == "skipped_active":
            blocking_reasons.append("gate3_protected_or_active_run")
        if rec.status != "verified_exited" or rec.exit_proof not in STRONG_CLEANUP_EXIT_PROOFS:
            blocking_reasons.append(f"gate3_weak_or_missing_exit_proof:{rec.exit_proof or rec.status}")
        if rec.box_stopped is not True:
            blocking_reasons.append("gate3_box_not_stopped")
        if rec.exit_proof == "superseded_and_stopped" and not (rec.container_name or rec.container_id):
            blocking_reasons.append("gate3_superseded_missing_container_identity")
        if rec.exit_proof == "sealed_ready_for_rescue":
            if (rec.exit_proof_details or {}).get("marker_schema") != SEALED_READY_MARKER_SCHEMA or not (
                rec.container_name or rec.container_id
            ):
                blocking_reasons.append("gate3_sealed_ready_marker_incomplete")

        # Gate 5 (MF #3): Strict path whitelist + forbidden blacklist + ancestor-by-ancestor symlink ban
        scratch_str = rec.scratch or ""
        check_local = isinstance(transport, LocalAndSshTransport) and transport._is_local(rec.host or "")
        if not scratch_str:
            blocking_reasons.append("gate5_missing_scratch_path")
        else:
            ok_path, path_err = validate_cleanup_scratch_path(
                scratch_str,
                allowed_scratch_roots=allowed_scratch_roots,
                check_local_fs=check_local,
            )
            if not ok_path:
                blocking_reasons.append(f"gate5_path_rejected:{path_err}")

        # Gate 1 (exit time anchor): now - writer_exited_at >= 7d
        age_days_exit: float | None = None
        if rec.writer_exited_at is None or not math.isfinite(rec.writer_exited_at) or rec.writer_exited_at <= 0:
            blocking_reasons.append("gate1_missing_writer_exited_at")
        else:
            age_sec_exit = now_ts - rec.writer_exited_at
            age_days_exit = round(age_sec_exit / 86400.0, 3)
            if age_sec_exit < min_age_sec:
                blocking_reasons.append("gate1_writer_exit_age_below_7d")

        # Gate 4 (MF #4): Live container + Mounts + host process check
        if scratch_str and not any(r.startswith("gate5_") for r in blocking_reasons):
            blocking_reasons.extend(
                _live_host_occupancy_check(
                    rec=rec,
                    scratch_str=scratch_str,
                    transport=transport,
                    host_scratch_in_use_checker=host_scratch_in_use_checker,
                )
            )
        elif not rec.host:
            blocking_reasons.append("gate4_missing_host")

        # Gate 1 (archive time anchor) + Gate 2 (live 1:1 shared-disk SHA256 + source host/scratch binding)
        archive_check: dict[str, Any] = {
            "ok": False,
            "reasons": ["skipped_due_to_prior_gate_failure"],
            "archived_job_shas": {},
            "oldest_archived_at_utc": None,
            "newest_archived_at_utc": None,
            "min_archive_age_days": None,
            "estimated_bytes": 0,
            "source_already_absent": False,
        }
        if rec.host and scratch_str and not any(
            r.startswith(("gate5_", "gate3_protected", "gate4_live_container")) for r in blocking_reasons
        ):
            archive_check = _verify_shared_archive_live(
                lake_root=lake_root,
                lane=lane,
                run_id=rec.run_id,
                transport=transport,
                host=rec.host,
                scratch_path=scratch_str,
                now_epoch=now_ts,
                min_age_seconds=min_age_sec,
            )
            if not archive_check["ok"]:
                for ar in archive_check["reasons"]:
                    prefix = "gate1_" if "archive_age" in ar or "archived_at_utc" in ar else "gate2_"
                    blocking_reasons.append(f"{prefix}{ar}")

        eligible = len(blocking_reasons) == 0
        freed_bytes = 0
        action_taken: str

        base_audit = {
            "schema": CLEANUP_AUDIT_SCHEMA_VERSION,
            "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
            "lane": lane,
            "mode": "execute" if effective_execute else "dry_run",
            "run_id": rec.run_id,
            "host": rec.host,
            "scratch_ref": _safe_scratch_ref(scratch_str),
            "exit_proof": rec.exit_proof,
            "writer_exited_at": rec.writer_exited_at,
            "age_days_exit": age_days_exit,
            "oldest_archived_at_utc": archive_check.get("oldest_archived_at_utc"),
            "newest_archived_at_utc": archive_check.get("newest_archived_at_utc"),
            "age_days_archive": archive_check.get("min_archive_age_days"),
            "archived_job_shas": archive_check.get("archived_job_shas", {}),
            "estimated_bytes": int(archive_check.get("estimated_bytes") or 0),
        }

        if eligible:
            eligible_count += 1
            if effective_execute:
                assert rec.host is not None
                # MF #6: Acquire canonical per-source lock keyed by sha256(host:canonical_scratch)!
                canon_scratch = os.path.normpath(scratch_str)
                src_lock_key = hashlib.sha256(f"{rec.host}:{canon_scratch}".encode("utf-8")).hexdigest()[:24]
                src_lock_path = eff_cleanup_lock_root / f"cleanup_{src_lock_key}.lock"
                with file_lock(src_lock_path, confined_root=eff_cleanup_lock_root):
                    # MF #4: Immediately re-check live container Mounts + host process usage INSIDE source lock!
                    recheck_reasons = _live_host_occupancy_check(
                        rec=rec,
                        scratch_str=scratch_str,
                        transport=transport,
                        host_scratch_in_use_checker=host_scratch_in_use_checker,
                    )
                    if recheck_reasons:
                        blocking_reasons.extend([f"pre_delete_recheck_{r}" for r in recheck_reasons])
                        eligible = False
                        eligible_count -= 1
                        skipped_count += 1
                        action_taken = "skipped_in_lock_recheck"
                        rec_skip = {
                            **base_audit,
                            "event": "evaluate",
                            "eligible_for_cleanup": False,
                            "blocking_reasons": sorted(set(blocking_reasons)),
                            "freed_bytes": 0,
                            "action_taken": action_taken,
                        }
                        if eff_audit_path is not None:
                            _append_audit_jsonl(eff_audit_path, [rec_skip], confined_root=eff_audit_confined)
                        summary_candidates.append(rec_skip)
                        continue

                    # MF #7: Phase 1 — Write & fsync `delete_intent` BEFORE executing delete!
                    intent_rec = {
                        **base_audit,
                        "event": "delete_intent",
                        "eligible_for_cleanup": True,
                        "blocking_reasons": [],
                        "freed_bytes": 0,
                        "action_taken": "delete_intent",
                    }
                    if eff_audit_path is not None:
                        _append_audit_jsonl(eff_audit_path, [intent_rec], confined_root=eff_audit_confined)

                    # Execute deletion
                    if scratch_deleter is not None:
                        outcome, freed_bytes, del_err = scratch_deleter(rec.host, scratch_str, allowed_scratch_roots)
                    else:
                        outcome, freed_bytes, del_err = _default_scratch_deleter(
                            transport, rec.host, scratch_str, allowed_scratch_roots
                        )

                    # MF #7: Strict terminal accounting — NEVER count `already_absent` as `deleted`!
                    if outcome == "deleted":
                        deleted_count += 1
                        total_freed_bytes += int(freed_bytes)
                        action_taken = "deleted"
                    elif outcome == "already_absent":
                        already_absent_count += 1
                        freed_bytes = 0
                        action_taken = "already_absent"
                    elif outcome == "uncertain_needs_verify":
                        skipped_count += 1
                        freed_bytes = 0
                        if del_err:
                            blocking_reasons.append(f"delete_error:{del_err}")
                        action_taken = "uncertain_needs_verify"
                    else:
                        skipped_count += 1
                        freed_bytes = 0
                        if del_err:
                            blocking_reasons.append(f"delete_error:{del_err}")
                        action_taken = "failed"

                    # MF #7: Phase 2 — Write & fsync explicit terminal `delete_result`!
                    result_rec = {
                        **base_audit,
                        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "event": "delete_result",
                        "eligible_for_cleanup": True,
                        "blocking_reasons": sorted(set(blocking_reasons)),
                        "freed_bytes": int(freed_bytes),
                        "action_taken": action_taken,
                    }
                    if eff_audit_path is not None:
                        _append_audit_jsonl(eff_audit_path, [result_rec], confined_root=eff_audit_confined)
                    summary_candidates.append(result_rec)
                    continue
            else:
                skipped_count += 1
                action_taken = "dry_run_eligible"
        else:
            skipped_count += 1
            action_taken = "dry_run_skipped" if not effective_execute else "skipped"

        eval_rec = {
            **base_audit,
            "event": "evaluate",
            "eligible_for_cleanup": eligible,
            "blocking_reasons": sorted(set(blocking_reasons)),
            "freed_bytes": int(freed_bytes),
            "action_taken": action_taken,
        }
        batch_audit_records.append(eval_rec)
        summary_candidates.append(eval_rec)

    if eff_audit_path is not None and batch_audit_records:
        _append_audit_jsonl(eff_audit_path, batch_audit_records, confined_root=eff_audit_confined)

    # MF #11: Verify zero Scanner A/B hits across emitted cleanup audit records!
    audit_g2 = _scan_payload_dual_zero(summary_candidates, lane=lane, label="cleanup_audit")
    if not audit_g2["passed"]:
        raise ValueError("cleanup_audit_g2_dual_scan_failed")

    return {
        "mode": "execute" if effective_execute else "dry_run",
        "min_age_days": validated_days,
        "evaluated_count": len(summary_candidates),
        "eligible_count": eligible_count,
        "deleted_count": deleted_count,
        "already_absent_count": already_absent_count,
        "skipped_count": skipped_count,
        "total_freed_bytes": total_freed_bytes,
        "audit_log_recorded": eff_audit_path is not None,
        "audit_g2_dual_scan": audit_g2,
        "candidates": summary_candidates,
    }


def compute_ruler_alert_id(
    lane: str,
    task: str,
    run_id: str,
    ruler_id: str,
    reason: str,
) -> str:
    """Deterministic alert_id matching `ra-<16hex>` for idempotent deduplication."""
    raw = f"{lane}:{task}:{run_id}:{ruler_id}:{reason}".encode("utf-8")
    return "ra-" + hashlib.sha256(raw).hexdigest()[:16]


def _resolve_alert_lane_and_task(
    judge_doc: dict[str, Any],
    housekeeper_lane: str,
) -> tuple[str, str]:
    task = str(judge_doc.get("task") or "").strip()
    if housekeeper_lane == "research_dev" or task == "rsi_research":
        rcfg = judge_doc.get("research") if isinstance(judge_doc.get("research"), dict) else {}
        slug = str(rcfg.get("slug") or "rsi_research").strip() or "rsi_research"
        return "research", slug
    if task == "kaggle":
        kcfg = judge_doc.get("kaggle") if isinstance(judge_doc.get("kaggle"), dict) else {}
        slug = str(kcfg.get("competition") or "kaggle").strip() or "kaggle"
        return "kaggle", slug
    if task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        slug = (
            str(dcfg.get("slug") or dcfg.get("subnet_id") or dcfg.get("competition") or dcfg.get("problem_id") or "darvin")
            .strip()
            or "darvin"
        )
        return "darvin", slug
    return task or housekeeper_lane, task or "unknown"


def emit_ruler_alert(
    *,
    alerts_dir: Path,
    lane: str,
    task: str,
    run_id: str,
    ruler_id: str,
    ruler_sha256: str | None,
    reason: str,
    summary: str,
    evidence: dict[str, Any],
    dry_run: bool = False,
    confined_root: Path | None = None,
) -> dict[str, Any]:
    """Emit standardized `ruler-alert-v1` JSON atomically (0700/0600), idempotently, with Rule 0 research protection."""
    alert_id = compute_ruler_alert_id(lane, task, run_id, ruler_id, reason)

    # Rule 0 guard: research lane MUST NEVER emit into live E-Agent alerts queue!
    if lane in ("research", "research_dev") or task == "rsi_research":
        return {
            "alert_id": alert_id,
            "run_id": run_id,
            "reason": reason,
            "written": False,
            "action": "suppressed_rule0_research_lane",
        }

    alerts_dir = Path(alerts_dir)
    if confined_root is not None and paths_overlap(alerts_dir, DEFAULT_RESEARCH_LAKE_ROOT):
        return {
            "alert_id": alert_id,
            "run_id": run_id,
            "reason": reason,
            "written": False,
            "action": "suppressed_cross_lane_alerts_dir",
        }

    norm_sha = ruler_sha256 if isinstance(ruler_sha256, str) and len(ruler_sha256) == 64 else None
    alert_doc: dict[str, Any] = {
        "schema_version": RULER_ALERT_SCHEMA_VERSION,
        "alert_id": alert_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": lane,
        "task": task,
        "run_id": run_id,
        "ruler_id": ruler_id,
        "ruler_sha256": norm_sha,
        "reason": reason,
        "status": "open",
        "summary": summary[:400],
        "evidence": {
            "t0_promotion_path": evidence.get("t0_promotion_path"),
            "eval_receipts_paths": list(evidence.get("eval_receipts_paths") or []),
            "external_lb_anchors": list(evidence.get("external_lb_anchors") or []),
            "candidate_artifacts_root": evidence.get("candidate_artifacts_root"),
        },
    }
    schema_errs = validate_ruler_alert(alert_doc)
    if schema_errs:
        raise ValueError(f"ruler_alert_schema_validation_failed: {schema_errs}")

    alert_path = alerts_dir / f"{alert_id}.json"
    if alert_path.is_file() and not alert_path.is_symlink():
        try:
            existing = read_json_object(alert_path)
            existing_status = str(existing.get("status") or "").strip()
        except Exception:
            existing_status = ""
        if existing_status and existing_status != "open":
            return {
                "alert_id": alert_id,
                "run_id": run_id,
                "reason": reason,
                "written": False,
                "action": "preserved_non_open_status",
                "existing_status": existing_status,
            }
        return {
            "alert_id": alert_id,
            "run_id": run_id,
            "reason": reason,
            "written": False,
            "action": "already_open_idempotent",
            "existing_status": "open",
        }

    if dry_run:
        return {
            "alert_id": alert_id,
            "run_id": run_id,
            "reason": reason,
            "written": False,
            "action": "would_emit_alert",
        }

    ensure_private_dir(alerts_dir, confined_root=confined_root)
    atomic_write_json(alert_path, alert_doc, mode=0o600, confined_root=alerts_dir)
    return {
        "alert_id": alert_id,
        "run_id": run_id,
        "reason": reason,
        "written": True,
        "action": "emitted",
    }


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def evaluate_and_emit_ruler_alerts_for_run(
    run_id: str,
    *,
    housekeeper_lane: str,
    state_root: Path,
    u_local_dir: Path,
    alerts_dir: Path,
    confined_root: Path | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Inspect a sealed run's T0_PROMOTION, receipts, and eval rows; emit standard `ruler_alert.json` on anomalies."""
    state_dir = Path(state_root) / run_id
    host_dir = state_dir / "host"
    try:
        run_doc = read_json_object(state_dir / "RUN.json")
        judge_doc = read_json_object(state_dir / "JUDGE.json")
    except Exception:
        return []

    alert_lane, alert_task = _resolve_alert_lane_and_task(judge_doc, housekeeper_lane)
    u_root = Path(u_local_dir)
    t0_promo: dict[str, Any] | None = None
    with readonly_shared_lock(publish_lock_path(u_root)):
        gen_alert = resolve_u_local_generation(u_root, allow_legacy_flat=True)
        payload_alert = Path(gen_alert["payload_dir"]) if (gen_alert["ok"] and gen_alert["payload_dir"] is not None) else u_root
        t0p_path = payload_alert / "T0_PROMOTION.json"
        if t0p_path.is_file() and not t0p_path.is_symlink():
            try:
                t0_promo = read_json_object(t0p_path)
            except Exception:
                t0_promo = None

    darvin_online_path = (
        discover_protected_darvin_online_receipt(run_id, state_root=state_root)
        if str(judge_doc.get("task") or "") == "darvin"
        else None
    )
    try:
        if str(judge_doc.get("task") or "") == "darvin":
            receipt = inspect_darvin_receipts(
                run_id,
                state_root=state_root,
                online_receipt_path=darvin_online_path,
            )
        else:
            receipt = inspect_run_receipts(run_id, state_root=state_root)
    except Exception:
        receipt = {}
    try:
        ruler_rep = backtrack_run_eval_rulers(run_id, state_root=state_root)
    except Exception:
        ruler_rep = {"rows": [], "current_ruler_id": None, "current_source_judge_digest": None}

    ruler_id = str(
        (t0_promo or {}).get("semantic_ruler_id")
        or ruler_rep.get("current_ruler_id")
        or f"ruler-unknown-{run_id}"
    )
    raw_sha = (t0_promo or {}).get("source_judge_digest") or ruler_rep.get("current_source_judge_digest")
    ruler_sha256 = raw_sha if isinstance(raw_sha, str) and len(raw_sha) == 64 else None

    rows = list(ruler_rep.get("rows") or [])
    eval_dev_by_id: dict[str, float] = {}
    for r in rows:
        eid = str(r.get("eval_id") or "")
        if eid and r.get("score_finite") and _is_finite_num(r.get("dev_score")):
            eval_dev_by_id[eid] = float(r["dev_score"])

    # Collect objective external LB / online anchors
    anchors_by_eid: dict[str, dict[str, Any]] = {}
    if isinstance(t0_promo, dict):
        prior_t0 = t0_promo.get("prior_t0")
        if (
            isinstance(prior_t0, dict)
            and isinstance(prior_t0.get("id"), str)
            and prior_t0["id"]
            and _is_finite_num(prior_t0.get("dev_score"))
            and _is_finite_num(prior_t0.get("public_lb_score"))
        ):
            anchors_by_eid[prior_t0["id"]] = {
                "eval_id": prior_t0["id"],
                "dev_score": float(prior_t0["dev_score"]),
                "external_score": float(prior_t0["public_lb_score"]),
            }
        pc = t0_promo.get("promoted_candidate")
        if isinstance(pc, dict) and isinstance(pc.get("candidate_id"), str) and pc["candidate_id"]:
            ext_val = pc.get("public_lb_score") if _is_finite_num(pc.get("public_lb_score")) else pc.get("online_score")
            if _is_finite_num(pc.get("dev_score")) and _is_finite_num(ext_val):
                anchors_by_eid[pc["candidate_id"]] = {
                    "eval_id": pc["candidate_id"],
                    "dev_score": float(pc["dev_score"]),
                    "external_score": float(ext_val),
                }
    for sub in receipt.get("submissions_checked") or []:
        if (
            isinstance(sub, dict)
            and sub.get("artifact_verified") is True
            and isinstance(sub.get("candidate_id"), str)
            and sub["candidate_id"] in eval_dev_by_id
            and _is_finite_num(sub.get("public_score"))
        ):
            cid = sub["candidate_id"]
            anchors_by_eid.setdefault(
                cid,
                {
                    "eval_id": cid,
                    "dev_score": eval_dev_by_id[cid],
                    "external_score": float(sub["public_score"]),
                },
            )

    eval_receipts_paths: list[str] = []
    for fname in ("FINAL_CLOSEOUT.json", "DELIVERY.json", "SEAL.json", "RESULT.json", "online_receipt.json"):
        fp = host_dir / fname
        if fp.is_file() and not fp.is_symlink():
            eval_receipts_paths.append(str(fp.resolve()))
    if darvin_online_path is not None and darvin_online_path.is_file() and not darvin_online_path.is_symlink():
        eval_receipts_paths.append(str(darvin_online_path.resolve()))
    for eid in sorted(anchors_by_eid):
        ep = host_dir / "eval" / f"{eid}.json"
        if ep.is_file() and not ep.is_symlink():
            eval_receipts_paths.append(str(ep.resolve()))

    prom_root = host_dir / "promoted"
    evidence: dict[str, Any] = {
        "t0_promotion_path": str(t0p_path.resolve()) if t0p_path.is_file() and not t0p_path.is_symlink() else None,
        "eval_receipts_paths": sorted(set(eval_receipts_paths)),
        "external_lb_anchors": [anchors_by_eid[k] for k in sorted(anchors_by_eid)],
        "candidate_artifacts_root": str(prom_root.resolve()) if prom_root.is_dir() and not prom_root.is_symlink() else None,
    }

    triggered: list[tuple[str, str]] = []

    # 1) local_vs_lb_divergence
    if isinstance(t0_promo, dict):
        pc = t0_promo.get("promoted_candidate")
        if t0_promo.get("local_vs_lb_divergence") is True or (
            isinstance(pc, dict) and pc.get("local_vs_lb_divergence") is True
        ):
            dl = pc.get("delta_vs_t0") if isinstance(pc, dict) else None
            dlb = pc.get("delta_public_lb_vs_t0") if isinstance(pc, dict) else None
            dl_s = f"{float(dl):+.6f}" if _is_finite_num(dl) else "n/a"
            dlb_s = f"{float(dlb):+.6f}" if _is_finite_num(dlb) else "n/a"
            triggered.append(
                (
                    "local_vs_lb_divergence",
                    f"Run {run_id}: local dev delta ({dl_s}) diverged from verified external LB delta ({dlb_s}) under ruler {ruler_id[:20]}.",
                )
            )

    # 2) trajectory_receipt_divergence
    traj_divs = (receipt.get("trajectory_receipt") or {}).get("divergences")
    if isinstance(traj_divs, list) and len(traj_divs) > 0:
        triggered.append(
            (
                "trajectory_receipt_divergence",
                f"Run {run_id}: workspace trajectory receipt diverged from authoritative host SEAL/FINAL_CLOSEOUT ({len(traj_divs)} discrepancy entries).",
            )
        )

    # 3) zero_score_anomaly
    t0_info = run_doc.get("t0") if isinstance(run_doc.get("t0"), dict) else {}
    t0_id = str(t0_info.get("id") or "")
    t0_dev = float(t0_info["dev_score"]) if _is_finite_num(t0_info.get("dev_score")) else None
    scored_non_t0 = [
        r
        for r in rows
        if r.get("eval_id_verified")
        and r.get("state") == "scored"
        and r.get("score_finite")
        and _is_finite_num(r.get("dev_score"))
        and str(r.get("eval_id")) != t0_id
    ]
    zero_dev_anomaly = bool(
        scored_non_t0
        and t0_dev is not None
        and abs(t0_dev) > 1e-12
        and all(abs(float(r["dev_score"])) <= 1e-12 for r in scored_non_t0)
    )
    zero_ext_anomaly = False
    if isinstance(t0_promo, dict):
        prior_lb = (t0_promo.get("prior_t0") or {}).get("public_lb_score")
        pc = t0_promo.get("promoted_candidate") or {}
        cur_lb = pc.get("public_lb_score")
        if _is_finite_num(prior_lb) and abs(float(prior_lb)) > 1e-12 and _is_finite_num(cur_lb) and abs(float(cur_lb)) <= 1e-12:
            zero_ext_anomaly = True
    if zero_dev_anomaly or zero_ext_anomaly:
        triggered.append(
            (
                "zero_score_anomaly",
                f"Run {run_id}: anomalous zero score detected against non-zero baseline (zero_dev={zero_dev_anomaly}, zero_external={zero_ext_anomaly}).",
            )
        )

    # 4) distribution_collapse (>=3 distinct-artifact scored candidates with identical dev_score)
    distinct_art_scores: dict[str, float] = {}
    for r in rows:
        if r.get("eval_id_verified") and r.get("state") == "scored" and r.get("score_finite") and _is_finite_num(r.get("dev_score")):
            asha = str(r.get("artifact_sha") or "")
            if asha and asha not in distinct_art_scores:
                distinct_art_scores[asha] = float(r["dev_score"])
    if len(distinct_art_scores) >= 3:
        vals = list(distinct_art_scores.values())
        if (max(vals) - min(vals)) <= 1e-12:
            triggered.append(
                (
                    "distribution_collapse",
                    f"Run {run_id}: {len(distinct_art_scores)} distinct artifacts collapsed to identical dev_score={vals[0]:.6f}.",
                )
            )

    results: list[dict[str, Any]] = []
    for reason, summary in triggered:
        res = emit_ruler_alert(
            alerts_dir=alerts_dir,
            lane=alert_lane,
            task=alert_task,
            run_id=run_id,
            ruler_id=ruler_id,
            ruler_sha256=ruler_sha256,
            reason=reason,
            summary=summary,
            evidence=evidence,
            dry_run=dry_run,
            confined_root=confined_root,
        )
        results.append(res)
    return results


def _needs_late_receipt_reprojection(
    target_u_dir: Path,
    *,
    state_dir: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    state_root: Path | None = None,
    lane: str | None = None,
) -> tuple[bool, str]:
    """Return (needs_reproject, current_receipt_digest) when a sealed run or its prior T0 receives newer external receipts."""
    fp = compute_external_receipt_fingerprint(
        state_dir,
        run_doc,
        judge_doc,
        state_root=state_root,
        lane=lane,
    )
    t_root = Path(target_u_dir)
    with readonly_shared_lock(publish_lock_path(t_root)):
        gen_reproj = resolve_u_local_generation(t_root, allow_legacy_flat=True)
        if not gen_reproj["ok"] or gen_reproj["payload_dir"] is None:
            return False, fp["digest"]
        u_report_path = Path(gen_reproj["payload_dir"]) / "U_REPORT.json"
        if not u_report_path.is_file() or u_report_path.is_symlink():
            return False, fp["digest"]
        try:
            urep = read_json_object(u_report_path)
            u_mtime = u_report_path.stat().st_mtime
        except Exception:
            return False, fp["digest"]

    recorded_digest = urep.get("settlement_receipt_digest") or urep.get("external_receipt_digest")
    if isinstance(recorded_digest, str) and len(recorded_digest) == 64:
        return (fp["digest"] != recorded_digest), fp["digest"]

    # Backwards-compatible fallback for pre-Item-193 U_REPORT.json without external_receipt_digest
    return (fp["max_mtime_epoch"] > u_mtime + 1.0), fp["digest"]


_LEGACY_SCHEME_A_EFFECTIVE_MODES: frozenset[str] = frozenset(
    {"deterministic", "llm", "fallback_deterministic_or_host_only"}
)


def _is_nonempty_regular_file(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def _inspect_existing_legacy_u_local(
    u_dir: Path,
    *,
    run_id: str,
    lane: str,
    task: str,
    tech_memory_mode: str,
) -> dict[str, Any]:
    """Read-only identity & artifact integrity check for an existing legacy U-Local directory.

    Distinguishes certified ``agent_done`` from already-processed ``legacy_scheme_a_done``
    (never falsely promotes legacy deterministic/llm results to agent) and treats missing,
    corrupt, mismatched, or blocked outputs as incomplete.
    """
    empty: dict[str, Any] = {
        "has_any_payload": False,
        "corrupt_or_incomplete": False,
        "has_u_report": False,
        "agent_done": False,
        "legacy_scheme_a_done": False,
        "complete_for_mode": False,
        "payload_dir": None,
    }
    if not u_dir.is_dir() or u_dir.is_symlink():
        return empty
    try:
        has_entries = any(
            p.name != "PUBLISH_STATE.json" and not p.name.startswith(".")
            for p in u_dir.iterdir()
        )
    except OSError:
        return {**empty, "has_any_payload": True, "corrupt_or_incomplete": True}
    if not has_entries:
        return empty

    with readonly_shared_lock(publish_lock_path(u_dir)):
        gen = resolve_u_local_generation(u_dir, allow_legacy_flat=True)
        if not gen["ok"] or gen["payload_dir"] is None:
            return {**empty, "has_any_payload": True, "corrupt_or_incomplete": True}
        payload_dir = Path(gen["payload_dir"])
        u_report_p = payload_dir / "U_REPORT.json"
        if not _is_nonempty_regular_file(u_report_p):
            return {**empty, "has_any_payload": True, "corrupt_or_incomplete": True, "payload_dir": payload_dir}
        try:
            urep = read_json_object(u_report_p)
        except Exception:
            return {**empty, "has_any_payload": True, "corrupt_or_incomplete": True, "payload_dir": payload_dir}

        rep_lane = urep.get("lane")
        rep_task = urep.get("task")
        identity_ok = (
            urep.get("run_id") == run_id
            and (not isinstance(rep_lane, str) or not rep_lane or rep_lane == lane)
            and (not isinstance(rep_task, str) or not rep_task or not task or rep_task == task)
            and urep.get("status") in ("ok", "degraded")
        )
        has_brief = _is_nonempty_regular_file(payload_dir / "DEV_BRIEF_NEXT.md")
        has_tree = _is_nonempty_regular_file(payload_dir / "TREE_NEXT.md")
        t0_p = payload_dir / "T0_PROMOTION.json"
        t0_ok = True
        if t0_p.exists() or t0_p.is_symlink():
            if not _is_nonempty_regular_file(t0_p):
                t0_ok = False
            else:
                try:
                    read_json_object(t0_p)
                except Exception:
                    t0_ok = False
        host_only_valid = bool(identity_ok and has_brief and has_tree and t0_ok)
        if not host_only_valid:
            return {
                **empty,
                "has_any_payload": True,
                "corrupt_or_incomplete": True,
                "has_u_report": True,
                "payload_dir": payload_dir,
            }

        tm_json_p = payload_dir / "TECH_MEMORY.json"
        bundle_man_p = payload_dir / "readonly_notes_bundle/BUNDLE_MANIFEST.json"
        scheme_a_files_ok = False
        tm_present = tm_json_p.exists() or tm_json_p.is_symlink()
        if tm_present:
            if _is_nonempty_regular_file(tm_json_p) and _is_nonempty_regular_file(bundle_man_p):
                try:
                    read_json_object(tm_json_p)
                    read_json_object(bundle_man_p)
                    scheme_a_files_ok = True
                except Exception:
                    scheme_a_files_ok = False
            if not scheme_a_files_ok:
                return {
                    **empty,
                    "has_any_payload": True,
                    "corrupt_or_incomplete": True,
                    "has_u_report": True,
                    "payload_dir": payload_dir,
                }

        tm_sum = urep.get("tech_memory_summary")
        mode_eff = tm_sum.get("mode_effective") if isinstance(tm_sum, dict) else None
        agent_gate = urep.get("agent_tree_verification")
        agent_done = bool(
            isinstance(tm_sum, dict)
            and mode_eff == "agent"
            and isinstance(agent_gate, dict)
            and agent_gate.get("ok") is True
            and has_tree
        )
        legacy_scheme_a_done = bool(
            scheme_a_files_ok
            and isinstance(tm_sum, dict)
            and mode_eff in _LEGACY_SCHEME_A_EFFECTIVE_MODES
        )
        tm_fallback_done = bool(
            isinstance(tm_sum, dict)
            and tm_sum.get("fallback_used") is True
            and tm_sum.get("mode_requested") == tech_memory_mode
        )
        off_done = tech_memory_mode == "off"
        complete_for_mode = bool(agent_done or legacy_scheme_a_done or tm_fallback_done or off_done)
        return {
            "has_any_payload": True,
            "corrupt_or_incomplete": False,
            "has_u_report": True,
            "agent_done": agent_done,
            "legacy_scheme_a_done": legacy_scheme_a_done,
            "complete_for_mode": complete_for_mode,
            "payload_dir": payload_dir,
        }


LEGACY_HOOK_STOP_WINDOW_SEC: float = 360.0
LEGACY_STAGING_QUIET_SEC: float = 30.0


def discover_authorized_v2_launch_attempt(
    *,
    run_id: str,
    run_path: Path,
    state_dir: Path,
    run_doc: dict[str, Any],
    judge_doc: dict[str, Any],
    lane: str,
) -> dict[str, Any]:
    """Discover an unambiguous, authorized v2 launch context under `<run_dir>.meta/<attempt_id>/u_local_launch.json`.

    Never selects by directory mtime. Rejects pending_start/start_unknown/failed/ambiguous/non-writable attempts.
    """
    meta_root = run_path.parent / f"{run_path.name}.meta"
    if not meta_root.is_dir() or meta_root.is_symlink():
        return {"kind": "legacy"}

    task = str(judge_doc.get("task") or "")
    judge_slug = _extract_judge_target_slug(judge_doc)
    wexit = run_doc.get("writer_exited_at")

    # Collect authoritative attempt_id hint from RUN.json / LAUNCH_POLICY.json / RUN_MANIFEST.json if present
    hinted_attempt_id: str | None = None
    for cand_p in (
        state_dir / "RUN.json",
        state_dir / "LAUNCH_POLICY.json",
        state_dir / "host" / "LAUNCH_POLICY.json",
        run_path / "RUN_MANIFEST.json",
    ):
        if cand_p.is_file() and not cand_p.is_symlink():
            try:
                d = read_json_object(cand_p)
                aid_val = d.get("attempt_id")
                if isinstance(aid_val, str) and aid_val.strip():
                    hinted_attempt_id = aid_val.strip()
                    break
            except Exception:
                pass

    saw_any_v2_launch_file = False
    authorized_candidates: list[dict[str, Any]] = []
    rejected_reasons: list[str] = []

    for sub in sorted(meta_root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.is_symlink() or sub.name.startswith("."):
            continue
        lc_p = sub / "u_local_launch.json"
        if not lc_p.exists():
            continue
        saw_any_v2_launch_file = True
        if lc_p.is_symlink() or not lc_p.is_file():
            rejected_reasons.append("launch_context_symlink_or_nonfile")
            continue
        try:
            lc_doc = read_json_object(lc_p)
        except Exception:
            rejected_reasons.append("launch_context_invalid_json")
            continue
        lc_ok, lc_err, lc_digest = validate_launch_context(
            lc_doc,
            expected_run_id=run_id,
            expected_lane=lane,
            expected_task=task,
            expected_run_dir=run_path,
            require_authorized_status=True,
        )
        if not lc_ok or lc_digest is None:
            rejected_reasons.append(str(lc_err or "launch_context_invalid"))
            continue
        if lc_doc.get("attempt_id") != sub.name:
            rejected_reasons.append("attempt_dir_name_mismatch")
            continue
        lc_slug = str(lc_doc.get("target_slug") or "").strip().lower()
        if judge_slug and lc_slug and judge_slug != lc_slug:
            rejected_reasons.append("target_slug_mismatch")
            continue

        # NEW-P0-1 / NEW-P1-4: Mandatory same-attempt successful exit fact with explicit generation_protocol!
        ef_p = sub / "u_local_exit.json"
        if not ef_p.exists():
            rejected_reasons.append("missing_exit_fact")
            continue
        if ef_p.is_symlink() or not ef_p.is_file():
            rejected_reasons.append("exit_fact_symlink_or_nonfile")
            continue
        try:
            raw_ef = read_json_object(ef_p)
        except Exception:
            rejected_reasons.append("exit_fact_invalid_json")
            continue
        ef_proto = parse_exit_fact_protocol(raw_ef)
        ef_ok, ef_err = validate_exit_fact(
            raw_ef,
            expected_run_id=run_id,
            expected_attempt_id=sub.name,
            expected_launch_cfg_digest=lc_digest,
            expected_run_dir=run_path,
            expected_writer_exited_at=wexit,
            allowed_protocols=frozenset({"shared_v2", "legacy"}),
        )
        if not ef_ok:
            rejected_reasons.append(str(ef_err or "exit_fact_invalid"))
            continue
        ef_doc: dict[str, Any] = raw_ef

        # Also check post_run_receipt.json if present: non-completed status must not be authorized
        pr_p = sub / "post_run_receipt.json"
        if pr_p.is_file() and not pr_p.is_symlink():
            try:
                pr_doc = read_json_object(pr_p)
                if pr_doc.get("status") not in (None, "completed"):
                    rejected_reasons.append(f"post_run_receipt_status:{pr_doc.get('status')}")
                    continue
            except Exception:
                pass

        authorized_candidates.append(
            {
                "attempt_id": sub.name,
                "meta_dir": sub,
                "launch_context": lc_doc,
                "launch_cfg_digest": lc_digest,
                "exit_fact": ef_doc,
                "generation_protocol": ef_proto,
            }
        )

    if not saw_any_v2_launch_file:
        return {"kind": "legacy"}

    if not authorized_candidates:
        return {"kind": "v2_unauthorized", "reasons": rejected_reasons}

    chosen: dict[str, Any] | None = None
    if len(authorized_candidates) == 1:
        chosen = authorized_candidates[0]
    else:
        # Authoritative tie-breakers ONLY (never mtime!)
        if hinted_attempt_id is not None:
            matched = [c for c in authorized_candidates if c["attempt_id"] == hinted_attempt_id]
            if len(matched) == 1:
                chosen = matched[0]
        if chosen is None:
            return {"kind": "v2_ambiguous", "candidate_count": len(authorized_candidates)}

    lc = chosen["launch_context"]
    if lc.get("auto_u_local") is not True:
        return {"kind": "v2_auto_disabled", "attempt_id": chosen["attempt_id"]}

    chosen_proto = str(chosen.get("generation_protocol") or "unknown")
    if chosen_proto == "legacy":
        return {
            "kind": "v2_legacy_cli",
            "attempt_id": chosen["attempt_id"],
            "meta_dir": chosen["meta_dir"],
            "meta_root": meta_root,
            "launch_context": lc,
            "launch_cfg_digest": chosen["launch_cfg_digest"],
            "exit_fact": chosen["exit_fact"],
            "generation_protocol": "legacy",
        }
    if chosen_proto != "shared_v2":
        return {"kind": "v2_unauthorized", "reasons": [f"unsupported_generation_protocol:{chosen_proto}"]}

    expected_gen_lock = meta_root / ".u-local.gen.lock"
    expected_cand_dir = chosen["meta_dir"] / "u-local-candidate"
    raw_gl = lc.get("gen_lock_path")
    raw_cd = lc.get("candidate_dir")
    if (
        not isinstance(raw_gl, str)
        or norm_abs_path_str(raw_gl) != norm_abs_path_str(expected_gen_lock)
        or not isinstance(raw_cd, str)
        or norm_abs_path_str(raw_cd) != norm_abs_path_str(expected_cand_dir)
    ):
        return {"kind": "v2_unauthorized", "reasons": ["invalid_lock_or_candidate_path"]}

    if expected_gen_lock.is_symlink() or expected_cand_dir.is_symlink():
        return {"kind": "v2_unauthorized", "reasons": ["symlink_lock_or_candidate"]}

    # Require writable shared candidate & lock parent before housekeeper may preemptively generate (v2 §2.3)
    if not (os.access(meta_root, os.W_OK | os.X_OK) and os.access(chosen["meta_dir"], os.W_OK | os.X_OK)):
        return {"kind": "v2_candidate_not_writable", "attempt_id": chosen["attempt_id"]}
    if expected_cand_dir.exists() and not os.access(expected_cand_dir, os.W_OK | os.X_OK):
        return {"kind": "v2_candidate_not_writable", "attempt_id": chosen["attempt_id"]}
    if expected_gen_lock.exists() and not os.access(expected_gen_lock, os.R_OK | os.W_OK):
        return {"kind": "v2_candidate_not_writable", "attempt_id": chosen["attempt_id"]}

    return {
        "kind": "v2_ready",
        "attempt_id": chosen["attempt_id"],
        "meta_dir": chosen["meta_dir"],
        "meta_root": meta_root,
        "gen_lock_path": expected_gen_lock,
        "candidate_dir": expected_cand_dir,
        "launch_context": lc,
        "launch_cfg_digest": chosen["launch_cfg_digest"],
        "exit_fact": chosen["exit_fact"],
        "generation_protocol": "shared_v2",
    }


def _check_legacy_hook_quiescence(
    *,
    run_id: str,
    run_path: Path,
    run_doc: dict[str, Any],
    active_cmdlines: list[str],
    now_epoch: float,
) -> tuple[bool, str | None]:
    """Check whether a legacy run's post_run_hook has finished (v2 §2.4).

    Prefers per-attempt `post_run_receipt.json`; otherwise waits out the 360s stop window and confirms
    no active hook process and no actively-written staging directories without deleting old staging evidence.
    """
    meta_root = run_path.parent / f"{run_path.name}.meta"
    if not meta_root.is_dir() or meta_root.is_symlink():
        return True, None

    hook_attempts: list[Path] = []
    for sub in sorted(meta_root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.is_symlink() or sub.name.startswith("."):
            continue
        if (sub / "post_run_hook.py").is_file() and not (sub / "post_run_hook.py").is_symlink():
            hook_attempts.append(sub)
    if not hook_attempts:
        return True, None

    # If any hook attempt has an active process running right now, wait!
    for cmd in active_cmdlines:
        if "post_run_hook.py" in cmd and (run_id in cmd or str(meta_root) in cmd):
            return False, "legacy_hook_process_active"

    # Prefer authoritative post_run_receipt.json when all hook attempts have one
    pending_attempts: list[Path] = []
    for att_dir in hook_attempts:
        rec_p = att_dir / "post_run_receipt.json"
        if rec_p.is_file() and not rec_p.is_symlink():
            try:
                rec_doc = read_json_object(rec_p)
                if str(rec_doc.get("run_id") or "") == run_id:
                    continue
            except Exception:
                pass
        pending_attempts.append(att_dir)

    if not pending_attempts:
        return True, "legacy_post_run_receipt_verified"

    wexit = run_doc.get("writer_exited_at")
    if isinstance(wexit, (int, float)) and not isinstance(wexit, bool) and math.isfinite(float(wexit)):
        if (now_epoch - float(wexit)) < LEGACY_HOOK_STOP_WINDOW_SEC:
            return False, "legacy_hook_within_360s_window"

    # Check staging directories in meta attempt dirs and run_path: only block if actively being modified!
    staging_candidates: list[Path] = []
    for att_dir in pending_attempts:
        for pat in ("u-local-stage-*", ".staging_ulocal_*"):
            staging_candidates.extend(att_dir.glob(pat))
    if run_path.is_dir() and not run_path.is_symlink():
        for pat in (".u-local.tmp.*", ".u-local.old.*", ".staging_ulocal_*"):
            staging_candidates.extend(run_path.glob(pat))

    for st_p in staging_candidates:
        if st_p.is_symlink():
            continue
        try:
            latest_mtime = st_p.stat().st_mtime
            if st_p.is_dir():
                for child in st_p.iterdir():
                    try:
                        cm = child.lstat().st_mtime
                        if cm > latest_mtime:
                            latest_mtime = cm
                    except OSError:
                        pass
            if (now_epoch - latest_mtime) < LEGACY_STAGING_QUIET_SEC:
                return False, "legacy_staging_still_writing"
        except OSError:
            continue

    # Stale staging from exited hook past 360s window: do NOT delete old staging, do NOT permanently block!
    return True, "legacy_stale_staging_quiesced"


def _inspect_source_revocations(
    *,
    run_path: Path,
    candidate_dir: Path | None,
) -> dict[str, Any]:
    """Strictly read-only inspection of source revocation flags under shared locks (NEW-P1-3)."""
    combined = {
        "revoked": False,
        "tree_revoked": False,
        "assets_revoked": False,
        "pending_cancelled": False,
        "invalid_state_file": False,
    }
    sources: list[tuple[Path, Path]] = []
    run_u_dir = run_path / "u-local"
    if run_u_dir.is_dir() and not run_u_dir.is_symlink():
        sources.append((run_u_dir, publish_lock_path(run_u_dir)))
    if candidate_dir is not None and candidate_dir.is_dir() and not candidate_dir.is_symlink():
        sources.append((candidate_dir, publish_lock_path(candidate_dir)))

    for sdir, slock in sources:
        with readonly_shared_lock(slock):
            ps = read_publish_state(sdir)
        for k in combined:
            if ps.get(k):
                combined[k] = True
    return combined


def _is_u_local_dir_referenced_by_active_run(
    run_id: str,
    target_u_dir: Path,
    *,
    state_root: Path,
    protected_ids: set[str],
    active_cmdlines: list[str],
    active_mount_sources: set[str],
    run_path: Path | None = None,
) -> bool:
    """Detect whether any active running round mounts or references EITHER lake `target_u_dir` OR `run_path/u-local` / `DEV_BRIEF_NEXT.md`."""
    watched_norms: list[tuple[str, str]] = []
    t_norm = os.path.normpath(str(target_u_dir))
    watched_norms.append((t_norm, t_norm.rstrip("/") + "/"))
    if run_path is not None and str(run_path):
        ru_norm = os.path.normpath(str(Path(run_path) / "u-local"))
        watched_norms.append((ru_norm, ru_norm.rstrip("/") + "/"))
        rb_norm = os.path.normpath(str(Path(run_path) / "DEV_BRIEF_NEXT.md"))
        watched_norms.append((rb_norm, rb_norm.rstrip("/") + "/"))

    rel_markers = (f"u_local/{run_id}", f"{run_id}/u-local", f"{run_id}/DEV_BRIEF_NEXT.md")

    for cmd in active_cmdlines:
        if any(wn in cmd for wn, _ in watched_norms) or any(rm in cmd for rm in rel_markers):
            return True

    for wn, _ in watched_norms:
        if _mount_overlaps_path(active_mount_sources, wn):
            return True

    def _path_matches(val: Any) -> bool:
        if not isinstance(val, str) or not val.strip():
            return False
        pn = os.path.normpath(val.strip())
        pn_pref = pn.rstrip("/") + "/"
        for wn, wpref in watched_norms:
            if pn == wn or pn.startswith(wpref) or wn.startswith(pn_pref):
                return True
        return False

    for active_rid in protected_ids:
        if active_rid == run_id:
            continue
        adir = Path(state_root) / active_rid
        active_run_path: Path | None = None
        for fname in ("JUDGE.json", "RUN.json", "LAUNCH_POLICY.json"):
            fp = adir / fname
            if not fp.is_file() or fp.is_symlink():
                continue
            try:
                doc = read_json_object(fp)
            except Exception:
                continue
            if fname == "RUN.json" and isinstance(doc.get("run_path"), str) and doc["run_path"]:
                active_run_path = Path(doc["run_path"])
            if fname == "JUDGE.json":
                for sec_key in ("kaggle", "darvin", "research"):
                    sec = doc.get(sec_key)
                    if isinstance(sec, dict) and isinstance(sec.get("readonly"), dict):
                        if any(_path_matches(v) for v in sec["readonly"].values()):
                            return True
                if isinstance(doc.get("readonly"), dict):
                    if any(_path_matches(v) for v in doc["readonly"].values()):
                        return True
            else:
                rf = doc.get("resumed_from")
                if isinstance(rf, dict) and str(rf.get("prior_run_id") or "") == run_id:
                    return True
                for key in ("prior_u_local_dir", "u_local_dir", "tree_path", "brief_path", "memory_tree_path"):
                    if _path_matches(doc.get(key)):
                        return True
                if isinstance(doc.get("readonly"), dict):
                    if any(_path_matches(v) for v in doc["readonly"].values()):
                        return True
                mb = doc.get("memory_bindings")
                if isinstance(mb, list):
                    for row in mb:
                        if isinstance(row, dict):
                            if str(row.get("run_id") or "") == run_id:
                                return True
                            for k in ("tree_path", "brief_path", "u_local_dir"):
                                if _path_matches(row.get(k)):
                                    return True
        if active_run_path is not None and active_run_path.is_dir() and not active_run_path.is_symlink():
            rm_p = active_run_path / "RUN_MANIFEST.json"
            if rm_p.is_file() and not rm_p.is_symlink():
                try:
                    rm_doc = read_json_object(rm_p)
                    for key in ("memory_tree_path", "tree_path"):
                        if _path_matches(rm_doc.get(key)):
                            return True
                    mb = rm_doc.get("memory_bindings")
                    if isinstance(mb, list):
                        for row in mb:
                            if isinstance(row, dict) and (
                                str(row.get("run_id") or "") == run_id
                                or any(_path_matches(row.get(k)) for k in ("tree_path", "brief_path", "u_local_dir"))
                            ):
                                return True
                except Exception:
                    pass

    return False


def run_housekeeper_tick(
    *,
    lane: str = "live",
    state_root: Path = DEFAULT_STATE_ROOT,
    live_lake_root: Path = DEFAULT_LIVE_LAKE_ROOT,
    research_lake_root: Path = DEFAULT_RESEARCH_LAKE_ROOT,
    transport: WorkerTransport | None = None,
    worker_hosts: tuple[str, ...] = DEFAULT_WORKER_HOSTS,
    extra_protected_run_ids: set[str] | frozenset[str] = frozenset(),
    bwlimit_kbps: int = 50000,
    tech_memory_mode: str = "deterministic",
    llm_endpoint: str | None = None,
    llm_model: str | None = None,
    llm_timeout_sec: float = 180.0,
    run_u_local_enabled: bool = True,
    dry_run: bool = False,
    execute_cleanup: bool = False,
    cleanup_min_age_days: float = HARD_MIN_CLEANUP_AGE_DAYS,
    allowed_scratch_roots: tuple[Path, ...] = DEFAULT_ALLOWED_SCRATCH_ROOTS,
    now_epoch: float | None = None,
    lock_path: Path | None = None,
    cleanup_lock_root: Path | None = None,
    status_path: Path | None = None,
    audit_log_path: Path | None = None,
    u_local_root: Path | None = None,
    process_inspector: Callable[[], list[str]] | None = None,
    host_scratch_in_use_checker: Callable[[str, str, str], bool | None] | None = None,
    scratch_deleter: Callable[[str, str, tuple[Path, ...]], tuple[str, int, str | None]] | None = None,
) -> dict[str, Any]:
    """Single idempotent housekeeper tick: flock -> protect active -> rescue -> Scheme A u-local -> ruler alerts -> 7d cleanup -> status."""
    validate_lane(lane)
    validated_min_age = validate_cleanup_min_age_days(cleanup_min_age_days)
    lake_root = Path(research_lake_root) if lane == "research_dev" else Path(live_lake_root)
    tx = transport if transport is not None else LocalAndSshTransport(
        bwlimit_kbps=bwlimit_kbps,
        allowed_scratch_roots=allowed_scratch_roots,
    )

    if lock_path is not None:
        eff_lock = Path(lock_path)
        lock_confined = eff_lock.parent
    elif dry_run and status_path is not None:
        eff_lock = Path(status_path).parent / f".auto_housekeeper_{lane}.lock"
        lock_confined = Path(status_path).parent
    else:
        eff_lock = lake_root / ".locks" / f"auto_housekeeper_{lane}.lock"
        lock_confined = lake_root

    with nonblocking_file_lock(eff_lock, confined_root=lock_confined) as acquired:
        if not acquired:
            return {
                "schema": HOUSEKEEPER_STATUS_SCHEMA_VERSION,
                "status": "skipped_locked",
                "reason": "previous_housekeeper_tick_running",
                "lane": lane,
                "lock_acquired": False,
            }

        started_at = time.time()
        errors: list[dict[str, Any]] = []

        # Step 1 (MF #4): Dynamic full protection of active/unsealed runs BEFORE reading RUN_MANIFEST.json or scratches
        prot_info = discover_active_protected_run_ids(
            state_root=state_root,
            transport=tx,
            worker_hosts=worker_hosts,
            lane_filter=lane,
            extra_protected_run_ids=extra_protected_run_ids,
            process_inspector=process_inspector,
        )
        protected_ids: set[str] = prot_info["protected_run_ids"]

        # Step 2: Low-priority rescue (strictly read-only on sources; dry_run writes nothing)
        rescue_manifest = run_sidecar_archive(
            state_root=state_root,
            live_lake_root=live_lake_root,
            research_lake_root=research_lake_root,
            transport=tx,
            protected_run_ids=protected_ids,
            lane_filter=lane,
            dry_run=dry_run,
            write_manifest=not dry_run,
        )
        # MF #11: Sanitize rescue error entries (fixed enum / opaque fields only, zero raw host paths/exceptions!)
        for err in rescue_manifest.get("errors") or []:
            errors.append(
                {
                    "stage": "rescue",
                    "run_id": err.get("run_id"),
                    "host": err.get("host"),
                    "job_id": err.get("job_id"),
                    "error_code": "rescue_conflict" if err.get("conflict") else "rescue_retryable_error",
                }
            )

        discovered = [
            r
            for r in discover_runs(state_root, transport=tx, protected_run_ids=protected_ids)
            if r.lane == lane
        ]

        # Step 3: Scheme A U-Local for sealed runs missing, needing Scheme A update, or receiving late external receipts
        eff_u_local_root = Path(u_local_root) if u_local_root is not None else (lake_root / "stage_b/u_local")
        u_local_runs_processed: list[dict[str, Any]] = []
        u_local_runs_planned: list[dict[str, Any]] = []
        u_local_reprojected_count = 0
        alert_candidate_dirs: list[tuple[str, Path]] = []
        active_cmdlines: list[str] = list(prot_info.get("_active_cmdlines") or [])
        active_mount_sources: set[str] = set(prot_info.get("_active_mount_sources") or ())

        if run_u_local_enabled:
            eff_now_for_u_local = float(now_epoch) if now_epoch is not None else time.time()
            for rec in discovered:
                if rec.run_id in protected_ids or rec.status != "verified_exited":
                    continue
                state_dir = Path(state_root) / rec.run_id
                try:
                    rdoc = read_json_object(state_dir / "RUN.json")
                    jdoc = read_json_object(state_dir / "JUDGE.json")
                except Exception:
                    continue
                sealed_ok, _ = verify_run_sealed_exit(state_dir, rdoc, jdoc)
                if not sealed_ok:
                    continue
                raw_run_path = rdoc.get("run_path")
                has_run_path = isinstance(raw_run_path, str) and bool(raw_run_path.strip())
                run_path = Path(str(raw_run_path or ""))
                run_u_dir = run_path / "u-local"
                target_u_dir = eff_u_local_root / rec.run_id
                with readonly_shared_lock(publish_lock_path(target_u_dir)):
                    target_gen = resolve_u_local_generation(target_u_dir, allow_legacy_flat=True)
                target_payload = (
                    Path(target_gen["payload_dir"])
                    if (target_gen["ok"] and target_gen["payload_dir"] is not None)
                    else target_u_dir
                )
                u_report_p = target_payload / "U_REPORT.json"
                has_existing_u_report = bool(target_gen["ok"] and u_report_p.is_file() and not u_report_p.is_symlink())
                is_reprojection = False
                receipt_digest: str | None = None
                existing_is_agent = False
                existing_u_dir: Path | None = None

                v2_info = discover_authorized_v2_launch_attempt(
                    run_id=rec.run_id,
                    run_path=run_path,
                    state_dir=state_dir,
                    run_doc=rdoc,
                    judge_doc=jdoc,
                    lane=lane,
                )
                v2_kind = str(v2_info.get("kind") or "legacy")
                cand_dir_hint = v2_info.get("candidate_dir") if v2_kind == "v2_ready" else None

                # Single revocation authority: strictly read-only inspection (zero cross-dir revocation sync!)
                src_rev_state = _inspect_source_revocations(
                    run_path=run_path,
                    candidate_dir=cand_dir_hint,
                )
                dst_pub_state = read_publish_state(target_u_dir) if target_u_dir.is_dir() else {}
                if (
                    publish_state_block_reason(src_rev_state, check_tree_revoked=True, check_pending_cancelled=True) is not None
                    or publish_state_block_reason(dst_pub_state, check_tree_revoked=True, check_pending_cancelled=True) is not None
                ):
                    if v2_kind == "v2_ready":
                        with readonly_shared_lock(publish_lock_path(run_u_dir)):
                            if resolve_u_local_generation(run_u_dir, allow_legacy_flat=True)["ok"]:
                                alert_candidate_dirs.append((rec.run_id, run_u_dir))
                    elif has_existing_u_report:
                        alert_candidate_dirs.append((rec.run_id, target_u_dir))
                    continue

                explicit_policy = resolve_run_explicit_memory_policy(
                    rec.run_id,
                    state_root=state_root,
                    u_local_root=eff_u_local_root,
                )
                if explicit_policy["explicit_auto_u_local"] is False:
                    continue

                # Non-authorized / disabled / ambiguous / non-writable v2 attempts MUST fail-closed (0 model calls!)
                if v2_kind in ("v2_unauthorized", "v2_ambiguous", "v2_auto_disabled", "v2_candidate_not_writable"):
                    continue

                # Item #431 v2 §5 single publication surface:
                # Housekeeper NEVER writes v2 lake mirrors, NEVER writes `_reprojections/LATEST.json`,
                # and NEVER expands permissions (never chmods `run_dir`).
                # When an authorized sealed v2 run has an interrupted hook or stale external receipt,
                # Housekeeper delegates to the existing authorized publisher (`meta_dir/post_run_hook.py`
                # with existing launch/exit credentials and version-binding guard when present, or the
                # shared `ensure_shared_u_local_candidate(..., publish_run_dir=run_path, non_blocking=True)`
                # entrypoint) under `.u-local.gen.lock` + `.u-local.publish.lock`.
                if v2_kind == "v2_ready":
                    lc = v2_info["launch_context"]
                    v2_task = str(jdoc.get("task") or "")
                    v2_mode = str(lc["tech_memory_mode"])
                    v2_prior_dirs = [Path(p) for p in lc["prior_u_local_dirs"]]
                    v2_prior_roots = tuple(
                        {p.parent.parent for p in v2_prior_dirs if p.parent.parent != p} | {eff_u_local_root}
                    )
                    v2_cand_save_assets = is_v2_save_assets_authorized(lc, lane=lane, task=v2_task)
                    v2_allow_assets = bool(v2_cand_save_assets and not src_rev_state.get("assets_revoked"))

                    cur_ext_fp = compute_external_receipt_fingerprint(
                        state_dir,
                        rdoc,
                        jdoc,
                        state_root=state_root,
                        lane=lane,
                    )
                    receipt_digest = str(cur_ext_fp["digest"])
                    ruler_rep_v2 = backtrack_run_eval_rulers(rec.run_id, state_root=state_root)
                    expected_ruler_v2 = ruler_rep_v2.get("current_ruler_id")
                    expected_jdig_v2 = ruler_rep_v2.get("source_judge_digest")
                    _, exp_prior_digest = compute_expected_v2_prior_sources_digest(
                        run_id=rec.run_id,
                        run_path=run_path,
                        state_root=state_root,
                        lane=lane,
                        task=v2_task,
                        launch_context=lc,
                        expected_ruler_id=expected_ruler_v2,
                        allowed_prior_roots=v2_prior_roots,
                        fallback_root=eff_u_local_root,
                    )

                    with readonly_shared_lock(publish_lock_path(run_u_dir)):
                        run_u_gen = resolve_u_local_generation(run_u_dir, allow_legacy_flat=True)
                        run_cert = (
                            verify_u_local_candidate_certification(
                                run_u_dir,
                                run_id=rec.run_id,
                                state_root=state_root,
                                expected_lane=lane,
                                expected_task=v2_task,
                                expected_mode=v2_mode,
                                launch_context=lc,
                                exit_fact=v2_info["exit_fact"],
                                expected_prior_sources_digest=exp_prior_digest,
                                expected_external_receipt_digest=receipt_digest,
                                expected_ruler_id=expected_ruler_v2,
                                expected_judge_digest=expected_jdig_v2,
                                expected_save_assets=v2_cand_save_assets,
                                require_v2=True,
                                require_exit_fact=True,
                                check_tree_revoked=True,
                                check_pending_cancelled=True,
                            )
                            if run_u_gen["ok"]
                            else {"ok": False, "receipt_stale": False, "reasons": [str(run_u_gen.get("error_code") or "no_published_generation")]}
                        )

                    if run_cert["ok"]:
                        alert_candidate_dirs.append((rec.run_id, run_u_dir))
                        continue

                    stale_only = bool(
                        run_cert.get("receipt_stale") and run_cert.get("reasons") == ["external_receipt_digest_stale"]
                    )
                    if dry_run:
                        u_local_runs_planned.append(
                            {
                                "run_id": rec.run_id,
                                "attempt_id": v2_info["attempt_id"],
                                "explicit_prior_mode": bool(lc["explicit_prior_mode"]),
                                "prior_count": len(v2_prior_dirs),
                                "action": (
                                    "would_republish_late_receipt"
                                    if stale_only
                                    else "would_recover_v2_publish"
                                ),
                            }
                        )
                        if run_u_gen["ok"]:
                            alert_candidate_dirs.append((rec.run_id, run_u_dir))
                        continue

                    # Never expand permissions or chmod run_dir: require pre-existing write access before delegating.
                    run_writable = bool(
                        run_path.is_dir()
                        and not run_path.is_symlink()
                        and os.access(run_path, os.W_OK | os.X_OK)
                        and (
                            not run_u_dir.exists()
                            or (run_u_dir.is_dir() and not run_u_dir.is_symlink() and os.access(run_u_dir, os.W_OK | os.X_OK))
                        )
                    )
                    if not run_writable:
                        u_local_runs_processed.append(
                            {
                                "run_id": rec.run_id,
                                "attempt_id": v2_info["attempt_id"],
                                "generation_id": run_cert.get("generation_id"),
                                "status": "blocked:run_dir_not_writable",
                                "reprojected": False,
                                "isolated_reprojection": False,
                                "adopted_from_candidate": False,
                            }
                        )
                        if run_u_gen["ok"]:
                            alert_candidate_dirs.append((rec.run_id, run_u_dir))
                        continue

                    meta_dir_v2 = Path(v2_info["meta_dir"])
                    hook_script = meta_dir_v2 / "post_run_hook.py"
                    pre_gen_id = run_cert.get("generation_id")
                    if hook_script.is_file() and not hook_script.is_symlink():
                        hook_env = {
                            **os.environ,
                            "PYTHONDONTWRITEBYTECODE": "1",
                            "RSI_POST_RUN_HOOK_REUSE_EXIT_FACT": "1",
                            "RSI_POST_RUN_HOOK_NON_BLOCKING": "1",
                        }
                        try:
                            hproc = subprocess.run(
                                [sys.executable, "-B", str(hook_script)],
                                env=hook_env,
                                capture_output=True,
                                text=True,
                                timeout=240.0,
                                check=False,
                                shell=False,
                            )
                            h_stdout = (hproc.stdout or "").strip()
                        except Exception as exc:
                            hproc = None
                            h_stdout = ""
                            h_err = f"error:{type(exc).__name__}"
                        else:
                            h_err = None

                        hook_lock_busy = False
                        if h_stdout:
                            try:
                                h_out_doc = json.loads(h_stdout[h_stdout.find("{"):]) if "{" in h_stdout else {}
                            except Exception:
                                h_out_doc = {}
                            hook_lock_busy = bool(
                                (isinstance(h_out_doc, dict) and (h_out_doc.get("lock_busy") is True or h_out_doc.get("status") == "skipped_in_progress"))
                                or '"lock_busy": true' in h_stdout
                                or '"status": "skipped_in_progress"' in h_stdout
                            )

                        if h_err is not None:
                            u_local_runs_processed.append(
                                {
                                    "run_id": rec.run_id,
                                    "attempt_id": v2_info["attempt_id"],
                                    "generation_id": pre_gen_id,
                                    "status": h_err,
                                    "reprojected": False,
                                    "delegated_to_hook": True,
                                }
                            )
                        elif hook_lock_busy:
                            u_local_runs_processed.append(
                                {
                                    "run_id": rec.run_id,
                                    "attempt_id": v2_info["attempt_id"],
                                    "generation_id": pre_gen_id,
                                    "status": "skipped_in_progress",
                                    "reprojected": False,
                                    "delegated_to_hook": True,
                                }
                            )
                        else:
                            rcpt_p = meta_dir_v2 / "post_run_receipt.json"
                            rcpt_doc = (
                                read_json_object(rcpt_p)
                                if (rcpt_p.is_file() and not rcpt_p.is_symlink())
                                else {}
                            )
                            sum_st = str(((rcpt_doc.get("summary") or {}).get("status")) or "")
                            post_rec_dig: str | None = None
                            with readonly_shared_lock(publish_lock_path(run_u_dir)):
                                post_gen = resolve_u_local_generation(run_u_dir, allow_legacy_flat=True)
                                if post_gen["ok"] and post_gen["payload_dir"] is not None:
                                    post_urep_p = Path(post_gen["payload_dir"]) / "U_REPORT.json"
                                    if post_urep_p.is_file() and not post_urep_p.is_symlink():
                                        try:
                                            post_urep = read_json_object(post_urep_p)
                                            post_rec_dig = post_urep.get("settlement_receipt_digest") or post_urep.get("external_receipt_digest")
                                        except Exception:
                                            post_rec_dig = None
                            post_gen_id = post_gen.get("generation_id") or rcpt_doc.get("generation_id")
                            refreshed = bool(
                                post_gen["ok"]
                                and post_rec_dig == receipt_digest
                                and (not stale_only or post_gen_id != pre_gen_id)
                            )
                            if (
                                hproc is not None
                                and hproc.returncode == 0
                                and sum_st in ("ok", "degraded")
                                and not refreshed
                            ):
                                # Hook exited 0 without refreshing generation/receipt (e.g. older hook swallowed lock_busy)
                                u_local_runs_processed.append(
                                    {
                                        "run_id": rec.run_id,
                                        "attempt_id": v2_info["attempt_id"],
                                        "generation_id": pre_gen_id,
                                        "status": "skipped_in_progress",
                                        "reprojected": False,
                                        "isolated_reprojection": False,
                                        "adopted_from_candidate": False,
                                        "delegated_to_hook": True,
                                    }
                                )
                            else:
                                ok_pub = bool(
                                    refreshed
                                    and (
                                        sum_st in ("ok", "degraded")
                                        or (hproc is not None and hproc.returncode == 0 and not sum_st)
                                    )
                                )
                                did_reproj = bool(ok_pub and stale_only)
                                if did_reproj:
                                    u_local_reprojected_count += 1
                                u_local_runs_processed.append(
                                    {
                                        "run_id": rec.run_id,
                                        "attempt_id": v2_info["attempt_id"],
                                        "generation_id": post_gen_id,
                                        "status": sum_st or ("ok" if ok_pub else f"rc={hproc.returncode if hproc else 'err'}"),
                                        "reprojected": did_reproj,
                                        "isolated_reprojection": False,
                                        "adopted_from_candidate": bool(rcpt_doc.get("reused_candidate")),
                                        "delegated_to_hook": True,
                                    }
                                )
                            if post_gen["ok"]:
                                alert_candidate_dirs.append((rec.run_id, run_u_dir))
                        continue

                    # Direct authorized publisher path (when no post_run_hook.py script is present in meta_dir):
                    # reuses the exact same launch_context, exit_fact, .u-local.gen.lock (LOCK_NB), and .u-local.publish.lock.
                    darvin_online_p = (
                        discover_protected_darvin_online_receipt(rec.run_id, state_root=state_root)
                        if v2_task == "darvin"
                        else None
                    )
                    cand_res = ensure_shared_u_local_candidate(
                        run_id=rec.run_id,
                        candidate_dir=v2_info["candidate_dir"],
                        gen_lock_path=v2_info["gen_lock_path"],
                        state_root=state_root,
                        launch_context=lc,
                        exit_fact=v2_info["exit_fact"],
                        blocking_timeout_sec=None,
                        non_blocking=True,
                        allowed_prior_roots=v2_prior_roots,
                        darvin_online_receipt_path=darvin_online_p,
                        publish_run_dir=run_path,
                        publish_handoff_dir=meta_dir_v2,
                    )
                    if cand_res.get("lock_busy"):
                        u_local_runs_processed.append(
                            {
                                "run_id": rec.run_id,
                                "attempt_id": v2_info["attempt_id"],
                                "generation_id": run_cert.get("generation_id"),
                                "status": "skipped_in_progress",
                                "reprojected": False,
                                "isolated_reprojection": False,
                                "adopted_from_candidate": False,
                            }
                        )
                        continue
                    pres = cand_res.get("publish_result") if isinstance(cand_res.get("publish_result"), dict) else {}
                    if cand_res.get("status") in ("ok", "degraded") and pres.get("ok") is True:
                        did_reproj = bool(stale_only or cand_res.get("settlement_reprojected"))
                        if did_reproj:
                            u_local_reprojected_count += 1
                        u_local_runs_processed.append(
                            {
                                "run_id": rec.run_id,
                                "attempt_id": v2_info["attempt_id"],
                                "generation_id": pres.get("generation_id") or cand_res.get("generation_id"),
                                "status": str(cand_res.get("status") or "ok"),
                                "reprojected": did_reproj,
                                "isolated_reprojection": False,
                                "adopted_from_candidate": bool(cand_res.get("reused_candidate")),
                            }
                        )
                        alert_candidate_dirs.append((rec.run_id, run_u_dir))
                    else:
                        ec = pres.get("error_code") or cand_res.get("blocked_reason") or cand_res.get("status") or "v2_publish_failed"
                        u_local_runs_processed.append(
                            {
                                "run_id": rec.run_id,
                                "attempt_id": v2_info["attempt_id"],
                                "generation_id": run_cert.get("generation_id"),
                                "status": f"blocked:{ec}",
                                "reprojected": False,
                                "isolated_reprojection": False,
                                "adopted_from_candidate": False,
                            }
                        )
                        if run_u_gen["ok"]:
                            alert_candidate_dirs.append((rec.run_id, run_u_dir))
                    continue

                # Legacy run path (`v2_kind in ("legacy", "v2_legacy_cli")`):
                # Recognize verifiable completed legacy outputs in lake `target_u_dir` OR `run_dir/u-local`
                # (mode switches never re-run already-processed legacy Scheme A / agent runs while receipt is unchanged;
                # never falsely promotes legacy Scheme A to `existing_is_agent`; corrupt/mismatched/late-receipt still runs).
                legacy_task = str(jdoc.get("task") or "")
                target_info = _inspect_existing_legacy_u_local(
                    target_u_dir,
                    run_id=rec.run_id,
                    lane=lane,
                    task=legacy_task,
                    tech_memory_mode=tech_memory_mode,
                )
                run_info = (
                    _inspect_existing_legacy_u_local(
                        run_u_dir,
                        run_id=rec.run_id,
                        lane=lane,
                        task=legacy_task,
                        tech_memory_mode=tech_memory_mode,
                    )
                    if (has_run_path and run_u_dir != target_u_dir)
                    else {"has_any_payload": False, "corrupt_or_incomplete": False, "has_u_report": False, "agent_done": False, "legacy_scheme_a_done": False, "complete_for_mode": False, "payload_dir": None}
                )
                chosen_info: dict[str, Any] | None = None
                if not target_info["corrupt_or_incomplete"]:
                    if target_info["complete_for_mode"]:
                        existing_u_dir = target_u_dir
                        chosen_info = target_info
                    elif (not target_info["has_any_payload"]) and run_info["complete_for_mode"]:
                        existing_u_dir = run_u_dir
                        chosen_info = run_info
                    elif target_info["has_u_report"]:
                        existing_u_dir = target_u_dir
                        chosen_info = target_info

                if existing_u_dir is not None and chosen_info is not None:
                    existing_is_agent = bool(chosen_info["agent_done"])
                    already_complete = bool(chosen_info["complete_for_mode"])
                    needs_reproj, receipt_digest = _needs_late_receipt_reprojection(
                        existing_u_dir,
                        state_dir=state_dir,
                        run_doc=rdoc,
                        judge_doc=jdoc,
                        state_root=state_root,
                        lane=lane,
                    )
                    if already_complete and not needs_reproj:
                        alert_candidate_dirs.append((rec.run_id, existing_u_dir))
                        continue
                    is_reprojection = bool(needs_reproj)

                quiescent, quiesce_reason = _check_legacy_hook_quiescence(
                    run_id=rec.run_id,
                    run_path=run_path,
                    run_doc=rdoc,
                    active_cmdlines=active_cmdlines,
                    now_epoch=eff_now_for_u_local,
                )
                if not quiescent:
                    u_local_runs_processed.append(
                        {
                            "run_id": rec.run_id,
                            "status": "skipped_legacy_hook_active",
                            "reason": quiesce_reason,
                            "reprojected": False,
                            "isolated_reprojection": False,
                        }
                    )
                    continue

                v2_legacy_lc = v2_info.get("launch_context") if v2_kind == "v2_legacy_cli" else None
                if isinstance(v2_legacy_lc, dict) and v2_legacy_lc.get("explicit_prior_mode") is True:
                    prior_dirs_for_run = [Path(p) for p in v2_legacy_lc.get("prior_u_local_dirs") or []]
                    prior_dir = prior_dirs_for_run[0] if len(prior_dirs_for_run) == 1 else None
                    prior_rid = prior_dirs_for_run[0].name if prior_dirs_for_run else None
                    eff_prior_roots = tuple(
                        {p.parent.parent for p in prior_dirs_for_run if p.parent.parent != p} | {eff_u_local_root}
                    )
                    legacy_explicit_prior = True
                    legacy_frozen_tree = (
                        Path(v2_legacy_lc["frozen_tree_path"]) if v2_legacy_lc.get("frozen_tree_path") else None
                    )
                    legacy_save_assets = v2_legacy_lc.get("save_assets")
                elif explicit_policy["explicit_memory"]:
                    prior_dirs_for_run = list(explicit_policy["prior_u_local_dirs"])
                    prior_dir = prior_dirs_for_run[0] if len(prior_dirs_for_run) == 1 else None
                    prior_rid = prior_dirs_for_run[0].name if prior_dirs_for_run else None
                    eff_prior_roots = tuple(explicit_policy["allowed_prior_roots"])
                    legacy_explicit_prior = True
                    legacy_frozen_tree = explicit_policy["frozen_tree_path"]
                    legacy_save_assets = explicit_policy["explicit_save_assets"]
                else:
                    prior_dir = find_prior_u_local_dir(
                        rec.run_id,
                        lane=lane,
                        state_root=state_root,
                        u_local_root=eff_u_local_root,
                    )
                    prior_dirs_for_run = [prior_dir] if prior_dir is not None else []
                    prior_rid = prior_dir.name if prior_dir is not None else None
                    eff_prior_roots = (eff_u_local_root,)
                    legacy_explicit_prior = False
                    legacy_frozen_tree = explicit_policy["frozen_tree_path"]
                    legacy_save_assets = explicit_policy["explicit_save_assets"]
                if dry_run:
                    action_label = "would_reproject_late_receipt" if is_reprojection else "would_run_scheme_a_u_local"
                    plan_entry: dict[str, Any] = {
                        "run_id": rec.run_id,
                        "prior_run_id": prior_rid,
                        "explicit_prior_mode": legacy_explicit_prior,
                        "prior_count": len(prior_dirs_for_run),
                        "action": action_label,
                    }
                    u_local_runs_planned.append(plan_entry)
                    if existing_u_dir is not None:
                        alert_candidate_dirs.append((rec.run_id, existing_u_dir))
                    continue

                try:
                    eff_mode_legacy = "agent" if (is_reprojection and existing_is_agent) else tech_memory_mode
                    if eff_mode_legacy not in ("agent", "off"):
                        from .note_synthesizer import resolve_llm_runtime_config

                        eff_llm_endpoint, eff_llm_model, eff_llm_timeout = resolve_llm_runtime_config(
                            llm_endpoint=llm_endpoint,
                            llm_model=llm_model,
                            llm_timeout_sec=llm_timeout_sec,
                        )
                    else:
                        eff_llm_endpoint, eff_llm_model, eff_llm_timeout = None, None, llm_timeout_sec
                    darvin_online_p = (
                        discover_protected_darvin_online_receipt(rec.run_id, state_root=state_root)
                        if str(jdoc.get("task") or "") == "darvin"
                        else None
                    )
                    urep = run_u_local(
                        rec.run_id,
                        output_dir=target_u_dir,
                        state_root=state_root,
                        expected_lane=lane,
                        darvin_online_receipt_path=darvin_online_p,
                        tech_memory_mode=eff_mode_legacy,
                        llm_endpoint=eff_llm_endpoint,
                        llm_model=eff_llm_model,
                        llm_timeout_sec=eff_llm_timeout,
                        prior_u_local_dirs=prior_dirs_for_run,
                        allowed_prior_roots=eff_prior_roots,
                        explicit_prior_mode=legacy_explicit_prior,
                        frozen_tree_path=legacy_frozen_tree,
                        save_assets=legacy_save_assets,
                        reproject_from_dir=existing_u_dir if (is_reprojection and existing_is_agent) else None,
                    )
                    proc_entry: dict[str, Any] = {
                        "run_id": rec.run_id,
                        "status": urep.get("status"),
                        "prior_run_id": prior_rid,
                        "generation_id": urep.get("generation_id"),
                        "t0_promotion_action": urep.get("t0_promotion_action"),
                        "reprojected": is_reprojection,
                        "isolated_reprojection": False,
                    }
                    if urep.get("reprojection_kind") is not None:
                        proc_entry["reprojection_kind"] = urep.get("reprojection_kind")
                    u_local_runs_processed.append(proc_entry)
                    if urep.get("status") in ("ok", "degraded"):
                        if is_reprojection:
                            u_local_reprojected_count += 1
                        alert_candidate_dirs.append((rec.run_id, target_u_dir))
                    else:
                        errors.append(
                            {
                                "stage": "u_local",
                                "run_id": rec.run_id,
                                "error_code": str(urep.get("blocked_reason") or "u_local_blocked"),
                            }
                        )
                except Exception:
                    errors.append({"stage": "u_local", "run_id": rec.run_id, "error_code": "u_local_exception"})

        # Step 3b: Emit standardized `ruler_alert.json` for Step 2 E-Agent (idempotent, Rule 0 safe)
        alerts_dir = lake_root / "alerts"
        ruler_alerts_summary: list[dict[str, Any]] = []
        ruler_alerts_emitted = 0
        ruler_alerts_skipped_existing = 0
        ruler_alerts_suppressed_rule0 = 0
        for a_rid, a_u_dir in alert_candidate_dirs:
            try:
                emitted_list = evaluate_and_emit_ruler_alerts_for_run(
                    a_rid,
                    housekeeper_lane=lane,
                    state_root=state_root,
                    u_local_dir=a_u_dir,
                    alerts_dir=alerts_dir,
                    confined_root=lake_root,
                    dry_run=dry_run,
                )
            except Exception:
                errors.append({"stage": "ruler_alerts", "run_id": a_rid, "error_code": "ruler_alert_exception"})
                continue
            for item in emitted_list:
                act = str(item.get("action") or "")
                if act == "emitted":
                    ruler_alerts_emitted += 1
                elif act in ("already_open_idempotent", "preserved_non_open_status"):
                    ruler_alerts_skipped_existing += 1
                elif act in ("suppressed_rule0_research_lane", "suppressed_cross_lane_alerts_dir"):
                    ruler_alerts_suppressed_rule0 += 1
                ruler_alerts_summary.append(
                    {
                        "alert_id": item.get("alert_id"),
                        "run_id": item.get("run_id"),
                        "reason": item.get("reason"),
                        "action": act,
                    }
                )

        newly_rescued_jobs = int(rescue_manifest["totals"].get("archived_ok", 0))

        # Step 4: 7-day SHA-verified cleanup engine (default dry-run!)
        eff_audit_path = Path(audit_log_path) if audit_log_path is not None else None
        audit_confined = eff_audit_path.parent if eff_audit_path is not None else lake_root
        cleanup_summary = evaluate_and_run_7day_cleanup(
            discovered_runs=discovered,
            lane=lane,
            lake_root=lake_root,
            transport=tx,
            protected_run_ids=protected_ids,
            allowed_scratch_roots=allowed_scratch_roots,
            min_age_days=validated_min_age,
            execute_cleanup=execute_cleanup,
            dry_run=dry_run,
            now_epoch=now_epoch,
            audit_log_path=eff_audit_path,
            audit_confined_root=audit_confined,
            cleanup_lock_root=cleanup_lock_root,
            host_scratch_in_use_checker=host_scratch_in_use_checker,
            scratch_deleter=scratch_deleter,
        )

        # Step 6: Atomic HOUSEKEEPER_STATUS.json (0600, ZERO absolute host paths, Scanner A/B 0/0 verified!)
        status_doc: dict[str, Any] = {
            "schema": HOUSEKEEPER_STATUS_SCHEMA_VERSION,
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_sec": round(time.time() - started_at, 3),
            "status": "ok" if not errors else "completed_with_errors",
            "lane": lane,
            "dry_run": dry_run,
            "execute_cleanup": bool(execute_cleanup and not dry_run),
            "lock_acquired": True,
            "protected_active_count": len(protected_ids),
            "protected_run_ids": sorted(protected_ids),
            "protection_reasons": prot_info["protection_reasons"],
            "probed_worker_hosts": prot_info["probed_worker_hosts"],
            "unreachable_worker_hosts": prot_info["unreachable_worker_hosts"],
            "rescue_totals": rescue_manifest["totals"],
            "newly_rescued_jobs": newly_rescued_jobs,
            "u_local_processed_count": len(u_local_runs_processed),
            "u_local_processed": u_local_runs_processed,
            "u_local_reprojected_count": u_local_reprojected_count,
            "u_local_planned_count": len(u_local_runs_planned),
            "u_local_planned": u_local_runs_planned,
            "ruler_alerts_emitted_count": ruler_alerts_emitted,
            "ruler_alerts_skipped_existing_count": ruler_alerts_skipped_existing,
            "ruler_alerts_suppressed_rule0_count": ruler_alerts_suppressed_rule0,
            "ruler_alerts": ruler_alerts_summary,
            "cleanup_summary": cleanup_summary,
            "error_count": len(errors),
            "errors": errors,
        }

        status_g2 = _scan_payload_dual_zero(status_doc, lane=lane, label="housekeeper_status")
        if not status_g2["passed"]:
            raise ValueError("housekeeper_status_g2_dual_scan_failed")
        status_doc["g2_dual_scan"] = status_g2

        if status_path is not None:
            sp = Path(status_path)
            atomic_write_json(sp, status_doc, mode=0o600, confined_root=sp.parent)
        elif not dry_run:
            atomic_write_json(lake_root / "HOUSEKEEPER_STATUS.json", status_doc, mode=0o600, confined_root=lake_root)

        return status_doc
