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
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Iterator

from .common import (
    DEFAULT_ALLOWED_SCRATCH_ROOTS,
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    assert_confined_to,
    atomic_write_json,
    ensure_private_dir,
    extract_darvin_judge_config,
    file_lock,
    infer_lane,
    read_json_object,
    sha256_file,
    validate_lane,
    validate_no_symlink_ancestors,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .note_synthesizer import resolve_llm_runtime_config
from .pipeline import build_stage_b_pipeline
from .receipts import resolve_resumed_from_chain
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
)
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
from .u_local import run_u_local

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
def nonblocking_file_lock(lock_path: Path, *, confined_root: Path | None = None) -> Iterator[bool]:
    """Acquire non-blocking exclusive `flock` (`LOCK_EX | LOCK_NB`). Yields True if acquired, False if busy."""
    lp = Path(lock_path)
    ensure_private_dir(lp.parent, confined_root=confined_root)
    if confined_root is not None:
        assert_confined_to(lp, confined_root, allow_missing_leaf=True)
    fd = os.open(lp, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    acquired = False
    try:
        os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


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

        mount_active = _mount_overlaps_path(host_mounts, scratch_raw) or _mount_overlaps_path(host_mounts, run_path_raw)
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

    return {
        "protected_run_ids": protected,
        "protection_reasons": {k: reasons[k] for k in sorted(reasons)},
        "probed_worker_hosts": hosts_to_probe,
        "unreachable_worker_hosts": sorted(unreachable_hosts),
        "active_process_run_ids": sorted(proc_rids),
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
        if (cand_dir / "U_REPORT.json").is_file() and not cand_dir.is_symlink():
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
        if not (u_dir / "U_REPORT.json").is_file() or u_dir.is_symlink():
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
    trigger_stage_b: bool = False,
    rule0_config_path: Path | None = None,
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
    """Single idempotent housekeeper tick: flock -> protect active -> rescue -> Scheme A u-local -> Stage B -> 7d cleanup -> status."""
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

        # Step 3: Scheme A U-Local for sealed runs missing or needing Scheme A update
        eff_u_local_root = Path(u_local_root) if u_local_root is not None else (lake_root / "stage_b/u_local")
        u_local_runs_processed: list[dict[str, Any]] = []
        u_local_runs_planned: list[dict[str, Any]] = []
        newly_updated_run_ids: list[str] = []

        if run_u_local_enabled:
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
                target_u_dir = eff_u_local_root / rec.run_id
                already_scheme_a = (
                    (target_u_dir / "U_REPORT.json").is_file()
                    and (target_u_dir / "TECH_MEMORY.json").is_file()
                    and (target_u_dir / "readonly_notes_bundle/BUNDLE_MANIFEST.json").is_file()
                )
                if already_scheme_a:
                    continue

                prior_dir = find_prior_u_local_dir(
                    rec.run_id,
                    lane=lane,
                    state_root=state_root,
                    u_local_root=eff_u_local_root,
                )
                prior_rid = prior_dir.name if prior_dir is not None else None
                if dry_run:
                    u_local_runs_planned.append(
                        {
                            "run_id": rec.run_id,
                            "prior_run_id": prior_rid,
                            "action": "would_run_scheme_a_u_local",
                        }
                    )
                    continue

                try:
                    eff_llm_endpoint, eff_llm_model, eff_llm_timeout = resolve_llm_runtime_config(
                        llm_endpoint=llm_endpoint,
                        llm_model=llm_model,
                        llm_timeout_sec=llm_timeout_sec,
                    )
                    urep = run_u_local(
                        rec.run_id,
                        output_dir=target_u_dir,
                        state_root=state_root,
                        expected_lane=lane,
                        tech_memory_mode=tech_memory_mode,
                        llm_endpoint=eff_llm_endpoint,
                        llm_model=eff_llm_model,
                        llm_timeout_sec=eff_llm_timeout,
                        prior_u_local_dir=prior_dir,
                        allowed_prior_roots=(eff_u_local_root,),
                    )
                    u_local_runs_processed.append(
                        {
                            "run_id": rec.run_id,
                            "status": urep.get("status"),
                            "prior_run_id": prior_rid,
                            "t0_promotion_action": urep.get("t0_promotion_action"),
                        }
                    )
                    if urep.get("status") in ("ok", "degraded"):
                        newly_updated_run_ids.append(rec.run_id)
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

        # Step 4: Optional incremental build-stage-b ONLY when newly archived or newly u-local processed sealed runs exist
        newly_rescued_jobs = int(rescue_manifest["totals"].get("archived_ok", 0))
        stage_b_triggered = False
        stage_b_result_summary: dict[str, Any] | None = None
        if trigger_stage_b and not dry_run and (newly_rescued_jobs > 0 or newly_updated_run_ids):
            sealed_lane_rids = [
                rec.run_id
                for rec in discovered
                if rec.status == "verified_exited" and rec.run_id not in protected_ids
            ]
            if sealed_lane_rids:
                try:
                    sb = build_stage_b_pipeline(
                        sealed_lane_rids,
                        lane=lane,
                        output_root=lake_root / "stage_b",
                        state_root=state_root,
                        l0_subagents_root=lake_root / "l0/subagents",
                        u_local_root=eff_u_local_root,
                        rule0_config_path=rule0_config_path,
                    )
                    stage_b_triggered = True
                    stage_b_result_summary = {
                        "run_count": len(sealed_lane_rids),
                        "sft_samples": sb.get("sft_manifest", {}).get("sample_count"),
                        "eval_pairs": sb.get("rm_freeze_status", {}).get("valid_eval_pairs"),
                    }
                except Exception:
                    errors.append({"stage": "build_stage_b", "error_code": "build_stage_b_exception"})

        # Step 5: 7-day SHA-verified cleanup engine (default dry-run!)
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
            "u_local_planned_count": len(u_local_runs_planned),
            "u_local_planned": u_local_runs_planned,
            "stage_b_triggered": stage_b_triggered,
            "stage_b_summary": stage_b_result_summary,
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
