"""Dual-source auto-discovery of RSI Director runs (systemd --user + disk scan)."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

EXCLUDE_DIR_NAMES: Set[str] = {
    "native",
    "live",
    "workspaces",
    "gpu-runtime",
    "gpu-evidence",
    "probe",
    "smoke-runs",
    "candidates",
    "evaluations",
    "inputs",
    "pythonpath",
    ".git",
    "__pycache__",
    "node_modules",
    "model",
    "director",
    "implementation",
    "control",
    "run-meta",
    "archive",
    "archive-gpu81",
    "asset-catalog",
    "runtimes",
    "runtimes-manifests",
    "_host_snapshot",
}

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SHOW_PROPS = (
    "Id",
    "Description",
    "ActiveState",
    "SubState",
    "MainPID",
    "WorkingDirectory",
    "ExecStart",
    "ActiveEnterTimestamp",
    "InactiveEnterTimestamp",
)


@dataclass(frozen=True)
class SystemdUnitInfo:
    unit_name: str
    description: str
    active_state: str
    sub_state: str
    main_pid: Optional[int]
    working_directory: str
    active_enter_ts: str
    inactive_enter_ts: str
    active_enter_epoch: Optional[float]
    run_dir: str


@dataclass(frozen=True)
class DiscoveredRun:
    run_id: str
    run_dir: str
    exp_dir: str
    batch: str
    name: str
    systemd: Optional[SystemdUnitInfo] = None


CommandRunner = Callable[[Sequence[str], float], Tuple[int, str, str]]


def _default_runner(cmd: Sequence[str], timeout: float) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)


def _parse_systemd_timestamp(raw: str) -> Optional[float]:
    val = (raw or "").strip()
    if not val or val.lower() in {"n/a", "0"}:
        return None
    parts = val.split()
    # Format typically: "Tue 2026-11-24 13:04:12 CST"
    for fmt, candidate in (
        ("%a %Y-%m-%d %H:%M:%S %Z", val),
        ("%Y-%m-%d %H:%M:%S %Z", " ".join(parts[1:]) if len(parts) >= 3 else val),
        ("%a %Y-%m-%d %H:%M:%S", " ".join(parts[:3]) if len(parts) >= 3 else val),
        ("%Y-%m-%d %H:%M:%S", " ".join(parts[1:3]) if len(parts) >= 3 else val),
    ):
        try:
            return datetime.strptime(candidate, fmt).timestamp()
        except ValueError:
            continue
    return None


def _is_candidate_run_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    has_state = os.path.isfile(os.path.join(path, "STATE.json"))
    has_config = os.path.isfile(os.path.join(path, "CONFIG.json"))
    if has_state and has_config:
        return True
    if os.path.basename(path) == "run" and has_state:
        return True
    return False


def _probe_run_dir_from_base(base_dir: str) -> Optional[str]:
    if not base_dir or not os.path.isdir(base_dir):
        return None
    run_sub = os.path.join(base_dir, "run")
    if os.path.isfile(os.path.join(run_sub, "STATE.json")) or os.path.isfile(
        os.path.join(run_sub, "CONFIG.json")
    ):
        return os.path.realpath(run_sub)
    if os.path.isfile(os.path.join(base_dir, "STATE.json")) or os.path.isfile(
        os.path.join(base_dir, "CONFIG.json")
    ):
        return os.path.realpath(base_dir)
    return None


def _extract_paths_from_exec_start(exec_start: str) -> List[str]:
    candidates: List[str] = []
    if not exec_start:
        return candidates
    # ExecStart from systemctl show often looks like: { path=/usr/bin/python3 ; argv[]=/usr/bin/python3 ... ; ... }
    try:
        tokens = shlex.split(exec_start.replace(";", " "))
    except ValueError:
        tokens = exec_start.split()
    for tok in tokens:
        cleaned = tok.strip("{}[](),;")
        if "=" in cleaned and not cleaned.startswith("/"):
            _, _, rhs = cleaned.partition("=")
            cleaned = rhs.strip()
        if not cleaned.startswith("/"):
            continue
        if os.path.isdir(cleaned):
            candidates.append(cleaned)
        elif os.path.isfile(cleaned):
            candidates.append(os.path.dirname(cleaned))
        else:
            # Handle --run-dir=/path/to/exp or similar
            parent = os.path.dirname(cleaned)
            if parent and os.path.isdir(parent):
                candidates.append(parent)
    return candidates


def _resolve_unit_run_dir(working_dir: str, exec_start: str) -> Optional[str]:
    if working_dir:
        hit = _probe_run_dir_from_base(working_dir)
        if hit:
            return hit
    for path_cand in _extract_paths_from_exec_start(exec_start):
        hit = _probe_run_dir_from_base(path_cand)
        if hit:
            return hit
        # Also check parent if exec_start pointed into a subdir
        parent = os.path.dirname(path_cand)
        if parent:
            hit = _probe_run_dir_from_base(parent)
            if hit:
                return hit
    return None


def _parse_systemctl_show_blocks(output: str) -> List[Dict[str, str]]:
    blocks: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    for line in output.splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = {}
            continue
        key, sep, value = line.partition("=")
        if sep:
            current[key.strip()] = value.strip()
    if current:
        blocks.append(current)
    return blocks


def discover_systemd_runs(
    runner: CommandRunner = _default_runner,
    timeout: float = 3.0,
) -> List[SystemdUnitInfo]:
    """Query `systemctl --user` for active/historical RSI Director units."""
    rc, stdout, _ = runner(
        [
            "systemctl",
            "--user",
            "list-units",
            "--type=service",
            "--all",
            "--no-pager",
            "--plain",
            "--no-legend",
        ],
        timeout,
    )
    if rc != 0 or not stdout.strip():
        return []

    units: List[str] = []
    for line in stdout.splitlines():
        parts = line.split(None, 1)
        if not parts:
            continue
        unit_name = parts[0].strip()
        lower = unit_name.lower()
        if "rsi" not in lower:
            continue
        if lower.startswith("rsi-3lc-") or lower.startswith("rsi-experiment-board"):
            continue
        units.append(unit_name)

    if not units:
        return []

    rc_show, out_show, _ = runner(
        [
            "systemctl",
            "--user",
            "show",
            *units,
            f"--property={','.join(_SHOW_PROPS)}",
        ],
        timeout,
    )
    if rc_show != 0 or not out_show.strip():
        return []

    results: List[SystemdUnitInfo] = []
    for block in _parse_systemctl_show_blocks(out_show):
        unit_name = block.get("Id", "")
        if not unit_name:
            continue
        working_dir = block.get("WorkingDirectory", "")
        exec_start = block.get("ExecStart", "")
        run_dir = _resolve_unit_run_dir(working_dir, exec_start)
        if not run_dir:
            continue
        pid_raw = block.get("MainPID", "")
        main_pid: Optional[int] = None
        if pid_raw.isdigit() and int(pid_raw) > 0:
            main_pid = int(pid_raw)
        active_enter_ts = block.get("ActiveEnterTimestamp", "")
        results.append(
            SystemdUnitInfo(
                unit_name=unit_name,
                description=block.get("Description", ""),
                active_state=block.get("ActiveState", ""),
                sub_state=block.get("SubState", ""),
                main_pid=main_pid,
                working_directory=working_dir,
                active_enter_ts=active_enter_ts,
                inactive_enter_ts=block.get("InactiveEnterTimestamp", ""),
                active_enter_epoch=_parse_systemd_timestamp(active_enter_ts),
                run_dir=run_dir,
            )
        )
    return results


_NAMESPACE_CONTAINER_DIRS: Set[str] = {
    "rsi-research",
}


def discover_disk_runs(roots: Iterable[str], max_depth: int = 3) -> List[str]:
    """Scan `<root>/rsi-*` (and `<root>/rsi-research/<campaign>/...`) up to `max_depth`."""
    discovered: List[str] = []
    seen_real: Set[str] = set()

    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        root_is_namespace = os.path.basename(os.path.normpath(root)) in _NAMESPACE_CONTAINER_DIRS
        try:
            top_entries = sorted(os.scandir(root), key=lambda e: e.name)
        except OSError:
            continue

        queue: deque[Tuple[str, int]] = deque()
        for entry in top_entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if entry.name in EXCLUDE_DIR_NAMES or entry.name.startswith("."):
                continue
            if entry.name in _NAMESPACE_CONTAINER_DIRS:
                # Container namespace (e.g. /mnt/disk3/zengzhitao/rsi-research/<campaign>/runs/<run>/run):
                # enqueue each campaign child at depth 0 so both `<campaign>/<run>` and
                # `<campaign>/runs/<run>/run` are discovered cleanly within `max_depth`.
                if _is_candidate_run_dir(entry.path):
                    queue.append((entry.path, 0))
                    continue
                try:
                    ns_children = sorted(os.scandir(entry.path), key=lambda e: e.name)
                except OSError:
                    continue
                for child in ns_children:
                    if child.name in EXCLUDE_DIR_NAMES or child.name.startswith("."):
                        continue
                    try:
                        if child.is_dir(follow_symlinks=False):
                            queue.append((child.path, 0))
                    except OSError:
                        continue
                continue
            if root_is_namespace or entry.name.startswith("rsi-"):
                queue.append((entry.path, 0))

        while queue:
            cur_dir, depth = queue.popleft()
            if _is_candidate_run_dir(cur_dir):
                real = os.path.realpath(cur_dir)
                if real not in seen_real:
                    seen_real.add(real)
                    discovered.append(real)
                continue

            if depth >= max_depth:
                continue

            try:
                children = sorted(os.scandir(cur_dir), key=lambda e: e.name)
            except OSError:
                continue

            for child in children:
                if child.name in EXCLUDE_DIR_NAMES or child.name.startswith("."):
                    continue
                try:
                    if child.is_dir(follow_symlinks=False):
                        queue.append((child.path, depth + 1))
                except OSError:
                    continue

    return discovered


def _derive_batch_and_name(run_dir: str, roots: Sequence[str]) -> Tuple[str, str, bool]:
    """Derive human-readable `(batch, name, is_two_level)` from `run_dir`."""
    exp_dir = (
        os.path.dirname(run_dir)
        if os.path.basename(run_dir) == "run"
        else run_dir
    )
    real_exp = os.path.realpath(exp_dir)

    for root in roots:
        real_root = os.path.realpath(root)
        try:
            rel = os.path.relpath(real_exp, real_root)
        except ValueError:
            continue
        if rel == "." or rel.startswith(".."):
            continue
        parts = [p for p in rel.split(os.sep) if p and p != "."]
        if len(parts) >= 2 and parts[0] in _NAMESPACE_CONTAINER_DIRS:
            parts = parts[1:]
        if len(parts) == 2:
            return parts[0], parts[1], True
        if len(parts) == 1:
            return parts[0], parts[0], False
        if len(parts) > 2:
            return parts[0], "/".join(parts[1:]), False

    parent = os.path.basename(os.path.dirname(real_exp)) or "external"
    leaf = os.path.basename(real_exp) or "run"
    return parent, leaf, False


def _sanitize_token(value: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", value.replace("/", "-")).strip("-")
    return cleaned or "run"


def _make_run_id(
    batch: str,
    name: str,
    real_run_dir: str,
    is_two_level: bool,
    used_ids: Set[str],
) -> str:
    base = f"{_sanitize_token(batch)}--{_sanitize_token(name)}"
    short_hash = hashlib.sha1(real_run_dir.encode("utf-8")).hexdigest()[:6]
    candidate = base if is_two_level else f"{base}--{short_hash}"
    if candidate in used_ids:
        candidate = f"{base}--{short_hash}"
    idx = 2
    while candidate in used_ids:
        candidate = f"{base}--{short_hash}-{idx}"
        idx += 1
    used_ids.add(candidate)
    return candidate


def discover_runs(
    roots: Sequence[str],
    systemd_units: Optional[List[SystemdUnitInfo]] = None,
    disk_run_dirs: Optional[List[str]] = None,
) -> List[DiscoveredRun]:
    """Merge systemd-discovered and disk-discovered runs keyed by realpath."""
    if systemd_units is None:
        systemd_units = discover_systemd_runs()
    if disk_run_dirs is None:
        disk_run_dirs = discover_disk_runs(roots)

    by_real: Dict[str, Optional[SystemdUnitInfo]] = {}
    for unit in systemd_units:
        real = os.path.realpath(unit.run_dir)
        # Prefer an active unit if multiple units point to the same run_dir
        prev = by_real.get(real)
        if prev is None or (
            prev.active_state != "active" and unit.active_state == "active"
        ):
            by_real[real] = unit

    for run_dir in disk_run_dirs:
        real = os.path.realpath(run_dir)
        by_real.setdefault(real, None)

    used_ids: Set[str] = set()
    runs: List[DiscoveredRun] = []
    for real_run_dir in sorted(by_real.keys()):
        unit = by_real[real_run_dir]
        exp_dir = (
            os.path.dirname(real_run_dir)
            if os.path.basename(real_run_dir) == "run"
            else real_run_dir
        )
        batch, name, is_two_level = _derive_batch_and_name(real_run_dir, roots)
        run_id = _make_run_id(batch, name, real_run_dir, is_two_level, used_ids)
        runs.append(
            DiscoveredRun(
                run_id=run_id,
                run_dir=real_run_dir,
                exp_dir=exp_dir,
                batch=batch,
                name=name,
                systemd=unit,
            )
        )
    return runs
