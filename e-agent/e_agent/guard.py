"""Reverse isolation, formal lock SHA256 tamper protection, Rule 0 lane boundary, and N<15 M<=3 overfit guard."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable

from .contracts import sha256_file

LIVE_LANES: frozenset[str] = frozenset({"kaggle", "darvin"})
RESEARCH_LANES: frozenset[str] = frozenset({"research", "research_dev"})

SMALL_SAMPLE_ANCHOR_THRESHOLD = 15
MAX_CANDIDATE_RULERS_WHEN_SMALL_N = 3

# Live production paths that must NEVER be mounted when an isolated research arm is explicitly declared.
LIVE_PRODUCTION_PATH_MARKERS: tuple[str, ...] = (
    "/mnt/zt/disk4/trajectory-lake",
    "/mnt/zt/disk4/gen2-thin-releases",
    "/mnt/zt/disk4/enveda",
    "/mnt/zt/disk4/darvin-rsi",
    "/mnt/zt/disk4/e-agent-runs",
    "/mnt/disk1/zengzhitao/darvin-rsi",
    "/mnt/disk1/zengzhitao/rsi-lab",
    "/.local/state/gen2-tasks",
    "/.local/state/gen2-host",
)


class Rule0ViolationError(PermissionError):
    """Raised when Rule 0 lane isolation is violated (e.g., research lane rejected fail-closed)."""


class IsolationViolationError(ValueError):
    """Raised when output workspace overlaps read-only/protected paths, is non-empty, or escapes its confined root."""


class ProtectedLockTamperError(RuntimeError):
    """Raised when any protected formal lock or directory changes during an E Agent run."""

    def __init__(self, message: str, verification: LockVerificationResult) -> None:
        super().__init__(message)
        self.verification = verification


class OverfitGuardError(ValueError):
    """Raised when N < 15 and M > 3 exceeds the small-sample ruler trial cap without override."""


class AnchorLeakageError(ValueError):
    """Raised when predicted eval_ids overlap known design-time historical anchors."""


@dataclass(frozen=True)
class OverfitGuardResult:
    external_anchor_count_n: int
    candidate_rulers_tried_m: int
    overfit_risk_flag: bool
    blocked: bool
    reason: str | None = None


@dataclass(frozen=True)
class ProtectedTargetSnapshot:
    root: str
    kind: str  # "file" or "dir"
    entries: dict[str, dict[str, Any]]  # relative key -> {"kind": ..., "sha256": ..., "target": ...}


@dataclass(frozen=True)
class ProtectedSnapshot:
    targets: tuple[ProtectedTargetSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": [
                {"root": t.root, "kind": t.kind, "entry_count": len(t.entries), "entries": t.entries}
                for t in self.targets
            ]
        }


@dataclass(frozen=True)
class LockVerificationResult:
    untouched: bool
    modified: tuple[str, ...]
    added: tuple[str, ...]
    deleted: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "untouched": self.untouched,
            "modified": list(self.modified),
            "added": list(self.added),
            "deleted": list(self.deleted),
        }


def enforce_lane_policy(
    lane: str,
    *,
    mounted_paths: Iterable[Path | str] = (),
    allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None,
    extra_live_markers: Iterable[str] = (),
) -> str:
    """Enforce Rule 0 physical red line: fail-closed on `research` unless explicitly isolated with zero live mounts."""
    norm_lane = (lane or "").strip()
    if norm_lane in LIVE_LANES:
        return norm_lane
    if norm_lane in RESEARCH_LANES:
        if not allow_isolated_research_arm or not (research_arm_declaration or "").strip():
            raise Rule0ViolationError(
                f"Rule 0 fail-closed: lane={norm_lane!r} is forbidden by default to prevent live leakage into "
                "rsi-research. Pass explicit isolated research arm declaration only for pure research experiments "
                "with zero live mounts."
            )
        markers = tuple(LIVE_PRODUCTION_PATH_MARKERS) + tuple(extra_live_markers)
        for raw in mounted_paths:
            if not raw:
                continue
            resolved = str(Path(raw).expanduser().resolve())
            for marker in markers:
                if marker and marker in resolved:
                    raise Rule0ViolationError(
                        f"Rule 0 violation: isolated research arm mounted live production path "
                        f"{resolved!r} (matched forbidden marker {marker!r})."
                    )
        return norm_lane
    raise Rule0ViolationError(
        f"Unsupported lane {lane!r}; expected one of {sorted(LIVE_LANES)} (research lane blocked by Rule 0)."
    )


def evaluate_overfit_guard(
    external_anchor_count_n: int,
    candidate_rulers_tried_m: int,
    *,
    allow_overfit_override: bool = False,
) -> OverfitGuardResult:
    """Enforce small-sample second-order overfit guard: when N < 15, M > 3 triggers overfit_risk_flag and blocks."""
    if external_anchor_count_n < 0 or candidate_rulers_tried_m < 1:
        raise ValueError(
            f"Invalid counts: external_anchor_count_n={external_anchor_count_n}, "
            f"candidate_rulers_tried_m={candidate_rulers_tried_m}"
        )
    if (
        external_anchor_count_n < SMALL_SAMPLE_ANCHOR_THRESHOLD
        and candidate_rulers_tried_m > MAX_CANDIDATE_RULERS_WHEN_SMALL_N
    ):
        reason = (
            f"Second-order overfit risk: external_anchor_count_n={external_anchor_count_n} "
            f"< {SMALL_SAMPLE_ANCHOR_THRESHOLD} with candidate_rulers_tried_m={candidate_rulers_tried_m} "
            f"> {MAX_CANDIDATE_RULERS_WHEN_SMALL_N}."
        )
        return OverfitGuardResult(
            external_anchor_count_n=external_anchor_count_n,
            candidate_rulers_tried_m=candidate_rulers_tried_m,
            overfit_risk_flag=True,
            blocked=not allow_overfit_override,
            reason=reason,
        )
    return OverfitGuardResult(
        external_anchor_count_n=external_anchor_count_n,
        candidate_rulers_tried_m=candidate_rulers_tried_m,
        overfit_risk_flag=False,
        blocked=False,
        reason=None,
    )


def assert_fresh_prediction_eval_ids(
    predicted_eval_ids: Iterable[str],
    known_design_eval_ids: Iterable[str],
) -> None:
    """Fail closed if any predicted reveal eval_id overlaps known design-time historical anchors."""
    pred_set = {str(x).strip() for x in predicted_eval_ids if str(x).strip()}
    known_set = {str(x).strip() for x in known_design_eval_ids if str(x).strip()}
    overlap = sorted(pred_set.intersection(known_set))
    if overlap:
        raise AnchorLeakageError(
            f"Refusing to seal/verify predictions overlapping known design-time anchors: {overlap}"
        )


def _check_no_parent_traversal(path: Path) -> None:
    if ".." in path.parts:
        raise IsolationViolationError(f"Parent traversal '..' is forbidden: {path}")


def assert_isolated_out_dir(
    out_dir: Path | str,
    *,
    read_only_paths: Iterable[Path | str] = (),
    protect_locks: Iterable[Path | str] = (),
    workspace_root: Path | str | None = None,
    require_empty: bool = True,
) -> Path:
    """Verify `out_dir` is isolated, confined to `workspace_root` if given, and empty/nonexistent when required."""
    raw_out = Path(out_dir).expanduser()
    _check_no_parent_traversal(raw_out)
    if raw_out.is_symlink():
        raise IsolationViolationError(f"Output directory must not be a symlink: {raw_out}")
    resolved_out = raw_out.resolve()

    if workspace_root is not None:
        raw_root = Path(workspace_root).expanduser()
        _check_no_parent_traversal(raw_root)
        resolved_root = raw_root.resolve()
        if resolved_out == resolved_root or not resolved_out.is_relative_to(resolved_root):
            raise IsolationViolationError(
                f"Output directory {resolved_out} must be strictly confined inside workspace_root {resolved_root}"
            )

    for label, group in (("read_only_path", read_only_paths), ("protect_lock", protect_locks)):
        for item in group:
            resolved_item = Path(item).expanduser().resolve()
            if (
                resolved_out == resolved_item
                or resolved_out.is_relative_to(resolved_item)
                or resolved_item.is_relative_to(resolved_out)
            ):
                raise IsolationViolationError(
                    f"Output directory {resolved_out} overlaps {label} {resolved_item}"
                )

    if require_empty and resolved_out.exists():
        if not resolved_out.is_dir():
            raise IsolationViolationError(f"Output path exists and is not a directory: {resolved_out}")
        if any(resolved_out.iterdir()):
            raise IsolationViolationError(
                f"Output directory must be empty or nonexistent to prevent stale artifact reuse: {resolved_out}"
            )

    return resolved_out


def _scan_target(root: Path) -> ProtectedTargetSnapshot:
    resolved = root.expanduser().resolve()
    if not resolved.exists() and not resolved.is_symlink():
        raise FileNotFoundError(f"Protected lock path does not exist: {resolved}")

    if resolved.is_file():
        return ProtectedTargetSnapshot(
            root=str(resolved),
            kind="file",
            entries={".": {"kind": "file", "sha256": sha256_file(resolved), "size": resolved.stat().st_size}},
        )

    if resolved.is_dir():
        entries: dict[str, dict[str, Any]] = {}
        for dirpath, dirnames, filenames in os.walk(resolved, topdown=True, followlinks=False):
            dirnames.sort()
            filenames.sort()
            cur = Path(dirpath)
            rel_dir = cur.relative_to(resolved)
            rel_dir_key = "." if str(rel_dir) == "." else rel_dir.as_posix()
            entries[rel_dir_key] = {"kind": "dir"}

            non_link_dirs: list[str] = []
            for dname in dirnames:
                dpath = cur / dname
                if dpath.is_symlink():
                    rel_key = dpath.relative_to(resolved).as_posix()
                    entries[rel_key] = {"kind": "symlink", "target": os.readlink(dpath)}
                else:
                    non_link_dirs.append(dname)
            dirnames[:] = non_link_dirs

            for fname in filenames:
                fpath = cur / fname
                rel_key = fpath.relative_to(resolved).as_posix()
                if fpath.is_symlink():
                    entries[rel_key] = {"kind": "symlink", "target": os.readlink(fpath)}
                else:
                    entries[rel_key] = {
                        "kind": "file",
                        "sha256": sha256_file(fpath),
                        "size": fpath.stat().st_size,
                    }
        return ProtectedTargetSnapshot(root=str(resolved), kind="dir", entries=entries)

    raise IsolationViolationError(f"Unsupported protected target type: {resolved}")


def snapshot_protected_paths(paths: Iterable[Path | str]) -> ProtectedSnapshot:
    """Capture pre-run SHA256 snapshots for all protected formal lock files and directories."""
    seen: set[str] = set()
    targets: list[ProtectedTargetSnapshot] = []
    for raw in paths:
        resolved_str = str(Path(raw).expanduser().resolve())
        if resolved_str in seen:
            continue
        seen.add(resolved_str)
        targets.append(_scan_target(Path(resolved_str)))
    return ProtectedSnapshot(targets=tuple(targets))


def verify_protected_paths(snapshot: ProtectedSnapshot) -> LockVerificationResult:
    """Compare current filesystem state against pre-run SHA256 snapshot for all protected locks."""
    modified: list[str] = []
    added: list[str] = []
    deleted: list[str] = []

    for pre in snapshot.targets:
        root_path = Path(pre.root)
        if not root_path.exists() and not root_path.is_symlink():
            deleted.append(pre.root)
            continue
        try:
            post = _scan_target(root_path)
        except Exception:
            modified.append(pre.root)
            continue

        if post.kind != pre.kind:
            modified.append(pre.root)
            continue

        pre_keys = set(pre.entries.keys())
        post_keys = set(post.entries.keys())

        def _fmt(rel_key: str) -> str:
            return pre.root if rel_key == "." else str(root_path / rel_key)

        for k in sorted(post_keys - pre_keys):
            added.append(_fmt(k))
        for k in sorted(pre_keys - post_keys):
            deleted.append(_fmt(k))
        for k in sorted(pre_keys & post_keys):
            if pre.entries[k] != post.entries[k]:
                modified.append(_fmt(k))

    untouched = not (modified or added or deleted)
    return LockVerificationResult(
        untouched=untouched,
        modified=tuple(modified),
        added=tuple(added),
        deleted=tuple(deleted),
    )


def assert_protected_paths_untouched(snapshot: ProtectedSnapshot) -> LockVerificationResult:
    result = verify_protected_paths(snapshot)
    if not result.untouched:
        raise ProtectedLockTamperError(
            "Protected formal lock/file tampered during E Agent execution "
            f"(modified={list(result.modified)}, added={list(result.added)}, deleted={list(result.deleted)})",
            result,
        )
    return result
