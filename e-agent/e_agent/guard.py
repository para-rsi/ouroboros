"""Reverse isolation, lock SHA256 tamper protection, Rule 0 boundary, and overfit guard."""
from __future__ import annotations

from collections import namedtuple
import os
from pathlib import Path
from typing import Any, Iterable
from .contracts import sha256_file

LIVE_LANES, RESEARCH_LANES = frozenset({"kaggle", "darvin"}), frozenset({"research", "research_dev"})
SMALL_SAMPLE_ANCHOR_THRESHOLD, MAX_CANDIDATE_RULERS_WHEN_SMALL_N = 15, 3
LIVE_PRODUCTION_PATH_MARKERS = (
    "/mnt/zt/disk4/trajectory-lake", "/mnt/zt/disk4/gen2-thin-releases", "/mnt/zt/disk4/enveda",
    "/mnt/zt/disk4/darvin-rsi", "/mnt/zt/disk4/e-agent-runs", "/mnt/disk1/zengzhitao/darvin-rsi",
    "/mnt/disk1/zengzhitao/rsi-lab", "/.local/state/gen2-tasks", "/.local/state/gen2-host",
)
class Rule0ViolationError(PermissionError):
    """Rule 0 lane isolation violation."""
class IsolationViolationError(ValueError):
    """Workspace overlap, non-empty output dir, or confinement violation."""
class OverfitGuardError(ValueError):
    """Small-sample overfit guard (N < 15, M > 3) exceeded without override."""
class AnchorLeakageError(ValueError):
    """Predicted eval_ids overlap known design-time historical anchors."""
class ProtectedLockTamperError(RuntimeError):
    """Protected formal lock modified during E Agent execution."""
    def __init__(self, message: str, verification: LockVerificationResult) -> None:
        super().__init__(message)
        self.verification = verification

OverfitGuardResult = namedtuple("OverfitGuardResult", "external_anchor_count_n candidate_rulers_tried_m overfit_risk_flag blocked reason", defaults=(None,))
ProtectedTargetSnapshot = namedtuple("ProtectedTargetSnapshot", "root kind entries")
class ProtectedSnapshot(namedtuple("_ProtectedSnapshot", "targets")):
    def to_dict(self) -> dict[str, Any]:
        return {"targets": [{"root": t.root, "kind": t.kind, "entry_count": len(t.entries), "entries": t.entries} for t in self.targets]}
class LockVerificationResult(namedtuple("_LockVerificationResult", "untouched modified added deleted")):
    def to_dict(self) -> dict[str, Any]:
        return {"untouched": self.untouched, "modified": list(self.modified), "added": list(self.added), "deleted": list(self.deleted)}

def enforce_lane_policy(
    lane: str, *, mounted_paths: Iterable[Path | str] = (), allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None, extra_live_markers: Iterable[str] = (),
) -> str:
    norm = (lane or "").strip()
    if norm in LIVE_LANES:
        return norm
    if norm not in RESEARCH_LANES:
        raise Rule0ViolationError(f"Unsupported lane {lane!r}; expected {sorted(LIVE_LANES)}.")
    if not allow_isolated_research_arm or not (research_arm_declaration or "").strip():
        raise Rule0ViolationError(f"Rule 0 fail-closed: lane={norm!r} is forbidden by default.")
    markers = (*LIVE_PRODUCTION_PATH_MARKERS, *extra_live_markers)
    for res in (str(Path(raw).expanduser().resolve()) for raw in mounted_paths if raw):
        if hit := next((m for m in markers if m and m in res), None):
            raise Rule0ViolationError(f"Rule 0: mounted live production path {res!r} ({hit!r}).")
    return norm
def evaluate_overfit_guard(n: int, m: int, *, allow_overfit_override: bool = False) -> OverfitGuardResult:
    if n < 0 or m < 1:
        raise ValueError(f"Invalid counts: N={n}, M={m}")
    tn, tm = SMALL_SAMPLE_ANCHOR_THRESHOLD, MAX_CANDIDATE_RULERS_WHEN_SMALL_N
    risk = n < tn and m > tm
    reason = f"Second-order overfit risk: N={n} < {tn}, M={m} > {tm}." if risk else None
    return OverfitGuardResult(n, m, risk, risk and not allow_overfit_override, reason)
def assert_fresh_prediction_eval_ids(predicted_eval_ids: Iterable[str], known_design_eval_ids: Iterable[str]) -> None:
    clean = lambda xs: {str(x).strip() for x in xs if str(x).strip()}
    if overlap := sorted(clean(predicted_eval_ids) & clean(known_design_eval_ids)):
        raise AnchorLeakageError(f"Predictions overlap known design-time anchors: {overlap}")
def assert_isolated_out_dir(
    out_dir: Path | str, *, read_only_paths: Iterable[Path | str] = (),
    protect_locks: Iterable[Path | str] = (), workspace_root: Path | str | None = None, require_empty: bool = True,
) -> Path:
    raw = Path(out_dir).expanduser()
    if ".." in raw.parts or raw.is_symlink():
        raise IsolationViolationError(f"Forbidden traversal or symlink out_dir: {raw}")
    res = raw.resolve()
    if workspace_root is not None:
        rr = Path(workspace_root).expanduser()
        if ".." in rr.parts or res == rr.resolve() or not res.is_relative_to(rr.resolve()):
            raise IsolationViolationError(f"Output directory {res} must be strictly inside {rr}")
    for lbl, grp in (("read_only_path", read_only_paths), ("protect_lock", protect_locks)):
        for ri in (Path(i).expanduser().resolve() for i in grp):
            if res == ri or res.is_relative_to(ri) or ri.is_relative_to(res):
                raise IsolationViolationError(f"Output directory {res} overlaps {lbl} {ri}")
    if require_empty and res.exists() and (not res.is_dir() or any(res.iterdir())):
        raise IsolationViolationError(f"Output directory must be empty or nonexistent: {res}")
    return res
def _entry(p: Path) -> dict[str, Any]:
    return {"kind": "symlink", "target": os.readlink(p)} if p.is_symlink() else {"kind": "file", "sha256": sha256_file(p), "size": p.stat().st_size}
def _scan_target(root: Path) -> ProtectedTargetSnapshot:
    res = root.expanduser().resolve()
    if not res.exists() and not res.is_symlink():
        raise FileNotFoundError(f"Protected lock path does not exist: {res}")
    if res.is_file():
        return ProtectedTargetSnapshot(str(res), "file", {".": _entry(res)})
    if not res.is_dir():
        raise IsolationViolationError(f"Unsupported protected target type: {res}")
    entries: dict[str, dict[str, Any]] = {}
    for dp, dns, fns in os.walk(res, topdown=True, followlinks=False):
        cur, rel = Path(dp), Path(dp).relative_to(res)
        links = {d for d in dns if (cur / d).is_symlink()}
        entries.update({"." if str(rel) == "." else rel.as_posix(): {"kind": "dir"},
                        **{(cur / x).relative_to(res).as_posix(): _entry(cur / x) for x in (*sorted(links), *sorted(fns))}})
        dns[:] = sorted(set(dns) - links)
    return ProtectedTargetSnapshot(str(res), "dir", entries)
def snapshot_protected_paths(paths: Iterable[Path | str]) -> ProtectedSnapshot:
    return ProtectedSnapshot(tuple(_scan_target(Path(r)) for r in dict.fromkeys(str(Path(p).expanduser().resolve()) for p in paths)))
def verify_protected_paths(snapshot: ProtectedSnapshot) -> LockVerificationResult:
    mod, add, dele = [], [], []
    for pre in snapshot.targets:
        rp = Path(pre.root)
        try:
            post = _scan_target(rp)
        except Exception as exc:
            (dele if isinstance(exc, FileNotFoundError) else mod).append(pre.root)
            continue
        if post.kind != pre.kind:
            mod.append(pre.root)
            continue
        pk, qk, fmt = set(pre.entries), set(post.entries), (lambda k, r=pre.root, p=rp: r if k == "." else str(p / k))
        add.extend(fmt(k) for k in sorted(qk - pk))
        dele.extend(fmt(k) for k in sorted(pk - qk))
        mod.extend(fmt(k) for k in sorted(pk & qk) if pre.entries[k] != post.entries[k])
    return LockVerificationResult(not (mod or add or dele), tuple(mod), tuple(add), tuple(dele))
def assert_protected_paths_untouched(snapshot: ProtectedSnapshot) -> LockVerificationResult:
    res = verify_protected_paths(snapshot)
    if not res.untouched:
        raise ProtectedLockTamperError(f"Protected lock tampered: mod={list(res.modified)} add={list(res.added)} del={list(res.deleted)}", res)
    return res
