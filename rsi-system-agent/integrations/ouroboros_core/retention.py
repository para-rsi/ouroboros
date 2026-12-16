"""Retention cleanup for old run scratch/checkpoints while protecting trajectories."""
import argparse, shutil, time
from pathlib import Path

_PROTECTED = frozenset({"trajectory", "trajectories", "pi-state", "final_selection_receipt.json", "run_manifest.json"})
def is_protected_trajectory(path: Path | str) -> bool:
    return any(x.lower() in _PROTECTED for x in Path(path).parts)
def assert_not_trajectory(path: Path | str) -> Path:
    if is_protected_trajectory(p := Path(path)):
        raise PermissionError(f"refusing to delete protected trajectory path: {p}")
    return p
def clean(root: Path, *, max_age_days: float = 14.0, dry_run: bool = False, now: float | None = None) -> dict:
    base, cutoff, removed, kept = Path(root), (time.time() if now is None else now) - max(0.0, float(max_age_days)) * 86400.0, [], []
    for c in (sorted(base.iterdir()) if base.is_dir() else ()):
        if is_protected_trajectory(c) or c.stat().st_mtime >= cutoff:
            kept.append(str(c))
            continue
        if not dry_run:
            shutil.rmtree(c) if (c.is_dir() and not c.is_symlink()) else c.unlink(missing_ok=True)
        removed.append(str(c))
    return {"removed": removed, "kept": kept, "dry_run": dry_run}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prune expired gen2 scratch/artifacts")
    ap.add_argument("root", type=Path)
    ap.add_argument("--max-age-days", type=float, default=14.0)
    ap.add_argument("--dry-run", action="store_true")
    ns = ap.parse_args(argv)
    clean(ns.root, max_age_days=ns.max_age_days, dry_run=ns.dry_run)
    return 0
