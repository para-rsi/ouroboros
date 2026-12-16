"""Create immutable read-only code snapshots of host source trees before launch."""
from pathlib import Path
import json, os, shutil, stat, subprocess, tempfile
from ._contracts import artifact_hash
from ._host import utc_iso, write_object

_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".venv", ".pytest_cache", "node_modules")
def _git_info(repo: Path) -> dict:
    def _r(*a):
        try:
            return subprocess.check_output(["git", "-C", str(repo), *a], text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        except Exception:
            return None
    return {"commit": _r("rev-parse", "HEAD"), "branch": _r("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(_r("status", "--porcelain"))}
def remove_snapshot(snapshot_dir: Path) -> None:
    if not (p := Path(snapshot_dir)).exists():
        return
    for root, dirs, files in os.walk(p, topdown=False):
        rp = Path(root)
        for nm in files:
            if not (fp := rp / nm).is_symlink():
                fp.chmod(fp.stat().st_mode | stat.S_IWUSR)
        for nm in dirs:
            if not (dp := rp / nm).is_symlink():
                dp.chmod(dp.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    p.chmod(p.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    shutil.rmtree(p)
def create_host_snapshot(src: Path, run_dir: Path, *, label: str = "host", now: float | None = None) -> dict:
    s, r = Path(src).resolve(), Path(run_dir).resolve()
    d = r / "_host_snapshot"
    if d.exists() and (s == d or s.is_relative_to(d)):
        if (mp := d / "SNAPSHOT_META.json").is_file():
            try:
                if isinstance(ex := json.loads(mp.read_text(encoding="utf-8")), dict):
                    return {**ex, "snapshot_path": ex.get("snapshot_path") or str(d), "snapshot_dir": ex.get("snapshot_dir") or str(d)}
            except (OSError, ValueError):
                pass
        sha = artifact_hash(d)
        return {"snapshot_path": str(d), "snapshot_dir": str(d), "source": str(s), "tree_sha256": sha, "snapshot_sha256": sha, "reused_existing_snapshot": True}
    r.mkdir(parents=True, exist_ok=True)
    remove_snapshot(d)
    git = _git_info(s)
    with tempfile.TemporaryDirectory(prefix=".host-snap-", dir=r) as tmp:
        staged = Path(tmp) / "snapshot"
        shutil.copytree(s, staged, ignore=_IGNORE, symlinks=False)
        sha, ts = artifact_hash(staged), utc_iso(now)
        meta = {"label": label, "source": str(s), "snapshot_path": str(d), "snapshot_dir": str(d), "created_at": ts, "created_at_utc": ts, "git": git, "host_git_sha": git["commit"], "host_git_dirty": git["dirty"], "tree_sha256": sha, "snapshot_sha256": sha}
        write_object(staged / "SNAPSHOT_META.json", meta, mode=0o644)
        for fp in staged.rglob("*"):
            if fp.is_file() and not fp.is_symlink():
                fp.chmod(fp.stat().st_mode & ~0o222)
        staged.replace(d)
    return meta
def snapshot_env(snapshot_or_dir, meta: dict | None = None, base_env: dict | None = None) -> dict[str, str]:
    is_meta = isinstance(snapshot_or_dir, dict) and meta is None
    snap = str(snapshot_or_dir.get("snapshot_path") or snapshot_or_dir.get("snapshot_dir") or "") if is_meta else str(Path(snapshot_or_dir).resolve())
    if not snap:
        return {}
    m, env = (snapshot_or_dir if is_meta else (meta if isinstance(meta, dict) else {"snapshot_path": snap})), dict(os.environ if base_env is None else base_env)
    parts = [snap, str((Path(snap) / "integrations").resolve())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env.update({"PYTHONPATH": os.pathsep.join(parts), "GEN2_FROZEN_SNAPSHOT_ACTIVE": "1", "GEN2_FROZEN_SNAPSHOT_PATH": snap, "GEN2_SNAPSHOT_DIR": snap, "GEN2_SNAPSHOT_SHA256": str(m.get("tree_sha256") or m.get("snapshot_sha256") or ""), "GEN2_FROZEN_SNAPSHOT_META": json.dumps(m, ensure_ascii=False, separators=(",", ":")), "PYTHONDONTWRITEBYTECODE": "1"})
    return env
