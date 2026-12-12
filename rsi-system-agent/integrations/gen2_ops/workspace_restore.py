"""Import an operator-prepared public research snapshot into one fresh run."""
import json
from pathlib import Path
import shutil

from integrations.gen2_thin.boundary import DISK4, disjoint

_FORBIDDEN = {".pi", ".codex", ".ssh", ".aws", ".config", ".kaggle", ".env", ".netrc",
              "auth.json", "credentials.json", "kaggle.json", "JUDGE.json", "LAUNCH_POLICY.json",
              "RUN.json", "sessions", "subagents", "pi", "bg-jobs", "tool-logs"}


def resolve(args, task, controls):
    raw = task.workspace_snapshot
    if raw is None:
        return None
    sp = controls["startpoint"]
    post = controls["post_run"]
    if (not args.profile or args.resume or sp["mode"] != "warm" or sp.get("startpoint_path")
            or sp["startpoint_id"] != "task:" + Path(args.kaggle_contract).parent.name
            or sp["tree_writeback_enabled"] or not sp["isolate_cache"]
            or controls["submission"]["effective_enabled"] or post["auto_u_local"]
            or post["update_tree_if_uncontested"]):
        raise ValueError("workspace snapshot requires an isolated warm task without submission or writeback")
    root = Path(raw)
    if root != root.resolve(strict=True) or not root.is_relative_to(DISK4):
        raise ValueError("expected an explicit sealed workspace on shared disk")
    disjoint(root, args.run_dir, task.validation_root)
    if not (root / "work" / "candidate").is_dir() or not (root / "scratch").is_dir():
        raise ValueError("missing snapshot workspace")
    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            # Scientific scripts may link to other regular files by container path.
            target = path.readlink()
            if (path.relative_to(root).parts[0] in {"work", "scratch"}
                    and target.parts[:2] in (("/", "work"), ("/", "scratch")) and ".." not in target.parts
                    and (root / target.relative_to("/")).resolve(strict=True).is_relative_to(root)
                    and (root / target.relative_to("/")).is_file() and path.name not in _FORBIDDEN):
                continue
            raise ValueError("snapshot link outside restored files")
        if (not (path.is_dir() or path.is_file()) or path.stat().st_mode & 0o222
                or path.name in _FORBIDDEN or path.name.endswith((".pem", ".key"))):
            raise ValueError(f"unsealed or excluded snapshot entry: {path.relative_to(root)}")
    receipt = json.loads((root / "history.json").read_text())
    if (receipt["schema"] != "workspace-snapshot/v1" or receipt["competition"] != task.competition
            or receipt["metric"] != task.metric or receipt["entry"] != task.t0_entry
            or not (root / "work" / "candidate" / task.t0_entry).is_file()):
        raise ValueError("workspace snapshot differs from task")
    for name, source in (("TREE.md", args.tree), ("DEV_BRIEF.md", args.dev_brief)):
        if (root / name).exists() and (not source or (root / name).read_bytes() != Path(source).read_bytes()):
            raise ValueError(f"workspace snapshot requires matching {name}")
    return root


def restore(root, run, docker, image_id):
    """Called only after the Host captures its clean T0 and before starting Pi."""
    if json.loads((root / "history.json").read_text())["image_id"] != image_id:
        raise ValueError("workspace snapshot image mismatch")
    work = run / "work"
    shutil.copytree(root / "work", work, symlinks=True, dirs_exist_ok=True)
    for path in (work, *work.rglob("*")):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | 0o200)
    public = run / "public-config"
    shutil.copyfile(root / "history.json", public / "history.json")
    if (root / "dr").is_dir():
        shutil.copytree(root / "dr", run / "dr", dirs_exist_ok=True)
        (run / "dr").chmod(0o700)
    for name in ("INBOX.md", "notes.jsonl"):
        if (root / name).is_file():
            shutil.copyfile(root / name, run / "inbox" / name)
    scratch = docker.stage_scratch(run.name)
    try:
        for cmd in (("cp", "-a", "--", str(root / "scratch") + "/.", str(scratch)),
                    ("chmod", "-R", "u+w", str(scratch))):
            if docker.read(cmd, timeout=180).returncode:
                raise RuntimeError("worker scratch restore failed")
    except BaseException:
        docker.remove_scratch(scratch)
        raise
    return scratch
