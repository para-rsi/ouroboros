"""Import an operator-prepared public research snapshot into one fresh run."""
import json, shutil
from pathlib import Path
from integrations.ouroboros_core.boundary import DISK4, disjoint
_FORBIDDEN = {".pi", ".codex", ".ssh", ".aws", ".config", ".kaggle", ".env", ".netrc", "auth.json", "credentials.json", "kaggle.json", "JUDGE.json", "LAUNCH_POLICY.json", "RUN.json", "sessions", "subagents", "pi", "bg-jobs", "tool-logs"}
def resolve(args, task, controls):
    if (raw := task.workspace_snapshot) is None:
        return None
    sp = controls["startpoint"]
    if not args.profile or args.resume or sp["mode"] != "warm" or sp.get("startpoint_path") or sp["startpoint_id"] != "task:" + Path(args.kaggle_contract).parent.name or controls["submission"]["effective_enabled"] or getattr(args, "enable_platform", False):
        raise ValueError("workspace snapshot requires isolated warm task without submission")
    if (root := Path(raw)) != root.resolve(strict=True) or not root.is_relative_to(DISK4):
        raise ValueError("expected sealed workspace on shared disk")
    disjoint(root, args.run_dir, task.validation_root)
    if not (root / "work/candidate").is_dir() or not (root / "scratch").is_dir():
        raise ValueError("missing snapshot workspace")
    for p in (root, *root.rglob("*")):
        if p.is_symlink():
            t = p.readlink()
            if not (p.relative_to(root).parts[0] in {"work", "scratch"} and t.parts[:2] in (("/", "work"), ("/", "scratch")) and ".." not in t.parts and (root / t.relative_to("/")).resolve(strict=True).is_relative_to(root) and (root / t.relative_to("/")).is_file() and p.name not in _FORBIDDEN):
                raise ValueError("snapshot link outside restored files")
        elif not (p.is_dir() or p.is_file()) or p.stat().st_mode & 0o222 or p.name in _FORBIDDEN or p.name.endswith((".pem", ".key")):
            raise ValueError(f"unsealed or excluded entry: {p.relative_to(root)}")
    rec = json.loads((root / "history.json").read_text())
    if rec["schema"] != "workspace-snapshot/v1" or rec["competition"] != task.competition or rec["metric"] != task.metric or rec["entry"] != task.t0_entry or not (root / "work/candidate" / task.t0_entry).is_file() or any(src and (root / n).exists() and (root / n).read_bytes() != Path(src).read_bytes() for n, src in (("TREE.md", args.tree), ("DEV_BRIEF.md", args.dev_brief))):
        raise ValueError("workspace snapshot mismatch")
    return root
def restore(root, run, docker, image_id):
    if json.loads((root / "history.json").read_text())["image_id"] != image_id:
        raise ValueError("workspace snapshot image mismatch")
    shutil.copytree(root / "work", work := run / "work", symlinks=True, dirs_exist_ok=True)
    [p.chmod(p.stat().st_mode | 0o200) for p in (work, *work.rglob("*")) if not p.is_symlink()]
    shutil.copyfile(root / "history.json", run / "public-config/history.json")
    if (root / "dr").is_dir():
        shutil.copytree(root / "dr", run / "dr", dirs_exist_ok=True)
        (run / "dr").chmod(0o700)
    [shutil.copyfile(root / n, run / "inbox" / n) for n in ("INBOX.md", "notes.jsonl") if (root / n).is_file()]
    scratch = docker.stage_scratch(run.name)
    try:
        for cmd in (("cp", "-a", "--", f"{root / 'scratch'}/.", str(scratch)), ("chmod", "-R", "u+w", str(scratch))):
            if docker.read(cmd, timeout=180).returncode:
                raise RuntimeError("worker scratch restore failed")
    except BaseException:
        docker.remove_scratch(scratch)
        raise
    return scratch
