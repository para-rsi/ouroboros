import json
from types import SimpleNamespace

import pytest

from integrations.gen2_ops import workspace_restore as ws


def test_workspace_requires_sealed_fresh_isolated_task(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "DISK4", tmp_path)
    root = tmp_path / "snap"
    (root / "work/candidate").mkdir(parents=True)
    (root / "work/candidate/pkg.zip").touch()
    (root / "scratch").mkdir()
    (root / "history.json").write_text(json.dumps(dict(
        schema="workspace-snapshot/v1", competition="demo", metric="score", entry="pkg.zip", image_id="img")))
    args = SimpleNamespace(profile=True, resume=False, kaggle_contract="/tasks/demo/kaggle_contract.json",
                           run_dir=tmp_path / "new", tree=None, dev_brief=None)
    task = SimpleNamespace(workspace_snapshot=None, competition="demo", metric="score", t0_entry="pkg.zip",
                           validation_root=tmp_path / "judge")
    sp = dict(mode="warm", startpoint_id="task:demo", isolate_cache=True, tree_writeback_enabled=False)
    ctrl = dict(startpoint=sp, submission=dict(effective_enabled=False),
                post_run=dict(auto_u_local=False, update_tree_if_uncontested=False))
    assert ws.resolve(args, task, ctrl) is None
    task.workspace_snapshot = str(root)
    with pytest.raises(ValueError, match="unsealed"):
        ws.resolve(args, task, ctrl)
    paths = list(root.rglob("*"))
    try:
        for item in [root, *paths]:
            item.chmod(item.stat().st_mode & ~0o222)
        assert ws.resolve(args, task, ctrl) == root
        sp.update(tree_writeback_enabled=True, isolate_cache=False)
        ctrl["post_run"].update(auto_u_local=True, update_tree_if_uncontested=True)
        assert ws.resolve(args, task, ctrl) == root
        ctrl["submission"]["effective_enabled"] = True
        with pytest.raises(ValueError, match="without submission"):
            ws.resolve(args, task, ctrl)
        ctrl["submission"]["effective_enabled"] = False
        for name in [".pi", "auth.json", "JUDGE.json"]:
            work = root / "work"
            work.chmod(0o700)
            (work / name).touch(mode=0o400)
            work.chmod(0o500)
            with pytest.raises(ValueError, match="excluded"):
                ws.resolve(args, task, ctrl)
            work.chmod(0o700)
            (work / name).unlink()
    finally:
        for item in [root, *paths]:
            item.chmod(item.stat().st_mode | 0o200)


def test_restore_writes_independent_copies_before_session(tmp_path):
    import subprocess
    from integrations.gen2_thin.runner import Runner

    root, run, scratch = tmp_path / "snapshot", tmp_path / "fresh", tmp_path / "worker"
    for path in [root / "work", root / "scratch", run / "public-config", run / "inbox", scratch]:
        path.mkdir(parents=True)
    (root / "history.json").write_text('{"image_id":"demo"}')
    (root / "work/notes").write_text("old")
    (root / "scratch/data").write_text("old")
    docker = SimpleNamespace(stage_scratch=lambda _: scratch, read=subprocess.run)
    with pytest.raises(ValueError, match="image mismatch"):
        ws.restore(root, run, docker, "other")
    assert ws.restore(root, run, docker, "demo") == scratch
    assert Runner._find_session_file(SimpleNamespace(host=SimpleNamespace(run=run))) is None
    (run / "work/notes").write_text("new")
    (scratch / "data").write_text("new")
    assert (root / "work/notes").read_text() == (root / "scratch/data").read_text() == "old"
