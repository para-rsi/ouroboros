from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.test_launcher import _build_fixture_env
from tests.test_v3_tree_next_and_json_writeban import _base_ntl_contract


def test_agent_hook_publishes_unpromoted_history_tree_to_catalog(tmp_path: Path, monkeypatch) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    comp = "name-that-llm"
    target_id = f"kaggle:{comp}"
    run_id = "gen2-ntl-item264-uncalibrated"
    run_dir = mgr.kaggle_output_root / run_id
    run_dir.mkdir()
    meta = tmp_path / "hook-meta"
    meta.mkdir()
    priv = mgr.gen2_state_dir / run_id
    priv.mkdir()
    (priv / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796800000.0}))
    (priv / "JUDGE.json").write_text(json.dumps({"task": "kaggle", "kaggle": _base_ntl_contract(mgr)}))

    mgr.trajectory_ops_dir = tmp_path / "fake-trajectory"
    fake_module = mgr.trajectory_ops_dir / "trajectory_ops"
    fake_module.mkdir(parents=True)
    (fake_module / "__init__.py").write_text("", encoding="utf-8")
    (fake_module / "cli.py").write_text(
        """
import hashlib, json, os, sys
from pathlib import Path

if sys.argv[1:] == ["capabilities"]:
    print(json.dumps({"schema": "trajectory-ops-capabilities-v1", "cli_version": "0.3.0",
                      "u_local_contract_version": "v2", "capabilities": ["u_local_shared_candidate_v2"], "u_local_flags": []}))
    raise SystemExit(0)

args = sys.argv[2:]
def arg(name):
    return args[args.index(name) + 1]

assert sys.argv[1] == "u-local" and arg("--tech-memory-mode") == "agent" and arg("--lane") == "live"
pub = Path(arg("--publish-run-dir")) / "u-local"
handoff_dir = Path(arg("--publish-handoff-dir"))
failed = os.environ.get("MOCK_AGENT_FALLBACK") == "1"
gen_id = "att-agent-2222222222222222" if failed else "att-agent-1111111111111111"
out = pub / "generations" / gen_id
out.mkdir(parents=True, exist_ok=True)
tree = "# 技术经验树\\n\\n保留原 T0。缺少公榜校准。\\n".encode()
(out / "TREE_NEXT.md").write_bytes(tree)
(out / "DEV_BRIEF_NEXT.md").write_text("# 上轮宿主机权威结算单\\n", encoding="utf-8")
(out / "U_REPORT.json").write_text(json.dumps({
    "run_id": arg("--run-id"), "lane": "live", "task": "kaggle",
    "status": "degraded" if failed else "ok", "t0_promotion_action": "pending_calibration",
    "tech_memory_summary": {"mode_requested": "agent", "mode_effective": "fallback_host_only" if failed else "agent",
                            "fallback_used": failed},
    "agent_tree_verification": None if failed else {
        "ok": True, "size_bytes": len(tree), "tree_sha256": hashlib.sha256(tree).hexdigest(),
        "authority": {"ok": True}, "g2": {"ok": True}, "g5": {"ok": True},
    },
}))
(out / "PUBLISH_META.json").write_text(json.dumps({
    "run_id": arg("--run-id"), "line": "kaggle", "competition": "name-that-llm",
    "publish_authorized": not failed,
}))
(pub / "CURRENT.json").write_text(json.dumps({
    "schema": "u-local-current-v1", "generation_id": gen_id, "generation_rel": f"generations/{gen_id}",
}))
if not failed:
    (handoff_dir / "tree_next_handoff.json").write_text(json.dumps({"run_id": arg("--run-id"), "tree_next_path": str(out / "TREE_NEXT.md")}))
print(json.dumps({"status": "degraded" if failed else "ok", "generation_id": gen_id,
                  "publish_result": {"ok": True, "status": "degraded" if failed else "ok", "u_local_dir": str(pub),
                                     "tree_next_path": str(out / "TREE_NEXT.md"), "dev_brief_next_path": str(out / "DEV_BRIEF_NEXT.md")}}))
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("TRAJECTORY_OPS_TECH_MEMORY_MODE", raising=False)
    from board.tree_handoff import build_u_local_launch_context
    cfg = mgr._build_post_run_cfg(
        run_id=run_id, run_dir=run_dir, meta_dir=meta, attempt_id="att-agent", unit_name="fixture.service",
        line="kaggle", target_id=target_id, target_name="Name That LLM",
        post_run={"auto_u_local": True, "notify_on_complete": True, "update_tree_if_uncontested": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
    )
    lc = build_u_local_launch_context(cfg, launch_status="launched")
    (meta / "u_local_launch.json").write_text(json.dumps(lc), encoding="utf-8")
    hook = meta / "post_run_hook.py"
    hook.write_text(mgr._build_post_run_hook_script(
        launch_cfg_digest=lc["launch_cfg_digest"],
        run_id=run_id, run_dir=run_dir, meta_dir=meta, attempt_id="att-agent", unit_name="fixture.service",
        line="kaggle", target_id=target_id, target_name="Name That LLM",
        post_run={"auto_u_local": True, "notify_on_complete": True, "update_tree_if_uncontested": True},
        tree_path=None, tree_writeback_reserved=True, python_path=sys.executable, target_slug=comp,
    ))
    env = {**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    out = run_dir / "u-local"

    def _payload():
        cur = json.loads((out / "CURRENT.json").read_text(encoding="utf-8"))
        return out / cur["generation_rel"]

    def target():
        catalog = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
        return next(t for t in catalog["targets"] if t["id"] == target_id)

    before = target()
    assert not before["tree_available"]
    subprocess.run([sys.executable, "-B", str(hook)], env=env, check=True, timeout=10)
    assert json.loads((_payload() / "PUBLISH_META.json").read_text())["publish_authorized"]
    assert (meta / "tree_next_handoff.json").is_file()
    after = target()
    assert after["tree_available"] and not after["defaults"]["tree_enabled"]
    assert after["tree_sources"][0]["id"] == run_id and "保留原 T0" in after["tree_sources"][0]["label"]
    assert before["startpoints"] == after["startpoints"]

    # Same-size replacement cannot use a receipt bound to the previous bytes.
    tree_path = _payload() / "TREE_NEXT.md"
    body = tree_path.read_bytes()
    tree_path.write_bytes(body.replace(b"T0", b"T1"))
    assert not target()["tree_available"]

    # A degraded Agent still publishes host facts, and the UI leaves its summary out of discovery.
    subprocess.run(
        [sys.executable, "-B", str(hook)], env={**env, "MOCK_AGENT_FALLBACK": "1"}, check=True, timeout=10,
    )
    event = json.loads((meta / "completion_event.json").read_text())
    assert event["status"] == "completed" and event["u_local"]["status"] == "degraded"
    assert not json.loads((_payload() / "PUBLISH_META.json").read_text())["publish_authorized"]
    assert (_payload() / "DEV_BRIEF_NEXT.md").is_file() and not target()["tree_available"]


def test_darvin_agent_tree_is_only_mounted_readonly(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    target_id = "darvin:ppt322"
    # Select a specific authorized Agent tree.
    import yaml
    manifest = mgr.darvin_repo_dir / "boards/launcher_targets.yaml"
    doc = yaml.safe_load(manifest.read_text())
    next(t for t in doc["targets"] if t["id"] == target_id)["tree_locked"] = False
    manifest.write_text(yaml.safe_dump(doc, sort_keys=False))
    target = mgr._build_internal_registry()["targets"][target_id]
    run_id = "darvin-ppt322-item264"
    out = mgr.darvin_output_root / run_id / "u-local"
    out.mkdir(parents=True)
    tree = b"# Retained T0\n"
    tree_path = out / "TREE_NEXT.md"
    tree_path.write_bytes(tree)
    (out / "PUBLISH_META.json").write_text(json.dumps({"run_id": run_id, "publish_authorized": True}))
    (out / "U_REPORT.json").write_text(json.dumps({
        "run_id": run_id, "lane": "live", "task": "darvin", "status": "ok", "t0_promotion_action": "keep_t0",
        "tech_memory_summary": {"mode_requested": "agent", "mode_effective": "agent", "fallback_used": False},
        "agent_tree_verification": {
            "ok": True, "size_bytes": len(tree), "tree_sha256": hashlib.sha256(tree).hexdigest(),
            "authority": {"ok": True}, "g2": {"ok": True}, "g5": {"ok": True},
        },
    }))
    priv = mgr.gen2_state_dir / run_id
    priv.mkdir()
    (priv / "RUN.json").write_text(json.dumps({"phase": "sealed", "writer_exited_at": 1796800000.0}))
    (priv / "JUDGE.json").write_text(json.dumps({"task": "darvin", "darvin": {
        "slug": "ppt322", "metric": target["metric"],
    }}))
    handoff = mgr.darvin_output_root / (run_id + ".meta") / "attempt" / "tree_next_handoff.json"
    handoff.parent.mkdir(parents=True)
    record = {"run_id": run_id, "sealed": True, "tree_next_path": str(tree_path)}
    handoff.write_text(json.dumps(record))
    assert not mgr._build_internal_registry()["targets"][target_id]["trees"]
    handoff.write_text(json.dumps(dict(record, tree_next_sha256=hashlib.sha256(tree).hexdigest())))
    plan, error, code = mgr.preflight(
        {"line": "darvin", "target_id": target_id, "overrides": {
            "tree_enabled": True, "tree_source_id": run_id, "tree_writeback_enabled": True,
        }},
        machines=fx["machines"], cockpit_available=True,
    )
    assert code == 200 and error is None, error
    startpoint = plan["launch_profile_preview"]["startpoint"]
    assert startpoint["tree_path"] == str(tree_path)
    assert startpoint["tree_writeback_enabled"] is True and tree_path.read_bytes() == tree

    # A manifest ID can have a distinct slug, but no other alias is implicitly trusted.
    from board.tree_handoff import discover_published_trees
    meta = {"run_id": run_id, "publish_authorized": True, "target_id": "darvin:service_alias"}
    (out / "PUBLISH_META.json").write_text(json.dumps(meta))
    query = dict(competition="ppt322", gen2_state_dir=mgr.gen2_state_dir,
                 output_root=mgr.darvin_output_root, line="darvin", expected_metric=target["metric"])
    assert not discover_published_trees(**query)
    assert discover_published_trees(**query, expected_target_id=meta["target_id"])[0]["run_id"] == run_id
