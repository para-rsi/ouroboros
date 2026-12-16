"""Tests for U-Local v2 shared candidate certification, projection, late receipts, and revocation."""
from __future__ import annotations
import fcntl
import json
from pathlib import Path
from conftest import make_fake_agent_script, make_kaggle_run, make_v2_launch_and_exit, wjson, wtext
from trajectory_ops.post_run_ledger import (
    inspect_u_local_publication, list_selectable_reusable_assets,
    revoke_post_run_publication,
)
from trajectory_ops.u_local import (
    ResearchArmGate, ensure_shared_u_local_candidate, publish_candidate_to_run_dir,
    run_u_local, validate_research_arm_gate, verify_brief_g5,
    verify_u_local_candidate_certification,
)


def test_verify_brief_g5_and_research_arm_gate(tmp_path: Path) -> None:
    good = "- run_id: `gen2-1`\n- t0_dev_score: `0.812300`\n- Verified metric delta +0.025000.\n"
    res = verify_brief_g5(good, [0.8123, 0.025], allowed_identifiers=["gen2-1"], expected_field_bindings={"run_id": "gen2-1"})
    assert res["ok"] is True

    bad = "- run_id: `gen2-1`\n- Recommend next round try score 0.9999.\n"
    bres = verify_brief_g5(bad, [0.8123], allowed_identifiers=["gen2-1"])
    assert bres["ok"] is False and bres["strategy_hit_count"] >= 1 and bres["unverified_number_count"] >= 1

    # Research arm gate blocks control arm, heldout mount, and live lake overlap
    sdir = tmp_path / "res_state"
    wjson(sdir / "host/RESEARCH_ARM.json", {"arm": "control", "u_local_enabled": False, "allow_live_export": False})
    assert validate_research_arm_gate(None, output_dir=tmp_path / "out", state_dir=sdir)["blocked_reason"] == "research_control_arm_u_local_forbidden"

    wjson(sdir / "host/RESEARCH_ARM.json", {"arm": "treatment", "u_local_enabled": True, "allow_live_export": False})
    assert validate_research_arm_gate(None, output_dir=tmp_path / "out", mounted_paths=[tmp_path / "heldout/data"], state_dir=sdir)["blocked_reason"] == "research_heldout_mount_forbidden"
    assert validate_research_arm_gate(None, output_dir=tmp_path / "out", state_dir=sdir)["ok"] is True


def test_ulocal_v2_certification_tamper_prior_mutation_and_degraded_preserve(tmp_path: Path, monkeypatch) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-v2-cert")
    prior1 = tmp_path / "priors/p1"
    prior2 = tmp_path / "priors/p2"
    for p, txt in ((prior1, "# Prior 1\n- Fact A\n"), (prior2, "# Prior 2\n- Fact B\n")):
        wtext(p / "TREE_NEXT.md", txt)
        wjson(p / "U_REPORT.json", {"run_id": p.name, "lane": "live", "task": "kaggle", "status": "ok"})

    v2 = make_v2_launch_and_exit(fx, explicit_prior_mode=True, prior_u_local_dirs=[prior1, prior2])
    cnt = tmp_path / "agent_cnt.txt"
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", make_fake_agent_script(tmp_path, "# 经验树\n\n- 有效特征变换。\n", counter_file=cnt))

    res = ensure_shared_u_local_candidate(
        run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
        allowed_prior_roots=[tmp_path], publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
    )
    assert res["status"] == "ok" and res["publish_result"]["ok"] is True and int(cnt.read_text()) == 1
    pub_dir = fx["run_dir"] / "u-local"
    assert (v2["meta_dir"] / "tree_next_handoff.json").is_file()

    # Second call reuses existing publication without calling agent again
    res2 = ensure_shared_u_local_candidate(
        run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
        allowed_prior_roots=[tmp_path], publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
    )
    assert res2["reused_candidate"] is True and res2["publish_result"]["status"] == "already_published"
    assert int(cnt.read_text()) == 1

    # Tampering bundle member and CERTS.jsonl triggers exact certification errors
    cert_ok = verify_u_local_candidate_certification(pub_dir, run_id=fx["run_id"], expected_lane="live")
    assert cert_ok["ok"] is True
    pl = Path(cert_ok["payload_dir"])
    (pl / "readonly_notes_bundle/NOTES_REDACTED.md").write_text("tampered\n", encoding="utf-8")
    cert_bad = verify_u_local_candidate_certification(pub_dir, run_id=fx["run_id"], expected_lane="live")
    assert cert_bad["ok"] is False and any("bundle_member_bytes_mismatch:NOTES_REDACTED.md" in r for r in cert_bad["reasons"])

    # Degraded agent failure preserves existing valid verified generation
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", "false")
    deg_out = run_u_local(fx["run_id"], output_dir=pub_dir, state_root=fx["state_root"], tech_memory_mode="agent")
    assert deg_out["status"] == "degraded" and deg_out.get("preserved_existing_generation") is True


def test_late_receipt_zero_model_resplice_conclusion_flip_and_assets_revocation(tmp_path: Path, monkeypatch) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-v2-late", t0_lb=0.80, win_lb=0.85)
    v2 = make_v2_launch_and_exit(fx, save_assets=True)
    cnt = tmp_path / "agent_cnt.txt"
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", make_fake_agent_script(tmp_path, "# 经验树\n\n- 模型融合改善。\n", counter_file=cnt))

    r1 = ensure_shared_u_local_candidate(
        run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
        publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
    )
    assert r1["status"] == "ok" and r1["publish_result"]["ok"] is True and int(cnt.read_text()) == 1
    pub_dir = fx["run_dir"] / "u-local"
    assert list_selectable_reusable_assets(pub_dir)["selectable"] is True

    # Revoke assets only -> tree remains available, assets disabled
    revoke_post_run_publication(pub_dir, target="assets", reason="asset_bad")
    assert inspect_u_local_publication(pub_dir)["parts"]["tree"]["available"] is True
    assert list_selectable_reusable_assets(pub_dir)["selectable"] is False

    # Late external receipt (same promotion action promote, slightly higher LB) -> zero-model resplice, assets stay revoked
    closeout = json.loads((fx["host_dir"] / "FINAL_CLOSEOUT.json").read_text(encoding="utf-8"))
    closeout["winner_public_lb"]["public_lb_verified"]["score"] = 0.87
    closeout["submissions"][-1]["public_score"] = 0.87
    delivery = {"seal": fx["seal"], "closeout": closeout}
    for d in (fx["host_dir"], fx["run_dir"]):
        wjson(d / "FINAL_CLOSEOUT.json", closeout)
        wjson(d / "DELIVERY.json", delivery)

    r2 = ensure_shared_u_local_candidate(
        run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
        publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
    )
    assert r2["reprojected"] is True and int(cnt.read_text()) == 1
    assert r2["publish_result"]["assets_status"] == "revoked"
    assert list_selectable_reusable_assets(pub_dir)["selectable"] is False

    # Second late receipt causes LB regression -> conclusion flip preserves HISTORICAL_PRE_FLIP_TREE.md
    closeout["winner_public_lb"]["public_lb_verified"]["score"] = 0.70
    closeout["submissions"][-1]["public_score"] = 0.70
    delivery = {"seal": fx["seal"], "closeout": closeout}
    for d in (fx["host_dir"], fx["run_dir"]):
        wjson(d / "FINAL_CLOSEOUT.json", closeout)
        wjson(d / "DELIVERY.json", delivery)

    r3 = ensure_shared_u_local_candidate(
        run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
        publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
    )
    assert r3["u_report"]["reprojection_kind"] == "conclusion_flip_host_settlement_only"
    assert r3["u_report"]["historical_pre_flip_tree_preserved"] is True and int(cnt.read_text()) == 1

    # Revoking tree blocks subsequent publish
    revoke_post_run_publication(pub_dir, target="tree", reason="bad_tree")
    r_rev = publish_candidate_to_run_dir(
        v2["candidate_dir"], run_dir=fx["run_dir"], handoff_dir=v2["meta_dir"],
        state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
    )
    assert r_rev["ok"] is False and r_rev["status"] == "revoked"


def test_v2_gen_lock_busy_and_pending_cancelled(tmp_path: Path) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-v2-lock")
    v2 = make_v2_launch_and_exit(fx)
    v2["gen_lock"].parent.mkdir(parents=True, exist_ok=True)
    with v2["gen_lock"].open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            busy = ensure_shared_u_local_candidate(
                run_id=fx["run_id"], candidate_dir=v2["candidate_dir"], gen_lock_path=v2["gen_lock"],
                state_root=fx["state_root"], launch_context=v2["launch_context"], exit_fact=v2["exit_fact"],
                non_blocking=True, publish_run_dir=fx["run_dir"], publish_handoff_dir=v2["meta_dir"],
            )
            assert busy["lock_busy"] is True and busy["status"] == "skipped_in_progress"
            assert busy["publish_result"]["error_code"] == "gen_lock_busy_timeout"
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
