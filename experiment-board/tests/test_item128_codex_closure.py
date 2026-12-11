"""Item #128 Codex review closure tests: 1 P0 + 8 P1 + 7 P2 regression coverage."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from board.launcher import LauncherManager, _compute_gen2_artifact_hash
from tests.test_launcher import _build_fixture_env


def test_p0_enveda_write_ban_fail_closed_in_board(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]
    # Add an Enveda R2 task contract with explicit write-ban
    env_dir = tmp_path / "gen2-tasks" / "enveda-r2"
    env_dir.mkdir(parents=True)
    (env_dir / "kaggle_contract.json").write_text(
        json.dumps(
            {
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "type": "type_c",
                "metric": "mrr25",
                "model": "gpt-6.2-astra",
                "auth_mode": "subscription",
                "pi_api": "openai-responses",
                "online_tools": ["web_search"],
                "seal_buffer_sec": 1800,
                "submission_deadline": "2027-01-14T23:59:00Z",
                "t0_dev_score": 0.588267,
                "platform_submissions_disabled": True,
                "online_submit_allowed": False,
                "platform_submissions_disabled_reason": "enveda-r2 offline only",
                "account_policy": {"accounts": {"lilac1996": "test"}, "selected_account": "lilac1996"},
                "gpu": {"min_free_gib": 60, "gpu_count": 1},
                "model_budget": {"subagent_model": "phanrouter-PR-O-6.2-sol", "subagent_max_cost_usd": "500"},
            }
        ),
        encoding="utf-8",
    )
    (env_dir / "platform_config.json").write_text(json.dumps({"allowed_accounts": ["lilac1996"]}), encoding="utf-8")
    (env_dir / "rules.md").write_text("# Enveda\nPlatform Submission Disabled\n", encoding="utf-8")

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    env_t = next(t for t in cat["targets"] if t["id"] == "kaggle:enveda-CASMI26-molecule-id-mass-spectra")
    assert env_t["defaults"]["enable_platform"] is False
    assert env_t["capabilities"]["platform_submissions_disabled"] is True
    assert env_t["startpoints"][0]["platform_submissions_disabled"] is True

    # Default (enable_platform=False) succeeds
    pf_ok, err_ok, code_ok = mgr.preflight(
        {"line": "kaggle", "target_id": env_t["id"]},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_ok == 200 and err_ok is None and pf_ok is not None
    assert pf_ok["launch_profile_preview"]["submission"]["enabled"] is False

    # Passing enable_platform=True MUST fail-closed with 400
    pf_bad, err_bad, code_bad = mgr.preflight(
        {"line": "kaggle", "target_id": env_t["id"], "overrides": {"enable_platform": True}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert pf_bad is None and code_bad == 400
    assert err_bad is not None and "platform_submissions_disabled_by_contract" in err_bad


def test_p1_1_p1_2_darvin_missing_seed_and_greenfield_no_hot_fallback(tmp_path: Path, monkeypatch) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    # P1-1: Darvin embodied target without predictions.json seed must be marked missing & fail-closed
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    a314 = next(t for t in cat["targets"] if t["id"] == "darvin:action314")
    assert a314["startpoints"][0]["has_valid_seed"] is False
    assert "缺少已验证起点" in a314["startpoints"][0]["label"]
    pf_a314, err_a314, code_a314 = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:action314"},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_a314 == 200 and pf_a314 is not None
    assert pf_a314["can_start"] is False
    assert any(c["id"] == "missing_startpoint" and c["status"] == "fail" for c in pf_a314["checks"])

    # P1-2: Greenfield when clean seed generator returns None MUST fail-closed (never silently fall back to hot T0)
    monkeypatch.setattr(mgr, "_ensure_kaggle_clean_seed", lambda *_a, **_k: None)
    pf_gf, err_gf, code_gf = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"start_mode": "greenfield"}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_gf == 200 and pf_gf is not None
    assert pf_gf["can_start"] is False
    assert any(c["id"] == "missing_clean_greenfield_seed" and c["status"] == "fail" for c in pf_gf["checks"])


def test_p1_3_p1_4_p1_6_p1_7_ppt_word_profiles_gateway_search_roles_dr_lock(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    # Add PPT sibling runner & secrets with distinct gateway-only vs search-only profiles
    ppt_dir = tmp_path / "darvin-rsi-ppt322-office-k3ds-gen2-20261207"
    ppt_dir.mkdir(parents=True)
    (ppt_dir / "darvin_gen2_runner.py").write_text("# fake ppt runner\n", encoding="utf-8")
    (ppt_dir / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.2"}), encoding="utf-8")
    (ppt_dir / "memory").mkdir(parents=True)
    (ppt_dir / "memory" / "INDEX.md").write_text("# PPT Tree\n", encoding="utf-8")
    secrets_dir = tmp_path / "rsi-secrets"
    (secrets_dir / "gw-only.env").write_text(
        "RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nRSI_MODEL_API_KEY=SK_GW_ONLY\n",
        encoding="utf-8",
    )
    (secrets_dir / "search-only.env").write_text(
        "TAVILY_API_KEY=TVLY_SEARCH_ONLY\n",
        encoding="utf-8",
    )

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ppt_t = next(t for t in cat["targets"] if t["id"] == "darvin:ppt322")
    gw_ids = {p["id"] for p in ppt_t["profiles"]["gateway_profiles"]}
    search_ids = {p["id"] for p in ppt_t["profiles"]["search_profiles"]}
    assert "gw-only" in gw_ids and "search-only" not in gw_ids
    assert "search-only" in search_ids and "gw-only" not in search_ids

    # P1-4: PPT passes independent subagent_gateway_env cleanly into launch_profile
    pf_ppt, err_ppt, code_ppt = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "overrides": {
                "gateway_profile": "gw-only",
                "subagent_gateway_profile": "rsi-lab-kaggle-provider",
                "search_profile": "search-only",
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_ppt == 200 and err_ppt is None and pf_ppt is not None
    lp = pf_ppt["launch_profile_preview"]
    assert lp["model_routing"]["subagent_gateway_env"] == str((secrets_dir / "rsi-lab-kaggle-provider.env").resolve())
    assert lp["target"]["expected_image_id"] == "sha256:office0002"
    # P1-7: alt_worker defaults to free Phanthy 8789 claude-opus-5-5
    assert lp["alt_worker"]["model"] == "claude-opus-5-5"
    assert lp["alt_worker"]["origin"] == "http://127.0.0.1:8789"
    assert lp["alt_worker"]["accepted_upstream_models"] == ["claude-opus-5-5"]

    # P1-4: Misusing gateway-only env as search_profile MUST fail closed
    pf_bad_s, _, code_bad_s = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "overrides": {"gateway_profile": "gw-only", "search_profile": "gw-only"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_bad_s == 200 and pf_bad_s is not None and pf_bad_s["can_start"] is False
    assert any(c["id"] == "search_profile_capability" and c["status"] == "fail" for c in pf_bad_s["checks"])

    # P1-4: Misusing search-only env as subagent_gateway_profile MUST fail closed
    pf_bad_sub, _, code_bad_sub = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "overrides": {"gateway_profile": "gw-only", "subagent_gateway_profile": "search-only"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_bad_sub == 200 and pf_bad_sub is not None and pf_bad_sub["can_start"] is False
    assert any(c["id"] == "subagent_gateway_profile_capability" and c["status"] == "fail" for c in pf_bad_sub["checks"])

    # P1-6: Non-chatgpt DR provider rejected fail-closed
    for bad_prov in ("both", "gemini"):
        pf_dr, err_dr, code_dr = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"dr_default_provider": bad_prov}},
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert pf_dr is None and code_dr == 400 and err_dr is not None

    # P1-7 extension: selectable claude-opus-5-5 & claude-fable-5-2 across Kaggle & Darvin, while rejecting unlisted models & masking when disabled
    for tid in ("kaggle:name-that-llm", "darvin:ppt322"):
        for chosen in ("claude-opus-5-5", "claude-fable-5-2"):
            pf_alt, err_alt, code_alt = mgr.preflight(
                {"line": tid.split(":", 1)[0], "target_id": tid, "overrides": {"alt_worker_model": chosen}},
                machines=fx["machines"],
                cockpit_available=True,
            )
            assert code_alt == 200 and err_alt is None and pf_alt is not None
            lp_alt = pf_alt["launch_profile_preview"]
            assert lp_alt["alt_worker"]["model"] == chosen
            assert lp_alt["alt_worker"]["accepted_upstream_models"] == [chosen]

    pf_off, err_off, code_off = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"alt_worker_enabled": False}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_off == 200 and err_off is None and pf_off is not None
    resolved_off = {p["key"] for p in pf_off["resolved_params"]}
    assert "alt_worker_model" not in resolved_off
    assert "alt_worker_max_calls" not in resolved_off

    for bad_alt in ("gpt-5", "agy-claude"):
        pf_bad_alt, err_bad_alt, code_bad_alt = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"alt_worker_model": bad_alt}},
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert pf_bad_alt is None and code_bad_alt == 400 and err_bad_alt is not None


def test_p1_5_word_champion_requires_sealed_run_and_host_receipt_and_sha_match(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    r3_run_id = "darvin-word-delivery-gen2-v011-20261207-r3"
    cid = "e-11112222333344445555666677778888"
    champ_dir = tmp_path / "gen2-host" / r3_run_id / "host" / "promoted" / cid
    (champ_dir / "service").mkdir(parents=True)
    (champ_dir / "DARVIN_DELIVERY.json").write_text(json.dumps({"id": cid}), encoding="utf-8")
    (champ_dir / "VALUES.yaml").write_text("v: 1\n", encoding="utf-8")
    (champ_dir / "service" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (champ_dir / "service" / "main.py").write_text("pass\n", encoding="utf-8")
    real_sha = _compute_gen2_artifact_hash(champ_dir)
    assert real_sha

    # Public receipt ONLY (no RUN.json, no host receipt) -> MUST BE IGNORED
    pub_dir = tmp_path / "disk4" / "darvin-rsi" / r3_run_id
    pub_dir.mkdir(parents=True)
    rec = {"refs": [cid], "seats": {cid: {"sha256": real_sha}}, "artifact_sha256s": {cid: real_sha}, "dev_score": 0.776786}
    (pub_dir / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec), encoding="utf-8")
    cat1 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    w1 = next(t for t in cat1["targets"] if t["id"] == "darvin:word_delivery")
    assert w1["defaults"]["startpoint_id"] == "word-default"

    # Unsealed RUN.json + Host receipt -> STILL IGNORED
    state_dir = tmp_path / "gen2-host" / r3_run_id
    (state_dir / "RUN.json").write_text(json.dumps({"run_id": r3_run_id, "phase": "research", "writer_exited_at": None}), encoding="utf-8")
    (state_dir / "host" / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps(rec), encoding="utf-8")
    cat2 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    w2 = next(t for t in cat2["targets"] if t["id"] == "darvin:word_delivery")
    assert w2["defaults"]["startpoint_id"] == "word-default"

    # Sealed RUN.json + matching Host receipt + matching SHA -> ACCEPTED, and profile embeds Word fields (P1-3)
    (state_dir / "RUN.json").write_text(json.dumps({"run_id": r3_run_id, "phase": "sealed", "writer_exited_at": 1796652210.0}), encoding="utf-8")
    cat3 = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    w3 = next(t for t in cat3["targets"] if t["id"] == "darvin:word_delivery")
    assert w3["defaults"]["startpoint_id"] == f"word-champ:{r3_run_id}:{cid[:14]}"
    pf_w, err_w, code_w = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_w == 200 and pf_w is not None
    lp_w = pf_w["launch_profile_preview"]
    assert lp_w["target"]["expected_image_id"] == "sha256:office0002"
    assert lp_w["startpoint"]["expected_candidate_sha256"] == real_sha
    assert lp_w["startpoint"]["startpoint_receipt_path"] == str((state_dir / "host" / "FINAL_SELECTION_RECEIPT.json").resolve())


def test_p1_8_ulocal_hook_strict_run_json_failure_no_stale_brief_and_brief_whitelist(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    # 1. _discover_readonly_briefs MUST reject work/ drafts and cross-competition bleed
    k_out = tmp_path / "disk4" / "rsi-competition-20261126"
    # Draft under work/ -> MUST BE REJECTED
    draft_dir = k_out / "gen2-ntl-draft-20261208" / "work"
    draft_dir.mkdir(parents=True)
    (draft_dir / "DEV_BRIEF_NEXT.md").write_text("# Draft for name-that-llm\n", encoding="utf-8")
    # Cross-competition brief (quantum run whose body mentions name-that-llm) -> MUST BE REJECTED for ntl
    q_dir = k_out / "gen2-quantum-r16b-20261208" / "u-local"
    q_dir.mkdir(parents=True)
    (q_dir / "DEV_BRIEF_NEXT.md").write_text("# Quantum brief mentioning name-that-llm\n", encoding="utf-8")
    (q_dir / "PUBLISH_META.json").write_text(
        json.dumps({"run_id": "gen2-quantum-r16b-20261208", "competition": "google-verifiable-quantum-circuit-compilation"}),
        encoding="utf-8",
    )
    # Valid published brief for ntl
    ok_dir = k_out / "gen2-ntl-r7-20261208" / "u-local"
    ok_dir.mkdir(parents=True)
    (ok_dir / "DEV_BRIEF_NEXT.md").write_text("# Valid NTL brief\n", encoding="utf-8")
    (ok_dir / "PUBLISH_META.json").write_text(
        json.dumps({"run_id": "gen2-ntl-r7-20261208", "competition": "name-that-llm"}),
        encoding="utf-8",
    )

    briefs = mgr._discover_readonly_briefs("name-that-llm", line="kaggle")
    labels = [b["source_label"] for b in briefs]
    assert "gen2-ntl-r7-20261208/u-local/DEV_BRIEF_NEXT.md" in labels
    assert not any("work/" in lb for lb in labels)
    assert not any("quantum" in lb for lb in labels)

    # 2. Post-run hook with MISSING RUN.json MUST NOT classify as 'completed'
    run_dir = k_out / "gen2-ntl-hooktest-missing"
    meta_dir = k_out / "gen2-ntl-hooktest-missing.meta" / "att-1"
    run_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    hook_src = mgr._build_post_run_hook_script(
        run_id="gen2-ntl-hooktest-missing",
        run_dir=run_dir,
        meta_dir=meta_dir,
        attempt_id="att-1",
        unit_name="rsi-launch-test.service",
        line="kaggle",
        target_id="kaggle:name-that-llm",
        target_slug="name-that-llm",
        target_name="name-that-llm",
        python_path=sys.executable,
        tree_path=None,
        tree_writeback_reserved=False,
        post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
    )
    hook_py = meta_dir / "post_run_hook.py"
    hook_py.write_text(hook_src, encoding="utf-8")
    env = {**os.environ, "SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"}
    res = subprocess.run([sys.executable, str(hook_py)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0
    rec = json.loads((meta_dir / "completion_event.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed"
    assert rec["u_local"]["attempted"] is False

    # 3. Post-run hook when U-Local FAILS MUST clear any stale published brief (never expose old brief)
    run_dir2 = k_out / "gen2-ntl-hooktest-fail"
    meta_dir2 = k_out / "gen2-ntl-hooktest-fail.meta" / "att-2"
    (run_dir2 / "u-local").mkdir(parents=True)
    meta_dir2.mkdir(parents=True)
    (run_dir2 / "u-local" / "DEV_BRIEF_NEXT.md").write_text("# STALE OLD BRIEF\n", encoding="utf-8")
    (run_dir2 / "DEV_BRIEF_NEXT.md").write_text("# STALE TOP BRIEF\n", encoding="utf-8")
    priv2 = tmp_path / "gen2-host" / "gen2-ntl-hooktest-fail"
    priv2.mkdir(parents=True)
    (priv2 / "RUN.json").write_text(
        json.dumps({"run_id": "gen2-ntl-hooktest-fail", "phase": "sealed", "writer_exited_at": 1796652210.0}),
        encoding="utf-8",
    )
    # Create a failing stub trajectory_ops.cli
    fake_tops = tmp_path / "fake-tops"
    (fake_tops / "trajectory_ops").mkdir(parents=True)
    (fake_tops / "trajectory_ops" / "__init__.py").write_text("", encoding="utf-8")
    (fake_tops / "trajectory_ops" / "cli.py").write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    mgr.trajectory_ops_dir = fake_tops
    hook_src2 = mgr._build_post_run_hook_script(
        run_id="gen2-ntl-hooktest-fail",
        run_dir=run_dir2,
        meta_dir=meta_dir2,
        attempt_id="att-2",
        unit_name="rsi-launch-test2.service",
        line="kaggle",
        target_id="kaggle:name-that-llm",
        target_slug="name-that-llm",
        target_name="name-that-llm",
        python_path=sys.executable,
        tree_path=None,
        tree_writeback_reserved=False,
        post_run={"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
    )
    hook_py2 = meta_dir2 / "post_run_hook.py"
    hook_py2.write_text(hook_src2, encoding="utf-8")
    res2 = subprocess.run([sys.executable, str(hook_py2)], env=env, capture_output=True, text=True, check=False)
    assert res2.returncode == 0
    rec2 = json.loads((meta_dir2 / "completion_event.json").read_text(encoding="utf-8"))
    assert rec2["status"] == "completed"
    assert rec2["u_local"]["status"] == "rc=2"
    assert not (run_dir2 / "u-local" / "DEV_BRIEF_NEXT.md").exists()
    assert not (run_dir2 / "DEV_BRIEF_NEXT.md").exists()


def test_p2_2_old_frozen_contract_empty_online_tools_defaults_l1_false(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path, online_tools=())
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    ntl = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl["defaults"]["l1_search_enabled"] is False
    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm"},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["launch_profile_preview"]["network_research"]["l1_search"]["enabled"] is False
