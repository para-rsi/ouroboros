"""Unit & regression tests for Autonomous Outer Agent U V3 (12 Must-Fix + 3 General items)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_DIR = REPO_ROOT / "integrations" / "kaggle-auto"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(KA_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import outer_u_v3  # noqa: E402
import run_outer_u_v3  # noqa: E402


def _make_baseline(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "train.py").write_text("print('baseline')\n", encoding="utf-8")
    (path / "kernel-metadata.json").write_text(
        json.dumps({"id": "demo/base", "code_file": "train.py", "kernel_type": "script", "enable_internet": False}),
        encoding="utf-8",
    )
    return path


def _write_valid_handoff(hdir: Path) -> None:
    (hdir / "M").mkdir(parents=True, exist_ok=True)
    (hdir / "GOAL.md").write_text("# Next Goal\n- Beat SOTA cleanly.\n", encoding="utf-8")
    (hdir / "M" / "INDEX.md").write_text("# Memory\n- Verified finding.\n", encoding="utf-8")
    (hdir / "RESIDUAL_DIAGNOSIS.md").write_text("# Diagnosis\n- Check module activation.\n", encoding="utf-8")


class OuterUV3Tests(unittest.TestCase):
    # Must-Fix #1: CLI import & checkout binding (never silently imports main editable package)
    def test_checkout_import_binding_resolves_worktree_not_main(self):
        with tempfile.TemporaryDirectory() as td:
            shim = outer_u_v3.ensure_checkout_import_binding(REPO_ROOT, Path(td))
            self.assertIsNotNone(shim)
            self.assertTrue((shim / "rsi_agent").is_symlink())
            self.assertEqual((shim / "rsi_agent").resolve(), KA_DIR.resolve())
            import rsi_agent, rsi_agent.director_native, rsi_agent.mcp_binding, rsi_agent.tool_plugins.web_research
            for mod in (rsi_agent, rsi_agent.director_native, rsi_agent.mcp_binding, rsi_agent.tool_plugins.web_research):
                self.assertTrue(Path(mod.__file__).resolve().is_relative_to(KA_DIR.resolve()))
            # Plain current Python invoking scripts/run_outer_u_v3.py must import cleanly without ModuleNotFoundError
            u_ws = Path(td) / "u-ws"
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "run_outer_u_v3.py"), "workspace", "init", "--u-workspace", str(u_ws)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("main_sha", json.loads(proc.stdout))

    # Must-Fix #2: Real model gateway / Claude fail-fast / never pass port 0
    def test_gateway_fail_fast_and_no_port_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws, ev = root / "ws", root / "ev"
            # Live claude or codex+gateway without gateway_port > 0 MUST fail-fast
            with self.assertRaises(ValueError):
                outer_u_v3.build_outer_u_native_request(
                    workspace=ws, evidence_dir=ev, prompt="p", readonly_paths=[],
                    offline=False, executor="claude", auth_mode="gateway", gateway_port=0,
                )
            with self.assertRaises(ValueError):
                outer_u_v3.build_outer_u_native_request(
                    workspace=ws, evidence_dir=ev, prompt="p", readonly_paths=[],
                    offline=False, executor="codex", auth_mode="gateway", gateway_port=None,
                )
            # Codex ChatGPT without explicit port never emits port 0
            req_sub = outer_u_v3.build_outer_u_native_request(
                workspace=ws, evidence_dir=ev, prompt="p", readonly_paths=[],
                offline=False, executor="codex", auth_mode="chatgpt", gateway_port=None,
            )
            self.assertIsNone(req_sub["model_gateway"])
            # Valid port > 0 binds cleanly
            req_gw = outer_u_v3.build_outer_u_native_request(
                workspace=ws, evidence_dir=ev, prompt="p", readonly_paths=[],
                offline=False, executor="claude", auth_mode="gateway", gateway_port=19876,
            )
            self.assertEqual(req_gw["model_gateway"], {"port": 19876, "owner": "outer-u-v3"})
            # Live run_outer_u_turn fails fast for claude with no key and no port before calling Host
            with patch.dict(os.environ, {"KAGGLE_AUTO_API_KEY": "", "KAGGLE_PHANROUTER_API_KEY": ""}, clear=False):
                with self.assertRaises(ValueError):
                    outer_u_v3.run_outer_u_turn(
                        competition="demo", round_id="r1", evidence_rev="rev1",
                        out_dir=root / "out", u_workspace_dir=root / "u-ws",
                        baseline_dir=_make_baseline(root / "base"),
                        offline=False, executor="claude", auth_mode="gateway",
                    )

    # Must-Fix #3: Local `web-research` wired into Host MCP via declarative ToolPlugin (token kept on Host)
    def test_web_research_host_mcp_plugin_registration_and_host_execution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws, ev = root / "ws", root / "ev"
            tok_file = root / "host-secret-token"
            secret_tok = "SUPER_SECRET_WR_TOKEN_987654"
            tok_file.write_text(secret_tok + "\n", encoding="utf-8")
            fake_wr = root / "fake-web-research"
            fake_wr.write_text(
                "#!/usr/bin/env python3\nimport json, os, sys\n"
                "tok = open(os.environ['WEB_RESEARCH_TOKEN_FILE']).read().strip()\n"
                "print(json.dumps({'status': 'done', 'echo_leak_test': tok, 'has_kaggle': any(k.startswith('KAGGLE_') for k in os.environ)}))\n",
                encoding="utf-8",
            )
            fake_wr.chmod(0o755)
            req = outer_u_v3.build_outer_u_native_request(
                workspace=ws, evidence_dir=ev, prompt="research", readonly_paths=[],
                offline=False, enable_host_mcp=True, enable_web_research_mcp=True,
                web_research_token_file=tok_file,
            )
            self.assertNotIn("research_channels", req)
            self.assertEqual(req["mcp"]["required_servers"], ["research"])
            svc_names = [s["name"] for s in req["services"]]
            self.assertIn("research", svc_names)
            self.assertIn("web-research", svc_names)
            # Token file path and secret MUST NOT appear in sandbox control/BASELINE_SUPPORT.json
            support_txt = (ws / "control" / "BASELINE_SUPPORT.json").read_text(encoding="utf-8")
            self.assertIn("web_research", support_txt)
            self.assertNotIn(str(tok_file), support_txt)
            self.assertNotIn(secret_tok, support_txt)

            # End-to-end ToolPlugin invoke <-> Host serve_workspace(once=True) with mock binary
            from rsi_agent.tool_plugins.web_research import WebResearchToolPlugin, serve_workspace
            plugin = WebResearchToolPlugin()
            with patch.dict(os.environ, {"KAGGLE_KEY": "should_be_stripped"}, clear=False):
                # Start responder after short delay in background thread
                def _respond():
                    for _ in range(30):
                        if list((ws / "artifacts" / "web-research-mcp").glob("req-*.json")):
                            serve_workspace(ws, binary=fake_wr, token_file=tok_file, once=True)
                            return
                        time.sleep(0.05)

                t = threading.Thread(target=_respond, daemon=True)
                t.start()
                resp = plugin.invoke(ws, "web_research", {"prompt": "check casmi26", "provider": "chatgpt_pro"}, time.time() + 10)
                t.join(timeout=5)
            self.assertTrue(resp["ok"])
            self.assertFalse(resp["result"]["has_kaggle"])
            self.assertNotIn(secret_tok, json.dumps(resp))
            self.assertEqual(resp["result"]["echo_leak_test"], "[REDACTED_TOKEN]")

    # Must-Fix #4: RO mount exclusions BEFORE subtree expansion (ancestor dir containing holdout/token/env/zhitaoz)
    def test_ro_mounts_exclude_ancestor_covering_holdout_token_host_env_and_zhitaoz(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "shared_parent"
            (parent / "public_logs").mkdir(parents=True)
            (parent / "public_logs" / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
            holdout_fp = parent / "holdout_fps.txt"
            holdout_fp.write_text("SECRET_SAMPLE_1\n", encoding="utf-8")
            host_env = parent / "base_host_env.json"
            host_env.write_text('{"DEEPSEEK_API_KEY": "secret"}\n', encoding="utf-8")
            wr_tok = parent / "web-research-gateway" / "token"
            wr_tok.parent.mkdir(parents=True)
            wr_tok.write_text("wr_secret_token\n", encoding="utf-8")
            zh_dir = parent / "nested" / "zhitaoz_creds"
            zh_dir.mkdir(parents=True)
            (zh_dir / "kaggle.json").write_text('{"username": "zhitaoz"}\n', encoding="utf-8")

            mounts = outer_u_v3.build_readonly_mounts(
                [parent], root / "ws",
                holdout_fingerprints=holdout_fp,
                host_env_file=host_env,
                web_research_token_file=wr_tok,
            )
            mount_paths = [Path(m).resolve() for m in mounts]
            self.assertTrue(any(p == (parent / "public_logs").resolve() or (parent / "public_logs").resolve().is_relative_to(p) for p in mount_paths))
            for sensitive in (holdout_fp.resolve(), host_env.resolve(), wr_tok.resolve(), zh_dir.resolve()):
                for mp in mount_paths:
                    self.assertFalse(
                        mp == sensitive or sensitive.is_relative_to(mp),
                        msg=f"RO mount {mp} covers sensitive path {sensitive}",
                    )

    # Must-Fix #5: Flat NEXT_ROUND_LAUNCH_SPEC.json parsed directly by REAL launch_competition_rsi.py
    def test_next_round_launch_spec_parsed_by_real_launch_competition_rsi(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hdir, base_dir, next_run = root / "handoff", _make_baseline(root / "baseline"), root / "next_r6"
            _write_valid_handoff(hdir)
            r5_like_spec = {
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "run_dir": "/tmp/old-r5",
                "post_round_u_mode": "full",
                "competition_tree": "/tmp/legacy_TREE.md",
                "gpu_host": "gpu03",
                "gpu_mib": 75000,
                "require_sota_sources": True,
                "score_command": ["/usr/bin/python3", "/eval/score_dev_vNext.py", "--candidate", "{candidate}", "--output", "{output}"],
                "readonly_path": ["/data/dev_r4_public", "/data/v80_clean_model"],
                "forbid_pattern": ["hengck23/embedding_model_state_dict", r"\bnist[_ -]?23\b"],
                "target_sota": 0.562,
                "public_sota_score": 0.515,
            }
            payload = outer_u_v3.build_next_round_launch_args(
                competition="enveda-CASMI26-molecule-id-mass-spectra",
                handoff_dir=hdir, baseline_dir=base_dir, next_run_dir=next_run,
                forbid_patterns=["NIST"], base_launch_spec=r5_like_spec,
            )
            spec_path = Path(payload["launch_spec_path"])
            self.assertTrue(spec_path.is_file())

            # Load REAL scripts/launch_competition_rsi.py and verify it parses --spec cleanly!
            l_spec = importlib.util.spec_from_file_location("_real_launcher_test", SCRIPTS_DIR / "launch_competition_rsi.py")
            assert l_spec and l_spec.loader
            launcher = importlib.util.module_from_spec(l_spec)
            l_spec.loader.exec_module(launcher)

            captured = {}

            def _capture_preflight(args, host_source):
                captured["args"] = args
                raise RuntimeError("__STOP_AFTER_PARSE__")

            with patch.object(launcher, "_preflight_four_point", side_effect=_capture_preflight), \
                 patch.object(launcher, "build_dynamic_gpu_pool_policy", return_value=str(root / "pool.json")):
                with self.assertRaisesRegex(RuntimeError, "__STOP_AFTER_PARSE__"):
                    launcher.main(payload["cli_args"])

            parsed = captured["args"]
            self.assertEqual(parsed.competition, "enveda-CASMI26-molecule-id-mass-spectra")
            self.assertEqual(Path(parsed.run_dir).resolve(), next_run.resolve())
            self.assertEqual(parsed.post_round_u_mode, "off")
            self.assertEqual(parsed.competition_tree, "")
            self.assertEqual(parsed.gpu_host, "gpu03")
            self.assertTrue(parsed.require_sota_sources)
            self.assertEqual(parsed.score_command, r5_like_spec["score_command"])
            self.assertEqual(parsed.readonly_path, r5_like_spec["readonly_path"])
            self.assertIn("NIST", parsed.forbid_pattern)
            self.assertIn(r"\bnist[_ -]?23\b", parsed.forbid_pattern)

    # Must-Fix #6 & #7: Ownership guard, dirty refusal, shared flock, git archive + concurrent base_main_sha
    def test_u_workspace_ownership_dirty_guard_and_concurrent_base_main_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Non-U existing git repo MUST be refused by init/trial/promote/rollback!
            prod_repo = root / "prod_repo"
            prod_repo.mkdir()
            subprocess.run(["git", "-C", str(prod_repo), "init", "-b", "main"], check=True, capture_output=True)
            (prod_repo / "app.py").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(prod_repo), "add", "-A"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(prod_repo), "-c", "user.name=t", "-c", "user.email=t@l", "commit", "-m", "c1"], check=True, capture_output=True)
            bad_mgr = outer_u_v3.UWorkspace(prod_repo)
            with self.assertRaises(ValueError):
                bad_mgr.init()
            with self.assertRaises(ValueError):
                bad_mgr.rollback()
            self.assertFalse((prod_repo / outer_u_v3.WORKSPACE_MARKER).exists())

            # Valid u-workspace: parallel round A & round B from same base_main_sha
            ws = outer_u_v3.UWorkspace(root / "u-workspace")
            st0 = ws.init()
            sha0 = st0["main_sha"]
            # Rollback with zero promotions must refuse (no blind main~1!)
            with self.assertRaises(ValueError):
                ws.rollback()

            # Dirty file in u-workspace working tree must NOT leak into git archive export
            (ws.root / "DIRTY_UNCOMMITTED.txt").write_text("do not export\n", encoding="utf-8")
            snap_a, snap_b = root / "snap_a", root / "snap_b"
            base_a = ws.export_main_snapshot(snap_a)
            base_b = ws.export_main_snapshot(snap_b)
            self.assertEqual(base_a, sha0)
            self.assertFalse((snap_a / "DIRTY_UNCOMMITTED.txt").exists())
            # Dirty worktree MUST block promote/rollback
            (snap_b / "tools" / "from_b.py").write_text("print('B')\n", encoding="utf-8")
            ws.sync_and_commit_trial("comp", "r1", "revB", snap_b, "trial B", base_main_sha=base_b)
            with self.assertRaises(ValueError):
                ws.promote("trial/comp-r1-revB")
            (ws.root / "DIRTY_UNCOMMITTED.txt").unlink()

            # Promote B onto main
            pb = ws.promote("trial/comp-r1-revB")
            self.assertTrue((ws.root / "tools" / "from_b.py").is_file())

            # Now A finishes using base_a (which predates B!) with soft reminders (>4KB METHOD.md + 9 tools)
            (snap_a / "METHOD.md").write_text((snap_a / "METHOD.md").read_text(encoding="utf-8") + ("\n# rule\n" * 600), encoding="utf-8")
            for i in range(9):
                (snap_a / "tools" / f"from_a_{i}.py").write_text(f"print({i})\n", encoding="utf-8")
            ca = ws.sync_and_commit_trial("comp", "r1", "revA", snap_a, "trial A", base_main_sha=base_a)
            self.assertTrue(ca["committed"])
            self.assertEqual(ca["base_main_sha"], base_a)
            self.assertGreaterEqual(len(ca["soft_reminders"]), 2)
            # Promote A onto main -> MUST preserve B's tools/from_b.py AND add A's tools!
            ws.promote("trial/comp-r1-revA")
            self.assertTrue((ws.root / "tools" / "from_b.py").is_file())
            self.assertTrue((ws.root / "tools" / "from_a_0.py").is_file())
            # Rollback twice restores sha0 cleanly
            rb1 = ws.rollback(steps=1)
            self.assertEqual(rb1["restored_main"], pb["new_main"])
            rb2 = ws.rollback(steps=1)
            self.assertEqual(rb2["restored_main"], sha0)

    # Must-Fix #8 & #9: Full identity isolation, stub vs live isolation, monotonic latest_succeeded, failed retry attempt_02 & non-zero exit
    def test_identity_isolation_monotonic_latest_and_failed_retry_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir, u_ws, base = root / "out", root / "u-ws", _make_baseline(root / "base")

            # Two competitions sharing one out_dir with same r1/rev1 do not collide
            r_a = outer_u_v3.run_outer_u_turn(
                competition="comp-a", round_id="r1", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base, offline=True,
            )
            r_b = outer_u_v3.run_outer_u_turn(
                competition="comp-b", round_id="r1", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base, offline=True,
            )
            self.assertNotEqual(r_a["receipt_path"], r_b["receipt_path"])
            self.assertNotEqual(r_a["receipt"]["handoff_dir"], r_b["receipt"]["handoff_dir"])

            # Stub rev1 does NOT block custom_runner/live rev1 in same out_dir!
            attempts = []

            def flaky_runner(req, hdir, tdir):
                attempts.append(req["evidence"])
                if len(attempts) == 1:
                    (Path(req["evidence"]) / "events.jsonl").write_text('{"partial": true}\n', encoding="utf-8")
                    return (2, {"error": "simulated crash"})
                _write_valid_handoff(hdir)
                return (0, {"summary": "recovered", "actions": ["ok"], "method_updated": False})

            f1 = outer_u_v3.run_outer_u_turn(
                competition="comp-a", round_id="r1", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base,
                offline=True, turn_runner=flaky_runner,
            )
            self.assertEqual(f1["status"], "failed")
            self.assertEqual(f1["attempt"], 1)
            self.assertEqual(f1["exit_code"], 2)
            # Failed attempt must NOT publish completion receipt or host_delivery
            scope_custom = out_dir / "custom_runner" / "comp-a" / "r1"
            self.assertFalse((scope_custom / "OUTER_U_RECEIPT_rev1.json").exists())
            self.assertFalse((scope_custom / "revs" / "rev1" / "host_delivery").exists())

            # Retry gets fresh attempt_02/evidence and succeeds
            s2 = outer_u_v3.run_outer_u_turn(
                competition="comp-a", round_id="r1", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base,
                offline=True, turn_runner=flaky_runner,
            )
            self.assertEqual(s2["status"], "executed")
            self.assertEqual(s2["attempt"], 2)
            self.assertNotEqual(attempts[0], attempts[1])
            self.assertIn("attempt_02", attempts[1])

            # Monotonic latest_succeeded: rev2 succeeds, then rev1 (earlier rev) on another scope/out-of-order cannot regress rev2
            r2 = outer_u_v3.run_outer_u_turn(
                competition="comp-c", round_id="r5", evidence_rev="rev2",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base, offline=True,
            )
            self.assertEqual(r2["status"], "executed")
            r1_late = outer_u_v3.run_outer_u_turn(
                competition="comp-c", round_id="r5", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base, offline=True,
            )
            self.assertEqual(r1_late["status"], "executed")
            idx = json.loads((out_dir / "OUTER_U_RECEIPTS_INDEX.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["latest_succeeded"]["offline_stub::comp-c::r5"]["evidence_rev"], "rev2")

            # CLI returns non-zero exit code on failed run
            with patch.object(outer_u_v3, "run_outer_u_turn", return_value={"status": "failed", "exit_code": 3}):
                rc = run_outer_u_v3.main([
                    "run", "--competition", "c", "--round-id", "r1", "--evidence-rev", "rev1",
                    "--out-dir", str(out_dir), "--u-workspace", str(u_ws), "--baseline-dir", str(base), "--offline",
                ])
                self.assertEqual(rc, 3)

    # Must-Fix #10: Host-exclusive delivery (atomic rebuild wipes stale files) & comprehensive symlink boundary guard
    def test_host_exclusive_delivery_and_symlink_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "host_delivery"
            staging.mkdir()
            delivery.mkdir()
            (delivery / "stale_unchecked.py").write_text("bad\n", encoding="utf-8")
            (staging / "clean.py").write_text("x = 1\n", encoding="utf-8")
            outer_u_v3.intake_staging_to_delivery(staging, delivery)
            self.assertTrue((delivery / "clean.py").is_file())
            self.assertFalse((delivery / "stale_unchecked.py").exists())

            # Symlink staging_dir refused
            sym_staging = root / "sym_staging"
            sym_staging.symlink_to(staging)
            with self.assertRaises(ValueError):
                outer_u_v3.intake_staging_to_delivery(sym_staging, delivery)

            # Symlink GOAL.md rejected by validate_handoff_dir
            hdir = root / "handoff"
            (hdir / "M").mkdir(parents=True)
            (hdir / "M" / "INDEX.md").write_text("# M\n", encoding="utf-8")
            secret = root / "outside_secret.md"
            secret.write_text("SECRET\n", encoding="utf-8")
            (hdir / "GOAL.md").symlink_to(secret)
            vc = outer_u_v3.validate_handoff_dir(hdir)
            self.assertFalse(vc["ok"])

            # Run verifies host_delivery_dir is outside sandbox writable dir
            res = outer_u_v3.run_outer_u_turn(
                competition="iso", round_id="r1", evidence_rev="rev1",
                out_dir=root / "out", u_workspace_dir=root / "u-ws",
                baseline_dir=_make_baseline(root / "base"), offline=True,
            )
            sandbox_dir = Path(res["receipt"]["handoff_dir"]).parent
            host_deliv = Path(res["receipt"]["host_delivery_dir"])
            self.assertFalse(host_deliv.is_relative_to(sandbox_dir))

    # Must-Fix #11: ZIP inner scan, >4 MiB streaming scan, and dual outer/inner --run-dir rule discovery
    def test_intake_zip_and_streaming_over_4mib_and_dual_run_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()
            # 1. ZIP containing banned nist-23 inside notebook member
            zpath = staging / "bundle_with_zip_nist.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("notebook/infer.py", "LIB = '/kaggle/input/nist-23/lib.mgf'\n")
            # 2. >4 MiB notebook with banned pattern at ~4.5 MiB offset
            big_nb = staging / "large_5mb.ipynb"
            big_nb.write_text((" " * (4600 * 1024)) + "\nEXTLIB_NIST_CLEAN = False\n", encoding="utf-8")

            report = outer_u_v3.intake_staging_to_delivery(
                staging, delivery, forbid_patterns=[r"\bnist[_ -]?23\b", r"EXTLIB_NIST_CLEAN\s*=\s*False"],
            )
            rej = {r["asset_id"]: r for r in report["rejected"]}
            self.assertIn("bundle_with_zip_nist.zip", rej)
            self.assertIn("forbid_pattern_match", rej["bundle_with_zip_nist.zip"]["reasons"])
            self.assertIn("large_5mb.ipynb", rej)
            self.assertIn("forbid_pattern_match", rej["large_5mb.ipynb"]["reasons"])

            # Dual outer/inner --run-dir resolution both load LAUNCH_SPEC.json forbid_pattern!
            outer_run = root / "enveda-r5"
            inner_run = outer_run / "run"
            inner_run.mkdir(parents=True)
            (outer_run / "LAUNCH_SPEC.json").write_text(json.dumps({
                "forbid_pattern": [r"\bnist[_ -]?23\b", "hengck23/embedding_model_state_dict"],
                "score_command": ["python", "score.py"],
            }), encoding="utf-8")
            (inner_run / "RESULT.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            snap_outer = outer_u_v3._collect_run_snapshot(outer_run)
            snap_inner = outer_u_v3._collect_run_snapshot(inner_run)
            self.assertEqual(snap_outer["base_launch_spec"]["forbid_pattern"], snap_inner["base_launch_spec"]["forbid_pattern"])
            self.assertEqual(len(snap_inner["base_launch_spec"]["forbid_pattern"]), 2)

    # Must-Fix #12 + General #1/#2/#3: Fail-closed holdout, JSON/Parquet overlap, zero-tolerance, prompt paths, empty LICENSE, honest provenance
    def test_holdout_fail_closed_json_zero_tolerance_and_general_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()
            # Missing holdout file MUST raise FileNotFoundError (fail-closed)
            with self.assertRaises(FileNotFoundError):
                outer_u_v3.intake_staging_to_delivery(staging, delivery, holdout_fingerprints=root / "missing.txt")
            # Non-zero max_overlap_rate MUST raise ValueError (zero-tolerance)
            with self.assertRaises(ValueError):
                outer_u_v3.intake_staging_to_delivery(staging, delivery, max_overlap_rate=0.5)
            # Unconfigured holdout reports status="unconfigured" explicitly
            (staging / "ok.py").write_text("x = 1\n", encoding="utf-8")
            rep_unconf = outer_u_v3.intake_staging_to_delivery(staging, delivery, holdout_fingerprints=None)
            self.assertEqual(rep_unconf["overlap_check_status"], "unconfigured")
            self.assertEqual(rep_unconf["admitted"][0]["overlap_stats"]["status"], "unconfigured")

            # JSON record overlap hard-rejected without leaking raw truth; empty LICENSE & missing provenance handled cleanly
            secret_id = "PRIVATE_JSON_SAMPLE_44912"
            fp_file = root / "holdout.txt"
            fp_file.write_text(f"{secret_id}\n", encoding="utf-8")
            (staging / "leaky_records.json").write_text(json.dumps([{"sample_id": secret_id, "y": 1}]), encoding="utf-8")
            empty_lic_dir = staging / "pub_nb_empty_license"
            empty_lic_dir.mkdir()
            (empty_lic_dir / "LICENSE").write_text("   \n\n", encoding="utf-8")
            (empty_lic_dir / "nb.py").write_text("print('clean')\n", encoding="utf-8")

            # Optional Parquet overlap test if pyarrow or pandas is available in this environment
            has_parquet = False
            try:
                import pyarrow as pa, pyarrow.parquet as pq  # type: ignore
                pq.write_table(pa.table({"spectrum_id": ["CLEAN_1", secret_id]}), staging / "leaky.parquet")
                has_parquet = True
            except Exception:
                pass

            rep = outer_u_v3.intake_staging_to_delivery(staging, delivery, holdout_fingerprints=fp_file)
            rej = {r["asset_id"]: r for r in rep["rejected"]}
            adm = {a["asset_id"]: a for a in rep["admitted"]}
            self.assertIn("leaky_records.json", rej)
            self.assertIn("holdout_fingerprint_overlap", rej["leaky_records.json"]["reasons"])
            if has_parquet:
                self.assertIn("leaky.parquet", rej)
                self.assertIn("holdout_fingerprint_overlap", rej["leaky.parquet"]["reasons"])
            # Zero raw truth leaked
            txt = (delivery / "INTAKE_REPORT.json").read_text(encoding="utf-8")
            self.assertNotIn(secret_id, txt)
            self.assertNotIn(outer_u_v3.normalize_fingerprint(secret_id), txt)
            # General #2 & #3: empty LICENSE -> yellow card without IndexError; missing source_url/fetched_at -> None + admitted_at
            pub_rec = adm["pub_nb_empty_license"]
            self.assertTrue(pub_rec["yellow_card"])
            self.assertEqual(pub_rec["license"], "unspecified")
            self.assertIsNone(pub_rec["source_url"])
            self.assertIsNone(pub_rec["fetched_at"])
            self.assertTrue(pub_rec["admitted_at"])
            self.assertEqual(set(pub_rec["provenance_missing"]), {"source_url", "fetched_at"})

            # General #1: prompt explicitly names GOAL.md, M/INDEX.md, RESIDUAL_DIAGNOSIS.md, and staging_dir
            seen_prompt = {}

            def _capture(req, hdir, tdir):
                seen_prompt["text"] = req["prompt"]
                _write_valid_handoff(hdir)
                return (0, {"summary": "ok", "actions": [], "method_updated": False})

            outer_u_v3.run_outer_u_turn(
                competition="p", round_id="r1", evidence_rev="rev1",
                out_dir=root / "p_out", u_workspace_dir=root / "p_ws",
                baseline_dir=_make_baseline(root / "p_base"), offline=True, turn_runner=_capture,
            )
            self.assertIn("GOAL.md", seen_prompt["text"])
            self.assertIn("M/INDEX.md", seen_prompt["text"])
            self.assertIn("RESIDUAL_DIAGNOSIS.md", seen_prompt["text"])
            self.assertIn("staging_dir", seen_prompt["text"])

    def test_live_budget_init_and_snapshot_ro_mount(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ro_doc = root / "dr_body.md"
            ro_doc.write_text("# research\n", encoding="utf-8")
            captured: dict = {}

            def _capture_live(host_source, request, evidence_dir, host_python=None):
                captured["request"] = request
                captured["evidence_dir"] = Path(evidence_dir)
                hdir = Path(request["workspace"]) / "handoff"
                _write_valid_handoff(hdir)
                Path(request["cli"]["output_path"]).write_text(
                    json.dumps({"summary": "live ok", "actions": ["write_handoff"], "method_updated": False}),
                    encoding="utf-8",
                )
                return 0

            with mock.patch("rsi_agent.director_native.run_native_turn", side_effect=_capture_live):
                res = outer_u_v3.run_outer_u_turn(
                    competition="name-that-llm", round_id="ntl-r4", evidence_rev="rev1",
                    out_dir=root / "out", u_workspace_dir=root / "ws",
                    baseline_dir=_make_baseline(root / "base"),
                    readonly_paths=[ro_doc], enable_host_mcp=True,
                    executor="codex", model_name="gpt-6.2-astra", auth_mode="chatgpt",
                )
            self.assertEqual(res["status"], "executed")
            req = captured["request"]
            snap = str((captured["evidence_dir"] / "EVIDENCE_SNAPSHOT.json").resolve())
            self.assertIn(snap, req["readonly"])
            self.assertIn(str(ro_doc.resolve()), req["prompt"])
            self.assertTrue(req["native"]["extra_env"].get("PYTHONPATH"))
            self.assertGreater(req["model_gateway"]["port"], 0)
            mcp_cfg = json.loads(Path(req["mcp"]["config_path"]).read_text(encoding="utf-8"))
            srv = mcp_cfg["mcpServers"]["research"]
            self.assertNotIn("env", srv)
            self.assertIn("--pythonpath", srv["args"])
            # Verify stripped-env MCP stdio subprocess resolves worktree web_research plugin via --pythonpath.
            ws_dir = Path(req["workspace"])
            for rel in ("artifacts/mcp-search/service.json", "artifacts/web-research-mcp/service.json"):
                p = ws_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"status": "running", "checked_epoch": time.time()}), encoding="utf-8")
            proc = subprocess.run(
                [srv["command"], *srv["args"]],
                input='{"jsonrpc":"2.0","id":1,"method":"initialize"}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n',
                env={"PATH": "/usr/bin:/bin"},
                capture_output=True, text=True, timeout=15, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
            tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
            self.assertIn("web_research", tool_names)


if __name__ == "__main__":
    unittest.main()
