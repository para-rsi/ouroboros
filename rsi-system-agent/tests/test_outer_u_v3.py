"""Unit & regression tests for Autonomous Outer Agent U V3 (12 Must-Fix + 3 General items)."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import string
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

# Live-mode turns probe `web-research status`; unit tests must never reach the real Host gateway (127.0.0.1:18795).
_REAL_QUOTA_PROBE = outer_u_v3._probe_web_research_quota
_FAKE_QUOTA = "ChatGPT 剩余 7/10；Gemini 剩余 18/20"
_QUOTA_PROBE_PATCH = patch.object(outer_u_v3, "_probe_web_research_quota", return_value=_FAKE_QUOTA)


def setUpModule() -> None:
    _QUOTA_PROBE_PATCH.start()


def tearDownModule() -> None:
    _QUOTA_PROBE_PATCH.stop()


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
            # V3.1 Q2/Q7: Host MCP on by default, quota + pre-fed reports surfaced in the contract, 60 turns / 45 min.
            rc = res["receipt"]
            self.assertIn(_FAKE_QUOTA, req["prompt"])
            self.assertEqual((rc["research_channels"]["host_mcp"], rc["research_channels"]["web_research"]), ("enabled", True))
            self.assertEqual(rc["layer3_quota"], _FAKE_QUOTA)
            self.assertIn("dr_body.md", rc["prefed_reports"])
            self.assertEqual(req["cli"]["max_turns"], 60)
            self.assertAlmostEqual(req["deadline_epoch"] - time.time(), 2700.0, delta=120)
            self.assertTrue(Path(rc["tree_snapshot_path"]).is_file())
            self.assertIsNone(rc["competition_tree_out"])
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


def _staging_runner(assets: dict[str, str]):
    def _run(req, hdir, tdir):
        _write_valid_handoff(hdir)
        for rel, txt in assets.items():
            p = hdir / "staging" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        return (0, {"summary": "ok", "actions": ["write_handoff"], "method_updated": False})
    return _run


_FAKE_WR_SRC = """#!{py}
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
mode = json.load(open(os.path.join(here, "mode.json")))
with open(os.path.join(here, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps({{"argv": sys.argv[1:], "kaggle": sorted(k for k in os.environ if k.upper().startswith("KAGGLE_"))}}) + "\\n")
time.sleep(float(mode.get("sleep") or 0))
out = mode.get("stdout", "")
sys.stdout.write(out if isinstance(out, str) else json.dumps(out))
sys.exit(int(mode.get("rc", 0)))
"""


def _make_fake_web_research(root: Path):
    """Mode-driven stand-in for the Host `web-research` CLI: logs argv + leaked KAGGLE_* names, never touches a network."""
    root.mkdir(parents=True, exist_ok=True)
    binary = root / "web-research"
    binary.write_text(_FAKE_WR_SRC.format(py=sys.executable), encoding="utf-8")
    binary.chmod(0o755)
    calls_p = root / "calls.jsonl"

    def set_mode(**mode) -> None:
        (root / "mode.json").write_text(json.dumps(mode), encoding="utf-8")

    def calls() -> list[dict]:
        return [json.loads(ln) for ln in calls_p.read_text(encoding="utf-8").splitlines()] if calls_p.is_file() else []

    set_mode()
    return binary, set_mode, calls


class OuterUV31Tests(unittest.TestCase):
    """V3.1 boss decisions Q1-Q7: merged tree, Host MCP default + degrade, host_delivery RO + next_baseline, 45 min / 60 turns."""

    CONTRACT_FIELDS = {
        "run_mode", "competition", "round_id", "evidence_rev", "attempt_num", "budget_limit_display",
        "goal_path", "goal_max_bytes", "m_index_path", "m_dir", "m_total_max_bytes", "residual_diagnosis_path",
        "residual_soft_kb", "staging_dir", "forbid_patterns_display", "yellow_card_tag", "handoff_dir", "trial_method_dir",
        "trial_branch", "base_main_sha", "prefed_reports_display", "layer3_quota_display", "research_channels_block",
        "soft_reminders_block", "snapshot_path", "prior_tree_path", "readonly_inputs_block",
    }
    LIVE_CHANNELS = {"offline": False, "public_hosts": ["arxiv.org"], "web_search": "live", "host_mcp": "enabled",
                     "mcp_degraded_reason": None, "web_research": True}

    def _render(self, root: Path, **over) -> str:
        kw = dict(
            run_mode="live", competition="demo-comp", round_id="r7", evidence_rev="rev3", attempt_num=1,
            max_turns=outer_u_v3.DEFAULT_MAX_TURNS, timeout_seconds=outer_u_v3.DEFAULT_TURN_TIMEOUT_SEC,
            deadline_epoch=1_800_000_000.0, handoff_dir=root / "handoff", staging_dir=root / "handoff" / "staging",
            trial_dir=root / "trial", trial_branch="trial/demo", base_main_sha="0123456789abcdef0123",
            forbid_patterns=[r"\bnist[_ -]?23\b", "a{2}b"], channels=self.LIVE_CHANNELS, layer3_quota=_FAKE_QUOTA,
            prefed_reports="无", soft_reminders=[], snapshot_path=root / "snap.json", prior_tree=None, readonly_inputs=[],
        )
        kw.update(over)
        return outer_u_v3._render_contract_and_trigger(**kw)

    # Q1-Q7 seed + immutable contract: <= 3500 B seed, every placeholder supplied, no stray braces
    def test_seed_method_budget_and_contract_render(self):
        seed = outer_u_v3._STARTER_METHOD_MD
        self.assertLessEqual(len(seed.encode("utf-8")), 3500)
        for kw in ("RESIDUAL_DIAGNOSIS.md", "next_baseline", "staging_dir", "web_research", "changelog.md", "promote", "archive/"):
            self.assertIn(kw, seed)
        fields = {f for _, f, _, _ in string.Formatter().parse(outer_u_v3._CONTRACT_AND_TRIGGER_TEMPLATE) if f}
        self.assertEqual(fields, self.CONTRACT_FIELDS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = self._render(root)
            self.assertNotRegex(out, r"\{[a-z_]+\}")
            self.assertIn("以本节为准", out.splitlines()[0])
            self.assertIn("本轮由宿主机墙钟限时 `45` 分钟（配置上限字段 `60` 仅作 claude 通道对齐参考），截止 `2027-01-15T08:00:00Z`", out)
            self.assertNotIn("上限 `60` turns", out)
            self.assertIn("软上限约 `20 KB`", out)
            self.assertIn("`a{2}b`", out)
            self.assertIn("Host 独占持有", out)
            self.assertIn(_FAKE_QUOTA, out)
            self.assertIn("Host MCP 层 1/2：已启用", out)
            self.assertIn("无（首轮或未提供", out)
            self.assertIn(str(root / "handoff" / "staging" / "next_baseline"), out)
            prior = root / "TREE.md"
            prior.write_text("# t\n", encoding="utf-8")
            out2 = self._render(root, prior_tree=prior, readonly_inputs=[root], soft_reminders=["METHOD.md is 5000 B"],
                                forbid_patterns=[], max_turns=12, timeout_seconds=600, executor="claude")
            self.assertIn(f"`{prior.resolve()}`（只读", out2)
            self.assertIn(f"  - `{root.resolve()}`", out2)
            self.assertIn("  - METHOD.md is 5000 B", out2)
            self.assertIn("无（本场未配置）", out2)
            self.assertIn("上限 `12` turns / `10` 分钟，截止 `2027-01-15T08:00:00Z`", out2)

    # Q2/Q7 CLI defaults: Host MCP on, 2700 s / 60 turns; `--no-host-mcp` and overrides flow through
    def test_cli_defaults_overrides_and_request_budget(self):
        calls: list[dict] = []

        def _fake_turn(**kw):
            calls.append(kw)
            return {"status": "executed"}

        base = ["run", "--competition", "c", "--round-id", "r1", "--evidence-rev", "rev1", "--out-dir", "/nonexistent/out",
                "--u-workspace", "/nonexistent/ws", "--baseline-dir", "/nonexistent/base"]
        with patch.object(outer_u_v3, "run_outer_u_turn", side_effect=_fake_turn), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_outer_u_v3.main(base), 0)
            self.assertEqual(run_outer_u_v3.main([*base, "--no-host-mcp", "--timeout-seconds", "900", "--max-turns", "12",
                                                  "--prior-tree", "/nonexistent/p.md", "--competition-tree-out", "/nonexistent/t.md"]), 0)
        dflt, over = calls
        self.assertEqual((dflt["timeout_seconds"], dflt["max_turns"], dflt["enable_host_mcp"]), (2700.0, 60, True))
        self.assertEqual((dflt["prior_tree"], dflt["competition_tree_out"]), (None, None))
        self.assertEqual((over["timeout_seconds"], over["max_turns"], over["enable_host_mcp"]), (900.0, 12, False))
        self.assertEqual((over["prior_tree"], over["competition_tree_out"]), (Path("/nonexistent/p.md"), Path("/nonexistent/t.md")))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            req = outer_u_v3.build_outer_u_native_request(workspace=root / "ws", evidence_dir=root / "ev", prompt="p",
                                                          readonly_paths=[], offline=True)
            self.assertEqual(req["cli"]["max_turns"], 60)
            self.assertAlmostEqual(req["deadline_epoch"] - time.time(), 2700.0, delta=60)
            with self.assertRaises(ValueError):
                outer_u_v3.run_outer_u_turn(competition="c", round_id="r1", evidence_rev="rev1", out_dir=root / "out",
                                            u_workspace_dir=root / "u", baseline_dir=root / "b", offline=True, timeout_seconds=0)
            self.assertFalse((root / "out").exists())

    # Q2: Host MCP is on by default; a binding failure degrades (recorded) unless strict
    def test_host_mcp_default_degrades_or_strict_raises(self):
        outer_u_v3.ensure_checkout_import_binding(REPO_ROOT)
        import rsi_agent.mcp_binding as mcp_binding

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.object(mcp_binding, "prepare", side_effect=RuntimeError("binding boom")) as prep:
                ch = outer_u_v3.build_research_channels(workspace=root / "ws", public_hosts=["arxiv.org", "localhost", "gpu.internal"])
                self.assertEqual(ch["host_mcp"], "degraded")
                self.assertIn("binding boom", ch["mcp_degraded_reason"])
                self.assertEqual((ch["web_search"], ch["public_hosts"], ch["mcp"], ch["services"], ch["web_research"]),
                                 ("live", ["arxiv.org"], {}, [], False))
                block = outer_u_v3._research_channels_block(ch)
                self.assertIn("降级", block)
                self.assertIn("binding boom", block)
                with self.assertRaisesRegex(RuntimeError, "binding boom"):
                    outer_u_v3.build_research_channels(workspace=root / "ws", strict_host_mcp=True)
                with self.assertRaisesRegex(RuntimeError, "binding boom"):
                    outer_u_v3.build_outer_u_native_request(workspace=root / "ws2", evidence_dir=root / "ev2", prompt="p",
                                                            readonly_paths=[], strict_host_mcp=True)
                req = outer_u_v3.build_outer_u_native_request(workspace=root / "ws3", evidence_dir=root / "ev3", prompt="p",
                                                              readonly_paths=[])
                self.assertEqual((req["mcp"], req["services"], req["web_search"]), ({}, [], "live"))
                n_calls = prep.call_count
                off = outer_u_v3.build_research_channels(workspace=root / "ws", enable_host_mcp=False)
                self.assertEqual(prep.call_count, n_calls)
                self.assertEqual((off["host_mcp"], off["web_research"], off["web_search"]), ("disabled", False, "live"))
                self.assertIn("--no-host-mcp", outer_u_v3._research_channels_block(off))
                self.assertEqual(outer_u_v3.build_research_channels(workspace=root / "ws", offline=True)["host_mcp"], "offline")

                seen: dict = {}

                def _runner(req, hdir, tdir):
                    seen["req"] = req
                    _write_valid_handoff(hdir)
                    return (0, {"summary": "ok", "actions": [], "method_updated": False})

                with patch.object(outer_u_v3, "_probe_web_research_quota") as probe:
                    res = outer_u_v3.run_outer_u_turn(
                        competition="demo", round_id="r1", evidence_rev="rev1", out_dir=root / "out",
                        u_workspace_dir=root / "u-ws", baseline_dir=_make_baseline(root / "base"), turn_runner=_runner,
                    )
                    probe.assert_not_called()
            self.assertEqual(res["status"], "executed")
            rc = res["receipt"]
            self.assertEqual(rc["research_channels"]["host_mcp"], "degraded")
            self.assertIn("binding boom", rc["research_channels"]["mcp_degraded_reason"])
            self.assertIn("未启用", rc["layer3_quota"])
            self.assertIn("降级", seen["req"]["prompt"])
            self.assertEqual((seen["req"]["mcp"], seen["req"]["web_search"]), ({}, "live"))
            self.assertEqual((rc["timeout_seconds"], rc["max_turns"]), (2700.0, 60))

    # Q2: read-only `web-research status` quota probe (fake binary; never the real 18795 gateway)
    def test_quota_probe_parses_status_and_degrades_to_unknown(self):
        unknown = outer_u_v3.LAYER3_QUOTA_UNKNOWN
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            binary, set_mode, calls = _make_fake_web_research(root / "bin")
            tok = root / "token"
            tok.write_text("tok-SECRET-123456\n", encoding="utf-8")

            def probe(**kw) -> str:
                return _REAL_QUOTA_PROBE(web_research_bin=kw.pop("binary", binary), web_research_url="http://127.0.0.1:1",
                                         web_research_token_file=tok, **kw)

            cases = [
                ({"daily_usage": {"chatgpt": {"used": 3, "limit": 10}, "gemini": {"count": 5, "max": 20}}},
                 "ChatGPT 剩余 7/10；Gemini 剩余 15/20"),
                ({"daily_usage": {"chatgpt": 4, "gemini": 1}}, "ChatGPT 剩余 6/10；Gemini 剩余 19/20"),
                ({"daily_usage": {"chatgpt": {"remaining": 8}}, "token": "tok-SECRET-123456"}, "ChatGPT 剩余 8/10；Gemini 未知"),
                ({"status": "ok"}, unknown),
                ({"daily_usage": {"chatgpt": "n/a"}}, unknown),
            ]
            with patch.dict(os.environ, {"KAGGLE_KEY": "must-not-leak"}, clear=False):
                for stdout, want in cases:
                    set_mode(stdout=stdout)
                    self.assertEqual(probe(), want, stdout)
                set_mode(stdout={"daily_usage": {"chatgpt": 1}}, rc=1)
                self.assertEqual(probe(), unknown)
                set_mode(stdout="not json")
                self.assertEqual(probe(), unknown)
                set_mode(stdout={"daily_usage": {"chatgpt": 1}}, sleep=3)
                self.assertEqual(probe(timeout=0.5), unknown)
            self.assertEqual(probe(binary=root / "missing-bin"), unknown)
            self.assertEqual(probe(offline=True), "不可用（--offline）")
            log = calls()
            self.assertEqual(len(log), len(cases) + 3)
            self.assertTrue(all(c["kaggle"] == [] for c in log))
            self.assertEqual(log[0]["argv"], ["--url", "http://127.0.0.1:1", "--token-file", str(tok), "status"])

    # Q2: fresh deep-research reports among explicit read-only inputs are surfaced so U skips layer-3 calls
    def test_prefed_report_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ro = root / "ro"
            (ro / "sub").mkdir(parents=True)
            (ro / "a" / "b").mkdir(parents=True)
            hits = [ro / "dr_body.md", ro / "gemini_deep_research.md", ro / "chatgpt-pro-report.md", ro / "调研结论.md",
                    ro / "sub" / "External-Research-Summary.md"]
            misses = [ro / "notes.md", ro / "plain.md", ro / "a" / "b" / "deep_research_deep.md", ro / "dr_raw.txt"]
            for p in (*hits, *misses):
                p.write_text("# r\n", encoding="utf-8")
            (ro / "dr_link.md").symlink_to(ro / "notes.md")
            single = root / "web_research_out.md"
            single.write_text("# r\n", encoding="utf-8")
            out = outer_u_v3._detect_prefed_reports([ro, single, root / "missing"])
            for p in (*hits, single):
                self.assertIn(f"`{p.resolve()}`", out)
            for name in ("notes.md", "plain.md", "deep_research_deep.md", "dr_raw.txt", "dr_link.md"):
                self.assertNotIn(name, out)
            self.assertEqual(outer_u_v3._detect_prefed_reports([]), "无")
            self.assertEqual(outer_u_v3._detect_prefed_reports(None), "无")
            many = root / "many"
            many.mkdir()
            for i in range(14):
                (many / f"dr_{i:02d}.md").write_text("# r\n", encoding="utf-8")
            out14 = outer_u_v3._detect_prefed_reports([many])
            self.assertTrue(out14.endswith(" 等共 14 份"))
            self.assertEqual(out14.count("`") // 2, 12)

    # Q2: Host-side slow-DR guard, bounded blocking wait, report inlining, honest quota/timeout semantics
    def test_web_research_slow_dr_guard_timeout_and_quota_semantics(self):
        from rsi_agent.tool_plugins import web_research as wr

        self.assertEqual([wr.call_timeout_for(x) for x in (5000, 700, 100)], [960.0, 460.0, 5.0])
        self.assertGreaterEqual(outer_u_v3.WEB_RESEARCH_TOOL_TIMEOUT_MS, wr.CALL_WINDOW_SEC * 1000)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            binary, set_mode, calls = _make_fake_web_research(root / "bin")
            tok = root / "token"
            secret = "tok-SECRET-123456"
            tok.write_text(secret + "\n", encoding="utf-8")
            rdir = root / "research"
            rdir.mkdir()
            report = rdir / "r.md"
            report.write_text(f"# Report\nleak={secret}\n", encoding="utf-8")
            outside = root / "outside.md"
            outside.write_text("# outside\n", encoding="utf-8")
            kw = {"binary": binary, "gateway_url": "http://127.0.0.1:1", "token_file": tok, "report_dir": rdir}

            def serve(provider: str, remaining: float) -> dict:
                resp_p = root / f"resp-{provider}.json"
                wr._serve_request({"id": f"id-{provider}", "arguments": {"prompt": "q", "provider": provider},
                                   "deadline_epoch": time.time() + remaining}, resp_p, **kw)
                return json.loads(resp_p.read_text(encoding="utf-8"))

            blocked = serve("gemini_dr", 300)
            self.assertEqual((blocked["id"], blocked["ok"], blocked["quota_consumed"], blocked["timed_out"]),
                             ("id-gemini_dr", False, False, False))
            self.assertIn("< 600s", blocked["error"])
            self.assertEqual(calls(), [])

            set_mode(stdout={"status": "done", "gpu16_path": f"gpu16:{report}"})
            ok = serve("chatgpt_pro", 300)
            self.assertEqual((ok["ok"], ok["quota_consumed"], ok["timed_out"]), (True, True, False))
            self.assertIn("[REDACTED_TOKEN]", ok["result"]["report_markdown"])
            self.assertNotIn(secret, json.dumps(ok))
            self.assertFalse(ok["result"]["report_truncated"])
            argv = calls()[-1]["argv"]
            self.assertEqual(argv[argv.index("--max-minutes") - 1:argv.index("--max-minutes") + 2], ["--wait", "--max-minutes", "5"])
            self.assertEqual(argv[argv.index("--provider") + 1], "chatgpt_pro")

            set_mode(stdout={"status": "done", "local_path": str(outside)})
            self.assertNotIn("report_markdown", wr.execute_web_research_call({"prompt": "q"}, timeout=30, **kw)["result"])
            set_mode(stdout={"status": "failed"}, rc=2)
            rc2 = wr.execute_web_research_call({"prompt": "q", "provider": "chatgpt_dr"}, timeout=30, **kw)
            self.assertEqual((rc2["ok"], rc2["quota_consumed"], rc2["returncode"]), (False, "unknown_possibly_consumed", 2))
            set_mode(stdout="boom", rc=1)
            self.assertIs(wr.execute_web_research_call({"prompt": "q"}, timeout=30, **kw)["quota_consumed"], False)
            with patch.object(wr.subprocess, "run", side_effect=subprocess.TimeoutExpired(["web-research"], 5)):
                to = wr.execute_web_research_call({"prompt": "q"}, timeout=5, **kw)
            self.assertEqual((to["ok"], to["timed_out"], to["quota_consumed"]), (False, True, "unknown_possibly_consumed"))
            self.assertIn("do not auto-retry", to["error"])
            self.assertTrue(all(c["kaggle"] == [] for c in calls()))

            # Sandbox side: widen past the 300s `tools.request` cap to the per-call window, bounded by the turn deadline.
            ws = root / "ws"
            seen: list[dict] = []

            def _respond() -> None:
                folder = ws / "artifacts" / "web-research-mcp"
                for _ in range(200):
                    reqs = sorted(folder.glob("req-*.json")) if folder.is_dir() else []
                    if reqs:
                        req = json.loads(reqs[0].read_text(encoding="utf-8"))
                        seen.append(req)
                        reqs[0].unlink()
                        wr.write_json_atomic(folder / f"resp-{req['id']}.json", {"id": req["id"], "ok": True})
                        return
                    time.sleep(0.05)

            plugin = wr.WebResearchToolPlugin()
            for turn_left, want in ((5000.0, wr.CALL_WINDOW_SEC), (100.0, 100.0)):
                t = threading.Thread(target=_respond, daemon=True)
                t.start()
                with patch.dict(os.environ, {"RSI_NATIVE_DEADLINE_EPOCH": str(time.time() + turn_left)}, clear=False):
                    self.assertTrue(plugin.invoke(ws, "web_research", {"prompt": "q"}, time.time() + 10)["ok"])
                t.join(timeout=5)
                self.assertAlmostEqual(seen[-1]["deadline_epoch"] - seen[-1]["created_epoch"], want, delta=5)

    # Q1/Q7: RESIDUAL_DIAGNOSIS.md (merged tree) is required and non-empty; 20 KB is a soft reminder outside the M/ cap
    def test_handoff_requires_nonempty_residual_with_20kb_soft_reminder(self):
        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td) / "handoff"
            _write_valid_handoff(hdir)
            diag = hdir / "RESIDUAL_DIAGNOSIS.md"
            diag.unlink()
            self.assertIn("Missing or empty RESIDUAL_DIAGNOSIS.md", outer_u_v3.validate_handoff_dir(hdir)["errors"])
            diag.write_text("", encoding="utf-8")
            self.assertFalse(outer_u_v3.validate_handoff_dir(hdir)["ok"])
            diag.write_text("- closed node line\n" * 1200, encoding="utf-8")
            res = outer_u_v3.validate_handoff_dir(hdir)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["residual_diagnosis_bytes"], 22800)
            self.assertLess(res["memory_md_bytes"], outer_u_v3.MEMORY_MAX_BYTES)
            self.assertEqual(len(res["soft_reminders"]), 1)
            self.assertIn("20480", res["soft_reminders"][0])

    # Q5: METHOD.md pollution (competition/round names or 8+ digit IDs added vs main) is a soft reminder only
    def test_method_pollution_soft_reminder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = outer_u_v3.UWorkspace(root / "u-ws")
            trial = root / "trial"
            sha = ws.export_main_snapshot(trial)
            method = trial / "METHOD.md"

            def pollution(comp: str, rnd: str) -> list[str]:
                return [r for r in ws.collect_soft_reminders(trial, comp, rnd, base_ref=sha) if "naming this competition" in r]

            with method.open("a", encoding="utf-8") as fh:
                fh.write("- 通用：先核运行时激活日志，再判模块无效。\n")
            self.assertEqual(pollution("enveda-casmi26", "r5"), [])
            with method.open("a", encoding="utf-8") as fh:
                fh.write("- Enveda CASMI26 的融合头在 r5 有效\n- 参考 kernel 51234567 的后处理\n")
            hits = pollution("enveda-casmi26", "r5")
            self.assertEqual(len(hits), 1)
            self.assertIn("adds 2 line(s)", hits[0])
            self.assertIn("adds 1 line(s)", pollution("x", "r5")[0])
            self.assertEqual(pollution("", ""), pollution("x", "r5"))
            self.assertTrue(all("METHOD.md is" not in r for r in ws.collect_soft_reminders(trial, "x", "r5", base_ref=sha)))

    # Q1: compact GPU job tally (ledger + pool evidence; queue timeouts only on explicit evidence) feeds the stub tree
    def test_gpu_jobs_summary_counts_queue_timeouts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rd = root / "round"
            (rd / "run" / "control").mkdir(parents=True)
            (rd / "LAUNCH_SPEC.json").write_text(json.dumps({"competition": "demo"}), encoding="utf-8")
            (rd / "run" / "control" / "GPU_BUDGET.json").write_text(json.dumps({"jobs": {
                "j1": {"status": "completed"}, "j2": {"status": "failed"}, "j3": {"status": "failed"},
                "j4": {"status": "stopped"}, "j5": {"status": "Queue_Timeout"},
            }}), encoding="utf-8")
            for name, pool in (("j3", {"remote": {"not_started": True}}), ("j6", {"turn": {"completed": True}}),
                               ("j7", {"turn": "garbled", "terminal": True})):
                (rd / "gpu-evidence" / name).mkdir(parents=True)
                (rd / "gpu-evidence" / name / "POOL_RESULT.json").write_text(json.dumps(pool), encoding="utf-8")
            snap = outer_u_v3._collect_run_snapshot(rd)
            self.assertEqual(snap["gpu_jobs_summary"],
                             {"total": 7, "completed": 2, "failed": 2, "stopped": 1, "queue_timeout": 2, "other": 0})
            self.assertEqual(snap["base_launch_spec"], {"competition": "demo"})
            (root / "empty").mkdir()
            self.assertIsNone(outer_u_v3._collect_run_snapshot(root / "empty")["gpu_jobs_summary"])
            hdir, tdir = root / "handoff", root / "trial"
            outer_u_v3._offline_stub_turn("demo", "r5", "rev1", hdir, tdir, snap)
            diag = (hdir / "RESIDUAL_DIAGNOSIS.md").read_text(encoding="utf-8")
            self.assertIn("GPU jobs: 2/7 completed (failed=2, stopped=1, queue_timeout=2)", diag)
            self.assertIn("- node `r5/rev1`: parent `root`", diag)
            self.assertIn("offline stub `r5/rev1`", (tdir / "memory" / "changelog.md").read_text(encoding="utf-8"))

    # Q3b: `next_baseline/` becomes T0 only after intake + real dir + runnable source + Type C; otherwise keep previous
    def test_next_baseline_evaluation_fallbacks(self):
        meta = {"id": "demo/nb", "code_file": "main.py", "kernel_type": "script", "enable_internet": False}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prev = _make_baseline(root / "prev")
            hd = root / "host_delivery"
            nb = hd / "next_baseline"
            admitted = {"admitted": [{"asset_id": "next_baseline"}], "rejected": []}

            def ev(intake: dict, **kw) -> dict:
                return outer_u_v3._evaluate_next_baseline(hd, intake, previous_baseline_dir=prev, **kw)

            self.assertEqual(ev({"admitted": [{"asset_id": "notes.md"}]})["status"], "not_requested")
            rej = ev({"admitted": [], "rejected": [{"asset_id": "next_baseline", "reasons": ["forbid_pattern_match"]}]})
            self.assertEqual((rej["status"], rej["reason"], rej["baseline_dir"]),
                             ("fallback_kept_previous", "rejected_by_intake: forbid_pattern_match", str(prev.resolve())))
            self.assertIn("not a real directory", ev(admitted)["reason"])
            nb.mkdir(parents=True)
            (nb / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            (nb / "main.py").write_text("", encoding="utf-8")
            (nb / "helper.h").write_text("int x;\n", encoding="utf-8")
            self.assertIn("no non-empty runnable source", ev(admitted)["reason"])
            (nb / "main.py").write_text("print('v2')\n", encoding="utf-8")
            (nb / "kernel-metadata.json").write_text(json.dumps({**meta, "code_file": "missing.py"}), encoding="utf-8")
            bad = ev(admitted)
            self.assertEqual(bad["status"], "fallback_kept_previous")
            self.assertIn("validate_type_c_bundle failed", bad["reason"])
            (nb / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertIn("Forbidden pattern", ev(admitted, forbid_patterns=["v2"])["reason"])
            ok = ev(admitted)
            self.assertEqual((ok["status"], ok["baseline_dir"], ok["previous_baseline_dir"], ok["source_files"]),
                             ("switched", str(nb.resolve()), str(prev.resolve()), ["main.py"]))
            self.assertEqual(ok["type_c"]["delivery_valid"], 1)
            real = root / "real_nb"
            nb.rename(real)
            nb.symlink_to(real, target_is_directory=True)
            self.assertIn("not a real directory", ev(admitted)["reason"])

    # Q3/Q3b end-to-end: host_delivery RO next round; switched T0 keeps the old baseline RO; fallbacks record why
    def test_next_baseline_switch_and_host_delivery_readonly_next_round(self):
        nb_meta = json.dumps({"id": "demo/nb", "code_file": "main.py", "kernel_type": "script", "enable_internet": False})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_baseline(root / "base")
            common = dict(competition="demo", round_id="r2", out_dir=root / "out", u_workspace_dir=root / "u-ws",
                          baseline_dir=base, offline=True)

            def spec_of(res: dict) -> dict:
                return json.loads(Path(res["receipt"]["next_round_launch_spec_path"]).read_text(encoding="utf-8"))

            r1 = outer_u_v3.run_outer_u_turn(
                evidence_rev="rev1", base_launch_spec={"readonly_path": "/data/carried_ro"},
                turn_runner=_staging_runner({"next_baseline/main.py": "print('v2 baseline')\n",
                                             "next_baseline/kernel-metadata.json": nb_meta,
                                             "feature_notes.md": "# notes\n- public kernel idea\n"}), **common)
            self.assertEqual(r1["status"], "executed")
            sw, hd1 = r1["receipt"]["baseline_switch"], Path(r1["receipt"]["host_delivery_dir"]).resolve()
            self.assertEqual(sw["status"], "switched")
            spec1 = spec_of(r1)
            self.assertEqual(spec1["baseline_dir"], str(hd1 / "next_baseline"))
            self.assertEqual(spec1["readonly_path"], ["/data/carried_ro", str(hd1), str(base.resolve())])
            self.assertEqual(spec1["post_round_u_mode"], "off")
            largs = json.loads(Path(r1["receipt"]["next_round_launch_args_path"]).read_text(encoding="utf-8"))
            self.assertEqual(largs["baseline_switch"]["status"], "switched")

            r2 = outer_u_v3.run_outer_u_turn(
                evidence_rev="rev2", forbid_patterns=["FORBIDDEN_SRC"],
                turn_runner=_staging_runner({"next_baseline/main.py": "print('FORBIDDEN_SRC')\n",
                                             "next_baseline/kernel-metadata.json": nb_meta,
                                             "feature_notes.md": "# notes\n"}), **common)
            sw2, hd2 = r2["receipt"]["baseline_switch"], Path(r2["receipt"]["host_delivery_dir"]).resolve()
            self.assertEqual(sw2["status"], "fallback_kept_previous")
            self.assertTrue(sw2["reason"].startswith("rejected_by_intake: "), sw2["reason"])
            spec2 = spec_of(r2)
            self.assertEqual((spec2["baseline_dir"], spec2["readonly_path"]), (str(base.resolve()), [str(hd2)]))
            self.assertFalse((hd2 / "next_baseline").exists())

            r3 = outer_u_v3.run_outer_u_turn(evidence_rev="rev3", turn_runner=_staging_runner({}), **common)
            self.assertEqual(r3["receipt"]["baseline_switch"]["status"], "not_requested")
            spec3 = spec_of(r3)
            self.assertEqual(spec3["baseline_dir"], str(base.resolve()))
            self.assertNotIn("readonly_path", spec3)

    # Q1: per-rev TREE snapshot, competition-level writeback only after a valid handoff, prior tree mounted read-only
    def test_tree_snapshot_competition_writeback_and_prior_tree_mount(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_baseline(root / "base")
            comp_tree = root / "comp" / "TREE.md"
            common = dict(competition="demo", evidence_rev="rev1", out_dir=root / "out", u_workspace_dir=root / "u-ws",
                          baseline_dir=base, offline=True)
            r1 = outer_u_v3.run_outer_u_turn(round_id="r1", competition_tree_out=comp_tree, **common)
            rc1 = r1["receipt"]
            hand1 = (Path(rc1["handoff_dir"]) / "RESIDUAL_DIAGNOSIS.md").read_bytes()
            self.assertEqual(Path(rc1["tree_snapshot_path"]).name, "TREE_rev1.md")
            self.assertEqual(Path(rc1["tree_snapshot_path"]).read_bytes(), hand1)
            self.assertEqual(comp_tree.read_bytes(), hand1)
            self.assertEqual(rc1["competition_tree_out"], {"status": "written", "path": str(comp_tree), "bytes": len(hand1)})
            self.assertIsNone(rc1["prior_tree"])

            r2 = outer_u_v3.run_outer_u_turn(round_id="r2", prior_tree=comp_tree, competition_tree_out=comp_tree, **common)
            rc2 = r2["receipt"]
            req2 = json.loads((Path(rc2["evidence_dir"]) / "OUTER_U_REQUEST.json").read_text(encoding="utf-8"))
            self.assertIn(str(comp_tree.resolve()), req2["readonly"])
            self.assertIn(f"`{comp_tree.resolve()}`（只读", req2["prompt"])
            self.assertEqual(rc2["prior_tree"], str(comp_tree.resolve()))
            tree2 = comp_tree.read_text(encoding="utf-8")
            self.assertIn("- node `r1/rev1`: parent `root`", tree2)
            self.assertIn("- node `r2/rev1`: parent `r1/rev1`", tree2)

            link = root / "tree_link.md"
            link.symlink_to(comp_tree)
            (root / "dir_link").symlink_to(root / "comp", target_is_directory=True)
            for bad in (dict(prior_tree=link), dict(prior_tree=root / "missing.md"), dict(competition_tree_out=link),
                        dict(competition_tree_out=root / "dir_link" / "T.md"), dict(competition_tree_out=root / "comp")):
                with self.assertRaises(ValueError, msg=str(bad)):
                    outer_u_v3.run_outer_u_turn(round_id="r9", **bad, **common)

            victim = root / "victim.md"
            victim.write_text("keep me\n", encoding="utf-8")
            late = root / "late" / "TREE.md"

            def _swap_runner(req, hdir, tdir):
                _write_valid_handoff(hdir)
                late.parent.mkdir(parents=True, exist_ok=True)
                late.symlink_to(victim)
                return (0, {"summary": "ok", "actions": [], "method_updated": False})

            r3 = outer_u_v3.run_outer_u_turn(round_id="r3", competition_tree_out=late, turn_runner=_swap_runner, **common)
            rc3 = r3["receipt"]
            self.assertEqual(r3["status"], "executed")
            self.assertEqual(rc3["competition_tree_out"]["status"], "refused")
            self.assertEqual(victim.read_text(encoding="utf-8"), "keep me\n")
            self.assertTrue(Path(rc3["tree_snapshot_path"]).is_file())

            def _no_residual(req, hdir, tdir):
                _write_valid_handoff(hdir)
                (hdir / "RESIDUAL_DIAGNOSIS.md").unlink()
                return (0, {"summary": "ok", "actions": [], "method_updated": False})

            fresh = root / "fresh" / "TREE.md"
            r4 = outer_u_v3.run_outer_u_turn(round_id="r4", competition_tree_out=fresh, turn_runner=_no_residual, **common)
            self.assertEqual(r4["status"], "failed")
            self.assertIn("Missing or empty RESIDUAL_DIAGNOSIS.md", r4["receipt"]["handoff_validation"]["errors"])
            self.assertFalse(fresh.exists())
            self.assertEqual(list((root / "out" / "custom_runner" / "demo" / "r4").rglob("TREE_*.md")), [])

    # Codex Review Fix #1: Parquet host_python fallback, full-content text scan, and fail-closed unverifiable tabular assets
    def test_parquet_overlap_host_python_fallback_text_scan_and_unverifiable_fail_closed(self):
        host_py = outer_u_v3.DEFAULT_HOST_PYTHON
        self.assertTrue(host_py.is_file(), f"Expected host_python at {host_py}")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()

            def _write_parquet(dest: Path, cols: dict[str, list]) -> None:
                code = (
                    "import json, sys, pyarrow as pa, pyarrow.parquet as pq\n"
                    "cols = json.loads(sys.argv[2])\n"
                    "arrays = {k: pa.array(v, type=pa.string()) if v == [] else pa.array(v) for k, v in cols.items()}\n"
                    "pq.write_table(pa.table(arrays), sys.argv[1])\n"
                )
                proc = subprocess.run([str(host_py), "-B", "-c", code, str(dest), json.dumps(cols)],
                                      capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            secret_id = "HOLD_PROMPT_ID_999"
            secret_text = "Unique holdout passage about quantum mass spectrometry fold4."
            fp_file = root / "holdout.json"
            fp_file.write_text(json.dumps({"fingerprints": [secret_id, secret_text]}), encoding="utf-8")

            # 1. ID overlap in Parquet (caught via host_python fallback even when current interpreter has no pyarrow/pandas)
            _write_parquet(staging / "leak_id.parquet", {"prompt_id": ["ok_1", secret_id], "text": ["clean a", "clean b"]})
            # 2. Renamed ID (`ws/001`, `pv/002`) with leaked text column (caught via full-content string scan!)
            _write_parquet(staging / "leak_text_renamed_id.parquet", {"prompt_id": ["ws/001", "pv/002"], "text": ["clean a", secret_text]})
            # 3. Clean Parquet (non-overlapping IDs & text) -> admitted with checked_items > 0
            _write_parquet(staging / "clean.parquet", {"prompt_id": ["clean_1", "clean_2"], "text": ["hello world", "another clean text"]})
            # 4. Corrupt Parquet -> rejected with status="unverifiable" (NEVER verified_zero_overlap!)
            (staging / "corrupt.parquet").write_bytes(b"NOT_A_VALID_PARQUET_FILE")
            # 5. Empty 0-row Parquet -> zero coverage -> rejected with status="unverifiable"
            _write_parquet(staging / "empty.parquet", {"prompt_id": [], "text": []})
            # 6. Pure code directory (no tabular files) -> remains backwards-compatible & admitted
            code_dir = staging / "cpu_tools"
            code_dir.mkdir()
            (code_dir / "helper.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

            # Force in-process parquet reader unavailable to exercise host_python subprocess fallback deterministically
            with patch.object(outer_u_v3, "_extract_parquet_fps_inprocess", return_value=(False, None)):
                rep = outer_u_v3.intake_staging_to_delivery(
                    staging, delivery, holdout_fingerprints=fp_file, host_python=host_py,
                )

            rej = {r["asset_id"]: r for r in rep["rejected"]}
            adm = {a["asset_id"]: a for a in rep["admitted"]}
            self.assertIn("leak_id.parquet", rej)
            self.assertEqual(rej["leak_id.parquet"]["overlap_stats"]["status"], "overlap_detected")
            self.assertGreater(rej["leak_id.parquet"]["overlap_stats"]["checked_items"], 0)
            self.assertIn("holdout_fingerprint_overlap", rej["leak_id.parquet"]["reasons"])

            self.assertIn("leak_text_renamed_id.parquet", rej)
            self.assertEqual(rej["leak_text_renamed_id.parquet"]["overlap_stats"]["status"], "overlap_detected")
            self.assertIn("holdout_fingerprint_overlap", rej["leak_text_renamed_id.parquet"]["reasons"])

            self.assertIn("clean.parquet", adm)
            self.assertEqual(adm["clean.parquet"]["overlap_stats"]["status"], "verified_zero_overlap")
            self.assertGreaterEqual(adm["clean.parquet"]["overlap_stats"]["checked_items"], 4)

            self.assertIn("corrupt.parquet", rej)
            self.assertEqual(rej["corrupt.parquet"]["overlap_stats"]["status"], "unverifiable")
            self.assertIn("parquet_parse_error", rej["corrupt.parquet"]["reasons"])

            self.assertIn("empty.parquet", rej)
            self.assertEqual(rej["empty.parquet"]["overlap_stats"]["status"], "unverifiable")
            self.assertIn("zero_overlap_scan_coverage", rej["empty.parquet"]["reasons"])

            self.assertIn("cpu_tools", adm)
            self.assertEqual(adm["cpu_tools"]["overlap_stats"]["status"], "verified_zero_overlap")

            # 7. Unavailable host_python + no in-process reader -> clean.parquet MUST fail-closed as unverifiable
            staging2, delivery2 = root / "staging2", root / "delivery2"
            staging2.mkdir()
            _write_parquet(staging2 / "clean.parquet", {"prompt_id": ["clean_1"], "text": ["hello"]})
            with patch.object(outer_u_v3, "_extract_parquet_fps_inprocess", return_value=(False, None)):
                rep_no_hp = outer_u_v3.intake_staging_to_delivery(
                    staging2, delivery2, holdout_fingerprints=fp_file, host_python=root / "nonexistent_python",
                )
            self.assertEqual(len(rep_no_hp["admitted"]), 0)
            self.assertEqual(rep_no_hp["rejected"][0]["overlap_stats"]["status"], "unverifiable")
            self.assertIn("parquet_reader_unavailable", rep_no_hp["rejected"][0]["reasons"])

            # 8. Oversized tabular file (> _OVERLAP_SCAN_MAX_BYTES) -> fail-closed unverifiable
            staging3, delivery3 = root / "staging3", root / "delivery3"
            staging3.mkdir()
            (staging3 / "big.csv").write_text("id,text\n" + ("a,hello world\n" * 50), encoding="utf-8")
            with patch.object(outer_u_v3, "_OVERLAP_SCAN_MAX_BYTES", 64):
                rep_big = outer_u_v3.intake_staging_to_delivery(
                    staging3, delivery3, holdout_fingerprints=fp_file, host_python=host_py,
                )
            self.assertEqual(len(rep_big["admitted"]), 0)
            self.assertEqual(rep_big["rejected"][0]["overlap_stats"]["status"], "unverifiable")
            self.assertIn("tabular_asset_exceeds_overlap_scan_limit", rep_big["rejected"][0]["reasons"])

    # Codex Review Fix #2: Automatic next_baseline switch clears stale T0 scores/lineage and refuses lower-score regression
    def test_next_baseline_clears_stale_t0_and_blocks_score_regression(self):
        nb_meta = json.dumps({"id": "demo/nb", "code_file": "main.py", "kernel_type": "script", "enable_internet": False})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_baseline(root / "base")
            old_spec = {
                "mode": "max",
                "t0_public_score": 0.729,
                "t0_dev_score": 0.6908,
                "startpoint_lineage_json": "/old/STARTPOINT_MANIFEST.json",
            }
            common = dict(competition="demo", round_id="r4", out_dir=root / "out", u_workspace_dir=root / "u-ws",
                          baseline_dir=base, base_launch_spec=old_spec, offline=True)

            # Case A: next_baseline without verified scores -> switches, MUST strip stale t0_public_score/t0_dev_score/lineage
            r_unverified = outer_u_v3.run_outer_u_turn(
                evidence_rev="rev1",
                turn_runner=_staging_runner({
                    "next_baseline/main.py": "print('clean v2')\n",
                    "next_baseline/kernel-metadata.json": nb_meta,
                }), **common,
            )
            sw_a = r_unverified["receipt"]["baseline_switch"]
            self.assertEqual(sw_a["status"], "switched")
            self.assertEqual(set(sw_a["cleared_stale_t0_fields"]), {"startpoint_lineage_json", "t0_public_score", "t0_dev_score"})
            spec_a = json.loads(Path(r_unverified["receipt"]["next_round_launch_spec_path"]).read_text(encoding="utf-8"))
            for stale_k in ("t0_public_score", "t0_dev_score", "startpoint_lineage_json"):
                self.assertNotIn(stale_k, spec_a)
            largs_a = json.loads(Path(r_unverified["receipt"]["next_round_launch_args_path"]).read_text(encoding="utf-8"))
            self.assertEqual(set(largs_a["cleared_stale_t0_fields"]), {"startpoint_lineage_json", "t0_public_score", "t0_dev_score"})

            # Case B: next_baseline with strictly lower public_score -> REFUSED (fallback_kept_previous), preserves old T0
            r_regress = outer_u_v3.run_outer_u_turn(
                evidence_rev="rev2",
                turn_runner=_staging_runner({
                    "next_baseline/main.py": "print('worse v2')\n",
                    "next_baseline/kernel-metadata.json": nb_meta,
                    "next_baseline/META.json": json.dumps({"public_score": 0.725, "source_url": "self://cand", "license": "MIT", "fetched_at": "2026-12-04T00:00:00Z"}),
                }), **common,
            )
            sw_b = r_regress["receipt"]["baseline_switch"]
            self.assertEqual(sw_b["status"], "fallback_kept_previous")
            self.assertIn("regresses", sw_b["reason"])
            spec_b = json.loads(Path(r_regress["receipt"]["next_round_launch_spec_path"]).read_text(encoding="utf-8"))
            self.assertEqual(spec_b["baseline_dir"], str(base.resolve()))
            self.assertEqual(spec_b["t0_public_score"], 0.729)
            self.assertEqual(spec_b["startpoint_lineage_json"], "/old/STARTPOINT_MANIFEST.json")

            # Case C: next_baseline with explicitly verified higher scores -> switches, replaces T0 scores, strips old lineage
            r_verified = outer_u_v3.run_outer_u_turn(
                evidence_rev="rev3",
                turn_runner=_staging_runner({
                    "next_baseline/main.py": "print('better v2')\n",
                    "next_baseline/kernel-metadata.json": nb_meta,
                    "next_baseline/META.json": json.dumps({
                        "verified_public_score": 0.742, "verified_dev_score": 0.715,
                        "source_url": "self://cand", "license": "MIT", "fetched_at": "2026-12-04T00:00:00Z",
                    }),
                }), **common,
            )
            sw_c = r_verified["receipt"]["baseline_switch"]
            self.assertEqual(sw_c["status"], "switched")
            self.assertEqual(sw_c["verified_t0_public_score"], 0.742)
            self.assertEqual(sw_c["verified_t0_dev_score"], 0.715)
            spec_c = json.loads(Path(r_verified["receipt"]["next_round_launch_spec_path"]).read_text(encoding="utf-8"))
            self.assertEqual(spec_c["t0_public_score"], 0.742)
            self.assertEqual(spec_c["t0_dev_score"], 0.715)
            self.assertNotIn("startpoint_lineage_json", spec_c)

    # Codex Review Fix #3: launch_preflight flags forbidden baseline & remote /tmp readonly paths while keeping SPEC flat & parseable
    def test_launch_preflight_checks_forbid_baseline_and_remote_ephemeral_ro(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hdir = root / "handoff"
            _write_valid_handoff(hdir)
            bad_base = _make_baseline(root / "bad_base")
            (bad_base / "train.py").write_text("SRC = 'nuridudak/ntl-q14-lora-v4'\n", encoding="utf-8")

            payload = outer_u_v3.build_next_round_launch_args(
                competition="name-that-llm",
                handoff_dir=hdir,
                baseline_dir=bad_base,
                forbid_patterns=["nuridudak/ntl-q14-lora-v4"],
                base_launch_spec={
                    "gpu_host": "gpu52",
                    "readonly_path": ["/mnt/disk3/shared", "/tmp/outer_u_run/host_delivery"],
                },
            )
            pf = payload["launch_preflight"]
            self.assertFalse(pf["ok"])
            self.assertFalse(pf["baseline_ok"])
            self.assertEqual(pf["baseline_type_c"]["delivery_valid"], 0)
            self.assertEqual(pf["ephemeral_readonly_paths"], ["/tmp/outer_u_run/host_delivery"])
            self.assertGreaterEqual(len(pf["warnings"]), 2)

            # NEXT_ROUND_LAUNCH_SPEC.json stays flat without launch_preflight and parses cleanly in real launch_competition_rsi.py
            spec_doc = json.loads(Path(payload["launch_spec_path"]).read_text(encoding="utf-8"))
            self.assertNotIn("launch_preflight", spec_doc)
            largs_doc = json.loads((hdir / "NEXT_ROUND_LAUNCH_ARGS.json").read_text(encoding="utf-8"))
            self.assertIn("launch_preflight", largs_doc)

            l_spec = importlib.util.spec_from_file_location("_real_launcher_pf_test", SCRIPTS_DIR / "launch_competition_rsi.py")
            assert l_spec and l_spec.loader
            launcher = importlib.util.module_from_spec(l_spec)
            l_spec.loader.exec_module(launcher)
            with patch.object(launcher, "_preflight_four_point", side_effect=RuntimeError("__PARSED_OK__")), \
                 patch.object(launcher, "build_dynamic_gpu_pool_policy", return_value=str(root / "pool.json")):
                with self.assertRaisesRegex(RuntimeError, "__PARSED_OK__"):
                    launcher.main(payload["cli_args"])

            # Local gpu16 host + clean baseline -> launch_preflight ok=True even with /tmp/ readonly_path
            clean_base = _make_baseline(root / "clean_base")
            ok_payload = outer_u_v3.build_next_round_launch_args(
                competition="name-that-llm",
                handoff_dir=hdir,
                baseline_dir=clean_base,
                forbid_patterns=["nuridudak/ntl-q14-lora-v4"],
                base_launch_spec={"gpu_host": "gpu16", "readonly_path": ["/tmp/local_only"]},
            )
            self.assertTrue(ok_payload["launch_preflight"]["ok"])
            self.assertEqual(ok_payload["launch_preflight"]["ephemeral_readonly_paths"], [])

    # Codex Review Fix #4: explicit base_launch_spec updates EVIDENCE_SNAPSHOT.json and preserves historical_launch_spec
    def test_snapshot_reflects_explicit_base_launch_spec_and_preserves_historical(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "old_run"
            run_dir.mkdir()
            (run_dir / "LAUNCH_SPEC.json").write_text(
                json.dumps({"score_command": ["python", "/old/score_dev.py"], "gpu_host": "gpu52"}),
                encoding="utf-8",
            )
            new_spec = {"score_command": ["python", "/new/score_dev_fixed.py"], "gpu_host": "gpu52"}
            seen: dict = {}

            def _runner(req, hdir, tdir):
                seen["prompt"] = req["prompt"]
                _write_valid_handoff(hdir)
                return (0, {"summary": "ok", "actions": [], "method_updated": False})

            res = outer_u_v3.run_outer_u_turn(
                competition="demo", round_id="r4", evidence_rev="rev2",
                out_dir=root / "out", u_workspace_dir=root / "u-ws",
                baseline_dir=_make_baseline(root / "base"),
                run_dir=run_dir, base_launch_spec=new_spec,
                executor="codex", offline=True, turn_runner=_runner,
            )
            self.assertEqual(res["status"], "executed")
            snap = json.loads((Path(res["receipt"]["evidence_dir"]) / "EVIDENCE_SNAPSHOT.json").read_text(encoding="utf-8"))
            self.assertEqual(snap["base_launch_spec"]["score_command"], ["python", "/new/score_dev_fixed.py"])
            self.assertEqual(snap["historical_launch_spec"]["score_command"], ["python", "/old/score_dev.py"])
            self.assertIn("本轮由宿主机墙钟限时", seen["prompt"])
            self.assertIn("仅作 claude 通道对齐参考", seen["prompt"])
            self.assertIn("launch_preflight", res["receipt"])


if __name__ == "__main__":
    unittest.main()
