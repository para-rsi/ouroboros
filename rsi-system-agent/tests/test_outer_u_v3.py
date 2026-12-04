"""Unit tests for Minimal Autonomous Outer Agent U V3 (`outer_u_v3.py` & `scripts/run_outer_u_v3.py`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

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


class OuterUV3Tests(unittest.TestCase):
    def test_intake_blocks_nist_blacklist_and_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()
            # Forbidden NIST reference inside notebook/code (both plaintext NIST and Enveda regex `\bnist[_ -]?23\b`)
            bad_dir = staging / "enveda_banned_pkg"
            bad_dir.mkdir()
            (bad_dir / "infer.py").write_text("LIB_PATH = '/kaggle/input/nist-23/spectra.mgf'\n", encoding="utf-8")
            (bad_dir / "META.json").write_text(json.dumps({"source_url": "https://kaggle.com/code/bad", "license": "MIT"}), encoding="utf-8")
            # Forbidden nested symlink inside staged directory
            secret_file = root / "private_secret.txt"
            secret_file.write_text("TOP_SECRET_TRUTH\n", encoding="utf-8")
            sym_dir = staging / "nested_symlink_pkg"
            sym_dir.mkdir()
            (sym_dir / "safe.py").write_text("x = 1\n", encoding="utf-8")
            (sym_dir / "escape.txt").symlink_to(secret_file)

            report = outer_u_v3.intake_staging_to_delivery(
                staging, delivery, forbid_patterns=[r"\bnist[_ -]?23\b", "NIST"],
            )
            rej = {r["asset_id"]: r for r in report["rejected"]}
            self.assertIn("enveda_banned_pkg", rej)
            self.assertIn("forbid_pattern_match", rej["enveda_banned_pkg"]["reasons"])
            self.assertIn("nested_symlink_pkg", rej)
            self.assertIn("symlink_not_allowed", rej["nested_symlink_pkg"]["reasons"])
            self.assertEqual(report["admitted"], [])
            self.assertFalse((delivery / "enveda_banned_pkg").exists())
            self.assertFalse((delivery / "nested_symlink_pkg").exists())

    def test_intake_blocks_synthetic_holdout_overlap_without_leaking_raw_truth(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()
            raw_truth_id = "PRIVATE_SPEC_SECRET_994812_XYZ"
            holdout_file = root / "host_only_holdout_fps.txt"
            holdout_file.write_text(f"{raw_truth_id}\nANOTHER_PRIVATE_SPEC_002\n", encoding="utf-8")

            leaky_csv = staging / "candidate_aux_data.csv"
            leaky_csv.write_text(
                f"spectrum_id,mz\nCLEAN_SPEC_001,100.5\n{raw_truth_id},214.2\nCLEAN_SPEC_003,305.1\n",
                encoding="utf-8",
            )
            report = outer_u_v3.intake_staging_to_delivery(
                staging, delivery, forbid_patterns=[r"\bnist\b"], holdout_fingerprints=holdout_file,
            )
            self.assertEqual(len(report["rejected"]), 1)
            rec = report["rejected"][0]
            self.assertEqual(rec["asset_id"], "candidate_aux_data.csv")
            self.assertIn("holdout_fingerprint_overlap", rec["reasons"])
            self.assertEqual(rec["overlap_stats"]["overlap_count"], 1)
            self.assertGreater(rec["overlap_stats"]["checked_items"], 1)
            self.assertGreater(rec["overlap_stats"]["overlap_rate"], 0.0)
            # Zero raw truth string or raw truth SHA-256 exposed back in report/manifest!
            serialized = (delivery / "INTAKE_REPORT.json").read_text(encoding="utf-8")
            self.assertNotIn(raw_truth_id, serialized)
            self.assertNotIn(outer_u_v3.normalize_fingerprint(raw_truth_id), serialized)
            self.assertFalse((delivery / "candidate_aux_data.csv").exists())

    def test_intake_admits_public_notebook_with_yellow_card_and_clean_mit_without(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging, delivery = root / "staging", root / "delivery"
            staging.mkdir()
            # Public high-score notebook with CC BY-NC-SA 4.0 (must NOT be blocked; gets yellow card)
            pub_nb = staging / "public_0515_isomer_nb"
            pub_nb.mkdir()
            (pub_nb / "solution.ipynb").write_text(json.dumps({"cells": [{"source": ["print('clean isomer')"]}]}), encoding="utf-8")
            (pub_nb / "META.json").write_text(json.dumps({
                "source_url": "https://www.kaggle.com/code/author/clean-public-sota",
                "license": "CC BY-NC-SA 4.0",
                "fetched_at": "2026-12-04T00:00:00Z",
            }), encoding="utf-8")
            # Unspecified license public script (also yellow-card admitted)
            unspec = staging / "community_reranker.py"
            unspec.write_text("def rerank(x):\n    return x\n", encoding="utf-8")
            (staging / "community_reranker.py.meta.json").write_text(
                json.dumps({"source_url": "https://github.com/org/reranker"}), encoding="utf-8"
            )
            # Clean MIT script (admitted WITHOUT yellow card)
            clean_mit = staging / "mit_helper.py"
            clean_mit.write_text("def helper():\n    return 42\n", encoding="utf-8")
            (staging / "mit_helper.py.meta.json").write_text(
                json.dumps({"source_url": "https://github.com/org/mit-helper", "license": "MIT"}), encoding="utf-8"
            )

            report = outer_u_v3.intake_staging_to_delivery(
                staging, delivery, forbid_patterns=[r"\bnist\b"], holdout_fingerprints=["UNRELATED_HOLDOUT_ID"],
            )
            self.assertEqual(report["rejected"], [])
            admitted = {a["asset_id"]: a for a in report["admitted"]}
            self.assertEqual(set(admitted.keys()), {"public_0515_isomer_nb", "community_reranker.py", "mit_helper.py"})
            self.assertTrue(admitted["public_0515_isomer_nb"]["yellow_card"])
            self.assertIn(outer_u_v3.YELLOW_CARD_LICENSE_TAG, admitted["public_0515_isomer_nb"]["tags"])
            self.assertEqual(admitted["public_0515_isomer_nb"]["source_url"], "https://www.kaggle.com/code/author/clean-public-sota")
            self.assertEqual(len(admitted["public_0515_isomer_nb"]["sha256"]), 64)
            self.assertTrue(admitted["community_reranker.py"]["yellow_card"])
            self.assertFalse(admitted["mit_helper.py"]["yellow_card"])
            self.assertEqual(admitted["mit_helper.py"]["tags"], [])
            self.assertTrue((delivery / "DELIVERY_MANIFEST.json").is_file())
            self.assertTrue((delivery / "public_0515_isomer_nb" / "solution.ipynb").is_file())

    def test_versioned_receipts_idempotent_same_rev_and_executes_late_lb_rev2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir, u_ws, base_dir = root / "outer-u", root / "u-workspace", _make_baseline(root / "baseline")
            calls: list[str] = []

            def fake_runner(req, hdir, tdir):
                calls.append(req["prompt"])
                (hdir / "M").mkdir(parents=True, exist_ok=True)
                (hdir / "GOAL.md").write_text("# Goal\n- Beat SOTA cleanly.\n", encoding="utf-8")
                (hdir / "M" / "INDEX.md").write_text("# Memory\n- Verified finding.\n", encoding="utf-8")
                (hdir / "RESIDUAL_DIAGNOSIS.md").write_text("# Diag\n- Check module activation.\n", encoding="utf-8")
                return {"summary": "ok", "actions": ["diag"], "method_updated": False}

            r1 = outer_u_v3.run_outer_u_turn(
                competition="enveda-casmi26", round_id="r5", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base_dir,
                offline=True, turn_runner=fake_runner,
            )
            self.assertEqual(r1["status"], "executed")
            self.assertEqual(len(calls), 1)
            self.assertTrue((out_dir / "OUTER_U_RECEIPT_rev1.json").is_file())

            # Repeat rev1 notification -> idempotent skip
            r1_dup = outer_u_v3.run_outer_u_turn(
                competition="enveda-casmi26", round_id="r5", evidence_rev="rev1",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base_dir,
                offline=True, turn_runner=fake_runner,
            )
            self.assertEqual(r1_dup["status"], "already_completed")
            self.assertEqual(len(calls), 1)

            # Late-arriving 6h LB score arrives as rev2 -> executes once!
            r2 = outer_u_v3.run_outer_u_turn(
                competition="enveda-casmi26", round_id="r5", evidence_rev="rev2",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base_dir,
                late_lb_updates=[{"submission_ref": "59271098", "public_score": 0.521}],
                offline=True, turn_runner=fake_runner,
            )
            self.assertEqual(r2["status"], "executed")
            self.assertEqual(len(calls), 2)
            self.assertTrue((out_dir / "OUTER_U_RECEIPT_rev2.json").is_file())

            # Repeat rev2 -> idempotent skip
            r2_dup = outer_u_v3.run_outer_u_turn(
                competition="enveda-casmi26", round_id="r5", evidence_rev="rev2",
                out_dir=out_dir, u_workspace_dir=u_ws, baseline_dir=base_dir,
                offline=True, turn_runner=fake_runner,
            )
            self.assertEqual(r2_dup["status"], "already_completed")
            self.assertEqual(len(calls), 2)

            idx = json.loads((out_dir / "OUTER_U_RECEIPTS_INDEX.json").read_text(encoding="utf-8"))
            self.assertIn("enveda-casmi26::r5::rev1", idx["revisions"])
            self.assertIn("enveda-casmi26::r5::rev2", idx["revisions"])

    def test_u_workspace_trial_isolation_soft_reminders_promote_and_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = outer_u_v3.UWorkspace(root / "u-workspace")
            st0 = ws.init()
            main_sha0 = st0["main_sha"]
            orig_method = (ws.root / "METHOD.md").read_text(encoding="utf-8")

            # Export snapshot, make oversized METHOD.md (>4KB) + 9 tools + 1 stale tool -> soft reminders ONLY, still commits!
            edited = root / "trial_edit"
            ws.export_main_snapshot(edited)
            (edited / "METHOD.md").write_text(orig_method + "\n" + ("# rule line\n" * 400), encoding="utf-8")
            for i in range(9):
                tp = edited / "tools" / f"diag_{i}.py"
                tp.write_text(f"print({i})\n", encoding="utf-8")
                if i == 0:
                    old = time.time() - 40 * 86400
                    os.utime(tp, (old, old))

            c1 = ws.sync_and_commit_trial("enveda", "r5", "rev1", edited, "trial update 1")
            self.assertTrue(c1["committed"])
            self.assertEqual(c1["branch"], "trial/enveda-r5-rev1")
            self.assertEqual(c1["main_sha"], main_sha0)
            self.assertGreaterEqual(len(c1["soft_reminders"]), 2)
            # main MUST remain untouched before promote
            self.assertEqual((ws.root / "METHOD.md").read_text(encoding="utf-8"), orig_method)
            self.assertFalse((ws.root / "tools" / "diag_0.py").exists())

            # Reject promote on non-trial branch
            with self.assertRaises(ValueError):
                ws.promote("main")

            # Promote trial 1 -> main updates
            p1 = ws.promote("trial/enveda-r5-rev1")
            self.assertEqual(p1["status"], "promoted")
            self.assertEqual(p1["previous_main"], main_sha0)
            self.assertNotEqual(p1["new_main"], main_sha0)
            self.assertTrue((ws.root / "tools" / "diag_0.py").exists())

            # Second trial + promote + repeated rollback restores main_sha0 cleanly
            edited2 = root / "trial_edit_2"
            ws.export_main_snapshot(edited2)
            (edited2 / "memory" / "r5_rev2.md").write_text("late score note\n", encoding="utf-8")
            ws.sync_and_commit_trial("enveda", "r5", "rev2", edited2, "trial update 2")
            p2 = ws.promote("trial/enveda-r5-rev2")
            self.assertTrue((ws.root / "memory" / "r5_rev2.md").is_file())

            rb1 = ws.rollback(steps=1)
            self.assertEqual(rb1["restored_main"], p1["new_main"])
            self.assertFalse((ws.root / "memory" / "r5_rev2.md").exists())
            rb2 = ws.rollback(steps=1)
            self.assertEqual(rb2["restored_main"], main_sha0)
            self.assertEqual((ws.root / "METHOD.md").read_text(encoding="utf-8"), orig_method)

    def test_next_round_launch_args_forces_post_round_u_off_and_validates_caps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hdir, base_dir = root / "handoff", _make_baseline(root / "baseline")
            (hdir / "M").mkdir(parents=True)
            (hdir / "GOAL.md").write_text("x" * 2100, encoding="utf-8")
            (hdir / "M" / "INDEX.md").write_text("y" * 16000, encoding="utf-8")
            bad_val = outer_u_v3.validate_handoff_dir(hdir)
            self.assertFalse(bad_val["ok"])
            self.assertEqual(len(bad_val["errors"]), 2)

            (hdir / "GOAL.md").write_text("# Valid Goal\n- Keep <= 2 KB.\n", encoding="utf-8")
            (hdir / "M" / "INDEX.md").write_text("# Valid M\n- Keep < 15 KB.\n", encoding="utf-8")
            (hdir / "RESIDUAL_DIAGNOSIS.md").write_text("# Diagnosis\n- Real finding.\n", encoding="utf-8")
            self.assertTrue(outer_u_v3.validate_handoff_dir(hdir)["ok"])

            # Base spec intentionally tries to turn on legacy `full` + `competition_tree`
            payload = outer_u_v3.build_next_round_launch_args(
                competition="enveda-CASMI26-molecule-id-mass-spectra",
                handoff_dir=hdir, baseline_dir=base_dir,
                forbid_patterns=[r"\bnist\b"],
                base_launch_spec={
                    "post_round_u_mode": "full",
                    "competition_tree": "/tmp/legacy_TREE.md",
                    "target_sota": 0.562,
                    "forbid_pattern": ["hengck23/embedding_model_state_dict"],
                },
                extra_overrides={"post_round_u_mode": "auto"},
            )
            self.assertEqual(payload["post_round_u_mode"], "off")
            self.assertEqual(payload["launch_spec"]["post_round_u_mode"], "off")
            self.assertNotIn("competition_tree", payload["launch_spec"])
            self.assertIn("--post-round-u-mode", payload["cli_args"])
            idx = payload["cli_args"].index("--post-round-u-mode")
            self.assertEqual(payload["cli_args"][idx + 1], "off")
            self.assertIn("--m-path", payload["cli_args"])
            self.assertIn("--goal-md", payload["cli_args"])
            self.assertIn("--residual-diagnosis", payload["cli_args"])
            self.assertIn("--baseline-dir", payload["cli_args"])
            self.assertIn("--forbid-pattern", payload["cli_args"])

    def test_controlled_network_and_non_docker_ro_mounts_exclude_truth_and_creds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws, ev = root / "ws", root / "ev"
            ro_src = root / "evidence_root"
            (ro_src / "public_logs").mkdir(parents=True)
            (ro_src / "public_logs" / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
            (ro_src / ".git").mkdir()
            (ro_src / ".git" / "config").write_text("[core]\n", encoding="utf-8")
            priv_truth = ro_src / "private_truth"
            priv_truth.mkdir()
            (priv_truth / "labels.csv").write_text("id,y\n1,0\n", encoding="utf-8")
            zhitaoz_dir = ro_src / "zhitaoz_creds"
            zhitaoz_dir.mkdir()
            (zhitaoz_dir / "kaggle.json").write_text('{"username": "zhitaoz"}\n', encoding="utf-8")

            # Live controlled network request
            req_live = outer_u_v3.build_outer_u_native_request(
                workspace=ws, evidence_dir=ev, prompt="diagnose",
                readonly_paths=[ro_src], forbidden_roots=[priv_truth],
                offline=False, public_hosts=["arxiv.org", "127.0.0.1", "localhost", "github.com"],
            )
            self.assertFalse(req_live["offline"])
            self.assertEqual(req_live["web_search"], "live")
            self.assertEqual(req_live["native"]["public_hosts"], ["arxiv.org", "github.com"])
            self.assertNotIn("docker", json.dumps(req_live).lower())
            ro_joined = "\n".join(req_live["readonly"])
            self.assertIn("public_logs", ro_joined)
            self.assertNotIn("private_truth", ro_joined)
            self.assertNotIn(".git", ro_joined)
            self.assertNotIn("zhitaoz", ro_joined)

            # Offline request locks down network cleanly
            req_off = outer_u_v3.build_outer_u_native_request(
                workspace=ws, evidence_dir=ev, prompt="diagnose",
                readonly_paths=[ro_src], forbidden_roots=[priv_truth], offline=True,
            )
            self.assertTrue(req_off["offline"])
            self.assertEqual(req_off["web_search"], "disabled")
            self.assertEqual(req_off["native"]["public_hosts"], [])
            self.assertFalse(req_off["research_channels"]["enabled"])

            # invoke_web_research blocks offline and strips KAGGLE_* env vars when online
            self.assertEqual(outer_u_v3.invoke_web_research("q", offline=True)["status"], "offline_disabled")
            fake_wr = root / "fake-web-research"
            fake_wr.write_text(
                "#!/usr/bin/env python3\nimport json, os\n"
                "print(json.dumps({'has_kaggle': any(k.startswith('KAGGLE_') for k in os.environ)}))\n",
                encoding="utf-8",
            )
            fake_wr.chmod(0o755)
            prev_k = os.environ.get("KAGGLE_KEY")
            os.environ["KAGGLE_KEY"] = "secret_dummy_token"
            try:
                wr_res = outer_u_v3.invoke_web_research("test", offline=False, web_research_bin=fake_wr)
            finally:
                if prev_k is None:
                    os.environ.pop("KAGGLE_KEY", None)
                else:
                    os.environ["KAGGLE_KEY"] = prev_k
            self.assertTrue(wr_res["ok"])
            self.assertFalse(wr_res["result"]["has_kaggle"])

    def test_cli_end_to_end_offline_run_and_workspace_subcommands(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u_ws, out_dir, base_dir = root / "u-ws", root / "out", _make_baseline(root / "base")
            self.assertEqual(run_outer_u_v3.main(["workspace", "init", "--u-workspace", str(u_ws)]), 0)
            self.assertEqual(
                run_outer_u_v3.main([
                    "run", "--competition", "demo-comp", "--round-id", "r1", "--evidence-rev", "rev1",
                    "--out-dir", str(out_dir), "--u-workspace", str(u_ws), "--baseline-dir", str(base_dir), "--offline",
                ]),
                0,
            )
            rec = json.loads((out_dir / "OUTER_U_RECEIPT_rev1.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "executed")
            self.assertEqual(rec["turn_mode"], "offline_stub")
            self.assertEqual(rec["post_round_u_mode"], "off")
            branch = rec["u_workspace"]["branch"]
            self.assertEqual(run_outer_u_v3.main(["workspace", "promote", "--u-workspace", str(u_ws), "--branch", branch]), 0)
            self.assertEqual(run_outer_u_v3.main(["workspace", "rollback", "--u-workspace", str(u_ws)]), 0)


if __name__ == "__main__":
    unittest.main()
