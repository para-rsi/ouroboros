"""Unit tests for advisory-only Enveda CASMI26 stability & confirmation module."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1] / "integrations" / "kaggle-auto"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from host_tools import enveda_confirm as ec  # noqa: E402

try:
    import numpy as _np  # noqa: F401
    import pandas as _pd  # noqa: F401
    import pyarrow as _pa  # noqa: F401
    import rdkit as _rdkit  # noqa: F401
    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False


def _make_nb(cells: list[str]) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "source": [c]} for c in cells],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


def _make_mock_ruler(root: Path, *, proof_ok: bool = True, overlay_ok: bool = True, nist_rows: int = 0,
                     overlay_hits: int = 0) -> dict[str, Path]:
    eval_dir = root / "eval-v2"
    pilot_dir = eval_dir / "pilot60"
    ov_dir = root / "extlib-excluded-overlay"
    off_pilot = root / "runs" / "pilot60-r5-off"
    off_full = root / "runs" / "full240-r5-off"
    for d in (
        pilot_dir,
        ov_dir / "casmi-2026-spectral-library-massbankharmonized",
        ov_dir / "casmi26-extlib-gnps-full",
        off_pilot,
        off_full,
    ):
        d.mkdir(parents=True, exist_ok=True)
    (eval_dir / "ground_truth.parquet").write_bytes(b"MOCK_GT_FULL")
    (pilot_dir / "ground_truth.parquet").write_bytes(b"MOCK_GT_PILOT")
    (eval_dir / "zero_overlap_proof_v2.json").write_text(
        json.dumps({
            "PROOF_PASSED": proof_ok,
            "nist_rows_count": nist_rows,
            "canon_ik14_overlap_with_raw_train": 0,
            "canon_ik14_overlap_with_massspecgym": 0,
            "internal_tautomer_twins": 0,
            "peak_overlap_raw_train_0da_tol1e4": 0,
        }),
        encoding="utf-8",
    )
    (ov_dir / "overlay_verification.json").write_text(
        json.dumps({
            "verification": {
                "massbank_spectra_eval_ik14_hits": overlay_hits,
                "gnps_eval_ik14_hits": 0,
                "gnps_index_aligned": True,
                "OVERLAY_CLEAN_PASSED": overlay_ok,
            }
        }),
        encoding="utf-8",
    )
    (off_pilot / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    (off_full / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    return {"root": root, "off_pilot": off_pilot, "off_full": off_full}


def _make_pm(n: int = 20, *, base_ranks: list[int] | None = None, cand_ranks: list[int] | None = None):
    groups = ["massbank_highres", "gnps_natural_and_bio", "gnps_multiplex_synth"]
    b_ranks = base_ranks or [1] * n
    c_ranks = cand_ranks or list(b_ranks)
    pm_base, pm_cand = {}, {}
    for i in range(n):
        mid = f"v2_{i:04d}"
        grp = groups[0] if i < (n // 2) else groups[1 + (i % 2)]
        is_np = (i % 3 == 0)
        fold = i % 5
        br, cr = b_ranks[i], c_ranks[i]
        pm_base[mid] = {
            "molecule_id": mid, "source_group": grp, "is_np": is_np, "fold": fold,
            "rank": br, "rr": 1.0 / br if br > 0 else 0.0,
            "h1": int(br == 1), "h5": int(0 < br <= 5), "h25": int(0 < br <= 25),
            "top1_ik14": f"IK_BASE_{i}",
        }
        pm_cand[mid] = {
            "molecule_id": mid, "source_group": grp, "is_np": is_np, "fold": fold,
            "rank": cr, "rr": 1.0 / cr if cr > 0 else 0.0,
            "h1": int(cr == 1), "h5": int(0 < cr <= 5), "h25": int(0 < cr <= 25),
            "top1_ik14": f"IK_BASE_{i}" if cr == br else f"IK_CAND_{i}",
        }
    return pm_cand, pm_base


class TestEnvedaConfirm(unittest.TestCase):
    def test_zero_network_kaggle_and_submit_ast_audit(self):
        src_path = Path(ec.__file__)
        src_text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        forbidden = {
            "kaggle", "kagglesdk", "requests", "urllib", "http", "socket",
            "httpx", "aiohttp", "ftplib", "smtplib", "ssl", "xmlrpc",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), f"Forbidden network/Kaggle imports found: {imported & forbidden}")
        for bad_tok in ("kaggle competitions submit", "kaggle kernels push", "api.kaggle.com"):
            self.assertNotIn(bad_tok, src_text)

    def test_rejects_bare_cached_csv_and_hashes_bundles(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ruler_info = _make_mock_ruler(p / "ruler")
            ruler = ec.verify_ruler_integrity(ruler_info["root"], "dev", verify_anchor_sha=False)
            for ext in (".csv", ".parquet", ".npz", ".npy", ".json"):
                f = p / f"submission{ext}"
                f.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Refusing bare cached prediction"):
                    ec.resolve_candidate_bundle(f)
                with self.assertRaisesRegex(ValueError, "Refusing bare cached prediction"):
                    ec.verify_run_dir(f, ruler=ruler)

            bare_dir = p / "bare_dir"
            bare_dir.mkdir()
            (bare_dir / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Refusing unverified run directory"):
                ec.verify_run_dir(bare_dir, ruler=ruler)

            bdir = p / "cand_bundle"
            bdir.mkdir()
            nb = bdir / "solution.ipynb"
            nb.write_text(_make_nb(["print('enveda')"]), encoding="utf-8")
            (bdir / "kernel-metadata.json").write_text(
                json.dumps({"code_file": "solution.ipynb", "enable_internet": False}), encoding="utf-8"
            )
            info = ec.resolve_candidate_bundle(bdir)
            self.assertEqual(info["entry"], nb)
            self.assertEqual(info["entry_sha256"], ec.sha256_file(nb))
            self.assertEqual(len(info["bundle_sha256"]), 64)

    def test_ruler_integrity_fail_closed_on_proof_overlay_or_anchor_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _make_mock_ruler(p / "bad_proof", proof_ok=False)
            with self.assertRaisesRegex(ValueError, "PROOF_PASSED"):
                ec.verify_ruler_integrity(p / "bad_proof", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_nist", nist_rows=1)
            with self.assertRaisesRegex(ValueError, "Zero-NIST"):
                ec.verify_ruler_integrity(p / "bad_nist", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_overlay", overlay_ok=False)
            with self.assertRaisesRegex(ValueError, "OVERLAY_CLEAN_PASSED"):
                ec.verify_ruler_integrity(p / "bad_overlay", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_hits", overlay_hits=3)
            with self.assertRaisesRegex(ValueError, "non-zero leak hit"):
                ec.verify_ruler_integrity(p / "bad_hits", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "sha_mismatch")
            with self.assertRaisesRegex(ValueError, "Ground-truth SHA-256 mismatch"):
                ec.verify_ruler_integrity(p / "sha_mismatch", "confirm", verify_anchor_sha=True)

    def test_run_dir_provenance_receipt_tamper_and_stage7_unisolated_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _make_mock_ruler(p / "ruler")
            ruler = ec.verify_ruler_integrity(p / "ruler", "confirm", verify_anchor_sha=False)

            nb = p / "cand.ipynb"
            nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            bundle = ec.resolve_candidate_bundle(nb)

            rdir = p / "run_ok"
            rdir.mkdir()
            sub = rdir / "submission.csv"
            sub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
            receipt = {
                "schema_version": "1.0",
                "tier": "full240",
                "bundle_path": str(nb),
                "entry_sha256": bundle["entry_sha256"],
                "bundle_sha256": bundle["bundle_sha256"],
                "overlay_verified": True,
                "overlay_verification_sha256": ruler["overlay_verification_sha256"],
                "submission_csv_sha256": ec.sha256_file(sub),
                "exec_exit_code": 0,
            }
            (rdir / "run_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            (rdir / "analog_consensus_audit.json").write_text(
                json.dumps({"status": "applied", "protected_upstream": 18, "changed": 25, "changed_head": 4}),
                encoding="utf-8",
            )
            (rdir / "apex_extlib_audit.json").write_text(
                json.dumps({"molecules": 240, "hits": 10, "tier2_hits": 5, "promoted": 8, "tier2_moved": 5}),
                encoding="utf-8",
            )
            prov = ec.verify_run_dir(rdir, ruler=ruler, expected_bundle_path=nb)
            self.assertEqual(prov["provenance_kind"], "run_receipt")
            self.assertEqual(prov["diagnostics"]["c53"]["protected_upstream"], 18)
            self.assertEqual(prov["diagnostics"]["c53"]["changed_count"], 25)
            self.assertEqual(prov["diagnostics"]["c53"]["head_changed_count"], 4)

            # Unisolated Stage 7 hit rate (70% > 25%) MUST fail closed
            (rdir / "apex_extlib_audit.json").write_text(
                json.dumps({"molecules": 50, "hits": 35, "tier2_hits": 0}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exceeds isolated overlay ceiling"):
                ec.verify_run_dir(rdir, ruler=ruler)
            (rdir / "apex_extlib_audit.json").write_text(
                json.dumps({"molecules": 240, "hits": 10, "tier2_hits": 5}), encoding="utf-8"
            )

            # Tampered submission.csv MUST fail closed
            sub.write_text("molecule_id,smiles\nm_0,CCC\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "submission.csv SHA-256 mismatch"):
                ec.verify_run_dir(rdir, ruler=ruler)
            sub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")

            # Tampered bundle MUST fail closed
            nb.write_text(_make_nb(["x = 999"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Candidate bundle SHA-256 drift"):
                ec.verify_run_dir(rdir, ruler=ruler)

            # Legacy runner dir with fatal non-plot cell error MUST fail closed
            leg_dir = p / "legacy_run"
            leg_dir.mkdir()
            nb2 = p / "leg.ipynb"
            nb2.write_text(_make_nb(["y = 1"]), encoding="utf-8")
            b2 = ec.resolve_candidate_bundle(nb2)
            lsub = leg_dir / "submission.csv"
            lsub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
            (leg_dir / "local_cell_timings.json").write_text(
                json.dumps({"notebook": str(nb2), "notebook_sha256": b2["entry_sha256"], "total_seconds": 12.0}),
                encoding="utf-8",
            )
            (leg_dir / "apex_extlib_audit.json").write_text(
                json.dumps({"molecules": 240, "hits": 10, "tier2_hits": 5}), encoding="utf-8"
            )
            (leg_dir / "local_eval_summary.json").write_text(
                json.dumps({
                    "notebook": str(nb2),
                    "notebook_sha256": b2["entry_sha256"],
                    "ground_truth": str(ruler["gt_path"]),
                    "cell_errors": [{"cell": 12, "first_line": "run_model()", "error": "RuntimeError: boom"}],
                    "layer_scores": [{"file": "/kaggle/working/submission.csv", "sha256": ec.sha256_file(lsub)}],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fatal cell execution errors"):
                ec.verify_run_dir(leg_dir, ruler=ruler)

    def test_paired_bootstrap_stratified_stats_and_advisory_verdict(self):
        # 1. Identical -> PASS
        pm_c, pm_b = _make_pm(60)
        paired_same = ec.compute_paired_analysis(pm_c, pm_b, n_boot=1000)
        j_same = ec.judge_advisory(paired_same)
        self.assertEqual(j_same["verdict"], "PASS")
        self.assertTrue(j_same["advisory_only"])
        self.assertEqual(paired_same["overall"]["delta_mrr"], 0.0)
        self.assertEqual(paired_same["fold_stability"]["n_folds"], 5)

        # 2. Regressed candidate (like V1/V2: 3 Rank-1 losses on massbank_highres) -> WARN
        b_ranks = [1] * 60
        c_ranks = list(b_ranks)
        for idx in (0, 5, 10, 15):  # all fold=0 and massbank_highres
            c_ranks[idx] = 2
        pm_bad, pm_ref = _make_pm(60, base_ranks=b_ranks, cand_ranks=c_ranks)
        paired_bad = ec.compute_paired_analysis(pm_bad, pm_ref, n_boot=2000)
        j_bad = ec.judge_advisory(paired_bad)
        self.assertEqual(j_bad["verdict"], "WARN")
        self.assertEqual(paired_bad["overall"]["rank1_win"], 0)
        self.assertEqual(paired_bad["overall"]["rank1_loss"], 4)
        self.assertGreaterEqual(paired_bad["overall"]["prob_cand_lt_base"], 0.90)
        self.assertTrue(any("significant_mrr_regression" in r for r in j_bad["reasons"]))
        self.assertTrue(any("destructive_rank1_swaps" in r for r in j_bad["reasons"]))
        self.assertTrue(any("worst_fold_regression" in r for r in j_bad["reasons"]))
        self.assertTrue(any("major_source_group_regression" in r for r in j_bad["reasons"]))
        self.assertIn("massbank_highres", paired_bad["by_source_group"])
        self.assertIn("np", paired_bad["by_np"])
        self.assertIn("non_np", paired_bad["by_np"])

        # 3. Clear improvement -> PASS
        b_ranks2 = [2 if i in (0, 5, 10, 15) else 1 for i in range(60)]
        c_ranks2 = [1] * 60
        pm_good, pm_ref2 = _make_pm(60, base_ranks=b_ranks2, cand_ranks=c_ranks2)
        paired_good = ec.compute_paired_analysis(pm_good, pm_ref2, n_boot=1000)
        j_good = ec.judge_advisory(paired_good)
        self.assertEqual(j_good["verdict"], "PASS")
        self.assertGreater(paired_good["overall"]["delta_mrr"], 0.0)
        self.assertGreater(paired_good["overall"]["prob_cand_gt_base"], 0.90)

    def test_mode_all_rejected_and_cli_default_ledger_and_help_env_hint(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rdir = p / "r"
            rdir.mkdir()
            with self.assertRaisesRegex(ValueError, "expected 'dev' or 'confirm'"):
                ec.run_confirmation(rdir, mode="all")
            with self.assertRaises(SystemExit) as cm, patch("sys.stderr", new_callable=io.StringIO):
                ec.main(["--run-dir", str(rdir), "--mode", "all"])
            self.assertEqual(cm.exception.code, 2)

            custom_root = p / "custom_ruler"
            explicit_ledger = p / "explicit_ledger.json"
            captured: list[dict] = []

            def _fake_run(*args, **kwargs):
                captured.append(kwargs)
                return {"plain_summary": "ok"}

            with patch.object(ec, "run_confirmation", side_effect=_fake_run), patch("sys.stdout", new_callable=io.StringIO):
                ec.main(["--run-dir", str(rdir), "--data-root", str(custom_root)])
                ec.main(["--run-dir", str(rdir), "--data-root", str(custom_root), "--ledger", str(explicit_ledger)])
            self.assertEqual(captured[0]["ledger_path"], custom_root / ec.DEFAULT_LEDGER_NAME)
            self.assertEqual(captured[1]["ledger_path"], explicit_ledger)

            self.assertIn("RDKit 2026.03.3", ec.__doc__ or "")
            buf = io.StringIO()
            with self.assertRaises(SystemExit) as cm, patch("sys.stdout", buf):
                ec.main(["--help"])
            self.assertEqual(cm.exception.code, 0)
            help_txt = " ".join(buf.getvalue().split())
            for dep in ("RDKit 2026.03.3", "NumPy", "pandas", "PyArrow", ".venv-enveda"):
                self.assertIn(dep, help_txt)

    def test_confirm_ledger_quota_overuse_atomic_and_multiprocess_flock(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ledger = p / "enveda_ledger.json"
            dummy = {"verdict": "PASS", "delta_mrr": 0.0, "prob_cand_lt_base": 0.0, "rank1_wlt": [0, 0, 240], "mrr_wlt": [0, 0, 240]}
            r1 = ec.record_confirm_ledger(ledger, "b1", "c1", "sha-1", "e-1", "full240", dummy, max_per_batch=2)
            self.assertEqual((r1["total_confirmations"], r1["batch_distinct_count"]), (1, 1))
            r2 = ec.record_confirm_ledger(ledger, "b1", "c2", "sha-2", "e-2", "full240", dummy, max_per_batch=2)
            self.assertEqual((r2["total_confirmations"], r2["batch_distinct_count"]), (2, 2))
            r2b = ec.record_confirm_ledger(ledger, "b1", "c2", "sha-2", "e-2", "full240", dummy, max_per_batch=2)
            self.assertEqual(r2b["batch_distinct_count"], 2)
            with self.assertRaisesRegex(RuntimeError, "Holdout confirm quota exceeded"):
                ec.record_confirm_ledger(ledger, "b1", "c3", "sha-3", "e-3", "full240", dummy, max_per_batch=2)
            last = r2b
            for i in range(7):
                last = ec.record_confirm_ledger(
                    ledger, f"b-extra-{i}", f"cx-{i}", f"sha-x-{i}", f"e-x-{i}", "full240", dummy, max_per_batch=2, warn_total=10
                )
            self.assertEqual(last["total_confirmations"], 10)
            self.assertTrue(last["overuse_warning"])

            # Multi-process flock race: 1 existing SHA in batch-race, 2 workers race for 2nd/3rd distinct SHA
            race_ledger = p / "race_ledger.json"
            ec.record_confirm_ledger(race_ledger, "batch-race", "c1", "sha-r1", "e-r1", "full240", dummy, max_per_batch=2)
            _make_mock_ruler(p / "ruler")
            ruler = ec.verify_ruler_integrity(p / "ruler", "confirm", verify_anchor_sha=False)

            run_dirs = []
            for tag in ("c2", "c3"):
                nb = p / f"{tag}.ipynb"
                nb.write_text(_make_nb([f"v = '{tag}'"]), encoding="utf-8")
                b = ec.resolve_candidate_bundle(nb)
                rd = p / f"run_{tag}"
                rd.mkdir()
                sub = rd / "submission.csv"
                sub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                (rd / "run_receipt.json").write_text(json.dumps({
                    "tier": "full240", "bundle_path": str(nb), "entry_sha256": b["entry_sha256"],
                    "bundle_sha256": b["bundle_sha256"], "overlay_verified": True,
                    "overlay_verification_sha256": ruler["overlay_verification_sha256"],
                    "submission_csv_sha256": ec.sha256_file(sub), "exec_exit_code": 0,
                }), encoding="utf-8")
                run_dirs.append((tag, rd))

            worker_code = """
import sys, time
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from host_tools import enveda_confirm as ec
root_p, ledger_p, run_p, cid = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
class _FakePD:
    @staticmethod
    def read_parquet(p): return []
class _FakeOM:
    EXPECTED_RDKIT_VERSION = "2026.03.3"
def _slow_score(*a, **kw):
    time.sleep(0.15)
    pm = {"v2_0000": {"molecule_id": "v2_0000", "source_group": "massbank_highres", "is_np": False, "fold": 0, "rank": 1, "rr": 1.0, "h1": 1, "h5": 1, "h25": 1, "top1_ik14": "IK0"}}
    return pm, 1.0
with patch.object(ec, "_load_scoring_deps", return_value=(None, _FakePD, _FakeOM)), patch.object(ec, "score_submission_official", side_effect=_slow_score):
    try:
        rep = ec.run_confirmation(run_p, mode="confirm", batch_id="batch-race", candidate_id=cid,
                                  data_root=root_p, ledger_path=ledger_p, max_per_batch=2, bootstrap_samples=100, verify_anchor_sha=False)
        print("OK:" + str(rep["ledger"]["batch_distinct_count"]))
    except RuntimeError as e:
        print("REJECTED:" + str(e))
"""
            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(p / "ruler"), str(race_ledger), str(run_dirs[0][1]), "c2"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(p / "ruler"), str(race_ledger), str(run_dirs[1][1]), "c3"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            out1, err1 = p1.communicate(timeout=15)
            out2, err2 = p2.communicate(timeout=15)
            self.assertEqual(p1.returncode, 0, err1)
            self.assertEqual(p2.returncode, 0, err2)
            outs = sorted([out1.strip(), out2.strip()])
            self.assertEqual(sum(o.startswith("OK:2") for o in outs), 1, f"Expected 1 OK:2, got {outs}")
            self.assertEqual(sum("Holdout confirm quota exceeded" in o for o in outs), 1, f"Expected 1 REJECTED, got {outs}")
            saved = json.loads(race_ledger.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_confirmations"], 2)
            self.assertEqual(len({e["bundle_sha256"] for e in saved["entries"]}), 2)

    def test_execute_command_spec_and_mocked_runner_emits_verified_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _make_mock_ruler(p / "ruler")
            shared = p / "shared"
            for d in (
                "enveda-CASMI26-molecule-id-mass-spectra",
                "casmi-2026-spectral-library-massbankharmonized",
                "casmi26-extlib-gnps-full",
                "eval-zero-overlap",
                "casmi26-v2-pool",
            ):
                (shared / d).mkdir(parents=True, exist_ok=True)
            nb = p / "cand.ipynb"
            nb.write_text(_make_nb(["print('cand')"]), encoding="utf-8")
            out_dir = p / "out_run"

            spec = ec.build_execute_spec(
                nb, mode="confirm", output_dir=out_dir, data_root=p / "ruler",
                shared_input_root=shared, gpu_host="gpu52", gpu_idx=2, verify_anchor_sha=False,
            )
            mount_srcs = [src for src, _ in spec["mounts"]]
            mount_dsts = [dst for _, dst in spec["mounts"]]
            self.assertTrue(any("extlib-excluded-overlay/casmi-2026-spectral-library-massbankharmonized" in s for s in mount_srcs))
            self.assertTrue(any("extlib-excluded-overlay/casmi26-extlib-gnps-full" in s for s in mount_srcs))
            self.assertFalse(any("eval-zero-overlap" in d for d in mount_dsts))
            self.assertIn("-gt 500", spec["inner_script"])
            self.assertIn("-gt 5", spec["inner_script"])
            self.assertIn("exit 99", spec["inner_script"])
            self.assertEqual(spec["cmd"][0], "ssh")

            # dry_run never invokes subprocess.run
            with patch.object(ec.subprocess, "run") as m_sub:
                res_dry = ec.execute_candidate_bundle(
                    nb, mode="dev", output_dir=out_dir, data_root=p / "ruler",
                    shared_input_root=shared, dry_run=True, verify_anchor_sha=False,
                )
                self.assertTrue(res_dry["dry_run"])
                m_sub.assert_not_called()

            # Mocked successful run emits verified run_receipt.json that passes verify_run_dir
            def _fake_run(cmd, **kw):
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with patch.object(ec.subprocess, "run", side_effect=_fake_run):
                res = ec.execute_candidate_bundle(
                    nb, mode="confirm", output_dir=out_dir, data_root=p / "ruler",
                    shared_input_root=shared, gpu_host="gpu16", gpu_idx=0, verify_anchor_sha=False,
                )
            rec = res["receipt"]
            self.assertEqual(rec["exec_exit_code"], 0)
            self.assertTrue(rec["overlay_verified"])
            self.assertEqual(rec["tier"], "full240")
            self.assertTrue((out_dir / "run_receipt.json").is_file())
            ruler = ec.verify_ruler_integrity(p / "ruler", "confirm", verify_anchor_sha=False)
            prov = ec.verify_run_dir(out_dir, ruler=ruler, expected_bundle_path=nb)
            self.assertEqual(prov["provenance_kind"], "run_receipt")

            # Non-zero exit fails closed
            fail_dir = p / "fail_run"
            with patch.object(ec.subprocess, "run", return_value=subprocess.CompletedProcess(["bash"], 99, "", "occupied")):
                with self.assertRaisesRegex(RuntimeError, "exit=99"):
                    ec.execute_candidate_bundle(
                        nb, mode="dev", output_dir=fail_dir, data_root=p / "ruler",
                        shared_input_root=shared, gpu_host="gpu16", gpu_idx=0, verify_anchor_sha=False,
                    )
            self.assertFalse((fail_dir / "run_receipt.json").exists())

    @unittest.skipUnless(_HAS_RDKIT and ec.DEFAULT_OFFICIAL_METRIC_DIR.is_dir(), "requires RDKit 2026.03.3 and official_metric.py")
    def test_real_rdkit_official_metric_stereo_tautomer_and_ruler_integrity(self):
        np_mod, pd_mod, om = ec._load_scoring_deps(ec.DEFAULT_OFFICIAL_METRIC_DIR)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            gt_df = pd_mod.DataFrame({
                "molecule_id": ["m_1", "m_2"],
                "normalized_smiles": ["C=C(C)C1CCC2CCC(=O)C=C2C1", "c1ccccc1"],
                "source_group": ["massbank_highres", "gnps_natural_and_bio"],
                "is_np": [True, False],
                "fold": [0, 1],
            })
            sub_ok = p / "sub_ok.csv"
            # Stereo variant must match tautomer-canonical InChIKey14 -> rank 1; benzene rank 2 -> MRR=(1 + 0.5)/2 = 0.75
            sub_ok.write_text(
                "molecule_id,smiles\nm_1,C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1\nm_2,CCO;c1ccccc1\n",
                encoding="utf-8",
            )
            pm, score = ec.score_submission_official(
                sub_ok, gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache={}, hc_cache={}
            )
            self.assertAlmostEqual(score, 0.75, places=12)
            self.assertEqual(pm["m_1"]["rank"], 1)
            self.assertEqual(pm["m_2"]["rank"], 2)

            # Missing molecule_id must fail closed
            sub_bad = p / "sub_bad.csv"
            sub_bad.write_text("molecule_id,smiles\nm_1,CCO\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Molecule ID mismatch"):
                ec.score_submission_official(
                    sub_bad, gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache={}, hc_cache={}
                )

        if ec.DEFAULT_DATA_ROOT.is_dir():
            r_dev = ec.verify_ruler_integrity(ec.DEFAULT_DATA_ROOT, "dev", verify_anchor_sha=True)
            r_cf = ec.verify_ruler_integrity(ec.DEFAULT_DATA_ROOT, "confirm", verify_anchor_sha=True)
            self.assertEqual(r_dev["tier"], "pilot60")
            self.assertEqual(r_cf["tier"], "full240")


if __name__ == "__main__":
    unittest.main()
