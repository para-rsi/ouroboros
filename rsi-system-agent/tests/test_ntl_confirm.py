"""Unit tests for advisory-only Name That LLM stability & confirmation module."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1] / "integrations" / "kaggle-auto"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from host_tools import ntl_confirm as nc  # noqa: E402


def _make_nb(cells: list[str]) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "source": [c]} for c in cells],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


def _mock_metrics(full: float, sp: list[float], k1: list[float], mx: list[float], *,
                  uniq: float = 12.5, f_sp: dict[str, float] | None = None, risks: list[str] | None = None) -> dict:
    seeds = [str(s) for s in nc.SEED_POOL[:len(sp)]]
    return {
        "full_k18": full,
        "full_by_fold": {"4": full},
        "mean_uniq_pred_per_prompt_k18": uniq,
        "sparse_k1_4_by_seed": dict(zip(seeds, sp)),
        "singleton_k1_by_seed": dict(zip(seeds, k1)),
        "mixed_753053_by_seed": dict(zip(seeds, mx)),
        "sparse_by_fold_mean": f_sp or {"4": sum(sp) / len(sp)},
        "static_risks": list(risks or []),
        "source_counts": {"dataset_sources": 0, "kernel_sources": 0, "model_sources": 0},
        "params": {},
    }


class TestNtlConfirm(unittest.TestCase):
    def test_zero_submit_and_zero_network_imports(self):
        src_path = Path(nc.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"kaggle", "kagglesdk", "requests", "urllib", "http", "socket", "subprocess"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), f"Forbidden network/submit imports found: {imported & forbidden}")

    def test_rejects_cached_prediction_files_and_hashes_bundles(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for ext in (".csv", ".parquet", ".npz", ".npy", ".json"):
                f = p / f"pred{ext}"
                f.write_text("id,model\n1,gpt-5.5\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Refusing cached prediction"):
                    nc.resolve_candidate_bundle(f)

            bdir = p / "cand_bundle"
            bdir.mkdir()
            nb = bdir / "solution.ipynb"
            nb.write_text(_make_nb(["print('hello')"]), encoding="utf-8")
            (bdir / "kernel-metadata.json").write_text(
                json.dumps({"code_file": "solution.ipynb", "enable_internet": False}), encoding="utf-8"
            )
            info = nc.resolve_candidate_bundle(bdir)
            self.assertEqual(info["entry"], nb)
            self.assertEqual(len(info["entry_sha256"]), 64)
            self.assertEqual(len(info["bundle_sha256"]), 64)
            self.assertEqual(info["entry_sha256"], nc.sha256_file(nb))

    def test_inspect_bundle_source_extracts_params_and_risks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            nb = p / "cand.ipynb"
            nb.write_text(_make_nb([
                'MODELS = [{"name": "q14v5", "w": 4.0}, {"name": "q8v5", "w": 1.5}, {"name": "ll8v5", "w": 0.5}]',
                "cmd = ['--hybrid-alpha', '0.50', '--max-cover', '0.40', '--sinkhorn', '0.30', '--sinkhorn_target_mix', '0.35']",
                '%%writefile v1_stage.py\npriority = mass * closeness\nramp = np.clip((fraction - 0.30) / 0.10, 0, 1)\n',
                '%%writefile sibling_gate.py\ndef exclusion_readout(*a): pass\n',
                'cfg = \'{"format": "ntl-v1-ll-model-1", "W": 1.5, "entropy_ref": 1.0}\'',
            ]), encoding="utf-8")
            (p / "kernel-metadata.json").write_text(json.dumps({"enable_internet": True}), encoding="utf-8")
            bundle = nc.resolve_candidate_bundle(p)
            wd = p / "wd"
            wd.mkdir()
            info = nc.inspect_bundle_source(bundle, wd)
            self.assertEqual(info["reader_weights"], {"q14v5": 4.0, "q8v5": 1.5, "ll8v5": 0.5})
            self.assertEqual(info["hybrid_alpha"], 0.50)
            self.assertEqual(info["max_cover"], 0.40)
            self.assertTrue(info["has_closeness"])
            self.assertTrue(info["has_ramp"])
            self.assertTrue(info["has_exclusion"])
            self.assertIn("internet_enabled_in_metadata", info["static_risks"])
            self.assertIn("transductive_mutual_exclusion_graph", info["static_risks"])

    def test_seed_expansion_triggers_on_large_delta_or_sign_disagreement(self):
        anc = _mock_metrics(0.690, [0.690, 0.691, 0.689], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                            f_sp={"0": 0.690, "1": 0.690})
        # Small consistent delta -> no expansion
        c_small = _mock_metrics(0.692, [0.692, 0.693, 0.691], [0.688, 0.688, 0.688], [0.692, 0.692, 0.692],
                                f_sp={"0": 0.692, "1": 0.692})
        exp, reasons = nc.should_expand_seeds(c_small, anc)
        self.assertFalse(exp)
        self.assertEqual(reasons, [])

        # Large delta >= 0.005 -> expand
        c_big = _mock_metrics(0.790, [0.692, 0.693, 0.691], [0.688, 0.688, 0.688], [0.692, 0.692, 0.692],
                              f_sp={"0": 0.692, "1": 0.692})
        exp, reasons = nc.should_expand_seeds(c_big, anc)
        self.assertTrue(exp)
        self.assertTrue(any("full_k18" in r for r in reasons))

        # Seed sign disagreement -> expand
        c_flip = _mock_metrics(0.691, [0.692, 0.689, 0.690], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                               f_sp={"0": 0.691, "1": 0.691})
        exp, reasons = nc.should_expand_seeds(c_flip, anc)
        self.assertTrue(exp)
        self.assertTrue(any("seed_sign_disagreement" in r for r in reasons))

        # Fold sign disagreement -> expand
        c_fold = _mock_metrics(0.691, [0.691, 0.692, 0.690], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                               f_sp={"0": 0.692, "1": 0.688})
        exp, reasons = nc.should_expand_seeds(c_fold, anc)
        self.assertTrue(exp)
        self.assertIn("fold_sign_disagreement", reasons)

    def test_advisory_judgment_pass_and_bijection_or_regression_warn(self):
        anc = _mock_metrics(0.691, [0.692, 0.691, 0.693], [0.687, 0.688, 0.686], [0.691, 0.690, 0.692])
        # Healthy candidate -> PASS
        j_ok = nc.judge_advisory(
            _mock_metrics(0.694, [0.694, 0.693, 0.695], [0.689, 0.689, 0.688], [0.693, 0.692, 0.694]), anc
        )
        self.assertEqual(j_ok["verdict"], "PASS")
        self.assertTrue(j_ok["advisory_only"])

        # t10-style bijection inflation collapse -> WARN
        j_bij = nc.judge_advisory(
            _mock_metrics(0.794, [0.700, 0.698, 0.699], [0.688, 0.687, 0.688], [0.705, 0.703, 0.704], uniq=16.1), anc
        )
        self.assertEqual(j_bij["verdict"], "WARN")
        self.assertTrue(any("bijection_inflation_collapse" in r for r in j_bij["reasons"]))
        self.assertTrue(any("bijection_overdispersion" in r for r in j_bij["reasons"]))

        # Sparse regression -> WARN
        j_reg = nc.judge_advisory(
            _mock_metrics(0.691, [0.684, 0.685, 0.684], [0.686, 0.687, 0.686], [0.690, 0.689, 0.690]), anc
        )
        self.assertEqual(j_reg["verdict"], "WARN")
        self.assertTrue(any("sparse_k1_4_regression" in r for r in j_reg["reasons"]))

    def test_confirm_ledger_quota_and_overuse_warning(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "ledger.json"
            dummy = {"verdict": "PASS", "deltas_vs_anchor": {}, "regime_stats": {}, "full_minus_sparse_gap": 0.0}
            r1 = nc.record_confirm_ledger(ledger, "batch-1", "c1", "sha-1", "e-1", "fold_4", dummy, max_per_batch=2)
            self.assertEqual((r1["total_confirmations"], r1["batch_distinct_count"]), (1, 1))
            r2 = nc.record_confirm_ledger(ledger, "batch-1", "c2", "sha-2", "e-2", "fold_4", dummy, max_per_batch=2)
            self.assertEqual((r2["total_confirmations"], r2["batch_distinct_count"]), (2, 2))
            # Same SHA in same batch allowed
            r2b = nc.record_confirm_ledger(ledger, "batch-1", "c2", "sha-2", "e-2", "fold_4", dummy, max_per_batch=2)
            self.assertEqual(r2b["batch_distinct_count"], 2)
            # 3rd distinct candidate in batch-1 rejected!
            with self.assertRaisesRegex(RuntimeError, "Holdout confirm quota exceeded"):
                nc.record_confirm_ledger(ledger, "batch-1", "c3", "sha-3", "e-3", "fold_4", dummy, max_per_batch=2)
            # Trigger >= 10 cumulative warning across new batches
            last = r2b
            for i in range(7):
                last = nc.record_confirm_ledger(ledger, f"batch-extra-{i}", f"cx-{i}", f"sha-x-{i}", f"e-x-{i}", "fold_4", dummy, max_per_batch=2, warn_total=10)
            self.assertEqual(last["total_confirmations"], 10)
            self.assertTrue(last["overuse_warning"])

    def test_run_confirmation_orchestration_and_dev_vs_confirm_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            anc_nb = p / "anc.ipynb"
            cand_nb = p / "cand.ipynb"
            anc_nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            cand_nb.write_text(_make_nb(["x = 2"]), encoding="utf-8")
            ledger = p / "confirm_ledger.json"

            calls = []

            def _fake_fit(bundle, ds, eval_folds, td_p):
                is_cand = bundle["entry"] == cand_nb

                def _ev(seeds, prev=None):
                    calls.append((is_cand, eval_folds, len(seeds)))
                    n = len(seeds)
                    if is_cand:
                        return _mock_metrics(0.790, [0.699] * n, [0.688] * n, [0.701] * n, uniq=16.0)
                    return _mock_metrics(0.691, [0.692] * n, [0.688] * n, [0.691] * n, uniq=12.4)

                return _ev

            with patch.object(nc, "load_verified_dataset", return_value={}), \
                 patch.object(nc, "_fit_bundle_evaluator", side_effect=_fake_fit):
                # 1. Dev mode: uses DEV_FOLDS, auto-expands 3->7, NEVER writes ledger!
                rep_dev = nc.run_confirmation(
                    cand_nb, mode="dev", batch_id="b1", anchor_path=anc_nb,
                    ledger_path=ledger, init_seeds=3, expand_seeds=7, verify_anchor_sha=False,
                )
                self.assertEqual(rep_dev["eval_folds"], [0, 1, 2, 3])
                self.assertTrue(rep_dev["expanded_seeds"])
                self.assertEqual(len(rep_dev["seeds_used"]), 7)
                self.assertEqual(rep_dev["judgment"]["verdict"], "WARN")
                self.assertIsNone(rep_dev["ledger"])
                self.assertFalse(ledger.exists())

                # 2. Confirm mode: uses CONFIRM_FOLD (4), writes ledger!
                rep_cf = nc.run_confirmation(
                    cand_nb, mode="confirm", batch_id="b1", anchor_path=anc_nb,
                    ledger_path=ledger, init_seeds=3, expand_seeds=7, verify_anchor_sha=False,
                )
                self.assertEqual(rep_cf["eval_folds"], [4])
                self.assertTrue(ledger.is_file())
                self.assertEqual(rep_cf["ledger"]["total_confirmations"], 1)
                self.assertIn("WARN", rep_cf["plain_summary"])

                # 3. Anchor SHA mismatch fails closed when verify_anchor_sha=True
                with self.assertRaisesRegex(ValueError, "Anchor 0.729 SHA-256 mismatch"):
                    nc.run_confirmation(cand_nb, mode="dev", anchor_path=anc_nb, verify_anchor_sha=True)


if __name__ == "__main__":
    unittest.main()
