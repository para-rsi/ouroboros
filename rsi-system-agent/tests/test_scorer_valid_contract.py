"""Regression tests for Host `valid=true/false` scorer contract across confirm tools & launcher."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_host_src(repo_root: Path) -> Path:
    """Locate sibling `rsi-research-host/src` across live checkout and `.worktrees/<name>` layouts."""
    configured = os.environ.get('RSI_TEST_HOST_SRC')
    if configured:
        return Path(configured).resolve(strict=True)
    for base in (repo_root.parent, repo_root.parent.parent):
        cand = base / "rsi-research-host" / "src"
        if (cand / "rsi_ml" / "candidate_evaluation.py").is_file():
            return cand
    return repo_root.parent / "rsi-research-host" / "src"


HOST_SRC = _resolve_host_src(REPO_ROOT)
HOST_TOOLS_DIR = REPO_ROOT / "integrations" / "kaggle-auto"
for _p in (str(HOST_TOOLS_DIR), str(HOST_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from host_tools import enveda_confirm as ec
from host_tools import ntl_confirm as nc


def _load_launcher_module(path: Path):
    spec = spec_from_file_location("launch_competition_rsi_contract_test", path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_nb(cells: list[str]) -> str:
    return json.dumps(
        {
            "cells": [{"cell_type": "code", "metadata": {}, "source": [c]} for c in cells],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )


def _mock_ntl_metrics(full: float, sparse: list[float], singleton: list[float], mixed: list[float]) -> dict:
    seeds = [str(s) for s in nc.SEED_POOL[: len(sparse)]]
    return {
        "full_k18": full,
        "mean_uniq_pred_per_prompt_k18": 12.4,
        "sparse_k1_4_by_seed": dict(zip(seeds, sparse)),
        "singleton_k1_by_seed": dict(zip(seeds, singleton)),
        "mixed_753053_by_seed": dict(zip(seeds, mixed)),
        "sparse_by_fold_mean": {"0": sum(sparse) / len(sparse)},
        "static_risks": [],
        "source_counts": {"dataset_sources": 0, "kernel_sources": 0, "model_sources": 0},
        "params": {},
    }


class ScorerValidContractTests(unittest.TestCase):
    def setUp(self):
        self.launcher = _load_launcher_module(REPO_ROOT / "scripts" / "launch_competition_rsi.py")

    def test_validate_scorer_result_contract_positive_negative_and_ok_without_valid(self):
        v = self.launcher.validate_scorer_result_contract

        # Positive valid=True passes
        val = v({"ok": True, "valid": True, "official_balanced_accuracy": 0.690793}, metric="official_balanced_accuracy")
        self.assertAlmostEqual(val, 0.690793)

        # Negative valid=False rejected in positive mode, accepted in expect_valid=False mode
        with self.assertRaisesRegex(ValueError, "valid=true"):
            v({"ok": False, "valid": False, "official_balanced_accuracy": None}, metric="official_balanced_accuracy")
        self.assertIsNone(
            v(
                {"ok": False, "valid": False, "official_balanced_accuracy": None},
                metric="official_balanced_accuracy",
                expect_valid=False,
            )
        )

        # Missing `valid` with `ok=True` MUST be intercepted with explicit message
        with self.assertRaisesRegex(ValueError, "ok=true without valid=true"):
            v({"ok": True, "official_balanced_accuracy": 0.690793}, metric="official_balanced_accuracy")

        # Missing `valid` with `ok=False` rejected in negative contract check
        with self.assertRaisesRegex(ValueError, "ok=false without valid=false"):
            v({"ok": False, "official_balanced_accuracy": None}, metric="official_balanced_accuracy", expect_valid=False)

        # Bool metric or NaN rejected (matching Host candidate_evaluation.validate_result)
        with self.assertRaisesRegex(ValueError, "finite official_balanced_accuracy"):
            v({"valid": True, "official_balanced_accuracy": True}, metric="official_balanced_accuracy")
        with self.assertRaisesRegex(ValueError, "finite official_balanced_accuracy"):
            v({"valid": True, "official_balanced_accuracy": float("nan")}, metric="official_balanced_accuracy")

    def test_preflight_blocks_ok_only_scorer_and_passes_valid_scorer_static_and_live(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cand = p / "cand.zip"
            cand.write_bytes(b"dummy")

            broken_scorer = p / "broken_scorer.py"
            broken_scorer.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--candidate', required=True)\n"
                "ap.add_argument('--output', required=True)\n"
                "a = ap.parse_args()\n"
                "Path(a.output).write_text(json.dumps({'ok': True, 'official_balanced_accuracy': 0.690793}))\n",
                encoding="utf-8",
            )
            broken_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(broken_scorer), "--candidate", "{candidate}", "--output", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            with self.assertRaisesRegex(RuntimeError, 'without any "valid" field'):
                self.launcher._preflight_score_command_contract(broken_cfg)

            fixed_scorer = p / "fixed_scorer.py"
            fixed_scorer.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--candidate', required=True)\n"
                "ap.add_argument('--output', required=True)\n"
                "a = ap.parse_args()\n"
                "Path(a.output).write_text(json.dumps({'ok': True, 'valid': True, 'official_balanced_accuracy': 0.690793}))\n",
                encoding="utf-8",
            )
            fixed_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(fixed_scorer), "--candidate", "{candidate}", "--output", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            res_static = self.launcher._preflight_score_command_contract(fixed_cfg)
            self.assertTrue(res_static["ok"])
            self.assertEqual(res_static["live_probe"]["status"], "skipped")

            res_live = self.launcher._preflight_score_command_contract(fixed_cfg, probe_candidate=cand)
            self.assertTrue(res_live["ok"])
            self.assertEqual(res_live["live_probe"]["status"], "pass")
            self.assertAlmostEqual(res_live["live_probe"]["value"], 0.690793)

            # Live probe also rejects a delegating wrapper whose child omits `valid`
            wrapper = p / "delegate_wrapper.py"
            wrapper.write_text(
                "import subprocess, sys\n"
                f"raise SystemExit(subprocess.run([sys.executable, {str(broken_scorer)!r}, *sys.argv[1:]]).returncode)\n",
                encoding="utf-8",
            )
            wrap_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(wrapper), "--candidate", "{candidate}", "--output", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            # Static check does not false-positive on a thin delegating wrapper
            self.assertTrue(self.launcher._preflight_score_command_contract(wrap_cfg)["ok"])
            # Live probe catches the downstream missing `valid`
            with self.assertRaisesRegex(ValueError, "ok=true without valid=true"):
                self.launcher._preflight_score_command_contract(wrap_cfg, probe_candidate=cand)

            # P0-1: dict(valid=True, ...) keyword form MUST pass both static and live checks
            kw_scorer = p / "kw_scorer.py"
            kw_scorer.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--candidate', required=True)\n"
                "ap.add_argument('--output', required=True)\n"
                "a = ap.parse_args()\n"
                "Path(a.output).write_text(json.dumps(dict(valid=True, official_balanced_accuracy=0.5)))\n",
                encoding="utf-8",
            )
            kw_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(kw_scorer), "--candidate", "{candidate}", "--output", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            res_kw_static = self.launcher._preflight_score_command_contract(kw_cfg)
            self.assertTrue(res_kw_static["ok"])
            res_kw_live = self.launcher._preflight_score_command_contract(kw_cfg, probe_candidate=cand)
            self.assertAlmostEqual(res_kw_live["live_probe"]["value"], 0.5)

            # P0-1: Non-Python wrapper commands carrying `.py` option values (e.g. `--entry=solution.py`) MUST pass
            sh_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": ["wrapper.sh", "--entry=solution.py", "{candidate}", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            res_sh = self.launcher._preflight_score_command_contract(sh_cfg)
            self.assertTrue(res_sh["ok"])
            self.assertEqual(res_sh["checked_scripts"], [])

            # P0-1: Forwarding Python wrapper that loads & dumps JSON without constructing a dict MUST pass static check
            fwd_wrapper = p / "forward_wrapper.py"
            fwd_wrapper.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "data = json.loads(Path(sys.argv[1]).read_text())\n"
                "Path(sys.argv[2]).write_text(json.dumps(data))\n",
                encoding="utf-8",
            )
            fwd_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(fwd_wrapper), "{candidate}", "{output}"],
                    "timeout_seconds": 30,
                }
            }
            self.assertTrue(self.launcher._preflight_score_command_contract(fwd_cfg)["ok"])

            # Missing placeholders blocked
            bad_ph_cfg = {
                "evaluation": {
                    "metric": "official_balanced_accuracy",
                    "command": [sys.executable, "-B", str(fixed_scorer), "--candidate", "{candidate}"],
                }
            }
            with self.assertRaisesRegex(RuntimeError, r"\{candidate\} and \{output\}"):
                self.launcher._preflight_score_command_contract(bad_ph_cfg)

    def test_launcher_main_blocks_broken_score_command_before_staging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            baseline = root / "baseline"
            baseline.mkdir()
            goal = root / "GOAL.md"
            goal.write_text("# Goal\n", encoding="utf-8")
            broken = root / "broken_eval.py"
            broken.write_text(
                "import json\n"
                "def emit(p):\n"
                "    p.write_text(json.dumps({'ok': True, 'official_balanced_accuracy': 0.7}))\n",
                encoding="utf-8",
            )
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "metric": "official_balanced_accuracy",
                        "score_command": [
                            sys.executable, "-B", str(broken),
                            "--candidate", "{candidate}", "--output", "{output}",
                        ],
                    }
                ),
                encoding="utf-8",
            )
            argv = [
                "--competition", "fixture-comp",
                "--run-dir", str(root / "run1"),
                "--baseline-dir", str(baseline),
                "--goal-md", str(goal),
                "--spec", str(spec_path),
                "--gpu-mib", "0", "--blank-m", "--offline-dry-run",
                "--no-prior-art-skill", "--no-auto-prior-art", "--no-public-kernels-scout",
            ]
            with (
                patch.multiple(
                    self.launcher,
                    _preflight_four_point=lambda *a, **kw: {},
                    _ensure_gpu_runtime_and_probe=lambda *a, **kw: {},
                    _run_preflight_and_director_validate=lambda *a, **kw: {},
                ),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, 'without any "valid" field'):
                    self.launcher.main(argv)

    def test_ntl_confirm_emits_host_valid_true_and_false_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            anc_nb = p / "anc.ipynb"
            cand_nb = p / "cand.ipynb"
            anc_nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            cand_nb.write_text(_make_nb(["x = 2"]), encoding="utf-8")
            out_ok = p / "ok.json"
            out_err = p / "err.json"

            def _fake_fit(bundle, ds, eval_folds, td_p):
                def _ev(seeds, prev=None):
                    n = len(seeds)
                    return _mock_ntl_metrics(0.691, [0.6908] * n, [0.689] * n, [0.690] * n)
                return _ev

            with (
                patch.object(nc, "load_verified_dataset", return_value={}),
                patch.object(nc, "_fit_bundle_evaluator", side_effect=_fake_fit),
            ):
                rep = nc.run_confirmation(
                    cand_nb, mode="dev", anchor_path=anc_nb, ledger_path=p / "ledger.json", verify_anchor_sha=False
                )
            self.assertIs(rep["valid"], True)
            self.assertIs(rep["ok"], True)
            self.assertEqual(rep["metric"], "official_balanced_accuracy")
            self.assertAlmostEqual(rep["official_balanced_accuracy"], 0.6908)
            self.launcher.validate_scorer_result_contract(rep, metric="official_balanced_accuracy", expect_valid=True)

            # P1-quick-1: Verify exact compatibility with real Host candidate_evaluation.validate_result (never silently skipped)
            self.assertTrue(
                (HOST_SRC / "rsi_ml" / "candidate_evaluation.py").is_file(),
                f"Expected sibling rsi-research-host under {HOST_SRC}",
            )
            from rsi_ml.candidate_evaluation import validate_result as host_validate_result
            host_val = host_validate_result(rep, {"metric": "official_balanced_accuracy"})
            self.assertAlmostEqual(host_val, 0.6908)

            # Negative CLI path writes explicit valid=False JSON when output target is absent
            with patch.object(nc, "run_confirmation", side_effect=ValueError("synthetic failure")):
                with self.assertRaisesRegex(ValueError, "synthetic failure"):
                    nc.main(["--candidate", str(cand_nb), "--output-json", str(out_err)])
            err_doc = json.loads(out_err.read_text(encoding="utf-8"))
            self.assertIs(err_doc["valid"], False)
            self.assertIs(err_doc["ok"], False)
            self.assertIsNone(err_doc["official_balanced_accuracy"])
            self.assertIn("synthetic failure", err_doc["error"])
            self.launcher.validate_scorer_result_contract(
                err_doc, metric="official_balanced_accuracy", expect_valid=False
            )
            with self.assertRaisesRegex(ValueError, "valid=true"):
                host_validate_result(err_doc, {"metric": "official_balanced_accuracy"})

            # Positive CLI path writes valid=True JSON
            with patch.object(nc, "run_confirmation", return_value=rep), redirect_stdout(StringIO()):
                rc = nc.main(["--candidate", str(cand_nb), "--output-json", str(out_ok)])
            self.assertEqual(rc, 0)
            orig_ok_bytes = out_ok.read_bytes()
            ok_doc = json.loads(orig_ok_bytes.decode("utf-8"))
            self.assertIs(ok_doc["valid"], True)

            # P0-2: Failing rerun targeting existing non-empty receipt MUST NOT overwrite it
            with patch.object(nc, "run_confirmation", side_effect=FileNotFoundError("missing rerun candidate")):
                with self.assertRaisesRegex(FileNotFoundError, "missing rerun candidate"):
                    nc.main(["--candidate", str(p / "missing.ipynb"), "--output-json", str(out_ok)])
            self.assertEqual(out_ok.read_bytes(), orig_ok_bytes)

            # P0-2: Empty 0-byte placeholder file SHOULD still receive valid=False JSON on failure
            out_empty = p / "empty.json"
            out_empty.write_bytes(b"")
            with patch.object(nc, "run_confirmation", side_effect=ValueError("empty placeholder fail")):
                with self.assertRaisesRegex(ValueError, "empty placeholder fail"):
                    nc.main(["--candidate", str(cand_nb), "--output-json", str(out_empty)])
            self.assertIs(json.loads(out_empty.read_text(encoding="utf-8"))["valid"], False)

    def test_enveda_confirm_emits_host_valid_true_and_false_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            run_dir = p / "r"
            run_dir.mkdir()
            out_err = p / "enveda_err.json"

            fake_ruler = {
                "tier": "dev", "gt_path": p / "gt.parquet", "gt_sha256": "a",
                "proof_sha256": "b", "overlay_verification_sha256": "c",
                "anchor_submission_csv": p / "anc.csv", "anchor_submission_sha256": "d",
            }
            fake_prov = {
                "run_dir": run_dir, "bundle_path": p / "b.ipynb", "entry_sha256": "e",
                "bundle_sha256": "f", "upload_dir": None, "mid_slug": "", "assets_sha256": {},
                "submission_csv": p / "anc.csv", "submission_csv_sha256": "d",
                "provenance_kind": "receipt", "launch_log": None, "overlay_verified": True, "diagnostics": {},
            }
            fake_pm = {
                "m1": {"rr": 0.5, "rank": 2, "h1": 0, "h5": 1, "h25": 1, "source_group": "g1", "is_np": True, "fold": 0, "top1_ik14": "A"}
            }
            fake_pd = SimpleNamespace(read_parquet=lambda _p: [1])
            with (
                patch.object(ec, "verify_ruler_integrity", return_value=fake_ruler),
                patch.object(ec, "verify_run_dir", return_value=fake_prov),
                patch.object(ec, "_load_scoring_deps", return_value=(None, fake_pd, None, "2026.03.3")),
                patch.object(ec, "score_submission_official", return_value=(fake_pm, 0.5)),
            ):
                rep = ec.run_confirmation(run_dir, mode="dev", data_root=p, ledger_path=p / "l.json", verify_anchor_sha=False)
            self.assertIs(rep["valid"], True)
            self.assertIs(rep["ok"], True)
            self.assertEqual(rep["metric"], "mrr_at_25")
            self.assertAlmostEqual(rep["mrr_at_25"], 0.5)
            self.launcher.validate_scorer_result_contract(rep, metric="mrr_at_25", expect_valid=True)
            from rsi_ml.candidate_evaluation import validate_result as host_validate_result
            self.assertAlmostEqual(host_validate_result(rep, {"metric": "mrr_at_25"}), 0.5)

            # Negative CLI path writes explicit valid=False JSON when target does not exist
            with patch.object(ec, "run_confirmation", side_effect=RuntimeError("enveda boom")):
                with self.assertRaisesRegex(RuntimeError, "enveda boom"):
                    ec.main(["--run-dir", str(run_dir), "--output-json", str(out_err)])
            err_doc = json.loads(out_err.read_text(encoding="utf-8"))
            self.assertIs(err_doc["valid"], False)
            self.assertIs(err_doc["ok"], False)
            self.assertIsNone(err_doc["mrr_at_25"])
            self.assertIn("enveda boom", err_doc["error"])

            # P1-quick-2: Invalid --max-per-batch 3 writes valid=False receipt to a new output path
            out_cap_err = p / "enveda_cap_err.json"
            with self.assertRaisesRegex(ValueError, "max_per_batch"):
                ec.main(["--run-dir", str(run_dir), "--mode", "confirm", "--max-per-batch", "3", "--output-json", str(out_cap_err)])
            cap_doc = json.loads(out_cap_err.read_text(encoding="utf-8"))
            self.assertIs(cap_doc["valid"], False)
            self.assertIs(cap_doc["ok"], False)
            self.assertIsNone(cap_doc["mrr_at_25"])
            self.assertIn("max_per_batch", cap_doc["error"])

            # P0-2: Failing rerun targeting existing non-empty receipt MUST NOT overwrite it
            out_ok = p / "enveda_ok.json"
            with patch.object(ec, "run_confirmation", return_value=rep), redirect_stdout(StringIO()):
                self.assertEqual(ec.main(["--run-dir", str(run_dir), "--output-json", str(out_ok)]), 0)
            orig_ok_bytes = out_ok.read_bytes()
            with patch.object(ec, "run_confirmation", side_effect=RuntimeError("enveda rerun fail")):
                with self.assertRaisesRegex(RuntimeError, "enveda rerun fail"):
                    ec.main(["--run-dir", str(p / "missing_run"), "--output-json", str(out_ok)])
            self.assertEqual(out_ok.read_bytes(), orig_ok_bytes)
            with self.assertRaisesRegex(ValueError, "max_per_batch"):
                ec.main(["--run-dir", str(run_dir), "--mode", "confirm", "--max-per-batch", "3", "--output-json", str(out_ok)])
            self.assertEqual(out_ok.read_bytes(), orig_ok_bytes)


if __name__ == "__main__":
    unittest.main()
