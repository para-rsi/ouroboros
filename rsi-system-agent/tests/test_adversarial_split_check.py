"""Offline unit tests for adversarial_split_check.py and launch_competition_rsi.py integration.

Designed to collect and run non-ML tests cleanly under the base Agent venv
(without numpy/pandas/sklearn), while running full tabular/model tests in
environments that provide ML dependencies (e.g. rsi-research-host/.venv).
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
    import pandas as pd
    import sklearn.ensemble  # noqa: F401

    HAS_ML_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    HAS_ML_DEPS = False

REPO_ROOT = Path(__file__).resolve().parent.parent
ADV_SCRIPT = REPO_ROOT / "scripts" / "adversarial_split_check.py"
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "launch_competition_rsi.py"


def _load_module(path: Path, name: str):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AdversarialSplitCheckCoreTests(unittest.TestCase):
    """Stdlib-only tests that MUST pass in base Agent CI (without numpy/pandas)."""

    def setUp(self) -> None:
        self.adv = _load_module(ADV_SCRIPT, "test_adversarial_split_check_core_mod")
        self.launcher = _load_module(LAUNCHER_SCRIPT, "test_launcher_adv_core_mod")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        self.goal = self.root / "GOAL.md"
        self.goal.write_text("# Goal\n", encoding="utf-8")

    def test_non_tabular_directory_skips_gracefully(self) -> None:
        img_tr = self.root / "train_images"
        img_te = self.root / "test_images"
        img_tr.mkdir()
        img_te.mkdir()
        (img_tr / "a.jpg").write_bytes(b"\xff\xd8\xff\xe0dummy")
        (img_te / "b.jpg").write_bytes(b"\xff\xd8\xff\xe0dummy")
        out_p = self.root / "ADVERSARIAL_CHECK.json"

        with redirect_stdout(StringIO()):
            rc = self.adv.main(["--train", str(img_tr), "--test", str(img_te), "--output", str(out_p)])
        self.assertEqual(rc, 0)
        data = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "skipped_unsupported_modality")
        self.assertIsNone(data["auc"])

    def test_missing_explicit_path_returns_error_not_skip(self) -> None:
        te_dir = self.root / "te_dir"
        te_dir.mkdir()
        missing = self.root / "does_not_exist.csv"
        out_p = self.root / "ADVERSARIAL_CHECK.json"

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            rc = self.adv.main(["--train", str(missing), "--test", str(te_dir), "--output", str(out_p)])
        self.assertEqual(rc, 1)
        data = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "error")
        self.assertIn("path_not_found", data["reason"])

    def test_launcher_rejects_subprocess_error_even_with_stale_or_ok_report(self) -> None:
        tr_p = self.root / "train.csv"
        te_p = self.root / "test.csv"
        tr_p.write_text("a\n1\n2\n3\n", encoding="utf-8")
        te_p.write_text("a\n1\n2\n3\n", encoding="utf-8")
        run_dir = self.root / "run-sub-fail"
        run_dir.mkdir()
        out_p = run_dir / "ADVERSARIAL_CHECK.json"
        out_p.write_text(json.dumps({"status": "ok", "auc": 0.5}), encoding="utf-8")

        def _fake_fail(cmd, **kwargs):
            # Simulate a crashed subprocess that wrote an error or left bad status with rc=1
            out_p.write_text(json.dumps({"status": "ok", "auc": None}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="crash")

        args = SimpleNamespace(
            train_data=tr_p,
            test_data=te_p,
            adversarial_warn=0.75,
            adversarial_block=0.90,
            ack_adversarial_shift="",
            adversarial_target_col=[],
            host_python=Path("/nonexistent/python"),
        )
        # Force subprocess branch by hiding pandas inside _run_adversarial_split_preflight
        with (
            patch.dict(sys.modules, {"pandas": None}),
            patch.object(self.launcher.subprocess, "run", side_effect=_fake_fail),
        ):
            with self.assertRaisesRegex(RuntimeError, r"rc=1"):
                self.launcher._run_adversarial_split_preflight(args, run_dir)


@unittest.skipUnless(HAS_ML_DEPS, "requires pandas/numpy/sklearn (run under host venv)")
class AdversarialSplitCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adv = _load_module(ADV_SCRIPT, "test_adversarial_split_check_mod")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _make_iid_frames(self, n_train: int = 300, n_test: int = 300):
        rng = np.random.default_rng(123)
        n = n_train + n_test
        hours = rng.integers(0, 24, size=n)
        df = pd.DataFrame(
            {
                "num_a": rng.normal(0.0, 1.0, size=n),
                "num_b": rng.uniform(-5.0, 5.0, size=n),
                "cat_low": rng.choice(["alpha", "beta", "gamma"], size=n),
                "const_col": ["same"] * n,
                "event_time": [f"2026-11-10 {h:02d}:15:00" for h in hours],
            }
        )
        tr = df.iloc[:n_train].copy()
        tr["target"] = rng.integers(0, 2, size=n_train)
        te = df.iloc[n_train:].copy()
        return tr, te

    def test_iid_table_passes_near_random_auc(self) -> None:
        tr, te = self._make_iid_frames()
        tr_p = self.root / "train.csv"
        te_p = self.root / "test.csv"
        out_p = self.root / "ADVERSARIAL_CHECK.json"
        tr.to_csv(tr_p, index=False)
        te.to_csv(te_p, index=False)

        with redirect_stdout(StringIO()):
            rc = self.adv.main(
                [
                    "--train", str(tr_p),
                    "--test", str(te_p),
                    "--target-col", "target",
                    "--output", str(out_p),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(out_p.is_file())
        data = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertIsNotNone(data["auc"])
        self.assertLess(data["auc"], 0.65)
        self.assertIn("const_col", data["skipped_constant_columns"])
        self.assertIn(data["backend"], ("lightgbm", "sklearn_hist_gbdt"))

    def test_time_window_shift_blocks_and_locates_column_then_ack_allows(self) -> None:
        tr, te = self._make_iid_frames(n_train=250, n_test=250)
        rng = np.random.default_rng(7)
        tr["event_time"] = [f"2026-11-10 {int(h):02d}:30:00" for h in rng.integers(0, 12, size=len(tr))]
        te["event_time"] = [f"2026-11-10 {int(h):02d}:30:00" for h in rng.integers(12, 24, size=len(te))]
        tr_p = self.root / "train.parquet"
        te_p = self.root / "test.parquet"
        out_p = self.root / "ADVERSARIAL_CHECK.json"
        tr.to_parquet(tr_p, index=False)
        te.to_parquet(te_p, index=False)

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            rc_blocked = self.adv.main(
                ["--train", str(tr_p), "--test", str(te_p), "--output", str(out_p)]
            )
        self.assertEqual(rc_blocked, 2)
        blocked = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(blocked["status"], "blocked")
        self.assertGreater(blocked["auc"], 0.95)
        self.assertEqual(blocked["top_columns"][0], "event_time")

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            rc_ack = self.adv.main(
                [
                    "--train", str(tr_p),
                    "--test", str(te_p),
                    "--ack-adversarial-shift", "confirmed time-ordered rolling CV split",
                    "--output", str(out_p),
                ]
            )
        self.assertEqual(rc_ack, 0)
        acked = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(acked["status"], "acknowledged")
        self.assertEqual(acked["ack_reason"], "confirmed time-ordered rolling CV split")

    def test_nested_list_columns_and_mixed_tz_datetimes_succeed(self) -> None:
        rng = np.random.default_rng(42)
        tr = pd.DataFrame(
            {
                "num": rng.normal(size=60),
                "peaks": [[float(i), float(i + 1)] for i in range(60)],
                "ts_mixed": [
                    f"2026-12-01T{i % 6:02d}:00:00+00:00" if i % 2 == 0 else f"2026-12-01T{(i % 6) + 8:02d}:00:00+08:00"
                    for i in range(60)
                ],
            }
        )
        te = pd.DataFrame(
            {
                "num": rng.normal(size=60),
                "peaks": [[float(i), float(i + 2)] for i in range(60)],
                "ts_mixed": [
                    f"2026-12-01T{i % 6:02d}:00:00+00:00" if i % 2 == 0 else f"2026-12-01T{(i % 6) + 8:02d}:00:00+08:00"
                    for i in range(60)
                ],
            }
        )
        tr_p = self.root / "nested_tr.parquet"
        te_p = self.root / "nested_te.parquet"
        tr.to_parquet(tr_p, index=False)
        te.to_parquet(te_p, index=False)

        res = self.adv.run_adversarial_split_check(tr_p, te_p)
        self.assertIn(res["status"], ("ok", "warning"))
        self.assertIn("peaks", res["skipped_nested_columns"])
        self.assertIsNotNone(res["auc"])

    def test_chunked_csv_dtype_promotion_from_int_to_float(self) -> None:
        # Chunk 1 (>50k rows would normally trigger chunks; patch small_limit via large synthetic or chunksize)
        rows = ["val,grp\n"]
        for i in range(60):
            rows.append(f"{i},a\n")
        for i in range(60):
            rows.append(f"{i + 0.5},b\n")
        csv_p = self.root / "mixed_chunk.csv"
        csv_p.write_text("".join(rows), encoding="utf-8")

        orig_read_csv = pd.read_csv

        def _chunked_read_csv(path, sep=",", **kwargs):
            if "chunksize" in kwargs:
                kwargs["chunksize"] = 40
            return orig_read_csv(path, sep=sep, **kwargs)

        fake_stat = SimpleNamespace(st_size=128 * 1024 * 1024)
        with (
            patch.object(Path, "stat", return_value=fake_stat),
            patch.object(pd, "read_csv", side_effect=_chunked_read_csv),
        ):
            df = self.adv._sample_csv(csv_p, ",", max_rows=50, seed=42, deadline=self.adv.time.monotonic() + 30.0)
        self.assertEqual(len(df), 50)
        self.assertTrue(pd.api.types.is_numeric_dtype(df["val"]))

    def test_max_rows_cap_and_timeout_and_attribution_timeout_preserves_auc(self) -> None:
        tr, te = self._make_iid_frames(n_train=200, n_test=200)
        tr_p = self.root / "tr.csv"
        te_p = self.root / "te.csv"
        tr.to_csv(tr_p, index=False)
        te.to_csv(te_p, index=False)
        res = self.adv.run_adversarial_split_check(tr_p, te_p, max_rows=80)
        self.assertEqual(res["n_train_rows"], 80)
        self.assertEqual(res["n_test_rows"], 80)

        with patch.object(self.adv, "_fit_and_score", side_effect=self.adv._CheckTimeout("timed out")):
            to_res = self.adv.run_adversarial_split_check(tr_p, te_p, timeout_seconds=5)
        self.assertEqual(to_res["status"], "timeout")

        # Main AUC = 1.0 must STILL block even if attribution times out afterwards
        tr_s = pd.DataFrame({"x": np.zeros(80), "y": np.arange(80)})
        te_s = pd.DataFrame({"x": np.ones(80), "y": np.arange(80)})
        tr_sp = self.root / "tr_s.csv"
        te_sp = self.root / "te_s.csv"
        tr_s.to_csv(tr_sp, index=False)
        te_s.to_csv(te_sp, index=False)
        with patch.object(self.adv, "_single_feature_auc", side_effect=self.adv._CheckTimeout("attr timeout")):
            blk = self.adv.run_adversarial_split_check(tr_sp, te_sp)
        self.assertEqual(blk["status"], "blocked")
        self.assertGreater(blk["auc"], 0.95)


@unittest.skipUnless(HAS_ML_DEPS, "requires pandas/numpy/sklearn (run under host venv)")
class LauncherAdversarialIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.launcher = _load_module(LAUNCHER_SCRIPT, "test_launcher_adv_mod")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        self.goal = self.root / "GOAL.md"
        self.goal.write_text("# Goal\n", encoding="utf-8")

    def _launch(self, run_dir: Path, *extra_args: str) -> dict:
        argv = [
            "--competition", "demo-tab-comp",
            "--run-dir", str(run_dir),
            "--baseline-dir", str(self.baseline),
            "--goal-md", str(self.goal),
            "--gpu-mib", "0",
            "--blank-m",
            "--no-prior-art-skill",
            "--no-auto-prior-art",
            "--no-public-kernels-scout",
            "--offline-dry-run",
            *extra_args,
        ]
        runner = SimpleNamespace(discover_competition_runs=Mock(return_value=[]))
        with (
            patch.multiple(
                self.launcher,
                _preflight_four_point=lambda *a, **kw: {},
                _ensure_gpu_runtime_and_probe=lambda *a, **kw: {},
                _run_preflight_and_director_validate=lambda *a, **kw: {},
            ),
            patch.dict(sys.modules, {"plugins.u_runner": runner}),
            redirect_stdout(StringIO()) as out,
            redirect_stderr(StringIO()),
        ):
            rc = self.launcher.main(argv)
            self.assertEqual(rc, 0)
        return json.loads(out.getvalue())

    def test_launcher_blocks_shifted_split_and_allows_with_ack(self) -> None:
        rng = np.random.default_rng(11)
        tr = pd.DataFrame(
            {
                "f1": rng.normal(size=200),
                "ts": [f"2026-12-01 {int(h):02d}:00:00" for h in rng.integers(0, 10, size=200)],
            }
        )
        te = pd.DataFrame(
            {
                "f1": rng.normal(size=200),
                "ts": [f"2026-12-01 {int(h):02d}:00:00" for h in rng.integers(14, 24, size=200)],
            }
        )
        tr_p = self.root / "train.csv"
        te_p = self.root / "test.csv"
        tr.to_csv(tr_p, index=False)
        te.to_csv(te_p, index=False)

        run_blocked = self.root / "run-blocked"
        with self.assertRaisesRegex(RuntimeError, r"BLOCKED.*ts"):
            self._launch(run_blocked, "--train-data", str(tr_p), "--test-data", str(te_p))
        self.assertTrue((run_blocked / "ADVERSARIAL_CHECK.json").is_file())

        run_acked = self.root / "run-acked"
        summary = self._launch(
            run_acked,
            "--train-data", str(tr_p),
            "--test-data", str(te_p),
            "--ack-adversarial-shift", "intentional future-horizon split",
        )
        self.assertEqual(summary["preflight"]["adversarial_split_check"]["status"], "acknowledged")
        self.assertTrue(any("intentional future-horizon split" in w for w in summary["warnings"]))

    def test_launcher_skips_non_tabular_dir_without_blocking(self) -> None:
        d1 = self.root / "audio_tr"
        d2 = self.root / "audio_te"
        d1.mkdir()
        d2.mkdir()
        (d1 / "clip1.wav").write_bytes(b"RIFF")
        (d2 / "clip2.wav").write_bytes(b"RIFF")

        run_dir = self.root / "run-audio"
        summary = self._launch(run_dir, "--train-data", str(d1), "--test-data", str(d2))
        self.assertEqual(
            summary["preflight"]["adversarial_split_check"]["status"],
            "skipped_unsupported_modality",
        )


if __name__ == "__main__":
    unittest.main()
