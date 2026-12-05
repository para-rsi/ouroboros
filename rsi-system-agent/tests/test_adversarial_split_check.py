"""Offline unit tests for adversarial_split_check.py and launch_competition_rsi.py integration."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ADV_SCRIPT = REPO_ROOT / "scripts" / "adversarial_split_check.py"
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "launch_competition_rsi.py"


def _load_module(path: Path, name: str):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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

    def test_max_rows_cap_and_timeout_handling(self) -> None:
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
