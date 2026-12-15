"""Unit tests for MLE-Bench catalog, official medal thresholds, grade loading, and report aggregation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from board.mlebench import (
    DEFAULT_MLEBENCH_SOURCE_DIR,
    MleBenchCatalog,
    build_mlebench_report,
    compute_human_rank_pct,
    compute_mlebench_thresholds_from_csv,
    load_mlebench_grade_for_run,
)
from board.parser import normalize_competition


class MleBenchTests(unittest.TestCase):
    def test_normalize_competition_extracts_mcp_and_eval_slug(self) -> None:
        self.assertEqual(
            normalize_competition(
                "runs/phase1-aerial-cactus-identification-D",
                {"mcp": {"binding": {"competition": "aerial-cactus-identification"}}},
            ),
            "aerial-cactus-identification",
        )
        self.assertEqual(
            normalize_competition(
                "runs/leaf-classification-42",
                {
                    "evaluation": {
                        "command": ["python", "benchmark_tools.py", "score", "--slug", "leaf-classification"]
                    }
                },
            ),
            "leaf-classification",
        )

    def test_compute_thresholds_matches_official_mlebench_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1000-team higher-is-better leaderboard (score = 1000 - rank + 1)
            lb_max = Path(tmp) / "lb_max.csv"
            lines = ["teamId,score"] + [f"{r},{1000 - r + 1:.2f}" for r in range(1, 1001)]
            lb_max.write_text("\n".join(lines), encoding="utf-8")
            th = compute_mlebench_thresholds_from_csv(lb_max)
            assert th is not None
            self.assertFalse(th["is_lower_better"])
            self.assertEqual(th["num_teams"], 1000)
            # 1000 teams -> gold pos 12 (989.0), silver pos 50 (951.0), bronze pos 100 (901.0), median 500.5
            self.assertAlmostEqual(th["gold_threshold"], 989.0)
            self.assertAlmostEqual(th["silver_threshold"], 951.0)
            self.assertAlmostEqual(th["bronze_threshold"], 901.0)
            self.assertAlmostEqual(th["median_threshold"], 500.5)

            # 1000-team lower-is-better leaderboard (score = rank * 0.001)
            lb_min = Path(tmp) / "lb_min.csv"
            min_lines = ["teamId,score"] + [f"{r},{r * 0.001:.5f}" for r in range(1, 1001)]
            lb_min.write_text("\n".join(min_lines), encoding="utf-8")
            th_min = compute_mlebench_thresholds_from_csv(lb_min)
            assert th_min is not None
            self.assertTrue(th_min["is_lower_better"])
            self.assertEqual(th_min["num_teams"], 1000)
            self.assertAlmostEqual(th_min["gold_threshold"], 0.012, places=5)
            self.assertAlmostEqual(th_min["silver_threshold"], 0.050, places=5)
            self.assertAlmostEqual(th_min["bronze_threshold"], 0.100, places=5)
            self.assertAlmostEqual(th_min["median_threshold"], 0.5005, places=5)

    def test_load_grade_official_and_meta_private_and_build_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            (data_dir / "leaf-classification" / "prepared" / "public").mkdir(parents=True)
            (data_dir / "tabular-playground-series-dec-2021" / "prepared" / "public").mkdir(parents=True)

            # 1) Official grade inside exp_dir
            ab_batch = root / "rsi-mlebench-lite-ab-20261201"
            tps_exp = ab_batch / "runs" / "tabular-playground-series-dec-2021-42"
            (tps_exp / "run").mkdir(parents=True)
            (tps_exp / "OFFICIAL_GRADE.json").write_text(
                json.dumps(
                    {
                        "competition_id": "tabular-playground-series-dec-2021",
                        "score": 0.96344,
                        "gold_threshold": 0.9566,
                        "silver_threshold": 0.95658,
                        "bronze_threshold": 0.95658,
                        "median_threshold": 0.95342,
                        "any_medal": True,
                        "gold_medal": True,
                        "silver_medal": False,
                        "bronze_medal": False,
                        "above_median": True,
                        "valid_submission": True,
                        "is_lower_better": False,
                    }
                ),
                encoding="utf-8",
            )
            (ab_batch / "operator").mkdir(parents=True)
            (ab_batch / "operator" / "HOLD_NEXT.json").write_text(
                json.dumps({"reason": "User held", "held": ["dog-breed-identification-2026"]}),
                encoding="utf-8",
            )

            og, _ = load_mlebench_grade_for_run(str(tps_exp), str(tps_exp / "run"))
            assert og is not None
            self.assertEqual(og["medal"], "gold")
            self.assertEqual(og["source"], "official")

            # 2) Private grade inside sibling -meta dir (lite6 layout)
            l6_exp = root / "rsi-mlebench-lite6-20261117" / "runs" / "phase1-aerial-cactus-identification-D"
            l6_meta = root / "rsi-mlebench-lite6-20261117" / "runs" / "phase1-aerial-cactus-identification-D-meta"
            (l6_exp / "run").mkdir(parents=True)
            l6_meta.mkdir(parents=True)
            (l6_meta / "PRIVATE_GRADE.json").write_text(
                json.dumps(
                    {
                        "competition_id": "aerial-cactus-identification",
                        "score": 0.99996,
                        "gold_threshold": 1.0,
                        "silver_threshold": 1.0,
                        "bronze_threshold": 1.0,
                        "median_threshold": 0.9991,
                        "any_medal": False,
                        "gold_medal": False,
                        "silver_medal": False,
                        "bronze_medal": False,
                        "above_median": True,
                        "valid_submission": True,
                        "is_lower_better": False,
                    }
                ),
                encoding="utf-8",
            )
            pg, _ = load_mlebench_grade_for_run(str(l6_exp), str(l6_exp / "run"))
            assert pg is not None
            self.assertEqual(pg["medal"], "above_median")
            self.assertEqual(pg["source"], "private")

            catalog = MleBenchCatalog(source_dir=None, data_dir=data_dir)
            runs = [
                {
                    "run_id": "ab--tps-42",
                    "batch": "rsi-mlebench-lite-ab-20261201",
                    "name": "runs/tabular-playground-series-dec-2021-42",
                    "competition": "tabular-playground-series-dec-2021",
                    "is_mlebench": True,
                    "seed": 42,
                    "effective_status": "completed",
                    "best_local_score": 0.9627,
                    "metric_name": "accuracy",
                    "metric_mode": "max",
                    "gpu_charged_seconds": 7200.0,
                    "input_tokens": 100000,
                    "output_tokens": 5000,
                    "official_grade": og,
                },
                {
                    "run_id": "ab--leaf-2026",
                    "batch": "rsi-mlebench-lite-ab-20261201",
                    "name": "runs/leaf-classification-2026",
                    "competition": "leaf-classification",
                    "is_mlebench": True,
                    "seed": 2026,
                    "effective_status": "running",
                    "best_local_score": 0.0001,
                    "metric_name": "log_loss",
                    "metric_mode": "min",
                    "gpu_charged_seconds": 1800.0,
                    "input_tokens": 50000,
                    "output_tokens": 2000,
                    "official_grade": None,
                },
                # Non-MLE Kaggle run should be excluded cleanly
                {
                    "run_id": "comp--obscura",
                    "batch": "rsi-competition-20261126",
                    "name": "obscura-r9",
                    "competition": "obscura",
                    "is_mlebench": False,
                    "effective_status": "running",
                },
            ]

            rep = build_mlebench_report(runs, catalog, roots=[str(root)], now=2000.0)
            tot = rep["totals"]
            self.assertEqual(tot["lite_total"], 22)
            self.assertEqual(tot["prepared_lite"], 2)
            self.assertEqual(tot["attempted_lite"], 2)
            self.assertEqual(tot["graded_lite"], 1)
            self.assertEqual(tot["active_runs"], 1)
            self.assertEqual(tot["held_runs"], 1)
            self.assertEqual(tot["task_best_gold"], 1)
            self.assertEqual(tot["task_best_any_medal"], 1)
            self.assertEqual(len(rep["batches"]), 1)
            self.assertEqual(rep["batches"][0]["held_runs"], 1)
            by_slug = {t["slug"]: t for t in rep["tasks"]}
            self.assertEqual(by_slug["tabular-playground-series-dec-2021"]["best_grade"]["medal"], "gold")
            self.assertEqual(by_slug["leaf-classification"]["state"], "running")
            self.assertEqual(by_slug["dog-breed-identification"]["state"], "held")
            self.assertEqual(by_slug["dog-breed-identification"]["held_count"], 1)

    def test_human_rank_scope_split_and_crash_grade_isolation(self) -> None:
        scores_max = [101.0 - r for r in range(1, 101)]
        self.assertEqual(compute_human_rank_pct(scores_max, 100.0, False), 100.0)
        self.assertEqual(compute_human_rank_pct(scores_max, 50.0, False), 50.0)
        self.assertEqual(compute_human_rank_pct(scores_max, 0.5, False), 0.0)
        self.assertEqual(compute_human_rank_pct(scores_max, None, False), 0.0)

        scores_min = [r * 0.01 for r in range(1, 101)]
        self.assertEqual(compute_human_rank_pct(scores_min, 0.01, True), 100.0)
        self.assertEqual(compute_human_rank_pct(scores_min, 0.50, True), 51.0)
        self.assertEqual(compute_human_rank_pct(scores_min, 2.0, True), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = MleBenchCatalog(source_dir=None, data_dir=root / "data")
            runs = [
                # 1) Clean R1 independent run -> gold, hr=95
                {
                    "run_id": "ds--ind",
                    "batch": "rsi-mlebench-lite-ds-20261201",
                    "name": "runs/leaf-classification-42",
                    "competition": "leaf-classification",
                    "is_mlebench": True,
                    "benchmark_scope": "independent",
                    "seed": 42,
                    "effective_status": "completed",
                    "official_grade": {
                        "competition_id": "leaf-classification",
                        "score": 0.001,
                        "any_medal": True,
                        "gold_medal": True,
                        "silver_medal": False,
                        "bronze_medal": False,
                        "above_median": True,
                        "valid_submission": True,
                        "is_lower_better": True,
                        "human_rank_pct": 95.0,
                        "medal": "gold",
                    },
                },
                # 2) Crashed R1 run that accidentally received OFFICIAL_GRADE -> flagged crash_graded_runs
                {
                    "run_id": "ds--crashed",
                    "batch": "rsi-mlebench-lite-ds-20261201",
                    "name": "runs/spooky-author-identification-42",
                    "competition": "spooky-author-identification",
                    "is_mlebench": True,
                    "benchmark_scope": "independent",
                    "seed": 42,
                    "effective_status": "failed",
                    "official_grade": {
                        "competition_id": "spooky-author-identification",
                        "score": 0.25,
                        "any_medal": True,
                        "gold_medal": False,
                        "silver_medal": False,
                        "bronze_medal": True,
                        "above_median": True,
                        "valid_submission": True,
                        "is_lower_better": True,
                        "human_rank_pct": 91.0,
                        "medal": "bronze",
                    },
                },
                # 3) Continuation (R2) run in same DS batch -> split into separate continuation batch_key
                {
                    "run_id": "ds--r2",
                    "batch": "rsi-mlebench-lite-ds-20261201",
                    "name": "runs/leaf-classification-42-r2",
                    "competition": "leaf-classification",
                    "is_mlebench": True,
                    "benchmark_scope": "continuation",
                    "m_version": "r2",
                    "seed": 42,
                    "effective_status": "completed",
                    "official_grade": {
                        "competition_id": "leaf-classification",
                        "score": 0.0005,
                        "any_medal": True,
                        "gold_medal": True,
                        "silver_medal": False,
                        "bronze_medal": False,
                        "above_median": True,
                        "valid_submission": True,
                        "is_lower_better": True,
                        "human_rank_pct": 99.0,
                        "medal": "gold",
                    },
                },
            ]

            rep = build_mlebench_report(runs, catalog, roots=[str(root)], now=2000.0)
            self.assertEqual(len(rep["batches"]), 2)
            by_bk = {b["batch_key"]: b for b in rep["batches"]}
            ind_b = by_bk["rsi-mlebench-lite-ds-20261201"]
            cont_b = by_bk["rsi-mlebench-lite-ds-20261201::continuation"]
            self.assertEqual(ind_b["benchmark_scope"], "independent")
            self.assertEqual(ind_b["clean_graded_runs"], 1)
            self.assertEqual(ind_b["crash_graded_runs"], 1)
            self.assertEqual(ind_b["clean_any_medal_runs"], 1)
            self.assertEqual(ind_b["clean_any_medal_rate_pct"], 100.0)
            self.assertEqual(ind_b["mean_human_rank_pct"], 95.0)
            self.assertEqual(cont_b["benchmark_scope"], "continuation")
            self.assertEqual(cont_b["mean_human_rank_pct"], 99.0)

            tot = rep["totals"]
            self.assertEqual(tot["crash_graded_runs"], 1)
            self.assertEqual(tot["clean_graded_runs"], 2)
            self.assertEqual(tot["clean_any_medal_runs"], 2)
            self.assertEqual(tot["clean_independent_graded_lite"], 1)
            self.assertEqual(tot["clean_independent_any_medal_lite"], 1)
            self.assertEqual(tot["mean_human_rank_pct"], 97.0)


if __name__ == "__main__":
    unittest.main()
