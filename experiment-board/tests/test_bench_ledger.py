"""Unit & API tests for Master Benchmark Ledger (`ledger.jsonl`) and Live Overlay integration."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from board.bench_ledger import BenchLedgerStore, build_bench_ledger_report
from board.cache import BoardStateStore
from board.config import BoardConfig
from board.discovery import discover_disk_runs, discover_runs
from board.mlebench import MleBenchCatalog, build_mlebench_report, load_mlebench_grade_for_run
from board.server import create_server


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict], extra_raw_lines: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    if extra_raw_lines:
        lines.extend(extra_raw_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class BenchLedgerUnitTests(unittest.TestCase):
    def test_ledger_store_loading_corrupt_line_resilience_and_mtime_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.jsonl"
            store_missing = BenchLedgerStore(missing)
            recs, meta = store_missing.load()
            self.assertEqual(recs, [])
            self.assertFalse(meta["exists"])
            self.assertEqual(meta["total_records"], 0)

            lp = Path(tmp) / "ledger.jsonl"
            row1 = {
                "campaign_id": "camp-a",
                "date": "2026-12-01",
                "benchmark": "MLE-bench",
                "split": "heldout-4",
                "task": "nomad2018-predict-transparent-conductors",
                "arm": "bare",
                "seed": 42,
                "round": 1,
                "model": ["gpt-6.2-sol", "deepseek-v4.1"],
                "code_sha": "abc1234",
                "budget": "28800 s",
                "metric": "rmsle",
                "direction": "min",
                "local_dev": 0.04,
                "official_test": 0.0477,
                "dev_to_test_gap": 0.0077,
                "medal": "gold",
                "rank": 1,
                "teams": 879,
                "valid": True,
                "controller_status": "completed",
                "tokens": {"input": 1000, "cached": 800, "uncached": 200, "output": 50},
                "gpu_hours": 1.61,
                "wall_hours": 4.85,
                "causal_purity": "EARLY_STOP",
                "source_path": "/tmp/camp-a/runs/nomad-bare-42/OFFICIAL_GRADE_EARLY_STOP.json",
                "notes": "Frozen early-stop grade",
            }
            _write_jsonl(lp, [row1], extra_raw_lines=["{corrupt json line", "not-a-dict"])
            store = BenchLedgerStore(lp)
            recs, meta = store.load()
            self.assertTrue(meta["exists"])
            self.assertEqual(len(recs), 1)
            self.assertEqual(meta["parse_errors"], 2)
            self.assertEqual(meta["total_campaigns"], 1)
            self.assertEqual(meta["mlebench_records"], 1)
            self.assertEqual(meta["by_purity"], {"EARLY_STOP": 1})
            self.assertEqual(recs[0]["model_label"], "gpt-6.2-sol + deepseek-v4.1")
            self.assertEqual(recs[0]["total_tokens"], 1050)
            self.assertEqual(recs[0]["source"], "ledger")

            # Append a second record (changes size/mtime) -> cache refreshes automatically
            row2 = {
                "campaign_id": "camp-b",
                "date": "2026-12-02",
                "benchmark": "ALE-Bench",
                "task": "ahc015",
                "arm": "v1",
                "causal_purity": "PURE_CAUSAL",
                "official_test": 1234.5,
                "valid": True,
            }
            _write_jsonl(lp, [row1, row2])
            recs2, meta2 = store.load()
            self.assertEqual(len(recs2), 2)
            self.assertEqual(meta2["total_campaigns"], 2)
            self.assertEqual(meta2["parse_errors"], 0)
            self.assertEqual(meta2["by_purity"], {"EARLY_STOP": 1, "PURE_CAUSAL": 1})

    def test_early_stop_grade_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "rsi-mlebench-codex-sol-ab-20261201" / "runs" / "plant-pathology-2020-fgvc7-skill-m-42"
            run_dir = exp_dir / "run"
            run_dir.mkdir(parents=True)
            _write_json(
                exp_dir / "OFFICIAL_GRADE_EARLY_STOP.json",
                {
                    "competition_id": "plant-pathology-2020-fgvc7",
                    "score": 0.94706,
                    "gold_threshold": 0.97836,
                    "silver_threshold": 0.97465,
                    "bronze_threshold": 0.97361,
                    "median_threshold": 0.94852,
                    "any_medal": False,
                    "gold_medal": False,
                    "silver_medal": False,
                    "bronze_medal": False,
                    "above_median": False,
                    "valid_submission": True,
                    "submission_exists": True,
                    "is_lower_better": False,
                },
            )
            grade, grade_path = load_mlebench_grade_for_run(str(exp_dir), str(run_dir))
            assert grade is not None
            self.assertEqual(grade["source"], "early_stop")
            self.assertEqual(grade["competition_id"], "plant-pathology-2020-fgvc7")
            self.assertAlmostEqual(grade["score"], 0.94706)
            self.assertEqual(grade["medal"], "valid")
            self.assertFalse(grade["above_median"])
            self.assertTrue(str(grade_path).endswith("OFFICIAL_GRADE_EARLY_STOP.json"))

    def test_discovery_finds_rsi_research_nested_campaigns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Layout 1: <root>/rsi-research/<campaign>/runs/<run>/run
            r1 = root / "rsi-research" / "mle-bench-new-20261203" / "runs" / "leaf-classification-bare-42" / "run"
            _write_json(r1 / "STATE.json", {"status": "running"})
            _write_json(r1 / "CONFIG.json", {})
            # Layout 2: <root>/rsi-research/<campaign>/<run>/run
            r2 = root / "rsi-research" / "ale-bench-20261203" / "ahc001-arm1" / "run"
            _write_json(r2 / "STATE.json", {"status": "running"})
            _write_json(r2 / "CONFIG.json", {})
            # Excluded workspaces inside rsi-research must still be ignored
            noise = root / "rsi-research" / "mle-bench-new-20261203" / "runs" / "workspaces" / "fake" / "run"
            _write_json(noise / "STATE.json", {"status": "running"})
            _write_json(noise / "CONFIG.json", {})

            disk_dirs = discover_disk_runs([str(root)], max_depth=3)
            self.assertEqual(set(disk_dirs), {os.path.realpath(str(r1)), os.path.realpath(str(r2))})

            runs = discover_runs([str(root)], systemd_units=[], disk_run_dirs=disk_dirs)
            by_batch = {r.batch: r for r in runs}
            self.assertIn("mle-bench-new-20261203", by_batch)
            self.assertEqual(by_batch["mle-bench-new-20261203"].name, "runs/leaf-classification-bare-42")
            self.assertIn("ale-bench-20261203", by_batch)
            self.assertEqual(by_batch["ale-bench-20261203"].name, "ahc001-arm1")

    def test_mlebench_ledger_primary_dedup_codex_ab_and_live_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = MleBenchCatalog(source_dir=None, data_dir=root / "data")
            codex_base = root / "rsi-mlebench-codex-sol-ab-20261201" / "runs"

            # 8 paired early-stop ledger records (bare 4/4 gold vs skill-m 3/4 gold + plant-pathology regression)
            pairs = [
                ("nomad2018-predict-transparent-conductors", "bare", 0.040248, 0.0477, 0.007452, "gold", "completed"),
                ("nomad2018-predict-transparent-conductors", "skill-m", 0.040386, 0.04252, 0.002134, "gold", "stopped"),
                ("plant-pathology-2020-fgvc7", "bare", 0.996051, 0.98762, -0.008431, "gold", "stopped"),
                ("plant-pathology-2020-fgvc7", "skill-m", 0.994934, 0.94706, -0.047874, "none", "stopped"),
                ("spooky-author-identification", "bare", 0.17634, 0.16277, -0.01357, "gold", "failed"),
                ("spooky-author-identification", "skill-m", 0.163409, 0.15019, -0.013219, "gold", "stopped"),
                ("the-icml-2013-whale-challenge-right-whale-redux", "bare", 0.99355, 0.99536, 0.00181, "gold", "stopped"),
                ("the-icml-2013-whale-challenge-right-whale-redux", "skill-m", 0.992861, 0.99507, 0.002209, "gold", "stopped"),
            ]
            lp = root / "ledger.jsonl"
            rows = []
            for slug, arm, dev, test, gap, medal, st in pairs:
                rows.append(
                    {
                        "campaign_id": "rsi-mlebench-codex-sol-ab-20261201",
                        "date": "2026-12-01",
                        "benchmark": "MLE-bench",
                        "split": "heldout-4",
                        "task": slug,
                        "arm": arm,
                        "seed": 42,
                        "round": None,
                        "model": "gpt-6.2-sol",
                        "code_sha": "064f8d73235192b0b227f20eb1e74bdea0c124ac",
                        "metric": "roc_auc",
                        "direction": "max",
                        "local_dev": dev,
                        "official_test": test,
                        "dev_to_test_gap": gap,
                        "medal": medal,
                        "rank": 1 if medal == "gold" else 686,
                        "teams": 1318,
                        "valid": True,
                        "controller_status": st,
                        "tokens": {"input": 200000000, "cached": 190000000, "uncached": None, "output": 400000},
                        "gpu_hours": 5.0,
                        "wall_hours": 5.6,
                        "causal_purity": "EARLY_STOP",
                        "source_path": str(codex_base / f"{slug}-{arm}-42" / "OFFICIAL_GRADE_EARLY_STOP.json"),
                        "notes": f"Frozen early-stop ({arm})",
                    }
                )
            # Add a smoke record and a held_unlaunched record to verify clean filtering/handling
            rows.append(
                {
                    "campaign_id": "rsi-mlebench-codex-sol-ab-20261201",
                    "date": "2026-12-01",
                    "benchmark": "MLE-bench",
                    "task": "chatgpt-subscription-smoke",
                    "arm": "smoke",
                    "controller_status": "completed (rc=0)",
                    "causal_purity": "EXPLORATORY",
                    "source_path": str(root / "smoke" / "RESULT.json"),
                }
            )
            rows.append(
                {
                    "campaign_id": "rsi-mlebench-lite-ab-20261201",
                    "date": "2026-12-01",
                    "benchmark": "MLE-bench",
                    "task": "mlsp-2013-birds",
                    "arm": "obscura-r10-astra",
                    "seed": 42,
                    "controller_status": "held_unlaunched",
                    "causal_purity": "EXPLORATORY",
                    "source_path": str(root / "rsi-mlebench-lite-ab-20261201" / "runs" / "mlsp-2013-birds-42"),
                }
            )
            _write_jsonl(lp, rows)
            ledger_records, ledger_meta = BenchLedgerStore(lp).load()

            # Disk runs include:
            # 1) One finalized codex run ALREADY in ledger -> MUST NOT double count, MUST link run_id
            # 2) One brand-new live running run in rsi-research -> MUST overlay live
            disk_runs = [
                {
                    "run_id": "codex--plant-skill-m-42",
                    "batch": "rsi-mlebench-codex-sol-ab-20261201",
                    "name": "runs/plant-pathology-2020-fgvc7-skill-m-42",
                    "exp_dir": str(codex_base / "plant-pathology-2020-fgvc7-skill-m-42"),
                    "competition": "plant-pathology-2020-fgvc7",
                    "is_mlebench": True,
                    "seed": 42,
                    "effective_status": "stopped",
                    "best_local_score": 0.994934,
                    "official_grade": None,
                },
                {
                    "run_id": "new-campaign--leaf-bare-42",
                    "batch": "mle-bench-new-20261203",
                    "name": "runs/leaf-classification-bare-42",
                    "exp_dir": str(root / "rsi-research" / "mle-bench-new-20261203" / "runs" / "leaf-classification-bare-42"),
                    "competition": "leaf-classification",
                    "is_mlebench": True,
                    "seed": 42,
                    "effective_status": "running",
                    "best_local_score": 0.012,
                    "official_grade": None,
                },
            ]

            rep = build_mlebench_report(
                disk_runs,
                catalog,
                roots=[str(root)],
                now=2000.0,
                ledger_records=ledger_records,
                ledger_meta=ledger_meta,
            )

            # 8 ledger trial runs + 1 live overlay run = 9 (NOT 10 — zero duplicate!)
            self.assertEqual(rep["totals"]["total_runs"], 9)
            self.assertEqual(rep["totals"]["graded_runs"], 8)
            self.assertEqual(rep["totals"]["active_runs"], 1)
            self.assertEqual(rep["totals"]["held_runs"], 1)
            self.assertEqual(rep["ledger_summary"]["mlebench_records"], 10)
            self.assertEqual(rep["ledger_summary"]["mlebench_trial_runs"], 8)
            self.assertEqual(rep["ledger_summary"]["live_overlay_runs"], 1)

            by_bk = {b["batch_key"]: b for b in rep["batches"]}
            bare_b = by_bk["rsi-mlebench-codex-sol-ab-20261201::bare"]
            skill_b = by_bk["rsi-mlebench-codex-sol-ab-20261201::skill-m"]
            self.assertEqual(bare_b["runs"], 4)
            self.assertEqual(bare_b["graded_runs"], 4)
            self.assertEqual(bare_b["gold_runs"], 4)
            self.assertEqual(skill_b["runs"], 4)
            self.assertEqual(skill_b["graded_runs"], 4)
            self.assertEqual(skill_b["gold_runs"], 3)

            by_slug = {t["slug"]: t for t in rep["tasks"]}
            pp_runs = {r["arm_short"]: r for r in by_slug["plant-pathology-2020-fgvc7"]["runs"]}
            self.assertEqual(pp_runs["bare"]["official_test"], 0.98762)
            self.assertEqual(pp_runs["bare"]["official_grade"]["medal"], "gold")
            self.assertEqual(pp_runs["skill-m"]["official_test"], 0.94706)
            self.assertAlmostEqual(pp_runs["skill-m"]["dev_to_test_gap"], -0.047874)
            self.assertEqual(pp_runs["skill-m"]["causal_purity"], "EARLY_STOP")
            self.assertEqual(pp_runs["skill-m"]["source"], "ledger")
            # Disk run_id was linked onto the ledger row without duplicating it!
            self.assertEqual(pp_runs["skill-m"]["run_id"], "codex--plant-skill-m-42")
            self.assertEqual(len(by_slug["plant-pathology-2020-fgvc7"]["runs"]), 2)

            # Live overlay run appears as LIVE
            leaf_runs = by_slug["leaf-classification"]["runs"]
            self.assertEqual(len(leaf_runs), 1)
            self.assertEqual(leaf_runs[0]["source"], "live_overlay")
            self.assertEqual(leaf_runs[0]["causal_purity"], "LIVE")

    def test_bench_ledger_http_endpoint_and_query_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.jsonl"
            _write_jsonl(
                lp,
                [
                    {
                        "campaign_id": "camp-mle-1",
                        "date": "2026-12-01",
                        "benchmark": "MLE-bench",
                        "task": "spooky-author-identification",
                        "arm": "bare",
                        "seed": 42,
                        "model": "gpt-6.2-sol",
                        "local_dev": 0.176,
                        "official_test": 0.162,
                        "dev_to_test_gap": -0.014,
                        "medal": "gold",
                        "valid": True,
                        "controller_status": "completed",
                        "causal_purity": "EARLY_STOP",
                        "notes": "Spooky bare gold",
                    },
                    {
                        "campaign_id": "camp-ale-1",
                        "date": "2026-12-02",
                        "benchmark": "ALE-Bench",
                        "task": "ahc015",
                        "arm": "d-arm",
                        "model": "deepseek-v4",
                        "official_test": 987.0,
                        "valid": True,
                        "controller_status": "scored",
                        "causal_purity": "PURE_CAUSAL",
                        "notes": "Pure causal ALE run",
                    },
                    {
                        "campaign_id": "camp-ale-1",
                        "date": "2026-12-02",
                        "benchmark": "ALE-Bench",
                        "task": "ahc016",
                        "arm": "s-arm",
                        "model": "deepseek-v4",
                        "official_test": None,
                        "valid": False,
                        "controller_status": "failed",
                        "causal_purity": "INFRA_FAIL",
                        "notes": "OOM crash",
                    },
                ],
            )
            # Also add an active live benchmark run under rsi-research
            live_run_dir = root / "rsi-research" / "camp-live-1" / "runs" / "leaf-classification-42" / "run"
            _write_json(
                live_run_dir / "CONFIG.json",
                {
                    "profile": "benchmark",
                    "condition": "D",
                    "started_epoch": 1700000000.0,
                    "benchmark": {"suite": "mle-bench", "task": "leaf-classification", "seed": 42},
                    "selection": {"metric": "log_loss", "mode": "min"},
                },
            )
            _write_json(
                live_run_dir / "STATE.json",
                {"status": "running", "phase": "research", "director": {"pid": os.getpid()}},
            )

            cfg = BoardConfig(
                host="127.0.0.1",
                port=0,
                roots=[str(root)],
                portfolio_dir=None,
                egguo_registry_path=None,
                benchmark_cache_path=None,
                standings_history_path=None,
                summary_cache_path=None,
                harvest_jobs_path=None,
                harvest_staging_dir=root / "harvest-staging",
                mlebench_source_dir=None,
                mlebench_data_dir=None,
                bench_ledger_path=lp,
                shared_gpu_sched_path=None,
                legacy_gpu_sched_path=None,
                enable_live_kaggle=False,
                enable_auto_summary=False,
                web_dir=Path(__file__).resolve().parent.parent / "web",
            )
            store = BoardStateStore(
                cfg,
                systemd_discoverer=lambda: [],
                cockpit_fetcher=lambda _u, _t: None,
                clock=lambda: 1700000100.0,
            )
            server = create_server(cfg, store=store)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def _get_json(path: str) -> dict:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                        self.assertEqual(resp.status, 200)
                        return json.loads(resp.read().decode("utf-8"))

                full = _get_json("/api/bench-ledger")
                self.assertEqual(full["totals"]["total_records"], 4)
                self.assertEqual(full["totals"]["total_campaigns"], 3)
                self.assertEqual(full["totals"]["live_overlay_count"], 1)
                self.assertEqual(full["totals"]["by_purity"]["PURE_CAUSAL"], 1)
                self.assertEqual(full["totals"]["by_purity"]["LIVE"], 1)

                by_bm = _get_json("/api/bench-ledger?benchmark=ALE-Bench")
                self.assertEqual(len(by_bm["records"]), 2)
                self.assertEqual(len(by_bm["campaigns"]), 1)
                self.assertEqual(by_bm["campaigns"][0]["campaign_id"], "camp-ale-1")

                by_pur = _get_json("/api/bench-ledger?purity=PURE_CAUSAL")
                self.assertEqual(len(by_pur["records"]), 1)
                self.assertEqual(by_pur["records"][0]["task"], "ahc015")

                by_camp = _get_json("/api/bench-ledger?campaign=camp-mle-1")
                self.assertEqual(len(by_camp["records"]), 1)
                self.assertEqual(by_camp["records"][0]["medal"], "gold")

                by_q = _get_json("/api/bench-ledger?q=OOM")
                self.assertEqual(len(by_q["records"]), 1)
                self.assertEqual(by_q["records"][0]["task"], "ahc016")

                mle = _get_json("/api/mlebench")
                self.assertEqual(mle["totals"]["total_runs"], 2)  # 1 ledger + 1 live overlay
                self.assertEqual(mle["totals"]["active_runs"], 1)
                self.assertIn("ledger_summary", mle)
                self.assertEqual(mle["ledger_summary"]["total_records"], 3)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
