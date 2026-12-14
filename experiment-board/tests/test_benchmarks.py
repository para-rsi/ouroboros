"""Unit tests for competition benchmark aggregation (My Public LB, Open-Source Best, LB #1)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from board.benchmarks import (
    BenchmarkStore,
    compute_medal_ranks,
    fetch_egguo_live_dashboard,
    fetch_kaggle_competition_metadata,
    fetch_kaggle_live_standings,
    load_portfolio_snapshot,
    scan_competition_score_latencies,
    scan_owned_submission_refs,
)


class BenchmarkTests(unittest.TestCase):
    def test_portfolio_prefers_newer_html_and_merges_live_rsi_and_filters_stale_notebook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pf_dir = Path(tmp) / "portfolio"
            pf_dir.mkdir(parents=True)
            root_dir = Path(tmp) / "disk3"

            # Older JSON snapshot
            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-11-23T19:00:00+08:00",
                        "items": [
                            {
                                "id": 14,
                                "slug": "obscura",
                                "title": "OBSCURA",
                                "order": "升序",
                                "baseline": 1.14139,
                                "best_score": 1.04759,
                                "top1": 0.92847,
                                "top10": 1.03682,
                                "rank": 13,
                                "total_teams": 77,
                                "subs": 12,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Newer HTML snapshot with updated Top10 + Smart Buildings
            html_payload = json.dumps(
                {
                    "updated_at": "2026-11-24T08:58:00+08:00",
                    "items": [
                        {
                            "id": 14,
                            "slug": "obscura",
                            "title": "OBSCURA",
                            "order": "升序",
                            "baseline": 1.14139,
                            "best_score": 1.04759,
                            "top1": 0.92847,
                            "top10": 1.0151,
                            "rank": 16,
                            "total_teams": 81,
                            "subs": 12,
                        },
                        {
                            "id": 27,
                            "slug": "neurips-2026-smart-buildings",
                            "title": "Smart Buildings",
                            "order": "升序",
                            "baseline": 0.05199,
                            "best_score": 0.01018,
                            "top1": 0.00878,
                            "top10": 0.00905,
                            "rank": 210,
                            "total_teams": 295,
                            "subs": 10,
                        },
                    ],
                }
            )
            (pf_dir / "KAGGLE_PORTFOLIO_TARGETS.html").write_text(
                f"<script>\n// PORTFOLIO_DATA_START\nconst PORTFOLIO_DATA = {html_payload};\n// PORTFOLIO_DATA_END\n</script>",
                encoding="utf-8",
            )

            # Local manifest for obscura (valid) and smart-buildings (contains pre-reset 0.00717 < top1 0.00878)
            ob_man = root_dir / "batch" / "obscura" / "public-refs" / "PUBLIC_SCOPING_MANIFEST.json"
            ob_man.parent.mkdir(parents=True)
            ob_man.write_text(
                json.dumps(
                    {
                        "competition": "obscura",
                        "fetched_at": "2026-11-24T01:00:00Z",
                        "sources": [
                            {"public_score": 1.12427, "ref": "salem85/04-obscura", "title": "Robust"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sb_man = root_dir / "batch" / "sb" / "public-refs" / "PUBLIC_SCOPING_MANIFEST.json"
            sb_man.parent.mkdir(parents=True)
            sb_man.write_text(
                json.dumps(
                    {
                        "competition": "neurips-2026-smart-buildings",
                        "fetched_at": "2026-11-20T01:00:00Z",
                        "sources": [
                            {"public_score": 0.00717, "ref": "stale/pre-reset", "title": "Stale"},
                            {"public_score": 0.01053, "ref": "valid/ppo", "title": "Valid PPO"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            ts, pf_map = load_portfolio_snapshot(pf_dir)
            self.assertEqual(ts, "2026-11-24T08:58:00+08:00")
            self.assertEqual(pf_map["obscura"]["lb_top10"], 1.0151)

            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                roots=[str(root_dir)],
                cache_path=None,
                enable_live_kaggle=False,
                clock=lambda: 2000.0,
            )
            runs = [
                {
                    "name": "ob_r7_v4",
                    "competition": "obscura",
                    "effective_status": "running",
                    "metric_name": "oof_mcrmse",
                    "metric_mode": "min",
                    "best_local_score": 0.82062,
                    "delta_vs_baseline": 0.0028,
                    "best_public_score": 1.03857,
                }
            ]
            benchmarks, standings, sync_status = store.build_benchmarks(runs, {"running", "closeout", "crashed"})
            self.assertFalse(sync_status["live_enabled"])

            ob = benchmarks["obscura"]
            # Live RSI mid score 1.03857 beats snapshot 1.04759 (min direction)
            self.assertAlmostEqual(ob["my_public"], 1.03857)
            self.assertEqual(ob["my_public_source"], "live_rsi")
            self.assertAlmostEqual(ob["open_source_best"], 1.12427)
            self.assertEqual(ob["open_source_source"], "manifest_notebook")
            self.assertAlmostEqual(ob["lb_top1"], 0.92847)
            self.assertAlmostEqual(ob["my_local_best"], 0.82062)

            sb = benchmarks["neurips-2026-smart-buildings"]
            # Stale 0.00717 (< top1 0.00878 for min) rejected; valid 0.01053 selected
            self.assertAlmostEqual(sb["open_source_best"], 0.01053)
            self.assertEqual(sb["open_source_ref"], "valid/ppo")

            # Active competition ranked first in standings
            self.assertEqual([s["competition"] for s in standings], ["obscura", "neurips-2026-smart-buildings"])
            self.assertTrue(all(s["group"] == "board" for s in standings))

    def test_two_group_partition_board_vs_egguo_other(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            egguo_reg = Path(tmp) / "BASELINE_REGISTRY.json"
            egguo_reg.write_text(
                json.dumps(
                    {
                        "updated_at": "2026-11-03T11:08:50+08:00",
                        "competitions": {
                            "obscura": {
                                "slug": "obscura",
                                "site_status": "active",
                                "deadline": "2026-11-24T15:00:00Z",
                                "site_best": 1.04,
                                "site_leader": 0.92,
                                "site_direction": "lower",
                            },
                            "the-atf-effects": {
                                "slug": "the-atf-effects",
                                "site_status": "active",
                                "deadline": "2027-10-22T09:53:00Z",
                                "site_best": None,
                                "site_leader": None,
                                "site_direction": "higher",
                            },
                            "flag-os-open-computing-global-challenge-season-2": {
                                "slug": "flag-os-open-computing-global-challenge-season-2",
                                "site_status": "active",
                                "deadline": "2026-12-30T16:00:00Z",
                                "site_best": None,
                                "site_leader": None,
                                "site_direction": None,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=egguo_reg,
                roots=[],
                cache_path=None,
                enable_live_kaggle=False,
                clock=lambda: 1795570000.0,
            )
            benchmarks, standings, _ = store.build_benchmarks([], {"running"})
            self.assertEqual(benchmarks["obscura"]["group"], "board")
            self.assertEqual(benchmarks["the-atf-effects"]["group"], "egguo_other")
            self.assertTrue(benchmarks["the-atf-effects"]["has_numeric_lb"])
            self.assertEqual(benchmarks["flag-os-open-computing-global-challenge-season-2"]["group"], "egguo_other")
            self.assertFalse(benchmarks["flag-os-open-computing-global-challenge-season-2"]["has_numeric_lb"])
            # Primary board comes first, then egguo_other numeric, then egguo_other non-numeric
            self.assertEqual(
                [s["competition"] for s in standings],
                ["obscura", "the-atf-effects", "flag-os-open-computing-global-challenge-season-2"],
            )

    def test_live_kaggle_standings_override_stale_snapshot_and_persist_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pf_dir = Path(tmp) / "portfolio"
            pf_dir.mkdir(parents=True)
            cache_file = Path(tmp) / "kaggle_live_cache.json"

            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-11-24T08:58:00+08:00",
                        "items": [
                            {
                                "id": 14,
                                "slug": "obscura",
                                "title": "OBSCURA",
                                "order": "升序",
                                "baseline": 1.14139,
                                "best_score": 1.04759,
                                "top1": 0.92847,
                                "top10": 1.0151,
                                "rank": 16,
                                "total_teams": 81,
                                "subs": 12,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Seed live cache as if background sync completed
            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "obscura": {
                                "fetched_at": 1990.0,
                                "direction": "min",
                                "my_public": 1.03733,
                                "subs": 34,
                                "lb_top1": 0.92847,
                                "lb_top10": 1.0012,
                                "rank": 15,
                                "total_teams": 86,
                            }
                        },
                        "open_source": {
                            "obscura": {
                                "fetched_at": 1990.0,
                                "direction": "min",
                                "candidates": [
                                    {"score": 1.12427, "ref": "salem85/04-obscura", "title": "Robust"}
                                ],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=False,
                clock=lambda: 2000.0,
            )
            benchmarks, _, sync = store.build_benchmarks([], {"running"})
            ob = benchmarks["obscura"]
            self.assertAlmostEqual(ob["my_public"], 1.03733)
            self.assertEqual(ob["my_public_source"], "kaggle_live")
            self.assertEqual(ob["rank"], 15)
            self.assertEqual(ob["total_teams"], 86)
            self.assertAlmostEqual(ob["lb_top10"], 1.0012)
            self.assertEqual(sync["lb_live_count"], 1)
            self.assertEqual(sync["os_live_count"], 1)

    def test_live_egguo_discovery_merges_and_persists_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"

            def fake_egguo(_proxy, _timeout):
                return {
                    "fetched_at": 1795570000.0,
                    "source_refreshed_at": "2026-11-25T02:57:00+00:00",
                    "competitions": {
                        "santa-2026": {
                            "competition": "santa-2026",
                            "title": "Santa 2026",
                            "direction": "min",
                            "has_numeric_lb": True,
                            "egguo_status": "active",
                            "deadline": "2027-01-28 23:59",
                            "lb_top1": 125061.0,
                            "total_teams": 2955,
                            "open_source_candidates": [
                                {"score": 128288.0, "ref": "ozertuu/santa", "title": "Frontier"}
                            ],
                            "egguo_tracked": True,
                        },
                        "meddroid-v9-hackathon": {
                            "competition": "meddroid-v9-hackathon",
                            "title": "MedDroid-v9",
                            "direction": None,
                            "has_numeric_lb": False,
                            "egguo_status": "active",
                            "deadline": "2027-01-03 23:59",
                            "lb_top1": None,
                            "total_teams": None,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                    },
                }

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=True,
                live_fetcher=lambda *_: None,
                standings_fetcher=lambda *_: None,
                egguo_fetcher=fake_egguo,
                clock=lambda: 1795570005.0,
            )
            # First call triggers background egguo fetch
            store.build_benchmarks([], {"running"})
            # Wait briefly for background thread to complete
            import time as _t
            for _ in range(40):
                benchmarks, standings, sync = store.build_benchmarks([], {"running"})
                if sync.get("egguo_live_count") == 2 and not sync.get("in_flight"):
                    break
                _t.sleep(0.05)

            self.assertEqual(sync["egguo_live_count"], 2)
            self.assertIn("santa-2026", benchmarks)
            santa = benchmarks["santa-2026"]
            self.assertEqual(santa["group"], "egguo_other")
            self.assertTrue(santa["has_numeric_lb"])
            self.assertFalse(santa["ended"])
            self.assertAlmostEqual(santa["lb_top1"], 125061.0)
            self.assertAlmostEqual(santa["open_source_best"], 128288.0)
            self.assertEqual(benchmarks["meddroid-v9-hackathon"]["has_numeric_lb"], False)
            self.assertEqual([s["competition"] for s in standings], ["santa-2026", "meddroid-v9-hackathon"])
            # Reload from disk cache cleanly
            reloaded = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=False,
                clock=lambda: 1795570010.0,
            )
            bm2, _, sync2 = reloaded.build_benchmarks([], {"running"})
            self.assertEqual(sync2["egguo_live_count"], 2)
            self.assertAlmostEqual(bm2["santa-2026"]["lb_top1"], 125061.0)

    def test_submission_quota_live_utc_counts_rollover_and_deadline_runway(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            # 2026-11-26 12:00:00 UTC
            t_day1 = 1795694400.0
            # 2026-11-27 00:05:00 UTC (rolled over UTC midnight!)
            t_day2 = t_day1 + 12 * 3600.0 + 300.0
            now_box = [t_day1]

            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "enveda-CASMI26-molecule-id-mass-spectra": {
                                "fetched_at": t_day1 - 60.0,
                                "subs_fetched_at": t_day1 - 60.0,
                                "subs_ok": True,
                                "direction": "max",
                                "my_public": 0.298,
                                "subs": 15,
                                "lb_top1": 0.65,
                                "rank": 220,
                                "total_teams": 6000,
                                "recent_submissions": [
                                    {
                                        "date": "2026-11-26T06:49:45.000Z",
                                        "utc_day": "2026-11-26",
                                        "epoch": t_day1 - 18615.0,
                                        "status": "pending",
                                        "public_score": None,
                                    },
                                    {
                                        "date": "2026-11-26T02:30:32.000Z",
                                        "utc_day": "2026-11-26",
                                        "epoch": t_day1 - 34168.0,
                                        "status": "complete",
                                        "public_score": 0.298,
                                    },
                                    {
                                        "date": "2026-11-25T14:21:35.000Z",
                                        "utc_day": "2026-11-25",
                                        "epoch": t_day1 - 77905.0,
                                        "status": "complete",
                                        "public_score": 0.255,
                                    },
                                ],
                            }
                        },
                        "open_source": {
                            "enveda-CASMI26-molecule-id-mass-spectra": {
                                "fetched_at": t_day1 - 60.0,
                                "direction": "max",
                                "candidates": [{"score": 0.515, "ref": "pub/sota", "title": "SOTA"}],
                                "max_daily_submissions": 5,
                                "num_scored_submissions": 2,
                                "only_allow_kernel_submissions": True,
                                "submissions_disabled": False,
                                "deadline": "2026-11-28 23:59",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=False,
                clock=lambda: now_box[0],
            )
            bm, _, sync = store.build_benchmarks([], {"running"})
            ev = bm["enveda-CASMI26-molecule-id-mass-spectra"]
            q = ev["submission_quota"]
            self.assertEqual(q["daily_limit"], 5)
            self.assertEqual(q["used_today"], 2)
            self.assertEqual(q["complete_today"], 1)
            self.assertEqual(q["pending_today"], 1)
            self.assertEqual(q["remaining_today"], 3)
            # 2026-11-27 & 2026-11-28 => 2 future UTC resets * 5 + 3 = 13
            self.assertEqual(q["future_utc_days"], 2)
            self.assertEqual(q["total_remaining_until_deadline"], 13)
            self.assertEqual(q["daily_7d"], [0, 0, 0, 0, 0, 1, 2])
            self.assertEqual(q["num_scored_submissions"], 2)
            self.assertTrue(ev["kernels_only"])
            self.assertAlmostEqual(sync["utc_reset_in_seconds"], 12 * 3600.0, delta=2.0)

            # Roll past UTC midnight without re-fetching Kaggle -> daily quota resets automatically
            now_box[0] = t_day2
            bm_next, _, _ = store.build_benchmarks([], {"running"})
            q2 = bm_next["enveda-CASMI26-molecule-id-mass-spectra"]["submission_quota"]
            self.assertEqual(q2["used_today"], 0)
            self.assertEqual(q2["remaining_today"], 5)
            self.assertEqual(q2["future_utc_days"], 1)
            self.assertEqual(q2["total_remaining_until_deadline"], 10)
            self.assertEqual(q2["daily_7d"], [0, 0, 0, 0, 1, 2, 0])

    def test_submission_quota_preserves_cache_on_partial_failure_and_uses_mid_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            t_now = 1795694400.0  # 2026-11-26 12:00:00 UTC

            # 1) Seed standings with valid recent_submissions, then simulate partial refresh where subs_ok=False (429)
            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "obscura": {
                                "fetched_at": t_now - 7200.0,
                                "subs_fetched_at": t_now - 7200.0,
                                "subs_ok": True,
                                "direction": "min",
                                "my_public": 1.03,
                                "subs": 34,
                                "lb_top1": 0.92,
                                "recent_submissions": [
                                    {
                                        "date": "2026-11-26T04:00:00Z",
                                        "utc_day": "2026-11-26",
                                        "epoch": t_now - 28800.0,
                                        "status": "complete",
                                        "public_score": 1.03,
                                    }
                                ],
                            }
                        },
                        "open_source": {
                            "obscura": {
                                "fetched_at": t_now - 10.0,
                                "direction": "min",
                                "candidates": [],
                                "max_daily_submissions": 20,
                                "deadline": "2026-11-30 15:00",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            def fake_standings(slug, direction, _proxy, _timeout):
                if slug == "obscura":
                    return {
                        "fetched_at": t_now,
                        "direction": direction,
                        "my_public": None,
                        "subs": None,
                        "subs_ok": False,
                        "subs_fetched_at": None,
                        "recent_submissions": None,
                        "lb_top1": 0.91,
                        "lb_top10": 1.00,
                        "rank": 15,
                        "total_teams": 90,
                    }
                return None

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=True,
                live_fetcher=lambda *_: None,
                standings_fetcher=fake_standings,
                egguo_fetcher=lambda *_: None,
                clock=lambda: t_now,
            )
            # Also pass an active MID run for name-that-llm without live standings cache (tests MID fallback)
            runs = [
                {
                    "run_id": "comp--ntl-r1",
                    "name": "ntl-r1",
                    "competition": "name-that-llm",
                    "effective_status": "running",
                    "metric_mode": "max",
                    "mid_enabled": True,
                    "used_mid": 2,
                    "max_mid": 3,
                    "remaining_mid": 1,
                    "daily_limit": 5,
                    "used_today": 1,
                    "remaining_today": 4,
                    "mid_reserve_final": 1,
                    "mid_quota_checked_epoch": t_now - 600.0,
                    "mid_in_flight_phase": "submit_wait",
                }
            ]
            store.build_benchmarks(runs, {"running"})
            import time as _t
            for _ in range(40):
                bm, _, sync = store.build_benchmarks(runs, {"running"})
                if not sync.get("in_flight") and bm["obscura"]["lb_top1"] == 0.91:
                    break
                _t.sleep(0.05)

            # obscura kept prior recent_submissions despite subs_ok=False!
            ob_q = bm["obscura"]["submission_quota"]
            self.assertEqual(ob_q["daily_limit"], 20)
            self.assertEqual(ob_q["used_today"], 1)
            self.assertEqual(ob_q["remaining_today"], 19)
            self.assertEqual(bm["obscura"]["subs"], 34)

            # name-that-llm falls back cleanly to live MID_FEEDBACK quota + exposes active_mid
            ntl_q = bm["name-that-llm"]["submission_quota"]
            self.assertEqual(ntl_q["source"], "mid_ledger")
            self.assertEqual(ntl_q["daily_limit"], 5)
            self.assertEqual(ntl_q["used_today"], 1)
            self.assertEqual(ntl_q["remaining_today"], 4)
            self.assertEqual(ntl_q["active_mid"]["in_flight_phase"], "submit_wait")
            self.assertEqual(ntl_q["active_mid"]["reserve_final"], 1)

    def test_compute_medal_ranks_official_kaggle_brackets(self) -> None:
        self.assertEqual(compute_medal_ranks(None), (None, None, None))
        self.assertEqual(compute_medal_ranks(0), (None, None, None))
        self.assertEqual(compute_medal_ranks(5), (None, 1, 2))
        self.assertEqual(compute_medal_ranks(23), (2, 4, 9))
        self.assertEqual(compute_medal_ranks(91), (9, 18, 36))
        self.assertEqual(compute_medal_ranks(100), (10, 20, 40))
        self.assertEqual(compute_medal_ranks(249), (10, 49, 99))
        self.assertEqual(compute_medal_ranks(250), (10, 50, 100))
        self.assertEqual(compute_medal_ranks(500), (11, 50, 100))
        self.assertEqual(compute_medal_ranks(999), (11, 50, 100))
        self.assertEqual(compute_medal_ranks(1000), (12, 50, 100))
        self.assertEqual(compute_medal_ranks(2594), (15, 129, 259))
        self.assertEqual(compute_medal_ranks(5000), (20, 250, 500))
        self.assertEqual(compute_medal_ranks(7387), (24, 369, 738))

    def test_medal_cutoffs_extracted_from_csv_zip_and_backfilled_from_legacy_cache(self) -> None:
        import io
        import zipfile
        from unittest import mock

        # Build a 1000-team leaderboard CSV zip (direction=max, score = 1000 - rank + 0.5)
        buf = io.BytesIO()
        csv_lines = ["Rank,TeamId,TeamName,Score"]
        for r in range(1, 1001):
            name = "zhitaoz" if r == 45 else f"team-{r}"
            csv_lines.append(f"{r},{r},{name},{1000 - r + 0.5:.2f}")
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("lb.csv", "\n".join(csv_lines))
        zbytes = buf.getvalue()

        def fake_open_bytes(_opener, req, _timeout):
            if "leaderboard/download" in req.full_url:
                return zbytes
            return json.dumps([{"teamName": "zhitaoz", "submittedBy": "zhitaoz", "publicScore": "955.5", "status": "complete"}]).encode("utf-8")

        with mock.patch("board.benchmarks._load_kaggle_auth_header", return_value="Bearer tok"), mock.patch(
            "board.benchmarks._open_bytes_with_retry", side_effect=fake_open_bytes
        ):
            rec = fetch_kaggle_live_standings("demo-comp", "max", proxy_url=None)

        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["total_teams"], 1000)
        self.assertEqual(rec["rank"], 45)
        self.assertEqual(rec["lb_gold_rank"], 12)
        self.assertEqual(rec["lb_silver_rank"], 50)
        self.assertEqual(rec["lb_bronze_rank"], 100)
        self.assertAlmostEqual(rec["lb_top1"], 999.5)
        self.assertAlmostEqual(rec["lb_top10"], 990.5)
        self.assertAlmostEqual(rec["lb_gold"], 988.5)
        self.assertAlmostEqual(rec["lb_silver"], 950.5)
        self.assertAlmostEqual(rec["lb_bronze"], 900.5)

        # Verify legacy cache entry missing lb_gold triggers one-time backfill and exposes fields in build_benchmarks
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            t_now = 1795900000.0
            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "squares-in-squares": {
                                "fetched_at": t_now - 30.0,
                                "subs_ok": True,
                                "direction": "min",
                                "my_public": 22.087,
                                "lb_top1": 22.039,
                                "lb_top10": 22.060,
                                "rank": 90,
                                "total_teams": 2594,
                            }
                        },
                        "open_source": {},
                    }
                ),
                encoding="utf-8",
            )
            called = []

            def fake_standings(slug, direction, _proxy, _timeout):
                called.append(slug)
                if slug == "squares-in-squares":
                    return {
                        "fetched_at": t_now,
                        "subs_ok": True,
                        "direction": "min",
                        "my_public": 22.087,
                        "lb_top1": 22.039,
                        "lb_top10": 22.060,
                        "lb_gold": 22.072,
                        "lb_silver": 22.088,
                        "lb_bronze": 22.095,
                        "lb_gold_rank": 15,
                        "lb_silver_rank": 129,
                        "lb_bronze_rank": 259,
                        "rank": 90,
                        "total_teams": 2594,
                    }
                return None

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=True,
                live_fetcher=lambda *_: None,
                standings_fetcher=fake_standings,
                egguo_fetcher=lambda *_: None,
                clock=lambda: t_now,
            )
            store.build_benchmarks([], {"running"})
            import time as _t

            for _ in range(40):
                bm, _, sync = store.build_benchmarks([], {"running"})
                if not sync.get("in_flight") and bm["squares-in-squares"].get("lb_gold") is not None:
                    break
                _t.sleep(0.05)

            self.assertIn("squares-in-squares", called)
            sq = bm["squares-in-squares"]
            self.assertAlmostEqual(sq["lb_gold"], 22.072)
            self.assertAlmostEqual(sq["lb_silver"], 22.088)
            self.assertAlmostEqual(sq["lb_bronze"], 22.095)
            self.assertEqual(sq["lb_gold_rank"], 15)
            self.assertEqual(sq["lb_silver_rank"], 129)
            self.assertEqual(sq["lb_bronze_rank"], 259)

    def test_standings_history_seeding_rank_deltas_and_two_tier_harvest_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pf_dir = Path(tmp) / "portfolio"
            pf_dir.mkdir(parents=True)
            hist_path = Path(tmp) / "standings_history.jsonl"

            # Older JSON snapshot (2026-11-23): obscura rank 20, squares rank 120
            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-11-23T19:00:00+08:00",
                        "items": [
                            {
                                "slug": "obscura",
                                "title": "OBSCURA",
                                "order": "升序",
                                "baseline": 1.14,
                                "best_score": 1.05,
                                "top1": 0.92,
                                "rank": 20,
                                "total_teams": 100,
                            },
                            {
                                "slug": "squares-in-squares",
                                "title": "Squares in Squares",
                                "order": "升序",
                                "baseline": 22.15,
                                "best_score": 22.10,
                                "top1": 22.04,
                                "rank": 120,
                                "total_teams": 2500,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Newer HTML snapshot (2026-11-24): obscura improved to rank 14 (+6), squares dropped to 130 (-10)
            html_payload = json.dumps(
                {
                    "updated_at": "2026-11-24T09:00:00+08:00",
                    "items": [
                        {
                            "slug": "obscura",
                            "title": "OBSCURA",
                            "order": "升序",
                            "baseline": 1.14,
                            "best_score": 1.04,
                            "top1": 0.92,
                            "rank": 14,
                            "total_teams": 100,
                        },
                        {
                            "slug": "squares-in-squares",
                            "title": "Squares in Squares",
                            "order": "升序",
                            "baseline": 22.15,
                            "best_score": 22.10,
                            "top1": 22.04,
                            "rank": 130,
                            "total_teams": 2500,
                        },
                        {
                            "slug": "name-that-llm",
                            "title": "Name That LLM",
                            "order": "降序",
                            "baseline": 0.72,
                            "best_score": 0.72,
                            "top1": 0.80,
                            "rank": 200,
                            "total_teams": 2000,
                        },
                    ],
                }
            )
            (pf_dir / "KAGGLE_PORTFOLIO_TARGETS.html").write_text(
                f"<script>\n// PORTFOLIO_DATA_START\nconst PORTFOLIO_DATA = {html_payload};\n// PORTFOLIO_DATA_END\n</script>",
                encoding="utf-8",
            )

            # Live run clock = 2026-11-29 12:00:00 CST (epoch 1795924800.0)
            t_now = 1795924800.0
            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                egguo_registry_path=None,
                roots=[],
                cache_path=None,
                history_path=hist_path,
                enable_live_kaggle=False,
                clock=lambda: t_now,
            )
            runs = [
                # 1) MID public score on obscura beats primary_public 1.04 (min direction) -> confirmed mid_public
                {
                    "run_id": "b--ob-mid",
                    "name": "ob-mid",
                    "competition": "obscura",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "mcrmse",
                    "best_public_score": 1.02,
                    "best_public_artifact_path": "/tmp/ob/selected/sub.csv",
                    "last_activity_epoch": t_now - 300.0,
                },
                # 2) Deterministic Type A local deliverable score on squares-in-squares beats primary_public 22.10 -> confirmed type_a_local
                {
                    "run_id": "b--sq-r5",
                    "name": "sq-r5",
                    "competition": "squares-in-squares",
                    "effective_status": "running",
                    "metric_mode": "min",
                    "metric_name": "sum_side",
                    "baseline_score": 22.10,
                    "best_deliverable_score": 22.075,
                    "best_deliverable_artifact_path": "/tmp/sq/selected/submission.csv",
                    "has_non_baseline_deliverable_gain": True,
                    "last_activity_epoch": t_now - 100.0,
                },
                # 2b) Sub-slice Type A run (squares-slice20 scoring 0.45 vs 22.10) MUST be rejected by scale/slice guard
                {
                    "run_id": "b--sq-slice20",
                    "name": "squares-slice20-r2",
                    "competition": "squares-in-squares",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "dev_score",
                    "best_deliverable_score": 0.453,
                    "best_deliverable_artifact_path": "/tmp/sq-slice/delivery.zip",
                    "last_activity_epoch": t_now - 50.0,
                },
                # 3) Type C local deliverable gain on name-that-llm (no beating MID public) -> pending_verify
                {
                    "run_id": "b--ntl-r2",
                    "name": "ntl-r2",
                    "competition": "name-that-llm",
                    "effective_status": "running",
                    "metric_mode": "max",
                    "metric_name": "bacc",
                    "baseline_score": 0.70,
                    "best_deliverable_score": 0.76,
                    "delta_deliverable_vs_baseline": 0.06,
                    "best_deliverable_artifact_path": "/tmp/ntl/selected/bundle",
                    "has_non_baseline_deliverable_gain": True,
                    "is_kernels_only": True,
                    "last_activity_epoch": t_now - 200.0,
                },
            ]
            benchmarks, _, _ = store.build_benchmarks(runs, {"running"})
            # primary_public stays 1.04 while my_public reflects live_rsi 1.02
            self.assertAlmostEqual(benchmarks["obscura"]["primary_public"], 1.04)
            self.assertAlmostEqual(benchmarks["obscura"]["my_public"], 1.02)
            # History seeded with 2026-11-23, 2026-11-24, plus today's snapshot -> >=3 days
            hist = store.get_standings_history(limit_days=10)
            self.assertGreaterEqual(len(hist), 3)
            self.assertEqual(hist[0]["date"], "2026-11-23")
            self.assertEqual(hist[1]["date"], "2026-11-24")
            self.assertTrue(hist_path.is_file())

            # Rank delta compared against previous snapshot (2026-11-24 -> today identical ranks, or 11-23->11-24):
            # Test a rank move on next day to verify positive rank_delta
            bm_today = dict(benchmarks)
            hq = store.build_harvest_queue(bm_today, runs, now=t_now)
            conf_by_comp = {c["competition"]: c for c in hq["confirmed"]}
            pend_by_comp = {p["competition"]: p for p in hq["pending_verify"]}

            self.assertIn("obscura", conf_by_comp)
            self.assertEqual(conf_by_comp["obscura"]["source"], "mid_public")
            self.assertAlmostEqual(conf_by_comp["obscura"]["candidate_score"], 1.02)
            self.assertAlmostEqual(conf_by_comp["obscura"]["gain"], 0.02, places=6)

            self.assertIn("squares-in-squares", conf_by_comp)
            self.assertEqual(conf_by_comp["squares-in-squares"]["source"], "type_a_local")
            self.assertAlmostEqual(conf_by_comp["squares-in-squares"]["candidate_score"], 22.075)

            self.assertNotIn("name-that-llm", conf_by_comp)
            self.assertIn("name-that-llm", pend_by_comp)
            self.assertTrue(pend_by_comp["name-that-llm"]["is_kernels_only"])
            self.assertAlmostEqual(pend_by_comp["name-that-llm"]["local_delta"], 0.06, places=6)

    def test_build_harvest_queue_excludes_scored_pending_verify_without_resurrecting_older_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pf_dir = Path(tmp) / "portfolio"
            pf_dir.mkdir(parents=True)
            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-12-01T12:00:00+08:00",
                        "items": [
                            {
                                "slug": "climx-main-track",
                                "title": "ClimX",
                                "order": "降序",
                                "baseline": 0.08,
                                "best_score": 0.09407,
                                "top1": 0.15,
                                "rank": 139,
                                "total_teams": 318,
                            },
                            {
                                "slug": "neurips-2026-smart-buildings",
                                "title": "Smart Buildings",
                                "order": "升序",
                                "baseline": 0.01,
                                "best_score": 0.00981,
                                "top1": 0.004,
                                "rank": 285,
                                "total_teams": 690,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            t_now = 1796200000.0
            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                egguo_registry_path=None,
                roots=[],
                cache_path=None,
                history_path=None,
                enable_live_kaggle=False,
                clock=lambda: t_now,
            )

            climx_old_art = str(Path(tmp) / "climx_r1" / "delivery.zip")
            climx_new_art = str(Path(tmp) / "climx_r6" / "delivery.zip")
            climx_newer_art = str(Path(tmp) / "climx_r7" / "delivery.zip")
            sb_art = str(Path(tmp) / "sb_r5" / "kaggle_bundle.zip")

            runs = [
                # Older superseded climx run within 14d window
                {
                    "run_id": "climx-r1",
                    "name": "climx-r1",
                    "competition": "climx-main-track",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "metric_name": "heldout_rnnse",
                    "baseline_score": 0.08,
                    "best_deliverable_score": 0.109,
                    "best_deliverable_candidate_id": "r1:1",
                    "best_deliverable_artifact_path": climx_old_art,
                    "has_non_baseline_deliverable_gain": True,
                    "last_activity_epoch": t_now - 4 * 86400.0,
                },
                # Latest climx run already scored via harvest_jobs
                {
                    "run_id": "climx-r6",
                    "name": "climx-r6",
                    "competition": "climx-main-track",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "metric_name": "heldout_rnnse",
                    "baseline_score": 0.08,
                    "best_deliverable_score": 0.1004,
                    "best_deliverable_candidate_id": "r6:12",
                    "best_deliverable_artifact_path": climx_new_art,
                    "has_non_baseline_deliverable_gain": True,
                    "last_activity_epoch": t_now - 86400.0,
                },
                # Smart buildings active score_wait job should remain in pending_verify
                {
                    "run_id": "sb-r5",
                    "name": "sb-r5",
                    "competition": "neurips-2026-smart-buildings",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "gateway_mae",
                    "baseline_score": 0.008,
                    "best_deliverable_score": 0.0066,
                    "best_deliverable_candidate_id": "t5:5",
                    "best_deliverable_artifact_path": sb_art,
                    "has_non_baseline_deliverable_gain": True,
                    "is_kernels_only": True,
                    "last_activity_epoch": t_now - 86400.0,
                },
            ]
            benchmarks, _, _ = store.build_benchmarks(runs, set())
            harvest_jobs = [
                {
                    "job_id": "hv-climx",
                    "competition": "climx-main-track",
                    "run_id": "climx-r6",
                    "candidate_id": "r6:12",
                    "artifact_path": climx_new_art,
                    "phase": "scored",
                },
                {
                    "job_id": "hv-sb",
                    "competition": "neurips-2026-smart-buildings",
                    "run_id": "sb-r5",
                    "candidate_id": "t5:5",
                    "artifact_path": sb_art,
                    "phase": "score_wait",
                },
            ]

            hq = store.build_harvest_queue(benchmarks, runs, now=t_now, harvest_jobs=harvest_jobs)
            pend_by_comp = {p["competition"]: p for p in hq["pending_verify"]}
            # Scored climx-r6 excluded AND older climx-r1 NOT resurrected
            self.assertNotIn("climx-main-track", pend_by_comp)
            # Active score_wait sb-r5 remains in pending_verify
            self.assertIn("neurips-2026-smart-buildings", pend_by_comp)

            # Match by (competition, run_id, candidate_id) even if artifact_path differs/empty
            hq_by_cand = store.build_harvest_queue(
                benchmarks,
                runs,
                now=t_now,
                harvest_jobs=[
                    {
                        "job_id": "hv-climx-id",
                        "competition": "climx-main-track",
                        "run_id": "climx-r6",
                        "candidate_id": "r6:12",
                        "artifact_path": "",
                        "phase": "scored",
                    }
                ],
            )
            self.assertNotIn("climx-main-track", {p["competition"] for p in hq_by_cand["pending_verify"]})

            # Newer run with different run_id & artifact_path re-enters pending_verify
            runs_with_newer = [
                *runs,
                {
                    "run_id": "climx-r7",
                    "name": "climx-r7",
                    "competition": "climx-main-track",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "metric_name": "heldout_rnnse",
                    "baseline_score": 0.08,
                    "best_deliverable_score": 0.112,
                    "best_deliverable_candidate_id": "r7:1",
                    "best_deliverable_artifact_path": climx_newer_art,
                    "has_non_baseline_deliverable_gain": True,
                    "last_activity_epoch": t_now - 600.0,
                },
            ]
            hq2 = store.build_harvest_queue(benchmarks, runs_with_newer, now=t_now, harvest_jobs=harvest_jobs)
            pend2 = {p["competition"]: p for p in hq2["pending_verify"]}
            self.assertIn("climx-main-track", pend2)
            self.assertEqual(pend2["climx-main-track"]["run_id"], "climx-r7")

    def test_dec2026_curated_medal_pool_group_reuses_live_data_and_isolates_non_medal(self) -> None:
        from board.benchmarks import DEC2026_MEDAL_POOL_ID, PRIMARY_BOARD_ORDER

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            mem_dir = Path(tmp) / "memory" / "competitions"
            for slug in (
                "google-verifiable-quantum-circuit-compilation",
                "santa-2026",
                "name-that-llm",
                "enveda-CASMI26-molecule-id-mass-spectra",
            ):
                (mem_dir / slug).mkdir(parents=True)

            # 2026-12-03 10:00:00 UTC
            t_now = 1796292000.0
            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "google-verifiable-quantum-circuit-compilation": {
                                "fetched_at": t_now - 60.0,
                                "subs_ok": True,
                                "direction": "max",
                                "my_public": 33.62555,
                                "subs": 20,
                                "lb_top1": 35.16799,
                                "lb_top10": 33.86322,
                                "lb_gold": 33.71332,
                                "lb_silver": 33.62331,
                                "lb_bronze": 33.62245,
                                "rank": 150,
                                "total_teams": 4124,
                            },
                            "santa-2026": {
                                "fetched_at": t_now - 60.0,
                                "subs_ok": True,
                                "direction": "min",
                                "my_public": 126629.0,
                                "subs": 20,
                                "lb_top1": 122921.0,
                                "lb_top10": 123994.0,
                                "rank": 1541,
                                "total_teams": 4248,
                            },
                            "name-that-llm": {
                                "fetched_at": t_now - 60.0,
                                "subs_ok": True,
                                "direction": "max",
                                "my_public": 0.72,
                                "subs": 12,
                                "lb_top1": 0.825,
                                "rank": 1689,
                                "total_teams": 7893,
                            },
                            "enveda-CASMI26-molecule-id-mass-spectra": {
                                "fetched_at": t_now - 60.0,
                                "subs_ok": True,
                                "direction": "max",
                                "my_public": 0.509,
                                "subs": 16,
                                "lb_top1": 0.573,
                                "rank": 1595,
                                "total_teams": 6631,
                            },
                        },
                        "open_source": {},
                    }
                ),
                encoding="utf-8",
            )

            runs = [
                {
                    "run_id": "comp--quantum-r5",
                    "name": "quantum-r5",
                    "competition": "google-verifiable-quantum-circuit-compilation",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "best_local_score": 33.62555,
                    "best_public_score": 33.62555,
                    "last_activity_epoch": t_now - 100.0,
                },
                {
                    "run_id": "comp--santa-r2",
                    "name": "santa-r2",
                    "competition": "santa-2026",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "best_local_score": 126629.0,
                    "last_activity_epoch": t_now - 200.0,
                },
            ]

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                history_path=None,
                enable_live_kaggle=False,
                clock=lambda: t_now,
            )
            benchmarks, standings, _ = store.build_benchmarks(runs, {"running", "closeout", "crashed"})
            groups = store.build_curated_groups(
                benchmarks,
                runs,
                now=t_now,
                competition_memory_dir=mem_dir,
            )

            # Original primary board order untouched and 2 uncached new slugs not injected into standings
            self.assertEqual(len(PRIMARY_BOARD_ORDER), 13)
            standings_slugs = {s["competition"] for s in standings}
            self.assertNotIn("generalist-gaming-agent", standings_slugs)
            self.assertNotIn("physical-engineerings-last-exam", standings_slugs)

            grp = next((g for g in groups if g["id"] == DEC2026_MEDAL_POOL_ID), None)
            self.assertIsNotNone(grp)
            assert grp is not None

            expected_slugs = [
                "generalist-gaming-agent",
                "google-verifiable-quantum-circuit-compilation",
                "santa-2026",
                "name-that-llm",
                "enveda-CASMI26-molecule-id-mass-spectra",
                "physical-engineerings-last-exam",
            ]
            self.assertEqual([it["competition"] for it in grp["items"]], expected_slugs)
            self.assertEqual(len(grp["medal_items"]), 5)
            self.assertEqual(len(grp["special_items"]), 1)
            self.assertTrue(all(it["awards_points"] is True for it in grp["medal_items"]))
            self.assertEqual(grp["special_items"][0]["competition"], "physical-engineerings-last-exam")
            self.assertIs(grp["special_items"][0]["awards_points"], False)
            self.assertEqual(grp["special_items"][0]["tier"], "special_non_medal")
            self.assertIn("非奖牌", grp["special_items"][0]["tier_label"])

            counts = grp["counts"]
            self.assertEqual(counts["total"], 6)
            self.assertEqual(counts["medal_total"], 5)
            self.assertEqual(counts["special_non_medal_total"], 1)
            self.assertEqual(counts["medal_entered"], 4)
            self.assertEqual(counts["medal_new"], 1)
            self.assertEqual(counts["medal_closing_soon"], 1)
            self.assertEqual(counts["medal_total_prize_usd"], 350000)
            self.assertEqual(counts["special_total_prize_usd"], 400000)
            # Quantum rank 150/4124 -> silver medal (top 5% = 206); non-medal special must not affect medal tally
            self.assertEqual(counts["medal_silver"], 1)
            self.assertEqual(counts["medal_won_total"], 1)

            by_slug = {it["competition"]: it for it in grp["items"]}

            # 4 entered competitions reuse live scores, ranks, runs, and tree paths
            q = by_slug["google-verifiable-quantum-circuit-compilation"]
            self.assertAlmostEqual(q["my_public"], 33.62555)
            self.assertEqual(q["rank"], 150)
            self.assertEqual(q["total_runs"], 1)
            self.assertEqual(q["latest_run"]["run_id"], "comp--quantum-r5")
            self.assertIsNotNone(q["tree_path"])
            self.assertEqual(q["reward"], "150,000 Usd")
            self.assertEqual(q["merger_deadline"], "2027-01-13")

            sa = by_slug["santa-2026"]
            self.assertAlmostEqual(sa["my_public"], 126629.0)
            self.assertEqual(sa["max_daily_submissions"], 100)
            self.assertEqual(sa["total_runs"], 1)
            self.assertIsNotNone(sa["tree_path"])

            ev = by_slug["enveda-CASMI26-molecule-id-mass-spectra"]
            self.assertTrue(ev["closing_soon"])
            self.assertEqual(ev["merger_deadline"], "2026-12-07")

            # 2 brand-new competitions with zero local runs/cache work cleanly without errors
            gga = by_slug["generalist-gaming-agent"]
            self.assertEqual(gga["participation"], "new")
            self.assertIs(gga["awards_points"], True)
            self.assertEqual(gga["total_runs"], 0)
            self.assertIsNone(gga["my_public"])
            self.assertIsNone(gga["tree_path"])
            self.assertEqual(gga["total_teams"], 1365)
            self.assertEqual(gga["max_daily_submissions"], 5)
            self.assertTrue(gga["kernels_only"])
            self.assertEqual(gga["kaggle_url"], "https://www.kaggle.com/competitions/generalist-gaming-agent")

            pe = by_slug["physical-engineerings-last-exam"]
            self.assertEqual(pe["participation"], "new")
            self.assertIs(pe["awards_points"], False)
            self.assertEqual(pe["total_runs"], 0)
            self.assertIsNone(pe["my_public"])
            self.assertIsNone(pe["tree_path"])
            self.assertEqual(pe["total_teams"], 162)
            self.assertEqual(pe["max_daily_submissions"], 1)
            self.assertEqual(pe["reward"], "400,000 Usd")
            self.assertEqual(pe["kaggle_url"], "https://www.kaggle.com/competitions/physical-engineerings-last-exam")

    def test_build_harvest_queue_prunes_primary_scored_confirmed_while_preserving_pool_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pf_dir = Path(tmp) / "portfolio"
            pf_dir.mkdir(parents=True)
            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-12-06T12:00:00+08:00",
                        "items": [
                            {
                                "slug": "google-verifiable-quantum-circuit-compilation",
                                "title": "Quantum",
                                "order": "降序",
                                "baseline": 33.0,
                                "best_score": 33.40,
                                "top1": 34.0,
                                "rank": 150,
                                "total_teams": 4000,
                            },
                            {
                                "slug": "squares-in-squares",
                                "title": "Squares",
                                "order": "升序",
                                "baseline": 22.15,
                                "best_score": 22.09,
                                "top1": 22.04,
                                "rank": 200,
                                "total_teams": 2600,
                            },
                            {
                                "slug": "climx-main-track",
                                "title": "ClimX",
                                "order": "降序",
                                "baseline": 0.09,
                                "best_score": 0.094,
                                "top1": 0.15,
                                "rank": 139,
                                "total_teams": 318,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            t_now = 1796550000.0
            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                egguo_registry_path=None,
                roots=[],
                cache_path=None,
                history_path=None,
                enable_live_kaggle=False,
                clock=lambda: t_now,
            )

            q_art = str(Path(tmp) / "quantum" / "submission.zip")
            sq_art = str(Path(tmp) / "squares" / "submission.csv")
            cl_art = str(Path(tmp) / "climx" / "delivery.zip")

            runs = [
                # Type A candidate beating primary_public (already submitted by zhitaoz)
                {
                    "run_id": "q-r10",
                    "name": "quantum-r10",
                    "competition": "google-verifiable-quantum-circuit-compilation",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "metric_name": "score",
                    "best_deliverable_score": 33.61,
                    "best_deliverable_candidate_id": "public-component-screen:1",
                    "best_deliverable_artifact_path": q_art,
                    "has_non_baseline_deliverable_gain": True,
                    "last_activity_epoch": t_now - 3600.0,
                },
                # Non-primary MID pool candidate beating primary_public (already promoted & scored on zhitaoz via fp match)
                {
                    "run_id": "sq-r4",
                    "name": "squares-r4",
                    "competition": "squares-in-squares",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "sum_side",
                    "best_public_score": 22.085,
                    "best_public_submission": {
                        "public_score": 22.085,
                        "candidate_id": "union:1",
                        "artifact_path": sq_art,
                        "artifact_fingerprint": "fp-sq-1",
                        "phase": "scored",
                        "submission_status": "complete",
                    },
                    "last_activity_epoch": t_now - 3600.0,
                },
            ]
            benchmarks, _, _ = store.build_benchmarks(runs, set())
            harvest_jobs = [
                # Primary zhitaoz scored job matching quantum Type A by (run_id, candidate_id) / artifact_path
                {
                    "job_id": "hv-q",
                    "competition": "google-verifiable-quantum-circuit-compilation",
                    "run_id": "q-r10",
                    "candidate_id": "public-component-screen:1",
                    "artifact_path": q_art,
                    "artifact_fingerprint": "fp-q-1",
                    "kaggle_owner": "zhitaoz",
                    "phase": "scored",
                    "public_score": 33.62644,
                },
                # Primary zhitaoz scored job matching squares by artifact_fingerprint
                {
                    "job_id": "hv-sq",
                    "competition": "squares-in-squares",
                    "run_id": "other-id",
                    "candidate_id": "other-cand",
                    "artifact_path": "/some/other/path.csv",
                    "artifact_fingerprint": "fp-sq-1",
                    "kaggle_owner": "zhitaoz",
                    "phase": "scored",
                    "public_score": 22.085,
                },
                # Non-primary pool account (lilac1996) scored job beating climx 0.094 -> MUST be promoted to confirmed!
                {
                    "job_id": "hv-cl-pool",
                    "competition": "climx-main-track",
                    "run_id": "cl-r8",
                    "run_name": "climx-r8",
                    "candidate_id": "t0:1",
                    "artifact_path": cl_art,
                    "artifact_fingerprint": "fp-cl-1",
                    "kaggle_owner": "lilac1996",
                    "phase": "scored",
                    "public_score": 0.09802,
                    "submission_status": "complete",
                },
            ]

            hq = store.build_harvest_queue(benchmarks, runs, now=t_now, harvest_jobs=harvest_jobs)
            conf_by_comp = {c["competition"]: c for c in hq["confirmed"]}
            self.assertNotIn("google-verifiable-quantum-circuit-compilation", conf_by_comp)
            self.assertNotIn("squares-in-squares", conf_by_comp)
            self.assertIn("climx-main-track", conf_by_comp)
            self.assertAlmostEqual(conf_by_comp["climx-main-track"]["candidate_score"], 0.09802)

    def test_fetch_kaggle_live_standings_merges_pool_accounts_safely(self) -> None:
        import io
        import urllib.error
        import zipfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_aodi = root / "aodi.token"
            tok_ma = root / "ma.token"
            tok_lila = root / "lila.token"
            tok_aodi.write_text("SECRET_TOKEN_AODI_999\n", encoding="utf-8")
            tok_ma.write_text("SECRET_TOKEN_MA_888\n", encoding="utf-8")
            tok_lila.write_text("SECRET_TOKEN_LILA_777\n", encoding="utf-8")

            pool_file = root / "pool.json"
            pool_file.write_text(
                json.dumps(
                    {
                        "accounts": [
                            {
                                "name": "zhitaoz",
                                "owner": "zhitaoz",
                                "priority": 0,
                                "enabled": True,
                                "token_file": str(tok_aodi),
                            },
                            {
                                "name": "wangaodi",
                                "owner": "aodiwang",
                                "priority": 1,
                                "enabled": True,
                                "token_file": str(tok_aodi),
                                "exclude_competitions": [],
                            },
                            {
                                "name": "maqiancheng",
                                "owner": "maqiancheng93",
                                "priority": 2,
                                "enabled": True,
                                "token_file": str(tok_ma),
                                "exclude_competitions": [],
                            },
                            {
                                "name": "yutong",
                                "owner": "lilac1996",
                                "priority": 3,
                                "enabled": True,
                                "token_file": str(tok_lila),
                                "exclude_competitions": ["excluded-comp"],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            buf = io.BytesIO()
            csv_lines = ["Rank,TeamId,TeamName,Score"]
            for r in range(1, 201):
                if r == 10:
                    name, sc = "aodi_wang", 0.550
                elif r == 15:
                    name, sc = "Qiancheng Ma", 0.545
                elif r == 30:
                    name, sc = "zhitaoz", 0.509
                else:
                    name, sc = f"team-{r}", round(0.560 - r * 0.0015, 4)
                csv_lines.append(f"{r},{r},{name},{sc}")
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("lb.csv", "\n".join(csv_lines))
            zbytes = buf.getvalue()

            seen_auths: List[str] = []

            def fake_open_bytes(_opener, req, _timeout):
                auth = req.headers.get("Authorization") or ""
                seen_auths.append(auth)
                if "leaderboard/download" in req.full_url:
                    return zbytes
                if auth == "Bearer SECRET_TOKEN_AODI_999":
                    return json.dumps(
                        [{"ref": 123456, "teamName": "aodi_wang", "submittedBy": "aodiwang", "publicScore": "0.550", "status": "complete"}]
                    ).encode("utf-8")
                if auth == "Bearer SECRET_TOKEN_MA_888":
                    raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", None, None)
                if auth == "Bearer SECRET_TOKEN_LILA_777":
                    # Team name missing from LB CSV -> tests _estimate_rank_from_rows fallback
                    return json.dumps(
                        [{"ref": 123457, "teamName": "lilac_new_team", "submittedBy": "lilac1996", "publicScore": "0.556", "status": "complete"}]
                    ).encode("utf-8")
                return json.dumps(
                    [{"teamName": "zhitaoz", "submittedBy": "zhitaoz", "publicScore": "0.509", "status": "complete"}]
                ).encode("utf-8")

            with mock.patch("board.benchmarks._load_kaggle_auth_header", return_value="Bearer PRIMARY_TOK_111"), mock.patch(
                "board.benchmarks._open_bytes_with_retry", side_effect=fake_open_bytes
            ):
                rec = fetch_kaggle_live_standings(
                    "enveda-CASMI26-molecule-id-mass-spectra",
                    "max",
                    proxy_url=None,
                    pool_path=pool_file,
                    owned_refs={("enveda-CASMI26-molecule-id-mass-spectra","aodiwang","123456"):None,
                                ("excluded-comp","aodiwang","123456"):None,
                                ("enveda-CASMI26-molecule-id-mass-spectra","lilac1996","123457"):None},
                    primary_owner="zhitaoz",
                )

            self.assertIsNotNone(rec)
            assert rec is not None
            # Primary stays strictly zhitaoz
            self.assertAlmostEqual(rec["my_public"], 0.509)
            self.assertEqual(rec["rank"], 30)
            # Pool picks lilac1996 (0.556) over aodiwang (0.550); maqiancheng93 403 degraded cleanly
            self.assertTrue(rec["pool_checked"])
            self.assertAlmostEqual(rec["pool_public"], 0.556)
            self.assertEqual(rec["pool_account"], "lilac1996")
            self.assertEqual(rec["pool_rank"], 3)
            self.assertEqual(rec["pool_accounts"]["aodiwang"]["rank"], 10)
            self.assertAlmostEqual(rec["pool_accounts"]["aodiwang"]["score"], 0.550)
            self.assertEqual(rec["pool_accounts"]["lilac1996"]["rank"], 3)

            serialized = json.dumps(rec)
            self.assertNotIn("SECRET_TOKEN", serialized)
            self.assertNotIn("PRIMARY_TOK", serialized)
            self.assertNotIn(str(tok_aodi), serialized)

            # Verify excluded competition skips lilac1996
            seen_auths.clear()
            with mock.patch("board.benchmarks._load_kaggle_auth_header", return_value="Bearer PRIMARY_TOK_111"), mock.patch(
                "board.benchmarks._open_bytes_with_retry", side_effect=fake_open_bytes
            ):
                rec_excl = fetch_kaggle_live_standings(
                    "excluded-comp",
                    "max",
                    proxy_url=None,
                    pool_path=pool_file,
                    owned_refs={("enveda-CASMI26-molecule-id-mass-spectra","aodiwang","123456"):None,
                                ("excluded-comp","aodiwang","123456"):None,
                                ("enveda-CASMI26-molecule-id-mass-spectra","lilac1996","123457"):None},
                    primary_owner="zhitaoz",
                )
            self.assertNotIn("Bearer SECRET_TOKEN_LILA_777", seen_auths)
            assert rec_excl is not None
            self.assertAlmostEqual(rec_excl["pool_public"], 0.550)
            self.assertEqual(rec_excl["pool_account"], "aodiwang")

    def test_build_benchmarks_counts_test_pool_and_gen2_while_preserving_primary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pf_dir = root / "portfolio"
            pf_dir.mkdir(parents=True, exist_ok=True)
            t_now = 1796566000.0
            cache_file = root / "kaggle_live_cache.json"
            cache_file.write_text(
                json.dumps(
                    {
                        "standings": {
                            "enveda-CASMI26-molecule-id-mass-spectra": {
                                "fetched_at": t_now - 20.0,
                                "direction": "max",
                                "my_public": 0.509,
                                "rank": 220,
                                "total_teams": 1200,
                                "subs": 5,
                                "subs_ok": True,
                                "pool_checked": True,
                                "pool_public": 0.52,
                                "pool_account": "lilac1996",
                                "pool_rank": 115,
                                "pool_accounts": {
                                    "lilac1996": {"score": 0.52, "rank": 115},
                                    "maqiancheng93": {"score": 0.515, "rank": 140},
                                },
                            },
                            "neurips-2026-smart-buildings": {
                                "fetched_at": t_now - 20.0,
                                "direction": "min",
                                "my_public": 0.00975,
                                "rank": 40,
                                "total_teams": 800,
                                "subs": 5,
                                "subs_ok": True,
                                "pool_checked": True,
                                "pool_public": 0.0097,
                                "pool_account": "zhuoju",
                                "pool_rank": 31,
                                "pool_accounts": {
                                    "zhuoju": {"score": 0.0097, "rank": 31},
                                },
                            },
                            "google-verifiable-quantum-circuit-compilation": {
                                "fetched_at": t_now - 20.0,
                                "direction": "max",
                                "my_public": 33.62644,
                                "rank": 111,
                                "total_teams": 4301,
                                "subs": 2,
                                "subs_ok": True,
                                "pool_checked": False,
                            },
                            "squares-in-squares": {
                                "fetched_at": t_now - 20.0,
                                "direction": "min",
                                "my_public": 22.086823224,
                                "rank": 70,
                                "total_teams": 2594,
                                "subs": 3,
                                "subs_ok": True,
                                "pool_checked": True,
                                "pool_public": 22.0868415878,
                                "pool_account": "maqiancheng93",
                                "pool_rank": 95,
                                "pool_accounts": {
                                    "maqiancheng93": {"score": 22.0868415878, "rank": 95},
                                },
                            },
                            "one-dollar": {
                                "fetched_at": t_now - 20.0,
                                "direction": "min",
                                "my_public": 0.25,
                                "rank": 10,
                                "total_teams": 30,
                                "subs": 2,
                                "subs_ok": True,
                                "pool_checked": True,
                                "pool_public": 0.25,
                                "pool_account": "zhuoju",
                                "pool_rank": 4,
                                "pool_accounts": {
                                    "zhuoju": {"score": 0.25, "rank": 4},
                                },
                            },
                        },
                        "open_source": {},
                    }
                ),
                encoding="utf-8",
            )

            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                history_path=None,
                enable_live_kaggle=False,
                clock=lambda: t_now,
            )

            runs = [
                {
                    "run_id": "enveda-r1",
                    "name": "enveda-r1",
                    "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                    "effective_status": "completed",
                    "metric_mode": "max",
                    "metric_name": "score",
                    "best_public_score": 0.515,
                    "best_public_submission": {
                        "public_score": 0.515,
                        "candidate_id": "cand:1",
                        "artifact_path": str(root / "enveda" / "sub.csv"),
                        "artifact_fingerprint": "fp-env-1",
                        "phase": "scored",
                        "submission_status": "complete",
                    },
                    "last_activity_epoch": t_now - 100.0,
                },
                {
                    "run_id": "one-dollar-r2",
                    "name": "one-dollar-r2",
                    "competition": "one-dollar",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "score",
                    "best_deliverable_score": 0.21,
                    "best_deliverable_candidate_id": "cand:2",
                    "best_deliverable_artifact_path": str(root / "onedollar" / "sub.csv"),
                    "last_activity_epoch": t_now - 90.0,
                },
                {
                    "run_id": "sq-r2",
                    "name": "squares-r2",
                    "competition": "squares-in-squares",
                    "effective_status": "completed",
                    "metric_mode": "min",
                    "metric_name": "sum_side",
                    "best_deliverable_score": 22.086823224,
                    "best_deliverable_candidate_id": "cand:3",
                    "best_deliverable_artifact_path": str(root / "sq" / "sub.csv"),
                    "last_activity_epoch": t_now - 80.0,
                },
            ]
            gen2_runs = [
                {
                    "run_id": "gen2-quantum-r12b",
                    "competition": "google-verifiable-quantum-circuit-compilation",
                    "effective_status": "completed",
                    "public_lb_verified": {
                        "candidate_id": "e-123",
                        "score": 33.66662,
                        "ref": "59443621",
                        "account": "aodiwang",
                    },
                }
            ]

            benchmarks, _, _ = store.build_benchmarks(runs, set(), gen2_runs=gen2_runs)

            # 1) max competition: lilac1996 0.52 > primary 0.509 & run 0.515
            env = benchmarks["enveda-CASMI26-molecule-id-mass-spectra"]
            self.assertAlmostEqual(env["my_public"], 0.52)
            self.assertAlmostEqual(env["primary_public"], 0.509)
            self.assertEqual(env["my_public_source"], "test_pool")
            self.assertEqual(env["my_public_account"], "lilac1996")
            self.assertTrue(env["my_public_is_test_account"])
            self.assertEqual(env["rank"], 115)
            self.assertEqual(env["primary_rank"], 220)
            self.assertEqual([a["account"] for a in env["account_standings"]], ["lilac1996", "maqiancheng93", "zhitaoz"])

            # Harvest queue still keeps primary_public comparison, while annotating all_accounts_best / already_on_any_account
            hq = store.build_harvest_queue(benchmarks, runs, now=t_now)
            conf_by_comp = {c["competition"]: c for c in hq["confirmed"]}
            self.assertEqual(
                set(conf_by_comp.keys()),
                {"enveda-CASMI26-molecule-id-mass-spectra", "one-dollar"},
            )
            self.assertAlmostEqual(conf_by_comp["enveda-CASMI26-molecule-id-mass-spectra"]["all_accounts_best"], 0.52)
            self.assertTrue(conf_by_comp["enveda-CASMI26-molecule-id-mass-spectra"]["already_on_any_account"])
            self.assertAlmostEqual(conf_by_comp["one-dollar"]["all_accounts_best"], 0.25)
            self.assertFalse(conf_by_comp["one-dollar"]["already_on_any_account"])

            # 2) min competition: zhuoju 0.0097 < primary 0.00975
            sb = benchmarks["neurips-2026-smart-buildings"]
            self.assertAlmostEqual(sb["my_public"], 0.0097)
            self.assertAlmostEqual(sb["primary_public"], 0.00975)
            self.assertEqual(sb["my_public_source"], "test_pool")
            self.assertEqual(sb["my_public_account"], "zhuoju")
            self.assertTrue(sb["my_public_is_test_account"])
            self.assertEqual(sb["rank"], 31)
            self.assertEqual(sb["primary_rank"], 40)

            # 3) Gen 2 public_lb_verified (aodiwang 33.66662) updates my_public while primary stays 33.62644
            q = benchmarks["google-verifiable-quantum-circuit-compilation"]
            self.assertAlmostEqual(q["my_public"], 33.66662)
            self.assertAlmostEqual(q["primary_public"], 33.62644)
            self.assertEqual(q["my_public_source"], "gen2_live")
            self.assertEqual(q["my_public_account"], "aodiwang")
            self.assertTrue(q["my_public_is_test_account"])
            self.assertEqual([a["account"] for a in q["account_standings"]], ["aodiwang", "zhitaoz"])

            # 4) Worse test-pool score (min mode: 22.08684 > 22.08682) leaves primary zhitaoz untouched
            sq = benchmarks["squares-in-squares"]
            self.assertAlmostEqual(sq["my_public"], 22.086823224)
            self.assertAlmostEqual(sq["primary_public"], 22.086823224)
            self.assertEqual(sq["my_public_source"], "kaggle_live")
            self.assertEqual(sq["my_public_account"], "zhitaoz")
            self.assertFalse(sq["my_public_is_test_account"])
            self.assertEqual(sq["rank"], 70)
            self.assertEqual([a["account"] for a in sq["account_standings"]], ["zhitaoz", "maqiancheng93"])

            # 5) Tied score + better LB rank on pool account (zhuoju #4 vs zhitaoz #10) adopts better rank
            od = benchmarks["one-dollar"]
            self.assertAlmostEqual(od["my_public"], 0.25)
            self.assertEqual(od["rank"], 4)
            self.assertEqual(od["my_public_account"], "zhuoju")
            self.assertEqual([a["account"] for a in od["account_standings"]], ["zhuoju", "zhitaoz"])

    def test_fetch_kaggle_live_standings_excludes_other_user_pool_submissions(self) -> None:
        import io
        import zipfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_aodi = root / "aodi.token"
            tok_ma = root / "ma.token"
            tok_zhuo = root / "zhuo.token"
            tok_aodi.write_text("TOK_AODI_OWN\n", encoding="utf-8")
            tok_ma.write_text("TOK_MA_OWN\n", encoding="utf-8")
            tok_zhuo.write_text("TOK_ZHUO_OWN\n", encoding="utf-8")

            pool_file = root / "pool.json"
            pool_file.write_text(
                json.dumps(
                    {
                        "accounts": [
                            {"name": "wangaodi", "owner": "aodiwang", "priority": 1, "enabled": True, "token_file": str(tok_aodi)},
                            {"name": "maqiancheng", "owner": "maqiancheng93", "priority": 2, "enabled": True, "token_file": str(tok_ma)},
                            {"name": "lizhuoju", "owner": "zhuoju", "priority": 3, "enabled": True, "token_file": str(tok_zhuo)},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Build 40-team LB CSV descending by 0.001: rank r -> score 0.740 - r * 0.001
            # rank 11 = 0.729 (Qiancheng Ma, Hongjie's submission)
            # rank 12 = 0.728 (Zhuoju, Hongjie's submission)
            # rank 15 = 0.725 (Zeng Zhitao's 0.725 score -> must estimate rank 15, NOT 11!)
            # rank 19 = 0.721 (aodi_wang, Zeng Zhitao's rsi-mid submission -> exact match rank 19)
            # rank 20 = 0.720 (zhitaoz, primary)
            buf = io.BytesIO()
            csv_lines = ["Rank,TeamId,TeamName,Score"]
            for r in range(1, 41):
                sc = round(0.740 - r * 0.001, 3)
                if r == 11:
                    name = "Qiancheng Ma"
                elif r == 12:
                    name = "Zhuoju"
                elif r == 19:
                    name = "aodi_wang"
                elif r == 20:
                    name = "zhitaoz"
                else:
                    name = f"team-{r}"
                csv_lines.append(f"{r},{r},{name},{sc}")
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("lb.csv", "\n".join(csv_lines))
            zbytes = buf.getvalue()

            def fake_open_bytes(_opener, req, _timeout):
                auth = req.headers.get("Authorization") or ""
                if "leaderboard/download" in req.full_url:
                    return zbytes
                if auth == "Bearer TOK_AODI_OWN":
                    return json.dumps(
                        [
                            {
                                "ref": 59043668,
                                "teamName": "aodi_wang",
                                "submittedBy": "aodiwang",
                                "status": "complete", "publicScore": "0.721",
                                "description": "rsi-mid allds-ntl-r2 t0-baseline kv1",
                            },
                            {
                                "ref": 59999999,
                                "teamName": "aodi_wang",
                                "submittedBy": "aodiwang",
                                "status": "complete", "publicScore": "0.735",
                                "description": "Medal-GPU2 Cand1: clean verified [rsi-opt:aodiwang:1]",
                            },
                        ]
                    ).encode("utf-8")
                if auth == "Bearer TOK_MA_OWN":
                    return json.dumps(
                        [
                            {
                                "ref": 59005070,
                                "teamName": "Qiancheng Ma",
                                "submittedBy": "maqiancheng93",
                                "status": "complete", "publicScore": "0.729",
                                "description": "Medal-GPU2 Cand1: clean verified 0.730 PB115",
                            },
                            {
                                "ref": 59328213,
                                "teamName": "Qiancheng Ma",
                                "submittedBy": "maqiancheng93",
                                "status": "complete", "publicScore": "0.725",
                                "description": "ntl-r4 rescue seat2_t2_paired_reader",
                            },
                        ]
                    ).encode("utf-8")
                if auth == "Bearer TOK_ZHUO_OWN":
                    return json.dumps(
                        [
                            {
                                "ref": 58960739,
                                "teamName": "Zhuoju",
                                "submittedBy": "zhuoju",
                                "status": "complete", "publicScore": "0.728",
                                "description": "Overnight RSI-GPU4 [rsi-opt:zhuoju:1]",
                            }
                        ]
                    ).encode("utf-8")
                return json.dumps(
                    [{"ref": 58928171, "teamName": "zhitaoz", "submittedBy": "zhitaoz", "status": "complete", "publicScore": "0.720"}]
                ).encode("utf-8")

            with mock.patch("board.benchmarks._load_kaggle_auth_header", return_value="Bearer TOK_PRI"), mock.patch(
                "board.benchmarks._open_bytes_with_retry", side_effect=fake_open_bytes
            ):
                rec = fetch_kaggle_live_standings(
                    "name-that-llm",
                    "max",
                    proxy_url=None,
                    pool_path=pool_file,
                    primary_owner="zhitaoz",
                    owned_refs={("name-that-llm","maqiancheng93","59328213"):None,
                                ("name-that-llm","aodiwang","59043668"):None},
                )

            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["pool_ownership_v"], 3)
            self.assertAlmostEqual(rec["my_public"], 0.720)
            self.assertEqual(rec["rank"], 20)
            self.assertAlmostEqual(rec["pool_public"], 0.725)
            self.assertEqual(rec["pool_account"], "maqiancheng93")
            # Must estimate rank for Zeng Zhitao's 0.725 (15), NOT Hongjie's 0.729 rank (11)
            self.assertEqual(rec["pool_rank"], 15)
            self.assertEqual(rec["pool_accounts"]["maqiancheng93"], {"score": 0.725, "rank": 15})
            self.assertEqual(rec["pool_accounts"]["aodiwang"], {"score": 0.721, "rank": 19})
            self.assertNotIn("zhuoju", rec["pool_accounts"])

    def test_scan_owned_submission_refs_and_ignores_tree_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_root = root / "disk3"
            # 1. Gen 1 run with MID_LEDGER.json under rsi-* batch dir
            run_dir = ws_root / "rsi-climx-r8" / "run"
            (run_dir / "control").mkdir(parents=True, exist_ok=True)
            (run_dir / "STATE.json").write_text('{"competition":"climx-main-track"}\n', encoding="utf-8")
            (run_dir / "control" / "MID_LEDGER.json").write_text(
                json.dumps({"competition": "climx-main-track", "items": {"t0": {"submission_ref": "59269706"}}}),
                encoding="utf-8",
            )
            # 2. Shallow manual submit receipt (both int & str refs)
            man_dir = ws_root / "demo-clean-push-20261201" / "arm2"
            man_dir.mkdir(parents=True, exist_ok=True)
            (man_dir/"kernel").mkdir()
            (man_dir/"kernel/kernel-metadata.json").write_text(json.dumps(
                {"id":"lilac1996/demo","competition_sources":["demo"]}))
            (man_dir / "submit_receipt.json").write_text(
                json.dumps({"account": "lilac1996", "submission_ref": 59305923, "kernel_ref":"lilac1996/demo"}),
                encoding="utf-8",
            )
            # 3. Gen 2 state dir
            g2_dir = root / "gen2-state"
            (g2_dir / "g2-q" / "host").mkdir(parents=True, exist_ok=True)
            (g2_dir/"g2-q/JUDGE.json").write_text('{"kaggle":{"competition":"demo"}}')
            (g2_dir / "g2-q" / "host" / "PUBLIC_LB.json").write_text(
                json.dumps({"e1":{"public_lb_verified":{"ref": "59443621", "score": 33.66662}}}), encoding="utf-8"
            )
            (g2_dir / "g2-q" / "kaggle-outbox" / "items").mkdir(parents=True, exist_ok=True)
            (g2_dir / "g2-q" / "kaggle-outbox" / "items" / "cand1.json").write_text(
                json.dumps({"competition":"demo","submission_ref": "59438315"}), encoding="utf-8"
            )
            # 4. Harvest jobs file
            hj_path = root / "harvest_jobs.json"
            hj_path.write_text(
                json.dumps({"jobs": {"hv-1": {"competition":"demo","submission_ref": "59246900"}}}), encoding="utf-8"
            )
            # 5. TREE.md mentioning foreign Hongjie ref MUST NOT be picked up
            tree_dir = ws_root / "notes"
            tree_dir.mkdir(parents=True, exist_ok=True)
            (tree_dir / "TREE.md").write_text("59005070 is external top team ref\n", encoding="utf-8")

            refs = scan_owned_submission_refs(
                [str(ws_root)],
                gen2_state_dir=g2_dir,
                harvest_jobs_path=hj_path,
            )
            self.assertEqual(refs, {"59269706", "59305923", "59443621", "59438315", "59246900"})
            self.assertNotIn("59005070", refs)

    def test_scan_competition_score_latencies_filters_late_writeback_and_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_root = root / "disk3"

            # 1. Modern MID_LEDGER (quantum: 1800s score_wait->scored, 1860s created->scored)
            #    PLUS a stalled_timeout Type C item later flipped to phase="scored" WITHOUT "scored" in pt (must SKIP!)
            q_run = ws_root / "rsi-quantum-r1" / "run"
            (q_run / "control").mkdir(parents=True, exist_ok=True)
            (q_run / "STATE.json").write_text('{"competition":"google-verifiable-quantum-circuit-compilation"}\n', encoding="utf-8")
            (q_run / "control" / "MID_LEDGER.json").write_text(
                json.dumps(
                    {
                        "competition": "google-verifiable-quantum-circuit-compilation",
                        "items": {
                            "k1": {
                                "submission_ref": "59319560",
                                "phase": "scored",
                                "created_epoch": 1000.0,
                                "updated_epoch": 2860.0,
                                "phase_timestamps": {
                                    "queued": 1000.0,
                                    "submit_pending": 1040.0,
                                    "score_wait": 1060.0,
                                    "scored": 2860.0,
                                },
                            },
                            "k_stalled_patched": {
                                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                                "submission_ref": "59271098",
                                "phase": "scored",
                                "created_epoch": 1000.0,
                                "updated_epoch": 9265.8,
                                "phase_timestamps": {
                                    "queued": 1000.0,
                                    "score_wait": 3283.6,
                                    "stalled_timeout": 9265.8,
                                },
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            # 2. Legacy MID_LEDGER (climx without phase_timestamps: 60s)
            c_run = ws_root / "rsi-climx-r1" / "run"
            (c_run / "control").mkdir(parents=True, exist_ok=True)
            (c_run / "STATE.json").write_text('{"competition":"climx-main-track"}\n', encoding="utf-8")
            (c_run / "control" / "MID_LEDGER.json").write_text(
                json.dumps(
                    {
                        "competition": "climx-main-track",
                        "items": {
                            "c1": {
                                "submission_ref": "59217086",
                                "phase": "scored",
                                "created_epoch": 2000.0,
                                "updated_epoch": 2060.0,
                                "phase_timestamps": {},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            # 3. Gen 2 outbox (quantum duplicate ref at lower prio -> skipped, + 2nd quantum sample 1900s)
            g2_dir = root / "gen2-state"
            out_dir = g2_dir / "g2-q" / "kaggle-outbox" / "items"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "dup.json").write_text(
                json.dumps(
                    {
                        "competition": "google-verifiable-quantum-circuit-compilation",
                        "ref": "59319560",
                        "phase": "scored",
                        "created_at": 1000.0,
                        "submit_attempted": 1050.0,
                        "scored_at": 5000.0,
                    }
                ),
                encoding="utf-8",
            )
            (out_dir / "new_q.json").write_text(
                json.dumps(
                    {
                        "competition": "google-verifiable-quantum-circuit-compilation",
                        "ref": "59443621",
                        "phase": "scored",
                        "created_at": 3000.0,
                        "submit_attempted": 3020.0,
                        "scored_at": 4920.0,
                    }
                ),
                encoding="utf-8",
            )

            # 4. Harvest jobs:
            #    - smart-buildings valid live poll: cr=1796146789, scored_at=2026-12-02T07:47:36.993Z (1796197656.993), up=1796223352.457 -> wait=25695.464 -> 25695.5s
            #    - quantum duplicate ref at prio 0 -> must NOT override prio 3 (1800s)
            #    - enveda patched up==sa -> must SKIP
            #    - eeg late writeback sa > up -> must SKIP
            hj_path = root / "harvest_jobs.json"
            hj_path.write_text(
                json.dumps(
                    {
                        "jobs": {
                            "hv-sb": {
                                "competition": "neurips-2026-smart-buildings",
                                "submission_ref": "59243265",
                                "phase": "scored",
                                "created_epoch": 1796146789.036,
                                "updated_epoch": 1796223352.457,
                                "scored_at": "2026-12-02T07:47:36.993Z",
                            },
                            "hv-q-dup": {
                                "competition": "google-verifiable-quantum-circuit-compilation",
                                "submission_ref": "59319560",
                                "phase": "scored",
                                "created_epoch": 1000.0,
                                "updated_epoch": 6000.0,
                                "scored_at": "2026-12-06T07:00:00Z",
                            },
                            "hv-env-patched": {
                                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                                "submission_ref": "59244084",
                                "phase": "scored",
                                "created_epoch": 1796146775.0,
                                "updated_epoch": 1796198873.663,
                                "scored_at": "2026-12-02T08:07:53.663Z",
                            },
                            "hv-eeg-late": {
                                "competition": "low-cost-motor-imagery-decoding-for-rehab",
                                "submission_ref": "59217194",
                                "phase": "scored",
                                "created_epoch": 1796146796.0,
                                "updated_epoch": 1796147266.4,
                                "scored_at": "2026-12-03T14:30:27Z",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            stats = scan_competition_score_latencies(
                [str(ws_root)],
                gen2_state_dir=g2_dir,
                harvest_jobs_path=hj_path,
            )

            self.assertIn("google-verifiable-quantum-circuit-compilation", stats)
            q_stat = stats["google-verifiable-quantum-circuit-compilation"]
            self.assertEqual(q_stat["sample_count"], 2)
            self.assertAlmostEqual(q_stat["avg_seconds"], 1850.0, places=1)
            self.assertAlmostEqual(q_stat["min_seconds"], 1800.0, places=1)
            self.assertAlmostEqual(q_stat["max_seconds"], 1900.0, places=1)
            self.assertAlmostEqual(q_stat["avg_total_seconds"], 1890.0, places=1)

            self.assertEqual(stats["climx-main-track"]["sample_count"], 1)
            self.assertAlmostEqual(stats["climx-main-track"]["avg_seconds"], 60.0, places=1)

            self.assertEqual(stats["neurips-2026-smart-buildings"]["sample_count"], 1)
            self.assertAlmostEqual(stats["neurips-2026-smart-buildings"]["avg_seconds"], 25695.5, places=1)

            self.assertNotIn("enveda-CASMI26-molecule-id-mass-spectra", stats)
            self.assertNotIn("low-cost-motor-imagery-decoding-for-rehab", stats)

            # Verify BenchmarkStore surfaces score_latency onto benchmarks and standings
            pf_dir = root / "pf"
            pf_dir.mkdir(parents=True)
            (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
                json.dumps(
                    {
                        "updated_at": "2026-12-06T00:00:00Z",
                        "items": [
                            {"id": 1, "slug": "google-verifiable-quantum-circuit-compilation", "title": "Quantum", "order": "降序"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            store = BenchmarkStore(
                portfolio_dir=pf_dir,
                roots=[str(ws_root)],
                gen2_state_dir=g2_dir,
                harvest_jobs_path=hj_path,
                enable_live_kaggle=False,
            )
            bms, standings, _ = store.build_benchmarks([], set())
            q_bm = bms["google-verifiable-quantum-circuit-compilation"]
            self.assertEqual(q_bm["score_latency"]["sample_count"], 2)
            self.assertAlmostEqual(q_bm["score_latency"]["avg_seconds"], 1850.0, places=1)
            q_st = next(s for s in standings if s["competition"] == "google-verifiable-quantum-circuit-compilation")
            self.assertEqual(q_st["score_latency"], q_bm["score_latency"])

    def test_egguo_public_dashboard_parses_new_schema_without_auth_and_strips_accounts(self) -> None:
        from unittest import mock

        payload = {
            "read_only": True,
            "accounts": ["secret_acct_a", "secret_acct_b"],
            "last_successful_refresh": "2026-12-14T05:00:00+00:00",
            "competitions": [
                {
                    "slug": "enveda-CASMI26-molecule-id-mass-spectra",
                    "title": "Enveda CASMI 2026",
                    "direction": "higher",
                    "deadline": "2026-12-14T23:59:00Z",
                    "status": "active",
                    "team_count": 7358,
                    "awards_medals": True,
                    "has_leaderboard": True,
                    "leader": {"score": 0.591},
                    "open_best": {
                        "score": 0.532,
                        "url": "https://www.kaggle.com/code/cosmorin/casmi26-0-532?scriptVersionId=1",
                        "title": "CASMI26 0.532 Reproduction",
                    },
                    "accounts": {"secret_acct_a": {"score": 0.555, "rank": 12}},
                },
                {
                    "slug": "dal-tabular-turing",
                    "title": "Dal Tabular Turing Test",
                    "direction": "higher",
                    "deadline": "2026-12-28T20:59:59Z",
                    "status": "active",
                    "team_count": 5,
                    "awards_medals": False,
                    "has_leaderboard": True,
                    "leader": {"score": 0.819},
                    "open_best": None,
                    "accounts": {},
                },
                {
                    "slug": "nfl-big-data-bowl-2027",
                    "title": "NFL Big Data Bowl 2027",
                    "direction": None,
                    "deadline": "2027-01-06T23:59:00Z",
                    "status": "active",
                    "team_count": 1087,
                    "awards_medals": False,
                    "has_leaderboard": False,
                    "leader": None,
                    "open_best": None,
                },
                {
                    "slug": "legacy-schema-comp",
                    "title": "Legacy Comp",
                    "direction": "lower",
                    "deadline": "2027-02-01T00:00:00Z",
                    "status": "active",
                    "leaderboard": {"status": "complete", "total": 420},
                    "leader": {"score": 0.12},
                    "candidates": [
                        {
                            "title": "Legacy NB",
                            "url": "https://www.kaggle.com/code/alice/legacy-nb",
                            "report": {"score": 0.18},
                            "score_validation": {"status": "valid"},
                        }
                    ],
                },
            ],
        }
        seen_urls: list[str] = []

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self) -> bytes:
                return json.dumps(payload).encode("utf-8")

        class _FakeOpener:
            def open(self, req, timeout=25.0):
                seen_urls.append(req.full_url)
                return _FakeResp()

        env_clean = {k: "" for k in ("RSI_BOARD_EGGUO_USER", "RSI_BOARD_EGGUO_PASS", "EGGUO_USER", "EGGUO_PASS")}
        with mock.patch.dict(os.environ, env_clean, clear=False), mock.patch(
            "board.benchmarks.build_opener", return_value=_FakeOpener()
        ):
            res = fetch_egguo_live_dashboard(proxy_url="http://127.0.0.1:17891", timeout=10.0)

        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(seen_urls, ["https://kaggle.egguo.com/api/public/dashboard"])
        self.assertNotIn("accounts", res)
        comps = res["competitions"]
        self.assertEqual(len(comps), 4)
        self.assertNotIn("accounts", comps["enveda-CASMI26-molecule-id-mass-spectra"])
        self.assertNotIn("secret_acct_a", json.dumps(res))

        ev = comps["enveda-CASMI26-molecule-id-mass-spectra"]
        self.assertTrue(ev["awards_medals"])
        self.assertTrue(ev["has_numeric_lb"])
        self.assertEqual(ev["total_teams"], 7358)
        self.assertAlmostEqual(ev["lb_top1"], 0.591)
        self.assertEqual(ev["open_source_candidates"][0]["score"], 0.532)
        self.assertEqual(ev["open_source_candidates"][0]["ref"], "cosmorin/casmi26-0-532")

        dal = comps["dal-tabular-turing"]
        self.assertFalse(dal["awards_medals"])
        self.assertTrue(dal["has_numeric_lb"])
        self.assertEqual(dal["total_teams"], 5)
        self.assertAlmostEqual(dal["lb_top1"], 0.819)

        nfl = comps["nfl-big-data-bowl-2027"]
        self.assertFalse(nfl["awards_medals"])
        self.assertFalse(nfl["has_numeric_lb"])
        self.assertEqual(nfl["total_teams"], 1087)

        leg = comps["legacy-schema-comp"]
        self.assertTrue(leg["has_numeric_lb"])
        self.assertEqual(leg["total_teams"], 420)
        self.assertEqual(leg["open_source_candidates"][0]["ref"], "alice/legacy-nb")

    def test_egguo_sync_triggers_without_credentials_in_benchmark_store(self) -> None:
        import time as _t
        from unittest import mock

        called = []

        def fake_default_egguo(_proxy, _timeout):
            called.append(True)
            return {
                "fetched_at": 1797225000.0,
                "source_refreshed_at": "2026-12-14T05:00:00+00:00",
                "competitions": {
                    "dal-tabular-turing": {
                        "competition": "dal-tabular-turing",
                        "title": "Dal Tabular Turing Test",
                        "direction": "max",
                        "has_numeric_lb": True,
                        "awards_medals": False,
                        "egguo_status": "active",
                        "deadline": "2026-12-28 20:59",
                        "lb_top1": 0.819,
                        "total_teams": 5,
                        "open_source_candidates": [],
                        "egguo_tracked": True,
                    }
                },
            }

        env_clean = {k: "" for k in ("RSI_BOARD_EGGUO_USER", "RSI_BOARD_EGGUO_PASS", "EGGUO_USER", "EGGUO_PASS")}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env_clean, clear=False), mock.patch(
            "board.benchmarks.fetch_egguo_live_dashboard", side_effect=fake_default_egguo
        ):
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=True,
                live_fetcher=lambda *_: None,
                standings_fetcher=lambda *_: None,
                clock=lambda: 1797225005.0,
            )
            store.build_benchmarks([], {"running"})
            for _ in range(40):
                bms, standings, sync = store.build_benchmarks([], {"running"})
                if sync.get("egguo_live_count") == 1 and not sync.get("in_flight"):
                    break
                _t.sleep(0.05)

            self.assertTrue(called)
            self.assertTrue(sync["has_egguo_auth"])
            self.assertEqual(sync["egguo_live_count"], 1)
            self.assertIn("dal-tabular-turing", bms)
            self.assertIs(bms["dal-tabular-turing"]["awards_points"], False)
            self.assertEqual([s["competition"] for s in standings], ["dal-tabular-turing"])

    def test_metadata_backfill_reward_awards_points_and_featured_non_medal_guard(self) -> None:
        import time as _t
        from unittest import mock

        # 1) Direct test of fetch_kaggle_competition_metadata (bulk general/entered + search fallback)
        def fake_open_bytes(_opener, req, _timeout):
            url = req.full_url
            if "group=general" in url:
                return json.dumps(
                    [
                        {
                            "ref": "https://www.kaggle.com/competitions/physical-engineerings-last-exam",
                            "title": "Physical-Engineering's Last Exam",
                            "category": "Featured",
                            "reward": "400,000 Usd",
                            "awardsPoints": False,
                            "deadline": "2027-01-05T23:59:59Z",
                            "teamCount": 265,
                            "maxDailySubmissions": 1,
                        },
                        {
                            "ref": "https://www.kaggle.com/competitions/nfl-big-data-bowl-2027",
                            "title": "NFL Big Data Bowl 2027",
                            "category": "Featured",
                            "reward": "100,000 Usd",
                            "awardsPoints": False,
                            "deadline": "2027-01-06T23:59:00Z",
                            "teamCount": 1087,
                            "maxDailySubmissions": 5,
                        },
                        {
                            "ref": "https://www.kaggle.com/competitions/generalist-gaming-agent",
                            "title": "Generalist Gaming Agent",
                            "category": "Research",
                            "reward": "50,000 Usd",
                            "awardsPoints": True,
                            "deadline": "2027-03-01T23:59:00Z",
                            "teamCount": 2620,
                            "maxDailySubmissions": 5,
                        },
                    ]
                ).encode("utf-8")
            if "group=entered" in url:
                return json.dumps([]).encode("utf-8")
            if "search=rogii-2-wellbore-curve-tracing" in url:
                return json.dumps(
                    [
                        {
                            "ref": "https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing",
                            "title": "ROGII Wellbore curves recognition",
                            "category": "Community",
                            "reward": "10,001 Usd",
                            "awardsPoints": False,
                            "deadline": "2026-12-20T23:00:00Z",
                            "teamCount": 503,
                            "maxDailySubmissions": 5,
                        }
                    ]
                ).encode("utf-8")
            if "search=dal-tabular-turing" in url:
                return json.dumps(
                    [
                        {
                            "ref": "https://www.kaggle.com/competitions/dal-tabular-turing",
                            "title": "Dal Tabular Turing Test",
                            "category": "Community",
                            "reward": "2,500 Usd",
                            "awardsPoints": False,
                            "deadline": "2026-12-28T20:59:59Z",
                            "teamCount": 5,
                            "maxDailySubmissions": 5,
                        }
                    ]
                ).encode("utf-8")
            return json.dumps([]).encode("utf-8")

        with mock.patch("board.benchmarks._load_kaggle_auth_header", return_value="Bearer tok"), mock.patch(
            "board.benchmarks._open_bytes_with_retry", side_effect=fake_open_bytes
        ):
            meta = fetch_kaggle_competition_metadata(
                ["rogii-2-wellbore-curve-tracing", "dal-tabular-turing", "nfl-big-data-bowl-2027"],
                proxy_url=None,
            )

        self.assertEqual(meta["rogii-2-wellbore-curve-tracing"]["reward"], "10,001 Usd")
        self.assertIs(meta["rogii-2-wellbore-curve-tracing"]["awards_points"], False)
        self.assertEqual(meta["rogii-2-wellbore-curve-tracing"]["category"], "Community")
        self.assertEqual(meta["dal-tabular-turing"]["reward"], "2,500 Usd")
        self.assertIs(meta["dal-tabular-turing"]["awards_points"], False)
        self.assertEqual(meta["physical-engineerings-last-exam"]["category"], "Featured")
        self.assertIs(meta["physical-engineerings-last-exam"]["awards_points"], False)
        self.assertEqual(meta["nfl-big-data-bowl-2027"]["category"], "Featured")
        self.assertIs(meta["nfl-big-data-bowl-2027"]["awards_points"], False)
        self.assertIs(meta["generalist-gaming-agent"]["awards_points"], True)

        # 2) End-to-end BenchmarkStore integration + disk cache persistence (including non-LB Featured comps)
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "kaggle_live_cache.json"
            now_ts = 1797225000.0

            def fake_egguo(_proxy, _timeout):
                return {
                    "fetched_at": now_ts,
                    "source_refreshed_at": "2026-12-14T05:00:00+00:00",
                    "competitions": {
                        "rogii-2-wellbore-curve-tracing": {
                            "competition": "rogii-2-wellbore-curve-tracing",
                            "title": "ROGII",
                            "direction": "max",
                            "has_numeric_lb": True,
                            "awards_medals": False,
                            "egguo_status": "active",
                            "deadline": "2026-12-20 23:00",
                            "lb_top1": 0.9128,
                            "total_teams": 503,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                        "dal-tabular-turing": {
                            "competition": "dal-tabular-turing",
                            "title": "Dal Tabular Turing Test",
                            "direction": "max",
                            "has_numeric_lb": True,
                            "awards_medals": False,
                            "egguo_status": "active",
                            "deadline": "2026-12-28 20:59",
                            "lb_top1": 0.819,
                            "total_teams": 5,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                        "nfl-big-data-bowl-2027": {
                            "competition": "nfl-big-data-bowl-2027",
                            "title": "NFL Big Data Bowl 2027",
                            "direction": None,
                            "has_numeric_lb": False,
                            "awards_medals": False,
                            "egguo_status": "active",
                            "deadline": "2027-01-06 23:59",
                            "lb_top1": None,
                            "total_teams": 1087,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                        "physical-engineerings-last-exam": {
                            "competition": "physical-engineerings-last-exam",
                            "title": "Physical-Engineering's Last Exam",
                            "direction": None,
                            "has_numeric_lb": False,
                            "awards_medals": False,
                            "egguo_status": "active",
                            "deadline": "2027-01-05 23:59",
                            "lb_top1": None,
                            "total_teams": 265,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                        "generalist-gaming-agent": {
                            "competition": "generalist-gaming-agent",
                            "title": "Generalist Gaming Agent",
                            "direction": "max",
                            "has_numeric_lb": True,
                            "awards_medals": True,
                            "egguo_status": "active",
                            "deadline": "2027-03-01 23:59",
                            "lb_top1": 0.588,
                            "total_teams": 2620,
                            "open_source_candidates": [],
                            "egguo_tracked": True,
                        },
                    },
                }

            seen_meta_slugs: list[str] = []

            def fake_meta(slugs, _proxy, _timeout):
                seen_meta_slugs.extend(slugs)
                return meta

            store = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=True,
                live_fetcher=lambda *_: None,
                standings_fetcher=lambda *_: None,
                egguo_fetcher=fake_egguo,
                meta_fetcher=fake_meta,
                clock=lambda: now_ts + 5.0,
            )
            store.build_benchmarks([], {"running"})
            for _ in range(40):
                bms, standings, sync = store.build_benchmarks([], {"running"})
                if not sync.get("in_flight") and bms.get("dal-tabular-turing", {}).get("reward") == "2,500 Usd":
                    break
                _t.sleep(0.05)

            self.assertIn("nfl-big-data-bowl-2027", seen_meta_slugs)
            self.assertIn("dal-tabular-turing", seen_meta_slugs)
            self.assertEqual(bms["rogii-2-wellbore-curve-tracing"]["reward"], "10,001 Usd")
            self.assertIs(bms["rogii-2-wellbore-curve-tracing"]["awards_points"], False)
            self.assertEqual(bms["dal-tabular-turing"]["reward"], "2,500 Usd")
            self.assertIs(bms["dal-tabular-turing"]["awards_points"], False)
            self.assertEqual(bms["nfl-big-data-bowl-2027"]["category"], "Featured")
            self.assertEqual(bms["nfl-big-data-bowl-2027"]["reward"], "100,000 Usd")
            self.assertIs(bms["nfl-big-data-bowl-2027"]["awards_points"], False)
            self.assertEqual(bms["physical-engineerings-last-exam"]["category"], "Featured")
            self.assertEqual(bms["physical-engineerings-last-exam"]["reward"], "400,000 Usd")
            self.assertIs(bms["physical-engineerings-last-exam"]["awards_points"], False)
            self.assertIs(bms["generalist-gaming-agent"]["awards_points"], True)

            # Verify reload from disk cache retains comp_meta
            reloaded = BenchmarkStore(
                portfolio_dir=None,
                egguo_registry_path=None,
                roots=[],
                cache_path=cache_file,
                enable_live_kaggle=False,
                clock=lambda: now_ts + 10.0,
            )
            bms2, _, _ = reloaded.build_benchmarks([], {"running"})
            self.assertEqual(bms2["rogii-2-wellbore-curve-tracing"]["reward"], "10,001 Usd")
            self.assertIs(bms2["nfl-big-data-bowl-2027"]["awards_points"], False)
            self.assertEqual(bms2["nfl-big-data-bowl-2027"]["category"], "Featured")


if __name__ == "__main__":
    unittest.main()
