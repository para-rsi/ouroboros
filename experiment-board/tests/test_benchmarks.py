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
    fetch_kaggle_live_standings,
    load_portfolio_snapshot,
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


if __name__ == "__main__":
    unittest.main()
