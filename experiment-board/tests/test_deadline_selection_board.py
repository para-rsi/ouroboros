"""Offline unit tests for DEADLINE_FINAL_SELECTION_UNCONFIRMED in experiment-board."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from board.anomalies import detect_anomalies, detect_deadline_selection_anomalies
from board.benchmarks import BenchmarkStore, _parse_deadline_epoch, evaluate_final_selection_status
from board.cache import BoardStateStore
from board.config import BoardConfig
from board.summaries import SummaryStore


class DeadlineFinalSelectionBoardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.mem_dir = self.root / "memory" / "competitions"
        self.slug = "demo-deadline-comp"
        self.deadline = "2026-12-06 12:00"
        self.dl_epoch = _parse_deadline_epoch(self.deadline)
        assert self.dl_epoch is not None

    def _write_receipt(self, payload: dict) -> Path:
        p = self.mem_dir / self.slug / "FINAL_SELECTION_RECEIPT.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def test_window_boundaries_and_missing_receipt_trigger_critical_alert(self) -> None:
        # 30h before deadline -> outside 24h window -> no alert
        fs_early = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=self.dl_epoch - 30 * 3600,
            has_submissions=True,
            observed_accounts=["zhitaoz"],
            receipt_dir=self.mem_dir,
        )
        self.assertFalse(fs_early["within_24h"])
        self.assertFalse(fs_early["needs_confirmation"])

        # 6h before deadline without receipt -> critical alert
        fs_urgent = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=self.dl_epoch - 6 * 3600,
            has_submissions=True,
            observed_accounts=["zhitaoz", "wangaodi"],
            receipt_dir=self.mem_dir,
        )
        self.assertTrue(fs_urgent["within_24h"])
        self.assertTrue(fs_urgent["needs_confirmation"])
        self.assertEqual(fs_urgent["unconfirmed_accounts"], ["zhitaoz", "wangaodi"])

        run_anoms = detect_anomalies(
            {
                "effective_status": "completed",
                "raw_status": "completed",
                "competition": self.slug,
                "final_selection": fs_urgent,
            },
            now=self.dl_epoch - 6 * 3600,
        )
        self.assertEqual([a["code"] for a in run_anoms], ["DEADLINE_FINAL_SELECTION_UNCONFIRMED"])
        self.assertEqual(run_anoms[0]["severity"], "critical")

        # Past deadline -> no longer triggers pre-deadline confirmation alert
        fs_past = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=self.dl_epoch + 60,
            has_submissions=True,
            observed_accounts=["zhitaoz"],
            receipt_dir=self.mem_dir,
        )
        self.assertFalse(fs_past["within_24h"])
        self.assertFalse(fs_past["needs_confirmation"])

    def test_invalid_ref_and_duplicate_fingerprint_keep_alert_red(self) -> None:
        now = self.dl_epoch - 4 * 3600
        # Invalid ref
        self._write_receipt(
            {
                "schema_version": 1,
                "competition": self.slug,
                "observed_accounts": {
                    "zhitaoz": {
                        "owner": "zhitaoz",
                        "valid_submission_count": 2,
                        "valid_refs": ["101", "102"],
                        "ref_fingerprints": {"101": "fp1", "102": "fp2"},
                    }
                },
                "accounts": {
                    "zhitaoz": {
                        "account": "zhitaoz",
                        "owner": "zhitaoz",
                        "confirmed_refs": ["101", "999"],
                    }
                },
            }
        )
        fs_bad_ref = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=now,
            has_submissions=True,
            observed_accounts=["zhitaoz"],
            receipt_dir=self.mem_dir,
        )
        self.assertTrue(fs_bad_ref["needs_confirmation"])
        self.assertIn("invalid_ref", {i["reason"] for i in fs_bad_ref["issues"]})

        # Duplicate fingerprint across 2 selected refs
        self._write_receipt(
            {
                "schema_version": 1,
                "competition": self.slug,
                "observed_accounts": {
                    "zhitaoz": {
                        "owner": "zhitaoz",
                        "valid_submission_count": 3,
                        "valid_refs": ["101", "102", "103"],
                        "ref_fingerprints": {"101": "fp_dup", "102": "fp_dup", "103": "fp_alt"},
                    }
                },
                "accounts": {
                    "zhitaoz": {
                        "account": "zhitaoz",
                        "owner": "zhitaoz",
                        "confirmed_refs": ["101", "102"],
                        "confirmed_fingerprints": {"101": "fp_dup", "102": "fp_dup"},
                    }
                },
            }
        )
        fs_dup = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=now,
            has_submissions=True,
            observed_accounts=["zhitaoz"],
            receipt_dir=self.mem_dir,
        )
        self.assertTrue(fs_dup["needs_confirmation"])
        self.assertIn("duplicate_fingerprint", {i["reason"] for i in fs_dup["issues"]})

        # Valid distinct-fingerprint confirmation clears alert
        self._write_receipt(
            {
                "schema_version": 1,
                "competition": self.slug,
                "observed_accounts": {
                    "zhitaoz": {
                        "owner": "zhitaoz",
                        "valid_submission_count": 3,
                        "valid_refs": ["101", "102", "103"],
                        "ref_fingerprints": {"101": "fp_dup", "102": "fp_dup", "103": "fp_alt"},
                    }
                },
                "accounts": {
                    "zhitaoz": {
                        "account": "zhitaoz",
                        "owner": "zhitaoz",
                        "confirmed_refs": ["101", "103"],
                        "confirmed_fingerprints": {"101": "fp_dup", "103": "fp_alt"},
                    }
                },
            }
        )
        fs_ok = evaluate_final_selection_status(
            self.slug,
            deadline_str=self.deadline,
            now=now,
            has_submissions=True,
            observed_accounts=["zhitaoz"],
            receipt_dir=self.mem_dir,
        )
        self.assertFalse(fs_ok["needs_confirmation"])
        self.assertEqual(fs_ok["confirmed_accounts"], ["zhitaoz"])
        self.assertEqual(fs_ok["unconfirmed_accounts"], [])

    def test_board_state_store_surfaces_and_clears_deadline_alert(self) -> None:
        now = self.dl_epoch - 5 * 3600
        pf_dir = self.root / "portfolio"
        pf_dir.mkdir(parents=True, exist_ok=True)
        (pf_dir / "KAGGLE_PORTFOLIO_DATA.json").write_text(
            json.dumps(
                {
                    "updated_at": "2026-12-05T10:00:00Z",
                    "items": [
                        {
                            "slug": self.slug,
                            "title": "Demo Deadline Comp",
                            "order": "desc",
                            "deadline": self.deadline,
                            "best_score": 0.88,
                            "subs": 4,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        cfg = BoardConfig(
            roots=[str(self.root / "runs")],
            portfolio_dir=pf_dir,
            competition_memory_dir=self.mem_dir,
            egguo_registry_path=None,
            benchmark_cache_path=None,
            standings_history_path=None,
            summary_cache_path=None,
            harvest_jobs_path=None,
            harvest_staging_dir=self.root / "staging",
            mlebench_source_dir=None,
            mlebench_data_dir=None,
            shared_gpu_sched_path=None,
            legacy_gpu_sched_path=None,
            enable_live_kaggle=False,
            enable_auto_summary=False,
        )
        store = BoardStateStore(
            cfg,
            systemd_discoverer=lambda: [],
            disk_discoverer=lambda _roots: [],
            cockpit_fetcher=lambda _url, _t: None,
            summary_store=SummaryStore(enable_auto=False, clock=lambda: now),
            clock=lambda: now,
        )

        # Without receipt -> red critical DEADLINE_FINAL_SELECTION_UNCONFIRMED in overview
        ov1 = store.get_overview()
        codes1 = [a["code"] for a in ov1["alerts"]]
        self.assertIn("DEADLINE_FINAL_SELECTION_UNCONFIRMED", codes1)
        self.assertGreaterEqual(ov1["summary"]["live_critical_count"], 1)
        self.assertTrue(ov1["benchmarks"][self.slug]["final_selection"]["needs_confirmation"])

        # Write valid receipt -> alert clears immediately
        self._write_receipt(
            {
                "schema_version": 1,
                "competition": self.slug,
                "accounts": {
                    "zhitaoz": {
                        "account": "zhitaoz",
                        "owner": "zhitaoz",
                        "confirmed_refs": ["501", "502"],
                        "confirmed_fingerprints": {"501": "fp_a", "502": "fp_b"},
                    }
                },
            }
        )
        ov2 = store.get_overview()
        codes2 = [a["code"] for a in ov2["alerts"]]
        self.assertNotIn("DEADLINE_FINAL_SELECTION_UNCONFIRMED", codes2)
        self.assertFalse(ov2["benchmarks"][self.slug]["final_selection"]["needs_confirmation"])

        # Helper deduplication check
        dup_bench = {
            self.slug: ov1["benchmarks"][self.slug],
            "alias-slug": ov1["benchmarks"][self.slug],
        }
        deduped = detect_deadline_selection_anomalies(dup_bench, now=now)
        self.assertEqual(len(deduped), 1)


if __name__ == "__main__":
    unittest.main()
