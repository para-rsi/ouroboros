"""Unit tests for all 6 deterministic anomaly detection rules."""

from __future__ import annotations

import unittest

from board.anomalies import detect_anomalies


def _base_summary(**overrides) -> dict:
    base = {
        "effective_status": "running",
        "raw_status": "running",
        "phase": "research",
        "systemd": {"active_state": "active"},
        "last_activity_epoch": 1950.0,
        "deadline_epoch": 9000.0,
        "has_non_baseline_deliverable_gain": False,
        "non_baseline_tasks": 2,
        "non_baseline_task_counts": {
            "running": 1,
            "pending": 0,
            "evaluating": 0,
            "completed": 0,
            "blocked": 1,
            "failed": 0,
            "other": 0,
        },
        "http_tail": {
            "recent_completed_count": 10,
            "recent_error_count": 0,
            "latest_request_error": False,
        },
    }
    base.update(overrides)
    return base


class AnomalyTests(unittest.TestCase):
    def test_healthy_run_has_no_anomalies(self) -> None:
        anoms = detect_anomalies(_base_summary(), now=2000.0)
        self.assertEqual(anoms, [])

    def test_service_dead(self) -> None:
        anoms = detect_anomalies(_base_summary(effective_status="crashed"), now=2000.0)
        self.assertIn("SERVICE_DEAD", {a["code"] for a in anoms})

    def test_run_failed_from_state_or_systemd(self) -> None:
        anoms_state = detect_anomalies(
            _base_summary(effective_status="failed", raw_status="failed"), now=2000.0
        )
        self.assertIn("RUN_FAILED", {a["code"] for a in anoms_state})

        anoms_sd = detect_anomalies(
            _base_summary(
                effective_status="completed",
                raw_status="completed",
                systemd={"active_state": "failed"},
            ),
            now=2000.0,
        )
        self.assertIn("RUN_FAILED", {a["code"] for a in anoms_sd})

    def test_stalled_threshold_positive_and_negative(self) -> None:
        # 2000 - 700 = 1300 > 1200 -> STALLED
        anoms = detect_anomalies(_base_summary(last_activity_epoch=700.0), now=2000.0)
        self.assertIn("STALLED", {a["code"] for a in anoms})

        # Completed run should not trigger STALLED even if old
        anoms_done = detect_anomalies(
            _base_summary(effective_status="completed", raw_status="completed", last_activity_epoch=100.0),
            now=2000.0,
        )
        self.assertNotIn("STALLED", {a["code"] for a in anoms_done})

    def test_http_errors_triggers_on_three_or_latest(self) -> None:
        anoms_three = detect_anomalies(
            _base_summary(
                http_tail={"recent_completed_count": 30, "recent_error_count": 3, "latest_request_error": False}
            ),
            now=2000.0,
        )
        self.assertIn("HTTP_ERRORS", {a["code"] for a in anoms_three})

        anoms_latest = detect_anomalies(
            _base_summary(
                http_tail={"recent_completed_count": 5, "recent_error_count": 1, "latest_request_error": True}
            ),
            now=2000.0,
        )
        self.assertIn("HTTP_ERRORS", {a["code"] for a in anoms_latest})

        anoms_two_old = detect_anomalies(
            _base_summary(
                http_tail={"recent_completed_count": 30, "recent_error_count": 2, "latest_request_error": False}
            ),
            now=2000.0,
        )
        self.assertNotIn("HTTP_ERRORS", {a["code"] for a in anoms_two_old})

    def test_deadline_no_gain_positive_and_negative(self) -> None:
        anoms = detect_anomalies(
            _base_summary(deadline_epoch=3500.0, has_non_baseline_deliverable_gain=False),
            now=2000.0,
        )
        self.assertIn("DEADLINE_NO_GAIN", {a["code"] for a in anoms})

        anoms_with_gain = detect_anomalies(
            _base_summary(deadline_epoch=3500.0, has_non_baseline_deliverable_gain=True),
            now=2000.0,
        )
        self.assertNotIn("DEADLINE_NO_GAIN", {a["code"] for a in anoms_with_gain})

    def test_all_tasks_blocked_ignores_completed_baseline_and_requires_two_nb(self) -> None:
        anoms = detect_anomalies(
            _base_summary(
                non_baseline_tasks=2,
                task_counts={"running": 0, "pending": 0, "evaluating": 0, "completed": 1, "blocked": 1, "failed": 1},
                non_baseline_task_counts={
                    "running": 0,
                    "pending": 0,
                    "evaluating": 0,
                    "completed": 0,
                    "blocked": 1,
                    "failed": 1,
                },
            ),
            now=2000.0,
        )
        self.assertIn("ALL_TASKS_BLOCKED", {a["code"] for a in anoms})

        # If one non-baseline task completed, should NOT trigger
        anoms_one_ok = detect_anomalies(
            _base_summary(
                non_baseline_tasks=2,
                non_baseline_task_counts={
                    "running": 0,
                    "pending": 0,
                    "evaluating": 0,
                    "completed": 1,
                    "blocked": 1,
                    "failed": 0,
                },
            ),
            now=2000.0,
        )
        self.assertNotIn("ALL_TASKS_BLOCKED", {a["code"] for a in anoms_one_ok})

    def test_competition_public_gain_suppresses_deadline_no_gain(self) -> None:
        anoms = detect_anomalies(
            _base_summary(
                profile="competition",
                deadline_epoch=3500.0,
                has_non_baseline_deliverable_gain=False,
                has_public_gain_over_t0=True,
            ),
            now=2000.0,
        )
        self.assertNotIn("DEADLINE_NO_GAIN", {a["code"] for a in anoms})

    def test_fallback_suppressed_and_mid_pipeline_alerts(self) -> None:
        anoms_fb = detect_anomalies(
            _base_summary(routing_tail={"sample_count": 5, "subscription_count": 4, "fallback_count": 1}),
            now=2000.0,
        )
        self.assertNotIn("FALLBACK_ACTIVE", {a["code"] for a in anoms_fb})

        anoms_mid_fail = detect_anomalies(
            _base_summary(mid_enabled=True, mid_latest_failed=True),
            now=2000.0,
        )
        self.assertIn("MID_PIPELINE_ALERT", {a["code"] for a in anoms_mid_fail})

        anoms_mid_stuck = detect_anomalies(
            _base_summary(
                mid_enabled=True,
                mid_latest_failed=False,
                mid_in_flight_phase="kernel_wait",
                mid_in_flight_updated_epoch=100.0,
            ),
            now=4000.0,
        )
        self.assertIn("MID_PIPELINE_ALERT", {a["code"] for a in anoms_mid_stuck})


if __name__ == "__main__":
    unittest.main()
