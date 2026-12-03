"""Regression unit tests for Wave 04 Host hotfixes: MID 429 backoff/defer + GPU sched resilience."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_ml import mid_publisher, mid_quota


HOST_ROOT = Path(__file__).resolve().parents[1]
GPU_SCHED_PATH = HOST_ROOT / "control" / "kaggle19-baseline-20261024" / "gpu_sched.py"


def _load_gpu_sched():
    spec = spec_from_file_location("gpu_sched_wave04_test", GPU_SCHED_PATH)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeResp:
    def __init__(self, status_code: int, text: str = "", headers: dict | None = None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}


class _Http429Error(RuntimeError):
    def __init__(self, msg: str = "429 Client Error: Too Many Requests", *, status_code: int | None = 429, retry_after: str | None = None):
        super().__init__(msg)
        if status_code is not None:
            headers = {"Retry-After": retry_after} if retry_after is not None else {}
            self.response = _FakeResp(status_code, text='{"error":{"code":429,"message":"Too many requests","status":"RESOURCE_EXHAUSTED"}}', headers=headers)


class _FakeSub:
    def __init__(self, ref: str, status: str, public_score=None):
        self.ref = ref
        self.status = status
        self.public_score = public_score


class _Flaky429Api:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def competition_submissions(self, comp, page_size=50):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item


class TestFix3Mid429BackoffAndNeverFail(unittest.TestCase):
    def test_two_429_then_complete_succeeds_with_score(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            # Mix HTTP-status 429 and plain string 429 (without status_code attr) then COMPLETE
            api = _Flaky429Api([
                _Http429Error("429 Client Error: Too Many Requests", status_code=429, retry_after="0"),
                RuntimeError('429 Client Error: Too Many Requests | body={"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}'),
                [_FakeSub("59279944", "SubmissionStatus.COMPLETE", 0.7345)],
            ])
            ledger = {
                "schema_version": 1,
                "competition": "demo-comp",
                "quota": {"max_mid": 2},
                "max_mid": 2,
                "is_kernels_only": False,
                "items": {
                    "t1::c1": {
                        "key": "t1::c1",
                        "task_id": "t1",
                        "candidate": "c1",
                        "phase": "score_wait",
                        "submission_ref": "59279944",
                        "quota_consumed": True,
                        "score_wait_started_epoch": time.time(),
                        "created_epoch": time.time(),
                        "updated_epoch": time.time(),
                    }
                },
            }
            settings = {
                "competition": "demo-comp",
                "rate_limit_retry_delays": [0.0, 0.0, 0.0],
                "max_score_wait_seconds": 5400,
            }
            item = ledger["items"]["t1::c1"]
            mid_publisher._advance_item(item, settings, run_dir, ledger, api)
            self.assertEqual(api.calls, 3)
            self.assertEqual(item["phase"], "scored")
            self.assertAlmostEqual(item["public_score"], 0.7345)
            self.assertEqual(item["submission_ref"], "59279944")
            self.assertNotIn("poll_deferred", item)

    def test_persistent_429_exhaustion_stays_pending_never_failed_and_preserves_ref(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            # Plain string 429 (no .response.status_code) every time -> exhausts single-window retries
            api = _Flaky429Api([
                RuntimeError('429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/competitions.CompetitionApiService/ListSubmissions | body={"error":{"code":429,"message":"Too many requests","status":"RESOURCE_EXHAUSTED"}}')
            ])
            ledger = {
                "schema_version": 1,
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "quota": {"max_mid": 4},
                "max_mid": 4,
                "is_kernels_only": True,
                "items": {
                    "t0-baseline::t0-baseline": {
                        "key": "t0-baseline::t0-baseline",
                        "task_id": "t0-baseline",
                        "candidate": "t0-baseline",
                        "phase": "score_wait",
                        "submission_ref": "59270647",
                        "quota_consumed": True,
                        "score_wait_started_epoch": time.time(),
                        "created_epoch": time.time(),
                        "updated_epoch": time.time(),
                    }
                },
            }
            settings = {
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "rate_limit_retry_delays": [0.0, 0.0],
                "max_score_wait_seconds": 5400,
            }
            item = ledger["items"]["t0-baseline::t0-baseline"]
            mid_publisher._advance_item(item, settings, run_dir, ledger, api)
            self.assertEqual(api.calls, 3)  # 1 initial + 2 retries
            self.assertEqual(item["phase"], "score_wait")
            self.assertNotEqual(item["phase"], "failed")
            self.assertTrue(item.get("poll_deferred"))
            self.assertEqual(item.get("submission_ref"), "59270647")
            self.assertEqual(item.get("rate_limit_retries"), 1)
            fb = mid_publisher.sanitize_feedback(ledger)
            self.assertEqual(fb["items"][0]["phase"], "score_wait")
            self.assertTrue(fb["items"][0]["poll_deferred"])
            self.assertEqual(fb["items"][0]["submission_ref"], "59270647")

    def test_exponential_backoff_and_retry_after_header(self):
        d0 = mid_quota._compute_429_backoff(0, jitter_fn=lambda b: 0.0)
        d1 = mid_quota._compute_429_backoff(1, jitter_fn=lambda b: 0.0)
        d2 = mid_quota._compute_429_backoff(2, jitter_fn=lambda b: 0.0)
        d3 = mid_quota._compute_429_backoff(3, jitter_fn=lambda b: 0.0)
        self.assertEqual((d0, d1, d2, d3), (10.0, 20.0, 40.0, 60.0))
        exc_ra = _Http429Error(retry_after="45")
        self.assertEqual(mid_quota._extract_retry_after_seconds(exc_ra), 45.0)
        self.assertEqual(mid_quota._compute_429_backoff(0, retry_after=45.0, jitter_fn=lambda b: 0.0), 45.0)


class TestFix5GpuSchedDiagnosticsAndRetry(unittest.TestCase):
    def test_queued_no_card_exposes_scan_errors_and_nvidia_retries_once(self):
        gs = _load_gpu_sched()
        with tempfile.TemporaryDirectory() as td:
            gs.STATE = Path(td) / "sched.json"
            gs.LOCK = gs.STATE.with_suffix(".lock")
            gs.POOL_POLICY = ""
            gs.REMOTE_POOLS = {"gpu03": {"host": "zengzhitao@172.28.4.3", "base": "/tmp/base"}}
            gs.SCAN_HOSTS = ("gpu03",)

            with patch.object(gs, "scan", return_value=[{"host": "gpu03", "error": "TimeoutExpired"}]):
                res = gs.allocate("probe-1", 1024, time.time() + 60, host="gpu03")
            self.assertEqual(res["status"], "queued_no_card")
            self.assertEqual(res["cards_seen"], 0)
            self.assertEqual(res["scan_errors"], [{"host": "gpu03", "error": "TimeoutExpired"}])

            # _nvidia retries once on transient SSH CalledProcessError and succeeds on 2nd try
            good_out = '[{"index": 2, "uuid": "GPU-2", "name": "A100", "used_mib": 0, "total_mib": 81920, "free_mib": 81920, "utilization_percent": 0, "processes": []}]'
            side_effects = [
                subprocess.CalledProcessError(255, ["ssh"]),
                subprocess.CompletedProcess(["ssh"], 0, stdout=good_out, stderr=""),
            ]
            with patch.object(gs.subprocess, "run", side_effect=side_effects), patch.object(gs.time, "sleep"):
                cards = gs._nvidia("gpu03")
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["index"], 2)
            self.assertEqual(cards[0]["host"], "gpu03")


if __name__ == "__main__":
    unittest.main()
