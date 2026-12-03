"""Regression unit tests for Wave 04 Host hotfixes: string-429 gap closure + GPU sched diagnostics."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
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
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text


class _Http429Error(RuntimeError):
    def __init__(self, msg: str = "429 Client Error: Too Many Requests", status_code: int = 429):
        super().__init__(msg)
        self.response = _FakeResp(status_code, text='{"error":{"code":429,"message":"Too many requests","status":"RESOURCE_EXHAUSTED"}}')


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

    def kernels_status(self, kernel_ref):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item


class TestFix3Mid429GapClosure(unittest.TestCase):
    def test_string_and_status_429_defer_30s_preserve_ref_and_succeed_on_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "live").mkdir(parents=True)
            api = _Flaky429Api([
                # 1) Plain string 429 without .response.status_code (real gap on main)
                RuntimeError('429 Client Error: Too Many Requests | body={"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}'),
                # 2) HTTP status_code=429
                _Http429Error(),
                # 3) Subsequent poll succeeds with COMPLETE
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
            settings = {"competition": "demo-comp", "max_score_wait_seconds": 5400}
            item = ledger["items"]["t1::c1"]

            # Poll 1: string 429 -> stays score_wait, preserves submission_ref, defers ~30s
            mid_publisher._advance_item(item, settings, run_dir, ledger, api)
            self.assertEqual(item["phase"], "score_wait")
            self.assertEqual(item["submission_ref"], "59279944")
            self.assertGreater(item.get("next_poll_epoch", 0), time.time() + 10.0)

            # Simulate next poll cycle after defer window -> status 429 -> still score_wait
            item["next_poll_epoch"] = time.time() - 1.0
            mid_publisher._advance_item(item, settings, run_dir, ledger, api)
            self.assertEqual(item["phase"], "score_wait")
            self.assertEqual(item["submission_ref"], "59279944")

            # Simulate 3rd poll cycle -> COMPLETE -> scored!
            item["next_poll_epoch"] = time.time() - 1.0
            mid_publisher._advance_item(item, settings, run_dir, ledger, api)
            self.assertEqual(item["phase"], "scored")
            self.assertAlmostEqual(item["public_score"], 0.7345)
            self.assertEqual(item["submission_ref"], "59279944")

    def test_kernel_wait_429_defers_instead_of_failing(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            api = _Flaky429Api([RuntimeError("429 Too Many Requests: RESOURCE_EXHAUSTED")])
            ledger = {
                "schema_version": 1,
                "competition": "demo-comp",
                "quota": {"max_mid": 2},
                "max_mid": 2,
                "is_kernels_only": True,
                "items": {
                    "t1::c1": {
                        "key": "t1::c1",
                        "task_id": "t1",
                        "candidate": "c1",
                        "phase": "kernel_wait",
                        "kernel": "owner/slug",
                        "is_kernels_only": True,
                        "created_epoch": time.time(),
                        "updated_epoch": time.time(),
                    }
                },
            }
            item = ledger["items"]["t1::c1"]
            mid_publisher._advance_item(item, {"competition": "demo-comp"}, run_dir, ledger, api)
            self.assertEqual(item["phase"], "kernel_wait")
            self.assertGreater(item.get("next_poll_epoch", 0), time.time() + 10.0)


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
