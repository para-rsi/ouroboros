"""Regression unit tests for Wave 04 Host hotfixes: string-429 gap closure + GPU sched diagnostics."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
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


class _FakeKernelStatus:
    def __init__(self, status: str, failure_message: str = ""):
        self.status = status
        self.failure_message = failure_message


class _Flaky429Api:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.dataset_calls = 0
        self.kernel_calls = 0
        self.privacy_calls = 0
        self.submit_code_calls = 0

    def competition_submissions(self, comp, page_size=50):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    def dataset_status(self, dataset_ref):
        idx = min(self.dataset_calls, len(self._responses) - 1)
        self.dataset_calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    def kernels_status(self, kernel_ref):
        idx = min(self.kernel_calls, len(self._responses) - 1)
        self.kernel_calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    def kernels_list(self, mine=True, search="", page_size=20):
        idx = min(self.privacy_calls, len(self._responses) - 1)
        self.privacy_calls += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    def competition_submit_code(self, **kwargs):
        self.submit_code_calls += 1
        return {"ref": "59300001"}


class TestFix3Mid429GapClosure(unittest.TestCase):
    def test_is_http_429_does_not_let_body_override_explicit_non_429_4xx_5xx(self):
        err_403 = _Http429Error("403 Forbidden: RESOURCE_EXHAUSTED", status_code=403)
        self.assertFalse(mid_quota._is_http_429(err_403))
        err_500 = _Http429Error("500 Internal Server Error: RESOURCE_EXHAUSTED", status_code=500)
        self.assertFalse(mid_quota._is_http_429(err_500))
        err_429 = _Http429Error("429 Client Error: Too Many Requests", status_code=429)
        self.assertTrue(mid_quota._is_http_429(err_429))
        err_200_wrapped = _Http429Error("OK wrapped error", status_code=200)
        self.assertTrue(mid_quota._is_http_429(err_200_wrapped))
        err_plain = RuntimeError('429 Client Error: Too Many Requests for url: ... | body={"code":429,"status":"RESOURCE_EXHAUSTED"}')
        self.assertTrue(mid_quota._is_http_429(err_plain))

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

    def test_dataset_wait_and_kernel_wait_honor_next_poll_epoch_and_fail_permanent_terminals(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)

            # 1) dataset_wait 429 defers and skips API calls before next_poll_epoch
            ds_api = _Flaky429Api([
                RuntimeError("429 Too Many Requests: RESOURCE_EXHAUSTED"),
                "error: RESOURCE_EXHAUSTED during dataset indexing",
            ])
            ds_ledger = {"schema_version": 1, "competition": "demo-comp", "quota": {"max_mid": 2}, "items": {}}
            ds_item = {
                "key": "t1::ds", "task_id": "t1", "candidate": "ds",
                "phase": "dataset_wait", "dataset": "owner/ds",
                "created_epoch": time.time(), "updated_epoch": time.time(),
            }
            mid_publisher._advance_item(ds_item, {"competition": "demo-comp"}, run_dir, ds_ledger, ds_api)
            self.assertEqual(ds_item["phase"], "dataset_wait")
            self.assertEqual(ds_api.dataset_calls, 1)
            self.assertGreater(ds_item.get("next_poll_epoch", 0), time.time() + 10.0)
            # Early tick before next_poll_epoch MUST NOT call dataset_status
            mid_publisher._advance_item(ds_item, {"competition": "demo-comp"}, run_dir, ds_ledger, ds_api)
            self.assertEqual(ds_api.dataset_calls, 1)
            # After defer window, parsed indexing error containing RESOURCE_EXHAUSTED MUST become permanent failed
            ds_item["next_poll_epoch"] = time.time() - 1.0
            mid_publisher._advance_item(ds_item, {"competition": "demo-comp"}, run_dir, ds_ledger, ds_api)
            self.assertEqual(ds_item["phase"], "failed")
            self.assertEqual(ds_item["failed_phase"], "dataset_wait")

            # 2) kernel_wait 429 defers, skips early tick, and ERROR with RESOURCE_EXHAUSTED marks failed
            k_api = _Flaky429Api([
                RuntimeError("429 Too Many Requests: RESOURCE_EXHAUSTED"),
                _FakeKernelStatus("KernelWorkerStatus.ERROR", failure_message="GPU OOM / RESOURCE_EXHAUSTED"),
            ])
            k_ledger = {"schema_version": 1, "competition": "demo-comp", "quota": {"max_mid": 2}, "is_kernels_only": True, "items": {}}
            k_item = {
                "key": "t1::c1", "task_id": "t1", "candidate": "c1",
                "phase": "kernel_wait", "kernel": "owner/slug", "is_kernels_only": True,
                "created_epoch": time.time(), "updated_epoch": time.time(),
            }
            mid_publisher._advance_item(k_item, {"competition": "demo-comp"}, run_dir, k_ledger, k_api)
            self.assertEqual(k_item["phase"], "kernel_wait")
            self.assertEqual(k_api.kernel_calls, 1)
            self.assertGreater(k_item.get("next_poll_epoch", 0), time.time() + 10.0)
            # Early tick before next_poll_epoch MUST NOT call kernels_status
            mid_publisher._advance_item(k_item, {"competition": "demo-comp"}, run_dir, k_ledger, k_api)
            self.assertEqual(k_api.kernel_calls, 1)
            # After defer window, terminal ERROR with RESOURCE_EXHAUSTED MUST become failed (not stuck)
            k_item["next_poll_epoch"] = time.time() - 1.0
            mid_publisher._advance_item(k_item, {"competition": "demo-comp"}, run_dir, k_ledger, k_api)
            self.assertEqual(k_item["phase"], "failed")
            self.assertEqual(k_item["failed_phase"], "kernel_wait")

    def test_submit_pending_privacy_check_429_defers_without_failing_or_burning_quota(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            r9_429_exc = RuntimeError(
                '429 Client Error: Too Many Requests for url: https://api.kaggle.com/api/v1/kernels/list '
                '| body={"code":429,"message":"Too many requests","status":"RESOURCE_EXHAUSTED"}'
            )
            api = _Flaky429Api([
                r9_429_exc,
                [{"ref": "owner/slug", "currentVersionNumber": 3, "isPrivate": True}],
            ])
            ledger = {
                "schema_version": 1,
                "competition": "name-that-llm",
                "quota": {"max_mid": 4},
                "is_kernels_only": True,
                "items": {},
            }
            item = {
                "key": "t2::c1",
                "task_id": "t2",
                "candidate": "c1",
                "phase": "submit_pending",
                "is_kernels_only": True,
                "kernel": "owner/slug",
                "kernel_version": 3,
                "created_epoch": time.time(),
                "updated_epoch": time.time(),
            }
            settings = {"competition": "name-that-llm", "submission_filename": "submission.parquet"}
            with patch.object(mid_publisher, "_live_remaining_before_submit", return_value=True):
                # 1) Privacy check hits R9-style 429 -> stays submit_pending, defers 30s, 0 submits, not failed
                mid_publisher._advance_item(item, settings, run_dir, ledger, api)
                self.assertEqual(item["phase"], "submit_pending")
                self.assertNotIn("failed_phase", item)
                self.assertFalse(item.get("submit_attempted"))
                self.assertFalse(item.get("quota_consumed"))
                self.assertEqual(api.privacy_calls, 1)
                self.assertEqual(api.submit_code_calls, 0)
                self.assertGreater(item.get("next_poll_epoch", 0), time.time() + 10.0)

                # 2) Early tick before next_poll_epoch -> 0 API calls
                mid_publisher._advance_item(item, settings, run_dir, ledger, api)
                self.assertEqual(api.privacy_calls, 1)
                self.assertEqual(api.submit_code_calls, 0)

                # 3) After defer window -> privacy check passes -> submits cleanly once
                item["next_poll_epoch"] = time.time() - 1.0
                mid_publisher._advance_item(item, settings, run_dir, ledger, api)
                self.assertEqual(item["phase"], "score_wait")
                self.assertEqual(item["submission_ref"], "59300001")
                self.assertEqual(api.privacy_calls, 2)
                self.assertEqual(api.submit_code_calls, 1)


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


class TestP03DeanchorGpuMounts(unittest.TestCase):
    def test_gpu52_job_excludes_anchors_on_deanchor_and_mounts_them_for_normal_turns(self):
        job_mod_path = HOST_ROOT / "remote-runtime" / "gpu52_job.py"
        spec = spec_from_file_location("gpu52_job_wave04_test", job_mod_path)
        assert spec is not None and spec.loader is not None
        gmod = module_from_spec(spec)
        spec.loader.exec_module(gmod)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "gpu-runtime"
            base.mkdir(parents=True)
            data_dir = base / "data"
            data_dir.mkdir()
            public_dir = Path(td) / "public_data"
            eval_dir = Path(td) / "eval_scripts"
            anchor_dir = Path(td) / "old_anchor_baseline"
            for d in (public_dir, eval_dir, anchor_dir):
                d.mkdir()
            # Shared mounts.json contains ZERO anchors — only public/eval/runtime paths
            (base / "mounts.json").write_text(json.dumps([str(public_dir), str(eval_dir)]), encoding="utf-8")

            ws_deanchor = base / "workspaces" / "t-deanchor"
            (ws_deanchor / "control").mkdir(parents=True)
            (ws_deanchor / "data").symlink_to(data_dir)
            (ws_deanchor / "control" / "TURN_READONLY_MOUNTS.json").write_text(
                json.dumps([str(public_dir), str(eval_dir)]), encoding="utf-8"
            )

            ws_normal = base / "workspaces" / "t-normal"
            (ws_normal / "control").mkdir(parents=True)
            (ws_normal / "data").symlink_to(data_dir)
            (ws_normal / "control" / "TURN_READONLY_MOUNTS.json").write_text(
                json.dumps([{"source": str(anchor_dir), "target": str(anchor_dir)}, str(public_dir), str(eval_dir)]),
                encoding="utf-8",
            )

            gmod.BASE = base
            captured = []

            def _fake_run(cmd, **kwargs):
                captured.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.object(gmod.subprocess, "run", side_effect=_fake_run), patch.object(gmod, "status", return_value={"active": True}):
                # 1) deanchor=true job: 0 anchors in j['readonly'], public & eval readable, no duplicates
                gmod.handle({
                    "op": "start", "cid": "t-deanchor", "name": "job1", "gpu": "3", "gpu_limit_mib": 1000,
                    "deadline_epoch": time.time() + 300, "command": ["python3", "-c", "print(1)"],
                    "readonly_paths": [{"source": str(public_dir), "target": str(public_dir)}, {"source": str(eval_dir), "target": str(eval_dir)}],
                })
                j_deanchor = json.loads((base / "jobs" / "t-deanchor" / "job1.json").read_text(encoding="utf-8"))
                ro_srcs_de = [m["source"] if isinstance(m, dict) else m for m in j_deanchor["readonly"]]
                self.assertNotIn(str(anchor_dir), ro_srcs_de)
                self.assertIn(str(public_dir), ro_srcs_de)
                self.assertIn(str(eval_dir), ro_srcs_de)
                self.assertEqual(ro_srcs_de.count(str(public_dir)), 1)

                # 2) normal job: anchor IS mounted via per-job readonly_paths
                gmod.handle({
                    "op": "start", "cid": "t-normal", "name": "job2", "gpu": "3", "gpu_limit_mib": 1000,
                    "deadline_epoch": time.time() + 300, "command": ["python3", "-c", "print(1)"],
                    "readonly_paths": [
                        {"source": str(anchor_dir), "target": str(anchor_dir)},
                        {"source": str(public_dir), "target": str(public_dir)},
                    ],
                })
                j_normal = json.loads((base / "jobs" / "t-normal" / "job2.json").read_text(encoding="utf-8"))
                ro_srcs_no = [m["source"] if isinstance(m, dict) else m for m in j_normal["readonly"]]
                self.assertIn(str(anchor_dir), ro_srcs_no)
                self.assertIn(str(public_dir), ro_srcs_no)
                self.assertIn(str(eval_dir), ro_srcs_no)


if __name__ == "__main__":
    unittest.main()
