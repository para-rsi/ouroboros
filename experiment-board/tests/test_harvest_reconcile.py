"""Minimal high-signal anti-duplicate & write-ahead reconcile tests for manual Harvest."""

from __future__ import annotations

import dataclasses
import json
import os
import stat
import sys
import types
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from board import harvest_worker
from board.harvest import HarvestSubmitManager
from board.late_writeback import MainAccountPromotionError

WORKTREE_HOST_SRC = str(Path(__file__).resolve().parents[2] / "rsi-system-agent" / "integrations" / "kaggle_delivery")
WORKTREE_RSA = Path(__file__).resolve().parents[2] / "rsi-system-agent"


def _http_err(code: int, msg: str) -> RuntimeError:
    err = RuntimeError(f"{code} {msg}")
    err.status = code  # type: ignore[attr-defined]
    return err


class _FakeKaggle:
    CONFIG_NAME_USER = "username"
    COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE = "Could not submit to competition"

    def __init__(self, *, owner: str = "zhitaoz", comp: str = "demo-comp") -> None:
        self.owner, self.comp = owner, comp
        self.counts = {"submit": 0, "submit_code": 0, "kernel_push": 0, "dataset_create": 0}
        self.submissions: list[SimpleNamespace] = []
        self.kernels: dict[str, dict] = {}
        self.datasets: dict[str, str] = {}
        self.poll_plan: list[object] = []  # "empty" | "incomplete" | "429"
        self.kernel_hide = 0
        self.quota_fail_polls = 0
        self.quota_exhausted = False
        self.submit_mode = "ok"  # "ok" | "accept_timeout" | "missing_ref" | "pre_create"
        self.kernel_mode = "ok"  # "ok" | "accept_timeout"
        self.dataset_mode = "ok"  # "ok" | "accept_timeout"

    def get_config_value(self, key: str):
        return self.owner if key == self.CONFIG_NAME_USER else None

    def competitions_list(self, search=None):
        if self.quota_fail_polls > 0:
            self.quota_fail_polls -= 1
            raise ConnectionError("transient quota probe failure")
        return [SimpleNamespace(ref=search or self.comp, maxDailySubmissions=5, submissionsDisabled=False)]

    def competition_submissions(self, comp, page_size=50, page_token=None, page_number=1):
        if self.quota_exhausted and not self.submissions:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%dT01:00:00Z")
            return [SimpleNamespace(ref=f"p-{i}", description=f"prior-{i}", status="COMPLETE", publicScore="0.1", date=today, owner=self.owner, competition=comp) for i in range(5)]
        if (self.counts["submit"] + self.counts["submit_code"] > 0 or self.submissions) and self.poll_plan:
            step = self.poll_plan.pop(0)
            if step == "empty":
                return []
            if step == "incomplete":
                return SimpleNamespace(submissions=None, next_page_token="")
            if step == "429":
                raise _http_err(429, "Too Many Requests")
        return list(self.submissions)

    def _add_sub(self, message: str, comp: str, score: str = "0.915") -> str:
        ref = f"ref-{self.counts['submit'] + self.counts['submit_code']}"
        self.submissions.append(SimpleNamespace(ref=ref, description=message, status="SubmissionStatus.COMPLETE", publicScore=score, date="2026-12-15T10:00:00Z", owner=self.owner, competition=comp))
        return ref

    def competition_submit(self, file_name, message, competition, quiet=True):
        self.counts["submit"] += 1
        mode, self.submit_mode = self.submit_mode, "ok"
        if mode == "pre_create":
            return SimpleNamespace(ref=None, message=self.COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE)
        ref = self._add_sub(message, competition)
        if mode == "accept_timeout":
            raise TimeoutError("ReadTimeout after Kaggle accepted submit")
        return SimpleNamespace(ref=(None if mode == "missing_ref" else ref), message="accepted")

    def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
        self.counts["submit_code"] += 1
        return SimpleNamespace(ref=self._add_sub(message, competition, score="0.920"))

    def dataset_create_new(self, folder, **_kw):
        self.counts["dataset_create"] += 1
        dref = json.loads((Path(folder) / "dataset-metadata.json").read_text(encoding="utf-8"))["id"]
        self.datasets[dref] = "ready"
        mode, self.dataset_mode = self.dataset_mode, "ok"
        if mode == "accept_timeout":
            raise TimeoutError("ReadTimeout after dataset created")
        return SimpleNamespace(ref=dref, id=701, error=None)

    def dataset_status(self, ref):
        if ref not in self.datasets:
            raise _http_err(404, "Not Found")
        return self.datasets[ref]

    def dataset_list(self, mine=True, search=""):
        return [SimpleNamespace(ref=k, id=701) for k in self.datasets if search in k]

    def kernels_push(self, folder, timeout="3600"):
        self.counts["kernel_push"] += 1
        kref = json.loads((Path(folder) / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]
        ver = self.counts["kernel_push"]
        self.kernels[kref] = {"ref": kref, "id": 901, "currentVersionNumber": ver, "isPrivate": True, "status": "COMPLETE"}
        mode, self.kernel_mode = self.kernel_mode, "ok"
        if mode == "accept_timeout":
            raise TimeoutError("ReadTimeout after kernel v1 created")
        return SimpleNamespace(versionNumber=ver, kernelId=901, error=None)

    def kernels_list(self, mine=True, search="", page_size=50):
        if self.kernel_hide > 0:
            self.kernel_hide -= 1
            return []
        return [SimpleNamespace(**v) for v in self.kernels.values() if search in v["ref"]]

    def kernels_status(self, kref):
        return SimpleNamespace(status=self.kernels[kref]["status"])

    def build_kaggle_client(self):
        def _get_kernel(req):
            if self.kernel_hide > 0:
                self.kernel_hide -= 1
                raise _http_err(404, "Not Found")
            ref = f"{req.user_name}/{req.kernel_slug}"
            entry = self.kernels.get(ref)
            if entry is None:
                raise _http_err(404, "Not Found")
            return SimpleNamespace(metadata=SimpleNamespace(**entry))

        endpoint = SimpleNamespace(
            get_kernel=_get_kernel,
            list_kernel_session_output=lambda _req: SimpleNamespace(
                files=[SimpleNamespace(file_name="submission.csv")],
                next_page_token="",
            ),
        )
        return nullcontext(SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=endpoint)))

    def kernels_output(self, kref, path, **_kw):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "submission.csv").write_text("id,y\n1,0.92\n", encoding="utf-8")


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RSI_BOARD_KAGGLE_OWNER", "zhitaoz")
    acct_state = tmp_path / "_kaggle-accounts"
    monkeypatch.setenv("RSI_GEN2_STATE_DIR", str(tmp_path))

    # Stub kagglesdk request class at the external SDK boundary for offline Type C kernel output listing.
    class _Req:
        user_name = ""
        kernel_slug = ""
        page_token = None

    ksdk_mod = types.ModuleType("kagglesdk")
    ksdk_k = types.ModuleType("kagglesdk.kernels")
    ksdk_kt = types.ModuleType("kagglesdk.kernels.types")
    ksdk_ks = types.ModuleType("kagglesdk.kernels.types.kernels_api_service")
    ksdk_ks.ApiListKernelSessionOutputRequest = _Req  # type: ignore[attr-defined]
    ksdk_ks.ApiGetKernelRequest = _Req  # type: ignore[attr-defined]
    for name, mod in (
        ("kagglesdk", ksdk_mod),
        ("kagglesdk.kernels", ksdk_k),
        ("kagglesdk.kernels.types", ksdk_kt),
        ("kagglesdk.kernels.types.kernels_api_service", ksdk_ks),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    def _runner(api: _FakeKaggle, *, crash_once: bool = False):
        flag = {"crash": crash_once}
        def _call(*, payload, **_kw):
            harvest_worker._ensure_execution_paths(WORKTREE_HOST_SRC, WORKTREE_HOST_SRC)
            from rsi_ml import baseline_sources
            with mock.patch.object(baseline_sources, "host_kaggle_api", return_value=api):
                res = harvest_worker._step_job(payload)
            if flag["crash"]:
                flag["crash"] = False
                return {"ok": False, "error": "Worker error (rc=-9): killed before stdout"}
            return res
        return _call

    def _mgr(jobs_file: Path, api: _FakeKaggle, *, crash_once: bool = False, tag: str = "st", account_state: Path | None = None) -> HarvestSubmitManager:
        return HarvestSubmitManager(
            jobs_path=jobs_file, staging_root=tmp_path / tag, host_src_path=WORKTREE_HOST_SRC,
            worker_runner=_runner(api, crash_once=crash_once), start_background=False,
            account_state_dir=account_state or acct_state,
        )

    def _csv_input(name: str = "submission.csv", tier: str = "confirmed"):
        p = tmp_path / "sealed-run" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("id,y\n1,0.915\n", encoding="utf-8")
        entry = {"competition": "demo-comp", "run_id": "run-1", "candidate_id": "cand-1", "artifact_path": str(p), "is_kernels_only": False, "direction": "max", "public_score": 0.915, "primary_public": 0.850}
        hq = {"confirmed": [entry] if tier == "confirmed" else [], "pending_verify": [entry] if tier == "pending_verify" else []}
        bms = {"demo-comp": {"ended": False, "kernels_only": False, "direction": "max", "primary_public": 0.850, "submission_quota": {"remaining_today": 5, "daily_limit": 5}}}
        return p, hq, bms

    def _type_c_input(*, with_weights: bool = False):
        bdir = tmp_path / ("sealed-tc-ds" if with_weights else "sealed-tc")
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "kernel-metadata.json").write_text(json.dumps({"id": "zhitaoz/demo-k", "title": "demo", "code_file": "infer.py", "language": "python", "kernel_type": "script", "is_private": True}), encoding="utf-8")
        (bdir / "infer.py").write_text("print('ok')\n", encoding="utf-8")
        if with_weights:
            (bdir / "weights.bin").write_bytes(b"W" * 32)
        hq = {"confirmed": [{"competition": "demo-comp", "run_id": "run-tc", "candidate_id": "cand-tc", "artifact_path": str(bdir), "is_kernels_only": True, "direction": "max", "public_score": 0.920, "primary_public": 0.850}], "pending_verify": []}
        bms = {"demo-comp": {"ended": False, "kernels_only": True, "direction": "max", "primary_public": 0.850, "submission_quota": {"remaining_today": 5, "daily_limit": 5}}}
        return bdir, hq, bms

    return SimpleNamespace(tmp=tmp_path, mgr=_mgr, csv=_csv_input, type_c=_type_c_input)


@pytest.mark.parametrize("submit_mode,crash_once,poll_plan", [
    ("accept_timeout", True, ["incomplete", "incomplete", "empty", "429", "429", "429"]),
    ("missing_ref", False, ["empty", "empty"]),
])
def test_submit_unknown_crash_restart_delayed_and_429_reconcile_writes_once_then_scores(isolated_env, submit_mode, crash_once, poll_plan) -> None:
    csv_p, hq, bms = isolated_env.csv(f"sub_{submit_mode}.csv")
    orig = csv_p.read_bytes()
    jobs_file = isolated_env.tmp / f"jobs_{submit_mode}.json"
    api = _FakeKaggle()
    api.submit_mode = submit_mode
    api.poll_plan = list(poll_plan)

    mgr = isolated_env.mgr(jobs_file, api, crash_once=crash_once, tag=f"st_{submit_mode}")
    job, err, code = mgr.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    assert (code, err) == (202, None) and job is not None
    jid = job["job_id"]

    mgr.step_active_jobs_once()  # writes once; outcome unknown (crash / missing ref)
    assert api.counts["submit"] == 1
    assert mgr.get_job(jid)["phase"] == "submit_pending"
    assert mgr.get_job(jid)["submit_attempted"] and mgr.get_job(jid)["quota_uncertain"]

    # Restart manager from disk: duplicate enqueue blocked, unresolved polls (incomplete/empty/429) never resend or release quota.
    mgr2 = isolated_env.mgr(jobs_file, api, tag=f"st_{submit_mode}")
    _, dup_err, dup_code = mgr2.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    assert (dup_code, dup_err) == (409, "already_in_flight")
    while api.poll_plan:
        mgr2.step_active_jobs_once(readonly=(len(api.poll_plan) % 2 == 1))
        assert api.counts["submit"] == 1
        assert mgr2.get_job(jid)["phase"] == "submit_pending" and mgr2.get_job(jid)["quota_uncertain"]

    # Platform now reveals ref -> read-only restart reconcile adopts and scores cleanly; sealed run untouched.
    mgr2.step_active_jobs_once(readonly=True)
    after_rec = mgr2.get_job(jid)
    assert after_rec["submission_ref"] == "ref-1" and after_rec["quota_consumed"] and not after_rec["quota_uncertain"]
    if after_rec["phase"] == "score_wait":
        mgr2.step_active_jobs_once(readonly=True)
    assert mgr2.get_job(jid)["phase"] == "scored" and mgr2.get_job(jid)["public_score"] == pytest.approx(0.915)
    assert api.counts["submit"] == 1 and csv_p.read_bytes() == orig

    # Verify private owner-only permissions on Bridge outbox item and shared _kaggle-accounts claim file.
    outbox_items = list((isolated_env.tmp / f"st_{submit_mode}" / "kaggle-outbox" / "items").glob("*.json"))
    assert len(outbox_items) == 1
    assert (stat.S_IMODE(outbox_items[0].stat().st_mode) & 0o077) == 0
    claim_files = list((isolated_env.tmp / "_kaggle-accounts" / "demo-comp" / "zhitaoz").glob("*.json"))
    assert claim_files and all((stat.S_IMODE(p.stat().st_mode) & 0o077) == 0 for p in claim_files)


def test_legacy_attempted_reconcile_rejects_wrong_attribution_and_adopts_exact_ref(isolated_env) -> None:
    csv_p, _, _ = isolated_env.csv("legacy.csv")
    jobs_file = isolated_env.tmp / "legacy_jobs.json"
    legacy_msg = "rsi-mid legacy-abc123 demo"
    jobs_file.write_text(json.dumps({
        "schema_version": 1, "updated_epoch": 1000.0,
        "jobs": {"hv-legacy": {
            "job_id": "hv-legacy", "key": "demo-comp::cand-1::1234", "competition": "demo-comp", "run_id": "run-1",
            "candidate_id": "cand-1", "tier": "confirmed", "mode": "direct_file", "is_kernels_only": False,
            "artifact_path": str(csv_p), "artifact_fingerprint": "1234", "submission_csv": str(csv_p), "bundle_dir": "",
            "submission_filename": "submission.csv", "staging_run_dir": str(isolated_env.tmp / "st_leg" / "run"),
            "kaggle_owner": "zhitaoz", "promotion_meta": {"tier": "confirmed", "public_score": 0.915, "primary_public": 0.850, "direction": "max"},
            "phase": "submit_pending", "submit_attempted": True, "submit_message": legacy_msg, "quota_consumed": False,
            "created_epoch": 900.0, "updated_epoch": 1000.0,
        }},
    }), encoding="utf-8")

    # Wrong authenticated user must fail closed and never adopt.
    wrong_api = _FakeKaggle(owner="wronguser")
    wrong_api.submissions = [SimpleNamespace(ref="stolen", description=legacy_msg, status="COMPLETE", publicScore="0.99", owner="wronguser", competition="demo-comp")]
    from rsi_ml import baseline_sources
    with mock.patch.object(baseline_sources, "host_kaggle_api", return_value=wrong_api):
        with pytest.raises(MainAccountPromotionError):
            harvest_worker._step_job({"job_id": "hv-legacy", "host_src": WORKTREE_HOST_SRC, "staging_run_dir": str(isolated_env.tmp / "w_run"), "settings": {"competition": "demo-comp", "kaggle_owner": "zhitaoz"}, "item": {"key": "k", "phase": "submit_pending", "submit_attempted": True, "submit_message": legacy_msg, "kaggle_owner": "zhitaoz"}, "promotion_meta": {"tier": "confirmed", "public_score": 0.915, "primary_public": 0.850, "direction": "max"}})
    assert wrong_api.counts["submit"] == 0

    # Correct owner skips wrong-op / wrong-owner / wrong-competition entries and adopts ONLY legacy-ref-99.
    api = _FakeKaggle()
    api.poll_plan = ["empty"]
    api.submissions = [
        SimpleNamespace(ref="bad-op", description="rsi-mid other", status="COMPLETE", publicScore="0.1", owner="zhitaoz", competition="demo-comp"),
        SimpleNamespace(ref="bad-acct", description=legacy_msg, status="COMPLETE", publicScore="0.2", owner="other", competition="demo-comp"),
        SimpleNamespace(ref="bad-comp", description=legacy_msg, status="COMPLETE", publicScore="0.3", owner="zhitaoz", competition="other-comp"),
        SimpleNamespace(ref="legacy-ref-99", description=legacy_msg, status="COMPLETE", publicScore="0.933", owner="zhitaoz", competition="demo-comp"),
    ]
    mgr = isolated_env.mgr(jobs_file, api, tag="st_leg")
    mgr.step_active_jobs_once()  # empty -> no resend!
    assert api.counts["submit"] == 0 and mgr.get_job("hv-legacy")["phase"] == "submit_pending" and mgr.get_job("hv-legacy")["quota_uncertain"]
    mgr.step_active_jobs_once()  # adopts legacy-ref-99
    assert api.counts["submit"] == 0 and mgr.get_job("hv-legacy")["submission_ref"] == "legacy-ref-99"
    mgr.step_active_jobs_once()  # scores
    assert mgr.get_job("hv-legacy")["phase"] == "scored" and mgr.get_job("hv-legacy")["public_score"] == pytest.approx(0.933)


def test_type_c_dataset_and_kernel_push_crash_never_rewrite_and_honor_readonly(isolated_env) -> None:
    # 1) dataset_push crash after remote create + restart -> 1 dataset create, read-only reconcile recovers to kernel_push.
    _, hq_ds, bms_ds = isolated_env.type_c(with_weights=True)
    jobs_ds = isolated_env.tmp / "ds_jobs.json"
    api_ds = _FakeKaggle()
    api_ds.dataset_mode = "accept_timeout"
    mgr_ds = isolated_env.mgr(jobs_ds, api_ds, crash_once=True, tag="st_ds")
    job_ds, _, code_ds = mgr_ds.enqueue_from_harvest(competition="demo-comp", run_id="run-tc", candidate_id="cand-tc", harvest_queue=hq_ds, benchmarks=bms_ds)
    assert code_ds == 202 and job_ds["phase"] == "dataset_push"
    mgr_ds.step_active_jobs_once()
    assert api_ds.counts["dataset_create"] == 1
    mgr_ds2 = isolated_env.mgr(jobs_ds, api_ds, tag="st_ds")
    assert mgr_ds2.get_job(job_ds["job_id"])["dataset_push_attempted"] is True
    mgr_ds2.step_active_jobs_once(readonly=True)
    assert mgr_ds2.get_job(job_ds["job_id"])["phase"] == "kernel_push" and api_ds.counts["dataset_create"] == 1

    # 2) kernel_push crash + restart + hidden list -> 1 kernel push, readonly blocks unattempted code submit, then submits once -> scored.
    _, hq_k, bms_k = isolated_env.type_c(with_weights=False)
    jobs_k = isolated_env.tmp / "k_jobs.json"
    api_k = _FakeKaggle()
    api_k.kernel_mode = "accept_timeout"
    api_k.kernel_hide = 2  # 1st post-restart tick probes list (2 list calls) -> hidden -> stays kernel_push
    mgr_k = isolated_env.mgr(jobs_k, api_k, crash_once=True, tag="st_k")
    job_k, _, code_k = mgr_k.enqueue_from_harvest(competition="demo-comp", run_id="run-tc", candidate_id="cand-tc", harvest_queue=hq_k, benchmarks=bms_k)
    assert code_k == 202 and job_k is not None
    jid = job_k["job_id"]
    mgr_k.step_active_jobs_once()
    assert api_k.counts["kernel_push"] == 1 and mgr_k.get_job(jid)["kernel_push_attempted"]
    mgr_k2 = isolated_env.mgr(jobs_k, api_k, tag="st_k")
    mgr_k2.step_active_jobs_once()  # hidden list within backoff -> stays kernel_push, 0 extra pushes
    assert api_k.counts["kernel_push"] == 1 and mgr_k2.get_job(jid)["phase"] == "kernel_push"
    mgr_k2.step_active_jobs_once()  # visible & ready with submission.csv -> binds v1 and advances to submit_pending
    assert mgr_k2.get_job(jid)["kernel_version"] == 1 and mgr_k2.get_job(jid)["phase"] in ("kernel_wait", "submit_pending")
    if mgr_k2.get_job(jid)["phase"] == "kernel_wait":
        mgr_k2.step_active_jobs_once()
    assert mgr_k2.get_job(jid)["phase"] == "submit_pending"
    mgr_k2.step_active_jobs_once(readonly=True)  # readonly must not write unattempted submit
    assert api_k.counts["submit_code"] == 0 and mgr_k2.get_job(jid)["phase"] == "submit_pending"
    mgr_k2.step_active_jobs_once()  # submit_code once -> score_wait
    mgr_k2.step_active_jobs_once()  # score_wait -> scored
    assert mgr_k2.get_job(jid)["phase"] == "scored" and api_k.counts["kernel_push"] == 1 and api_k.counts["submit_code"] == 1


def test_legacy_kernel_wait_requires_verified_stage_before_submit(isolated_env):
    harvest_worker._ensure_execution_paths(WORKTREE_HOST_SRC, WORKTREE_HOST_SRC)
    from rsi_ml.mid_delivery import _stage_dataset_and_kernel

    api = _FakeKaggle()
    jobs = isolated_env.tmp / "legacy.json"
    mgr = isolated_env.mgr(jobs, api)
    _, queue, benchmarks = isolated_env.type_c()
    job, _, _ = mgr.enqueue_from_harvest(competition="demo-comp", run_id="run-tc", candidate_id="cand-tc",
                                         harvest_queue=queue, benchmarks=benchmarks)
    jid = job["job_id"]
    doc = json.loads(jobs.read_text())
    old = doc["jobs"][jid]
    _, kernel, _, ref = _stage_dataset_and_kernel(old, {"competition": "demo-comp", "prefix": "hv"},
                                                  old["staging_run_dir"], "zhitaoz")
    api.kernels_push(kernel)
    old.update(phase="kernel_wait", kernel=ref, kernel_dir=str(kernel), kernel_version=1, kernel_push_attempted=True)
    jobs.write_text(json.dumps(doc))
    code = kernel / "infer.py"
    original = code.read_bytes()
    code.write_text("changed")
    mgr = isolated_env.mgr(jobs, api)
    mgr.step_active_jobs_once()
    held = mgr.get_job(jid)
    assert held["phase"] == "kernel_wait" and held["unknown_outcome"] and not api.counts["submit_code"]
    code.write_bytes(original)
    for _ in range(3):
        mgr.step_active_jobs_once()
    assert mgr.get_job(jid)["phase"] == "scored"
    assert api.counts["kernel_push"] == api.counts["submit_code"] == 1


def test_unattempted_prechecks_quota_precreate_and_main_guard(isolated_env) -> None:
    _, hq, bms = isolated_env.csv("precheck.csv")
    # 1) Transient quota failure does NOT swallow first submit.
    api_q = _FakeKaggle()
    api_q.quota_fail_polls = 10
    mgr_q = isolated_env.mgr(isolated_env.tmp / "q.json", api_q, tag="st_q")
    jq, _, _ = mgr_q.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    mgr_q.step_active_jobs_once()
    assert api_q.counts["submit"] == 0 and not mgr_q.get_job(jq["job_id"])["submit_attempted"]
    api_q.quota_fail_polls = 0
    mgr_q.step_active_jobs_once()
    assert api_q.counts["submit"] == 1 and mgr_q.get_job(jq["job_id"])["phase"] == "score_wait"

    # Same platform and bytes in a fresh outbox reuse the receipt even with spare quota.
    other = isolated_env.mgr(isolated_env.tmp / "other.json", api_q, tag="other")
    duplicate, _, _ = other.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    other.step_active_jobs_once()
    assert other.get_job(duplicate["job_id"])["submission_ref"] == "ref-1"
    assert api_q.counts["submit"] == 1

    # 2) Independent fake platforms need independent account state for the same bytes.
    # Exhausted live quota -> rejected_quota (0 submits).
    api_z = _FakeKaggle()
    api_z.quota_exhausted = True
    mgr_z = isolated_env.mgr(isolated_env.tmp / "z.json", api_z, tag="st_z", account_state=isolated_env.tmp / "acct_z")
    jz, _, _ = mgr_z.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    mgr_z.step_active_jobs_once()
    assert api_z.counts["submit"] == 0 and mgr_z.get_job(jz["job_id"])["phase"] == "rejected_quota"

    # 3) Explicit SDK pre-create upload failure clears submit_attempted & quota_uncertain.
    api_p = _FakeKaggle()
    api_p.submit_mode = "pre_create"
    mgr_p = isolated_env.mgr(isolated_env.tmp / "p.json", api_p, tag="st_p", account_state=isolated_env.tmp / "acct_p")
    jp, _, _ = mgr_p.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    mgr_p.step_active_jobs_once()
    st_p = mgr_p.get_job(jp["job_id"])
    assert st_p["phase"] == "failed" and not st_p["submit_attempted"] and not st_p["quota_uncertain"] and not st_p["quota_consumed"]

    # 4) Main-account manual guard still blocks pending_verify targeting zhitaoz.
    _, hq_u, bms_u = isolated_env.csv("unver.csv", tier="pending_verify")
    _, err_u, code_u = mgr_p.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq_u, benchmarks=bms_u)
    assert code_u == 403 and "blocked_unverified" in str(err_u)


def test_shared_bridge_last_slot_concurrency_alias_normalization_and_reserve_final(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Active Gen2 KaggleBridge + Manual Harvest share _kaggle-accounts keyed by canonical owner and respect final reserve."""
    harvest_worker._ensure_execution_paths(WORKTREE_HOST_SRC, WORKTREE_HOST_SRC)
    for p in (str(WORKTREE_RSA / "tests"), str(WORKTREE_RSA / "integrations"), str(WORKTREE_RSA)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformUnavailable
    from test_gen2_thin_ops import fixture_task, setup_delivery
    from rsi_ml import kaggle_pool as real_kp

    def _binding(root: Path, *, account: str, reserve_final: int = 1):
        b = fixture_task(root, account="approved-test")
        task = dataclasses.replace(
            b.task,
            account_policy={
                "accounts": {"zhitaoz": "main", "wangaodi": "test", "aodiwang": "test", "approved-test": "test"},
                "selected_account": account,
                "reserve_final": reserve_final,
            },
        )
        return dataclasses.replace(b, task=task)

    class _SharedPlatform(_FakeKaggle):
        def __init__(self, *, remaining_today: int, lose_first: bool = True) -> None:
            super().__init__(owner="aodiwang", comp="contest")
            self.remaining_today = remaining_today
            self.lose_first = lose_first
            self.writes: list[tuple[str, str]] = []

        def resolved_owner(self, account: str) -> str:
            return {"wangaodi": "aodiwang", "aodiwang": "aodiwang"}.get(account.lower(), account.lower())

        def call(self, op: str, payload: dict):
            if op == "quota":
                return {
                    "source": "live_kaggle_api", "status": "ready", "competition": payload["competition"],
                    "account_name": payload["account"], "selected_account": payload["account"],
                    "remaining_today": self.remaining_today, "used_today": 5 - self.remaining_today, "daily_limit": 5,
                }
            if op == "reconcile":
                return {"ref": None, "status": "unknown"}
            if op == "submit":
                self.writes.append(("active_bridge", self.resolved_owner(payload["account"])))
                if self.lose_first:
                    self.lose_first = False
                    raise PlatformUnavailable("in-flight submit timeout")
                self.remaining_today -= 1
                return {"ref": f"ref-act-{len(self.writes)}"}
            raise AssertionError(op)

        def competitions_list(self, search=None):
            return [SimpleNamespace(ref=search or "contest", maxDailySubmissions=5, submissionsDisabled=False)]

        def competition_submissions(self, comp, page_size=50, page_token=None, page_number=1):
            today = datetime.now(timezone.utc).strftime("%Y-%m-%dT01:00:00Z")
            used = max(0, 5 - self.remaining_today)
            return [
                SimpleNamespace(ref=f"p-{i}", description=f"p-{i}", status="COMPLETE", publicScore="0.1", date=today, owner="aodiwang", competition=comp)
                for i in range(used)
            ]

        def competition_submit(self, file_name, message, competition, quiet=True):
            self.writes.append(("manual_harvest", self.owner))
            self.remaining_today -= 1
            return SimpleNamespace(ref=f"ref-man-{len(self.writes)}")

    pool_file = isolated_env.tmp / "pool.json"
    pool_file.write_text(json.dumps({"accounts": [{"name": "wangaodi", "owner": "aodiwang"}]}), encoding="utf-8")
    monkeypatch.setenv("RSI_KAGGLE_ACCOUNT_POOL", str(pool_file))
    csv_m = isolated_env.tmp / "manual.csv"
    csv_m.write_text("id,y\n1,0.95\n", encoding="utf-8")
    hq_m = {"confirmed": [], "pending_verify": [{"competition": "contest", "run_id": "rm", "candidate_id": "cm", "artifact_path": str(csv_m), "is_kernels_only": False}]}
    bms_m = {"contest": {"ended": False, "kernels_only": False, "direction": "max", "primary_public": 0.5, "submission_quota": {"remaining_today": 2, "daily_limit": 5}}}

    def _manual_runner(plat: _SharedPlatform):
        class _FakePool:
            def __init__(self, p):
                self.accounts = json.loads(Path(p).read_text(encoding="utf-8"))["accounts"]
            def get_api(self, _n):
                return plat
        def _call(*, payload, **_kw):
            payload["settings"]["account_pool_file"] = str(pool_file)
            with mock.patch.object(real_kp, "resolve_pool_path", return_value=pool_file), \
                 mock.patch.object(real_kp, "KaggleAccountPool", _FakePool):
                return harvest_worker._step_job(payload)
        return _call

    # 1) Alias "wangaodi" vs canonical "aodiwang" on last non-reserved slot (remaining=2, reserve_final=1) -> ONLY 1 writes & 1 owner file!
    acct_state_1 = isolated_env.tmp / "acct_alias"
    now = datetime.now(timezone.utc).timestamp()
    plat1 = _SharedPlatform(remaining_today=2, lose_first=True)
    b1 = _binding(isolated_env.tmp / "b1", account="wangaodi", reserve_final=1)
    run1, id1 = setup_delivery(isolated_env.tmp / "b1", b1)
    br1 = KaggleBridge(run1, b1, plat1, account_state=acct_state_1, clock=lambda: now)
    br1.enqueue("candidate", "mid", id1)
    br1.tick()
    br1.tick()  # alias 'wangaodi' writes claim under canonical 'aodiwang' and times out

    b2 = _binding(isolated_env.tmp / "b2", account="aodiwang", reserve_final=1)
    run2, id2 = setup_delivery(isolated_env.tmp / "b2", b2)
    br2 = KaggleBridge(run2, b2, plat1, account_state=acct_state_1, clock=lambda: now)
    br2.enqueue("candidate", "mid", id2)
    br2.tick()
    br2.tick()  # canonical 'aodiwang' sees pending=1, remaining=2, reserve=1 -> BLOCKED!
    assert len(plat1.writes) == 1
    assert br2.submission_status("candidate")["items"][0]["blocked_reason"] == "submission_quota_or_final_reserve"
    owner_dirs = [p.name for p in (acct_state_1 / "contest").iterdir() if p.is_dir()]
    assert owner_dirs == ["aodiwang"]

    # 2) Two-chain same-day race: active Bridge (alias "wangaodi") in-flight on last slot -> manual Harvest (alias "wangaodi") BLOCKED!
    mgr = HarvestSubmitManager(
        jobs_path=isolated_env.tmp / "race_jobs.json",
        staging_root=isolated_env.tmp / "race_st",
        host_src_path=WORKTREE_HOST_SRC,
        worker_runner=_manual_runner(plat1),
        account_state_dir=acct_state_1,
        start_background=False,
    )
    jm, err_m, code_m = mgr.enqueue_from_harvest(
        competition="contest", run_id="rm", candidate_id="cm",
        harvest_queue=hq_m, benchmarks=bms_m, target_account="wangaodi", calibration_mode=True,
    )
    assert code_m == 202 and err_m is None and jm is not None
    mgr.step_active_jobs_once()
    assert len(plat1.writes) == 1
    assert mgr.get_job(jm["job_id"])["phase"] == "rejected_quota"

    # 3) Active Gen2 reserve_final=1 with remaining_today=1 (no pending claims yet) -> manual Harvest MUST NOT steal reserved final slot!
    acct_state_2 = isolated_env.tmp / "acct_reserve"
    plat2 = _SharedPlatform(remaining_today=1, lose_first=False)
    b3 = _binding(isolated_env.tmp / "b3", account="wangaodi", reserve_final=1)
    run3, id3 = setup_delivery(isolated_env.tmp / "b3", b3)
    br3 = KaggleBridge(run3, b3, plat2, account_state=acct_state_2, clock=lambda: now)
    br3.enqueue("candidate", "mid", id3)  # registers reserve_final=1 for canonical 'aodiwang'
    mgr_res = HarvestSubmitManager(
        jobs_path=isolated_env.tmp / "res_jobs.json",
        staging_root=isolated_env.tmp / "res_st",
        host_src_path=WORKTREE_HOST_SRC,
        worker_runner=_manual_runner(plat2),
        account_state_dir=acct_state_2,
        start_background=False,
    )
    jr, _, cr = mgr_res.enqueue_from_harvest(
        competition="contest", run_id="rm", candidate_id="cm",
        harvest_queue=hq_m, benchmarks=bms_m, target_account="aodiwang", calibration_mode=True,
    )
    assert cr == 202 and jr is not None
    mgr_res.step_active_jobs_once()
    assert plat2.writes == [] and mgr_res.get_job(jr["job_id"])["phase"] == "rejected_quota"

    # 4) Reverse order: manual Harvest submits FIRST on last slot (remaining=1, timeout -> pending claim) -> active Gen2 final BLOCKED!
    acct_state_3 = isolated_env.tmp / "acct_rev"
    plat3 = _SharedPlatform(remaining_today=1, lose_first=False)
    plat3.submit_mode = "accept_timeout"
    def _rev_submit(file_name, message, competition, quiet=True):
        plat3.writes.append(("manual_harvest", plat3.owner))
        raise TimeoutError("manual submit timed out after platform accepted")
    plat3.competition_submit = _rev_submit  # type: ignore[method-assign]
    mgr_rev = HarvestSubmitManager(
        jobs_path=isolated_env.tmp / "rev_jobs.json",
        staging_root=isolated_env.tmp / "rev_st",
        host_src_path=WORKTREE_HOST_SRC,
        worker_runner=_manual_runner(plat3),
        account_state_dir=acct_state_3,
        start_background=False,
    )
    jrev, _, crev = mgr_rev.enqueue_from_harvest(
        competition="contest", run_id="rm", candidate_id="cm",
        harvest_queue=hq_m, benchmarks=bms_m, target_account="wangaodi", calibration_mode=True,
    )
    assert crev == 202 and jrev is not None
    mgr_rev.step_active_jobs_once()
    assert len(plat3.writes) == 1 and mgr_rev.get_job(jrev["job_id"])["quota_uncertain"] is True

    # Active Gen2 final on alias 'wangaodi' sees manual pending claim under canonical 'aodiwang' -> BLOCKED!
    b4 = _binding(isolated_env.tmp / "b4", account="wangaodi", reserve_final=1)
    run4, id4 = setup_delivery(isolated_env.tmp / "b4", b4)
    (run4 / "host" / "FINAL_SELECTION_RECEIPT.json").write_text(
        json.dumps({"refs": ["candidate"], "seats": {"candidate": id4}}), encoding="utf-8",
    )
    br4 = KaggleBridge(run4, b4, plat3, account_state=acct_state_3, allow_test_account_final=True, clock=lambda: now)
    br4.enqueue("candidate", "final", id4)
    br4.tick()
    br4.tick()
    assert len(plat3.writes) == 1
    assert br4.submission_status("candidate")["items"][0]["blocked_reason"] == "submission_quota_or_final_reserve"


def test_manual_release_pending_upload_and_429_main_ack_isolation(isolated_env) -> None:
    """Manual release_pending_upload fails closed on unknown SDK probe; manual main auth never relaxes default #429 gate."""
    harvest_worker._ensure_execution_paths(WORKTREE_HOST_SRC, WORKTREE_HOST_SRC)
    for p in (str(WORKTREE_RSA / "integrations"), str(WORKTREE_RSA)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from integrations.gen2_ops.kaggle_bridge import KaggleBridge

    csv_p, hq, bms = isolated_env.csv("rel.csv")
    api = _FakeKaggle()
    api.submit_mode = "accept_timeout"
    api.poll_plan = ["empty", "empty"]
    mgr = isolated_env.mgr(isolated_env.tmp / "rel_jobs.json", api, tag="st_rel")
    job, _, code = mgr.enqueue_from_harvest(competition="demo-comp", run_id="run-1", candidate_id="cand-1", harvest_queue=hq, benchmarks=bms)
    assert code == 202 and job is not None
    jid = job["job_id"]
    mgr.step_active_jobs_once()  # submit attempted, timeout -> unknown
    assert api.counts["submit"] == 1 and mgr.get_job(jid)["quota_uncertain"] is True

    # 1) Empty list cannot prove absence/unconsumed -> release MUST fail closed and keep claim intact!
    with pytest.raises(ValueError, match="platform_must_confirm_absent_before_release"):
        mgr.release_pending_upload(jid)
    assert mgr.get_job(jid)["phase"] == "submit_pending" and mgr.get_job(jid)["quota_uncertain"] is True

    # 2) Once platform reveals ref -> release refuses and promotes to score_wait (never releases quota!).
    api.poll_plan.clear()
    with pytest.raises(ValueError, match="pending_upload_already_confirmed_on_platform"):
        mgr.release_pending_upload(jid)
    assert mgr.get_job(jid)["phase"] == "score_wait" and mgr.get_job(jid)["submission_ref"] == "ref-1"
    assert api.counts["submit"] == 1

    # 3) #429 isolation: KaggleBridge.for_manual(role="main") defaults to allow_main_account_explicit_ack=False -> fails closed!
    stub_plat = SimpleNamespace(
        resolved_owner=lambda a: a,
        call=lambda op, _p: (_ for _ in ()).throw(AssertionError(f"must not call platform {op} without ack")),
    )
    br_unacked = KaggleBridge.for_manual(
        isolated_env.tmp / "unacked-outbox",
        stub_plat,
        competition="demo-comp",
        account="zhitaoz",
        role="main",
        account_state=isolated_env.tmp / "_kaggle-accounts",
    )
    assert br_unacked.allow_main_account_explicit_ack is False
    br_unacked.enqueue_manual(item_id="unacked-1", candidate_id="c1", account="zhitaoz", artifact_path=str(csv_p), message="hv-unacked")
    br_unacked.tick()
    br_unacked.tick()
    assert br_unacked.submission_status()["items"][0]["blocked_reason"] == "round_approval_required"
