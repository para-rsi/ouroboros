"""Queue submission intents while research continues and reconcile on GPU16."""
from contextlib import suppress
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re, time
from threading import Event, Thread
from ouroboros_harness.contracts import local_path
from integrations.ouroboros_ops._host import identifier, locked, read_object, write_object
from integrations.ouroboros_ops.kaggle_account import KaggleProcess
from integrations.ouroboros_ops.kaggle_bridge import is_unattempted_mid
from ._errors import SubmitCircuitBreakerError
from ._host import read_json_safe, utc_iso
from .service import _has_authorized_final_account

REVOCATION_RE = re.compile(r"(?i)(submissions_disabled|account_suspended|submission_revoked|revoked|invalidated|disqualified|banned|http[_\s-]*403|403\s+forbidden)")
LOCAL_DELIVERY_REJECTION_CODES = frozenset({"type_c_bundle_rejected", "type_c_staged_smoke_failed", "type_c_smoke_not_frozen", "direct_zip_delivery_rejected", "csv_schema_invalid", "delivery_rejected"})
_TERM_PHASES = frozenset({"scored", "failed", "stalled_timeout", "confirmed_final"})
detect_revocation_signal = lambda text: m.group(0).lower().replace(" ", "_") if (text and (m := REVOCATION_RE.search(str(text)))) else None
def check_deployment_parity(binding):
    if binding.task.type in ("csv", "direct_zip"):
        return
    rules, parity = binding.task.type_c, binding.task.type_c.get("deployment_parity_receipt")
    if parity not in dict(binding.lock.files):
        raise ValueError("Type C needs a frozen deployment parity receipt")
    binding.lock.verify()
    view, rt = read_object(local_path(binding.root, parity), "Kaggle offline runtime receipt"), rules.get("runtime")
    if (not isinstance(rt, dict) or any(k not in rt or view.get(k) != rt[k] for k in ("python", "accelerator", "accelerator_count", "submission_filename")) or view["submission_filename"] != binding.task.submission_filename or view.get("competition") != binding.task.competition or view.get("internet") is not False or view.get("verified") is not True or not view.get("kernel_ref") or type(view.get("kernel_version")) is not int or view["kernel_version"] < 1 or not view.get("first_batch_ok") or view.get("sources") != rules.get("approved_sources") or not view.get("offline_wheels_verified") or view.get("working_output") != "/kaggle/working/" + binding.task.submission_filename):
        raise ValueError("Type C parity receipt differs from the frozen target")
    if any(type(v) not in (int, float) or not isfinite(v) for u, l in (("peak_rss_gib", "memory_gib"), ("peak_disk_gib", "disk_gib"), ("estimated_full_seconds", "wall_seconds")) for v in (view.get(u), rt.get(l))) or any(not 0 < view[u] < rt[l] for u, l in (("peak_rss_gib", "memory_gib"), ("peak_disk_gib", "disk_gib"), ("estimated_full_seconds", "wall_seconds"))):
        raise ValueError("Type C runtime probe invalid or lacks resource margin")
    if rules.get("require_gpu") and (type(view["accelerator_count"]) is not int or view["accelerator_count"] < 1):
        raise ValueError("Type C requires a verified GPU runtime")
def kaggle_platform(private, config, *, allow_main_account_explicit_ack=None, allowed_accounts=None, asset_delivery=None):
    raw_ack = config.get("allow_main_account_explicit_ack", False) if allow_main_account_explicit_ack is None else allow_main_account_explicit_ack
    if not isinstance(raw_ack, bool):
        raise ValueError("allow_main_account_explicit_ack must be a boolean")
    kw = {"outbox": private / "kaggle-outbox", "selection_evidence": config.get("selection_evidence"), "asset_delivery": asset_delivery, "allow_main_account_explicit_ack": raw_ack is True}
    for ck, tk in (("submit_timeout_sec", "direct_zip_submit_timeout"), ("csv_submit_timeout_sec", "csv_submit_timeout")):
        if type(v := config.get(ck)) in (int, float) and isfinite(v) and v > 0:
            kw[tk] = float(v)
    if (eff := allowed_accounts if allowed_accounts is not None else config.get("allowed_accounts")) is not None:
        kw["allowed_accounts"] = eff
    if config.get("locked_main_account"):
        kw["locked_main_account"] = str(config["locked_main_account"]).strip().lower()
    return KaggleProcess(config["platform_python"], config.get("research_host"), config["accounts_file"], **kw)
_is_pending_outbox_item = lambda item: (p := item.get("phase")) not in ("scored", "failed") and not (p == "stalled_timeout" and item.get("reconcile_phase") not in ("submit", "score_wait") and not item.get("ref") and not item.get("submit_attempted"))
def has_pending_platform_work(submissions, bridge, *, action_filter: str | None = None) -> bool:
    af = lambda r: action_filter is None or r.get("action") == action_filter
    b_rows = submissions.status().get("jobs", []) if submissions is not None else []
    if any(r.get("phase") == "queued" and af(r) for r in b_rows) or (bridge is not None and any(_is_pending_outbox_item(i) and af(i) for i in bridge.submission_status().get("items", []))):
        return True
    a_rows = submissions.status().get("jobs", []) if submissions is not None else []
    return any(r.get("phase") == "queued" and af(r) for r in a_rows) or (bridge is not None and {r.get("id"): r.get("phase") for r in b_rows} != {r.get("id"): r.get("phase") for r in a_rows} and any(_is_pending_outbox_item(i) and af(i) for i in bridge.submission_status().get("items", [])))
def _sel_conf(bridge, acct: str) -> dict:
    doc = read_json_safe(bridge.host / "PLATFORM_FINAL_CONFIRMATION.json") or {}
    rec = next((r for r in doc.get("accounts", []) if r["account"] == acct), None)
    refs = rec.get("confirmed_refs", []) if rec else []
    ok = bool(refs and rec.get("status") == "confirmed" and not rec.get("unconfirmed_seats"))
    return {"confirmed": ok, "account": acct, "refs": refs,
            "status": "confirmed" if ok else ("unconfirmed_api" if rec else "missing")}


def _eligible_finals(submissions, bridge, allow_test):
    policy = getattr(bridge, "policy", None)
    accounts = getattr(policy, "accounts", None) or submissions.platform_policy.get("accounts", {})
    order = submissions.account_order or [getattr(policy, "selected_account", None)]
    ack = submissions.allow_main_account_explicit_ack and getattr(bridge, "allow_main_account_explicit_ack", False)
    return [account for account in order if account and _has_authorized_final_account(
        [account], accounts, allow_test_account_final=allow_test, allow_main_account_explicit_ack=ack,
        locked_main_account=submissions.locked_main_account,
    )]


def closeout_platform(host, bridge, submissions, t0, task, *, final_slots=1, submission_end=None, allow_test_account_final=False, mid_readback_budget_sec=0.0, poll_interval=5.0, clock=time.time, sleep=time.sleep, on_poll=None, stop_event=None, veto_candidate_ids=None, t0_verified_lb=None):
    from .runner import select
    sub_end = float(submission_end if submission_end is not None else (getattr(host, "submission_end", None) or host.deadline))
    eligible = _eligible_finals(submissions, bridge, allow_test_account_final) if submissions and bridge else []
    sel_acct = eligible[0] if eligible else None
    def _drain(until_ts: float, af: str):
        while clock() < until_ts and not (stop_event and stop_event.is_set()):
            submissions.tick()
            if on_poll:
                on_poll()
            if not has_pending_platform_work(submissions, bridge, action_filter=af):
                break
            sleep(min(poll_interval, max(0.05, until_ts - clock())))
    if mid_readback_budget_sec and mid_readback_budget_sec > 0 and submissions is not None:
        _drain(min(sub_end, clock() + float(mid_readback_budget_sec)), "mid")
    selected, submitted, blocked = select(host, t0, task, top_k=max(1, int(final_slots)), veto_candidate_ids=veto_candidate_ids, t0_verified_lb=t0_verified_lb), [], []
    if bridge is not None and submissions is not None:
        if not eligible:
            blocked.append("no_authorized_final_account")
        elif submissions.circuit_breaker().get("tripped"):
            blocked.append("submit_circuit_breaker_open")
        else:
            for cid in (selected.get("refs") or [])[: max(1, int(final_slots))]:
                try:
                    if hasattr(bridge, "resolve_final_account"):
                        row = host.evals.status(cid)
                        sel_acct = bridge.resolve_final_account(cid, row["identity"], row.get("test_pred"), eligible)
                    submitted.append(submissions.request(cid, "final", account=sel_acct))
                except Exception as exc:
                    blocked.append(f"{cid}:{exc}")
            _drain(sub_end, "final")
    closeout = {"selected": selected, "submitted": submitted, "blocked": blocked, "confirmation": _sel_conf(bridge, sel_acct) if bridge is not None else {"confirmed": False, "status": "no_bridge"}, "status": submissions.status() if submissions is not None else {}}
    return selected, closeout
class Submissions:
    def __init__(self, private, evals, research_end, submission_end, *, bridge=None, fixture=None, tree=None, on_circuit_breaker=None, on_terminal_result=None, run_dir=None, platform_policy=None, clock=time.time, account_order=None, allow_main_account_explicit_ack=False, locked_main_account="zhitaoz"):
        if not isinstance(allow_main_account_explicit_ack, bool):
            raise ValueError("allow_main_account_explicit_ack must be a boolean")
        self.private, self.evals, self.bridge, self.tree, self.run_dir = Path(private), evals, bridge, tree, (Path(run_dir) if run_dir else None)
        self.fixture = fixture if callable(fixture) else (True if fixture is True else None)
        self.research_end, self.submission_end, self.on_circuit_breaker, self.on_terminal_result, self.clock = float(research_end), float(submission_end), on_circuit_breaker, on_terminal_result, clock
        self.platform_policy = dict(platform_policy) if isinstance(platform_policy, dict) else {}
        self.account_order, self.allow_main_account_explicit_ack, self.locked_main_account = list(account_order or self.platform_policy.get("account_order") or []), allow_main_account_explicit_ack is True, str(locked_main_account or "zhitaoz").strip().lower()
        self.dir, self.cb_path, self.seen_path = self.private / "submissions", self.private / "SUBMIT_CIRCUIT_BREAKER.json", self.private / "SUBMIT_TERMINAL_SEEN.json"
        self.stopped = self._stop = Event()
        self._thread = None
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    circuit_breaker = lambda self: doc if isinstance(doc := read_json_safe(self.cb_path), dict) else {"tripped": False, "reason": None, "tripped_at": None, "submission_id": None}
    def trip_circuit_breaker(self, reason: str, *, submission_id: str | None = None) -> dict:
        if (cur := self.circuit_breaker()).get("tripped"):
            return cur
        state = {"tripped": True, "reason": str(reason), "tripped_at": utc_iso(self.clock()), "submission_id": submission_id}
        write_object(self.cb_path, state)
        if self.on_circuit_breaker:
            self.on_circuit_breaker(state)
        return state
    def inspect_platform_response(self, payload, *, submission_id: str | None = None) -> dict | None:
        if payload is None or (isinstance(payload, dict) and str(payload.get("error_code") or payload.get("code") or "").strip().lower() in LOCAL_DELIVERY_REJECTION_CODES):
            return None
        blob = " ".join(str(payload.get(k) or "") for k in ("error", "message", "detail", "status", "error_code", "stderr")) if isinstance(payload, dict) else str(payload)
        return self.trip_circuit_breaker(f"revocation_signal:{sig}", submission_id=submission_id) if (sig := detect_revocation_signal(blob)) else None
    def request(self, cid, action, *, account=None):
        if self.bridge is None and not self.fixture:
            raise PermissionError("platform submission is disabled for this run")
        if (cb := self.circuit_breaker()).get("tripped"):
            raise SubmitCircuitBreakerError(f"submit circuit breaker open: {cb.get('reason')}")
        if action not in ("mid", "final"):
            raise ValueError("submission kind must be 'mid' or 'final'")
        cid, now = identifier(str(cid)), self.clock()
        if now >= (self.research_end if action == "mid" else self.submission_end):
            raise PermissionError(f"{action} submission window closed")
        if (st := self.evals.status(cid).get("state")) not in ("ok", "scored"):
            raise ValueError(f"candidate {cid} is not evaluated cleanly (state={st})")
        sid = f"{action}-{cid}-{sha256(f'{cid}:{action}:{now}'.encode()).hexdigest()[:8]}"
        write_object(self.dir / f"{sid}.json", {"id": sid, "candidate": cid, "action": action, "phase": "queued", "requested_at": now, "account": account})
        return {"id": sid, "candidate": cid, "action": action, "phase": "queued"}
    def tick(self):
        with locked(self.private / ".submissions.lock"):
            for p in sorted(self.dir.glob("*.json")):
                if not isinstance(job := read_json_safe(p), dict) or job.get("phase") != "queued":
                    continue
                if self.circuit_breaker().get("tripped"):
                    write_object(p, {**job, "phase": "failed", "error": "submit_circuit_breaker_open"})
                    continue
                try:
                    if callable(self.fixture):
                        res = self.fixture(job["candidate"], job["action"])
                        job.update({"phase": res.get("phase", "scored"), "result": res, "public_score": res.get("score")})
                    elif self.fixture is True:
                        job.update({"phase": "scored", "result": {"phase": "scored", "score": 0.0, "fixture": True}, "public_score": 0.0})
                    elif self.bridge is not None:
                        row = self.evals.status(job["candidate"])
                        if hasattr(self.bridge, "enqueue"):
                            policy = getattr(self.bridge, "policy", None)
                            acct = job.get("account") or next(iter(self.account_order), getattr(policy, "selected_account", None))
                            role = getattr(policy, "accounts", {}).get(acct)
                            if (acct == self.locked_main_account or role == "main") and not self.allow_main_account_explicit_ack:
                                raise PermissionError("main_account_requires_explicit_ack")
                            res = self.bridge.enqueue(row.get("id") or job["candidate"], job["action"], row.get("identity"), row.get("test_pred"), account=acct)
                        else:
                            res = self.bridge.submit(job["candidate"], job["action"], row=row, account_order=self.account_order, allow_main_account_explicit_ack=self.allow_main_account_explicit_ack)
                        if isinstance(res, dict):
                            self.inspect_platform_response(res, submission_id=job["id"])
                            job.update({k: v for k, v in res.items() if k not in ("id", "candidate", "action")})
                        job["phase"] = job.get("phase") if job.get("phase") not in (None, "queued") else "submitted"
                    write_object(p, job)
                except Exception as exc:
                    self.inspect_platform_response(exc, submission_id=job["id"])
                    write_object(p, {**job, "phase": "failed", "error": str(exc)})
            if self.bridge is not None:
                try:
                    if hasattr(self.bridge, "tick"):
                        self.bridge.tick()
                    elif hasattr(self.bridge, "reconcile_only"):
                        self.bridge.reconcile_only()
                    elif hasattr(self.bridge, "reconcile"):
                        self.bridge.reconcile()
                except Exception as exc:
                    self.inspect_platform_response(exc)
            if self.on_terminal_result:
                seen, st, changed = read_json_safe(self.seen_path, {}) or {}, self.status(), False
                for r in [x for x in st.get("jobs", []) + st.get("items", []) if x.get("phase") in _TERM_PHASES]:
                    ev = {"id": r.get("id") or r.get("ref") or r.get("candidate"), "candidate": r.get("candidate"), "action": r.get("action"), "phase": r["phase"], "public_score": r.get("public_score"), "error": r.get("error")}
                    if (key := f"{ev['id']}:{ev['phase']}") not in seen:
                        seen[key], changed = utc_iso(self.clock()), True
                        self.on_terminal_result(ev)
                if changed:
                    write_object(self.seen_path, seen)
    def start(self) -> Thread:
        if not (self._thread and self._thread.is_alive()):
            self.stopped.clear()
            self._thread = Thread(target=lambda: [self._tick_safe() for _ in iter(lambda: self.stopped.wait(2.0), True)], daemon=True, name="gen2-submissions")
            self._thread.start()
        return self._thread
    def _tick_safe(self):
        with suppress(Exception):
            self.tick()
    def status(self) -> dict:
        jobs, items = [j for p in sorted(self.dir.glob("*.json")) if isinstance(j := read_json_safe(p), dict)], (self.bridge.submission_status().get("items", []) if self.bridge is not None else [])
        allow_test = getattr(self.bridge, "allow_test_account_final", False)
        final_allowed = bool(self.bridge and _eligible_finals(self, self.bridge, allow_test))
        return {"final_allowed": final_allowed, "enabled": self.bridge is not None or bool(self.fixture), "jobs": jobs, "items": items, "circuit_breaker": self.circuit_breaker(), "unattempted_mid_count": sum(1 for i in items if is_unattempted_mid(i))}
