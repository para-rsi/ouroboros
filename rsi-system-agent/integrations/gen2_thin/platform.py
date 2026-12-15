"""Queue submission intents while research continues and reconcile on GPU16."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from threading import Event, Thread
import time

from gen2_harness.contracts import local_path
from integrations.gen2_ops._host import identifier, locked, read_object, write_object
from integrations.gen2_ops.kaggle_account import KaggleProcess
from integrations.gen2_ops.kaggle_bridge import is_unattempted_mid

from ._errors import SubmitCircuitBreakerError
from .service import _has_authorized_final_account

REVOCATION_RE = re.compile(
    r"(?i)(submissions_disabled|account_suspended|submission_revoked|revoked|invalidated|"
    r"disqualified|banned|http[_\s-]*403|403\s+forbidden)"
)
LOCAL_DELIVERY_REJECTION_CODES = frozenset({
    "type_c_bundle_rejected",
    "type_c_staged_smoke_failed",
    "type_c_smoke_not_frozen",
    "direct_zip_delivery_rejected",
    "csv_schema_invalid",
    "delivery_rejected",
})


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_revocation_signal(text: str | None) -> str | None:
    if not text:
        return None
    m = REVOCATION_RE.search(str(text))
    if not m:
        return None
    return m.group(0).lower().replace(" ", "_")


def check_deployment_parity(binding):
    if binding.task.type in ("csv", "direct_zip"):
        return
    rules = binding.task.type_c
    parity = rules.get("deployment_parity_receipt")
    if parity not in dict(binding.lock.files):
        raise ValueError("Type C needs a frozen deployment parity receipt")
    binding.lock.verify()
    view = read_object(local_path(binding.root, parity), "Kaggle offline runtime receipt")
    keys = ("python", "accelerator", "accelerator_count", "submission_filename")
    if (not isinstance(rules.get("runtime"), dict) or any(key not in rules["runtime"] or
            view.get(key) != rules["runtime"][key] for key in keys)
            or view["submission_filename"] != binding.task.submission_filename
            or view.get("competition") != binding.task.competition or view.get("internet") is not False
            or view.get("verified") is not True or not view.get("kernel_ref")
            or type(view.get("kernel_version")) is not int or view["kernel_version"] < 1
            or not view.get("first_batch_ok")
            or view.get("sources") != rules.get("approved_sources") or not view.get("offline_wheels_verified")):
        raise ValueError("Type C parity receipt differs from the frozen target")
    for used, limit in (("peak_rss_gib", "memory_gib"), ("peak_disk_gib", "disk_gib"),
                        ("estimated_full_seconds", "wall_seconds")):
        measured, allowed = view.get(used), rules["runtime"].get(limit)
        if any(type(value) not in (int, float) or not isfinite(value) for value in (measured, allowed)):
            raise ValueError("Type C parity receipt is missing resource measurements")
        if not 0 < measured < allowed:
            raise ValueError("Type C runtime probe has no resource margin")
    if rules.get("require_gpu") and (type(view["accelerator_count"]) is not int or view["accelerator_count"] < 1):
        raise ValueError("Type C requires a verified GPU runtime")
    if view.get("working_output") != "/kaggle/working/" + binding.task.submission_filename:
        raise ValueError("Type C parity receipt uses the wrong output path")


def kaggle_platform(private, config, *, allow_main_account_explicit_ack=None, allowed_accounts=None,
                    asset_delivery=None):
    kwargs = dict(
        outbox=private / "kaggle-outbox",
        selection_evidence=config.get("selection_evidence"),
        asset_delivery=asset_delivery,
    )
    submit_timeout = config.get("submit_timeout_sec")
    if type(submit_timeout) in (int, float) and isfinite(submit_timeout) and submit_timeout > 0:
        kwargs["direct_zip_submit_timeout"] = float(submit_timeout)
    csv_timeout = config.get("csv_submit_timeout_sec")
    if type(csv_timeout) in (int, float) and isfinite(csv_timeout) and csv_timeout > 0:
        kwargs["csv_submit_timeout"] = float(csv_timeout)
    eff_allowed = allowed_accounts if allowed_accounts is not None else config.get("allowed_accounts")
    if eff_allowed is not None:
        kwargs["allowed_accounts"] = eff_allowed
    if config.get("locked_main_account"):
        kwargs["locked_main_account"] = str(config["locked_main_account"]).strip().lower()
    if allow_main_account_explicit_ack is not None:
        kwargs["allow_main_account_explicit_ack"] = bool(allow_main_account_explicit_ack)
    else:
        kwargs["allow_main_account_explicit_ack"] = bool(config.get("allow_main_account_explicit_ack", False))
    return KaggleProcess(config["platform_python"], config.get("research_host"), config["accounts_file"], **kwargs)


def _is_pending_outbox_item(item: dict) -> bool:
    phase = item.get("phase")
    if phase in ("scored", "failed"):
        return False
    if phase == "stalled_timeout":
        if (
            item.get("reconcile_phase") not in ("submit", "score_wait")
            and not item.get("ref")
            and not item.get("submit_attempted")
        ):
            return False
    return True


def has_pending_platform_work(submissions, bridge, *, action_filter: str | None = None) -> bool:
    """Inspect intents BEFORE outbox items (with one transition re-check) to eliminate dropped-intent races."""
    intents_before = submissions.status().get("jobs", []) if submissions is not None else []
    if any(
        row.get("phase") == "queued"
        and (action_filter is None or row.get("action") == action_filter)
        for row in intents_before
    ):
        return True
    items = bridge.submission_status().get("items", []) if bridge is not None else []
    if any(
        _is_pending_outbox_item(item)
        and (action_filter is None or item.get("action") == action_filter)
        for item in items
    ):
        return True
    if submissions is not None:
        intents_after = submissions.status().get("jobs", [])
        if any(
            row.get("phase") == "queued"
            and (action_filter is None or row.get("action") == action_filter)
            for row in intents_after
        ):
            return True
        before_phases = {row.get("id"): row.get("phase") for row in intents_before}
        if any(before_phases.get(row.get("id")) != row.get("phase") for row in intents_after):
            items_after = bridge.submission_status().get("items", []) if bridge is not None else []
            if any(
                _is_pending_outbox_item(item)
                and (action_filter is None or item.get("action") == action_filter)
                for item in items_after
            ):
                return True
    return False


def _selection_confirmation_summary(bridge, selected_account: str) -> dict:
    """Read PLATFORM_FINAL_CONFIRMATION.json honestly without ever fabricating confirmation."""
    conf_path = bridge.host / "PLATFORM_FINAL_CONFIRMATION.json"
    record = None
    if conf_path.is_file():
        try:
            doc = read_object(conf_path, "platform confirmation")
            for acct in doc.get("accounts", []):
                if isinstance(acct, dict) and acct.get("account") == selected_account:
                    record = acct
                    break
        except (OSError, ValueError):
            record = None
    confirmed_refs = list(record.get("confirmed_refs") or []) if isinstance(record, dict) else []
    unconfirmed_seats = list(record.get("unconfirmed_seats") or []) if isinstance(record, dict) else []
    status = str(record.get("status") or "unconfirmed") if isinstance(record, dict) else "unconfirmed"
    confirmed = (status == "confirmed" and bool(confirmed_refs) and not unconfirmed_seats)
    out = {
        "account": selected_account,
        "status": "confirmed" if confirmed else "unconfirmed",
        "confirmed": confirmed,
        "confirmed_refs": confirmed_refs,
        "unconfirmed_seats": unconfirmed_seats,
        "manual_selection_required": not confirmed,
    }
    if not confirmed:
        out["warning"] = (
            "manual_selection_required: Kaggle API ApiSubmission does not expose a final-selection field "
            "and no verified operator selection_evidence confirmed all seats; manually confirm final "
            "submission selection on Kaggle before the competition deadline."
        )
    return out


def closeout_platform(
    host,
    bridge,
    submissions,
    t0,
    task,
    *,
    final_slots: int,
    submission_end: float,
    allow_test_account_final: bool = False,
    mid_readback_budget_sec: float = 180.0,
    poll_interval: float = 10.0,
    clock=time.time,
    sleep=time.sleep,
    on_poll=None,
    stop_event=None,
    veto_candidate_ids=None,
    t0_verified_lb=None,
) -> tuple[dict, dict]:
    """Run bounded MID readback, freeze seal, optionally auto-enqueue authorized test-account FINAL, and wait."""
    from .runner import _candidate_artifact_sha256, select

    host.phase = "platform_followup"
    explicit_main_ack = (
        bool(getattr(submissions, "allow_main_account_explicit_ack", False))
        and bool(getattr(bridge, "allow_main_account_explicit_ack", False))
        if submissions is not None
        else bool(getattr(bridge, "allow_main_account_explicit_ack", False))
    )
    locked_main = str(getattr(submissions, "locked_main_account", "zhitaoz") or "zhitaoz").strip().lower()
    raw_order = list(getattr(submissions, "account_order", None) or ())
    if not raw_order:
        raw_order = [bridge.policy.selected_account]

    def _acct_role(acct: str) -> str | None:
        raw_role = bridge.policy.accounts.get(acct)
        if raw_role is None:
            return None
        return "main" if acct == locked_main else str(raw_role).strip().lower()

    # Never auto-fallback to main account (`zhitaoz`) unless explicitly present in account_order AND acknowledged.
    candidate_accounts = [
        acct for acct in dict.fromkeys(str(a).strip().lower() for a in raw_order if str(a).strip())
        if acct in bridge.policy.accounts
        and (_acct_role(acct) != "main" or explicit_main_ack)
    ]
    selected_account = candidate_accounts[0] if candidate_accounts else bridge.policy.selected_account
    account_role = bridge.policy.accounts.get(selected_account)

    def _stopping() -> bool:
        return stop_event is not None and stop_event.is_set()

    # Step 1: Bounded MID readback pass BEFORE freezing FINAL seal/eligibility.
    now = clock()
    remaining_for_mid = max(0.0, float(submission_end) - now)
    if remaining_for_mid > 360.0:
        mid_window = min(float(mid_readback_budget_sec), remaining_for_mid - 300.0)
    else:
        mid_window = min(float(mid_readback_budget_sec), remaining_for_mid * 0.5)
    mid_deadline = now + max(0.0, mid_window)
    while not _stopping() and clock() < mid_deadline:
        if on_poll is not None:
            on_poll()
        host.heartbeat()
        if not has_pending_platform_work(submissions, bridge, action_filter="mid"):
            break
        wait_s = min(float(poll_interval), max(0.0, mid_deadline - clock()))
        if wait_s > 0:
            if stop_event is not None:
                if stop_event.wait(wait_s):
                    break
            else:
                sleep(wait_s)

    # Step 2: Re-freeze local seal with any freshly scored MID Public LB scores.
    seal = select(
        host,
        t0,
        task,
        top_k=final_slots,
        veto_candidate_ids=veto_candidate_ids,
        t0_verified_lb=t0_verified_lb,
    )
    winner_id = seal["refs"][0] if seal.get("refs") else None
    is_t0_fallback = bool(seal.get("is_t0_fallback")) or (winner_id == t0.get("id"))
    beats_t0 = bool(seal.get("beats_t0")) and not is_t0_fallback
    if beats_t0 and t0.get("dev_score") is not None and seal.get("dev_score") is not None:
        beats_t0 = (host.direction * float(seal["dev_score"]) > host.direction * float(t0["dev_score"]))

    final_action = "skipped"
    final_enqueue_result = None
    final_error = None

    # Step 3: Authorized FINAL closeout (test accounts when allow_test_account_final; main accounts only with explicit ack).
    breaker = submissions.circuit_breaker() if submissions is not None and hasattr(submissions, "circuit_breaker") else {}
    eligible_final_accounts = [
        acct for acct in candidate_accounts
        if (
            (allow_test_account_final and _acct_role(acct) == "test")
            or (explicit_main_ack and _acct_role(acct) == "main")
        )
    ]
    if _stopping():
        final_action = "skipped_owner_stop_requested"
    elif is_t0_fallback or not beats_t0:
        final_action = "skipped_t0_fallback"
    elif not eligible_final_accounts:
        final_action = "skipped_approval_required"
    elif breaker.get("open") is True:
        final_action = "skipped_circuit_breaker_open"
        final_error = breaker.get("reason") or "submit_circuit_breaker_open"
    elif clock() >= submission_end:
        final_action = "skipped_submission_window_closed"
    else:
        winner_row = next((row for row in host.evals.rows() if row.get("id") == winner_id), None)
        if winner_row is None:
            final_action = "skipped_winner_row_missing"
        else:
            winner_sha = _candidate_artifact_sha256(host, winner_row)
            # Resolve effective final account dynamically: prefer existing active/submitted same-content attempt;
            # never re-upload an artifact that already failed after obtaining a platform ref;
            # retire any unattempted mid item before enqueuing final; else pick first ready eligible account.
            existing = None
            existing_failed = None
            staged_accounts = []
            effective_final_account = None
            if winner_sha:
                for acct in eligible_final_accounts:
                    hit = bridge.find_same_account_attempt(acct, winner_sha)
                    if hit is not None and is_unattempted_mid(hit):
                        if hit.get("type") == "type_c":
                            # Enqueue upgrades this same item only after seal and quota checks.
                            staged_accounts.append(acct)
                            continue
                        if hasattr(bridge, "retire_unattempted_mid"):
                            bridge.retire_unattempted_mid(hit["id"])
                        hit = bridge.find_same_account_attempt(acct, winner_sha)
                        if hit is not None and is_unattempted_mid(hit):
                            hit = None
                    if hit is not None:
                        existing = hit
                        effective_final_account = acct
                        break
                if existing is None and hasattr(bridge, "find_failed_attempt_with_ref"):
                    for acct in eligible_final_accounts:
                        failed_hit = bridge.find_failed_attempt_with_ref(acct, winner_sha)
                        if failed_hit is not None:
                            existing_failed = failed_hit
                            effective_final_account = acct
                            break
            if existing is not None and effective_final_account is not None:
                selected_account = effective_final_account
                account_role = bridge.policy.accounts.get(selected_account)
                final_action = "reused_existing_submission"
                final_enqueue_result = {
                    "status": "reused_existing",
                    "id": existing["id"],
                    "candidate_id": existing["candidate_id"],
                    "artifact_sha": existing["artifact_sha"],
                    "existing_action": existing["action"],
                    "phase": existing["phase"],
                    "ref": existing.get("ref"),
                    "reused_existing": True,
                }
            elif existing_failed is not None and effective_final_account is not None:
                selected_account = effective_final_account
                account_role = bridge.policy.accounts.get(selected_account)
                final_action = "skipped_existing_failed_submission"
                final_error = str(existing_failed.get("failure") or "existing_submission_failed")
                final_enqueue_result = {
                    "status": "skipped_existing_failed_submission",
                    "id": existing_failed["id"],
                    "reused_from_id": existing_failed["id"],
                    "candidate_id": existing_failed["candidate_id"],
                    "artifact_sha": existing_failed["artifact_sha"],
                    "existing_action": existing_failed["action"],
                    "phase": existing_failed["phase"],
                    "ref": existing_failed.get("ref"),
                    "failure": existing_failed.get("failure"),
                    "reused_existing": False,
                }
            else:
                skipped_final_accounts: list[dict] = []
                for acct in dict.fromkeys(staged_accounts + eligible_final_accounts):
                    if hasattr(bridge, "quota_status"):
                        try:
                            q = bridge.quota_status(acct)
                        except (ValueError, PermissionError, RuntimeError, OSError) as exc:
                            skipped_final_accounts.append({"account": acct, "reason": str(exc)[:160]})
                            continue
                        if not isinstance(q, dict) or q.get("submissions_disabled") is True:
                            skipped_final_accounts.append({"account": acct, "reason": "submissions_disabled"})
                            continue
                        if q.get("status") != "ready":
                            skipped_final_accounts.append({"account": acct, "reason": str(q.get("status") or "quota_unavailable")})
                            continue
                        rem = q.get("remaining_today")
                        if type(rem) is not int or rem <= 0:
                            skipped_final_accounts.append({"account": acct, "reason": f"daily_quota_exhausted(remaining={rem})"})
                            continue
                    effective_final_account = acct
                    break
                if effective_final_account is None:
                    final_action = "skipped_all_accounts_quota_exhausted"
                    final_error = "; ".join(f"{x['account']}:{x['reason']}" for x in skipped_final_accounts) or "no_ready_test_account"
                else:
                    selected_account = effective_final_account
                    account_role = bridge.policy.accounts.get(selected_account)
                    try:
                        try:
                            enq = bridge.enqueue(
                                winner_row["id"], "final", winner_row["identity"], winner_row.get("test_pred"),
                                account=selected_account,
                            )
                        except TypeError:
                            enq = bridge.enqueue(
                                winner_row["id"], "final", winner_row["identity"], winner_row.get("test_pred")
                            )
                        final_enqueue_result = enq
                        if enq.get("reused_existing"):
                            final_action = "reused_existing_submission"
                        elif enq.get("status") == "queued":
                            final_action = "enqueued_final"
                        elif enq.get("status") == "already_queued" and enq.get("phase") == "failed":
                            final_action = "existing_final_failed"
                            final_error = str(enq.get("failure") or "existing_final_failed")
                        elif enq.get("status") == "already_queued":
                            final_action = "already_queued_final"
                        else:
                            final_action = str(enq.get("status") or "enqueue_unknown")
                    except (PermissionError, ValueError, RuntimeError, OSError) as exc:
                        final_action = "enqueue_failed"
                        final_error = f"{type(exc).__name__}: {exc}"

    # Step 4: Followup wait loop (intents BEFORE outbox items) until all submissions settle or round cutoff.
    while not _stopping() and clock() < submission_end:
        if on_poll is not None:
            on_poll()
        host.heartbeat()
        if not has_pending_platform_work(submissions, bridge):
            break
        wait_s = min(float(poll_interval), max(0.0, float(submission_end) - clock()))
        if wait_s > 0:
            if stop_event is not None:
                if stop_event.wait(wait_s):
                    break
            else:
                sleep(wait_s)

    # Step 5: Re-freeze seal AFTER followup so all MID/FINAL Public LB scores are reflected.
    seal = select(
        host,
        t0,
        task,
        top_k=final_slots,
        veto_candidate_ids=veto_candidate_ids,
        t0_verified_lb=t0_verified_lb,
    )
    bridge.confirm_final()
    selection_confirmation = _selection_confirmation_summary(bridge, selected_account)
    all_items = bridge.submission_status().get("items", [])

    closeout = {
        "schema": "gen2-final-closeout-v1",
        "competition": bridge.task.competition,
        "account": selected_account,
        "account_role": account_role,
        "allow_test_account_final": bool(allow_test_account_final),
        "allow_main_account_explicit_ack": bool(explicit_main_ack),
        "winner_id": seal["refs"][0] if seal.get("refs") else None,
        "is_t0_fallback": bool(seal.get("is_t0_fallback")),
        "beats_t0": bool(seal.get("beats_t0")),
        "t0_dev_score": seal.get("t0_dev_score"),
        "winner_dev_score": seal.get("dev_score"),
        "winner_public_lb": seal.get("public_lb"),
        "seal_reason": seal.get("reason"),
        "final_action": final_action,
        "final_submit_enqueued": final_action == "enqueued_final",
        "t0_fallback_skipped_submit": final_action == "skipped_t0_fallback",
        "final_enqueue_result": final_enqueue_result,
        "final_error": final_error,
        "submissions": all_items,
        "selection_confirmation": selection_confirmation,
        "manual_selection_required": selection_confirmation["manual_selection_required"],
        "closed_at": clock(),
    }
    if selection_confirmation.get("warning"):
        closeout["selection_warning"] = selection_confirmation["warning"]

    delivery_doc = {
        "schema": "gen2-delivery-v1",
        "seal": seal,
        "closeout": closeout,
    }
    for target_dir in (host.private / "host", getattr(host, "run", None)):
        if target_dir is None:
            continue
        tpath = Path(target_dir)
        if tpath.is_dir():
            write_object(tpath / "SEAL.json", seal)
            write_object(tpath / "FINAL_CLOSEOUT.json", closeout)
            write_object(tpath / "DELIVERY.json", delivery_doc)

    host.phase = "sealed"
    host.heartbeat()
    return seal, closeout


class Submissions:
    def __init__(self, private, evals, research_end, submission_end, *, bridge=None, fixture=False, tree=None,
                 on_circuit_breaker=None, on_terminal_result=None, run_dir=None, platform_policy=None,
                 clock=time.time, account_order=None,
                 allow_main_account_explicit_ack=False, locked_main_account="zhitaoz"):
        self.private, self.evals, self.bridge, self.fixture, self.tree = private, evals, bridge, fixture, tree
        self.research_end, self.submission_end = research_end, submission_end
        self.on_circuit_breaker = on_circuit_breaker
        self.on_terminal_result = on_terminal_result
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.platform_policy = dict(platform_policy) if isinstance(platform_policy, dict) else None
        self.clock = clock
        self.allow_main_account_explicit_ack = bool(allow_main_account_explicit_ack)
        self.locked_main_account = str(locked_main_account or "zhitaoz").strip().lower()
        if account_order is not None:
            self.account_order = tuple(dict.fromkeys(str(a).strip().lower() for a in account_order if str(a).strip()))
        elif bridge is not None and hasattr(bridge, "policy") and getattr(bridge.policy, "selected_account", None):
            self.account_order = (str(bridge.policy.selected_account).lower(),)
        else:
            self.account_order = ()
        self.intents = private / "submit-intents"
        self.intents.mkdir(mode=0o700, exist_ok=True)
        self.breaker_path = private / "SUBMIT_CIRCUIT_BREAKER.json"
        self.notified_path = private / "PLATFORM_INBOX_NOTIFIED.json"
        self.stopped = Event()
        self.error = None
        if self.bridge is not None and getattr(self.bridge, "write_blocked", None) is None:
            self.bridge.write_blocked = lambda: self.circuit_breaker().get("open") is True

    def circuit_breaker(self) -> dict:
        if self.breaker_path.is_file():
            try:
                doc = read_object(self.breaker_path, "submit circuit breaker")
                if isinstance(doc, dict) and "open" in doc:
                    return doc
            except (OSError, ValueError):
                pass
        return {"open": False, "reason": None, "ts_utc": None, "submission_id": None}

    def trip_circuit_breaker(self, reason: str, *, submission_id: str | None = None) -> dict:
        with locked(self.breaker_path.with_suffix(".lock")):
            current = self.circuit_breaker()
            if current.get("open") is True:
                return current
            state = {
                "open": True,
                "reason": str(reason or "platform_revocation")[:240],
                "ts_utc": _utc_iso(self.clock()),
                "submission_id": str(submission_id) if submission_id is not None else None,
            }
            write_object(self.breaker_path, state)
        if self.on_circuit_breaker is not None:
            self.on_circuit_breaker(state)
        return state

    def inspect_platform_response(self, payload, *, submission_id: str | None = None) -> dict | None:
        """Inspect a platform exception or status dict for revocation/ban signals; trip breaker if detected."""
        candidates = []
        if isinstance(payload, BaseException):
            has_403 = getattr(payload, "http_status", None) == 403 or getattr(payload, "status", None) == 403
            if str(payload) in LOCAL_DELIVERY_REJECTION_CODES and not has_403:
                return None
            candidates.append(str(payload))
            if has_403:
                candidates.append("http_403")
        elif isinstance(payload, dict):
            has_explicit_flag = (
                payload.get("submissions_disabled") is True
                or payload.get("account_suspended") is True
                or payload.get("http_status") == 403
                or payload.get("status_code") == 403
            )
            if str(payload.get("failure") or "") in LOCAL_DELIVERY_REJECTION_CODES and not has_explicit_flag:
                return None
            for key in ("blocked_reason", "error", "failure", "status", "phase", "message", "detail"):
                val = payload.get(key)
                if val:
                    candidates.append(str(val))
            if payload.get("submissions_disabled") is True:
                candidates.append("submissions_disabled")
            if payload.get("account_suspended") is True:
                candidates.append("account_suspended")
            if payload.get("http_status") == 403 or payload.get("status_code") == 403:
                candidates.append("http_403")
            if submission_id is None:
                submission_id = payload.get("ref") or payload.get("id") or payload.get("platform_job_id")
        else:
            candidates.append(str(payload or ""))

        for text in candidates:
            hit = detect_revocation_signal(text)
            if hit:
                return self.trip_circuit_breaker(text[:240], submission_id=submission_id)
        return None

    def request(self, cid, action):
        breaker = self.circuit_breaker()
        if breaker.get("open") is True:
            raise SubmitCircuitBreakerError(
                breaker.get("reason") or "platform_revocation",
                submission_id=breaker.get("submission_id"),
            )
        if self.bridge is None and not self.fixture:
            raise PermissionError("this run has no platform submission destination")
        now = self.clock()
        if action not in ("mid", "final") or now >= self.submission_end or (
                action == "mid" and now >= self.research_end):
            raise ValueError("submission window closed")
        row = self.evals.status(cid)
        if row["state"] != "scored" or not row.get("delivery"):
            raise ValueError("submission requires accepted delivery checks")
        job = sha256(json.dumps([identifier(cid), action]).encode()).hexdigest()[:32]
        path = self.intents / f"{job}.json"
        with locked(path.with_suffix(".lock")):
            if not path.exists():
                write_object(path, dict(id=job, candidate_id=cid, action=action, phase="queued", created_at=now))
        return {"job_id": job, "state": "queued"}

    def tick(self):
        breaker = self.circuit_breaker()
        for path in self.intents.glob("*.json"):
            job = read_object(path, "platform intent")
            if job["phase"] != "queued":
                continue
            if breaker.get("open") is True:
                write_object(path, {**job, "phase": "failed", "failure": "submit_circuit_breaker_open"})
                continue
            if self.fixture:
                write_object(path, {**job, "phase": "accepted", "source": "local_fixture"})
                continue
            if self.clock() >= self.submission_end or (job["action"] == "mid" and self.clock() >= self.research_end):
                write_object(path, {**job, "phase": "failed", "failure": "submission_window_closed"})
                continue
            if job["action"] == "final" and not (self.bridge.host / "FINAL_SELECTION_RECEIPT.json").is_file():
                continue
            row = self.evals.status(job["candidate_id"])
            # Crash-recovery dedup: never re-send an intent on another account if an active/submitted outbox row already exists.
            existing_outbox = None
            if hasattr(self.bridge, "submission_status"):
                for item in (self.bridge.submission_status() or {}).get("items", []):
                    if (
                        item.get("candidate_id") == row["id"]
                        and item.get("action") == job["action"]
                        and item.get("phase") != "failed"
                        and not (
                            item.get("phase") == "stalled_timeout"
                            and not item.get("submit_attempted")
                            and not item.get("ref")
                        )
                    ):
                        existing_outbox = item
                        break
            if existing_outbox is not None:
                payload = {
                    **job,
                    "phase": "forwarded",
                    "platform_job_id": existing_outbox["id"],
                    "account": existing_outbox.get("account"),
                    "adopted_existing_outbox": True,
                }
                write_object(path, payload)
                continue

            if len(self.account_order) > 1:
                forwarded = False
                skipped_accounts: list[dict] = []
                reserve = (
                    getattr(getattr(self.bridge, "policy", None), "reserve_final", 1)
                    if job["action"] == "mid"
                    else 0
                )
                policy_accounts = getattr(getattr(self.bridge, "policy", None), "accounts", {}) or {}
                retryable_account_reasons = (
                    "quota",
                    "submissions_disabled",
                    "account_suspended",
                    "round_approval_required",
                    "daily_quota_exhausted",
                    "submission_quota_or_final_reserve",
                    "account_outside_policy",
                    "kaggle_account_not_allowed",
                )
                effective_main_ack = bool(
                    self.allow_main_account_explicit_ack
                    and getattr(self.bridge, "allow_main_account_explicit_ack", False)
                )
                for acct in self.account_order:
                    is_main_acct = (
                        acct == self.locked_main_account
                        or str(policy_accounts.get(acct) or "").lower() == "main"
                    )
                    if is_main_acct and not effective_main_ack:
                        skipped_accounts.append({"account": acct, "reason": "main_account_requires_explicit_ack"})
                        continue
                    if hasattr(self.bridge, "quota_status"):
                        try:
                            quota = self.bridge.quota_status(acct)
                        except (ValueError, PermissionError, RuntimeError, OSError) as exc:
                            skipped_accounts.append({"account": acct, "reason": str(exc)[:160]})
                            continue
                        if not isinstance(quota, dict) or quota.get("submissions_disabled") is True:
                            skipped_accounts.append({"account": acct, "reason": "submissions_disabled"})
                            continue
                        if quota.get("status") != "ready":
                            skipped_accounts.append({"account": acct, "reason": str(quota.get("status") or "quota_unavailable")})
                            continue
                        remaining_today = quota.get("remaining_today")
                        if type(remaining_today) is not int or remaining_today <= reserve:
                            skipped_accounts.append({
                                "account": acct,
                                "reason": f"daily_quota_exhausted(remaining={remaining_today},reserve={reserve})",
                            })
                            continue
                    try:
                        result = self.bridge.enqueue(
                            row["id"], job["action"], row["identity"], row["test_pred"], account=acct
                        )
                    except (ValueError, PermissionError, RuntimeError, OSError) as exc:
                        tripped = self.inspect_platform_response(exc, submission_id=job["id"])
                        if tripped:
                            write_object(path, {
                                **job,
                                "phase": "failed",
                                "failure": "submit_circuit_breaker_open",
                                "account": acct,
                                "account_fallback_attempts": skipped_accounts,
                            })
                            breaker = tripped
                            forwarded = True
                            break
                        exc_msg = str(exc).lower()
                        if any(tok in exc_msg for tok in retryable_account_reasons):
                            skipped_accounts.append({"account": acct, "reason": str(exc)[:160]})
                            continue
                        # Non-account-specific rejection (e.g. candidate/schema/window/ambiguous): do NOT re-send on next account!
                        write_object(path, {
                            **job,
                            "phase": "failed",
                            "failure": str(exc)[:160] or "candidate_not_eligible",
                            "account": acct,
                            "account_fallback_attempts": skipped_accounts,
                        })
                        forwarded = True
                        break
                    payload = {
                        **job,
                        "phase": "forwarded",
                        "platform_job_id": result["id"],
                        "account": acct,
                    }
                    if skipped_accounts:
                        payload["account_fallback_attempts"] = skipped_accounts
                    write_object(path, payload)
                    forwarded = True
                    break
                if not forwarded:
                    write_object(path, {
                        **job,
                        "phase": "failed",
                        "failure": "all_accounts_quota_exhausted_or_unavailable",
                        "account_fallback_attempts": skipped_accounts,
                    })
            else:
                acct = self.account_order[0] if self.account_order else (
                    str(getattr(getattr(self.bridge, "policy", None), "selected_account", "") or "").strip().lower() or None
                )
                policy_accounts = getattr(getattr(self.bridge, "policy", None), "accounts", {}) or {}
                is_main_acct = bool(
                    acct
                    and (
                        acct == self.locked_main_account
                        or str(policy_accounts.get(acct) or "").lower() == "main"
                    )
                )
                effective_main_ack = bool(
                    self.allow_main_account_explicit_ack
                    and getattr(self.bridge, "allow_main_account_explicit_ack", False)
                )
                if is_main_acct and not effective_main_ack:
                    write_object(path, {
                        **job,
                        "phase": "failed",
                        "failure": "main_account_requires_explicit_ack",
                        "account": acct,
                    })
                    continue
                try:
                    if acct:
                        try:
                            result = self.bridge.enqueue(
                                row["id"], job["action"], row["identity"], row["test_pred"], account=acct
                            )
                        except TypeError:
                            result = self.bridge.enqueue(row["id"], job["action"], row["identity"], row["test_pred"])
                    else:
                        result = self.bridge.enqueue(row["id"], job["action"], row["identity"], row["test_pred"])
                except (ValueError, PermissionError, RuntimeError) as exc:
                    tripped = self.inspect_platform_response(exc, submission_id=job["id"])
                    failure = "submit_circuit_breaker_open" if tripped else "candidate_not_eligible"
                    write_object(path, {**job, "phase": "failed", "failure": failure})
                    if tripped:
                        breaker = tripped
                else:
                    payload = {**job, "phase": "forwarded", "platform_job_id": result["id"]}
                    if acct:
                        payload["account"] = acct
                    write_object(path, payload)
        if self.bridge:
            breaker = self.circuit_breaker()
            readonly_tick = breaker.get("open") is True
            try:
                try:
                    self.bridge.tick(readonly=readonly_tick)
                except TypeError:
                    if not readonly_tick:
                        self.bridge.tick()
            except (OSError, ValueError, RuntimeError) as exc:
                self.inspect_platform_response(exc)
                raise
            for item in (self.bridge.submission_status() or {}).get("items", []):
                self.inspect_platform_response(item)
            if self.tree and Path(self.tree).name != "TREE_NEXT.md":
                from .board import write_late_scores
                write_late_scores(self.tree, self.private.name, self.bridge.public_results(), self.bridge.task.metric)
        self._notify_terminal_results()

    def _collect_terminal_events(self) -> list[dict]:
        """Collect all currently terminal submission events (never queued/preview/pending)."""
        events: list[dict] = []
        seen_sub_ids: set[str] = set()
        if self.bridge is not None and hasattr(self.bridge, "submission_status"):
            for item in (self.bridge.submission_status() or {}).get("items", []):
                if not isinstance(item, dict):
                    continue
                phase = str(item.get("phase") or "").strip().lower()
                if phase not in ("scored", "failed", "stalled_timeout"):
                    continue
                score = item.get("public_score")
                if phase == "scored" and (type(score) not in (int, float) or not isfinite(score)):
                    continue
                sub_id = str(item.get("id") or "")
                ref = str(item["ref"]) if item.get("ref") is not None and str(item["ref"]).strip() else None
                err = item.get("failure") or item.get("failure_detail") or item.get("blocked_reason")
                if not err and phase == "stalled_timeout":
                    rec_phase = item.get("reconcile_phase") or "score_wait"
                    err = f"stalled_timeout:{rec_phase}"
                if sub_id:
                    seen_sub_ids.add(sub_id)
                events.append({
                    "submission_id": sub_id or None,
                    "candidate_id": item.get("candidate_id"),
                    "ref": ref,
                    "account": item.get("account"),
                    "action": item.get("action"),
                    "phase": phase,
                    "status": phase,
                    "public_score": float(score) if (type(score) in (int, float) and isfinite(score)) else None,
                    "error_summary": str(err)[:240] if err else None,
                })
        for path in sorted(self.intents.glob("*.json")):
            try:
                job = read_object(path, "platform intent")
            except (OSError, ValueError):
                continue
            phase = str(job.get("phase") or "").strip().lower()
            if phase != "failed":
                continue
            pjid = str(job.get("platform_job_id") or "")
            if pjid and pjid in seen_sub_ids:
                continue
            sub_id = str(job.get("id") or "")
            err = job.get("failure") or "submission_failed"
            events.append({
                "submission_id": sub_id or None,
                "candidate_id": job.get("candidate_id"),
                "ref": None,
                "account": job.get("account"),
                "action": job.get("action"),
                "phase": "failed",
                "status": "failed",
                "public_score": None,
                "error_summary": str(err)[:240],
            })
        return events

    def _notify_terminal_results(self) -> int:
        """Idempotently push first-time terminal platform results via callback or inbox."""
        if self.on_terminal_result is None and self.run_dir is None:
            return 0
        events = self._collect_terminal_events()
        if not events:
            return 0
        sent = 0
        with locked(self.notified_path.with_suffix(".lock")):
            notified_keys: set[str] = set()
            if self.notified_path.is_file():
                try:
                    doc = read_object(self.notified_path, "platform inbox notified state")
                    raw_keys = doc.get("notified_keys")
                    if isinstance(raw_keys, list):
                        notified_keys = {str(k) for k in raw_keys}
                except (OSError, ValueError):
                    notified_keys = set()
            changed = False
            for ev in events:
                key_id = ev.get("ref") or ev.get("submission_id") or ev.get("candidate_id") or "unknown"
                dedup_key = f"platform:{key_id}:{ev['phase']}"
                if dedup_key in notified_keys:
                    continue
                payload = {**ev, "dedup_key": dedup_key}
                if self.on_terminal_result is not None:
                    self.on_terminal_result(payload)
                elif self.run_dir is not None:
                    from .inbox import append_note
                    parts = [
                        f"phase={ev['phase']}",
                        f"candidate_id={ev.get('candidate_id') or '-'}",
                        f"action={ev.get('action') or '-'}",
                        f"account={ev.get('account') or '-'}",
                    ]
                    if ev.get("ref"):
                        parts.append(f"ref={ev['ref']}")
                    if ev.get("public_score") is not None:
                        parts.append(f"public_score={ev['public_score']}")
                    if ev.get("error_summary"):
                        parts.append(f"error={ev['error_summary']}")
                    text = "平台提交终态：" + " | ".join(parts)
                    append_note(
                        self.run_dir,
                        text,
                        sender="platform",
                        kind="platform_result",
                        dedup_key=dedup_key,
                        now=self.clock(),
                    )
                notified_keys.add(dedup_key)
                changed = True
                sent += 1
            if changed:
                write_object(
                    self.notified_path,
                    {
                        "notified_keys": sorted(notified_keys),
                        "updated_at": round(float(self.clock()), 3),
                    },
                )
        return sent

    def start(self):
        def consume():
            while not self.stopped.is_set() and time.time() < self.submission_end:
                try:
                    self.tick()
                    self.error = None
                except (OSError, ValueError, RuntimeError):
                    self.error = "platform_consumer_error"
                self.stopped.wait(3 if self.fixture else 15)
        thread = Thread(target=consume, name="gen2-platform", daemon=True)
        thread.start()
        return thread

    def status(self):
        rows = [read_object(path, "platform intent") for path in self.intents.glob("*.json")]
        confirmations = []
        platform = {}
        if self.bridge:
            platform = {row["id"]: row for row in self.bridge.submission_status()["items"]}
            file = self.bridge.host / "PLATFORM_FINAL_CONFIRMATION.json"
            if file.is_file():
                confirmations = [{**row, "remediation_deadline": self.submission_end if row["unconfirmed_seats"] else None}
                                 for row in read_object(file, "platform confirmation")["accounts"]]
        confirmed = {ref for row in confirmations for ref in row["confirmed_refs"]}
        accepted = {"dataset_wait", "kernel_wait", "score_wait", "submitted", "accepted"}
        for row in rows:
            receipt = platform.get(row.get("platform_job_id"), {})
            if receipt:
                phase = receipt["phase"]
                if receipt.get("ref") in confirmed and row["action"] == "final":
                    phase = "confirmed_final"
                elif receipt.get("ref") and phase in accepted:
                    phase = "accepted"
                row.update(ref=receipt.get("ref"), stage=receipt["phase"], phase=phase,
                           public_score=receipt.get("public_score"), blocked_reason=receipt.get("blocked_reason"))
                if receipt.get("account"):
                    row["account"] = receipt["account"]
                for extra in (
                    "failure",
                    "failure_detail",
                    "last_poll_error",
                    "last_poll_error_detail",
                    "reconcile_phase",
                    "kernel_version",
                    "push_kernel_attempts",
                    "last_push_error",
                    "push_kernel_next_retry_at",
                    "create_dataset_attempts",
                    "last_create_dataset_error",
                    "create_dataset_next_retry_at",
                ):
                    if extra in receipt:
                        row[extra] = receipt[extra]
        if self.bridge and not confirmations and (seal := self.bridge.host / "FINAL_SELECTION_RECEIPT.json").is_file():
            confirmations = [{"account": self.bridge.policy.selected_account, "confirmed_refs": [],
                              "status": "unconfirmed", "remediation_deadline": self.submission_end,
                              "unconfirmed_seats": read_object(seal, "final seal")["refs"], "observations": []}]
        pol = self.platform_policy if isinstance(self.platform_policy, dict) else {}
        mid_allowed = (
            bool(pol["mid_allowed"])
            if "mid_allowed" in pol
            else bool(self.bridge is not None or self.fixture)
        )
        bridge_policy = getattr(self.bridge, "policy", None) if self.bridge is not None else None
        final_allowed = (
            bool(pol["final_allowed"])
            if "final_allowed" in pol
            else bool(
                self.bridge is not None
                and _has_authorized_final_account(
                    self.account_order,
                    getattr(bridge_policy, "accounts", None),
                    selected_account=getattr(bridge_policy, "selected_account", None),
                    allow_test_account_final=bool(getattr(self.bridge, "allow_test_account_final", False)),
                    allow_main_account_explicit_ack=bool(
                        self.allow_main_account_explicit_ack
                        and getattr(self.bridge, "allow_main_account_explicit_ack", False)
                    ),
                    locked_main_account=self.locked_main_account,
                )
            )
        )
        if pol.get("reserve_final") is not None:
            reserve_final = int(pol["reserve_final"])
        elif self.bridge is not None and getattr(self.bridge, "policy", None) is not None:
            reserve_final = int(getattr(self.bridge.policy, "reserve_final", 1))
        else:
            reserve_final = 1 if mid_allowed else 0
        type_c_preview_submits = (
            bool(pol["type_c_preview_submits"])
            if "type_c_preview_submits" in pol
            else bool(self.bridge is not None and getattr(getattr(self.bridge, "task", None), "type", None) == "type_c")
        )
        return {
            "jobs": rows,
            "mid_allowed": mid_allowed,
            "final_allowed": final_allowed,
            "account_order": list(self.account_order),
            "reserve_final": reserve_final,
            "research_end": self.research_end,
            "submission_end": self.submission_end,
            "type_c_preview_submits": type_c_preview_submits,
            "final_confirmation": confirmations,
            "consumer_error": self.error,
            "circuit_breaker": self.circuit_breaker(),
        }
