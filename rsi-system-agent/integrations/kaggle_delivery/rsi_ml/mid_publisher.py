"""Mid-submission state machine, privacy guard, and submission reconciliation."""
import time
from pathlib import Path
from rsi_ml import kaggle_pool
from rsi_ml.io import _exc_http_status, _extract_http_body, _field, _is_http_429, _is_transient_net_error, _iter_exc_chain, _net_retry_delays, _norm_state, _retry_net, format_api_error, save
from rsi_ml.mid_delivery import _check_kernel_source_size, _run_local_check, _slugify, _stage_dataset_and_kernel, _unique_slug
from rsi_ml.mid_quota import _live_remaining_before_submit, _owner_for_api, resolve_mid_quota
NON_QUOTA_PHASES, TERMINAL_PHASES = {"rejected_quota", "deduped_existing", "dedup_wait"}, {"scored", "failed", "rejected_quota", "deduped_existing", "stalled_timeout"}
_DEFAULT_MAX_SCORE_WAIT_SECONDS, _PermanentMidError = 5400.0, type("_PermanentMidError", (RuntimeError,), {})
_mid_submit_message = lambda item: f"rsi-mid:{item.get('run_item_id') or item.get('candidate') or item.get('key') or 'mid'}"
def _fetch_owner_kernel_metadata(api, kernel_ref):
    owner, _, slug = str(kernel_ref or "").partition("/")
    if not owner or not slug:
        raise _PermanentMidError(f"Invalid kernel ref: {kernel_ref!r}")
    if hasattr(api, "build_kaggle_client"):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        with api.build_kaggle_client() as client:
            req = ApiGetKernelRequest()
            req.user_name, req.kernel_slug = owner, slug
            return getattr(client.kernels.kernels_api_client.get_kernel(req), "metadata", None)
    if hasattr(api, "kernels_list"):
        return next((r for r in (api.kernels_list(mine=True, search=slug, page_size=20) or []) if str(_field(r, "ref", "slug", default="") or "").strip().lower() == f"{owner}/{slug}".lower()), None)
    raise _PermanentMidError("Kaggle API client lacks read-only kernel metadata query")
def _verify_owner_kernel_private(api, kernel_ref, expected_version):
    if (meta := _retry_net(lambda: _fetch_owner_kernel_metadata(api, kernel_ref))) is None:
        raise _PermanentMidError(f"metadata not found for {kernel_ref}")
    if not (rr := str(_field(meta, "ref", "slug", default="") or "").strip()) or rr.lower() != str(kernel_ref).strip().lower():
        raise _PermanentMidError(f"ref mismatch ({rr!r} != {kernel_ref!r})")
    rv = _field(meta, "currentVersionNumber", "current_version_number", "versionNumber", "version_number")
    if rv is None or isinstance(rv, bool) or int(rv) <= 0 or int(rv) != int(expected_version):
        raise _PermanentMidError(f"version mismatch ({rv!r} != {expected_version})")
    rp = (meta.get("isPrivate") if "isPrivate" in meta else meta.get("is_private")) if isinstance(meta, dict) else (getattr(meta, "_is_private") if hasattr(meta, "_is_private") else _field(meta, "isPrivate", "is_private"))
    if rp is not True:
        raise _PermanentMidError(f"kernel {kernel_ref} isPrivate={rp!r}")
def _reconcile_submission_ref(api, competition, *, ref=None, message=None, subs=None):
    for s in (subs if subs is not None else (_retry_net(api.competition_submissions, competition) or [])):
        sref, smsg = str(_field(s, "ref", "id", default="") or ""), str(_field(s, "description", "message", default="") or "")
        if (ref and sref == str(ref)) or (message and smsg == str(message)):
            return {"ref": sref, "status": str(_field(s, "status", default="") or "").lower(), "public_score": _field(s, "public_score", "publicScore"), "error_description": _field(s, "error_description", "errorDescription"), "description": smsg}
    return None
_mark_score_wait_timeout = lambda item, reason="score_wait_timeout": item.update(phase="stalled_timeout", error=reason) or item
def _advance_item(item, settings, run_dir, ledger, api, *, now_ts=None):
    now, comp, phase, req = (time.time() if now_ts is None else float(now_ts)), str(settings.get("competition") or ledger.get("competition") or ""), str(item.get("phase") or "queued"), item.get("request") or {}
    if phase in TERMINAL_PHASES:
        return item
    if phase == "queued":
        item["phase"] = _run_local_check(item, settings, run_dir)
    elif phase == "kernel_push":
        _, kdir, dref, kref = _stage_dataset_and_kernel(item, settings, run_dir, _owner_for_api(api) or "owner")
        pushed = _retry_net(api.kernels_push, str(kdir))
        item.update(kernel_dir=str(kdir), kernel_ref=kref, kernel=kref, dataset=dref, kernel_version=_field(pushed, "versionNumber", "version_number", default=1), phase="kernel_wait")
    elif phase == "kernel_wait":
        kref = item.get("kernel_ref") or item.get("kernel")
        st = _retry_net(api.kernels_status, kref)
        sn = _norm_state(_field(st, "status", default=""))
        if sn == "complete":
            try:
                _verify_owner_kernel_private(api, kref, item.get("kernel_version", 1))
                item["phase"] = "submit_pending"
            except _PermanentMidError as exc:
                item.update(phase="failed", error=str(exc))
        elif sn == "error":
            item.update(phase="failed", error=str(_field(st, "failure_message", "failureMessage", default=sn)))
    elif phase == "submit_pending":
        msg = item["submit_message"] = item.get("submit_message") or _mid_submit_message(item)
        try:
            if item.get("is_kernels_only"):
                kref = item.get("kernel_ref") or item.get("kernel")
                _verify_owner_kernel_private(api, kref, item.get("kernel_version", 1))
                res = api.competition_submit_code(item.get("submission_filename") or req.get("submission_filename", "submission.csv"), msg, comp, kref, item.get("kernel_version", 1))
            else:
                res = api.competition_submit(str(req.get("submission_path") or req.get("submission_csv") or req.get("file") or Path(item.get("workspace", ".")) / "submission.csv"), msg, comp)
            item.update(submission_ref=str(_field(res, "ref", "id", default="") or "") or None, phase="score_wait", submitted_at=now, quota_consumed=True)
        except Exception as exc:
            if _is_transient_net_error(exc):
                rec = _reconcile_submission_ref(api, comp, message=msg)
                item.update(submission_ref=rec["ref"] if rec else item.get("submission_ref"), phase="score_wait", submitted_at=now, submit_uncertain=True, quota_consumed=True)
            else:
                item.update(phase="failed", error=format_api_error(exc))
    elif phase in ("submitted", "score_wait"):
        if (rec := _reconcile_submission_ref(api, comp, ref=item.get("submission_ref"), message=item.get("submit_message"))):
            item["submission_ref"] = rec["ref"]
            if (sn := _norm_state(rec["status"])) == "complete":
                return item.update(phase="scored", public_score=rec["public_score"]) or item
            if sn == "error":
                return item.update(phase="failed", error=rec.get("error_description") or rec["status"]) or item
        if now - float(item.get("score_wait_started_epoch") or item.get("submitted_at") or now) >= (max_w := float(settings.get("max_score_wait_seconds") or _DEFAULT_MAX_SCORE_WAIT_SECONDS)):
            return _mark_score_wait_timeout(item, f"score_wait exceeded {int(max_w)}s")
    return item
