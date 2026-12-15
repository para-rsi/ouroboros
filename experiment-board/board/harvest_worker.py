"""Isolated Kaggle submission worker executed under the host's Python 3.12 Kaggle SDK venv.

Advances one authorized manual Harvest job by delegating execution, write-ahead intent,
daily `_kaggle-accounts` locking/quota reservation, and reconciliation directly to the
shared `KaggleBridge` + `KaggleProcess` engine.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _ensure_execution_paths(host_src: str, builtin_src: str) -> Path:
    sibling_src = str(Path(__file__).resolve().parents[2] / "rsi-system-agent" / "integrations" / "kaggle_delivery")
    ordered = []
    for cand in (host_src, sibling_src, builtin_src):
        if cand and cand not in ordered:
            ordered.append(cand)
    # Prefer sibling worktree over hardcoded main-repo builtin when caller used the default builtin_src.
    if host_src == builtin_src and sibling_src in ordered:
        ordered = [sibling_src, *[c for c in ordered if c != sibling_src]]
    chosen: Optional[Path] = None
    for candidate_src in ordered:
        cpath = Path(candidate_src)
        if (cpath / "rsi_ml").is_dir():
            chosen = cpath.resolve()
            if str(chosen) not in sys.path:
                sys.path.insert(0, str(chosen))
            break
    else:
        if host_src and host_src not in sys.path:
            sys.path.insert(0, host_src)

    for repo_root in (*([chosen.parent.parent] if chosen is not None else []), Path(builtin_src).resolve().parent.parent):
        integ_dir = repo_root / "integrations"
        if (integ_dir / "gen2_ops" / "kaggle_bridge.py").is_file():
            for p in (str(repo_root), str(integ_dir)):
                if p not in sys.path:
                    sys.path.insert(0, p)
            break
    return chosen or Path(builtin_src).resolve()


def _build_legacy_seed(item: Dict[str, Any], now: float) -> Optional[Dict[str, Any]]:
    """Adopt a pre-unification active Harvest job into a Bridge item without resetting attempted writes."""
    phase = str(item.get("phase") or "")
    has_side_effect = bool(
        item.get("submit_attempted")
        or item.get("submission_ref")
        or item.get("kernel_push_attempted")
        or item.get("dataset_push_attempted")
        or phase in ("score_wait", "dataset_wait", "kernel_wait")
    )
    if not has_side_effect:
        return None
    if item.get("submission_ref"):
        bphase = "score_wait"
    elif phase == "submit_pending" or item.get("submit_attempted"):
        bphase = "submit"
    elif phase in ("kernel_push", "kernel_wait"):
        bphase = "kernel_wait"
    elif phase in ("dataset_push", "dataset_wait"):
        bphase = "dataset_wait"
    else:
        bphase = "queued"
    return {
        "legacy_adopted": True,
        "phase": bphase,
        "created_at": item.get("created_epoch") or now,
        "phase_started_at": now,
        "artifact_sha": item.get("artifact_fingerprint") or item.get("bundle_fingerprint"),
        "submit_attempted": now if item.get("submit_attempted") else None,
        "reconcile_pending": True if (item.get("submit_attempted") and not item.get("submission_ref")) else None,
        "ref": str(item["submission_ref"]) if item.get("submission_ref") else None,
        "dataset_ref": item.get("dataset"),
        "dataset_dir": item.get("upload_dir"),
        "dataset_id": item.get("dataset_id"),
        "dataset_confirmed": now if item.get("dataset_created") else None,
        "create_dataset_attempts": 1 if item.get("dataset_push_attempted") else None,
        "create_dataset_attempted": now if item.get("dataset_push_attempted") else None,
        "kernel_ref": item.get("kernel"),
        "kernel_dir": item.get("kernel_dir"),
        "kernel_version": item.get("kernel_version"),
        "kernel_id": item.get("kernel_id"),
        "push_kernel_attempts": 1 if item.get("kernel_push_attempted") else None,
        "push_kernel_attempted": now if item.get("kernel_push_attempted") else None,
    }


def _verify_legacy_stage(item, settings, owner, seed, original):
    """Replay the legacy local transformation in scratch, never in the live staging directory."""
    from board.harvest import stage_harvest_artifact
    from board.late_writeback import _bundle_fp_and_diff
    from gen2_harness.contracts import artifact_hash
    from rsi_ml.mid_delivery import _stage_dataset_and_kernel

    bundle = Path(item["bundle_dir"])
    fingerprint = item.get("artifact_fingerprint")
    if not fingerprint or not bundle.is_dir() or not item.get("run_item_id"):
        raise ValueError("missing frozen bundle identity")
    if item.get("kernel_push_attempted") or item["phase"] in ("kernel_wait", "submit_pending"):
        if not item.get("kernel_push_attempted") or not item.get("kernel_version"):
            raise ValueError("kernel push not confirmed")
    if item.get("dataset_push_attempted") and not item.get("dataset_created"):
        raise ValueError("dataset creation not confirmed")
    with tempfile.TemporaryDirectory() as tmp:
        if _bundle_fp_and_diff(bundle)["artifact_fingerprint"] != fingerprint:
            # A zipped submission was fingerprinted before extraction.
            archive = Path(original)
            if archive.suffix.lower() != ".zip" or _bundle_fp_and_diff(archive)["artifact_fingerprint"] != fingerprint:
                raise ValueError("bundle fingerprint mismatch")
            restored = stage_harvest_artifact(archive, is_kernels_only=True, staging_dir=Path(tmp))
            if artifact_hash(Path(restored["bundle_dir"])) != artifact_hash(bundle):
                raise ValueError("extracted bundle mismatch")
        _, kernel, dataset_ref, kernel_ref = _stage_dataset_and_kernel(dict(item), settings, tmp, owner)
        if kernel_ref != item.get("kernel") or dataset_ref != item.get("dataset"):
            raise ValueError("legacy staging reference mismatch")
        expected = artifact_hash(kernel)
        if not item.get("kernel_dir") or artifact_hash(Path(item["kernel_dir"])) != expected:
            raise ValueError("legacy staged kernel mismatch")
        seed["kernel_dir_sha"] = expected


def _retire_rejected_quota(bridge: Any, item_id: str, reason: str) -> Dict[str, Any]:
    from integrations.gen2_ops._host import locked, read_object, write_object

    path = bridge.jobs / f"{item_id}.json"
    with locked(path.with_suffix(".lock")):
        row = read_object(path, "Kaggle outbox item")
        if row.get("phase") == "submit" and not row.get("submit_attempted") and not row.get("ref"):
            bridge._phase(row, "failed", failure="rejected_quota", failure_detail=reason)
            write_object(path, row)
        return row


def _step_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    item, settings = dict(payload["item"]), dict(payload.get("settings") or {})
    rr = str(Path(__file__).resolve().parent.parent)
    if rr not in sys.path:
        sys.path.insert(0, rr)
    from board.config import BUILTIN_KAGGLE_DELIVERY_SRC, BoardConfig, _resolve_host_src_path
    from board.harvest import bridge_item_id_for_job, project_bridge_item
    from board.late_writeback import MainAccountPromotionError, validate_main_account_promotion

    cfg = BoardConfig.from_env()
    trusted_pri = cfg.kaggle_owner.strip().lower() or "zhitaoz"
    promo = dict(payload["promotion_meta"]) if isinstance(payload.get("promotion_meta"), dict) else dict(item)
    tgt = str(item.get("kaggle_owner") or settings.get("kaggle_owner") or "").strip().lower() or trusted_pri
    tpath = Path(promo["tree_path"]) if promo.get("tree_path") else (Path(settings["tree_path"]) if settings.get("tree_path") else None)
    operation = str(payload.get("operation") or "step")
    _guard = lambda acct: (
        operation != "release_pending_upload"
        and str(item.get("phase") or "") != "score_wait"
        and validate_main_account_promotion(
            promo,
            target_account=acct,
            primary_account=trusted_pri,
            baseline_score=promo.get("primary_public", settings.get("baseline_score")),
            direction=promo.get("direction") or settings.get("direction"),
            tree_path=tpath,
            calibration_mode=bool(settings.get("calibration_mode")),
        )
    )
    if tgt == trusted_pri:
        _guard(tgt)

    delivery_src = _ensure_execution_paths(_resolve_host_src_path(payload.get("host_src")), BUILTIN_KAGGLE_DELIVERY_SRC)

    captured_out, captured_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        from integrations.gen2_ops._host import read_object
        from integrations.gen2_ops.kaggle_account import KaggleProcess
        from integrations.gen2_ops.kaggle_bridge import KaggleBridge
        from rsi_ml import kaggle_pool as kp, mid_publisher as mp
        from rsi_ml.baseline_sources import host_kaggle_api

        staging_run_dir = Path(str(payload["staging_run_dir"]))
        staging_run_dir.mkdir(parents=True, exist_ok=True)
        outbox_dir = Path(str(payload.get("outbox_dir") or (staging_run_dir.parent / "kaggle-outbox")))
        default_acct_state = (cfg.gen2_state_dir or (Path.home() / ".local/state/gen2-host")) / "_kaggle-accounts"
        account_state_dir = Path(str(payload.get("account_state_dir") or default_acct_state))
        comp = str(settings.get("competition") or "")
        job_id = str(payload.get("job_id") or item.get("run_item_id") or item.get("key") or "hv")
        bridge_item_id = bridge_item_id_for_job(str(payload.get("bridge_item_id") or item.get("bridge_item_id") or job_id))

        if tgt == trusted_pri:
            expected_owner, api = trusted_pri, mp._retry_net(host_kaggle_api)
        elif (
            (pool := kp.KaggleAccountPool(pp) if (pp := kp.resolve_pool_path(settings)) is not None else None)
            and (acc := next((a for a in pool.accounts if tgt in (str(a.get("name") or "").strip().lower(), str(a.get("owner") or "").strip().lower())), None))
            and (expected_owner := str(acc.get("owner") or "").strip().lower())
        ):
            api = mp._retry_net(lambda: pool.get_api(acc["name"]))
        else:
            raise MainAccountPromotionError(f"blocked_pool_account_unavailable: {tgt}")

        actual_owner = str(getattr(api, "get_config_value", lambda *_: None)(getattr(api, "CONFIG_NAME_USER", "username")) or "").strip().lower()
        if actual_owner != expected_owner:
            raise MainAccountPromotionError(f"blocked_account_mismatch: expected={expected_owner} actual={actual_owner or 'missing'}")
        _guard(actual_owner)

        is_kernels_only = bool(item.get("is_kernels_only"))
        filename = str(settings.get("submission_filename") or "submission.csv")
        kind = "type_c" if is_kernels_only else ("direct_zip" if filename.lower().endswith(".zip") else "csv")
        role = "main" if actual_owner == trusted_pri else "test"
        allow_main_ack = (actual_owner == trusted_pri)

        process = KaggleProcess(
            sys.executable,
            delivery_src,
            accounts_file=None,
            outbox=outbox_dir,
            allowed_accounts={tgt, actual_owner},
            locked_main_account=trusted_pri,
            allow_main_account_explicit_ack=allow_main_ack,
            api_factory=lambda _acct: api,
            owner_map={tgt: actual_owner, actual_owner: actual_owner},
        )
        bridge = KaggleBridge.for_manual(
            outbox_dir,
            process,
            competition=comp,
            account=actual_owner,
            role=role,
            kind=kind,
            filename=filename,
            direction=str(settings.get("direction") or promo.get("direction") or "max"),
            account_state=account_state_dir,
            reserve_final=int(settings.get("reserve_final") or 0),
            allow_main_account_explicit_ack=allow_main_ack,
        )

        def checked_item():
            row = read_object(item_path, "Kaggle outbox item")
            if (row["id"] != bridge_item_id or row["action"] != "manual" or row["competition"] != comp
                    or row["type"] != kind or row["account"] != actual_owner or row["owner"] != actual_owner):
                raise MainAccountPromotionError("blocked_bridge_item_mismatch")
            return row

        item_path = bridge.jobs / f"{bridge_item_id}.json"
        if operation == "release_pending_upload":
            checked_item()
            released = bridge.release_pending_upload(bridge_item_id)
            row = read_object(item_path, "Kaggle outbox item")
            projected = project_bridge_item(
                row,
                is_kernels_only=is_kernels_only,
                initial_phase=str(item.get("initial_phase") or item.get("phase") or "submit_pending"),
            )
            return {
                "ok": True,
                "bridge_item_id": bridge_item_id,
                "outbox_dir": str(outbox_dir),
                "released": released,
                "item": projected,
                "stderr_tail": captured_err.getvalue()[-400:].strip() or None,
            }

        if not item_path.is_file():
            artifact_path = str(item.get("bundle_dir") or "") if is_kernels_only else str(item.get("submission_csv") or "")
            try:
                if is_kernels_only:
                    # The old worker checkpointed writes ahead of jobs.json.
                    journal = staging_run_dir / "control" / "HARVEST_INTENT.json"
                    if journal.is_file():
                        intent = read_object(journal, "legacy Harvest intent")
                        if (intent.get("schema") != "harvest-intent-v1" or intent.get("job_id") != job_id
                                or intent.get("competition") != comp or intent.get("kaggle_owner") != actual_owner):
                            raise ValueError("legacy Harvest intent mismatch")
                        for field in ("dataset_push_attempted", "kernel_push_attempted", "submit_attempted",
                                      "submit_message", "submission_ref"):
                            if intent.get(field):
                                item[field] = intent[field]
                seed_state = _build_legacy_seed(item, time.time())
                if is_kernels_only and seed_state and not (seed_state["submit_attempted"] or seed_state["ref"]):
                    _verify_legacy_stage(item, settings, actual_owner, seed_state, promo.get("artifact_path"))
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                return {"ok": False, "manual_review_required": True, "error": f"legacy_stage_manual_review_required: {exc}"}
            submit_msg = str(item.get("submit_message") or f"hv-{bridge_item_id}")
            enq = bridge.enqueue_manual(
                item_id=bridge_item_id,
                candidate_id=str(item.get("candidate") or item.get("candidate_id") or job_id),
                account=actual_owner,
                owner=actual_owner,
                artifact_path=artifact_path,
                message=submit_msg,
                filename=filename,
                kind=kind,
                seed_state=seed_state,
                allow_duplicate_retry=bool(item.get("retry")),
            )
            if enq.get("id") and str(enq["id"]) != bridge_item_id:
                bridge_item_id = str(enq["id"])
                item_path = bridge.jobs / f"{bridge_item_id}.json"

        readonly = bool(payload.get("readonly", False))
        before_row = checked_item()
        if readonly:
            if before_row.get("submit_attempted") or before_row.get("ref"):
                bridge.reconcile_only(item_id=bridge_item_id)
            else:
                bridge.tick(item_id=bridge_item_id, readonly=True)
        else:
            before_phase = str(before_row.get("phase") or "")
            bridge.tick(item_id=bridge_item_id, readonly=False)
            after_first = read_object(item_path, "Kaggle outbox item")
            if before_phase == "queued" and after_first.get("phase") in ("submit", "dataset_wait", "kernel_wait"):
                bridge.tick(item_id=bridge_item_id, readonly=False)

        row = read_object(item_path, "Kaggle outbox item")
        if (
            not readonly
            and row.get("phase") == "submit"
            and not row.get("submit_attempted")
            and not row.get("ref")
            and row.get("blocked_reason") in ("submission_quota_or_final_reserve", "submissions_disabled")
        ):
            row = _retire_rejected_quota(bridge, bridge_item_id, str(row["blocked_reason"]))

        projected = project_bridge_item(
            row,
            is_kernels_only=is_kernels_only,
            initial_phase=str(item.get("initial_phase") or item.get("phase") or "submit_pending"),
        )
        projected["kaggle_owner"] = actual_owner
        return {
            "ok": True,
            "bridge_item_id": bridge_item_id,
            "artifact_sha": row["artifact_sha"],
            "outbox_dir": str(outbox_dir),
            "item": projected,
            "stderr_tail": captured_err.getvalue()[-400:].strip() or None,
        }


def main() -> int:
    try:
        result = _step_job(json.loads(sys.stdin.read()))
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
