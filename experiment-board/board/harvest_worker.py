"""Isolated Kaggle submission worker delegating to KaggleBridge + KaggleProcess."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict


def _ensure_execution_paths(host_src: str, builtin_src: str) -> Path:
    sib = str(Path(__file__).resolve().parents[2] / "rsi-system-agent" / "integrations" / "kaggle_delivery")
    ordered = list(dict.fromkeys(c for c in (host_src, sib, builtin_src) if c))
    if host_src == builtin_src and sib in ordered:
        ordered = [sib, *[c for c in ordered if c != sib]]
    chosen = next((Path(c).resolve() for c in ordered if (Path(c) / "rsi_ml").is_dir()), None)
    for p in ([str(chosen)] if chosen else ([host_src] if host_src else [])):
        if p not in sys.path:
            sys.path.insert(0, p)
    for r in ([chosen.parent.parent] if chosen else []) + [Path(builtin_src).resolve().parent.parent]:
        if (r / "integrations" / "gen2_ops" / "kaggle_bridge.py").is_file():
            for p in (str(r), str(r / "integrations")):
                if p not in sys.path:
                    sys.path.insert(0, p)
            break
    return chosen or Path(builtin_src).resolve()


def _step_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    item, settings = dict(payload["item"]), dict(payload.get("settings") or {})
    if (rr := str(Path(__file__).resolve().parent.parent)) not in sys.path:
        sys.path.insert(0, rr)
    from board.config import BUILTIN_KAGGLE_DELIVERY_SRC, BoardConfig
    from board.harvest import MainAccountPromotionError, bridge_item_id_for_job, project_bridge_item, validate_main_account_promotion

    cfg = BoardConfig.from_env()
    pri = cfg.kaggle_owner.strip().lower() or "zhitaoz"
    promo = dict(payload["promotion_meta"]) if isinstance(payload.get("promotion_meta"), dict) else dict(item)
    tgt = str(item.get("kaggle_owner") or settings.get("kaggle_owner") or "").strip().lower() or pri
    tpath = Path(promo["tree_path"]) if promo.get("tree_path") else (Path(settings["tree_path"]) if settings.get("tree_path") else None)
    op = str(payload.get("operation") or "step")

    def _guard(acct: str) -> None:
        if op != "release_pending_upload" and str(item.get("phase") or "") != "score_wait":
            validate_main_account_promotion(promo, target_account=acct, primary_account=pri, baseline_score=promo.get("primary_public", settings.get("baseline_score")), direction=promo.get("direction") or settings.get("direction"), tree_path=tpath, calibration_mode=bool(settings.get("calibration_mode")))

    if tgt == pri:
        _guard(tgt)
    dsrc = _ensure_execution_paths(str(payload.get("host_src") or "").strip() or BUILTIN_KAGGLE_DELIVERY_SRC, BUILTIN_KAGGLE_DELIVERY_SRC)
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        from integrations.ouroboros_ops._host import locked, read_object, write_object
        from integrations.ouroboros_ops.kaggle_account import KaggleProcess
        from integrations.ouroboros_ops.kaggle_bridge import KaggleBridge
        from rsi_ml import kaggle_pool as kp, mid_publisher as mp
        from rsi_ml.baseline_sources import host_kaggle_api

        srun = Path(str(payload["staging_run_dir"]))
        srun.mkdir(parents=True, exist_ok=True)
        outbox = Path(str(payload.get("outbox_dir") or (srun.parent / "kaggle-outbox")))
        acct_dir = Path(str(payload.get("account_state_dir") or ((cfg.gen2_state_dir or (Path.home() / ".local/state/gen2-host")) / "_kaggle-accounts")))
        comp, jid = str(settings.get("competition") or ""), str(payload.get("job_id") or item.get("run_item_id") or item.get("key") or "hv")
        bid = bridge_item_id_for_job(str(payload.get("bridge_item_id") or item.get("bridge_item_id") or jid))
        if tgt == pri:
            exp_ow, api = pri, mp._retry_net(host_kaggle_api)
        else:
            pool = kp.KaggleAccountPool(pp) if (pp := kp.resolve_pool_path(settings)) is not None else None
            acc = next((a for a in (pool.accounts if pool else ()) if tgt in (str(a.get("name") or "").strip().lower(), str(a.get("owner") or "").strip().lower())), None)
            exp_ow = str(acc.get("owner") or "").strip().lower() if acc else ""
            if not (pool and acc and exp_ow):
                raise MainAccountPromotionError(f"blocked_pool_account_unavailable: {tgt}")
            api = mp._retry_net(lambda: pool.get_api(acc["name"]))
        actual = str(getattr(api, "get_config_value", lambda *_: None)(getattr(api, "CONFIG_NAME_USER", "username")) or "").strip().lower()
        if actual != exp_ow:
            raise MainAccountPromotionError(f"blocked_account_mismatch: expected={exp_ow} actual={actual or 'missing'}")
        _guard(actual)
        is_ko, fname = bool(item.get("is_kernels_only")), str(settings.get("submission_filename") or "submission.csv")
        kind, ack = ("type_c" if is_ko else ("direct_zip" if fname.lower().endswith(".zip") else "csv")), (actual == pri)
        proc = KaggleProcess(sys.executable, dsrc, accounts_file=None, outbox=outbox, allowed_accounts={tgt, actual}, locked_main_account=pri, allow_main_account_explicit_ack=ack, api_factory=lambda _a: api, owner_map={tgt: actual, actual: actual})
        bridge = KaggleBridge.for_manual(outbox, proc, competition=comp, account=actual, role="main" if ack else "test", kind=kind, filename=fname, direction=str(settings.get("direction") or promo.get("direction") or "max"), account_state=acct_dir, reserve_final=int(settings.get("reserve_final") or 0), allow_main_account_explicit_ack=ack)
        ipath, init_ph = bridge.jobs / f"{bid}.json", str(item.get("initial_phase") or item.get("phase") or "submit_pending")

        def checked() -> Dict[str, Any]:
            r = read_object(ipath, "Kaggle outbox item")
            if (r["id"], r["action"], r["competition"], r["type"], r["account"], r["owner"]) != (bid, "manual", comp, kind, actual, actual):
                raise MainAccountPromotionError("blocked_bridge_item_mismatch")
            return r

        if op == "release_pending_upload":
            checked()
            return {"ok": True, "bridge_item_id": bid, "outbox_dir": str(outbox), "released": bridge.release_pending_upload(bid), "item": project_bridge_item(read_object(ipath, "Kaggle outbox item"), is_kernels_only=is_ko, initial_phase=init_ph), "stderr_tail": err_buf.getvalue()[-400:].strip() or None}
        if not ipath.is_file():
            art = str(item.get("bundle_dir") or "") if is_ko else str(item.get("submission_csv") or "")
            enq = bridge.enqueue_manual(item_id=bid, candidate_id=str(item.get("candidate") or item.get("candidate_id") or jid), account=actual, owner=actual, artifact_path=art, message=str(item.get("submit_message") or f"hv-{bid}"), filename=fname, kind=kind, allow_duplicate_retry=bool(item.get("retry")))
            if enq.get("id") and str(enq["id"]) != bid:
                bid, ipath = str(enq["id"]), bridge.jobs / f"{enq['id']}.json"
        ro, before = bool(payload.get("readonly", False)), checked()
        if ro:
            bridge.reconcile_only(item_id=bid) if (before.get("submit_attempted") or before.get("ref")) else bridge.tick(item_id=bid, readonly=True)
        else:
            bph = str(before.get("phase") or "")
            bridge.tick(item_id=bid, readonly=False)
            if bph == "queued" and read_object(ipath, "Kaggle outbox item").get("phase") in ("submit", "dataset_wait", "kernel_wait"):
                bridge.tick(item_id=bid, readonly=False)
        row = read_object(ipath, "Kaggle outbox item")
        if not ro and row.get("phase") == "submit" and not row.get("submit_attempted") and not row.get("ref") and row.get("blocked_reason") in ("submission_quota_or_final_reserve", "submissions_disabled"):
            with locked(ipath.with_suffix(".lock")):
                row = read_object(ipath, "Kaggle outbox item")
                if row.get("phase") == "submit" and not row.get("submit_attempted") and not row.get("ref"):
                    bridge._phase(row, "failed", failure="rejected_quota", failure_detail=str(row["blocked_reason"]))
                    write_object(ipath, row)
        return {"ok": True, "bridge_item_id": bid, "artifact_sha": row["artifact_sha"], "outbox_dir": str(outbox), "item": {**project_bridge_item(row, is_kernels_only=is_ko, initial_phase=init_ph), "kaggle_owner": actual}, "stderr_tail": err_buf.getvalue()[-400:].strip() or None}


def main() -> int:
    try:
        res = _step_job(json.loads(sys.stdin.read()))
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
    sys.stdout.write(json.dumps(res, ensure_ascii=False))
    sys.stdout.flush()
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
