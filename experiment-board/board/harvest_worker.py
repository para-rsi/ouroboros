"""Isolated Kaggle submission worker executed under the host's Python 3.12 Kaggle SDK venv.

Reads a single JSON job specification on stdin, advances it one step using the
existing `rsi_ml.mid_publisher` bridge (supporting both direct CSV/ZIP file
submissions and Type C Kernels-only dataset->kernel->submit->score pipelines)
against the primary host Kaggle account (`zhitaoz`), and writes the updated
JSON state to stdout. Never prints secrets or modifies experiment `run/` dirs.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict


def _step_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    item, settings, rr = dict(payload["item"]), dict(payload.get("settings") or {}), str(Path(__file__).resolve().parent.parent); (sys.path.insert(0, rr) if rr not in sys.path else None); from board.config import BUILTIN_KAGGLE_DELIVERY_SRC, BoardConfig, _resolve_host_src_path; from board.late_writeback import MainAccountPromotionError, validate_main_account_promotion
    trusted_pri, promo = (BoardConfig.from_env().kaggle_owner.strip().lower() or "zhitaoz"), (dict(payload["promotion_meta"]) if isinstance(payload.get("promotion_meta"), dict) else dict(item)); tgt, tpath = (str(item.get("kaggle_owner") or settings.get("kaggle_owner") or "").strip().lower() or trusted_pri), (Path(promo["tree_path"]) if promo.get("tree_path") else (Path(settings["tree_path"]) if settings.get("tree_path") else None))
    _guard = lambda acct: (str(item.get("phase") or "") != "score_wait") and validate_main_account_promotion(promo, target_account=acct, primary_account=trusted_pri, baseline_score=promo.get("primary_public", settings.get("baseline_score")), direction=promo.get("direction") or settings.get("direction"), tree_path=tpath, calibration_mode=bool(settings.get("calibration_mode"))); (tgt == trusted_pri and _guard(tgt))
    host_src = _resolve_host_src_path(payload.get("host_src"))
    candidates = (host_src,) if host_src == BUILTIN_KAGGLE_DELIVERY_SRC else (host_src, BUILTIN_KAGGLE_DELIVERY_SRC)
    for candidate_src in candidates:
        if (Path(candidate_src) / "rsi_ml").is_dir():
            if candidate_src not in sys.path:
                sys.path.insert(0, candidate_src)
            break
    else:
        if host_src and host_src not in sys.path:
            sys.path.insert(0, host_src)

    # Redirect noisy Kaggle SDK stdout/stderr warnings during execution so stdout stays pure JSON.
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        from rsi_ml import kaggle_pool as kp, mid_publisher as mp
        from rsi_ml.baseline_sources import host_kaggle_api
        staging_run_dir = Path(str(payload["staging_run_dir"]))
        staging_run_dir.mkdir(parents=True, exist_ok=True)

        ledger: Dict[str, Any] = {
            "competition": settings.get("competition"),
            "is_kernels_only": bool(item.get("is_kernels_only")),
            "quota": {"reserve_final": 0},
            "items": {item["key"]: item},
        }
        # Explicit user-triggered primary harvest: allow using the last available daily slot.
        item["account_reserve_final"] = 0
        if tgt == trusted_pri: expected_owner, api = trusted_pri, mp._retry_net(host_kaggle_api)
        elif (pool := kp.KaggleAccountPool(pp) if (pp := kp.resolve_pool_path(settings)) is not None else None) and (acc := next((a for a in pool.accounts if tgt in (str(a.get("name") or "").strip().lower(), str(a.get("owner") or "").strip().lower())), None)) and (expected_owner := str(acc.get("owner") or "").strip().lower()): api = mp._retry_net(lambda: pool.get_api(acc["name"]))
        else: raise MainAccountPromotionError(f"blocked_pool_account_unavailable: {tgt}")
        if (actual_owner := str(getattr(api, "get_config_value", lambda *_: None)(getattr(api, "CONFIG_NAME_USER", "username")) or "").strip().lower()) != expected_owner and str(item.get("phase") or "") != "score_wait": raise MainAccountPromotionError(f"blocked_account_mismatch: expected={expected_owner} actual={actual_owner or 'missing'}")
        _guard(actual_owner or expected_owner); item["kaggle_owner"] = actual_owner or expected_owner
        updated = mp._advance_item(
            item,
            settings,
            staging_run_dir,
            ledger,
            api,
            delivery_validator=None,
            deadline_epoch=None,
            pool=None,
        )
        return {
            "ok": True,
            "item": updated,
            "stderr_tail": captured_err.getvalue()[-400:].strip() or None,
        }


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw)
        result = _step_job(payload)
    except Exception as exc:
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:400],
        }
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
