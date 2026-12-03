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
    host_src = str(payload.get("host_src") or "").strip()
    if host_src and host_src not in sys.path:
        sys.path.insert(0, host_src)

    # Redirect noisy Kaggle SDK stdout/stderr warnings during execution so stdout stays pure JSON.
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        from rsi_ml import mid_publisher as mp
        from rsi_ml.baseline_sources import host_kaggle_api

        item = dict(payload["item"])
        settings = dict(payload.get("settings") or {})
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
        if not item.get("kaggle_owner"):
            item["kaggle_owner"] = str(settings.get("kaggle_owner") or "zhitaoz")

        api = mp._retry_net(host_kaggle_api)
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
