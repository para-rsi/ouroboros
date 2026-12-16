"""Read-only Pi Google AI Ultra 7-day auth status service for 24020 board.

Directly reuses `PiUltraAuthTracker` from `rsi-system-agent/integrations/ouroboros_core/advisor.py`
so Host advisor and 24020 board share one single state machine, 15s probe timeout,
unrounded 7-day hard expiry rule, inference-alert preservation, and transient probe-error semantics.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple
import urllib.parse

_RSA_ROOT = Path(__file__).resolve().parents[2] / "rsi-system-agent"
if _RSA_ROOT.is_dir() and str(_RSA_ROOT) not in sys.path:
    sys.path.append(str(_RSA_ROOT))

from integrations.ouroboros_core.advisor import (  # noqa: E402
    DEFAULT_ADVISOR_PROXY_URL as DEFAULT_PROXY_URL,
    DEFAULT_PI_ULTRA_STATE_PATH,
    DEFAULT_PROBE_TIMEOUT_SEC,
    DEFAULT_STATUS_CACHE_TTL_SEC as DEFAULT_TTL_SEC,
    PI_ULTRA_PROVIDER,
    PI_ULTRA_WARN_AFTER_DAYS as WARN_AFTER_DAYS,
    PI_ULTRA_WINDOW_DAYS as WINDOW_DAYS,
    PiUltraAuthTracker,
    extract_dpop_public_fingerprint,
    resolve_pi_auth_path as resolve_auth_path,
    resolve_pi_bin,
)

DEFAULT_PI_RUNTIME_DIR = Path("/mnt/zt/disk4/runtimes/pi-1.10.0")
DEFAULT_PI_AUTH_PATH = Path("~/.pi/agent/auth.json")


def resolve_proxy_url(proxy_url: Optional[str] = None) -> str:
    raw = str(proxy_url if proxy_url is not None else (os.environ.get("RSI_ADVISOR_PROXY_URL") or DEFAULT_PROXY_URL)).strip()
    p = urllib.parse.urlsplit(raw)
    if p.scheme not in ("http", "https") or not p.hostname or p.port is None or p.port in (17890, 17910):
        return DEFAULT_PROXY_URL
    return f"{p.scheme}://{p.hostname}:{p.port}"


class PiUltraStatusService(PiUltraAuthTracker):
    """24020 board wrapper over the unified `PiUltraAuthTracker` (15s timeout, singleflight, 60s TTL)."""

    def __init__(
        self,
        *,
        auth_path: Optional[Path | str] = None,
        state_path: Optional[Path | str] = None,
        pi_bin: Optional[Path | str] = None,
        proxy_url: Optional[str] = None,
        ttl_sec: float = DEFAULT_TTL_SEC,
        timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
        probe_fn: Optional[Callable[[], Tuple[int, Dict[str, Any]]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(
            auth_path=auth_path,
            state_path=state_path,
            pi_bin=pi_bin,
            proxy_url=resolve_proxy_url(proxy_url),
            ttl_sec=ttl_sec,
            timeout_sec=timeout_sec,
            probe_fn=probe_fn,
            clock=clock,
        )
