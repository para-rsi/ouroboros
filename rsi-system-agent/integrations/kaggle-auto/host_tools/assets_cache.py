"""Shared public-asset cache and download environment."""

import json
import os
from pathlib import Path
import time

from rsi_agent.host_tools.io import load

CACHE_INDEX = Path(os.environ.get('RSI_PUBLIC_ASSET_CACHE', str(Path.home() / '.cache/rsi/public-assets.json')))


def public_download_environment(kind):
    environment = os.environ.copy()
    proxy = environment.get('RSI_PUBLIC_PROXY')
    if proxy:
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            environment[key] = proxy
    return environment


def _retry_transient(fn, attempts=3, backoff=1.5):
    """Retry transient network/proxy resets (e.g., Errno 104, IncompleteRead, URLError) with bounded backoff."""
    import http.client
    import urllib.error
    last_err = None
    for idx in range(max(1, int(attempts))):
        try:
            return fn()
        except (ConnectionResetError, TimeoutError, http.client.IncompleteRead, urllib.error.URLError, OSError) as err:
            # Do not retry HTTP 4xx client errors (401/403/404)
            if isinstance(err, urllib.error.HTTPError) and 400 <= int(getattr(err, 'code', 0) or 0) < 500:
                raise
            last_err = err
            if idx + 1 >= attempts:
                raise
            time.sleep(backoff * (idx + 1))
    if last_err is not None:
        raise last_err


def _shared_asset_cache_root():
    raw = os.environ.get('RSI_SHARED_ASSET_CACHE', '').strip()
    if raw:
        return Path(raw)
    hf_raw = os.environ.get('RSI_HF_SHARED_CACHE', '').strip()
    if hf_raw:
        return Path(hf_raw) / 'public-assets'
    return None


def _record_cache_entry(cache_key, entry):
    try:
        CACHE_INDEX.parent.mkdir(parents=True, exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        if not isinstance(index, dict):
            index = {}
        index[cache_key] = entry
        tmp = CACHE_INDEX.with_suffix(f'.tmp.{os.getpid()}')
        tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(tmp, CACHE_INDEX)
    except OSError:
        pass
