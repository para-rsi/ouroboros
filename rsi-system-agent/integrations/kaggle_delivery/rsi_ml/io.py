"""Minimal JSON I/O, API error formatting, and transient retry helpers."""
from contextlib import suppress
import json, os, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
_TRANSIENT = ("ssl", "eof occurred", "unexpected_eof", "bad record mac", "connection reset", "broken pipe", "remote end closed", "remotedisconnected", "protocolerror", "connection aborted", "connection refused", "timed out", "timeout", "temporarily unavailable", "try again", "name resolution", "getaddrinfo", "max retries exceeded", "502", "503", "504", "429", "too many requests")
_HTTP_429 = ("429", "too many requests", "rate limit", "ratelimit")
encode = lambda v: str(v) if isinstance(v, Path) else (v.isoformat() if isinstance(v, datetime) else ({k: encode(x) for k, x in v.items()} if isinstance(v, dict) else ([encode(x) for x in v] if isinstance(v, (list, tuple)) else v)))
utc_day_str = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d")
_field = lambda obj, *names, default=None: next((v for n in names if (v := obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)) is not None), default)
_pos_int = lambda obj, *names: next((int(v) for n in names if isinstance(v := _field(obj, n), (int, float)) and not isinstance(v, bool) and int(v) > 0), 0)
_norm_state = lambda raw: "complete" if "complete" in (s := str(raw or "").lower()) else ("error" if any(k in s for k in ("error", "fail", "cancel")) else "pending")
def save(path, data):
    (p := Path(path)).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(encode(data), indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
def load(path, default=None):
    with suppress(OSError, ValueError):
        return json.loads(p.read_text("utf-8")) if (p := Path(path)).is_file() else default
    return default
def _iter_exc_chain(exc):
    seen, cur = set(), exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
def _extract_http_body(exc):
    for cur in _iter_exc_chain(exc):
        for obj in (cur, getattr(cur, "response", None)):
            for attr in ("body", "text", "content"):
                if (raw := getattr(obj, attr, None)) and isinstance(txt := raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw, str) and txt.strip():
                    return txt.strip()
    return ""
def format_api_error(exc, max_len=240):
    head, body = f"{type(exc).__name__}: {exc}", _extract_http_body(exc)
    with suppress(Exception):
        if body and isinstance(d := json.loads(body), dict):
            body = str(d.get("message") or d.get("error") or d.get("detail") or body)
    return " ".join((f"{head} | body={body}" if body and body not in head else head).split())[:max_len]
_exc_http_status = lambda exc: next((st for c in _iter_exc_chain(exc) for o in (c, getattr(c, "response", None)) if isinstance(st := getattr(o, "status", None) or getattr(o, "status_code", None), int)), None)
def _is_transient_net_error(exc):
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if (st := _exc_http_status(exc)) in (400, 401, 403, 404, 408, 409, 422, 429, 500, 502, 503, 504):
        return st in (408, 429, 500, 502, 503, 504)
    return any(t in format_api_error(exc, max_len=600).lower() for t in _TRANSIENT)
_is_http_429 = lambda exc: _exc_http_status(exc) == 429 or any(t in format_api_error(exc, max_len=600).lower() for t in _HTTP_429)
def _net_retry_delays(default=(5, 15, 30)):
    with suppress(ValueError):
        if (raw := os.environ.get("RSI_KAGGLE_RETRY_DELAYS", "").strip()):
            return tuple(max(0.0, float(x)) for x in raw.split(",") if x.strip()) or default
    return default
def _retry_net(fn, *args, retries=3, delays=None, **kwargs):
    dseq = _net_retry_delays() if delays is None else tuple(delays)
    for i in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if i >= retries or not _is_transient_net_error(exc):
                raise
            w = dseq[min(i, len(dseq) - 1)] if dseq else 5.0
            time.sleep(max(w, 15.0 * (i + 1)) if (_is_http_429(exc) and w > 0) else w)
