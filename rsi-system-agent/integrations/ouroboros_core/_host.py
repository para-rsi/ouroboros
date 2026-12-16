"""Shared host-side identifier, atomic JSON, file lock, HTTP, validation, UTC, and redaction helpers."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl, http.client, json, math, os, re, time
from pathlib import Path
from urllib.parse import urlsplit

_SECRET_RE = re.compile(r"(?i)(Bearer\s+|(?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?)([A-Za-z0-9._-]{8,})|(sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{16,})")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
utc_iso = lambda ts=None: datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def identifier(value, label="identifier") -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{label} must be a safe identifier")
    return value
def chk_num(val, label: str, lo, hi, *, integer: bool = True):
    ok = (type(val) is int) if integer else (type(val) in (int, float) and not isinstance(val, bool) and math.isfinite(float(val)))
    if not ok or not (lo <= val <= hi):
        raise ValueError(f"{label} must be in [{lo}, {hi}], got {val!r}")
    return int(val) if integer else float(val)
def http_json_req(url: str, *, method: str = "GET", headers=None, body: bytes | None = None, timeout: float = 5.0):
    p = urlsplit(url)
    conn = (http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection)(p.hostname, p.port or (443 if p.scheme == "https" else 80), timeout=timeout)
    try:
        conn.request(method, (p.path or "/") + (f"?{p.query}" if p.query else ""), body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            err = RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
            err.status = resp.status
            raise err
        return json.loads(raw)
    finally:
        conn.close()
def read_object(path: Path, label="object") -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"Unavailable or invalid {label}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object")
    return data
def read_json_safe(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
def atomic_text(path: Path, text: str, mode: int = 0o600):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        tmp.exists() and tmp.unlink(missing_ok=True)
def write_object(path: Path, data: dict, mode: int = 0o600):
    if not isinstance(data, dict):
        raise ValueError("write_object expects a dict")
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", mode=mode)
@contextmanager
def locked(path: Path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
def mask_sensitive_paths(text: str, *, private_roots=()) -> str:
    out = str(text or "")
    for root in private_roots or ():
        if root:
            out = out.replace(str(root), "<private>")
    return re.sub(r"/(?:home|root|mnt/zt/local/private|var/lib)/[^\s'\",;:)]+", "<host_path>", out)
def redact_text(text: str, *, max_len: int | None = None, private_roots=()) -> str:
    out = _SECRET_RE.sub(lambda m: f"{m.group(1) or ''}[REDACTED]", str(text or ""))
    out = mask_sensitive_paths(out, private_roots=private_roots) if private_roots else out
    return out[:max_len] if max_len is not None and len(out) > max_len else out
