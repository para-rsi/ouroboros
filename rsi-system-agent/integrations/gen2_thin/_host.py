"""Pure-plumbing host file locking, atomic JSON I/O, identifiers, and credential redaction."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

_CREDENTIAL_PATTERNS = (
    (re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s,;\]}&\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(
            r"(?i)\b((?:x-[a-z0-9_-]*(?:api[-_]?key|auth[-_]?token|access[-_]?token|"
            r"security[-_]?token|session[-_]?token|csrf[-_]?token|token|secret|key|credential)|"
            r"api[-_]?key)[\"']?\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;\]}&\"']+)"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@", re.IGNORECASE), r"\1[REDACTED]:[REDACTED]@"),
    (re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]{8,})@", re.IGNORECASE), r"\1[REDACTED]@"),
    (
        re.compile(
            r"(?i)([?&])((?:x-(?:amz|goog)-[a-z0-9_-]*(?:signature|credential|security-token|token|key)|"
            r"awsaccesskeyid|googleaccessid|signature|sig|token|access_token|id_token|auth_token|auth|"
            r"api_key|apikey|key|secret|password|passwd|session|jwt|ticket)=)([^&#\s\"'<>]+)"
        ),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\bKGAT_[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)\b([a-z0-9_-]*(?:api[-_]?key|apikey|access[-_]?key|access[-_]?token|auth[-_]?token|"
            r"session[-_]?token|security[-_]?token|refresh[-_]?token|id[-_]?token|bearer[-_]?token|"
            r"secret[-_]?key|client[-_]?secret|private[-_]?key|password|passwd|pwd|credential|"
            r"signature|token|secret)[\"']?\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;\]}&\"']+)"
        ),
        r"\1[REDACTED]",
    ),
)


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Expected a basename identifier")
    return value


def read_object(path: Path, label: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"Unavailable or invalid {label}") from None
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {label}")
    return value


@contextmanager
def locked(path: Path):
    target = Path(path)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def write_object(path: Path, value: dict) -> None:
    target = Path(path)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", delete=False,
    )
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


_DEFAULT_PRIVATE_PATH_PATTERNS = (
    re.compile(r"/mnt/zt/local/gen2-(?:private|traffic-frozen)(?:/[^\s'\",;:\])}]+)?"),
    re.compile(r"(?:(?:/[^\s'\",;:\])}]+)?|~)/\.config/kaggle(?:/[^\s'\",;:\])}]+)?"),
)
_DOCKER_CONFIG_PATH_RE = re.compile(
    r"(?:(?:/[^\s'\",;:\])}]+)?|~)?/\.docker(?:/[^\s'\",;:\])}]+)?"
    r"|(?:/[^\s'\",;:\])}]+)?/docker[-_]?config[^\s'\",;:\])}]*\.json"
)
_DOCKER_CONFIG_ENV_RE = re.compile(r"(?i)\b(DOCKER_CONFIG\s*=\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)")


def mask_sensitive_paths(value: object, *, private_roots=()) -> str:
    """Mask known Host private roots and Docker credential config paths while preserving /tmp/gen2-box.*."""
    cleaned = "" if value is None else str(value)
    if not cleaned:
        return ""
    roots: set[str] = set()
    for root in private_roots or ():
        if not root:
            continue
        raw = str(root).rstrip("/")
        if raw and raw != "/":
            roots.add(raw)
        try:
            resolved = str(Path(root).resolve()).rstrip("/")
            if resolved and resolved != "/":
                roots.add(resolved)
        except OSError:
            pass
    for root in sorted(roots, key=len, reverse=True):
        cleaned = re.sub(re.escape(root) + r"(?:/[^\s'\",;:\])}]+)?", "[host-private]", cleaned)
    for pattern in _DEFAULT_PRIVATE_PATH_PATTERNS:
        cleaned = pattern.sub("[host-private]", cleaned)
    cleaned = _DOCKER_CONFIG_ENV_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _DOCKER_CONFIG_PATH_RE.sub("[docker-config]", cleaned)
    return cleaned


def redact_text(value: object, *, max_len: int | None = None) -> str:
    """Strip common credential shapes, normalize whitespace, and optionally truncate."""
    cleaned = "" if value is None else str(value)
    for pattern, repl in _CREDENTIAL_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_len is not None and max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max(0, max_len - 3)].rstrip() + "..."
    return re.sub(r"\[REDACTED\]\]+", "[REDACTED]", cleaned)
