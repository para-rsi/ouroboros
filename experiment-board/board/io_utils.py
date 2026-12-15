"""Shared low-level I/O, path boundary, hashing, and numeric parsing helpers with explicit semantics.

Each function encodes one unambiguous contract (no multi-flag catch-all):
- `read_json_dict_tolerant`: follows symlinks, UTF-8 `errors="replace"`, returns `dict | None`.
- `read_regular_json_dict`: rejects symlinks, strict UTF-8 decoding, returns `dict | None`.
- `is_within_root`: checks resolved path containment under `root`.
- `atomic_write_json_secure`: atomic 0600 (configurable) JSON write with `fsync` and tmp cleanup.
- `sha256_regular_file`: rejects symlinks, 64 KiB streaming SHA-256 hex digest or `None`.
- `finite_float`: converts numeric/string value (rejecting `bool`/`None`/NaN/Inf) to finite `float | None`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


def read_json_dict_tolerant(path: Path) -> Optional[Dict[str, Any]]:
    """Read a JSON object tolerantly (allows symlinks, UTF-8 replace); returns None on any error."""
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def read_regular_json_dict(path: Path) -> Optional[Dict[str, Any]]:
    """Read a JSON object strictly from a regular non-symlink file (strict UTF-8); returns None on error."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def is_within_root(target: Path, root: Path) -> bool:
    """Return True iff `target.resolve()` resides inside `root.resolve()`."""
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def atomic_write_json_secure(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    """Atomically write JSON with explicit file permissions (`mode`), `fsync`, and tmp cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sha256_regular_file(path: Path) -> Optional[str]:
    """Compute streaming SHA-256 hex digest of a regular non-symlink file, or None on error."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def finite_float(val: Any) -> Optional[float]:
    """Parse numeric or string value to a finite float; rejects bool, None, NaN, and +/-Inf."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None
