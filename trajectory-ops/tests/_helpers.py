"""Shared test helpers for trajectory-ops isolated test suites (zero eager note_synthesizer import)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def write_json(
    path: Path,
    obj: Any,
    *,
    mode: int | None = None,
    ensure_ascii: bool = True,
) -> None:
    """Write formatted JSON to `path`, creating parent directories and optional file mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=ensure_ascii, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if mode is not None:
        os.chmod(path, mode)


def write_private_json(path: Path, obj: Any, *, mode: int = 0o600) -> None:
    """Write UTF-8 JSON with explicit private permissions (default 0600)."""
    write_json(path, obj, mode=mode, ensure_ascii=False)


class StubSynthesizerBackend:
    """Offline deterministic stub matching SynthesizerBackend without eagerly importing note_synthesizer."""

    mode_name = "llm"

    def __init__(self, result: Any) -> None:
        self._result = result

    def synthesize(self, inputs: Any) -> Any:
        return self._result


def u_local_payload_dir(u_local_dir: Path) -> Path:
    """Resolve the active immutable generation payload directory under `<u_local_dir>` via `CURRENT.json` (or legacy flat)."""
    from trajectory_ops.post_run_ledger import resolve_u_local_generation

    res = resolve_u_local_generation(Path(u_local_dir), allow_legacy_flat=True)
    assert res["ok"] and res["payload_dir"] is not None, f"Failed to resolve u-local generation in {u_local_dir}: {res}"
    return Path(res["payload_dir"])
