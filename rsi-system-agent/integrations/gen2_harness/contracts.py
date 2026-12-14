"""Artifact integrity helpers (re-exported from gen2_thin._contracts) and evaluator evidence contracts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from integrations.gen2_thin._contracts import (
    MAX_ARTIFACT_BYTES,
    MAX_ARTIFACT_FILES,
    artifact_hash,
    artifact_items,
    artifact_kind,
    capture_checkpoint,
    copy_artifact,
    digest,
    local_path,
    stored_path,
    verify_delivery,
)


@dataclass(frozen=True)
class Evidence:
    target: float | None = None
    proxy: float | None = None
    interval: tuple[float, float] | None = None  # Directional delta against the stated parent.
    exact: bool = False
    ruler: str | None = None
    parent_sha256: str | None = None
    diagnostic: str = ''
    invalid: str | None = None


@dataclass(frozen=True)
class Evaluator:
    entry: str  # Relative to the trusted validation root.
    measure: Callable[[Path, Path | None, str, str], Evidence]
    classify: Callable[[Path], tuple[str, str]]  # Family and mechanism from the frozen artifact.
    fingerprint: Callable[[Path], str] = artifact_hash
    target_ruler: str = 'independent_holdout'
    proxy_ruler: str = 'local_proxy'
    source: Literal['development', 'synthetic'] = 'development'


__all__ = [
    'MAX_ARTIFACT_BYTES',
    'MAX_ARTIFACT_FILES',
    'artifact_hash',
    'artifact_items',
    'artifact_kind',
    'capture_checkpoint',
    'copy_artifact',
    'digest',
    'local_path',
    'stored_path',
    'verify_delivery',
    'Evidence',
    'Evaluator',
]
