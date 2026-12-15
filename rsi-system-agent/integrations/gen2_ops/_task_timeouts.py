"""Ops-layer 9-task compatibility timeout defaults (kept strictly outside pure gen2_thin wheel)."""

from __future__ import annotations

from integrations.gen2_thin.profile import register_task_timeout_defaults

TASK_TIMEOUT_COMPAT_TABLE: dict[str, dict[str, int]] = {
    "rogii-2-wellbore-curve-tracing": {"score_timeout": 300, "delivery_timeout": 120},
    "rogii2": {"score_timeout": 300, "delivery_timeout": 120},
    "google-verifiable-quantum-circuit-compilation": {"score_timeout": 1200, "delivery_timeout": 120},
    "quantum": {"score_timeout": 1200, "delivery_timeout": 120},
    "enveda-casmi26-molecule-id-mass-spectra": {"score_timeout": 900, "delivery_timeout": 300},
    "enveda": {"score_timeout": 900, "delivery_timeout": 300},
    "name-that-llm": {"score_timeout": 900, "delivery_timeout": 300},
    "ntl": {"score_timeout": 900, "delivery_timeout": 300},
    "obstacle270": {"score_timeout": 60, "delivery_timeout": 30},
    "action314": {"score_timeout": 120, "delivery_timeout": 60},
    "vop294": {"score_timeout": 120, "delivery_timeout": 60},
    "face255": {"score_timeout": 120, "delivery_timeout": 60},
    "asr277": {"score_timeout": 120, "delivery_timeout": 60},
}


def register_ops_timeout_defaults() -> None:
    """Register ops-layer compatibility task timeouts into gen2_thin generic resolver."""
    register_task_timeout_defaults(TASK_TIMEOUT_COMPAT_TABLE)
