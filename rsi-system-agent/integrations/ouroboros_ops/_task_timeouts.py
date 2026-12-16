"""Ops-layer task compatibility timeout defaults."""
from integrations.ouroboros_core.profile import register_task_timeout_defaults

TASK_TIMEOUT_COMPAT_TABLE = {
    "rogii-2-wellbore-curve-tracing": {"score_timeout": 300, "delivery_timeout": 120},
    "rogii2": {"score_timeout": 300, "delivery_timeout": 120},
    "google-verifiable-quantum-circuit-compilation": {"score_timeout": 1200, "delivery_timeout": 120},
    "quantum": {"score_timeout": 1200, "delivery_timeout": 120},
    "enveda-casmi26-molecule-id-mass-spectra": {"score_timeout": 900, "delivery_timeout": 300},
    "enveda": {"score_timeout": 900, "delivery_timeout": 300},
    "name-that-llm": {"score_timeout": 900, "delivery_timeout": 300},
    "ntl": {"score_timeout": 900, "delivery_timeout": 300},
    **{k: {"score_timeout": 60 if k == "obstacle270" else 120,
           "delivery_timeout": 30 if k == "obstacle270" else 60}
       for k in ("obstacle270", "action314", "vop294", "face255", "asr277")},
}

def register_ops_timeout_defaults() -> None:
    register_task_timeout_defaults(TASK_TIMEOUT_COMPAT_TABLE)
