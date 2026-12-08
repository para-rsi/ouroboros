"""Isolated research decision-fork replay arena & artifact evolution MVP (Item #154).

Strictly self-contained subpackage under `trajectory_ops.replay_evo` with zero
modifications to existing `trajectory_ops` modules.
"""

from __future__ import annotations

DEFAULT_STAGE_B_ROOT = "/mnt/zt/disk4/trajectory-lake/stage_b"
DEFAULT_SKILLS_ROOT = "/mnt/zt/disk4/runtimes/rsi-skills-2.0.0"
DEFAULT_TRIAL_ROOT = "/mnt/zt/disk4/trajectory-lake/replay_evo_trial"
DEFAULT_RULE0_CONFIG = "/mnt/zt/disk4/trajectory-lake/config/rule0_live.json"
DEFAULT_GATEWAY_BASE_URL = "http://172.28.4.3:4000/v1"
DEFAULT_ENV_FILE = "~/.config/rsi-secrets/rsi-lab-kaggle-provider.env"
DEFAULT_EVAL_MODEL = "phanrouter-deepseek-v4.1-flash-1017"
DEFAULT_EVOLVE_MODEL = "phanrouter-PR-O-6.2-sol"
DEFAULT_JUDGE_MODEL = "phanrouter-PR-O-6.2-sol"
DEFAULT_MAX_COST_USD = 3.0

__all__ = [
    "DEFAULT_ENV_FILE",
    "DEFAULT_EVAL_MODEL",
    "DEFAULT_EVOLVE_MODEL",
    "DEFAULT_GATEWAY_BASE_URL",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_MAX_COST_USD",
    "DEFAULT_RULE0_CONFIG",
    "DEFAULT_SKILLS_ROOT",
    "DEFAULT_STAGE_B_ROOT",
    "DEFAULT_TRIAL_ROOT",
]
