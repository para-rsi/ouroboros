"""Controlled Kaggle + Darvin Gen 2 visual launcher, preflight, note, and stop manager.

Package layout (Item #140 Plan A):
- `board.launcher.schema`: constants, parameter schema, and pure validators.
- `board.launcher.store`: safe I/O helpers and atomic file-locked persistence mixin.
- `board.launcher.registry`: target catalog discovery and declarative Darvin manifest loader.
- `board.launcher.preflight`: plan resolution and Board guardrails.
- `board.launcher.host`: shared runner argv and authoritative Host preflight.
- `board.launcher.hooks`: systemd quoting and Scheme A U-Local / alert post-run hooks.
- `board.launcher.runtime`: systemd reconciliation, launch, note, stop, and template CLI rendering.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from board.launcher.hooks import LauncherHooksMixin, _systemd_quote
from board.launcher.preflight import LauncherPreflightMixin
from board.launcher.registry import LauncherRegistryMixin
from board.launcher.runtime import LauncherRuntimeMixin
from board.launcher.schema import (
    _ACTIVE_PHASES,
    _ALLOWED_PREFLIGHT_KEYS,
    _ALLOWED_START_KEYS,
    _CARRYOVER_MOUNT_TOKENS,
    _DEFAULT_DR_HEALTH_URL,
    _DEFAULT_NO_PROXY,
    _DEFAULT_PROXY_URL,
    _DEFAULT_WEB_RESEARCH_BIN,
    _FLOAT_PARAM_KEYS,
    _GPU_INDICES_RE,
    _INT_PARAM_KEYS,
    _INT_STR_RE,
    _KAGGLE_MAIN_ACCOUNT,
    _KNOWN_MODELS,
    _L2_PROXY_PRESETS,
    _LOCKED_DR_PROVIDER,
    _PARAM_BY_KEY,
    _PARAM_GROUPS,
    _PARAM_SCHEMA_LIST,
    _PLAN_TTL_SECONDS,
    _PROFILE_SCHEMA_VERSION,
    _RESERVED_PROXY_PORTS,
    _RULES_WRITE_BAN_PATTERNS,
    _SAFE_ACCOUNT_RE,
    _SAFE_DOMAIN_RE,
    _SAFE_LABEL_RE,
    _SAFE_PLAN_ID_RE,
    _SAFE_RUN_ID_RE,
    _SAFE_UNIT_RE,
    _SECRET_FIELD_SUBSTRINGS,
    _TASK_TIMEOUT_TABLE,
    _TERMINAL_PHASES,
    _THINKING_OPTIONS,
    _VISION_CAPABLE_TOKENS,
    _WORKER_OPTIONS,
    _coerce_param,
    _compute_gen2_artifact_hash,
    _compute_inactive_param_keys,
    _compute_purity_tag,
    _contract_forbids_platform_submission,
    _is_vision_capable_model,
    _parse_domain_list,
    _redact_secrets,
    _resolve_task_timeouts,
    _stop_semantics_for_line,
    _validate_proxy_url,
    build_param_schema,
)
from board.launcher.store import (
    LauncherStoreMixin,
    _atomic_write_json,
    _default_dr_health_fetcher,
    _default_subprocess_runner,
    _file_fingerprint,
    _flock_path,
    _natural_sort_key,
    _parse_iso_utc,
    _probe_python_binary,
    _read_json_safe,
    _read_yaml_safe,
    _safe_resolve_under,
    _slugify_unit,
    _telemetry_freshness,
)


class LauncherManager(
    LauncherStoreMixin,
    LauncherRegistryMixin,
    LauncherPreflightMixin,
    LauncherHooksMixin,
    LauncherRuntimeMixin,
):
    """Server-side catalog, preflight plan store, systemd-run launch, live note, and exact stop controller."""

    _coerce_param = staticmethod(_coerce_param)
    _compute_inactive_param_keys = staticmethod(_compute_inactive_param_keys)

    def __init__(
        self,
        *,
        jobs_path: Optional[Path],
        plans_path: Optional[Path] = None,
        views_path: Optional[Path] = None,
        templates_path: Optional[Path] = None,
        alerts_path: Optional[Path] = None,
        kaggle_pool_path: Optional[Path] = Path.home() / ".config/kaggle-pool/pool.json",
        kaggle_repo_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent"),
        kaggle_tasks_dir: Path = Path.home() / ".local/state/gen2-tasks",
        kaggle_output_root: Path = Path("/mnt/zt/disk4/rsi-competition-20261126"),
        kaggle_memory_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"),
        gen2_state_dir: Path = Path.home() / ".local/state/gen2-host",
        gen2_images_dir: Path = Path("/mnt/zt/disk4/runtimes/gen2-images"),
        disk4_root: Path = Path("/mnt/zt/disk4"),
        darvin_repo_dir: Path = Path("/mnt/disk1/zengzhitao/darvin-rsi"),
        darvin_workspace_root: Path = Path("/mnt/disk1/zengzhitao"),
        darvin_output_root: Path = Path("/mnt/zt/disk4/darvin-rsi"),
        darvin_targets_manifest: Optional[Path] = None,
        trajectory_ops_dir: Path = Path("/mnt/disk1/zengzhitao/rsi-lab/trajectory-ops"),
        secrets_dir: Path = Path.home() / ".config/rsi-secrets",
        ppt_secrets_dir: Path = Path.home() / ".config/ppt-darvin",
        dr_health_url: str = _DEFAULT_DR_HEALTH_URL,
        web_research_bin: Path = _DEFAULT_WEB_RESEARCH_BIN,
        dr_health_fetcher: Callable[[str, float], Dict[str, Any]] = _default_dr_health_fetcher,
        subprocess_runner: Callable[..., subprocess.CompletedProcess] = _default_subprocess_runner,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.jobs_path = Path(jobs_path) if jobs_path is not None else None
        if plans_path is not None:
            self.plans_path: Optional[Path] = Path(plans_path)
        elif self.jobs_path is not None:
            self.plans_path = self.jobs_path.parent / "launcher_plans.json"
        else:
            self.plans_path = None
        if views_path is not None:
            self.views_path: Optional[Path] = Path(views_path)
        elif self.jobs_path is not None:
            self.views_path = self.jobs_path.parent / "launcher_views.json"
        else:
            self.views_path = None
        if templates_path is not None:
            self.templates_path: Optional[Path] = Path(templates_path)
        elif self.jobs_path is not None:
            self.templates_path = self.jobs_path.parent / "launcher_templates.json"
        else:
            self.templates_path = None
        if alerts_path is not None:
            self.alerts_path: Optional[Path] = Path(alerts_path)
        elif self.jobs_path is not None:
            self.alerts_path = self.jobs_path.parent / "launcher_alerts.jsonl"
        else:
            self.alerts_path = None
        self.kaggle_pool_path: Optional[Path] = Path(kaggle_pool_path) if kaggle_pool_path is not None else None
        self.kaggle_repo_dir = Path(kaggle_repo_dir)
        self.kaggle_tasks_dir = Path(kaggle_tasks_dir)
        self.kaggle_output_root = Path(kaggle_output_root)
        self.kaggle_memory_dir = Path(kaggle_memory_dir)
        self.gen2_state_dir = Path(gen2_state_dir)
        self.gen2_images_dir = Path(gen2_images_dir)
        self.disk4_root = Path(disk4_root)
        self.darvin_repo_dir = Path(darvin_repo_dir)
        self.darvin_workspace_root = Path(darvin_workspace_root)
        self.darvin_output_root = Path(darvin_output_root)
        self.darvin_targets_manifest: Optional[Path] = (
            Path(darvin_targets_manifest) if darvin_targets_manifest is not None else None
        )
        self.trajectory_ops_dir = Path(trajectory_ops_dir)
        self.secrets_dir = Path(secrets_dir)
        self.ppt_secrets_dir = Path(ppt_secrets_dir)
        self.dr_health_url = dr_health_url
        self.web_research_bin = Path(web_research_bin)
        self._dr_health_fetcher = dr_health_fetcher
        self._runner = subprocess_runner
        self._clock = clock
        self._lock = threading.RLock()
        self._python_probe_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._jobs: List[Dict[str, Any]] = []
        self._plans: Dict[str, Dict[str, Any]] = {}
        self._views_cache: Dict[str, Any] = self._default_views_doc()
        self._templates_cache: List[Dict[str, Any]] = []
        self._load_jobs_locked()
        with self._lock, _flock_path(self.plans_path):
            self._load_plans_locked()
        self._load_views_locked()
        self._load_templates_locked()


__all__ = [
    "LauncherManager",
    "build_param_schema",
    "_PARAM_GROUPS",
    "_PARAM_SCHEMA_LIST",
    "_PARAM_BY_KEY",
    "_atomic_write_json",
    "_compute_gen2_artifact_hash",
    "_probe_python_binary",
    "_validate_proxy_url",
    "_compute_purity_tag",
    "_safe_resolve_under",
    "_read_json_safe",
    "_read_yaml_safe",
    "_default_dr_health_fetcher",
    "_default_subprocess_runner",
    "_systemd_quote",
    "_coerce_param",
    "_compute_inactive_param_keys",
]
