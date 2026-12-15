"""Configuration loader for RSI Experiment Board."""

from __future__ import annotations

import ipaddress
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


DEFAULT_SCAN_ROOTS = ["/mnt/disk3/zengzhitao", "/mnt/zt/disk4"]
DEFAULT_GEN2_ROOTS = ["/mnt/zt/disk4"]
DEFAULT_RUNTIME_SNAPSHOTS_DIR = Path("/mnt/zt/disk4/archives/board-runtime-snapshots")
DEFAULT_EGGUO_REGISTRY_PATH = DEFAULT_RUNTIME_SNAPSHOTS_DIR / "BASELINE_REGISTRY.json"
DEFAULT_GEN1_ARCHIVE_PATH = DEFAULT_RUNTIME_SNAPSHOTS_DIR / "gen1_runs_snapshot.json"
DEFAULT_DARVIN_RUNS_DIRS = ["/mnt/disk3/zengzhitao/darvin-rsi", "/mnt/zt/disk4/darvin-rsi"]
DEFAULT_RUN_SUMMARY_ENV_PATH = Path("/home/zengzhitao/.config/rsi-secrets/rsi-lab-kaggle-provider.env")
BUILTIN_KAGGLE_DELIVERY_SRC = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/integrations/kaggle_delivery"
LEGACY_HOST_SRC = "/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/src"


DEFAULT_SKILLS_DIRS_BY_LINE = {
    "kaggle": Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"),
    "darvin": Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills"),
}
DEFAULT_SKILLS_DIR = DEFAULT_SKILLS_DIRS_BY_LINE["kaggle"]


def resolve_default_skills_dir(
    line: str = "kaggle",
    *,
    override: Optional[Path] = None,
    frozen_dir: Optional[Path] = None,
) -> Path:
    """Resolve methodology skills directory by business line, honoring resume-frozen and explicit overrides."""
    if frozen_dir is not None and str(frozen_dir).strip():
        return Path(frozen_dir)
    if override is not None and str(override).strip():
        return Path(override)
    norm = str(line or "kaggle").strip().lower()
    return DEFAULT_SKILLS_DIRS_BY_LINE.get(norm, DEFAULT_SKILLS_DIRS_BY_LINE["kaggle"])


def _default_host_src_path() -> str:
    return BUILTIN_KAGGLE_DELIVERY_SRC


def _resolve_host_src_path(raw: Optional[str] = None) -> str:
    val = str(raw or "").strip()
    if not val or val.rstrip("/") == LEGACY_HOST_SRC:
        return BUILTIN_KAGGLE_DELIVERY_SRC
    return val


def _parse_roots(raw: str | None, default: Optional[List[str]] = None) -> List[str]:
    fallback = list(default or DEFAULT_SCAN_ROOTS)
    if not raw:
        return fallback
    roots = [part.strip() for part in raw.split(",") if part.strip()]
    return roots or fallback


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


PRIMARY_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-research/vendor/mle-bench")
FALLBACK_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/benchmarks/sources/mle-bench")
DEFAULT_BENCH_LEDGER_PATH = Path("/mnt/disk1/zengzhitao/rsi-research/experiments/ledger.jsonl")


def _default_mlebench_source_dir() -> Path:
    if PRIMARY_MLEBENCH_SOURCE_DIR.is_dir():
        return PRIMARY_MLEBENCH_SOURCE_DIR
    return FALLBACK_MLEBENCH_SOURCE_DIR


def is_loopback_host(host: Optional[str]) -> bool:
    """Return True strictly when host is a pure loopback bind/peer address (127.0.0.1 / ::1 / localhost)."""
    raw = str(host or "").strip().lower()
    if not raw:
        return False
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if raw == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def load_operator_token(
    token: Optional[str] = None,
    token_file: Optional[Path] = None,
) -> Optional[str]:
    """Load operator token from explicit value or a 0600 file; return None when unconfigured."""
    if isinstance(token, str) and token.strip():
        return token.strip()
    if token_file is None:
        return None
    p = Path(token_file)
    try:
        if p.is_symlink() or not p.is_file():
            return None
        st = p.stat()
        # Require owner-only permissions (0600/0400) for token files.
        if (st.st_mode & (stat.S_IRWXG | stat.S_IRWXO)) != 0:
            return None
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[len("export "):].strip()
        if "=" in s:
            k, _, v = s.partition("=")
            if k.strip() == "RSI_BOARD_OPERATOR_TOKEN":
                v = v.strip().strip('"').strip("'")
                return v or None
        else:
            return s
    return None


@dataclass(frozen=True)
class BoardConfig:
    host: str = "0.0.0.0"
    port: int = 24020
    roots: List[str] = field(default_factory=lambda: list(DEFAULT_SCAN_ROOTS))
    gen2_roots: List[str] = field(default_factory=lambda: list(DEFAULT_GEN2_ROOTS))
    gen2_state_dir: Optional[Path] = field(
        default_factory=lambda: Path.home() / ".local/state/gen2-host"
    )
    darvin_repo_dir: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk1/zengzhitao/darvin-rsi")
    )
    darvin_targets_manifest: Optional[Path] = None
    darvin_runs_dirs: List[str] = field(default_factory=lambda: list(DEFAULT_DARVIN_RUNS_DIRS))
    rsi_research_dir: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/zt/disk4/rsi-research")
    )
    cockpit_url: str = "http://172.28.4.16:4016"
    portfolio_dir: Optional[Path] = field(
        default_factory=lambda: Path(
            "/mnt/disk1/zengzhitao/rsi-lab/local-notes/director-multiline-20261112"
        )
    )
    competition_memory_dir: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions")
    )
    egguo_registry_path: Optional[Path] = field(
        default_factory=lambda: DEFAULT_EGGUO_REGISTRY_PATH
    )
    benchmark_cache_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "kaggle_live_cache.json"
    )
    standings_history_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "standings_history.jsonl"
    )
    summary_cache_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "comp_summaries.json"
    )
    run_summary_cache_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "run_summaries.json"
    )
    harvest_jobs_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "harvest_jobs.json"
    )
    harvest_staging_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "harvest-staging"
    )
    launcher_jobs_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "launcher_jobs.json"
    )
    launcher_plans_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "launcher_plans.json"
    )
    launcher_views_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "launcher_views.json"
    )
    launcher_templates_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "launcher_templates.json"
    )
    launcher_alerts_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "launcher_alerts.jsonl"
    )
    operator_token: Optional[str] = None
    operator_token_file: Optional[Path] = None
    kaggle_repo_dir: Path = field(
        default_factory=lambda: Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent")
    )
    kaggle_tasks_dir: Path = field(
        default_factory=lambda: Path.home() / ".local/state/gen2-tasks"
    )
    kaggle_output_root: Path = field(
        default_factory=lambda: Path("/mnt/zt/disk4/rsi-competition-20261126")
    )
    darvin_output_root: Path = field(
        default_factory=lambda: Path("/mnt/zt/disk4/darvin-rsi")
    )
    default_skills_dir: Optional[Path] = None
    dr_health_url: str = "http://127.0.0.1:18795/health"
    mlebench_source_dir: Optional[Path] = field(
        default_factory=_default_mlebench_source_dir
    )
    mlebench_data_dir: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk2/zengzhitao/data/agent-benchmarks/mle-bench")
    )
    bench_ledger_path: Optional[Path] = field(
        default_factory=lambda: DEFAULT_BENCH_LEDGER_PATH
    )
    kaggle_python: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python"
    host_src_path: str = field(default_factory=_default_host_src_path)
    kaggle_owner: str = "zhitaoz"
    kaggle_pool_path: Optional[Path] = field(
        default_factory=lambda: Path.home() / ".config/kaggle-pool/pool.json"
    )
    kaggle_proxy_url: Optional[str] = None
    enable_live_kaggle: bool = True
    enable_auto_summary: bool = False
    gen1_archive_path: Optional[Path] = None
    agy_bin: str = "/home/zengzhitao/.local/bin/agy"
    phanthy_api_url: str = "http://127.0.0.1:8789/v1/chat/completions"
    phanthy_api_key_path: Path = field(
        default_factory=lambda: Path.home() / ".config/phanthy-local-api/api-key"
    )
    summary_primary_model: str = "phanthy.com/deepseek-v4"
    summary_fallback_model: str = "deepseek-v4.1-flash-1017"
    run_summary_api_url: str = "http://172.28.4.3:4000/v1/chat/completions"
    run_summary_model: str = "qwen4-35b-a3b"
    run_summary_env_path: Path = DEFAULT_RUN_SUMMARY_ENV_PATH
    run_summary_timeout_seconds: float = 25.0
    live_kaggle_ttl_seconds: float = 1800.0
    active_kaggle_ttl_seconds: float = 600.0
    stall_threshold_seconds: int = 1200
    deadline_warning_seconds: int = 2700
    systemd_ttl_seconds: float = 5.0
    disk_ttl_seconds: float = 15.0
    cockpit_ttl_seconds: float = 15.0
    cockpit_timeout_seconds: float = 1.5
    cost_tail_bytes: int = 262144
    native_events_tail_bytes: int = 65536
    shared_gpu_sched_path: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")
    )
    web_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "web"
    )

    @classmethod
    def from_env(cls) -> "BoardConfig":
        pf_raw = os.environ.get("RSI_BOARD_PORTFOLIO_DIR")
        pf_dir = (
            Path(pf_raw.strip())
            if pf_raw is not None and pf_raw.strip()
            else Path("/mnt/disk1/zengzhitao/rsi-lab/local-notes/director-multiline-20261112")
        )
        eg_raw = os.environ.get("RSI_BOARD_EGGUO_REGISTRY")
        eg_path = (
            Path(eg_raw.strip())
            if eg_raw is not None and eg_raw.strip()
            else DEFAULT_EGGUO_REGISTRY_PATH
        )
        ledger_raw = os.environ.get("RSI_BOARD_BENCH_LEDGER")
        ledger_path = (
            Path(ledger_raw.strip())
            if ledger_raw is not None and ledger_raw.strip()
            else DEFAULT_BENCH_LEDGER_PATH
        )
        mle_src_raw = os.environ.get("RSI_BOARD_MLEBENCH_SOURCE")
        mle_src_dir = (
            Path(mle_src_raw.strip())
            if mle_src_raw is not None and mle_src_raw.strip()
            else _default_mlebench_source_dir()
        )
        proxy = (
            os.environ.get("RSI_BOARD_KAGGLE_PROXY")
            or os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or ""
        ).strip() or None
        gen2_state_raw = os.environ.get("RSI_BOARD_GEN2_STATE_DIR")
        gen2_state_dir = (
            Path(gen2_state_raw.strip())
            if gen2_state_raw is not None and gen2_state_raw.strip()
            else Path.home() / ".local/state/gen2-host"
        )
        darvin_repo_raw = os.environ.get("RSI_BOARD_DARVIN_REPO")
        darvin_repo_dir = (
            Path(darvin_repo_raw.strip())
            if darvin_repo_raw is not None and darvin_repo_raw.strip()
            else Path("/mnt/disk1/zengzhitao/darvin-rsi")
        )
        darvin_manifest_raw = os.environ.get("RSI_BOARD_DARVIN_TARGETS_MANIFEST")
        darvin_targets_manifest = (
            Path(darvin_manifest_raw.strip()).expanduser()
            if darvin_manifest_raw is not None and darvin_manifest_raw.strip()
            else None
        )
        rsi_res_raw = os.environ.get("RSI_BOARD_RSI_RESEARCH_DIR")
        rsi_research_dir = (
            Path(rsi_res_raw.strip())
            if rsi_res_raw is not None and rsi_res_raw.strip()
            else Path("/mnt/zt/disk4/rsi-research")
        )
        pool_raw = os.environ.get("RSI_KAGGLE_ACCOUNT_POOL") or os.environ.get(
            "RSI_BOARD_KAGGLE_POOL_PATH"
        )
        kaggle_pool_path = (
            Path(pool_raw.strip()).expanduser()
            if pool_raw is not None and pool_raw.strip()
            else Path.home() / ".config/kaggle-pool/pool.json"
        )
        op_token_raw = os.environ.get("RSI_BOARD_OPERATOR_TOKEN")
        op_token = op_token_raw.strip() if (op_token_raw is not None and op_token_raw.strip()) else None
        op_token_file_raw = os.environ.get("RSI_BOARD_OPERATOR_TOKEN_FILE")
        op_token_file = (
            Path(op_token_file_raw.strip()).expanduser()
            if (op_token_file_raw is not None and op_token_file_raw.strip())
            else None
        )
        skills_raw = os.environ.get("RSI_BOARD_DEFAULT_SKILLS_DIR")
        default_skills_dir: Optional[Path] = (
            Path(skills_raw.strip()).expanduser()
            if (skills_raw is not None and skills_raw.strip())
            else None
        )
        gen1_arch_raw = os.environ.get("RSI_BOARD_GEN1_ARCHIVE_PATH")
        if gen1_arch_raw is not None:
            norm_arch = gen1_arch_raw.strip()
            if norm_arch.lower() in {"", "0", "off", "none", "false", "live"}:
                gen1_archive_path: Optional[Path] = None
            else:
                gen1_archive_path = Path(norm_arch).expanduser()
        else:
            gen1_archive_path = DEFAULT_GEN1_ARCHIVE_PATH if DEFAULT_GEN1_ARCHIVE_PATH.is_file() else None
        return cls(
            host=os.environ.get("RSI_BOARD_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=_parse_int(os.environ.get("RSI_BOARD_PORT"), 24020),
            roots=_parse_roots(os.environ.get("RSI_BOARD_ROOTS"), DEFAULT_SCAN_ROOTS),
            gen2_roots=_parse_roots(os.environ.get("RSI_BOARD_GEN2_ROOTS"), DEFAULT_GEN2_ROOTS),
            gen2_state_dir=gen2_state_dir,
            darvin_repo_dir=darvin_repo_dir,
            darvin_targets_manifest=darvin_targets_manifest,
            darvin_runs_dirs=_parse_roots(
                os.environ.get("RSI_BOARD_DARVIN_RUNS_DIRS"), DEFAULT_DARVIN_RUNS_DIRS
            ),
            rsi_research_dir=rsi_research_dir,
            cockpit_url=(
                os.environ.get("RSI_BOARD_COCKPIT_URL", "http://172.28.4.16:4016").strip()
                or "http://172.28.4.16:4016"
            ).rstrip("/"),
            portfolio_dir=pf_dir,
            egguo_registry_path=eg_path,
            mlebench_source_dir=mle_src_dir,
            bench_ledger_path=ledger_path,
            kaggle_proxy_url=proxy,
            enable_live_kaggle=_parse_bool(os.environ.get("RSI_BOARD_LIVE_KAGGLE"), True),
            enable_auto_summary=_parse_bool(os.environ.get("RSI_BOARD_AUTO_SUMMARY"), False),
            agy_bin=(os.environ.get("RSI_BOARD_AGY_BIN") or "/home/zengzhitao/.local/bin/agy").strip(),
            phanthy_api_url=(
                os.environ.get("RSI_BOARD_PHANTHY_API_URL") or "http://127.0.0.1:8789/v1/chat/completions"
            ).strip(),
            phanthy_api_key_path=(
                Path(os.environ["RSI_BOARD_PHANTHY_API_KEY_PATH"].strip())
                if os.environ.get("RSI_BOARD_PHANTHY_API_KEY_PATH", "").strip()
                else Path.home() / ".config/phanthy-local-api/api-key"
            ),
            summary_primary_model=(
                os.environ.get("RSI_BOARD_SUMMARY_MODEL") or "phanthy.com/deepseek-v4"
            ).strip(),
            summary_fallback_model=(
                os.environ.get("RSI_BOARD_SUMMARY_FALLBACK_MODEL") or "deepseek-v4.1-flash-1017"
            ).strip(),
            run_summary_api_url=(
                os.environ.get("RSI_BOARD_RUN_SUMMARY_URL") or "http://172.28.4.3:4000/v1/chat/completions"
            ).strip(),
            run_summary_model=(
                os.environ.get("RSI_BOARD_RUN_SUMMARY_MODEL") or "qwen4-35b-a3b"
            ).strip(),
            run_summary_env_path=(
                Path(os.environ["RSI_BOARD_RUN_SUMMARY_ENV_PATH"].strip()).expanduser()
                if os.environ.get("RSI_BOARD_RUN_SUMMARY_ENV_PATH", "").strip()
                else DEFAULT_RUN_SUMMARY_ENV_PATH
            ),
            stall_threshold_seconds=_parse_int(
                os.environ.get("RSI_BOARD_STALL_SECONDS"), 1200
            ),
            deadline_warning_seconds=_parse_int(
                os.environ.get("RSI_BOARD_DEADLINE_WARN_SECONDS"), 2700
            ),
            shared_gpu_sched_path=(
                Path(os.environ["RSI_BOARD_GPU_SCHED_PATH"].strip())
                if os.environ.get("RSI_BOARD_GPU_SCHED_PATH", "").strip()
                else Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")
            ),
            kaggle_python=(
                os.environ.get("RSI_BOARD_KAGGLE_PYTHON")
                or "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python"
            ).strip(),
            host_src_path=_resolve_host_src_path(os.environ.get("RSI_BOARD_HOST_SRC")),
            kaggle_owner=(os.environ.get("RSI_BOARD_KAGGLE_OWNER") or "zhitaoz").strip(),
            kaggle_pool_path=kaggle_pool_path,
            operator_token=op_token,
            operator_token_file=op_token_file,
            default_skills_dir=default_skills_dir,
            gen1_archive_path=gen1_archive_path,
        )
