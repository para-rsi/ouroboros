"""Configuration loader for RSI Experiment Board."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _parse_roots(raw: str | None) -> List[str]:
    if not raw:
        return ["/mnt/disk3/zengzhitao"]
    roots = [part.strip() for part in raw.split(",") if part.strip()]
    return roots or ["/mnt/disk3/zengzhitao"]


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


@dataclass(frozen=True)
class BoardConfig:
    host: str = "0.0.0.0"
    port: int = 24020
    roots: List[str] = field(default_factory=lambda: ["/mnt/disk3/zengzhitao"])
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
        default_factory=lambda: Path(
            "/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/control/kaggle19-baseline-20261024/BASELINE_REGISTRY.json"
        )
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
    harvest_jobs_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "harvest_jobs.json"
    )
    harvest_staging_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / ".cache" / "harvest-staging"
    )
    mlebench_source_dir: Optional[Path] = field(
        default_factory=_default_mlebench_source_dir
    )
    mlebench_data_dir: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk2/zengzhitao/data/agent-benchmarks/mle-bench")
    )
    bench_ledger_path: Optional[Path] = field(
        default_factory=lambda: DEFAULT_BENCH_LEDGER_PATH
    )
    kaggle_python: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent-eeg-route-20261111/.venv/bin/python"
    host_src_path: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/src"
    kaggle_owner: str = "zhitaoz"
    kaggle_proxy_url: Optional[str] = None
    enable_live_kaggle: bool = True
    enable_auto_summary: bool = False
    agy_bin: str = "/home/zengzhitao/.local/bin/agy"
    phanthy_api_url: str = "http://127.0.0.1:8789/v1/chat/completions"
    phanthy_api_key_path: Path = field(
        default_factory=lambda: Path.home() / ".config/phanthy-local-api/api-key"
    )
    summary_primary_model: str = "phanthy.com/deepseek-v4"
    summary_fallback_model: str = "deepseek-v4.1-flash-1017"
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
    legacy_gpu_sched_path: Optional[Path] = field(
        default_factory=lambda: Path("/mnt/disk3/zengzhitao/rsi-gpu-pool/gpu-sched.json")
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
            else Path(
                "/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/control/kaggle19-baseline-20261024/BASELINE_REGISTRY.json"
            )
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
        return cls(
            host=os.environ.get("RSI_BOARD_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=_parse_int(os.environ.get("RSI_BOARD_PORT"), 24020),
            roots=_parse_roots(os.environ.get("RSI_BOARD_ROOTS")),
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
                or "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent-eeg-route-20261111/.venv/bin/python"
            ).strip(),
            host_src_path=(
                os.environ.get("RSI_BOARD_HOST_SRC")
                or "/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/src"
            ).strip(),
            kaggle_owner=(os.environ.get("RSI_BOARD_KAGGLE_OWNER") or "zhitaoz").strip(),
        )
