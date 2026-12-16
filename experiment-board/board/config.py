"""Board configuration, shared I/O helpers, contract loader, and owned-submission registry."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import ipaddress
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

T = TypeVar("T")
_BOARD_ROOT, _RSI_LAB = Path(__file__).resolve().parent.parent, Path("/mnt/disk1/zengzhitao/rsi-lab")
_CACHE_DIR = _BOARD_ROOT / ".cache"
DEFAULT_SCAN_ROOTS = ["/mnt/disk3/zengzhitao", "/mnt/zt/disk4"]
DEFAULT_GEN2_ROOTS, DEFAULT_DARVIN_RUNS_DIRS = ["/mnt/zt/disk4"], ["/mnt/disk3/zengzhitao/darvin-rsi", "/mnt/zt/disk4/darvin-rsi"]
DEFAULT_RUNTIME_SNAPSHOTS_DIR = Path("/mnt/zt/disk4/archives/board-runtime-snapshots")
DEFAULT_GEN1_ARCHIVE_PATH = DEFAULT_RUNTIME_SNAPSHOTS_DIR / "gen1_runs_snapshot.json"
DEFAULT_EGGUO_REGISTRY_PATH = DEFAULT_RUNTIME_SNAPSHOTS_DIR / "BASELINE_REGISTRY.json"
DEFAULT_BENCH_LEDGER_PATH = Path("/mnt/disk1/zengzhitao/rsi-research/experiments/ledger.jsonl")
DEFAULT_RUN_SUMMARY_ENV_PATH = Path("/home/zengzhitao/.config/rsi-secrets/rsi-lab-kaggle-provider.env")
DEFAULT_OPERATOR_TOKEN_FILE = Path.home() / ".config/rsi-secrets/board_operator_token"
PRIMARY_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-research/vendor/mle-bench")
FALLBACK_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/benchmarks/sources/mle-bench")
BUILTIN_KAGGLE_DELIVERY_SRC = str(_RSI_LAB / "rsi-system-agent/integrations/kaggle_delivery")
BOARD_CONTRACT_PATH = Path(__file__).resolve().parent / "contracts" / "board_contract.v1.json"
DEFAULT_SKILLS_DIRS = {"kaggle": Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"), "darvin": Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.1/skills")}
_COMPLETE_STATES = frozenset({"complete", "completed", "scored", "submissionstatus.complete"})
_CONTRACT_CACHE: Dict[Path, Dict[str, Any]] = {}


def _normalize_skills_dir(raw: Optional[str | Path]) -> Optional[Path]:
    if raw is None or not str(raw).strip():
        return None
    p = Path(str(raw).strip()).expanduser()
    if not p.is_absolute() and not p.exists():
        cand = Path("/mnt/zt/disk4/runtimes") / p
        if cand.exists():
            p = cand
    if (p / "skills").is_dir() and not (p / "rsi-breakthrough" / "SKILL.md").is_file():
        p = p / "skills"
    return p


file_sig = lambda path: (st.st_mtime_ns, st.st_size) if (st := safe_stat(path)) else (0, 0)
is_better_score = lambda cand, cur, mode="max": True if cur is None else ((cand < cur) if str(mode or "max").lower() == "min" else (cand > cur))
as_dict = lambda val: val if isinstance(val, dict) else {}
owned_doc = lambda path: read_json_dict_tolerant(path) or {}
submission_complete = lambda value: str(value or "").strip().lower() in _COMPLETE_STATES
confirmed_owned_receipts = lambda config: {str(rec["submission_ref"]): rec for rec in registered_owned_receipts(list(config.gen2_roots or ()), config.gen2_state_dir) if rec.get("submission_ref")}
platform_owned_records = lambda standing: {str(s["submission_ref"]): {"score": float(s["public_score"]), "account": str(s.get("account") or "").lower(), "status": s.get("status")} for s in (standing.get("recent_submissions") or ()) if isinstance(s, dict) and s.get("submission_ref") and finite_float(s.get("public_score")) is not None}
def resolve_default_skills_dir(line: str = "kaggle", *, override: Optional[str | Path] = None, frozen_dir: Optional[str | Path] = None) -> Optional[Path]:
    lk = str(line or "kaggle").strip().lower()
    if (p := _normalize_skills_dir(override)) is not None:
        return p if p.is_dir() else None
    if (p := _normalize_skills_dir(frozen_dir)) is not None and p.is_dir():
        return p
    if lk != "darvin" and (p := _normalize_skills_dir(os.environ.get("RSI_SKILLS_DIR"))) is not None:
        return p if p.is_dir() else None
    p = _normalize_skills_dir(DEFAULT_SKILLS_DIRS.get(lk, DEFAULT_SKILLS_DIRS["kaggle"]))
    return p if (p is not None and p.is_dir()) else None


def safe_stat(path: str | Path) -> Optional[os.stat_result]:
    with contextlib.suppress(OSError):
        return os.stat(path)
    return None


def read_json_dict_tolerant(path: Path) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(OSError, ValueError):
        return obj if isinstance(obj := json.loads(Path(path).read_text(encoding="utf-8", errors="replace")), dict) else None
    return None


def read_regular_json_dict(path: Path, max_bytes: int = 0) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(OSError):
        st = Path(path).lstat()
        return None if (not stat.S_ISREG(st.st_mode) or (max_bytes > 0 and st.st_size > max_bytes)) else read_json_dict_tolerant(path)
    return None


def read_tail_bytes(path: str | Path, max_bytes: int) -> Tuple[bytes, int]:
    with contextlib.suppress(OSError):
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            return fh.read(max_bytes), size
    return b"", 0


def is_within_root(target: Path, root: Path) -> bool:
    with contextlib.suppress(OSError):
        return target.resolve().is_relative_to(root.resolve())
    return False


def atomic_write_json_secure(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.chmod(tmp, mode)
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def with_flock(lock_path: Path, fn: Callable[[], T]) -> T:
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def finite_float(val: Any) -> Optional[float]:
    if val is not None and not isinstance(val, bool):
        with contextlib.suppress(TypeError, ValueError):
            return fv if math.isfinite(fv := float(val)) else None
    return None


def safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is not None and not isinstance(val, bool):
        with contextlib.suppress(TypeError, ValueError):
            return int(float(val)) if isinstance(val, str) and "." in val else int(val)
    return default


def parse_iso_epoch(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if math.isfinite(float(raw)) else None
    if not (s := str(raw).strip()):
        return None
    try:
        s = (s.replace(" ", "T") + ":00+00:00") if (len(s) == 16 and s[10] == " ") else ((s[:-1] + "+00:00") if s.endswith("Z") else s)
        dt = datetime.fromisoformat(s)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return finite_float(s)


def load_board_contract(path: Optional[Path] = None) -> Dict[str, Any]:
    p = (Path(path) if path else BOARD_CONTRACT_PATH).resolve()
    return _CONTRACT_CACHE.setdefault(p, json.loads(p.read_text(encoding="utf-8")))


def check_host_preflight_contract(host_pf: Dict[str, Any], *, line: str = "kaggle", requires_pool_routing: bool = False) -> Dict[str, Any]:
    _ = line
    local = load_board_contract()
    lver, lcaps = str(local.get("contract_version") or "1.0.0"), as_dict(local.get("capabilities"))
    hsch, hver, hprod = host_pf.get("contract_schema"), host_pf.get("contract_version"), host_pf.get("producer_version")
    warns, errs = [], []
    if hsch is None and hver is None:
        return {"mode": "legacy_compat", "local_contract_version": lver, "host_contract_version": None, "host_producer_version": str(hprod) if hprod else None, "warnings": warns, "errors": errs}
    if hsch != "rsi-board-contract/v1":
        errs.append(f"host_contract_schema_mismatch: host={hsch!r} board='rsi-board-contract/v1'")
    if not (hv := str(hver or "").strip()):
        errs.append("host_contract_version_missing")
    elif hv.split(".", 1)[0] != lver.split(".", 1)[0]:
        errs.append(f"host_contract_major_version_mismatch: host={hv!r} board={lver!r}")
    elif hv != lver:
        warns.append(f"Host 静态契约版本 ({hv}) 与看板副本 ({lver}) 存在次版本差异，请核对有效参数")
    for cn, mv in (lcaps.items() if isinstance(hcaps := host_pf.get("capabilities"), dict) else ()):
        if not isinstance(got := hcaps.get(cn), int) or isinstance(got, bool) or got < int(mv):
            (errs.append(f"host_capability_unsupported:{cn}") if (cn == "quota_routing_v2" and requires_pool_routing) else warns.append(f"Host 缺少或低于预期能力 {cn} (host={got!r}, expected>={mv})"))
    return {"mode": "versioned", "local_contract_version": lver, "host_contract_version": hv or None, "host_producer_version": str(hprod) if hprod else None, "warnings": warns, "errors": errs}


def registered_owned_receipts(roots: List[str], state_dir: Any) -> List[Dict[str, Any]]:
    _ = roots
    out: List[Dict[str, Any]] = []
    if state_dir and (sd := Path(state_dir)).is_dir():
        for fp in sd.glob("*/host/PUBLIC_LB.json"):
            doc = owned_doc(fp)
            comp = str(doc.get("competition") or "").strip()
            for eid, rec in as_dict(doc.get("records")).items():
                ver = as_dict(as_dict(rec).get("verified"))
                if comp and ver.get("ref") and finite_float(ver.get("score")) is not None:
                    out.append({"competition": comp, "account": str(ver.get("account") or "").lower(), "submission_ref": str(ver["ref"]), "public_score": float(ver["score"]), "observed_at": ver.get("observed_at"), "eval_id": eid, "run_id": fp.parent.parent.name, "outbox": False})
    return out


def is_loopback_host(host: Optional[str]) -> bool:
    if (h := str(host or "").strip().strip("[]").lower()) in {"localhost", "127.0.0.1", "::1"}:
        return True
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(h).is_loopback
    return False


def load_operator_token(configured: Optional[str] = None, token_file: Optional[Path] = None) -> Optional[str]:
    if configured and str(configured).strip():
        return str(configured).strip()
    for p in ([token_file] if token_file is not None else [DEFAULT_OPERATOR_TOKEN_FILE]):
        if p and not (pp := Path(p)).is_symlink() and pp.is_file():
            with contextlib.suppress(OSError):
                if (stat.S_IMODE(pp.stat().st_mode) & 0o077) != 0:
                    continue
                for ln in pp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if (s := ln.strip()) and not s.startswith("#"):
                        if s.startswith(("export RSI_BOARD_OPERATOR_TOKEN=", "RSI_BOARD_OPERATOR_TOKEN=")):
                            s = s.split("=", 1)[1].strip().strip("'\"")
                        if s:
                            return s
    return None


@dataclass(frozen=True)
class BoardConfig:
    host: str = "0.0.0.0"
    port: int = 24020
    roots: List[str] = field(default_factory=lambda: list(DEFAULT_SCAN_ROOTS))
    gen2_roots: List[str] = field(default_factory=lambda: list(DEFAULT_GEN2_ROOTS))
    gen2_state_dir: Optional[Path] = field(default_factory=lambda: Path.home() / ".local/state/gen2-host")
    darvin_repo_dir: Optional[Path] = Path("/mnt/disk1/zengzhitao/darvin-rsi")
    darvin_targets_manifest: Optional[Path] = None
    darvin_runs_dirs: List[str] = field(default_factory=lambda: list(DEFAULT_DARVIN_RUNS_DIRS))
    rsi_research_dir: Optional[Path] = Path("/mnt/zt/disk4/rsi-research")
    cockpit_url: str = "http://172.28.4.16:4016"
    portfolio_dir: Optional[Path] = _RSI_LAB / "local-notes/director-multiline-20261112"
    competition_memory_dir: Optional[Path] = _RSI_LAB / "memory/competitions"
    egguo_registry_path: Optional[Path] = DEFAULT_EGGUO_REGISTRY_PATH
    benchmark_cache_path: Optional[Path] = _CACHE_DIR / "kaggle_live_cache.json"
    standings_history_path: Optional[Path] = _CACHE_DIR / "standings_history.jsonl"
    summary_cache_path: Optional[Path] = _CACHE_DIR / "comp_summaries.json"
    run_summary_cache_path: Optional[Path] = _CACHE_DIR / "run_summaries.json"
    harvest_jobs_path: Optional[Path] = _CACHE_DIR / "harvest_jobs.json"
    harvest_staging_dir: Path = _CACHE_DIR / "harvest-staging"
    launcher_jobs_path: Optional[Path] = _CACHE_DIR / "launcher_jobs.json"
    launcher_plans_path: Optional[Path] = _CACHE_DIR / "launcher_plans.json"
    launcher_views_path: Optional[Path] = _CACHE_DIR / "launcher_views.json"
    launcher_templates_path: Optional[Path] = _CACHE_DIR / "launcher_templates.json"
    launcher_alerts_path: Optional[Path] = _CACHE_DIR / "launcher_alerts.jsonl"
    operator_token: Optional[str] = None
    operator_token_file: Optional[Path] = None
    kaggle_repo_dir: Path = _RSI_LAB / "rsi-system-agent"
    kaggle_tasks_dir: Path = field(default_factory=lambda: Path.home() / ".local/state/gen2-tasks")
    kaggle_output_root: Path = Path("/mnt/zt/disk4/rsi-competition-20261126")
    darvin_output_root: Path = Path("/mnt/zt/disk4/darvin-rsi")
    default_skills_dir: Optional[Path] = None
    dr_health_url: str = "http://127.0.0.1:18795/health"
    mlebench_source_dir: Optional[Path] = field(default_factory=lambda: PRIMARY_MLEBENCH_SOURCE_DIR if PRIMARY_MLEBENCH_SOURCE_DIR.is_dir() else FALLBACK_MLEBENCH_SOURCE_DIR)
    mlebench_data_dir: Optional[Path] = Path("/mnt/disk2/zengzhitao/data/agent-benchmarks/mle-bench")
    bench_ledger_path: Optional[Path] = DEFAULT_BENCH_LEDGER_PATH
    kaggle_python: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python"
    host_src_path: str = BUILTIN_KAGGLE_DELIVERY_SRC
    kaggle_owner: str = "zhitaoz"
    kaggle_pool_path: Optional[Path] = field(default_factory=lambda: Path.home() / ".config/kaggle-pool/pool.json")
    kaggle_proxy_url: Optional[str] = None
    enable_live_kaggle: bool = True
    enable_auto_summary: bool = False
    gen1_archive_path: Optional[Path] = None
    agy_bin: str = "/home/zengzhitao/.local/bin/agy"
    phanthy_api_url: str = "http://127.0.0.1:8789/v1/chat/completions"
    phanthy_api_key_path: Path = field(default_factory=lambda: Path.home() / ".config/phanthy-local-api/api-key")
    summary_primary_model: str = "phanthy.com/deepseek-v4"
    summary_fallback_model: str = "deepseek-v4.1-flash-1214"
    run_summary_api_url: str = "http://172.28.4.3:4000/v1/chat/completions"
    run_summary_model: str = "qwen4-35b-a3b"
    run_summary_env_path: Path = DEFAULT_RUN_SUMMARY_ENV_PATH
    run_summary_timeout_seconds: float = 45.0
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
    shared_gpu_sched_path: Optional[Path] = Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")
    web_dir: Path = _BOARD_ROOT / "web"

    @classmethod
    def from_env(cls) -> "BoardConfig":
        env, kw = os.environ, {}
        for attr, key in (("host", "RSI_BOARD_HOST"), ("cockpit_url", "RSI_BOARD_COCKPIT_URL"), ("agy_bin", "RSI_BOARD_AGY_BIN"), ("phanthy_api_url", "RSI_BOARD_PHANTHY_API_URL"), ("summary_primary_model", "RSI_BOARD_SUMMARY_MODEL"), ("summary_fallback_model", "RSI_BOARD_SUMMARY_FALLBACK_MODEL"), ("run_summary_api_url", "RSI_BOARD_RUN_SUMMARY_URL"), ("run_summary_model", "RSI_BOARD_RUN_SUMMARY_MODEL"), ("kaggle_python", "RSI_BOARD_KAGGLE_PYTHON"), ("kaggle_owner", "RSI_BOARD_KAGGLE_OWNER"), ("operator_token", "RSI_BOARD_OPERATOR_TOKEN")):
            if val := (env.get(key) or "").strip():
                kw[attr] = val.rstrip("/") if attr == "cockpit_url" else val
        for attr, key in (("gen2_state_dir", "RSI_BOARD_GEN2_STATE_DIR"), ("darvin_repo_dir", "RSI_BOARD_DARVIN_REPO"), ("darvin_targets_manifest", "RSI_BOARD_DARVIN_TARGETS_MANIFEST"), ("rsi_research_dir", "RSI_BOARD_RSI_RESEARCH_DIR"), ("portfolio_dir", "RSI_BOARD_PORTFOLIO_DIR"), ("egguo_registry_path", "RSI_BOARD_EGGUO_REGISTRY"), ("mlebench_source_dir", "RSI_BOARD_MLEBENCH_SOURCE"), ("bench_ledger_path", "RSI_BOARD_BENCH_LEDGER"), ("phanthy_api_key_path", "RSI_BOARD_PHANTHY_API_KEY_PATH"), ("run_summary_env_path", "RSI_BOARD_RUN_SUMMARY_ENV_PATH"), ("shared_gpu_sched_path", "RSI_BOARD_GPU_SCHED_PATH"), ("operator_token_file", "RSI_BOARD_OPERATOR_TOKEN_FILE"), ("default_skills_dir", "RSI_BOARD_DEFAULT_SKILLS_DIR")):
            if val := (env.get(key) or "").strip():
                kw[attr] = Path(val).expanduser()
        for attr, key in (("port", "RSI_BOARD_PORT"), ("stall_threshold_seconds", "RSI_BOARD_STALL_SECONDS"), ("deadline_warning_seconds", "RSI_BOARD_DEADLINE_WARN_SECONDS")):
            if (iv := safe_int((env.get(key) or "").strip())) is not None:
                kw[attr] = iv
        for attr, key in (("enable_live_kaggle", "RSI_BOARD_LIVE_KAGGLE"), ("enable_auto_summary", "RSI_BOARD_AUTO_SUMMARY")):
            if val := (env.get(key) or "").strip():
                kw[attr] = val.lower() in {"1", "true", "yes", "on"}
        for attr, key, default in (("roots", "RSI_BOARD_ROOTS", DEFAULT_SCAN_ROOTS), ("gen2_roots", "RSI_BOARD_GEN2_ROOTS", DEFAULT_GEN2_ROOTS), ("darvin_runs_dirs", "RSI_BOARD_DARVIN_RUNS_DIRS", DEFAULT_DARVIN_RUNS_DIRS)):
            if env.get(key):
                kw[attr] = [r.strip() for r in env[key].split(",") if r.strip()] or list(default)
        if proxy := next((v for k in ("RSI_BOARD_KAGGLE_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy") if (v := (env.get(k) or "").strip())), None):
            kw["kaggle_proxy_url"] = proxy
        if pool := (env.get("RSI_KAGGLE_ACCOUNT_POOL") or env.get("RSI_BOARD_KAGGLE_POOL_PATH") or "").strip():
            kw["kaggle_pool_path"] = Path(pool).expanduser()
        kw["host_src_path"] = (env.get("RSI_BOARD_HOST_SRC") or "").strip() or BUILTIN_KAGGLE_DELIVERY_SRC
        arch = env.get("RSI_BOARD_GEN1_ARCHIVE_PATH")
        if arch is not None:
            kw["gen1_archive_path"] = None if arch.strip().lower() in {"", "0", "off", "none", "false", "live"} else Path(arch.strip()).expanduser()
        elif DEFAULT_GEN1_ARCHIVE_PATH.is_file():
            kw["gen1_archive_path"] = DEFAULT_GEN1_ARCHIVE_PATH
        if cdir := (env.get("RSI_BOARD_CACHE_DIR") or "").strip():
            cd = Path(cdir).expanduser()
            kw.update({"benchmark_cache_path": cd / "kaggle_live_cache.json", "standings_history_path": cd / "standings_history.jsonl", "summary_cache_path": cd / "comp_summaries.json", "run_summary_cache_path": cd / "run_summaries.json", "harvest_jobs_path": cd / "harvest_jobs.json", "harvest_staging_dir": cd / "harvest-staging", "launcher_jobs_path": cd / "launcher_jobs.json", "launcher_plans_path": cd / "launcher_plans.json", "launcher_views_path": cd / "launcher_views.json", "launcher_templates_path": cd / "launcher_templates.json", "launcher_alerts_path": cd / "launcher_alerts.jsonl"})
        return cls(**kw)
