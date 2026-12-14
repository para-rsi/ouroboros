"""On-demand lightweight-LLM AI Progress & Trajectory Summary for individual runs and active overview.

Strictly read-only against all experiment run directories (writes ONLY its own
cache file `.cache/run_summaries.json` inside experiment-board). Never reads
host truth directories, lockboxes, or secrets into the LLM prompt.

Model routing:
1. Primary: GPU03 local LAN LiteLLM gateway (`http://172.28.4.3:4000/v1/chat/completions`,
   direct LAN via `ProxyHandler({})`), model `qwen4-35b-a3b`, reading
   `KAGGLE_PHANROUTER_API_KEY` in memory from
   `/home/zengzhitao/.config/rsi-secrets/rsi-lab-kaggle-provider.env`.
2. Automatic Fallback: local `http://127.0.0.1:8789/v1/chat/completions`
   (`ProxyHandler({})`), model `phanthy.com/deepseek-v4` (0-credit free tier,
   reading `~/.config/phanthy-local-api/api-key` in memory), then
   `deepseek-v4.1-flash-1017`.

Credentials are read in memory only and NEVER logged, cached, returned in API
responses, or echoed on error.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.request import ProxyHandler, Request, build_opener

from .config import DEFAULT_RUN_SUMMARY_ENV_PATH

PROMPT_VERSION = "v2"

DEFAULT_RUN_SUMMARY_URL = "http://172.28.4.3:4000/v1/chat/completions"
DEFAULT_RUN_SUMMARY_MODEL = "qwen4-35b-a3b"
DEFAULT_PHANTHY_API_URL = "http://127.0.0.1:8789/v1/chat/completions"
DEFAULT_PHANTHY_KEY_PATH = Path.home() / ".config/phanthy-local-api/api-key"
DEFAULT_FALLBACK_PRIMARY_MODEL = "phanthy.com/deepseek-v4"
DEFAULT_FALLBACK_SECONDARY_MODEL = "deepseek-v4.1-flash-1017"

MAX_LLM_TIMEOUT_SECONDS = 45.0
MAX_EVIDENCE_CHARS = 36000
MAX_NOTES_CHARS = 16000
MAX_FALSIFIED_CHARS = 6000
MAX_PROGRESS_LOG_CHARS = 8000
MAX_PROGRESS_LOG_LINES = 120
MAX_WORK_LOG_CHARS = 4000
ACTIVE_WORK_LOG_WINDOW_SECONDS = 300.0
CONTAINER_PROC_TIMEOUT_SECONDS = 2.0
MAX_RECEIPTS = 10
MAX_ACTIVE_OVERVIEW_RUNS = 8

VALID_HEALTH_VALUES = frozenset({"healthy", "stalled", "needs_attention", "error", "finished"})

DEFAULT_HEALTH_LABELS: Dict[str, str] = {
    "healthy": "正常推进",
    "stalled": "疑似空转",
    "needs_attention": "需关注介入",
    "error": "多次评测报错",
    "finished": "已封盘",
}

SINGLE_RUN_SYSTEM_PROMPT = """你是面向科研/竞赛负责人的「AI 实验进度分析师」。
你的任务：基于给定的单个实验只读状态证据，用简洁、客观的大白话中文总结实验当前状态、进展轨迹、风险和下一步观察点。

必须严格遵守以下规则：
1. 只能输出一个合法 JSON 对象，禁止输出额外说明文字。包含以下 7 个字段：
   - `health`: 枚举值，必须是 `"healthy"`、`"stalled"`、`"needs_attention"`、`"error"`、`"finished"` 之一。
   - `health_label`: 简短中文状态徽章（4~8字，如 `正常推进` / `疑似空转` / `有待答复求助` / `多次评测报错` / `已封盘`）。
   - `headline`: 1~2 句大白话中文，概括整体状态与最关键的得分/进展。
   - `current_work`: 1~2 句大白话中文，说明实验当前正在做什么。
   - `progress_and_findings`: 字符串数组（2~4 条简短要点），说明分数趋势/相比基线变化、已验证增益、已证伪路线或成本/模型调用情况。
   - `risks_and_blockers`: 字符串数组（0~3 条简短要点），说明评测失败、未关闭求助、配额/空转/报错风险；若无明显风险则返回空数组 `[]`。
   - `watch_next`: 1 句简短客观的中文，说明接下来最值得观察什么。
2. 严格基于证据作答，绝对不要编造证据中没有出现的分数、公榜排名或实验结论；若信息不足请如实说明。
3. 清晰区分本地验证分（dev_score/case_mean_score/proxy_score）与公榜分（public_lb_verified），不要混为一谈。
4. 若 `phase` 为 `sealed`/`completed`，`health` 应优先为 `"finished"`（除非明确因故障中断为 `"error"`）。`open_help` 字段是未关闭宿主求助的权威来源：仅当 `open_help` 非空时才标为 `有待答复求助`；若 `open_help` 为空或不存在，说明当前没有待答复求助，禁止把已过期求助或历史笔记中的旧提问当成当前阻塞项。若多次评测/工具报错或 `last_error` 非空且阻断进展，设为 `"error"`；若长时间无新进展或空转，设为 `"stalled"`。
5. 防误判规则（必须遵守）：
   - 当 GPU 利用率瞬时为 0%，但容器内存在活跃 CPU 计算进程（`container_active_processes` 非空）或最近 5 分钟 `work/` 后台日志持续更新（`active_work_logs` 非空）时，属于正常的 CPU 检索、特征工程、评测或后处理，不得判定为「疑似空转」（`stalled`）。
   - 当 `subscription_quota` 中 `quota_limit=0`（且 `policy="pause"`、`low=false`）时，即使 `used_percent` 显示 100%，也属于自动续跑模式，不得报告「暂停风险」或「配额耗尽」。
6. 中文字符串内部如需引号请使用 `「」`，避免使用未转义的英文双引号。"""

OVERVIEW_RUNNING_SYSTEM_PROMPT = """你是面向科研/竞赛负责人的「在跑实验总览分析师」。
你的任务：将当前所有运行中的 Gen 2 实验证据，汇总为一份简洁、一眼看懂的大白话中文全局简报。

必须严格遵守以下规则：
1. 只能输出一个合法 JSON 对象，包含 2 个字段：
   - `digest`: 2~4 句大白话中文全局综述，概括整体推进态势、最亮眼进展以及最需要负责人立刻关注的风险或求助。
   - `runs`: 数组，每个在跑实验对应 1 个对象（必须保留输入的 `run_id`），包含：
     - `run_id`: 原样返回输入的 run_id
     - `health`: `"healthy"` | `"stalled"` | `"needs_attention"` | `"error"` | `"finished"`
     - `health_label`: 4~8 字中文状态徽章
     - `headline`: 1 句大白话（<=60字）概括该实验当前进展与关键分/开销
     - `watch_next`: 1 句极简观察点（<=40字）
2. 严格依据输入证据，绝不编造分数或不存在的报错。
3. GPU 利用率为 0% 但容器有活跃 CPU 进程或近 5 分钟 `work/` 日志持续更新时，属正常 CPU 计算，不得误判为「疑似空转」；`subscription_quota` 中 `quota_limit=0`（且 `policy="pause"`、`low=false`）显示 100% 属自动续跑，不得报告暂停风险。"""


def validate_run_id(run_id: str) -> Optional[str]:
    """Return stripped run_id if safe, else None (blocks traversal / separators / null bytes)."""
    rid = (run_id or "").strip()
    if not rid:
        return None
    if "/" in rid or "\\" in rid or ".." in rid or "\x00" in rid:
        return None
    if rid in {".", ".."}:
        return None
    return rid


_FORBIDDEN_ABSOLUTE_PARTS = frozenset(
    {
        "host_truth",
        "lockbox",
        "sealed",
        "gen2-tasks",
        "_host_snapshot",
    }
)

_FORBIDDEN_RELATIVE_PARTS = frozenset(
    {
        "host_truth",
        "lockbox",
        "sealed",
        "gen2-tasks",
        "_host_snapshot",
        "host",
        "truth",
    }
)


def _is_within_root(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _has_forbidden_path_component(resolved: Path, root_res: Path) -> bool:
    if any(part.lower() in _FORBIDDEN_ABSOLUTE_PARTS for part in resolved.parts):
        return True
    try:
        rel_parts = resolved.relative_to(root_res).parts
    except ValueError:
        return True
    return any(part.lower() in _FORBIDDEN_RELATIVE_PARTS for part in rel_parts)


def _safe_resolve_file(run_dir: Path, rel_path: str) -> Optional[Path]:
    """Resolve rel_path strictly inside run_dir; reject symlinks escaping run_dir or truth/lockbox dirs."""
    try:
        root_res = run_dir.resolve(strict=True)
    except OSError:
        return None
    cand = root_res / rel_path
    try:
        if not cand.exists():
            return None
        resolved = cand.resolve(strict=True)
    except OSError:
        return None
    if not _is_within_root(resolved, root_res):
        return None
    if _has_forbidden_path_component(resolved, root_res):
        return None
    if not resolved.is_file():
        return None
    return resolved


def _safe_resolve_dir(run_dir: Path, rel_path: str) -> Optional[Path]:
    try:
        root_res = run_dir.resolve(strict=True)
    except OSError:
        return None
    cand = root_res / rel_path
    try:
        if not cand.exists():
            return None
        resolved = cand.resolve(strict=True)
    except OSError:
        return None
    if not _is_within_root(resolved, root_res):
        return None
    if _has_forbidden_path_component(resolved, root_res):
        return None
    if not resolved.is_dir():
        return None
    return resolved


def _read_json_within(run_dir: Path, rel_path: str, max_bytes: int = 512 * 1024) -> Optional[Dict[str, Any]]:
    path = _safe_resolve_file(run_dir, rel_path)
    if path is None:
        return None
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes)
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _read_text_bounded(path: Path, max_bytes: int = 128 * 1024) -> str:
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes)
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_text_tail(path: Path, max_bytes: int = 64 * 1024) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read(max_bytes)
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _clip_head_tail(text: str, max_chars: int, head_ratio: float = 0.35) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    sep = "\n... [truncated] ...\n"
    avail = max(80, max_chars - len(sep))
    head_len = max(40, int(avail * head_ratio))
    tail_len = max(40, avail - head_len)
    return s[:head_len].rstrip() + sep + s[-tail_len:].lstrip()


def _clip_tail(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    prefix = "... [truncated] ...\n"
    avail = max(40, max_chars - len(prefix))
    return prefix + s[-avail:].lstrip()


def _round_num(val: Any, digits: int = 6) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _compact_by_model(raw_by_model: Any) -> Dict[str, Any]:
    if not isinstance(raw_by_model, dict):
        return {}
    out: Dict[str, Any] = {}
    for model_name, info in list(raw_by_model.items())[:12]:
        if not isinstance(info, dict):
            continue
        entry: Dict[str, Any] = {}
        if info.get("upstream_mode"):
            entry["mode"] = str(info["upstream_mode"])[:24]
        if isinstance(info.get("requests"), (int, float)):
            entry["requests"] = int(info["requests"])
        if isinstance(info.get("errors"), (int, float)) and int(info["errors"]) > 0:
            entry["errors"] = int(info["errors"])
        usd = _round_num(info.get("usd_spent"), 4)
        if usd is not None:
            entry["usd_spent"] = usd
        out[str(model_name)[:64]] = entry
    return out


def _compact_receipt(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("rb") as fh:
            raw = fh.read(256 * 1024)
        doc = json.loads(raw.decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None

    rec_id = str(doc.get("id") or doc.get("eval_id") or path.stem)
    if len(rec_id) > 28:
        rec_id = rec_id[:28]

    score = None
    for k in ("dev_score", "score", "case_mean_score", "metric_value", "val_score"):
        v = _round_num(doc.get(k), 6)
        if v is not None:
            score = v
            break

    item: Dict[str, Any] = {"id": rec_id}
    if score is not None:
        item["score"] = score
    if isinstance(doc.get("proxy_score"), (int, float)) and not isinstance(doc.get("proxy_score"), bool):
        ps = _round_num(doc.get("proxy_score"), 6)
        if ps is not None:
            item["proxy_score"] = ps
    if isinstance(doc.get("state"), str) and doc["state"].strip():
        item["state"] = doc["state"].strip()[:24]
    elif isinstance(doc.get("status"), str) and doc["status"].strip():
        item["state"] = doc["status"].strip()[:24]

    if isinstance(doc.get("hard_passed"), bool):
        item["hard_passed"] = doc["hard_passed"]
    elif doc.get("cases_hard_passed") is not None and doc.get("cases_total") is not None:
        item["hard_passed"] = f"{doc.get('cases_hard_passed')}/{doc.get('cases_total')}"
    if isinstance(doc.get("delivery_ready"), bool):
        item["delivery_ready"] = doc["delivery_ready"]

    raw_dims = doc.get("dimension_means") or doc.get("dims")
    if isinstance(raw_dims, dict) and raw_dims:
        dims_clean: Dict[str, Any] = {}
        for dk, dv in list(raw_dims.items())[:8]:
            rv = _round_num(dv, 4)
            if rv is not None:
                dims_clean[str(dk)[:32]] = rv
        if dims_clean:
            item["dims"] = dims_clean

    if any(k in doc for k in ("wins", "ties", "losses")):
        item["w_t_l"] = f"{doc.get('wins', 0)}/{doc.get('ties', 0)}/{doc.get('losses', 0)}"
    fr = _round_num(doc.get("failure_rate"), 4)
    if fr is not None and fr > 0:
        item["failure_rate"] = fr

    err = doc.get("error") or doc.get("error_code") or doc.get("failure_reason")
    if err:
        item["error"] = str(err).strip()[:160]
    return item


_VOLATILE_STATUS_KEYS = frozenset(
    {
        "heartbeat",
        "updated_at",
        "elapsed_sec",
        "remaining_sec",
        "eval_intake_closes_in_sec",
        "hours_to_competition_deadline",
        "recent_events",
        "budget",
        "cost_summary",
        "tool_calls",
        "last_tool",
        "subscription_quota",
        "gpu_lease",
        "gpu",
    }
)


def _parse_help_expires_epoch(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def filter_active_open_helps(raw_help: Any, *, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Return ONLY unexpired help entries with phase == 'open'."""
    if not isinstance(raw_help, list) or not raw_help:
        return []
    now_ts = time.time() if now is None else float(now)
    out: List[Dict[str, Any]] = []
    for h in raw_help:
        if not isinstance(h, dict):
            continue
        phase = str(h.get("phase") or "").strip().lower()
        if phase != "open":
            continue
        raw_exp = h.get("expires")
        if raw_exp is not None:
            exp_ts = _parse_help_expires_epoch(raw_exp)
            if exp_ts is not None and exp_ts <= now_ts:
                continue
        item = {
            k: h.get(k)
            for k in ("id", "phase", "blocking", "question", "topic", "expires")
            if h.get(k) is not None
        }
        if item:
            out.append(item)
        if len(out) >= 5:
            break
    return out


def _semantic_status_fingerprint(run_dir: Path, rel_path: str, *, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    doc = _read_json_within(run_dir, rel_path, max_bytes=256 * 1024)
    if doc is None:
        return None
    out: Dict[str, Any] = {}
    for k, v in doc.items():
        if k in _VOLATILE_STATUS_KEYS:
            continue
        if k == "help":
            out["open_help"] = filter_active_open_helps(v, now=now)
        elif k == "notes" and isinstance(v, dict):
            out[k] = {nk: nv for nk, nv in v.items() if nk != "age_sec"}
        elif k == "cost_summary" and isinstance(v, dict):
            out[k] = {ck: cv for ck, cv in v.items() if ck not in {"updated_at", "rate_limit_headers"}}
        else:
            out[k] = v
    return out


def compute_run_evidence_signature(run_dir: Path, *, now: Optional[float] = None) -> str:
    """Fast lightweight signature over semantic status + mtime/size of notes, logs, costs, receipts, and queue.

    Ignores pure heartbeat/clock-tick timestamps in BOARD_SUMMARY.json / LIVE_STATUS.json while
    tracking LIVE_PROGRESS.log, COST_SUMMARY.json, notes, falsified log, receipts, and queue.
    """
    parts: List[Any] = []
    for status_rel in ("BOARD_SUMMARY.json", "LIVE_STATUS.json"):
        sem = _semantic_status_fingerprint(run_dir, status_rel, now=now)
        if sem is not None:
            parts.append((status_rel, sem))

    watched_files = (
        "COST_SUMMARY.json",
        "RUN_MANIFEST.json",
        "STATE.json",
        "work/NOTES.md",
        "trajectory/NOTES.md",
        "work/FALSIFIED.md",
        "LIVE_PROGRESS.log",
        "dev_bridge_audit.jsonl",
        "run/live/BOARD.md",
    )
    for rel in watched_files:
        p = _safe_resolve_file(run_dir, rel)
        if p is not None:
            try:
                st = p.stat()
                parts.append((rel, st.st_size, st.st_mtime_ns))
            except OSError:
                continue

    rec_dir = _safe_resolve_dir(run_dir, "eval_receipts")
    if rec_dir is not None:
        rec_items: List[Tuple[int, str, int]] = []
        try:
            for child in rec_dir.iterdir():
                if not child.name.endswith(".json"):
                    continue
                resolved = _safe_resolve_file(run_dir, f"eval_receipts/{child.name}")
                if resolved is None:
                    continue
                st = resolved.stat()
                rec_items.append((st.st_mtime_ns, child.name, st.st_size))
        except OSError:
            pass
        rec_items.sort(reverse=True)
        for mtime_ns, name, sz in rec_items[:MAX_RECEIPTS]:
            parts.append((f"eval_receipts/{name}", sz, mtime_ns))

    q_dir = _safe_resolve_dir(run_dir, "work/queue")
    if q_dir is not None:
        try:
            q_names = sorted(c.name for c in q_dir.iterdir() if not c.name.startswith("."))[:50]
            if q_names:
                parts.append(("work/queue", q_names))
        except OSError:
            pass

    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


_PROGRESS_NOISE_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?\[(?:SUMMARY|TELEMETRY|HEARTBEAT|METRICS?|KEEPALIVE|PING)\](?:\s|$)",
    re.IGNORECASE,
)
_PROGRESS_TELEMETRY_EGRESS_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?\[EGRESS\].*(?:telemetry|silent[_-]?block|heartbeat)",
    re.IGNORECASE,
)
_SAFE_CONTAINER_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_CMD_SECRET_RE = re.compile(
    r"((?:--?(?:api[-_]?key|token|secret|password)|(?:API_KEY|TOKEN|SECRET|PASSWORD))\s*[=:]\s*)\S+",
    re.IGNORECASE,
)
_TERMINAL_RUN_PHASES = frozenset({"sealed", "completed", "exited", "expired", "aborted", "failed", "finished"})
_SKIP_WORK_SCAN_DIRS = frozenset({"__pycache__", "node_modules", ".git", ".pi", ".venv", "venv"})


def _is_progress_noise_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return True
    if _PROGRESS_NOISE_RE.match(s):
        return True
    if _PROGRESS_TELEMETRY_EGRESS_RE.match(s):
        return True
    return False


def filter_progress_log_lines(lines: Sequence[str]) -> List[str]:
    """Filter out pure [SUMMARY] heartbeat and telemetry noise lines before truncation."""
    non_empty = [ln.rstrip() for ln in lines if ln and ln.strip()]
    if not non_empty:
        return []
    filtered = [ln for ln in non_empty if not _is_progress_noise_line(ln)]
    if filtered:
        return filtered
    return non_empty[-3:]


def _sanitize_proc_cmd(cmd: str, max_len: int = 120) -> str:
    cleaned = _CMD_SECRET_RE.sub(r"\1<redacted>", (cmd or "").strip())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _query_container_active_processes(
    container_ref: Optional[str],
    *,
    timeout: float = CONTAINER_PROC_TIMEOUT_SECONDS,
    max_procs: int = 12,
) -> List[Dict[str, Any]]:
    """Read-only lightweight snapshot of non-zero CPU processes inside a running container.

    Silently degrades to [] if the container is not running, docker is unavailable, or the
    query times out.
    """
    ref = str(container_ref or "").strip()
    if not ref or not _SAFE_CONTAINER_REF_RE.match(ref):
        return []
    try:
        proc = subprocess.run(
            ["docker", "top", ref, "-eo", "pid,pcpu,etime,stat,args"],
            capture_output=True,
            text=True,
            timeout=max(0.5, float(timeout)),
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError, OSError):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []

    rows: List[Dict[str, Any]] = []
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split(None, 4)
        if len(parts) < 5:
            continue
        pid_s, pcpu_s, etime_s, stat_s, args_s = parts
        try:
            cpu_pct = float(pcpu_s)
        except ValueError:
            continue
        if not math.isfinite(cpu_pct) or cpu_pct <= 0.0:
            continue
        rows.append(
            {
                "pid": pid_s[:16],
                "cpu_pct": round(cpu_pct, 1),
                "elapsed": etime_s[:24],
                "stat": stat_s[:16],
                "cmd": _sanitize_proc_cmd(args_s),
            }
        )
    rows.sort(key=lambda item: float(item.get("cpu_pct") or 0.0), reverse=True)
    return rows[:max_procs]


def _collect_active_work_logs(
    run_dir: Path,
    *,
    now: Optional[float] = None,
    window_seconds: float = ACTIVE_WORK_LOG_WINDOW_SECONDS,
    max_total_chars: int = MAX_WORK_LOG_CHARS,
    max_files: int = 4,
    max_depth: int = 3,
    max_scan_entries: int = 2000,
) -> List[Dict[str, Any]]:
    """Collect tails of work/**/*.log files modified within the last `window_seconds`.

    Uses breadth-first traversal so top-level work/*.log files are always discovered before
    deep subdirectories. Strictly read-only; skips hidden/forbidden dirs and validates every
    file via `_safe_resolve_file` so lockbox/truth/escaping symlinks are always excluded.
    """
    work_dir = _safe_resolve_dir(run_dir, "work")
    if work_dir is None:
        return []

    now_ts = time.time() if now is None else float(now)
    cutoff = now_ts - max(1.0, float(window_seconds))
    candidates: List[Tuple[float, int, str, Path]] = []
    visited = 0
    queue: List[Tuple[Path, str, int]] = [(work_dir, "", 0)]
    head = 0

    while head < len(queue) and visited < max_scan_entries:
        cur_dir, rel_prefix, depth = queue[head]
        head += 1
        try:
            entries = list(os.scandir(cur_dir))
        except OSError:
            continue
        for entry in entries:
            if visited >= max_scan_entries:
                break
            visited += 1
            name = entry.name
            if not name or name.startswith("."):
                continue
            low = name.lower()
            if low in _FORBIDDEN_RELATIVE_PARTS or low in _FORBIDDEN_ABSOLUTE_PARTS:
                continue
            rel_path = f"{rel_prefix}/{name}" if rel_prefix else name
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < max_depth and low not in _SKIP_WORK_SCAN_DIRS:
                        queue.append((Path(entry.path), rel_path, depth + 1))
                    continue
            except OSError:
                continue
            if not low.endswith(".log"):
                continue
            resolved = _safe_resolve_file(run_dir, f"work/{rel_path}")
            if resolved is None:
                continue
            try:
                st = resolved.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_mtime < cutoff:
                continue
            candidates.append((st.st_mtime, int(st.st_size), f"work/{rel_path}", resolved))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_files]
    per_file_budget = max(300, int(max_total_chars) // max(1, len(selected)))
    remaining_budget = max(300, int(max_total_chars))

    out: List[Dict[str, Any]] = []
    for mtime, size_bytes, rel_path, resolved in selected:
        if remaining_budget < 200:
            break
        raw_tail = _read_text_tail(resolved, max_bytes=32 * 1024)
        if not raw_tail.strip():
            continue
        cap = min(per_file_budget, remaining_budget)
        clipped = _clip_tail(raw_tail, cap)
        if not clipped:
            continue
        remaining_budget -= len(clipped)
        out.append(
            {
                "path": rel_path,
                "age_sec": max(0, int(round(now_ts - mtime))),
                "size_bytes": size_bytes,
                "tail": clipped,
            }
        )
    return out


def build_run_evidence_digest(
    run_dir: Path,
    *,
    run_id: Optional[str] = None,
    run_meta: Optional[Dict[str, Any]] = None,
    max_chars: int = MAX_EVIDENCE_CHARS,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, bounded (~4-8 KB) evidence dict for one run.

    Reads ONLY whitelisted status/notes/receipts/log files inside `run_dir`.
    Never reads host truth dirs, lockboxes, `_host_snapshot`, or secrets.
    """
    board = _read_json_within(run_dir, "BOARD_SUMMARY.json") or {}
    live = _read_json_within(run_dir, "LIVE_STATUS.json") or {}
    manifest = _read_json_within(run_dir, "RUN_MANIFEST.json") or {}
    cost_file = _read_json_within(run_dir, "COST_SUMMARY.json") or {}
    meta = run_meta if isinstance(run_meta, dict) else {}

    eff_run_id = str(
        run_id
        or live.get("run_id")
        or board.get("run_id")
        or manifest.get("run_id")
        or meta.get("run_id")
        or run_dir.name
    )

    is_gen2 = bool(board or live or manifest)
    evidence: Dict[str, Any] = {
        "run_id": eff_run_id,
        "competition": str(
            meta.get("competition")
            or manifest.get("competition")
            or manifest.get("task")
            or "unknown"
        )[:96],
        "line": str(meta.get("line") or ("darvin" if "darvin" in eff_run_id.lower() else "kaggle"))[:24],
    }

    if is_gen2:
        phase = live.get("phase") or board.get("phase") or meta.get("phase") or "unknown"
        evidence["phase"] = str(phase)[:32]
        if meta.get("effective_status"):
            evidence["effective_status"] = str(meta["effective_status"])[:32]
        if board.get("summary"):
            evidence["board_summary_line"] = str(board["summary"])[:160]
        if manifest.get("mode") or meta.get("mode"):
            evidence["mode"] = str(manifest.get("mode") or meta.get("mode"))[:32]
        if manifest.get("worker") or meta.get("worker"):
            evidence["worker"] = str(manifest.get("worker") or meta.get("worker"))[:32]
        if isinstance(board.get("direction"), (int, float)):
            evidence["direction"] = "max" if board["direction"] >= 0 else "min"

        elapsed_s = live.get("elapsed_sec") if live.get("elapsed_sec") is not None else meta.get("elapsed_sec")
        rem_s = live.get("remaining_sec") if live.get("remaining_sec") is not None else board.get("remaining_sec")
        if _round_num(elapsed_s, 1) is not None:
            evidence["elapsed_min"] = round(float(elapsed_s) / 60.0, 1)
        if _round_num(rem_s, 1) is not None:
            evidence["remaining_min"] = round(float(rem_s) / 60.0, 1)

        budget = live.get("budget") or board.get("budget") or {}
        if isinstance(budget, dict) and budget:
            evidence["budget"] = {
                k: _round_num(budget.get(k), 4) if k in {"spent", "reserved", "remaining", "unknown"} else budget.get(k)
                for k in ("spent", "remaining", "requests", "max_requests", "terminal")
                if budget.get(k) is not None
            }

        cost = (
            cost_file
            or (live.get("cost_summary") if isinstance(live.get("cost_summary"), dict) else None)
            or (board.get("cost_summary") if isinstance(board.get("cost_summary"), dict) else None)
            or {}
        )
        if isinstance(cost, dict) and cost:
            cost_block: Dict[str, Any] = {}
            for k in ("upstream_mode", "model", "requests", "errors"):
                if cost.get(k) is not None:
                    cost_block[k] = cost[k]
            for k in ("usd_spent", "usd_budget"):
                v = _round_num(cost.get(k), 4)
                if v is not None:
                    cost_block[k] = v
            by_model = _compact_by_model(cost.get("by_model"))
            if by_model:
                cost_block["by_model"] = by_model
            if cost_block:
                evidence["cost"] = cost_block

        sub_quota = live.get("subscription_quota") or board.get("subscription_quota")
        if isinstance(sub_quota, dict) and any(
            sub_quota.get(k) is not None for k in ("used_percent", "quota_limit", "low", "pause_until")
        ):
            evidence["subscription_quota"] = {
                k: sub_quota.get(k)
                for k in ("policy", "used_percent", "quota_limit", "low", "pause_until")
                if sub_quota.get(k) is not None
            }

        eval_q = live.get("eval_queue") or board.get("eval_queue")
        if isinstance(eval_q, dict) and eval_q:
            evidence["eval_queue"] = eval_q

        dev_champ = live.get("dev_champion") or board.get("dev_champion")
        if isinstance(dev_champ, dict) and dev_champ:
            champ_out: Dict[str, Any] = {}
            if dev_champ.get("id"):
                champ_out["id"] = str(dev_champ["id"])[:28]
            if _round_num(dev_champ.get("dev_score"), 6) is not None:
                champ_out["dev_score"] = _round_num(dev_champ.get("dev_score"), 6)
            if _round_num(dev_champ.get("proxy_score"), 6) is not None:
                champ_out["proxy_score"] = _round_num(dev_champ.get("proxy_score"), 6)
            if dev_champ.get("state"):
                champ_out["state"] = str(dev_champ["state"])[:24]
            if isinstance(dev_champ.get("delivery"), dict):
                champ_out["delivery"] = {
                    k: dev_champ["delivery"].get(k)
                    for k in (
                        "delivery_ready",
                        "probe_ok",
                        "cases_hard_passed",
                        "cases_total",
                        "cases_with_valid_docx",
                        "docker_build_ok",
                        "offline_schema_passed",
                        "failure_reason",
                    )
                    if dev_champ["delivery"].get(k) is not None
                }
            if champ_out:
                evidence["dev_champion"] = champ_out

        pub_lb = live.get("public_lb_verified") or board.get("public_lb_verified")
        if pub_lb:
            evidence["public_lb_verified"] = pub_lb

        raw_help = board.get("help") or live.get("help") or []
        open_helps = filter_active_open_helps(raw_help, now=now)
        if open_helps:
            evidence["open_help"] = open_helps

        last_err = live.get("last_error") or board.get("last_error")
        if last_err:
            evidence["last_error"] = str(last_err)[:300]

        diags = board.get("diagnostics") or live.get("diagnostics") or []
        if isinstance(diags, list) and diags:
            evidence["diagnostics"] = [str(x)[:120] for x in diags[:8]]

        tool_errs = live.get("tool_errors") or board.get("tool_errors")
        if isinstance(tool_errs, dict) and tool_errs:
            evidence["tool_errors"] = tool_errs

        if live.get("last_tool"):
            evidence["last_tool"] = str(live["last_tool"])[:64]

        cb = board.get("submit_circuit_breaker") or live.get("submit_circuit_breaker")
        if isinstance(cb, dict) and cb.get("open"):
            evidence["submit_circuit_breaker"] = {
                "open": True,
                "reason": str(cb.get("reason") or "")[:120],
            }
    else:
        # Gen 1 run fallback (strictly read-only inside run_dir)
        state = _read_json_within(run_dir, "STATE.json") or {}
        evidence["phase"] = str(state.get("phase") or state.get("status") or meta.get("effective_status") or "unknown")[:32]
        if meta.get("effective_status"):
            evidence["effective_status"] = str(meta["effective_status"])[:32]
        for k in ("baseline_score", "best_local_score", "best_deliverable_score", "best_public_score", "cost_usd", "model_requests"):
            if meta.get(k) is not None:
                evidence[k] = meta[k]
        if state.get("last_error") or state.get("error"):
            evidence["last_error"] = str(state.get("last_error") or state.get("error"))[:300]
        board_md = _safe_resolve_file(run_dir, "run/live/BOARD.md")
        if board_md is not None:
            btxt = _read_text_tail(board_md, max_bytes=32 * 1024)
            if btxt.strip():
                evidence["board_md_tail"] = _clip_tail(btxt, 1500)

    # Latest eval receipts (up to 10 by mtime)
    rec_dir = _safe_resolve_dir(run_dir, "eval_receipts")
    if rec_dir is not None:
        rec_files: List[Tuple[int, Path]] = []
        try:
            for child in rec_dir.iterdir():
                if not child.name.endswith(".json"):
                    continue
                resolved = _safe_resolve_file(run_dir, f"eval_receipts/{child.name}")
                if resolved is not None:
                    rec_files.append((resolved.stat().st_mtime_ns, resolved))
        except OSError:
            pass
        rec_files.sort(key=lambda t: t[0], reverse=True)
        receipts: List[Dict[str, Any]] = []
        for _, rpath in rec_files[:MAX_RECEIPTS]:
            item = _compact_receipt(rpath)
            if item is not None:
                receipts.append(item)
        if receipts:
            evidence["eval_receipts"] = receipts

    # work/NOTES.md (fallback trajectory/NOTES.md) <= MAX_NOTES_CHARS (16,000)
    notes_file = _safe_resolve_file(run_dir, "work/NOTES.md") or _safe_resolve_file(run_dir, "trajectory/NOTES.md")
    if notes_file is not None:
        notes_raw = _read_text_bounded(notes_file, max_bytes=256 * 1024)
        if notes_raw.strip():
            evidence["notes_excerpt"] = _clip_head_tail(notes_raw, MAX_NOTES_CHARS)

    # work/FALSIFIED.md tail <= MAX_FALSIFIED_CHARS (6,000)
    falsified_file = _safe_resolve_file(run_dir, "work/FALSIFIED.md")
    if falsified_file is not None:
        fals_raw = _read_text_tail(falsified_file, max_bytes=128 * 1024)
        if fals_raw.strip():
            evidence["falsified_tail"] = _clip_tail(fals_raw, MAX_FALSIFIED_CHARS)

    # LIVE_PROGRESS.log filtered of pure [SUMMARY]/telemetry noise, trimmed <= MAX_PROGRESS_LOG_CHARS (8,000)
    prog_file = _safe_resolve_file(run_dir, "LIVE_PROGRESS.log")
    if prog_file is not None:
        prog_raw = _read_text_tail(prog_file, max_bytes=256 * 1024)
        lines = filter_progress_log_lines(prog_raw.splitlines())
        if lines:
            tail_joined = "\n".join(lines[-MAX_PROGRESS_LOG_LINES:])
            evidence["live_progress_tail"] = _clip_tail(tail_joined, MAX_PROGRESS_LOG_CHARS)

    # Optional: recently written background work/**/*.log files (last 5 minutes, <= 4,000 chars total)
    work_logs = _collect_active_work_logs(run_dir, now=now)
    if work_logs:
        evidence["active_work_logs"] = work_logs

    # Optional: lightweight container active CPU process snapshot (read-only, silent fallback on failure)
    eff_phase = str(evidence.get("phase") or "").strip().lower()
    if eff_phase not in _TERMINAL_RUN_PHASES:
        gpu_lease = board.get("gpu_lease") if isinstance(board.get("gpu_lease"), dict) else {}
        container_ref = (
            meta.get("container_id")
            or meta.get("container_name")
            or live.get("container_id")
            or live.get("container_name")
            or board.get("container_id")
            or board.get("container_name")
            or gpu_lease.get("container_id")
            or gpu_lease.get("container_name")
        )
        active_procs = _query_container_active_processes(container_ref)
        if active_procs:
            evidence["container_active_processes"] = active_procs

    # Optional: dev_bridge_audit.jsonl line count only
    audit_file = _safe_resolve_file(run_dir, "dev_bridge_audit.jsonl")
    if audit_file is not None:
        try:
            with audit_file.open("rb") as fh:
                line_count = sum(1 for ln in fh if ln.strip())
            evidence["dev_bridge_audit_lines"] = line_count
        except OSError:
            pass

    # Optional: work/queue/ filenames only
    q_dir = _safe_resolve_dir(run_dir, "work/queue")
    if q_dir is not None:
        try:
            q_files = sorted(c.name for c in q_dir.iterdir() if not c.name.startswith("."))[:20]
            if q_files:
                evidence["work_queue_files"] = q_files
        except OSError:
            pass

    return _enforce_evidence_budget(evidence, max_chars=max_chars)


def _enforce_evidence_budget(evidence: Dict[str, Any], *, max_chars: int = MAX_EVIDENCE_CHARS) -> Dict[str, Any]:
    """Ensure serialized JSON evidence stays strictly within `max_chars`."""
    cap = max(1500, int(max_chars))

    def _size(obj: Dict[str, Any]) -> int:
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))

    if _size(evidence) <= cap:
        return evidence

    trimmed = dict(evidence)

    def _trim_work_logs(max_tail_per_log: int, max_items: int) -> None:
        raw_wl = trimmed.get("active_work_logs")
        if not isinstance(raw_wl, list) or not raw_wl:
            return
        shrunk: List[Dict[str, Any]] = []
        for entry in raw_wl[:max_items]:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            if isinstance(item.get("tail"), str) and len(item["tail"]) > max_tail_per_log:
                item["tail"] = _clip_tail(item["tail"], max_tail_per_log)
            shrunk.append(item)
        trimmed["active_work_logs"] = shrunk

    # Tier 1: proportional shrink preserving large single-run budgets while respecting tight caps
    for key, limit in (
        ("live_progress_tail", min(5000, max(1200, int(cap * 0.20)))),
        ("notes_excerpt", min(10000, max(1000, int(cap * 0.35)))),
        ("falsified_tail", min(4000, max(700, int(cap * 0.15)))),
        ("board_md_tail", min(2000, max(700, int(cap * 0.12)))),
    ):
        if _size(trimmed) <= cap:
            return trimmed
        val = trimmed.get(key)
        if isinstance(val, str) and len(val) > limit:
            trimmed[key] = _clip_tail(val, limit) if key != "notes_excerpt" else _clip_head_tail(val, limit)

    if _size(trimmed) > cap and "active_work_logs" in trimmed:
        _trim_work_logs(min(900, max(300, int(cap * 0.08))), 3)

    if _size(trimmed) > cap and isinstance(trimmed.get("eval_receipts"), list) and len(trimmed["eval_receipts"]) > 5:
        trimmed["eval_receipts"] = trimmed["eval_receipts"][:5]

    # Tier 2: tighter fallback for compact budgets (e.g., multi-run overview mode)
    for key, limit in (
        ("live_progress_tail", min(1800, max(400, int(cap * 0.12)))),
        ("notes_excerpt", min(3000, max(400, int(cap * 0.18)))),
        ("falsified_tail", min(1200, max(300, int(cap * 0.08)))),
    ):
        if _size(trimmed) <= cap:
            return trimmed
        val = trimmed.get(key)
        if isinstance(val, str) and len(val) > limit:
            trimmed[key] = _clip_tail(val, limit)

    if _size(trimmed) > cap and "active_work_logs" in trimmed:
        _trim_work_logs(300, 2)

    if _size(trimmed) > cap:
        for drop_key in (
            "active_work_logs",
            "container_active_processes",
            "live_progress_tail",
            "falsified_tail",
            "notes_excerpt",
            "eval_receipts",
        ):
            if drop_key in trimmed:
                del trimmed[drop_key]
            if _size(trimmed) <= cap:
                break

    return trimmed


def strip_thinking_and_fences(text: str) -> str:
    """Strip <think>...</think> reasoning blocks and markdown code fences cleanly."""
    cleaned = str(text or "").strip()
    # Remove closed <think>...</think> blocks
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    # If an unclosed <think> block precedes JSON, drop up to the first '{'
    if re.search(r"<think>", cleaned, flags=re.IGNORECASE):
        brace_pos = cleaned.find("{")
        if brace_pos >= 0:
            cleaned = cleaned[brace_pos:].strip()
        else:
            cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    # Extract fenced ```json ... ``` or ``` ... ``` block if present
    fence_m = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_m:
        cleaned = fence_m.group(1).strip()
    return cleaned


def parse_llm_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from LLM output after stripping thinking tags & code fences."""
    cleaned = strip_thinking_and_fences(text)
    if not cleaned:
        return None
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    # Fallback: scan candidate '{' offsets with JSONDecoder.raw_decode
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        pos = cleaned.find("{", idx)
        if pos < 0:
            break
        try:
            obj, _ = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        idx = pos + 1
    return None


def _clean_str_list(val: Any, *, max_items: int, max_len: int = 240) -> List[str]:
    if isinstance(val, str):
        s = val.strip()
        return [s[:max_len]] if s else []
    if not isinstance(val, list):
        return []
    out: List[str] = []
    for item in val:
        s = str(item or "").strip()
        if s:
            out.append(s[:max_len])
        if len(out) >= max_items:
            break
    return out


def validate_run_summary_payload(obj: Any) -> Optional[Dict[str, Any]]:
    """Validate and normalize the structured 7-field single-run summary JSON."""
    if not isinstance(obj, dict):
        return None
    health = str(obj.get("health") or "").strip().lower()
    if health not in VALID_HEALTH_VALUES:
        return None
    health_label = str(obj.get("health_label") or "").strip()[:32] or DEFAULT_HEALTH_LABELS[health]
    headline = str(obj.get("headline") or "").strip()[:320]
    current_work = str(obj.get("current_work") or "").strip()[:320]
    watch_next = str(obj.get("watch_next") or "").strip()[:260]
    progress = _clean_str_list(obj.get("progress_and_findings"), max_items=4, max_len=240)
    risks = _clean_str_list(obj.get("risks_and_blockers"), max_items=3, max_len=240)

    if not headline or not current_work or not watch_next or not progress:
        return None

    return {
        "health": health,
        "health_label": health_label,
        "headline": headline,
        "current_work": current_work,
        "progress_and_findings": progress,
        "risks_and_blockers": risks,
        "watch_next": watch_next,
    }


def validate_overview_digest_payload(
    obj: Any,
    active_runs_meta: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Validate and normalize the overview running-runs AI digest JSON."""
    if not isinstance(obj, dict):
        return None
    digest = str(obj.get("digest") or "").strip()[:800]
    raw_runs = obj.get("runs")
    if not digest or not isinstance(raw_runs, list):
        return None

    by_id: Dict[str, Dict[str, Any]] = {}
    for item in raw_runs:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("run_id") or "").strip()
        if not rid:
            continue
        health = str(item.get("health") or "healthy").strip().lower()
        if health not in VALID_HEALTH_VALUES:
            health = "needs_attention"
        health_label = str(item.get("health_label") or "").strip()[:24] or DEFAULT_HEALTH_LABELS[health]
        headline = str(item.get("headline") or "").strip()[:240]
        watch_next = str(item.get("watch_next") or "").strip()[:180]
        if headline:
            by_id[rid] = {
                "run_id": rid,
                "health": health,
                "health_label": health_label,
                "headline": headline,
                "watch_next": watch_next,
            }

    if not by_id:
        return None

    merged_runs: List[Dict[str, Any]] = []
    for meta in active_runs_meta:
        rid = str(meta.get("run_id") or "")
        ai_item = by_id.get(rid)
        champ = meta.get("dev_champion") if isinstance(meta.get("dev_champion"), dict) else {}
        cost = meta.get("cost_summary") if isinstance(meta.get("cost_summary"), dict) else {}
        merged_runs.append(
            {
                "run_id": rid,
                "competition": meta.get("competition"),
                "line": meta.get("line"),
                "phase": meta.get("phase"),
                "dev_score": champ.get("dev_score"),
                "usd_spent": cost.get("usd_spent"),
                "remaining_sec": meta.get("remaining_sec"),
                "health": ai_item["health"] if ai_item else "needs_attention",
                "health_label": ai_item["health_label"] if ai_item else "待核查",
                "headline": ai_item["headline"] if ai_item else str(meta.get("summary_text") or "运行中"),
                "watch_next": ai_item["watch_next"] if ai_item else "",
            }
        )

    return {
        "digest": digest,
        "runs": merged_runs,
    }


def _normalize_chat_endpoint(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _read_key_from_env_file(env_path: Path, var_name: str) -> Optional[str]:
    """Read a single key from a KEY=VALUE env file in memory only."""
    try:
        if not env_path.is_file():
            return None
        for ln in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[len("export ") :].strip()
            if "=" not in s:
                continue
            k, _, v = s.partition("=")
            if k.strip() == var_name:
                clean = v.strip().strip('"').strip("'")
                return clean or None
    except OSError:
        return None
    return None


def _read_primary_creds(
    *,
    primary_url: Optional[str] = None,
    primary_env_path: Optional[Path] = None,
) -> Optional[Tuple[str, str]]:
    """Read primary GPU03 LiteLLM endpoint + KAGGLE_PHANROUTER_API_KEY in memory only."""
    raw_url = (
        primary_url
        or os.environ.get("RSI_BOARD_RUN_SUMMARY_URL")
        or DEFAULT_RUN_SUMMARY_URL
    )
    endpoint = _normalize_chat_endpoint(raw_url)
    if not endpoint:
        return None
    key = (
        os.environ.get("RSI_BOARD_RUN_SUMMARY_API_KEY")
        or os.environ.get("KAGGLE_PHANROUTER_API_KEY")
        or ""
    ).strip()
    if not key:
        env_p = Path(primary_env_path or DEFAULT_RUN_SUMMARY_ENV_PATH).expanduser()
        key = _read_key_from_env_file(env_p, "KAGGLE_PHANROUTER_API_KEY") or ""
    if not key:
        return None
    return endpoint, key


def _read_phanthy_fallback_creds(
    *,
    phanthy_url: Optional[str] = None,
    phanthy_key_path: Optional[Path] = None,
) -> Optional[Tuple[str, str]]:
    """Read local 127.0.0.1:8789 PhancyCode endpoint + key in memory only."""
    raw_url = (
        phanthy_url
        or os.environ.get("RSI_BOARD_PHANTHY_API_URL")
        or DEFAULT_PHANTHY_API_URL
    )
    endpoint = _normalize_chat_endpoint(raw_url)
    if not endpoint:
        return None
    key = os.environ.get("RSI_BOARD_PHANTHY_API_KEY", "").strip()
    if not key:
        kp = Path(phanthy_key_path or DEFAULT_PHANTHY_KEY_PATH).expanduser()
        try:
            if kp.is_file():
                key = kp.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return None
    if not key:
        return None
    return endpoint, key


def default_chat_transport(
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> Tuple[Optional[str], Optional[str]]:
    """Direct-LAN / loopback HTTP POST to an OpenAI-compatible chat/completions endpoint.

    Uses `ProxyHandler({})` (NO proxy). Returns `(content_text, err_code)` where
    `err_code` is strictly a safe enum string (`timeout`, `http_error`, `network_error`,
    `bad_payload`) and NEVER contains credentials or raw upstream error text.
    """
    is_qwen = "qwen" in (model or "").lower()
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 1200 if is_qwen else 2048,
    }
    if is_qwen:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["response_format"] = {"type": "json_object"}
    req = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "rsi-board-run-summary/1.0",
        },
        method="POST",
    )
    opener = build_opener(ProxyHandler({}))
    eff_timeout = max(1.0, min(float(timeout), MAX_LLM_TIMEOUT_SECONDS))
    try:
        with opener.open(req, timeout=eff_timeout) as resp:
            raw_bytes = resp.read(256 * 1024)
        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except (socket.timeout, TimeoutError):
        return None, "timeout"
    except urllib.error.HTTPError:
        return None, "http_error"
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return None, "timeout"
        return None, "network_error"
    except (http.client.HTTPException, OSError, ValueError):
        return None, "network_error"

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        return None, "bad_payload"
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return None, "bad_payload"
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content, None
    return None, "bad_payload"


class RunSummaryStore:
    """On-demand AI Progress & Trajectory Summary generator with mtime/size-signature cache."""

    def __init__(
        self,
        *,
        cache_path: Optional[Path] = None,
        primary_url: Optional[str] = None,
        primary_model: Optional[str] = None,
        primary_env_path: Optional[Path] = None,
        phanthy_api_url: Optional[str] = None,
        phanthy_api_key_path: Optional[Path] = None,
        fallback_primary_model: str = DEFAULT_FALLBACK_PRIMARY_MODEL,
        fallback_secondary_model: str = DEFAULT_FALLBACK_SECONDARY_MODEL,
        timeout_seconds: float = MAX_LLM_TIMEOUT_SECONDS,
        transport: Callable[[str, str, str, str, str, float], Tuple[Optional[str], Optional[str]]] = default_chat_transport,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cache_path = cache_path
        self._primary_url = primary_url
        self._primary_model = (
            primary_model
            or os.environ.get("RSI_BOARD_RUN_SUMMARY_MODEL")
            or DEFAULT_RUN_SUMMARY_MODEL
        ).strip()
        self._primary_env_path = primary_env_path or DEFAULT_RUN_SUMMARY_ENV_PATH
        self._phanthy_api_url = phanthy_api_url or DEFAULT_PHANTHY_API_URL
        self._phanthy_api_key_path = phanthy_api_key_path or DEFAULT_PHANTHY_KEY_PATH
        self._fallback_primary_model = (fallback_primary_model or DEFAULT_FALLBACK_PRIMARY_MODEL).strip()
        self._fallback_secondary_model = (fallback_secondary_model or DEFAULT_FALLBACK_SECONDARY_MODEL).strip()
        self._timeout = max(1.0, min(float(timeout_seconds), MAX_LLM_TIMEOUT_SECONDS))
        self._transport = transport
        self._clock = clock

        self._lock = threading.RLock()
        self._runs_cache: Dict[str, Dict[str, Any]] = {}
        self._overview_cache: Optional[Dict[str, Any]] = None
        self._gen_seq_counter: int = 0
        self._run_gen_seq: Dict[str, int] = {}
        self._overview_gen_seq: int = 0
        self._load_cache()

    def _load_cache(self) -> None:
        if self._cache_path is None or not self._cache_path.is_file():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        runs = data.get("runs")
        if isinstance(runs, dict):
            for rid, entry in runs.items():
                if isinstance(rid, str) and isinstance(entry, dict) and isinstance(entry.get("summary"), dict):
                    self._runs_cache[rid] = entry
        ov = data.get("overview_running")
        if isinstance(ov, dict) and isinstance(ov.get("digest"), str):
            self._overview_cache = ov

    def _save_cache_locked(self) -> None:
        if self._cache_path is None:
            return
        payload = {
            "version": 1,
            "prompt_version": PROMPT_VERSION,
            "updated_at": round(self._clock(), 3),
            "runs": self._runs_cache,
            "overview_running": self._overview_cache,
        }
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_name(f".{self._cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._cache_path)
        except OSError:
            pass

    def _build_routes(self) -> List[Tuple[str, str, str, str]]:
        """Build ordered list of (engine, endpoint, api_key, model) reading secrets in memory only."""
        routes: List[Tuple[str, str, str, str]] = []
        primary_creds = _read_primary_creds(
            primary_url=self._primary_url,
            primary_env_path=self._primary_env_path,
        )
        if primary_creds and self._primary_model:
            p_url, p_key = primary_creds
            routes.append(("gpu03", p_url, p_key, self._primary_model))

        fb_creds = _read_phanthy_fallback_creds(
            phanthy_url=self._phanthy_api_url,
            phanthy_key_path=self._phanthy_api_key_path,
        )
        if fb_creds:
            fb_url, fb_key = fb_creds
            if self._fallback_primary_model:
                routes.append(("phanthy", fb_url, fb_key, self._fallback_primary_model))
            if self._fallback_secondary_model and self._fallback_secondary_model != self._fallback_primary_model:
                routes.append(("phanthy", fb_url, fb_key, self._fallback_secondary_model))
        return routes

    def _invoke_with_fallback(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        validator: Callable[[Any], Optional[Dict[str, Any]]],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], float, Optional[str]]:
        """Try primary then fallbacks. Returns (validated_obj, model_used, engine, latency_s, err_kind)."""
        routes = self._build_routes()
        if not routes:
            return None, None, None, 0.0, "no_upstream_configured"

        saw_timeout = False
        last_err = "upstream_failed"
        for engine, endpoint, api_key, model in routes:
            t0 = time.monotonic()
            try:
                content, err = self._transport(
                    endpoint,
                    api_key,
                    model,
                    system_prompt,
                    user_prompt,
                    self._timeout,
                )
            except (socket.timeout, TimeoutError):
                content, err = None, "timeout"
            except (http.client.HTTPException, urllib.error.URLError, OSError, ValueError):
                content, err = None, "network_error"
            elapsed = round(time.monotonic() - t0, 2)
            if err is not None or not content:
                if err == "timeout":
                    saw_timeout = True
                last_err = err or "upstream_failed"
                continue
            parsed = parse_llm_json_object(content)
            validated = validator(parsed)
            if validated is not None:
                return validated, model, engine, elapsed, None
            last_err = "invalid_json"

        return None, None, None, 0.0, ("timeout" if saw_timeout and last_err == "timeout" else last_err)

    def get_cached_run_summary(self, run_id: str, run_dir: Path) -> Dict[str, Any]:
        """Strictly cache-only GET lookup. NEVER invokes any LLM."""
        current_sig = compute_run_evidence_signature(run_dir, now=self._clock())
        with self._lock:
            entry = self._runs_cache.get(run_id)
            entry_copy = dict(entry) if isinstance(entry, dict) else None

        if entry_copy is None:
            return {
                "run_id": run_id,
                "cached": False,
                "stale": False,
                "current_signature": current_sig,
                "model_used": None,
                "engine": None,
                "latency_s": None,
                "generated_at": None,
                "summary": None,
            }

        cached_sig = str(entry_copy.get("signature") or "")
        stale = (cached_sig != current_sig) or (entry_copy.get("prompt_version") != PROMPT_VERSION)
        return {
            "run_id": run_id,
            "cached": True,
            "stale": stale,
            "signature": cached_sig,
            "current_signature": current_sig,
            "model_used": entry_copy.get("model_used"),
            "engine": entry_copy.get("engine"),
            "latency_s": entry_copy.get("latency_s"),
            "generated_at": entry_copy.get("generated_at"),
            "summary": entry_copy.get("summary"),
        }

    def generate_run_summary(
        self,
        run_id: str,
        run_dir: Path,
        *,
        run_meta: Optional[Dict[str, Any]] = None,
        refresh: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """Generate (or serve fresh cache for) a single run's structured AI summary."""
        started_at = round(self._clock(), 6)
        with self._lock:
            self._gen_seq_counter += 1
            my_seq = self._gen_seq_counter
        current_sig = compute_run_evidence_signature(run_dir, now=started_at)
        if not refresh:
            with self._lock:
                entry = self._runs_cache.get(run_id)
                if (
                    isinstance(entry, dict)
                    and entry.get("signature") == current_sig
                    and entry.get("prompt_version") == PROMPT_VERSION
                    and isinstance(entry.get("summary"), dict)
                ):
                    return (
                        {
                            "ok": True,
                            "run_id": run_id,
                            "cached": True,
                            "stale": False,
                            "signature": current_sig,
                            "current_signature": current_sig,
                            "model_used": entry.get("model_used"),
                            "engine": entry.get("engine"),
                            "latency_s": entry.get("latency_s"),
                            "generated_at": entry.get("generated_at"),
                            "summary": entry.get("summary"),
                        },
                        None,
                        200,
                    )

        evidence = build_run_evidence_digest(run_dir, run_id=run_id, run_meta=run_meta, now=started_at)
        user_prompt = (
            "以下是该实验的只读实时状态与轨迹证据，请严格按要求输出 JSON 总结：\n\n"
            + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        )
        validated, model_used, engine, latency_s, err_kind = self._invoke_with_fallback(
            system_prompt=SINGLE_RUN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            validator=validate_run_summary_payload,
        )
        if validated is None or not model_used:
            if err_kind == "timeout":
                return None, "ai_summary_timeout", 504
            return None, "ai_summary_upstream_failed", 502

        now_ts = round(self._clock(), 3)
        record = {
            "run_id": run_id,
            "signature": current_sig,
            "prompt_version": PROMPT_VERSION,
            "model_used": model_used,
            "engine": engine,
            "latency_s": latency_s,
            "started_at": started_at,
            "generated_at": now_ts,
            "summary": validated,
        }
        with self._lock:
            existing = self._runs_cache.get(run_id)
            existing_seq = self._run_gen_seq.get(run_id, 0)
            is_older_write = False
            if isinstance(existing, dict):
                ex_started = float(existing.get("started_at") or 0.0)
                ex_gen_at = float(existing.get("generated_at") or 0.0)
                if (
                    ex_started > started_at
                    or (ex_started == started_at and existing_seq > my_seq)
                    or ex_gen_at > now_ts
                ):
                    is_older_write = True
            if not is_older_write:
                self._runs_cache[run_id] = record
                self._run_gen_seq[run_id] = my_seq
                self._save_cache_locked()
            else:
                winner = dict(existing) if isinstance(existing, dict) else record
                return (
                    {
                        "ok": True,
                        "run_id": run_id,
                        "cached": True,
                        "stale": False,
                        "signature": winner.get("signature"),
                        "current_signature": compute_run_evidence_signature(run_dir, now=self._clock()),
                        "model_used": winner.get("model_used"),
                        "engine": winner.get("engine"),
                        "latency_s": winner.get("latency_s"),
                        "generated_at": winner.get("generated_at"),
                        "summary": winner.get("summary"),
                    },
                    None,
                    200,
                )

        return (
            {
                "ok": True,
                "run_id": run_id,
                "cached": False,
                "stale": False,
                "signature": current_sig,
                "current_signature": current_sig,
                "model_used": model_used,
                "engine": engine,
                "latency_s": latency_s,
                "generated_at": now_ts,
                "summary": validated,
            },
            None,
            200,
        )

    def generate_overview_running_summary(
        self,
        active_runs: Sequence[Tuple[Dict[str, Any], Path]],
        *,
        refresh: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """Summarize up to MAX_ACTIVE_OVERVIEW_RUNS active Gen 2 runs in one concise digest."""
        started_at = round(self._clock(), 6)
        with self._lock:
            self._gen_seq_counter += 1
            my_seq = self._gen_seq_counter
        now_ts = round(started_at, 3)
        bounded = list(active_runs)[:MAX_ACTIVE_OVERVIEW_RUNS]
        if not bounded:
            return (
                {
                    "ok": True,
                    "cached": False,
                    "generated_at": now_ts,
                    "model_used": None,
                    "engine": None,
                    "latency_s": 0.0,
                    "active_count": 0,
                    "digest": "当前没有正在运行的 Gen 2 实验。",
                    "runs": [],
                },
                None,
                200,
            )

        sig_parts: List[Tuple[str, str]] = []
        run_entries_for_llm: List[Dict[str, Any]] = []
        metas: List[Dict[str, Any]] = []
        per_run_budget = max(900, min(1400, (MAX_EVIDENCE_CHARS - 400) // max(1, len(bounded))))

        with self._lock:
            cached_runs_snapshot = dict(self._runs_cache)

        for meta, rdir in bounded:
            rid = str(meta.get("run_id") or rdir.name)
            rsig = compute_run_evidence_signature(rdir, now=started_at)
            sig_parts.append((rid, rsig))
            metas.append(meta)

            cached_entry = cached_runs_snapshot.get(rid)
            if (
                isinstance(cached_entry, dict)
                and cached_entry.get("signature") == rsig
                and cached_entry.get("prompt_version") == PROMPT_VERSION
                and isinstance(cached_entry.get("summary"), dict)
            ):
                # Reuse fresh single-run summary + core live metrics for fast overview aggregation
                champ = meta.get("dev_champion") if isinstance(meta.get("dev_champion"), dict) else {}
                cost = meta.get("cost_summary") if isinstance(meta.get("cost_summary"), dict) else {}
                run_entries_for_llm.append(
                    {
                        "run_id": rid,
                        "competition": meta.get("competition"),
                        "line": meta.get("line"),
                        "phase": meta.get("phase"),
                        "remaining_min": round(float(meta["remaining_sec"]) / 60.0, 1)
                        if isinstance(meta.get("remaining_sec"), (int, float))
                        else None,
                        "dev_score": champ.get("dev_score"),
                        "usd_spent": cost.get("usd_spent"),
                        "eval_queue": meta.get("eval_queue"),
                        "cached_ai_summary": cached_entry["summary"],
                    }
                )
            else:
                run_entries_for_llm.append(
                    build_run_evidence_digest(rdir, run_id=rid, run_meta=meta, max_chars=per_run_budget, now=started_at)
                )

        composite_sig = hashlib.sha256(
            json.dumps(sig_parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]

        if not refresh:
            with self._lock:
                ov = self._overview_cache
                if (
                    isinstance(ov, dict)
                    and ov.get("signature") == composite_sig
                    and ov.get("prompt_version") == PROMPT_VERSION
                    and isinstance(ov.get("digest"), str)
                    and isinstance(ov.get("runs"), list)
                ):
                    return (
                        {
                            "ok": True,
                            "cached": True,
                            "generated_at": ov.get("generated_at"),
                            "model_used": ov.get("model_used"),
                            "engine": ov.get("engine"),
                            "latency_s": ov.get("latency_s"),
                            "active_count": len(bounded),
                            "digest": ov.get("digest"),
                            "runs": ov.get("runs"),
                        },
                        None,
                        200,
                    )

        user_prompt = (
            f"当前共有 {len(bounded)} 路运行中的 Gen 2 实验，请汇总输出严格 JSON 全局简报：\n\n"
            + json.dumps({"active_runs": run_entries_for_llm}, ensure_ascii=False, separators=(",", ":"))
        )
        validated, model_used, engine, latency_s, err_kind = self._invoke_with_fallback(
            system_prompt=OVERVIEW_RUNNING_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            validator=lambda obj: validate_overview_digest_payload(obj, metas),
        )
        if validated is None or not model_used:
            if err_kind == "timeout":
                return None, "ai_summary_timeout", 504
            return None, "ai_summary_upstream_failed", 502

        finished_ts = round(self._clock(), 3)
        record = {
            "signature": composite_sig,
            "prompt_version": PROMPT_VERSION,
            "started_at": started_at,
            "generated_at": finished_ts,
            "model_used": model_used,
            "engine": engine,
            "latency_s": latency_s,
            "active_count": len(bounded),
            "digest": validated["digest"],
            "runs": validated["runs"],
        }
        with self._lock:
            existing_ov = self._overview_cache
            is_older_ov = False
            if isinstance(existing_ov, dict):
                ex_started = float(existing_ov.get("started_at") or 0.0)
                ex_gen_at = float(existing_ov.get("generated_at") or 0.0)
                if (
                    ex_started > started_at
                    or (ex_started == started_at and self._overview_gen_seq > my_seq)
                    or ex_gen_at > finished_ts
                ):
                    is_older_ov = True
            if not is_older_ov:
                self._overview_cache = record
                self._overview_gen_seq = my_seq
                self._save_cache_locked()
            else:
                winner = dict(existing_ov) if isinstance(existing_ov, dict) else record
                return (
                    {
                        "ok": True,
                        "cached": True,
                        "generated_at": winner.get("generated_at"),
                        "model_used": winner.get("model_used"),
                        "engine": winner.get("engine"),
                        "latency_s": winner.get("latency_s"),
                        "active_count": winner.get("active_count", len(bounded)),
                        "digest": winner.get("digest"),
                        "runs": winner.get("runs"),
                    },
                    None,
                    200,
                )

        return (
            {
                "ok": True,
                "cached": False,
                "generated_at": finished_ts,
                "model_used": model_used,
                "engine": engine,
                "latency_s": latency_s,
                "active_count": len(bounded),
                "digest": validated["digest"],
                "runs": validated["runs"],
            },
            None,
            200,
        )
