"""Controlled Kaggle + Darvin Gen 2 visual launcher, preflight, note, and stop manager.

Security & operational invariants:
- Strictly `shell=False` everywhere; never accepts arbitrary shell commands or arbitrary file paths.
- Server-side short-lived plan store (`plan_id`, TTL=15m) with atomic consume + launch reservation
  eliminates cross-second 409s, empty-hash bypasses, and concurrent double-launch races.
- Per-category strict path whitelists with symlink and dot-directory rejection (no broad disk4 pass).
- Never exposes API keys, tokens, or `.env` file contents in HTTP responses or command previews.
- Never discovers or injects contract `DEV_BRIEF.md`; only `none` or read-only `U-Local`
  `DEV_BRIEF_NEXT.md` files from historical runs are permitted.
- Never unlocks Kaggle main account (`zhitaoz`) automated submissions (Harvest-only).
- Always launches via `systemd-run --user` with probed Python >= 3.12 real venv interpreters:
  - Kaggle & Darvin (gen2_thin v0.1.2): `KillSignal=SIGTERM`, `KillMode=mixed`, `TimeoutStopSec=360` (`graceful_seal`).
- `stop` is strictly restricted to exact, active, board-managed `systemd --user` units bound in
  the launcher ledger; external runs return `409 external_run_stop_unsupported`.
- `note` writes text to a `0600` temp file and invokes `gen2_run.py --note <abs_run_dir>
  --note-file <tmp_file> --sender owner` (zero argv option injection; sender always server-derived).
- Per-attempt isolated metadata directory `<run_dir>.meta/<attempt_id>/` keeps fresh `run_dir`
  clean and preserves prior attempt manifests/logs.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{0,32}$")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_UNIT_RE = re.compile(r"^[A-Za-z0-9@._:-]{1,160}$")
_SAFE_PLAN_ID_RE = re.compile(r"^lplan-[0-9a-f]{16}$")
_SAFE_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_DOMAIN_RE = re.compile(r"^(?=.{1,253}$)(?:\*\.)?[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$", re.ASCII)
_GPU_INDICES_RE = re.compile(r"^\d+(?:,\d+)*$")
_INT_STR_RE = re.compile(r"^[+-]?\d+$")

_KAGGLE_MAIN_ACCOUNT = "zhitaoz"
_DEFAULT_PROXY_URL = "http://127.0.0.1:17891"
_DEFAULT_NO_PROXY = "localhost,127.0.0.1,oneapi.4pd.io,nexus.4pd.io,gitlab.4pd.io,contest.4pd.io,10.*,172.*,::1"
_DEFAULT_DR_HEALTH_URL = "http://127.0.0.1:18795/health"
_DEFAULT_WEB_RESEARCH_BIN = Path.home() / ".local/bin/web-research"
_RESERVED_PROXY_PORTS = frozenset({17890})
_PROFILE_SCHEMA_VERSION = "gen2-profile/v1"
_LOCKED_DR_PROVIDER = "chatgpt"
_RULES_WRITE_BAN_PATTERNS = (
    "platform submission disabled",
    "do not attempt platform writes",
    "auto-submission is disabled",
    "禁止线上提交",
)


def _contract_forbids_platform_submission(
    contract_doc: Optional[Dict[str, Any]],
    rules_path: Optional[Path] = None,
) -> Optional[str]:
    """Return a non-empty reason when contract JSON or rules.md disables online platform submissions."""
    if isinstance(contract_doc, dict):
        if contract_doc.get("platform_submissions_disabled") is True or contract_doc.get("online_submit_allowed") is False:
            reason = str(contract_doc.get("platform_submissions_disabled_reason") or "").strip()
            return reason or "契约声明 platform_submissions_disabled=true / online_submit_allowed=false"
    if rules_path is not None:
        try:
            rp = Path(rules_path)
            if rp.is_file() and not rp.is_symlink():
                low = rp.read_text(encoding="utf-8", errors="ignore").lower()
                for pat in _RULES_WRITE_BAN_PATTERNS:
                    if pat in low:
                        return f"rules.md 声明禁写线上提交 ({pat})"
        except OSError:
            pass
    return None


def _compute_gen2_artifact_hash(path: Path) -> Optional[str]:
    """Compute exact gen2_thin._contracts.artifact_hash for a regular-file/directory tree (rejects symlinks)."""
    try:
        root = Path(path)
        if root.is_symlink() or not root.exists():
            return None
        items: List[Path] = []
        pending = [root]
        while pending:
            cur = pending.pop()
            info = cur.lstat()
            is_dir = stat.S_ISDIR(info.st_mode)
            if not is_dir and not stat.S_ISREG(info.st_mode):
                return None
            items.append(cur)
            if is_dir:
                with os.scandir(cur) as it:
                    for child in it:
                        pending.append(Path(child.path))
        items.sort()
        if not any(p.is_file() for p in items):
            return None

        def _kind(p: Path) -> str:
            return "directory" if p.is_dir() else "file"

        def _sha_file(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        inventory = [
            (
                item.relative_to(root).as_posix(),
                _kind(item),
                item.stat().st_mode & 0o777,
                _sha_file(item) if item.is_file() else None,
            )
            for item in items
        ]
        payload = _kind(root).encode("utf-8") + b"\0" + json.dumps(inventory, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    except OSError:
        return None
_CARRYOVER_MOUNT_TOKENS = (
    "carryover",
    "pre-pause",
    "prior",
    "history",
    "prev-round",
    "archive",
    "checkpoint",
)

# Task-level empirically measured timeouts aligned with Phase 1 Host profile.py & darvin_gen2_runner.py
_TASK_TIMEOUT_TABLE: Dict[str, Dict[str, int]] = {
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

_L2_PROXY_PRESETS = [
    {"value": "", "label": "不指定上游代理 (直连出口受白名单约束)"},
    {"value": "http://127.0.0.1:17891", "label": "GPU16 Yunti 代理 (http://127.0.0.1:17891)"},
]

_PLAN_TTL_SECONDS = 900.0
_ACTIVE_PHASES = {"init", "starting", "research", "waiting_for_help", "waiting_for_quota", "platform_followup"}
_TERMINAL_PHASES = {"sealed", "fault", "exited", "expired", "stopped"}

_ALLOWED_PREFLIGHT_KEYS = {"line", "target_id", "mode", "values", "overrides", "visible_keys"}
_ALLOWED_START_KEYS = {
    "plan_id",
    "plan_hash",
    "allow_warnings",
    "allow_main_account_explicit_ack",
    "main_account_confirm_text",
    "line",
    "target_id",
    "mode",
    "values",
    "overrides",
    "visible_keys",
}

_INT_PARAM_KEYS = {
    "seconds",
    "seal_buffer",
    "max_requests",
    "score_timeout",
    "delivery_timeout",
    "eval_concurrency",
    "crash_limit",
    "gpus",
    "cpus",
    "memory_gib",
    "shm_gib",
    "pids",
    "l1_max_calls_per_run",
    "dr_max_per_run",
    "dr_max_per_day",
    "dr_timeout",
    "dr_min_remaining",
    "alt_worker_max_calls",
    "final_slots",
}

_FLOAT_PARAM_KEYS = {
    "max_cost_usd",
    "subagent_max_cost_usd",
    "min_free_gib",
    "quota_limit",
}

_SECRET_FIELD_SUBSTRINGS = (
    "api_key",
    "secret",
    "token",
    "password",
    "authorization",
    "credential",
)

_VISION_CAPABLE_TOKENS = ("gpt-6.2", "gpt-5", "gpt-4o", "claude", "gemini", "sol", "astra")

_PARAM_GROUPS = [
    {"id": "task_start", "label": "任务与起点", "order": 1},
    {"id": "time_budget", "label": "时间与预算", "order": 2},
    {"id": "compute_gpu", "label": "机器与显卡", "order": 3},
    {"id": "model_routing", "label": "模型与路由", "order": 4},
    {"id": "tools_compliance", "label": "外挂能力与合规", "order": 5},
]

_KNOWN_MODELS = [
    {"value": "gpt-6.2-astra", "label": "gpt-6.2-astra (主控推荐)"},
    {"value": "phanrouter-PR-O-6.2-sol", "label": "phanrouter-PR-O-6.2-sol (Gateway Sol)"},
    {"value": "gpt-6.2-sol", "label": "gpt-6.2-sol"},
    {"value": "phanrouter-deepseek-v4.1-flash-1017", "label": "phanrouter-deepseek-v4.1-flash-1017 (轻量副手)"},
    {"value": "deepseek-v4-1-flash-261017", "label": "deepseek-v4-1-flash-261017"},
]

_THINKING_OPTIONS = [
    {"value": "minimal", "label": "minimal"},
    {"value": "low", "label": "low"},
    {"value": "medium", "label": "medium"},
    {"value": "high", "label": "high"},
]

_WORKER_OPTIONS = [
    {"value": "auto", "label": "auto (自动选卡)"},
    {"value": "gpu16", "label": "GPU16 (A100 80G)"},
    {"value": "gpu52", "label": "GPU52 (H100 80G)"},
    {"value": "gpu03", "label": "GPU03 (A100 80G)"},
    {"value": "gpu81", "label": "GPU81 (A100 80G)"},
    {"value": "gpu224", "label": "GPU224 (RTX 3090 24G)"},
]


def _is_vision_capable_model(model: str) -> bool:
    low = (model or "").strip().lower()
    if not low or "deepseek" in low:
        return False
    return any(tok in low for tok in _VISION_CAPABLE_TOKENS)


def _resolve_task_timeouts(slug: str, line: str = "kaggle") -> Dict[str, int]:
    key = str(slug or "").strip().lower()
    if key in _TASK_TIMEOUT_TABLE:
        return dict(_TASK_TIMEOUT_TABLE[key])
    for known, vals in _TASK_TIMEOUT_TABLE.items():
        if known in key:
            return dict(vals)
    if line == "darvin":
        return {"score_timeout": 60, "delivery_timeout": 30}
    return {"score_timeout": 600, "delivery_timeout": 240}


def _validate_proxy_url(raw: str) -> str:
    """Strictly validate http(s)://host:port proxy URL without credentials, whitespace, control chars, or port 17890."""
    if not isinstance(raw, str):
        raise ValueError("invalid_proxy_url:not_string")
    text = raw.strip()
    if not text:
        return ""
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in text):
        raise ValueError("invalid_proxy_url:whitespace_or_control_char")
    parsed = urllib.parse.urlsplit(text)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("invalid_proxy_url:scheme_must_be_http_or_https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("invalid_proxy_url:credentials_forbidden")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("invalid_proxy_url:path_query_fragment_forbidden")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("invalid_proxy_url:missing_host")
    literal = None
    try:
        literal = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        literal = None
    if literal is None and host != "localhost" and not _SAFE_DOMAIN_RE.fullmatch(host):
        raise ValueError("invalid_proxy_url:invalid_host")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("invalid_proxy_url:invalid_port") from None
    if port is None or type(port) is not int or not (0 < port < 65536):
        raise ValueError("invalid_proxy_url:explicit_port_required")
    if port in _RESERVED_PROXY_PORTS:
        raise ValueError(f"invalid_proxy_url:reserved_port_{port}")
    norm_host = f"[{literal}]" if isinstance(literal, ipaddress.IPv6Address) else (str(literal) if literal is not None else host)
    return f"{scheme}://{norm_host}:{port}"


def _parse_domain_list(raw: Any) -> List[str]:
    """Parse comma/newline/space separated domains and validate each entry."""
    if raw is None:
        return []
    if isinstance(raw, list):
        tokens = [str(x).strip().lower() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        tokens = [tok.strip().lower() for tok in re.split(r"[\s,;]+", raw) if tok.strip()]
    else:
        raise ValueError("invalid_allowed_domains")
    out: List[str] = []
    seen: set[str] = set()
    for d in tokens:
        if not _SAFE_DOMAIN_RE.fullmatch(d):
            raise ValueError(f"invalid_domain:{d}")
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _compute_purity_tag(
    *,
    mode: str,
    tree_enabled: bool,
    tree_path: Optional[str],
    dev_brief_next_path: Optional[str],
    startpoint_id: Optional[str],
    startpoint_kind: Optional[str],
    isolate_cache: bool,
) -> Tuple[str, List[str]]:
    """Mirror Phase 1 Host profile.py purity_tag logic identically."""
    warnings: List[str] = []
    if mode == "resume":
        return "resume", warnings
    has_tree = bool(tree_enabled or tree_path)
    has_brief_next = bool(dev_brief_next_path)
    has_hist_sp = bool(startpoint_id and startpoint_kind != "clean_skeleton")
    if mode == "greenfield":
        tainted: List[str] = []
        if has_tree:
            tainted.append("tree_attached")
        if has_brief_next:
            tainted.append("dev_brief_next_attached")
        if has_hist_sp:
            tainted.append("historical_startpoint_attached")
        if not isolate_cache:
            tainted.append("isolate_cache=false")
        if not tainted:
            return "greenfield_pure", warnings
        warnings.append(
            "绿地模式包含历史继承项，已降级标记为 custom_hybrid：" + ", ".join(tainted)
        )
        return "custom_hybrid", warnings
    # warm
    if not has_tree and not has_brief_next and not has_hist_sp and isolate_cache:
        warnings.append("热继承模式已剥离全部历史继承项且开启缓存隔离，标记为 warm_stripped_clean")
        return "warm_stripped_clean", warnings
    return "warm_carryover", warnings


def _redact_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            is_path_ref = kl.endswith(("_file", "_path", "_dir", "_var", "_url"))
            if not is_path_ref and any(tok in kl for tok in _SECRET_FIELD_SUBSTRINGS):
                out[k] = "[REDACTED]"
            else:
                out[k] = _redact_secrets(v)
        return out
    if isinstance(obj, list):
        return [_redact_secrets(x) for x in obj]
    return obj


def _stop_semantics_for_line(line: str) -> Dict[str, str]:
    if line == "kaggle":
        return {
            "stop_mode": "graceful_seal",
            "stop_signal": "SIGTERM",
            "stop_mode_label": "优雅停止并封存",
            "stop_mode_detail": "发送 SIGTERM 通知 Host 退出观测循环、停止容器、释放 GPU 租约、归档轨迹并执行终选封存 (sealed)。",
        }
    return {
        "stop_mode": "graceful_seal",
        "stop_signal": "SIGTERM",
        "stop_mode_label": "优雅停止并封存",
        "stop_mode_detail": "发送 SIGTERM 通知 Host 退出观测循环、停止容器、释放 GPU 租约、归档轨迹并执行终选封存 (sealed，gen2_thin v0.1.2)。",
    }


def build_param_schema() -> List[Dict[str, Any]]:
    """Single source of truth for all launcher parameters across Kaggle & Darvin."""
    return [
        # 1. task_start
        {
            "key": "start_mode",
            "label": "起点模式预设",
            "group": "task_start",
            "type": "select",
            "default": "warm",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.mode",
            "tier": "essential",
            "options": [
                {"value": "warm", "label": "热继承新开 (warm · 继承经验树与起点)"},
                {"value": "greenfield", "label": "干净绿地种子 (greenfield · 零历史污染)"},
                {"value": "resume", "label": "原地续跑 / 延续目录 (resume · 锁定原策略)"},
            ],
            "unit": "",
            "help": "切换 warm / greenfield 自动联动起点包、TREE、简报与缓存隔离；手动覆写单项可实时查看 purity_tag 纯净度变化。",
            "risk_hint": "resume 严格锁定原 Run 的 LAUNCH_POLICY.json；PPT #322 为新建延续目录。",
        },
        {
            "key": "startpoint_id",
            "label": "起点包 / 历史候选",
            "group": "task_start",
            "type": "select",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.startpoint_id",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "可选择干净绿地种子（clean_skeleton）或历史轮次继承契约/候选（history_carryover）。",
            "risk_hint": "",
        },
        {
            "key": "resume_run_id",
            "label": "续跑 / 延续目标 Run",
            "group": "task_start",
            "type": "select",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.resume_run_dir",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "仅列出未封存、writer 已明确退出且策略完整的合格历史 Run。",
            "risk_hint": "",
        },
        {
            "key": "dev_brief_id",
            "label": "只读 U-Local 续跑简报",
            "group": "task_start",
            "type": "select",
            "default": "none",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.dev_brief_next_path",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "仅允许不挂载（none）或从历史 U-Local 产出的只读 DEV_BRIEF_NEXT.md 白名单原样直传。",
            "risk_hint": "安全红线：始终拒绝契约 DEV_BRIEF.md，也不支持前端手填策略文本。",
        },
        {
            "key": "tree_enabled",
            "label": "挂载 TREE.md 经验树",
            "group": "task_start",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.tree_enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "只读挂载赛题 TREE.md 经验树；绿地模式默认关闭，可手动拆改。",
            "risk_hint": "",
        },
        {
            "key": "tree_writeback_enabled",
            "label": "允许产出生效 TREE_NEXT 交接",
            "group": "task_start",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.tree_writeback_enabled",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "方案 A 下旧 TREE.md 保持只读，完赛无冲突时产出已校验 TREE_NEXT.md 与 tree_next_handoff.json；若同赛题已有在跑轮次持有交接权则自动降级为 False。",
            "risk_hint": "",
        },
        {
            "key": "isolate_cache",
            "label": "绿地缓存与历史挂载隔离",
            "group": "task_start",
            "type": "boolean",
            "default": False,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "startpoint.isolate_cache",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "开启后在绿地模式下自动剥离 pre-pause / prior / carryover 等历史只读挂载并隔离缓存。",
            "risk_hint": "",
        },
        {
            "key": "run_label",
            "label": "自定义轮次后缀",
            "group": "task_start",
            "type": "string",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "run_id / run_dir",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "可选短标识（字母/数字/_/-，最多32字符），拼入规范输出目录名。",
            "risk_hint": "",
        },
        {
            "key": "image_profile",
            "label": "容器镜像档位",
            "group": "task_start",
            "type": "select",
            "default": "full",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "resources.image_profile",
            "tier": "advanced",
            "options": [],
            "unit": "",
            "help": "仅暴露运行器实际支持且本地存在校验回执 (receipt) 的镜像档位。",
            "risk_hint": "",
        },
        # 2. time_budget
        {
            "key": "seconds",
            "label": "运行时长",
            "group": "time_budget",
            "type": "number",
            "default": 21600,
            "min": 300,
            "max": 86400,
            "step": 600,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--seconds",
            "tier": "essential",
            "options": [],
            "unit": "s",
            "help": "整轮总墙钟时间（如 3600=1h，21600=6h，28800=8h）。",
            "risk_hint": "长跑（≥1800s）建议保持冻结代码快照开启。",
        },
        {
            "key": "seal_buffer",
            "label": "封存缓冲期",
            "group": "time_budget",
            "type": "number",
            "default": 1800,
            "min": 30,
            "max": 7200,
            "step": 60,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--seal-buffer",
            "tier": "standard",
            "options": [],
            "unit": "s",
            "help": "截止前预留用于排空评测、收尾与安全封存的秒数。",
            "risk_hint": "必须严格小于运行时长。",
        },
        {
            "key": "early_finish",
            "label": "提前结束策略",
            "group": "time_budget",
            "type": "select",
            "default": "deny",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--early-finish",
            "tier": "essential",
            "options": [
                {"value": "deny", "label": "deny (禁止早退，跑满窗口)"},
                {"value": "allow", "label": "allow (允许 Agent 主动 finish)"},
            ],
            "unit": "",
            "help": "实盘默认 deny，防止模型过早调用 rsi finish 浪费窗口。",
            "risk_hint": "",
        },
        {
            "key": "max_cost_usd",
            "label": "主通道费用上限",
            "group": "time_budget",
            "type": "number",
            "default": 30.0,
            "min": 0.5,
            "max": 5000.0,
            "step": 1.0,
            "lines": ["darvin"],
            "cli_flag": "--max-cost-usd",
            "tier": "standard",
            "options": [],
            "unit": "USD",
            "help": "Darvin 网关模式下单轮 API 预算硬上限（订阅通道下运行器固定为 0）。",
            "risk_hint": "",
        },
        {
            "key": "subagent_max_cost_usd",
            "label": "副手网关费用上限",
            "group": "time_budget",
            "type": "number",
            "default": 250.0,
            "min": 1.0,
            "max": 20000.0,
            "step": 10.0,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--subagent-max-cost-usd",
            "tier": "standard",
            "options": [],
            "unit": "USD",
            "help": "混合路由副手走独立网关时的 USD 预算上限。",
            "risk_hint": "",
        },
        {
            "key": "max_requests",
            "label": "最大请求次数",
            "group": "time_budget",
            "type": "number",
            "default": 1200,
            "min": 5,
            "max": 50000,
            "step": 50,
            "lines": ["darvin"],
            "cli_flag": "--max-requests",
            "tier": "advanced",
            "options": [],
            "unit": "req",
            "help": "Darvin 单轮最大模型请求数。",
            "risk_hint": "",
        },
        {
            "key": "score_timeout",
            "label": "评测打分超时",
            "group": "time_budget",
            "type": "number",
            "default": 2400,
            "min": 30,
            "max": 14400,
            "step": 60,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--score-timeout",
            "tier": "standard",
            "options": [],
            "unit": "s",
            "help": "宿主机单次候选本地打分硬超时。",
            "risk_hint": "",
        },
        {
            "key": "delivery_timeout",
            "label": "交付校验超时",
            "group": "time_budget",
            "type": "number",
            "default": 300,
            "min": 15,
            "max": 3600,
            "step": 30,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--delivery-timeout",
            "tier": "advanced",
            "options": [],
            "unit": "s",
            "help": "宿主机交付结构 / Type C 冒烟校验超时。",
            "risk_hint": "",
        },
        {
            "key": "eval_concurrency",
            "label": "评测并发度",
            "group": "time_budget",
            "type": "number",
            "default": 1,
            "min": 1,
            "max": 4,
            "step": 1,
            "lines": ["kaggle"],
            "cli_flag": "--eval-concurrency",
            "tier": "advanced",
            "options": [],
            "unit": "",
            "help": "宿主机并行评测队列并发数（单卡训练建议 1）。",
            "risk_hint": "",
        },
        {
            "key": "crash_limit",
            "label": "崩溃自动重启次数",
            "group": "time_budget",
            "type": "number",
            "default": 2,
            "min": 0,
            "max": 10,
            "step": 1,
            "lines": ["kaggle"],
            "cli_flag": "--crash-limit",
            "tier": "advanced",
            "options": [],
            "unit": "次",
            "help": "容器异常退出后允许自动恢复重启的最大次数。",
            "risk_hint": "",
        },
        # 3. compute_gpu
        {
            "key": "worker",
            "label": "目标计算节点",
            "group": "compute_gpu",
            "type": "select",
            "default": "auto",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--worker",
            "tier": "essential",
            "options": _WORKER_OPTIONS,
            "unit": "",
            "help": "选择 auto 自动选机，或直接指定 GPU16/GPU52/GPU03/GPU81/GPU224。",
            "risk_hint": "",
        },
        {
            "key": "gpu_enabled",
            "label": "启用 GPU",
            "group": "compute_gpu",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--gpu",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "Kaggle 实盘由契约强制启用 GPU；Darvin 离线/PPT 支持按需开关；Word 固定 CPU。",
            "risk_hint": "",
        },
        {
            "key": "gpus",
            "label": "租用 GPU 卡数",
            "group": "compute_gpu",
            "type": "number",
            "default": 1,
            "min": 1,
            "max": 4,
            "step": 1,
            "lines": ["kaggle"],
            "cli_flag": "--gpus",
            "tier": "standard",
            "options": [],
            "unit": "卡",
            "help": "单节点原子租用的整卡数量，须与指定卡号数量严格一致。",
            "risk_hint": "",
        },
        {
            "key": "gpu_indices",
            "label": "指定显卡编号",
            "group": "compute_gpu",
            "type": "string",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--gpu-index / --gpu-indices",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "留空自动挑卡；Kaggle 支持多卡（如 0,1 且须等于卡数），Darvin 仅支持单卡号。",
            "risk_hint": "指定卡号时目标节点不能为 auto。",
        },
        {
            "key": "min_free_gib",
            "label": "最低空闲显存门槛",
            "group": "compute_gpu",
            "type": "number",
            "default": 16,
            "min": 4,
            "max": 80,
            "step": 4,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--min-free-gib",
            "tier": "standard",
            "options": [],
            "unit": "GiB",
            "help": "自动/手动选卡时的最小剩余显存要求（Kaggle 不得低于契约门槛）。",
            "risk_hint": "",
        },
        {
            "key": "cpus",
            "label": "CPU 核数上限",
            "group": "compute_gpu",
            "type": "number",
            "default": 16,
            "min": 2,
            "max": 64,
            "step": 2,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--cpus",
            "tier": "advanced",
            "options": [],
            "unit": "核",
            "help": "容器可用 CPU 核数。",
            "risk_hint": "",
        },
        {
            "key": "memory_gib",
            "label": "容器内存上限",
            "group": "compute_gpu",
            "type": "number",
            "default": 64,
            "min": 4,
            "max": 256,
            "step": 4,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--memory-gib",
            "tier": "advanced",
            "options": [],
            "unit": "GiB",
            "help": "容器 RAM 限制。",
            "risk_hint": "",
        },
        {
            "key": "shm_gib",
            "label": "共享内存 /dev/shm",
            "group": "compute_gpu",
            "type": "number",
            "default": 32,
            "min": 2,
            "max": 128,
            "step": 2,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--shm-gib",
            "tier": "advanced",
            "options": [],
            "unit": "GiB",
            "help": "PyTorch DataLoader 多进程共享内存大小（须 ≤ 容器内存上限）。",
            "risk_hint": "",
        },
        {
            "key": "pids",
            "label": "容器最大进程数",
            "group": "compute_gpu",
            "type": "number",
            "default": 1024,
            "min": 128,
            "max": 4096,
            "step": 128,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--pids",
            "tier": "advanced",
            "options": [],
            "unit": "",
            "help": "Docker PIDs limit。",
            "risk_hint": "",
        },
        # 4. model_routing
        {
            "key": "auth_mode",
            "label": "主通道鉴权路由",
            "group": "model_routing",
            "type": "select",
            "default": "subscription",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--auth-mode / --upstream-mode",
            "tier": "essential",
            "options": [
                {"value": "subscription", "label": "subscription (ChatGPT 订阅通道)"},
                {"value": "gateway", "label": "gateway (独立 API 网关)"},
            ],
            "unit": "",
            "help": "Kaggle 按所选契约锁定鉴权路由；Darvin 网关/文档线通常用 gateway。",
            "risk_hint": "",
        },
        {
            "key": "model",
            "label": "主控模型",
            "group": "model_routing",
            "type": "select",
            "default": "gpt-6.2-astra",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--model",
            "tier": "essential",
            "options": _KNOWN_MODELS,
            "unit": "",
            "help": "Kaggle 需与冻结契约中声明的模型保持一致；Darvin 可显式选定主模型。",
            "risk_hint": "",
        },
        {
            "key": "thinking",
            "label": "主控思考深度",
            "group": "model_routing",
            "type": "select",
            "default": "high",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--thinking",
            "tier": "standard",
            "options": _THINKING_OPTIONS,
            "unit": "",
            "help": "Pi 主控推理强度。",
            "risk_hint": "",
        },
        {
            "key": "gateway_profile",
            "label": "主网关密钥 Profile",
            "group": "model_routing",
            "type": "select",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--gateway-env-file",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "当主通道为 gateway（或订阅备用网关）时所需的脱敏密钥 Profile ID。",
            "risk_hint": "",
        },
        {
            "key": "subagent_enabled",
            "label": "启用异步副手 (Subagent)",
            "group": "model_routing",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--subagent-model / --no-subagent",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "开启混合双模型路由；关闭时 Word 运行器显式传空模型禁用付费副手。",
            "risk_hint": "",
        },
        {
            "key": "subagent_model",
            "label": "副手模型",
            "group": "model_routing",
            "type": "select",
            "default": "phanrouter-PR-O-6.2-sol",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--subagent-model",
            "tier": "standard",
            "options": _KNOWN_MODELS,
            "unit": "",
            "help": "异步子代理使用的模型 ID。",
            "risk_hint": "",
        },
        {
            "key": "subagent_upstream",
            "label": "副手上游路由",
            "group": "model_routing",
            "type": "select",
            "default": "gateway",
            "lines": ["kaggle"],
            "cli_flag": "--subagent-upstream",
            "tier": "standard",
            "options": [
                {"value": "gateway", "label": "gateway (独立 API 网关)"},
                {"value": "inherit", "label": "inherit (复用主通道)"},
            ],
            "unit": "",
            "help": "独立网关可避免副手消耗主订阅配额。",
            "risk_hint": "",
        },
        {
            "key": "subagent_gateway_profile",
            "label": "副手网关密钥 Profile",
            "group": "model_routing",
            "type": "select",
            "default": "rsi-lab-kaggle-provider",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--subagent-gateway-env",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "副手走独立网关时使用的脱敏密钥 Profile ID。",
            "risk_hint": "",
        },
        {
            "key": "subagent_thinking",
            "label": "副手思考深度",
            "group": "model_routing",
            "type": "select",
            "default": "high",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--subagent-thinking",
            "tier": "advanced",
            "options": _THINKING_OPTIONS,
            "unit": "",
            "help": "异步副手推理深度。",
            "risk_hint": "",
        },
        {
            "key": "quota_policy",
            "label": "订阅配额刹车策略",
            "group": "model_routing",
            "type": "select",
            "default": "pause",
            "lines": ["kaggle"],
            "cli_flag": "--quota-policy",
            "tier": "advanced",
            "options": [
                {"value": "pause", "label": "pause (触顶自动暂停等待)"},
                {"value": "fallback_gateway", "label": "fallback_gateway (自动切备用网关)"},
            ],
            "unit": "",
            "help": "订阅配额接近阈值时的处理策略。",
            "risk_hint": "",
        },
        {
            "key": "quota_limit",
            "label": "订阅配额刹车阈值",
            "group": "model_routing",
            "type": "number",
            "default": 0,
            "min": 0,
            "max": 100,
            "step": 5,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "model_routing.quota_limit",
            "tier": "standard",
            "options": [],
            "unit": "%",
            "help": "默认 0（仅真实 429 停，不做预防性百分比刹车）；设 (0, 100] 则按百分比提前刹车。",
            "risk_hint": "",
        },
        {
            "key": "vision",
            "label": "视觉图像输入",
            "group": "model_routing",
            "type": "select",
            "default": "auto",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "--vision / --no-vision",
            "tier": "advanced",
            "options": [
                {"value": "auto", "label": "auto (按契约/模型自动)"},
                {"value": "on", "label": "on (强制开启)"},
                {"value": "off", "label": "off (强制关闭，仅 Kaggle 支持)"},
            ],
            "unit": "",
            "help": "控制 Pi 是否启用图像输入能力；Darvin 运行器无 --no-vision，视觉模型自动开启。",
            "risk_hint": "",
        },
        # 5. tools_compliance (Submission Accounts, L1/L2/L3 Network & Research, Post-Run)
        {
            "key": "enable_platform",
            "label": "开启 Kaggle 线上提交",
            "group": "tools_compliance",
            "type": "boolean",
            "default": False,
            "lines": ["kaggle"],
            "cli_flag": "submission.enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "开启后按所选账号列表顺序自动切号提交（测试小号优先；勾选主号 zhitaoz 必须走强二次确认）。",
            "risk_hint": "",
        },
        {
            "key": "submission_accounts",
            "label": "提交账号列表（有序）",
            "group": "tools_compliance",
            "type": "string_list",
            "default": [],
            "lines": ["kaggle"],
            "cli_flag": "submission.accounts",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "支持多选测试小号自动切号，也可显式勾选主号 zhitaoz（主号发车前强制红框二次确认）。",
            "risk_hint": "包含主号 zhitaoz 时必须显式勾选确认声明并输入 zhitaoz。",
        },
        {
            "key": "allow_main_account_explicit_ack",
            "label": "主号 zhitaoz 显式授权确认",
            "group": "tools_compliance",
            "type": "boolean",
            "default": False,
            "lines": ["kaggle"],
            "cli_flag": "submission.allow_main_account_explicit_ack",
            "tier": "advanced",
            "options": [],
            "unit": "",
            "help": "仅当包含主号 zhitaoz 且通过前端红框二次确认时置为 true（模板保存时强制归零）。",
            "risk_hint": "无显式 ack 时服务端与 Host 双重 fail-closed 拦截。",
        },
        # L1 Fast Search
        {
            "key": "l1_search_enabled",
            "label": "L1 快搜（Host Web Search）",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l1_search.enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "Kaggle 实盘默认开启宿主机代理快搜；容器仍保持网络隔离。",
            "risk_hint": "",
        },
        {
            "key": "l1_max_calls_per_run",
            "label": "L1 单轮快搜调用上限",
            "group": "tools_compliance",
            "type": "number",
            "default": 50,
            "min": 0,
            "max": 500,
            "step": 10,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l1_search.max_calls_per_run",
            "tier": "standard",
            "options": [],
            "unit": "次",
            "help": "单次实验允许触发的 L1 快搜最大调用次数。",
            "risk_hint": "",
        },
        {
            "key": "search_profile",
            "label": "L1 快搜密钥 Profile",
            "group": "tools_compliance",
            "type": "select",
            "default": "none",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l1_search.search_env_file",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "选择宿主机脱敏搜索密钥 Profile（仅列含搜索密钥的 Profile；未配置时 L1 快搜保持待命）。",
            "risk_hint": "",
        },
        {
            "key": "fetch_enabled",
            "label": "宿主机网页抓读 (rsi fetch)",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.fetch.enabled",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "开启宿主机代理只读网页/PDF 正文抓读（强制逐跳私网/回环/本机 IP SSRF fail-closed）。",
            "risk_hint": "",
        },
        {
            "key": "paper_enabled",
            "label": "宿主机论文检索 (rsi paper)",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.paper.enabled",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "开启宿主机代理学术论文与前向引文检索（arXiv + OpenAlex）。",
            "risk_hint": "",
        },
        # L2 Container Egress Proxy
        {
            "key": "l2_egress_enabled",
            "label": "L2 容器受控出网代理",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l2_egress.enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "实盘默认开启（泛公网经 17891 出网，强制保持内网/私网 IP 与遥测黑名单 fail-closed）；断网/研究线强制关闭。",
            "risk_hint": "关闭泛公网开关时必须填写非空域名白名单（fail-closed），严禁使用 Codex 保留端口 17890。",
        },
        {
            "key": "l2_allow_public",
            "label": "L2 允许泛公网（免静态白名单）",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l2_egress.allow_public",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "实盘默认开启：放行合规公网访问，同时强制保留私网/回环/本机 IP fail-closed 与 mobile.events.data.microsoft.com 遥测黑名单。",
            "risk_hint": "设为 False 时退回严格域名白名单模式。",
        },
        {
            "key": "l2_proxy_url",
            "label": "L2 上游代理地址",
            "group": "tools_compliance",
            "type": "string",
            "default": _DEFAULT_PROXY_URL,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l2_egress.proxy_url",
            "tier": "standard",
            "options": _L2_PROXY_PRESETS,
            "unit": "",
            "help": "默认走 GPU16 Yunti 17891 代理，支持下拉预设或手动输入自定义 http(s)://host:port。",
            "risk_hint": "仅允许 http/https + 合法 host:port，拒绝空白、控制字符、内嵌凭据与端口 17890。",
        },
        {
            "key": "l2_allowed_domains",
            "label": "L2 允许域名白名单",
            "group": "tools_compliance",
            "type": "string",
            "default": "",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l2_egress.allowed_domains",
            "tier": "standard",
            "options": [],
            "unit": "",
            "help": "逗号或换行分隔的域名列表（仅当关闭 l2_allow_public 泛公网模式时必填）。",
            "risk_hint": "l2_allow_public=False 且 L2 开启时必填。",
        },
        # L3 Deep Research
        {
            "key": "enable_dr",
            "label": "L3 Deep Research 深度调研",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "实盘默认开启（单路 chatgpt，每场限 2 次，失败降级不阻塞）；关闭时使用 DisabledDRAdapter 不探测 18795。",
            "risk_hint": "网关不可达时自动降级，不阻塞主跑轮。",
        },
        {
            "key": "dr_default_provider",
            "label": "L3 默认调研通道",
            "group": "tools_compliance",
            "type": "select",
            "default": "chatgpt",
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.default_provider",
            "tier": "standard",
            "options": [
                {"value": "chatgpt", "label": "chatgpt (锁定单路)"},
            ],
            "unit": "",
            "help": "L3 DR 严格锁定单路 chatgpt（拒绝 both / gemini 或任意其他通道）。",
            "risk_hint": "",
        },
        {
            "key": "dr_max_per_run",
            "label": "L3 单轮 DR 上限",
            "group": "tools_compliance",
            "type": "number",
            "default": 2,
            "min": 0,
            "max": 30,
            "step": 1,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.max_per_run",
            "tier": "standard",
            "options": [],
            "unit": "次",
            "help": "单次实验最多允许触发的 Deep Research 任务数（默认 2，0 表示禁用）。",
            "risk_hint": "",
        },
        # Director-only heterogeneous advisor (alt-worker)
        {
            "key": "alt_worker_enabled",
            "label": "Director 专属异构智囊 (alt-worker · claude-fable-5-2)",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "alt_worker.enabled",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "实盘默认开启，直连 GPU16 8789 Phanthy Code API，仅 Director 可调，专用于选方向/破局构想/关键挑刺。",
            "risk_hint": "宿主强制 director_only、每场次数上限与 /v1/quota 3000 积分底线，遇 402 自动降级不中断主跑轮。",
        },
        {
            "key": "alt_worker_max_calls",
            "label": "异构智囊单场硬调用上限",
            "group": "tools_compliance",
            "type": "number",
            "default": 3,
            "min": 1,
            "max": 10,
            "step": 1,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "alt_worker.max_calls_per_run",
            "tier": "standard",
            "options": [],
            "unit": "次",
            "help": "单场实盘允许调用 alt-worker (claude-fable-5-2) 的硬上限（默认 3 次）。",
            "risk_hint": "",
        },
        {
            "key": "dr_max_per_day",
            "label": "L3 全站每日 DR 限额",
            "group": "tools_compliance",
            "type": "number",
            "default": 50,
            "min": 1,
            "max": 100,
            "step": 5,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.max_per_day",
            "tier": "advanced",
            "options": [],
            "unit": "次",
            "help": "跨所有运行的 UTC 每日 Deep Research 总配额。",
            "risk_hint": "",
        },
        {
            "key": "dr_timeout",
            "label": "L3 单次 DR 超时",
            "group": "tools_compliance",
            "type": "number",
            "default": 2400,
            "min": 300,
            "max": 7200,
            "step": 300,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.timeout_sec",
            "tier": "advanced",
            "options": [],
            "unit": "s",
            "help": "单个 Deep Research 子任务硬超时。",
            "risk_hint": "",
        },
        {
            "key": "dr_min_remaining",
            "label": "L3 最小剩余窗口门槛",
            "group": "tools_compliance",
            "type": "number",
            "default": 600,
            "min": 0,
            "max": 3600,
            "step": 60,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "network_research.l3_dr.min_remaining_sec",
            "tier": "advanced",
            "options": [],
            "unit": "s",
            "help": "距离研究截止不足该秒数时拒绝新开 DR。",
            "risk_hint": "",
        },
        # Post-run automation
        {
            "key": "post_run_auto_u_local",
            "label": "完赛自动触发 U-Local 产出续跑简报",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "post_run.auto_u_local",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "默认开启：通过 systemd ExecStopPost 受控钩子产出下一轮只读 DEV_BRIEF_NEXT.md（绝不自动提交线上榜单）。",
            "risk_hint": "方案 A 保留旧 TREE.md 只读；仅当 tree_writeback_enabled=True 且无并发冲突时暂存 TREE_NEXT.md 与交接回执。",
        },
        {
            "key": "post_run_notify",
            "label": "完赛与异常告警提醒",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "post_run.notify_on_complete",
            "tier": "essential",
            "options": [],
            "unit": "",
            "help": "默认开启：完赛或异常退出写入 completion_event.json 与告警流，并在 24020 看板顶部提醒。",
            "risk_hint": "",
        },
        {
            "key": "frozen_snapshot",
            "label": "宿主机代码冻结快照",
            "group": "tools_compliance",
            "type": "select",
            "default": "auto",
            "lines": ["kaggle"],
            "cli_flag": "resources.frozen_snapshot",
            "tier": "standard",
            "options": [
                {"value": "auto", "label": "auto (≥1800s 自动开启)"},
                {"value": "on", "label": "on (强制冻结快照)"},
                {"value": "off", "label": "off (不冻结，不建议长跑)"},
            ],
            "unit": "",
            "help": "防止运行期间主仓库代码变动污染正在跑的 Host 进程。",
            "risk_hint": "长跑关闭快照会有中途热改代码风险。",
        },
        {
            "key": "default_skills",
            "label": "加载核心方法论 Skills",
            "group": "tools_compliance",
            "type": "boolean",
            "default": True,
            "lines": ["kaggle", "darvin"],
            "cli_flag": "resources.default_skills / --no-default-skills",
            "tier": "advanced",
            "options": [],
            "unit": "",
            "help": "自动挂载 rsi-skills-2.0.0 核心竞赛方法论技能包（含 GOAL.md 与实盘离线先例 tools/prior-art）。",
            "risk_hint": "",
        },
        {
            "key": "final_slots",
            "label": "终选槽位数",
            "group": "tools_compliance",
            "type": "number",
            "default": 2,
            "min": 1,
            "max": 3,
            "step": 1,
            "lines": ["kaggle"],
            "cli_flag": "target.final_slots",
            "tier": "advanced",
            "options": [],
            "unit": "槽",
            "help": "封存时去重保留的异质终选候选槽位数（Kaggle 默认 2）。",
            "risk_hint": "",
        },
    ]


_PARAM_SCHEMA_LIST = build_param_schema()
_PARAM_BY_KEY: Dict[str, Dict[str, Any]] = {p["key"]: p for p in _PARAM_SCHEMA_LIST}


def _atomic_write_json(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextlib.contextmanager
def _flock_path(path: Optional[Path]) -> Iterator[None]:
    if path is None:
        yield
        return
    lock_file = path.parent / f".{path.name}.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _read_yaml_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        if yaml is not None:
            doc = yaml.safe_load(text)
            return doc if isinstance(doc, dict) else None
    except Exception:
        return None
    return None


def _safe_resolve_under(
    target: Path,
    allowed_roots: Sequence[Path],
    *,
    expect: str = "any",
    allow_missing_leaf: bool = False,
    allow_dot_segments: bool = False,
) -> Optional[Path]:
    """Strictly verify `target` resides under one of `allowed_roots` without symlink or dot-dir escapes."""
    raw_str = str(target)
    if not raw_str or "\x00" in raw_str:
        return None
    if ".." in target.parts:
        return None
    try:
        resolved = target.resolve(strict=not allow_missing_leaf)
    except OSError:
        return None

    matched_root: Optional[Path] = None
    for root in allowed_roots:
        try:
            r_root = root.resolve()
        except OSError:
            continue
        if resolved == r_root or resolved.is_relative_to(r_root):
            matched_root = r_root
            break
    if matched_root is None:
        return None

    # Walk segments strictly below matched_root to reject symlinks and hidden dot-directories.
    try:
        rel_parts = resolved.relative_to(matched_root).parts
    except ValueError:
        return None
    if not allow_dot_segments:
        for seg in rel_parts:
            if seg.startswith("."):
                return None

    # Also verify no symlink along the original path from matched_root downward (when target itself is under root)
    try:
        orig_abs = target if target.is_absolute() else (Path.cwd() / target)
        # Check leaf symlink directly if it exists
        if orig_abs.is_symlink():
            return None
        cur = matched_root
        for seg in rel_parts:
            cur = cur / seg
            if cur.is_symlink():
                return None
    except OSError:
        return None

    if expect == "file":
        if not resolved.is_file():
            return None
    elif expect == "dir":
        if not resolved.is_dir():
            return None
    elif expect == "missing":
        if resolved.exists():
            return None
    return resolved


def _file_fingerprint(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        st = path.stat()
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return {
            "path": str(path.resolve()),
            "mtime_ns": int(st.st_mtime_ns),
            "size": int(st.st_size),
            "sha256": h.hexdigest(),
        }
    except OSError:
        return None


def _parse_iso_utc(raw: Any) -> Optional[float]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _natural_sort_key(text: str) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", text.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _slugify_unit(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.")
    if not cleaned:
        cleaned = "run"
    return cleaned[:96]


def _default_dr_health_fetcher(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(raw, dict):
                return {
                    "ok": bool(raw.get("ok")),
                    "service": raw.get("service"),
                    "daily_usage": raw.get("daily_usage"),
                    "queues": raw.get("queues"),
                    "url": url,
                }
            return {"ok": False, "error": "invalid_response", "url": url}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)[:160], "url": url}


def _default_subprocess_runner(
    cmd: Sequence[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        shell=False,
    )


def _probe_python_binary(
    py_path: Path,
    runner: Callable[..., subprocess.CompletedProcess],
) -> Dict[str, Any]:
    """Require Python >= 3.12 running inside a real venv (sys.prefix != sys.base_prefix) with hashlib.file_digest."""
    info: Dict[str, Any] = {
        "path": str(py_path),
        "exists": py_path.is_file(),
        "ok": False,
        "version": None,
        "has_file_digest": False,
        "in_venv": False,
        "error": None,
    }
    if not py_path.is_file() or not os.access(py_path, os.X_OK):
        info["error"] = "not_executable"
        return info
    try:
        proc = runner(
            [
                str(py_path),
                "-c",
                "import sys, hashlib; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}|{int(hasattr(hashlib, \"file_digest\"))}|{int(sys.prefix != sys.base_prefix)}')",
            ],
            timeout=5.0,
        )
        if proc.returncode != 0:
            info["error"] = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:120]
            return info
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            info["error"] = "empty_probe_output"
            return info
        parts_raw = lines[-1].split("|")
        ver_str = parts_raw[0].strip()
        ver_parts = [int(x) for x in ver_str.split(".")[:3]]
        has_fd = len(parts_raw) >= 2 and parts_raw[1].strip() == "1"
        in_venv = len(parts_raw) >= 3 and parts_raw[2].strip() == "1"
        info["version"] = ver_str
        info["has_file_digest"] = has_fd
        info["in_venv"] = in_venv
        ver_ok = len(ver_parts) >= 2 and (ver_parts[0], ver_parts[1]) >= (3, 12)
        info["ok"] = bool(ver_ok and has_fd and in_venv)
        if not ver_ok:
            info["error"] = f"python_below_3_12:{ver_str}"
        elif not has_fd:
            info["error"] = f"missing_file_digest:{ver_str}"
        elif not in_venv:
            info["error"] = f"not_in_venv:{ver_str}"
        return info
    except Exception as exc:
        info["error"] = str(exc)[:120]
        return info


def _telemetry_freshness(updated_at: Any, now_ts: float) -> Tuple[Optional[int], str, Optional[str]]:
    if not isinstance(updated_at, (int, float)) or isinstance(updated_at, bool):
        return None, "unknown", None
    age = max(0, int(round(now_ts - float(updated_at))))
    if age <= 180:
        return age, "fresh", None
    mins = max(1, int(round(age / 60.0)))
    if age <= 600:
        return age, "lagging", f"遥测 {mins} 分钟未刷新，可能处于长评测或等待配额中"
    return age, "stale", f"遥测 {mins} 分钟未刷新，可能处于长评测/等待配额或外部进程已静默"


class LauncherManager:
    """Server-side catalog, preflight plan store, systemd-run launch, live note, and exact stop controller."""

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
        self._load_plans_locked()
        self._load_views_locked()
        self._load_templates_locked()

    # ── Atomic File-Locked Persistence ───────────────────────────────────────

    def _load_jobs_locked(self) -> None:
        if self.jobs_path is None or not self.jobs_path.is_file():
            self._jobs = []
            return
        try:
            doc = json.loads(self.jobs_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("jobs"), list):
                self._jobs = [j for j in doc["jobs"] if isinstance(j, dict)]
            elif isinstance(doc, list):
                self._jobs = [j for j in doc if isinstance(j, dict)]
        except (OSError, ValueError):
            self._jobs = []

    def _save_jobs_locked(self) -> None:
        if self.jobs_path is None:
            return
        _atomic_write_json(
            self.jobs_path,
            {
                "schema": "rsi-launcher-jobs-v2",
                "updated_at": round(self._clock(), 3),
                "jobs": self._jobs[:200],
            },
            mode=0o600,
        )

    def _load_plans_locked(self) -> None:
        if self.plans_path is None or not self.plans_path.is_file():
            return
        try:
            doc = json.loads(self.plans_path.read_text(encoding="utf-8"))
            raw = doc.get("plans") if isinstance(doc, dict) else None
            if isinstance(raw, dict):
                self._plans = {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}
        except (OSError, ValueError):
            self._plans = {}

    def _save_plans_locked(self) -> None:
        now = self._clock()
        # Prune expired plans (> TTL + 300s grace for clear expired error)
        cutoff = now - 300.0
        self._plans = {
            pid: rec
            for pid, rec in self._plans.items()
            if float(rec.get("expires_at") or 0.0) >= cutoff
        }
        if len(self._plans) > 100:
            ordered = sorted(self._plans.items(), key=lambda kv: float(kv[1].get("created_at") or 0.0), reverse=True)
            self._plans = dict(ordered[:100])
        if self.plans_path is None:
            return
        _atomic_write_json(
            self.plans_path,
            {
                "schema": "rsi-launcher-plans-v1",
                "updated_at": round(now, 3),
                "plans": self._plans,
            },
            mode=0o600,
        )

    # ── Server-Side Views, Named Templates & Completion Alerts ───────────────

    @staticmethod
    def _default_line_view() -> Dict[str, Any]:
        return {
            "preset": "essential",
            "visible_keys": None,
            "active_view_id": None,
            "saved_views": [],
        }

    def _default_views_doc(self) -> Dict[str, Any]:
        return {
            "schema": "rsi-launcher-views-v1",
            "updated_at": 0.0,
            "by_line": {
                "kaggle": self._default_line_view(),
                "darvin": self._default_line_view(),
            },
        }

    @classmethod
    def _normalize_line_view(cls, raw: Any) -> Dict[str, Any]:
        fb = cls._default_line_view()
        if not isinstance(raw, dict):
            return fb
        preset = str(raw.get("preset") or "essential").strip().lower()
        if preset not in {"essential", "standard", "all", "custom", "saved"}:
            preset = "essential"
        vk_raw = raw.get("visible_keys")
        visible_keys: Optional[List[str]] = None
        if isinstance(vk_raw, list):
            seen: set[str] = set()
            visible_keys = []
            for k in vk_raw:
                if isinstance(k, str) and k.strip() in _PARAM_BY_KEY and k.strip() not in seen:
                    seen.add(k.strip())
                    visible_keys.append(k.strip())
        saved_views: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for sv in (raw.get("saved_views") or ()):
            if not isinstance(sv, dict):
                continue
            vid = str(sv.get("id") or "").strip()
            name = str(sv.get("name") or "").strip()[:32]
            keys_raw = sv.get("keys")
            if not vid or not name or not isinstance(keys_raw, list) or vid in seen_ids:
                continue
            seen_ids.add(vid)
            clean_keys = []
            k_seen: set[str] = set()
            for k in keys_raw:
                if isinstance(k, str) and k.strip() in _PARAM_BY_KEY and k.strip() not in k_seen:
                    k_seen.add(k.strip())
                    clean_keys.append(k.strip())
            saved_views.append(
                {
                    "id": vid[:48],
                    "name": name,
                    "keys": clean_keys,
                    "updated_at": float(sv.get("updated_at") or 0.0),
                }
            )
        active_vid = raw.get("active_view_id")
        if not isinstance(active_vid, str) or active_vid not in seen_ids:
            active_vid = None
        return {
            "preset": preset,
            "visible_keys": visible_keys,
            "active_view_id": active_vid,
            "saved_views": saved_views[:40],
        }

    def _load_views_locked(self) -> None:
        if self.views_path is None or not self.views_path.is_file():
            self._views_cache = self._default_views_doc()
            return
        try:
            doc = json.loads(self.views_path.read_text(encoding="utf-8"))
            by_line = doc.get("by_line") if isinstance(doc, dict) else {}
            if not isinstance(by_line, dict):
                by_line = {}
            self._views_cache = {
                "schema": "rsi-launcher-views-v1",
                "updated_at": float(doc.get("updated_at") or 0.0) if isinstance(doc, dict) else 0.0,
                "by_line": {
                    "kaggle": self._normalize_line_view(by_line.get("kaggle")),
                    "darvin": self._normalize_line_view(by_line.get("darvin")),
                },
            }
        except (OSError, ValueError):
            self._views_cache = self._default_views_doc()

    def _save_views_locked(self) -> None:
        self._views_cache["updated_at"] = round(self._clock(), 3)
        if self.views_path is None:
            return
        _atomic_write_json(self.views_path, self._views_cache, mode=0o600)

    def get_views(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            return json.loads(json.dumps(self._views_cache))

    def save_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        line = str(payload.get("line") or "").strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400

        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv = self._views_cache["by_line"][line]
            now = round(self._clock(), 3)

            # Mode A: save or update a named view (`name` + `keys`, explicitly allowing empty `keys: []`)
            if "name" in payload and payload.get("name") is not None:
                raw_name = payload.get("name")
                if not isinstance(raw_name, str):
                    return None, "invalid_view_name", 400
                name = raw_name.strip()[:32]
                if not name:
                    return None, "empty_view_name", 400
                raw_keys = payload.get("keys")
                if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
                    return None, "invalid_view_keys", 400
                raw_activate = payload.get("activate", True)
                if not isinstance(raw_activate, bool):
                    return None, "invalid_boolean:activate", 400
                clean_keys: List[str] = []
                seen_k: set[str] = set()
                for k in raw_keys:
                    ks = k.strip()
                    if ks not in _PARAM_BY_KEY:
                        return None, f"unknown_param:{ks}", 400
                    if ks not in seen_k:
                        seen_k.add(ks)
                        clean_keys.append(ks)
                raw_req_id = payload.get("id")
                if raw_req_id is not None and not isinstance(raw_req_id, str):
                    return None, "invalid_view_id", 400
                req_id = (raw_req_id or "").strip()[:48]
                by_id = next((sv for sv in lv["saved_views"] if req_id and sv["id"] == req_id), None)
                by_name = next((sv for sv in lv["saved_views"] if sv["name"] == name), None)
                if by_id is not None and by_name is not None and by_id["id"] != by_name["id"]:
                    return None, "duplicate_view_id_or_name", 409
                existing = by_id or by_name
                if existing is not None:
                    existing["name"] = name
                    existing["keys"] = clean_keys
                    existing["updated_at"] = now
                    view_id = existing["id"]
                else:
                    view_id = req_id or f"view-{uuid.uuid4().hex[:10]}"
                    lv["saved_views"].append(
                        {"id": view_id, "name": name, "keys": clean_keys, "updated_at": now}
                    )
                if raw_activate is not False:
                    lv["preset"] = "saved"
                    lv["active_view_id"] = view_id
                    lv["visible_keys"] = list(clean_keys)
            else:
                # Mode B: update active view selection/preset/visible_keys
                if "preset" in payload:
                    preset = str(payload.get("preset") or "").strip().lower()
                    if preset not in {"essential", "standard", "all", "custom", "saved"}:
                        return None, "invalid_preset", 400
                    lv["preset"] = preset
                if "visible_keys" in payload:
                    vk = payload.get("visible_keys")
                    if vk is None:
                        lv["visible_keys"] = None
                    elif isinstance(vk, list) and all(isinstance(k, str) for k in vk):
                        clean_vk: List[str] = []
                        seen_vk: set[str] = set()
                        for k in vk:
                            ks = k.strip()
                            if ks not in _PARAM_BY_KEY:
                                return None, f"unknown_param:{ks}", 400
                            if ks not in seen_vk:
                                seen_vk.add(ks)
                                clean_vk.append(ks)
                        lv["visible_keys"] = clean_vk
                    else:
                        return None, "invalid_visible_keys", 400
                if "active_view_id" in payload:
                    avid = payload.get("active_view_id")
                    if avid is None or avid == "":
                        lv["active_view_id"] = None
                    else:
                        avid_s = str(avid).strip()
                        if not any(sv["id"] == avid_s for sv in lv["saved_views"]):
                            return None, "unknown_view_id", 404
                        lv["active_view_id"] = avid_s

            self._views_cache["by_line"][line] = self._normalize_line_view(lv)
            self._save_views_locked()
            snap = json.loads(json.dumps(self._views_cache))
        return {"ok": True, **snap}, None, 200

    def delete_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        line = str(payload.get("line") or "").strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400
        vid = str(payload.get("id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not vid and not name:
            return None, "missing_view_identifier", 400

        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv = self._views_cache["by_line"][line]
            before = len(lv["saved_views"])
            removed_ids: set[str] = set()
            kept: List[Dict[str, Any]] = []
            for sv in lv["saved_views"]:
                if (vid and sv["id"] == vid) or (name and sv["name"] == name):
                    removed_ids.add(sv["id"])
                else:
                    kept.append(sv)
            if len(kept) == before:
                return None, "view_not_found", 404
            lv["saved_views"] = kept
            if lv.get("active_view_id") in removed_ids:
                lv["active_view_id"] = None
                lv["preset"] = "essential"
                lv["visible_keys"] = None
            self._save_views_locked()
            snap = json.loads(json.dumps(self._views_cache))
        return {"ok": True, **snap}, None, 200

    def _sanitize_template_bag(self, bag: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if bag is None:
            return {}, None
        if not isinstance(bag, dict):
            return None, "invalid_template_values"
        clean: Dict[str, Any] = {}
        for k, v in bag.items():
            if not isinstance(k, str) or k not in _PARAM_BY_KEY:
                return None, f"unknown_param:{k}"
            # Never persist main-account explicit ack inside reusable templates!
            if k == "allow_main_account_explicit_ack":
                clean[k] = False
                continue
            try:
                clean[k] = self._coerce_param(_PARAM_BY_KEY[k], v)
            except ValueError as exc:
                return None, str(exc)
        return clean, None

    def _load_templates_locked(self) -> None:
        if self.templates_path is None or not self.templates_path.is_file():
            self._templates_cache = []
            return
        try:
            doc = json.loads(self.templates_path.read_text(encoding="utf-8"))
            raw = doc.get("templates") if isinstance(doc, dict) else None
            if isinstance(raw, list):
                self._templates_cache = [t for t in raw if isinstance(t, dict) and t.get("name")]
            else:
                self._templates_cache = []
        except (OSError, ValueError):
            self._templates_cache = []

    def _save_templates_locked(self) -> None:
        if self.templates_path is None:
            return
        _atomic_write_json(
            self.templates_path,
            {
                "schema": "rsi-launcher-templates-v1",
                "updated_at": round(self._clock(), 3),
                "templates": self._templates_cache[:100],
            },
            mode=0o600,
        )

    def get_templates(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            return {
                "schema": "rsi-launcher-templates-v1",
                "templates": json.loads(json.dumps(self._templates_cache)),
            }

    def save_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        raw_name = payload.get("name")
        if not isinstance(raw_name, str):
            return None, "invalid_template_name", 400
        name = raw_name.strip()[:64]
        if not name:
            return None, "empty_template_name", 400
        raw_line = payload.get("line")
        if not isinstance(raw_line, str):
            return None, "invalid_line", 400
        line = raw_line.strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400
        raw_target_id = payload.get("target_id")
        if not isinstance(raw_target_id, str) or not raw_target_id.strip():
            return None, "missing_target_id", 400
        target_id = raw_target_id.strip()
        reg = self._build_internal_registry()
        target_obj = reg["targets"].get(target_id)
        if target_obj is None or target_obj.get("line") != line:
            return None, "unknown_target_id", 400
        target_supported = set(target_obj.get("supported_params") or ())
        raw_mode = payload.get("mode")
        if raw_mode is None or (isinstance(raw_mode, str) and raw_mode.strip() == ""):
            mode = "manual" if (isinstance(payload.get("values"), dict) and payload.get("values")) else "default"
        elif isinstance(raw_mode, str):
            mode = raw_mode.strip().lower()
        else:
            return None, "invalid_mode", 400
        if mode not in ("default", "manual"):
            return None, "invalid_mode", 400
        raw_desc = payload.get("description", "")
        if raw_desc is not None and not isinstance(raw_desc, str):
            return None, "invalid_description", 400
        description = (raw_desc or "").strip()[:240]

        values, err_v = self._sanitize_template_bag(payload.get("values"))
        if err_v or values is None:
            return None, err_v or "invalid_template_values", 400
        overrides, err_o = self._sanitize_template_bag(payload.get("overrides"))
        if err_o or overrides is None:
            return None, err_o or "invalid_template_overrides", 400

        # Ensure allow_main_account_explicit_ack is NEVER saved as True in templates
        values.pop("allow_main_account_explicit_ack", None)
        overrides.pop("allow_main_account_explicit_ack", None)
        for bag in (values, overrides):
            for k in bag.keys():
                if k not in target_supported:
                    return None, f"unsupported_param:{k}", 400
        merged_cfg = {**values, **overrides}
        if merged_cfg.get("start_mode") == "greenfield" and (target_obj.get("capabilities") or {}).get("supports_greenfield") is False:
            return None, "greenfield_not_supported_for_wrapper_target", 400
        if (
            merged_cfg.get("l2_egress_enabled")
            and not bool(merged_cfg.get("l2_allow_public", False))
            and not str(merged_cfg.get("l2_allowed_domains") or "").strip()
        ):
            return None, "l2_egress_requires_allowed_domains", 400

        merged_accts = overrides.get("submission_accounts") if "submission_accounts" in overrides else values.get("submission_accounts") or []
        includes_main = any(str(a).strip().lower() == _KAGGLE_MAIN_ACCOUNT for a in (merged_accts or ()))

        now = round(self._clock(), 3)
        raw_req_id = payload.get("id")
        if raw_req_id is not None and not isinstance(raw_req_id, str):
            return None, "invalid_template_id", 400
        req_id = (raw_req_id or "").strip()[:48]
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            by_id = next((t for t in self._templates_cache if req_id and t.get("id") == req_id), None)
            by_name = next((t for t in self._templates_cache if t.get("name") == name), None)
            if by_id is not None and by_name is not None and by_id.get("id") != by_name.get("id"):
                return None, "duplicate_template_id_or_name", 409
            existing = by_id or by_name
            tpl_doc = {
                "id": existing["id"] if existing is not None else (req_id or f"tpl-{uuid.uuid4().hex[:10]}"),
                "name": name,
                "description": description,
                "line": line,
                "target_id": target_id,
                "mode": mode,
                "values": _redact_secrets(values),
                "overrides": _redact_secrets(overrides),
                "includes_main_account": includes_main,
                "created_at": existing.get("created_at", now) if existing is not None else now,
                "updated_at": now,
            }
            if existing is not None:
                idx = self._templates_cache.index(existing)
                self._templates_cache[idx] = tpl_doc
            else:
                self._templates_cache.insert(0, tpl_doc)
            self._save_templates_locked()
            snap = json.loads(json.dumps(self._templates_cache))
        return {"ok": True, "template": tpl_doc, "templates": snap}, None, 200

    def delete_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        tid = str(payload.get("id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not tid and not name:
            return None, "missing_template_identifier", 400
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            before = len(self._templates_cache)
            self._templates_cache = [
                t for t in self._templates_cache
                if not ((tid and t.get("id") == tid) or (name and t.get("name") == name))
            ]
            if len(self._templates_cache) == before:
                return None, "template_not_found", 404
            self._save_templates_locked()
            snap = json.loads(json.dumps(self._templates_cache))
        return {"ok": True, "templates": snap}, None, 200

    def _alerts_read_state_path(self) -> Optional[Path]:
        if self.alerts_path is None:
            return None
        return self.alerts_path.with_suffix(".read.json")

    def _load_alerts_locked(self) -> List[Dict[str, Any]]:
        if self.alerts_path is None or not self.alerts_path.is_file():
            return []
        read_ids: set[str] = set()
        rpath = self._alerts_read_state_path()
        if rpath is not None and rpath.is_file():
            try:
                rdoc = json.loads(rpath.read_text(encoding="utf-8"))
                if isinstance(rdoc, dict):
                    if isinstance(rdoc.get("read_map"), dict):
                        read_ids.update(str(k) for k in rdoc["read_map"].keys() if isinstance(k, str))
                    if isinstance(rdoc.get("read_ids"), list):
                        read_ids.update(str(x) for x in rdoc["read_ids"] if isinstance(x, str))
            except (OSError, ValueError):
                read_ids = set()
        events: List[Dict[str, Any]] = []
        try:
            for line in self.alerts_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                eid = str(ev.get("event_id") or "")
                if eid:
                    ev["read"] = bool(ev.get("read")) or (eid in read_ids)
                events.append(ev)
        except OSError:
            return []
        events.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return events[:100]

    def get_alerts(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.alerts_path):
            alerts = self._load_alerts_locked()
        unread = sum(1 for a in alerts if not a.get("read"))
        return {
            "generated_at": round(self._clock(), 3),
            "unread_count": unread,
            "alerts": alerts,
        }

    def mark_alerts_read(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        mark_all = payload.get("all") is True
        raw_ids = payload.get("event_ids")
        if not mark_all and (not isinstance(raw_ids, list) or not all(isinstance(x, str) and x.strip() for x in raw_ids)):
            return None, "missing_event_ids", 400

        with self._lock, _flock_path(self.alerts_path):
            alerts = self._load_alerts_locked()
            rpath = self._alerts_read_state_path()
            read_map: Dict[str, float] = {}
            if rpath is not None and rpath.is_file():
                try:
                    rdoc = json.loads(rpath.read_text(encoding="utf-8"))
                    if isinstance(rdoc, dict):
                        if isinstance(rdoc.get("read_map"), dict):
                            for k, v in rdoc["read_map"].items():
                                if isinstance(k, str):
                                    read_map[k] = float(v) if isinstance(v, (int, float)) else 0.0
                        if isinstance(rdoc.get("read_ids"), list):
                            for idx_r, x in enumerate(rdoc["read_ids"]):
                                if isinstance(x, str) and x not in read_map:
                                    read_map[x] = float(idx_r)
                except (OSError, ValueError):
                    read_map = {}
            now_ts = round(self._clock(), 3)
            seq_offset = 0.0
            if mark_all:
                for a in alerts:
                    if a.get("event_id"):
                        seq_offset += 1e-4
                        read_map[str(a["event_id"])] = now_ts + seq_offset
            else:
                for eid in (raw_ids or ()):
                    seq_offset += 1e-4
                    read_map[eid.strip()] = now_ts + seq_offset
            # Retain ALL read IDs belonging to currently visible alerts + newest 500 by monotonic read timestamp
            visible_ids = {str(a["event_id"]) for a in alerts if a.get("event_id")}
            ordered_items = sorted(read_map.items(), key=lambda kv: kv[1], reverse=True)
            kept_map: Dict[str, float] = {}
            for k, ts in ordered_items:
                if k in visible_ids or len(kept_map) < 500:
                    kept_map[k] = ts
            ordered_ids = [k for k, _ in sorted(kept_map.items(), key=lambda kv: kv[1])]
            if rpath is not None:
                _atomic_write_json(
                    rpath,
                    {"updated_at": now_ts, "read_map": kept_map, "read_ids": ordered_ids},
                    mode=0o600,
                )
            for a in alerts:
                if a.get("event_id") and str(a["event_id"]) in kept_map:
                    a["read"] = True
        unread = sum(1 for a in alerts if not a.get("read"))
        return {"ok": True, "unread_count": unread, "alerts": alerts}, None, 200

    # ── Kaggle Account Pool Metadata (Zero Secrets) ──────────────────────────

    def _discover_kaggle_accounts(
        self,
        *,
        competition: Optional[str] = None,
        task_accounts_file: Optional[Path] = None,
        daily_limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Aggregate sanitized Kaggle account pool metadata + today's remaining quota (NEVER reads tokens)."""
        today_utc = datetime.fromtimestamp(self._clock(), tz=timezone.utc).strftime("%Y-%m-%d")
        entries: Dict[str, Dict[str, Any]] = {}

        # 1. Read pool.json (test accounts)
        pool_state_doc: Dict[str, Any] = {}
        if self.kaggle_pool_path is not None and self.kaggle_pool_path.is_file():
            pool_doc = _read_json_safe(self.kaggle_pool_path) or {}
            st_file = self.kaggle_pool_path.parent / "pool_state.json"
            if st_file.is_file():
                pool_state_doc = _read_json_safe(st_file) or {}
            for item in (pool_doc.get("accounts") or ()):
                if not isinstance(item, dict):
                    continue
                owner = str(item.get("owner") or item.get("name") or "").strip().lower()
                if not owner or not _SAFE_ACCOUNT_RE.match(owner):
                    continue
                alias = str(item.get("name") or owner).strip()
                excluded_comps = [str(c).lower() for c in (item.get("exclude_competitions") or ()) if isinstance(c, str)]
                is_excluded = bool(competition and competition.lower() in excluded_comps)
                entries[owner] = {
                    "account": owner,
                    "alias": alias,
                    "role": "main" if owner == _KAGGLE_MAIN_ACCOUNT else "test",
                    "is_main": owner == _KAGGLE_MAIN_ACCOUNT,
                    "enabled": bool(item.get("enabled", True)) and not is_excluded,
                    "priority": int(item.get("priority") or 50),
                    "reserve_final": int(item.get("reserve_final") or 0),
                    "excluded_for_competition": is_excluded,
                    "in_task_accounts_file": False,
                }

        # 2. Merge task-level accounts.json (if present)
        task_accts_set: set[str] = set()
        if task_accounts_file is not None and task_accounts_file.is_file():
            tdoc = _read_json_safe(task_accounts_file) or {}
            for acct_key, info in (tdoc.get("accounts") or {}).items():
                owner = str(acct_key).strip().lower()
                if not owner or not _SAFE_ACCOUNT_RE.match(owner):
                    continue
                task_accts_set.add(owner)
                if owner not in entries:
                    entries[owner] = {
                        "account": owner,
                        "alias": str((info or {}).get("pool_alias") or owner) if isinstance(info, dict) else owner,
                        "role": "main" if owner == _KAGGLE_MAIN_ACCOUNT else str((info or {}).get("role") or "test"),
                        "is_main": owner == _KAGGLE_MAIN_ACCOUNT,
                        "enabled": True,
                        "priority": 10 if owner != _KAGGLE_MAIN_ACCOUNT else 99,
                        "reserve_final": 1 if owner == _KAGGLE_MAIN_ACCOUNT else 0,
                        "excluded_for_competition": False,
                        "in_task_accounts_file": True,
                    }
                else:
                    entries[owner]["in_task_accounts_file"] = True

        # 3. Always include main account `zhitaoz` explicitly at the end so owner can view quota & explicitly select
        if _KAGGLE_MAIN_ACCOUNT not in entries:
            entries[_KAGGLE_MAIN_ACCOUNT] = {
                "account": _KAGGLE_MAIN_ACCOUNT,
                "alias": "main",
                "role": "main",
                "is_main": True,
                "enabled": True,
                "priority": 999,
                "reserve_final": 1,
                "excluded_for_competition": False,
                "in_task_accounts_file": _KAGGLE_MAIN_ACCOUNT in task_accts_set,
            }

        # 4. Compute today's used/remaining & inflight counts per account for this competition
        days_map = pool_state_doc.get("days") if isinstance(pool_state_doc.get("days"), dict) else {}
        today_comp_map = {}
        if competition and isinstance(days_map.get(today_utc), dict):
            comp_day = days_map[today_utc].get(competition)
            if isinstance(comp_day, dict):
                today_comp_map = comp_day
        inflight_root = pool_state_doc.get("type_c_inflight") if isinstance(pool_state_doc.get("type_c_inflight"), dict) else {}
        inflight_comp = inflight_root.get(competition) if (competition and isinstance(inflight_root.get(competition), dict)) else {}

        result: List[Dict[str, Any]] = []
        for owner, row in sorted(entries.items(), key=lambda kv: (1 if kv[1]["is_main"] else 0, kv[1]["priority"], kv[0])):
            used_today = 0
            if competition:
                acct_day_file = self.gen2_state_dir / "_kaggle-accounts" / competition / owner / f"{today_utc}.json"
                if acct_day_file.is_file():
                    day_doc = _read_json_safe(acct_day_file)
                    if isinstance(day_doc, dict):
                        used_today = max(used_today, len(day_doc))
            alias = row["alias"]
            ps_entry = today_comp_map.get(alias) or today_comp_map.get(owner) or {}
            exhausted = bool(ps_entry.get("exhausted")) if isinstance(ps_entry, dict) else False
            ineligible = bool(ps_entry.get("ineligible")) if isinstance(ps_entry, dict) else False
            claims = ps_entry.get("claims") if isinstance(ps_entry, dict) and isinstance(ps_entry.get("claims"), dict) else {}
            used_today = max(used_today, len(claims))

            inf_entry = inflight_comp.get(alias) or inflight_comp.get(owner) or {}
            inflight_count = len(inf_entry) if isinstance(inf_entry, dict) else 0

            eff_limit = max(1, int(daily_limit or 5))
            remaining = 0 if exhausted else max(0, eff_limit - used_today)
            if row["excluded_for_competition"] or ineligible or not row["enabled"]:
                status = "ineligible"
            elif exhausted or remaining <= 0:
                status = "exhausted"
            elif inflight_count > 0:
                status = "inflight"
            else:
                status = "ready"

            result.append(
                {
                    "account": owner,
                    "alias": alias,
                    "role": row["role"],
                    "is_main": row["is_main"],
                    "enabled": row["enabled"],
                    "priority": row["priority"],
                    "daily_limit": eff_limit,
                    "used_today": used_today,
                    "remaining_today": remaining,
                    "inflight_count": inflight_count,
                    "status": status,
                    "in_task_accounts_file": bool(row["in_task_accounts_file"]),
                }
            )
        return result

    # ── Service, Image & Python Probing ──────────────────────────────────────

    def _probe_python(self, py_path: Path) -> Dict[str, Any]:
        key = str(py_path)
        now = self._clock()
        with self._lock:
            cached = self._python_probe_cache.get(key)
            if cached and (now - cached[0]) < 120.0:
                return dict(cached[1])
        res = _probe_python_binary(py_path, self._runner)
        with self._lock:
            self._python_probe_cache[key] = (now, res)
        return dict(res)

    def _probe_systemd_user(self) -> Dict[str, Any]:
        try:
            proc = self._runner(["systemctl", "--user", "is-system-running"], timeout=3.0)
            lines = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()]
            label = lines[0] if lines else "unknown"
            ok = label in {"running", "degraded", "starting"}
            return {"ok": ok, "state": label}
        except Exception as exc:
            return {"ok": False, "state": "unavailable", "error": str(exc)[:120]}

    @staticmethod
    def _inspect_env_var_names(path: Path) -> set[str]:
        """Read ONLY variable names (left of '=') from a `.env` file; never store or return values."""
        names: set[str] = set()
        try:
            for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip()
                if k and v.strip():
                    names.add(k)
        except OSError:
            pass
        return names

    def _discover_env_profiles(self) -> Dict[str, Dict[str, Any]]:
        """Discover whitelisted `.env` profiles by safe ID and variable-name role (never reads/returns secret values)."""
        profiles: Dict[str, Dict[str, Any]] = {}
        gw_key_vars = {"RSI_MODEL_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "PHANROUTER_API_KEY", "OPENAI_API_KEY"}
        search_key_vars = {"TAVILY_API_KEY", "SERPER_API_KEY"}
        for root, group in ((self.secrets_dir, "rsi-secrets"), (self.ppt_secrets_dir, "ppt-darvin")):
            if not root.is_dir():
                continue
            for p in sorted(root.glob("*.env")):
                resolved = _safe_resolve_under(p, [root], expect="file")
                if resolved is None:
                    continue
                pid = p.stem if group == "rsi-secrets" else f"{group}-{p.stem}"
                var_names = self._inspect_env_var_names(resolved)
                has_model_gateway = bool("RSI_MODEL_BASE_URL" in var_names and (var_names & gw_key_vars))
                has_search_keys = bool(var_names & search_key_vars)
                roles: List[str] = []
                if has_model_gateway:
                    roles.append("gateway")
                if has_search_keys:
                    roles.append("search")
                if "PPT_AGENT_BASE_URL" in var_names:
                    roles.append("service")
                role_tag = "+".join(roles) if roles else group
                profiles[pid] = {
                    "id": pid,
                    "label": f"{pid} ({role_tag})",
                    "group": group,
                    "roles": roles,
                    "has_model_gateway": has_model_gateway,
                    "has_search_keys": has_search_keys,
                    "path": resolved,
                    "exists": True,
                }
        return profiles

    def _discover_image_receipts(self) -> Dict[str, Dict[str, Any]]:
        """Discover verified image receipts distinctly for `full`, `vllm`, and `office`."""
        receipts: Dict[str, Dict[str, Any]] = {}
        if not self.gen2_images_dir.is_dir():
            return receipts

        # 1. full: gen2-dev-full-*.json
        full_cands = [
            p
            for p in self.gen2_images_dir.glob("gen2-dev-full-*.json")
            if _safe_resolve_under(p, [self.gen2_images_dir], expect="file") is not None
        ]
        if full_cands:
            newest = max(full_cands, key=lambda p: p.stat().st_mtime).resolve()
            doc = _read_json_safe(newest) or {}
            receipts["full"] = {
                "profile": "full",
                "label": "full (gen2-dev:full 标准全量镜像)",
                "tag": str(doc.get("tag") or "gen2-dev:full"),
                "image_id": str(doc.get("image_id") or ""),
                "receipt_path": newest,
            }

        # 2. vllm: gen2-dev-vllm-*.json (only if receipt exists)
        vllm_cands = [
            p
            for p in self.gen2_images_dir.glob("gen2-dev-vllm-*.json")
            if _safe_resolve_under(p, [self.gen2_images_dir], expect="file") is not None
        ]
        if vllm_cands:
            newest = max(vllm_cands, key=lambda p: p.stat().st_mtime).resolve()
            doc = _read_json_safe(newest) or {}
            receipts["vllm"] = {
                "profile": "vllm",
                "label": "vllm (gen2-dev:vllm 推理镜像)",
                "tag": str(doc.get("tag") or "gen2-dev:vllm"),
                "image_id": str(doc.get("image_id") or ""),
                "receipt_path": newest,
            }

        # 3. office: gen2-dev-office/BUILD_RECEIPT.json
        office_receipt = self.gen2_images_dir / "gen2-dev-office" / "BUILD_RECEIPT.json"
        resolved_office = _safe_resolve_under(office_receipt, [self.gen2_images_dir], expect="file")
        if resolved_office is not None:
            doc = _read_json_safe(resolved_office) or {}
            img_meta = doc.get("image") if isinstance(doc.get("image"), dict) else {}
            receipts["office"] = {
                "profile": "office",
                "label": "office (gen2-dev:office 文档/PPT专用)",
                "tag": str(img_meta.get("tag") or doc.get("tag") or "gen2-dev:office"),
                "image_id": str(img_meta.get("image_id") or doc.get("image_id") or ""),
                "receipt_path": resolved_office,
            }

        return receipts

    def _discover_readonly_briefs(
        self,
        competition: str,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        *,
        line: str = "kaggle",
    ) -> List[Dict[str, Any]]:
        """Discover strictly read-only published U-Local `DEV_BRIEF_NEXT.md` files (NEVER contract DEV_BRIEF.md or work/ drafts).

        Strictly whitelists ONLY `<output_root>/<run_id>/u-local/DEV_BRIEF_NEXT.md` (Scheme A) and
        `<output_root>/<run_id>/DEV_BRIEF_NEXT.md`, acquires shared `LOCK_SH` on `.u-local.publish.lock`
        when present, and strictly matches `(run_id, competition/target)` to prevent cross-competition bleed.
        """
        briefs: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()
        seen_run_digest: set[Tuple[str, str]] = set()
        comp_tokens = self._competition_tokens(competition)
        comp_low = (competition or "").strip().lower()

        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        candidates: List[Tuple[Path, Path, bool]] = []  # (file_path, owning_root, is_scheme_a)

        if output_root.is_dir():
            for p in output_root.glob("*/u-local/DEV_BRIEF_NEXT.md"):
                candidates.append((p, output_root, True))
            for p in output_root.glob("*/DEV_BRIEF_NEXT.md"):
                candidates.append((p, output_root, False))

        # Check discovered historical Gen 2 runs that belong to this line's output root
        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            rdir_raw = str(r.get("run_dir") or "").strip()
            if not rdir_raw:
                continue
            rdir = _safe_resolve_under(Path(rdir_raw), [output_root], expect="dir")
            if rdir is not None and rdir.parent == output_root.resolve():
                cand_a = rdir / "u-local" / "DEV_BRIEF_NEXT.md"
                if cand_a.is_file():
                    candidates.append((cand_a, output_root, True))
                cand = rdir / "DEV_BRIEF_NEXT.md"
                if cand.is_file():
                    candidates.append((cand, output_root, False))

        valid_files: List[Tuple[Path, Path, bool]] = []
        for cand, owner_root, is_scheme_a in candidates:
            if cand.name != "DEV_BRIEF_NEXT.md":
                continue
            resolved = _safe_resolve_under(cand, [owner_root], expect="file")
            if resolved is None:
                continue
            root_res = owner_root.resolve()
            rel_parts = resolved.relative_to(root_res).parts
            # Strictly whitelist published paths only: (<run_id>, "u-local", "DEV_BRIEF_NEXT.md") or (<run_id>, "DEV_BRIEF_NEXT.md")
            # Explicitly reject any work/ drafts or staging directories!
            if "work" in rel_parts or any(part.startswith(".") for part in rel_parts):
                continue
            if len(rel_parts) == 3:
                if rel_parts[1] != "u-local" or rel_parts[2] != "DEV_BRIEF_NEXT.md":
                    continue
                is_scheme_a = True
            elif len(rel_parts) == 2:
                if rel_parts[1] != "DEV_BRIEF_NEXT.md":
                    continue
                is_scheme_a = False
            else:
                continue
            valid_files.append((resolved, root_res, is_scheme_a))

        # Deduplicate exact paths & sort newest-first (with Scheme A preferred over identical top-level copy)
        uniq: Dict[str, Tuple[Path, Path, bool]] = {}
        for fp, root, is_scheme_a in valid_files:
            key = str(fp)
            if key not in uniq or is_scheme_a:
                uniq[key] = (fp, root, is_scheme_a)

        ordered = sorted(
            uniq.items(),
            key=lambda kv: (kv[1][0].stat().st_mtime, 1 if kv[1][2] else 0),
            reverse=True,
        )

        def _matches_target_value(val: str) -> bool:
            s = (val or "").strip().lower()
            if not s:
                return False
            if s == comp_low or s == f"{line}:{comp_low}":
                return True
            if ":" in s:
                s_slug = s.split(":", 1)[1]
                if s_slug == comp_low:
                    return True
            return any(tok in s for tok in comp_tokens)

        for rp, (fp, root, is_scheme_a) in ordered:
            if rp in seen_paths:
                continue
            rel_parts = fp.relative_to(root).parts
            run_id_name = rel_parts[0]
            run_dir_p = root / run_id_name
            lock_p = run_dir_p / ".u-local.publish.lock"
            lock_fd: Optional[int] = None
            try:
                if lock_p.is_file() and not lock_p.is_symlink():
                    lock_fd = os.open(str(lock_p), os.O_RDONLY)
                    fcntl.flock(lock_fd, fcntl.LOCK_SH)
                if not fp.is_file() or fp.is_symlink():
                    continue

                # Structured identity check first: exact (run_id, competition/target) match prevents cross-competition bleed
                meta_matched: Optional[bool] = None
                pub_meta_p = run_dir_p / "u-local" / "PUBLISH_META.json"
                if pub_meta_p.is_file() and not pub_meta_p.is_symlink():
                    pmeta = _read_json_safe(pub_meta_p) or {}
                    p_rid = str(pmeta.get("run_id") or "").strip()
                    if p_rid and p_rid != run_id_name:
                        continue
                    p_targets = [
                        str(pmeta.get("competition") or ""),
                        str(pmeta.get("target_slug") or ""),
                        str(pmeta.get("target_id") or ""),
                    ]
                    if any(x.strip() for x in p_targets):
                        meta_matched = any(_matches_target_value(x) for x in p_targets)

                if meta_matched is None:
                    urep_p = run_dir_p / "u-local" / "U_REPORT.json"
                    if urep_p.is_file() and not urep_p.is_symlink():
                        udoc = _read_json_safe(urep_p) or {}
                        u_rid = str(udoc.get("run_id") or "").strip()
                        if u_rid and u_rid != run_id_name:
                            continue
                        if udoc.get("status") not in (None, "ok", "degraded"):
                            continue
                        u_comp = str(udoc.get("competition") or udoc.get("task") or "").strip()
                        if u_comp and u_comp.lower() not in ("kaggle", "darvin"):
                            meta_matched = _matches_target_value(u_comp)

                if meta_matched is None:
                    judge_p = self.gen2_state_dir / run_id_name / "JUDGE.json"
                    if judge_p.is_file() and not judge_p.is_symlink():
                        jdoc = _read_json_safe(judge_p) or {}
                        j_comp = str(
                            ((jdoc.get("kaggle") or {}).get("competition") if isinstance(jdoc.get("kaggle"), dict) else "")
                            or ((jdoc.get("darvin") or {}).get("slug") if isinstance(jdoc.get("darvin"), dict) else "")
                            or ((jdoc.get("word") or {}).get("slug") if isinstance(jdoc.get("word"), dict) else "")
                        ).strip()
                        if j_comp:
                            meta_matched = _matches_target_value(j_comp)

                if meta_matched is False:
                    continue
                if meta_matched is None:
                    # Fallback strictly on run_id directory name (NEVER loose body text matching!)
                    if not _matches_target_value(run_id_name):
                        continue

                content_bytes = fp.read_bytes()
                if not content_bytes.strip():
                    continue
                content_digest = hashlib.sha256(content_bytes).hexdigest()[:16]
                st = fp.stat()
            except OSError:
                continue
            finally:
                if lock_fd is not None:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass

            run_bucket = run_id_name
            if content_digest and (run_bucket, content_digest) in seen_run_digest:
                continue
            if content_digest:
                seen_run_digest.add((run_bucket, content_digest))
            seen_paths.add(rp)
            rel = str(fp.relative_to(root))
            bid = "u-brief:" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
            prefix = "Scheme A U-Local 续跑简报" if is_scheme_a else "U-Local 续跑简报"
            briefs.append(
                {
                    "id": bid,
                    "label": f"{prefix} · {rel} ({st.st_size} B)",
                    "kind": "u_local_scheme_a" if is_scheme_a else "u_local_next",
                    "source_label": rel,
                    "path": fp,
                    "owner_root": root,
                    "mtime": st.st_mtime,
                    "size_bytes": st.st_size,
                }
            )
        return briefs

    @staticmethod
    def _competition_tokens(competition: str) -> List[str]:
        low = (competition or "").strip().lower()
        tokens = [low]
        if "quantum" in low:
            tokens.extend(["quantum", "google-verifiable-quantum-circuit-compilation"])
        if "name-that-llm" in low or "ntl" in low:
            tokens.extend(["ntl", "name-that-llm"])
        if "enveda" in low or "casmi" in low:
            tokens.extend(["enveda", "casmi"])
        if "word" in low:
            tokens.extend(["word_delivery", "word-delivery", "word-docx-dev", "word-dr"])
        if "ppt" in low or "322" in low:
            tokens.extend(["ppt322", "ppt-322"])
        for slug in ("obstacle270", "action314", "vop294", "face255", "asr277"):
            if slug in low:
                tokens.append(slug)
        return list(dict.fromkeys(t for t in tokens if t))

    # ── Batch Systemd Querying & Unified Run Liveness / Capability Assessment ─

    def _query_systemd_units_batch(self, unit_names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """Query multiple systemd --user units in a single `systemctl --user show` invocation."""
        clean_units: List[str] = []
        seen: set[str] = set()
        for u in unit_names:
            s = str(u or "").strip()
            if s and _SAFE_UNIT_RE.match(s) and s not in seen:
                seen.add(s)
                clean_units.append(s)
        if not clean_units:
            return {}

        default_entry = lambda: {
            "active_state": "unknown",
            "sub_state": "unknown",
            "main_pid": 0,
            "kill_signal": "",
            "result": "",
            "exec_main_status": None,
            "exec_main_code": None,
        }
        out: Dict[str, Dict[str, Any]] = {u: default_entry() for u in clean_units}
        try:
            proc = self._runner(
                [
                    "systemctl",
                    "--user",
                    "show",
                    *clean_units,
                    "-p",
                    "Id,ActiveState,SubState,MainPID,KillSignal,Result,ExecMainStatus,ExecMainCode",
                ],
                timeout=5.0,
            )
            if proc.returncode != 0:
                return out
            blocks = re.split(r"\n\s*\n", (proc.stdout or "").strip())
            for idx, blk in enumerate(blocks):
                if not blk.strip():
                    continue
                kv: Dict[str, str] = {}
                for line in blk.splitlines():
                    if "=" in line:
                        k, _, v = line.partition("=")
                        kv[k.strip()] = v.strip()
                uid = kv.get("Id") or (clean_units[idx] if idx < len(clean_units) else "")
                if uid not in out and idx < len(clean_units):
                    uid = clean_units[idx]
                if uid not in out:
                    continue
                try:
                    mpid = int(kv.get("MainPID") or "0")
                except ValueError:
                    mpid = 0
                ems: Optional[int] = None
                if kv.get("ExecMainStatus", "").lstrip("-").isdigit():
                    ems = int(kv["ExecMainStatus"])
                out[uid] = {
                    "active_state": kv.get("ActiveState", "unknown"),
                    "sub_state": kv.get("SubState", "unknown"),
                    "main_pid": mpid,
                    "kill_signal": kv.get("KillSignal", ""),
                    "result": kv.get("Result", ""),
                    "exec_main_status": ems,
                    "exec_main_code": kv.get("ExecMainCode", ""),
                }
        except Exception:
            pass
        return out

    def _find_managed_start_job(
        self,
        run_id: str,
        *,
        run_dir: Optional[Path] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find the latest exact board-managed start job bound to (run_id, run_dir)."""
        with self._lock:
            jobs_snap = list(self._jobs)
        for j in jobs_snap:
            if j.get("action") != "start":
                continue
            if str(j.get("run_id") or "") != run_id:
                continue
            uname = str(j.get("unit_name") or "").strip()
            jdir = str(j.get("run_dir") or "").strip()
            if not uname or not _SAFE_UNIT_RE.match(uname) or not jdir:
                continue
            if run_dir is not None:
                try:
                    if Path(jdir).resolve() != run_dir.resolve():
                        continue
                except OSError:
                    continue
            return dict(j)
        return None

    def _reconcile_jobs_locked(self, sd_states: Dict[str, Dict[str, Any]]) -> bool:
        """Reconcile pending_start/start_unknown/launched jobs against authoritative systemd states."""
        changed = False
        now = self._clock()
        for j in self._jobs:
            if j.get("action") != "start":
                continue
            uname = str(j.get("unit_name") or "").strip()
            if not uname or uname not in sd_states:
                continue
            sd = sd_states[uname]
            st = str(j.get("status") or "")
            act = str(sd.get("active_state") or "unknown")
            res = str(sd.get("result") or "")
            ems = sd.get("exec_main_status")
            if st in ("pending_start", "start_unknown"):
                if act in ("active", "activating", "reloading"):
                    j["status"] = "launched"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "failed" or (res and res != "success"):
                    j["status"] = "failed"
                    j["error"] = j.get("error") or f"systemd_unit_{act}:{res}"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "inactive":
                    if ems == 0 and res in ("", "success"):
                        j["status"] = "exited"
                    else:
                        j["status"] = "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
            elif st == "launched":
                if act == "failed" or (res and res != "success"):
                    j["status"] = "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "inactive":
                    j["status"] = "exited" if (ems in (None, 0) and res in ("", "success")) else "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
        return changed

    def _classify_run_line(
        self,
        run_id: str,
        *,
        gen2_run: Optional[Dict[str, Any]] = None,
        judge_doc: Optional[Dict[str, Any]] = None,
        managed_job: Optional[Dict[str, Any]] = None,
    ) -> str:
        if managed_job and managed_job.get("line") in ("kaggle", "darvin"):
            return str(managed_job["line"])
        if isinstance(judge_doc, dict):
            tk = str(judge_doc.get("task") or "").lower()
            if tk == "kaggle":
                return "kaggle"
            if tk == "darvin":
                return "darvin"
            if tk == "traffic":
                return "research"
        if isinstance(gen2_run, dict):
            explicit = str(gen2_run.get("line") or "").lower()
            if explicit in ("kaggle", "darvin", "research"):
                return explicit
            tk = str(gen2_run.get("task") or gen2_run.get("competition") or "").lower()
            if "traffic" in tk or "mle" in tk or "rsi-research" in tk:
                return "research"
        low = run_id.lower()
        if "darvin" in low or "ppt322" in low or "word" in low:
            return "darvin"
        if "traffic" in low or "mlebench" in low or "research" in low:
            return "research"
        return "kaggle"

    def _assess_run_state(
        self,
        run_id: str,
        *,
        gen2_run: Optional[Dict[str, Any]] = None,
        managed_job: Optional[Dict[str, Any]] = None,
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Single authoritative liveness, telemetry freshness & capability evaluator for console, note, stop, and resume."""
        if not run_id or not _SAFE_RUN_ID_RE.match(run_id):
            return None

        priv_dir = _safe_resolve_under(self.gen2_state_dir / run_id, [self.gen2_state_dir], expect="dir")
        run_doc = _read_json_safe(priv_dir / "RUN.json") if priv_dir is not None else None
        judge_doc = _read_json_safe(priv_dir / "JUDGE.json") if priv_dir is not None else None

        # Pre-lookup managed start job so freshly-launched runs without RUN.json yet are still stoppable
        cand_managed = managed_job if managed_job is not None else self._find_managed_start_job(run_id)

        # Determine canonical run_dir strictly within per-line output roots
        raw_dir: Optional[Path] = None
        if isinstance(gen2_run, dict) and gen2_run.get("run_dir"):
            raw_dir = Path(str(gen2_run["run_dir"]))
        elif run_doc and run_doc.get("run_path"):
            raw_dir = Path(str(run_doc["run_path"]))
        elif cand_managed and cand_managed.get("run_dir"):
            raw_dir = Path(str(cand_managed["run_dir"]))

        if raw_dir is None:
            return None

        line = self._classify_run_line(run_id, gen2_run=gen2_run, judge_doc=judge_doc, managed_job=cand_managed)
        allowed_roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
        run_dir = _safe_resolve_under(raw_dir, allowed_roots, expect="any", allow_missing_leaf=True)
        if run_dir is None:
            return None

        # Enforce exact (run_id, run_dir) match for managed job binding
        managed_job = self._find_managed_start_job(run_id, run_dir=run_dir)

        uname = str(managed_job.get("unit_name") or "").strip() if managed_job else ""
        sd: Optional[Dict[str, Any]] = None
        if uname:
            if sd_states is not None and uname in sd_states:
                sd = sd_states[uname]
            else:
                sd = self._query_systemd_units_batch([uname]).get(uname)

        sd_active = bool(sd and sd.get("active_state") in ("active", "activating", "reloading"))

        phase = str(
            (run_doc.get("phase") if run_doc else None)
            or (gen2_run.get("phase") if isinstance(gen2_run, dict) else None)
            or ("starting" if sd_active else "unknown")
        ).lower()
        writer_exited_at = run_doc.get("writer_exited_at") if isinstance(run_doc, dict) else None
        box_stopped = run_doc.get("box_stopped") if isinstance(run_doc, dict) else None
        writer_explicitly_exited = (writer_exited_at is not None) or (
            box_stopped is True and phase in ("fault", "exited", "expired", "stopped")
        )

        # Authoritative liveness: NEVER kill/invalidate active status based on 300s heartbeat age!
        if phase == "sealed":
            is_running = False
            eff_status = "completed"
        elif uname and sd is not None and sd.get("active_state") != "unknown":
            # Board-managed unit: authoritative state from systemd --user
            is_running = sd_active
            if sd_active:
                eff_status = "running"
            elif sd.get("active_state") == "failed":
                eff_status = "crashed"
            else:
                eff_status = "exited"
        else:
            # External run: trust explicit writer_exited_at / phase, never heartbeat timeout!
            raw_eff = str((gen2_run or {}).get("effective_status") or "").lower()
            if writer_explicitly_exited or phase in _TERMINAL_PHASES or raw_eff in ("completed", "crashed", "exited"):
                is_running = False
                eff_status = "crashed" if phase in ("fault", "expired") else (raw_eff or "exited")
            elif phase in _ACTIVE_PHASES or raw_eff == "running":
                is_running = True
                eff_status = "running"
            else:
                is_running = False
                eff_status = raw_eff or "unknown"

        # Independent telemetry freshness (never conflated with liveness)
        now_ts = self._clock()
        updated_at = (gen2_run or {}).get("updated_at") or (managed_job.get("created_at") if managed_job else None)
        hb_age, freshness, telemetry_note = _telemetry_freshness(updated_at, now_ts)

        inbox_resolved = _safe_resolve_under(run_dir / "inbox", allowed_roots, expect="dir")
        has_inbox = inbox_resolved is not None

        can_note = bool(is_running and has_inbox)
        is_managed = bool(uname)
        can_stop = bool(is_running and is_managed and sd_active)
        if can_stop:
            stop_disabled_reason = None
        elif not is_running:
            stop_disabled_reason = "运行未处于活动状态"
        elif not is_managed:
            stop_disabled_reason = "非面板托管运行，为防误杀暂不支持前端停机"
        else:
            stop_disabled_reason = "托管 systemd unit 当前非活动状态"

        stop_sem = _stop_semantics_for_line(line)

        # Resume eligibility: strictly not running, not sealed, writer explicitly exited, policy intact
        can_resume = False
        resume_kind: Optional[str] = None
        if (not is_running) and (phase != "sealed") and writer_explicitly_exited and priv_dir is not None and run_dir.is_dir():
            if line == "kaggle":
                lp = _read_json_safe(priv_dir / "LAUNCH_POLICY.json")
                if lp is not None and judge_doc is not None:
                    can_resume = True
                    resume_kind = "inplace_resume"
            elif line == "darvin":
                d_slug = str(((judge_doc or {}).get("darvin") or {}).get("slug") or "").lower()
                if d_slug == "ppt322" or "ppt322" in run_id.lower():
                    can_resume = True
                    resume_kind = "new_continuation"
                elif _read_json_safe(priv_dir / "LAUNCH_POLICY.json") is not None and judge_doc is not None:
                    can_resume = True
                    resume_kind = "inplace_resume"

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "private_dir": str(priv_dir) if priv_dir is not None else None,
            "line": line,
            "competition": (
                (gen2_run or {}).get("competition")
                or ((judge_doc or {}).get("kaggle") or {}).get("competition")
                or (managed_job.get("target_name") if managed_job else "")
            ),
            "phase": phase,
            "effective_status": eff_status,
            "is_running": is_running,
            "worker": (gen2_run or {}).get("worker") or (run_doc.get("host") if run_doc else None),
            "gpu_indices": (gen2_run or {}).get("gpu_indices"),
            "remaining_sec": (gen2_run or {}).get("remaining_sec") if is_running else None,
            "updated_at": updated_at,
            "heartbeat_age_sec": hb_age,
            "telemetry_freshness": freshness,
            "telemetry_note": telemetry_note,
            "dev_score": (
                ((gen2_run or {}).get("dev_champion") or {}).get("dev_score")
                if isinstance((gen2_run or {}).get("dev_champion"), dict)
                else None
            ),
            "managed": is_managed,
            "unit_name": uname or None,
            "systemd": sd,
            "stop_mode": stop_sem["stop_mode"],
            "stop_signal": stop_sem["stop_signal"],
            "stop_mode_label": stop_sem["stop_mode_label"],
            "stop_mode_detail": stop_sem["stop_mode_detail"],
            "can_note": can_note,
            "can_stop": can_stop,
            "stop_disabled_reason": stop_disabled_reason,
            "can_resume": can_resume,
            "resume_kind": resume_kind,
            "writer_exited_at": writer_exited_at,
        }

    def _discover_resumable_runs(
        self,
        line: str,
        competition_or_slug: str,
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Discover strictly eligible non-sealed, writer-exited runs with intact frozen policy."""
        out: List[Dict[str, Any]] = []
        if not self.gen2_state_dir.is_dir():
            return out
        low_target = competition_or_slug.lower()
        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}

        for child in sorted(self.gen2_state_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if child.is_symlink() or not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
                continue
            run_doc = _read_json_safe(child / "RUN.json")
            if not run_doc:
                continue
            judge_doc = _read_json_safe(child / "JUDGE.json") or {}
            task_kind = str(judge_doc.get("task") or "").lower()
            if line == "kaggle":
                if task_kind != "kaggle":
                    continue
                k_comp = str(((judge_doc.get("kaggle") or {}).get("competition")) or "").lower()
                if k_comp != low_target:
                    continue
            elif line == "darvin":
                if task_kind != "darvin":
                    continue
                d_slug = str(((judge_doc.get("darvin") or {}).get("slug")) or "").lower()
                if d_slug != low_target and low_target not in child.name.lower():
                    continue
            else:
                continue

            assessed = self._assess_run_state(
                child.name,
                gen2_run=gen2_by_id.get(child.name),
                sd_states=sd_states,
            )
            if assessed is None or not assessed["can_resume"]:
                continue

            launch_policy = _read_json_safe(child / "LAUNCH_POLICY.json")
            host_snapshot = run_doc.get("host_snapshot") if isinstance(run_doc.get("host_snapshot"), dict) else None
            snap_script: Optional[Path] = None
            if host_snapshot and host_snapshot.get("snapshot_path"):
                cand_snap = Path(str(host_snapshot["snapshot_path"])) / "scripts/gen2_run.py"
                resolved_snap = _safe_resolve_under(cand_snap, [Path(assessed["run_dir"])], expect="file")
                if resolved_snap is None:
                    # Frozen snapshot referenced in RUN.json is missing/drifted -> exclude from resumable
                    continue
                snap_script = resolved_snap

            kind_label = "基于此轮新建延续目录 (New Continuation)" if assessed["resume_kind"] == "new_continuation" else "原地续跑"
            out.append(
                {
                    "run_id": child.name,
                    "run_dir": assessed["run_dir"],
                    "private_dir": str(child.resolve()),
                    "phase": assessed["phase"],
                    "worker": run_doc.get("host"),
                    "session_id": run_doc.get("session_id"),
                    "resumable": True,
                    "resume_kind": assessed["resume_kind"],
                    "launch_policy": launch_policy,
                    "judge_doc": judge_doc,
                    "snapshot_script": str(snap_script) if snap_script else None,
                    "label": f"{child.name} ({assessed['phase']}, {run_doc.get('host') or '?'} · {kind_label})",
                }
            )
        return out[:20]

    # ── Target Discovery (Internal Rich Registry) ────────────────────────────

    def _build_internal_registry(
        self,
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        env_profiles = self._discover_env_profiles()
        image_receipts = self._discover_image_receipts()
        kaggle_py = self.kaggle_repo_dir / ".venv/bin/python"
        kaggle_script = self.kaggle_repo_dir / "scripts/gen2_run.py"
        darvin_py = self.darvin_repo_dir / ".venv/bin/python"
        darvin_script = self.darvin_repo_dir / "darvin_gen2_runner.py"

        # Pre-batch systemd states for all ledger jobs if caller didn't supply them
        if sd_states is None:
            with self._lock:
                unit_names = [
                    str(j.get("unit_name") or "")
                    for j in self._jobs[:60]
                    if j.get("action") == "start" and j.get("unit_name")
                ]
            sd_states = self._query_systemd_units_batch(unit_names)

        targets: Dict[str, Dict[str, Any]] = {}

        # Kaggle valid image profiles: intersection of gen2_run IMAGE_PROFILES={"full","vllm"} & discovered receipts
        kaggle_img_opts = [
            {"value": k, "label": image_receipts[k]["label"]}
            for k in ("full", "vllm")
            if k in image_receipts
        ] or [{"value": "full", "label": "full (gen2-dev:full · 缺少本地回执)"}]

        # ── 1. Kaggle Gen 2 Targets from ~/.local/state/gen2-tasks/* ─────────
        by_comp: Dict[str, List[Tuple[Path, Dict[str, Any]]]] = {}
        if self.kaggle_tasks_dir.is_dir():
            for td in sorted(self.kaggle_tasks_dir.iterdir()):
                resolved_td = _safe_resolve_under(td, [self.kaggle_tasks_dir], expect="dir")
                if resolved_td is None:
                    continue
                contract_p = _safe_resolve_under(resolved_td / "kaggle_contract.json", [resolved_td], expect="file")
                if contract_p is None:
                    continue
                doc = _read_json_safe(contract_p)
                if not doc or not doc.get("competition"):
                    continue
                comp = str(doc["competition"]).strip()
                by_comp.setdefault(comp, []).append((resolved_td, doc))

        for comp, items in sorted(by_comp.items()):
            items_sorted = sorted(
                items,
                key=lambda x: (x[0].stat().st_mtime, _natural_sort_key(x[0].name)),
                reverse=True,
            )
            latest_dir, latest_doc = items_sorted[0]
            tid = f"kaggle:{comp}"

            plat_doc = _read_json_safe(latest_dir / "platform_config.json") or {}
            acct_policy = latest_doc.get("account_policy") if isinstance(latest_doc.get("account_policy"), dict) else {}
            selected_acct = str(acct_policy.get("selected_account") or "").strip().lower()
            allowed_accts = [str(x).strip().lower() for x in (plat_doc.get("allowed_accounts") or []) if str(x).strip()]
            main_account_conflict = (
                selected_acct == _KAGGLE_MAIN_ACCOUNT
                or _KAGGLE_MAIN_ACCOUNT in allowed_accts
            )
            task_accts_file = Path(str(plat_doc["accounts_file"])) if plat_doc.get("accounts_file") else None
            daily_limit = int(acct_policy.get("daily_limit") or 5)
            account_pool = self._discover_kaggle_accounts(
                competition=comp,
                task_accounts_file=task_accts_file,
                daily_limit=daily_limit,
            )

            startpoints: List[Dict[str, Any]] = []
            for idx, (td, doc) in enumerate(items_sorted):
                t0_score = doc.get("t0_dev_score")
                score_note = f" · T0={t0_score:.5g}" if isinstance(t0_score, (int, float)) else ""
                gpu_doc = doc.get("gpu") if isinstance(doc.get("gpu"), dict) else {}
                mb_doc = doc.get("model_budget") if isinstance(doc.get("model_budget"), dict) else {}
                pricing_doc = mb_doc.get("pricing") if isinstance(mb_doc.get("pricing"), dict) else {}
                eff_model = str(pricing_doc.get("model") or doc.get("model") or "gpt-6.2-astra")
                online_tools = [str(x) for x in (doc.get("online_tools") or []) if isinstance(x, str)]
                ban_reason = _contract_forbids_platform_submission(doc, td / "rules.md")
                startpoints.append(
                    {
                        "id": f"task:{td.name}",
                        "label": f"{td.name}{' (最新热继承契约)' if idx == 0 else ''}{score_note}",
                        "kind": "kaggle_task_contract",
                        "startpoint_kind": "history_carryover",
                        "task_dir": str(td),
                        "contract_path": str(td / "kaggle_contract.json"),
                        "platform_config_path": str(td / "platform_config.json"),
                        "rules_path": str(td / "rules.md"),
                        "t0_dev_score": t0_score,
                        "round_id": doc.get("round_id") or td.name,
                        "auth_mode": str(doc.get("auth_mode") or "subscription"),
                        "pi_api": str(doc.get("pi_api") or "openai-responses"),
                        "model": eff_model,
                        "submission_deadline": doc.get("submission_deadline"),
                        "min_free_gib": float(gpu_doc.get("min_free_gib") or 16),
                        "gpu_count": int(gpu_doc.get("gpu_count") or 1),
                        "online_tools": online_tools,
                        "platform_submissions_disabled": ban_reason is not None,
                        "platform_submissions_disabled_reason": ban_reason,
                        "has_valid_seed": True,
                    }
                )
            # Clean greenfield seed entry: bind a REAL independent read-only skeleton dir + structured public data allowlist
            warm_sp_id = startpoints[0]["id"]
            clean_sp_id = f"clean:{latest_dir.name}"
            latest_sp = startpoints[0]
            t0_entry_name = str(latest_doc.get("t0_entry") or "candidate.py").strip() or "candidate.py"
            clean_seed_dir = self._ensure_kaggle_clean_seed(comp, t0_entry_name)
            carryover_toks = (
                "carryover", "pre-pause", "prior", "history", "prev-round",
                "archive", "checkpoint", "warm", "resume", "solution", "baseline",
            )
            raw_ro = latest_doc.get("readonly") if isinstance(latest_doc.get("readonly"), dict) else {}
            clean_public_allowlist = sorted(
                str(k)
                for k, v in raw_ro.items()
                if not any(tok in f"{k} {Path(str(v)).name}".lower() for tok in carryover_toks)
            )
            startpoints.append(
                {
                    "id": clean_sp_id,
                    "label": (
                        f"干净绿地种子 · {comp} (clean_skeleton · 物理隔离骨架)"
                        if clean_seed_dir is not None
                        else f"缺少独立绿地骨架 · {latest_dir.name} (绿地模式不可发车 · fail-closed)"
                    ),
                    "kind": "kaggle_clean_seed",
                    "startpoint_kind": "clean_skeleton" if clean_seed_dir is not None else "missing_clean_skeleton",
                    "startpoint_path": str(clean_seed_dir) if clean_seed_dir is not None else None,
                    "has_valid_seed": clean_seed_dir is not None,
                    "public_data_allowlist": clean_public_allowlist,
                    "task_dir": latest_sp["task_dir"],
                    "contract_path": latest_sp["contract_path"],
                    "platform_config_path": latest_sp["platform_config_path"],
                    "rules_path": latest_sp["rules_path"],
                    "t0_dev_score": None,
                    "round_id": f"{latest_dir.name}-clean",
                    "auth_mode": latest_sp["auth_mode"],
                    "pi_api": latest_sp["pi_api"],
                    "model": latest_sp["model"],
                    "submission_deadline": latest_sp["submission_deadline"],
                    "min_free_gib": latest_sp["min_free_gib"],
                    "gpu_count": latest_sp["gpu_count"],
                    "online_tools": list(latest_sp["online_tools"]),
                    "platform_submissions_disabled": bool(latest_sp["platform_submissions_disabled"]),
                    "platform_submissions_disabled_reason": latest_sp["platform_submissions_disabled_reason"],
                }
            )

            briefs = self._discover_readonly_briefs(comp, gen2_runs=gen2_runs)
            resumable = self._discover_resumable_runs("kaggle", comp, gen2_runs=gen2_runs, sd_states=sd_states)
            tree_path = _safe_resolve_under(self.kaggle_memory_dir / comp / "TREE.md", [self.kaggle_memory_dir], expect="file")
            mb = latest_doc.get("model_budget") if isinstance(latest_doc.get("model_budget"), dict) else {}
            gpu_cfg = latest_doc.get("gpu") if isinstance(latest_doc.get("gpu"), dict) else {}
            default_sub_model = str(mb.get("subagent_model") or "phanrouter-PR-O-6.2-sol")
            default_sub_cost = float(mb.get("subagent_max_cost_usd") or 250.0)
            default_sub_prof = "rsi-lab-kaggle-provider" if "rsi-lab-kaggle-provider" in env_profiles else (next(iter(env_profiles), ""))
            comp_type = str(latest_doc.get("type") or "type_c")
            task_timeouts = _resolve_task_timeouts(comp, "kaggle")
            default_score_timeout = task_timeouts["score_timeout"]
            default_delivery_timeout = task_timeouts["delivery_timeout"]
            non_main_test_accts = [
                a for a in ([selected_acct] if selected_acct else []) + allowed_accts
                if a and a != _KAGGLE_MAIN_ACCOUNT
            ]
            default_test_accounts: List[str] = []
            for a in non_main_test_accts:
                if a not in default_test_accounts:
                    default_test_accounts.append(a)
            latest_ban_reason = latest_sp.get("platform_submissions_disabled_reason")
            platform_disabled_latest = bool(latest_sp.get("platform_submissions_disabled"))
            default_enable_platform = (
                bool(default_test_accounts)
                and (not main_account_conflict)
                and (not platform_disabled_latest)
                and ("enveda" not in comp.lower())
            )
            contract_min_free = float(gpu_cfg.get("min_free_gib") or 16)
            contract_auth_mode = str(latest_doc.get("auth_mode") or "subscription")
            online_tools_latest = [str(x) for x in (latest_doc.get("online_tools") or []) if isinstance(x, str)]
            web_search_auth_latest = "web_search" in online_tools_latest
            default_search_prof = (
                "rsi-lab-provider"
                if (web_search_auth_latest and "rsi-lab-provider" in env_profiles and env_profiles["rsi-lab-provider"].get("has_search_keys"))
                else next(
                    (pid for pid, p in env_profiles.items() if web_search_auth_latest and p.get("has_search_keys")),
                    "none",
                )
            )
            default_sub_prof = (
                "rsi-lab-kaggle-provider"
                if ("rsi-lab-kaggle-provider" in env_profiles and env_profiles["rsi-lab-kaggle-provider"].get("has_model_gateway"))
                else next(
                    (pid for pid, p in env_profiles.items() if p.get("has_model_gateway")),
                    "",
                )
            )

            defaults: Dict[str, Any] = {
                "start_mode": "warm",
                "startpoint_id": warm_sp_id,
                "resume_run_id": resumable[0]["run_id"] if resumable else "",
                "dev_brief_id": "none",
                "tree_enabled": tree_path is not None,
                "tree_writeback_enabled": tree_path is not None,
                "isolate_cache": False,
                "run_label": "",
                "image_profile": kaggle_img_opts[0]["value"],
                "seconds": 21600,
                "seal_buffer": int(latest_doc.get("seal_buffer_sec") or 1800),
                "early_finish": "deny",
                "subagent_max_cost_usd": default_sub_cost,
                "score_timeout": default_score_timeout,
                "delivery_timeout": default_delivery_timeout,
                "eval_concurrency": 1,
                "crash_limit": 2,
                "worker": "auto",
                "gpu_enabled": True,
                "gpus": int(gpu_cfg.get("gpu_count") or 1),
                "gpu_indices": "",
                "min_free_gib": int(contract_min_free) if contract_min_free.is_integer() else contract_min_free,
                "cpus": 16,
                "memory_gib": 64,
                "shm_gib": 32 if "enveda" not in comp.lower() else 16,
                "pids": 1024,
                "auth_mode": contract_auth_mode,
                "model": latest_sp["model"],
                "thinking": "high",
                "gateway_profile": default_sub_prof,
                "subagent_enabled": bool(default_sub_model),
                "subagent_model": default_sub_model,
                "subagent_upstream": "gateway",
                "subagent_gateway_profile": default_sub_prof,
                "subagent_thinking": "high",
                "quota_policy": "pause",
                "quota_limit": 0,
                "vision": "auto",
                "enable_platform": default_enable_platform,
                "submission_accounts": list(default_test_accounts) if default_enable_platform else [],
                "allow_main_account_explicit_ack": False,
                "l1_search_enabled": web_search_auth_latest,
                "l1_max_calls_per_run": 50,
                "search_profile": default_search_prof,
                "fetch_enabled": True,
                "paper_enabled": True,
                "l2_egress_enabled": True,
                "l2_allow_public": True,
                "l2_proxy_url": _DEFAULT_PROXY_URL,
                "l2_allowed_domains": "",
                "enable_dr": True,
                "dr_default_provider": "chatgpt",
                "dr_max_per_run": 2,
                "dr_max_per_day": 50,
                "dr_timeout": 2400,
                "dr_min_remaining": 600,
                "alt_worker_enabled": True,
                "alt_worker_max_calls": 3,
                "post_run_auto_u_local": True,
                "post_run_notify": True,
                "frozen_snapshot": "auto",
                "default_skills": True,
                "final_slots": 2,
            }

            supported_keys = [p["key"] for p in _PARAM_SCHEMA_LIST if "kaggle" in p["lines"]]
            stop_sem = _stop_semantics_for_line("kaggle")
            targets[tid] = {
                "id": tid,
                "line": "kaggle",
                "name": comp,
                "slug": comp,
                "metric": latest_doc.get("metric"),
                "competition_type": comp_type,
                "competition_deadline_utc": latest_doc.get("submission_deadline"),
                "test_account": selected_acct or (allowed_accts[0] if allowed_accts else None),
                "main_account_locked": _KAGGLE_MAIN_ACCOUNT,
                "account_pool": account_pool,
                "runner_kind": "kaggle_gen2_run",
                "python_path": kaggle_py,
                "script_path": kaggle_script,
                "workdir": self.kaggle_repo_dir,
                "output_root": self.kaggle_output_root,
                "image_receipts": image_receipts,
                "image_profile_options": kaggle_img_opts,
                "tree_path": tree_path,
                "startpoints": startpoints,
                "briefs": briefs,
                "resumable_runs": resumable,
                "defaults": defaults,
                "supported_params": supported_keys,
                "capabilities": {
                    "gpu_policy": "required",
                    "multi_gpu": True,
                    "max_gpus": 4,
                    "min_free_gib_floor": contract_min_free,
                    "auth_mode_locked": contract_auth_mode,
                    "web_search_authorized": web_search_auth_latest,
                    "platform_submissions_disabled": platform_disabled_latest,
                    "platform_submissions_disabled_reason": latest_ban_reason,
                    "tree_locked": False,
                    "vision_can_disable": True,
                    "supports_host_profile": True,
                    "supports_greenfield": True,
                    "supports_resume": True,
                    "preflight_mode": "host_profile",
                    "clean_startpoint_id": clean_sp_id,
                    "warm_startpoint_id": warm_sp_id,
                    "resume_mode_label": "原地续跑 (--resume · 锁定原策略)",
                    **stop_sem,
                },
            }

        # ── 2. Darvin Gen 2 Targets ──────────────────────────────────────────
        darvin_manifests: Dict[str, Dict[str, Any]] = {}
        comp_dir = self.darvin_repo_dir / "competitions"
        if comp_dir.is_dir():
            for mf in sorted(comp_dir.glob("*/MANIFEST.yaml")):
                doc = _read_yaml_safe(mf)
                if doc:
                    darvin_manifests[str(doc.get("slug") or mf.parent.name)] = doc

        builtin_darvin_tasks = [
            {
                "slug": "obstacle270",
                "subnet_id": 270,
                "title": "Darvin Obstacle Distance (#270)",
                "metric": "dev_obstacle_f1_1m",
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-obstacle270-sota4-r01/input/dev"),
                "truth_path": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-obstacle270-sota4-r01/host-only/DEV_TRUTH.json"),
                "tree_path": self.darvin_repo_dir / "memory/competitions/obstacle270/TREE.md",
                "gpu": True,
            },
            {
                "slug": "action314",
                "subnet_id": 314,
                "title": "Darvin Action Recognition (#314)",
                "metric": "dev_stream_macro_f1",
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-action314-sota68-jp6-r01/startpoint/dev"),
                "truth_path": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-action314-sota68-jp6-r01/host-only/DEV_TRUTH.json"),
                "tree_path": self.darvin_repo_dir / "memory/INDEX.md",
                "gpu": True,
            },
            {
                "slug": "vop294",
                "subnet_id": 294,
                "title": "Darvin Open-Vocab Detection (#294)",
                "metric": "dev_vop_macro_f1",
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-vop294-sota51-r01/input"),
                "truth_path": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-vop294-sota51-r01/host-only/DEV_TRUTH.json"),
                "tree_path": self.darvin_repo_dir / "memory/INDEX.md",
                "gpu": True,
            },
            {
                "slug": "face255",
                "subnet_id": 255,
                "title": "Darvin Face Recognition v2 (#255)",
                "metric": "dev_face_v2_known_f1",
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-face255-v2-r01/input"),
                "truth_path": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-face255-v2-r01/host-only/DEV_TRUTH.json"),
                "tree_path": self.darvin_repo_dir / "memory/INDEX.md",
                "gpu": True,
            },
            {
                "slug": "asr277",
                "subnet_id": 277,
                "title": "Darvin Multilingual ASR (#277)",
                "metric": "dev_asr_known238_score",
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-asr277-sota35-r01/input"),
                "truth_path": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261201-asr277-sota35-r01/host-only/DEV_TRUTH.json"),
                "tree_path": self.darvin_repo_dir / "memory/INDEX.md",
                "gpu": True,
            },
        ]

        gw_candidates = [pid for pid, p in env_profiles.items() if p.get("has_model_gateway")]
        default_darvin_gw = (
            "rsi-research-provider"
            if "rsi-research-provider" in gw_candidates
            else (
                "rsi-lab-kaggle-provider"
                if "rsi-lab-kaggle-provider" in gw_candidates
                else (gw_candidates[0] if gw_candidates else next(iter(env_profiles), ""))
            )
        )
        default_word_gw = (
            "rsi-research-provider"
            if "rsi-research-provider" in gw_candidates
            else default_darvin_gw
        )
        search_candidates = [pid for pid, p in env_profiles.items() if p.get("has_search_keys")]
        default_darvin_search = (
            "rsi-lab-provider"
            if "rsi-lab-provider" in search_candidates
            else (search_candidates[0] if search_candidates else "none")
        )
        darvin_stop_sem = _stop_semantics_for_line("darvin")
        darvin_local_img_opts = (
            [{"value": "full", "label": image_receipts["full"]["label"]}]
            if "full" in image_receipts
            else [{"value": "full", "label": "full (gen2-dev:full 标准全量镜像)"}]
        )
        darvin_office_img_opts = (
            [{"value": "office", "label": image_receipts["office"]["label"]}]
            if "office" in image_receipts
            else [{"value": "office", "label": "office (gen2-dev:office · 缺少本地回执)"}]
        )

        darvin_v012_toolbox_params = [
            "default_skills",
            "l1_search_enabled",
            "l1_max_calls_per_run",
            "search_profile",
            "fetch_enabled",
            "paper_enabled",
            "l2_egress_enabled",
            "l2_allow_public",
            "l2_proxy_url",
            "l2_allowed_domains",
            "enable_dr",
            "dr_default_provider",
            "dr_max_per_run",
            "dr_max_per_day",
            "dr_timeout",
            "dr_min_remaining",
            "alt_worker_enabled",
            "alt_worker_max_calls",
            "post_run_auto_u_local",
        ]
        darvin_v012_toolbox_defaults: Dict[str, Any] = {
            "default_skills": True,
            "l1_search_enabled": default_darvin_search != "none",
            "l1_max_calls_per_run": 50,
            "search_profile": default_darvin_search,
            "fetch_enabled": True,
            "paper_enabled": True,
            "l2_egress_enabled": True,
            "l2_allow_public": True,
            "l2_proxy_url": _DEFAULT_PROXY_URL,
            "l2_allowed_domains": "",
            "enable_dr": True,
            "dr_default_provider": "chatgpt",
            "dr_max_per_run": 2,
            "dr_max_per_day": 50,
            "dr_timeout": 2400,
            "dr_min_remaining": 600,
            "alt_worker_enabled": True,
            "alt_worker_max_calls": 3,
            "post_run_auto_u_local": True,
        }

        darvin_basic_supported = list(
            dict.fromkeys(
                [
                    "start_mode",
                    "startpoint_id",
                    "resume_run_id",
                    "dev_brief_id",
                    "tree_enabled",
                    "tree_writeback_enabled",
                    "isolate_cache",
                    "run_label",
                    "image_profile",
                    "seconds",
                    "seal_buffer",
                    "early_finish",
                    "max_cost_usd",
                    "max_requests",
                    "score_timeout",
                    "delivery_timeout",
                    "worker",
                    "gpu_enabled",
                    "gpu_indices",
                    "min_free_gib",
                    "cpus",
                    "memory_gib",
                    "shm_gib",
                    "pids",
                    "auth_mode",
                    "model",
                    "thinking",
                    "gateway_profile",
                    "quota_limit",
                    "vision",
                    *darvin_v012_toolbox_params,
                    "post_run_notify",
                ]
            )
        )

        if darvin_script.is_file():
            for cfg in builtin_darvin_tasks:
                slug = cfg["slug"]
                tid = f"darvin:{slug}"
                mf = darvin_manifests.get(slug) or {}
                title = str(mf.get("title") or cfg["title"])
                task_to = _resolve_task_timeouts(slug, "darvin")
                warm_sp_id = f"darvin-default:{slug}"
                clean_sp_id = f"darvin-clean:{slug}"
                dev_dir_p = Path(cfg["dev_dir"])
                # Resolve real verified startpoint for generic Darvin tasks (never silently emit null or unverified dirs)
                verified_seed: Optional[Path] = None
                if slug == "obstacle270" and dev_dir_p.is_dir():
                    verified_seed = self._ensure_darvin_clean_seed(slug, dev_dir_p)
                else:
                    for cand_rel in ("predictions.json", "startpoint/predictions.json", "baseline/predictions.json"):
                        cand_p = dev_dir_p / cand_rel
                        if cand_p.is_file() and not cand_p.is_symlink():
                            verified_seed = cand_p.parent.resolve() if cand_p.parent != dev_dir_p else cand_p.resolve()
                            break
                has_seed = verified_seed is not None
                sp_list = [
                    {
                        "id": warm_sp_id,
                        "label": (
                            f"{slug} 默认离线开发集起点 (热继承)"
                            if has_seed
                            else f"{slug} · 缺少已验证起点，暂不可发车（fail-closed）"
                        ),
                        "kind": "darvin_default",
                        "startpoint_kind": "history_carryover",
                        "startpoint_path": str(verified_seed) if verified_seed is not None else None,
                        "has_valid_seed": has_seed,
                        "dev_dir": str(cfg["dev_dir"]),
                        "truth_path": str(cfg["truth_path"]),
                    },
                    {
                        "id": clean_sp_id,
                        "label": (
                            f"{slug} 干净绿地种子 (clean_skeleton)"
                            if has_seed
                            else f"{slug} · 缺少已验证绿地骨架，暂不可发车（fail-closed）"
                        ),
                        "kind": "darvin_clean_seed",
                        "startpoint_kind": "clean_skeleton" if has_seed else "missing_clean_skeleton",
                        "startpoint_path": str(verified_seed) if verified_seed is not None else None,
                        "has_valid_seed": has_seed,
                        "dev_dir": str(cfg["dev_dir"]),
                        "truth_path": str(cfg["truth_path"]),
                    },
                ]
                d_briefs = self._discover_readonly_briefs(slug, gen2_runs=gen2_runs, line="darvin")
                d_resumable = self._discover_resumable_runs("darvin", slug, gen2_runs=gen2_runs, sd_states=sd_states)
                defaults = {
                    "start_mode": "warm",
                    "startpoint_id": warm_sp_id,
                    "resume_run_id": d_resumable[0]["run_id"] if d_resumable else "",
                    "dev_brief_id": "none",
                    "tree_enabled": True,
                    "tree_writeback_enabled": True,
                    "isolate_cache": False,
                    "run_label": "",
                    "image_profile": "full",
                    "seconds": 3600,
                    "seal_buffer": 300,
                    "early_finish": "deny",
                    "max_cost_usd": 15.0,
                    "max_requests": 400,
                    "score_timeout": task_to["score_timeout"],
                    "delivery_timeout": task_to["delivery_timeout"],
                    "worker": "auto",
                    "gpu_enabled": bool(cfg["gpu"]),
                    "gpu_indices": "",
                    "min_free_gib": 16,
                    "cpus": 8,
                    "memory_gib": 32,
                    "shm_gib": 8,
                    "pids": 512,
                    "auth_mode": "gateway",
                    "model": "phanrouter-PR-O-6.2-sol",
                    "thinking": "medium",
                    "gateway_profile": default_darvin_gw,
                    "quota_limit": 0,
                    "vision": "auto",
                    **darvin_v012_toolbox_defaults,
                    "post_run_notify": True,
                }
                targets[tid] = {
                    "id": tid,
                    "line": "darvin",
                    "name": title,
                    "slug": slug,
                    "subnet_id": cfg["subnet_id"],
                    "metric": cfg["metric"],
                    "online_submit_enabled": False,
                    "runner_kind": "darvin_gen2_local",
                    "python_path": darvin_py,
                    "script_path": darvin_script,
                    "workdir": self.darvin_repo_dir,
                    "lock_file": self.darvin_repo_dir / "gen2_thin.lock.json",
                    "output_root": self.darvin_output_root,
                    "dev_dir": cfg["dev_dir"],
                    "truth_path": cfg["truth_path"],
                    "tree_path": cfg["tree_path"],
                    "image_receipts": image_receipts,
                    "image_profile_options": darvin_local_img_opts,
                    "startpoints": sp_list,
                    "briefs": d_briefs,
                    "resumable_runs": d_resumable,
                    "defaults": defaults,
                    "supported_params": darvin_basic_supported,
                    "capabilities": {
                        "gpu_policy": "optional",
                        "multi_gpu": False,
                        "max_gpus": 1,
                        "min_free_gib_floor": 4,
                        "auth_mode_locked": None,
                        "early_finish_locked": None,
                        "web_search_authorized": True,
                        "supports_l1_search": True,
                        "supports_fetch": True,
                        "supports_paper": True,
                        "supports_l2_egress": True,
                        "supports_l3_dr": True,
                        "supports_alt_worker": True,
                        "supports_default_skills": True,
                        "supports_auto_u_local": True,
                        "tree_locked": False,
                        "vision_can_disable": True,
                        "supports_host_profile": True,
                        "supports_greenfield": True,
                        "supports_resume": True,
                        "preflight_mode": "host_profile",
                        "clean_startpoint_id": clean_sp_id,
                        "warm_startpoint_id": warm_sp_id,
                        "resume_mode_label": "原地续跑 (--resume · 锁定原策略)",
                        **darvin_stop_sem,
                    },
                }

        # 2b. Specialized Darvin PPT #322 Office K3+DS Gen 2 runner (v0.1.2 unified --profile)
        ppt_dir = self.darvin_workspace_root / "darvin-rsi-ppt322-office-k3ds-gen2-20261207"
        ppt_script = ppt_dir / "darvin_gen2_runner.py"
        if ppt_script.is_file():
            ppt_py = ppt_dir / ".venv/bin/python"
            sealed_root = ppt_dir / "sealed_baselines"
            ppt_startpoints: List[Dict[str, Any]] = []
            h4_manifest = _safe_resolve_under(sealed_root / "H4_BASELINE_MANIFEST.json", [sealed_root], expect="file")
            if sealed_root.is_dir():
                for child in sorted(sealed_root.iterdir()):
                    resolved_sp = _safe_resolve_under(child, [sealed_root], expect="dir")
                    if resolved_sp is not None:
                        ppt_startpoints.append(
                            {
                                "id": f"ppt-sealed:{resolved_sp.name}",
                                "label": f"封存基线 · {resolved_sp.name[:32]}",
                                "kind": "darvin_sealed_baseline",
                                "startpoint_kind": "history_carryover",
                                "startpoint_path": str(resolved_sp),
                                "baseline_dir": str(resolved_sp),
                                "baseline_manifest": str(h4_manifest) if h4_manifest else "",
                            }
                        )
            ppt_startpoints.append(
                {
                    "id": "ppt-default",
                    "label": "PPT #322 默认冷启动基线 (clean_skeleton)",
                    "kind": "darvin_default",
                    "startpoint_kind": "clean_skeleton",
                    "startpoint_path": None,
                    "baseline_dir": "",
                    "baseline_manifest": "",
                }
            )
            ppt_resumable = self._discover_resumable_runs("darvin", "ppt322", gen2_runs=gen2_runs, sd_states=sd_states)
            ppt_supported = list(
                dict.fromkeys(
                    [
                        "start_mode",
                        "startpoint_id",
                        "resume_run_id",
                        "dev_brief_id",
                        "run_label",
                        "tree_enabled",
                        "isolate_cache",
                        "image_profile",
                        "seconds",
                        "seal_buffer",
                        "early_finish",
                        "max_cost_usd",
                        "subagent_max_cost_usd",
                        "max_requests",
                        "score_timeout",
                        "delivery_timeout",
                        "worker",
                        "gpu_enabled",
                        "gpu_indices",
                        "min_free_gib",
                        "cpus",
                        "memory_gib",
                        "shm_gib",
                        "pids",
                        "auth_mode",
                        "model",
                        "thinking",
                        "gateway_profile",
                        "subagent_enabled",
                        "subagent_model",
                        "subagent_gateway_profile",
                        "subagent_thinking",
                        "vision",
                        *darvin_v012_toolbox_params,
                        "post_run_notify",
                    ]
                )
            )
            ppt_briefs = self._discover_readonly_briefs("ppt322", gen2_runs=gen2_runs, line="darvin")
            targets["darvin:ppt322"] = {
                "id": "darvin:ppt322",
                "line": "darvin",
                "name": "Darvin PPT Agent (#322 · Office Gen 2)",
                "slug": "ppt322",
                "subnet_id": 322,
                "metric": "case_mean_score",
                "online_submit_enabled": False,
                "runner_kind": "darvin_ppt322_gen2",
                "python_path": ppt_py if ppt_py.is_file() else darvin_py,
                "script_path": ppt_script,
                "workdir": ppt_dir,
                "lock_file": ppt_dir / "gen2_thin.lock.json",
                "output_root": self.darvin_output_root,
                "dev_dir": Path("/mnt/disk3/zengzhitao/darvin-rsi/20261204-ppt322-r21-r03/input/dev"),
                "tree_path": ppt_dir / "memory/INDEX.md",
                "image_receipts": image_receipts,
                "image_profile_options": darvin_office_img_opts,
                "startpoints": ppt_startpoints,
                "briefs": ppt_briefs,
                "resumable_runs": ppt_resumable,
                "defaults": {
                    "start_mode": "warm",
                    "startpoint_id": ppt_startpoints[0]["id"],
                    "resume_run_id": ppt_resumable[0]["run_id"] if ppt_resumable else "",
                    "dev_brief_id": "none",
                    "run_label": "",
                    "tree_enabled": True,  # PPT runner always mounts TREE
                    "isolate_cache": False,
                    "image_profile": "office",
                    "seconds": 21600,
                    "seal_buffer": 1800,
                    "early_finish": "deny",
                    "max_cost_usd": 65.0,
                    "subagent_max_cost_usd": 25.0,
                    "max_requests": 4000,
                    "score_timeout": 4800,
                    "delivery_timeout": 180,
                    "worker": "gpu16",
                    "gpu_enabled": False,
                    "gpu_indices": "",
                    "min_free_gib": 16,
                    "cpus": 4,
                    "memory_gib": 16,
                    "shm_gib": 4,
                    "pids": 512,
                    "auth_mode": "gateway",
                    "model": "phanrouter-PR-O-6.2-sol",
                    "thinking": "medium",
                    "gateway_profile": default_darvin_gw,
                    "subagent_enabled": True,
                    "subagent_model": "phanrouter-deepseek-v4.1-flash-1017",
                    "subagent_gateway_profile": default_darvin_gw,
                    "subagent_thinking": "medium",
                    "vision": "on",
                    **darvin_v012_toolbox_defaults,
                    "post_run_notify": True,
                },
                "supported_params": ppt_supported,
                "capabilities": {
                    "gpu_policy": "optional",
                    "multi_gpu": False,
                    "max_gpus": 1,
                    "min_free_gib_floor": 4,
                    "auth_mode_locked": None,
                    "early_finish_locked": None,
                    "web_search_authorized": True,
                    "supports_l1_search": True,
                    "supports_fetch": True,
                    "supports_paper": True,
                    "supports_l2_egress": True,
                    "supports_l3_dr": True,
                    "supports_alt_worker": True,
                    "supports_default_skills": True,
                    "tree_locked": True,
                    "vision_can_disable": False,
                    "supports_host_profile": True,
                    "supports_greenfield": False,
                    "supports_resume": True,
                    "supports_auto_u_local": True,
                    "preflight_mode": "host_profile",
                    "clean_startpoint_id": None,
                    "warm_startpoint_id": ppt_startpoints[0]["id"],
                    "resume_mode_label": "基于此轮新建延续目录 (New Continuation)",
                    **darvin_stop_sem,
                },
            }

        # 2c. Specialized Darvin Word Delivery Gen 2 (fixed CPU on GPU16; v0.1.2 unified --profile + verified R3 champions)
        word_dr_dir = self.darvin_workspace_root / "darvin-rsi-word-dr-gen2-20261207"
        word_base_dir = self.darvin_workspace_root / "darvin-rsi-word-delivery-gen2-20261207"
        word_script = (
            word_dr_dir / "darvin_word_delivery_runner.py"
            if (word_dr_dir / "darvin_word_delivery_runner.py").is_file()
            else (word_base_dir / "darvin_word_delivery_runner.py")
        )
        if word_script.is_file():
            word_workdir = word_script.parent
            word_py = word_workdir / ".venv/bin/python"
            if not word_py.is_file():
                word_py = word_base_dir / ".venv/bin/python"
            if not word_py.is_file():
                word_py = darvin_py
            supports_dr = word_workdir == word_dr_dir

            # Discover sealed Word Delivery champions attested by FINAL_SELECTION_RECEIPT.json (never touching holdout!)
            word_startpoints: List[Dict[str, Any]] = []
            if self.darvin_output_root.is_dir():
                word_runs = sorted(
                    [p for p in self.darvin_output_root.glob("darvin-word-*") if p.is_dir() and not p.is_symlink()],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                seen_champ_shas: set[str] = set()
                for wr in word_runs:
                    # Strictly bind Word champion discovery to sealed private RUN.json + Host receipt + directory SHA match!
                    priv_run_p = _safe_resolve_under(
                        self.gen2_state_dir / wr.name / "RUN.json",
                        [self.gen2_state_dir],
                        expect="file",
                        allow_dot_segments=False,
                    )
                    if priv_run_p is None:
                        continue
                    run_doc = _read_json_safe(priv_run_p) or {}
                    if run_doc.get("phase") != "sealed" or not run_doc.get("writer_exited_at"):
                        continue
                    host_rec_p = _safe_resolve_under(
                        self.gen2_state_dir / wr.name / "host" / "FINAL_SELECTION_RECEIPT.json",
                        [self.gen2_state_dir],
                        expect="file",
                        allow_dot_segments=False,
                    )
                    if host_rec_p is None:
                        continue
                    pub_rec_p = _safe_resolve_under(wr / "FINAL_SELECTION_RECEIPT.json", [self.darvin_output_root], expect="file")
                    hdoc = _read_json_safe(host_rec_p) or {}
                    pdoc = (_read_json_safe(pub_rec_p) or {}) if pub_rec_p is not None else {}
                    refs = hdoc.get("refs") if isinstance(hdoc.get("refs"), list) else []
                    seats = hdoc.get("seats") if isinstance(hdoc.get("seats"), dict) else {}
                    art_shas = hdoc.get("artifact_sha256s") if isinstance(hdoc.get("artifact_sha256s"), dict) else {}
                    cid = str(refs[0]).strip() if refs else ""
                    if not cid or "/" in cid or "\\" in cid or ".." in cid:
                        continue
                    seat = seats.get(cid) if isinstance(seats.get(cid), dict) else {}
                    exp_sha = str(seat.get("sha256") or art_shas.get(cid) or "").strip().lower()
                    if not exp_sha or exp_sha in seen_champ_shas:
                        continue
                    # If public receipt exists, verify it agrees with Host receipt (prevents tampered public receipt)
                    if pdoc:
                        p_refs = pdoc.get("refs") if isinstance(pdoc.get("refs"), list) else []
                        p_seats = pdoc.get("seats") if isinstance(pdoc.get("seats"), dict) else {}
                        p_art_shas = pdoc.get("artifact_sha256s") if isinstance(pdoc.get("artifact_sha256s"), dict) else {}
                        p_cid = str(p_refs[0]).strip() if p_refs else ""
                        p_sha = str((p_seats.get(p_cid) or {}).get("sha256") or p_art_shas.get(p_cid) or "").strip().lower()
                        if p_cid != cid or p_sha != exp_sha:
                            continue
                    prom_cand = self.gen2_state_dir / wr.name / "host" / "promoted" / cid
                    resolved_prom = _safe_resolve_under(
                        prom_cand,
                        [self.gen2_state_dir],
                        expect="dir",
                        allow_dot_segments=False,
                    )
                    if resolved_prom is None:
                        continue
                    req_word_files = ("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py")
                    if any(not (resolved_prom / rel_f).is_file() or (resolved_prom / rel_f).is_symlink() for rel_f in req_word_files):
                        continue
                    actual_prom_sha = _compute_gen2_artifact_hash(resolved_prom)
                    if actual_prom_sha != exp_sha:
                        continue
                    seen_champ_shas.add(exp_sha)
                    dscore = hdoc.get("dev_score")
                    deliv = hdoc.get("delivery") if isinstance(hdoc.get("delivery"), dict) else {}
                    hard_p = deliv.get("cases_hard_passed")
                    tot_c = deliv.get("cases_total")
                    score_lbl = f"dev={float(dscore):.6f}" if isinstance(dscore, (int, float)) else "dev=?"
                    hard_lbl = f" · {hard_p}/{tot_c} 硬通过" if (hard_p is not None and tot_c is not None) else ""
                    word_startpoints.append(
                        {
                            "id": f"word-champ:{wr.name}:{cid[:14]}",
                            "label": f"封存冠军 · {cid[:14]} ({score_lbl}{hard_lbl} · {wr.name})",
                            "kind": "darvin_sealed_champion",
                            "startpoint_kind": "history_carryover",
                            "candidate_id": cid,
                            "startpoint_path": str(resolved_prom),
                            "expected_sha256": exp_sha,
                            "receipt_path": str(host_rec_p),
                            "public_receipt_path": str(pub_rec_p) if pub_rec_p is not None else None,
                            "sealed_run_json_path": str(priv_run_p),
                            "t0_dev_score": float(dscore) if isinstance(dscore, (int, float)) else None,
                            "round_id": wr.name,
                            "has_valid_seed": True,
                        }
                    )

            default_t0_cand = word_base_dir / "competitions/word_docx_dev"
            word_startpoints.append(
                {
                    "id": "word-default",
                    "label": "Word Delivery 原始 T0 基线 (word-docx-dev T0 · 0.428571)",
                    "kind": "darvin_default",
                    "startpoint_kind": "history_carryover",
                    "candidate_id": "word-t0",
                    "startpoint_path": str(default_t0_cand.resolve()) if default_t0_cand.is_dir() else None,
                    "t0_dev_score": 0.428571,
                }
            )

            word_supported = list(
                dict.fromkeys(
                    [
                        "start_mode",
                        "startpoint_id",
                        "dev_brief_id",
                        "isolate_cache",
                        "run_label",
                        "image_profile",
                        "seconds",
                        "seal_buffer",
                        "early_finish",
                        "max_cost_usd",
                        "subagent_max_cost_usd",
                        "max_requests",
                        "score_timeout",
                        "delivery_timeout",
                        "cpus",
                        "memory_gib",
                        "shm_gib",
                        "pids",
                        "model",
                        "thinking",
                        "gateway_profile",
                        "subagent_enabled",
                        "subagent_model",
                        "subagent_thinking",
                        "vision",
                        *darvin_v012_toolbox_params,
                        "post_run_notify",
                    ]
                )
            )
            word_briefs = self._discover_readonly_briefs("word_delivery", gen2_runs=gen2_runs, line="darvin")
            targets["darvin:word_delivery"] = {
                "id": "darvin:word_delivery",
                "line": "darvin",
                "name": "Darvin Word Delivery (Docx · Host DR)",
                "slug": "word_delivery",
                "subnet_id": None,
                "metric": "case_mean_score",
                "online_submit_enabled": False,
                "runner_kind": "darvin_word_delivery_gen2",
                "python_path": word_py,
                "script_path": word_script,
                "workdir": word_workdir,
                "lock_file": word_workdir / "gen2_thin.lock.json",
                "output_root": self.darvin_output_root,
                "supports_dr": supports_dr,
                "image_receipts": image_receipts,
                "image_profile_options": darvin_office_img_opts,
                "startpoints": word_startpoints,
                "briefs": word_briefs,
                "resumable_runs": [],
                "defaults": {
                    "start_mode": "warm",
                    "startpoint_id": word_startpoints[0]["id"],
                    "dev_brief_id": "none",
                    "isolate_cache": False,
                    "run_label": "",
                    "image_profile": "office",
                    "seconds": 21600,
                    "seal_buffer": 1800,
                    "early_finish": "deny",
                    "max_cost_usd": 66.5,
                    "subagent_max_cost_usd": 22.0,
                    "max_requests": 3200,
                    "score_timeout": 3600,
                    "delivery_timeout": 180,
                    "cpus": 4,
                    "memory_gib": 16,
                    "shm_gib": 4,
                    "pids": 512,
                    "model": "phanrouter-PR-O-6.2-sol",
                    "thinking": "medium",
                    "gateway_profile": default_word_gw,
                    "subagent_enabled": True,
                    "subagent_model": "phanrouter-deepseek-v4.1-flash-1017",
                    "subagent_thinking": "medium",
                    "vision": "on",
                    **darvin_v012_toolbox_defaults,
                    "post_run_notify": True,
                },
                "supported_params": word_supported,
                "capabilities": {
                    "gpu_policy": "disabled",
                    "multi_gpu": False,
                    "max_gpus": 0,
                    "min_free_gib_floor": 0,
                    "auth_mode_locked": "gateway",
                    "early_finish_locked": None,
                    "web_search_authorized": True,
                    "supports_l1_search": True,
                    "supports_fetch": True,
                    "supports_paper": True,
                    "supports_l2_egress": True,
                    "supports_l3_dr": True,
                    "supports_alt_worker": True,
                    "supports_default_skills": True,
                    "tree_locked": False,
                    "vision_can_disable": False,
                    "supports_host_profile": True,
                    "supports_greenfield": False,
                    "supports_resume": False,
                    "supports_auto_u_local": True,
                    "preflight_mode": "host_profile",
                    "clean_startpoint_id": None,
                    "warm_startpoint_id": word_startpoints[0]["id"],
                    "resume_mode_label": None,
                    "fixed_worker": "gpu16",
                    **darvin_stop_sem,
                },
            }

        return {
            "targets": targets,
            "env_profiles": env_profiles,
            "image_receipts": image_receipts,
            "gen2_runs": list(gen2_runs),
            "sd_states": sd_states,
        }

    # ── Public API: GET /api/launcher/catalog ────────────────────────────────

    def get_catalog(
        self,
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        probe_dr: bool = False,
    ) -> Dict[str, Any]:
        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        env_profiles = reg["env_profiles"]
        profile_list = [
            {
                "id": p["id"],
                "label": p["label"],
                "group": p["group"],
                "roles": list(p.get("roles") or ()),
                "has_model_gateway": bool(p.get("has_model_gateway")),
                "has_search_keys": bool(p.get("has_search_keys")),
                "exists": True,
            }
            for p in env_profiles.values()
        ]
        gw_profile_list = [p for p in profile_list if p["has_model_gateway"]]
        search_profile_list = [p for p in profile_list if p["has_search_keys"]]

        public_targets: List[Dict[str, Any]] = []
        for t in reg["targets"].values():
            public_targets.append(
                {
                    "id": t["id"],
                    "line": t["line"],
                    "name": t["name"],
                    "slug": t["slug"],
                    "subnet_id": t.get("subnet_id"),
                    "metric": t.get("metric"),
                    "competition_type": t.get("competition_type"),
                    "competition_deadline_utc": t.get("competition_deadline_utc"),
                    "test_account": t.get("test_account"),
                    "main_account_locked": t.get("main_account_locked"),
                    "account_pool": list(t.get("account_pool") or ()),
                    "online_submit_enabled": t.get("online_submit_enabled"),
                    "runner_kind": t["runner_kind"],
                    "capabilities": dict(t.get("capabilities") or {}),
                    "defaults": dict(t["defaults"]),
                    "supported_params": list(t["supported_params"]),
                    "image_profile_options": list(t.get("image_profile_options") or ()),
                    "startpoints": [
                        {
                            "id": sp["id"],
                            "label": sp["label"],
                            "kind": sp["kind"],
                            "startpoint_kind": sp.get("startpoint_kind") or "history_carryover",
                            "candidate_id": sp.get("candidate_id"),
                            "expected_sha256": sp.get("expected_sha256"),
                            "t0_dev_score": sp.get("t0_dev_score"),
                            "round_id": sp.get("round_id"),
                            "auth_mode": sp.get("auth_mode"),
                            "min_free_gib": sp.get("min_free_gib"),
                            "online_tools": sp.get("online_tools"),
                            "submission_deadline": sp.get("submission_deadline"),
                            "platform_submissions_disabled": bool(sp.get("platform_submissions_disabled", False)),
                            "platform_submissions_disabled_reason": sp.get("platform_submissions_disabled_reason"),
                            "has_valid_seed": sp.get("has_valid_seed", True),
                        }
                        for sp in t["startpoints"]
                    ],
                    "dev_briefs": [
                        {
                            "id": b["id"],
                            "label": b["label"],
                            "kind": b["kind"],
                            "source_label": b["source_label"],
                            "size_bytes": b["size_bytes"],
                        }
                        for b in t.get("briefs", ())
                    ],
                    "resumable_runs": [
                        {
                            "run_id": r["run_id"],
                            "phase": r["phase"],
                            "worker": r.get("worker"),
                            "resume_kind": r.get("resume_kind"),
                            "label": r["label"],
                        }
                        for r in t.get("resumable_runs", ())
                    ],
                    "profiles": {
                        "models": list(_KNOWN_MODELS),
                        "gateway_profiles": gw_profile_list,
                        "search_profiles": [{"id": "none", "label": "关闭 (默认)"}] + search_profile_list,
                    },
                }
            )

        kaggle_py_probe = self._probe_python(self.kaggle_repo_dir / ".venv/bin/python")
        darvin_py_probe = self._probe_python(self.darvin_repo_dir / ".venv/bin/python")
        if probe_dr:
            dr_health = self._dr_health_fetcher(self.dr_health_url, 2.0)
        else:
            dr_health = {
                "ok": None,
                "probed": False,
                "url": self.dr_health_url,
                "detail": "on_demand_probe_only",
            }
        systemd_health = self._probe_systemd_user()
        global_kaggle_accounts = self._discover_kaggle_accounts()
        alerts_doc = self.get_alerts()

        return {
            "generated_at": round(self._clock(), 3),
            "lines": [
                {"id": "kaggle", "label": "Kaggle 实盘", "enabled": True, "reserved": False},
                {"id": "darvin", "label": "Darvin 实盘", "enabled": True, "reserved": False},
                {
                    "id": "research",
                    "label": "RSI 研究",
                    "enabled": False,
                    "reserved": True,
                    "note": "架构已预留扩展位，本阶段先做 Kaggle + Darvin 双线实盘",
                },
            ],
            "targets": public_targets,
            "kaggle_accounts": global_kaggle_accounts,
            "l2_proxy_presets": list(_L2_PROXY_PRESETS),
            "views": self.get_views(),
            "templates": self.get_templates().get("templates", []),
            "alerts_summary": {
                "unread_count": alerts_doc["unread_count"],
                "recent": alerts_doc["alerts"][:8],
            },
            "machines": {
                "cockpit_available": bool(cockpit_available),
                "items": list(machines),
            },
            "services": {
                "deep_research": dr_health,
                "cockpit": {"ok": bool(cockpit_available)},
                "systemd_user": systemd_health,
                "kaggle_python": kaggle_py_probe,
                "darvin_python": darvin_py_probe,
            },
            "param_groups": list(_PARAM_GROUPS),
            "param_schema": list(_PARAM_SCHEMA_LIST),
            "view_presets": {
                "essential": [p["key"] for p in _PARAM_SCHEMA_LIST if p["tier"] == "essential"],
                "standard": [p["key"] for p in _PARAM_SCHEMA_LIST if p["tier"] in ("essential", "standard")],
                "all": [p["key"] for p in _PARAM_SCHEMA_LIST],
            },
        }

    # ── Value Resolution & Strict Validation ─────────────────────────────────

    def _coerce_param(self, meta: Dict[str, Any], raw: Any) -> Any:
        ptype = meta["type"]
        key = meta["key"]
        if ptype == "boolean":
            if isinstance(raw, bool):
                return raw
            raise ValueError(f"invalid_boolean:{key}")
        if ptype == "number":
            if isinstance(raw, bool):
                raise ValueError(f"invalid_number:{key}")
            if key in _INT_PARAM_KEYS:
                if isinstance(raw, int):
                    val_i = raw
                elif isinstance(raw, float):
                    raise ValueError(f"invalid_integer:{key}")
                elif isinstance(raw, str) and _INT_STR_RE.match(raw.strip()):
                    val_i = int(raw.strip())
                else:
                    raise ValueError(f"invalid_integer:{key}")
                if "min" in meta and val_i < int(meta["min"]):
                    raise ValueError(f"number_below_min:{key}")
                if "max" in meta and val_i > int(meta["max"]):
                    raise ValueError(f"number_above_max:{key}")
                return val_i
            # Float field
            if isinstance(raw, (int, float)):
                val_f = float(raw)
            elif isinstance(raw, str) and raw.strip():
                try:
                    val_f = float(raw.strip())
                except ValueError as exc:
                    raise ValueError(f"invalid_number:{key}") from exc
            else:
                raise ValueError(f"invalid_number:{key}")
            if not math.isfinite(val_f):
                raise ValueError(f"non_finite_number:{key}")
            if "min" in meta and val_f < float(meta["min"]):
                raise ValueError(f"number_below_min:{key}")
            if "max" in meta and val_f > float(meta["max"]):
                raise ValueError(f"number_above_max:{key}")
            return round(val_f, 4)
        if ptype == "string_list":
            if raw is None:
                items_raw: List[str] = []
            elif isinstance(raw, list):
                if not all(isinstance(x, str) for x in raw):
                    raise ValueError(f"invalid_string_list:{key}")
                items_raw = [x.strip() for x in raw if x.strip()]
            elif isinstance(raw, str):
                items_raw = [x.strip() for x in raw.split(",") if x.strip()]
            else:
                raise ValueError(f"invalid_string_list:{key}")
            out_list: List[str] = []
            seen_items: set[str] = set()
            for it in items_raw:
                clean_it = it.lower() if key == "submission_accounts" else it
                if key == "submission_accounts" and not _SAFE_ACCOUNT_RE.match(clean_it):
                    raise ValueError(f"invalid_account_name:{it}")
                if clean_it not in seen_items:
                    seen_items.add(clean_it)
                    out_list.append(clean_it)
            return out_list
        if ptype == "select":
            if raw is None:
                s = ""
            elif isinstance(raw, str):
                s = raw.strip()
            else:
                raise ValueError(f"invalid_select:{key}")
            static_opts = [o["value"] for o in (meta.get("options") or ())]
            if static_opts and s not in static_opts:
                raise ValueError(f"invalid_option:{key}")
            return s
        # string
        if raw is None:
            s = ""
        elif isinstance(raw, str):
            s = raw.strip()
        else:
            raise ValueError(f"invalid_string:{key}")
        if key == "run_label":
            if not _SAFE_LABEL_RE.match(s):
                raise ValueError("invalid_run_label")
        elif key == "gpu_indices":
            if s:
                if not _GPU_INDICES_RE.match(s):
                    raise ValueError("invalid_gpu_indices")
                parts = [int(x) for x in s.split(",")]
                if len(set(parts)) != len(parts):
                    raise ValueError("duplicate_gpu_indices")
                s = ",".join(str(x) for x in parts)
        elif key == "l2_proxy_url":
            if s:
                s = _validate_proxy_url(s)
        elif key == "l2_allowed_domains":
            if s:
                s = ", ".join(_parse_domain_list(s))
        return s

    def _ensure_kaggle_clean_seed(self, competition: str, t0_entry: str) -> Optional[Path]:
        """Materialize a minimal read-only clean skeleton directory with zero historical solution code."""
        import zipfile

        base_dir = (self.plans_path.parent if self.plans_path is not None else self.jobs_path.parent) / "clean-seeds"
        slug = re.sub(r"[^a-z0-9._-]+", "-", competition.lower()).strip("-") or "kaggle"
        seed_dir = base_dir / f"kaggle-{slug}"
        entry_rel = Path(t0_entry).name or "candidate.py"
        entry_file = seed_dir / entry_rel
        if seed_dir.is_dir() and entry_file.is_file():
            return seed_dir.resolve()
        try:
            seed_dir.mkdir(parents=True, exist_ok=True)
            if seed_dir.exists():
                seed_dir.chmod(0o755)
            readme = seed_dir / "README.md"
            if not readme.exists():
                readme.write_text(
                    f"# Clean Greenfield Skeleton ({competition})\n\n"
                    f"This is an isolated clean startpoint containing zero prior-round solution code.\n"
                    f"Implement your solution from scratch and produce `{entry_rel}`.\n",
                    encoding="utf-8",
                )
            if not entry_file.exists():
                suf = entry_file.suffix.lower()
                if suf == ".ipynb":
                    nb = {
                        "cells": [],
                        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                        "nbformat": 4,
                        "nbformat_minor": 5,
                    }
                    entry_file.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
                elif suf == ".zip":
                    with zipfile.ZipFile(entry_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr("README.txt", f"Clean greenfield skeleton placeholder for {competition}\n")
                elif suf == ".py":
                    entry_file.write_text(f"# Clean greenfield skeleton for {competition}\n", encoding="utf-8")
                else:
                    entry_file.write_text("", encoding="utf-8")
            for p in (readme, entry_file):
                if p.is_file():
                    p.chmod(0o444)
            seed_dir.chmod(0o555)
            return seed_dir.resolve()
        except OSError:
            return None

    def _ensure_darvin_clean_seed(self, slug: str, dev_dir: Path) -> Optional[Path]:
        """Materialize a verified read-only clean baseline seed for Darvin obstacle270 from DEV_MANIFEST.json."""
        manifest_path = dev_dir / "DEV_MANIFEST.json"
        if not manifest_path.is_file():
            return None
        base_dir = (self.plans_path.parent if self.plans_path is not None else self.jobs_path.parent) / "clean-seeds"
        seed_dir = base_dir / f"darvin-{slug}"
        seed_file = seed_dir / "candidate.json"
        if seed_file.is_file():
            return seed_file.resolve()
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            rows = raw["cases"] if isinstance(raw, dict) and isinstance(raw.get("cases"), list) else raw
            if not isinstance(rows, list):
                return None
            cases = [{"id": r["id"], "image": r["image"], "pred_distance": 3.0} for r in rows if isinstance(r, dict) and "id" in r and "image" in r]
            seed_dir.mkdir(parents=True, exist_ok=True)
            seed_dir.chmod(0o755)
            seed_file.write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")
            seed_file.chmod(0o444)
            seed_dir.chmod(0o555)
            return seed_file.resolve()
        except (OSError, ValueError, KeyError):
            return None

    @staticmethod
    def _systemd_quote(arg: str) -> str:
        escaped = str(arg).replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    def _reconstruct_kaggle_resume_locks(
        self,
        resume_target: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Reconstruct locked parameter values & original contract/profile/deadline from RUN.json + LAUNCH_POLICY.json + launch_profile.json."""
        locks: Dict[str, Any] = {}
        lp = resume_target.get("launch_policy")
        if not isinstance(lp, dict):
            lp = {}
        rid = str(resume_target.get("run_id") or "")
        priv_dir = self.gen2_state_dir / rid if rid else None
        run_json = _read_json_safe(priv_dir / "RUN.json") if (priv_dir and (priv_dir / "RUN.json").is_file()) else None
        judge_json = _read_json_safe(priv_dir / "JUDGE.json") if (priv_dir and (priv_dir / "JUDGE.json").is_file()) else None
        # Look for original frozen launch_profile.json in <run_dir>.meta/*/launch_profile.json
        orig_profile: Optional[Dict[str, Any]] = None
        if resume_target.get("run_dir"):
            rdir = Path(str(resume_target["run_dir"]))
            meta_root = rdir.parent / f"{rdir.name}.meta"
            if meta_root.is_dir():
                cands = sorted(meta_root.glob("*/launch_profile.json"), key=lambda p: p.stat().st_mtime)
                if cands:
                    orig_profile = _read_json_safe(cands[0])
        if isinstance(orig_profile, dict):
            ot = orig_profile.get("target") if isinstance(orig_profile.get("target"), dict) else {}
            if ot.get("contract_path"):
                resume_target["original_contract_path"] = str(ot["contract_path"])
            if ot.get("platform_config_path"):
                resume_target["original_platform_config_path"] = str(ot["platform_config_path"])
            if ot.get("rules_path"):
                resume_target["original_rules_path"] = str(ot["rules_path"])
            otb = orig_profile.get("timing_budget") if isinstance(orig_profile.get("timing_budget"), dict) else {}
            if isinstance(otb.get("seconds"), int):
                locks["seconds"] = int(otb["seconds"])
            if isinstance(otb.get("seal_buffer"), int):
                locks["seal_buffer"] = int(otb["seal_buffer"])
        elif isinstance(judge_json, dict) and isinstance(judge_json.get("kaggle"), dict):
            k_rid = str(judge_json["kaggle"].get("round_id") or "").strip()
            if k_rid and self.kaggle_tasks_dir.is_dir():
                orig_td = self.kaggle_tasks_dir / k_rid
                if (orig_td / "kaggle_contract.json").is_file():
                    resume_target["original_contract_path"] = str(orig_td / "kaggle_contract.json")
                    if (orig_td / "platform_config.json").is_file():
                        resume_target["original_platform_config_path"] = str(orig_td / "platform_config.json")
                    if (orig_td / "rules.md").is_file():
                        resume_target["original_rules_path"] = str(orig_td / "rules.md")
        if isinstance(run_json, dict):
            if run_json.get("research_end") is not None:
                resume_target["original_research_end"] = float(run_json["research_end"])
            if run_json.get("submission_end") is not None:
                resume_target["original_submission_end"] = float(run_json["submission_end"])
            snap_meta = run_json.get("host_snapshot") if isinstance(run_json.get("host_snapshot"), dict) else {}
            snap_path = snap_meta.get("snapshot_path")
            if snap_path and (Path(str(snap_path)) / "scripts/gen2_run.py").is_file():
                resume_target["snapshot_script"] = str(Path(str(snap_path)) / "scripts/gen2_run.py")
                resume_target["snapshot_dir"] = str(Path(str(snap_path)).resolve())
        if not lp:
            return locks
        if resume_target.get("worker"):
            locks["worker"] = str(resume_target["worker"])
        elif lp.get("worker"):
            locks["worker"] = str(lp["worker"])

        prof_by_path = {str(p["path"]): pid for pid, p in env_profiles.items()}

        if lp.get("auth_mode"):
            locks["auth_mode"] = str(lp["auth_mode"])
        if lp.get("image_profile"):
            locks["image_profile"] = str(lp["image_profile"])
        if lp.get("thinking"):
            locks["thinking"] = str(lp["thinking"])
        if "gpu" in lp:
            locks["gpu_enabled"] = bool(lp["gpu"])
        if isinstance(lp.get("gpus"), int):
            locks["gpus"] = int(lp["gpus"])
        if isinstance(lp.get("gpu_indices"), list) and lp["gpu_indices"]:
            locks["gpu_indices"] = ",".join(str(x) for x in lp["gpu_indices"])
        elif lp.get("gpu_index") is not None:
            locks["gpu_indices"] = str(lp["gpu_index"])
        if isinstance(lp.get("limits"), dict):
            lim = lp["limits"]
            for k_src, k_dst in (("cpus", "cpus"), ("memory_gib", "memory_gib"), ("shm_gib", "shm_gib"), ("pids", "pids")):
                if isinstance(lim.get(k_src), int):
                    locks[k_dst] = int(lim[k_src])
        for k in ("score_timeout", "delivery_timeout", "eval_concurrency", "crash_limit", "final_slots"):
            if isinstance(lp.get(k), int):
                locks[k] = int(lp[k])
        sp_lp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}
        if "tree_enabled" in sp_lp:
            locks["tree_enabled"] = bool(sp_lp["tree_enabled"])
        if "tree_writeback_enabled" in sp_lp:
            locks["tree_writeback_enabled"] = bool(sp_lp["tree_writeback_enabled"])
        if "isolate_cache" in sp_lp:
            locks["isolate_cache"] = bool(sp_lp["isolate_cache"])
        sub_lp = lp.get("submission") if isinstance(lp.get("submission"), dict) else {}
        if "effective_enabled" in sub_lp:
            locks["enable_platform"] = bool(sub_lp["effective_enabled"])
        elif "platform" in lp:
            locks["enable_platform"] = bool(lp["platform"])
        if isinstance(sub_lp.get("accounts"), list):
            locks["submission_accounts"] = [str(a).strip().lower() for a in sub_lp["accounts"] if str(a).strip()]
        if "default_skills" in lp:
            locks["default_skills"] = bool(lp["default_skills"])
        if lp.get("quota_policy"):
            locks["quota_policy"] = str(lp["quota_policy"])
        if lp.get("quota_limit") is not None:
            locks["quota_limit"] = float(lp["quota_limit"])
        if lp.get("early_finish"):
            locks["early_finish"] = str(lp["early_finish"])
        if "vision" in lp:
            locks["vision"] = "on" if bool(lp["vision"]) else "off"
        if "subagent_model" in lp:
            if lp["subagent_model"]:
                locks["subagent_enabled"] = True
                locks["subagent_model"] = str(lp["subagent_model"])
                if lp.get("subagent_thinking"):
                    locks["subagent_thinking"] = str(lp["subagent_thinking"])
                if lp.get("subagent_upstream"):
                    locks["subagent_upstream"] = str(lp["subagent_upstream"])
                if lp.get("subagent_max_cost_usd") is not None:
                    try:
                        locks["subagent_max_cost_usd"] = float(lp["subagent_max_cost_usd"])
                    except (TypeError, ValueError):
                        pass
            else:
                locks["subagent_enabled"] = False
        for lp_key, param_key in (
            ("gateway_env_file", "gateway_profile"),
            ("fallback_gateway_env", "gateway_profile"),
            ("subagent_gateway_env", "subagent_gateway_profile"),
            ("search_env_file", "search_profile"),
        ):
            raw_p = lp.get(lp_key)
            if raw_p and str(raw_p) in prof_by_path:
                locks[param_key] = prof_by_path[str(raw_p)]

        # Restore frozen network_research (L1 / L2 / L3) & alt_worker settings for both v2 and legacy policies
        nr_lp = lp.get("network_research") if isinstance(lp.get("network_research"), dict) else None
        if nr_lp is not None:
            l1_lp = nr_lp.get("l1_search") if isinstance(nr_lp.get("l1_search"), dict) else {}
            if "enabled" in l1_lp:
                locks["l1_search_enabled"] = bool(l1_lp["enabled"])
            if isinstance(l1_lp.get("max_calls_per_run"), int):
                locks["l1_max_calls_per_run"] = int(l1_lp["max_calls_per_run"])
            if "search_env_file" in l1_lp:
                sf = l1_lp.get("search_env_file")
                if sf and str(sf) in prof_by_path:
                    locks["search_profile"] = prof_by_path[str(sf)]
                elif not sf:
                    locks["search_profile"] = "none"

            l2_lp = nr_lp.get("l2_egress") if isinstance(nr_lp.get("l2_egress"), dict) else {}
            if "enabled" in l2_lp:
                locks["l2_egress_enabled"] = bool(l2_lp["enabled"])
            if "allow_public" in l2_lp:
                locks["l2_allow_public"] = bool(l2_lp["allow_public"])
            if "proxy_url" in l2_lp:
                locks["l2_proxy_url"] = str(l2_lp.get("proxy_url") or "")
            if isinstance(l2_lp.get("allowed_domains"), list):
                locks["l2_allowed_domains"] = ",".join(str(d).strip() for d in l2_lp["allowed_domains"] if str(d).strip())

            l3_lp = nr_lp.get("l3_dr") if isinstance(nr_lp.get("l3_dr"), dict) else {}
            if "enabled" in l3_lp:
                locks["enable_dr"] = bool(l3_lp["enabled"])
            if l3_lp.get("default_provider"):
                locks["dr_default_provider"] = str(l3_lp["default_provider"]).strip().lower()
            if isinstance(l3_lp.get("max_per_run"), int):
                locks["dr_max_per_run"] = int(l3_lp["max_per_run"])
            if isinstance(l3_lp.get("max_per_day"), int):
                locks["dr_max_per_day"] = int(l3_lp["max_per_day"])
            if l3_lp.get("timeout_sec") is not None:
                try:
                    locks["dr_timeout"] = int(float(l3_lp["timeout_sec"]))
                except (TypeError, ValueError):
                    pass
            if l3_lp.get("min_remaining_sec") is not None:
                try:
                    locks["dr_min_remaining"] = int(float(l3_lp["min_remaining_sec"]))
                except (TypeError, ValueError):
                    pass
        else:
            # Legacy LAUNCH_POLICY.json without structured network_research block
            egress_lp = lp.get("egress") if isinstance(lp.get("egress"), dict) else None
            if egress_lp is not None:
                if egress_lp:
                    locks["l2_egress_enabled"] = bool(egress_lp.get("enabled", True))
                    locks["l2_allow_public"] = bool(egress_lp.get("allow_public", False))
                    if egress_lp.get("proxy_url"):
                        locks["l2_proxy_url"] = str(egress_lp["proxy_url"])
                    doms = egress_lp.get("allowed_domains") or egress_lp.get("domains") or []
                    if isinstance(doms, list):
                        locks["l2_allowed_domains"] = ",".join(str(d).strip() for d in doms if str(d).strip())
                else:
                    locks["l2_egress_enabled"] = False
                    locks["l2_allow_public"] = False
            if "search_env_file" in lp and not lp.get("search_env_file"):
                locks["l1_search_enabled"] = False
                locks["search_profile"] = "none"

        alt_lp = lp.get("alt_worker") if isinstance(lp.get("alt_worker"), dict) else None
        if alt_lp is not None:
            locks["alt_worker_enabled"] = bool(alt_lp.get("enabled", False))
            if isinstance(alt_lp.get("max_calls_per_run"), int):
                locks["alt_worker_max_calls"] = int(alt_lp["max_calls_per_run"])
        elif lp:
            # Pre-v0.1.2 frozen run had no alt_worker route
            locks["alt_worker_enabled"] = False
        return locks

    def _resolve_plan(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400

        # Reject unknown top-level keys strictly
        unknown_top = [k for k in payload.keys() if k not in _ALLOWED_PREFLIGHT_KEYS]
        if unknown_top:
            return None, f"unknown_field:{unknown_top[0]}", 400

        line_raw = payload.get("line")
        if not isinstance(line_raw, str):
            return None, "invalid_line", 400
        line = line_raw.strip().lower()
        if line == "research":
            return None, "research_line_not_enabled", 400
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400

        target_id_raw = payload.get("target_id")
        if not isinstance(target_id_raw, str) or not target_id_raw.strip():
            return None, "unknown_target_id", 400
        target_id = target_id_raw.strip()

        mode_raw = payload.get("mode", "default")
        if not isinstance(mode_raw, str):
            return None, "invalid_mode", 400
        mode = mode_raw.strip().lower()
        if mode not in ("default", "manual"):
            return None, "invalid_mode", 400

        raw_values = payload.get("values")
        if raw_values is None:
            raw_values = {}
        elif not isinstance(raw_values, dict):
            return None, "invalid_values", 400

        raw_overrides = payload.get("overrides")
        if raw_overrides is None:
            raw_overrides = {}
        elif not isinstance(raw_overrides, dict):
            return None, "invalid_overrides", 400

        visible_raw = payload.get("visible_keys")
        if visible_raw is not None and not (isinstance(visible_raw, list) and all(isinstance(x, str) for x in visible_raw)):
            return None, "invalid_visible_keys", 400

        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        target = reg["targets"].get(target_id)
        if not target or target["line"] != line:
            return None, "unknown_target_id", 400

        env_profiles = reg["env_profiles"]
        supported = set(target["supported_params"])
        visible_set = set(visible_raw) if isinstance(visible_raw, list) else set(supported)

        # Reject unknown keys AND target-unsupported keys strictly!
        for bag in (raw_values, raw_overrides):
            for k in bag.keys():
                if k not in _PARAM_BY_KEY:
                    return None, f"unknown_param:{k}", 400
                if k not in supported:
                    return None, f"unsupported_param:{k}", 400

        # Resolve effective values for all supported parameters
        resolved_map: Dict[str, Any] = {}
        explicit_keys: set[str] = set()
        for meta in _PARAM_SCHEMA_LIST:
            key = meta["key"]
            if key not in supported:
                continue
            default_val = target["defaults"].get(key, meta["default"])
            has_override = False
            if mode == "manual":
                if key in raw_overrides:
                    candidate_raw = raw_overrides[key]
                    has_override = True
                elif key in raw_values:
                    candidate_raw = raw_values[key]
                    has_override = True
                else:
                    candidate_raw = default_val
            else:
                if key in raw_overrides:
                    candidate_raw = raw_overrides[key]
                    has_override = True
                else:
                    candidate_raw = default_val

            try:
                eff_val = self._coerce_param(meta, candidate_raw)
            except ValueError as exc:
                return None, str(exc), 400

            if has_override:
                explicit_keys.add(key)
            resolved_map[key] = eff_val

        # Validate start_mode & apply 3-tier preset defaults (warm / greenfield / resume) before startpoint lookup
        caps = target.get("capabilities") or {}
        resumable_by_id = {r["run_id"]: r for r in target.get("resumable_runs", ())}
        start_mode = str(resolved_map.get("start_mode") or "warm")
        if start_mode == "greenfield":
            if caps.get("supports_greenfield") is False:
                return None, "greenfield_not_supported_for_wrapper_target", 400
            if "startpoint_id" not in explicit_keys and caps.get("clean_startpoint_id"):
                resolved_map["startpoint_id"] = caps["clean_startpoint_id"]
            if "tree_enabled" not in explicit_keys and not caps.get("tree_locked"):
                resolved_map["tree_enabled"] = False
            if "tree_writeback_enabled" not in explicit_keys:
                resolved_map["tree_writeback_enabled"] = False
            if "dev_brief_id" not in explicit_keys and "dev_brief_id" in supported:
                resolved_map["dev_brief_id"] = "none"
            if "isolate_cache" not in explicit_keys and "isolate_cache" in supported:
                resolved_map["isolate_cache"] = True

        # Enforce locked early_finish capability (e.g., locked gen2_thin v0.1.0 wheel on generic Darvin)
        ef_locked = caps.get("early_finish_locked")
        if ef_locked and "early_finish" in resolved_map and str(resolved_map["early_finish"]) != str(ef_locked):
            return None, f"unsupported_option:early_finish_locked:{ef_locked}", 400

        # Validate dynamic whitelisted IDs
        sp_by_id = {sp["id"]: sp for sp in target["startpoints"]}
        sp_id = str(resolved_map.get("startpoint_id") or "")
        if sp_id not in sp_by_id:
            return None, f"invalid_startpoint_id:{sp_id}", 400
        startpoint = sp_by_id[sp_id]

        # Validate image_profile against target's real supported options
        valid_img_profiles = {o["value"] for o in (target.get("image_profile_options") or ())}
        if "image_profile" in resolved_map:
            if valid_img_profiles and resolved_map["image_profile"] not in valid_img_profiles:
                return None, f"invalid_image_profile:{resolved_map['image_profile']}", 400

        resume_target: Optional[Dict[str, Any]] = None
        resume_drift_errors: List[str] = []
        if start_mode == "resume":
            if "resume_run_id" not in supported:
                return None, "resume_not_supported_for_target", 400
            rid = str(resolved_map.get("resume_run_id") or "").strip()
            if not rid or rid not in resumable_by_id:
                return None, "invalid_or_sealed_resume_run_id", 400
            resume_target = resumable_by_id[rid]
            if line == "kaggle" or target["runner_kind"] == "darvin_gen2_local":
                # Auto-reconstruct & lock original worker + frozen policy from RUN.json / LAUNCH_POLICY.json
                locks = self._reconstruct_kaggle_resume_locks(resume_target, env_profiles)
                for lk, lval in locks.items():
                    if lk not in supported:
                        continue
                    if lk in explicit_keys and resolved_map.get(lk) != lval:
                        resume_drift_errors.append(f"{lk}: 请求={resolved_map.get(lk)} != 原冻结={lval}")
                    else:
                        resolved_map[lk] = lval

        # Enforce GPU capability rules strictly
        gpu_policy = caps.get("gpu_policy", "optional")
        if gpu_policy == "required" and resolved_map.get("gpu_enabled") is False:
            return None, "kaggle_gpu_required", 400
        if gpu_policy == "disabled":
            if resolved_map.get("gpu_enabled") is True or resolved_map.get("gpu_indices"):
                return None, "gpu_not_supported_for_target", 400
        if resolved_map.get("gpu_enabled") is False:
            if str(resolved_map.get("gpu_indices") or "").strip():
                return None, "gpu_indices_conflict_with_cpu_mode", 400
        else:
            # Bidirectional GPU count / indices validation
            idx_raw = str(resolved_map.get("gpu_indices") or "").strip()
            if idx_raw:
                idx_list = [int(x) for x in idx_raw.split(",")]
                if not caps.get("multi_gpu", False) and len(idx_list) > 1:
                    return None, "darvin_single_gpu_only", 400
                if "gpus" in resolved_map:
                    gpus_req = int(resolved_map["gpus"])
                    if len(idx_list) != gpus_req:
                        return None, f"gpu_count_indices_mismatch:gpus={gpus_req},indices={len(idx_list)}", 400

        # Darvin PPT wrapper forces TREE; reject tree_enabled=False when locked
        if caps.get("tree_locked") and resolved_map.get("tree_enabled") is False:
            return None, "darvin_tree_cannot_be_disabled", 400

        # Keep tree_writeback_enabled consistent when tree_enabled is disabled
        if resolved_map.get("tree_enabled") is False and "tree_writeback_enabled" in resolved_map:
            resolved_map["tree_writeback_enabled"] = False

        # P2-2: When an older Kaggle frozen contract has online_tools=[] (no web_search), default l1_search_enabled=False
        if line == "kaggle":
            sp_online_tools = [str(x) for x in (startpoint.get("online_tools") or ()) if isinstance(x, str)]
            if "web_search" not in sp_online_tools:
                if "l1_search_enabled" in resolved_map and "l1_search_enabled" not in explicit_keys:
                    resolved_map["l1_search_enabled"] = False
                if "search_profile" in resolved_map and "search_profile" not in explicit_keys:
                    resolved_map["search_profile"] = "none"

        # P1-6: Strictly lock L3 DR default_provider to single-channel chatgpt (fail-closed on both/gemini/other)
        if "dr_default_provider" in resolved_map:
            dr_prov = str(resolved_map.get("dr_default_provider") or _LOCKED_DR_PROVIDER).strip().lower()
            if dr_prov == "chatgpt_dr":
                dr_prov = _LOCKED_DR_PROVIDER
            if dr_prov != _LOCKED_DR_PROVIDER:
                return None, f"unsupported_option:dr_default_provider_locked_to_chatgpt:{dr_prov}", 400
            resolved_map["dr_default_provider"] = _LOCKED_DR_PROVIDER

        # When L1/L2/L3 are all disabled and fetch/paper were not explicitly overridden, default fetch/paper off too
        l3_eff_on = bool(resolved_map.get("enable_dr", False)) and (
            resolved_map.get("dr_max_per_run") is None or int(resolved_map.get("dr_max_per_run") or 0) > 0
        )
        if (
            not bool(resolved_map.get("l1_search_enabled", False))
            and not bool(resolved_map.get("l2_egress_enabled", False))
            and not l3_eff_on
        ):
            if "fetch_enabled" in resolved_map and "fetch_enabled" not in explicit_keys:
                resolved_map["fetch_enabled"] = False
            if "paper_enabled" in resolved_map and "paper_enabled" not in explicit_keys:
                resolved_map["paper_enabled"] = False

        # Validate DEV_BRIEF_NEXT whitelist (never contract DEV_BRIEF.md)
        brief_by_id = {b["id"]: b for b in target.get("briefs", ())}
        brief_obj: Optional[Dict[str, Any]] = None
        if "dev_brief_id" in resolved_map:
            bid = str(resolved_map.get("dev_brief_id") or "none").strip() or "none"
            resolved_map["dev_brief_id"] = bid
            if bid != "none":
                if bid not in brief_by_id:
                    return None, f"invalid_dev_brief_id:{bid}", 400
                brief_obj = brief_by_id[bid]

        for prof_key in ("gateway_profile", "subagent_gateway_profile", "search_profile"):
            if prof_key in resolved_map:
                pid = str(resolved_map[prof_key] or "").strip()
                if pid and pid != "none" and pid not in env_profiles:
                    return None, f"invalid_profile:{prof_key}:{pid}", 400

        # Kaggle submission accounts resolution & main-account detection + P0 contract write-ban gate
        sp_platform_disabled = bool(
            startpoint.get("platform_submissions_disabled")
            or caps.get("platform_submissions_disabled")
        )
        sp_platform_disabled_reason = (
            startpoint.get("platform_submissions_disabled_reason")
            or caps.get("platform_submissions_disabled_reason")
            or "契约禁止线上提交"
        )
        if line == "kaggle":
            if sp_platform_disabled:
                if bool(resolved_map.get("enable_platform")):
                    return None, f"platform_submissions_disabled_by_contract:{sp_platform_disabled_reason}", 400
                resolved_map["enable_platform"] = False
                resolved_map["submission_accounts"] = []
                resolved_map["allow_main_account_explicit_ack"] = False
            sub_enabled = bool(resolved_map.get("enable_platform"))
            sub_accounts = list(resolved_map.get("submission_accounts") or ())
            if sub_enabled and not sub_accounts and "submission_accounts" not in explicit_keys:
                fallback_test = str(target.get("test_account") or "").strip().lower()
                if fallback_test and fallback_test != _KAGGLE_MAIN_ACCOUNT:
                    sub_accounts = [fallback_test]
                    resolved_map["submission_accounts"] = sub_accounts
            includes_main_account = bool(sub_enabled and (_KAGGLE_MAIN_ACCOUNT in sub_accounts))
            main_ack = bool(resolved_map.get("allow_main_account_explicit_ack", False))
        else:
            sub_enabled = False
            sub_accounts = []
            includes_main_account = False
            main_ack = False

        # Detect parallel active runs on the same competition + automatic TREE.md anti-dual-write downgrade
        active_same_runs = self._find_active_same_competition_runs(target, gen2_runs=gen2_runs, sd_states=reg["sd_states"])
        tree_holders = [r["run_id"] for r in active_same_runs if r.get("holds_tree_writeback")]
        tree_writeback_auto_downgraded = False
        tree_writeback_downgrade_reason: Optional[str] = None
        if tree_holders and resolved_map.get("tree_writeback_enabled"):
            resolved_map["tree_writeback_enabled"] = False
            tree_writeback_auto_downgraded = True
            tree_writeback_downgrade_reason = (
                f"检测到同赛题在跑轮次持有 TREE.md 回写（{', '.join(tree_holders[:3])}），"
                "已自动降级为只读挂载（tree_writeback_enabled=false / --no-tree-writeback），杜绝并发双写。"
            )

        # Compute canonical unique run_id, run_dir, attempt_id, meta_dir, unit_name
        now = self._clock()
        stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d-%H%M%S")
        attempt_id = f"att-{uuid.uuid4().hex[:8]}"
        suffix = f"-{resolved_map['run_label']}" if resolved_map.get("run_label") else ""
        slug_low = target["slug"].lower()
        if line == "kaggle":
            if "name-that-llm" in slug_low:
                short_slug = "ntl"
            elif "quantum" in slug_low:
                short_slug = "quantum"
            elif "enveda" in slug_low:
                short_slug = "enveda"
            else:
                short_slug = re.sub(r"[^a-z0-9]+", "-", slug_low).strip("-")[:24] or "kaggle"
        else:
            short_slug = re.sub(r"[^a-z0-9]+", "-", slug_low).strip("-")[:24] or "darvin"
        worker_tag = str(resolved_map.get("worker") or caps.get("fixed_worker") or target["defaults"].get("worker") or "auto")

        if start_mode == "resume" and resume_target is not None:
            if line == "kaggle" or resume_target.get("resume_kind") == "inplace_resume":
                run_id = resume_target["run_id"]
                allowed_res_roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
                run_dir = _safe_resolve_under(Path(resume_target["run_dir"]), allowed_res_roots, expect="dir")
                if run_dir is None:
                    return None, "forbidden_resume_run_dir", 400
            else:
                run_id = f"darvin-{short_slug}-cont-{stamp}-{attempt_id[-4:]}{suffix}"
                run_dir = _safe_resolve_under(
                    target["output_root"] / run_id,
                    [self.darvin_output_root],
                    expect="any",
                    allow_missing_leaf=True,
                )
                if run_dir is None:
                    return None, "forbidden_run_dir", 400
        else:
            if line == "kaggle":
                run_id = f"gen2-{short_slug}-{worker_tag}-{stamp}-{attempt_id[-4:]}{suffix}"
                out_root_allowed = [self.kaggle_output_root]
            else:
                run_id = f"darvin-{short_slug}-gen2-{stamp}-{attempt_id[-4:]}{suffix}"
                out_root_allowed = [self.darvin_output_root]
            run_dir = _safe_resolve_under(
                target["output_root"] / run_id,
                out_root_allowed,
                expect="any",
                allow_missing_leaf=True,
            )
            if run_dir is None:
                return None, "forbidden_run_dir", 400

        meta_root = run_dir.parent / f"{run_dir.name}.meta"
        meta_dir = meta_root / attempt_id
        unit_name = f"rsi-launch-{_slugify_unit(run_id)}-{attempt_id[-4:]}.service"
        profile_path = meta_dir / "launch_profile.json"

        # Determine which params are actually active/effective for this resolved config
        inactive_keys = self._compute_inactive_param_keys(target, resolved_map, startpoint)

        # Build exact real argv + masked preview argv + preflight checks + input fingerprints
        checks: List[Dict[str, Any]] = []
        if resume_drift_errors:
            checks.append(
                {
                    "id": "resume_policy_drift",
                    "label": "续跑冻结策略一致性",
                    "status": "fail",
                    "detail": "请求参数与原 Run 的 LAUNCH_POLICY.json 冲突：" + "；".join(resume_drift_errors),
                }
            )
        if target.get("runner_kind") == "darvin_gen2_local" and start_mode != "resume" and startpoint.get("has_valid_seed") is False:
            checks.append(
                {
                    "id": "missing_startpoint",
                    "label": "Darvin 起点种子完整性",
                    "status": "fail",
                    "detail": f"榜单 {target['slug']} 缺少已校验的离线起点种子，暂不可发车（fail-closed）。",
                }
            )
        # P1-2: Greenfield mode NEVER silently falls back to hot T0; require an isolated clean_skeleton seed!
        if start_mode == "greenfield":
            gf_sp_path = startpoint.get("startpoint_path")
            gf_kind = startpoint.get("startpoint_kind")
            if (
                gf_kind != "clean_skeleton"
                or not gf_sp_path
                or Path(str(gf_sp_path)).is_symlink()
                or not Path(str(gf_sp_path)).exists()
            ):
                checks.append(
                    {
                        "id": "missing_clean_greenfield_seed",
                        "label": "绿地独立骨架完整性",
                        "status": "fail",
                        "detail": (
                            f"绿地模式必须绑定物理隔离的 clean_skeleton 起点（禁止静默回退复制热 T0）；"
                            f"当前起点 '{startpoint.get('id')}' 缺少有效干净骨架（fail-closed）。"
                        ),
                    }
                )

        # P1-4: Strict bidirectional env profile capability validation (gateway vs search roles never cross-wired)
        eff_auth_mode = str(resolved_map.get("auth_mode") or caps.get("auth_mode_locked") or "gateway")
        eff_quota_policy = str(resolved_map.get("quota_policy") or "pause")
        if (eff_auth_mode == "gateway" or (eff_auth_mode == "subscription" and eff_quota_policy == "fallback_gateway")) and "gateway_profile" in resolved_map:
            gw_pid = str(resolved_map.get("gateway_profile") or "").strip()
            gw_meta = env_profiles.get(gw_pid)
            if gw_meta is not None and not gw_meta.get("has_model_gateway"):
                checks.append(
                    {
                        "id": "gateway_profile_capability",
                        "label": "模型网关 Profile 能力校验",
                        "status": "fail",
                        "detail": (
                            f"所选网关 Profile '{gw_pid}' 缺少模型网关配置（RSI_MODEL_BASE_URL / API KEY），"
                            "不可用作模型主通道（搜索密钥请单独配置在 L1 快搜 Profile）。"
                        ),
                    }
                )
        sub_on_check = bool(resolved_map.get("subagent_enabled", False))
        sub_up_check = str(resolved_map.get("subagent_upstream") or ("gateway" if line == "kaggle" else "inherit"))
        if sub_on_check and (sub_up_check == "gateway" or line == "darvin") and "subagent_gateway_profile" in resolved_map:
            sub_gw_pid = str(resolved_map.get("subagent_gateway_profile") or "").strip()
            sub_gw_meta = env_profiles.get(sub_gw_pid)
            if sub_gw_meta is not None and not sub_gw_meta.get("has_model_gateway"):
                checks.append(
                    {
                        "id": "subagent_gateway_profile_capability",
                        "label": "副手网关 Profile 能力校验",
                        "status": "fail",
                        "detail": (
                            f"所选副手网关 Profile '{sub_gw_pid}' 缺少模型网关配置（RSI_MODEL_BASE_URL / API KEY），"
                            "不可用作副手模型通道（fail-closed）。"
                        ),
                    }
                )
        if "search_profile" in resolved_map:
            sp_pid = str(resolved_map.get("search_profile") or "none").strip()
            if sp_pid and sp_pid != "none":
                sp_meta = env_profiles.get(sp_pid)
                if sp_meta is not None and not sp_meta.get("has_search_keys"):
                    checks.append(
                        {
                            "id": "search_profile_capability",
                            "label": "L1 快搜 Profile 能力校验",
                            "status": "fail",
                            "detail": (
                                f"所选搜索 Profile '{sp_pid}' 不含搜索密钥（TAVILY_API_KEY / SERPER_API_KEY），"
                                "严禁将模型网关凭据误选为 L1 搜索通道（fail-closed）。"
                            ),
                        }
                    )

        if active_same_runs:
            summary_items = [
                f"{r['run_id']}@{r.get('worker') or '?'}(GPU:{r.get('gpu_indices') if r.get('gpu_indices') is not None else 'auto'})"
                for r in active_same_runs[:4]
            ]
            checks.append(
                {
                    "id": "duplicate_active_run",
                    "label": "同赛题并行多发告警",
                    "status": "warn",
                    "detail": f"检测到同题已有 {len(active_same_runs)} 个在跑轮次：" + "；".join(summary_items) + "。确认空闲显卡与独立 run_dir 后可并行发车。",
                }
            )
        if tree_writeback_auto_downgraded and tree_writeback_downgrade_reason:
            checks.append(
                {
                    "id": "tree_writeback_downgraded",
                    "label": "TREE.md 自动防并发双写保护",
                    "status": "warn",
                    "detail": tree_writeback_downgrade_reason,
                }
            )

        # L2 Egress allowlist fail-closed check (when l2_allow_public is False)
        l2_on = bool(resolved_map.get("l2_egress_enabled"))
        l2_allow_pub = bool(resolved_map.get("l2_allow_public", False))
        l2_domains = _parse_domain_list(resolved_map.get("l2_allowed_domains") or "")
        if l2_on:
            if not l2_allow_pub and not l2_domains:
                checks.append(
                    {
                        "id": "l2_egress_allowlist",
                        "label": "L2 容器代理域名白名单",
                        "status": "fail",
                        "detail": "已开启 L2 容器出网代理且关闭泛公网模式，但允许域名白名单为空（fail-closed 阻断）。",
                    }
                )
            elif l2_allow_pub:
                px_txt = resolved_map.get("l2_proxy_url") or _DEFAULT_PROXY_URL
                checks.append(
                    {
                        "id": "l2_egress_policy",
                        "label": "L2 容器泛公网代理",
                        "status": "pass",
                        "detail": f"代理={px_txt} · 泛公网模式（私网/回环/本机 IP 与遥测黑名单 fail-closed）",
                    }
                )
            else:
                px_txt = resolved_map.get("l2_proxy_url") or "直连出口"
                checks.append(
                    {
                        "id": "l2_egress_policy",
                        "label": "L2 容器受控出网代理",
                        "status": "pass",
                        "detail": f"代理={px_txt} · 白名单 {len(l2_domains)} 个域名 ({', '.join(l2_domains[:4])})",
                    }
                )

        # Build unified gen2-profile/v1 JSON document
        launch_profile = self._build_gen2_profile(
            target=target,
            startpoint=startpoint,
            resume_target=resume_target,
            brief_obj=brief_obj,
            resolved=resolved_map,
            env_profiles=env_profiles,
            run_id=run_id,
            run_dir=run_dir,
            profile_id=f"prof-{attempt_id}",
            tree_writeback_auto_downgraded=tree_writeback_auto_downgraded,
        )

        argv_real, argv_masked, build_checks, fingerprints = self._build_command_and_checks(
            target=target,
            startpoint=startpoint,
            resume_target=resume_target,
            brief_obj=brief_obj,
            resolved=resolved_map,
            env_profiles=env_profiles,
            run_id=run_id,
            run_dir=run_dir,
            profile_path=profile_path,
            machines=machines,
            cockpit_available=cockpit_available,
            gen2_runs=gen2_runs,
        )
        checks.extend(build_checks)

        # Authoritative Host `--profile --preflight-only` (with automatic legacy snapshot fallback when frozen script predates `--profile`)
        effective_script_path = (
            Path(str(resume_target["snapshot_script"]))
            if (
                line == "kaggle"
                and start_mode == "resume"
                and resume_target is not None
                and resume_target.get("snapshot_script")
            )
            else Path(target["script_path"])
        )
        extra_profile_argv = self._build_profile_extra_argv(
            target=target,
            startpoint=startpoint,
            resume_target=resume_target,
            resolved=resolved_map,
        )
        script_supports_profile = self._script_supports_profile_flag(effective_script_path)
        supports_host_profile = bool(caps.get("supports_host_profile")) and script_supports_profile
        if supports_host_profile:
            host_pf = self._run_host_preflight(
                target=target,
                script_path=effective_script_path,
                launch_profile=launch_profile,
                default_skills=bool(resolved_map.get("default_skills", True)),
                extra_argv=extra_profile_argv,
            )
            preflight_mode = "host_profile"
        elif bool(caps.get("supports_host_profile")) and not script_supports_profile:
            host_pf = self._build_legacy_snapshot_preflight(
                target=target,
                script_path=effective_script_path,
                resume_target=resume_target,
                launch_profile=launch_profile,
                run_dir=run_dir,
            )
            preflight_mode = "legacy_snapshot_compat"
        else:
            host_pf = self._build_wrapper_preflight(
                target=target,
                startpoint=startpoint,
                resume_target=resume_target,
                resolved=resolved_map,
                launch_profile=launch_profile,
                run_dir=run_dir,
                argv_real=argv_real,
                argv_masked=argv_masked,
            )
            preflight_mode = "wrapper_contract"

        host_errors = list(host_pf.get("errors") or ())
        host_warnings = list(host_pf.get("warnings") or ())
        if host_pf.get("ok"):
            checks.append(
                {
                    "id": "host_preflight",
                    "label": "Host 权威预检 (--preflight-only)" if supports_host_profile else "专用 Wrapper 契约预检",
                    "status": "pass",
                    "detail": (
                        f"gen2-profile/v1 校验通过 · purity_tag={host_pf.get('purity_tag')} · "
                        f"已挂载只读项 {len(host_pf.get('mounted_readonly_files') or ())} 项"
                    ),
                }
            )
        else:
            for idx_e, herr in enumerate(host_errors[:10]):
                checks.append(
                    {
                        "id": f"host_preflight_error_{idx_e}",
                        "label": "Host 权威预检阻断项" if supports_host_profile else "Wrapper 契约预检阻断项",
                        "status": "fail",
                        "detail": str(herr),
                    }
                )
        for idx_w, hwarn in enumerate(host_warnings[:10]):
            checks.append(
                {
                    "id": f"host_preflight_warn_{idx_w}",
                    "label": "Host 预检告警",
                    "status": "warn",
                    "detail": str(hwarn),
                }
            )

        purity_tag = str(host_pf.get("purity_tag") or launch_profile["startpoint"].get("purity_tag") or "warm_carryover")
        opening_md_preview = host_pf.get("opening_md_preview")
        if tree_writeback_auto_downgraded and isinstance(opening_md_preview, str) and opening_md_preview:
            notice_header = (
                "<!-- [BOARD PARALLEL GUARD] 同赛题已有在跑轮次持有 TREE.md 回写："
                "本轮 TREE.md 仅只读挂载，已自动关闭回写（tree_writeback_enabled=false / --no-tree-writeback）。 -->\n\n"
            )
            if "[BOARD PARALLEL GUARD]" not in opening_md_preview:
                opening_md_preview = notice_header + opening_md_preview

        mounted_readonly_files = list(host_pf.get("mounted_readonly_files") or ())
        resolved_policy = host_pf.get("resolved_policy")

        # Main account metadata for UI confirmation modal
        main_account_info = next(
            (a for a in (target.get("account_pool") or ()) if a.get("account") == _KAGGLE_MAIN_ACCOUNT),
            None,
        )

        # Build resolved_list with only genuinely active parameters marked active (and omitted/flagged accurately)
        resolved_list: List[Dict[str, Any]] = []
        diff_from_default: List[Dict[str, Any]] = []
        hidden_active_params: List[Dict[str, Any]] = []

        # Effective defaults for selected startpoint (e.g. Kaggle contract min_free_gib/auth_mode/model)
        eff_defaults = dict(target["defaults"])
        if line == "kaggle":
            eff_defaults["auth_mode"] = startpoint.get("auth_mode") or eff_defaults.get("auth_mode")
            eff_defaults["model"] = startpoint.get("model") or eff_defaults.get("model")
            if startpoint.get("min_free_gib") is not None:
                mf = float(startpoint["min_free_gib"])
                eff_defaults["min_free_gib"] = int(mf) if mf.is_integer() else mf

        for meta in _PARAM_SCHEMA_LIST:
            key = meta["key"]
            if key not in supported or key in inactive_keys:
                continue
            default_val = eff_defaults.get(key, meta["default"])
            eff_val = resolved_map[key]
            has_override = key in explicit_keys
            is_changed = eff_val != default_val
            source = "override" if (has_override and is_changed) else "default"
            is_hidden = key not in visible_set
            entry = {
                "key": key,
                "label": meta["label"],
                "group": meta["group"],
                "tier": meta["tier"],
                "value": eff_val,
                "default": default_val,
                "source": source,
                "is_hidden": is_hidden,
                "cli_flag": meta["cli_flag"],
                "unit": meta.get("unit", ""),
            }
            resolved_list.append(entry)
            if source == "override":
                diff_from_default.append(entry)
            if is_hidden:
                hidden_active_params.append(entry)

        hidden_overrides = [x["label"] for x in hidden_active_params if x["source"] == "override"]
        if hidden_overrides:
            checks.append(
                {
                    "id": "hidden_overrides",
                    "label": "隐藏项包含手动覆盖参数",
                    "status": "warn",
                    "detail": f"当前表单隐藏但已改写：{', '.join(hidden_overrides)}，请在下方完整参数表核对。",
                }
            )
        elif hidden_active_params:
            checks.append(
                {
                    "id": "hidden_defaults",
                    "label": "隐藏参数按默认值生效",
                    "status": "pass",
                    "detail": f"有 {len(hidden_active_params)} 项隐藏参数已按安全默认值纳入运行计划，发车确认表已全量列出。",
                }
            )

        fail_count = sum(1 for c in checks if c["status"] == "fail")
        warn_count = sum(1 for c in checks if c["status"] == "warn")
        can_start = fail_count == 0

        hash_doc = {
            "line": line,
            "target_id": target_id,
            "mode": mode,
            "resolved": {e["key"]: e["value"] for e in resolved_list},
            "argv_masked": argv_masked,
            "purity_tag": purity_tag,
        }
        plan_hash = hashlib.sha256(
            json.dumps(hash_doc, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        plan_id = f"lplan-{uuid.uuid4().hex[:16]}"
        expires_at = round(now + _PLAN_TTL_SECONDS, 3)
        stop_sem = _stop_semantics_for_line(line)

        public_plan = {
            "ok": True,
            "plan_id": plan_id,
            "expires_at": expires_at,
            "attempt_id": attempt_id,
            "unit_name_preview": unit_name,
            "line": line,
            "target_id": target_id,
            "target_name": target["name"],
            "runner_kind": target["runner_kind"],
            "preflight_mode": preflight_mode,
            "mode": mode,
            "plan_hash": plan_hash,
            "run_id_preview": run_id,
            "run_dir_preview": str(run_dir),
            "meta_dir_preview": str(meta_dir),
            "profile_path_preview": str(profile_path),
            "purity_tag": purity_tag,
            "opening_md_preview": opening_md_preview,
            "mounted_readonly_files": mounted_readonly_files,
            "resolved_policy": _redact_secrets(resolved_policy) if resolved_policy is not None else None,
            "launch_profile_preview": _redact_secrets(launch_profile),
            "warnings": host_warnings,
            "errors": host_errors,
            "active_same_competition_runs": active_same_runs,
            "tree_writeback_auto_downgraded": tree_writeback_auto_downgraded,
            "tree_writeback_downgrade_reason": tree_writeback_downgrade_reason,
            "includes_main_account": includes_main_account,
            "requires_main_account_ack": bool(includes_main_account and not main_ack),
            "main_account_info": main_account_info,
            "post_run": dict(launch_profile["post_run"]),
            "stop_mode": stop_sem["stop_mode"],
            "stop_signal": stop_sem["stop_signal"],
            "stop_mode_label": stop_sem["stop_mode_label"],
            "stop_mode_detail": stop_sem["stop_mode_detail"],
            "can_start": can_start,
            "summary": {
                "pass": sum(1 for c in checks if c["status"] == "pass"),
                "warn": warn_count,
                "fail": fail_count,
            },
            "checks": checks,
            "resolved_params": resolved_list,
            "diff_from_default": diff_from_default,
            "hidden_active_params": hidden_active_params,
            "command_preview": {
                "argv": argv_masked,
                "shell_preview": " ".join(shlex.quote(a) for a in argv_masked),
                "workdir": str(target["workdir"]),
            },
        }

        resolved_tree_path_norm: Optional[str] = None
        if launch_profile["startpoint"].get("tree_path"):
            resolved_tree_path_norm = str(Path(str(launch_profile["startpoint"]["tree_path"])).resolve())
        elif target.get("tree_path"):
            resolved_tree_path_norm = str(Path(str(target["tree_path"])).resolve())
        tree_writeback_reserved = bool(
            launch_profile["startpoint"].get("tree_writeback_enabled")
            and resolved_tree_path_norm is not None
        )
        snap_dir_exec: Optional[str] = None
        if (
            line == "kaggle"
            and start_mode == "resume"
            and resume_target is not None
            and resume_target.get("snapshot_script")
        ):
            snap_script_p = Path(str(resume_target["snapshot_script"])).resolve()
            if snap_script_p.parent.name == "scripts":
                snap_dir_exec = str(snap_script_p.parent.parent)

        plan_record = {
            "plan_id": plan_id,
            "plan_hash": plan_hash,
            "created_at": round(now, 3),
            "expires_at": expires_at,
            "consumed": False,
            "consumed_at": None,
            "can_start": can_start,
            "warn_count": warn_count,
            "public_plan": public_plan,
            "exec": {
                "argv_real": argv_real,
                "launch_profile": launch_profile,
                "profile_path": str(profile_path),
                "supports_host_profile": supports_host_profile,
                "python_path": str(target["python_path"]),
                "workdir": snap_dir_exec or str(target["workdir"]),
                "snapshot_dir": snap_dir_exec,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "meta_dir": str(meta_dir),
                "attempt_id": attempt_id,
                "unit_name": unit_name,
                "line": line,
                "target_id": target_id,
                "target_slug": str(target["slug"]),
                "target_name": target["name"],
                "runner_kind": target["runner_kind"],
                "mode": mode,
                "start_mode": start_mode,
                "purity_tag": purity_tag,
                "resume_run_id": resume_target["run_id"] if resume_target else None,
                "includes_main_account": includes_main_account,
                "submission_accounts": list(sub_accounts) if sub_enabled else [],
                "allow_main_account_explicit_ack": main_ack,
                "tree_path": resolved_tree_path_norm,
                "tree_writeback_reserved": tree_writeback_reserved,
                "tree_writeback_auto_downgraded": tree_writeback_auto_downgraded,
                "post_run": dict(launch_profile["post_run"]),
                "stop_mode": stop_sem["stop_mode"],
                "stop_signal": stop_sem["stop_signal"],
                "input_fingerprints": fingerprints,
            },
        }
        return plan_record, None, 200

    def _find_active_same_competition_runs(
        self,
        target: Dict[str, Any],
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Identify active runs on the same competition/slug and whether each holds TREE.md writeback."""
        slug_low = str(target.get("slug") or "").lower()
        tid = str(target.get("id") or "")
        found: Dict[str, Dict[str, Any]] = {}

        def _holds_tree_writeback(rid: str, job_doc: Optional[Dict[str, Any]] = None) -> bool:
            priv_lp = self.gen2_state_dir / rid / "LAUNCH_POLICY.json"
            lp = _read_json_safe(priv_lp) if priv_lp.is_file() else None
            if isinstance(lp, dict):
                sp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}
                if "tree_writeback_enabled" in sp:
                    return bool(sp["tree_writeback_enabled"])
                if "tree_writeback" in lp:
                    return bool(lp["tree_writeback"])
                if "tree" in lp:
                    return bool(lp["tree"])
            if isinstance(job_doc, dict) and job_doc.get("tree_writeback_auto_downgraded"):
                return False
            return True

        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            if str(r.get("effective_status") or "").lower() != "running":
                continue
            rid = str(r.get("run_id") or "").strip()
            comp_low = str(r.get("competition") or "").lower()
            if not rid:
                continue
            if comp_low == slug_low or (slug_low and slug_low in rid.lower()):
                found[rid] = {
                    "run_id": rid,
                    "worker": r.get("worker"),
                    "gpu_indices": r.get("gpu_indices"),
                    "phase": r.get("phase"),
                    "holds_tree_writeback": _holds_tree_writeback(rid),
                }

        target_tree_norm = (
            str(Path(str(target["tree_path"])).resolve())
            if target.get("tree_path")
            else None
        )
        with self._lock:
            jobs_snap = list(self._jobs[:80])
        for j in jobs_snap:
            if j.get("action") != "start":
                continue
            j_tree_norm = str(Path(str(j["tree_path"])).resolve()) if j.get("tree_path") else None
            same_target = str(j.get("target_id") or "") == tid
            same_tree = bool(target_tree_norm and j_tree_norm and target_tree_norm == j_tree_norm)
            if not (same_target or same_tree):
                continue
            if j.get("status") not in ("pending_start", "start_unknown", "launched"):
                continue
            uname = str(j.get("unit_name") or "")
            if j.get("status") == "launched" and sd_states and uname in sd_states:
                if sd_states[uname].get("active_state") not in ("active", "activating", "reloading"):
                    continue
            rid = str(j.get("run_id") or "").strip()
            if rid and rid not in found:
                holds_wb = (
                    bool(j["tree_writeback_reserved"])
                    if "tree_writeback_reserved" in j
                    else _holds_tree_writeback(rid, job_doc=j)
                )
                found[rid] = {
                    "run_id": rid,
                    "worker": j.get("worker"),
                    "gpu_indices": j.get("gpu_indices"),
                    "phase": j.get("status") or "starting",
                    "holds_tree_writeback": holds_wb,
                }

        return list(found.values())

    def _build_gen2_profile(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        profile_id: str,
        tree_writeback_auto_downgraded: bool = False,
    ) -> Dict[str, Any]:
        """Build a schema-exact gen2-profile/v1 JSON document aligned with Phase 1 Host parsers."""
        line = target["line"]
        host_line = "kaggle-live" if line == "kaggle" else "darvin"
        start_mode = str(resolved.get("start_mode") or "warm")
        sp_kind = str(startpoint.get("startpoint_kind") or "history_carryover")

        # Tree path ONLY set when tree_enabled=True AND file exists (keeps greenfield purity exact!)
        tree_enabled = bool(resolved.get("tree_enabled", False))
        raw_tree = target.get("tree_path")
        tree_path_str: Optional[str] = None
        if tree_enabled and raw_tree:
            tp_cand = Path(raw_tree)
            if tp_cand.is_file():
                tree_path_str = str(tp_cand.resolve())
        tree_writeback_enabled = bool(
            tree_enabled
            and resolved.get("tree_writeback_enabled", False)
            and not tree_writeback_auto_downgraded
        )

        brief_next_str: Optional[str] = None
        if brief_obj is not None and Path(brief_obj["path"]).name == "DEV_BRIEF_NEXT.md":
            brief_next_str = str(Path(brief_obj["path"]).resolve())

        isolate_cache = bool(resolved.get("isolate_cache", start_mode == "greenfield"))
        resume_run_dir_str = (
            str(Path(resume_target["run_dir"]).resolve())
            if (start_mode == "resume" and resume_target is not None and resume_target.get("run_dir"))
            else None
        )

        # Target block (on Kaggle resume, restore original contract/platform/rules instead of newest catalog default)
        if line == "kaggle":
            if start_mode == "resume" and resume_target is not None and resume_target.get("original_contract_path"):
                contract_p = Path(str(resume_target["original_contract_path"]))
                plat_p = Path(str(resume_target.get("original_platform_config_path") or startpoint["platform_config_path"]))
                rules_p = Path(str(resume_target.get("original_rules_path") or startpoint["rules_path"]))
            else:
                contract_p = Path(startpoint["contract_path"])
                plat_p = Path(startpoint["platform_config_path"])
                rules_p = Path(startpoint["rules_path"])
            contract_doc = _read_json_safe(contract_p) if contract_p.is_file() else {}
            target_block: Dict[str, Any] = {
                "competition_or_board": str(target["slug"]),
                "contract_path": str(contract_p) if contract_p.is_file() else None,
                "platform_config_path": str(plat_p) if plat_p.is_file() else None,
                "rules_path": str(rules_p) if rules_p.is_file() else None,
                "task": "kaggle",
                "mode": "live",
                "competition_deadline_utc": str((contract_doc or {}).get("submission_deadline") or target.get("competition_deadline_utc") or "") or None,
                "final_slots": int(resolved.get("final_slots") or 2),
            }
            contract_pi_api = str((contract_doc or {}).get("pi_api") or startpoint.get("pi_api") or "openai-responses")
        else:
            target_block = {
                "competition_or_board": str(target["slug"]),
                "dev_dir": str(target["dev_dir"]) if target.get("dev_dir") else None,
                "truth_path": str(target["truth_path"]) if target.get("truth_path") else None,
                "lock_file": str(target["lock_file"]) if target.get("lock_file") else None,
            }
            rk_cur = str(target.get("runner_kind") or "")
            if rk_cur in ("darvin_ppt322_gen2", "darvin_word_delivery_gen2"):
                office_receipt = (target.get("image_receipts") or {}).get("office")
                if office_receipt and office_receipt.get("image_id"):
                    target_block["expected_image_id"] = str(office_receipt["image_id"])
            if rk_cur == "darvin_ppt322_gen2" and startpoint.get("baseline_manifest"):
                target_block["baseline_manifest"] = str(startpoint["baseline_manifest"])
            contract_pi_api = "openai-responses"

        # Resources block
        idx_raw = str(resolved.get("gpu_indices") or "").strip()
        gpu_indices_list = [int(x) for x in idx_raw.split(",") if x.strip()] if idx_raw else None
        gpus_cnt = int(resolved.get("gpus") or (len(gpu_indices_list) if gpu_indices_list else 1))
        img_prof = str(resolved.get("image_profile") or "full")
        # gen2-profile/v1 validates image_profile in ("full", "vllm"); office wrappers store image tag in resources.image
        profile_img_prof = img_prof if img_prof in ("full", "vllm") else "full"
        receipt = (target.get("image_receipts") or {}).get(img_prof)
        image_manifest_str = (
            str(receipt["receipt_path"])
            if (line == "kaggle" and receipt and receipt.get("receipt_path") and Path(receipt["receipt_path"]).is_file())
            else None
        )
        fs_raw = str(resolved.get("frozen_snapshot") or "auto")
        frozen_snap_val: Optional[bool] = True if fs_raw == "on" else (False if fs_raw == "off" else None)

        image_val = (
            str(receipt["tag"])
            if (receipt and receipt.get("tag") and img_prof == "office")
            else ("gen2-dev:office" if img_prof == "office" else None)
        )
        resources_block: Dict[str, Any] = {
            "worker": str(resolved.get("worker") or (target.get("capabilities") or {}).get("fixed_worker") or "auto"),
            "gpu_enabled": bool(resolved.get("gpu_enabled", line == "kaggle")),
            "gpus": gpus_cnt,
            "gpu_indices": gpu_indices_list,
            "min_free_gib": float(resolved.get("min_free_gib") or 16.0),
            "cpus": int(resolved.get("cpus") or (16 if line == "kaggle" else 4)),
            "memory_gib": int(resolved.get("memory_gib") or (64 if line == "kaggle" else 16)),
            "shm_gib": int(resolved.get("shm_gib") or (16 if line == "kaggle" else 4)),
            "pids": int(resolved.get("pids") or (1024 if line == "kaggle" else 512)),
            "image_profile": profile_img_prof,
            "image": image_val,
            "image_manifest": image_manifest_str,
            "frozen_snapshot": frozen_snap_val if line == "kaggle" else None,
        }
        if line == "darvin":
            resources_block["default_skills"] = bool(resolved.get("default_skills", True))

        # Timing & budget block
        sub_enabled_flag = bool(resolved.get("subagent_enabled", False))
        sub_upstream = str(resolved.get("subagent_upstream") or ("gateway" if line == "kaggle" else "inherit"))
        timing_budget_block: Dict[str, Any] = {
            "seconds": int(resolved.get("seconds") or 3600),
            "seal_buffer": int(resolved.get("seal_buffer") or 300),
            "early_finish": str(resolved.get("early_finish") or "deny"),
            "score_timeout": int(resolved.get("score_timeout") or _resolve_task_timeouts(target["slug"], line)["score_timeout"]),
            "delivery_timeout": int(resolved.get("delivery_timeout") or _resolve_task_timeouts(target["slug"], line)["delivery_timeout"]),
            "eval_concurrency": int(resolved.get("eval_concurrency") or 1),
            "crash_limit": int(resolved.get("crash_limit") if resolved.get("crash_limit") is not None else (2 if line == "kaggle" else 1)),
            "max_cost_usd": str(resolved["max_cost_usd"]) if resolved.get("max_cost_usd") is not None else None,
            "subagent_max_cost_usd": (
                float(resolved["subagent_max_cost_usd"])
                if (sub_enabled_flag and (line == "darvin" or sub_upstream == "gateway") and resolved.get("subagent_max_cost_usd") is not None)
                else None
            ),
            "max_requests": int(resolved["max_requests"]) if resolved.get("max_requests") is not None else None,
        }

        # Model routing block
        auth_mode = str(resolved.get("auth_mode") or (target.get("capabilities") or {}).get("auth_mode_locked") or "gateway")
        gw_prof_id = str(resolved.get("gateway_profile") or "")
        gw_env_path = str(env_profiles[gw_prof_id]["path"]) if gw_prof_id in env_profiles else None
        quota_policy = str(resolved.get("quota_policy") or "pause")
        sub_gw_prof_id = str(resolved.get("subagent_gateway_profile") or "")
        sub_gw_env_path = (
            str(env_profiles[sub_gw_prof_id]["path"])
            if (
                sub_enabled_flag
                and (sub_upstream == "gateway" or line == "darvin")
                and sub_gw_prof_id in env_profiles
                and env_profiles[sub_gw_prof_id].get("has_model_gateway")
            )
            else None
        )
        vis_raw = str(resolved.get("vision") or "auto")
        vis_bool: Optional[bool] = True if vis_raw == "on" else (False if vis_raw == "off" else None)

        model_routing_block: Dict[str, Any] = {
            "auth_mode": auth_mode,
            "model": str(resolved.get("model") or target["defaults"].get("model") or "gpt-6.2-astra"),
            "pi_api": contract_pi_api,
            "thinking": str(resolved.get("thinking") or ("high" if line == "kaggle" else "medium")),
            "gateway_env_file": gw_env_path if auth_mode == "gateway" else None,
            "auth_header": "bearer",
            "fallback_gateway_env": gw_env_path if (auth_mode == "subscription" and quota_policy == "fallback_gateway") else None,
            "subagent_enabled": sub_enabled_flag,
            "subagent_model": str(resolved.get("subagent_model") or "") or None if sub_enabled_flag else None,
            "subagent_upstream": sub_upstream if sub_enabled_flag else "inherit",
            "subagent_gateway_env": sub_gw_env_path,
            "subagent_thinking": str(resolved.get("subagent_thinking") or "") or None if sub_enabled_flag else None,
            "quota_policy": quota_policy,
            "quota_limit": float(resolved.get("quota_limit") if resolved.get("quota_limit") is not None else 0.0),
            "vision": vis_bool,
        }

        # Network & Research (L1 / L2 / L3 / fetch / paper) — unified v0.1.2 across Kaggle & Darvin!
        l1_enabled = bool(resolved.get("l1_search_enabled", False))
        l1_max_calls = int(resolved.get("l1_max_calls_per_run") if resolved.get("l1_max_calls_per_run") is not None else (50 if l1_enabled else 0))
        sp_search_id = str(resolved.get("search_profile") or "none")
        search_env_path = str(env_profiles[sp_search_id]["path"]) if (sp_search_id != "none" and sp_search_id in env_profiles) else None

        l2_enabled = bool(resolved.get("l2_egress_enabled", False))
        l2_allow_public = bool(resolved.get("l2_allow_public", False)) if l2_enabled else False
        l2_proxy_url = str(resolved.get("l2_proxy_url") or "").strip() or None
        l2_domains = _parse_domain_list(resolved.get("l2_allowed_domains") or "")

        l3_raw_enabled = bool(resolved.get("enable_dr", False))
        l3_default_provider = _LOCKED_DR_PROVIDER
        l3_max_run = int(resolved.get("dr_max_per_run") if resolved.get("dr_max_per_run") is not None else (2 if l3_raw_enabled else 0))
        l3_enabled = bool(l3_raw_enabled and l3_max_run > 0)
        l3_max_day = int(resolved.get("dr_max_per_day") or 50)
        l3_timeout = float(resolved.get("dr_timeout") or 2400.0)
        l3_min_rem = float(resolved.get("dr_min_remaining") if resolved.get("dr_min_remaining") is not None else 600.0)
        fetch_enabled = bool(resolved.get("fetch_enabled", l1_enabled))
        paper_enabled = bool(resolved.get("paper_enabled", l1_enabled))

        network_research_block: Dict[str, Any] = {
            "l1_search": {
                "enabled": l1_enabled,
                "max_calls_per_run": l1_max_calls if l1_enabled else 0,
                "search_env_file": search_env_path,
            },
            "l2_egress": {
                "enabled": l2_enabled,
                "allow_public": l2_allow_public,
                "proxy_url": l2_proxy_url,
                "allowed_domains": l2_domains,
                "blocked_domains": [],
                "ports": [80, 443],
            },
            "l3_dr": {
                "enabled": l3_enabled,
                "default_provider": l3_default_provider,
                "max_per_run": l3_max_run if l3_enabled else 0,
                "max_per_day": l3_max_day,
                "timeout_sec": l3_timeout,
                "min_remaining_sec": l3_min_rem,
                "health_url": self.dr_health_url,
                "web_research_bin": str(self.web_research_bin),
            },
            "fetch": {"enabled": fetch_enabled},
            "paper": {"enabled": paper_enabled},
        }
        alt_worker_block: Optional[Dict[str, Any]] = {
            "enabled": bool(resolved.get("alt_worker_enabled", True)),
            "name": "alt-worker",
            "caller_scope": "director_only",
            "upstream": "gateway",
            "origin": "http://127.0.0.1:8789",
            "endpoint": "/v1/messages",
            "pi_api": "anthropic-messages",
            "auth_header": "x-api-key",
            "key_file": "~/.config/phanthy-local-api/api-key",
            "model": "claude-fable-5-2",
            "accepted_upstream_models": ["claude-fable-5-2"],
            "max_calls_per_run": int(resolved.get("alt_worker_max_calls") or 3),
            "max_concurrent_calls": 1,
            "min_remaining_total_credits": 3000,
            "quota_probe_url": "http://127.0.0.1:8789/v1/quota",
        }

        # Submission block
        if line == "kaggle":
            sub_enabled = bool(resolved.get("enable_platform", False))
            sub_accounts = list(resolved.get("submission_accounts") or ()) if sub_enabled else []
            sub_ack = bool(resolved.get("allow_main_account_explicit_ack", False))
        else:
            sub_enabled = False
            sub_accounts = []
            sub_ack = False

        submission_block: Dict[str, Any] = {
            "enabled": sub_enabled,
            "accounts": sub_accounts,
            "allow_main_account_explicit_ack": sub_ack,
        }

        # Post-run block: Scheme A trajectory-ops u-local supported natively on BOTH Kaggle & Darvin!
        post_run_block: Dict[str, Any] = {
            "auto_u_local": bool(resolved.get("post_run_auto_u_local", True)),
            "update_tree_if_uncontested": bool(tree_writeback_enabled and not tree_writeback_auto_downgraded),
            "notify_on_complete": bool(resolved.get("post_run_notify", True)),
        }

        sp_path_val = str(startpoint["startpoint_path"]) if startpoint.get("startpoint_path") else None
        startpoint_block: Dict[str, Any] = {
            "mode": start_mode,
            "startpoint_id": str(startpoint["id"]),
            "startpoint_path": sp_path_val,
            "startpoint_kind": sp_kind,
            "resume_run_dir": resume_run_dir_str,
            "tree_enabled": tree_enabled,
            "tree_path": tree_path_str,
            "tree_writeback_enabled": tree_writeback_enabled,
            "dev_brief_next_path": brief_next_str,
            "isolate_cache": isolate_cache,
        }
        if line == "kaggle" and startpoint.get("public_data_allowlist") is not None:
            startpoint_block["public_data_allowlist"] = list(startpoint["public_data_allowlist"])
        rk_sp = str(target.get("runner_kind") or "")
        if rk_sp == "darvin_word_delivery_gen2":
            if startpoint.get("expected_sha256"):
                startpoint_block["expected_candidate_sha256"] = str(startpoint["expected_sha256"])
            if startpoint.get("receipt_path"):
                startpoint_block["startpoint_receipt_path"] = str(startpoint["receipt_path"])
        elif rk_sp == "darvin_ppt322_gen2":
            if startpoint.get("baseline_manifest"):
                startpoint_block["baseline_manifest"] = str(startpoint["baseline_manifest"])
            if start_mode == "resume" and resume_target is not None:
                startpoint_block["resume_from_run_id"] = str(resume_target["run_id"])
                startpoint_block["resume_from_run_dir"] = str(resume_target["run_dir"])
                startpoint_block["resume_from_private_dir"] = str(resume_target["private_dir"])
                if resume_target.get("session_id"):
                    startpoint_block["resume_session_id"] = str(resume_target["session_id"])

        profile_doc: Dict[str, Any] = {
            "schema_version": _PROFILE_SCHEMA_VERSION,
            "line": host_line,
            "profile_id": profile_id,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "state_root": str(self.gen2_state_dir),
            "target": target_block,
            "startpoint": startpoint_block,
            "resources": resources_block,
            "timing_budget": timing_budget_block,
            "model_routing": model_routing_block,
            "network_research": network_research_block,
            "submission": submission_block,
            "post_run": post_run_block,
        }
        if alt_worker_block is not None:
            profile_doc["alt_worker"] = alt_worker_block
        return profile_doc

    @staticmethod
    def _script_supports_profile_flag(script_path: Path) -> bool:
        """Detect whether a runner/snapshot script supports `--profile` / `--preflight-only`.

        Legacy frozen snapshots of `gen2_run.py` contain `argparse` / `add_argument`
        without `--profile`; minimal stub scripts without argparse still default to True.
        """
        try:
            text = script_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return True
        if "--profile" in text:
            return True
        if "add_argument" in text or "argparse" in text:
            return False
        return True

    def _build_legacy_snapshot_preflight(
        self,
        *,
        target: Dict[str, Any],
        script_path: Path,
        resume_target: Optional[Dict[str, Any]],
        launch_profile: Dict[str, Any],
        run_dir: Path,
    ) -> Dict[str, Any]:
        """Compatibility preflight when resuming a pre-`--profile` frozen Kaggle host snapshot."""
        errors: List[str] = []
        warnings: List[str] = [
            f"frozen snapshot {script_path.name} predates --profile/--preflight-only; "
            "falling back to legacy CLI --resume launch compatibility mode"
        ]
        if not script_path.is_file():
            errors.append(f"legacy snapshot script missing: {script_path}")
        opening_preview: Optional[str] = None
        opening_file = run_dir / "public-config" / "OPENING.md"
        if opening_file.is_file():
            try:
                opening_preview = opening_file.read_text(encoding="utf-8", errors="replace")[:20000]
            except OSError:
                opening_preview = None
        mounted: List[Dict[str, str]] = [
            {"container_path": "/inputs/gen2/OPENING.md", "host_path": str(opening_file), "kind": "opening"},
        ]
        lp_doc = None
        if resume_target and resume_target.get("launch_policy_path"):
            lp_doc = _read_json_safe(Path(str(resume_target["launch_policy_path"])))
        if isinstance(lp_doc, dict) and isinstance(lp_doc.get("readonly_mounts"), dict):
            for key, src in sorted(lp_doc["readonly_mounts"].items()):
                mounted.append({"container_path": f"/inputs/{key}", "host_path": str(src), "kind": "public_data"})
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "schema_version": "gen2-launch-policy/v1",
            "line": target["line"],
            "purity_tag": "resume",
            "resolved_policy": _redact_secrets(lp_doc) if isinstance(lp_doc, dict) else None,
            "mounted_readonly_files": mounted,
            "opening_md_preview": opening_preview,
        }

    @staticmethod
    def _build_profile_extra_argv(
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
    ) -> List[str]:
        """Runner-specific CLI flags passed alongside `--profile <path>` (shared between preflight & live launch)."""
        extra: List[str] = []
        rk = str(target.get("runner_kind") or "")
        if not resolved.get("default_skills", True):
            extra.append("--no-default-skills")
        if rk == "darvin_ppt322_gen2":
            if startpoint.get("baseline_manifest"):
                extra.extend(["--baseline-manifest", str(startpoint["baseline_manifest"])])
            office_receipt = (target.get("image_receipts") or {}).get("office")
            if office_receipt and office_receipt.get("image_id"):
                extra.extend(["--expected-image-id", str(office_receipt["image_id"])])
            if resolved.get("start_mode") == "resume" and resume_target is not None:
                extra.extend(
                    [
                        "--resume-from-run-id",
                        str(resume_target["run_id"]),
                        "--resume-from-run-dir",
                        str(resume_target["run_dir"]),
                        "--resume-from-private-dir",
                        str(resume_target["private_dir"]),
                    ]
                )
                if resume_target.get("session_id"):
                    extra.extend(["--resume-session-id", str(resume_target["session_id"])])
        elif rk == "darvin_word_delivery_gen2":
            office_receipt = (target.get("image_receipts") or {}).get("office")
            if office_receipt and office_receipt.get("image_id"):
                extra.extend(["--expected-image-id", str(office_receipt["image_id"])])
            if startpoint.get("expected_sha256"):
                extra.extend(["--expected-candidate-sha256", str(startpoint["expected_sha256"])])
            if startpoint.get("receipt_path"):
                extra.extend(["--startpoint-receipt-path", str(startpoint["receipt_path"])])
        return extra

    def _run_host_preflight(
        self,
        *,
        target: Dict[str, Any],
        script_path: Path,
        launch_profile: Dict[str, Any],
        default_skills: bool = True,
        extra_argv: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Invoke authoritative Host `--profile <tmp> --preflight-only` and parse sanitized JSON."""
        py_path = Path(target["python_path"])
        line = target["line"]
        if not py_path.is_file() or not script_path.is_file():
            return {
                "ok": False,
                "errors": [f"host_preflight_unavailable: missing {py_path if not py_path.is_file() else script_path}"],
                "warnings": [],
                "purity_tag": None,
                "resolved_policy": None,
                "mounted_readonly_files": [],
                "opening_md_preview": None,
            }

        tmp_dir = Path(tempfile.mkdtemp(prefix="rsi-board-pf-"))
        os.chmod(tmp_dir, 0o700)
        tmp_profile = tmp_dir / "profile.json"
        try:
            _atomic_write_json(tmp_profile, launch_profile, mode=0o600)
            cmd = [str(py_path), "-B", str(script_path), "--profile", str(tmp_profile), "--preflight-only"]
            if extra_argv:
                cmd.extend(str(a) for a in extra_argv)
            elif not default_skills:
                cmd.append("--no-default-skills")
            env = dict(os.environ)
            if line == "kaggle":
                env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
            proc = self._runner(cmd, cwd=str(target["workdir"]), env=env, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {
                "ok": False,
                "errors": [f"host_preflight_exec_error: {str(exc)[:200]}"],
                "warnings": [],
                "purity_tag": None,
                "resolved_policy": None,
                "mounted_readonly_files": [],
                "opening_md_preview": None,
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        stdout_txt = (proc.stdout or "").strip()
        stderr_txt = (proc.stderr or "").strip()
        parsed: Optional[Dict[str, Any]] = None
        if stdout_txt:
            try:
                doc = json.loads(stdout_txt)
                if isinstance(doc, dict):
                    parsed = doc
            except ValueError:
                # Try extracting trailing JSON object if any preamble logged
                idx = stdout_txt.find("{")
                if idx != -1:
                    try:
                        doc = json.loads(stdout_txt[idx:])
                        if isinstance(doc, dict):
                            parsed = doc
                    except ValueError:
                        parsed = None
        if parsed is None:
            detail = (stderr_txt or stdout_txt or f"rc={proc.returncode}")[:240]
            return {
                "ok": False,
                "errors": [f"host_preflight_invalid_json (rc={proc.returncode}): {detail}"],
                "warnings": [],
                "purity_tag": None,
                "resolved_policy": None,
                "mounted_readonly_files": [],
                "opening_md_preview": None,
            }
        return _redact_secrets(parsed)

    def _build_wrapper_preflight(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]] = None,
        resolved: Dict[str, Any],
        launch_profile: Dict[str, Any],
        run_dir: Path,
        argv_real: Sequence[str] = (),
        argv_masked: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Explicit wrapper-contract preflight for specialized Darvin PPT/Word runners derived 100% from validated argv."""
        sp = launch_profile["startpoint"]
        rk = target["runner_kind"]
        errors: List[str] = []
        warnings: List[str] = []

        # Wrapper targets bundle fixed briefs/facts/dev packs and cannot guarantee greenfield_pure isolation.
        if sp["mode"] == "resume":
            purity_tag = "resume"
        else:
            purity_tag = "warm_carryover"

        lock_p = Path(target["lock_file"])
        if not lock_p.is_file():
            errors.append(f"gen2_thin.lock.json missing: {lock_p}")

        # Parse exact flag values from the validated wrapper argv_real so preview == execution 100%
        argv_list = list(argv_real)
        def _flag_val(flag: str) -> Optional[str]:
            for i, tok in enumerate(argv_list):
                if tok == flag and i + 1 < len(argv_list):
                    return argv_list[i + 1]
            return None

        has_enable_dr = "--enable-dr" in argv_list
        tree_arg = _flag_val("--tree")
        baseline_dir_arg = _flag_val("--baseline-dir")
        baseline_manifest_arg = _flag_val("--baseline-manifest")
        resume_from_dir = _flag_val("--resume-from-run-dir")
        image_arg = _flag_val("--image") or "gen2-dev:office"
        model_arg = _flag_val("--model") or str(resolved.get("model") or "")
        thinking_arg = _flag_val("--thinking") or str(resolved.get("thinking") or "")
        seconds_arg = _flag_val("--seconds") or str(resolved.get("seconds") or "")
        seal_arg = _flag_val("--seal-buffer") or str(resolved.get("seal_buffer") or "")
        ef_arg = _flag_val("--early-finish") or str(resolved.get("early_finish") or "")
        max_cost_arg = _flag_val("--max-cost-usd") or str(resolved.get("max_cost_usd") or "0")

        mounted: List[Dict[str, str]] = [
            {"container_path": "/inputs/gen2/OPENING.md", "host_path": "<wrapper-generated>", "kind": "opening"},
            {"container_path": "/inputs/gen2/DEV_BRIEF.md", "host_path": "<wrapper-generated>", "kind": "dev_brief"},
            {"container_path": "/inputs/gen2/models.json", "host_path": "<wrapper-generated>", "kind": "pi_config"},
            {"container_path": "/inputs/gen2/settings.json", "host_path": "<wrapper-generated>", "kind": "pi_config"},
            {"container_path": "/inputs/gen2/inbox", "host_path": "<run>/inbox", "kind": "inbox"},
        ]
        if rk == "darvin_ppt322_gen2":
            dev_host = str(target.get("dev_dir") or "/mnt/disk3/zengzhitao/darvin-rsi/20261204-ppt322-r21-r03/input/dev")
            mounted.append({"container_path": "/inputs/dev", "host_path": dev_host, "kind": "public_data"})
            mounted.append({"container_path": "/inputs/facts", "host_path": "<wrapper-staged-facts>", "kind": "historical_facts"})
            if tree_arg:
                mounted.append({"container_path": "/inputs/gen2/TREE.md", "host_path": tree_arg, "kind": "tree"})
            if baseline_dir_arg:
                mounted.append({"container_path": "/inputs/baseline", "host_path": baseline_dir_arg, "kind": "baseline"})
            if baseline_manifest_arg:
                mounted.append({"container_path": "/inputs/baseline/MANIFEST.json", "host_path": baseline_manifest_arg, "kind": "baseline_manifest"})
            if resume_from_dir:
                mounted.append({"container_path": "<continuation-source>", "host_path": resume_from_dir, "kind": "resume_source"})
        elif rk == "darvin_word_delivery_gen2":
            mounted.append({"container_path": "/inputs/dev", "host_path": "<word-delivery-dev-pack>", "kind": "public_data"})
            if has_enable_dr:
                mounted.append({"container_path": "/inputs/gen2/dr", "host_path": "<run>/dr", "kind": "deep_research"})

        opening_lines = [
            f"# {target['name']} (Wrapper Contract Preview)",
            "",
            f"- Runner: `{rk}` (`preflight_mode=wrapper_contract`, offline local judging, 0 online submissions)",
            f"- Startpoint: `{startpoint['label']}` (`purity_tag={purity_tag}`)",
            f"- Image: `{image_arg}` · Model: `{model_arg}` (`thinking={thinking_arg}`)",
            f"- Budget: `seconds={seconds_arg}`, `seal_buffer={seal_arg}`, `early_finish={ef_arg}`, `max_cost_usd={max_cost_arg}`",
            f"- Capabilities: L1 Search=`disabled`, L2 Egress=`disabled`, L3 Deep Research=`{'enabled' if has_enable_dr else 'disabled'}`",
            f"- Mounted readonly items: {', '.join(m['container_path'] for m in mounted)}",
            f"- Output dir: `{run_dir}`",
        ]
        resolved_policy = _redact_secrets(
            {
                "schema_version": "wrapper-contract/v1",
                "preflight_mode": "wrapper_contract",
                "line": "darvin",
                "runner_kind": rk,
                "purity_tag": purity_tag,
                "argv_masked": list(argv_masked),
                "mounted_readonly_files": mounted,
                "startpoint": sp,
                "resources": launch_profile["resources"],
                "timing_budget": launch_profile["timing_budget"],
                "model_routing": launch_profile["model_routing"],
                "network_research": {
                    **launch_profile["network_research"],
                    "l3_dr": {
                        **launch_profile["network_research"]["l3_dr"],
                        "enabled": has_enable_dr,
                        "effective_enabled": has_enable_dr,
                    },
                },
                "submission": launch_profile["submission"],
                "post_run": launch_profile["post_run"],
            }
        )
        return {
            "ok": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "schema_version": "wrapper-contract/v1",
            "line": "darvin",
            "purity_tag": purity_tag,
            "resolved_policy": resolved_policy,
            "mounted_readonly_files": mounted,
            "opening_md_preview": "\n".join(opening_lines) + "\n",
        }

    def _build_post_run_hook_script(
        self,
        *,
        run_id: str,
        run_dir: Path,
        meta_dir: Path,
        attempt_id: str,
        unit_name: str,
        line: str,
        target_id: str,
        target_name: str,
        post_run: Dict[str, Any],
        tree_path: Optional[str],
        tree_writeback_reserved: bool = False,
        python_path: str,
        target_slug: str = "",
    ) -> str:
        """Generate a fault-tolerant systemd ExecStopPost hook running Item #114 Scheme A `trajectory-ops u-local`."""
        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        slug_tok = target_slug or (target_id.split(":", 1)[-1] if ":" in target_id else target_id)
        cfg = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "meta_dir": str(meta_dir),
            "attempt_id": attempt_id,
            "unit_name": unit_name,
            "line": line,
            "target_id": target_id,
            "target_slug": slug_tok,
            "target_name": target_name,
            "competition_tokens": self._competition_tokens(slug_tok),
            "output_root": str(output_root),
            "state_root": str(self.gen2_state_dir),
            "alerts_path": str(self.alerts_path) if self.alerts_path is not None else "",
            "trajectory_ops_dir": str(self.trajectory_ops_dir),
            "python_path": python_path,
            "tree_path": tree_path,
            "tree_writeback_reserved": bool(tree_writeback_reserved),
            "auto_u_local": bool(post_run.get("auto_u_local", False)),
            "update_tree_if_uncontested": bool(post_run.get("update_tree_if_uncontested", False)) and bool(tree_writeback_reserved),
            "notify_on_complete": bool(post_run.get("notify_on_complete", True)),
        }
        cfg_json = json.dumps(cfg, ensure_ascii=False, indent=2)
        return f'''#!/usr/bin/env python3
"""Controlled systemd ExecStopPost hook: Item #114 Scheme A `trajectory-ops u-local` + completion alert.

Never alters main process exit status, never blocks cleanup, and NEVER triggers any online submission.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

CFG = json.loads({cfg_json!r})


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{{os.getpid()}}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{{os.getpid()}}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _append_alert(alerts_path: Path, event: dict) -> None:
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = alerts_path.parent / f".{{alerts_path.name}}.lock"
    lfd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            fd = os.open(str(alerts_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\\n")
                fh.flush()
        finally:
            fcntl.flock(lfd, fcntl.LOCK_UN)
    finally:
        os.close(lfd)


def _find_latest_prior_u_local(output_root: Path, current_run_dir: Path, current_run_id: str, tokens: list) -> Path | None:
    if not output_root.is_dir():
        return None
    cur_res = current_run_dir.resolve()
    toks = [str(t).lower() for t in (tokens or []) if str(t).strip()]
    candidates = []
    for rep in output_root.glob("*/u-local/U_REPORT.json"):
        try:
            if rep.is_symlink() or rep.parent.is_symlink() or rep.parent.parent.is_symlink():
                continue
            cand_dir = rep.parent.resolve()
            cand_run = rep.parent.parent.resolve()
            if cand_run == cur_res or cand_run.name == current_run_id:
                continue
            doc = json.loads(rep.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                continue
            if doc.get("lane") != "live" or doc.get("status") not in ("ok", "degraded"):
                continue
            if toks:
                hay = f"{{cand_run.name}} {{doc.get('run_id', '')}} {{doc.get('task', '')}}".lower()
                if not any(tok in hay for tok in toks):
                    continue
            candidates.append((rep.stat().st_mtime, cand_dir))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _pick_py311_interpreter(preferred: str) -> str:
    for cand in (preferred, "/home/zengzhitao/miniconda3/bin/python3", shutil.which("python3") or ""):
        if cand and Path(cand).is_file():
            return cand
    return sys.executable


def main() -> int:
    try:
        svc_result = os.environ.get("SERVICE_RESULT", "")
        exit_code = os.environ.get("EXIT_CODE", "")
        exit_status = os.environ.get("EXIT_STATUS", "")
        run_dir = Path(CFG["run_dir"])
        meta_dir = Path(CFG["meta_dir"])
        priv_run_json = Path(CFG["state_root"]) / CFG["run_id"] / "RUN.json"
        phase = "unknown"
        writer_exited_at = None
        if priv_run_json.is_file():
            try:
                rdoc = json.loads(priv_run_json.read_text(encoding="utf-8"))
                phase = str(rdoc.get("phase") or "unknown")
                writer_exited_at = rdoc.get("writer_exited_at")
            except Exception:
                pass

        # Strict positive classification: completed requires ExecMainStatus == 0 AND existing non-symlink RUN.json with phase == "sealed" AND writer_exited_at!
        exit_ok = (svc_result == "success" and exit_status in ("", "0") and exit_code in ("", "exited"))
        run_json_valid = bool(priv_run_json.is_file() and not priv_run_json.is_symlink())
        verified_sealed = bool(run_json_valid and phase == "sealed" and bool(writer_exited_at))
        if exit_ok and verified_sealed:
            status = "completed"
        elif exit_code == "killed" or exit_status in ("15", "SIGTERM", "143"):
            status = "stopped"
        else:
            status = "failed"

        u_local_info = {{
            "attempted": False,
            "engine": "trajectory_ops_scheme_a",
            "status": "skipped",
            "u_local_dir": None,
            "dev_brief_next_path": None,
            "published_brief_path": None,
            "prior_u_local_dir": None,
            "tree_next_path": None,
            "tree_apply_status": "skipped",
        }}
        if status == "completed" and CFG.get("auto_u_local") and run_dir.is_dir():
            tops_dir = Path(CFG["trajectory_ops_dir"])
            py_bin = _pick_py311_interpreter(str(CFG.get("python_path") or ""))
            if (tops_dir / "trajectory_ops" / "cli.py").is_file() and Path(py_bin).is_file():
                u_local_info["attempted"] = True
                # Exclusive per-invocation staging dir in sibling meta_dir (never overlaps run_dir or concurrent invocations!)
                stage_out = meta_dir / f"u-local-stage-{{os.getpid()}}-{{uuid.uuid4().hex[:8]}}"
                pub_dir = run_dir / "u-local"
                pub_brief = run_dir / "DEV_BRIEF_NEXT.md"
                pub_lock_file = run_dir / ".u-local.publish.lock"

                def _clear_published_briefs() -> None:
                    for stale in (pub_dir / "DEV_BRIEF_NEXT.md", pub_brief):
                        if stale.exists() or stale.is_symlink():
                            try:
                                stale.unlink()
                            except OSError:
                                pass

                output_root = Path(CFG["output_root"])
                prior_dir = _find_latest_prior_u_local(
                    output_root,
                    run_dir,
                    str(CFG["run_id"]),
                    list(CFG.get("competition_tokens") or ()),
                )
                cmd = [
                    str(py_bin),
                    "-B",
                    "-m",
                    "trajectory_ops.cli",
                    "u-local",
                    "--run-id",
                    str(CFG["run_id"]),
                    "--output-dir",
                    str(stage_out),
                    "--state-root",
                    str(CFG["state_root"]),
                    "--lane",
                    "live",
                    "--tech-memory-mode",
                    "deterministic",
                ]
                if prior_dir is not None:
                    cmd.extend(["--prior-u-local-dir", str(prior_dir), "--allowed-prior-root", str(output_root.resolve())])
                    u_local_info["prior_u_local_dir"] = str(prior_dir)

                env = dict(os.environ)
                existing_pp = env.get("PYTHONPATH") or ""
                env["PYTHONPATH"] = f"{{tops_dir}}:{{existing_pp}}" if existing_pp else str(tops_dir)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(tops_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180,
                        check=False,
                        shell=False,
                    )
                    report_file = stage_out / "U_REPORT.json"
                    stage_brief = stage_out / "DEV_BRIEF_NEXT.md"
                    report_doc = None
                    if report_file.is_file() and not report_file.is_symlink():
                        try:
                            report_doc = json.loads(report_file.read_text(encoding="utf-8"))
                        except Exception:
                            report_doc = None
                    brief_nonempty = bool(
                        stage_brief.is_file()
                        and not stage_brief.is_symlink()
                        and stage_brief.stat().st_size > 0
                    )
                    report_matches_run = bool(
                        isinstance(report_doc, dict)
                        and report_doc.get("status") in ("ok", "degraded")
                        and (not report_doc.get("run_id") or str(report_doc.get("run_id")) == str(CFG["run_id"]))
                    )
                    # Hold exclusive publish/read lock around atomic publish OR failure cleanup
                    lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                    try:
                        fcntl.flock(lfd, fcntl.LOCK_EX)
                        if proc.returncode == 0 and report_matches_run and brief_nonempty:
                            # Write strict identity metadata into staged dir before atomic swap
                            pub_meta = {{
                                "schema": "u-local-publish-meta-v1",
                                "run_id": CFG["run_id"],
                                "line": CFG["line"],
                                "target_id": CFG["target_id"],
                                "target_slug": CFG["target_slug"],
                                "competition": CFG["target_slug"],
                                "published_at": round(time.time(), 3),
                            }}
                            _atomic_write(stage_out / "PUBLISH_META.json", pub_meta)
                            tmp_pub = run_dir / f".u-local.tmp.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            old_pub = run_dir / f".u-local.old.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            if tmp_pub.exists():
                                shutil.rmtree(tmp_pub, ignore_errors=True)
                            shutil.copytree(stage_out, tmp_pub, symlinks=False)
                            if pub_dir.exists():
                                os.replace(pub_dir, old_pub)
                            try:
                                os.replace(tmp_pub, pub_dir)
                            except Exception:
                                if old_pub.exists() and not pub_dir.exists():
                                    os.replace(old_pub, pub_dir)
                                raise
                            finally:
                                if old_pub.exists():
                                    shutil.rmtree(old_pub, ignore_errors=True)
                            _atomic_copy_file(pub_dir / "DEV_BRIEF_NEXT.md", pub_brief)

                            u_local_info["status"] = str(report_doc.get("status"))
                            u_local_info["u_local_dir"] = str(pub_dir)
                            u_local_info["dev_brief_next_path"] = str(pub_dir / "DEV_BRIEF_NEXT.md")
                            u_local_info["published_brief_path"] = str(pub_brief)
                            tree_next = pub_dir / "TREE_NEXT.md"
                            if tree_next.is_file():
                                u_local_info["tree_next_path"] = str(tree_next)

                            # Scheme A trajectory-ops emits TREE_NEXT.md without mutating legacy TREE.md directly;
                            # when uncontested writeback is reserved, record structured handoff without concurrent double-write!
                            if CFG.get("update_tree_if_uncontested") and CFG.get("tree_writeback_reserved"):
                                handoff = {{
                                    "schema": "scheme-a-tree-next-handoff-v1",
                                    "run_id": CFG["run_id"],
                                    "line": CFG["line"],
                                    "target_id": CFG["target_id"],
                                    "legacy_tree_path": CFG.get("tree_path"),
                                    "tree_next_path": str(tree_next) if tree_next.is_file() else None,
                                    "t0_promotion_path": str(pub_dir / "T0_PROMOTION.json") if (pub_dir / "T0_PROMOTION.json").is_file() else None,
                                    "u_report_path": str(pub_dir / "U_REPORT.json"),
                                    "note": "Scheme A trajectory-ops preserves legacy TREE.md read-only and stages verified TREE_NEXT.md.",
                                    "recorded_at": round(time.time(), 3),
                                }}
                                _atomic_write(meta_dir / "tree_next_handoff.json", handoff)
                                u_local_info["tree_apply_status"] = "tree_next_staged_readonly"
                        else:
                            # Failure branch: NEVER leave or expose any stale/old brief!
                            _clear_published_briefs()
                            blocked_reason = report_doc.get("blocked_reason") if isinstance(report_doc, dict) else None
                            u_local_info["status"] = f"blocked:{{blocked_reason}}" if blocked_reason else f"rc={{proc.returncode}}"
                    finally:
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                        os.close(lfd)
                except Exception as exc:
                    try:
                        lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_EX)
                            _clear_published_briefs()
                        finally:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                            os.close(lfd)
                    except OSError:
                        pass
                    u_local_info["status"] = f"error:{{type(exc).__name__}}"
                finally:
                    shutil.rmtree(stage_out, ignore_errors=True)

        if CFG.get("notify_on_complete"):
            event = {{
                "event_id": f"evt-{{uuid.uuid4().hex[:10]}}",
                "run_id": CFG["run_id"],
                "line": CFG["line"],
                "target_id": CFG["target_id"],
                "target_name": CFG["target_name"],
                "attempt_id": CFG["attempt_id"],
                "unit_name": CFG["unit_name"],
                "status": status,
                "phase": phase,
                "service_result": svc_result,
                "exit_code": exit_code,
                "exit_status": exit_status,
                "u_local": u_local_info,
                "created_at": round(time.time(), 3),
                "read": False,
            }}
            _atomic_write(meta_dir / "completion_event.json", event)
            if CFG.get("alerts_path"):
                _append_alert(Path(CFG["alerts_path"]), event)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    @staticmethod
    def _compute_inactive_param_keys(
        target: Dict[str, Any],
        resolved: Dict[str, Any],
        startpoint: Dict[str, Any],
    ) -> set[str]:
        """Identify supported keys that do not take effect under current selections so confirm table stays 100% truthful."""
        inactive: set[str] = set()
        line = target["line"]
        rk = target["runner_kind"]
        if resolved.get("start_mode") != "resume":
            inactive.add("resume_run_id")
        if resolved.get("gpu_enabled") is False:
            inactive.update({"gpus", "gpu_indices", "min_free_gib"})
        if not resolved.get("subagent_enabled", True):
            inactive.update({"subagent_model", "subagent_upstream", "subagent_gateway_profile", "subagent_thinking", "subagent_max_cost_usd"})
        elif line == "kaggle" and resolved.get("subagent_upstream") != "gateway":
            inactive.update({"subagent_gateway_profile", "subagent_max_cost_usd"})
        if resolved.get("auth_mode") == "subscription":
            if line == "kaggle" and resolved.get("quota_policy") != "fallback_gateway":
                inactive.add("gateway_profile")
            if line == "darvin":
                inactive.update({"gateway_profile", "max_cost_usd"})
        elif line == "kaggle":
            inactive.update({"quota_policy", "quota_limit"})
        if not resolved.get("l1_search_enabled", False):
            inactive.update({"l1_max_calls_per_run", "search_profile"})
        if not resolved.get("l2_egress_enabled", False):
            inactive.update({"l2_allow_public", "l2_proxy_url", "l2_allowed_domains"})
        elif resolved.get("l2_allow_public", False):
            inactive.add("l2_allowed_domains")
        if not resolved.get("enable_dr", False) or int(resolved.get("dr_max_per_run", 0)) == 0:
            inactive.update({"dr_default_provider", "dr_max_per_day", "dr_timeout", "dr_min_remaining"})
        if not resolved.get("alt_worker_enabled", False):
            inactive.add("alt_worker_max_calls")
        if line == "kaggle":
            if not resolved.get("enable_platform", False):
                inactive.update({"submission_accounts", "allow_main_account_explicit_ack"})
            else:
                accts = resolved.get("submission_accounts") or []
                if _KAGGLE_MAIN_ACCOUNT not in accts:
                    inactive.add("allow_main_account_explicit_ack")
        if rk == "darvin_word_delivery_gen2":
            inactive.update({"auth_mode", "worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib"})
        return inactive

    def _build_command_and_checks(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        profile_path: Optional[Path] = None,
        machines: Sequence[Dict[str, Any]],
        cockpit_available: bool,
        gen2_runs: Sequence[Dict[str, Any]],
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
        checks: List[Dict[str, Any]] = []
        fingerprints: List[Dict[str, Any]] = []

        def track_fp(p: Optional[Path]) -> None:
            if p is None:
                return
            fp = _file_fingerprint(p)
            if fp is not None:
                fingerprints.append(fp)

        line = target["line"]
        rk = target["runner_kind"]
        py_path = Path(target["python_path"])
        # On Kaggle resume with frozen snapshot, reuse original frozen snapshot script!
        if (
            line == "kaggle"
            and resolved.get("start_mode") == "resume"
            and resume_target is not None
            and resume_target.get("snapshot_script")
        ):
            script_path = Path(str(resume_target["snapshot_script"]))
        else:
            script_path = Path(target["script_path"])

        # 1. Python >= 3.12 real venv check
        py_probe = self._probe_python(py_path)
        checks.append(
            {
                "id": "venv_python",
                "label": "Python 3.12+ 真实 venv 解释器",
                "status": "pass" if py_probe["ok"] else "fail",
                "detail": (
                    f"{py_path} (Python {py_probe['version']}, venv=OK, file_digest=OK)"
                    if py_probe["ok"]
                    else f"{py_path} 不满足要求 ({py_probe.get('error') or 'unknown'})"
                ),
            }
        )

        # 2. systemd --user D-Bus reachability check
        sd_health = self._probe_systemd_user()
        checks.append(
            {
                "id": "systemd_user_dbus",
                "label": "systemd --user D-Bus 可达性",
                "status": "pass" if sd_health.get("ok") else "fail",
                "detail": (
                    f"systemd --user 状态: {sd_health.get('state')}"
                    if sd_health.get("ok")
                    else f"systemd --user 不可用 ({sd_health.get('error') or sd_health.get('state')})"
                ),
            }
        )

        # 3. Runner script check
        checks.append(
            {
                "id": "runner_script",
                "label": "启动器脚本就绪",
                "status": "pass" if script_path.is_file() else "fail",
                "detail": str(script_path) if script_path.is_file() else f"缺失启动脚本: {script_path}",
            }
        )
        track_fp(script_path)

        # 4. Time window & resource consistency (shm_gib <= memory_gib)
        seconds = int(resolved.get("seconds", 3600))
        seal_buffer = int(resolved.get("seal_buffer", 300))
        if seconds <= seal_buffer + 60:
            checks.append(
                {
                    "id": "time_window",
                    "label": "时间窗口合法性",
                    "status": "fail",
                    "detail": f"运行时长 ({seconds}s) 必须大于封存缓冲 ({seal_buffer}s) 至少 60s。",
                }
            )
        else:
            checks.append(
                {
                    "id": "time_window",
                    "label": "时间窗口合法性",
                    "status": "pass",
                    "detail": f"总时长 {seconds}s（{seconds / 3600:.2f}h），封存缓冲 {seal_buffer}s。",
                }
            )

        mem_gib = int(resolved.get("memory_gib", 16))
        shm_gib = int(resolved.get("shm_gib", 4))
        if shm_gib > mem_gib:
            checks.append(
                {
                    "id": "shm_vs_memory",
                    "label": "共享内存 /dev/shm 与容器内存匹配",
                    "status": "fail",
                    "detail": f"共享内存 shm_gib ({shm_gib} GiB) 不能大于容器内存 memory_gib ({mem_gib} GiB)。",
                }
            )

        if line == "kaggle" and seconds >= 1800 and resolved.get("frozen_snapshot") == "off":
            checks.append(
                {
                    "id": "frozen_snapshot_long_run",
                    "label": "长跑代码冻结快照提醒",
                    "status": "warn",
                    "detail": f"运行时长 {seconds}s ≥ 1800s 但已关闭 --frozen-snapshot，建议改为 auto 或 on。",
                }
            )

        # 5. GPU & machine check via Cockpit 4016
        self._append_gpu_checks(
            checks,
            target=target,
            startpoint=startpoint,
            resolved=resolved,
            machines=machines,
            cockpit_available=cockpit_available,
        )

        # 6. Deep Research health + real web-research CLI executable check
        dr_active = bool(resolved.get("enable_dr")) and int(resolved.get("dr_max_per_run", 0)) > 0
        if dr_active:
            cli_ok = self.web_research_bin.is_file() and os.access(self.web_research_bin, os.X_OK)
            if not cli_ok:
                checks.append(
                    {
                        "id": "dr_cli_binary",
                        "label": "Deep Research CLI 可执行文件",
                        "status": "warn",
                        "detail": f"已开启 Deep Research，但宿主机缺失可执行 CLI：{self.web_research_bin}（运行时失败自动降级不阻塞主跑轮）",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "dr_cli_binary",
                        "label": "Deep Research CLI 可执行文件",
                        "status": "pass",
                        "detail": f"{self.web_research_bin} 可执行",
                    }
                )
            dr = self._dr_health_fetcher(self.dr_health_url, 2.0)
            if dr.get("ok"):
                usage = dr.get("daily_usage") or {}
                cg = usage.get("chatgpt") or {}
                gm = usage.get("gemini") or {}
                detail = f"18795 网关在线 (ChatGPT {cg.get('used', '?')}/{cg.get('limit', '?')}, Gemini {gm.get('used', '?')}/{gm.get('limit', '?')})"
                checks.append({"id": "deep_research_health", "label": "Deep Research 网关 (18795)", "status": "pass", "detail": detail})
            else:
                checks.append(
                    {
                        "id": "deep_research_health",
                        "label": "Deep Research 网关 (18795)",
                        "status": "warn",
                        "detail": f"已开启 Deep Research，但 {self.dr_health_url} 不可达 ({dr.get('error') or 'offline'})。",
                    }
                )

        # 7. Output dir collision check (duplicate active run & TREE anti-dual-write handled in _resolve_plan)
        if resolved.get("start_mode") != "resume" and run_dir.exists():
            checks.append(
                {
                    "id": "output_dir_conflict",
                    "label": "输出目录冲突检查",
                    "status": "fail",
                    "detail": f"目标输出目录已存在：{run_dir}。",
                }
            )
        else:
            mode_note = (
                "原地续跑目录"
                if (resolved.get("start_mode") == "resume" and line == "kaggle")
                else ("新建延续目录 (New Continuation)" if resolved.get("start_mode") == "resume" else "规范新目录")
            )
            checks.append(
                {
                    "id": "output_dir_conflict",
                    "label": "输出目录路径检查",
                    "status": "pass",
                    "detail": f"{mode_note}就绪：{run_dir}",
                }
            )

        # 8. Build line-specific argv & checks
        argv_real: List[str] = [str(py_path), "-B", str(script_path)]
        argv_masked: List[str] = [str(py_path), "-B", str(script_path)]

        def add_pair(flag: str, val: str, masked_val: Optional[str] = None) -> None:
            argv_real.extend([flag, val])
            argv_masked.extend([flag, val if masked_val is None else masked_val])

        def add_flag(flag: str) -> None:
            argv_real.append(flag)
            argv_masked.append(flag)

        if rk == "kaggle_gen2_run":
            self._assemble_kaggle_argv(
                target=target,
                startpoint=startpoint,
                brief_obj=brief_obj,
                resolved=resolved,
                env_profiles=env_profiles,
                run_dir=run_dir,
                add_pair=add_pair,
                add_flag=add_flag,
                checks=checks,
                track_fp=track_fp,
            )
        elif rk == "darvin_gen2_local":
            self._assemble_darvin_local_argv(
                target=target,
                resolved=resolved,
                env_profiles=env_profiles,
                run_id=run_id,
                run_dir=run_dir,
                add_pair=add_pair,
                add_flag=add_flag,
                checks=checks,
                track_fp=track_fp,
            )
        elif rk == "darvin_ppt322_gen2":
            self._assemble_darvin_ppt_argv(
                target=target,
                startpoint=startpoint,
                resume_target=resume_target,
                resolved=resolved,
                env_profiles=env_profiles,
                run_id=run_id,
                run_dir=run_dir,
                add_pair=add_pair,
                add_flag=add_flag,
                checks=checks,
                track_fp=track_fp,
            )
        elif rk == "darvin_word_delivery_gen2":
            self._assemble_darvin_word_argv(
                target=target,
                resolved=resolved,
                env_profiles=env_profiles,
                run_id=run_id,
                run_dir=run_dir,
                add_pair=add_pair,
                add_flag=add_flag,
                checks=checks,
                track_fp=track_fp,
            )

        # Unified Host `--profile <launch_profile.json>` launch contract for ALL Kaggle & Darvin v0.1.2 runners
        # (automatically skipped when resuming a legacy frozen snapshot script that predates `--profile`)
        if (
            bool((target.get("capabilities") or {}).get("supports_host_profile"))
            and profile_path is not None
            and self._script_supports_profile_flag(script_path)
        ):
            prof_argv = [str(py_path), "-B", str(script_path), "--profile", str(profile_path)]
            prof_argv.extend(
                self._build_profile_extra_argv(
                    target=target,
                    startpoint=startpoint,
                    resume_target=resume_target,
                    resolved=resolved,
                )
            )
            argv_real = list(prof_argv)
            argv_masked = list(prof_argv)

        return argv_real, argv_masked, checks, fingerprints

    def _append_gpu_checks(
        self,
        checks: List[Dict[str, Any]],
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resolved: Dict[str, Any],
        machines: Sequence[Dict[str, Any]],
        cockpit_available: bool,
    ) -> None:
        caps = target.get("capabilities") or {}
        gpu_policy = caps.get("gpu_policy", "optional")
        if gpu_policy == "disabled":
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": "算力模式 (固定 CPU)",
                    "status": "pass",
                    "detail": f"目标 {target['slug']} 固定运行于 {caps.get('fixed_worker', 'gpu16')} CPU 模式（不占用 GPU）。",
                }
            )
            return

        gpu_enabled = bool(resolved.get("gpu_enabled", gpu_policy == "required"))
        worker = str(resolved.get("worker") or target["defaults"].get("worker") or "auto").lower()
        gpu_indices_raw = str(resolved.get("gpu_indices") or "").strip()
        contract_min_free = float(startpoint.get("min_free_gib") or caps.get("min_free_gib_floor") or 16.0)
        min_free_gib = float(resolved.get("min_free_gib") or contract_min_free)
        gpus_needed = int(resolved.get("gpus") or 1)

        if not gpu_enabled:
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": "算力模式 (CPU)",
                    "status": "pass",
                    "detail": f"节点 {worker} · CPU 模式（不占用 GPU）。",
                }
            )
            return

        if target["line"] == "kaggle" and min_free_gib < contract_min_free:
            checks.append(
                {
                    "id": "gpu_min_free_contract",
                    "label": "显存门槛与契约一致性",
                    "status": "fail",
                    "detail": f"所选最低显存门槛 ({min_free_gib:.0f} GiB) 低于所选契约要求 ({contract_min_free:.0f} GiB)。",
                }
            )

        if gpu_indices_raw and worker == "auto":
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": "显卡编号与节点匹配",
                    "status": "fail",
                    "detail": f"已指定卡号 ({gpu_indices_raw})，必须同时选定具体目标节点，不能为 auto。",
                }
            )
            return

        idx_list = [int(x) for x in gpu_indices_raw.split(",") if x.strip()] if gpu_indices_raw else []
        if idx_list and "gpus" in resolved and len(idx_list) != gpus_needed:
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": "显卡数量匹配",
                    "status": "fail",
                    "detail": f"指定卡号数量 ({len(idx_list)}) 与 --gpus ({gpus_needed}) 不一致。",
                }
            )
            return

        if not cockpit_available or not machines:
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": "目标机显存体检 (4016)",
                    "status": "warn",
                    "detail": "Cockpit 4016 暂不可达，无法实时校验显存余量。",
                }
            )
            return

        def norm_host(m: Dict[str, Any]) -> str:
            mid = str(m.get("machine_id") or "").lower()
            name = str(m.get("name") or "").lower()
            if mid == "local" or name == "gpu16":
                return "gpu16"
            return name or mid

        by_host = {norm_host(m): m for m in machines if isinstance(m, dict)}

        if worker == "auto":
            eligible_hosts = []
            for h, m in by_host.items():
                if str(m.get("status") or "").lower() != "online":
                    continue
                free_cards = [
                    g
                    for g in (m.get("gpus") or [])
                    if ((float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0) >= min_free_gib
                ]
                if len(free_cards) >= gpus_needed:
                    eligible_hosts.append(f"{h}({len(free_cards)}卡空闲)")
            if eligible_hosts:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": "集群显存余量 (auto)",
                        "status": "pass",
                        "detail": f"满足 ≥{min_free_gib:.0f} GiB × {gpus_needed}：{', '.join(eligible_hosts)}。",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": "集群显存余量 (auto)",
                        "status": "warn",
                        "detail": f"当前无节点满足 ≥{min_free_gib:.0f} GiB × {gpus_needed} 空闲显存，启动可能排队或选卡失败。",
                    }
                )
            return

        m = by_host.get(worker)
        if not m or str(m.get("status") or "").lower() != "online":
            checks.append(
                {
                    "id": "gpu_capacity",
                    "label": f"目标节点 {worker} 在线状态",
                    "status": "warn",
                    "detail": f"Cockpit 4016 未发现 {worker} 在线。",
                }
            )
            return

        gpus = [g for g in (m.get("gpus") or []) if isinstance(g, dict)]
        by_idx = {int(g.get("index", pos)): g for pos, g in enumerate(gpus)}
        if idx_list:
            missing = [i for i in idx_list if i not in by_idx]
            if missing:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": f"{worker} 卡号存在性",
                        "status": "fail",
                        "detail": f"{worker} 不存在卡号 {missing}（共 {len(gpus)} 张卡）。",
                    }
                )
                return
            tight = []
            ok_cards = []
            for i in idx_list:
                g = by_idx[i]
                free_gb = (float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0
                if free_gb < min_free_gib:
                    tight.append(f"#{i}(仅剩 {free_gb:.1f} GiB)")
                else:
                    ok_cards.append(f"#{i}(剩 {free_gb:.1f} GiB)")
            if tight:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": f"{worker} 指定显卡显存",
                        "status": "warn",
                        "detail": f"显存低于门槛 {min_free_gib:.0f} GiB：{', '.join(tight)}。",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": f"{worker} 指定显卡显存",
                        "status": "pass",
                        "detail": f"显存充足：{', '.join(ok_cards)}。",
                    }
                )
        else:
            free_cards = [
                g
                for g in gpus
                if ((float(g.get("memory_total_mb") or 0) - float(g.get("memory_used_mb") or 0)) / 1024.0) >= min_free_gib
            ]
            if len(free_cards) >= gpus_needed:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": f"{worker} 显存余量",
                        "status": "pass",
                        "detail": f"{worker} 有 {len(free_cards)}/{len(gpus)} 张卡满足 ≥{min_free_gib:.0f} GiB。",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "gpu_capacity",
                        "label": f"{worker} 显存余量",
                        "status": "warn",
                        "detail": f"{worker} 仅 {len(free_cards)} 张卡满足 ≥{min_free_gib:.0f} GiB（需 {gpus_needed} 张）。",
                    }
                )

    def _assemble_kaggle_argv(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        brief_obj: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_dir: Path,
        add_pair: Callable[[str, str, Optional[str]], None],
        add_flag: Callable[[str], None],
        checks: List[Dict[str, Any]],
        track_fp: Callable[[Optional[Path]], None],
    ) -> None:
        task_dir = Path(startpoint["task_dir"])
        contract_p = _safe_resolve_under(Path(startpoint["contract_path"]), [task_dir], expect="file")
        plat_p = _safe_resolve_under(Path(startpoint["platform_config_path"]), [task_dir], expect="file")
        rules_p = _safe_resolve_under(Path(startpoint["rules_path"]), [task_dir], expect="file")

        missing_files = [
            name
            for name, p in (("kaggle_contract.json", contract_p), ("platform_config.json", plat_p), ("rules.md", rules_p))
            if p is None
        ]
        checks.append(
            {
                "id": "contract_and_files",
                "label": "Kaggle 契约与规则文件",
                "status": "pass" if not missing_files else "fail",
                "detail": (
                    f"契约 {task_dir.name} 完整就绪"
                    if not missing_files
                    else f"缺失或越界文件: {', '.join(missing_files)}"
                ),
            }
        )
        track_fp(contract_p)
        track_fp(plat_p)
        track_fp(rules_p)

        contract_doc = _read_json_safe(contract_p) if contract_p else {}
        contract_doc = contract_doc or {}
        plat_doc = _read_json_safe(plat_p) if plat_p else {}
        plat_doc = plat_doc or {}

        # Main account (`zhitaoz`) explicit ack gate (fail-closed unless explicitly acknowledged!)
        sub_accts = [str(a).strip().lower() for a in (resolved.get("submission_accounts") or ()) if str(a).strip()]
        touches_main = _KAGGLE_MAIN_ACCOUNT in sub_accts
        main_ack = bool(resolved.get("allow_main_account_explicit_ack", False))
        if resolved.get("enable_platform") and touches_main and not main_ack:
            checks.append(
                {
                    "id": "main_account_guard",
                    "label": "Kaggle 主号 zhitaoz 强确认门禁",
                    "status": "fail",
                    "detail": f"本次发车包含主号 {_KAGGLE_MAIN_ACCOUNT}，必须通过高警示红框勾选确认声明并输入 {_KAGGLE_MAIN_ACCOUNT} 才允许放行（fail-closed）。",
                }
            )
        elif resolved.get("enable_platform") and touches_main and main_ack:
            checks.append(
                {
                    "id": "main_account_guard",
                    "label": "Kaggle 主号 zhitaoz 强确认门禁",
                    "status": "warn",
                    "detail": f"已通过主号 {_KAGGLE_MAIN_ACCOUNT} 显式确认门禁（有序账号列表：{', '.join(sub_accts)}），发车时仍须再次确认。",
                }
            )
        else:
            checks.append(
                {
                    "id": "main_account_guard",
                    "label": "Kaggle 提交账号安全校验",
                    "status": "pass",
                    "detail": (
                        f"已开启测试小号有序切号提交 ({', '.join(sub_accts)})，主号 {_KAGGLE_MAIN_ACCOUNT} 未参与。"
                        if (resolved.get("enable_platform") and sub_accts)
                        else f"线上自动提交关闭，主号 {_KAGGLE_MAIN_ACCOUNT} 安全锁定。"
                    ),
                }
            )

        # Contract model parity check
        contract_model = str(contract_doc.get("model") or "").strip()
        if contract_model and resolved.get("model") and resolved["model"] != contract_model:
            checks.append(
                {
                    "id": "contract_model_parity",
                    "label": "契约模型一致性",
                    "status": "fail",
                    "detail": f"所选主控模型 ({resolved['model']}) 与冻结契约模型 ({contract_model}) 不一致，gen2_run.py 会拒绝启动。",
                }
            )

        # Contract auth_mode lock check
        contract_auth_mode = str(contract_doc.get("auth_mode") or "subscription").strip()
        auth_mode = str(resolved.get("auth_mode") or contract_auth_mode)
        if contract_auth_mode and auth_mode != contract_auth_mode:
            checks.append(
                {
                    "id": "contract_auth_mode_lock",
                    "label": "契约鉴权路由锁定校验",
                    "status": "fail",
                    "detail": f"所选鉴权路由 ({auth_mode}) 与所选契约锁定路由 ({contract_auth_mode}) 不一致。",
                }
            )

        # Contract deadline check (locked to selected contract's submission_deadline)
        contract_deadline_utc = str(contract_doc.get("submission_deadline") or "").strip() or None
        dl_epoch = _parse_iso_utc(contract_deadline_utc)
        now = self._clock()
        if dl_epoch is not None:
            if now >= dl_epoch:
                checks.append(
                    {
                        "id": "competition_deadline",
                        "label": "赛题截榜期限校验",
                        "status": "fail",
                        "detail": f"契约截榜时间 ({contract_deadline_utc}) 已过，禁止发起新轮。",
                    }
                )
            elif now + int(resolved.get("seconds", 21600)) > dl_epoch:
                checks.append(
                    {
                        "id": "competition_deadline",
                        "label": "赛题截榜期限校验",
                        "status": "warn",
                        "detail": f"所选时长将超过截榜时间 {contract_deadline_utc}，gen2_run.py 会自动按截榜时间截断窗口。",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "competition_deadline",
                        "label": "赛题截榜期限校验",
                        "status": "pass",
                        "detail": f"已锁定契约截榜时间 {contract_deadline_utc}。",
                    }
                )

        add_pair("--task", "kaggle")
        add_pair("--mode", "live")
        add_pair("--state-root", str(self.gen2_state_dir))
        add_pair("--worker", str(resolved["worker"]))
        add_flag("--gpu")
        gpus = int(resolved.get("gpus") or 1)
        add_pair("--gpus", str(gpus))
        idx_raw = str(resolved.get("gpu_indices") or "").strip()
        if idx_raw:
            if "," in idx_raw:
                add_pair("--gpu-indices", idx_raw)
            else:
                add_pair("--gpu-index", idx_raw)
        add_pair("--min-free-gib", str(resolved.get("min_free_gib", startpoint.get("min_free_gib", 16))))

        img_prof = str(resolved.get("image_profile") or "full")
        receipts = target.get("image_receipts") or {}
        receipt = receipts.get(img_prof)
        add_pair("--image-profile", img_prof)
        if receipt and receipt.get("receipt_path") and Path(receipt["receipt_path"]).is_file():
            add_pair("--image-manifest", str(receipt["receipt_path"]))
            track_fp(Path(receipt["receipt_path"]))
        else:
            checks.append(
                {
                    "id": "image_receipt",
                    "label": "容器镜像回执校验",
                    "status": "fail",
                    "detail": f"缺少镜像档位 {img_prof} 的本地构建回执 JSON。",
                }
            )

        add_pair("--run-dir", str(run_dir))
        if resolved.get("start_mode") == "resume":
            add_flag("--resume")

        if contract_p is not None:
            add_pair("--kaggle-contract", str(contract_p))
        if plat_p is not None:
            add_pair("--platform-config", str(plat_p))
        if resolved.get("enable_platform"):
            add_flag("--enable-platform")
        if rules_p is not None:
            add_pair("--rules", str(rules_p))

        if brief_obj is not None:
            bp = _safe_resolve_under(Path(brief_obj["path"]), [Path(brief_obj["owner_root"])], expect="file")
            if bp is not None and bp.name == "DEV_BRIEF_NEXT.md":
                add_pair("--dev-brief", str(bp))
                track_fp(bp)
            else:
                checks.append(
                    {
                        "id": "dev_brief_exists",
                        "label": "只读 U-Local 简报校验",
                        "status": "fail",
                        "detail": f"所选只读简报无效或已不存在：{brief_obj.get('source_label')}",
                    }
                )

        if resolved.get("tree_enabled") and target.get("tree_path"):
            tp = _safe_resolve_under(Path(target["tree_path"]), [self.kaggle_memory_dir], expect="file")
            if tp is not None:
                add_pair("--tree", str(tp))
                add_pair("--tree-writeback", str(tp))
                track_fp(tp)

        # Auth & model routing (locked to contract)
        add_pair("--auth-mode", auth_mode)
        add_pair("--pi-api", str(contract_doc.get("pi_api") or "openai-responses"))
        if auth_mode == "subscription":
            sub_token = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
            checks.append(
                {
                    "id": "auth_credentials",
                    "label": "主通道鉴权凭据",
                    "status": "pass" if sub_token is not None else "fail",
                    "detail": "订阅凭据文件存在 (已脱敏)" if sub_token is not None else "缺失 pi-chatgpt-subscription.json",
                }
            )
            add_pair("--quota-policy", str(resolved.get("quota_policy") or "pause"))
            add_pair("--quota-limit", str(resolved.get("quota_limit", 95)))
            if resolved.get("quota_policy") == "fallback_gateway":
                gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
                if gp:
                    add_pair("--fallback-gateway-env", str(gp["path"]), f"<env-profile:{gp['id']}>")
                else:
                    checks.append(
                        {
                            "id": "fallback_gateway_cred",
                            "label": "备用网关密钥 Profile",
                            "status": "fail",
                            "detail": "quota_policy=fallback_gateway 需要有效的 gateway_profile。",
                        }
                    )
        else:
            gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
            if gp:
                add_pair("--gateway-env-file", str(gp["path"]), f"<env-profile:{gp['id']}>")
                checks.append(
                    {
                        "id": "auth_credentials",
                        "label": "主通道网关凭据",
                        "status": "pass",
                        "detail": f"使用脱敏 Profile: {gp['id']}",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "auth_credentials",
                        "label": "主通道网关凭据",
                        "status": "fail",
                        "detail": "gateway 模式必须选择有效的密钥 Profile。",
                    }
                )

        if resolved.get("model"):
            add_pair("--model", str(resolved["model"]))
        add_pair("--thinking", str(resolved.get("thinking") or "high"))

        # Subagent routing & consistency checks
        if resolved.get("subagent_enabled"):
            sub_model = str(resolved.get("subagent_model") or "").strip()
            if not sub_model:
                checks.append(
                    {
                        "id": "subagent_model_required",
                        "label": "副手模型完整性",
                        "status": "fail",
                        "detail": "已开启副手但未选择 subagent_model。",
                    }
                )
            else:
                sub_up = str(resolved.get("subagent_upstream") or "gateway")
                if sub_up == "gateway" and sub_model == str(resolved.get("model") or ""):
                    checks.append(
                        {
                            "id": "subagent_model_conflict",
                            "label": "副手模型与主控模型冲突",
                            "status": "fail",
                            "detail": "subagent_upstream=gateway 时副手模型不能与主控模型相同（gen2_run.py 会拒绝启动）。",
                        }
                    )
                add_pair("--subagent-model", sub_model)
                add_pair("--subagent-thinking", str(resolved.get("subagent_thinking") or resolved.get("thinking") or "high"))
                add_pair("--subagent-upstream", sub_up)
                if sub_up == "gateway":
                    sgp = env_profiles.get(str(resolved.get("subagent_gateway_profile") or ""))
                    if sgp:
                        add_pair("--subagent-gateway-env", str(sgp["path"]), f"<env-profile:{sgp['id']}>")
                        if resolved.get("subagent_max_cost_usd") is not None:
                            add_pair("--subagent-max-cost-usd", str(resolved["subagent_max_cost_usd"]))
                    else:
                        checks.append(
                            {
                                "id": "subagent_gateway_cred",
                                "label": "副手网关密钥 Profile",
                                "status": "fail",
                                "detail": "subagent_upstream=gateway 需要有效的副手密钥 Profile。",
                            }
                        )
        else:
            add_flag("--no-subagent")

        vis = str(resolved.get("vision") or "auto")
        if vis == "on":
            add_flag("--vision")
        elif vis == "off":
            add_flag("--no-vision")

        if not resolved.get("default_skills", True):
            add_flag("--no-default-skills")

        fs = str(resolved.get("frozen_snapshot") or "auto")
        if fs == "on":
            add_flag("--frozen-snapshot")
        elif fs == "off":
            add_flag("--no-frozen-snapshot")

        # Deep research & contract-gated web_search
        dr_max = int(resolved.get("dr_max_per_run", 10)) if resolved.get("enable_dr") else 0
        add_pair("--dr-max-per-run", str(dr_max))
        if dr_max > 0:
            add_pair("--dr-max-per-day", str(int(resolved.get("dr_max_per_day", 50))))
            add_pair("--dr-timeout", str(int(resolved.get("dr_timeout", 2400))))
            add_pair("--dr-min-remaining", str(int(resolved.get("dr_min_remaining", 600))))
            add_pair("--dr-health-url", self.dr_health_url)
            add_pair("--web-research-bin", str(self.web_research_bin))

        online_tools = [str(x) for x in (contract_doc.get("online_tools") or []) if isinstance(x, str)]
        web_search_allowed = "web_search" in online_tools
        sp_name = str(resolved.get("search_profile") or "none")
        if sp_name and sp_name != "none":
            if not web_search_allowed:
                checks.append(
                    {
                        "id": "web_search_contract_guard",
                        "label": "Web Search 契约授权校验",
                        "status": "fail",
                        "detail": "当前 Kaggle 契约 online_tools 未授权 web_search，不能挂载 search_profile。",
                    }
                )
            else:
                sprof = env_profiles.get(sp_name)
                if sprof:
                    add_pair("--search-env-file", str(sprof["path"]), f"<env-profile:{sprof['id']}>")

        # Compute & budget
        add_pair("--early-finish", str(resolved.get("early_finish") or "deny"))
        add_pair("--cpus", str(int(resolved.get("cpus", 16))))
        add_pair("--memory-gib", str(int(resolved.get("memory_gib", 64))))
        add_pair("--shm-gib", str(int(resolved.get("shm_gib", 32))))
        add_pair("--pids", str(int(resolved.get("pids", 1024))))
        add_pair("--score-timeout", str(int(resolved.get("score_timeout", 2400))))
        add_pair("--delivery-timeout", str(int(resolved.get("delivery_timeout", 300))))
        add_pair("--eval-concurrency", str(int(resolved.get("eval_concurrency", 1))))
        add_pair("--crash-limit", str(int(resolved.get("crash_limit", 2))))
        add_pair("--final-slots", str(int(resolved.get("final_slots", 2))))
        add_pair("--seconds", str(int(resolved.get("seconds", 21600))))
        add_pair("--seal-buffer", str(int(resolved.get("seal_buffer", 1800))))
        if contract_deadline_utc:
            add_pair("--competition-deadline-utc", contract_deadline_utc)

    def _assemble_darvin_local_argv(
        self,
        *,
        target: Dict[str, Any],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        add_pair: Callable[[str, str, Optional[str]], None],
        add_flag: Callable[[str], None],
        checks: List[Dict[str, Any]],
        track_fp: Callable[[Optional[Path]], None],
    ) -> None:
        lock_p = Path(target["lock_file"])
        dev_p = Path(target["dev_dir"])
        truth_p = Path(target["truth_path"])
        missing = [str(p) for p in (lock_p, dev_p, truth_p) if not p.exists()]
        checks.append(
            {
                "id": "contract_and_files",
                "label": "Darvin 锁文件与本地开发集",
                "status": "pass" if not missing else "fail",
                "detail": (
                    f"{target['slug']} 锁与 dev/truth 完整（离线评测，0 线上提交）"
                    if not missing
                    else f"缺失文件: {', '.join(missing)}"
                ),
            }
        )
        track_fp(lock_p)

        add_pair("--task", str(target["slug"]))
        add_pair("--run-id", run_id)
        add_pair("--run-dir", str(run_dir))
        add_pair("--state-root", str(self.gen2_state_dir))
        add_pair("--lock-file", str(lock_p))
        add_pair("--dev-dir", str(dev_p))
        add_pair("--truth-path", str(truth_p))
        tree_p = target.get("tree_path")
        if tree_p and Path(tree_p).is_file():
            add_pair("--tree", str(tree_p))
            track_fp(Path(tree_p))

        auth_mode = str(resolved.get("auth_mode") or "gateway")
        model_name = str(resolved.get("model") or "phanrouter-PR-O-6.2-sol")
        add_pair("--upstream-mode", auth_mode)
        add_pair("--model", model_name)
        add_pair("--thinking", str(resolved.get("thinking") or "medium"))
        if auth_mode == "gateway":
            gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
            if gp:
                add_pair("--gateway-env-file", str(gp["path"]), f"<env-profile:{gp['id']}>")
                checks.append(
                    {
                        "id": "auth_credentials",
                        "label": "Darvin 网关密钥 Profile",
                        "status": "pass",
                        "detail": f"使用脱敏 Profile: {gp['id']}",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "auth_credentials",
                        "label": "Darvin 网关密钥 Profile",
                        "status": "fail",
                        "detail": "gateway 模式必须选择有效的密钥 Profile。",
                    }
                )
            add_pair("--max-cost-usd", str(resolved.get("max_cost_usd", 15.0)))
        else:
            sub_token = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
            checks.append(
                {
                    "id": "auth_credentials",
                    "label": "Darvin 订阅凭据",
                    "status": "pass" if sub_token is not None else "fail",
                    "detail": "订阅凭据文件存在 (订阅通道下花费上限固定为 0)" if sub_token is not None else "缺失 pi-chatgpt-subscription.json",
                }
            )

        vis = str(resolved.get("vision") or "auto")
        if vis == "off" and _is_vision_capable_model(model_name):
            checks.append(
                {
                    "id": "vision_capability_conflict",
                    "label": "视觉开关与运行器能力一致",
                    "status": "fail",
                    "detail": f"Darvin 运行器无 --no-vision 且模型 {model_name} 会自动启用视觉，无法强制关闭。",
                }
            )
        elif vis == "on":
            add_flag("--vision")

        add_pair("--max-requests", str(int(resolved.get("max_requests", 400))))
        add_pair("--seconds", str(int(resolved.get("seconds", 3600))))
        add_pair("--seal-buffer", str(int(resolved.get("seal_buffer", 300))))
        add_pair("--score-timeout", str(int(resolved.get("score_timeout", 120))))
        add_pair("--delivery-timeout", str(int(resolved.get("delivery_timeout", 60))))
        add_pair("--worker", str(resolved.get("worker") or "auto"))
        if resolved.get("gpu_enabled"):
            add_flag("--gpu")
            idx_raw = str(resolved.get("gpu_indices") or "").strip()
            if idx_raw:
                add_pair("--gpu-index", idx_raw)
            add_pair("--min-free-gib", str(resolved.get("min_free_gib", 16)))
        add_pair("--cpus", str(int(resolved.get("cpus", 8))))
        add_pair("--memory-gib", str(int(resolved.get("memory_gib", 32))))
        add_pair("--shm-gib", str(int(resolved.get("shm_gib", 8))))
        add_pair("--pids", str(int(resolved.get("pids", 512))))

    def _assemble_darvin_ppt_argv(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        add_pair: Callable[[str, str, Optional[str]], None],
        add_flag: Callable[[str], None],
        checks: List[Dict[str, Any]],
        track_fp: Callable[[Optional[Path]], None],
    ) -> None:
        lock_p = Path(target["lock_file"])
        checks.append(
            {
                "id": "contract_and_files",
                "label": "Darvin PPT #322 锁与基线",
                "status": "pass" if lock_p.is_file() else "fail",
                "detail": f"gen2_thin.lock.json 就绪 ({startpoint['label']})" if lock_p.is_file() else f"缺失锁文件: {lock_p}",
            }
        )
        track_fp(lock_p)

        add_pair("--task", "ppt322")
        add_pair("--run-id", run_id)
        add_pair("--run-dir", str(run_dir))
        add_pair("--state-root", str(self.gen2_state_dir))
        add_pair("--lock-file", str(lock_p))
        if startpoint.get("baseline_dir"):
            add_pair("--baseline-dir", str(startpoint["baseline_dir"]))
        if startpoint.get("baseline_manifest"):
            add_pair("--baseline-manifest", str(startpoint["baseline_manifest"]))
            track_fp(Path(startpoint["baseline_manifest"]))
        if resolved.get("start_mode") == "resume" and resume_target is not None:
            add_pair("--resume-from-run-id", str(resume_target["run_id"]))
            add_pair("--resume-from-run-dir", str(resume_target["run_dir"]))
            add_pair("--resume-from-private-dir", str(resume_target["private_dir"]))
            if resume_target.get("session_id"):
                add_pair("--resume-session-id", str(resume_target["session_id"]))
        tree_p = target.get("tree_path")
        if tree_p and Path(tree_p).is_file():
            add_pair("--tree", str(tree_p))
            track_fp(Path(tree_p))

        auth_mode = str(resolved.get("auth_mode") or "gateway")
        model_name = str(resolved.get("model") or "phanrouter-PR-O-6.2-sol")
        add_pair("--upstream-mode", auth_mode)
        add_pair("--model", model_name)
        add_pair("--thinking", str(resolved.get("thinking") or "medium"))
        if auth_mode == "gateway":
            gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
            if gp:
                add_pair("--gateway-env-file", str(gp["path"]), f"<env-profile:{gp['id']}>")
                checks.append({"id": "auth_credentials", "label": "PPT #322 网关密钥 Profile", "status": "pass", "detail": f"使用脱敏 Profile: {gp['id']}"})
            else:
                checks.append({"id": "auth_credentials", "label": "PPT #322 网关密钥 Profile", "status": "fail", "detail": "gateway 模式必须选择有效的密钥 Profile。"})
            add_pair("--max-cost-usd", str(resolved.get("max_cost_usd", 65.0)))
        else:
            sub_token = _safe_resolve_under(self.secrets_dir / "pi-chatgpt-subscription.json", [self.secrets_dir], expect="file")
            checks.append(
                {
                    "id": "auth_credentials",
                    "label": "PPT #322 订阅凭据",
                    "status": "pass" if sub_token is not None else "fail",
                    "detail": "订阅凭据文件存在 (订阅通道下花费上限固定为 0)" if sub_token is not None else "缺失 pi-chatgpt-subscription.json",
                }
            )

        if resolved.get("subagent_enabled"):
            sub_model = str(resolved.get("subagent_model") or "").strip()
            if not sub_model:
                checks.append({"id": "subagent_model_required", "label": "副手模型完整性", "status": "fail", "detail": "已开启副手但未指定 subagent_model。"})
            else:
                add_pair("--subagent-model", sub_model)
                add_pair("--subagent-thinking", str(resolved.get("subagent_thinking") or "medium"))
                add_pair("--subagent-account-max-cost-usd", str(resolved.get("subagent_max_cost_usd", 25.0)))
                sgp = env_profiles.get(str(resolved.get("subagent_gateway_profile") or ""))
                if sgp:
                    add_pair("--subagent-gateway-env-file", str(sgp["path"]), f"<env-profile:{sgp['id']}>")

        vis = str(resolved.get("vision") or "on")
        if vis == "off" and _is_vision_capable_model(model_name):
            checks.append(
                {
                    "id": "vision_capability_conflict",
                    "label": "视觉开关与运行器能力一致",
                    "status": "fail",
                    "detail": f"Darvin PPT 运行器无 --no-vision 且模型 {model_name} 会自动启用视觉，无法强制关闭。",
                }
            )
        elif vis == "on":
            add_flag("--vision")

        office_receipt = (target.get("image_receipts") or {}).get("office")
        add_pair("--image", "gen2-dev:office")
        if office_receipt and office_receipt.get("image_id"):
            add_pair("--expected-image-id", str(office_receipt["image_id"]))
            track_fp(Path(office_receipt["receipt_path"]))

        add_pair("--max-requests", str(int(resolved.get("max_requests", 4000))))
        add_pair("--early-finish", str(resolved.get("early_finish") or "deny"))
        add_pair("--seconds", str(int(resolved.get("seconds", 21600))))
        add_pair("--seal-buffer", str(int(resolved.get("seal_buffer", 1800))))
        add_pair("--score-timeout", str(int(resolved.get("score_timeout", 4800))))
        add_pair("--delivery-timeout", str(int(resolved.get("delivery_timeout", 180))))
        add_pair("--worker", str(resolved.get("worker") or "gpu16"))
        if resolved.get("gpu_enabled"):
            add_flag("--gpu")
            idx_raw = str(resolved.get("gpu_indices") or "").strip()
            if idx_raw:
                add_pair("--gpu-index", idx_raw)
            add_pair("--min-free-gib", str(resolved.get("min_free_gib", 16)))
        add_pair("--cpus", str(int(resolved.get("cpus", 4))))
        add_pair("--memory-gib", str(int(resolved.get("memory_gib", 16))))
        add_pair("--shm-gib", str(int(resolved.get("shm_gib", 4))))
        add_pair("--pids", str(int(resolved.get("pids", 512))))

    def _assemble_darvin_word_argv(
        self,
        *,
        target: Dict[str, Any],
        resolved: Dict[str, Any],
        env_profiles: Dict[str, Dict[str, Any]],
        run_id: str,
        run_dir: Path,
        add_pair: Callable[[str, str, Optional[str]], None],
        add_flag: Callable[[str], None],
        checks: List[Dict[str, Any]],
        track_fp: Callable[[Optional[Path]], None],
    ) -> None:
        lock_p = Path(target["lock_file"])
        checks.append(
            {
                "id": "contract_and_files",
                "label": "Darvin Word Delivery 锁与运行环境",
                "status": "pass" if lock_p.is_file() else "fail",
                "detail": "gen2_thin.lock.json 就绪（离线评测，0 线上提交）" if lock_p.is_file() else f"缺失锁文件: {lock_p}",
            }
        )
        track_fp(lock_p)

        add_pair("--run-id", run_id)
        add_pair("--run-dir", str(run_dir))
        add_pair("--state-root", str(self.gen2_state_dir))
        add_pair("--lock-file", str(lock_p))

        gp = env_profiles.get(str(resolved.get("gateway_profile") or ""))
        if gp:
            add_pair("--gateway-env-file", str(gp["path"]), f"<env-profile:{gp['id']}>")
            checks.append({"id": "auth_credentials", "label": "Word Delivery 网关密钥 Profile", "status": "pass", "detail": f"使用脱敏 Profile: {gp['id']}"})
        else:
            checks.append({"id": "auth_credentials", "label": "Word Delivery 网关密钥 Profile", "status": "fail", "detail": "必须选择有效的网关密钥 Profile。"})

        model_name = str(resolved.get("model") or "phanrouter-PR-O-6.2-sol")
        add_pair("--model", model_name)
        add_pair("--thinking", str(resolved.get("thinking") or "medium"))

        vis = str(resolved.get("vision") or "on")
        if vis == "off" and _is_vision_capable_model(model_name):
            checks.append(
                {
                    "id": "vision_capability_conflict",
                    "label": "视觉开关与运行器能力一致",
                    "status": "fail",
                    "detail": f"Word 运行器无 --no-vision 且模型 {model_name} 会自动启用视觉，无法强制关闭。",
                }
            )
        elif vis == "on":
            add_flag("--vision")

        # Subagent safety: explicitly pass `--subagent-model ""` when disabled so runner won't fall back to paid default!
        if resolved.get("subagent_enabled"):
            sub_model = str(resolved.get("subagent_model") or "").strip()
            if not sub_model:
                checks.append({"id": "subagent_model_required", "label": "副手模型完整性", "status": "fail", "detail": "已开启副手但未指定 subagent_model。"})
            else:
                add_pair("--subagent-model", sub_model)
                add_pair("--subagent-thinking", str(resolved.get("subagent_thinking") or "medium"))
                add_pair("--subagent-account-max-cost-usd", str(resolved.get("subagent_max_cost_usd", 22.0)))
        else:
            add_pair("--subagent-model", "")

        add_pair("--max-cost-usd", str(resolved.get("max_cost_usd", 66.5)))
        add_pair("--max-requests", str(int(resolved.get("max_requests", 3200))))
        add_pair("--early-finish", str(resolved.get("early_finish") or "deny"))
        add_pair("--seconds", str(int(resolved.get("seconds", 21600))))
        add_pair("--seal-buffer", str(int(resolved.get("seal_buffer", 1800))))
        add_pair("--score-timeout", str(int(resolved.get("score_timeout", 3600))))
        add_pair("--delivery-timeout", str(int(resolved.get("delivery_timeout", 180))))

        # Office image & verified BUILD_RECEIPT.json expected-image-id
        office_receipt = (target.get("image_receipts") or {}).get("office")
        add_pair("--image", "gen2-dev:office")
        add_pair("--image-profile", "full")
        if office_receipt and office_receipt.get("image_id"):
            add_pair("--expected-image-id", str(office_receipt["image_id"]))
            track_fp(Path(office_receipt["receipt_path"]))
            checks.append(
                {
                    "id": "office_image_receipt",
                    "label": "Office 容器镜像回执校验",
                    "status": "pass",
                    "detail": f"已绑定 gen2-dev:office ({str(office_receipt['image_id'])[:19]}...)",
                }
            )
        else:
            checks.append(
                {
                    "id": "office_image_receipt",
                    "label": "Office 容器镜像回执校验",
                    "status": "fail",
                    "detail": "缺失 gen2-dev-office/BUILD_RECEIPT.json 中的 image_id，Word 运行器将拒绝正式启动。",
                }
            )

        add_pair("--cpus", str(int(resolved.get("cpus", 4))))
        add_pair("--memory-gib", str(int(resolved.get("memory_gib", 16))))
        add_pair("--shm-gib", str(int(resolved.get("shm_gib", 4))))
        add_pair("--pids", str(int(resolved.get("pids", 512))))

        # DR safety: when enable_dr is False OR dr_max_per_run == 0, do NOT pass --enable-dr and explicitly pass --dr-max-per-run 0!
        if target.get("supports_dr"):
            dr_max = int(resolved.get("dr_max_per_run", 10)) if resolved.get("enable_dr") else 0
            if dr_max > 0:
                add_flag("--enable-dr")
                add_pair("--dr-max-per-run", str(dr_max))
                add_pair("--dr-max-per-day", str(int(resolved.get("dr_max_per_day", 50))))
                add_pair("--dr-timeout", str(int(resolved.get("dr_timeout", 2400))))
                add_pair("--dr-min-remaining", str(int(resolved.get("dr_min_remaining", 600))))
                add_pair("--dr-health-url", self.dr_health_url)
                add_pair("--web-research-bin", str(self.web_research_bin))
            else:
                add_pair("--dr-max-per-run", "0")

    # ── Public API: POST /api/launcher/preflight ─────────────────────────────

    def preflight(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        plan_record, err, code = self._resolve_plan(
            payload,
            machines=machines,
            cockpit_available=cockpit_available,
            gen2_runs=gen2_runs,
        )
        if err or plan_record is None:
            return None, err or "preflight_failed", code

        with self._lock, _flock_path(self.plans_path):
            self._load_plans_locked()
            self._plans[plan_record["plan_id"]] = plan_record
            self._save_plans_locked()

        return dict(plan_record["public_plan"]), None, 200

    # ── Public API: POST /api/launcher/start ─────────────────────────────────

    def _verify_fingerprints(self, fps: Sequence[Dict[str, Any]]) -> Optional[str]:
        for item in fps:
            p = Path(str(item.get("path") or ""))
            cur = _file_fingerprint(p)
            if cur is None:
                return f"missing:{p.name}"
            if cur["sha256"] != item.get("sha256") or cur["mtime_ns"] != item.get("mtime_ns"):
                return f"changed:{p.name}"
        return None

    def start_run(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        unknown_top = [k for k in payload.keys() if k not in _ALLOWED_START_KEYS]
        if unknown_top:
            return None, f"unknown_field:{unknown_top[0]}", 400

        plan_id_raw = payload.get("plan_id")
        if not isinstance(plan_id_raw, str) or not plan_id_raw.strip():
            return None, "missing_plan_id", 400
        plan_id = plan_id_raw.strip()
        if not _SAFE_PLAN_ID_RE.match(plan_id):
            return None, "invalid_plan_id", 400

        allow_warnings_raw = payload.get("allow_warnings", False)
        if not isinstance(allow_warnings_raw, bool):
            return None, "invalid_boolean:allow_warnings", 400
        allow_warnings = allow_warnings_raw

        allow_main_ack_raw = payload.get("allow_main_account_explicit_ack", False)
        if not isinstance(allow_main_ack_raw, bool):
            return None, "invalid_boolean:allow_main_account_explicit_ack", 400
        allow_main_ack_req = allow_main_ack_raw

        main_confirm_text_raw = payload.get("main_account_confirm_text")
        if main_confirm_text_raw is not None and not isinstance(main_confirm_text_raw, str):
            return None, "invalid_string:main_account_confirm_text", 400

        expected_hash_raw = payload.get("plan_hash")
        expected_hash = expected_hash_raw.strip() if isinstance(expected_hash_raw, str) else ""

        # Atomic check + consume plan + reserve ledger row under both locks!
        now = self._clock()
        with self._lock, _flock_path(self.plans_path), _flock_path(self.jobs_path):
            self._load_plans_locked()
            self._load_jobs_locked()

            rec = self._plans.get(plan_id)
            if rec is None:
                return None, "unknown_plan_id", 409
            if rec.get("consumed"):
                return None, "plan_already_consumed", 409
            if now > float(rec.get("expires_at") or 0.0):
                return None, "plan_expired", 409
            if expected_hash and expected_hash != rec.get("plan_hash"):
                return {"preflight": rec.get("public_plan")}, "plan_hash_mismatch", 409
            if not rec.get("can_start"):
                return {"preflight": rec.get("public_plan")}, "preflight_failed", 400

            ex = rec["exec"]
            # Double fail-closed main account (`zhitaoz`) explicit ack + mandatory confirm text verification on start!
            resolved_sub_accounts = [
                str(a).strip().lower()
                for a in (
                    ex.get("submission_accounts")
                    or ((rec.get("public_plan") or {}).get("launch_profile_preview") or {}).get("submission", {}).get("accounts")
                    or ()
                )
                if str(a).strip()
            ]
            plan_includes_main = bool(ex.get("includes_main_account")) or (_KAGGLE_MAIN_ACCOUNT in resolved_sub_accounts)
            if plan_includes_main:
                if not allow_main_ack_req or not ex.get("allow_main_account_explicit_ack"):
                    return {"preflight": rec.get("public_plan")}, "main_account_requires_explicit_ack", 400
                if main_confirm_text_raw is None or not main_confirm_text_raw.strip():
                    return {"preflight": rec.get("public_plan")}, "main_account_confirm_text_required", 400
                confirmed_acct = main_confirm_text_raw.strip().lower()
                if confirmed_acct != _KAGGLE_MAIN_ACCOUNT or (resolved_sub_accounts and confirmed_acct not in resolved_sub_accounts):
                    return {"preflight": rec.get("public_plan")}, "main_account_confirm_text_mismatch", 400

            if int(rec.get("warn_count") or 0) > 0 and not allow_warnings:
                return {"preflight": rec.get("public_plan")}, "warnings_require_confirmation", 409

            # Re-verify input file fingerprints (no drift since preflight)
            drift = self._verify_fingerprints(ex.get("input_fingerprints") or ())
            if drift is not None:
                return {"preflight": rec.get("public_plan")}, f"plan_inputs_drifted:{drift}", 409

            run_id = str(ex["run_id"])
            run_dir = Path(str(ex["run_dir"]))
            meta_dir = Path(str(ex["meta_dir"]))
            attempt_id = str(ex["attempt_id"])
            unit_name = str(ex["unit_name"])
            line = str(ex["line"])
            start_mode = str(ex["start_mode"])

            # Verify fresh run_dir is still empty/non-existent, or resume target still eligible
            if start_mode != "resume":
                if run_dir.exists() and any(run_dir.iterdir()):
                    return None, "run_dir_already_exists", 409
            else:
                resume_rid = str(ex.get("resume_run_id") or "")
                assessed = self._assess_run_state(resume_rid)
                if assessed is None or not assessed["can_resume"]:
                    return None, "resume_target_no_longer_eligible", 409

            # Verify no concurrent active/pending ledger reservation for same run_dir, unit_name, or resume run_id
            # AND atomic TREE.md anti-dual-write reservation check under the global start lock!
            req_tree_norm = str(Path(str(ex["tree_path"])).resolve()) if ex.get("tree_path") else None
            req_tree_wb = bool(ex.get("tree_writeback_reserved") and req_tree_norm)
            active_unit_names = [
                str(j.get("unit_name") or "")
                for j in self._jobs
                if j.get("action") == "start" and j.get("status") == "launched" and j.get("unit_name")
            ]
            sd_live = self._query_systemd_units_batch(active_unit_names) if (req_tree_wb and active_unit_names) else {}
            contested_holders: List[str] = []

            for existing in self._jobs:
                if existing.get("action") != "start":
                    continue
                if existing.get("status") not in ("pending_start", "start_unknown", "launched"):
                    continue
                same_dir = str(existing.get("run_dir") or "") == str(run_dir)
                same_unit = str(existing.get("unit_name") or "") == unit_name
                same_resume = start_mode == "resume" and str(existing.get("run_id") or "") == run_id
                if same_dir or same_unit or same_resume:
                    return None, "concurrent_launch_in_progress", 409

                if req_tree_wb and str(existing.get("run_id") or "") != run_id:
                    ex_tree_raw = existing.get("tree_path")
                    ex_tree_norm = str(Path(str(ex_tree_raw)).resolve()) if ex_tree_raw else None
                    if ex_tree_norm != req_tree_norm:
                        continue
                    # Determine whether this existing job still holds active/pending/uncertain writeback
                    if existing.get("status") == "launched":
                        u_name = str(existing.get("unit_name") or "")
                        sd_info = sd_live.get(u_name) if u_name else None
                        if isinstance(sd_info, dict) and sd_info.get("active_state") not in ("active", "activating", "reloading", None, ""):
                            continue
                    holds_wb = (
                        bool(existing["tree_writeback_reserved"])
                        if "tree_writeback_reserved" in existing
                        else (not bool(existing.get("tree_writeback_auto_downgraded")))
                    )
                    if holds_wb:
                        contested_holders.append(str(existing.get("run_id") or existing.get("job_id") or "active"))

            if req_tree_wb and gen2_runs:
                for r in gen2_runs:
                    if not isinstance(r, dict) or str(r.get("effective_status") or "").lower() != "running":
                        continue
                    rid_other = str(r.get("run_id") or "").strip()
                    if not rid_other or rid_other == run_id or rid_other in contested_holders:
                        continue
                    lp_other = _read_json_safe(self.gen2_state_dir / rid_other / "LAUNCH_POLICY.json")
                    if isinstance(lp_other, dict):
                        sp_o = lp_other.get("startpoint") if isinstance(lp_other.get("startpoint"), dict) else {}
                        tp_o = sp_o.get("tree_path")
                        if tp_o and str(Path(str(tp_o)).resolve()) == req_tree_norm and bool(sp_o.get("tree_writeback_enabled", True)):
                            contested_holders.append(rid_other)

            if contested_holders:
                return (
                    {"preflight": rec.get("public_plan"), "conflicting_run_ids": contested_holders},
                    "tree_writeback_contested",
                    409,
                )

            # Atomically consume plan AND insert pending_start ledger row BEFORE calling systemd-run
            rec["consumed"] = True
            rec["consumed_at"] = round(now, 3)
            self._save_plans_locked()

            job_id = f"ljob-{uuid.uuid4().hex[:10]}"
            stdout_log = meta_dir / "stdout.log"
            stderr_log = meta_dir / "stderr.log"
            manifest_path = meta_dir / "launch_manifest.json"
            profile_path = Path(str(ex.get("profile_path") or (meta_dir / "launch_profile.json")))
            post_run_cfg = ex.get("post_run") if isinstance(ex.get("post_run"), dict) else {}
            hook_needed = bool(post_run_cfg.get("auto_u_local") or post_run_cfg.get("notify_on_complete"))
            post_run_hook_path = (meta_dir / "post_run_hook.py") if hook_needed else None
            pub_plan = rec["public_plan"]

            job: Dict[str, Any] = {
                "job_id": job_id,
                "attempt_id": attempt_id,
                "plan_id": plan_id,
                "action": "start",
                "status": "pending_start",
                "unit_name": unit_name,
                "stop_mode": ex["stop_mode"],
                "stop_signal": ex["stop_signal"],
                "line": line,
                "target_id": ex["target_id"],
                "target_name": ex["target_name"],
                "runner_kind": ex["runner_kind"],
                "mode": ex["mode"],
                "purity_tag": ex.get("purity_tag"),
                "includes_main_account": bool(ex.get("includes_main_account")),
                "tree_path": ex.get("tree_path"),
                "tree_writeback_reserved": bool(ex.get("tree_writeback_reserved")),
                "tree_writeback_auto_downgraded": bool(ex.get("tree_writeback_auto_downgraded")),
                "post_run": dict(post_run_cfg),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "meta_dir": str(meta_dir),
                "manifest_path": str(manifest_path),
                "launch_profile_path": str(profile_path),
                "post_run_hook_path": str(post_run_hook_path) if post_run_hook_path else None,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "plan_hash": rec["plan_hash"],
                "command_preview": pub_plan["command_preview"],
                "diff_from_default": pub_plan["diff_from_default"],
                "created_at": round(now, 3),
                "notes": [],
                "stop_events": [],
            }
            self._jobs.insert(0, job)
            self._save_jobs_locked()

        # Outside lock: atomically write launch_profile.json (0600), post_run_hook.py (0700), manifest & invoke systemd-run
        workdir = str(ex["workdir"])
        argv_real = list(ex["argv_real"])
        kill_signal = str(ex["stop_signal"])

        try:
            meta_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(ex.get("launch_profile"), dict):
                _atomic_write_json(profile_path, ex["launch_profile"], mode=0o600)
            if post_run_hook_path is not None:
                hook_src = self._build_post_run_hook_script(
                    run_id=run_id,
                    run_dir=run_dir,
                    meta_dir=meta_dir,
                    attempt_id=attempt_id,
                    unit_name=unit_name,
                    line=line,
                    target_id=str(ex["target_id"]),
                    target_name=str(ex["target_name"]),
                    post_run=post_run_cfg,
                    tree_path=ex.get("tree_path"),
                    tree_writeback_reserved=bool(ex.get("tree_writeback_reserved")),
                    python_path=str(ex.get("python_path") or ""),
                    target_slug=str(ex.get("target_slug") or ""),
                )
                tmp_h = post_run_hook_path.with_suffix(".py.tmp")
                hfd = os.open(str(tmp_h), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
                with os.fdopen(hfd, "w", encoding="utf-8") as hfh:
                    hfh.write(hook_src)
                    hfh.flush()
                    os.fsync(hfh.fileno())
                os.replace(tmp_h, post_run_hook_path)
            manifest = {
                "schema": "rsi-board-launch-manifest-v3",
                "job_id": job_id,
                "attempt_id": attempt_id,
                "plan_id": plan_id,
                "unit_name": unit_name,
                "stop_mode": ex["stop_mode"],
                "stop_signal": kill_signal,
                "line": line,
                "target_id": ex["target_id"],
                "target_name": ex["target_name"],
                "runner_kind": ex["runner_kind"],
                "mode": ex["mode"],
                "purity_tag": ex.get("purity_tag"),
                "includes_main_account": bool(ex.get("includes_main_account")),
                "tree_path": ex.get("tree_path"),
                "tree_writeback_reserved": bool(ex.get("tree_writeback_reserved")),
                "tree_writeback_auto_downgraded": bool(ex.get("tree_writeback_auto_downgraded")),
                "post_run": dict(post_run_cfg),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "meta_dir": str(meta_dir),
                "launch_profile_path": str(profile_path),
                "post_run_hook_path": str(post_run_hook_path) if post_run_hook_path else None,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "plan_hash": rec["plan_hash"],
                "allow_warnings": allow_warnings,
                "resolved_params": pub_plan["resolved_params"],
                "diff_from_default": pub_plan["diff_from_default"],
                "command_preview": pub_plan["command_preview"],
                "checks": pub_plan["checks"],
                "created_at": round(now, 3),
            }
            _atomic_write_json(manifest_path, manifest, mode=0o644)
        except OSError as exc:
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "failed"
                        row["error"] = f"meta_dir_write_failed:{str(exc)[:160]}"
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"meta_dir_write_failed:{str(exc)[:160]}", 500

        systemd_cmd: List[str] = [
            "systemd-run",
            "--user",
            f"--unit={unit_name}",
            f"--description=RSI Board {line} {ex['target_name']} ({run_id})",
            f"--property=WorkingDirectory={workdir}",
            f"--property=KillSignal={kill_signal}",
            "--property=KillMode=mixed",
            "--property=TimeoutStopSec=360",
            f"--property=StandardOutput=append:{stdout_log}",
            f"--property=StandardError=append:{stderr_log}",
            "--setenv=PYTHONUNBUFFERED=1",
            f"--setenv=http_proxy={_DEFAULT_PROXY_URL}",
            f"--setenv=https_proxy={_DEFAULT_PROXY_URL}",
            f"--setenv=NO_PROXY={_DEFAULT_NO_PROXY}",
            f"--setenv=no_proxy={_DEFAULT_NO_PROXY}",
        ]
        if post_run_hook_path is not None:
            hook_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else "python3"
            # Leading '-' ensures ExecStopPost never alters main unit exit status or blocks cleanup; quote paths safely
            systemd_cmd.append(
                f"--property=ExecStopPost=-{self._systemd_quote(hook_py)} -B {self._systemd_quote(str(post_run_hook_path))}"
            )
        if line == "kaggle":
            systemd_cmd.append("--setenv=PYTHONPATH=.:integrations")
            snap_dir_str = ex.get("snapshot_dir")
            if not snap_dir_str and len(argv_real) >= 3 and "_host_snapshot" in Path(str(argv_real[2])).parts:
                sp_cand = Path(str(argv_real[2])).resolve()
                if sp_cand.parent.name == "scripts":
                    snap_dir_str = str(sp_cand.parent.parent)
            if snap_dir_str:
                systemd_cmd.append("--setenv=GEN2_FROZEN_SNAPSHOT_ACTIVE=1")
                meta_file = Path(snap_dir_str) / "SNAPSHOT_META.json"
                if meta_file.is_file():
                    try:
                        meta_compact = json.dumps(json.loads(meta_file.read_text(encoding="utf-8")), separators=(",", ":"))
                        systemd_cmd.append(f"--setenv=GEN2_FROZEN_SNAPSHOT_META={meta_compact}")
                    except (OSError, ValueError):
                        pass
        systemd_cmd.append("--")
        systemd_cmd.extend(argv_real)

        try:
            proc = self._runner(systemd_cmd, cwd=workdir, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            sd = self._query_systemd_units_batch([unit_name]).get(unit_name)
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "start_unknown"
                        row["error"] = f"systemd_run_uncertain:{str(exc)[:180]}"
                        row["systemd"] = sd
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"systemd_run_uncertain:{str(exc)[:180]}", 500

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"systemd-run rc={proc.returncode}").strip()[:280]
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "failed"
                        row["error"] = err_msg
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"systemd_run_failed:{err_msg}", 500

        # Authoritative post-start verification via `systemctl --user show`
        sd = self._query_systemd_units_batch([unit_name]).get(unit_name) or {}
        act = str(sd.get("active_state") or "unknown")
        res = str(sd.get("result") or "")
        ems = sd.get("exec_main_status")

        final_status = "launched"
        final_err: Optional[str] = None
        http_code = 200
        if act in ("active", "activating", "reloading"):
            final_status = "launched"
        elif act == "failed" or (res and res != "success"):
            final_status = "failed"
            final_err = f"unit_exited_immediately:{act}/{res}/rc={ems}"
            http_code = 500
        elif act == "inactive":
            if ems in (None, 0) and res in ("", "success"):
                final_status = "exited"
            else:
                final_status = "failed"
                final_err = f"unit_exited_immediately:inactive/rc={ems}"
                http_code = 500
        else:
            final_status = "start_unknown"
            final_err = f"systemd_show_uncertain:{act}"
            http_code = 500

        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            for row in self._jobs:
                if row.get("job_id") == job_id:
                    row["status"] = final_status
                    row["systemd"] = sd
                    if final_err:
                        row["error"] = final_err
                    job = dict(row)
                    break
            self._save_jobs_locked()

        if final_err:
            return job, final_err, http_code
        return job, None, 200

    # ── Public API: GET /api/launcher/jobs ───────────────────────────────────

    def get_jobs(self, *, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            jobs_snap = [dict(j) for j in self._jobs[:50]]

        # Batch query ALL managed systemd units in ONE subprocess call (eliminates N+1)
        unit_names = [
            str(j.get("unit_name") or "")
            for j in jobs_snap
            if j.get("action") == "start" and j.get("unit_name")
        ]
        sd_states = self._query_systemd_units_batch(unit_names)

        # Reconcile pending_start / start_unknown / launched jobs atomically
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            if self._reconcile_jobs_locked(sd_states):
                self._save_jobs_locked()
            jobs_copy = [dict(j) for j in self._jobs[:50]]

        for j in jobs_copy:
            uname = str(j.get("unit_name") or "")
            if uname and uname in sd_states:
                j["systemd"] = sd_states[uname]

        live_runs: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            rid = str(r.get("run_id") or "")
            if not rid or rid in seen_ids:
                continue
            assessed = self._assess_run_state(rid, gen2_run=r, sd_states=sd_states)
            if assessed is None or assessed["line"] not in ("kaggle", "darvin"):
                continue
            seen_ids.add(rid)
            live_runs.append(assessed)

        # Also surface freshly launched board-managed jobs not yet in gen2_runs
        for j in jobs_copy:
            if j.get("action") != "start":
                continue
            rid = str(j.get("run_id") or "")
            if not rid or rid in seen_ids:
                continue
            sd = j.get("systemd") or {}
            if sd.get("active_state") in ("active", "activating", "reloading"):
                assessed = self._assess_run_state(rid, managed_job=j, sd_states=sd_states)
                if assessed is not None:
                    seen_ids.add(rid)
                    live_runs.insert(0, assessed)

        return {
            "generated_at": round(self._clock(), 3),
            "jobs": jobs_copy,
            "runs": live_runs[:40],
        }

    # ── Public API: POST /api/launcher/note ──────────────────────────────────

    def send_note(
        self,
        *,
        run_id: str,
        text: str,
        sender: str = "owner",
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        rid = str(run_id or "").strip()
        body = str(text or "").strip()
        # Server always forces sender="owner" regardless of client input
        fixed_sender = "owner"
        if not rid or not _SAFE_RUN_ID_RE.match(rid):
            return None, "invalid_run_id", 400
        if not body:
            return None, "empty_note_text", 400
        if len(body) > 4000:
            return None, "note_too_long", 400

        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        assessed = self._assess_run_state(rid, gen2_run=gen2_by_id.get(rid))
        if assessed is None:
            return None, "run_not_found", 404
        if not assessed["is_running"] or assessed["phase"] == "sealed":
            return None, "run_not_active", 400
        if not assessed["can_note"]:
            return None, "inbox_not_supported_for_run", 400

        run_dir = Path(assessed["run_dir"])
        if not str(run_dir).startswith("/"):
            return None, "invalid_run_dir", 400

        kaggle_py = self.kaggle_repo_dir / ".venv/bin/python"
        kaggle_script = self.kaggle_repo_dir / "scripts/gen2_run.py"
        if not kaggle_py.is_file() or not kaggle_script.is_file():
            return None, "note_helper_unavailable", 500

        # Write note text to a private 0600 temp file and pass via --note-file (zero CLI option injection!)
        tmp_dir = Path(tempfile.mkdtemp(prefix="rsi-board-note-"))
        os.chmod(tmp_dir, 0o700)
        note_file = tmp_dir / "note.txt"
        try:
            fd = os.open(str(note_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)

            env = dict(os.environ)
            env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
            cmd = [
                str(kaggle_py),
                "-B",
                str(kaggle_script),
                "--state-root",
                str(self.gen2_state_dir),
                "--note",
                str(run_dir),
                "--note-file",
                str(note_file),
                "--sender",
                fixed_sender,
            ]
            proc = self._runner(cmd, cwd=str(self.kaggle_repo_dir), env=env, timeout=15.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if proc.returncode != 0:
            return None, f"note_failed:rc={proc.returncode}", 500

        raw_receipt: Dict[str, Any] = {}
        try:
            parsed = json.loads(proc.stdout) if (proc.stdout or "").strip() else {}
            if isinstance(parsed, dict):
                raw_receipt = parsed
        except ValueError:
            raw_receipt = {}

        now = self._clock()
        note_id = raw_receipt.get("note_id") or raw_receipt.get("id")
        seq = raw_receipt.get("seq")
        ts = raw_receipt.get("ts") or raw_receipt.get("timestamp") or round(now, 3)

        # Return ONLY safe metadata — never passthrough raw stdout or arbitrary file contents!
        safe_receipt = {
            "ok": True,
            "run_id": rid,
            "note_id": str(note_id) if note_id is not None else None,
            "seq": int(seq) if isinstance(seq, int) and not isinstance(seq, bool) else None,
            "timestamp": ts,
            "chars": len(body),
        }

        audit_row = {
            "job_id": f"lnote-{uuid.uuid4().hex[:8]}",
            "action": "note",
            "status": "sent",
            "run_id": rid,
            "line": assessed["line"],
            "sender": fixed_sender,
            "note_id": safe_receipt["note_id"],
            "seq": safe_receipt["seq"],
            "chars": len(body),
            "created_at": round(now, 3),
        }
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            self._jobs.insert(0, audit_row)
            self._save_jobs_locked()
        return {**safe_receipt, "receipt": safe_receipt, "audit": audit_row}, None, 200

    # ── Public API: POST /api/launcher/stop ──────────────────────────────────

    def stop_run(
        self,
        *,
        run_id: str,
        confirm: bool,
        reason: str = "owner_board_stop",
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if confirm is not True:
            return None, "confirm_required", 400
        rid = str(run_id or "").strip()
        if not rid or not _SAFE_RUN_ID_RE.match(rid):
            return None, "invalid_run_id", 400

        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        assessed = self._assess_run_state(rid, gen2_run=gen2_by_id.get(rid))
        if assessed is None:
            return None, "run_not_found", 404

        # Strictly refuse stopping any external (non-board-managed) run to prevent collateral kills!
        if not assessed["managed"]:
            return None, "external_run_stop_unsupported", 409

        if not assessed["is_running"] or assessed["phase"] == "sealed" or not assessed["can_stop"]:
            return None, "managed_unit_not_active", 409

        uname = str(assessed["unit_name"] or "").strip()
        if not uname or not _SAFE_UNIT_RE.match(uname):
            return None, "external_run_stop_unsupported", 409

        # Double-verify exact ledger binding + exact unit active state immediately before stopping
        managed_job = self._find_managed_start_job(rid, run_dir=Path(assessed["run_dir"]))
        if managed_job is None or str(managed_job.get("unit_name") or "") != uname:
            return None, "external_run_stop_unsupported", 409

        sd = self._query_systemd_units_batch([uname]).get(uname) or {}
        if sd.get("active_state") not in ("active", "activating", "reloading"):
            return None, "managed_unit_not_active", 409

        proc = self._runner(["systemctl", "--user", "stop", "--no-block", uname], timeout=10.0)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:160]
            return None, f"systemctl_stop_failed:{err}", 500

        stop_sem = _stop_semantics_for_line(assessed["line"])
        method = f"systemctl_stop_{stop_sem['stop_signal'].lower()}"
        detail = f"已向托管单元 {uname} 发送 {stop_sem['stop_signal']}（{stop_sem['stop_mode_label']}）"

        now = self._clock()
        clean_reason = re.sub(r"[\r\n]+", " ", str(reason or "owner_board_stop")).strip()[:160]
        audit_row = {
            "job_id": f"lstop-{uuid.uuid4().hex[:8]}",
            "action": "stop",
            "status": "stop_requested",
            "run_id": rid,
            "run_dir": assessed["run_dir"],
            "line": assessed["line"],
            "unit_name": uname,
            "stop_mode": stop_sem["stop_mode"],
            "stop_signal": stop_sem["stop_signal"],
            "method": method,
            "reason": clean_reason,
            "detail": detail,
            "created_at": round(now, 3),
        }
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            self._jobs.insert(0, audit_row)
            self._save_jobs_locked()
        return {
            "ok": True,
            "run_id": rid,
            "unit_name": uname,
            "stop_mode": stop_sem["stop_mode"],
            "stop_mode_label": stop_sem["stop_mode_label"],
            "method": method,
            "detail": detail,
            "audit": audit_row,
        }, None, 200

    # ── Bot CLI Helper: Render Named Template to gen2-profile/v1 ─────────────

    def render_template_profile(
        self,
        name_or_id: str,
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Resolve a saved named template into a sanitized gen2-profile/v1 preview (NEVER auto-acks zhitaoz!)."""
        needle = str(name_or_id or "").strip()
        if not needle:
            return None, "missing_template_name"
        templates = self.get_templates().get("templates", [])
        tpl = next(
            (t for t in templates if t.get("name") == needle or t.get("id") == needle),
            None,
        )
        if tpl is None:
            return None, f"template_not_found:{needle}"

        values = dict(tpl.get("values") or {})
        overrides = dict(tpl.get("overrides") or {})
        # Always force allow_main_account_explicit_ack=False ONLY for Kaggle targets; strip it for Darvin/PPT/Word!
        overrides.pop("allow_main_account_explicit_ack", None)
        if tpl.get("line") == "kaggle":
            values["allow_main_account_explicit_ack"] = False
        else:
            values.pop("allow_main_account_explicit_ack", None)
        payload = {
            "line": tpl["line"],
            "target_id": tpl["target_id"],
            "mode": tpl.get("mode") or "manual",
            "values": values,
            "overrides": overrides,
        }
        plan_record, err, _code = self._resolve_plan(
            payload,
            machines=machines,
            cockpit_available=cockpit_available,
            gen2_runs=gen2_runs,
        )
        if err or plan_record is None:
            return None, err or "render_failed"
        ex = plan_record["exec"]
        pub = plan_record["public_plan"]
        profile_doc = json.loads(json.dumps(ex["launch_profile"]))
        # Guarantee CLI never emits allow_main_account_explicit_ack=True by default
        if isinstance(profile_doc.get("submission"), dict):
            profile_doc["submission"]["allow_main_account_explicit_ack"] = False
        includes_main = bool(ex.get("includes_main_account") or tpl.get("includes_main_account"))
        return {
            "template": tpl,
            "includes_main_account": includes_main,
            "requires_owner_main_account_ack": includes_main,
            "preflight_mode": pub.get("preflight_mode"),
            "runner_kind": ex.get("runner_kind"),
            "purity_tag": ex.get("purity_tag"),
            "profile": profile_doc,
            "command_preview": pub.get("command_preview"),
            "mounted_readonly_files": pub.get("mounted_readonly_files"),
            "resolved_policy": pub.get("resolved_policy"),
            "preflight_summary": pub["summary"],
            "warnings": pub["warnings"],
            "errors": pub["errors"],
        }, None
