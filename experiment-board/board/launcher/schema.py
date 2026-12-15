"""Launcher parameter schema, constants, and pure validation helpers."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
from board.launcher import astra63
from board.quota import (
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    MAX_PERSONAL_RESERVE_CREDITS,
    ROUTE_MODE_LABELS,
    ROUTE_PERSONAL_ONLY,
    ROUTE_PERSONAL_THEN_RSI,
    ROUTE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_RSI_ONLY,
    ROUTE_SUBSCRIPTION_ONLY,
)
import stat
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
_DR_PROVIDER_OPTIONS = [
    {"value": "chatgpt_dr", "label": "ChatGPT 6 Pro 深度研究 · 联网"},
    {"value": "chatgpt_pro", "label": "ChatGPT 6 Pro 纯长思考 · 不联网"},
    {"value": "gemini_dr", "label": "Gemini 4 Neon 高思考深度研究 · 联网"},
    {"value": "gemini_chat", "label": "Gemini 4 Neon 高思考纯对话 · 不联网 · 零删除保护"},
]
_DR_PROVIDERS = tuple(option["value"] for option in _DR_PROVIDER_OPTIONS)
_DR_PROVIDER_ALIASES = {"chatgpt": "chatgpt_dr", "gemini": "gemini_dr"}
_BATCH_LLM_PARAMS = ("batch_llm_endpoint", "batch_llm_model", "batch_llm_max_requests", "batch_llm_max_cost_usd")
from board.tree_handoff import RULES_WRITE_BAN_PATTERNS as _RULES_WRITE_BAN_PATTERNS
from board.tree_handoff import contract_forbids_platform_submission as _contract_forbids_platform_submission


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
from board.contract import load_board_contract

_BOARD_CONTRACT = load_board_contract()
_CARRYOVER_MOUNT_TOKENS = tuple(_BOARD_CONTRACT["purity"]["carryover_mount_tokens"])

# Task-level timeouts loaded from the versioned read-only contract copy.
_TIMEOUT_CONTRACT = _BOARD_CONTRACT["timeouts"]
_TIMEOUT_BOUNDS: Dict[str, Dict[str, int]] = {
    k: {"min": int(v["min"]), "max": int(v["max"])}
    for k, v in _TIMEOUT_CONTRACT["bounds"].items()
}
_LINE_DEFAULT_TIMEOUTS: Dict[str, Dict[str, int]] = {
    k: {"score_timeout": int(v["score_timeout"]), "delivery_timeout": int(v["delivery_timeout"])}
    for k, v in _TIMEOUT_CONTRACT["line_defaults"].items()
}
_TASK_TIMEOUT_TABLE: Dict[str, Dict[str, int]] = {
    str(k).lower(): {"score_timeout": int(v["score_timeout"]), "delivery_timeout": int(v["delivery_timeout"])}
    for k, v in _TIMEOUT_CONTRACT["task_overrides"].items()
}

_L2_PROXY_PRESETS = [
    {"value": "", "label": "不指定上游代理 (直连出口受白名单约束)"},
    {"value": "http://127.0.0.1:17891", "label": "GPU16 Yunti 代理 (http://127.0.0.1:17891)"},
]

_DEFAULT_DARVIN_JUDGE_PRESET = "phanthy_gpt62_sol"
_DARVIN_JUDGE_PRESET_SPECS: Dict[str, Dict[str, str]] = {
    "phanthy_gpt62_sol": {
        "value": "phanthy_gpt62_sol",
        "label": "PhanthyCode · gpt-6.2-sol（免费日积分 · 默认推荐，与原裁判同款）",
        "base_url": "http://127.0.0.1:8789/v1",
        "api_key_file": "~/.config/phanthy-local-api/api-key",
        "key_format": "raw",
        "model": "gpt-6.2-sol",
    },
    "phanthy_ds1017": {
        "value": "phanthy_ds1017",
        "label": "PhanthyCode · deepseek-v4.1-flash-1017（免费日积分 · 极省积分）",
        "base_url": "http://127.0.0.1:8789/v1",
        "api_key_file": "~/.config/phanthy-local-api/api-key",
        "key_format": "raw",
        "model": "deepseek-v4.1-flash-1017",
    },
    "phanthy_sonnet55": {
        "value": "phanthy_sonnet55",
        "label": "PhanthyCode · claude-sonnet-5-5（免费日积分 · Claude 视觉）",
        "base_url": "http://127.0.0.1:8789/v1",
        "api_key_file": "~/.config/phanthy-local-api/api-key",
        "key_format": "raw",
        "model": "claude-sonnet-5-5",
    },
    "gpu03_pr_o_62_sol": {
        "value": "gpu03_pr_o_62_sol",
        "label": "GPU03 网关 · phanrouter-PR-O-6.2-sol（原默认网关）",
        "base_url": "http://172.28.4.3:4000/v1",
        "api_key_file": "~/.config/rsi-secrets/rsi-research-provider.env",
        "key_format": "dotenv",
        "model": "phanrouter-PR-O-6.2-sol",
    },
    "gpu03_ds1017": {
        "value": "gpu03_ds1017",
        "label": "GPU03 网关 · phanrouter-deepseek-v4.1-flash-1017",
        "base_url": "http://172.28.4.3:4000/v1",
        "api_key_file": "~/.config/rsi-secrets/rsi-research-provider.env",
        "key_format": "dotenv",
        "model": "phanrouter-deepseek-v4.1-flash-1017",
    },
}
_DARVIN_JUDGE_PRESET_OPTIONS: List[Dict[str, str]] = [
    {"value": spec["value"], "label": spec["label"]}
    for spec in _DARVIN_JUDGE_PRESET_SPECS.values()
]

from board.gen2 import GEN2_ACTIVE_PHASES, GEN2_TERMINAL_PHASES

_PLAN_TTL_SECONDS = 900.0
_ACTIVE_PHASES = set(GEN2_ACTIVE_PHASES)
_TERMINAL_PHASES = set(GEN2_TERMINAL_PHASES)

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
    "gpu_borrow_max_concurrent_jobs",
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
    "batch_llm_max_requests",
    "final_slots",
    "context_reset_interval_min",
    "context_reset_context_tokens",
    "personal_reserve_credits",
}

_PRIVATE_PROFILE_KEYS = frozenset({"memory_bindings", "memory_tree_path"})
_MEMORY_PARTS_SET = frozenset({"delivery", "brief", "tree", "materials", "skills"})


def _strip_private_profile_keys(profile_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Return redacted public profile preview with execution-only private binding keys removed."""
    cleaned = {k: v for k, v in profile_doc.items() if k not in _PRIVATE_PROFILE_KEYS}
    return _redact_secrets(cleaned)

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
    {"id": "task_start", "label": "任务标识与镜像", "order": 1},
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


def _validate_timeout_value(name: str, raw: Any) -> int:
    """Strictly validate timeout seconds: reject bool, non-int, <=0, and out-of-range."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"invalid_timeout:{name}")
    bounds = _TIMEOUT_BOUNDS.get(name, {"min": 1, "max": 14400})
    if raw < bounds["min"] or raw > bounds["max"]:
        raise ValueError(f"timeout_out_of_range:{name}:{raw}")
    return raw


def _resolve_task_timeouts(
    slug: str,
    line: str = "kaggle",
    *,
    task_defaults: Optional[Dict[str, Any]] = None,
    explicit_overrides: Optional[Dict[str, Any]] = None,
    frozen_timeouts: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    """Resolve score_timeout and delivery_timeout per-field with strict precedence.

    Precedence (per field):
      1. frozen_timeouts (resume)
      2. explicit_overrides (validated strictly; never swallowed by `or`)
      3. task_defaults (contract/manifest valid timeout)
      4. 9-task compat table (from static contract copy, long & short aliases)
      5. line_defaults (Kaggle 600/240, Darvin 60/30)
    """
    key = str(slug or "").strip().lower()
    norm_line = str(line or "kaggle").strip().lower()
    line_key = "darvin" if norm_line == "darvin" else ("rsi-research" if norm_line in ("research", "rsi-research") else "kaggle-live")
    base = dict(_LINE_DEFAULT_TIMEOUTS.get(line_key, {"score_timeout": 600, "delivery_timeout": 240}))

    compat: Optional[Dict[str, int]] = None
    if key in _TASK_TIMEOUT_TABLE:
        compat = dict(_TASK_TIMEOUT_TABLE[key])
    else:
        for known, vals in _TASK_TIMEOUT_TABLE.items():
            if known and known in key:
                compat = dict(vals)
                break

    out: Dict[str, int] = {}
    for field_name in ("score_timeout", "delivery_timeout"):
        if isinstance(frozen_timeouts, dict) and field_name in frozen_timeouts and frozen_timeouts[field_name] is not None:
            out[field_name] = _validate_timeout_value(field_name, frozen_timeouts[field_name])
        elif isinstance(explicit_overrides, dict) and field_name in explicit_overrides:
            # Explicit override present (even if None/0/bool/invalid) -> strictly validate, never silently fallback!
            out[field_name] = _validate_timeout_value(field_name, explicit_overrides[field_name])
        elif isinstance(task_defaults, dict) and field_name in task_defaults and task_defaults[field_name] is not None:
            out[field_name] = _validate_timeout_value(field_name, task_defaults[field_name])
        elif compat is not None and field_name in compat:
            out[field_name] = _validate_timeout_value(field_name, compat[field_name])
        else:
            out[field_name] = _validate_timeout_value(field_name, base[field_name])
    return out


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
    has_memory_sources: bool = False,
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
        if has_memory_sources:
            tainted.append("memory_sources_attached")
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
    if not has_tree and not has_brief_next and not has_memory_sources and not has_hist_sp and isolate_cache:
        warnings.append("热继承模式已剥离全部历史继承项且开启缓存隔离，标记为 warm_stripped_clean")
        return "warm_stripped_clean", warnings
    return "warm_carryover", warnings


def _redact_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            is_path_ref = kl.endswith(("_file", "_path", "_dir", "_var", "_url"))
            is_token_budget = (
                kl in ("max_tokens_per_run", "reset_context_tokens", "context_reset_context_tokens", "tokens")
                and (type(v) is int or v is None)
            )
            if not (is_path_ref or is_token_budget) and any(tok in kl for tok in _SECRET_FIELD_SUBSTRINGS):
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


def _param(
    key: str,
    label: str,
    group: str,
    ptype: str,
    default: Any,
    lines: List[str],
    cli_flag: str,
    tier: str,
    help_text: str,
    risk_hint: str = "",
    *,
    options: Optional[List[Dict[str, Any]]] = None,
    unit: str = "",
    min_val: Any = None,
    max_val: Any = None,
    step: Any = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "key": key,
        "label": label,
        "group": group,
        "type": ptype,
        "default": default,
        "lines": lines,
        "cli_flag": cli_flag,
        "tier": tier,
        "options": options,
        "unit": unit,
        "help": help_text,
        "risk_hint": risk_hint,
    }
    if min_val is not None:
        entry["min"] = min_val
    if max_val is not None:
        entry["max"] = max_val
    if step is not None:
        entry["step"] = step
    return entry


def build_param_schema() -> List[Dict[str, Any]]:
    """Full parameter schema for both Kaggle and Darvin Gen 2 lines."""
    return [
        _param(
            'start_mode', '启动方式', 'task_start', 'select', 'warm', ['kaggle', 'darvin'],
            'startpoint.mode', 'essential', '选择开新轮（带起点代码）、从零重跑（空白骨架无历史），或接续上次未封存的运行。', '接续中断运行会锁定原配置，不可中途修改策略。', options=[{'value': 'warm', 'label': '基于已有起点开新轮 (warm)'}, {'value': 'greenfield', 'label': '从零重跑 · 无历史 (greenfield)'}, {'value': 'resume', 'label': '接续中断的运行 (resume)'}],
        ),
        _param(
            'startpoint_id', '初始代码与规则包', 'task_start', 'select', '', ['kaggle', 'darvin'],
            'startpoint.startpoint_id', 'essential', '决定开局给 Agent 的初始代码 (T0)、评测规则与附带只读参考目录。', options=[],
        ),
        _param(
            'resume_run_id', '要接续的历史运行', 'task_start', 'select', '', ['kaggle', 'darvin'],
            'startpoint.resume_run_dir', 'essential', '仅列出未封存、已退出且原配置完整的历史运行。', options=[],
        ),
        _param(
            'dev_brief_id', '带入上轮宿主机结算单', 'task_start', 'select', 'none', ['kaggle', 'darvin'],
            'startpoint.dev_brief_next_path', 'essential', '选择历史运行的只读宿主机权威结算单（DEV_BRIEF_NEXT.md）。', '附加交接事实，不覆盖任务包 DEV_BRIEF.md。', options=[],
        ),
        _param(
            'tree_source_id', '单独选择历史树', 'task_start', 'select', 'none', ['kaggle', 'darvin'],
            'startpoint.tree_path', 'essential', '选择结算单时只允许同轮经验树。', options=[],
        ),
        _param(
            'tree_enabled', '带入赛题长期经验树', 'task_start', 'boolean', False, ['kaggle', 'darvin'],
            'startpoint.tree_enabled', 'essential', '开局给 Agent 看这道题跨多轮积累的经验总表（TREE.md）；从零重跑默认关闭。', options=[],
        ),
        _param(
            'tree_writeback_enabled', '完赛后更新经验树（供下轮用）', 'task_start', 'boolean', True, ['kaggle', 'darvin'],
            'startpoint.tree_writeback_enabled', 'standard', '跑完后把本轮新经验写成 TREE_NEXT.md 留给下一轮（不改写旧文件）。仅写入本轮 u-local，需开启完赛复盘。', options=[],
        ),
        _param(
            'isolate_cache', '屏蔽历史参考目录与旧缓存', 'task_start', 'boolean', False, ['kaggle', 'darvin'],
            'startpoint.isolate_cache', 'standard', '开启后隐藏契约里的 history / handoff / prior 等历史参考目录，也不复用旧缓存；从零重跑默认开启。', options=[],
        ),
        _param(
            'memory_sources', '指定同题历史来源（有序多选）', 'task_start', 'json', [], ['kaggle', 'darvin'],
            'memory.sources', 'essential', '仅限同题白名单来源，按选择顺序指定每轮带入的交付、结算、经验树、资料或专用 Skill，禁止跨题与隐式抓取全局最新。', options=[],
        ),
        _param(
            'memory_delivery_mode', '开局最优交付选择方式', 'task_start', 'select', 'manual', ['kaggle', 'darvin'],
            'memory.delivery_mode', 'essential', '手动沿用所选起点，或按所选来源自动匹配同尺已验证最高 DEV 交付（不跨尺、不降级覆盖更优保底）。',
            options=[
                {'value': 'manual', 'label': '手动指定起点 (manual)'},
                {'value': 'best_selected', 'label': '按所选来源自动匹配同尺已验证冠军 (best_selected)'},
            ],
        ),
        _param(
            'context_auto_compact', '轮内自动压缩上下文', 'task_start', 'boolean', True, ['kaggle', 'darvin'],
            'context.auto_compact', 'standard', '默认开启原生自动压缩；关闭时高上下文可能触发窗口溢出风险。', options=[],
        ),
        _param(
            'context_reset_interval_min', '定时自动清空对话间隔', 'task_start', 'number', 0, ['kaggle', 'darvin'],
            'context.reset_interval_sec', 'standard', '0 表示关闭；设正整数后按本代启动墙钟到期在安全批次换新对话，保留文件、预算、结果与失败记录，不吞在途任务。',
            options=[], unit='分钟', min_val=0, max_val=1440, step=5,
        ),
        _param(
            'context_reset_context_tokens', 'Token 阈值自动清空对话', 'task_start', 'number', 0, ['kaggle', 'darvin'],
            'context.reset_context_tokens', 'standard', '0 表示关闭；Director 当前上下文估计越过阈值时在安全批次换新对话，支持与定时触发并用。',
            options=[], unit='tokens', min_val=0, max_val=2000000, step=10000,
        ),
        _param(
            'run_label', '自定义轮次后缀', 'task_start', 'string', '', ['kaggle', 'darvin'],
            'run_id / run_dir', 'standard', '可选短标识（字母/数字/_/-，最多32字符），拼入规范输出目录名。', options=[],
        ),
        _param(
            'image_profile', '容器镜像档位', 'task_start', 'select', 'full', ['kaggle', 'darvin'],
            'resources.image_profile', 'advanced', '仅暴露运行器实际支持且本地存在校验回执 (receipt) 的镜像档位。', options=[],
        ),
        _param(
            'seconds', '运行时长', 'time_budget', 'number', 21600, ['kaggle', 'darvin'],
            '--seconds', 'essential', '整轮总墙钟时间（如 3600=1h，21600=6h，28800=8h）。', '长跑（≥1800s）建议保持冻结代码快照开启。', options=[], unit='s', min_val=300, max_val=86400, step=600,
        ),
        _param(
            'seal_buffer', '封存缓冲期', 'time_budget', 'number', 1800, ['kaggle', 'darvin'],
            '--seal-buffer', 'standard', '截止前预留用于排空评测、收尾与安全封存的秒数。', '必须严格小于运行时长。', options=[], unit='s', min_val=30, max_val=7200, step=60,
        ),
        _param(
            'early_finish', '提前结束策略', 'time_budget', 'select', 'deny', ['kaggle', 'darvin'],
            '--early-finish', 'essential', '实盘默认 deny，防止模型过早调用 rsi finish 浪费窗口。', options=[{'value': 'deny', 'label': 'deny (禁止早退，跑满窗口)'}, {'value': 'allow', 'label': 'allow (允许 Agent 主动 finish)'}],
        ),
        _param(
            'max_cost_usd', '主通道费用上限', 'time_budget', 'number', 30.0, ['darvin'],
            '--max-cost-usd', 'standard', 'Darvin 网关模式下单轮 API 预算硬上限（订阅通道下运行器固定为 0）。', options=[], unit='USD', min_val=0.5, max_val=5000.0, step=1.0,
        ),
        _param(
            'subagent_max_cost_usd', '副手网关费用上限', 'time_budget', 'number', 250.0, ['kaggle', 'darvin'],
            '--subagent-max-cost-usd', 'standard', '混合路由副手走独立网关时的 USD 预算上限。', options=[], unit='USD', min_val=1.0, max_val=20000.0, step=10.0,
        ),
        _param(
            'max_requests', '最大请求次数', 'time_budget', 'number', 1200, ['darvin'],
            '--max-requests', 'advanced', 'Darvin 单轮最大模型请求数。', options=[], unit='req', min_val=5, max_val=50000, step=50,
        ),
        _param(
            'score_timeout', '评测打分超时', 'time_budget', 'number', 600, ['kaggle', 'darvin'],
            '--score-timeout', 'standard', '宿主机单次候选本地打分硬超时。', options=[], unit='s',
            min_val=_TIMEOUT_BOUNDS['score_timeout']['min'], max_val=_TIMEOUT_BOUNDS['score_timeout']['max'], step=60,
        ),
        _param(
            'delivery_timeout', '交付校验超时', 'time_budget', 'number', 240, ['kaggle', 'darvin'],
            '--delivery-timeout', 'advanced', '宿主机交付结构 / Type C 冒烟校验超时。', options=[], unit='s',
            min_val=_TIMEOUT_BOUNDS['delivery_timeout']['min'], max_val=_TIMEOUT_BOUNDS['delivery_timeout']['max'], step=30,
        ),
        _param(
            'eval_concurrency', '评测并发度', 'time_budget', 'number', 1, ['kaggle'],
            '--eval-concurrency', 'advanced', '宿主机并行评测队列并发数（单卡训练建议 1）。', options=[], min_val=1, max_val=4, step=1,
        ),
        _param(
            'crash_limit', '崩溃自动重启次数', 'time_budget', 'number', 2, ['kaggle'],
            '--crash-limit', 'advanced', '容器异常退出后允许自动恢复重启的最大次数。', options=[], unit='次', min_val=0, max_val=10, step=1,
        ),
        _param(
            'worker', '目标计算节点', 'compute_gpu', 'select', 'auto', ['kaggle', 'darvin'],
            '--worker', 'essential', '选择 auto 自动选机，或直接指定 GPU16/GPU52/GPU03/GPU81/GPU224。', options=_WORKER_OPTIONS,
        ),
        _param(
            'gpu_borrow_mode', '选卡与借卡模式', 'compute_gpu', 'select', 'dedicated', ['kaggle'],
            'resources.gpu_borrow_mode', 'essential',
            '整卡独占模式为主容器申请整张 GPU 租约（优先纯空卡，默认值与下限不变）；纯 CPU + 跨机动态借卡以纯 CPU 启动主容器，按需通过 rsi gpu probe / rsi gpu run 按宽档三顺位（纯空卡 → 自用可拼卡 → 他人可拼卡，util<65%，80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存/高算力/扎堆卡）跨机借卡（不锁整张卡）。',
            options=[
                {'value': 'dedicated', 'label': '整卡独占模式 · 锁整张 GPU'},
                {'value': 'cpu_dynamic_borrow', 'label': '纯 CPU + 跨机动态借卡 · 不锁整张卡'},
            ],
        ),
        _param(
            'gpu_borrow_allow_idle_serving', '允许宽档共享拼卡（纯空 → 自用 → 他人，util<65%，留 4–6G+1.5G 缓冲）', 'compute_gpu', 'boolean', False, ['kaggle'],
            'resources.gpu_borrow_allow_idle_serving', 'essential',
            '安全默认关闭（仅借第 1 顺位纯空卡）；开启后按宽档三顺位开放拼卡：第 1 顺位纯空卡（0 进程/<2G/util<5%）→ 第 2 顺位自用可拼卡（全进程属 zengzhitao，留 4G+1.5G 缓冲）→ 第 3 顺位他人/闲时推理可拼卡（留 6G+1.5G 缓冲，严禁触碰他人进程或容器）。均要求 util<65%、80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存、高算力（util≥65%）与进程扎堆卡（兼容旧 --allow-idle-serving 开关）。',
            options=[],
        ),
        _param(
            'gpu_borrow_max_concurrent_jobs', '动态借卡并发任务数（多机多卡）', 'compute_gpu', 'number', 1, ['kaggle'],
            'resources.gpu_borrow_max_concurrent_jobs', 'essential',
            '仅在「纯 CPU + 跨机动态借卡」模式生效（默认 1，范围 1–8）。设为 ≥2 时允许单场运行同时跨机借用 GPU16/52/03/81 上的多张空闲 GPU 并行执行任务，每张借卡独立隔离不冲突。',
            options=[], unit='任务', min_val=1, max_val=8, step=1,
        ),
        _param(
            'gpu_enabled', '启用 GPU', 'compute_gpu', 'boolean', True, ['kaggle', 'darvin'],
            '--gpu', 'essential', 'Kaggle 整卡独占模式由契约强制启用 GPU（纯 CPU 动态借卡模式自动归一化为 False）；Darvin 离线/PPT 支持按需开关；Word 固定 CPU。', options=[],
        ),
        _param(
            'gpus', '租用 GPU 卡数', 'compute_gpu', 'number', 1, ['kaggle'],
            '--gpus', 'standard', '单节点原子租用的整卡数量，须与指定卡号数量严格一致。', options=[], unit='卡', min_val=1, max_val=4, step=1,
        ),
        _param(
            'gpu_indices', '指定显卡编号', 'compute_gpu', 'string', '', ['kaggle', 'darvin'],
            '--gpu-index / --gpu-indices', 'essential', '留空自动挑卡；Kaggle 支持多卡（如 0,1 且须等于卡数），Darvin 仅支持单卡号。', '指定卡号时目标节点不能为 auto。', options=[],
        ),
        _param(
            'min_free_gib', '最低空闲显存门槛', 'compute_gpu', 'number', 16, ['kaggle', 'darvin'],
            '--min-free-gib', 'standard', '整卡独占模式保持契约显存门槛（默认 16 GiB）；动态借卡模式按宽档对齐（80G ≥12 GiB / 24G ≥8 GiB）。', options=[], unit='GiB', min_val=4, max_val=80, step=4,
        ),
        _param(
            'cpus', 'CPU 核数上限', 'compute_gpu', 'number', 16, ['kaggle', 'darvin'],
            '--cpus', 'advanced', '容器可用 CPU 核数。', options=[], unit='核', min_val=2, max_val=64, step=2,
        ),
        _param(
            'memory_gib', '容器内存上限', 'compute_gpu', 'number', 64, ['kaggle', 'darvin'],
            '--memory-gib', 'advanced', '容器 RAM 限制。', options=[], unit='GiB', min_val=4, max_val=256, step=4,
        ),
        _param(
            'shm_gib', '共享内存 /dev/shm', 'compute_gpu', 'number', 32, ['kaggle', 'darvin'],
            '--shm-gib', 'advanced', 'PyTorch DataLoader 多进程共享内存大小（须 ≤ 容器内存上限）。', options=[], unit='GiB', min_val=2, max_val=128, step=2,
        ),
        _param(
            'pids', '容器最大进程数', 'compute_gpu', 'number', 1024, ['kaggle', 'darvin'],
            '--pids', 'advanced', 'Docker PIDs limit。', options=[], min_val=128, max_val=4096, step=128,
        ),
        _param(
            'auth_mode', '主通道鉴权路由', 'model_routing', 'select', 'subscription', ['kaggle', 'darvin'],
            '--auth-mode / --upstream-mode', 'essential', 'Kaggle 按所选契约锁定鉴权路由；Darvin 网关/文档线通常用 gateway。', options=[{'value': 'subscription', 'label': 'subscription (ChatGPT 订阅通道)'}, {'value': 'gateway', 'label': 'gateway (独立 API 网关)'}],
        ),
        _param(
            'model', '主控模型', 'model_routing', 'select', 'gpt-6.2-astra', ['kaggle', 'darvin'],
            '--model', 'essential', '6.3 仅限订阅新轮，Kaggle 需独立绑定。', options=[*_KNOWN_MODELS, astra63.OPTION],
        ),
        _param(
            'thinking', '主控思考深度', 'model_routing', 'select', 'high', ['kaggle', 'darvin'],
            '--thinking', 'standard', 'Pi 主控推理强度。', options=_THINKING_OPTIONS,
        ),
        _param(
            'gateway_profile', '主网关密钥 Profile', 'model_routing', 'select', '', ['kaggle', 'darvin'],
            '--gateway-env-file', 'standard', '当主通道为 gateway（或订阅备用网关）时所需的脱敏密钥 Profile ID。', options=[],
        ),
        _param(
            'judge_preset', '裁判 API / 模型预设', 'model_routing', 'select', _DEFAULT_DARVIN_JUDGE_PRESET, ['darvin'],
            '--judge-preset / --judge-model / --judge-base-url / --judge-api-key-file', 'essential',
            '仅 Darvin 视觉/文档裁判赛道生效；前端仅传预设 ID，后端按预设动态读取宿主机只读密钥文件注入评测子进程（严禁在命令行或前端暴露明文 Key）。',
            options=_DARVIN_JUDGE_PRESET_OPTIONS,
        ),
        _param(
            'judge_route_mode', '裁判通道池分流策略', 'model_routing', 'select', ROUTE_PERSONAL_THEN_RSI, ['darvin'],
            '--judge-route-mode', 'essential',
            '将视觉裁判模型与扣费通道解耦：余额 > 留底优先走个人 PhanthyCode (8789)，跌破留底或遇 402/429/502 自动切去 RSI API 共享网关。仅展示当前裁判模型支持的合法组合。',
            options=[
                {'value': ROUTE_PERSONAL_THEN_RSI, 'label': ROUTE_MODE_LABELS[ROUTE_PERSONAL_THEN_RSI]},
                {'value': ROUTE_PERSONAL_ONLY, 'label': ROUTE_MODE_LABELS[ROUTE_PERSONAL_ONLY]},
                {'value': ROUTE_RSI_ONLY, 'label': ROUTE_MODE_LABELS[ROUTE_RSI_ONLY]},
            ],
        ),
        _param(
            'subagent_enabled', '启用异步副手 (Subagent)', 'model_routing', 'boolean', True, ['kaggle', 'darvin'],
            '--subagent-model / --no-subagent', 'essential', '开启混合双模型路由；关闭时 Word 运行器显式传空模型禁用付费副手。', options=[],
        ),
        _param(
            'subagent_model', '副手模型', 'model_routing', 'select', 'phanrouter-PR-O-6.2-sol', ['kaggle', 'darvin'],
            '--subagent-model', 'essential', '异步子代理使用的模型 ID。', options=[{'value': 'gpt-6.2-astra', 'label': 'gpt-6.2-astra (主控推荐)'}, {'value': 'phanrouter-PR-O-6.2-sol', 'label': 'phanrouter-PR-O-6.2-sol (Gateway Sol)'}, {'value': 'gpt-6.2-sol', 'label': 'gpt-6.2-sol'}, {'value': 'phanrouter-deepseek-v4.1-flash-1017', 'label': 'phanrouter-deepseek-v4.1-flash-1017 (轻量副手)'}, {'value': 'deepseek-v4-1-flash-261017', 'label': 'deepseek-v4-1-flash-261017'}],
        ),
        _param(
            'subagent_route_mode', '副手通道池分流策略', 'model_routing', 'select', ROUTE_PERSONAL_THEN_RSI, ['kaggle', 'darvin'],
            '--subagent-route-mode', 'essential',
            '将副手模型与扣费通道解耦：支持个人池→RSI API、个人池→Codex 订阅池、仅订阅池等；仅展示所选副手模型实际支持的合法组合。',
            options=[
                {'value': ROUTE_PERSONAL_THEN_RSI, 'label': ROUTE_MODE_LABELS[ROUTE_PERSONAL_THEN_RSI]},
                {'value': ROUTE_PERSONAL_THEN_SUBSCRIPTION, 'label': ROUTE_MODE_LABELS[ROUTE_PERSONAL_THEN_SUBSCRIPTION]},
                {'value': ROUTE_SUBSCRIPTION_ONLY, 'label': ROUTE_MODE_LABELS[ROUTE_SUBSCRIPTION_ONLY]},
                {'value': ROUTE_RSI_ONLY, 'label': ROUTE_MODE_LABELS[ROUTE_RSI_ONLY]},
                {'value': ROUTE_PERSONAL_ONLY, 'label': ROUTE_MODE_LABELS[ROUTE_PERSONAL_ONLY]},
            ],
        ),
        _param(
            'personal_reserve_credits', '个人池留底阈值 (分)', 'model_routing', 'number', DEFAULT_PERSONAL_RESERVE_CREDITS, ['kaggle', 'darvin'],
            '--personal-reserve-credits', 'standard',
            '个人 PhanthyCode (8789) 合计留底线（兼容月池 1,050,000 默认 150,000 分与日池 35,000 默认 8,000 分，按 cloud_desktop + non_cloud 合计判定）；余额 <= 此值自动切备池，重置/回升至 > 留底+500 自动回切；月池非冲刺期同时启用日均 1.5x 软限速。',
            options=[], unit='分', min_val=0, max_val=MAX_PERSONAL_RESERVE_CREDITS, step=500,
        ),
        _param(
            'subagent_upstream', '副手上游路由', 'model_routing', 'select', 'gateway', ['kaggle'],
            '--subagent-upstream', 'standard', '独立网关可避免副手消耗主订阅配额；支持 pool_routing 与 subscription 统一分流。', options=[{'value': 'gateway', 'label': 'gateway (独立 API 网关)'}, {'value': 'pool_routing', 'label': 'pool_routing (配额感知分流)'}, {'value': 'subscription', 'label': 'subscription (Codex 订阅池)'}, {'value': 'inherit', 'label': 'inherit (复用主通道)'}],
        ),
        _param(
            'subagent_gateway_profile', '副手网关密钥 Profile', 'model_routing', 'select', 'rsi-lab-kaggle-provider', ['kaggle', 'darvin'],
            '--subagent-gateway-env', 'standard', '副手走独立网关时使用的脱敏密钥 Profile ID。', options=[],
        ),
        _param(
            'subagent_thinking', '副手思考深度', 'model_routing', 'select', 'high', ['kaggle', 'darvin'],
            '--subagent-thinking', 'advanced', '异步副手推理深度。', options=_THINKING_OPTIONS,
        ),
        _param(
            'quota_policy', '订阅配额刹车策略', 'model_routing', 'select', 'pause', ['kaggle'],
            '--quota-policy', 'advanced', '订阅配额接近阈值时的处理策略。', options=[{'value': 'pause', 'label': 'pause (触顶自动暂停等待)'}, {'value': 'fallback_gateway', 'label': 'fallback_gateway (自动切备用网关)'}],
        ),
        _param(
            'quota_limit', '订阅配额刹车阈值', 'model_routing', 'number', 0, ['kaggle', 'darvin'],
            'model_routing.quota_limit', 'standard', '默认 0（仅真实 429 停，不做预防性百分比刹车）；设 (0, 100] 则按百分比提前刹车。', options=[], unit='%', min_val=0, max_val=100, step=5,
        ),
        _param(
            'vision', '视觉图像输入', 'model_routing', 'select', 'auto', ['kaggle', 'darvin'],
            '--vision / --no-vision', 'advanced', '控制 Pi 是否启用图像输入能力；Darvin 运行器无 --no-vision，视觉模型自动开启。', options=[{'value': 'auto', 'label': 'auto (按契约/模型自动)'}, {'value': 'on', 'label': 'on (强制开启)'}, {'value': 'off', 'label': 'off (强制关闭，仅 Kaggle 支持)'}],
        ),
        _param(
            'enable_platform', '开启 Kaggle 线上提交', 'tools_compliance', 'boolean', False, ['kaggle'],
            'submission.enabled', 'essential', '开启后按所选账号列表顺序自动切号提交（测试小号优先；勾选主号 zhitaoz 必须走强二次确认）。', options=[],
        ),
        _param(
            'disable_test_account_final', '禁止测试号自动 FINAL', 'tools_compliance', 'boolean', False, ['kaggle'],
            'submission.allow_test_account_final', 'standard', '开启后只保留已授权的 MID 提交，关闭时沿用赛题平台配置。', options=[],
        ),
        _param(
            'submission_accounts', '提交账号列表（有序）', 'tools_compliance', 'string_list', [], ['kaggle'],
            'submission.accounts', 'essential', '支持多选测试小号自动切号，也可显式勾选主号 zhitaoz（主号发车前强制红框二次确认）。', '包含主号 zhitaoz 时必须显式勾选确认声明并输入 zhitaoz。', options=[],
        ),
        _param(
            'allow_main_account_explicit_ack', '主号 zhitaoz 显式授权确认', 'tools_compliance', 'boolean', False, ['kaggle'],
            'submission.allow_main_account_explicit_ack', 'advanced', '仅当包含主号 zhitaoz 且通过前端红框二次确认时置为 true（模板保存时强制归零）。', '无显式 ack 时服务端与 Host 双重 fail-closed 拦截。', options=[],
        ),
        _param(
            'asset_policy', '资产准入策略', 'tools_compliance', 'string', 'auto', ['kaggle'],
            'asset_policy', 'standard', 'auto 使用所选赛题目录的 asset_policy.json。也可填绝对路径，留空关闭。', options=[],
        ),
        _param('asset_auto_enabled', '启用轮内自助资产自动核验放行（#259）', 'tools_compliance', 'boolean', True, ['kaggle'],
               'asset_controls.automatic_enabled', 'essential', '需要赛题资产准入策略。', options=[]),
        _param('asset_allow_remote_fetch', '允许 Host 经 17891 现场拉取本地未缓存公开 HF/Kaggle 资产（64G/192G 限额）',
               'tools_compliance', 'boolean', True, ['kaggle'], 'asset_controls.allow_remote_fetch', 'essential',
               '启用资产自动核验且有资产准入策略时生效。', options=[]),
        _param('batch_llm_enabled', '启用 Host 受控批量造数据/打标推理接口（默认关闭）', 'tools_compliance', 'boolean', False, ['kaggle', 'darvin'],
               'batch_llm.enabled', 'essential', '启用后可配置模型、接口及单轮限额。', options=[]),
        _param('batch_llm_endpoint', '批量推理接口 URL', 'tools_compliance', 'string', 'http://172.28.4.3:4000/v1/chat/completions', ['kaggle', 'darvin'],
               'batch_llm.endpoint_url', 'standard', 'Host 批量推理使用的 Chat Completions URL。', options=[]),
        _param('batch_llm_model', '批量推理模型', 'tools_compliance', 'string', 'qwen4-35b-a3b', ['kaggle', 'darvin'],
               'batch_llm.model', 'standard', '批量请求使用的模型。', options=[]),
        _param('batch_llm_max_requests', '批量推理单轮请求上限', 'tools_compliance', 'number', 500, ['kaggle', 'darvin'],
               'batch_llm.max_requests_per_run', 'standard', '单轮请求硬上限。', options=[], unit='次', min_val=1, max_val=50000, step=1),
        _param('batch_llm_max_cost_usd', '批量推理单轮费用上限', 'tools_compliance', 'number', 5.0, ['kaggle', 'darvin'],
               'batch_llm.max_cost_usd', 'standard', '单轮美元预算。', options=[], unit='USD', min_val=0.1, max_val=500.0, step=0.1),
        _param(
            'l1_search_enabled', 'L1 快搜（Host Web Search）', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.l1_search.enabled', 'essential', 'Kaggle 实盘默认开启宿主机代理快搜；容器仍保持网络隔离。', options=[],
        ),
        _param(
            'l1_max_calls_per_run', 'L1 单轮快搜调用上限', 'tools_compliance', 'number', 200, ['kaggle', 'darvin'],
            'network_research.l1_search.max_calls_per_run', 'standard', '单次实验允许触发的 L1 快搜最大调用次数。', options=[], unit='次', min_val=0, max_val=1000, step=10,
        ),
        _param(
            'search_profile', 'L1 快搜密钥 Profile', 'tools_compliance', 'select', 'none', ['kaggle', 'darvin'],
            'network_research.l1_search.search_env_file', 'standard', '选择宿主机脱敏搜索密钥 Profile。开启 L1 快搜时须选择有效配置。', options=[],
        ),
        _param(
            'fetch_enabled', '宿主机网页抓读 (rsi fetch)', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.fetch.enabled', 'essential', '开启宿主机代理只读网页/PDF 正文抓读（强制逐跳私网/回环/本机 IP SSRF fail-closed）。', options=[],
        ),
        _param(
            'paper_enabled', '宿主机论文检索 (rsi paper)', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.paper.enabled', 'essential', '开启宿主机代理学术论文与前向引文检索（arXiv + OpenAlex）。', options=[],
        ),
        _param(
            'l2_egress_enabled', 'L2 容器受控出网代理', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.l2_egress.enabled', 'essential', '实盘默认开启（泛公网经 17891 出网，强制保持内网/私网 IP 与遥测黑名单 fail-closed）；断网/研究线强制关闭。', '关闭泛公网开关时必须填写非空域名白名单（fail-closed），严禁使用 Codex 保留端口 17890。', options=[],
        ),
        _param(
            'l2_allow_public', 'L2 允许泛公网（免静态白名单）', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.l2_egress.allow_public', 'standard', '实盘默认开启：放行合规公网访问，同时强制保留私网/回环/本机 IP fail-closed 与 mobile.events.data.microsoft.com 遥测黑名单。', '设为 False 时退回严格域名白名单模式。', options=[],
        ),
        _param(
            'l2_proxy_url', 'L2 上游代理地址', 'tools_compliance', 'string', 'http://127.0.0.1:17891', ['kaggle', 'darvin'],
            'network_research.l2_egress.proxy_url', 'standard', '默认走 GPU16 Yunti 17891 代理，支持下拉预设或手动输入自定义 http(s)://host:port。', '仅允许 http/https + 合法 host:port，拒绝空白、控制字符、内嵌凭据与端口 17890。', options=[{'value': '', 'label': '不指定上游代理 (直连出口受白名单约束)'}, {'value': 'http://127.0.0.1:17891', 'label': 'GPU16 Yunti 代理 (http://127.0.0.1:17891)'}],
        ),
        _param(
            'l2_allowed_domains', 'L2 允许域名白名单', 'tools_compliance', 'string', '', ['kaggle', 'darvin'],
            'network_research.l2_egress.allowed_domains', 'standard', '逗号或换行分隔的域名列表（仅当关闭 l2_allow_public 泛公网模式时必填）。', 'l2_allow_public=False 且 L2 开启时必填。', options=[],
        ),
        _param(
            'enable_dr', 'L3 Deep Research 深度调研', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'network_research.l3_dr.enabled', 'essential', '实盘默认开启网页调研与盲问，单轮默认 10 次；关闭时不探测 18795。', '网关不可达时自动降级，不阻塞主跑轮。', options=[],
        ),
        _param(
            'dr_default_provider', 'L3 默认调研通道', 'tools_compliance', 'select', 'chatgpt_dr', ['kaggle', 'darvin'],
            'network_research.l3_dr.default_provider', 'essential', '默认通道必须在本轮开放通道内。', options=_DR_PROVIDER_OPTIONS,
        ),
        _param('dr_allowed_providers', 'L3 本轮开放通道', 'tools_compliance', 'string_list', list(_DR_PROVIDERS), ['kaggle', 'darvin'],
               'network_research.l3_dr.allowed_providers', 'essential', '至少选一路，并包含默认通道。', options=_DR_PROVIDER_OPTIONS),
        _param('dr_allow_follow_up', '允许网页端多轮追问（--keep-open / --conversation-url）', 'tools_compliance', 'boolean', True,
               ['kaggle', 'darvin'], 'network_research.l3_dr.allow_follow_up', 'essential', '允许在同一网页会话继续提问。', options=[]),
        _param(
            'dr_max_per_run', 'L3 单轮 DR 上限', 'tools_compliance', 'number', 10, ['kaggle', 'darvin'],
            'network_research.l3_dr.max_per_run', 'standard', '单次实验最多允许触发的 Deep Research 任务数（默认 10，0 表示禁用）。', options=[], unit='次', min_val=0, max_val=50, step=1,
        ),
        _param(
            'alt_worker_enabled', 'Director 专属异构智囊 (alt-worker)', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'alt_worker.enabled', 'essential', '实盘默认开启，直连 GPU16 8789 Phanthy Code API，仅 Director 可调，专用于选方向/破局构想/关键挑刺。', '宿主强制 director_only、每场次数上限与 /v1/quota 3000 积分底线，遇 402 自动降级不中断主跑轮。', options=[],
        ),
        _param(
            'alt_worker_model', '异构智囊模型 (alt-worker)', 'tools_compliance', 'select', 'claude-opus-5-5', ['kaggle', 'darvin'],
            'alt_worker.model', 'essential', '仅允许 Phanthy 8789 受控高智商模型；默认 claude-opus-5-5（Pro · 积分减半），可选 claude-fable-5-2（Ultra）。',
            options=[{'value': 'claude-opus-5-5', 'label': 'claude-opus-5-5（Pro · 积分减半 · 默认）'}, {'value': 'claude-fable-5-2', 'label': 'claude-fable-5-2（Ultra）'}],
        ),
        _param(
            'alt_worker_max_calls', '异构智囊单场硬调用上限', 'tools_compliance', 'number', 10, ['kaggle', 'darvin'],
            'alt_worker.max_calls_per_run', 'standard', '单场实盘允许调用 alt-worker 的硬上限（默认 10 次）。', options=[], unit='次', min_val=1, max_val=30, step=1,
        ),
        _param(
            'dr_max_per_day', 'L3 全站每日 DR 限额', 'tools_compliance', 'number', 50, ['kaggle', 'darvin'],
            'network_research.l3_dr.max_per_day', 'advanced', '跨所有运行的 UTC 每日 Deep Research 总配额。', options=[], unit='次', min_val=1, max_val=100, step=5,
        ),
        _param(
            'dr_timeout', 'L3 单次 DR 超时', 'tools_compliance', 'number', 2400, ['kaggle', 'darvin'],
            'network_research.l3_dr.timeout_sec', 'advanced', '单个 Deep Research 子任务硬超时。', options=[], unit='s', min_val=300, max_val=7200, step=300,
        ),
        _param(
            'dr_min_remaining', 'L3 最小剩余窗口门槛', 'tools_compliance', 'number', 600, ['kaggle', 'darvin'],
            'network_research.l3_dr.min_remaining_sec', 'advanced', '距离研究截止不足该秒数时拒绝新开 DR。', options=[], unit='s', min_val=0, max_val=3600, step=60,
        ),
        _param(
            'post_run_auto_u_local', '完赛自动触发 U-Local', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'post_run.auto_u_local', 'essential', '完赛钩子产出宿主机结算单，默认单次调用只读 Agent 重整经验树。', '通过宿主机校验的活树可供后续轮次只读带入；失败时仍产出宿主机摘要。', options=[],
        ),
        _param(
            'post_run_save_assets', '完赛保存可复用资产索引', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'post_run.save_assets', 'essential', '控制本轮核准制品是否保留为后轮可选的 REUSABLE_ASSETS 索引（关闭不删除原证据，需开启完赛复盘）。', options=[],
        ),
        _param(
            'post_run_notify', '完赛与异常告警提醒', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'post_run.notify_on_complete', 'essential', '默认开启：完赛或异常退出写入 completion_event.json 与告警流，并在 24020 看板顶部提醒。', options=[],
        ),
        _param(
            'frozen_snapshot', '宿主机代码冻结快照', 'tools_compliance', 'select', 'auto', ['kaggle'],
            'resources.frozen_snapshot', 'standard', '防止运行期间主仓库代码变动污染正在跑的 Host 进程。', '长跑关闭快照会有中途热改代码风险。', options=[{'value': 'auto', 'label': 'auto (≥1800s 自动开启)'}, {'value': 'on', 'label': 'on (强制冻结快照)'}, {'value': 'off', 'label': 'off (不冻结，不建议长跑)'}],
        ),
        _param(
            'default_skills', '加载核心方法论 Skills', 'tools_compliance', 'boolean', True, ['kaggle', 'darvin'],
            'resources.default_skills / --no-default-skills', 'advanced', '自动挂载 rsi-skills-2.0.0 核心竞赛方法论技能包（含 GOAL.md 与实盘离线先例 tools/prior-art）。', options=[],
        ),
        _param(
            'final_slots', '终选槽位数', 'tools_compliance', 'number', 2, ['kaggle'],
            'target.final_slots', 'advanced', '封存时去重保留的异质终选候选槽位数（Kaggle 默认 2）。', options=[], unit='槽', min_val=1, max_val=3, step=1,
        ),
    ]


_PARAM_SCHEMA_LIST = build_param_schema()
_PARAM_BY_KEY: Dict[str, Dict[str, Any]] = {p["key"]: p for p in _PARAM_SCHEMA_LIST}


def _coerce_param(meta: Dict[str, Any], raw: Any) -> Any:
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
            if key == "dr_allowed_providers":
                clean_it = _normalize_dr_provider(it, key)
            if clean_it not in seen_items:
                seen_items.add(clean_it)
                out_list.append(clean_it)
        return out_list
    if ptype == "json":
        if raw is None:
            return []
        parsed = raw
        if isinstance(raw, str):
            raw_s = raw.strip()
            if not raw_s:
                return []
            try:
                parsed = json.loads(raw_s)
            except ValueError as exc:
                raise ValueError(f"invalid_json:{key}") from exc
        if key == "memory_sources":
            if not isinstance(parsed, list):
                raise ValueError("invalid_memory_sources:must_be_list")
            out_mem: List[Dict[str, Any]] = []
            seen_sids: set[str] = set()
            for item in parsed:
                if not isinstance(item, dict):
                    raise ValueError("invalid_memory_sources:item_not_dict")
                if any(k not in ("source_id", "parts") for k in item.keys()):
                    raise ValueError("invalid_memory_sources:forbidden_private_key")
                sid = str(item.get("source_id") or "").strip()
                if not sid or sid in seen_sids:
                    raise ValueError(f"invalid_memory_sources:bad_source_id:{sid}")
                raw_parts = item.get("parts")
                if not isinstance(raw_parts, list) or not raw_parts:
                    raise ValueError(f"invalid_memory_sources:empty_parts:{sid}")
                clean_parts: List[str] = []
                for p in raw_parts:
                    ps = str(p).strip()
                    if ps not in _MEMORY_PARTS_SET:
                        raise ValueError(f"invalid_memory_sources:bad_part:{ps}")
                    if ps not in clean_parts:
                        clean_parts.append(ps)
                seen_sids.add(sid)
                out_mem.append({"source_id": sid, "parts": clean_parts})
            return out_mem
        return parsed
    if ptype == "select":
        if raw is None:
            s = ""
        elif isinstance(raw, str):
            s = raw.strip()
        else:
            raise ValueError(f"invalid_select:{key}")
        if key == "dr_default_provider":
            return _normalize_dr_provider(s, key)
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
    elif key == "asset_policy" and s not in ("", "auto") and not Path(s).is_absolute():
        raise ValueError("asset_policy_requires_absolute_path")
    return s


def _normalize_dr_provider(value: str, key: str) -> str:
    name = value.strip().lower()
    name = _DR_PROVIDER_ALIASES.get(name, name)
    if name not in _DR_PROVIDERS:
        raise ValueError(f"invalid_option:{key}")
    return name


def _compute_inactive_param_keys(
    target: Dict[str, Any],
    resolved: Dict[str, Any],
    startpoint: Dict[str, Any],
) -> set[str]:
    """Identify supported keys that do not take effect under current selections so confirm table stays 100% truthful."""
    inactive: set[str] = set()
    line = target["line"]
    rk = target["runner_kind"]
    if not resolved.get("tree_enabled") or resolved.get("dev_brief_id") != "none":
        inactive.add("tree_source_id")
    if resolved.get("start_mode") != "resume":
        inactive.add("resume_run_id")
    else:
        inactive.update({"memory_sources", "memory_delivery_mode"})
    if not resolved.get("post_run_auto_u_local", True):
        inactive.update({"tree_writeback_enabled", "post_run_save_assets"})
    if resolved.get("gpu_borrow_mode") == "cpu_dynamic_borrow":
        inactive.update({"gpus", "gpu_indices"})
    else:
        inactive.add("gpu_borrow_max_concurrent_jobs")
        if resolved.get("gpu_enabled") is False:
            inactive.update({"gpus", "gpu_indices", "min_free_gib"})
    if not resolved.get("subagent_enabled", True):
        inactive.update({"subagent_model", "subagent_route_mode", "subagent_upstream", "subagent_gateway_profile", "subagent_thinking", "subagent_max_cost_usd"})
    elif line == "kaggle" and resolved.get("subagent_upstream") not in ("gateway", "pool_routing"):
        inactive.update({"subagent_gateway_profile", "subagent_max_cost_usd"})
    elif str(resolved.get("subagent_route_mode") or "") in (ROUTE_SUBSCRIPTION_ONLY, ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_PERSONAL_ONLY):
        inactive.add("subagent_gateway_profile")
    if line == "darvin" and resolved.get("model") != astra63.MODEL:
        inactive.add("quota_limit")
    if resolved.get("auth_mode") == "subscription":
        if line == "kaggle" and resolved.get("quota_policy") != "fallback_gateway":
            inactive.add("gateway_profile")
        if line == "darvin":
            inactive.add("gateway_profile")
            if resolved.get("model") != astra63.MODEL:
                inactive.add("max_cost_usd")
    elif line == "kaggle":
        inactive.update({"quota_policy", "quota_limit"})
    if not resolved.get("l1_search_enabled", False):
        inactive.update({"l1_max_calls_per_run", "search_profile"})
    if not resolved.get("l2_egress_enabled", False):
        inactive.update({"l2_allow_public", "l2_proxy_url", "l2_allowed_domains"})
    elif resolved.get("l2_allow_public", False):
        inactive.add("l2_allowed_domains")
    if not resolved.get("enable_dr", False):
        inactive.add("dr_max_per_run")
    if not resolved.get("enable_dr", False) or resolved.get("dr_max_per_run") == 0:
        inactive.update({"dr_default_provider", "dr_allowed_providers", "dr_allow_follow_up", "dr_max_per_day", "dr_timeout", "dr_min_remaining"})
    if not resolved.get("batch_llm_enabled"):
        inactive.update(_BATCH_LLM_PARAMS)
    if not resolved.get("alt_worker_enabled", False):
        inactive.update({"alt_worker_model", "alt_worker_max_calls"})
    if line == "kaggle":
        if not resolved.get("asset_policy"):
            inactive.update({"asset_auto_enabled", "asset_allow_remote_fetch"})
        elif not resolved.get("asset_auto_enabled", True):
            inactive.add("asset_allow_remote_fetch")
        if not resolved.get("enable_platform", False):
            inactive.update({"submission_accounts", "allow_main_account_explicit_ack", "disable_test_account_final"})
        else:
            accts = resolved.get("submission_accounts") or []
            if _KAGGLE_MAIN_ACCOUNT not in accts:
                inactive.add("allow_main_account_explicit_ack")
    if rk == "darvin_word_delivery_gen2":
        inactive.update({"auth_mode", "worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib"})
    return inactive


_BORROW_POOL_80G_HOSTS = frozenset({"gpu52", "gpu81", "gpu16", "gpu03"})
_BORROW_BAD_CARDS: Dict[str, frozenset] = {"gpu16": frozenset({2})}
_BORROW_SELF_USERS = frozenset({"zengzhitao"})
_BORROW_MAX_UTIL_PCT, _BORROW_LARGE_GPU_THRESHOLD_GB = 65.0, 40.0
_BORROW_MIN_FREE_LARGE_GB, _BORROW_MIN_FREE_SMALL_GB = 12.0, 8.0
_BORROW_MAX_SHARE_PROCS, _BORROW_EMPTY_USED_MAX_GB, _BORROW_EMPTY_UTIL_MAX_PCT = 3, 2.0, 5.0


def _borrow_default_min_free_gib() -> float:
    """Default borrow VRAM floor for cross-host dynamic borrowing (independent of CPU container host)."""
    return _BORROW_MIN_FREE_LARGE_GB


def _borrow_min_free_floor_gib(_worker: str = "") -> float:
    """Minimum allowed borrow VRAM floor across candidate sizes (24G >=8 GiB; 80G cards always enforce >=12 GiB in Host)."""
    return _BORROW_MIN_FREE_SMALL_GB


def _build_borrow_gpu_checks(
    *,
    worker: str,
    allow_idle: bool,
    min_free_gib: Any,
    machines: Sequence[Dict[str, Any]],
    cockpit_available: bool,
    max_concurrent_jobs: int = 1,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    b_floor = _borrow_min_free_floor_gib(worker)
    b_min = float(min_free_gib if min_free_gib is not None else _borrow_default_min_free_gib())
    if b_min < b_floor:
        out.append({"id": "gpu_borrow_min_free_floor", "label": "动态借卡显存下限校验（宽档）", "status": "fail", "detail": f"宽档动态借卡显存下限不得低于 {b_floor:g} GiB（Host 按实际候选卡大小强制 80G ≥12 GiB / 24G ≥8 GiB），当前设定 {b_min:g} GiB 低于下限（fail-closed）。"})
    allow_lbl = "true（开放宽档三顺位拼卡：纯空卡 → 自用 zengzhitao 留 4G+1.5G → 他人/闲时卡留 6G+1.5G；util<65%，80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存/高算力/≥4 进程扎堆卡）" if allow_idle else "false（安全默认仅借第 1 顺位纯空卡）"
    has_cockpit = bool(cockpit_available and machines)
    pool_summary = _summarize_4016_borrow_pool(machines) if has_cockpit else "4016 实时显存暂不可达（运行时由 rsi gpu probe 实时探测四机可借卡池）"
    eff_80 = max(_BORROW_MIN_FREE_LARGE_GB, b_min)
    eff_24 = max(_BORROW_MIN_FREE_SMALL_GB, b_min)
    conc_val = max(1, int(max_concurrent_jobs or 1))
    out.append({"id": "gpu_capacity", "label": "纯 CPU 起主容器 · 跨机动态借卡（不锁整卡）", "status": "pass" if has_cockpit else "warn", "detail": f"主容器运行于 {worker}（纯 CPU，不占整卡租约），按需经 rsi gpu run 跨机借卡（并发上限 {conc_val} 任务，支持多机多卡并行）；借卡显存下限 {b_min:g} GiB（实际候选卡生效：80G ≥{eff_80:g} GiB / 24G ≥{eff_24:g} GiB）；默认 allow_idle_serving={allow_lbl}；{pool_summary}。"})
    return out


def _summarize_4016_borrow_pool(machines: Sequence[Dict[str, Any]]) -> str:
    """Read-only summary of Cockpit 4016 80G borrow pool under unified wide-tier 3-priority policy (fail-closed when processes missing)."""
    online_hosts = empty_cards = self_shared_cards = other_shared_cards = busy_cards = total_cards = missing_proc_cards = 0
    for m in machines:
        if not isinstance(m, dict) or str(m.get("status") or "").lower() != "online":
            continue
        mid, name = str(m.get("machine_id") or "").lower(), str(m.get("name") or "").lower()
        h_name = "gpu16" if (mid == "local" or name == "gpu16") else (name or mid)
        if h_name not in _BORROW_POOL_80G_HOSTS:
            continue
        online_hosts += 1
        bad_set = _BORROW_BAD_CARDS.get(h_name, frozenset())
        for pos, g in enumerate(m.get("gpus") or ()):
            if not isinstance(g, dict):
                continue
            raw_idx = g.get("index")
            g_idx = int(raw_idx) if isinstance(raw_idx, int) or (isinstance(raw_idx, str) and raw_idx.isdecimal()) else pos
            tot_mb, used_mb = float(g.get("memory_total_mb") or 0.0), float(g.get("memory_used_mb") or 0.0)
            if g_idx in bad_set or tot_mb <= 0.0:
                continue
            total_cards += 1
            util_pct = float(g.get("utilization_pct") if g.get("utilization_pct") is not None else (g.get("util_pct") or 0.0))
            tot_gb, used_gb, free_gb = tot_mb / 1024.0, used_mb / 1024.0, max(0.0, (tot_mb - used_mb) / 1024.0)
            min_free_floor = _BORROW_MIN_FREE_LARGE_GB if tot_gb >= _BORROW_LARGE_GPU_THRESHOLD_GB else _BORROW_MIN_FREE_SMALL_GB
            has_procs = "processes" in g and isinstance(g.get("processes"), list)
            procs = [p for p in (g.get("processes") or ()) if isinstance(p, dict)] if has_procs else []
            low_vram_busy = bool(g.get("busy")) and used_mb < (_BORROW_EMPTY_USED_MAX_GB * 1024.0)
            if has_procs:
                if not procs:
                    if not low_vram_busy and used_gb < _BORROW_EMPTY_USED_MAX_GB and util_pct < _BORROW_EMPTY_UTIL_MAX_PCT and free_gb >= min_free_floor:
                        empty_cards += 1
                    else:
                        busy_cards += 1
                elif util_pct < _BORROW_MAX_UTIL_PCT and len(procs) <= _BORROW_MAX_SHARE_PROCS and free_gb >= min_free_floor:
                    if all(str(p.get("owner") or p.get("user") or "").strip().lower() in _BORROW_SELF_USERS for p in procs):
                        self_shared_cards += 1
                    else:
                        other_shared_cards += 1
                else:
                    busy_cards += 1
            elif not bool(g.get("busy")) and used_gb < _BORROW_EMPTY_USED_MAX_GB and util_pct < _BORROW_EMPTY_UTIL_MAX_PCT and free_gb >= min_free_floor:
                empty_cards += 1
            else:
                # Fail-closed: when Cockpit cache strips `processes`, never classify used>=2G / busy cards as shareable (could be orphan VRAM or crowded).
                busy_cards += 1
                if used_gb >= _BORROW_EMPTY_USED_MAX_GB or bool(g.get("busy")):
                    missing_proc_cards += 1
    proc_note = f"（其中 {missing_proc_cards} 张缺进程明细已按不可拼 fail-closed）" if missing_proc_cards else ""
    return (
        f"4016 集群概况：{online_hosts} 机在线（80G 借卡池 {total_cards} 卡有效，已剔除故障卡与池外节点），"
        f"纯空卡 {empty_cards} 张、自用可拼 {self_shared_cards} 张、他人可拼 {other_shared_cards} 张、不可拼/忙卡 {busy_cards} 张{proc_note}"
    )


def _resolve_darvin_judge_preset(
    preset_id: Optional[str],
    *,
    secrets_dir: Path,
    phanthy_api_key_file: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve a Darvin judge preset ID to its URL, model, and host-only read-only key file (never returns secret)."""
    pid = str(preset_id or "").strip()
    spec = _DARVIN_JUDGE_PRESET_SPECS.get(pid)
    if spec is None:
        return None
    if spec["key_format"] == "raw":
        key_file = Path(phanthy_api_key_file).expanduser() if phanthy_api_key_file is not None else Path(spec["api_key_file"]).expanduser()
    else:
        key_file = (Path(secrets_dir) / Path(spec["api_key_file"]).name).expanduser()
    return {
        "id": pid,
        "label": spec["label"],
        "base_url": spec["base_url"],
        "model": spec["model"],
        "key_format": spec["key_format"],
        "api_key_file": key_file,
    }


def _build_darvin_judge_extra_argv(
    preset_id: Optional[str],
    *,
    secrets_dir: Path,
    phanthy_api_key_file: Optional[Path] = None,
) -> List[str]:
    """Build non-secret CLI override flags (`--judge-preset`, `--judge-model`, `--judge-base-url`, `--judge-api-key-file`)."""
    jp = _resolve_darvin_judge_preset(preset_id, secrets_dir=secrets_dir, phanthy_api_key_file=phanthy_api_key_file)
    if jp is None:
        return []
    return [
        "--judge-preset", str(jp["id"]),
        "--judge-model", str(jp["model"]),
        "--judge-base-url", str(jp["base_url"]),
        "--judge-api-key-file", str(jp["api_key_file"]),
    ]


def _check_darvin_judge_preset(
    preset_id: Optional[str],
    *,
    secrets_dir: Path,
    phanthy_api_key_file: Optional[Path] = None,
    inspect_env_var_names: Any = None,
    gw_key_vars: Any = (),
) -> Tuple[Dict[str, str], Optional[Path]]:
    """Validate selected Darvin judge preset URL and local read-only key file without ever exposing secret contents."""
    jp_id = str(preset_id or "").strip()
    jp = _resolve_darvin_judge_preset(jp_id, secrets_dir=secrets_dir, phanthy_api_key_file=phanthy_api_key_file)
    if jp is None:
        return (
            {"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "fail", "detail": f"未知的裁判预设 ID：{jp_id!r}（fail-closed）。"},
            None,
        )
    kf = Path(jp["api_key_file"])
    url_ok = str(jp["base_url"]).startswith(("http://", "https://"))
    key_ok, key_err = False, ""
    if not url_ok:
        key_err = f"无效的裁判 URL: {jp['base_url']}"
    elif kf.is_symlink() or not kf.is_file():
        key_err = f"缺失本地裁判密钥文件: {kf}"
    elif jp["key_format"] == "dotenv":
        vnames = inspect_env_var_names(kf) if inspect_env_var_names is not None else set()
        if set(vnames) & (set(gw_key_vars) | {"DARVIN_JUDGE_API_KEY"}):
            key_ok = True
        else:
            key_err = f"裁判 dotenv 文件缺少有效 API KEY 变量: {kf.name}"
    else:
        try:
            non_empty = [ln.strip() for ln in kf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]
            key_ok = bool(non_empty)
            if not key_ok:
                key_err = f"本地裁判密钥文件为空: {kf}"
        except OSError:
            key_err = f"本地裁判密钥文件不可读: {kf}"
    if key_ok:
        return (
            {"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "pass", "detail": f"预设={jp['id']} · 模型={jp['model']} · URL={jp['base_url']} · 密钥文件就绪 ({kf.name}，已脱敏)"},
            kf,
        )
    return (
        {"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "fail", "detail": f"裁判预设 {jp['id']} 校验失败：{key_err}（fail-closed）。"},
        None,
    )
