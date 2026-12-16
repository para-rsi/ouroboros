"""Consolidated Launcher parameter schema, Astra63 binding rules, and pure validators."""

from __future__ import annotations

import contextlib
import copy
from decimal import Decimal, InvalidOperation
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse

from board.config import load_board_contract
from board.ouroboros import GEN2_ACTIVE_PHASES, GEN2_TERMINAL_PHASES
from board.quota import (
    DEFAULT_PERSONAL_RESERVE_CREDITS, MAX_PERSONAL_RESERVE_CREDITS, ROUTE_MODE_LABELS,
    ROUTE_PERSONAL_ONLY, ROUTE_PERSONAL_THEN_RSI, ROUTE_PERSONAL_THEN_SUBSCRIPTION,
    ROUTE_RSI_ONLY, ROUTE_SUBSCRIPTION_ONLY,
)


class _Astra63:
    ROOT = Path.home() / ".local/state/gen2-model-bindings/astra63-v3"
    MODEL, BASE = "gpt-6.3-astra", "gpt-6.2-astra"
    OPTION = {"value": MODEL, "label": MODEL + " (订阅主控 · pause)"}

    @classmethod
    def valid(cls, doc: Any, model: str = MODEL) -> bool:
        try:
            b = doc["model_budget"]
            p, a = b["pricing"], b["allowed_models"]
            return (doc["auth_mode"] == "subscription" and doc["pi_api"] == "openai-responses" and doc["model"] == p["model"] == model and isinstance(a, list) and a.count(model) == 1 and all(isinstance(x, str) and x for x in a) and not p.get("allowed_models") and not p.get("accepted_models") and doc["context_window"] == p["context_window"] == 272000 and p["max_output_tokens"] == 32768 and all(Decimal(str(p[k])) == 0 for k in ("input_per_million", "output_per_million", "cached_input_per_million", "cache_write_per_million")) and b.get("subagent_model") not in (cls.BASE, cls.MODEL) and (not b.get("subagent_model") or b["subagent_model"] in a))
        except (KeyError, TypeError, AttributeError, InvalidOperation):
            return False

    @classmethod
    def derive(cls, doc: Dict[str, Any]) -> Dict[str, Any]:
        if not cls.valid(doc, cls.BASE) or cls.MODEL in doc["model_budget"]["allowed_models"]:
            raise ValueError("astra63_incompatible_base")
        res = copy.deepcopy(doc)
        b = res["model_budget"]
        res["model"] = b["pricing"]["model"] = cls.MODEL
        b["allowed_models"][b["allowed_models"].index(cls.BASE)] = cls.MODEL
        return res

    @classmethod
    def binding(cls, path: Optional[Path], doc: Dict[str, Any]) -> Optional[Path]:
        from board.launcher.store import _read_json_safe, _safe_resolve_under
        if not path:
            return None
        if cls.valid(doc):
            return path
        if bound := _safe_resolve_under(cls.ROOT / path.parent.name / "kaggle_contract.json", [cls.ROOT], expect="file"):
            with contextlib.suppress(ValueError):
                if _read_json_safe(bound) == cls.derive(doc):
                    return bound
        return None

    @staticmethod
    def valid_quota(value: Any) -> bool:
        with contextlib.suppress(InvalidOperation):
            return (n := Decimal(str(value))).is_finite() and 0 <= n <= 100 and n == int(n)
        return False

    @staticmethod
    def subscription_target(target: Dict[str, Any]) -> bool:
        return target["line"] == "darvin" and target["capabilities"].get("astra63", False)

    @classmethod
    def declared(cls, spec: Dict[str, Any]) -> bool:
        d = spec.get("defaults") or {}
        return spec.get("subscription_models") == [cls.MODEL] and spec.get("auth_mode_locked") is None and d.get("auth_mode") == "gateway" and d.get("model") != cls.MODEL


astra63 = _Astra63

_SAFE_LABEL_RE, _SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{0,32}$"), re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_UNIT_RE, _SAFE_PLAN_ID_RE = re.compile(r"^[A-Za-z0-9@._:-]{1,160}$"), re.compile(r"^lplan-[0-9a-f]{16}$")
_SAFE_ACCOUNT_RE, _SAFE_DOMAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"), re.compile(r"^(?=.{1,253}$)(?:\*\.)?[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$", re.ASCII)
_GPU_INDICES_RE, _INT_STR_RE = re.compile(r"^\d+(?:,\d+)*$"), re.compile(r"^[+-]?\d+$")
_KAGGLE_MAIN_ACCOUNT, _DEFAULT_PROXY_URL = "zhitaoz", "http://127.0.0.1:17891"
_DEFAULT_NO_PROXY = "localhost,127.0.0.1,oneapi.4pd.io,nexus.4pd.io,gitlab.4pd.io,contest.4pd.io,10.*,172.*,::1"
_DEFAULT_DR_HEALTH_URL, _DEFAULT_WEB_RESEARCH_BIN = "http://127.0.0.1:18795/health", Path.home() / ".local/bin/web-research"
_RESERVED_PROXY_PORTS, _PROFILE_SCHEMA_VERSION, _PLAN_TTL_SECONDS = frozenset({17890}), "gen2-profile/v1", 900.0
_ACTIVE_PHASES, _TERMINAL_PHASES = set(GEN2_ACTIVE_PHASES), set(GEN2_TERMINAL_PHASES)

_DR_PROVIDER_OPTIONS = [{"value": v, "label": l} for v, l in (("chatgpt_dr", "ChatGPT 6 Pro 深度研究 · 联网"), ("chatgpt_pro", "ChatGPT 6 Pro 纯长思考 · 不联网"), ("gemini_dr", "Gemini 4 Neon 高思考深度研究 · 联网"), ("gemini_chat", "Gemini 4 Neon 高思考纯对话 · 不联网 · 零删除保护"), ("gpt_researcher", "GPT-Researcher 开源快深研 · 宿主机联网 · 自动兜底"))]
_DR_PROVIDERS, _DR_PROVIDER_ALIASES = tuple(o["value"] for o in _DR_PROVIDER_OPTIONS), {"chatgpt": "chatgpt_dr", "gemini": "gemini_dr", "gptr": "gpt_researcher", "gpt-researcher": "gpt_researcher"}
_BATCH_LLM_PARAMS = ("batch_llm_endpoint", "batch_llm_model", "batch_llm_max_requests", "batch_llm_max_cost_usd")

_BOARD_CONTRACT = load_board_contract()
_CARRYOVER_MOUNT_TOKENS, _TC = tuple(_BOARD_CONTRACT["purity"]["carryover_mount_tokens"]), _BOARD_CONTRACT["timeouts"]
_TIMEOUT_BOUNDS = {k: {"min": int(v["min"]), "max": int(v["max"])} for k, v in _TC["bounds"].items()}
_LINE_DEFAULT_TIMEOUTS = {k: {"score_timeout": int(v["score_timeout"]), "delivery_timeout": int(v["delivery_timeout"])} for k, v in _TC["line_defaults"].items()}
_TASK_TIMEOUT_TABLE = {str(k).lower(): {"score_timeout": int(v["score_timeout"]), "delivery_timeout": int(v["delivery_timeout"])} for k, v in _TC["task_overrides"].items()}
_L2_PROXY_PRESETS = [{"value": "", "label": "不指定上游代理 (直连出口受白名单约束)"}, {"value": "http://127.0.0.1:17891", "label": "GPU16 Yunti 代理 (http://127.0.0.1:17891)"}]
_DEFAULT_DARVIN_JUDGE_PRESET = "phanthy_gpt62_sol"
_DARVIN_JUDGE_PRESET_SPECS = {
    v: {"value": v, "label": l, "base_url": u, "api_key_file": kf, "key_format": fmt, "model": m}
    for v, l, u, kf, fmt, m in (
        ("phanthy_gpt62_sol", "PhanthyCode · gpt-6.2-sol（免费日积分 · 默认推荐，与原裁判同款）", "http://127.0.0.1:8789/v1", "~/.config/phanthy-local-api/api-key", "raw", "gpt-6.2-sol"),
        ("phanthy_ds1017", "PhanthyCode · deepseek-v4.1-flash-1017（免费日积分 · 极省积分）", "http://127.0.0.1:8789/v1", "~/.config/phanthy-local-api/api-key", "raw", "deepseek-v4.1-flash-1017"),
        ("phanthy_sonnet55", "PhanthyCode · claude-sonnet-5-5（免费日积分 · Claude 视觉）", "http://127.0.0.1:8789/v1", "~/.config/phanthy-local-api/api-key", "raw", "claude-sonnet-5-5"),
        ("gpu03_pr_o_62_sol", "GPU03 网关 · phanrouter-PR-O-6.2-sol（原默认网关）", "http://172.28.4.3:4000/v1", "~/.config/rsi-secrets/rsi-research-provider.env", "dotenv", "phanrouter-PR-O-6.2-sol"),
        ("gpu03_ds1017", "GPU03 网关 · phanrouter-deepseek-v4.1-flash-1017", "http://172.28.4.3:4000/v1", "~/.config/rsi-secrets/rsi-research-provider.env", "dotenv", "phanrouter-deepseek-v4.1-flash-1017"),
    )
}
_DARVIN_JUDGE_PRESET_OPTIONS = [{"value": s["value"], "label": s["label"]} for s in _DARVIN_JUDGE_PRESET_SPECS.values()]
_ALLOWED_PREFLIGHT_KEYS = {"line", "target_id", "mode", "values", "overrides", "visible_keys"}
_ALLOWED_START_KEYS = _ALLOWED_PREFLIGHT_KEYS | {"plan_id", "plan_hash", "allow_warnings", "allow_main_account_explicit_ack", "main_account_confirm_text"}
_INT_PARAM_KEYS = {"seconds", "seal_buffer", "max_requests", "score_timeout", "delivery_timeout", "eval_concurrency", "crash_limit", "gpus", "gpu_borrow_max_concurrent_jobs", "cpus", "memory_gib", "shm_gib", "pids", "l1_max_calls_per_run", "dr_max_per_run", "dr_max_per_day", "dr_timeout", "dr_min_remaining", "alt_worker_max_calls", "batch_llm_max_requests", "final_slots", "context_reset_interval_min", "context_reset_context_tokens", "personal_reserve_credits"}
_PRIVATE_PROFILE_KEYS, _MEMORY_PARTS_SET = frozenset({"memory_bindings", "memory_tree_path"}), frozenset({"delivery", "brief", "tree", "materials", "skills"})
_SECRET_FIELD_SUBSTRINGS = ("api_key", "secret", "token", "password", "authorization", "credential")
_PARAM_GROUPS = [{"id": gid, "label": lbl, "order": idx} for idx, (gid, lbl) in enumerate((("task_start", "任务标识与镜像"), ("time_budget", "时间与预算"), ("compute_gpu", "机器与显卡"), ("model_routing", "模型与路由"), ("tools_compliance", "外挂能力与合规")), 1)]
_KNOWN_MODELS = [{"value": v, "label": l} for v, l in (("gpt-6.2-astra", "gpt-6.2-astra (主控推荐)"), ("phanrouter-PR-O-6.2-sol", "phanrouter-PR-O-6.2-sol (Gateway Sol)"), ("gpt-6.2-sol", "gpt-6.2-sol"), ("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1214 (个人池推荐 · 溢流回退 1017)"), ("phanrouter-deepseek-v4.1-flash-1017", "phanrouter-deepseek-v4.1-flash-1017 (轻量副手)"), ("deepseek-v4-1-flash-261017", "deepseek-v4-1-flash-261017"))]
_THINKING_OPTIONS = [{"value": v, "label": v} for v in ("minimal", "low", "medium", "high", "max")]
_WORKER_OPTIONS = [{"value": v, "label": l} for v, l in (("auto", "auto (自动选卡)"), ("gpu16", "GPU16 (A100 80G)"), ("gpu52", "GPU52 (H100 80G)"), ("gpu03", "GPU03 (A100 80G)"), ("gpu81", "GPU81 (A100 80G)"), ("gpu224", "GPU224 (RTX 3090 24G)"))]

_OPT_MAP = {
    "start_mode": [{"value": "warm", "label": "基于已有起点开新轮 (warm)"}, {"value": "greenfield", "label": "从零重跑 · 无历史 (greenfield)"}, {"value": "resume", "label": "接续中断的运行 (resume)"}],
    "memory_delivery_mode": [{"value": "manual", "label": "手动指定起点 (manual)"}, {"value": "best_selected", "label": "按所选来源自动匹配同尺已验证冠军 (best_selected)"}],
    "early_finish": [{"value": "deny", "label": "deny (禁止早退，跑满窗口)"}, {"value": "allow", "label": "allow (允许 Agent 主动 finish)"}],
    "worker": _WORKER_OPTIONS,
    "gpu_borrow_mode": [{"value": "dedicated", "label": "整卡独占模式 · 锁整张 GPU"}, {"value": "cpu_dynamic_borrow", "label": "纯 CPU + 跨机动态借卡 · 不锁整张卡"}],
    "auth_mode": [{"value": "subscription", "label": "subscription (ChatGPT 订阅通道)"}, {"value": "gateway", "label": "gateway (独立 API 网关)"}],
    "model": list(_KNOWN_MODELS) + [_Astra63.OPTION], "thinking": _THINKING_OPTIONS,
    "judge_preset": _DARVIN_JUDGE_PRESET_OPTIONS,
    "judge_route_mode": [{"value": k, "label": ROUTE_MODE_LABELS[k]} for k in (ROUTE_PERSONAL_THEN_RSI, ROUTE_PERSONAL_ONLY, ROUTE_RSI_ONLY)],
    "subagent_model": _KNOWN_MODELS,
    "subagent_route_mode": [{"value": k, "label": ROUTE_MODE_LABELS[k]} for k in (ROUTE_PERSONAL_THEN_RSI, ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_SUBSCRIPTION_ONLY, ROUTE_RSI_ONLY, ROUTE_PERSONAL_ONLY)],
    "subagent_upstream": [{"value": "gateway", "label": "gateway (独立 API 网关)"}, {"value": "pool_routing", "label": "pool_routing (配额感知分流)"}, {"value": "subscription", "label": "subscription (Codex 订阅池)"}, {"value": "inherit", "label": "inherit (复用主通道)"}],
    "subagent_thinking": _THINKING_OPTIONS,
    "quota_policy": [{"value": "pause", "label": "pause (触顶自动暂停等待)"}, {"value": "fallback_gateway", "label": "fallback_gateway (自动切备用网关)"}],
    "vision": [{"value": "auto", "label": "auto (按契约/模型自动)"}, {"value": "on", "label": "on (强制开启)"}, {"value": "off", "label": "off (强制关闭，仅 Kaggle 支持)"}],
    "l2_proxy_url": _L2_PROXY_PRESETS, "dr_default_provider": _DR_PROVIDER_OPTIONS, "dr_allowed_providers": _DR_PROVIDER_OPTIONS,
    "alt_worker_model": [{"value": "claude-opus-5-5", "label": "claude-opus-5-5（Pro · 积分减半 · 默认）"}, {"value": "claude-fable-5-2", "label": "claude-fable-5-2（Ultra）"}],
    "frozen_snapshot": [{"value": "auto", "label": "auto (≥1800s 自动开启)"}, {"value": "on", "label": "on (强制冻结快照)"}, {"value": "off", "label": "off (不冻结，不建议长跑)"}],
    "default_skills_dir": [
        {"value": "", "label": "默认 (rsi-skills-2.0.4 · 当前默认)"},
        {"value": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills", "label": "rsi-skills-2.0.4 (GOAL 精简版)"},
        {"value": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills", "label": "rsi-skills-2.0.2 (一键回退旧默认)"},
        {"value": "/mnt/zt/disk4/runtimes/rsi-skills-2.0.3/skills", "label": "rsi-skills-2.0.3 (含 external2026 工具)"},
    ],
}

_PARAM_SPECS = (
    ("start_mode", "启动方式", "task_start", "select", "warm", "KD", "startpoint.mode", "essential", "选择开新轮（带起点代码）、从零重跑（空白骨架无历史），或接续上次未封存的运行。", {"risk_hint": "接续中断运行会锁定原配置，不可中途修改策略。"}),
    ("startpoint_id", "初始代码与规则包", "task_start", "select", "", "KD", "startpoint.startpoint_id", "essential", "决定开局给 Agent 的初始代码 (T0)、评测规则与附带只读参考目录。", {}),
    ("resume_run_id", "要接续的历史运行", "task_start", "select", "", "KD", "startpoint.resume_run_dir", "essential", "仅列出未封存、已退出且原配置完整的历史运行。", {}),
    ("dev_brief_id", "带入上轮宿主机结算单", "task_start", "select", "none", "KD", "startpoint.dev_brief_next_path", "essential", "选择历史运行的只读宿主机权威结算单（DEV_BRIEF_NEXT.md）。", {"risk_hint": "附加交接事实，不覆盖任务包 DEV_BRIEF.md。"}),
    ("tree_source_id", "单独选择历史树", "task_start", "select", "none", "KD", "startpoint.tree_path", "essential", "选择结算单时只允许同轮经验树。", {}),
    ("tree_enabled", "带入赛题长期经验树", "task_start", "boolean", False, "KD", "startpoint.tree_enabled", "essential", "开局给 Agent 看这道题跨多轮积累的经验总表（TREE.md）；从零重跑默认关闭。", {}),
    ("tree_writeback_enabled", "完赛后更新经验树（供下轮用）", "task_start", "boolean", True, "KD", "startpoint.tree_writeback_enabled", "standard", "跑完后把本轮新经验写成 TREE_NEXT.md 留给下一轮（不改写旧文件）。仅写入本轮 u-local，需开启完赛复盘。", {}),
    ("isolate_cache", "屏蔽历史参考目录与旧缓存", "task_start", "boolean", False, "KD", "startpoint.isolate_cache", "standard", "开启后隐藏契约里的 history / handoff / prior 等历史参考目录，也不复用旧缓存；从零重跑默认开启。", {}),
    ("memory_sources", "指定同题历史来源（有序多选）", "task_start", "json", [], "KD", "memory.sources", "essential", "仅限同题白名单来源，按选择顺序指定每轮带入的交付、结算、经验树、资料或专用 Skill，禁止跨题与隐式抓取全局最新。", {}),
    ("memory_delivery_mode", "开局最优交付选择方式", "task_start", "select", "manual", "KD", "memory.delivery_mode", "essential", "手动沿用所选起点，或按所选来源自动匹配同尺已验证最高 DEV 交付（不跨尺、不降级覆盖更优保底）。", {}),
    ("context_auto_compact", "轮内自动压缩上下文", "task_start", "boolean", True, "KD", "context.auto_compact", "standard", "默认开启原生自动压缩；关闭时高上下文可能触发窗口溢出风险。", {}),
    ("context_reset_interval_min", "定时自动清空对话间隔", "task_start", "number", 0, "KD", "context.reset_interval_sec", "standard", "0 表示关闭；设正整数后按本代启动墙钟到期在安全批次换新对话，保留文件、预算、结果与失败记录，不吞在途任务。", {"min": 0, "max": 1440, "step": 5, "unit": "分钟"}),
    ("context_reset_context_tokens", "Token 阈值自动清空对话", "task_start", "number", 0, "KD", "context.reset_context_tokens", "standard", "0 表示关闭；Director 当前上下文估计越过阈值时在安全批次换新对话，支持与定时触发并用。", {"min": 0, "max": 2000000, "step": 10000, "unit": "tokens"}),
    ("run_label", "自定义轮次后缀", "task_start", "string", "", "KD", "run_id / run_dir", "standard", "可选短标识（字母/数字/_/-，最多32字符），拼入规范输出目录名。", {}),
    ("image_profile", "容器镜像档位", "task_start", "select", "full", "KD", "resources.image_profile", "advanced", "仅暴露运行器实际支持且本地存在校验回执 (receipt) 的镜像档位。", {}),
    ("seconds", "运行时长", "time_budget", "number", 21600, "KD", "--seconds", "essential", "整轮总墙钟时间（如 3600=1h，21600=6h，28800=8h）。", {"min": 300, "max": 86400, "step": 600, "unit": "s", "risk_hint": "长跑（≥1800s）建议保持冻结代码快照开启。"}),
    ("seal_buffer", "封存缓冲期", "time_budget", "number", 1800, "KD", "--seal-buffer", "standard", "截止前预留用于排空评测、收尾与安全封存的秒数。", {"min": 30, "max": 7200, "step": 60, "unit": "s", "risk_hint": "必须严格小于运行时长。"}),
    ("early_finish", "提前结束策略", "time_budget", "select", "deny", "KD", "--early-finish", "essential", "实盘默认 deny，防止模型过早调用 rsi finish 浪费窗口。", {}),
    ("max_cost_usd", "主通道费用上限", "time_budget", "number", 30.0, "D", "--max-cost-usd", "standard", "Darvin 网关模式下单轮 API 预算硬上限（订阅通道下运行器固定为 0）。", {"min": 0.5, "max": 5000.0, "step": 1.0, "unit": "USD"}),
    ("subagent_max_cost_usd", "副手网关费用上限", "time_budget", "number", 250.0, "KD", "--subagent-max-cost-usd", "standard", "混合路由副手走独立网关时的 USD 预算上限。", {"min": 1.0, "max": 20000.0, "step": 10.0, "unit": "USD"}),
    ("max_requests", "最大请求次数", "time_budget", "number", 1200, "D", "--max-requests", "advanced", "Darvin 单轮最大模型请求数。", {"min": 5, "max": 50000, "step": 50, "unit": "req"}),
    ("score_timeout", "评测打分超时", "time_budget", "number", 600, "KD", "--score-timeout", "standard", "宿主机单次候选本地打分硬超时。", {"min": 1, "max": 14400, "step": 60, "unit": "s"}),
    ("delivery_timeout", "交付校验超时", "time_budget", "number", 240, "KD", "--delivery-timeout", "advanced", "宿主机交付结构 / Type C 冒烟校验超时。", {"min": 1, "max": 3600, "step": 30, "unit": "s"}),
    ("eval_concurrency", "评测并发度", "time_budget", "number", 1, "K", "--eval-concurrency", "advanced", "宿主机并行评测队列并发数（单卡训练建议 1）。", {"min": 1, "max": 4, "step": 1}),
    ("crash_limit", "崩溃自动重启次数", "time_budget", "number", 2, "K", "--crash-limit", "advanced", "容器异常退出后允许自动恢复重启的最大次数。", {"min": 0, "max": 10, "step": 1, "unit": "次"}),
    ("worker", "目标计算节点", "compute_gpu", "select", "auto", "KD", "--worker", "essential", "选择 auto 自动选机，或直接指定 GPU16/GPU52/GPU03/GPU81/GPU224。", {}),
    ("gpu_borrow_mode", "选卡与借卡模式", "compute_gpu", "select", "dedicated", "K", "resources.gpu_borrow_mode", "essential", "整卡独占模式为主容器申请整张 GPU 租约（优先纯空卡，默认值与下限不变）；纯 CPU + 跨机动态借卡以纯 CPU 启动主容器，按需通过 rsi gpu probe / rsi gpu run 按宽档三顺位（纯空卡 → 自用可拼卡 → 他人可拼卡，util<65%，80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存/高算力/扎堆卡）跨机借卡（不锁整张卡）。", {}),
    ("gpu_borrow_allow_idle_serving", "允许宽档共享拼卡（纯空 → 自用 → 他人，util<65%，留 4–6G+1.5G 缓冲）", "compute_gpu", "boolean", False, "K", "resources.gpu_borrow_allow_idle_serving", "essential", "安全默认关闭（仅借第 1 顺位纯空卡）；开启后按宽档三顺位开放拼卡：第 1 顺位纯空卡（0 进程/<2G/util<5%）→ 第 2 顺位自用可拼卡（全进程属 zengzhitao，留 4G+1.5G 缓冲）→ 第 3 顺位他人/闲时推理可拼卡（留 6G+1.5G 缓冲，严禁触碰他人进程或容器）。均要求 util<65%、80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存、高算力（util≥65%）与进程扎堆卡（兼容旧 --allow-idle-serving 开关）。", {}),
    ("gpu_borrow_max_concurrent_jobs", "动态借卡并发任务数（多机多卡）", "compute_gpu", "number", 1, "K", "resources.gpu_borrow_max_concurrent_jobs", "essential", "仅在「纯 CPU + 跨机动态借卡」模式生效（默认 1，范围 1–8）。设为 ≥2 时允许单场运行同时跨机借用 GPU16/52/03/81 上的多张空闲 GPU 并行执行任务，每张借卡独立隔离不冲突。", {"min": 1, "max": 8, "step": 1, "unit": "任务"}),
    ("gpu_enabled", "启用 GPU", "compute_gpu", "boolean", True, "KD", "--gpu", "essential", "Kaggle 整卡独占模式由契约强制启用 GPU（纯 CPU 动态借卡模式自动归一化为 False）；Darvin 离线/PPT 支持按需开关；Word 固定 CPU。", {}),
    ("gpus", "租用 GPU 卡数", "compute_gpu", "number", 1, "K", "--gpus", "standard", "单节点原子租用的整卡数量，须与指定卡号数量严格一致。", {"min": 1, "max": 4, "step": 1, "unit": "卡"}),
    ("gpu_indices", "指定显卡编号", "compute_gpu", "string", "", "KD", "--gpu-index / --gpu-indices", "essential", "留空自动挑卡；Kaggle 支持多卡（如 0,1 且须等于卡数），Darvin 仅支持单卡号。", {"risk_hint": "指定卡号时目标节点不能为 auto。"}),
    ("min_free_gib", "最低空闲显存门槛", "compute_gpu", "number", 16, "KD", "--min-free-gib", "standard", "整卡独占模式保持契约显存门槛（默认 16 GiB）；动态借卡模式按宽档对齐（80G ≥12 GiB / 24G ≥8 GiB）。", {"min": 4, "max": 80, "step": 4, "unit": "GiB"}),
    ("cpus", "CPU 核数上限", "compute_gpu", "number", 16, "KD", "--cpus", "advanced", "容器可用 CPU 核数。", {"min": 2, "max": 64, "step": 2, "unit": "核"}),
    ("memory_gib", "容器内存上限", "compute_gpu", "number", 64, "KD", "--memory-gib", "advanced", "容器 RAM 限制。", {"min": 4, "max": 256, "step": 4, "unit": "GiB"}),
    ("shm_gib", "共享内存 /dev/shm", "compute_gpu", "number", 32, "KD", "--shm-gib", "advanced", "PyTorch DataLoader 多进程共享内存大小（须 ≤ 容器内存上限）。", {"min": 2, "max": 128, "step": 2, "unit": "GiB"}),
    ("pids", "容器最大进程数", "compute_gpu", "number", 1024, "KD", "--pids", "advanced", "Docker PIDs limit。", {"min": 128, "max": 4096, "step": 128}),
    ("auth_mode", "主通道鉴权路由", "model_routing", "select", "subscription", "KD", "--auth-mode / --upstream-mode", "essential", "Kaggle 按所选契约锁定鉴权路由；Darvin 网关/文档线通常用 gateway。", {}),
    ("model", "主控模型", "model_routing", "select", "gpt-6.2-astra", "KD", "--model", "essential", "6.3 仅限订阅新轮，Kaggle 需独立绑定。", {}),
    ("thinking", "主控思考深度", "model_routing", "select", "high", "KD", "--thinking", "standard", "Pi 主控推理强度。", {}),
    ("gateway_profile", "主网关密钥 Profile", "model_routing", "select", "", "KD", "--gateway-env-file", "standard", "当主通道为 gateway（或订阅备用网关）时所需的脱敏密钥 Profile ID。", {}),
    ("judge_preset", "裁判 API / 模型预设", "model_routing", "select", _DEFAULT_DARVIN_JUDGE_PRESET, "D", "--judge-preset / --judge-model / --judge-base-url / --judge-api-key-file", "essential", "仅 Darvin 视觉/文档裁判赛道生效；前端仅传预设 ID，后端按预设动态读取宿主机只读密钥文件注入评测子进程（严禁在命令行或前端暴露明文 Key）。", {}),
    ("judge_route_mode", "裁判通道池分流策略", "model_routing", "select", ROUTE_PERSONAL_THEN_RSI, "D", "--judge-route-mode", "essential", "将视觉裁判模型与扣费通道解耦：余额 > 留底优先走个人 PhanthyCode (8789)，跌破留底或遇 402/429/502 自动切去 RSI API 共享网关。仅展示当前裁判模型支持的合法组合。", {}),
    ("subagent_enabled", "启用异步副手 (Subagent)", "model_routing", "boolean", True, "KD", "--subagent-model / --no-subagent", "essential", "开启混合双模型路由；关闭时 Word 运行器显式传空模型禁用付费副手。", {}),
    ("subagent_model", "副手模型", "model_routing", "select", "phanrouter-PR-O-6.2-sol", "KD", "--subagent-model", "essential", "异步子代理使用的模型 ID。", {}),
    ("subagent_route_mode", "副手通道池分流策略", "model_routing", "select", ROUTE_PERSONAL_THEN_RSI, "KD", "--subagent-route-mode", "essential", "将副手模型与扣费通道解耦：支持个人池→RSI API、个人池→Codex 订阅池、仅订阅池等；仅展示所选副手模型实际支持的合法组合。", {}),
    ("personal_reserve_credits", "个人池留底阈值 (分)", "model_routing", "number", DEFAULT_PERSONAL_RESERVE_CREDITS, "KD", "--personal-reserve-credits", "standard", "个人 PhanthyCode (8789) 合计留底线（兼容月池 1,050,000 默认 150,000 分与日池 35,000 默认 8,000 分，按 cloud_desktop + non_cloud 合计判定）；余额 <= 此值自动切备池，重置/回升至 > 留底+500 自动回切；月池非冲刺期同时启用日均 1.5x 软限速。", {"min": 0, "max": MAX_PERSONAL_RESERVE_CREDITS, "step": 500, "unit": "分"}),
    ("subagent_upstream", "副手上游路由", "model_routing", "select", "gateway", "K", "--subagent-upstream", "standard", "独立网关可避免副手消耗主订阅配额；支持 pool_routing 与 subscription 统一分流。", {}),
    ("subagent_gateway_profile", "副手网关密钥 Profile", "model_routing", "select", "rsi-lab-kaggle-provider", "KD", "--subagent-gateway-env", "standard", "副手走独立网关时使用的脱敏密钥 Profile ID。", {}),
    ("subagent_thinking", "副手思考深度", "model_routing", "select", "high", "KD", "--subagent-thinking", "advanced", "异步副手推理深度。", {}),
    ("quota_policy", "订阅配额刹车策略", "model_routing", "select", "pause", "K", "--quota-policy", "advanced", "订阅配额接近阈值时的处理策略。", {}),
    ("quota_limit", "订阅配额刹车阈值", "model_routing", "number", 0, "KD", "model_routing.quota_limit", "standard", "默认 0（仅真实 429 停，不做预防性百分比刹车）；设 (0, 100] 则按百分比提前刹车。", {"min": 0, "max": 100, "step": 5, "unit": "%"}),
    ("vision", "视觉图像输入", "model_routing", "select", "auto", "KD", "--vision / --no-vision", "advanced", "控制 Pi 是否启用图像输入能力；Darvin 运行器无 --no-vision，视觉模型自动开启。", {}),
    ("enable_platform", "开启 Kaggle 线上提交", "tools_compliance", "boolean", False, "K", "submission.enabled", "essential", "开启后按所选账号列表顺序自动切号提交（测试小号优先；勾选主号 zhitaoz 必须走强二次确认）。", {}),
    ("disable_test_account_final", "禁止测试号自动 FINAL", "tools_compliance", "boolean", False, "K", "submission.allow_test_account_final", "standard", "开启后只保留已授权的 MID 提交，关闭时沿用赛题平台配置。", {}),
    ("submission_accounts", "提交账号列表（有序）", "tools_compliance", "string_list", [], "K", "submission.accounts", "essential", "支持多选测试小号自动切号，也可显式勾选主号 zhitaoz（主号发车前强制红框二次确认）。", {"risk_hint": "包含主号 zhitaoz 时必须显式勾选确认声明并输入 zhitaoz。"}),
    ("allow_main_account_explicit_ack", "主号 zhitaoz 显式授权确认", "tools_compliance", "boolean", False, "K", "submission.allow_main_account_explicit_ack", "advanced", "仅当包含主号 zhitaoz 且通过前端红框二次确认时置为 true（模板保存时强制归零）。", {"risk_hint": "无显式 ack 时服务端与 Host 双重 fail-closed 拦截。"}),
    ("asset_policy", "资产准入策略", "tools_compliance", "string", "auto", "K", "asset_policy", "standard", "auto 使用所选赛题目录的 asset_policy.json。也可填绝对路径，留空关闭。", {}),
    ("asset_auto_enabled", "启用轮内自助资产自动核验放行（#259）", "tools_compliance", "boolean", True, "K", "asset_controls.automatic_enabled", "essential", "需要赛题资产准入策略。", {}),
    ("asset_allow_remote_fetch", "允许 Host 经 17891 现场拉取本地未缓存公开 HF/Kaggle 资产（64G/192G 限额）", "tools_compliance", "boolean", True, "K", "asset_controls.allow_remote_fetch", "essential", "启用资产自动核验且有资产准入策略时生效。", {}),
    ("batch_llm_enabled", "启用 Host 受控批量造数据/打标推理接口（默认关闭）", "tools_compliance", "boolean", False, "KD", "batch_llm.enabled", "essential", "启用后可配置模型、接口及单轮限额。", {}),
    ("batch_llm_endpoint", "批量推理接口 URL", "tools_compliance", "string", "http://172.28.4.3:4000/v1/chat/completions", "KD", "batch_llm.endpoint_url", "standard", "Host 批量推理使用的 Chat Completions URL。", {}),
    ("batch_llm_model", "批量推理模型", "tools_compliance", "string", "qwen4-35b-a3b", "KD", "batch_llm.model", "standard", "批量请求使用的模型。", {}),
    ("batch_llm_max_requests", "批量推理单轮请求上限", "tools_compliance", "number", 500, "KD", "batch_llm.max_requests_per_run", "standard", "单轮请求硬上限。", {"min": 1, "max": 50000, "step": 1, "unit": "次"}),
    ("batch_llm_max_cost_usd", "批量推理单轮费用上限", "tools_compliance", "number", 5.0, "KD", "batch_llm.max_cost_usd", "standard", "单轮美元预算。", {"min": 0.1, "max": 500.0, "step": 0.1, "unit": "USD"}),
    ("l1_search_enabled", "L1 快搜（Host Web Search）", "tools_compliance", "boolean", True, "KD", "network_research.l1_search.enabled", "essential", "Kaggle 实盘默认开启宿主机代理快搜；容器仍保持网络隔离。", {}),
    ("l1_max_calls_per_run", "L1 单轮快搜调用上限", "tools_compliance", "number", 200, "KD", "network_research.l1_search.max_calls_per_run", "standard", "单次实验允许触发的 L1 快搜最大调用次数。", {"min": 0, "max": 1000, "step": 10, "unit": "次"}),
    ("search_profile", "L1 快搜密钥 Profile", "tools_compliance", "select", "none", "KD", "network_research.l1_search.search_env_file", "standard", "选择宿主机脱敏搜索密钥 Profile。开启 L1 快搜时须选择有效配置。", {}),
    ("fetch_enabled", "宿主机网页抓读 (rsi fetch)", "tools_compliance", "boolean", True, "KD", "network_research.fetch.enabled", "essential", "开启宿主机代理只读网页/PDF 正文抓读（强制逐跳私网/回环/本机 IP SSRF fail-closed）。", {}),
    ("paper_enabled", "宿主机论文检索 (rsi paper)", "tools_compliance", "boolean", True, "KD", "network_research.paper.enabled", "essential", "开启宿主机代理学术论文与前向引文检索（arXiv + OpenAlex）。", {}),
    ("l2_egress_enabled", "L2 容器受控出网代理", "tools_compliance", "boolean", True, "KD", "network_research.l2_egress.enabled", "essential", "实盘默认开启（泛公网经 17891 出网，强制保持内网/私网 IP 与遥测黑名单 fail-closed）；断网/研究线强制关闭。", {"risk_hint": "关闭泛公网开关时必须填写非空域名白名单（fail-closed），严禁使用 Codex 保留端口 17890。"}),
    ("l2_allow_public", "L2 允许泛公网（免静态白名单）", "tools_compliance", "boolean", True, "KD", "network_research.l2_egress.allow_public", "standard", "实盘默认开启：放行合规公网访问，同时强制保留私网/回环/本机 IP fail-closed 与 mobile.events.data.microsoft.com 遥测黑名单。", {"risk_hint": "设为 False 时退回严格域名白名单模式。"}),
    ("l2_proxy_url", "L2 上游代理地址", "tools_compliance", "string", _DEFAULT_PROXY_URL, "KD", "network_research.l2_egress.proxy_url", "standard", "默认走 GPU16 Yunti 17891 代理，支持下拉预设或手动输入自定义 http(s)://host:port。", {"risk_hint": "仅允许 http/https + 合法 host:port，拒绝空白、控制字符、内嵌凭据与端口 17890。"}),
    ("l2_allowed_domains", "L2 允许域名白名单", "tools_compliance", "string", "", "KD", "network_research.l2_egress.allowed_domains", "standard", "逗号或换行分隔的域名列表（仅当关闭 l2_allow_public 泛公网模式时必填）。", {"risk_hint": "l2_allow_public=False 且 L2 开启时必填。"}),
    ("enable_dr", "L3 Deep Research 深度调研", "tools_compliance", "boolean", True, "KD", "network_research.l3_dr.enabled", "essential", "实盘默认开启网页调研与盲问，单轮默认 10 次；关闭时不探测 18795。", {"risk_hint": "网关不可达时自动降级，不阻塞主跑轮。"}),
    ("dr_default_provider", "L3 默认调研通道", "tools_compliance", "select", "chatgpt_dr", "KD", "network_research.l3_dr.default_provider", "essential", "默认通道必须在本轮开放通道内。", {}),
    ("dr_allowed_providers", "L3 本轮开放通道", "tools_compliance", "string_list", list(_DR_PROVIDERS), "KD", "network_research.l3_dr.allowed_providers", "essential", "至少选一路，并包含默认通道。", {}),
    ("dr_allow_follow_up", "允许网页端多轮追问（--keep-open / --conversation-url）", "tools_compliance", "boolean", True, "KD", "network_research.l3_dr.allow_follow_up", "essential", "允许在同一网页会话继续提问。", {}),
    ("dr_max_per_run", "L3 单轮 DR 上限", "tools_compliance", "number", 10, "KD", "network_research.l3_dr.max_per_run", "standard", "单次实验最多允许触发的 Deep Research 任务数（默认 10，0 表示禁用）。", {"min": 0, "max": 50, "step": 1, "unit": "次"}),
    ("alt_worker_enabled", "Director 专属异构智囊 (alt-worker)", "tools_compliance", "boolean", True, "KD", "alt_worker.enabled", "essential", "实盘默认开启，直连 GPU16 8789 Phanthy Code API，仅 Director 可调，专用于选方向/破局构想/关键挑刺。", {"risk_hint": "宿主强制 director_only、每场次数上限与 /v1/quota 3000 积分底线，遇 402 自动降级不中断主跑轮。"}),
    ("alt_worker_model", "异构智囊模型 (alt-worker)", "tools_compliance", "select", "claude-opus-5-5", "KD", "alt_worker.model", "essential", "仅允许 Phanthy 8789 受控高智商模型；默认 claude-opus-5-5（Pro · 积分减半），可选 claude-fable-5-2（Ultra）。", {}),
    ("alt_worker_max_calls", "异构智囊单场硬调用上限", "tools_compliance", "number", 10, "KD", "alt_worker.max_calls_per_run", "standard", "单场实盘允许调用 alt-worker 的硬上限（默认 10 次）。", {"min": 1, "max": 30, "step": 1, "unit": "次"}),
    ("dr_max_per_day", "L3 全站每日 DR 限额", "tools_compliance", "number", 50, "KD", "network_research.l3_dr.max_per_day", "advanced", "跨所有运行的 UTC 每日 Deep Research 总配额。", {"min": 1, "max": 100, "step": 5, "unit": "次"}),
    ("dr_timeout", "L3 单次 DR 超时", "tools_compliance", "number", 2400, "KD", "network_research.l3_dr.timeout_sec", "advanced", "单个 Deep Research 子任务硬超时。", {"min": 300, "max": 7200, "step": 300, "unit": "s"}),
    ("dr_min_remaining", "L3 最小剩余窗口门槛", "tools_compliance", "number", 600, "KD", "network_research.l3_dr.min_remaining_sec", "advanced", "距离研究截止不足该秒数时拒绝新开网页 DR（gpt_researcher 开源快深研采用独立 240s 门槛；auto 路由下网页通道同时受此门槛与 1800s 自动阈值约束）。", {"min": 0, "max": 3600, "step": 60, "unit": "s"}),
    ("post_run_auto_u_local", "完赛自动触发 U-Local", "tools_compliance", "boolean", True, "KD", "post_run.auto_u_local", "essential", "完赛钩子产出宿主机结算单，默认单次调用只读 Agent 重整经验树。", {"risk_hint": "通过宿主机校验的活树可供后续轮次只读带入；失败时仍产出宿主机摘要。"}),
    ("post_run_save_assets", "完赛保存可复用资产索引", "tools_compliance", "boolean", True, "KD", "post_run.save_assets", "essential", "控制本轮核准制品是否保留为后轮可选的 REUSABLE_ASSETS 索引（关闭不删除原证据，需开启完赛复盘）。", {}),
    ("post_run_notify", "完赛与异常告警提醒", "tools_compliance", "boolean", True, "KD", "post_run.notify_on_complete", "essential", "默认开启：完赛或异常退出写入 completion_event.json 与告警流，并在 24020 看板顶部提醒。", {}),
    ("frozen_snapshot", "宿主机代码冻结快照", "tools_compliance", "select", "auto", "K", "resources.frozen_snapshot", "standard", "防止运行期间主仓库代码变动污染正在跑的 Host 进程。", {"risk_hint": "长跑关闭快照会有中途热改代码风险。"}),
    ("default_skills", "加载核心方法论 Skills", "tools_compliance", "boolean", True, "KD", "resources.default_skills / --no-default-skills", "advanced", "自动挂载核心竞赛方法论技能包（Kaggle 默认 rsi-skills-2.0.4，含 GOAL.md 与实盘离线先例 tools/prior-art；可经下方版本选项或 RSI_SKILLS_DIR 回退至 2.0.2）。", {}),
    ("default_skills_dir", "核心 Skills 版本覆盖", "tools_compliance", "select", "", "K", "--default-skills-dir", "advanced", "留空使用默认 rsi-skills-2.0.4（或宿主 RSI_SKILLS_DIR）；可一键切回 rsi-skills-2.0.2。", {}),
    ("final_slots", "终选槽位数", "tools_compliance", "number", 2, "K", "target.final_slots", "advanced", "封存时去重保留的异质终选候选槽位数（Kaggle 默认 2）。", {"min": 1, "max": 3, "step": 1, "unit": "槽"}),
)


def build_param_schema() -> List[Dict[str, Any]]:
    lmap = {"KD": ["kaggle", "darvin"], "K": ["kaggle"], "D": ["darvin"]}
    return [{"key": k, "label": lbl, "group": grp, "type": pt, "default": list(d) if isinstance(d, list) else d, "lines": list(lmap[ln]), "cli_flag": flg, "tier": tier, "options": list(_OPT_MAP.get(k, ())), "unit": ex.get("unit", ""), "help": hlp, "risk_hint": ex.get("risk_hint", ""), **{bk: ex[bk] for bk in ("min", "max", "step") if bk in ex}} for k, lbl, grp, pt, d, ln, flg, tier, hlp, ex in _PARAM_SPECS]


_PARAM_SCHEMA_LIST = build_param_schema()
_PARAM_BY_KEY: Dict[str, Dict[str, Any]] = {p["key"]: p for p in _PARAM_SCHEMA_LIST}


def _compute_gen2_artifact_hash(path: Path) -> Optional[str]:
    with contextlib.suppress(OSError):
        root, items, pend = Path(path), [], [Path(path)]
        if root.is_symlink() or not root.exists():
            return None
        while pend:
            st = (cur := pend.pop()).lstat()
            if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                return None
            items.append(cur)
            if stat.S_ISDIR(st.st_mode):
                with os.scandir(cur) as it:
                    pend.extend(Path(c.path) for c in it)
        if not any(p.is_file() for p in sorted(items)):
            return None
        inv = [(p.relative_to(root).as_posix(), "directory" if p.is_dir() else "file", p.stat().st_mode & 0o777, hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None) for p in sorted(items)]
        return hashlib.sha256(("directory" if root.is_dir() else "file").encode() + b"\0" + json.dumps(inv, separators=(",", ":")).encode()).hexdigest()
    return None


_strip_private_profile_keys = lambda profile_doc: _redact_secrets({k: v for k, v in profile_doc.items() if k not in _PRIVATE_PROFILE_KEYS})
_stop_semantics_for_line = lambda line: {"stop_mode": "graceful_seal", "stop_signal": "SIGTERM", "stop_mode_label": "优雅停止并封存", "stop_mode_detail": "发送 SIGTERM 通知 Host 退出观测循环、停止容器、释放 GPU 租约、归档轨迹并执行终选封存" + (" (sealed)。" if line == "kaggle" else " (sealed，gen2_thin v0.1.2)。")}
_borrow_default_min_free_gib = lambda: _BORROW_MIN_FREE_LARGE_GB


def _validate_timeout_value(name: str, raw: Any) -> int:
    b = _TIMEOUT_BOUNDS.get(name, {"min": 1, "max": 14400})
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"invalid_timeout:{name}")
    if not (b["min"] <= raw <= b["max"]):
        raise ValueError(f"timeout_out_of_range:{name}:{raw}")
    return raw


def _resolve_task_timeouts(slug: str, line: str = "kaggle", *, task_defaults: Optional[Dict[str, Any]] = None, explicit_overrides: Optional[Dict[str, Any]] = None, frozen_timeouts: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    key, nl = str(slug or "").strip().lower(), str(line or "kaggle").strip().lower()
    base = _LINE_DEFAULT_TIMEOUTS.get("darvin" if nl == "darvin" else ("rsi-research" if nl in ("research", "rsi-research") else "kaggle-live"), {"score_timeout": 600, "delivery_timeout": 240})
    compat = _TASK_TIMEOUT_TABLE.get(key) or next((v for k, v in _TASK_TIMEOUT_TABLE.items() if k and k in key), None)
    return {f: _validate_timeout_value(f, next((d[f] for d in (frozen_timeouts, explicit_overrides, task_defaults, compat, base) if isinstance(d, dict) and d.get(f) is not None), base[f])) for f in ("score_timeout", "delivery_timeout")}


def _validate_proxy_url(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("invalid_proxy_url:not_string")
    if not (text := raw.strip()):
        return ""
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in text):
        raise ValueError("invalid_proxy_url:whitespace_or_control_char")
    p = urllib.parse.urlsplit(text)
    sc, host = (p.scheme or "").lower(), (p.hostname or "").strip().lower()
    if bad := next((m for c, m in ((sc not in ("http", "https"), "scheme_must_be_http_or_https"), (p.username is not None or p.password is not None, "credentials_forbidden"), (p.path not in ("", "/") or p.query or p.fragment, "path_query_fragment_forbidden"), (not host, "missing_host")) if c), None):
        raise ValueError(f"invalid_proxy_url:{bad}")
    lit = None
    with contextlib.suppress(ValueError):
        lit = ipaddress.ip_address(host.strip("[]"))
    if lit is None and host != "localhost" and not _SAFE_DOMAIN_RE.fullmatch(host):
        raise ValueError("invalid_proxy_url:invalid_host")
    try:
        port = p.port
    except ValueError:
        raise ValueError("invalid_proxy_url:invalid_port") from None
    if port is None or type(port) is not int or not (0 < port < 65536) or port in _RESERVED_PROXY_PORTS:
        raise ValueError(f"invalid_proxy_url:{'reserved_port_' + str(port) if port in _RESERVED_PROXY_PORTS else 'explicit_port_required'}")
    return f"{sc}://{f'[{lit}]' if isinstance(lit, ipaddress.IPv6Address) else (str(lit) if lit is not None else host)}:{port}"


def _parse_domain_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    toks = [str(x).strip().lower() for x in raw if str(x).strip()] if isinstance(raw, list) else ([t.strip().lower() for t in re.split(r"[\s,;]+", raw) if t.strip()] if isinstance(raw, str) else None)
    if toks is None:
        raise ValueError("invalid_allowed_domains")
    if bad := next((d for d in toks if not _SAFE_DOMAIN_RE.fullmatch(d)), None):
        raise ValueError(f"invalid_domain:{bad}")
    return list(dict.fromkeys(toks))


def _compute_purity_tag(*, mode: str, tree_enabled: bool, tree_path: Optional[str], dev_brief_next_path: Optional[str], startpoint_id: Optional[str], startpoint_kind: Optional[str], isolate_cache: bool, has_memory_sources: bool = False) -> Tuple[str, List[str]]:
    if mode == "resume":
        return "resume", []
    flags = [lbl for cond, lbl in ((bool(tree_enabled or tree_path), "tree_attached"), (bool(dev_brief_next_path), "dev_brief_next_attached"), (bool(has_memory_sources), "memory_sources_attached"), (bool(startpoint_id and startpoint_kind != "clean_skeleton"), "historical_startpoint_attached")) if cond]
    if mode == "greenfield":
        flags += ["isolate_cache=false"] if not isolate_cache else []
        return ("greenfield_pure", []) if not flags else ("custom_hybrid", ["绿地模式包含历史继承项，已降级标记为 custom_hybrid：" + ", ".join(flags)])
    return ("warm_stripped_clean", ["热继承模式已剥离全部历史继承项且开启缓存隔离，标记为 warm_stripped_clean"]) if (not flags and isolate_cache) else ("warm_carryover", [])


def _redact_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if (not (str(k).lower().endswith(("_file", "_path", "_dir", "_var", "_url")) or (str(k).lower() in ("max_tokens_per_run", "reset_context_tokens", "context_reset_context_tokens", "tokens") and (type(v) is int or v is None))) and any(t in str(k).lower() for t in _SECRET_FIELD_SUBSTRINGS)) else _redact_secrets(v)) for k, v in obj.items()}
    return [_redact_secrets(x) for x in obj] if isinstance(obj, list) else obj


def _normalize_dr_provider(value: str, key: str) -> str:
    if (name := _DR_PROVIDER_ALIASES.get(value.strip().lower(), value.strip().lower())) not in _DR_PROVIDERS:
        raise ValueError(f"invalid_option:{key}")
    return name


def _coerce_param(meta: Dict[str, Any], raw: Any) -> Any:
    ptype, key = meta["type"], meta["key"]
    if ptype == "boolean":
        if not isinstance(raw, bool):
            raise ValueError(f"invalid_boolean:{key}")
        return raw
    if ptype == "number":
        if isinstance(raw, bool):
            raise ValueError(f"invalid_number:{key}")
        if key in _INT_PARAM_KEYS:
            v: Any = raw if isinstance(raw, int) else (int(raw.strip()) if isinstance(raw, str) and _INT_STR_RE.match(raw.strip()) else None)
            if v is None:
                raise ValueError(f"invalid_integer:{key}")
        else:
            try:
                v = float(raw) if isinstance(raw, (int, float)) else (float(raw.strip()) if isinstance(raw, str) and raw.strip() else float("nan"))
            except ValueError as exc:
                raise ValueError(f"invalid_number:{key}") from exc
            if not math.isfinite(v):
                raise ValueError(f"non_finite_number:{key}" if isinstance(raw, (int, float)) else f"invalid_number:{key}")
            v = round(v, 4)
        if ("min" in meta and v < meta["min"]) or ("max" in meta and v > meta["max"]):
            raise ValueError(f"number_{'below_min' if ('min' in meta and v < meta['min']) else 'above_max'}:{key}")
        return v
    if ptype == "string_list":
        items = [] if raw is None else ([x.strip() for x in raw if x.strip()] if isinstance(raw, list) and all(isinstance(x, str) for x in raw) else ([x.strip() for x in raw.split(",") if x.strip()] if isinstance(raw, str) else None))
        if items is None:
            raise ValueError(f"invalid_string_list:{key}")
        out = []
        for it in items:
            c = it.lower() if key == "submission_accounts" else (_normalize_dr_provider(it, key) if key == "dr_allowed_providers" else it)
            if key == "submission_accounts" and not _SAFE_ACCOUNT_RE.match(c):
                raise ValueError(f"invalid_account_name:{it}")
            if c not in out:
                out.append(c)
        return out
    if ptype == "json":
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return []
        try:
            parsed = json.loads(raw.strip()) if isinstance(raw, str) else raw
        except ValueError as exc:
            raise ValueError(f"invalid_json:{key}") from exc
        if key != "memory_sources":
            return parsed
        if not isinstance(parsed, list):
            raise ValueError("invalid_memory_sources:must_be_list")
        out_m, seen_s = [], set()
        for it in parsed:
            if not isinstance(it, dict) or any(k not in ("source_id", "parts") for k in it):
                raise ValueError("invalid_memory_sources:" + ("item_not_dict" if not isinstance(it, dict) else "forbidden_private_key"))
            sid, rp = str(it.get("source_id") or "").strip(), it.get("parts")
            if not sid or sid in seen_s or not isinstance(rp, list) or not rp:
                raise ValueError(f"invalid_memory_sources:{'bad_source_id' if (not sid or sid in seen_s) else 'empty_parts'}:{sid}")
            cp = list(dict.fromkeys(str(p).strip() for p in rp))
            if bad := next((p for p in cp if p not in _MEMORY_PARTS_SET), None):
                raise ValueError(f"invalid_memory_sources:bad_part:{bad}")
            seen_s.add(sid)
            out_m.append({"source_id": sid, "parts": cp})
        return out_m
    if raw is not None and not isinstance(raw, str):
        raise ValueError(f"invalid_{ptype}:{key}")
    s = (raw or "").strip()
    if ptype == "select":
        if key == "dr_default_provider":
            return _normalize_dr_provider(s, key)
        if (opts := [o["value"] for o in (meta.get("options") or ())]) and s not in opts:
            raise ValueError(f"invalid_option:{key}")
        return s
    if key == "run_label" and not _SAFE_LABEL_RE.match(s):
        raise ValueError("invalid_run_label")
    if key == "gpu_indices" and s:
        if not _GPU_INDICES_RE.match(s) or len(set(pts := [int(x) for x in s.split(",")])) != len(pts):
            raise ValueError("invalid_gpu_indices" if not _GPU_INDICES_RE.match(s) else "duplicate_gpu_indices")
        return ",".join(str(x) for x in pts)
    if key == "l2_proxy_url" and s:
        return _validate_proxy_url(s)
    if key == "l2_allowed_domains" and s:
        return ", ".join(_parse_domain_list(s))
    if key == "asset_policy" and s not in ("", "auto") and not Path(s).is_absolute():
        raise ValueError("asset_policy_requires_absolute_path")
    return s


def _compute_inactive_param_keys(target: Dict[str, Any], resolved: Dict[str, Any], startpoint: Dict[str, Any]) -> set[str]:
    _ = startpoint
    line, rk, r = target["line"], target["runner_kind"], resolved
    rules = (
        (not r.get("tree_enabled") or r.get("dev_brief_id") != "none", ("tree_source_id",)),
        (r.get("start_mode") != "resume", ("resume_run_id",)),
        (r.get("start_mode") == "resume", ("memory_sources", "memory_delivery_mode")),
        (not r.get("post_run_auto_u_local", True), ("tree_writeback_enabled", "post_run_save_assets")),
        (r.get("gpu_borrow_mode") == "cpu_dynamic_borrow", ("gpus", "gpu_indices")),
        (r.get("gpu_borrow_mode") != "cpu_dynamic_borrow", ("gpu_borrow_max_concurrent_jobs",)),
        (r.get("gpu_borrow_mode") != "cpu_dynamic_borrow" and r.get("gpu_enabled") is False, ("gpus", "gpu_indices", "min_free_gib")),
        (not r.get("subagent_enabled", True), ("subagent_model", "subagent_route_mode", "subagent_upstream", "subagent_gateway_profile", "subagent_thinking", "subagent_max_cost_usd")),
        (bool(r.get("subagent_enabled", True)) and line == "kaggle" and r.get("subagent_upstream") not in ("gateway", "pool_routing"), ("subagent_gateway_profile", "subagent_max_cost_usd")),
        (bool(r.get("subagent_enabled", True)) and str(r.get("subagent_route_mode") or "") in (ROUTE_SUBSCRIPTION_ONLY, ROUTE_PERSONAL_THEN_SUBSCRIPTION, ROUTE_PERSONAL_ONLY), ("subagent_gateway_profile",)),
        (line == "darvin" and r.get("model") != _Astra63.MODEL, ("quota_limit",)),
        (r.get("auth_mode") == "subscription" and ((line == "kaggle" and r.get("quota_policy") != "fallback_gateway") or line == "darvin"), ("gateway_profile",)),
        (r.get("auth_mode") == "subscription" and line == "darvin" and r.get("model") != _Astra63.MODEL, ("max_cost_usd",)),
        (r.get("auth_mode") != "subscription" and line == "kaggle", ("quota_policy", "quota_limit")),
        (not r.get("l1_search_enabled", False), ("l1_max_calls_per_run", "search_profile")),
        (not r.get("l2_egress_enabled", False), ("l2_allow_public", "l2_proxy_url", "l2_allowed_domains")),
        (bool(r.get("l2_egress_enabled", False)) and bool(r.get("l2_allow_public", False)), ("l2_allowed_domains",)),
        (not r.get("enable_dr", False), ("dr_max_per_run",)),
        (not r.get("enable_dr", False) or r.get("dr_max_per_run") == 0, ("dr_default_provider", "dr_allowed_providers", "dr_allow_follow_up", "dr_max_per_day", "dr_timeout", "dr_min_remaining")),
        (not r.get("batch_llm_enabled"), _BATCH_LLM_PARAMS),
        (not r.get("alt_worker_enabled", False), ("alt_worker_model", "alt_worker_max_calls")),
        (line == "kaggle" and not r.get("default_skills", True), ("default_skills_dir",)),
        (line == "kaggle" and not r.get("asset_policy"), ("asset_auto_enabled", "asset_allow_remote_fetch")),
        (line == "kaggle" and bool(r.get("asset_policy")) and not r.get("asset_auto_enabled", True), ("asset_allow_remote_fetch",)),
        (line == "kaggle" and not r.get("enable_platform", False), ("submission_accounts", "allow_main_account_explicit_ack", "disable_test_account_final")),
        (line == "kaggle" and bool(r.get("enable_platform", False)) and _KAGGLE_MAIN_ACCOUNT not in (r.get("submission_accounts") or []), ("allow_main_account_explicit_ack",)),
        (rk == "darvin_word_delivery_gen2", ("auth_mode", "worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib")),
    )
    return {k for cond, ks in rules if cond for k in ks}


_BORROW_POOL_80G_HOSTS, _BORROW_BAD_CARDS, _BORROW_SELF_USERS = frozenset({"gpu52", "gpu81", "gpu16", "gpu03"}), {"gpu16": frozenset({2})}, frozenset({"zengzhitao"})
_BORROW_MAX_UTIL_PCT, _BORROW_LARGE_GPU_THRESHOLD_GB, _BORROW_MIN_FREE_LARGE_GB, _BORROW_MIN_FREE_SMALL_GB = 65.0, 40.0, 12.0, 8.0
_BORROW_MAX_SHARE_PROCS, _BORROW_EMPTY_USED_MAX_GB, _BORROW_EMPTY_UTIL_MAX_PCT = 3, 2.0, 5.0


def _summarize_4016_borrow_pool(machines: Sequence[Dict[str, Any]]) -> str:
    oh = emp = s_sh = o_sh = bsy = tot = mp = 0
    for m in machines:
        if not isinstance(m, dict) or str(m.get("status") or "").lower() != "online":
            continue
        mid, nm = str(m.get("machine_id") or "").lower(), str(m.get("name") or "").lower()
        if (hn := ("gpu16" if (mid == "local" or nm == "gpu16") else (nm or mid))) not in _BORROW_POOL_80G_HOSTS:
            continue
        oh, bad = oh + 1, _BORROW_BAD_CARDS.get(hn, frozenset())
        for pos, g in enumerate(m.get("gpus") or ()):
            if not isinstance(g, dict) or (tm := float(g.get("memory_total_mb") or 0.0)) <= 0.0:
                continue
            gi = int(ri) if (isinstance(ri := g.get("index"), int) or (isinstance(ri, str) and ri.isdecimal())) else pos
            if gi in bad:
                continue
            tot, um, up = tot + 1, float(g.get("memory_used_mb") or 0.0), float(g["utilization_pct"] if g.get("utilization_pct") is not None else (g.get("util_pct") or 0.0))
            tg, ug, fg = tm / 1024.0, um / 1024.0, max(0.0, (tm - um) / 1024.0)
            fl, hp = (_BORROW_MIN_FREE_LARGE_GB if tg >= _BORROW_LARGE_GPU_THRESHOLD_GB else _BORROW_MIN_FREE_SMALL_GB), ("processes" in g and isinstance(g.get("processes"), list))
            procs = [p for p in (g.get("processes") or ()) if isinstance(p, dict)] if hp else []
            if hp and procs:
                if up < _BORROW_MAX_UTIL_PCT and len(procs) <= _BORROW_MAX_SHARE_PROCS and fg >= fl:
                    if all(str(p.get("owner") or p.get("user") or "").strip().lower() in _BORROW_SELF_USERS for p in procs):
                        s_sh += 1
                    else:
                        o_sh += 1
                else:
                    bsy += 1
            elif not (bool(g.get("busy")) and um < _BORROW_EMPTY_USED_MAX_GB * 1024.0) and ug < _BORROW_EMPTY_USED_MAX_GB and up < _BORROW_EMPTY_UTIL_MAX_PCT and fg >= fl and (hp or not bool(g.get("busy"))):
                emp += 1
            else:
                bsy, mp = bsy + 1, mp + int(not hp and (ug >= _BORROW_EMPTY_USED_MAX_GB or bool(g.get("busy"))))
    pn = f"（其中 {mp} 张缺进程明细已按不可拼 fail-closed）" if mp else ""
    return f"4016 集群概况：{oh} 机在线（80G 借卡池 {tot} 卡有效，已剔除故障卡与池外节点），纯空卡 {emp} 张、自用可拼 {s_sh} 张、他人可拼 {o_sh} 张、不可拼/忙卡 {bsy} 张{pn}"


def _build_borrow_gpu_checks(*, worker: str, allow_idle: bool, min_free_gib: Any, machines: Sequence[Dict[str, Any]], cockpit_available: bool, max_concurrent_jobs: int = 1) -> List[Dict[str, Any]]:
    bf, bm, hc = _BORROW_MIN_FREE_SMALL_GB, float(min_free_gib if min_free_gib is not None else _BORROW_MIN_FREE_LARGE_GB), bool(cockpit_available and machines)
    out = [{"id": "gpu_borrow_min_free_floor", "label": "动态借卡显存下限校验（宽档）", "status": "fail", "detail": f"宽档动态借卡显存下限不得低于 {bf:g} GiB（Host 按实际候选卡大小强制 80G ≥12 GiB / 24G ≥8 GiB），当前设定 {bm:g} GiB 低于下限（fail-closed）。"}] if bm < bf else []
    al = "true（开放宽档三顺位拼卡：纯空卡 → 自用 zengzhitao 留 4G+1.5G → 他人/闲时卡留 6G+1.5G；util<65%，80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存/高算力/≥4 进程扎堆卡）" if allow_idle else "false（安全默认仅借第 1 顺位纯空卡）"
    ps = _summarize_4016_borrow_pool(machines) if hc else "4016 实时显存暂不可达（运行时由 rsi gpu probe 实时探测四机可借卡池）"
    return out + [{"id": "gpu_capacity", "label": "纯 CPU 起主容器 · 跨机动态借卡（不锁整卡）", "status": "pass" if hc else "warn", "detail": f"主容器运行于 {worker}（纯 CPU，不占整卡租约），按需经 rsi gpu run 跨机借卡（并发上限 {max(1, int(max_concurrent_jobs or 1))} 任务，支持多机多卡并行）；借卡显存下限 {bm:g} GiB（实际候选卡生效：80G ≥{max(_BORROW_MIN_FREE_LARGE_GB, bm):g} GiB / 24G ≥{max(_BORROW_MIN_FREE_SMALL_GB, bm):g} GiB）；默认 allow_idle_serving={al}；{ps}。"}]


def _resolve_darvin_judge_preset(preset_id: Optional[str], *, secrets_dir: Path, phanthy_api_key_file: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    if (spec := _DARVIN_JUDGE_PRESET_SPECS.get(pid := str(preset_id or "").strip())) is None:
        return None
    kf = (Path(phanthy_api_key_file).expanduser() if phanthy_api_key_file is not None else Path(spec["api_key_file"]).expanduser()) if spec["key_format"] == "raw" else (Path(secrets_dir) / Path(spec["api_key_file"]).name).expanduser()
    return {"id": pid, "label": spec["label"], "base_url": spec["base_url"], "model": spec["model"], "key_format": spec["key_format"], "api_key_file": kf}


def _build_darvin_judge_extra_argv(preset_id: Optional[str], *, secrets_dir: Path, phanthy_api_key_file: Optional[Path] = None) -> List[str]:
    jp = _resolve_darvin_judge_preset(preset_id, secrets_dir=secrets_dir, phanthy_api_key_file=phanthy_api_key_file)
    return ["--judge-preset", str(jp["id"]), "--judge-model", str(jp["model"]), "--judge-base-url", str(jp["base_url"]), "--judge-api-key-file", str(jp["api_key_file"])] if jp else []


def _check_darvin_judge_preset(preset_id: Optional[str], *, secrets_dir: Path, phanthy_api_key_file: Optional[Path] = None, inspect_env_var_names: Any = None, gw_key_vars: Any = ()) -> Tuple[Dict[str, str], Optional[Path]]:
    jp = _resolve_darvin_judge_preset(pid := str(preset_id or "").strip(), secrets_dir=secrets_dir, phanthy_api_key_file=phanthy_api_key_file)
    if jp is None:
        return {"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "fail", "detail": f"未知的裁判预设 ID：{pid!r}（fail-closed）。"}, None
    kf, ok, err = Path(jp["api_key_file"]), False, ""
    if not str(jp["base_url"]).startswith(("http://", "https://")) or kf.is_symlink() or not kf.is_file():
        err = f"无效的裁判 URL: {jp['base_url']}" if not str(jp["base_url"]).startswith(("http://", "https://")) else f"缺失本地裁判密钥文件: {kf}"
    elif jp["key_format"] == "dotenv":
        ok = bool(set(inspect_env_var_names(kf) if inspect_env_var_names else ()) & (set(gw_key_vars) | {"DARVIN_JUDGE_API_KEY"}))
        err = "" if ok else f"裁判 dotenv 文件缺少有效 API KEY 变量: {kf.name}"
    else:
        with contextlib.suppress(OSError):
            ok = any(ln.strip() and not ln.strip().startswith("#") for ln in kf.read_text(encoding="utf-8", errors="replace").splitlines())
        err = "" if ok else f"本地裁判密钥文件为空或不可读: {kf}"
    return ({"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "pass", "detail": f"预设={jp['id']} · 模型={jp['model']} · URL={jp['base_url']} · 密钥文件就绪 ({kf.name}，已脱敏)"}, kf) if ok else ({"id": "judge_preset", "label": "裁判 API / 模型预设校验", "status": "fail", "detail": f"裁判预设 {jp['id']} 校验失败：{err}（fail-closed）。"}, None)
