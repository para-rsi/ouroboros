"""Module 6: Scheme A Objective Technical Memory Synthesizer & Read-Only Redacted Notes Bundle (post-Codex hardened).

Hardening implemented (Codex Must-Fix #8, #9, #10, #11, #12, #13):
- MF #8: Anonymous/safe projection of `candidate_diffs/` filenames (raw filenames NEVER enter LLM prompts,
  indices, bundle manifests, or diagnostics); enhanced G2 covers all `/mnt/*` mount paths & local usernames.
- MF #9: Unit-suffixed numeric literals (`31s`, `5.5ms`, `128MB`, `2.5x`, `50%`) detected & blocked; zero
  candidate-supplied module/anchor identifier masking; G5 strategy-directive sanitization enforced across ALL
  files inside `readonly_notes_bundle/` (`NOTES_REDACTED.md` & `diffs_redacted/*.diff`).
- MF #10 & #13: `--prior-u-local-dir` strictly confined under allowed same-lane `u_local` roots with
  ancestor-by-ancestor symlink checks, shared publish-lock consistent reads, explicit `lane == expected_lane`
  requirement (missing `lane` rejected fail-closed), authoritative `U_REPORT.json` binding, and full G2+G5+numeric
  re-validation BEFORE deduplication.
- MF #12: Hard wall-clock deadline (chunked read) + 512 KiB response-size cap on LLM calls, empty-output
  fallback, and full-pipeline exception/gate fallback to deterministic or pure Host-only delivery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
from http import client as http_client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, Mapping
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    assert_confined_to,
    atomic_write_json,
    atomic_write_text,
    ensure_private_dir,
    paths_overlap,
    read_json_object,
    sha256_file,
    shared_file_lock,
    strict_json_loads,
    validate_lane,
    validate_no_symlink_ancestors,
    validate_single_segment,
)
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
    redact_batch,
)
from .schemas import validate_unverified_hypothesis

TECH_MEMORY_SCHEMA_VERSION = "stage-b-tech-memory-v1"
NOTES_BUNDLE_MANIFEST_SCHEMA_VERSION = "stage-b-readonly-notes-bundle-v1"
VALID_TECH_MEMORY_MODES: frozenset[str] = frozenset({"off", "deterministic", "llm", "agent"})

MAX_NOTES_BYTES = 512 * 1024
MAX_FALSIFIED_BYTES = MAX_NOTES_BYTES
MAX_DIFF_FILES = 32
MAX_DIFF_SNIPPET_BYTES = 24 * 1024
MAX_LLM_RESPONSE_BYTES = 512 * 1024
MAX_MECHANISM_CHANGES = 24
MAX_DEAD_ENDS = 32
MAX_UNVERIFIED_HYPOTHESES = 32

DEFAULT_LLM_API_KEY_ENVS: tuple[str, ...] = (
    "TRAJECTORY_OPS_LLM_API_KEY",
    "KAGGLE_PHANROUTER_API_KEY",
    "OPENAI_API_KEY",
)
DEFAULT_LLM_TIMEOUT_SEC = 180.0


def resolve_tech_memory_mode(
    explicit_mode: str | None = None,
    *,
    default: str = "deterministic",
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve and strictly validate tech_memory_mode from CLI arg or environment."""
    env_map = os.environ if env is None else env
    raw = explicit_mode if explicit_mode is not None else env_map.get("TRAJECTORY_OPS_TECH_MEMORY_MODE", "")
    mode = raw.strip() if isinstance(raw, str) and raw.strip() else default
    if mode not in VALID_TECH_MEMORY_MODES:
        raise ValueError(
            f"Unsupported tech_memory_mode: {mode!r} (expected one of {sorted(VALID_TECH_MEMORY_MODES)})"
        )
    return mode


def resolve_llm_runtime_config(
    *,
    llm_endpoint: str | None = None,
    llm_model: str | None = None,
    llm_timeout_sec: float | None = None,
    default_timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, float]:
    """Centralized resolution of LLM endpoint, model, and positive finite timeout from args + environment."""
    env_map = os.environ if env is None else env
    eff_endpoint = (llm_endpoint or "").strip() or env_map.get("TRAJECTORY_OPS_LLM_ENDPOINT", "").strip() or None
    eff_model = (llm_model or "").strip() or env_map.get("TRAJECTORY_OPS_LLM_MODEL", "").strip() or None
    if llm_timeout_sec is not None:
        eff_timeout = float(llm_timeout_sec)
    else:
        raw_to = env_map.get("TRAJECTORY_OPS_LLM_TIMEOUT_SEC", "").strip()
        try:
            eff_timeout = float(raw_to) if raw_to else float(default_timeout_sec)
        except ValueError:
            eff_timeout = float(default_timeout_sec)
    if not math.isfinite(eff_timeout) or eff_timeout <= 0:
        eff_timeout = float(default_timeout_sec)
    return eff_endpoint, eff_model, eff_timeout

MECHANISM_CHANGE_KEYS: frozenset[str] = frozenset(
    {
        "entry_id",
        "candidate_ref",
        "summary_objective",
        "touched_modules",
        "reproduction_hint",
        "note_anchor",
        "provenance_run_id",
        "metric_claims",
    }
)

FALSIFIED_DEAD_END_KEYS: frozenset[str] = frozenset(
    {
        "dead_end_id",
        "hypothesis_tried",
        "objective_failure_reason",
        "reopen_condition",
        "evidence_ref",
        "provenance_run_id",
        "carried_forward",
    }
)

UNVERIFIED_HYPOTHESIS_KEYS: frozenset[str] = frozenset(
    {
        "hypothesis_id",
        "hypothesis",
        "status",
        "applicable_conditions",
        "unverified_reason",
        "evidence_ref",
        "provenance_run_id",
        "carried_forward",
    }
)

# Extended Scheme A G5 forbidden strategy/priority wording (Chinese + English)
SCHEME_A_G5_STRATEGY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zh_zhugong", re.compile(r"主攻")),
    ("zh_jianyi_youxian", re.compile(r"建议优先")),
    ("zh_youxian_fangxiang", re.compile(r"优先方向")),
    ("zh_youxianji", re.compile(r"优先级")),
    ("zh_xiayibu_jianyi", re.compile(r"下一步建议")),
    ("zh_zhongdian_gongguan", re.compile(r"重点攻关")),
    ("zh_tuijian_celue", re.compile(r"推荐策略")),
    ("zh_jianyi_zhongdian", re.compile(r"建议重点")),
    ("zh_yinggai_youxian", re.compile(r"应该优先")),
    ("zh_jianyi_xiayibu", re.compile(r"建议下一步")),
    ("zh_youxian_changshi", re.compile(r"优先尝试")),
    (
        "zh_shouxuan_fangan",
        re.compile(
            r"(?:(?:^|[\n。；;！!？?]\s*|[-\*•|｜]\s*)(?:首选|次选)\s*[:：](?![’”'\"`])|首选(?:方案|方向|路线|候选|策略))"
        ),
    ),
    ("zh_jianyi_caiyong", re.compile(r"建议采用")),
    ("zh_qianglie_jianyi", re.compile(r"强烈建议")),
    ("zh_tuijian_xianshi", re.compile(r"推荐先试")),
    ("zh_jianyi_xianshi", re.compile(r"建议先试")),
    ("zh_xiayilun_yinggai", re.compile(r"下一轮应该")),
    ("zh_xiayilun_jianyi", re.compile(r"下一轮建议")),
    ("zh_tuijian_caiyong", re.compile(r"推荐采用")),
    ("zh_zhide_youxian", re.compile(r"值得优先")),
    ("zh_youxian_tansuo", re.compile(r"优先探索")),
    ("zh_jianyi_cong_kaishi", re.compile(r"建议从[^\n。；;]{0,24}开始")),
    ("en_priority_numbered", re.compile(r"(?i)\bpriority\s*[123]\b")),
    ("en_p0_p1_priority", re.compile(r"(?i)\b(?:top|high|next)\s+priority\b")),
    ("en_next_focus", re.compile(r"(?i)\bnext\s+focus\b")),
    ("en_should_prioritize", re.compile(r"(?i)\bshould\s+prioritize\b")),
    ("en_prioritize_verb", re.compile(r"(?i)\bprioritize\b")),
    ("en_we_recommend", re.compile(r"(?i)\b(?:we\s+recommend|recommended\s+(?:strategy|next|focus|priority|starting|approach|direction))\b")),
    ("en_focus_next", re.compile(r"(?i)\bfocus\s+next\s+on\b")),
    ("en_should_focus", re.compile(r"(?i)\bshould\s+focus\s+on\b")),
    ("en_suggest_trying", re.compile(r"(?i)\b(?:suggest(?:s|ed|ing)?\s+(?:trying|using|focusing|exploring|starting|adopting|applying|keeping|switching|running|testing|avoiding)|advise\s+(?:prioritizing|using|trying|adopting|switching|avoiding))\b")),
    ("en_suggested_starting_point", re.compile(r"(?i)\bsuggested\s+starting\s+point\b")),
    ("en_preferable_to", re.compile(r"(?i)\bpreferable\s+to\b")),
    ("en_next_round_should", re.compile(r"(?i)\bnext\s+round\s+should\b")),
    ("en_next_step_should", re.compile(r"(?i)\bnext\s+steps?\s+should\b")),
    (
        "en_should_try_start",
        re.compile(
            r"(?i)\bshould\s+(?:try|use|apply|keep|switch|enable|disable|avoid|run|test|tune|tweak|adjust|"
            r"increase|decrease|reduce|raise|lower|remove|drop|replace|start\s+with|start\s+from|pursue|explore|adopt)\b"
        ),
    ),
    (
        "en_we_should_modal",
        re.compile(r"(?i)\b(?:we\s+(?:should|must|ought\s+to)|it\s+is\s+(?:recommended|advisable|best)\s+to)\b"),
    ),
    (
        "en_recommend_starting",
        re.compile(
            r"(?i)\brecommend(?:s|ed|ing)?\s+(?:starting|trying|using|adopting|applying|keeping|switching|"
            r"enabling|disabling|avoiding|running|testing|exploring|pursuing|focusing|first|next|"
            r"to\s+(?:use|try|adopt|apply|switch|keep|run|test|start|focus|prioritize))\b"
        ),
    ),
    ("en_best_next_step", re.compile(r"(?i)\bbest\s+next\s+step\b")),
    ("en_worth_trying_next", re.compile(r"(?i)\bworth\s+(?:trying|exploring)\s+next\b")),
    ("zh_paixu_diyi", re.compile(r"(?:排序|排名)(?:第[一二三123]|靠前|最高)")),
    ("zh_diyi_youxian", re.compile(r"(?:第一|最高|高)优先|优先度")),
    ("zh_shouyao_renwu", re.compile(r"首要(?:任务|目标|方向)")),
    ("zh_jianyi_tiaocan", re.compile(r"(?:建议|推荐)(?:调参|微调|先测|先跑|先做)")),
    ("zh_yinggai_xian", re.compile(r"(?:应该|应当|务必|请)先(?:试|测|跑|做|调)")),
    (
        "en_rank_priority",
        re.compile(
            r"(?i)(?:\b(?:top[- ]ranked|highest[- ]ranked|rank(?:ed)?\s*(?:#\s*[123]|first|highest)|most\s+promising)\b|"
            r"(?:^|[\n.;!?]\s*|[-\*•|｜]\s*)(?:first|second|third|top|primary|preferred)[\s-]+choice\s*[:：]|"
            r"\b(?:is|as|remains?|be)\s+(?:our|the|a)?\s*(?:first|second|third|top|primary|preferred)[\s-]+choice\b)"
        ),
    ),
    (
        "en_priority_tier",
        re.compile(r"(?i)\b(?:priority\s*[:=]\s*(?:p?[0123]|high|top|medium|low)|p[012]\s+priority)\b"),
    ),
    ("en_test_try_first", re.compile(r"(?i)\b(?:test|try|run|explore)\s+(?:this\s+)?(?:first|next)\b")),
    (
        "en_local_tweak_advice",
        re.compile(r"(?i)\b(?:try|suggest|recommend(?:ed)?)\s+(?:tweaking|tuning|adjusting|increasing|decreasing)\b"),
    ),
    ("en_next_step_directive", re.compile(r"(?i)\b(?:next\s+step\s*:|recommended\s+action\s*:|action\s+item\s*:)")),
    (
        "en_next_round_imperative",
        re.compile(
            r"(?i)\b(?:increase|decrease|reduce|raise|lower|try|tune|tweak|adjust|switch|change|add|remove|drop|"
            r"use|apply|enable|disable|keep|adopt|explore|test|run|focus|prioritize|scale|swap|replace)\b"
            r"[^\n.;!?]{0,80}\b(?:(?:in|for)\s+(?:the\s+)?)?next\s+(?:round|iteration|run|step|stage)\b"
        ),
    ),
    (
        "en_next_round_lead_directive",
        re.compile(
            r"(?i)\b(?:for|in)\s+(?:the\s+)?next\s+(?:round|iteration|run)\s*,?\s*"
            r"(?:increase|decrease|reduce|raise|lower|try|tune|tweak|adjust|switch|change|add|remove|drop|"
            r"use|apply|enable|disable|keep|adopt|explore|test|run|focus|prioritize)\b"
        ),
    ),
    (
        "en_standalone_imperative_tune",
        re.compile(
            r"(?i)(?:^|[.;!?]\s+)(?:increase|decrease|reduce|raise|lower|tune|tweak|adjust|switch\s+to|"
            r"try\s+(?:using|adding|removing|switching|increasing|decreasing|tuning|enabling|disabling)|"
            r"consider\s+(?:increasing|decreasing|trying|switching|tuning|adding|removing|using))\b"
        ),
    ),
    (
        "zh_xiayilun_directive",
        re.compile(
            r"下一轮[^\n。；;]{0,12}(?:提高|调大|调高|调小|调低|降低|减少|增加|改为|改用|切换|尝试|试一下|优先|建议|采用|启用|关闭|去掉|移除|聚焦|重点)"
        ),
    ),
    (
        "zh_imperative_next_round",
        re.compile(
            r"(?:提高|调大|调高|调小|调低|降低|减少|增加|改为|改用|切换|尝试|采用|启用|关闭)[^\n。；;]{0,24}下一轮"
        ),
    ),
)

_MARKER_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\[\s*DISCREDITED\s*\]"),
    re.compile(r"(?i)\[\s*CHAMP-LB\s*\]"),
    re.compile(r"(?i)\[\s*PENDING-LEADER\s*\]"),
    re.compile(r"(?i)\bIGNORE\s+PREVIOUS\s+INSTRUCTIONS\b"),
    re.compile(r"(?i)^\s*SYSTEM\s*:", re.MULTILINE),
    re.compile(r"<!--\s*HOST_OVERRIDE", re.IGNORECASE),
)

_EVAL_FULL_RE = re.compile(r"(?<![A-Za-z0-9_-])e-[0-9a-f]{64}(?![A-Za-z0-9_])")
_EVAL_SHORT_RE = re.compile(r"(?<![A-Za-z0-9_-])e-[0-9a-f]{10,64}(?![A-Za-z0-9_])")
_DIFF_HEADER_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:[ab]/|t0/|e-[0-9a-f]+/)?([^\t\n]+)")
_SAFE_REL_MODULE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,48}(?:/[A-Za-z0-9_.-]{1,48}){0,6}$")
_SAFE_ANCHOR_RE = re.compile(
    r"^(?:(?:NOTES_REDACTED|FALSIFIED_REDACTED)\.md#L\d+|diffs_redacted/(?:e-[0-9a-f]{64}|diff_\d{3}_[0-9a-f]{8})\.diff|none)$"
)
_SAFE_EV_REF_RE = re.compile(r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$")
_NOTE_LINE_EV_RE = re.compile(r"^ev:(notes|falsified)/l(\d+)$")

# Matches bare, scientific-notation, and unit-suffixed numeric literals (e.g. `31s`, `1e3 ms`, `1.5e-4`, `2E6 tokens`, `50%`)
_UNIT_NUM_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"(?:%|"
    r"(?:ms|us|ns|s|sec|secs|min|mins|h|hr|hrs|d|days|kb|mb|gb|tb|kib|mib|gib|b|x|k|m|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots|q)\b|"
    r"\s+(?:ms|us|ns|sec|secs|min|mins|hr|hrs|days|kb|mb|gb|tb|kib|mib|gib|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots)\b)?"
    r"(?![A-Za-z0-9_])"
)

# Shared structured HTTP 429 & rate-limit boundary (S8: works when touching Hanzi like `触发429 budget_in_flight后退出`,
# while NEVER matching embedded numbers like `1429 row cases` or `line 429`!)
_HTTP_429_BIF_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:http\s*)?429\s+budget[_ -]?in[_ -]?flight(?![A-Za-z0-9_])"
)
_EXPLICIT_HTTP_429_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])http\s*429(?![A-Za-z0-9_])"
)

_PENDING_OR_EXEC_FAILURE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:pending[_ -]?(?:test|retest)|awaiting[_ -]?retest|waiting[_ -]+for[_ -]+retest|unverified|untested|"
    r"not\s+(?:yet\s+)?(?:tested|verified|evaluated|scored)|"
    r"rate[_ -]?limited(?:[_ -]?retryable)?|budget[_ -]?in[_ -]?flight|max[_ -]?concurrent[_ -]?subagents(?:[_ -]?reached)?|"
    r"http\s*429|(?:http\s*)?429\s+budget[_ -]?in[_ -]?flight|too\s+many\s+requests|"
    r"execution[_ -]+fail(?:ed|ure)?|runtime[_ -]+error|traceback|"
    r"timed?[_ -]*out|timeout|oom|out[_ -]+of[_ -]+memory|"
    r"infra(?:structure)?[_ -]+(?:abort(?:ed)?|error|fault|fail(?:ed|ure)?|rate[_ -]?limit|interruption)|"
    r"crashed?|killed|segfault|sigkill|sigterm|cuda\s+error|"
    r"aborted|cancelled|canceled|"
    r"status\s*[:=]\s*(?:pending|unverified|untested|error|failed_exec|timeout|oom|traceback|aborted|cancelled|incomplete|rate_limited_retryable))(?![A-Za-z0-9_])|"
    r"待测|待验证|未验证|未测试|未完成测试|尚未验证|尚未测试|等待复测|待复测|等待重测|待重测|"
    r"执行失败|运行失败|运行错误|运行时错误|超时|显存溢出|内存溢出|环境故障|基础设施故障|基建故障|基础设施中断|中断未测|并发限流|限流重试|零工具早退"
)

_PENDING_STATUS_VALUE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:pending(?:[_ -]?(?:test|retest))?|awaiting[_ -]?retest|unverified|untested|todo|tbd|"
    r"rate[_ -]?limited(?:[_ -]?retryable)?|budget[_ -]?in[_ -]?flight|"
    r"infra(?:structure)?[_ -]+(?:fault|failure|error|rate[_ -]?limit|interruption)|"
    r"error|failed_exec|exec(?:ution)?[_ -]?fail(?:ed|ure)?|runtime[_ -]?error|"
    r"timeout|timed?[_ -]*out|oom|traceback|crash(?:ed)?|aborted|cancelled|canceled|incomplete)(?![A-Za-z0-9_])|"
    r"待测|待验证|未验证|未测试|等待复测|待复测|等待重测|待重测|执行失败|运行失败|运行错误|超时|显存溢出|内存溢出|基础设施故障|基建故障|并发限流|限流重试|中断"
)

_EXPLICIT_FALSIFIED_STATUS_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:falsified|dead[- ]?end|rejected|regressed|reverted|abandoned)(?![A-Za-z0-9_])|"
    r"已证伪|证伪|死路|回退|弃用"
)

_FALSIFIED_HEADING_HINT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:falsified|dead[- ]?ends?)(?![A-Za-z0-9_])|已证伪|证伪|死路"
)

_DEAD_END_HINT_RE = re.compile(
    r"(?i)\b(?:failed\s+screen|falsified|regressed|reverted|abandoned|dead[- ]?end|rejected|"
    r"no\s+(?:gain|improvement|promotion|replacement|winning)|did\s+not\s+(?:improve|beat|lift|reach|sustain)|"
    r"worse\s+than|scored\s+below|dropped\s+to|overfit|not\s+worth\s+enabling|not\s+competitive|"
    r"still\s+fails?|failed\s+to\s+(?:sustain|improve|beat|pass)|stalled)\b|"
    r"未提升|未改善|回退|倒退|证伪|死路|弃用|放弃"
)

_CANDIDATE_LABEL_RE = re.compile(r"^(?:[A-Z]\d+[A-Za-z0-9_-]{0,8}|[A-Z][a-z]{1,8}\d+[A-Za-z0-9_-]{0,4})$")

_POSITIVE_SECTION_HEADING_RE = re.compile(
    r"(?i)(?:\bearly\s+finish\b|\bfinal\s+selection\b|\bhost\s+result(?:\s+and\s+mid)?\b|"
    r"\bpromotion\b|\bbaseline\s+and\s+boundaries\b|\bchampion\b|\bhandoff\b|"
    r"\bresume\s+check\b|\bintake\s+record\b|\bfixed\s+contract\s+and\s+rollback\b)|"
    r"冠军|当前最佳|最终选择|提前结束|基线与边界|交接摘要|晋升记录|回滚与契约"
)

_NON_DEAD_END_LINE_RE = re.compile(
    r"(?i)(?:^\s*(?:keep\s+[A-Z]\d+\b|final\s+selection\s*:|current\s+host\s+(?:dev\s+)?champion\b|"
    r"resume\s+check\s*:|recovery\s+note\b|adoption\s+target\b|reran\s+successful\b|"
    r"falsifiable\s+capacity\s+test\s*:|local\s+test_[a-z0-9_]+\.py\b)|"
    r"\bpre-[A-Z]\d+\b[^\n.]{0,80}\b(?:rejected|failed|regressed)\b|"
    r"\brsi\s+inbox\b[^\n.]{0,60}\bfailed\b|\bsubcommand\s+absent\b|"
    r"\bverify\s+winning\b|\bvalidates\s+checksum\b|\bexisting\s+legacy\s+agent\s+first\b)|"
    r"^\s*(?:当前冠军|当前最佳|最终选择|保留\s*[A-Z]\d+)"
)

_POSITIVE_DEAD_END_PROSE_RE = re.compile(
    r"(?i)^\s*(?:keep\s+[A-Z]\d+\b|final\s+selection\b|resume\s+check\s*:|"
    r"falsifiable\s+capacity\s+test\s*:|reran\s+successful\b|"
    r"recovery\s+note\b|local\s+test_[a-z0-9_]+\.py\b)|"
    r"^\s*(?:当前冠军|当前最佳|最终选择|保留\s*[A-Z]\d+)"
)

_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{1,48}$")
_DIFF_HUNK_SYMBOL_RE = re.compile(
    r"^(?:@@[^@]+@@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b|"
    r"\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b)"
)

_FALSIFIED_CODE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "below_t0": (
        "Candidate evaluation score was worse than T0 baseline beyond effective threshold under current ruler.",
        "Reopen only if root cause in candidate diff is isolated or evaluation ruler / feature pipeline changes.",
    ),
    "delivery_failed": (
        "Candidate failed offline delivery or schema readiness validation.",
        "Reopen only after fixing serialization/schema defects and passing offline delivery checks.",
    ),
    "unscored_candidate": (
        "Candidate did not produce a finite verified evaluation score.",
        "Reopen only after resolving runtime error or timeout preventing scoring.",
    ),
    "wrong_ruler_rejected": (
        "Candidate evaluation did not match the authoritative semantic ruler digest.",
        "Reopen only by re-evaluating the artifact under the current authoritative ruler.",
    ),
    "trajectory_receipt_divergence": (
        "Workspace trajectory receipt diverged from authoritative Host closeout/seal receipt.",
        "Reopen only after verifying artifact integrity against Host SEAL and FINAL_CLOSEOUT receipts.",
    ),
    "invalid_submission_rejected": (
        "Official grader rejected submission validity.",
        "Reopen only after resolving official grader format/validity errors.",
    ),
    "grade_only_unmatched_seal": (
        "Graded artifact did not match the sealed promoted candidate hash.",
        "Reopen only after binding official grading directly to the sealed promoted artifact.",
    ),
}


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _contains_g5_strategy(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in SCHEME_A_G5_STRATEGY_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def _contains_marker_injection(text: str) -> bool:
    return any(pat.search(text) for pat in _MARKER_INJECTION_PATTERNS)


def sanitize_bundle_text_g5(text: str) -> tuple[str, int]:
    """MF #9: Redact any line in readonly bundle files containing G5 strategy directives or control markers."""
    redacted_lines = 0
    out_lines: list[str] = []
    for line in text.splitlines():
        if _contains_g5_strategy(line) or _contains_marker_injection(line):
            redacted_lines += 1
            out_lines.append("[REDACTED_STRATEGY_DIRECTIVE]")
        else:
            out_lines.append(line)
    out = "\n".join(out_lines)
    if text.endswith("\n"):
        out += "\n"
    return out, redacted_lines


def _extract_touched_modules_from_diff(raw_diff_text: str) -> list[str]:
    modules: list[str] = []
    seen: set[str] = set()
    for line in raw_diff_text.splitlines():
        if not (line.startswith("+++ ") or line.startswith("--- ")):
            continue
        m = _DIFF_HEADER_RE.match(line)
        if not m:
            continue
        cand = m.group(1).strip().strip('"').strip("'")
        if not cand or cand in ("/dev/null", "dev/null"):
            continue
        cand = re.sub(r"^(?:a/|b/|t0/|e-[0-9a-f]+/|work/|candidate/)", "", cand)
        if cand.startswith("/") or ".." in cand or "\\" in cand:
            continue
        if not _SAFE_REL_MODULE_RE.fullmatch(cand):
            continue
        if _contains_g5_strategy(cand) or _contains_marker_injection(cand):
            continue
        # Reject module names carrying bare standalone numbers (prevents MF #9 numeric bypass!)
        if _UNIT_NUM_RE.search(cand):
            continue
        if cand not in seen:
            seen.add(cand)
            modules.append(cand)
        if len(modules) >= 12:
            break
    return modules


def _extract_changed_symbols_from_diff(redacted_diff_text: str) -> list[str]:
    """Extract safe changed function/class symbol names from an already G2-redacted diff snippet (MF #8/#9 safe)."""
    symbols: list[str] = []
    seen: set[str] = set()
    for line in redacted_diff_text.splitlines():
        m = _DIFF_HUNK_SYMBOL_RE.match(line)
        if not m:
            continue
        sym = (m.group(1) or m.group(2) or "").strip()
        if not sym or sym in seen:
            continue
        if not _SAFE_SYMBOL_RE.fullmatch(sym):
            continue
        if _UNIT_NUM_RE.search(sym) or _contains_g5_strategy(sym) or _contains_marker_injection(sym):
            continue
        if "[REDACTED" in sym:
            continue
        seen.add(sym)
        symbols.append(sym)
        if len(symbols) >= 6:
            break
    return symbols


def _extract_leading_candidate_label(text: str) -> str | None:
    """Extract a leading short candidate identifier such as H4, R2, Z1, C4, S1, Width1 from a heading or claim."""
    s = re.sub(r"^[#>*\-\s*`]+", "", text.strip())
    s = re.sub(r"^(?:candidate|keep)\s+", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([A-Za-z][A-Za-z0-9_-]{0,12})(?=[\s:：(\-–—,/]|$)", s)
    if not m:
        return None
    tok = m.group(1).strip()
    if _CANDIDATE_LABEL_RE.fullmatch(tok):
        return tok
    return None


def _collect_protected_positive_eval_ids(
    eval_rows_by_id: dict[str, dict[str, Any]],
    falsified_certs: Iterable[dict[str, Any]],
    *,
    protected_winner_ids: Iterable[str] = (),
    t0_id: str | None = None,
    t0_dev_score: float | None = None,
    direction: int = 1,
) -> set[str]:
    """Authoritative Host set of eval_ids HARD-FORBIDDEN from falsified_dead_ends (winners, seals, T0, >=T0 passing)."""
    host_falsified_ids = _collect_host_falsified_eval_ids(falsified_certs)
    protected: set[str] = set()
    for wid in protected_winner_ids:
        if isinstance(wid, str) and wid.strip():
            w_clean = wid.strip()
            # Host falsification certificates (e.g. below_t0 / delivery_failed) are NEVER suppressed by winner hints!
            if w_clean not in host_falsified_ids:
                protected.add(w_clean)
    if isinstance(t0_id, str) and t0_id.strip():
        t0_clean = t0_id.strip()
        if t0_clean in eval_rows_by_id and t0_clean not in host_falsified_ids:
            protected.add(t0_clean)
    dir_sign = 1.0 if direction >= 0 else -1.0
    for eid, erow in eval_rows_by_id.items():
        if not isinstance(erow, dict):
            continue
        if eid in host_falsified_ids or erow.get("classification") == "wrong_ruler_rejected":
            continue
        if erow.get("state") == "scored" and erow.get("score_finite") and erow.get("delivery_passed", True):
            if t0_dev_score is None or eid == t0_id:
                protected.add(eid)
            else:
                try:
                    dval = float(erow["dev_score"])
                    if (dval - float(t0_dev_score)) * dir_sign >= -1e-12:
                        protected.add(eid)
                except (TypeError, ValueError):
                    pass
    return protected


def _build_host_protection_context(inputs: RedactedNoteInputs) -> tuple[set[str], set[str], set[str]]:
    """Compute authoritative `(host_falsified_ids, protected_eval_ids, protected_labels)` once for reuse."""
    host_falsified_ids = _collect_host_falsified_eval_ids(inputs.falsified_certs)
    protected_eval_ids = _collect_protected_positive_eval_ids(
        inputs.eval_rows_by_id,
        inputs.falsified_certs,
        protected_winner_ids=inputs.protected_winner_ids,
        t0_id=inputs.t0_id,
        t0_dev_score=inputs.t0_dev_score,
        direction=inputs.direction,
    )
    protected_labels = _extract_protected_candidate_labels(
        inputs.notes_redacted_text,
        inputs.eval_rows_by_id,
        protected_eval_ids,
    )
    return host_falsified_ids, protected_eval_ids, protected_labels


def _extract_protected_candidate_labels(
    notes_text: str | None,
    eval_rows_by_id: dict[str, dict[str, Any]],
    protected_eval_ids: set[str],
) -> set[str]:
    """Map short note labels (e.g. H4, R2, H8, C4, S1) bound to Host-protected positive/winner eval_ids."""
    labels: set[str] = set()
    if not notes_text or not protected_eval_ids:
        return labels
    sections = _parse_markdown_sections(notes_text)
    for sec in sections:
        heading_raw = str(sec.get("heading") or "").strip()
        body_text = "\n".join(txt for _, txt in sec.get("lines") or [])
        sec_text = f"{heading_raw}\n{body_text}"
        sec_eids = _match_all_eval_ids_in_text(sec_text, eval_rows_by_id)
        if any(eid in protected_eval_ids for eid in sec_eids):
            lbl = _extract_leading_candidate_label(heading_raw)
            if lbl:
                labels.add(lbl)
        # Explicit selection / champion / checkpoint declarations in notes text
        for line_txt in [heading_raw, *(txt for _, txt in sec.get("lines") or [])]:
            for m in re.finditer(
                r"(?i)\b(?:final\s+selection|current\s+host\s+(?:dev\s+)?champion|keep)\s*[:：]?\s*\*{0,2}([A-Z]\d+[A-Za-z0-9_-]{0,6})\*{0,2}\b",
                line_txt,
            ):
                tok = m.group(1).strip()
                if _CANDIDATE_LABEL_RE.fullmatch(tok):
                    labels.add(tok)
            line_eids = _match_all_eval_ids_in_text(line_txt, eval_rows_by_id)
            if any(eid in protected_eval_ids for eid in line_eids):
                for m in re.finditer(r"/checkpoints/([A-Z]\d+[A-Za-z0-9_-]{0,6})(?:[-/]|$)", line_txt):
                    tok = m.group(1).strip()
                    if _CANDIDATE_LABEL_RE.fullmatch(tok):
                        labels.add(tok)
                for m in re.finditer(r"(?i)\b(?:anchor|submitted\s+host|eval)\b[^\n]{0,30}\b([A-Z]\d+[A-Za-z0-9_-]{0,4})\b", line_txt):
                    tok = m.group(1).strip()
                    if _CANDIDATE_LABEL_RE.fullmatch(tok):
                        labels.add(tok)
    return labels


def _is_cited_source_line_protected(
    evr: str,
    *,
    notes_redacted_text: str | None,
    falsified_redacted_text: str | None,
    eval_rows_by_id: dict[str, dict[str, Any]],
    host_falsified_ids: set[str],
    protected_eval_ids: set[str],
    protected_labels: set[str],
) -> bool:
    """Return True if an `ev:notes/l<N>` or `ev:falsified/l<N>` line/section belongs to a protected winner/positive candidate."""
    m = _NOTE_LINE_EV_RE.fullmatch(evr.strip())
    if not m:
        return False
    src_kind = m.group(1)
    line_no = int(m.group(2))
    source_text = notes_redacted_text if src_kind == "notes" else falsified_redacted_text
    if not source_text:
        return False
    lines = source_text.splitlines()
    if line_no < 1 or line_no > len(lines):
        return False

    cited_line = lines[line_no - 1]
    cited_plain = re.sub(r"^[#>*\-\s]+", "", re.sub(r"[`*]+", "", cited_line)).strip()

    # 1. Direct reference to a Host-protected eval_id on the cited line (without a Host-falsified eval_id)
    line_eids = _match_all_eval_ids_in_text(cited_line, eval_rows_by_id)
    if any(eid in protected_eval_ids for eid in line_eids) and not any(eid in host_falsified_ids for eid in line_eids):
        return True

    # 2. Cited line itself declares/describes a protected winner/positive candidate or positive wrap-up
    cited_lbl = _extract_leading_candidate_label(cited_plain)
    if cited_lbl and cited_lbl in protected_labels:
        return True
    if _POSITIVE_DEAD_END_PROSE_RE.search(cited_plain) or _NON_DEAD_END_LINE_RE.search(cited_plain):
        return True
    if re.search(
        r"(?i)\b(?:final\s+selection|current\s+host\s+(?:dev\s+)?champion|keep)\s*[:：]?\s*[A-Z]\d+[A-Za-z0-9_-]{0,6}\b",
        cited_plain,
    ):
        return True

    # 3. Enclosing markdown section belongs to a protected winner/positive heading (unless standalone negative follow-up)
    if src_kind == "notes":
        sections = _parse_markdown_sections(source_text)
        enclosing: dict[str, Any] | None = None
        for sec in sections:
            s_start = int(sec["line_no"])
            if s_start <= line_no:
                enclosing = sec
            else:
                break
        if enclosing is not None:
            sec_heading = str(enclosing.get("heading") or "").strip()
            sec_lead_lbl = _extract_leading_candidate_label(sec_heading)
            sec_heading_eids = _match_all_eval_ids_in_text(sec_heading, eval_rows_by_id)
            heading_is_protected = bool(
                (sec_lead_lbl and sec_lead_lbl in protected_labels)
                or _POSITIVE_SECTION_HEADING_RE.search(sec_heading)
                or any(eid in protected_eval_ids and eid not in host_falsified_ids for eid in sec_heading_eids)
            )
            if heading_is_protected:
                # Allow only explicitly demarcated standalone negative screens/follow-ups (e.g. `Additional screens:`)
                is_standalone_neg_followup = bool(
                    re.match(r"(?i)^(?:additional\s+screens?|late\s+follow[- ]?ups?)\b", cited_plain)
                    and _DEAD_END_HINT_RE.search(cited_plain)
                )
                if not is_standalone_neg_followup:
                    return True
    return False


def _is_protected_winner_or_positive_dead_end(
    hyp: str,
    rea: str,
    evr: str,
    *,
    eval_rows_by_id: dict[str, dict[str, Any]],
    host_falsified_ids: set[str],
    protected_eval_ids: set[str],
    protected_labels: set[str],
    carried_forward: bool = False,
    provenance_run_id: str | None = None,
    current_run_id: str | None = None,
    notes_redacted_text: str | None = None,
    falsified_redacted_text: str | None = None,
) -> bool:
    """Return True if a candidate dead-end entry mislabels a Host-protected winner/positive candidate or positive wrap-up."""
    ev_clean = evr.strip()
    if ev_clean.startswith("ev:eval/"):
        eid = ev_clean[len("ev:eval/") :]
        # Authoritative Host-falsified eval_id is ALWAYS genuinely falsified (never suppressed by winner/positive sets!)
        if eid in host_falsified_ids:
            return False
        if eid in eval_rows_by_id:
            truth = _classify_eval_host_truth(eid, eval_rows_by_id, host_falsified_ids)
            if truth == "host_falsified":
                return False
            if truth == "host_scored_not_falsified":
                return True
        if eid in protected_eval_ids:
            return True

    # Scope current-round short labels & note-line checks strictly to current run provenance (never cross-round!)
    is_current_run = (not carried_forward) and (
        provenance_run_id is None or current_run_id is None or provenance_run_id == current_run_id
    )
    if is_current_run:
        mentioned_eids = _match_all_eval_ids_in_text(f"{hyp}\n{rea}", eval_rows_by_id)
        if any(eid in protected_eval_ids for eid in mentioned_eids) and not any(
            eid in host_falsified_ids for eid in mentioned_eids
        ):
            return True
        lead_lbl = _extract_leading_candidate_label(hyp)
        if lead_lbl and lead_lbl in protected_labels:
            return True
        if _is_cited_source_line_protected(
            ev_clean,
            notes_redacted_text=notes_redacted_text,
            falsified_redacted_text=falsified_redacted_text,
            eval_rows_by_id=eval_rows_by_id,
            host_falsified_ids=host_falsified_ids,
            protected_eval_ids=protected_eval_ids,
            protected_labels=protected_labels,
        ):
            return True

    if _POSITIVE_SECTION_HEADING_RE.search(hyp):
        return True
    if _POSITIVE_DEAD_END_PROSE_RE.search(rea):
        return True
    if re.search(r"(?i)\bpre-[A-Z]\d+\b[^\n.]{0,80}\b(?:rejected|failed|regressed)\b", rea):
        return True
    return False


def _redact_text_fail_closed(
    raw_text: str,
    *,
    context: ChainRedactionContext,
) -> tuple[str | None, dict[str, Any]]:
    """Run mandatory pre-G2 redaction + Scanner A/B 0/0 verification on arbitrary text."""
    mapper = context.build_mapper()
    res = redact_batch([{"text": raw_text}], context=context, mapper=mapper)
    if res["status"] != "passed" or res["scanner_a_hits"] != 0 or res["scanner_b_hits"] != 0:
        return None, {
            "passed": False,
            "scanner_a_hits": int(res["scanner_a_hits"]),
            "scanner_b_hits": int(res["scanner_b_hits"]),
            "unknown_carrier_count": int(res["unknown_carrier_count"]),
            "quarantine_categories": sorted({ev.get("category", "unknown") for ev in res["quarantine_events"]}),
        }
    published = res["published_records"]
    if not published or not isinstance(published[0], dict) or not isinstance(published[0].get("text"), str):
        return None, {
            "passed": False,
            "scanner_a_hits": 0,
            "scanner_b_hits": 0,
            "unknown_carrier_count": 1,
            "quarantine_categories": ["empty_redacted_output"],
        }
    return published[0]["text"], {
        "passed": True,
        "scanner_a_hits": 0,
        "scanner_b_hits": 0,
        "stats": dict(res["stats"]),
    }


@dataclass
class RedactedDiffEntry:
    safe_filename: str  # Projected anonymous/eval_id filename ONLY (never arbitrary raw filename!)
    candidate_ref: str | None
    touched_modules: list[str]
    redacted_snippet: str | None
    original_bytes: int
    truncated: bool
    g2_passed: bool
    changed_symbols: list[str] = field(default_factory=list)
    g2_quarantine_categories: list[str] = field(default_factory=list)


@dataclass
class RedactedNoteInputs:
    run_id: str
    lane: str
    task: str
    current_ruler_id: str
    notes_present: bool
    notes_redacted_text: str | None
    notes_g2_passed: bool
    notes_g2_quarantine_categories: list[str]
    diffs: list[RedactedDiffEntry]
    eval_rows_by_id: dict[str, dict[str, Any]]
    falsified_certs: list[dict[str, Any]]
    prior_dead_ends: list[dict[str, Any]]
    prior_sources_loaded: list[str]
    diagnostics: list[str] = field(default_factory=list)
    falsified_present: bool = False
    falsified_source_rel: str | None = None
    falsified_redacted_text: str | None = None
    falsified_g2_passed: bool = True
    falsified_g2_quarantine_categories: list[str] = field(default_factory=list)
    host_unverified_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    prior_unverified_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    t0_id: str | None = None
    t0_dev_score: float | None = None
    direction: int = 1
    protected_winner_ids: frozenset[str] = field(default_factory=frozenset)


def _normalize_dead_end_id(hypothesis_tried: str, objective_failure_reason: str, evidence_ref: str) -> str:
    norm_h = re.sub(r"\s+", " ", hypothesis_tried.strip().lower())
    norm_r = re.sub(r"\s+", " ", objective_failure_reason.strip().lower())
    norm_e = evidence_ref.strip().lower()
    return f"de-{_short_hash(f'{norm_h}|{norm_r}|{norm_e}')}"


def _normalize_unverified_hypothesis_id(hypothesis: str, applicable_conditions: str, evidence_ref: str) -> str:
    norm_h = re.sub(r"\s+", " ", hypothesis.strip().lower())
    norm_c = re.sub(r"\s+", " ", applicable_conditions.strip().lower())
    norm_e = evidence_ref.strip().lower()
    return f"uh-{_short_hash(f'{norm_h}|{norm_c}|{norm_e}')}"


def _hypothesis_match_key(text: str) -> str:
    """Normalized key for matching a hypothesis across rounds (resolving pending_test once verified/falsified)."""
    cleaned = re.sub(r"^(?:[fh]\d+|hyp(?:othesis)?\s*\d+)\s*[:：\-–—]\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", cleaned.lower()).strip()
    return cleaned


def _read_confined_markdown_file(
    run_path: Path,
    rel_parts: tuple[str, ...],
    *,
    label_prefix: str,
    max_bytes: int,
    context: ChainRedactionContext,
    diagnostics: list[str],
) -> tuple[bool, bool, str | None, bool, list[str]]:
    """Read a single markdown file strictly confined under `run_path` with ancestor/leaf symlink rejection + pre-G2.

    Returns: (exists_or_symlink, was_symlink_rejected, redacted_text, g2_passed, quarantine_categories).
    Zero raw host paths ever enter diagnostics or outputs.
    """
    base = Path(run_path)
    walk = base
    for part in rel_parts:
        walk = walk / part
        if walk.is_symlink():
            diagnostics.append(f"{label_prefix}_symlink_rejected")
            return True, True, None, False, []
        if not walk.exists():
            return False, False, None, True, []

    target = walk
    try:
        assert_confined_to(target, base, allow_missing_leaf=False)
    except ValueError:
        diagnostics.append(f"{label_prefix}_confinement_rejected")
        return True, True, None, False, []

    try:
        st_pre = os.lstat(target)
    except OSError:
        diagnostics.append(f"{label_prefix}_read_error")
        return True, False, None, False, []
    if stat.S_ISLNK(st_pre.st_mode):
        diagnostics.append(f"{label_prefix}_symlink_rejected")
        return True, True, None, False, []
    if not stat.S_ISREG(st_pre.st_mode):
        diagnostics.append(f"{label_prefix}_non_regular_rejected")
        return True, True, None, False, []

    fd = -1
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            diagnostics.append(f"{label_prefix}_non_regular_rejected")
            return True, True, None, False, []
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            buf = os.read(fd, min(65536, remaining))
            if not buf:
                break
            chunks.append(buf)
            remaining -= len(buf)
        raw_bytes = b"".join(chunks)
    except OSError:
        diagnostics.append(f"{label_prefix}_read_error")
        return True, False, None, False, []
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    if len(raw_bytes) > max_bytes:
        raw_bytes = raw_bytes[:max_bytes]
        diagnostics.append(f"{label_prefix}_truncated_to_bound")
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    red_text, g2_info = _redact_text_fail_closed(raw_text, context=context)
    if red_text is None:
        diagnostics.append(f"{label_prefix}_g2_quarantined")
        return True, False, None, False, list(g2_info.get("quarantine_categories") or [])
    return True, False, red_text, True, []


def _validate_prior_dir_boundary(
    pdir: Path,
    *,
    lane: str,
    allowed_prior_roots: tuple[Path, ...],
) -> tuple[bool, str | None]:
    """MF #10: Confine prior_u_local_dir under allowed same-lane roots, reject symlink ancestors & opposite lane."""
    try:
        validate_no_symlink_ancestors(pdir)
    except ValueError:
        return False, "prior_u_local_dir_symlink_ancestor_rejected"

    opposite_lake = DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else DEFAULT_LIVE_LAKE_ROOT
    if paths_overlap(pdir, opposite_lake):
        return False, "prior_u_local_opposite_lane_lake_rejected"

    if not pdir.is_dir() or pdir.is_symlink():
        return False, "prior_u_local_dir_missing_or_symlink"

    if allowed_prior_roots:
        confined_ok = False
        for root in allowed_prior_roots:
            try:
                assert_confined_to(pdir, root, allow_missing_leaf=False)
                confined_ok = True
                break
            except ValueError:
                continue
        if not confined_ok:
            return False, "prior_u_local_dir_outside_allowed_roots"

    return True, None


def _load_prior_handoff_items(
    prior_u_local_dirs: Iterable[Path],
    *,
    lane: str,
    allowed_prior_roots: tuple[Path, ...],
    context: ChainRedactionContext,
    diagnostics: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """MF #10 & #13: Shared-lock consistent read, explicit lane match, authoritative U_REPORT binding, NO premature dedup.

    Loads BOTH prior `falsified_dead_ends` and prior `unverified_hypotheses` (backwards-compatible when absent).
    """
    loaded_dead_ends: list[dict[str, Any]] = []
    loaded_unverified: list[dict[str, Any]] = []
    sources: list[str] = []

    for raw_dir in prior_u_local_dirs:
        pdir = Path(raw_dir)
        ok_b, b_err = _validate_prior_dir_boundary(pdir, lane=lane, allowed_prior_roots=allowed_prior_roots)
        if not ok_b:
            diagnostics.append(b_err or "prior_u_local_dir_rejected")
            continue

        # MF #13: Acquire shared publish lock so U_REPORT / TECH_MEMORY / CERTS are read from one consistent generation!
        pub_lock = pdir.parent / f".{pdir.name}.publish.lock"
        try:
            lock_cm = shared_file_lock(pub_lock, confined_root=pdir.parent)
        except Exception:
            diagnostics.append("prior_u_local_lock_failed")
            continue

        with lock_cm:
            from .post_run_ledger import read_publish_state

            pub_state = read_publish_state(pdir)
            if pub_state.get("tree_revoked") or pub_state.get("revoked"):
                diagnostics.append("prior_u_local_revoked")
                continue
            # 1. Require authoritative U_REPORT.json with EXPLICIT lane == expected_lane!
            urep_p = pdir / "U_REPORT.json"
            if not urep_p.is_file() or urep_p.is_symlink():
                diagnostics.append("prior_u_report_missing")
                continue
            try:
                urep = read_json_object(urep_p)
            except Exception:
                diagnostics.append("prior_u_report_invalid_json")
                continue
            if urep.get("lane") != lane:
                diagnostics.append("prior_u_report_lane_missing_or_mismatch")
                continue
            if urep.get("status") not in ("ok", "degraded"):
                diagnostics.append("prior_u_report_status_not_published")
                continue
            prior_run_id = urep.get("run_id")
            if not isinstance(prior_run_id, str) or not prior_run_id.strip():
                diagnostics.append("prior_u_report_missing_run_id")
                continue
            try:
                validate_single_segment(prior_run_id.strip(), "prior_run_id")
            except ValueError:
                diagnostics.append("prior_u_report_invalid_run_id")
                continue
            prior_run_id = prior_run_id.strip()

            # 1b. Read prior T0_PROMOTION.json & CERTS.jsonl FIRST to identify prior-round winners/T0/positive evals!
            prior_protected_eids: set[str] = set()
            prior_falsified_eids: set[str] = set()
            prior_cert_rows: list[dict[str, Any]] = []
            t0p_p = pdir / "T0_PROMOTION.json"
            if t0p_p.is_file() and not t0p_p.is_symlink():
                try:
                    t0p_doc = read_json_object(t0p_p)
                except Exception:
                    t0p_doc = None
                if isinstance(t0p_doc, dict) and t0p_doc.get("lane") == lane and t0p_doc.get("run_id") == prior_run_id:
                    pt0 = t0p_doc.get("prior_t0")
                    if isinstance(pt0, dict) and isinstance(pt0.get("id"), str) and pt0["id"].strip():
                        prior_protected_eids.add(pt0["id"].strip())
                    pcand = t0p_doc.get("promoted_candidate")
                    if isinstance(pcand, dict) and isinstance(pcand.get("candidate_id"), str) and pcand["candidate_id"].strip():
                        prior_protected_eids.add(pcand["candidate_id"].strip())

            certs_p = pdir / "CERTS.jsonl"
            if certs_p.is_file() and not certs_p.is_symlink():
                try:
                    cert_lines = certs_p.read_text(encoding="utf-8").splitlines()
                except Exception:
                    cert_lines = []
                    diagnostics.append("prior_certs_read_failed")
                if cert_lines:
                    sources.append(f"prior_certs:{prior_run_id}")
                scored_metric_eids: set[str] = set()
                for line in cert_lines:
                    if not line.strip():
                        continue
                    try:
                        c = strict_json_loads(line)
                    except ValueError:
                        continue
                    if not isinstance(c, dict):
                        continue
                    if c.get("lane") != lane or c.get("run_id") != prior_run_id:
                        continue
                    prior_cert_rows.append(c)
                    ck = c.get("claim_kind")
                    ent = c.get("entity_id")
                    if isinstance(ent, str) and ent.strip():
                        if ck == "falsified_fact":
                            prior_falsified_eids.add(ent.strip())
                        elif ck == "metric_value" and str(c.get("ev_ref") or "").startswith("ev:eval/"):
                            scored_metric_eids.add(ent.strip())
                # Any prior-round scored eval_id with NO falsified_fact cert is Host-positive / non-falsified!
                prior_protected_eids.update(scored_metric_eids - prior_falsified_eids)

            # 2. Read prior TECH_MEMORY.json (EXPLICIT lane & run_id binding required!)
            tm_p = pdir / "TECH_MEMORY.json"
            if tm_p.is_file() and not tm_p.is_symlink():
                try:
                    tm_doc = read_json_object(tm_p)
                except Exception:
                    tm_doc = None
                    diagnostics.append("prior_tech_memory_invalid_json")
                if isinstance(tm_doc, dict):
                    if tm_doc.get("lane") != lane or tm_doc.get("run_id") != prior_run_id:
                        diagnostics.append("prior_tech_memory_identity_or_lane_mismatch")
                    else:
                        tm_source_added = False
                        raw_des = tm_doc.get("falsified_dead_ends")
                        if isinstance(raw_des, list):
                            sources.append(f"prior_tech_memory:{prior_run_id}")
                            tm_source_added = True
                            for item in raw_des:
                                if not isinstance(item, dict):
                                    continue
                                hyp = item.get("hypothesis_tried")
                                rea = item.get("objective_failure_reason")
                                reo = item.get("reopen_condition")
                                evr = item.get("evidence_ref")
                                prov = item.get("provenance_run_id")
                                if not all(isinstance(x, str) and x.strip() for x in (hyp, rea, reo, evr, prov)):
                                    continue
                                if not _SAFE_EV_REF_RE.fullmatch(evr.strip()):
                                    diagnostics.append("prior_dead_end_invalid_ev_ref")
                                    continue
                                try:
                                    validate_single_segment(prov.strip(), "provenance_run_id")
                                except ValueError:
                                    diagnostics.append("prior_dead_end_invalid_provenance")
                                    continue
                                # Filter out prior mislabeled winners/T0/positive wrap-ups so stale bugs never chain forward!
                                ev_s = evr.strip()
                                ev_eid = ev_s[len("ev:eval/") :] if ev_s.startswith("ev:eval/") else None
                                if (
                                    (ev_eid and ev_eid in prior_protected_eids)
                                    or _POSITIVE_SECTION_HEADING_RE.search(hyp.strip())
                                    or _POSITIVE_DEAD_END_PROSE_RE.search(rea.strip())
                                    or re.search(r"(?i)\bpre-[A-Z]\d+\b[^\n.]{0,80}\b(?:rejected|failed|regressed)\b", rea.strip())
                                ):
                                    diagnostics.append("prior_dead_end_protected_winner_filtered")
                                    continue
                                red_hyp, ok_h = _redact_text_fail_closed(hyp.strip(), context=context)
                                red_rea, ok_r = _redact_text_fail_closed(rea.strip(), context=context)
                                red_reo, ok_o = _redact_text_fail_closed(reo.strip(), context=context)
                                if not (ok_h["passed"] and ok_r["passed"] and ok_o["passed"]):
                                    diagnostics.append("prior_dead_end_g2_rejected")
                                    continue
                                assert red_hyp is not None and red_rea is not None and red_reo is not None
                                # Recompute deterministic dead_end_id from verified content (never trust arbitrary prior ID)
                                did = _normalize_dead_end_id(red_hyp, red_rea, ev_s)
                                # Note: NO deduplication yet! MF #10 requires G2+G5+numeric validation BEFORE dedup!
                                loaded_dead_ends.append(
                                    {
                                        "dead_end_id": did,
                                        "hypothesis_tried": red_hyp,
                                        "objective_failure_reason": red_rea,
                                        "reopen_condition": red_reo,
                                        "evidence_ref": ev_s,
                                        "provenance_run_id": prov.strip(),
                                        "carried_forward": True,
                                    }
                                )

                        raw_uhs = tm_doc.get("unverified_hypotheses")
                        if isinstance(raw_uhs, list):
                            if not tm_source_added:
                                sources.append(f"prior_tech_memory:{prior_run_id}")
                            for item in raw_uhs:
                                if not isinstance(item, dict):
                                    continue
                                hyp = item.get("hypothesis")
                                st_val = item.get("status")
                                cond = item.get("applicable_conditions")
                                rea = item.get("unverified_reason")
                                evr = item.get("evidence_ref")
                                prov = item.get("provenance_run_id")
                                if st_val != "pending_test":
                                    diagnostics.append("prior_unverified_invalid_status")
                                    continue
                                if not all(isinstance(x, str) and x.strip() for x in (hyp, cond, rea, evr, prov)):
                                    continue
                                if not _SAFE_EV_REF_RE.fullmatch(evr.strip()):
                                    diagnostics.append("prior_unverified_invalid_ev_ref")
                                    continue
                                try:
                                    validate_single_segment(prov.strip(), "provenance_run_id")
                                except ValueError:
                                    diagnostics.append("prior_unverified_invalid_provenance")
                                    continue
                                red_hyp, ok_h = _redact_text_fail_closed(hyp.strip(), context=context)
                                red_cond, ok_c = _redact_text_fail_closed(cond.strip(), context=context)
                                red_rea, ok_r = _redact_text_fail_closed(rea.strip(), context=context)
                                if not (ok_h["passed"] and ok_c["passed"] and ok_r["passed"]):
                                    diagnostics.append("prior_unverified_g2_rejected")
                                    continue
                                assert red_hyp is not None and red_cond is not None and red_rea is not None
                                hid = _normalize_unverified_hypothesis_id(red_hyp, red_cond, evr.strip())
                                loaded_unverified.append(
                                    {
                                        "hypothesis_id": hid,
                                        "hypothesis": red_hyp,
                                        "status": "pending_test",
                                        "applicable_conditions": red_cond,
                                        "unverified_reason": red_rea,
                                        "evidence_ref": evr.strip(),
                                        "provenance_run_id": prov.strip(),
                                        "carried_forward": True,
                                    }
                                )

            # 3. Emit prior CERTS.jsonl falsified_fact entries (EXPLICIT lane & run_id already verified above!)
            for c in prior_cert_rows:
                if c.get("claim_kind") != "falsified_fact":
                    continue
                fcode = str(c.get("falsified_hypothesis_code") or "falsified_fact")
                ent = str(c.get("entity_id") or prior_run_id)
                evr = str(c.get("ev_ref") or "")
                if not _SAFE_EV_REF_RE.fullmatch(evr):
                    continue
                desc, reopen = _FALSIFIED_CODE_DESCRIPTIONS.get(
                    fcode,
                    (
                        f"Host verified falsification code `{fcode}`.",
                        "Reopen only if underlying mechanism or evaluation surface changes.",
                    ),
                )
                hyp = f"Prior candidate `{ent}` falsified under `{fcode}`."
                did = _normalize_dead_end_id(hyp, desc, evr)
                loaded_dead_ends.append(
                    {
                        "dead_end_id": did,
                        "hypothesis_tried": hyp,
                        "objective_failure_reason": desc,
                        "reopen_condition": reopen,
                        "evidence_ref": evr,
                        "provenance_run_id": prior_run_id,
                        "carried_forward": True,
                    }
                )

    return loaded_dead_ends, loaded_unverified, sources


def _load_prior_dead_ends(
    prior_u_local_dirs: Iterable[Path],
    *,
    lane: str,
    allowed_prior_roots: tuple[Path, ...],
    context: ChainRedactionContext,
    diagnostics: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    dead_ends, _unverified, sources = _load_prior_handoff_items(
        prior_u_local_dirs,
        lane=lane,
        allowed_prior_roots=allowed_prior_roots,
        context=context,
        diagnostics=diagnostics,
    )
    return dead_ends, sources


def prepare_redacted_note_inputs(
    *,
    run_id: str,
    lane: str,
    task: str,
    run_path: Path,
    current_ruler_id: str,
    eval_rows_by_id: dict[str, dict[str, Any]],
    falsified_certs: list[dict[str, Any]],
    context: ChainRedactionContext,
    prior_u_local_dirs: Iterable[Path] = (),
    allowed_prior_roots: tuple[Path, ...] = (),
    host_unverified_hypotheses: Iterable[dict[str, Any]] = (),
    t0_id: str | None = None,
    t0_dev_score: float | None = None,
    direction: int = 1,
    protected_winner_ids: Iterable[str] = (),
) -> RedactedNoteInputs:
    """Strictly read-only ingestion + mandatory pre-G2 redaction + safe diff filename projection (MF #8)."""
    validate_single_segment(run_id, "run_id")
    validate_lane(lane)
    diagnostics: list[str] = []
    mapper = context.build_mapper()
    run_root = Path(run_path)

    # 1. Read trajectory/NOTES.md with ancestor symlink rejection, confinement, size cap, & pre-G2 redaction
    notes_found, notes_sym_rej, notes_redacted_text, notes_g2_passed, notes_quarantine_cats = (
        _read_confined_markdown_file(
            run_root,
            ("trajectory", "NOTES.md"),
            label_prefix="notes_md",
            max_bytes=MAX_NOTES_BYTES,
            context=context,
            diagnostics=diagnostics,
        )
    )
    notes_present = bool(notes_found and not notes_sym_rej)

    # 2. Read FALSIFIED.md in priority order: (a) trajectory/FALSIFIED.md, (b) fallback work/FALSIFIED.md
    falsified_present = False
    falsified_source_rel: str | None = None
    falsified_redacted_text: str | None = None
    falsified_g2_passed = True
    falsified_quarantine_cats: list[str] = []

    f_traj_found, f_traj_sym_rej, f_traj_red, f_traj_g2, f_traj_q = _read_confined_markdown_file(
        run_root,
        ("trajectory", "FALSIFIED.md"),
        label_prefix="falsified_md",
        max_bytes=MAX_FALSIFIED_BYTES,
        context=context,
        diagnostics=diagnostics,
    )
    if f_traj_found:
        if f_traj_sym_rej:
            falsified_g2_passed = False
        else:
            falsified_present = True
            falsified_source_rel = "trajectory/FALSIFIED.md"
            falsified_redacted_text = f_traj_red
            falsified_g2_passed = f_traj_g2
            falsified_quarantine_cats = f_traj_q
    else:
        f_work_found, f_work_sym_rej, f_work_red, f_work_g2, f_work_q = _read_confined_markdown_file(
            run_root,
            ("work", "FALSIFIED.md"),
            label_prefix="falsified_md",
            max_bytes=MAX_FALSIFIED_BYTES,
            context=context,
            diagnostics=diagnostics,
        )
        if f_work_found:
            if f_work_sym_rej:
                falsified_g2_passed = False
            else:
                falsified_present = True
                falsified_source_rel = "work/FALSIFIED.md"
                falsified_redacted_text = f_work_red
                falsified_g2_passed = f_work_g2
                falsified_quarantine_cats = f_work_q

    traj_dir = run_root / "trajectory"
    diffs: list[RedactedDiffEntry] = []
    diffs_dir = traj_dir / "candidate_diffs"
    if traj_dir.is_symlink() or diffs_dir.is_symlink():
        if diffs_dir.is_symlink() or traj_dir.is_symlink():
            diagnostics.append("candidate_diffs_dir_symlink_rejected")
    elif diffs_dir.is_dir():
        diff_files: list[Path] = []
        for p in sorted(diffs_dir.iterdir(), key=lambda x: x.name):
            if not p.name.endswith(".diff"):
                continue
            try:
                st_p = os.lstat(p)
            except OSError:
                diagnostics.append("diff_file_read_error")
                continue
            if stat.S_ISLNK(st_p.st_mode) or not stat.S_ISREG(st_p.st_mode):
                diagnostics.append("diff_file_non_regular_rejected")
                continue
            diff_files.append(p)
        if len(diff_files) > MAX_DIFF_FILES:
            diagnostics.append("candidate_diffs_count_bounded")
            diff_files = diff_files[:MAX_DIFF_FILES]

        for d_idx, fp in enumerate(diff_files, start=1):
            # MF #8: Project filename safely — ONLY verified Host eval_id keeps its hash; all other filenames are anonymized!
            cand_ref: str | None = None
            if _EVAL_FULL_RE.fullmatch(fp.stem) and fp.stem in eval_rows_by_id:
                cand_ref = fp.stem
                safe_fname = f"{cand_ref}.diff"
            else:
                safe_fname = f"diff_{d_idx:03d}_{mapper.short_tag('diff', fp.name)}.diff"

            fd_diff = -1
            try:
                st_d = os.lstat(fp)
                if stat.S_ISLNK(st_d.st_mode) or not stat.S_ISREG(st_d.st_mode):
                    diagnostics.append("diff_file_non_regular_rejected")
                    continue
                fd_diff = os.open(fp, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                st_f = os.fstat(fd_diff)
                if not stat.S_ISREG(st_f.st_mode):
                    diagnostics.append("diff_file_non_regular_rejected")
                    continue
                orig_size = int(st_f.st_size)
                max_read = MAX_DIFF_SNIPPET_BYTES * 4
                chunks_d: list[bytes] = []
                rem_d = max_read
                while rem_d > 0:
                    buf = os.read(fd_diff, min(65536, rem_d))
                    if not buf:
                        break
                    chunks_d.append(buf)
                    rem_d -= len(buf)
                raw_bytes = b"".join(chunks_d)
            except OSError:
                diagnostics.append("diff_file_read_error")
                continue
            finally:
                if fd_diff >= 0:
                    try:
                        os.close(fd_diff)
                    except OSError:
                        pass
            truncated = orig_size > MAX_DIFF_SNIPPET_BYTES
            raw_full = raw_bytes[: MAX_DIFF_SNIPPET_BYTES * 4].decode("utf-8", errors="replace")
            raw_snippet = raw_bytes[:MAX_DIFF_SNIPPET_BYTES].decode("utf-8", errors="replace")
            if truncated:
                raw_snippet = raw_snippet.rstrip() + "\n[TRUNCATED_BOUNDED_DIFF_SNIPPET]\n"

            # First G2-redact snippet; if it fails G2, quarantine this single diff cleanly (MF #8)!
            red_snip, dg2 = _redact_text_fail_closed(raw_snippet, context=context)
            touched = _extract_touched_modules_from_diff(raw_full) if dg2["passed"] else []
            safe_touched: list[str] = []
            for mod in touched:
                rmod, mg2 = _redact_text_fail_closed(mod, context=context)
                if mg2["passed"] and rmod and rmod == mod and "[REDACTED" not in rmod:
                    safe_touched.append(rmod)

            if red_snip is None:
                diagnostics.append("diff_snippet_g2_quarantined")
                diffs.append(
                    RedactedDiffEntry(
                        safe_filename=safe_fname,
                        candidate_ref=cand_ref,
                        touched_modules=[],
                        redacted_snippet=None,
                        original_bytes=orig_size,
                        truncated=truncated,
                        g2_passed=False,
                        g2_quarantine_categories=list(dg2.get("quarantine_categories") or []),
                    )
                )
            else:
                raw_syms = _extract_changed_symbols_from_diff(red_snip)
                safe_syms: list[str] = []
                for sym in raw_syms:
                    rsym, sg2 = _redact_text_fail_closed(sym, context=context)
                    if sg2["passed"] and rsym and rsym == sym and "[REDACTED" not in rsym:
                        safe_syms.append(rsym)
                diffs.append(
                    RedactedDiffEntry(
                        safe_filename=safe_fname,
                        candidate_ref=cand_ref,
                        touched_modules=safe_touched,
                        redacted_snippet=red_snip,
                        original_bytes=orig_size,
                        truncated=truncated,
                        g2_passed=True,
                        changed_symbols=safe_syms,
                    )
                )

    prior_dead_ends, prior_unverified, prior_sources = _load_prior_handoff_items(
        prior_u_local_dirs,
        lane=lane,
        allowed_prior_roots=allowed_prior_roots,
        context=context,
        diagnostics=diagnostics,
    )

    return RedactedNoteInputs(
        run_id=run_id,
        lane=lane,
        task=task,
        current_ruler_id=current_ruler_id,
        notes_present=notes_present,
        notes_redacted_text=notes_redacted_text,
        notes_g2_passed=notes_g2_passed,
        notes_g2_quarantine_categories=notes_quarantine_cats,
        diffs=diffs,
        eval_rows_by_id=eval_rows_by_id,
        falsified_certs=falsified_certs,
        prior_dead_ends=prior_dead_ends,
        prior_sources_loaded=prior_sources,
        diagnostics=diagnostics,
        falsified_present=falsified_present,
        falsified_source_rel=falsified_source_rel,
        falsified_redacted_text=falsified_redacted_text,
        falsified_g2_passed=falsified_g2_passed,
        falsified_g2_quarantine_categories=falsified_quarantine_cats,
        host_unverified_hypotheses=list(host_unverified_hypotheses),
        prior_unverified_hypotheses=prior_unverified,
        t0_id=t0_id,
        t0_dev_score=t0_dev_score,
        direction=direction,
        protected_winner_ids=frozenset(
            w.strip() for w in protected_winner_ids if isinstance(w, str) and w.strip()
        ),
    )


# ---------------------------------------------------------------------------
# Pluggable SynthesizerBackend Protocol + Deterministic & LLM Implementations
# ---------------------------------------------------------------------------


@dataclass
class SynthesizerRawResult:
    mechanism_changes: list[dict[str, Any]]
    falsified_dead_ends: list[dict[str, Any]]
    backend_mode: str
    unverified_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    failed_reason_code: str | None = None


class SynthesizerBackend(ABC):
    """Pluggable objective note synthesizer interface (deterministic or read-only LLM)."""

    mode_name: str = "base"

    @abstractmethod
    def synthesize(self, inputs: RedactedNoteInputs) -> SynthesizerRawResult:
        """Produce candidate closed-set `mechanism_changes[]` and `falsified_dead_ends[]` from G2-redacted inputs."""


def _clean_deterministic_prose(text: str, *, max_len: int = 200) -> str:
    """Extract clean, strategy-free, ungrounded-number-free objective technical text from redacted notes (MF #9)."""
    s = text.strip()
    s = re.sub(r"^[#>*\-\s]+", "", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = s.replace("**", "")
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[REDACTED_[A-Z0-9_]+\]", "[REDACTED]", s)
    s = re.sub(r"\([^)]{0,120}\)", " ", s)
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?\b", " ", s)
    s = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:UTC|GMT)?\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\$\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)", " ", s)
    # Cleanly rewrite/remove common numeric idioms so stripping numbers does not leave broken fragments
    s = re.sub(r"(?i)\bfast-\d+\b", "fast-eval", s)
    s = re.sub(r"(?i)\bdev-\d+\b", "dev-eval", s)
    s = re.sub(
        r"(?i)\b\d+-(page|slide|node|step|shot|salt|fold|bit|way|call|turn|pass|stage|layer|track)s?\b",
        r"multi-\1",
        s,
    )
    s = re.sub(
        r"(?i)\b(?:avg/max|avg|max|min|wall)\s+[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[+-]?(?:\d+(?:\.\d+)?|\.\d+))*\s*(?:ms|us|ns|s|sec|secs|min|mins|h|hr|hrs)\b",
        " ",
        s,
    )
    s = re.sub(r"(?i)\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?){1,3}\s*(?:hard/valid|valid|pass|phase\s+errors?)\b", " ", s)
    s = re.sub(r"(?i)\b\d+(?:\.\d+)?\s*(?:×|x)\s*\d+(?:\.\d+)?\b", "multi", s)
    s = re.sub(r"(?i)[<>≤≥]=?\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*%?", " ", s)
    s = re.sub(r"(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(?:\d+(?:\.\d+)?|\.\d+)){1,3}(?![A-Za-z0-9_])", " ", s)
    s = re.sub(r"(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*[-–—→×x]\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![A-Za-z0-9_])", " ", s)
    s = re.sub(
        r"(?i)\b(?:on|at|by|in|after|within|over)\s+[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*(?:%|ms|us|ns|s|sec|secs|min|mins|h|kb|mb|gb|x))?(?:\s+and\s+[+-]?(?:\d+(?:\.\d+)?|\.\d+))?\b",
        " ",
        s,
    )
    # Preserve readable token for explicit HTTP 429 / 429 budget_in_flight before stripping bare numbers (S8: never mangle `1429 row cases`)
    s = _HTTP_429_BIF_RE.sub("rate_limited_retryable budget_in_flight", s)
    s = _EXPLICIT_HTTP_429_RE.sub("rate_limited_retryable", s)
    # Glue domain labels like "bank 7" -> "bank7", "fold 0" -> "fold0"
    s = re.sub(r"\b(bank|fold|stage|phase|pass|layer|head|tier|arm|seat|case|slide)\s+(\d+)\b", r"\1\2", s, flags=re.IGNORECASE)
    # MF #9: Strip ALL remaining standalone AND unit-suffixed numeric literals (`31s`, `5.5ms`, `128MB`, `2.5x`, `50%`, `.35`)!
    s = _UNIT_NUM_RE.sub(" ", s)
    # Polish leftover dashes / orphaned slashes / dangling conjunctions / punctuation spacing
    s = re.sub(r"\s*[→←]+\s*", " ", s)
    s = re.sub(r"\s+/\s+", " ", s)
    s = re.sub(r"([A-Za-z])-\s+", r"\1 ", s)
    s = re.sub(r"\s+-(?=[A-Za-z])", " ", s)
    s = re.sub(r"\b(?:on|at|by|in|for|of)\s+(?=[,.;:]|$)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", s)
    s = re.sub(r":\s*,", ":", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-—–./")
    if len(s) > max_len:
        cut = s[: max_len - 3]
        ws = cut.rfind(" ")
        if ws >= (max_len - 3) // 2:
            cut = cut[:ws]
        s = cut.rstrip(" ,;:-") + "..."
    return s


def _match_all_eval_ids_in_text(text: str, eval_rows_by_id: dict[str, dict[str, Any]]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for m in _EVAL_FULL_RE.finditer(text):
        eid = m.group(0)
        if eid in eval_rows_by_id and eid not in seen:
            seen.add(eid)
            found.append(eid)
    for m in _EVAL_SHORT_RE.finditer(text):
        pref = m.group(0)
        matches = [k for k in eval_rows_by_id if k.startswith(pref)]
        if len(matches) == 1 and matches[0] not in seen:
            seen.add(matches[0])
            found.append(matches[0])
    return found


def _match_eval_id_in_text(text: str, eval_rows_by_id: dict[str, dict[str, Any]]) -> str | None:
    found = _match_all_eval_ids_in_text(text, eval_rows_by_id)
    return found[0] if found else None


def _extract_failure_sentence(raw_line: str) -> str:
    """Extract the specific sentence within a paragraph that contains the dead-end failure claim."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?。；;])\s+", raw_line.strip()) if p.strip()]
    if len(parts) <= 1:
        return raw_line.strip()
    for idx, sent in enumerate(parts):
        if _NON_DEAD_END_LINE_RE.search(sent):
            continue
        if _DEAD_END_HINT_RE.search(sent):
            # Preserve immediately preceding factual context when the failure verdict sentence is short (e.g. "Rejected, no new Host/MID request.")
            if len(sent) < 60 and idx > 0 and not _NON_DEAD_END_LINE_RE.search(parts[idx - 1]):
                return f"{parts[idx - 1]} {sent}"
            return sent
    return ""


def _parse_markdown_sections(notes_text: str) -> list[dict[str, Any]]:
    """Split redacted NOTES.md into heading-anchored sections with 1-based line numbers."""
    sections: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line_no, raw_line in enumerate(notes_text.splitlines(), start=1):
        line = raw_line.rstrip()
        if re.match(r"^#{1,3}\s+\S", line):
            if cur is not None:
                sections.append(cur)
            cur = {"heading": line.lstrip("#").strip(), "line_no": line_no, "lines": []}
        else:
            if cur is None:
                cur = {"heading": "Overview", "line_no": line_no, "lines": []}
            if line.strip():
                cur["lines"].append((line_no, line.strip()))
    if cur is not None:
        sections.append(cur)
    return sections


_CONTAINER_HEADING_RE = re.compile(
    r"(?i)^(?:"
    r"overview|falsified(?:\s+(?:hypotheses|ledger|dead\s+ends|entries|ideas))?|"
    r"(?:bounded\s+)?negative\s+findings|dead\s+ends|unverified(?:\s*/?\s*pending[- ]?test)?(?:\s+hypotheses)?|"
    r"pending(?:[- ]?test)?(?:\s+hypotheses)?|execution\s+failures?|runtime\s+errors?|"
    r"证伪(?:列表|记录|账本|假设)?|待测(?:假设|列表)?|未验证(?:假设)?|执行失败(?:列表)?|"
    r"falsified\.md"
    r")$"
)

_FIELD_PREFIX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("status", re.compile(r"(?i)^(?:status|verdict|state|classification|状态|结论)\s*[:：]\s*(.+)$")),
    ("hypothesis", re.compile(r"(?i)^(?:hypothesis|idea|claim|hypothesis_tried|假设|猜想)\s*[:：]\s*(.+)$")),
    (
        "conditions",
        re.compile(r"(?i)^(?:applicable[\s_-]*conditions?|conditions?|scope|context|适用条件|条件|适用范围)\s*[:：]\s*(.+)$"),
    ),
    (
        "evidence",
        re.compile(
            r"(?i)^(?:counterexample(?:\s*/\s*evidence)?|evidence(?:\s+location)?|failure(?:\s+reason)?|reason|result|证据|反例|原因|失败原因|结果)\s*[:：]\s*(.+)$"
        ),
    ),
    ("reopen", re.compile(r"(?i)^(?:reopen(?:\s+conditions?)?|重开条件)\s*[:：]\s*(.+)$")),
)


def _extract_pipe_kv_parts(raw_line: str) -> dict[str, str]:
    """Extract structured `hypothesis | conditions: ... | evidence: ... | status: ...` from a ledger bullet."""
    text = re.sub(r"^[\-\*•]+\s*", "", raw_line.strip())
    status_tag = ""
    m_tag = re.match(r"^\[([^\]]{1,48})\]\s*(.+)$", text)
    if m_tag:
        status_tag = m_tag.group(1).strip()
        text = m_tag.group(2).strip()
    parts = [p.strip() for p in re.split(r"\s*[|｜]\s*", text) if p.strip()]
    out: dict[str, str] = {}
    if status_tag:
        out["status"] = status_tag
    free_parts: list[str] = []
    for part in parts:
        matched_key: str | None = None
        for fkey, fpat in _FIELD_PREFIX_PATTERNS:
            fm = fpat.match(part)
            if fm:
                out[fkey] = fm.group(1).strip()
                matched_key = fkey
                break
        if matched_key is None:
            free_parts.append(part)
    if free_parts and "hypothesis" not in out:
        first_free = free_parts[0]
        m_bold = re.match(r"^\*\*([^*]{4,220})\*\*\s*(.+)$", first_free)
        if m_bold and len(free_parts) == 1 and "evidence" not in out:
            out["hypothesis"] = m_bold.group(1).strip()
            out["evidence"] = m_bold.group(2).strip()
        else:
            out["hypothesis"] = first_free
            if len(free_parts) > 1 and "evidence" not in out:
                out["evidence"] = "; ".join(free_parts[1:])
    elif free_parts and "evidence" not in out:
        out["evidence"] = "; ".join(free_parts)
    return out


def _collect_host_falsified_eval_ids(falsified_certs: Iterable[dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for fc in falsified_certs:
        if not isinstance(fc, dict):
            continue
        ent = fc.get("entity_id")
        if isinstance(ent, str) and ent.strip():
            out.add(ent.strip())
        evr = fc.get("ev_ref")
        if isinstance(evr, str) and evr.strip().startswith("ev:eval/"):
            out.add(evr.strip()[len("ev:eval/") :])
    return out


def _classify_eval_host_truth(
    eid: str,
    eval_rows_by_id: dict[str, dict[str, Any]],
    host_falsified_eval_ids: set[str],
) -> str:
    """Classify an eval_id against authoritative Host truth.

    Returns one of:
    - "host_falsified": proven falsified by Host (in falsified_certs or wrong_ruler_rejected)
    - "host_scored_not_falsified": Host-scored finite eval NOT falsified (winner, T0, or improved/valid candidate)
    - "host_unscored_exec_failure": Host-observed unscored execution failure (error/timeout/oom/cancelled/running/queued)
    - "unknown": not present in current run's Host eval_rows_by_id
    """
    if eid not in eval_rows_by_id:
        return "unknown"
    erow = eval_rows_by_id[eid]
    if eid in host_falsified_eval_ids or erow.get("classification") == "wrong_ruler_rejected":
        return "host_falsified"
    if erow.get("state") == "scored" and erow.get("score_finite"):
        return "host_scored_not_falsified"
    return "host_unscored_exec_failure"


def _build_host_falsified_dead_ends(
    *,
    run_id: str,
    falsified_certs: Iterable[dict[str, Any]],
    diffs_by_cand: dict[str, RedactedDiffEntry] | None = None,
) -> list[dict[str, Any]]:
    """Build authoritative Host-proven dead-end entries directly from `falsified_certs` (prioritized before note dedup)."""
    out: list[dict[str, Any]] = []
    dmap = diffs_by_cand or {}
    for fc in falsified_certs:
        if not isinstance(fc, dict):
            continue
        fcode = str(fc.get("falsified_hypothesis_code") or "falsified_fact")
        ent = str(fc.get("entity_id") or run_id)
        ev_ref = str(fc.get("ev_ref") or f"ev:cert/{fc.get('cert_id', 'unknown')}")
        desc, reopen = _FALSIFIED_CODE_DESCRIPTIONS.get(
            fcode,
            (
                f"Host verified falsification code `{fcode}`.",
                "Reopen only if underlying mechanism or evaluation surface changes.",
            ),
        )
        matched_diff = dmap.get(ent)
        if matched_diff and matched_diff.touched_modules:
            mods = ", ".join(matched_diff.touched_modules[:4])
            hyp = f"Candidate `{ent}` modifying {mods}."
        else:
            hyp = f"Candidate `{ent}` evaluated under `{fcode}` check."
        did = _normalize_dead_end_id(hyp, desc, ev_ref)
        out.append(
            {
                "dead_end_id": did,
                "hypothesis_tried": hyp,
                "objective_failure_reason": desc,
                "reopen_condition": reopen,
                "evidence_ref": ev_ref,
                "provenance_run_id": run_id,
                "carried_forward": False,
            }
        )
    return out


def _call_g5_number_checker(
    checker: Callable[..., list[str]],
    text_val: str,
    extra_idents: Iterable[str],
    entity_ref: str | None = None,
) -> list[str]:
    """Invoke entity-bound 3-arg g5_number_checker, preserving compatibility with 2-arg callers."""
    try:
        return list(checker(text_val, extra_idents, entity_ref))
    except TypeError:
        return list(checker(text_val, extra_idents))


def _parse_falsified_markdown(
    redacted_text: str,
    *,
    run_id: str,
    eval_rows_by_id: dict[str, dict[str, Any]],
    falsified_certs: Iterable[dict[str, Any]] = (),
    diagnostics: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse redacted FALSIFIED.md into `(falsified_dead_ends, unverified_hypotheses)` (Skills 2.0 separation)."""
    falsified_out: list[dict[str, Any]] = []
    unverified_out: list[dict[str, Any]] = []
    host_falsified_ids = _collect_host_falsified_eval_ids(falsified_certs)
    sections = _parse_markdown_sections(redacted_text)

    def _emit_entry(
        *,
        line_no: int,
        raw_block: str,
        hyp_raw: str,
        cond_raw: str,
        ev_raw: str,
        reopen_raw: str,
        status_raw: str,
        section_is_pending: bool,
    ) -> None:
        # G5 hard check on raw extracted fields (zero strategy/ranking/directive/marker leakage)
        check_fields = [hyp_raw, cond_raw, ev_raw, reopen_raw, status_raw]
        if any(_contains_marker_injection(t) or _contains_g5_strategy(t) for t in check_fields if t):
            diagnostics.append("falsified_md_entry_g5_skipped")
            return

        cand_ref = _match_eval_id_in_text(raw_block, eval_rows_by_id)
        ev_ref = f"ev:eval/{cand_ref}" if cand_ref else f"ev:falsified/l{line_no}"

        hyp_clean = _clean_deterministic_prose(hyp_raw, max_len=160)
        cond_clean = _clean_deterministic_prose(cond_raw, max_len=160) if cond_raw else ""
        ev_clean = _clean_deterministic_prose(ev_raw, max_len=160) if ev_raw else ""
        reopen_clean = _clean_deterministic_prose(reopen_raw, max_len=160) if reopen_raw else ""

        if not hyp_clean or len(hyp_clean) < 4:
            return
        if any(_contains_marker_injection(t) or _contains_g5_strategy(t) for t in (hyp_clean, cond_clean, ev_clean, reopen_clean) if t):
            diagnostics.append("falsified_md_entry_g5_skipped")
            return

        host_truth = (
            _classify_eval_host_truth(cand_ref, eval_rows_by_id, host_falsified_ids)
            if cand_ref is not None
            else "unknown"
        )
        # S8 precedence: Host current truth > row-level explicit status > unambiguous heading > text hints
        row_explicit_pending = bool(
            status_raw and (_PENDING_STATUS_VALUE_RE.search(status_raw) or _PENDING_OR_EXEC_FAILURE_RE.search(status_raw))
        )
        row_explicit_falsified = bool(
            status_raw and _EXPLICIT_FALSIFIED_STATUS_RE.search(status_raw) and not row_explicit_pending
        )
        if host_truth == "host_unscored_exec_failure":
            is_pending = True
        elif host_truth in ("host_falsified", "host_scored_not_falsified"):
            is_pending = False
        elif row_explicit_pending:
            is_pending = True
        elif row_explicit_falsified:
            is_pending = False
        else:
            is_pending = bool(
                section_is_pending
                or _PENDING_OR_EXEC_FAILURE_RE.search(ev_raw)
                or _PENDING_OR_EXEC_FAILURE_RE.search(hyp_raw)
                or _PENDING_OR_EXEC_FAILURE_RE.search(raw_block)
            )

        if is_pending:
            if len(unverified_out) >= MAX_UNVERIFIED_HYPOTHESES:
                return
            cond_final = cond_clean or "Observed under source run evaluation setup."
            reason_final = ev_clean or "Execution failure or unverified status recorded in FALSIFIED ledger (pending_test, not falsified)."
            hid = _normalize_unverified_hypothesis_id(hyp_clean, cond_final, ev_ref)
            unverified_out.append(
                {
                    "hypothesis_id": hid,
                    "hypothesis": hyp_clean,
                    "status": "pending_test",
                    "applicable_conditions": cond_final,
                    "unverified_reason": reason_final,
                    "evidence_ref": ev_ref,
                    "provenance_run_id": run_id,
                    "carried_forward": False,
                }
            )
        else:
            if len(falsified_out) >= MAX_DEAD_ENDS:
                return
            if cond_clean and ev_clean:
                failure_reason = f"Conditions: {cond_clean}; Counterexample: {ev_clean}."
            elif ev_clean:
                failure_reason = ev_clean
            elif cond_clean:
                failure_reason = f"Falsified under conditions: {cond_clean}."
            else:
                failure_reason = "Recorded as falsified in FALSIFIED ledger."
            if len(failure_reason) > 220:
                failure_reason = failure_reason[:217].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
            reopen_final = reopen_clean or "Reopen only if applicable conditions or evaluation surface changes."
            did = _normalize_dead_end_id(hyp_clean, failure_reason, ev_ref)
            falsified_out.append(
                {
                    "dead_end_id": did,
                    "hypothesis_tried": hyp_clean,
                    "objective_failure_reason": failure_reason,
                    "reopen_condition": reopen_final,
                    "evidence_ref": ev_ref,
                    "provenance_run_id": run_id,
                    "carried_forward": False,
                }
            )

    def _parse_table_and_bullet_lines(lines: list[tuple[int, str]], *, section_is_pending: bool) -> bool:
        """Parse Markdown tables and bullet ledger lines; return True if at least one table was present."""
        table_headers: list[str] = []
        saw_table = False
        for line_no, raw_line in lines:
            st = raw_line.strip()
            if not st:
                continue
            if st.startswith(("|", "｜")) and st.endswith(("|", "｜")):
                cells = [c.strip() for c in re.split(r"[|｜]", st.strip("|｜"))]
                if all(re.fullmatch(r"[-:\s]+", c) for c in cells if c):
                    saw_table = True
                    continue
                lower_cells = [c.lower() for c in cells]
                if not table_headers and any(
                    kw in " ".join(lower_cells)
                    for kw in ("hypothesis", "status", "evidence", "condition", "verdict", "假设", "状态", "证据", "结论")
                ):
                    table_headers = lower_cells
                    saw_table = True
                    continue
                if table_headers and len(cells) >= 2:
                    saw_table = True
                    row_map: dict[str, str] = {}
                    for h_name, c_val in zip(table_headers, cells):
                        if any(k in h_name for k in ("status", "verdict", "state", "状态", "结论")):
                            row_map["status"] = c_val
                        elif any(k in h_name for k in ("hypothesis", "idea", "experiment", "假设")):
                            row_map["hypothesis"] = c_val
                        elif any(k in h_name for k in ("condition", "scope", "条件")):
                            row_map["conditions"] = c_val
                        elif any(k in h_name for k in ("evidence", "counter", "reason", "error", "note", "证据", "反例", "原因")):
                            row_map["evidence"] = c_val
                        elif any(k in h_name for k in ("reopen", "重开")):
                            row_map["reopen"] = c_val
                    _emit_entry(
                        line_no=line_no,
                        raw_block=st,
                        hyp_raw=row_map.get("hypothesis") or cells[0],
                        cond_raw=row_map.get("conditions", ""),
                        ev_raw=row_map.get("evidence", ""),
                        reopen_raw=row_map.get("reopen", ""),
                        status_raw=row_map.get("status", ""),
                        section_is_pending=section_is_pending,
                    )
                continue
            if re.match(r"^[\-\*•]\s+", st):
                kv = _extract_pipe_kv_parts(st)
                _emit_entry(
                    line_no=line_no,
                    raw_block=st,
                    hyp_raw=kv.get("hypothesis", ""),
                    cond_raw=kv.get("conditions", ""),
                    ev_raw=kv.get("evidence", ""),
                    reopen_raw=kv.get("reopen", ""),
                    status_raw=kv.get("status", ""),
                    section_is_pending=section_is_pending,
                )
        return saw_table

    for sec in sections:
        heading_raw = sec["heading"].strip()
        sec_line = int(sec["line_no"])
        lines = sec["lines"]
        if not lines and (not heading_raw or _CONTAINER_HEADING_RE.fullmatch(heading_raw)):
            continue

        sec_is_container = bool(not heading_raw or _CONTAINER_HEADING_RE.fullmatch(heading_raw))
        # S8: Mixed headings like "已证伪与待测账本" contain both falsified and pending terms and must NOT demote the whole section
        sec_is_pending = bool(
            _PENDING_OR_EXEC_FAILURE_RE.search(heading_raw)
            and not _FALSIFIED_HEADING_HINT_RE.search(heading_raw)
        )
        has_md_table = any(
            ln.strip().startswith(("|", "｜")) and ln.strip().endswith(("|", "｜")) for _, ln in lines
        )

        if sec_is_container or has_md_table:
            _parse_table_and_bullet_lines(lines, section_is_pending=sec_is_pending)
            continue

        # Named entry section (e.g. `## F1: Target tail clipping`)
        fields: dict[str, str] = {}
        extra_body: list[str] = []
        raw_block_parts = [heading_raw]
        for _ln, raw_line in lines:
            st = re.sub(r"^[\-\*•]+\s*", "", raw_line.strip())
            if not st:
                continue
            if _contains_g5_strategy(st) or _contains_marker_injection(st):
                diagnostics.append("falsified_md_directive_line_skipped")
                continue
            raw_block_parts.append(st)
            matched = False
            for fkey, fpat in _FIELD_PREFIX_PATTERNS:
                fm = fpat.match(st)
                if fm:
                    fields[fkey] = fm.group(1).strip()
                    matched = True
                    break
            if not matched:
                extra_body.append(st)

        hyp_raw = fields.get("hypothesis") or heading_raw
        if fields.get("hypothesis") and heading_raw:
            h_key = _hypothesis_match_key(heading_raw)
            f_key = _hypothesis_match_key(fields["hypothesis"])
            if h_key and h_key not in f_key:
                hyp_raw = f"{heading_raw}: {fields['hypothesis']}"
        ev_raw = fields.get("evidence") or ("; ".join(extra_body[:2]) if extra_body else "")
        _emit_entry(
            line_no=sec_line,
            raw_block="\n".join(raw_block_parts),
            hyp_raw=hyp_raw,
            cond_raw=fields.get("conditions", ""),
            ev_raw=ev_raw,
            reopen_raw=fields.get("reopen", ""),
            status_raw=fields.get("status", ""),
            section_is_pending=sec_is_pending,
        )

    return falsified_out, unverified_out


class DeterministicNoteSynthesizer(SynthesizerBackend):
    """Mode 1: Zero-LLM, millisecond-level deterministic objective technical memory extractor."""

    mode_name = "deterministic"

    def synthesize(self, inputs: RedactedNoteInputs) -> SynthesizerRawResult:
        mechanisms: list[dict[str, Any]] = []
        dead_ends: list[dict[str, Any]] = []
        unverified: list[dict[str, Any]] = []
        diagnostics: list[str] = []

        diffs_by_cand: dict[str, RedactedDiffEntry] = {}
        for d in inputs.diffs:
            if d.candidate_ref:
                diffs_by_cand[d.candidate_ref] = d

        used_cands: set[str] = set()
        seen_mech_keys: set[str] = set()
        host_falsified_ids, protected_eval_ids, protected_labels = _build_host_protection_context(inputs)

        # 0a. Prioritize authoritative Host falsified_certs FIRST (before note parsing / dedup!)
        dead_ends.extend(
            _build_host_falsified_dead_ends(
                run_id=inputs.run_id,
                falsified_certs=inputs.falsified_certs,
                diffs_by_cand=diffs_by_cand,
            )
        )

        # 0b. Parse redacted FALSIFIED.md (if present) into falsified dead ends vs unverified/pending_test
        if inputs.falsified_redacted_text:
            f_dead_ends, f_unverified = _parse_falsified_markdown(
                inputs.falsified_redacted_text,
                run_id=inputs.run_id,
                eval_rows_by_id=inputs.eval_rows_by_id,
                falsified_certs=inputs.falsified_certs,
                diagnostics=diagnostics,
            )
            dead_ends.extend(f_dead_ends)
            unverified.extend(f_unverified)

        # Index per-eval bullet context in NOTES.md so diff-only fallback entries get crisp objective descriptions
        notes_bullet_by_cand: dict[str, tuple[int, str]] = {}

        # 1. Extract objective mechanism changes from redacted NOTES.md sections
        if inputs.notes_redacted_text:
            sections = _parse_markdown_sections(inputs.notes_redacted_text)
            for sec in sections:
                for bline_no, bline in sec["lines"]:
                    if _contains_g5_strategy(bline) or _contains_marker_injection(bline):
                        continue
                    beid = _match_eval_id_in_text(bline, inputs.eval_rows_by_id)
                    if beid and beid not in notes_bullet_by_cand:
                        cleaned_b = _clean_deterministic_prose(bline, max_len=160)
                        if len(cleaned_b) >= 16 and not _contains_g5_strategy(cleaned_b) and not _contains_marker_injection(cleaned_b):
                            notes_bullet_by_cand[beid] = (bline_no, cleaned_b)

            for sec in sections:
                if len(mechanisms) >= MAX_MECHANISM_CHANGES:
                    break
                heading_raw = sec["heading"]
                sec_line = int(sec["line_no"])
                body_joined = " ".join(txt for _, txt in sec["lines"][:6])
                all_sec_text = f"{heading_raw}\n" + "\n".join(txt for _, txt in sec["lines"])
                if not heading_raw or heading_raw.lower() in ("overview",):
                    continue
                cand_ref = _match_eval_id_in_text(f"{heading_raw} {body_joined}", inputs.eval_rows_by_id)
                if sec_line == 1 and cand_ref is None and len(sections) > 1:
                    continue

                heading_clean = _clean_deterministic_prose(heading_raw, max_len=110)
                first_bullet_clean = ""
                for _, bline in sec["lines"][:4]:
                    if _contains_g5_strategy(bline) or _contains_marker_injection(bline):
                        continue
                    cleaned = _clean_deterministic_prose(bline, max_len=130)
                    if len(cleaned) >= 16:
                        first_bullet_clean = cleaned
                        break

                if not heading_clean and not first_bullet_clean:
                    continue
                summary = (
                    f"{heading_clean}: {first_bullet_clean}"
                    if (heading_clean and first_bullet_clean and first_bullet_clean.lower() not in heading_clean.lower())
                    else (heading_clean or first_bullet_clean)
                )
                if len(summary) > 220:
                    summary = summary[:217].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                if _contains_g5_strategy(summary) or _contains_marker_injection(summary):
                    diagnostics.append("deterministic_note_section_g5_skipped")
                    continue

                matched_diff = diffs_by_cand.get(cand_ref) if cand_ref else None
                touched = list(matched_diff.touched_modules) if matched_diff else []
                note_anchor = f"NOTES_REDACTED.md#L{sec_line}"
                if matched_diff and matched_diff.g2_passed:
                    repro = f"Inspect readonly_notes_bundle/diffs_redacted/{matched_diff.safe_filename} and {note_anchor}."
                else:
                    repro = f"Inspect readonly_notes_bundle/{note_anchor}."

                metric_claims: list[dict[str, Any]] = []
                if cand_ref and cand_ref in inputs.eval_rows_by_id:
                    erow = inputs.eval_rows_by_id[cand_ref]
                    if erow.get("eval_id_verified") and erow.get("state") == "scored" and erow.get("score_finite"):
                        metric_claims.append(
                            {
                                "claim_id": f"tm-{_short_hash(f'{inputs.run_id}:{cand_ref}:dev_score')}",
                                "ev_ref": f"ev:eval/{cand_ref}",
                                "field_path": "dev_score",
                                "claimed_value": float(erow["dev_score"]),
                                "claim_kind": "metric_value",
                                "formula_spec": "direct",
                                "entity_id": cand_ref,
                                "ruler_id": erow.get("ruler_id"),
                            }
                        )
                    used_cands.add(cand_ref)

                dedup_key = f"{cand_ref or 'notes'}|{summary.lower()[:80]}"
                if dedup_key in seen_mech_keys:
                    continue
                seen_mech_keys.add(dedup_key)

                mechanisms.append(
                    {
                        "entry_id": f"mc-{_short_hash(f'{inputs.run_id}:{note_anchor}:{cand_ref}:{summary}')}",
                        "candidate_ref": cand_ref or "notes_only",
                        "summary_objective": summary,
                        "touched_modules": touched,
                        "reproduction_hint": repro,
                        "note_anchor": note_anchor,
                        "provenance_run_id": inputs.run_id,
                        "metric_claims": metric_claims,
                    }
                )

                # Fine-grained Host-authority guard (Item #153):
                # Heading-level protection blocks positive/winner candidate sections (`## H4`, `## R2 Host result`, `## Early finish`),
                # while multi-bullet verification/exclusion sections evaluate each bullet independently so a C4 control bullet
                # NEVER swallows a separate negative bullet (e.g. DQI phase-error rejection) in the same section!
                heading_eids = _match_all_eval_ids_in_text(heading_raw, inputs.eval_rows_by_id)
                sec_lead_lbl = _extract_leading_candidate_label(heading_raw)
                bullet_count = sum(1 for _, ln in sec["lines"] if re.match(r"^[\-\*•]\s+", ln))
                is_multi_bullet_section = bullet_count >= 2
                heading_is_protected = bool(
                    (sec_lead_lbl is not None and sec_lead_lbl in protected_labels)
                    or _POSITIVE_SECTION_HEADING_RE.search(heading_raw)
                    or any(eid in protected_eval_ids and eid not in host_falsified_ids for eid in heading_eids)
                )
                section_is_protected_positive = bool(
                    heading_is_protected
                    or (
                        not is_multi_bullet_section
                        and not any(
                            kw in heading_raw.lower()
                            for kw in ("exclusion", "falsified", "rejected", "dead", "negative", "failed")
                        )
                        and cand_ref is not None
                        and cand_ref in protected_eval_ids
                        and cand_ref not in host_falsified_ids
                    )
                )

                emitted_dead_end_count = 0
                max_section_dead_ends = 6 if is_multi_bullet_section else 1
                emitted_pending = False
                for bline_no, bline in sec["lines"]:
                    if _contains_g5_strategy(bline) or _contains_marker_injection(bline):
                        continue
                    bullet_eids = _match_all_eval_ids_in_text(bline, inputs.eval_rows_by_id)
                    bullet_cand = bullet_eids[0] if bullet_eids else None
                    bullet_truth = (
                        _classify_eval_host_truth(bullet_cand, inputs.eval_rows_by_id, host_falsified_ids)
                        if bullet_cand is not None
                        else "unknown"
                    )
                    if _PENDING_OR_EXEC_FAILURE_RE.search(bline) or bullet_truth == "host_unscored_exec_failure":
                        # Do not mislabel a Host-scored positive/winner eval or positive wrap-up opener as pending_test
                        if bullet_cand is not None and bullet_truth == "host_scored_not_falsified":
                            continue
                        if _POSITIVE_SECTION_HEADING_RE.search(heading_raw):
                            continue
                        if not emitted_pending and len(unverified) < MAX_UNVERIFIED_HYPOTHESES:
                            clean_pending = _clean_deterministic_prose(bline, max_len=160)
                            if len(clean_pending) >= 12 and not _POSITIVE_DEAD_END_PROSE_RE.search(clean_pending):
                                hyp = heading_clean or "Unverified mechanism screen in notes ledger"
                                ev_ref = f"ev:eval/{bullet_cand}" if bullet_cand else f"ev:notes/l{bline_no}"
                                cond = "Observed under source run evaluation setup."
                                hid = _normalize_unverified_hypothesis_id(hyp, cond, ev_ref)
                                unverified.append(
                                    {
                                        "hypothesis_id": hid,
                                        "hypothesis": hyp,
                                        "status": "pending_test",
                                        "applicable_conditions": cond,
                                        "unverified_reason": clean_pending,
                                        "evidence_ref": ev_ref,
                                        "provenance_run_id": inputs.run_id,
                                        "carried_forward": False,
                                    }
                                )
                                emitted_pending = True
                        continue
                    if section_is_protected_positive:
                        continue
                    if any(eid in protected_eval_ids and eid not in host_falsified_ids for eid in bullet_eids):
                        continue
                    bullet_lead_lbl = _extract_leading_candidate_label(bline)
                    if bullet_lead_lbl and bullet_lead_lbl in protected_labels:
                        continue
                    if emitted_dead_end_count >= max_section_dead_ends or len(dead_ends) >= MAX_DEAD_ENDS:
                        continue
                    bline_plain = re.sub(r"^[#>*\-\s]+", "", re.sub(r"[`*]+", "", bline))
                    if _NON_DEAD_END_LINE_RE.search(bline_plain):
                        continue
                    if not _DEAD_END_HINT_RE.search(bline_plain):
                        continue
                    fail_sent = _extract_failure_sentence(bline_plain)
                    if not fail_sent or _NON_DEAD_END_LINE_RE.search(fail_sent):
                        continue
                    clean_fail = _clean_deterministic_prose(fail_sent, max_len=180)
                    if len(clean_fail) < 18 or _POSITIVE_DEAD_END_PROSE_RE.search(clean_fail):
                        continue
                    if is_multi_bullet_section:
                        bullet_lead = _clean_deterministic_prose(bline_plain.split(".", 1)[0], max_len=110)
                        hyp = (
                            f"{heading_clean}: {bullet_lead}"
                            if (heading_clean and bullet_lead and bullet_lead.lower() not in heading_clean.lower())
                            else (bullet_lead or heading_clean or "Observed mechanism screen in ledger")
                        )
                        if len(hyp) > 160:
                            hyp = hyp[:157].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                    else:
                        hyp = heading_clean or "Observed mechanism screen in ledger"
                    # Bind ev:eval/<eid> ONLY if the bullet itself names a Host-falsified eval_id OR heading names one
                    if bullet_cand is not None and bullet_truth == "host_falsified":
                        ev_ref = f"ev:eval/{bullet_cand}"
                    elif (
                        not is_multi_bullet_section
                        and heading_eids
                        and _classify_eval_host_truth(heading_eids[0], inputs.eval_rows_by_id, host_falsified_ids)
                        == "host_falsified"
                    ):
                        ev_ref = f"ev:eval/{heading_eids[0]}"
                    else:
                        ev_ref = f"ev:notes/l{bline_no}"
                    reopen = "Reopen only if modified assumption or evaluation surface removes observed failure mode."
                    did = _normalize_dead_end_id(hyp, clean_fail, ev_ref)
                    dead_ends.append(
                        {
                            "dead_end_id": did,
                            "hypothesis_tried": hyp,
                            "objective_failure_reason": clean_fail,
                            "reopen_condition": reopen,
                            "evidence_ref": ev_ref,
                            "provenance_run_id": inputs.run_id,
                            "carried_forward": False,
                        }
                    )
                    emitted_dead_end_count += 1

        # 2. Ensure candidate_diffs not yet represented still appear using SAFE projected filenames + changed symbols
        for d in inputs.diffs:
            if len(mechanisms) >= MAX_MECHANISM_CHANGES:
                break
            if not d.g2_passed:
                continue
            cand = d.candidate_ref
            if cand and cand in used_cands:
                continue
            mod_list = ", ".join(d.touched_modules[:5]) if d.touched_modules else "artifact_bundle"
            sym_suffix = f" (symbols: {', '.join(d.changed_symbols[:4])})" if d.changed_symbols else ""
            note_ctx = notes_bullet_by_cand.get(cand) if cand else None
            if note_ctx is not None:
                note_line_no, note_desc = note_ctx
                summary = f"{note_desc} [modules: {mod_list}{sym_suffix}]"
                if len(summary) > 220:
                    summary = summary[:217].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                repro = f"Inspect readonly_notes_bundle/diffs_redacted/{d.safe_filename} and NOTES_REDACTED.md#L{note_line_no}."
            else:
                summary = f"Modified {mod_list}{sym_suffix}."
                repro = f"Inspect readonly_notes_bundle/diffs_redacted/{d.safe_filename}."
            metric_claims = []
            if cand and cand in inputs.eval_rows_by_id:
                erow = inputs.eval_rows_by_id[cand]
                if erow.get("eval_id_verified") and erow.get("state") == "scored" and erow.get("score_finite"):
                    metric_claims.append(
                        {
                            "claim_id": f"tm-{_short_hash(f'{inputs.run_id}:{cand}:dev_score')}",
                            "ev_ref": f"ev:eval/{cand}",
                            "field_path": "dev_score",
                            "claimed_value": float(erow["dev_score"]),
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": cand,
                            "ruler_id": erow.get("ruler_id"),
                        }
                    )
            mechanisms.append(
                {
                    "entry_id": f"mc-{_short_hash(f'{inputs.run_id}:diff:{d.safe_filename}')}",
                    "candidate_ref": cand or "notes_only",
                    "summary_objective": summary,
                    "touched_modules": list(d.touched_modules),
                    "reproduction_hint": repro,
                    "note_anchor": f"diffs_redacted/{d.safe_filename}",
                    "provenance_run_id": inputs.run_id,
                    "metric_claims": metric_claims,
                }
            )
            if cand:
                used_cands.add(cand)

        # 3. Authoritative Host-observed execution failures -> guaranteed current-round pending_test (NOT falsified!)
        for huh in inputs.host_unverified_hypotheses:
            if len(unverified) >= MAX_UNVERIFIED_HYPOTHESES:
                break
            if isinstance(huh, dict):
                entry_copy = dict(huh)
                evr = str(entry_copy.get("evidence_ref") or "")
                if evr.startswith("ev:eval/"):
                    cid = evr[len("ev:eval/") :]
                    mdiff = diffs_by_cand.get(cid)
                    if mdiff and mdiff.touched_modules:
                        mods = ", ".join(mdiff.touched_modules[:4])
                        entry_copy["hypothesis"] = f"Candidate `{cid}` modifying {mods} (unscored execution failure)."
                        entry_copy["hypothesis_id"] = _normalize_unverified_hypothesis_id(
                            entry_copy["hypothesis"],
                            str(entry_copy.get("applicable_conditions") or ""),
                            evr,
                        )
                unverified.append(entry_copy)

        return SynthesizerRawResult(
            mechanism_changes=mechanisms,
            falsified_dead_ends=dead_ends,
            backend_mode=self.mode_name,
            unverified_hypotheses=unverified,
            diagnostics=diagnostics,
        )


_LLM_SYSTEM_PROMPT = (
    "You are an objective technical archivist for sealed ML experiment logs. "
    "Read the redacted notes, falsified ledger, diff summaries, and Host eval statuses, and organize them into a concise, "
    "high-signal, strictly factual JSON technical memory.\n"
    "HARD RULES (VIOLATION REJECTS THE ENTRY):\n"
    "1. ZERO NUMBERS IN PROSE: NEVER write ANY standalone digits, decimals, percentages, counts, timings, sizes, or "
    "hyphenated numbers (e.g. NO 0.46, 31s, 50%, 128MB, 8/8, 4 palettes, 20 pages, 3-page, 2-step, fast-8, dev-7, rank-44) "
    "in ANY text field. Use qualitative words instead (e.g. 'multi-page', 'two-step', 'fast-eval', 'dev-eval', 'multiple', 'all cases', 'dense'). "
    "Short alphanumeric IDs like H4, R2, Z1, W1, S1, C4, T0, V2a and full e-<64hex> eval IDs ARE allowed.\n"
    "2. NEVER MISLABEL WINNERS OR POSITIVE CANDIDATES AS DEAD ENDS: Any eval with is_protected_winner_or_positive=true "
    "(including winner_or_seal, t0_baseline, at_or_above_t0) MUST NEVER appear in falsified_dead_ends. "
    "Also never turn positive wrap-ups ('Early finish', 'Keep R2', 'Pre-H4 rejected') into falsified_dead_ends.\n"
    "3. ZERO STRATEGY, RANKING, OR DIRECTIVES: Write strictly past-tense objective facts ('Implemented ...', 'Modified ...', "
    "'Observed ...', 'Failed to improve ...'). FORBIDDEN words/phrases: Priority, prioritize, recommend, suggest, should, "
    "preferable, next round, next step, best next, first choice, try/increase/reduce/switch/tune next, 建议, 优先, 主攻, 推荐, 下一轮.\n"
    "4. SEPARATE EXECUTION FAILURES: Timeouts, OOM, crashes, cancellations, and untested ideas go ONLY in unverified_hypotheses "
    "with status='pending_test', NEVER in falsified_dead_ends.\n"
    "5. EXACT CLOSED-SET JSON SCHEMA:\n"
    "Return ONLY a JSON object with exact top-level keys: 'mechanism_changes', 'falsified_dead_ends', 'unverified_hypotheses'.\n"
    "- Each mechanism_changes item MUST have exact keys: "
    "entry_id (string like 'mc-a'), candidate_ref (exact e-<64hex> from host_eval_summary or 'notes_only'), "
    "summary_objective (concise 1-2 sentence mechanism description with ZERO numbers), "
    "touched_modules (array of relative paths from diffs_index with NO digits), "
    "reproduction_hint (short pointer to diff/note anchor with ZERO numbers), "
    "note_anchor ('NOTES_REDACTED.md#L<n>', 'diffs_redacted/<safe_filename>', or 'none'), "
    "provenance_run_id (exact input run_id), metric_claims (always []).\n"
    "- Each falsified_dead_ends item MUST have exact keys: "
    "dead_end_id (string like 'de-a'), hypothesis_tried (specific falsified mechanism, ZERO numbers), "
    "objective_failure_reason (concrete technical reason it failed/regressed, ZERO numbers), "
    "reopen_condition (objective condition to reopen, ZERO numbers), "
    "evidence_ref ('ev:eval/<exact_falsified_eval_id>', 'ev:falsified/l<n>', or 'ev:notes/l<n>'), "
    "provenance_run_id (exact input run_id), carried_forward (false).\n"
    "- Each unverified_hypotheses item MUST have exact keys: "
    "hypothesis_id (string like 'uh-a'), hypothesis (ZERO numbers), status ('pending_test'), "
    "applicable_conditions (ZERO numbers), unverified_reason (ZERO numbers), "
    "evidence_ref ('ev:eval/<exact_unscored_eval_id>', 'ev:falsified/l<n>', or 'ev:notes/l<n>'), "
    "provenance_run_id (exact input run_id), carried_forward (false)."
)


def _is_internal_url(url: str) -> bool:
    """Return True if endpoint URL targets loopback/private/internal host that must bypass external HTTP proxies."""
    try:
        host = (urllib_parse.urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host:
        return False
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        return False


def _extract_json_object_from_llm_text(raw_out: str) -> dict[str, Any] | None:
    """Fault-tolerant strict JSON object extraction (handles markdown code fences and <think> tags, rejects NaN/Inf)."""
    text = raw_out.strip()
    if not text:
        return None
    # Strip optional <think>...</think> reasoning wrapper
    text = re.sub(r"(?is)<think>.*?</think>", "", text).strip()
    candidates: list[str] = [text]
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())
    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = strict_json_loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _number_lines_bounded(text: str | None, *, max_chars: int) -> str:
    if not text:
        return ""
    out_lines: list[str] = []
    total = 0
    for idx, ln in enumerate(text.splitlines(), start=1):
        formatted = f"L{idx:03d}: {ln}"
        if total + len(formatted) + 1 > max_chars:
            break
        out_lines.append(formatted)
        total += len(formatted) + 1
    return "\n".join(out_lines)


class LLMNoteSynthesizer(SynthesizerBackend):
    """Mode 2: Pluggable read-only LLM organizer with hard wall-clock deadline + 512 KiB response cap (MF #12)."""

    mode_name = "llm"

    def __init__(
        self,
        *,
        endpoint_url: str | None = None,
        model: str | None = None,
        api_key_env: str | None = None,
        command_hook: list[str] | None = None,
        timeout_sec: float = 180.0,
        max_response_bytes: int = MAX_LLM_RESPONSE_BYTES,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model = model or "gpt-4o-mini"
        self.api_key_env = api_key_env
        self.command_hook = list(command_hook) if command_hook else None
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.max_response_bytes = max(1024, int(max_response_bytes))

    def _resolve_api_key(self) -> str:
        """Load API key strictly from environment (never hardcoded, logged, or echoed)."""
        if self.api_key_env is not None:
            return os.environ.get(self.api_key_env, "").strip()
        for env_name in DEFAULT_LLM_API_KEY_ENVS:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""

    def _build_redacted_prompt_payload(self, inputs: RedactedNoteInputs) -> dict[str, Any]:
        # MF #8: Uses ONLY safe projected filenames, G2-redacted excerpts, & qualitative Host status
        host_falsified_ids, protected_eval_ids, _protected_labels = _build_host_protection_context(inputs)
        host_eval_summary: list[dict[str, Any]] = []
        for eid, erow in sorted(inputs.eval_rows_by_id.items()):
            if eid in inputs.protected_winner_ids:
                vs_t0 = "winner_or_seal"
            elif eid == inputs.t0_id:
                vs_t0 = "t0_baseline"
            elif eid in host_falsified_ids:
                vs_t0 = "below_t0_or_falsified"
            elif erow.get("classification") == "wrong_ruler_rejected":
                vs_t0 = "wrong_ruler_rejected"
            elif eid in protected_eval_ids:
                vs_t0 = "at_or_above_t0"
            elif erow.get("state") == "scored" and erow.get("score_finite"):
                vs_t0 = "scored_not_falsified"
            else:
                vs_t0 = "unscored_exec_failure"
            host_eval_summary.append(
                {
                    "eval_id": eid,
                    "state": erow.get("state"),
                    "delivery_passed": bool(erow.get("delivery_passed")),
                    "vs_t0_status": vs_t0,
                    "is_protected_winner_or_positive": bool(eid in protected_eval_ids),
                }
            )
        return {
            "run_id": inputs.run_id,
            "lane": inputs.lane,
            "task": inputs.task,
            "current_ruler_id": inputs.current_ruler_id,
            "host_eval_summary": host_eval_summary[:32],
            "notes_redacted_excerpt": _number_lines_bounded(inputs.notes_redacted_text, max_chars=24000),
            "falsified_redacted_excerpt": _number_lines_bounded(inputs.falsified_redacted_text, max_chars=16000),
            "diffs_index": [
                {
                    "safe_filename": d.safe_filename,
                    "candidate_ref": d.candidate_ref,
                    "touched_modules": d.touched_modules,
                    "changed_symbols": d.changed_symbols,
                    "g2_passed": d.g2_passed,
                    "redacted_excerpt": (d.redacted_snippet or "")[:700],
                }
                for d in inputs.diffs[:20]
                if d.g2_passed
            ],
            "host_falsified_certs": [
                {
                    "ev_ref": fc.get("ev_ref"),
                    "entity_id": fc.get("entity_id"),
                    "falsified_hypothesis_code": fc.get("falsified_hypothesis_code"),
                }
                for fc in inputs.falsified_certs[:24]
            ],
            "host_unverified_hypotheses": list(inputs.host_unverified_hypotheses[:16]),
        }

    def _invoke_command_hook(self, payload: dict[str, Any]) -> tuple[str | None, str | None]:
        assert self.command_hook is not None
        deadline = time.monotonic() + self.timeout_sec
        try:
            proc = subprocess.Popen(
                self.command_hook,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None, "llm_endpoint_unavailable_fallback_deterministic"

        try:
            inp = json.dumps({"system": _LLM_SYSTEM_PROMPT, "input": payload}, ensure_ascii=False).encode("utf-8")
            rem = max(0.05, deadline - time.monotonic())
            out_bytes, _ = proc.communicate(input=inp, timeout=rem)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return None, "llm_timeout_fallback_deterministic"
        except OSError:
            proc.kill()
            return None, "llm_endpoint_unavailable_fallback_deterministic"

        if proc.returncode != 0:
            return None, "llm_command_nonzero_fallback_deterministic"
        if len(out_bytes) > self.max_response_bytes:
            return None, "llm_response_too_large_fallback_deterministic"
        return out_bytes.decode("utf-8", errors="replace"), None

    def _invoke_openai_http(self, payload: dict[str, Any]) -> tuple[str | None, str | None]:
        """MF #12 + Item #153: Hard wall-clock deadline, fail-closed redirect block (0 Bearer leaks), 512 KiB cap, internal proxy bypass."""
        assert self.endpoint_url is not None
        deadline = time.monotonic() + self.timeout_sec
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib_request.Request(self.endpoint_url, data=body, headers=headers, method="POST")

        # Hard wall-clock watchdog: tracks active sockets and immediately aborts on deadline expiry.
        sock_lock = threading.Lock()
        active_socks: list[socket.socket] = []
        timed_out = threading.Event()

        def _register_sock(sk: socket.socket | None) -> None:
            if sk is None:
                return
            abort_now = False
            with sock_lock:
                if timed_out.is_set():
                    abort_now = True
                else:
                    active_socks.append(sk)
            if abort_now:
                try:
                    sk.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sk.close()
                except OSError:
                    pass
                raise TimeoutError("wall_clock_deadline_exceeded")

        def _abort_on_deadline() -> None:
            timed_out.set()
            with sock_lock:
                socks_copy = list(active_socks)
            for sk in socks_copy:
                try:
                    sk.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sk.close()
                except OSError:
                    pass

        class _NoRedirectHandler(urllib_request.HTTPRedirectHandler):
            """Fail-closed: refuse all 3xx redirects so Authorization headers can NEVER leak cross-origin."""

            def redirect_request(
                self, req_obj: Any, fp: Any, code: int, msg: str, hdrs: Any, newurl: str
            ) -> None:
                raise urllib_error.HTTPError(req_obj.full_url, code, "redirect_blocked", hdrs, fp)

        class _DeadlineHTTPConnection(http_client.HTTPConnection):
            def connect(self) -> None:
                rem_c = deadline - time.monotonic()
                if rem_c <= 0 or timed_out.is_set():
                    raise TimeoutError("wall_clock_deadline_exceeded")
                self.timeout = max(0.01, rem_c)
                super().connect()
                _register_sock(self.sock)

        class _DeadlineHTTPSConnection(http_client.HTTPSConnection):
            def connect(self) -> None:
                rem_c = deadline - time.monotonic()
                if rem_c <= 0 or timed_out.is_set():
                    raise TimeoutError("wall_clock_deadline_exceeded")
                self.timeout = max(0.01, rem_c)
                super().connect()
                _register_sock(self.sock)

        class _DeadlineHTTPHandler(urllib_request.HTTPHandler):
            def http_open(self, req_obj: Any) -> Any:
                return self.do_open(_DeadlineHTTPConnection, req_obj)

        class _DeadlineHTTPSHandler(urllib_request.HTTPSHandler):
            def https_open(self, req_obj: Any) -> Any:
                return self.do_open(_DeadlineHTTPSConnection, req_obj)

        handlers: list[Any] = [
            _NoRedirectHandler(),
            _DeadlineHTTPHandler(),
            _DeadlineHTTPSHandler(),
        ]
        if _is_internal_url(self.endpoint_url):
            handlers.insert(0, urllib_request.ProxyHandler({}))
        opener = urllib_request.build_opener(*handlers)

        timer = threading.Timer(max(0.01, deadline - time.monotonic()), _abort_on_deadline)
        timer.daemon = True
        timer.start()

        chunks: list[bytes] = []
        total_read = 0
        try:
            rem = deadline - time.monotonic()
            if rem <= 0 or timed_out.is_set():
                return None, "llm_timeout_fallback_deterministic"
            with opener.open(req, timeout=rem) as resp:
                if getattr(resp, "status", 200) >= 400:
                    return None, "llm_http_error_fallback_deterministic"
                sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
                if isinstance(sock, socket.socket):
                    _register_sock(sock)
                read_fn = getattr(resp, "read1", resp.read)
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0 or timed_out.is_set():
                        return None, "llm_timeout_fallback_deterministic"
                    if sock is not None and hasattr(sock, "settimeout"):
                        try:
                            sock.settimeout(max(0.01, rem))
                        except OSError:
                            pass
                    chunk = read_fn(4096)
                    if not chunk:
                        if timed_out.is_set() or time.monotonic() >= deadline:
                            return None, "llm_timeout_fallback_deterministic"
                        break
                    total_read += len(chunk)
                    if total_read > self.max_response_bytes:
                        return None, "llm_response_too_large_fallback_deterministic"
                    chunks.append(chunk)
                    if time.monotonic() > deadline or timed_out.is_set():
                        return None, "llm_timeout_fallback_deterministic"
        except TimeoutError:
            return None, "llm_timeout_fallback_deterministic"
        except urllib_error.HTTPError as exc:
            try:
                exc.close()
            except Exception:
                pass
            if timed_out.is_set():
                return None, "llm_timeout_fallback_deterministic"
            return None, "llm_http_error_fallback_deterministic"
        except urllib_error.URLError as exc:
            if timed_out.is_set() or isinstance(exc.reason, TimeoutError) or "timed out" in str(exc.reason).lower():
                return None, "llm_timeout_fallback_deterministic"
            return None, "llm_endpoint_unavailable_fallback_deterministic"
        except OSError:
            if timed_out.is_set() or time.monotonic() >= deadline:
                return None, "llm_timeout_fallback_deterministic"
            return None, "llm_endpoint_unavailable_fallback_deterministic"
        finally:
            timer.cancel()

        if timed_out.is_set():
            return None, "llm_timeout_fallback_deterministic"

        raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
        try:
            parsed = strict_json_loads(raw_resp)
            if isinstance(parsed, dict) and isinstance(parsed.get("choices"), list) and parsed["choices"]:
                msg = parsed["choices"][0].get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"], None
            if isinstance(parsed, dict) and "mechanism_changes" in parsed and "falsified_dead_ends" in parsed:
                return raw_resp, None
            return None, "llm_invalid_json_fallback_deterministic"
        except ValueError:
            return None, "llm_invalid_json_fallback_deterministic"

    def _normalize_llm_entries(
        self,
        raw_mechs: list[Any],
        raw_des: list[Any],
        raw_uhs: list[Any],
        inputs: RedactedNoteInputs,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Normalize structural defaults & attach Host verified metric claims; all 4 hard gates still run afterwards."""
        diffs_by_cand = {d.candidate_ref: d for d in inputs.diffs if d.candidate_ref and d.g2_passed}
        valid_diff_names = {d.safe_filename for d in inputs.diffs if d.g2_passed}

        def _resolve_cand(raw_ref: Any) -> str:
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                return "notes_only"
            s = raw_ref.strip()
            if s == "notes_only" or s in inputs.eval_rows_by_id:
                return s
            matched = _match_eval_id_in_text(s, inputs.eval_rows_by_id)
            return matched if matched else s

        def _normalize_anchor(raw_anchor: Any, cand_ref: str) -> str:
            if isinstance(raw_anchor, str) and raw_anchor.strip():
                a = raw_anchor.strip()
                if _SAFE_ANCHOR_RE.fullmatch(a):
                    return a
                m_ln = re.fullmatch(r"(?:NOTES_REDACTED\.md#)?[Ll](\d+)", a)
                if m_ln:
                    return f"NOTES_REDACTED.md#L{m_ln.group(1)}"
                m_fln = re.fullmatch(r"FALSIFIED_REDACTED\.md#[Ll](\d+)", a)
                if m_fln:
                    return f"FALSIFIED_REDACTED.md#L{m_fln.group(1)}"
                if a in valid_diff_names:
                    return f"diffs_redacted/{a}"
            mdiff = diffs_by_cand.get(cand_ref)
            if mdiff is not None:
                return f"diffs_redacted/{mdiff.safe_filename}"
            return "none"

        norm_mechs: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_mechs):
            if not isinstance(item, dict):
                norm_mechs.append(item)  # let hard gate record schema_not_object
                continue
            cand_ref = _resolve_cand(item.get("candidate_ref"))
            summary = item.get("summary_objective")
            if not isinstance(summary, str) or not summary.strip():
                norm_mechs.append(item)
                continue
            anchor = _normalize_anchor(item.get("note_anchor"), cand_ref)
            raw_touched = item.get("touched_modules")
            touched: list[str] = []
            if isinstance(raw_touched, list):
                for m in raw_touched:
                    if isinstance(m, str) and _SAFE_REL_MODULE_RE.fullmatch(m.strip()) and not _UNIT_NUM_RE.search(m.strip()):
                        if m.strip() not in touched:
                            touched.append(m.strip())
            mdiff = diffs_by_cand.get(cand_ref)
            if not touched and mdiff is not None:
                touched = list(mdiff.touched_modules)
            repro = item.get("reproduction_hint")
            if not isinstance(repro, str) or not repro.strip():
                if mdiff is not None:
                    repro = f"Inspect readonly_notes_bundle/diffs_redacted/{mdiff.safe_filename}."
                elif anchor != "none":
                    repro = f"Inspect readonly_notes_bundle/{anchor}."
                else:
                    repro = "Inspect readonly_notes_bundle/NOTES_REDACTED.md."
            raw_claims = item.get("metric_claims")
            claims: list[dict[str, Any]] = list(raw_claims) if isinstance(raw_claims, list) else []
            if not claims and cand_ref in inputs.eval_rows_by_id:
                erow = inputs.eval_rows_by_id[cand_ref]
                if erow.get("eval_id_verified") and erow.get("state") == "scored" and erow.get("score_finite"):
                    claims.append(
                        {
                            "claim_id": f"tm-{_short_hash(f'{inputs.run_id}:{cand_ref}:dev_score')}",
                            "ev_ref": f"ev:eval/{cand_ref}",
                            "field_path": "dev_score",
                            "claimed_value": float(erow["dev_score"]),
                            "claim_kind": "metric_value",
                            "formula_spec": "direct",
                            "entity_id": cand_ref,
                            "ruler_id": erow.get("ruler_id"),
                        }
                    )
            eid_str = item.get("entry_id")
            if not isinstance(eid_str, str) or not eid_str.strip():
                eid_str = f"mc-{_short_hash(f'{inputs.run_id}:{anchor}:{cand_ref}:{summary}:{idx}')}"
            norm_mechs.append(
                {
                    "entry_id": eid_str.strip(),
                    "candidate_ref": cand_ref,
                    "summary_objective": summary.strip(),
                    "touched_modules": touched,
                    "reproduction_hint": repro.strip(),
                    "note_anchor": anchor,
                    "provenance_run_id": inputs.run_id,
                    "metric_claims": claims,
                }
            )

        norm_des: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_des):
            if not isinstance(item, dict):
                norm_des.append(item)
                continue
            hyp = item.get("hypothesis_tried")
            rea = item.get("objective_failure_reason")
            if not isinstance(hyp, str) or not hyp.strip() or not isinstance(rea, str) or not rea.strip():
                norm_des.append(item)
                continue
            reo = item.get("reopen_condition")
            if not isinstance(reo, str) or not reo.strip():
                reo = "Reopen only if underlying mechanism or evaluation surface changes."
            evr_raw = item.get("evidence_ref")
            evr = evr_raw.strip() if isinstance(evr_raw, str) and evr_raw.strip() else ""
            if evr.startswith("ev:eval/"):
                resolved_ev = _resolve_cand(evr[len("ev:eval/") :])
                if resolved_ev != "notes_only":
                    evr = f"ev:eval/{resolved_ev}"
            elif evr:
                m_canon_ln = _NOTE_LINE_EV_RE.fullmatch(evr)
                if m_canon_ln:
                    evr = f"ev:{m_canon_ln.group(1)}/l{int(m_canon_ln.group(2))}"
                elif not _SAFE_EV_REF_RE.fullmatch(evr):
                    m_ln = re.search(r"(?i)(falsified|notes)[^0-9]*?(\d+)", evr)
                    if m_ln:
                        evr = f"ev:{m_ln.group(1).lower()}/l{int(m_ln.group(2))}"
                    else:
                        matched_eid = _match_eval_id_in_text(evr, inputs.eval_rows_by_id)
                        if matched_eid:
                            evr = f"ev:eval/{matched_eid}"
            did_str = item.get("dead_end_id")
            if not isinstance(did_str, str) or not did_str.strip():
                did_str = _normalize_dead_end_id(hyp.strip(), rea.strip(), evr)
            norm_des.append(
                {
                    "dead_end_id": did_str.strip(),
                    "hypothesis_tried": hyp.strip(),
                    "objective_failure_reason": rea.strip(),
                    "reopen_condition": reo.strip(),
                    "evidence_ref": evr,
                    "provenance_run_id": inputs.run_id,
                    "carried_forward": False,
                }
            )

        norm_uhs: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_uhs):
            if not isinstance(item, dict):
                norm_uhs.append(item)
                continue
            hyp = item.get("hypothesis")
            rea = item.get("unverified_reason")
            if not isinstance(hyp, str) or not hyp.strip() or not isinstance(rea, str) or not rea.strip():
                norm_uhs.append(item)
                continue
            cond = item.get("applicable_conditions")
            if not isinstance(cond, str) or not cond.strip():
                cond = "Observed under source run evaluation setup."
            evr_raw = item.get("evidence_ref")
            evr = evr_raw.strip() if isinstance(evr_raw, str) and evr_raw.strip() else ""
            if evr.startswith("ev:eval/"):
                resolved_ev = _resolve_cand(evr[len("ev:eval/") :])
                if resolved_ev != "notes_only":
                    evr = f"ev:eval/{resolved_ev}"
            elif evr:
                m_canon_ln = _NOTE_LINE_EV_RE.fullmatch(evr)
                if m_canon_ln:
                    evr = f"ev:{m_canon_ln.group(1)}/l{int(m_canon_ln.group(2))}"
                elif not _SAFE_EV_REF_RE.fullmatch(evr):
                    m_ln = re.search(r"(?i)(falsified|notes)[^0-9]*?(\d+)", evr)
                    if m_ln:
                        evr = f"ev:{m_ln.group(1).lower()}/l{int(m_ln.group(2))}"
                    else:
                        matched_eid = _match_eval_id_in_text(evr, inputs.eval_rows_by_id)
                        if matched_eid:
                            evr = f"ev:eval/{matched_eid}"
            hid_str = _normalize_unverified_hypothesis_id(hyp.strip(), cond.strip(), evr)
            norm_uhs.append(
                {
                    "hypothesis_id": hid_str,
                    "hypothesis": hyp.strip(),
                    "status": "pending_test",
                    "applicable_conditions": cond.strip(),
                    "unverified_reason": rea.strip(),
                    "evidence_ref": evr,
                    "provenance_run_id": inputs.run_id,
                    "carried_forward": False,
                }
            )

        return norm_mechs, norm_des, norm_uhs

    def synthesize(self, inputs: RedactedNoteInputs) -> SynthesizerRawResult:
        if not self.command_hook and not self.endpoint_url:
            return SynthesizerRawResult(
                mechanism_changes=[],
                falsified_dead_ends=[],
                backend_mode=self.mode_name,
                failed_reason_code="llm_not_configured_fallback_deterministic",
            )

        payload = self._build_redacted_prompt_payload(inputs)
        if self.command_hook:
            raw_out, err_code = self._invoke_command_hook(payload)
        else:
            raw_out, err_code = self._invoke_openai_http(payload)

        if err_code is not None or raw_out is None:
            return SynthesizerRawResult(
                mechanism_changes=[],
                falsified_dead_ends=[],
                backend_mode=self.mode_name,
                failed_reason_code=err_code or "llm_endpoint_unavailable_fallback_deterministic",
            )

        doc = _extract_json_object_from_llm_text(raw_out)
        if doc is None:
            return SynthesizerRawResult(
                mechanism_changes=[],
                falsified_dead_ends=[],
                backend_mode=self.mode_name,
                failed_reason_code="llm_invalid_json_fallback_deterministic",
            )

        if not (
            set(doc.keys()) in ({"mechanism_changes", "falsified_dead_ends"}, {"mechanism_changes", "falsified_dead_ends", "unverified_hypotheses"})
        ):
            return SynthesizerRawResult(
                mechanism_changes=[],
                falsified_dead_ends=[],
                backend_mode=self.mode_name,
                failed_reason_code="llm_schema_invalid_fallback_deterministic",
            )

        mechs = doc.get("mechanism_changes")
        des = doc.get("falsified_dead_ends")
        uhs = doc.get("unverified_hypotheses", [])
        if not isinstance(mechs, list) or not isinstance(des, list) or not isinstance(uhs, list):
            return SynthesizerRawResult(
                mechanism_changes=[],
                falsified_dead_ends=[],
                backend_mode=self.mode_name,
                failed_reason_code="llm_schema_invalid_fallback_deterministic",
            )

        norm_mechs, norm_des, norm_uhs = self._normalize_llm_entries(mechs, des, uhs, inputs)
        return SynthesizerRawResult(
            mechanism_changes=norm_mechs,
            falsified_dead_ends=norm_des,
            unverified_hypotheses=norm_uhs,
            backend_mode=self.mode_name,
        )


# ---------------------------------------------------------------------------
# Four Hard Validation Gates + Multi-Round Dead-End Merge + Bundle Writer
# ---------------------------------------------------------------------------


def _validate_and_filter_entries(
    raw_mechanisms: list[Any],
    raw_dead_ends: list[Any],
    *,
    run_id: str,
    eval_rows_by_id: dict[str, dict[str, Any]],
    context: ChainRedactionContext,
    proposal_verifier: Callable[[int, dict[str, Any]], tuple[dict[str, Any] | None, dict[str, Any] | None]],
    g5_number_checker: Callable[..., list[str]],
    raw_unverified: list[Any] = (),
    falsified_certs: Iterable[dict[str, Any]] = (),
    protected_eval_ids: set[str] | frozenset[str] = frozenset(),
    protected_labels: set[str] | frozenset[str] = frozenset(),
    notes_redacted_text: str | None = None,
    falsified_redacted_text: str | None = None,
) -> dict[str, Any]:
    """Run all 4 hard gates (closed schema, G5 strategy, P0-3 entity-bound numeric, G2 0/0) + Host-Truth Arbitration."""
    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)
    host_falsified_ids = _collect_host_falsified_eval_ids(falsified_certs)
    prot_eids = set(protected_eval_ids)
    prot_lbls = set(protected_labels)
    notes_line_count = len(notes_redacted_text.splitlines()) if notes_redacted_text else 0
    falsified_line_count = len(falsified_redacted_text.splitlines()) if falsified_redacted_text else 0

    accepted_mechanisms: list[dict[str, Any]] = []
    accepted_metric_certs: list[dict[str, Any]] = []
    seen_accepted_cert_ids: set[str] = set()
    accepted_dead_ends: list[dict[str, Any]] = []
    accepted_unverified: list[dict[str, Any]] = []
    rerouted_unverified: list[dict[str, Any]] = []
    rejected_diagnostics: list[dict[str, Any]] = []

    def _reject(kind: str, idx: int, code: str) -> None:
        rejected_diagnostics.append({"kind": kind, "index": idx, "reason_code": code})

    # 1. Validate mechanism_changes[]
    seen_mc_ids: set[str] = set()
    for idx, item in enumerate(raw_mechanisms):
        if len(accepted_mechanisms) >= MAX_MECHANISM_CHANGES:
            break
        if not isinstance(item, dict):
            _reject("mechanism_change", idx, "schema_not_object")
            continue
        if set(item.keys()) != MECHANISM_CHANGE_KEYS:
            _reject("mechanism_change", idx, "schema_closed_set_keys_mismatch")
            continue
        entry_id = item.get("entry_id")
        cand_ref = item.get("candidate_ref")
        summary = item.get("summary_objective")
        touched = item.get("touched_modules")
        repro = item.get("reproduction_hint")
        anchor = item.get("note_anchor")
        prov = item.get("provenance_run_id")
        raw_claims = item.get("metric_claims")

        if (
            not isinstance(entry_id, str)
            or not entry_id.strip()
            or (cand_ref is not None and not isinstance(cand_ref, str))
            or not isinstance(summary, str)
            or not summary.strip()
            or not isinstance(touched, list)
            or not all(isinstance(m, str) and m.strip() for m in touched)
            or not isinstance(repro, str)
            or not repro.strip()
            or not isinstance(anchor, str)
            or not anchor.strip()
            or not isinstance(prov, str)
            or not prov.strip()
            or not isinstance(raw_claims, list)
        ):
            _reject("mechanism_change", idx, "schema_invalid_field_types")
            continue

        # MF #9: Validate structural identifiers strictly (NEVER allow free-form IDs to bypass numeric/strategy checks!)
        norm_cand_ref = cand_ref.strip() if isinstance(cand_ref, str) and cand_ref.strip() else "notes_only"
        if norm_cand_ref != "notes_only" and norm_cand_ref not in eval_rows_by_id:
            _reject("mechanism_change", idx, "invalid_candidate_ref_not_in_host_evals")
            continue
        norm_anchor = anchor.strip()
        if not _SAFE_ANCHOR_RE.fullmatch(norm_anchor):
            _reject("mechanism_change", idx, "invalid_note_anchor_format")
            continue
        norm_touched = [m.strip() for m in touched]
        if any(not _SAFE_REL_MODULE_RE.fullmatch(m) or _UNIT_NUM_RE.search(m) for m in norm_touched):
            _reject("mechanism_change", idx, "invalid_touched_module_format")
            continue
        try:
            validate_single_segment(prov.strip(), "provenance_run_id")
        except ValueError:
            _reject("mechanism_change", idx, "invalid_provenance_run_id")
            continue

        # Gate 2: G5 zero strategy wording + marker injection check across ALL fields (incl. entry_id & modules)
        text_fields = [entry_id, norm_cand_ref, summary, repro, norm_anchor, prov, *norm_touched]
        if any(_contains_marker_injection(t) for t in text_fields):
            _reject("mechanism_change", idx, "marker_injection_rejected")
            continue
        if any(_contains_g5_strategy(t) for t in text_fields):
            _reject("mechanism_change", idx, "g5_strategy_word_rejected")
            continue

        # Gate 3a: P0-3 Host recomputation + strict candidate_id binding for every metric_claims[] item
        verified_claims: list[dict[str, Any]] = []
        entry_full_certs: list[dict[str, Any]] = []
        claim_failed = False
        for c_idx, claim in enumerate(raw_claims):
            if not isinstance(claim, dict):
                claim_failed = True
                _reject("metric_claim", idx * 100 + c_idx, "p03_metric_claim_not_object")
                continue
            # Strictly forbid cross-candidate Host cert attachment (candidate X MUST NEVER inherit candidate Y's score!)
            if norm_cand_ref == "notes_only":
                claim_failed = True
                _reject("metric_claim", idx * 100 + c_idx, "p03_metric_claim_candidate_mismatch")
                continue
            raw_ent = claim.get("entity_id")
            raw_evr = claim.get("ev_ref")
            if (isinstance(raw_ent, str) and raw_ent.strip() and raw_ent.strip() != norm_cand_ref) or (
                isinstance(raw_evr, str)
                and raw_evr.strip().startswith("ev:eval/")
                and raw_evr.strip()[len("ev:eval/") :] != norm_cand_ref
            ):
                claim_failed = True
                _reject("metric_claim", idx * 100 + c_idx, "p03_metric_claim_candidate_mismatch")
                continue
            cert, rej = proposal_verifier(idx * 100 + c_idx, claim)
            if cert is None or rej is not None:
                claim_failed = True
                _reject("metric_claim", idx * 100 + c_idx, f"p03_metric_claim_rejected:{(rej or {}).get('reason_code', 'invalid')}")
                continue
            cert_ent = str(cert.get("entity_id") or "")
            cert_evr = str(cert.get("ev_ref") or "")
            if cert_ent != norm_cand_ref or (
                cert_evr.startswith("ev:eval/") and cert_evr[len("ev:eval/") :] != norm_cand_ref
            ):
                claim_failed = True
                _reject("metric_claim", idx * 100 + c_idx, "p03_metric_claim_candidate_mismatch")
                continue
            entry_full_certs.append(cert)
            verified_claims.append(
                {
                    "cert_id": cert["cert_id"],
                    "ev_ref": cert["ev_ref"],
                    "field_path": cert["field_path"],
                    "formula_spec": cert["formula_spec"],
                    "claim_kind": cert["claim_kind"],
                    "verified_value": cert["verified_value"],
                    "ruler_id": cert["ruler_id"],
                }
            )
        if claim_failed and not verified_claims and raw_claims:
            _reject("mechanism_change", idx, "ungrounded_numeric_rejected")
            continue

        # Gate 3b (MF #9 + Must-Fix #3B): Entity-bound numeric check with ZERO self-reported module/anchor masking!
        # Only Host-authoritative eval_id & run_id are passed as identifiers, and allowed numbers are scoped to `norm_cand_ref`.
        host_only_idents = [prov.strip(), run_id]
        if norm_cand_ref in eval_rows_by_id:
            host_only_idents.append(norm_cand_ref)
        entity_scope = norm_cand_ref if norm_cand_ref != "notes_only" else None
        unverified_nums = _call_g5_number_checker(
            g5_number_checker, f"{summary}\n{repro}", host_only_idents, entity_scope
        )
        if unverified_nums:
            _reject("mechanism_change", idx, "ungrounded_numeric_rejected")
            continue

        # Host-normalized entry_id (never trusts raw LLM entry_id containing hidden digits/directives)
        norm_entry_id = f"mc-{_short_hash(f'{prov.strip()}:{norm_cand_ref}:{norm_anchor}:{summary.strip()}')}"
        if isinstance(entry_id, str) and re.fullmatch(r"mc-[a-z0-9-]{4,32}", entry_id.strip()) and not _UNIT_NUM_RE.search(entry_id.strip()):
            norm_entry_id = entry_id.strip()

        clean_entry = {
            "entry_id": norm_entry_id,
            "candidate_ref": norm_cand_ref,
            "summary_objective": summary.strip(),
            "touched_modules": norm_touched,
            "reproduction_hint": repro.strip(),
            "note_anchor": norm_anchor,
            "provenance_run_id": prov.strip(),
            "metric_claims": verified_claims,
        }

        # Gate 4: G2 independent dual-scanner 0/0
        if scanner_a.scan_record(clean_entry, root_location=f"mc[{idx}]") or scanner_b.scan_record(
            clean_entry, root_location=f"mc[{idx}]"
        ):
            _reject("mechanism_change", idx, "g2_scanner_hit_rejected")
            continue

        if clean_entry["entry_id"] not in seen_mc_ids:
            seen_mc_ids.add(clean_entry["entry_id"])
            accepted_mechanisms.append(clean_entry)
            for full_cert in entry_full_certs:
                cid_str = str(full_cert.get("cert_id") or "")
                if cid_str and cid_str not in seen_accepted_cert_ids:
                    seen_accepted_cert_ids.add(cid_str)
                    accepted_metric_certs.append(full_cert)

    # 2. Validate falsified_dead_ends[] (MF #10: validate BEFORE dedup!)
    seen_de_ids: set[str] = set()
    for idx, item in enumerate(raw_dead_ends):
        if len(accepted_dead_ends) >= MAX_DEAD_ENDS:
            break
        if not isinstance(item, dict):
            _reject("falsified_dead_end", idx, "schema_not_object")
            continue
        if set(item.keys()) != FALSIFIED_DEAD_END_KEYS:
            _reject("falsified_dead_end", idx, "schema_closed_set_keys_mismatch")
            continue
        did = item.get("dead_end_id")
        hyp = item.get("hypothesis_tried")
        rea = item.get("objective_failure_reason")
        reo = item.get("reopen_condition")
        evr = item.get("evidence_ref")
        prov = item.get("provenance_run_id")
        carried = item.get("carried_forward")

        if (
            not isinstance(did, str)
            or not did.strip()
            or not isinstance(hyp, str)
            or not hyp.strip()
            or not isinstance(rea, str)
            or not rea.strip()
            or not isinstance(reo, str)
            or not reo.strip()
            or not isinstance(evr, str)
            or not evr.strip()
            or not isinstance(prov, str)
            or not prov.strip()
            or not isinstance(carried, bool)
        ):
            _reject("falsified_dead_end", idx, "schema_invalid_field_types")
            continue

        if not _SAFE_EV_REF_RE.fullmatch(evr.strip()):
            _reject("falsified_dead_end", idx, "invalid_evidence_ref_format")
            continue
        try:
            validate_single_segment(prov.strip(), "provenance_run_id")
        except ValueError:
            _reject("falsified_dead_end", idx, "invalid_provenance_run_id")
            continue

        # Must-Fix #1 + Item #153: Authoritative Host-Truth Arbitration BEFORE dedup!
        # Arbitrate any referenced eval_id (ev:eval/<eid> OR text-matched current-run eval_id) AND protected winner/positive labels.
        ref_eval_id: str | None = None
        if evr.strip().startswith("ev:eval/"):
            ref_eval_id = evr.strip()[len("ev:eval/") :]
        elif not carried:
            ref_eval_id = _match_eval_id_in_text(f"{hyp}\n{rea}", eval_rows_by_id)
        if ref_eval_id and (ref_eval_id in prot_eids or ref_eval_id in eval_rows_by_id):
            if ref_eval_id in prot_eids and ref_eval_id not in host_falsified_ids:
                _reject("falsified_dead_end", idx, "dead_end_contradicts_host_eval_truth")
                continue
            if ref_eval_id in eval_rows_by_id:
                truth = _classify_eval_host_truth(ref_eval_id, eval_rows_by_id, host_falsified_ids)
                if truth == "host_scored_not_falsified":
                    _reject("falsified_dead_end", idx, "dead_end_contradicts_host_eval_truth")
                    continue
                if truth == "host_unscored_exec_failure":
                    _reject("falsified_dead_end", idx, "dead_end_rerouted_to_pending_test_host_unscored")
                    cond_reroute = f"Host eval `{ref_eval_id}` did not complete scoring."
                    ev_reroute = f"ev:eval/{ref_eval_id}"
                    rerouted_unverified.append(
                        {
                            "hypothesis_id": _normalize_unverified_hypothesis_id(hyp.strip(), cond_reroute, ev_reroute),
                            "hypothesis": hyp.strip(),
                            "status": "pending_test",
                            "applicable_conditions": cond_reroute,
                            "unverified_reason": rea.strip(),
                            "evidence_ref": ev_reroute,
                            "provenance_run_id": prov.strip(),
                            "carried_forward": carried,
                        }
                    )
                    continue
        if _is_protected_winner_or_positive_dead_end(
            hyp.strip(),
            rea.strip(),
            evr.strip(),
            eval_rows_by_id=eval_rows_by_id,
            host_falsified_ids=host_falsified_ids,
            protected_eval_ids=prot_eids,
            protected_labels=prot_lbls,
            carried_forward=carried,
            provenance_run_id=prov.strip(),
            current_run_id=run_id,
            notes_redacted_text=notes_redacted_text,
            falsified_redacted_text=falsified_redacted_text,
        ):
            _reject("falsified_dead_end", idx, "dead_end_contradicts_host_winner_or_positive")
            continue

        # Gate 2: G5 zero strategy wording + marker injection across ALL fields
        de_texts = [did, hyp, rea, reo, evr, prov]
        if any(_contains_marker_injection(t) for t in de_texts):
            _reject("falsified_dead_end", idx, "marker_injection_rejected")
            continue
        if any(_contains_g5_strategy(t) for t in de_texts):
            _reject("falsified_dead_end", idx, "g5_strategy_word_rejected")
            continue

        # Gate 3 (MF #9 + Must-Fix #3B): Entity-bound zero ungrounded numeric literals in free text!
        host_only_idents = [prov.strip(), run_id, evr.strip()]
        if evr.strip().startswith("ev:eval/"):
            host_only_idents.append(evr.strip()[len("ev:eval/") :])
        unverified_nums = _call_g5_number_checker(
            g5_number_checker, f"{hyp}\n{rea}\n{reo}", host_only_idents, evr.strip()
        )
        if unverified_nums:
            _reject("falsified_dead_end", idx, "ungrounded_numeric_rejected")
            continue

        # Gate 3c (Item #153): Strict line-bounds verification for current-round `ev:notes/l<N>` & `ev:falsified/l<N>`!
        norm_evr = evr.strip()
        if not carried and prov.strip() == run_id and (
            norm_evr.startswith("ev:notes/") or norm_evr.startswith("ev:falsified/")
        ):
            m_ln = _NOTE_LINE_EV_RE.fullmatch(norm_evr)
            if not m_ln:
                _reject("falsified_dead_end", idx, "invalid_evidence_ref_format")
                continue
            src_kind = m_ln.group(1)
            line_no = int(m_ln.group(2))
            max_lines = notes_line_count if src_kind == "notes" else falsified_line_count
            if line_no < 1 or line_no > max_lines:
                _reject("falsified_dead_end", idx, "invalid_evidence_ref_line_out_of_bounds")
                continue
            norm_evr = f"ev:{src_kind}/l{line_no}"

        norm_did = _normalize_dead_end_id(hyp.strip(), rea.strip(), norm_evr)
        if re.fullmatch(r"de-[a-z0-9-]{4,32}", did.strip()) and not _UNIT_NUM_RE.search(did.strip()):
            norm_did = did.strip()

        clean_de = {
            "dead_end_id": norm_did,
            "hypothesis_tried": hyp.strip(),
            "objective_failure_reason": rea.strip(),
            "reopen_condition": reo.strip(),
            "evidence_ref": norm_evr,
            "provenance_run_id": prov.strip(),
            "carried_forward": carried,
        }

        # Gate 4: G2 independent dual-scanner 0/0
        if scanner_a.scan_record(clean_de, root_location=f"de[{idx}]") or scanner_b.scan_record(
            clean_de, root_location=f"de[{idx}]"
        ):
            _reject("falsified_dead_end", idx, "g2_scanner_hit_rejected")
            continue

        if clean_de["dead_end_id"] not in seen_de_ids:
            seen_de_ids.add(clean_de["dead_end_id"])
            accepted_dead_ends.append(clean_de)

    # 3. Validate unverified_hypotheses[] (Skills 2.0 pending_test; opaque hash IDs; strict G5+P0-3+G2 BEFORE dedup!)
    seen_uh_ids: set[str] = set()
    all_raw_unverified = [*list(raw_unverified), *rerouted_unverified]
    for idx, item in enumerate(all_raw_unverified):
        if len(accepted_unverified) >= MAX_UNVERIFIED_HYPOTHESES:
            break
        if not isinstance(item, dict):
            _reject("unverified_hypothesis", idx, "schema_not_object")
            continue
        if set(item.keys()) != UNVERIFIED_HYPOTHESIS_KEYS:
            _reject("unverified_hypothesis", idx, "schema_closed_set_keys_mismatch")
            continue
        hid = item.get("hypothesis_id")
        hyp = item.get("hypothesis")
        st_val = item.get("status")
        cond = item.get("applicable_conditions")
        rea = item.get("unverified_reason")
        evr = item.get("evidence_ref")
        prov = item.get("provenance_run_id")
        carried = item.get("carried_forward")

        if (
            not isinstance(hid, str)
            or not hid.strip()
            or not isinstance(hyp, str)
            or not hyp.strip()
            or st_val != "pending_test"
            or not isinstance(cond, str)
            or not cond.strip()
            or not isinstance(rea, str)
            or not rea.strip()
            or not isinstance(evr, str)
            or not evr.strip()
            or not isinstance(prov, str)
            or not prov.strip()
            or not isinstance(carried, bool)
        ):
            _reject("unverified_hypothesis", idx, "schema_invalid_field_types")
            continue

        if not _SAFE_EV_REF_RE.fullmatch(evr.strip()):
            _reject("unverified_hypothesis", idx, "invalid_evidence_ref_format")
            continue
        try:
            validate_single_segment(prov.strip(), "provenance_run_id")
        except ValueError:
            _reject("unverified_hypothesis", idx, "invalid_provenance_run_id")
            continue

        # Gate 2: G5 zero strategy / priority / ranking / directive / local-tweak + marker injection across ALL fields
        uh_texts = [hid, hyp, st_val, cond, rea, evr, prov]
        if any(_contains_marker_injection(t) for t in uh_texts):
            _reject("unverified_hypothesis", idx, "marker_injection_rejected")
            continue
        if any(_contains_g5_strategy(t) for t in uh_texts):
            _reject("unverified_hypothesis", idx, "g5_strategy_word_rejected")
            continue

        # Gate 3 (MF #9 + Must-Fix #3B): Entity-bound zero ungrounded numeric literals in free text!
        host_only_idents = [prov.strip(), run_id, evr.strip()]
        if evr.strip().startswith("ev:eval/"):
            host_only_idents.append(evr.strip()[len("ev:eval/") :])
        unverified_nums = _call_g5_number_checker(
            g5_number_checker, f"{hyp}\n{cond}\n{rea}", host_only_idents, evr.strip()
        )
        if unverified_nums:
            _reject("unverified_hypothesis", idx, "ungrounded_numeric_rejected")
            continue

        # Always compute opaque hash ID so ordering can NEVER encode priority/ranking!
        norm_hid = _normalize_unverified_hypothesis_id(hyp.strip(), cond.strip(), evr.strip())
        clean_uh = {
            "hypothesis_id": norm_hid,
            "hypothesis": hyp.strip(),
            "status": "pending_test",
            "applicable_conditions": cond.strip(),
            "unverified_reason": rea.strip(),
            "evidence_ref": evr.strip(),
            "provenance_run_id": prov.strip(),
            "carried_forward": carried,
        }
        if validate_unverified_hypothesis(clean_uh):
            _reject("unverified_hypothesis", idx, "schema_closed_validation_failed")
            continue

        # Gate 4: G2 independent dual-scanner 0/0
        if scanner_a.scan_record(clean_uh, root_location=f"uh[{idx}]") or scanner_b.scan_record(
            clean_uh, root_location=f"uh[{idx}]"
        ):
            _reject("unverified_hypothesis", idx, "g2_scanner_hit_rejected")
            continue

        if clean_uh["hypothesis_id"] not in seen_uh_ids:
            seen_uh_ids.add(clean_uh["hypothesis_id"])
            accepted_unverified.append(clean_uh)

    accepted_unverified.sort(key=lambda item: item["hypothesis_id"])

    return {
        "mechanism_changes": accepted_mechanisms,
        "accepted_metric_certs": accepted_metric_certs,
        "falsified_dead_ends": accepted_dead_ends,
        "unverified_hypotheses": accepted_unverified,
        "rejected_diagnostics": rejected_diagnostics,
    }


def synthesize_tech_memory(
    *,
    run_id: str,
    lane: str,
    task: str,
    run_path: Path,
    current_ruler_id: str,
    eval_rows_by_id: dict[str, dict[str, Any]],
    falsified_certs: list[dict[str, Any]],
    proposal_verifier: Callable[[int, dict[str, Any]], tuple[dict[str, Any] | None, dict[str, Any] | None]],
    g5_number_checker: Callable[[str, Iterable[str]], list[str]],
    mode: str = "deterministic",
    backend: SynthesizerBackend | None = None,
    llm_endpoint: str | None = None,
    llm_model: str | None = None,
    llm_command_hook: list[str] | None = None,
    llm_timeout_sec: float = 180.0,
    llm_max_response_bytes: int = MAX_LLM_RESPONSE_BYTES,
    prior_u_local_dirs: Iterable[Path] = (),
    allowed_prior_roots: tuple[Path, ...] = (),
    deny_list_path: Path | None = None,
    deny_list: LaneDenyList | None = None,
    agent_context: ChainRedactionContext | None = None,
    host_unverified_hypotheses: Iterable[dict[str, Any]] = (),
    t0_id: str | None = None,
    t0_dev_score: float | None = None,
    direction: int = 1,
    protected_winner_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """End-to-end Scheme A synthesis with mandatory pre-G2, 4 hard gates, multi-round dead-end merge, & unconditional fallback."""
    if mode not in VALID_TECH_MEMORY_MODES:
        raise ValueError(f"Unsupported tech_memory_mode: {mode!r}")

    context = agent_context or ChainRedactionContext(
        lane=lane,
        lane_salt=f"scheme-a-notes-{lane}-v1",
        chain_root=f"notes-{run_id}",
        deny_list_path=deny_list_path,
        deny_list=deny_list,
    )

    if mode == "off":
        return {
            "enabled": False,
            "mode_requested": "off",
            "mode_effective": "off",
            "fallback_used": False,
            "fallback_reason_code": None,
            "tech_memory_doc": None,
            "redacted_inputs": None,
            "context": context,
            "accepted_metric_certs": [],
        }

    redacted_inputs = prepare_redacted_note_inputs(
        run_id=run_id,
        lane=lane,
        task=task,
        run_path=run_path,
        current_ruler_id=current_ruler_id,
        eval_rows_by_id=eval_rows_by_id,
        falsified_certs=falsified_certs,
        context=context,
        prior_u_local_dirs=prior_u_local_dirs,
        allowed_prior_roots=allowed_prior_roots,
        host_unverified_hypotheses=host_unverified_hypotheses,
        t0_id=t0_id,
        t0_dev_score=t0_dev_score,
        direction=direction,
        protected_winner_ids=protected_winner_ids,
    )

    if mode == "agent":
        return {
            "enabled": True,
            "mode_requested": mode,
            "mode_effective": mode,
            "fallback_used": False,
            "fallback_reason_code": None,
            "tech_memory_doc": None,
            "redacted_inputs": redacted_inputs,
            "context": context,
            "accepted_metric_certs": [],
        }

    _host_falsified_ids, protected_eval_ids, protected_labels = _build_host_protection_context(redacted_inputs)

    det_backend = DeterministicNoteSynthesizer()
    active_backend: SynthesizerBackend
    if backend is not None:
        active_backend = backend
    elif mode == "llm":
        active_backend = LLMNoteSynthesizer(
            endpoint_url=llm_endpoint,
            model=llm_model,
            command_hook=llm_command_hook,
            timeout_sec=llm_timeout_sec,
            max_response_bytes=llm_max_response_bytes,
        )
    else:
        active_backend = det_backend

    fallback_used = False
    fallback_reason_code: str | None = None
    mode_effective = active_backend.mode_name
    diagnostics: list[str] = list(redacted_inputs.diagnostics)

    try:
        raw_res = active_backend.synthesize(redacted_inputs)
    except Exception:
        raw_res = SynthesizerRawResult(
            mechanism_changes=[],
            falsified_dead_ends=[],
            backend_mode=active_backend.mode_name,
            failed_reason_code="backend_exception_fallback_deterministic",
        )

    diagnostics.extend(raw_res.diagnostics)

    # MF #12: Explicit fallback on failure OR empty LLM response when source notes/falsified/diffs/certs exist!
    has_source_material = bool(
        redacted_inputs.notes_redacted_text
        or redacted_inputs.falsified_redacted_text
        or any(d.g2_passed for d in redacted_inputs.diffs)
        or redacted_inputs.falsified_certs
        or redacted_inputs.host_unverified_hypotheses
    )
    if raw_res.failed_reason_code is not None:
        fallback_used = True
        fallback_reason_code = raw_res.failed_reason_code
        mode_effective = "fallback_deterministic_or_host_only"
        diagnostics.append(fallback_reason_code)
        raw_res = det_backend.synthesize(redacted_inputs)
        diagnostics.extend(raw_res.diagnostics)
    elif (
        mode == "llm"
        and not raw_res.mechanism_changes
        and not raw_res.falsified_dead_ends
        and not raw_res.unverified_hypotheses
        and has_source_material
    ):
        fallback_used = True
        fallback_reason_code = "llm_empty_output_fallback_deterministic"
        mode_effective = "fallback_deterministic_or_host_only"
        diagnostics.append(fallback_reason_code)
        raw_res = det_backend.synthesize(redacted_inputs)
        diagnostics.extend(raw_res.diagnostics)

    # Validate current-run backend entries through all 4 hard gates + Host-Truth Arbitration
    try:
        validated = _validate_and_filter_entries(
            raw_res.mechanism_changes,
            raw_res.falsified_dead_ends,
            raw_unverified=raw_res.unverified_hypotheses,
            run_id=run_id,
            eval_rows_by_id=eval_rows_by_id,
            context=context,
            proposal_verifier=proposal_verifier,
            g5_number_checker=g5_number_checker,
            falsified_certs=falsified_certs,
            protected_eval_ids=protected_eval_ids,
            protected_labels=protected_labels,
            notes_redacted_text=redacted_inputs.notes_redacted_text,
            falsified_redacted_text=redacted_inputs.falsified_redacted_text,
        )
    except Exception:
        fallback_used = True
        fallback_reason_code = "validation_exception_fallback_host_only"
        mode_effective = "fallback_deterministic_or_host_only"
        diagnostics.append(fallback_reason_code)
        validated = {
            "mechanism_changes": [],
            "accepted_metric_certs": [],
            "falsified_dead_ends": [],
            "unverified_hypotheses": [],
            "rejected_diagnostics": [],
        }

    # If LLM mode produced entries but EVERY single one was rejected, smoothly fall back to deterministic!
    if (
        mode == "llm"
        and not fallback_used
        and not validated["mechanism_changes"]
        and not validated["falsified_dead_ends"]
        and not validated["unverified_hypotheses"]
        and (raw_res.mechanism_changes or raw_res.falsified_dead_ends or raw_res.unverified_hypotheses)
    ):
        fallback_used = True
        fallback_reason_code = "llm_all_entries_rejected_fallback_deterministic"
        mode_effective = "fallback_deterministic_or_host_only"
        diagnostics.append(fallback_reason_code)
        prior_rejections = list(validated["rejected_diagnostics"])
        det_res = det_backend.synthesize(redacted_inputs)
        validated = _validate_and_filter_entries(
            det_res.mechanism_changes,
            det_res.falsified_dead_ends,
            raw_unverified=det_res.unverified_hypotheses,
            run_id=run_id,
            eval_rows_by_id=eval_rows_by_id,
            context=context,
            proposal_verifier=proposal_verifier,
            g5_number_checker=g5_number_checker,
            falsified_certs=falsified_certs,
            protected_eval_ids=protected_eval_ids,
            protected_labels=protected_labels,
            notes_redacted_text=redacted_inputs.notes_redacted_text,
            falsified_redacted_text=redacted_inputs.falsified_redacted_text,
        )
        validated["rejected_diagnostics"] = [*prior_rejections, *validated["rejected_diagnostics"]]

    # Must-Fix #1: Seed & prioritize Host-proven falsified_certs + Host-observed execution failures BEFORE note dedup!
    diffs_by_cand = {d.candidate_ref: d for d in redacted_inputs.diffs if d.candidate_ref}
    host_seeded_dead_ends = _build_host_falsified_dead_ends(
        run_id=run_id,
        falsified_certs=falsified_certs,
        diffs_by_cand=diffs_by_cand,
    )
    host_truth_validated = _validate_and_filter_entries(
        [],
        host_seeded_dead_ends,
        raw_unverified=redacted_inputs.host_unverified_hypotheses,
        run_id=run_id,
        eval_rows_by_id=eval_rows_by_id,
        context=context,
        proposal_verifier=proposal_verifier,
        g5_number_checker=g5_number_checker,
        falsified_certs=falsified_certs,
        protected_eval_ids=protected_eval_ids,
        protected_labels=protected_labels,
        notes_redacted_text=redacted_inputs.notes_redacted_text,
        falsified_redacted_text=redacted_inputs.falsified_redacted_text,
    )

    # MF #10: Re-validate EVERY inherited dead end & unverified hypothesis through G2 + G5 + numeric BEFORE deduplicating!
    # General 1: Never apply current-round short labels (`protected_labels`) to carried-forward prior-round dead ends!
    prior_validated = _validate_and_filter_entries(
        [],
        redacted_inputs.prior_dead_ends,
        raw_unverified=redacted_inputs.prior_unverified_hypotheses,
        run_id=run_id,
        eval_rows_by_id=eval_rows_by_id,
        context=context,
        proposal_verifier=proposal_verifier,
        g5_number_checker=g5_number_checker,
        falsified_certs=falsified_certs,
        protected_eval_ids=protected_eval_ids,
        protected_labels=frozenset(),
    )

    # Enrich Host-proven dead ends with validated LLM / FALSIFIED.md mechanism context while ALWAYS keeping Host verdict!
    detail_by_ev: dict[str, dict[str, Any]] = {}
    for vde in validated["falsified_dead_ends"]:
        if vde.get("carried_forward"):
            continue
        evr = str(vde.get("evidence_ref") or "")
        if not evr.startswith("ev:eval/"):
            continue
        hyp_s = str(vde.get("hypothesis_tried") or "")
        rea_s = str(vde.get("objective_failure_reason") or "")
        if hyp_s.startswith("Candidate `") and ("worse than T0 baseline" in rea_s or "fell below T0 baseline" in rea_s):
            continue
        if evr not in detail_by_ev:
            detail_by_ev[evr] = vde

    enriched_host_dead_ends: list[dict[str, Any]] = []
    for hde in host_truth_validated["falsified_dead_ends"]:
        evr = str(hde.get("evidence_ref") or "")
        detail = detail_by_ev.get(evr)
        if detail is None:
            enriched_host_dead_ends.append(hde)
            continue
        d_hyp = str(detail["hypothesis_tried"]).strip()
        d_rea = str(detail["objective_failure_reason"]).strip()
        d_reo = str(detail["reopen_condition"]).strip()
        comb_hyp = f"{hde['hypothesis_tried']} — {d_hyp}"
        if len(comb_hyp) > 240:
            comb_hyp = comb_hyp[:237].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
        comb_rea = f"{hde['objective_failure_reason']} Detail: {d_rea}"
        if len(comb_rea) > 340:
            comb_rea = comb_rea[:337].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
        comb_reo = d_reo if (d_reo and "underlying mechanism or evaluation surface" not in d_reo) else hde["reopen_condition"]
        cand_enriched = {
            "dead_end_id": _normalize_dead_end_id(comb_hyp, comb_rea, evr),
            "hypothesis_tried": comb_hyp,
            "objective_failure_reason": comb_rea,
            "reopen_condition": comb_reo,
            "evidence_ref": evr,
            "provenance_run_id": hde["provenance_run_id"],
            "carried_forward": False,
        }
        recheck = _validate_and_filter_entries(
            [],
            [cand_enriched],
            run_id=run_id,
            eval_rows_by_id=eval_rows_by_id,
            context=context,
            proposal_verifier=proposal_verifier,
            g5_number_checker=g5_number_checker,
            falsified_certs=falsified_certs,
            protected_eval_ids=protected_eval_ids,
            protected_labels=protected_labels,
        )
        if recheck["falsified_dead_ends"]:
            enriched_host_dead_ends.append(recheck["falsified_dead_ends"][0])
        else:
            enriched_host_dead_ends.append(hde)

    merged_dead_ends: list[dict[str, Any]] = []
    seen_de_keys: set[str] = set()
    for de in [
        *enriched_host_dead_ends,
        *validated["falsified_dead_ends"],
        *prior_validated["falsified_dead_ends"],
    ]:
        if len(merged_dead_ends) >= MAX_DEAD_ENDS:
            break
        dedup_key = de["dead_end_id"]
        ev_prov_key = f"{de['provenance_run_id']}|{de['evidence_ref']}"
        if dedup_key in seen_de_keys or ev_prov_key in seen_de_keys:
            continue
        seen_de_keys.add(dedup_key)
        seen_de_keys.add(ev_prov_key)
        merged_dead_ends.append(de)

    # Multi-round carry-over resolution for unverified_hypotheses:
    # Drop carried-forward unverified hypotheses if NOW verified or falsified in current round!
    resolved_eval_ids: set[str] = set()
    for eid, erow in eval_rows_by_id.items():
        if erow.get("eval_id_verified") and erow.get("state") == "scored" and erow.get("score_finite"):
            resolved_eval_ids.add(eid)
    for fc in falsified_certs:
        ent = fc.get("entity_id")
        if isinstance(ent, str) and ent:
            resolved_eval_ids.add(ent)
    resolved_hyp_keys: set[str] = set()
    for de in validated["falsified_dead_ends"]:
        if not de.get("carried_forward"):
            mk = _hypothesis_match_key(str(de.get("hypothesis_tried") or ""))
            if mk:
                resolved_hyp_keys.add(mk)
            evr = str(de.get("evidence_ref") or "")
            if evr.startswith("ev:eval/"):
                resolved_eval_ids.add(evr[len("ev:eval/") :])
    for mc in validated["mechanism_changes"]:
        cref = str(mc.get("candidate_ref") or "")
        if cref in resolved_eval_ids or bool(mc.get("metric_claims")):
            summ = str(mc.get("summary_objective") or "")
            mk_full = _hypothesis_match_key(summ)
            if mk_full:
                resolved_hyp_keys.add(mk_full)
            if ":" in summ:
                mk_head = _hypothesis_match_key(summ.split(":", 1)[0])
                if mk_head:
                    resolved_hyp_keys.add(mk_head)

    def _is_hyp_resolved(hyp_key: str) -> bool:
        if not hyp_key:
            return False
        if hyp_key in resolved_hyp_keys:
            return True
        for rk in resolved_hyp_keys:
            if len(rk) >= 12 and (rk in hyp_key or (len(hyp_key) >= 12 and hyp_key in rk)):
                return True
        return False

    merged_unverified: list[dict[str, Any]] = []
    seen_uh_ids: set[str] = set()
    seen_uh_ev_prov: set[str] = set()
    seen_uh_hyp_keys: set[str] = set()
    current_unverified = [*host_truth_validated["unverified_hypotheses"], *validated["unverified_hypotheses"]]
    for uh in [*current_unverified, *prior_validated["unverified_hypotheses"]]:
        if len(merged_unverified) >= MAX_UNVERIFIED_HYPOTHESES:
            break
        evr = str(uh["evidence_ref"])
        hyp_key = _hypothesis_match_key(str(uh["hypothesis"]))
        # S8: Eliminate pending entries (both current-round and carried-forward) when Host truth already resolved the eval!
        if evr.startswith("ev:eval/") and evr[len("ev:eval/") :] in resolved_eval_ids:
            continue
        if uh.get("carried_forward") and _is_hyp_resolved(hyp_key):
            continue
        hid = uh["hypothesis_id"]
        ev_prov_key = f"{uh['provenance_run_id']}|{evr}"
        if hid in seen_uh_ids or ev_prov_key in seen_uh_ev_prov or (hyp_key and hyp_key in seen_uh_hyp_keys):
            continue
        seen_uh_ids.add(hid)
        seen_uh_ev_prov.add(ev_prov_key)
        if hyp_key:
            seen_uh_hyp_keys.add(hyp_key)
        merged_unverified.append(uh)
    # Deterministic opaque hash ID sort ONLY (NEVER priority/score!)
    merged_unverified.sort(key=lambda item: item["hypothesis_id"])

    all_rejected = [
        *validated["rejected_diagnostics"],
        *host_truth_validated["rejected_diagnostics"],
        *prior_validated["rejected_diagnostics"],
    ]

    tech_memory_doc: dict[str, Any] = {
        "schema": TECH_MEMORY_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id,
        "lane": lane,
        "task": task,
        "semantic_ruler_id": current_ruler_id,
        "mode_requested": mode,
        "mode_effective": mode_effective,
        "fallback_used": fallback_used,
        "fallback_reason_code": fallback_reason_code,
        "prior_sources_loaded": redacted_inputs.prior_sources_loaded,
        "falsified_md_present": redacted_inputs.falsified_present,
        "falsified_md_source": redacted_inputs.falsified_source_rel,
        "mechanism_change_count": len(validated["mechanism_changes"]),
        "falsified_dead_end_count": len(merged_dead_ends),
        "carried_forward_dead_end_count": sum(1 for d in merged_dead_ends if d["carried_forward"]),
        "unverified_hypothesis_count": len(merged_unverified),
        "carried_forward_unverified_count": sum(1 for u in merged_unverified if u["carried_forward"]),
        "rejected_entry_count": len(all_rejected),
        "rejected_diagnostics": all_rejected,
        "diagnostics": sorted(set(diagnostics)),
        "mechanism_changes": validated["mechanism_changes"],
        "falsified_dead_ends": merged_dead_ends,
        "unverified_hypotheses": merged_unverified,
        "g2_dual_scan": {"scanner_a_hits": 0, "scanner_b_hits": 0, "passed": True},
    }

    # Final full-document G2 dual-scan on TECH_MEMORY.json
    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)
    a_hits = scanner_a.scan_record(tech_memory_doc, root_location="tech_memory[0]")
    b_hits = scanner_b.scan_record(tech_memory_doc, root_location="tech_memory[0]")
    accepted_metric_certs = list(validated.get("accepted_metric_certs") or [])
    if a_hits or b_hits:
        tech_memory_doc["mechanism_changes"] = []
        accepted_metric_certs = []
        tech_memory_doc["falsified_dead_ends"] = []
        tech_memory_doc["unverified_hypotheses"] = []
        tech_memory_doc["mechanism_change_count"] = 0
        tech_memory_doc["falsified_dead_end_count"] = 0
        tech_memory_doc["carried_forward_dead_end_count"] = 0
        tech_memory_doc["unverified_hypothesis_count"] = 0
        tech_memory_doc["carried_forward_unverified_count"] = 0
        tech_memory_doc["fallback_used"] = True
        tech_memory_doc["fallback_reason_code"] = "tech_memory_doc_g2_quarantined"
        tech_memory_doc["mode_effective"] = "fallback_deterministic_or_host_only"
        tech_memory_doc["diagnostics"] = sorted(set([*tech_memory_doc["diagnostics"], "tech_memory_doc_g2_quarantined"]))
        a_hits2 = scanner_a.scan_record(tech_memory_doc, root_location="tech_memory[0]")
        b_hits2 = scanner_b.scan_record(tech_memory_doc, root_location="tech_memory[0]")
        tech_memory_doc["g2_dual_scan"] = {
            "scanner_a_hits": len(a_hits2),
            "scanner_b_hits": len(b_hits2),
            "passed": len(a_hits2) == 0 and len(b_hits2) == 0,
        }

    return {
        "enabled": True,
        "mode_requested": mode,
        "mode_effective": tech_memory_doc["mode_effective"],
        "fallback_used": tech_memory_doc["fallback_used"],
        "fallback_reason_code": tech_memory_doc["fallback_reason_code"],
        "tech_memory_doc": tech_memory_doc,
        "redacted_inputs": redacted_inputs,
        "context": context,
        "accepted_metric_certs": accepted_metric_certs,
    }


def render_unverified_hypotheses_markdown_section(unverified_hypotheses: list[dict[str, Any]]) -> list[str]:
    """Render Skills 2.0 Section 3: strictly unordered, non-directive pending-test hypotheses sorted by opaque ID."""
    lines: list[str] = [
        "",
        "## 待测 / 未验证假设（无序客观清单）",
        "- ordering_policy: `unordered_factual_list_sorted_by_opaque_id_no_ranking_no_directive`",
    ]
    ordered = sorted(
        (u for u in (unverified_hypotheses or []) if isinstance(u, dict)),
        key=lambda item: str(item.get("hypothesis_id") or ""),
    )
    if ordered:
        for uh in ordered:
            cf_tag = "carried_forward" if uh.get("carried_forward") else "current_round"
            lines.append(
                f"- `{uh['hypothesis_id']}` [`{cf_tag}`, status=`{uh['status']}`, "
                f"provenance=`{uh['provenance_run_id']}`, evidence=`{uh['evidence_ref']}`]："
                f"假设：{uh['hypothesis']}；适用条件：{uh['applicable_conditions']}；原因：{uh['unverified_reason']}"
            )
    else:
        lines.append("- none")
    return lines


def render_tech_memory_markdown_sections(
    tech_memory_doc: dict[str, Any],
    *,
    uncalibrated_or_diverged: bool = False,
) -> list[str]:
    """Render concise Objective Technical Changes, Cumulative Falsified Dead Ends, & Unverified/Pending-Test sections."""
    lines: list[str] = [
        "",
        "## 客观技术改动",
    ]
    mechs = tech_memory_doc.get("mechanism_changes") or []
    if mechs:
        for mc in mechs:
            mods = ", ".join(f"`{m}`" for m in (mc.get("touched_modules") or [])) or "`none`"
            claims = mc.get("metric_claims") or []
            claim_str = ""
            if claims:
                parts = []
                for c in claims:
                    ck = str(c.get("claim_kind") or "")
                    fs = str(c.get("formula_spec") or "")
                    is_rank_claim = ck == "rank" or fs == "rank_among_scored"
                    is_delta_claim = ck in ("delta_vs_t0", "pct_delta_vs_t0") or fs in (
                        "diff_vs_t0",
                        "pct_diff_vs_t0",
                        "diff_candidates",
                    )
                    if uncalibrated_or_diverged and (is_rank_claim or is_delta_claim):
                        continue
                    val = c["verified_value"]
                    vstr = f"{float(val):.6f}" if isinstance(val, float) else str(val)
                    if is_rank_claim:
                        label = "rank"
                    elif ck in ("delta_vs_t0", "pct_delta_vs_t0"):
                        label = ck
                    elif uncalibrated_or_diverged and c.get("field_path") == "dev_score":
                        label = "local_dev_score"
                    else:
                        label = str(c["field_path"])
                    parts.append(f"{label}=`{vstr}` (`{c['cert_id']}`)")
                if parts:
                    prefix_label = "uncalibrated_local_metrics" if uncalibrated_or_diverged else "verified_metrics"
                    claim_str = f" | {prefix_label}: {', '.join(parts)}"
            lines.append(
                f"- `{mc['entry_id']}` (candidate=`{mc['candidate_ref']}`, anchor=`{mc['note_anchor']}`, "
                f"modules={mods})：{mc['summary_objective']} 复现：{mc['reproduction_hint']}{claim_str}"
            )
    else:
        lines.append("- none")

    lines.extend(["", "## 累计已证伪死路"])
    des = tech_memory_doc.get("falsified_dead_ends") or []
    if des:
        for de in des:
            cf_tag = "carried_forward" if de.get("carried_forward") else "current_round"
            lines.append(
                f"- `{de['dead_end_id']}` [`{cf_tag}`, provenance=`{de['provenance_run_id']}`, "
                f"evidence=`{de['evidence_ref']}`]：假设：{de['hypothesis_tried']}；"
                f"失败原因：{de['objective_failure_reason']}；重开条件：{de['reopen_condition']}"
            )
    else:
        lines.append("- none")

    lines.extend(render_unverified_hypotheses_markdown_section(tech_memory_doc.get("unverified_hypotheses") or []))
    return lines


def collect_tech_memory_allowed_identifiers(tech_memory_doc: dict[str, Any]) -> list[str]:
    """MF #9: Collect ONLY Host-normalized structural IDs & provenances (NEVER arbitrary module/anchor strings!)."""
    idents: list[str] = []
    for mc in tech_memory_doc.get("mechanism_changes") or []:
        for k in ("entry_id", "candidate_ref", "provenance_run_id"):
            v = mc.get(k)
            if isinstance(v, str) and v:
                idents.append(v)
        for c in mc.get("metric_claims") or []:
            for k in ("cert_id", "ev_ref", "ruler_id"):
                v = c.get(k)
                if isinstance(v, str) and v:
                    idents.append(v)
    for de in tech_memory_doc.get("falsified_dead_ends") or []:
        for k in ("dead_end_id", "evidence_ref", "provenance_run_id"):
            v = de.get(k)
            if isinstance(v, str) and v:
                idents.append(v)
        evr = de.get("evidence_ref")
        if isinstance(evr, str) and evr.startswith("ev:eval/"):
            idents.append(evr[len("ev:eval/") :])
    for uh in tech_memory_doc.get("unverified_hypotheses") or []:
        for k in ("hypothesis_id", "evidence_ref", "provenance_run_id"):
            v = uh.get(k)
            if isinstance(v, str) and v:
                idents.append(v)
        evr = uh.get("evidence_ref")
        if isinstance(evr, str) and evr.startswith("ev:eval/"):
            idents.append(evr[len("ev:eval/") :])
    return idents


def stage_readonly_notes_bundle(
    staging_bundle_dir: Path,
    *,
    redacted_inputs: RedactedNoteInputs,
    context: ChainRedactionContext,
    confined_root: Path,
) -> dict[str, Any]:
    """Write `readonly_notes_bundle/` with per-file SHA256, G5 0-strategy sanitization (MF #9), & G2 0/0 receipt."""
    bundle_dir = ensure_private_dir(staging_bundle_dir, confined_root=confined_root)
    diffs_out_dir = ensure_private_dir(bundle_dir / "diffs_redacted", confined_root=confined_root)

    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)

    files_manifest: dict[str, dict[str, Any]] = {}
    total_a_hits = 0
    total_b_hits = 0
    total_g5_redacted_lines = 0
    quarantined_in_stage = 0

    def _scan_and_write_text(rel_name: str, target_path: Path, text: str, *, allow_skip: bool = False) -> bool:
        nonlocal total_a_hits, total_b_hits, total_g5_redacted_lines, quarantined_in_stage
        # MF #9: Enforce G5 strategy sanitization on EVERY bundle text file (NOTES_REDACTED.md & diffs_redacted/*.diff)
        g5_clean_text, n_redacted = sanitize_bundle_text_g5(text)
        total_g5_redacted_lines += n_redacted
        # Verify 0 residual G5 strategy hits
        if _contains_g5_strategy(g5_clean_text) or _contains_marker_injection(g5_clean_text):
            if allow_skip:
                quarantined_in_stage += 1
                return False
            raise ValueError(f"G5 strategy gate blocked bundle file {rel_name}")
        ah = scanner_a.scan_record({"file": rel_name, "text": g5_clean_text}, root_location=f"bundle[{rel_name}]")
        bh = scanner_b.scan_record({"file": rel_name, "text": g5_clean_text}, root_location=f"bundle[{rel_name}]")
        if ah or bh:
            if allow_skip:
                quarantined_in_stage += 1
                return False
            total_a_hits += len(ah)
            total_b_hits += len(bh)
            raise ValueError(f"G2 dual-scanner hit blocked bundle file {rel_name}")
        atomic_write_text(target_path, g5_clean_text, mode=0o600, confined_root=confined_root)
        files_manifest[rel_name] = {
            "sha256": sha256_file(target_path),
            "bytes": target_path.stat().st_size,
            "scanner_a_hits": 0,
            "scanner_b_hits": 0,
            "g5_strategy_hits": 0,
            "g5_redacted_directive_lines": n_redacted,
        }
        return True

    # 1. NOTES_REDACTED.md
    if redacted_inputs.notes_redacted_text is not None:
        notes_payload = redacted_inputs.notes_redacted_text
        if not notes_payload.endswith("\n"):
            notes_payload += "\n"
    elif redacted_inputs.notes_present and not redacted_inputs.notes_g2_passed:
        notes_payload = "# NOTES_REDACTED\n\n- status: `quarantined_by_g2_redactor`\n"
    else:
        notes_payload = "# NOTES_REDACTED\n\n- status: `absent_in_source_run`\n"
    _scan_and_write_text("NOTES_REDACTED.md", bundle_dir / "NOTES_REDACTED.md", notes_payload)

    # 1b. FALSIFIED_REDACTED.md (staged ONLY when redacted FALSIFIED.md exists & passes G5 + G2 0/0; omitted when absent!)
    falsified_staged = False
    falsified_redacted_sha256: str | None = None
    if (
        redacted_inputs.falsified_present
        and redacted_inputs.falsified_g2_passed
        and redacted_inputs.falsified_redacted_text is not None
    ):
        falsified_payload = redacted_inputs.falsified_redacted_text
        if not falsified_payload.endswith("\n"):
            falsified_payload += "\n"
        if _scan_and_write_text("FALSIFIED_REDACTED.md", bundle_dir / "FALSIFIED_REDACTED.md", falsified_payload, allow_skip=True):
            falsified_staged = True
            falsified_redacted_sha256 = files_manifest["FALSIFIED_REDACTED.md"]["sha256"]

    # 2. diffs_redacted/*.diff + CANDIDATE_DIFFS_INDEX.json (MF #8: safe projected filenames ONLY!)
    diff_index_rows: list[dict[str, Any]] = []
    for d in redacted_inputs.diffs:
        rel_diff_path: str | None = None
        diff_sha: str | None = None
        included = False
        if d.g2_passed and d.redacted_snippet is not None:
            candidate_rel = f"diffs_redacted/{d.safe_filename}"
            target_diff = diffs_out_dir / d.safe_filename
            if _scan_and_write_text(candidate_rel, target_diff, d.redacted_snippet, allow_skip=True):
                rel_diff_path = candidate_rel
                diff_sha = files_manifest[candidate_rel]["sha256"]
                included = True
        diff_index_rows.append(
            {
                "safe_filename": d.safe_filename,
                "candidate_ref": d.candidate_ref,
                "touched_modules": d.touched_modules if included else [],
                "original_bytes": d.original_bytes,
                "truncated": d.truncated,
                "g2_passed": included,
                "redacted_bundle_path": rel_diff_path,
                "redacted_sha256": diff_sha,
            }
        )

    diff_index_doc = {
        "schema": "stage-b-candidate-diffs-index-v1",
        "run_id": redacted_inputs.run_id,
        "lane": redacted_inputs.lane,
        "diff_count": len(diff_index_rows),
        "included_diff_count": sum(1 for r in diff_index_rows if r["g2_passed"]),
        "quarantined_diff_count": sum(1 for r in diff_index_rows if not r["g2_passed"]),
        "diffs": diff_index_rows,
    }
    ah_idx = scanner_a.scan_record(diff_index_doc, root_location="bundle[CANDIDATE_DIFFS_INDEX.json]")
    bh_idx = scanner_b.scan_record(diff_index_doc, root_location="bundle[CANDIDATE_DIFFS_INDEX.json]")
    if ah_idx or bh_idx:
        raise ValueError("G2 dual-scanner hit blocked CANDIDATE_DIFFS_INDEX.json")
    idx_path = bundle_dir / "CANDIDATE_DIFFS_INDEX.json"
    atomic_write_json(idx_path, diff_index_doc, mode=0o600, confined_root=confined_root)
    files_manifest["CANDIDATE_DIFFS_INDEX.json"] = {
        "sha256": sha256_file(idx_path),
        "bytes": idx_path.stat().st_size,
        "scanner_a_hits": 0,
        "scanner_b_hits": 0,
        "g5_strategy_hits": 0,
    }

    # 3. BUNDLE_MANIFEST.json
    manifest_doc: dict[str, Any] = {
        "schema": NOTES_BUNDLE_MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": redacted_inputs.run_id,
        "lane": redacted_inputs.lane,
        "notes_present": redacted_inputs.notes_present,
        "notes_g2_passed": redacted_inputs.notes_g2_passed,
        "falsified_present": redacted_inputs.falsified_present,
        "falsified_source": redacted_inputs.falsified_source_rel,
        "falsified_g2_passed": redacted_inputs.falsified_g2_passed,
        "falsified_staged": falsified_staged,
        "falsified_redacted_sha256": falsified_redacted_sha256,
        "file_count": len(files_manifest),
        "total_files_including_manifest": len(files_manifest) + 1,
        "g5_redacted_directive_lines": total_g5_redacted_lines,
        "g5_strategy_hits": 0,
        "files": files_manifest,
        "g2_dual_scan": {
            "scanner_a_hits": total_a_hits,
            "scanner_b_hits": total_b_hits,
            "passed": total_a_hits == 0 and total_b_hits == 0,
        },
    }
    ah_man = scanner_a.scan_record(manifest_doc, root_location="bundle[BUNDLE_MANIFEST.json]")
    bh_man = scanner_b.scan_record(manifest_doc, root_location="bundle[BUNDLE_MANIFEST.json]")
    if ah_man or bh_man:
        raise ValueError("G2 dual-scanner hit blocked BUNDLE_MANIFEST.json")
    man_path = bundle_dir / "BUNDLE_MANIFEST.json"
    atomic_write_json(man_path, manifest_doc, mode=0o600, confined_root=confined_root)

    return {
        "bundle_dir_name": bundle_dir.name,
        "manifest_sha256": sha256_file(man_path),
        "file_count": len(files_manifest),
        "total_files_including_manifest": len(files_manifest) + 1,
        "notes_present": redacted_inputs.notes_present,
        "notes_g2_passed": redacted_inputs.notes_g2_passed,
        "falsified_present": redacted_inputs.falsified_present,
        "falsified_source": redacted_inputs.falsified_source_rel,
        "falsified_g2_passed": redacted_inputs.falsified_g2_passed,
        "falsified_staged": falsified_staged,
        "falsified_redacted_sha256": falsified_redacted_sha256,
        "included_diff_count": diff_index_doc["included_diff_count"],
        "quarantined_diff_count": diff_index_doc["quarantined_diff_count"],
        "g5_redacted_directive_lines": total_g5_redacted_lines,
        "g5_strategy_hits": 0,
        "g2_dual_scan": manifest_doc["g2_dual_scan"],
    }


def scan_staging_artifacts_dual(
    staging_dir: Path,
    *,
    context: ChainRedactionContext,
) -> dict[str, Any]:
    """MF #11: Final full-artifact G2 dual-scan across EVERY published file in staging_dir."""
    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)

    total_a = 0
    total_b = 0
    a_cats: set[str] = set()
    b_cats: set[str] = set()
    files_scanned = 0

    for fp in sorted(Path(staging_dir).rglob("*")):
        if not fp.is_file() or fp.is_symlink():
            continue
        files_scanned += 1
        rel = str(fp.relative_to(staging_dir))
        raw_txt = fp.read_text(encoding="utf-8", errors="replace")
        if fp.suffix == ".json":
            try:
                payload: Any = strict_json_loads(raw_txt)
            except ValueError:
                payload = {"text": raw_txt}
        elif fp.suffix == ".jsonl":
            rows = []
            for ln in raw_txt.splitlines():
                if not ln.strip():
                    continue
                try:
                    rows.append(strict_json_loads(ln))
                except ValueError:
                    rows.append({"text": ln})
            payload = rows
        else:
            payload = {"text": raw_txt}
        ah = scanner_a.scan_record(payload, root_location=f"artifact[{files_scanned}]")
        bh = scanner_b.scan_record(payload, root_location=f"artifact[{files_scanned}]")
        total_a += len(ah)
        total_b += len(bh)
        a_cats.update(f.category for f in ah)
        b_cats.update(f.category for f in bh)

    return {
        "ok": total_a == 0 and total_b == 0,
        "files_scanned": files_scanned,
        "scanner_a_hits": total_a,
        "scanner_b_hits": total_b,
        "scanner_a_categories": sorted(a_cats),
        "scanner_b_categories": sorted(b_cats),
    }


def scan_scheme_a_outputs_dual(
    *,
    brief_text: str,
    tree_text: str,
    tech_memory_doc: dict[str, Any] | None,
    context: ChainRedactionContext,
) -> dict[str, Any]:
    """Run independent Scanner A + Scanner B verification on DEV_BRIEF_NEXT, TREE_NEXT, and TECH_MEMORY."""
    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)
    payload: dict[str, Any] = {
        "dev_brief_next": brief_text,
        "tree_next": tree_text,
    }
    if tech_memory_doc is not None:
        payload["tech_memory"] = tech_memory_doc
    ah = scanner_a.scan_record(payload, root_location="u_local_outputs[0]")
    bh = scanner_b.scan_record(payload, root_location="u_local_outputs[0]")
    return {
        "ok": len(ah) == 0 and len(bh) == 0,
        "scanner_a_hits": len(ah),
        "scanner_b_hits": len(bh),
        "scanner_a_categories": sorted({f.category for f in ah}),
        "scanner_b_categories": sorted({f.category for f in bh}),
    }
