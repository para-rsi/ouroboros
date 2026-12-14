"""Read-only notes/diff extraction, pre-G2 fail-closed redaction, G5 strategy checks, and bundle staging.

Extracted from ``note_synthesizer.py`` (Plan 4B / PR 4B-1) so active ``agent`` mode
(``agent_tree.py`` and the ``agent`` branch of ``u_local.py``) depends strictly on these
read-only primitives without importing or invoking the legacy rule/LLM synthesizer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable, Iterable, Mapping

from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    assert_confined_to,
    atomic_write_json,
    atomic_write_text,
    ensure_private_dir,
    paths_overlap,
    sha256_file,
    strict_json_loads,
    validate_lane,
    validate_no_symlink_ancestors,
    validate_single_segment,
)
from .redactor import (
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
    redact_batch,
)

NOTES_BUNDLE_MANIFEST_SCHEMA_VERSION = "stage-b-readonly-notes-bundle-v1"
VALID_TECH_MEMORY_MODES: frozenset[str] = frozenset({"off", "deterministic", "llm", "agent"})

MAX_NOTES_BYTES = 512 * 1024
MAX_FALSIFIED_BYTES = MAX_NOTES_BYTES
MAX_DIFF_FILES = 32
MAX_DIFF_SNIPPET_BYTES = 24 * 1024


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

_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{1,48}$")
_DIFF_HUNK_SYMBOL_RE = re.compile(
    r"^(?:@@[^@]+@@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b|"
    r"\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b)"
)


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
    load_prior_tech_memory: bool = True,
    prior_handoff_loader: Callable[..., tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]] | None = None,
) -> RedactedNoteInputs:
    """Strictly read-only ingestion + mandatory pre-G2 redaction + safe diff filename projection (MF #8).

    Set ``load_prior_tech_memory=False`` in ``agent`` mode to skip the legacy
    ``_load_prior_handoff_items`` path (``agent_tree`` reads prior trees via ``load_prior_tree``).
    """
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

    if load_prior_tech_memory:
        loader = prior_handoff_loader
        if loader is None:
            from .note_synthesizer import _load_prior_handoff_items

            loader = _load_prior_handoff_items
        prior_dead_ends, prior_unverified, prior_sources = loader(
            prior_u_local_dirs,
            lane=lane,
            allowed_prior_roots=allowed_prior_roots,
            context=context,
            diagnostics=diagnostics,
        )
    else:
        prior_dead_ends, prior_unverified, prior_sources = [], [], []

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
