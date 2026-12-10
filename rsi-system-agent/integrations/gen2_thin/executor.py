"""Native Pi 1.8.0 configuration shared by the Docker box and Host relay."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from ._host import identifier, write_object

from .boundary import PI

ENDPOINT = {"anthropic-messages": "/v1/messages", "openai-responses": "/v1/responses",
            "openai-completions": "/v1/chat/completions"}
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
PI_EXTENSIONS_DIR = Path(__file__).resolve().parent / "pi_extensions"
ASYNC_SUBAGENT_EXTENSION = str(PI_EXTENSIONS_DIR / "async-subagent.ts")
ASYNC_RUNTIME_EXTENSION = str(PI_EXTENSIONS_DIR / "async-runtime.ts")
OUTPUT_TRUNCATION_EXTENSION = str(PI_EXTENSIONS_DIR / "output-truncation.ts")
HEADLESS_COMPACTION_EXTENSION = str(PI_EXTENSIONS_DIR / "headless-compaction.ts")
LEGACY_SUBAGENT_EXTENSION = str(PI / "curated-extensions/subagent/index.ts")
SUBAGENT_EXTENSION = ASYNC_SUBAGENT_EXTENSION
DEFAULT_RUNTIME_EXTENSIONS = (
    ASYNC_RUNTIME_EXTENSION,
    OUTPUT_TRUNCATION_EXTENSION,
    HEADLESS_COMPACTION_EXTENSION,
)
VISION_MODEL_RE = re.compile(
    r"(?:^|[/:\-_])(?:gpt-4o|gpt-4\.1|gpt-4\.5|gpt-5|gpt-6|o1|o3|o4|claude|gemini|"
    r"qwen\d*(?:\.\d+)?-vl|pixtral|llava|glm-4v|kimi-k2\.5|vision)(?:$|[^a-z0-9]|[0-9.\-_])",
    re.IGNORECASE,
)


def is_vision_capable_model(model_id: str | None) -> bool:
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    return bool(VISION_MODEL_RE.search(model_id.strip()))


def pi_extensions_sha256(extension_paths=(), *, staged_dir: Path | None = None) -> dict[str, str]:
    """Return {filename: sha256_hex} for loaded Pi extension files (pure read-only metadata)."""
    targets = tuple(extension_paths) if extension_paths else DEFAULT_RUNTIME_EXTENSIONS
    hashes: dict[str, str] = {}
    for raw in targets:
        p = Path(raw)
        candidate = p
        if not candidate.is_file():
            if staged_dir is not None and (Path(staged_dir) / p.name).is_file():
                candidate = Path(staged_dir) / p.name
            elif (PI_EXTENSIONS_DIR / p.name).is_file():
                candidate = PI_EXTENSIONS_DIR / p.name
        if candidate.is_file():
            hashes[p.name] = sha256(candidate.read_bytes()).hexdigest()
    return hashes
RESUME = "继续当前已保存会话的未完成工作。先读 `/work/NOTES.md` 与 `/work/FALSIFIED.md`，复用已有评测回执与检查点。"

DEFAULT_GOAL_TEXT = (
    "# 目标\n\n"
    "在赛规、时间与预算内，争取最大的真实评分提升，并在未见任务上复现。"
    "始终保留已验证最佳版本的交付产物与复验方法。冷启动时尽早验证最简保底。"
    "研究路线由你决定，可重建、嫁接或引入获准的新模型与依赖。接近上限时，可靠的小幅收益也值得保留。"
    "你负责核查数据来源、代码与模型许可、评测隔离、提交授权和交付形式，宿主检查只作最后保障。\n"
)


def _normalize_goal_heading(goal_text: str | None) -> str:
    if not isinstance(goal_text, str) or not goal_text.strip():
        return ""
    stripped = goal_text.strip()
    if stripped == "# GOAL":
        return "# 目标"
    if stripped.startswith("# GOAL\n"):
        return "# 目标" + stripped[len("# GOAL"):]
    return stripped


def _first_goal_sentence(goal_text: str | None, max_chars: int = 72) -> str:
    raw = (goal_text or DEFAULT_GOAL_TEXT).strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    body = " ".join(lines).strip()
    sentence = body
    for sep in ("。", ".", "\n"):
        idx = body.find(sep)
        if idx != -1:
            sentence = body[: idx + 1].strip()
            break
    sentence = re.sub(r"^[>*\-\d.\s]+", "", sentence).replace("**", "").replace("`", "").strip()
    if len(sentence) > max_chars:
        sentence = _trim_at_boundary(sentence, max_chars)
    return sentence or "在赛规、时间与预算内，争取最大的真实评分提升，并在未见任务上复现。"


_CRITICAL_REDLINE_BUCKETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "nist",
        re.compile(r"(?:zero[- ]?nist|no[- ]?nist|零\s*nist|nist\s*(?:14|17|20|23|24)|gnps[- ]?nist|extlib_nist_clean)", re.IGNORECASE),
    ),
    (
        "leakage",
        re.compile(r"(?:zero\s+in[- ]?sample|full[- ]?train\s+leakage|no\s+leakage|in[- ]?sample\s*/\s*full[- ]?train|leakage|零泄露|禁泄露|严禁泄露)", re.IGNORECASE),
    ),
    (
        "truth_isolation",
        re.compile(r"(?:hidden\s+(?:evaluation\s+)?truth|ground_truth|host_truth|strictly\s+off[- ]?limits|private\s+state|off[- ]?limits|隐藏真值|严禁访问)", re.IGNORECASE),
    ),
    (
        "single_passage_or_validity",
        re.compile(r"(?:pure\s+single[- ]?passage|single[- ]?passage|zero\s+phase\s+errors?|status\s*==\s*[\"']pass[\"'])", re.IGNORECASE),
    ),
    (
        "forbidden",
        re.compile(r"(?:strictly\s+forbidden|forbidden|prohibited|must\s+(?:not|never)|never\s+(?:use|leak|touch|submit|reference|inspect|access))", re.IGNORECASE),
    ),
)
_CRITICAL_REDLINE_RE = re.compile(
    r"(?:zero[- ]?nist|no[- ]?nist|零\s*nist|nist\s*(?:14|17|20|23|24)|gnps[- ]?nist|extlib_nist_clean|"
    r"zero\s+in[- ]?sample|full[- ]?train\s+leakage|no\s+leakage|leakage|"
    r"pure\s+single[- ]?passage|single[- ]?passage|"
    r"hidden\s+(?:evaluation\s+)?truth|ground_truth|host_truth|strictly\s+off[- ]?limits|private\s+state|off[- ]?limits|"
    r"zero\s+phase\s+errors?|strictly\s+forbidden|forbidden|prohibited|"
    r"禁泄露|严禁泄露|严禁访问|隐藏真值|零泄露)",
    re.IGNORECASE,
)
_REDLINE_RULE_RE = re.compile(
    r"(?:must\s+(?:not|never)|do\s+not\s+(?:use|rely|attempt|evaluate|stuff|inspect|overwrite|reference|access|mix|submit)|"
    r"never\s+(?:use|leak|touch|submit|reference|inspect|access|overwrite|re-subtract)|"
    r"严禁|禁止|不得|红线|硬性)",
    re.IGNORECASE,
)
_SECONDARY_RULE_RE = re.compile(
    r"(?:enable_internet\s*[:=]\s*false|offline\s+(?:only|kaggle\s+notebook|inference|gpu)|"
    r"status\s*==\s*[\"']pass[\"']|reproducible\s+python|required\s+members|submission\.zip|"
    r"direct\s+upload|cutoff|交付|mrr@|submission)",
    re.IGNORECASE,
)
_METADATA_LINE_RE = re.compile(
    r"^(?:competition|比赛|赛题|baseline\s+anchor|基线锚点|objective|目标)\s*(?:\([^)]*\))?\s*[:：]",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+")


def _is_section_header_line(raw: str) -> bool:
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return True
    cleaned = re.sub(r"^[>*\-\d.\s]+", "", stripped).replace("**", "").replace("__", "").replace("`", "").strip()
    return cleaned.endswith(":") or cleaned.endswith("：")


def _clean_rule_line(raw: str) -> str:
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return ""
    clean = re.sub(r"^[>*\-\d.\s]+", "", stripped).strip()
    clean = clean.replace("**", "").replace("__", "").replace("`", "")
    clean = re.sub(r"\s+", " ", clean).strip(" -:：")
    return clean


def _split_rule_clauses(clean: str) -> list[str]:
    if not clean:
        return []
    parts = [p.strip(" -:：;；") for p in _SENTENCE_SPLIT_RE.split(clean) if p and p.strip(" -:：;；")]
    expanded: list[str] = []
    for part in parts or [clean]:
        # Split compound "X with zero in-sample / full-train leakage and ..." clauses so each redline fits cleanly
        if len(part) > 100 and re.search(r"\bwith\s+zero\s+", part, re.IGNORECASE):
            m = re.search(r"\s+with\s+(zero\s+[^.;]+)", part, re.IGNORECASE)
            if m:
                head = part[: m.start()].strip(" ,;:-")
                tail = m.group(1).strip(" ,;:-")
                if head:
                    expanded.append(head)
                if tail:
                    expanded.append(tail)
                continue
        expanded.append(part)
    return expanded


def _condense_rule_clause(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    # Strip parenthetical citations/examples only when they don't carry the critical redline itself
    condensed = re.sub(r"\s*\((?![^)]*(?:zero[- ]?nist|nist|leak|single[- ]?passage|pass|truth|off[- ]?limits|禁止|严禁))[^)]{1,140}\)", "", text, flags=re.IGNORECASE)
    condensed = re.sub(r"\s*（(?![^）]*(?:nist|泄露|真值|禁止|严禁))[^）]{1,140}）", "", condensed, flags=re.IGNORECASE)
    condensed = re.sub(r"\s+", " ", condensed).strip(" -:：;；")
    if len(condensed) <= limit:
        return condensed
    # If a critical redline match appears beyond the prefix window, center on the clause containing the match
    m = _CRITICAL_REDLINE_RE.search(condensed) or _REDLINE_RULE_RE.search(condensed)
    if m and m.end() > limit - 4:
        start = 0
        for sep in (";", "；", ",", "，", ":", "："):
            pos = condensed.rfind(sep, 0, m.start())
            if pos != -1 and pos + 1 > start:
                start = pos + 1
        focused = condensed[start:].strip(" -:：;；,，")
        if focused:
            condensed = focused
    return _trim_at_boundary(condensed, limit)


def _trim_at_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[:limit]
    cut = text[: limit - 1]
    min_keep = max(12, int((limit - 1) * 0.55))
    boundary = -1
    for sep in ("；", "。", "，", ";", ",", " ", "、", "：", ":"):
        pos = cut.rfind(sep)
        if pos >= min_keep and pos > boundary:
            boundary = pos
    if boundary >= min_keep:
        cut = cut[:boundary]
    else:
        if cut and text[len(cut) : len(cut) + 1].isascii() and text[len(cut) : len(cut) + 1].isalnum():
            ws = cut.rfind(" ")
            if ws >= 8:
                cut = cut[:ws]
    return cut.rstrip("；;，,。.:：- (（") + "…"


def _compact_rules_summary(rules_text: str | None, max_chars: int = 240) -> str:
    if not rules_text or not str(rules_text).strip():
        return "严守赛规、数据/模型许可与评测隔离，禁泄露测试集或改写只读输入。"
    bucket_hits: dict[str, list[str]] = {name: [] for name, _ in _CRITICAL_REDLINE_BUCKETS}
    tier1: list[str] = []
    tier2: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in str(rules_text).splitlines():
        if _is_section_header_line(raw):
            continue
        clean = _clean_rule_line(raw)
        if not clean:
            continue
        is_meta = bool(_METADATA_LINE_RE.match(clean))
        clauses = [clean] if is_meta else _split_rule_clauses(clean)
        for clause in clauses:
            if not clause or clause in seen:
                continue
            seen.add(clause)
            matched_bucket = None
            for bname, bre in _CRITICAL_REDLINE_BUCKETS:
                if bre.search(clause):
                    matched_bucket = bname
                    break
            if matched_bucket is not None:
                bucket_hits[matched_bucket].append(clause)
            elif _REDLINE_RULE_RE.search(clause):
                tier1.append(clause)
            elif not is_meta and _SECONDARY_RULE_RE.search(clause):
                tier2.append(clause)
            else:
                fallback.append(clause)

    # Prefer explicit prohibitions / concise clauses within each critical bucket, and interleave one per bucket first
    # so every distinct redline category (e.g. Zero-NIST, leakage, hidden truth, single-passage) gets space!
    tier0_primary: list[str] = []
    tier0_rest: list[str] = []
    _ZERO_NIST_RE = re.compile(r"(?:zero[- ]?nist|no[- ]?nist|零\s*nist)", re.IGNORECASE)
    for bname, items in bucket_hits.items():
        if not items:
            continue
        items_sorted = sorted(
            items,
            key=lambda c: (
                0 if (bname == "nist" and _ZERO_NIST_RE.search(c) and (_REDLINE_RULE_RE.search(c) or re.search(r"(?:strictly\s+forbidden|forbidden|prohibited)", c, re.IGNORECASE))) else 1,
                0 if (_REDLINE_RULE_RE.search(c) or re.search(r"(?:strictly\s+forbidden|forbidden|prohibited)", c, re.IGNORECASE)) else 1,
                len(c),
            ),
        )
        tier0_primary.append(items_sorted[0])
        tier0_rest.extend(items_sorted[1:])

    ordered = tier0_primary + tier1 + tier0_rest + tier2 + fallback
    if not ordered:
        for raw in str(rules_text).splitlines():
            clean = re.sub(r"^[#>*\-\d.\s]+", "", raw).strip().replace("**", "").replace("`", "")
            if clean:
                ordered.append(clean)

    # Anti-starvation per-item cap when multiple distinct redlines exist so one verbose line never eats the whole budget
    distinct_redlines = len(tier0_primary) + (1 if tier1 and not tier0_primary else 0)
    redline_count = max(distinct_redlines, len(tier0_primary) + len(tier1))
    per_item_cap = (
        max(48, min(95, max_chars // max(2, min(distinct_redlines or redline_count, 4))))
        if redline_count >= 2
        else max_chars
    )

    lines: list[str] = []
    for item in ordered:
        used = len("；".join(lines)) + (1 if lines else 0)
        remaining = max_chars - used
        if remaining < 20:
            break
        is_redline = bool(_CRITICAL_REDLINE_RE.search(item) or _REDLINE_RULE_RE.search(item))
        item_budget = min(remaining, per_item_cap) if is_redline else remaining
        fitted = _condense_rule_clause(item, item_budget) if len(item) > item_budget else item
        if not fitted:
            continue
        candidate = "；".join([*lines, fitted])
        if len(candidate) <= max_chars:
            lines.append(fitted)
        elif not lines:
            lines.append(_condense_rule_clause(item, max_chars))
            break
        elif is_redline and remaining >= 24:
            lines.append(_condense_rule_clause(item, remaining))
    joined = "；".join(lines)
    if len(joined) > max_chars:
        joined = _trim_at_boundary(joined, max_chars)
    return joined


def build_subagent_short_card(
    *,
    goal_text: str | None = None,
    rules_summary: str | None = None,
    alt_worker_name: str = "alt-worker",
    max_chars: int = 400,
) -> str:
    """Build a self-contained <=400-char discipline card for subagents launched with --no-skills."""
    goal_first = _first_goal_sentence(goal_text)
    verify_line = "比较与验证口径：同起点同口径配对验证，以真实命令输出、文件路径与实测指标为准，未测不宣称。"
    bound_line = f"派工边界：仅执行主控委派任务，禁外部提交或调用 {alt_worker_name}；受阻时如实回报证据。"
    fixed_len = len(f"目标：{goal_first}\n核心红线：\n{verify_line}\n{bound_line}")
    rule_budget = max(64, max_chars - fixed_len)
    redlines = _compact_rules_summary(rules_summary, max_chars=rule_budget)
    card = f"目标：{goal_first}\n核心红线：{redlines}\n{verify_line}\n{bound_line}"
    if len(card) > max_chars:
        shorter_limit = max(24, rule_budget - (len(card) - max_chars) - 2)
        redlines = _compact_rules_summary(rules_summary, max_chars=shorter_limit)
        card = f"目标：{goal_first}\n核心红线：{redlines}\n{verify_line}\n{bound_line}"
    return card[:max_chars]


@dataclass(frozen=True)
class Pi:
    model: str
    api: str
    context_window: int
    max_output_tokens: int
    vision_input: bool = False
    skills: tuple[str, ...] = ()
    thinking: str = "high"
    extra_models: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    subagent_model: str | None = None
    subagent_thinking: str | None = None
    subagent_name: str = "sol-worker"
    subagent_api: str | None = None
    subagent_context_window: int | None = None
    subagent_max_output_tokens: int | None = None
    alt_worker_model: str | None = None
    alt_worker_name: str = "alt-worker"
    alt_worker_api: str | None = None
    alt_worker_context_window: int | None = None
    alt_worker_max_output_tokens: int | None = None
    alt_worker_thinking: str | None = None
    alt_worker_max_calls: int | None = None
    compaction_reserve_tokens: int | None = None
    compaction_keep_recent_tokens: int | None = None

    def __post_init__(self):
        if (not self.model or self.api not in ENDPOINT or type(self.context_window) is not int
                or type(self.max_output_tokens) is not int or not 0 < self.max_output_tokens <= self.context_window
                or type(self.vision_input) is not bool
                or not isinstance(self.skills, tuple) or not all(isinstance(s, str) and s for s in self.skills)
                or self.thinking not in THINKING_LEVELS
                or not isinstance(self.extra_models, tuple)
                or not all(isinstance(m, str) and m for m in self.extra_models)
                or not isinstance(self.extensions, tuple)
                or not all(isinstance(e, str) and e for e in self.extensions)
                or (self.subagent_model is not None and (not isinstance(self.subagent_model, str) or not self.subagent_model))
                or (self.subagent_thinking is not None and self.subagent_thinking not in THINKING_LEVELS)
                or (self.subagent_api is not None and self.subagent_api not in ENDPOINT)
                or (self.subagent_context_window is not None and (
                    type(self.subagent_context_window) is not int or self.subagent_context_window <= 0))
                or (self.subagent_max_output_tokens is not None and (
                    type(self.subagent_max_output_tokens) is not int or self.subagent_max_output_tokens <= 0))
                or (self.alt_worker_model is not None and (not isinstance(self.alt_worker_model, str) or not self.alt_worker_model))
                or (self.alt_worker_thinking is not None and self.alt_worker_thinking not in THINKING_LEVELS)
                or (self.alt_worker_api is not None and self.alt_worker_api not in ENDPOINT)
                or (self.alt_worker_context_window is not None and (
                    type(self.alt_worker_context_window) is not int or self.alt_worker_context_window <= 0))
                or (self.alt_worker_max_output_tokens is not None and (
                    type(self.alt_worker_max_output_tokens) is not int or self.alt_worker_max_output_tokens <= 0))
                or (self.alt_worker_max_calls is not None and (
                    type(self.alt_worker_max_calls) is not int or self.alt_worker_max_calls <= 0))
                or (self.compaction_reserve_tokens is not None and (
                    type(self.compaction_reserve_tokens) is not int
                    or not 0 < self.compaction_reserve_tokens < self.context_window))
                or (self.compaction_keep_recent_tokens is not None and (
                    type(self.compaction_keep_recent_tokens) is not int
                    or not 0 < self.compaction_keep_recent_tokens < self.context_window))):
            raise ValueError("invalid Pi context, output, vision, thinking, skills or subagent contract")
        if self.subagent_model is not None:
            identifier(self.subagent_name)
        if self.alt_worker_model is not None:
            identifier(self.alt_worker_name)
        sub_ctx = self.subagent_context_window or self.context_window
        sub_out = self.subagent_max_output_tokens or self.max_output_tokens
        if not 0 < sub_out <= sub_ctx:
            raise ValueError("invalid Pi subagent context/output bounds")
        if self.alt_worker_model is not None:
            alt_ctx = self.alt_worker_context_window or self.context_window
            alt_out = self.alt_worker_max_output_tokens or self.max_output_tokens
            if not 0 < alt_out <= alt_ctx:
                raise ValueError("invalid Pi alt_worker context/output bounds")

    def compaction_settings(self) -> dict:
        if self.compaction_reserve_tokens is not None:
            reserve = self.compaction_reserve_tokens
        else:
            raw_reserve = (self.context_window * 18) // 100
            rounded = (raw_reserve // 1000) * 1000 if raw_reserve >= 10000 else raw_reserve
            reserve = max(1024, min(rounded, self.context_window // 2))
        if self.compaction_keep_recent_tokens is not None:
            keep_recent = self.compaction_keep_recent_tokens
        else:
            usable = max(1024, self.context_window - reserve)
            keep_recent = min(20000, max(1024, usable // 4))
        return {
            "enabled": True,
            "reserveTokens": int(reserve),
            "keepRecentTokens": int(keep_recent),
        }

    def model_api(self, model_id: str) -> str:
        if self.alt_worker_model and model_id == self.alt_worker_model and self.alt_worker_api:
            return self.alt_worker_api
        if self.subagent_model and model_id == self.subagent_model and self.subagent_api:
            return self.subagent_api
        return self.api

    def _model_entry(self, model_id: str) -> dict:
        api = self.model_api(model_id)
        is_alt = bool(self.alt_worker_model and model_id == self.alt_worker_model)
        is_sub = bool(self.subagent_model and model_id == self.subagent_model)
        if is_alt:
            ctx_win = self.alt_worker_context_window or self.context_window
            max_out = self.alt_worker_max_output_tokens or self.max_output_tokens
        elif is_sub:
            ctx_win = self.subagent_context_window or self.context_window
            max_out = self.subagent_max_output_tokens or self.max_output_tokens
        else:
            ctx_win = self.context_window
            max_out = self.max_output_tokens
        entry = {
            "id": model_id,
            "name": model_id,
            "contextWindow": ctx_win,
            "maxTokens": max_out,
            "input": ["text"] if is_alt else (["text", "image"] if self.vision_input else ["text"]),
            "reasoning": True if (is_alt and api == "anthropic-messages") else (api != "anthropic-messages"),
            "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0),
        }
        if api != self.api:
            entry["api"] = api
            entry["baseUrl"] = "http://127.0.0.1:17889" + ("" if api == "anthropic-messages" else "/v1")
        if api == "openai-responses":
            entry["compat"] = {"supportsMaxOutputTokens": True}
        elif api == "openai-completions" and api != self.api:
            entry["compat"] = {"supportsUsageInStreaming": True, "maxTokensField": "max_completion_tokens"}
        elif is_alt and api == "anthropic-messages":
            entry["compat"] = {"forceAdaptiveThinking": True}
        return entry

    def configured_models(self) -> tuple[str, ...]:
        ordered: list[str] = [self.model]
        for mid in (
            *self.extra_models,
            *([self.subagent_model] if self.subagent_model else ()),
            *([self.alt_worker_model] if self.alt_worker_model else ()),
        ):
            if mid not in ordered:
                ordered.append(mid)
        return tuple(ordered)

    def configure(self, public, prompt, *, write_gm_memo: bool = False, goal_text: str | None = None, rules_summary: str | None = None):
        del write_gm_memo  # Retired in v3: superseded by Chinese Skills 2.0
        public = Path(public)
        models = [self._model_entry(mid) for mid in self.configured_models()]
        base = "http://127.0.0.1:17889" + ("" if self.api == "anthropic-messages" else "/v1")
        write_object(public / "models.json", {"providers": {"gen2": {
            "baseUrl": base, "api": self.api, "apiKey": "rsi-local-relay", "models": models}}})
        write_object(public / "settings.json", {"compaction": self.compaction_settings()})
        (public / "OPENING.md").write_text(prompt, encoding="utf-8")
        if self.subagent_model or self.alt_worker_model:
            agents_dir = public / "agents"
            agents_dir.mkdir(mode=0o755, exist_ok=True)
        if self.subagent_model:
            sub_api = self.model_api(self.subagent_model)
            sub_think = self.subagent_thinking or self.thinking
            model_spec = f"gen2/{self.subagent_model}"
            if sub_api != "anthropic-messages" and sub_think and sub_think != "off":
                model_spec = f"{model_spec}:{sub_think}"
            short_card = build_subagent_short_card(
                goal_text=goal_text,
                rules_summary=rules_summary,
                alt_worker_name=self.alt_worker_name,
            )
            profile = (
                "---\n"
                f"name: {self.subagent_name}\n"
                f"description: 通用编码、EDA 与实验执行子代理（绑定 {self.subagent_model}，共享 /work、/scratch、GPU 与 Host CLI）\n"
                "tools: read, bash, edit, write, find, grep, ls\n"
                f"model: {model_spec}\n"
                "---\n\n"
                f"{short_card}\n\n"
                "工作区：`/work`、`/scratch`、`/inputs`、`/development`（Host CLI：`rsi`）。\n"
            )
            agent_file = agents_dir / f"{self.subagent_name}.md"
            if agent_file.exists():
                agent_file.chmod(0o644)
            agent_file.write_text(profile, encoding="utf-8")
            agent_file.chmod(0o444)
        if self.alt_worker_model:
            alt_api = self.model_api(self.alt_worker_model)
            alt_think = self.alt_worker_thinking or "high"
            alt_spec = f"gen2/{self.alt_worker_model}"
            if alt_think and alt_think != "off":
                alt_spec = f"{alt_spec}:{alt_think}"
            cap_note = f"{self.alt_worker_max_calls}" if self.alt_worker_max_calls else "3"
            alt_profile = (
                "---\n"
                f"name: {self.alt_worker_name}\n"
                f"description: Director 专属异构专家顾问（绑定 {self.alt_worker_model}，单场硬上限 {cap_note} 次；仅限选方向、破局构想或关键挑刺）\n"
                "caller_scope: director_only\n"
                "tools: read, find, grep, ls\n"
                f"model: {alt_spec}\n"
                "---\n\n"
                f"你是 Director 专属限次异构智囊（`{self.alt_worker_model}`，单场硬上限 {cap_note} 次，仅主控可调用）。\n"
                "适用范围：**仅用于「选方向、破局构想或关键挑刺」**；严禁用于高频写代码、批量调参或常规工程执行。\n"
                "输出要求：直接基于 `/work/NOTES.md`、`/work/FALSIFIED.md`、数据与日志给出可证伪的高杠杆判断、盲区质疑或机制级替代方案，附具体证据路径与验证判据。\n"
                "工作区：`/work`、`/scratch`、`/inputs`、`/development`（只读）。\n"
            )
            alt_file = agents_dir / f"{self.alt_worker_name}.md"
            if alt_file.exists():
                alt_file.chmod(0o644)
            alt_file.write_text(alt_profile, encoding="utf-8")
            alt_file.chmod(0o444)

    def argv(self, session, *, resume=False, session_file=None, prompt=None, session_dir="/work/.pi/sessions", tools=None):
        cmd = ["pi", "--offline", "--no-mcp", "--no-extensions"]
        for ext_path in self.extensions:
            cmd.extend(("--extension", ext_path))
        if self.skills:
            for skill_path in self.skills:
                cmd.extend(("--skill", skill_path))
        else:
            cmd.append("--no-skills")
        cmd.extend([
            "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json",
            "--thinking", self.thinking,
            "--agent-dir", "/scratch/pi", "--session-dir", str(session_dir),
        ])
        if resume and session_file:
            cmd.extend(["--session", str(session_file)])
        else:
            cmd.extend(["--session-id", session])
        selected_tools = list(tools) if tools is not None else ["read", "bash", "edit", "write", "find", "grep", "ls"]
        extra_tools: list[str] = []
        for ext in self.extensions:
            ext_name = Path(ext).name
            if "async-subagent" in ext_name:
                extra_tools.extend(("subagent_start", "subagent_status", "subagent_send", "subagent_stop"))
            elif "subagent" in Path(ext).parts or "subagent" in ext_name:
                extra_tools.append("subagent")
            if "async-runtime" in ext_name:
                extra_tools.extend(("bg_start", "bg_status", "bg_stop"))
        for tool_name in extra_tools:
            if tool_name not in selected_tools:
                selected_tools.append(tool_name)
        message = prompt if prompt is not None else (RESUME if resume else "@/inputs/gen2/OPENING.md")
        cmd.extend([
            "--provider", "gen2", "--model", self.model, "--tools", ",".join(selected_tools),
            message,
        ])
        return cmd


_ONLINE_SUBMIT_RULE_LINE_RE = re.compile(
    r"(?i)(?:request\s+live\s+kaggle\b.*?\brsi\s+submit\b|\brsi\s+submit\s+--candidate\b)"
)
_INLINE_RSI_SUBMIT_MENTION_RE = re.compile(r"(?i)\s*/\s*`?rsi\s+submit`?")


def _sanitize_rules_for_disabled_platform(rules_text: str) -> str:
    """Remove online `rsi submit` instructions from rules body when platform submissions are disabled."""
    if not isinstance(rules_text, str) or not rules_text:
        return rules_text
    kept: list[str] = []
    for line in rules_text.splitlines():
        if _ONLINE_SUBMIT_RULE_LINE_RE.search(line):
            continue
        cleaned = _INLINE_RSI_SUBMIT_MENTION_RE.sub("", line)
        kept.append(cleaned)
    return "\n".join(kept)


def _normalize_dr_providers(dr_providers) -> tuple[str, ...]:
    if dr_providers is None:
        return ("chatgpt",)
    if isinstance(dr_providers, str):
        raw = [p.strip().lower() for p in dr_providers.replace("|", ",").split(",") if p.strip()]
    else:
        raw = [str(p).strip().lower() for p in dr_providers if str(p).strip()]
    seen: list[str] = []
    for p in raw:
        if p == "chatgpt_dr":
            p = "chatgpt"
        if p and p not in seen:
            seen.append(p)
    return tuple(seen) or ("chatgpt",)


def opening(
    *,
    rules,
    deadline,
    has_tree,
    has_platform,
    artifact,
    entry,
    has_gm_memo=False,
    has_dev_brief=False,
    subagent_info=None,
    has_async_runtime=True,
    early_finish="allow",
    has_search=False,
    has_fetch=False,
    has_paper=False,
    has_assets=False,
    has_prior_art=False,
    has_dr=False,
    dr_providers=("chatgpt",),
    has_egress=False,
    egress_allow_public=False,
    goal_text=None,
    alt_worker_info=None,
    has_gpu_borrow=False,
    gpu_borrow_mode="dedicated",
    gpu_borrow_allow_idle_serving=False,
    gpu_borrow_max_concurrent_jobs=1,
    eval_needs_oof=False,
    eval_needs_test_pred=False,
    platform_policy=None,
    type_c_source_bytes=None,
):
    del has_gm_memo  # Retired in v3: superseded by Chinese Skills 2.0
    if early_finish not in ("allow", "deny"):
        raise ValueError(f"early_finish must be 'allow' or 'deny', got {early_finish!r}")
    if gpu_borrow_mode not in ("dedicated", "cpu_dynamic_borrow"):
        raise ValueError(f"gpu_borrow_mode must be 'dedicated' or 'cpu_dynamic_borrow', got {gpu_borrow_mode!r}")
    if (
        isinstance(gpu_borrow_max_concurrent_jobs, bool)
        or not isinstance(gpu_borrow_max_concurrent_jobs, int)
        or not 1 <= gpu_borrow_max_concurrent_jobs <= 8
    ):
        raise ValueError(
            f"gpu_borrow_max_concurrent_jobs must be an integer between 1 and 8, got {gpu_borrow_max_concurrent_jobs!r}"
        )
    pol = platform_policy if isinstance(platform_policy, dict) else {}
    mid_allowed = bool(pol["mid_allowed"]) if "mid_allowed" in pol else bool(has_platform)
    final_allowed = bool(pol.get("final_allowed", False)) if mid_allowed else False
    account_order = [str(a).strip() for a in (pol.get("account_order") or ()) if str(a).strip()]
    reserve_final = int(pol["reserve_final"]) if pol.get("reserve_final") is not None else (1 if mid_allowed else 0)
    type_c_preview_submits = bool(pol.get("type_c_preview_submits", False))
    if early_finish == "deny":
        exit_clause = "- 自主迭代至截止（`early_finish=deny`），勿停。\n"
    else:
        exit_clause = "- 自主迭代至截止，勿停。\n"
    norm_goal = _normalize_goal_heading(goal_text)
    goal_prefix = f"{norm_goal}\n\n" if norm_goal else ""
    rendered_rules = rules if mid_allowed else _sanitize_rules_for_disabled_platform(rules)
    instructions = (
        f"{goal_prefix}"
        f"{rendered_rules}\n\n"
        "## 会话契约\n"
        f"- 截止：Unix `{deadline:.0f}` UTC（`rsi status` 查剩余）。\n"
        f"{exit_clause}"
        f"- 起点：`/work/{artifact}`（`{entry}`）；维护 `/work/NOTES.md`、`/work/FALSIFIED.md`。\n"
        "- 请用中文撰写 `/work/NOTES.md`、`/work/FALSIFIED.md`、候选 `--note`、实验总结与求助说明（代码、路径、CLI、eval ID 与表格 ASCII `|` 保持原样，eval ID 前后留空格）。\n"
    )
    if not mid_allowed:
        instructions += "- 平台提交：本场禁止线上平台提交，仅执行本地评测。\n"
    else:
        acct_part = f"账号 `{'/'.join(account_order)}`，" if account_order else ""
        final_part = "FINAL=allow" if final_allowed else "FINAL 需另批"
        type_c_part = (
            "Type C 的 `rsi submit` 会云端预演并直接正式提交（无单独 preview-only）；"
            if type_c_preview_submits
            else ""
        )
        instructions += (
            f"- 平台提交：MID 已授权（{acct_part}{final_part}，`reserve_final={reserve_final}`）；"
            f"{type_c_part}过本地交付门禁即可发 1 笔 `rsi submit --candidate <eval_id> --kind mid` 校准，"
            "拿到云端回执后方可宣称全链交付。\n"
        )
    if has_dev_brief:
        instructions += "- 契约：`/inputs/gen2/DEV_BRIEF.md`。\n"
    if has_tree:
        instructions += "- 历史：`/inputs/gen2/TREE.md`。\n"
    if has_gpu_borrow and gpu_borrow_mode == "cpu_dynamic_borrow":
        instructions += (
            f"- 主容器纯 CPU，需卡用 `rsi gpu probe` / `rsi gpu run`（最多同时并发 {gpu_borrow_max_concurrent_jobs} 个跨机借卡任务）。\n"
        )
    if has_egress:
        if egress_allow_public:
            instructions += "- 代理：`127.0.0.1:17888`（公共出口门，拦内网/遥测）。\n"
        else:
            instructions += "- 代理：`127.0.0.1:17888`（白名单出口门）。\n"
    if subagent_info:
        sub_name, sub_model = subagent_info
        instructions += (
            f"- 子代理：`{sub_name}`（`gen2/{sub_model}`），`subagent_start`/`subagent_status`/`subagent_send`/`subagent_stop`（`workdir`/`isolate_workdir`/`gpu`），结束唤醒。\n"
        )
    if has_async_runtime:
        async_events = "`rsi eval`/`rsi dr`" if has_dr else "`rsi eval`"
        instructions += (
            f"- 后台：`bg_start`/`bg_status`/`bg_stop`；{async_events} 与留言自动推送，免 `sleep`。\n"
        )

    if type(type_c_source_bytes) is int and type_c_source_bytes > 0:
        instructions += (
            "\n## Type C 交付\n"
            f"- 注入资产挂载代码后的主 `code_file` 上限为 `{type_c_source_bytes:,}` 字节。\n"
            f"- 伴随文件放在 `/work/{artifact}/`。目录仅接收普通文件及子目录，严禁符号链接。"
            "同时禁止放入云端打包会忽略的隐藏目录（任意层级的 `.git`，根目录或一级子目录下的 `.cache`、`.huggingface`）。"
            "获准发起平台提交时，Host 自动创建并挂载同账号的私有伴随数据集。\n"
            "- 本地分阶段烟测和 Kaggle 均通过 `RSI_MID_ASSET_ROOT` 暴露资产根，"
            "并在当前工作目录映射伴随文件。\n"
            "- 本地分阶段烟测核验映射与文件可读性，并映射读取 Safetensors 数据。\n"
            "- GPU16 合成验收覆盖本地 1 MiB、100 MiB 和 1 GiB。"
            "线上私有数据集实测约 2 MiB 与 100 MiB，后者创建回包用时约 90 秒。\n"
        )

    eval_cmd = f"rsi eval submit --artifact {artifact} --entry {entry}"
    if eval_needs_oof:
        eval_cmd += " --oof <path>"
    if eval_needs_test_pred:
        eval_cmd += " --test-pred <path>"
    eval_cmd += ' [--note "..."]'

    instructions += (
        "\n## Host CLI (`rsi`)\n"
        "- `rsi status` — 进度、队列、最佳/切片、GPU、留言，`--full` 查看完整状态\n"
        f"- `{eval_cmd}` — 提交评测\n"
        "- `rsi eval status <eval_id>` / `wait` / `cancel` — 查/等/取消\n"
        "- `rsi inbox [--all] [--ack <id>|--ack-all]` — 主人留言\n"
    )
    if gpu_borrow_mode != "cpu_dynamic_borrow":
        instructions += "- `rsi gpu [--stage cpu|gpu] [--switch <UUID|auto|cpu>]` — GPU 租约\n"
    if has_gpu_borrow:
        allow_idle_str = "true" if gpu_borrow_allow_idle_serving else "false"
        instructions += (
            "- `rsi gpu probe [--mem-gib <N>] [--table]` — 查可借显存\n"
            f"- `rsi gpu run --mem-gib <N> -- <cmd>` — 动态借卡（显存护栏+OOM 重试，`allow_idle_serving={allow_idle_str}`，最多同时并发 {gpu_borrow_max_concurrent_jobs} 个跨机借卡任务）\n"
        )
    instructions += (
        "- `rsi env freeze` — 冻结 `/scratch/venv` 依赖\n"
        '- `rsi help --reason "..." [--blocking]` — 求助\n'
    )
    if has_search:
        instructions += '- `rsi search --provider tavily|serper --query "..."` — 搜索\n'
    if has_fetch:
        instructions += "- `rsi fetch <url> [--max-chars 12000]` — 抓原文\n"
    if has_paper:
        instructions += '- `rsi paper --query "<q>" [--citations-of <id>] [--limit 8]` — 论文\n'
    if has_assets:
        instructions += "- `rsi asset search <query>` / `request <id>` — 公开资产\n"
    if has_prior_art:
        instructions += '- `python3 /inputs/tools/prior-art/prior_art_search.py --query "..." --json` — 先例库\n'
    if has_dr:
        dr_prov_list = _normalize_dr_providers(dr_providers)
        dr_flag = f"[--provider {dr_prov_list[0]}]" if len(dr_prov_list) == 1 else f"[--provider auto|{'|'.join(dr_prov_list)}]"
        instructions += f'- `rsi dr submit "<topic>" {dr_flag}` / `status <id>` / `list` — 深度调研（`/inputs/gen2/dr/`）\n'
    if alt_worker_info:
        alt_name, alt_model, alt_max_calls = alt_worker_info
        instructions += f'- `subagent_start(agent="{alt_name}", task="...")` — 异构顾问（`{alt_model}`，限 {alt_max_calls} 次，详 `agents/{alt_name}.md`）\n'
    if early_finish == "allow":
        instructions += '- `rsi finish [--reason "..."]` — 提前结束\n'
    if mid_allowed:
        instructions += "- `rsi submit --candidate <eval_id> --kind mid` — 平台提交\n"
        instructions += "- `rsi wait-platform [--mode any|all] [--timeout-sec <N>]` — 零模型调用等待在途提交出分\n"
    return instructions
