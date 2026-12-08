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
RESUME = ("Continue the unfinished work in this saved session. Read /work/NOTES.md and use the existing "
          "evaluation receipts and checkpoints.")

GM_MEMO_TEXT = """# Research Discipline Memo (Read-Only Reference)

Concise empirical practices from competitive ML and multi-competition reviews:

1. **Diagnose before editing**: Inspect the data contract, baseline residuals, and slice error breakdown (`by_corridor` / `by_regime` or domain groups) to identify the largest denominator error before proposing changes.
2. **Mechanism over micro-tuning**: Prioritize genuinely distinct mechanisms (new spatio-temporal features, loss/target formulation, GPU-trained neural models or heterogeneous model families such as LightGBM / MLP / Conv / U-Net, domain physics/structure) over 3+ consecutive narrow hyperparameter tweaks of the same model.
3. **Respect runtime & inference cost**: Keep inference fast and within delivery/judge runtime constraints; verify what libraries and hardware the isolated judge actually supports before training or exporting weights.
4. **Metric-aligned post-processing & low-correlation diversity**: Before the research deadline, consider combining genuinely different model families (not near-duplicate seeds/hyperparams) and metric-aligned post-processing/calibration, verified strictly on the same validation split without leakage.
"""

DEFAULT_GOAL_TEXT = (
    "# GOAL\n\n"
    "在赛规、时间与预算内，争取最大的真实评分提升，并在未见任务上复现。"
    "始终保留已验证最佳版本的交付产物与复验方法。冷启动时尽早验证最简保底。"
    "研究路线由你决定，可重建、嫁接或引入获准的新模型与依赖。接近上限时，可靠的小幅收益也值得保留。"
    "你负责核查数据来源、代码与模型许可、评测隔离、提交授权和交付形式，宿主检查只作最后保障。\n"
)


def _first_goal_sentence(goal_text: str | None) -> str:
    raw = (goal_text or DEFAULT_GOAL_TEXT).strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    body = " ".join(lines).strip()
    for sep in ("。", ".", "\n"):
        idx = body.find(sep)
        if idx != -1:
            return body[: idx + 1].strip()
    return body[:80].strip() or "在赛规、时间与预算内，争取最大的真实评分提升，并在未见任务上复现。"


_REDLINE_RULE_RE = re.compile(
    r"(?:zero\s+nist|strictly\s+forbidden|forbidden|prohibited|must\s+not|do\s+not\s+use|"
    r"严禁|禁止|不得|红线|硬性)",
    re.IGNORECASE,
)
_SECONDARY_RULE_RE = re.compile(
    r"(?:enable_internet\s*[:=]\s*false|offline\s+only|deadline|cutoff|交付|mrr@|submission)",
    re.IGNORECASE,
)


def _clean_rule_line(raw: str) -> str:
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return ""
    clean = re.sub(r"^[>*\-\d.\s]+", "", stripped).strip()
    clean = clean.replace("**", "").replace("__", "").replace("`", "")
    clean = re.sub(r"\s+", " ", clean).strip(" -:：")
    return clean


def _compact_rules_summary(rules_text: str | None, max_chars: int = 96) -> str:
    if not rules_text or not str(rules_text).strip():
        return "严守赛规、数据/模型许可与评测隔离，禁泄露测试集或改写只读输入。"
    tier1: list[str] = []
    tier2: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()
    for raw in str(rules_text).splitlines():
        clean = _clean_rule_line(raw)
        if not clean or clean in seen:
            continue
        seen.add(clean)
        if _REDLINE_RULE_RE.search(clean):
            tier1.append(clean)
        elif _SECONDARY_RULE_RE.search(clean):
            tier2.append(clean)
        else:
            fallback.append(clean)
    ordered = tier1 + tier2 + fallback
    if not ordered:
        # Fallback if rules file consisted solely of headings
        for raw in str(rules_text).splitlines():
            clean = re.sub(r"^[#>*\-\d.\s]+", "", raw).strip().replace("**", "").replace("`", "")
            if clean:
                ordered.append(clean)
    lines: list[str] = []
    for item in ordered:
        candidate = "；".join([*lines, item])
        if not lines:
            lines.append(item)
            if len(item) >= max_chars:
                break
        elif len(candidate) <= max_chars:
            lines.append(item)
        else:
            remaining = max_chars - len("；".join(lines)) - 1
            if remaining >= 24 and _REDLINE_RULE_RE.search(item):
                lines.append(item[: remaining - 1].rstrip("；;，, ") + "…")
            break
    joined = "；".join(lines)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip("；;，, ") + "…"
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
    redlines = _compact_rules_summary(rules_summary, max_chars=96)
    card = (
        f"目标：{goal_first}\n"
        f"核心红线：{redlines}\n"
        "比较与验证口径：在同一起点与同等评测口径下配对验证，改动必须附真实命令输出、精确文件路径与实测指标，未实测不得宣称。\n"
        f"派工边界：仅完成主控委派子任务，严禁自行调用外部提交或递归调用 {alt_worker_name}；受阻时如实回报证据与边界。"
    )
    if len(card) > max_chars:
        overflow = len(card) - max_chars
        shorter_limit = max(24, len(redlines) - overflow - 4)
        redlines = _compact_rules_summary(rules_summary, max_chars=shorter_limit)
        card = (
            f"目标：{goal_first}\n"
            f"核心红线：{redlines}\n"
            "比较与验证口径：同起点同口径配对验证，以真实命令输出、文件路径与实测指标为准，未测不宣称。\n"
            f"派工边界：仅执行主控委派任务，禁外部提交或调用 {alt_worker_name}；受阻时回报证据。"
        )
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

    def configure(self, public, prompt, *, write_gm_memo: bool = True, goal_text: str | None = None, rules_summary: str | None = None):
        public = Path(public)
        models = [self._model_entry(mid) for mid in self.configured_models()]
        base = "http://127.0.0.1:17889" + ("" if self.api == "anthropic-messages" else "/v1")
        write_object(public / "models.json", {"providers": {"gen2": {
            "baseUrl": base, "api": self.api, "apiKey": "rsi-local-relay", "models": models}}})
        write_object(public / "settings.json", {"compaction": self.compaction_settings()})
        (public / "OPENING.md").write_text(prompt, encoding="utf-8")
        if write_gm_memo:
            memo_path = public / "GM_MEMO.md"
            if memo_path.exists():
                memo_path.chmod(0o644)
            memo_path.write_text(GM_MEMO_TEXT, encoding="utf-8")
            memo_path.chmod(0o444)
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
                f"description: General-purpose coding, EDA, and experiment worker pinned to {self.subagent_model} "
                "sharing /work, /scratch, GPU, and Host CLI\n"
                "tools: read, bash, edit, write, find, grep, ls\n"
                f"model: {model_spec}\n"
                "---\n\n"
                f"{short_card}\n\n"
                "Workspace: `/work`, `/scratch`, `/inputs`, `/development` (Host CLI: `rsi`).\n"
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
                f"description: Director-only heterogeneous expert advisor pinned to {self.alt_worker_model} "
                f"(strict cap {cap_note} calls/run; direction selection, breakthrough ideation, or critical critique ONLY)\n"
                "caller_scope: director_only\n"
                "tools: read, find, grep, ls\n"
                f"model: {alt_spec}\n"
                "---\n\n"
                f"你是 Director 专属限次异构智囊（`{self.alt_worker_model}`，单场硬上限 {cap_note} 次，仅主控可调用）。\n"
                "适用范围：**仅用于「选方向、破局构想或关键挑刺」**；严禁用于高频写代码、批量调参或常规工程执行。\n"
                "输出要求：直接基于 `/work/NOTES.md`、`/work/FALSIFIED.md`、数据与日志给出可证伪的高杠杆判断、盲区质疑或机制级替代方案，附具体证据路径与验证判据。\n"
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
    has_egress=False,
    egress_allow_public=False,
    goal_text=None,
    alt_worker_info=None,
    has_gpu_borrow=False,
    gpu_borrow_mode="dedicated",
    gpu_borrow_allow_idle_serving=False,
):
    if early_finish not in ("allow", "deny"):
        raise ValueError(f"early_finish must be 'allow' or 'deny', got {early_finish!r}")
    if gpu_borrow_mode not in ("dedicated", "cpu_dynamic_borrow"):
        raise ValueError(f"gpu_borrow_mode must be 'dedicated' or 'cpu_dynamic_borrow', got {gpu_borrow_mode!r}")
    if early_finish == "deny":
        exit_clause = (
            "- You are running autonomously in a headless session until the research deadline. Early exit is disabled "
            "for this run (`early_finish=deny`); `rsi finish` is ignored and will not end the session — termination "
            "is governed strictly by the research deadline, model budget exhaustion, or hard infrastructure faults. "
            "Do not stop to send a conversational progress reply after one step.\n"
        )
    else:
        exit_clause = (
            "- You are running autonomously in a headless session until the research deadline. Do not stop to send a "
            "conversational progress reply after one step — keep using tools to iterate until the deadline "
            "(`rsi finish` is only for terminating early when explicitly warranted by the run contract).\n"
        )
    goal_prefix = f"{goal_text.strip()}\n\n" if (isinstance(goal_text, str) and goal_text.strip()) else ""
    instructions = (
        f"{goal_prefix}"
        f"{rules}\n\n"
        "## Autonomous Session Contract\n"
        f"- Research stops at Unix time {deadline:.0f} UTC (`rsi status` reports exact remaining seconds).\n"
        f"{exit_clause}"
        "- **Submission quota and research time are independent resources**: External submission slots (such as MID "
        "submission quota) and the remaining research time window are separate budgets. Having no new candidate "
        "currently worth spending a submission slot does NOT mean you should stop researching. Unused research time "
        "cannot be banked or recovered — preserve your best verified candidate and use the remaining window to carry "
        "a falsifiable structural or architectural hypothesis through to full verifiable evaluation; whenever "
        "recording a negative result, document its coverage scope and verification boundary.\n"
        "- **Concurrency slots & local 429 handling**: When launching parallel subagents, avoid exceeding available "
        "concurrency slots in a single wave (keep concurrent gateway subagents at `<= 6` arms to reserve headroom "
        "for the main controller and retries). If a subagent dies early with zero tool calls due to local "
        "`429 budget_in_flight`, that is an infrastructure concurrency rejection — NOT a scientific negative result; "
        "wait for slots to free, perform a bounded re-dispatch, and separate infrastructure 429 failures from true "
        "negative results in `/work/NOTES.md`.\n"
        f"- Editable start point: `/work/{artifact}` (entry: `{entry}`).\n"
        "- Maintain `/work/NOTES.md` with hypotheses, measured outcomes, candidate IDs, failure causes, and current best checkpoint; record falsified hypotheses in `/work/FALSIFIED.md` (preserved across context compaction).\n"
    )
    if has_gm_memo:
        instructions += "- Read `/inputs/gen2/GM_MEMO.md` for general research methodology notes.\n"
    if has_dev_brief:
        instructions += "- Read `/inputs/gen2/DEV_BRIEF.md` for the public development data contract and baseline slice error profile.\n"
    if has_tree:
        instructions += "- Read `/inputs/gen2/TREE.md` for prior results.\n"
    if has_gpu_borrow and gpu_borrow_mode == "cpu_dynamic_borrow":
        instructions += (
            "- Main container starts CPU-only (no exclusive whole-GPU lease held). "
            "When GPU compute is needed, query cross-host availability with `rsi gpu probe` and run GPU jobs via `rsi gpu run`.\n"
        )
    if has_egress:
        if egress_allow_public:
            instructions += (
                "- Container outbound proxy is enabled via the Host public egress gate "
                "(`HTTP_PROXY`/`HTTPS_PROXY` via `127.0.0.1:17888`; private/LAN/loopback IPs and telemetry blocklist remain fail-closed).\n"
            )
        else:
            instructions += (
                "- Container outbound proxy is enabled via the Host allowlisted egress gate "
                "(`HTTP_PROXY`/`HTTPS_PROXY` via `127.0.0.1:17888`; private/non-allowlisted destinations are refused).\n"
            )
    if subagent_info:
        sub_name, sub_model = subagent_info
        instructions += (
            f"- Non-blocking subagent tools (`subagent_start`, `subagent_status`, `subagent_send`, `subagent_stop`) "
            f"are available with preconfigured worker `{sub_name}` (`gen2/{sub_model}`): starts return immediately, "
            "wake you automatically on finish, and support optional `workdir` / `isolate_workdir` and `gpu` pinning.\n"
        )
    if alt_worker_info:
        alt_name, alt_model, alt_max_calls = alt_worker_info
        instructions += (
            f"- Director-only heterogeneous advisor `{alt_name}` (`gen2/{alt_model}`, hard limit `{alt_max_calls}` calls/run) "
            f"is available via `subagent_start(agent=\"{alt_name}\", ...)` strictly for direction selection, "
            "breakthrough ideation, or critical critique (never frequent coding/tuning; subagents cannot invoke it).\n"
        )
    if has_async_runtime:
        async_events = "`rsi eval` / `rsi dr` completions" if has_dr else "`rsi eval` completions"
        instructions += (
            "- Non-blocking background shell tools (`bg_start`, `bg_status`, `bg_stop`) return immediately and wake you "
            f"automatically on exit; {async_events} and live owner notes are also pushed automatically "
            "(no `sleep` polling required).\n"
        )
    instructions += (
        "\n## Host CLI (`rsi`) Quick Reference\n"
        "- `rsi status` — run phase, remaining time, eval queue, best dev/proxy score & worst slices, GPU lease, unread owner notes\n"
        f"- `rsi eval submit --artifact {artifact} --entry {entry} [--oof <path>] [--test-pred <path>] [--note \"...\"]` "
        "— freeze and asynchronously evaluate a candidate\n"
        "- `rsi eval status <eval_id>` — inspect dev/proxy score, worst slices, delivery probe receipt, failure reason (if any), and timing/VRAM telemetry\n"
        "- `rsi eval wait <eval_id>` — wait for an eval to finish (if a bash call times out before eval finishes, poll with `rsi eval status <eval_id>`)\n"
        "- `rsi eval cancel <eval_id>` — cancel a queued or running evaluation\n"
        "- `rsi inbox [--all] [--ack <note_id> | --ack-all]` — read/acknowledge owner notes (`/inputs/gen2/inbox/INBOX.md`)\n"
        "- `rsi gpu [--stage cpu|gpu] [--switch <UUID|auto|cpu>]` — check/update GPU lease or mark CPU-only stage\n"
        "- `rsi env freeze` — freeze extra packages installed in `/scratch/venv` to `/work/.gen2/extra-requirements.txt`\n"
        "- `rsi help --reason \"...\" [--blocking]` — send a help request to Host/owner (use only when genuinely blocked)\n"
    )
    if has_gpu_borrow:
        allow_idle_str = "true" if gpu_borrow_allow_idle_serving else "false"
        instructions += (
            "- `rsi gpu probe [--mem-gib <N>] [--table]` — query cross-host borrowable GPU VRAM table across the 4-host 80 GiB pool "
            "using unified wide-tier priority: Tier 1 `empty` (0 procs, used <2 GiB, util <5%, 2 GiB reserve, 0 overhead) -> "
            "Tier 2 `self_shared` (all procs owned by `zengzhitao`, util <65%, <=3 procs, >=12 GiB free on >=40 GiB / >=8 GiB on <40 GiB, >=4 GiB + 1.5 GiB buffer) -> "
            "Tier 3 `other_shared` (other/unknown owner incl. idle serving & low-util cards, same util/proc/free guardrails, >=6 GiB + 1.5 GiB buffer; never touch others' processes/containers); "
            "hard-rejects bad cards, exclusive leases, `orphan_vram` (0 procs & used >=2 GiB), `high_util` (>=65%), `crowded_processes` (>=4 procs), and `below_share_free_floor`\n"
            "- `rsi gpu run --mem-gib <N> [--allow-idle-serving|--no-allow-idle-serving] [--allow-self-share|--no-allow-self-share] [--allow-other-share|--no-allow-other-share] [--max-gb <M>] -- <cmd>` "
            "(also accepts `--need-gb <N>`) — cross-host dynamic GPU borrow with native `PYTORCH_ALLOC_CONF` "
            "`per_process_memory_fraction` VRAM cap (scope: single-process PyTorch allocator) and automatic OOM failover; "
            f"run default `allow_idle_serving={allow_idle_str}` (true enables wide-tier Tier 2+3 sharing under all guardrails; false restricts to Tier 1 empty cards)\n"
        )
    if has_search:
        instructions += "- `rsi search --provider tavily|serper --query \"...\"` — host-mediated web search (L1 research)\n"
    if has_fetch:
        instructions += "- `rsi fetch <url> [--max-chars 12000]` — host-mediated read-only primary-source fetcher (web page / arXiv PDF / GitHub raw / HF card / license)\n"
    if has_paper:
        instructions += "- `rsi paper --query \"<q>\" [--citations-of <id>] [--limit 8]` — host-mediated arXiv + OpenAlex paper & citation search\n"
    if has_assets:
        instructions += "- `rsi asset search <query>` / `rsi asset request <asset_id>` — search & mount approved public open weights/datasets\n"
    if has_prior_art:
        instructions += "- `python3 /inputs/tools/prior-art/prior_art_search.py --query \"...\" --json` — offline 71+724 precedent corpus search (read-only)\n"
    if has_dr:
        instructions += (
            "- `rsi dr submit \"<topic>\" [--provider auto|chatgpt|gemini|both]` / `rsi dr status <job_id>` / `rsi dr list` "
            "— asynchronous Deep Research (L3 research; outputs in `/inputs/gen2/dr/`)\n"
        )
    if alt_worker_info:
        alt_name, alt_model, alt_max_calls = alt_worker_info
        instructions += (
            f"- `subagent_start(agent=\"{alt_name}\", task=\"...\")` — Director-only heterogeneous advisor (`{alt_model}`, max {alt_max_calls}/run; direction/breakthrough/critique only)\n"
        )
    if early_finish == "allow":
        instructions += "- `rsi finish [--reason \"...\"]` — end this autonomous session before the deadline (only when `early_finish=allow`)\n"
    if has_platform:
        instructions += "- `rsi submit --candidate <eval_id> --kind mid` — request asynchronous platform feedback\n"
    return instructions
