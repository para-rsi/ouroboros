"""Native Pi 1.8.0 configuration shared by the Docker box and Host relay."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import time

from ._host import identifier, write_object

from .boundary import PI
from .deep_research import DR_PROVIDERS, LIVE_DEFAULT_DR_PROVIDER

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


def _first_goal_sentence(goal_text: str | None) -> str:
    default = DEFAULT_GOAL_TEXT.split("\n\n", 1)[1].split("。", 1)[0] + "。"
    lines = (line.strip() for line in (goal_text or "").splitlines())
    body = " ".join(line for line in lines if line and not line.startswith("#"))
    sentence = re.split(r"(?<=[。！？])|(?<=[.!?])\s+", body, maxsplit=1)[0]
    sentence = re.sub(r"^[>*\-\d.\s]+", "", sentence).replace("**", "").replace("`", "").strip()
    if not sentence or len(sentence) > 72 or _PRIVATE_OR_TRUNCATED_GOAL_RE.search(sentence):
        return default
    return sentence if sentence.endswith(("。", "！", "？", ".", "!", "?")) else sentence + "。"


_PRIVATE_OR_TRUNCATED_GOAL_RE = re.compile(r"zhitaoz|kaggle-pool|/home/|/mnt/|\.local/state|…|\.\.\.", re.IGNORECASE)
_WORKER_ISOLATION_RULE = "隔离：禁止探查或泄露隐藏真值、宿主私有路径、账号标识及凭据。保留只读输入。"
_WORKER_REDLINES = (
    (r"zero[- ]?nist|no[- ]?nist|零\s*nist|gnps[- ]nist", "谱库（Zero NIST）：禁止使用 NIST 或其衍生谱图、标签及权重。"),
    (r"single[- ](?:doc|passage)|\bper_row\b|纯单篇", "单篇评测：逐篇独立推理，禁止跨样本耦合。"),
    (r"leakage|零泄[露漏]|\boot\b|禁止.*盲测", "评测隔离：禁止在评测样本上训练、拟合校准或选择阈值。"),
    (r"zero\s+phase\s+errors?|status\s*==\s*[\"']pass[\"']", "量子交付：三条赛道均须通过验证（PASS），相位误差为零。"),
    (r"enable_internet\s*[:=]\s*false|offline|离线", "离线交付：竞赛产物须在离线环境运行。"),
)


def _compact_rules_summary(rules_text: str | None, max_chars: int = 240) -> str:
    """Select complete, predefined redlines without quoting task text."""
    rules = [_WORKER_ISOLATION_RULE]
    rules.extend(summary for pattern, summary in _WORKER_REDLINES if re.search(pattern, rules_text or "", re.IGNORECASE))
    lines = []
    for rule in rules:
        bullet = f"- {rule}"
        length = len(bullet) + (1 if lines else 0)
        if length <= max_chars:
            max_chars -= length
            lines.append(bullet)
    return "\n".join(lines)


def build_subagent_short_card(
    *,
    goal_text: str | None = None,
    rules_summary: str | None = None,
    alt_worker_name: str = "alt-worker",
    max_chars: int = 400,
) -> str:
    """Build a self-contained discipline card for subagents launched with --no-skills."""
    goal = f"目标：{_first_goal_sentence(goal_text)}"
    checks = "验证：同起点同口径配对验证，用真实命令输出、文件路径与实测指标说明结果。"
    scope = f"派工：仅执行主控委派。禁止线上提交与调用 {alt_worker_name}。受阻时回报证据。"
    rules_ref = "完整规则见 `/inputs/gen2/OPENING.md`。"
    fixed = f"{goal}\n核心红线：\n{checks}\n{scope}\n{rules_ref}"
    redlines = _compact_rules_summary(rules_summary, max_chars=max_chars - len(fixed) - 1)
    if redlines:
        return f"{goal}\n核心红线：\n{redlines}\n{checks}\n{scope}\n{rules_ref}"
    return rules_ref if len(rules_ref) <= max_chars else ""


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
    context: dict | None = None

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
            "enabled": (self.context or {}).get("auto_compact", True),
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
        profiles = self.render_agent_profiles(goal_text=goal_text, rules_summary=rules_summary)
        if profiles:
            agents_dir = public / "agents"
            agents_dir.mkdir(mode=0o755, exist_ok=True)
            for filename, profile in profiles.items():
                target = agents_dir / filename
                if target.exists():
                    target.chmod(0o644)
                target.write_text(profile, encoding="utf-8")
                target.chmod(0o444)

    def render_agent_profiles(self, *, goal_text: str | None = None, rules_summary: str | None = None) -> dict[str, str]:
        profiles = {}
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
            profiles[f"{self.subagent_name}.md"] = (
                "---\n"
                f"name: {self.subagent_name}\n"
                f"description: 通用编码、EDA 与实验执行子代理（绑定 {self.subagent_model}，共享 /work、/scratch、GPU 与 Host CLI）\n"
                "tools: read, bash, edit, write, find, grep, ls\n"
                f"model: {model_spec}\n"
                "---\n\n"
                f"{short_card}\n\n"
                "工作区：`/work`、`/scratch`、`/inputs`、`/development`（Host CLI：`rsi`）。\n"
            )
        if self.alt_worker_model:
            alt_think = self.alt_worker_thinking or "high"
            alt_spec = f"gen2/{self.alt_worker_model}"
            if alt_think and alt_think != "off":
                alt_spec = f"{alt_spec}:{alt_think}"
            cap_note = f"{self.alt_worker_max_calls}" if self.alt_worker_max_calls else "3"
            profiles[f"{self.alt_worker_name}.md"] = (
                "---\n"
                f"name: {self.alt_worker_name}\n"
                f"description: Director 专属异构专家顾问（绑定 {self.alt_worker_model}，单场硬上限 {cap_note} 次；仅限选方向、破局构想或关键挑刺）\n"
                "caller_scope: director_only\n"
                "tools: read, find, grep, ls\n"
                f"model: {alt_spec}\n"
                "---\n\n"
                f"你是 Director 专属限次异构智囊（`{self.alt_worker_model}`，单场硬上限 {cap_note} 次，仅主控可调用）。\n"
                "适用范围：**仅用于「选方向、破局构想或关键挑刺」**；严禁用于高频写代码、批量调参或常规工程执行。\n"
                "默认基于 `/work/NOTES.md`、`/work/FALSIFIED.md`、数据与日志给出可证伪的高杠杆判断、盲区质疑或机制级替代方案。"
                "若主控明确发起盲问，则仅基于题面、数据与评测口径独立推导，不依赖现役方案。"
                "请附具体证据路径与验证判据。\n"
                "工作区：`/work`、`/scratch`、`/inputs`、`/development`（只读）。\n"
            )
        return profiles

    def argv(self, session, *, resume=False, session_file=None, prompt=None, session_dir="/work/.pi/sessions", tools=None):
        cmd = (["pi"] if self.context is None else
               [str(PI.parent / "node-v24.21.0/bin/node"), "/inputs/pi-extensions/director.mjs"])
        cmd.extend(["--offline", "--no-mcp", "--no-extensions"])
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


def opening(
    *,
    rules,
    deadline,
    has_tree,
    has_platform,
    artifact,
    entry,
    has_prior_notes: bool = False,
    has_gm_memo=False,
    has_dev_brief=False,
    subagent_info=None,
    has_async_runtime=True,
    early_finish="allow",
    has_search=False,
    has_fetch=False,
    has_paper=False,
    has_assets=False,
    automatic_assets=False,
    has_prior_art=False,
    has_dr=False,
    dr_providers=DR_PROVIDERS,
    dr_default_provider=LIVE_DEFAULT_DR_PROVIDER,
    dr_allow_follow_up=True,
    remote_assets=False,
    has_batch_llm=False,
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
    started_at=None,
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
    dr_prov_list = tuple(provider for provider in DR_PROVIDERS if has_dr and provider in dr_providers)
    research_channels = [f"`{p}`" for p in dr_prov_list if p.endswith("_dr")]
    blind_channels = [f"`{p}`" for p in dr_prov_list if not p.endswith("_dr")]
    blind_flags = [f"`--provider {p}`" for p in ("chatgpt_pro", "gemini_chat") if p in dr_prov_list]
    if norm_goal:
        routes = []
        if has_search or has_egress or research_channels:
            routes.append("联网检索")
        if has_assets or automatic_assets:
            routes.append("`rsi asset request`")
        blind = blind_flags.copy()
        if alt_worker_info:
            blind.append(f"`{alt_worker_info[0]}`")
        if blind:
            routes.append(f"零上下文盲问（{' / '.join(blind)}）")
        switch_route = f"，主动用{'、'.join(routes)}切换机制。" if routes else "，主动切换机制。"
        norm_goal += f"\n\n围绕旧起点连续多轮无净增时，停止微调{switch_route}\n"
        if subagent_info:
            norm_goal += "需摆脱旧代码包袱时，可用 `subagent_start(isolate_workdir=true)` 在干净目录做一次不依赖旧起点的独立原型验证。\n"
    goal_prefix = f"{norm_goal.rstrip()}\n\n" if norm_goal else ""
    rendered_rules = rules if mid_allowed else _sanitize_rules_for_disabled_platform(rules)
    seconds = max(0, round(deadline - (time.time() if started_at is None else started_at)))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    duration = f"{minutes} 分 {seconds} 秒"
    if hours:
        duration = f"{hours} 小时 {duration}"
    deadline_epoch = round(deadline)
    deadline_utc = datetime.fromtimestamp(deadline_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    instructions = (
        f"{goal_prefix}"
        f"{rendered_rules}\n\n"
        "## 会话契约\n"
        f"- 研究截止于 {deadline_utc}（研究时长 {duration}，Unix `{deadline_epoch}`，剩余时间见 `rsi status`）。\n"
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
        instructions += "- 历史：`/inputs/gen2/TREE.md`"
        if has_prior_notes:
            instructions += "、`/inputs/gen2/prior-notes/`（TREE.md 引用的只读去敏笔记与证伪原文锚点）"
        instructions += "。\n"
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
    if automatic_assets:
        instructions += (
            "- `rsi asset search <query>` 后可用 `rsi asset request <id> --source <固定版本 URL> "
            "[--kaggle-ref <版本引用>]`。收到 `ready` 后可直接读回执里的只读路径，当前容器无需重启。"
            "缺证可补来源后重试，或用非阻塞 help。\n"
            "- Type C 请在 `kernel-metadata.json` 的 `rsi_asset_ids` 声明推理使用的原件。"
            "原生引用写入相应 sources 并从 `/kaggle/input` 读取，Companion 原件位于 "
            "`RSI_MID_ASSET_ROOT/<槽名>`。交付代码避免写死研究用的 `/assets/…` 路径。"
            "`local_only` 原件仅供本轮研究。\n"
        )
        if remote_assets:
            instructions += (
                "- 本机未缓存的公开 HF 固定版本可直接申领："
                "`rsi asset request <自定义短名> --source https://huggingface.co/<org>/<repo>/tree/<40位commit>`。"
                "Host 核验后交付 `/assets/<slot>`，无需重启。\n"
            )
    elif has_assets:
        instructions += "- `rsi asset search <query>` / `request <id>` — 公开资产\n"
    if has_prior_art:
        instructions += '- `python3 /inputs/tools/prior-art/prior_art_search.py --query "..." --json` — 先例库\n'
    if dr_prov_list:
        flags = f"[--provider auto|{'|'.join(dr_prov_list)}]"
        default_text = f"。默认 `{dr_default_provider}`" if len(dr_prov_list) > 1 else ""
        instructions += f'- `rsi dr submit "<topic>" {flags}` / `status <id>` / `list`{default_text}\n'
        if research_channels:
            instructions += f"  - {' / '.join(research_channels)} 联网深度调研。\n"
        if blind_channels:
            instructions += (f"  - {' / '.join(blind_channels)} 零上下文纯长思考盲问。"
                             "破平台期仅附题面、数据与评测口径，勿附旧方案。\n")
        if dr_allow_follow_up:
            instructions += (
                "  - `--keep-open` 留会话；`status` 取 URL，同通道用 `--conversation-url` 追问；"
                "`rsi dr finish <id或URL>` 收尾免计次。\n"
            )
    if has_batch_llm:
        instructions += (
            "- `rsi batch-llm status` / `rsi batch-llm run --input <jsonl> --output <jsonl>`"
            " — 批量合成或打标，输入每行包含 `prompt`，文件置于 `/work`。\n"
        )
    if alt_worker_info:
        alt_name, alt_model, alt_max_calls = alt_worker_info
        instructions += f'- `subagent_start(agent="{alt_name}", task="...")` — 异构顾问（`{alt_model}`，限 {alt_max_calls} 次，详 `agents/{alt_name}.md`）\n'
    if early_finish == "allow":
        instructions += '- `rsi finish [--reason "..."]` — 提前结束\n'
    if mid_allowed:
        instructions += "- `rsi submit --candidate <eval_id> --kind mid` — 平台提交\n"
        instructions += "- `rsi wait-platform [--mode any|all] [--timeout-sec <N>]` — 零模型调用等待在途提交出分\n"
    return instructions
