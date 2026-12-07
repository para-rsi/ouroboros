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
                or (self.compaction_reserve_tokens is not None and (
                    type(self.compaction_reserve_tokens) is not int
                    or not 0 < self.compaction_reserve_tokens < self.context_window))
                or (self.compaction_keep_recent_tokens is not None and (
                    type(self.compaction_keep_recent_tokens) is not int
                    or not 0 < self.compaction_keep_recent_tokens < self.context_window))):
            raise ValueError("invalid Pi context, output, vision, thinking, skills or subagent contract")
        if self.subagent_model is not None:
            identifier(self.subagent_name)
        sub_ctx = self.subagent_context_window or self.context_window
        sub_out = self.subagent_max_output_tokens or self.max_output_tokens
        if not 0 < sub_out <= sub_ctx:
            raise ValueError("invalid Pi subagent context/output bounds")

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
        if self.subagent_model and model_id == self.subagent_model and self.subagent_api:
            return self.subagent_api
        return self.api

    def _model_entry(self, model_id: str) -> dict:
        api = self.model_api(model_id)
        is_sub = bool(self.subagent_model and model_id == self.subagent_model)
        ctx_win = self.subagent_context_window if (is_sub and self.subagent_context_window) else self.context_window
        max_out = self.subagent_max_output_tokens if (is_sub and self.subagent_max_output_tokens) else self.max_output_tokens
        entry = {
            "id": model_id,
            "name": model_id,
            "contextWindow": ctx_win,
            "maxTokens": max_out,
            "input": ["text", "image"] if self.vision_input else ["text"],
            "reasoning": api != "anthropic-messages",
            "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0),
        }
        if api != self.api:
            entry["api"] = api
            entry["baseUrl"] = "http://127.0.0.1:17889" + ("" if api == "anthropic-messages" else "/v1")
        if api == "openai-responses":
            entry["compat"] = {"supportsMaxOutputTokens": True}
        elif api == "openai-completions" and api != self.api:
            entry["compat"] = {"supportsUsageInStreaming": True, "maxTokensField": "max_completion_tokens"}
        return entry

    def configured_models(self) -> tuple[str, ...]:
        ordered: list[str] = [self.model]
        for mid in (*self.extra_models, *([self.subagent_model] if self.subagent_model else ())):
            if mid not in ordered:
                ordered.append(mid)
        return tuple(ordered)

    def configure(self, public, prompt, *, write_gm_memo: bool = True):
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
        if self.subagent_model:
            agents_dir = public / "agents"
            agents_dir.mkdir(mode=0o755, exist_ok=True)
            sub_api = self.model_api(self.subagent_model)
            sub_think = self.subagent_thinking or self.thinking
            model_spec = f"gen2/{self.subagent_model}"
            if sub_api != "anthropic-messages" and sub_think and sub_think != "off":
                model_spec = f"{model_spec}:{sub_think}"
            profile = (
                "---\n"
                f"name: {self.subagent_name}\n"
                f"description: General-purpose coding, EDA, and experiment worker pinned to {self.subagent_model} "
                "sharing /work, /scratch, GPU, and Host CLI\n"
                "tools: read, bash, edit, write, find, grep, ls\n"
                f"model: {model_spec}\n"
                "---\n\n"
                "You are a focused research engineering worker operating inside the same container workspace "
                "(`/work`, `/scratch`, `/inputs`, `/development`) with access to the same GPU and Host CLI (`rsi`).\n\n"
                "Work autonomously to complete the delegated task. Verify your changes or measurements with real "
                "command outputs, and report exact file paths, commands run, and measured numbers concisely.\n"
            )
            agent_file = agents_dir / f"{self.subagent_name}.md"
            if agent_file.exists():
                agent_file.chmod(0o644)
            agent_file.write_text(profile, encoding="utf-8")
            agent_file.chmod(0o444)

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
):
    if early_finish not in ("allow", "deny"):
        raise ValueError(f"early_finish must be 'allow' or 'deny', got {early_finish!r}")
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
    instructions = (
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
        "- Maintain `/work/NOTES.md` with hypotheses, measured outcomes, candidate IDs, failure causes, and current best checkpoint.\n"
    )
    if has_gm_memo:
        instructions += "- Read `/inputs/gen2/GM_MEMO.md` for general research methodology notes.\n"
    if has_dev_brief:
        instructions += "- Read `/inputs/gen2/DEV_BRIEF.md` for the public development data contract and baseline slice error profile.\n"
    if has_tree:
        instructions += "- Read `/inputs/gen2/TREE.md` for prior results.\n"
    if subagent_info:
        sub_name, sub_model = subagent_info
        instructions += (
            f"- Non-blocking subagent tools (`subagent_start`, `subagent_status`, `subagent_send`, `subagent_stop`) "
            f"are available with preconfigured worker `{sub_name}` (`gen2/{sub_model}`): starts return immediately, "
            "wake you automatically on finish, and support optional `workdir` / `isolate_workdir` and `gpu` pinning.\n"
        )
    if has_async_runtime:
        instructions += (
            "- Non-blocking background shell tools (`bg_start`, `bg_status`, `bg_stop`) return immediately and wake you "
            "automatically on exit; `rsi eval` / `rsi dr` completions and live owner notes are also pushed automatically "
            "(no `sleep` polling required).\n"
        )
    instructions += (
        "\n## Host CLI (`rsi`) Quick Reference\n"
        "- `rsi status` — run phase, remaining time, eval queue, best dev score, GPU lease, unread owner notes\n"
        f"- `rsi eval submit --artifact {artifact} --entry {entry} [--oof <path>] [--test-pred <path>] [--note \"...\"]` "
        "— freeze and asynchronously evaluate a candidate\n"
        "- `rsi eval status <eval_id>` — inspect score, delivery probe receipt, failure reason (if any), and timing/VRAM/slice telemetry\n"
        "- `rsi eval wait <eval_id>` — wait for an eval to finish (if a bash call times out before eval finishes, poll with `rsi eval status <eval_id>`)\n"
        "- `rsi eval cancel <eval_id>` — cancel a queued or running evaluation\n"
        "- `rsi inbox [--all] [--ack <note_id> | --ack-all]` — read/acknowledge owner notes (`/inputs/gen2/inbox/INBOX.md`)\n"
        "- `rsi gpu [--stage cpu|gpu] [--switch <UUID|auto|cpu>]` — check/update GPU lease or mark CPU-only stage\n"
        "- `rsi env freeze` — freeze extra packages installed in `/scratch/venv` to `/work/.gen2/extra-requirements.txt`\n"
        "- `rsi help --reason \"...\" [--blocking]` — send a help request to Host/owner (use only when genuinely blocked)\n"
    )
    if early_finish == "allow":
        instructions += "- `rsi finish [--reason \"...\"]` — end this autonomous session before the deadline (only when `early_finish=allow`)\n"
    if has_platform:
        instructions += "- `rsi submit --candidate <eval_id> --kind mid` — request asynchronous platform feedback\n"
    return instructions
