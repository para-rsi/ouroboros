"""Native Pi 1.10.0 configuration shared by the Docker box and Host relay."""
from dataclasses import make_dataclass
from hashlib import sha256
from pathlib import Path
import re
from ._host import write_object
from .boundary import DISK4, PI
from .quota_routing import allowed_reasoning_efforts, enforces_reasoning_effort
from .deep_research import DR_PROVIDERS, LIVE_DEFAULT_DR_PROVIDER

ENDPOINT = {"anthropic-messages": "/v1/messages", "openai-responses": "/v1/responses", "openai-completions": "/v1/chat/completions"}
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
PI_EXTENSIONS_DIR = Path(__file__).resolve().parent / "pi_extensions"
ASYNC_SUBAGENT_EXTENSION, ASYNC_RUNTIME_EXTENSION = str(PI_EXTENSIONS_DIR / "async-subagent.ts"), str(PI_EXTENSIONS_DIR / "async-runtime.ts")
OUTPUT_TRUNCATION_EXTENSION, HEADLESS_COMPACTION_EXTENSION = str(PI_EXTENSIONS_DIR / "output-truncation.ts"), str(PI_EXTENSIONS_DIR / "headless-compaction.ts")
LEGACY_SUBAGENT_EXTENSION, SUBAGENT_EXTENSION = str(PI / "curated-extensions/subagent/index.ts"), ASYNC_SUBAGENT_EXTENSION
DEFAULT_RUNTIME_EXTENSIONS = (ASYNC_RUNTIME_EXTENSION, OUTPUT_TRUNCATION_EXTENSION, HEADLESS_COMPACTION_EXTENSION)
VISION_MODEL_RE = re.compile(r"(?:^|[/:\-_])(?:gpt-4o|gpt-4\.1|gpt-4\.5|gpt-5|gpt-6|o1|o3|o4|claude|gemini|qwen\d*(?:\.\d+)?-vl|pixtral|llava|glm-4v|kimi-k2\.5|vision)(?:$|[^a-z0-9]|[0-9.\-_])", re.IGNORECASE)
RESUME = "Continue from workspace state. Check `rsi status` and `NOTES.md` before acting."
DEFAULT_GOAL_TEXT = "Maximize the frozen task metric while ensuring every candidate passes delivery verification."
def is_vision_capable_model(model_id: str | None) -> bool:
    return isinstance(model_id, str) and bool(model_id.strip()) and bool(VISION_MODEL_RE.search(model_id.strip()))
def pi_extensions_sha256(extension_paths=(), *, staged_dir: Path | None = None) -> dict[str, str]:
    out = {}
    for ext in (tuple(extension_paths) if extension_paths else DEFAULT_RUNTIME_EXTENSIONS):
        p = Path(ext)
        p = (Path(staged_dir) / p.name) if (not p.is_file() and staged_dir is not None) else p
        if p.is_file():
            out[p.name] = sha256(p.read_bytes()).hexdigest()
    return out
def build_subagent_short_card(*, goal_text: str | None = None, alt_worker_name: str | None = None, max_chars: int = 400) -> str:
    alt = f" (alt worker: `{alt_worker_name}`)" if alt_worker_name else ""
    return f"Async subagents active{alt}. Goal: {(goal_text or DEFAULT_GOAL_TEXT).strip()}"[:max_chars]
def opening(*, rules="", deadline=0, has_tree=False, has_platform=False, artifact="", entry="", has_prior_notes=False, has_gm_memo=False, has_dev_brief=False, subagent_info=None, has_async_runtime=True, early_finish="allow", has_search=False, has_fetch=False, has_paper=False, has_assets=False, automatic_assets=False, has_prior_art=False, has_dr=False, dr_providers=DR_PROVIDERS, dr_default_provider=LIVE_DEFAULT_DR_PROVIDER, dr_allow_follow_up=True, remote_assets=False, has_batch_llm=False, has_egress=False, egress_allow_public=False, goal_text=None, alt_worker_info=None, has_advisor=False, has_gpu_borrow=False, gpu_borrow_mode="dedicated", gpu_borrow_allow_idle_serving=False, gpu_borrow_max_concurrent_jobs=1, eval_needs_oof=False, eval_needs_test_pred=False, platform_policy=None, type_c_source_bytes=None, started_at=None) -> str:
    asset_hint = '`rsi asset search "<kw>" [--remote hf]` / `rsi asset request <short_name> --source hf:<org>/<repo>` (published live to `/assets/<slot>`, no restart)' if remote_assets else '`rsi asset search "<kw>"` / `rsi asset request <id>`'
    tools = [h for on, h in ((has_search, "`rsi search --provider tavily|serper|github --query <q>`"), (has_fetch, "`rsi fetch <url>`"), (has_paper, "`rsi paper --query <q>`"), (has_dr, "`rsi dr submit <topic>`"), (has_prior_art, "`prior_art_search.py`"), (has_egress, "egress proxy `http://127.0.0.1:17888`"), (has_assets, asset_hint), (has_batch_llm, "batch_llm"), (has_advisor, "`rsi advisor consult <prompt> [--model gemini-4-neon|claude-opus-5-5|claude-fable-5-2|kimi-k3.1-pro]`"), (has_gpu_borrow, "`rsi gpu`"), (has_platform, "`rsi submit`")) if on]
    alt_n = alt_worker_info[0] if isinstance(alt_worker_info, (tuple, list)) and alt_worker_info else None
    alt_line = [f"Alt worker `subagent_start(agent=\"{alt_worker_info[0]}\", ...)` ({alt_worker_info[1]}, max {alt_worker_info[2]} calls)"] if isinstance(alt_worker_info, (tuple, list)) and len(alt_worker_info) >= 3 else []
    parts = [re.sub(r"^# GOAL\b", "# 目标", str(goal_text or DEFAULT_GOAL_TEXT).strip()), *([str(rules).strip()] if rules else []), f"Artifact: {artifact} | Entry: {entry} | Deadline epoch: {deadline} | early_finish={early_finish}", *([f"Enabled host tools: {', '.join(tools)}"] if tools else []), *alt_line, *([build_subagent_short_card(goal_text=goal_text, alt_worker_name=alt_n)] if subagent_info else []), *(["Read `/inputs/gen2/DEV_BRIEF.md` before planning."] if has_dev_brief else []), *(["Read `/inputs/gen2/prior-notes` for read-only prior notes."] if has_prior_notes else [])]
    return "\n\n".join(parts)
_PiBase = make_dataclass("_PiBase", [("model", str), ("api", str, "openai-responses"), ("context_window", int, 200_000), ("max_output_tokens", int, 16_384), ("vision_input", bool, False), ("skills", tuple, ()), ("thinking", str, "high"), ("extra_models", tuple, ()), ("extensions", tuple, DEFAULT_RUNTIME_EXTENSIONS), ("subagent_model", str | None, None), ("subagent_thinking", str | None, None), ("subagent_name", str, "sol-worker"), ("subagent_api", str | None, None), ("subagent_context_window", int | None, None), ("subagent_max_output_tokens", int | None, None), ("alt_worker_model", str | None, None), ("alt_worker_name", str, "alt-worker"), ("alt_worker_api", str | None, None), ("alt_worker_context_window", int | None, None), ("alt_worker_max_output_tokens", int | None, None), ("alt_worker_thinking", str | None, None), ("alt_worker_max_calls", int | None, None), ("compaction_reserve_tokens", int | None, None), ("compaction_keep_recent_tokens", int | None, None), ("context", dict | None, None), ("provider", str, "gen2"), ("relay_url", str, "http://127.0.0.1:17889"), ("prompt", str, DEFAULT_GOAL_TEXT), ("binary", str, "pi"), ("session_dir", str, "/work/.pi/sessions")], frozen=True)
class Pi(_PiBase):
    def __post_init__(self):
        if self.api not in ENDPOINT or self.thinking not in THINKING_LEVELS or self.context_window <= 0 or self.max_output_tokens <= 0:
            raise ValueError(f"invalid Pi config: api={self.api!r} thinking={self.thinking!r}")
    def model_api(self, model_id: str | None = None) -> str:
        return self.subagent_api if (model_id == self.subagent_model and self.subagent_api) else (self.alt_worker_api if (model_id == self.alt_worker_model and self.alt_worker_api) else self.api)
    def compaction_settings(self) -> dict:
        return {"enabled": True, "reserveTokens": int(self.compaction_reserve_tokens or 24_000), "keepRecentTokens": int(self.compaction_keep_recent_tokens or 12_000)}
    def configured_models(self) -> list[str]:
        return list(dict.fromkeys(m for m in (self.model, self.subagent_model, self.alt_worker_model, *self.extra_models) if m))
    def configure(self, public: Path, prompt: str | None = None, *, write_gm_memo: bool = False, goal_text: str | None = None, relay_url: str | None = None) -> Path:
        base = Path(public)
        base.mkdir(parents=True, exist_ok=True)
        url = lambda api: (relay_url or self.relay_url).rstrip("/") + ("" if api == "anthropic-messages" else "/v1")
        models = []
        for m in self.configured_models():
            api, alt = self.model_api(m), m == self.alt_worker_model
            role = "alt_worker" if alt else "subagent" if m == self.subagent_model else None
            limit = lambda key: getattr(self, f"{role}_{key}", None) or getattr(self, key)
            entry = dict(id=m, name=m, api=api, baseUrl=url(api), contextWindow=limit("context_window"), maxTokens=limit("max_output_tokens"),
                         input=["text", "image"] if self.vision_input and not alt else ["text"], reasoning=alt or api != "anthropic-messages", cost=dict(input=0, output=0, cacheRead=0, cacheWrite=0))
            if api == "openai-responses":
                entry["compat"] = {"supportsMaxOutputTokens": True}
            elif api == "openai-completions" and api != self.api:
                entry["compat"] = {"supportsUsageInStreaming": True, "maxTokensField": "max_completion_tokens"}
            if enforces_reasoning_effort(m):
                allowed = allowed_reasoning_efforts(m)
                entry["thinkingLevelMap"] = {level: level if level in allowed else None for level in THINKING_LEVELS}
            models.append(entry)
        write_object(base / "models.json", {"providers": {self.provider: {"baseUrl": url(self.api), "api": self.api, "apiKey": "rsi-local-relay", "models": models}}}, mode=0o644)
        write_object(base / "settings.json", {"defaultProvider": self.provider, "defaultModel": self.model, "defaultThinkingLevel": self.thinking, "compaction": self.compaction_settings()}, mode=0o644)
        (base / "OPENING.md").write_text(str(self.prompt if prompt is None else prompt), encoding="utf-8")
        if profiles := self.render_agent_profiles(goal_text=goal_text):
            adir = base / "agents"
            adir.mkdir(mode=0o755, exist_ok=True)
            for fname, body in profiles.items():
                t = adir / fname
                if t.exists():
                    t.chmod(0o644)
                t.write_text(body, encoding="utf-8")
                t.chmod(0o444)
        return base
    def render_agent_profiles(self, agents_dir: Path | None = None, *, goal_text: str | None = None) -> dict[str, str]:
        card = build_subagent_short_card(goal_text=goal_text, alt_worker_name=self.alt_worker_name)
        spec = lambda m, t: f"{self.provider}/{m}" + (f":{t}" if t and t != "off" and self.model_api(m) != "anthropic-messages" else "")
        profiles = {f"{n}.md": f"---\nname: {n}\ndescription: {n} research worker\nmodel: {spec(m, (self.subagent_thinking or self.thinking) if m == self.subagent_model else self.alt_worker_thinking)}\ntools: {t}\n---\n{card}\n" for n, m, t in ((self.subagent_name, self.subagent_model, "read, bash, edit, write, grep, ls"), (self.alt_worker_name, self.alt_worker_model, "read, grep, ls")) if m}
        if agents_dir is not None:
            Path(agents_dir).mkdir(parents=True, exist_ok=True)
            for fname, body in profiles.items():
                (Path(agents_dir) / fname).write_text(body, encoding="utf-8")
        return profiles
    def argv(self, session, *, resume=False, session_file=None, prompt=None, session_dir="/work/.pi/sessions", tools=None):
        cmd = [self.binary] if self.context is None else [str(DISK4 / "runtimes/node-v24.21.0/bin/node"), "/inputs/pi-extensions/director.mjs"]
        cmd.extend(["--offline", "--no-mcp", "--no-extensions"])
        selected = list(tools) if tools is not None else ["read", "bash", "edit", "write", "grep", "ls"]
        for ext in self.extensions:
            cmd.extend(["--extension", str(ext)])
            if "async-subagent" in Path(ext).name:
                selected.extend(["subagent_start", "subagent_status", "subagent_send", "subagent_stop"])
            elif "subagent" in str(ext):
                selected.append("subagent")
            if "async-runtime" in Path(ext).name:
                selected.extend(["bg_start", "bg_status", "bg_stop"])
        cmd.extend([v for skill in self.skills for v in ("--skill", str(skill))] or ["--no-skills"])
        cmd.extend(["--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json", "--thinking", self.thinking, "--agent-dir", "/scratch/pi", "--session-dir", str(session_dir)])
        cmd.extend(["--session", str(session_file)] if resume and session_file else ["--session-id", str(session)])
        return [*cmd, "--provider", self.provider, "--model", self.model, "--tools", ",".join(dict.fromkeys(selected)), prompt if prompt is not None else RESUME if resume else "@/inputs/gen2/OPENING.md"]
    command = argv
