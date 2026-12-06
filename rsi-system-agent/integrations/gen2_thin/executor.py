"""Native Pi 1.8.0 configuration shared by the Docker box and Host relay."""

from dataclasses import dataclass

from integrations.gen2_ops._host import write_object

ENDPOINT = {"anthropic-messages": "/v1/messages", "openai-responses": "/v1/responses",
            "openai-completions": "/v1/chat/completions"}
RESUME = ("Continue the unfinished work in this saved session. Read /work/NOTES.md and use the existing "
          "evaluation receipts and checkpoints.")


@dataclass(frozen=True)
class Pi:
    model: str
    api: str
    context_window: int
    max_output_tokens: int
    vision_input: bool = False
    skills: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.model or self.api not in ENDPOINT or type(self.context_window) is not int
                or type(self.max_output_tokens) is not int or not 0 < self.max_output_tokens <= self.context_window
                or type(self.vision_input) is not bool
                or not isinstance(self.skills, tuple) or not all(isinstance(s, str) and s for s in self.skills)):
            raise ValueError("invalid Pi context, output, vision or skills contract")

    def configure(self, public, prompt):
        model = {"id": self.model, "name": self.model, "contextWindow": self.context_window,
                 "maxTokens": self.max_output_tokens, "input": ["text", "image"] if self.vision_input else ["text"],
                 "reasoning": self.api != "anthropic-messages",
                 "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0)}
        if self.api == "openai-responses":
            model["compat"] = {"supportsMaxOutputTokens": True}
        base = "http://127.0.0.1:17889" + ("" if self.api == "anthropic-messages" else "/v1")
        write_object(public / "models.json", {"providers": {"gen2": {
            "baseUrl": base, "api": self.api, "apiKey": "rsi-local-relay", "models": [model]}}})
        (public / "OPENING.md").write_text(prompt, encoding="utf-8")

    def argv(self, session, *, resume=False, session_file=None, prompt=None):
        cmd = ["pi", "--offline", "--no-mcp", "--no-extensions"]
        if self.skills:
            for skill_path in self.skills:
                cmd.extend(("--skill", skill_path))
        else:
            cmd.append("--no-skills")
        cmd.extend([
            "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json",
            "--agent-dir", "/scratch/pi", "--session-dir", "/work/.pi/sessions",
        ])
        if resume and session_file:
            cmd.extend(["--session", str(session_file)])
        else:
            cmd.extend(["--session-id", session])
        message = prompt if prompt is not None else (RESUME if resume else "@/inputs/gen2/OPENING.md")
        cmd.extend([
            "--provider", "gen2", "--model", self.model, "--tools", "read,bash,edit,write,find,grep,ls",
            message,
        ])
        return cmd


def opening(*, rules, deadline, has_tree, has_platform, artifact, entry):
    instructions = (
        f"{rules}\n\n"
        "## Autonomous Session Contract\n"
        f"- Research stops at Unix time {deadline:.0f} UTC (`rsi status` reports exact remaining seconds).\n"
        "- You are running autonomously in a headless session until the research deadline. Do not stop to send a "
        "conversational progress reply after one step — keep using tools to iterate until the deadline, or explicitly "
        "run `rsi finish --reason \"...\"` if you intentionally want to end the run early.\n"
        f"- Editable start point: `/work/{artifact}` (entry: `{entry}`).\n"
        "- Maintain `/work/NOTES.md` with hypotheses, measured outcomes, candidate IDs, failure causes, and current best checkpoint.\n"
    )
    if has_tree:
        instructions += "- Read `/inputs/gen2/TREE.md` for prior results.\n"
    instructions += (
        "\n## Host CLI (`rsi`) Quick Reference\n"
        "- `rsi status` — run phase, remaining time, eval queue, best dev score, GPU lease, unread owner notes\n"
        f"- `rsi eval submit --artifact {artifact} --entry {entry} [--oof <path>] [--test-pred <path>] [--note \"...\"]` "
        "— freeze and asynchronously evaluate a candidate\n"
        "- `rsi eval status <eval_id>` — inspect score, delivery probe receipt, failure reason (if any), and timing/VRAM telemetry\n"
        "- `rsi eval wait <eval_id>` — wait for an eval to finish (if a bash call times out before eval finishes, poll with `rsi eval status <eval_id>`)\n"
        "- `rsi eval cancel <eval_id>` — cancel a queued or running evaluation\n"
        "- `rsi inbox [--all] [--ack <note_id> | --ack-all]` — read/acknowledge owner notes (`/inputs/gen2/inbox/INBOX.md`)\n"
        "- `rsi gpu [--stage cpu|gpu] [--switch <UUID|auto|cpu>]` — check/update GPU lease or mark CPU-only stage\n"
        "- `rsi env freeze` — freeze extra packages installed in `/scratch/venv` to `/work/.gen2/extra-requirements.txt`\n"
        "- `rsi help --reason \"...\" [--blocking]` — send a help request to Host/owner (use only when genuinely blocked)\n"
        "- `rsi finish [--reason \"...\"]` — explicitly end this autonomous session early\n"
    )
    if has_platform:
        instructions += "- `rsi submit --candidate <eval_id> --kind mid` — request asynchronous platform feedback\n"
    return instructions
