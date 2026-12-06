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

    def argv(self, session, *, resume=False):
        cmd = ["pi", "--offline", "--no-mcp", "--no-extensions"]
        if self.skills:
            for skill_path in self.skills:
                cmd.extend(("--skill", skill_path))
        else:
            cmd.append("--no-skills")
        cmd.extend([
            "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json",
            "--agent-dir", "/scratch/pi", "--session-dir", "/work/.pi/sessions", "--session-id", session,
            "--provider", "gen2", "--model", self.model, "--tools", "read,bash,edit,write,find,grep,ls",
            RESUME if resume else "@/inputs/gen2/OPENING.md",
        ])
        return cmd


def opening(*, rules, deadline, has_tree, has_platform, artifact, entry):
    instructions = (
        f"{rules}\n\nResearch stops at Unix time {deadline:.0f} UTC. Check rsi status for remaining time.\n"
        f"The writable start point is /work/{artifact}.\n"
    )
    if has_tree:
        instructions += "Read /inputs/gen2/TREE.md for prior results.\n"
    instructions += (
        "Maintain /work/NOTES.md after important results and before changing resources. Record hypotheses, measured "
        "outcomes, frozen candidate IDs, failure causes, the best checkpoint and the next experiment.\n"
        f"Submit candidates with rsi eval submit --artifact {artifact} --entry {entry} and check the returned ID "
        "with rsi eval status or rsi eval wait. Freeze out-of-fold and test predictions with --oof and --test-pred "
        "when the task requires them. Use the ruler in the frozen contract. Keep scoring and delivery separate. "
        "Choose hypotheses from errors, run small falsifying tests, and record negative findings.\n"
        "Use rsi help --reason ... for assistance while continuing independent work. Request blocking help only after "
        "saving a checkpoint. Use rsi gpu for the lease and rsi gpu --stage cpu during CPU-only work.\n"
    )
    if has_platform:
        instructions += "Use rsi submit --candidate ID --kind mid for asynchronous platform feedback.\n"
    return instructions
