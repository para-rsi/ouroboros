/**
 * Gen 2 Headless-Safe Compaction Extension for Pi 1.8.0
 *
 * 1. Triggers proactive compaction on `turn_end` when context usage crosses
 *    the configured percentage threshold (default: 82% of contextWindow),
 *    without calling TUI-only `ctx.ui.*` APIs in headless mode.
 * 2. On `session_before_compact`, summarizes using the active session model
 *    (`ctx.model`) and appends a deterministic live snapshot of `/work/NOTES.md`,
 *    current best dev score, scored candidate IDs, and remaining research time.
 */

import * as fs from "node:fs";
import * as net from "node:net";
import { uuidv7 } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";

const DEFAULT_COMPACT_PERCENT = 82;
const COMPACT_COOLDOWN_TURNS = 4;
const MAX_NOTES_BYTES = 4096;

function getHostSockPath(): string {
	return process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
}

function hostSocketCall(operation: string, data: Record<string, unknown> = {}, timeoutMs = 1200): Promise<any | null> {
	const sockPath = getHostSockPath();
	if (!fs.existsSync(sockPath)) return Promise.resolve(null);
	return new Promise((resolve) => {
		let settled = false;
		const finish = (val: any | null) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			sock.destroy();
			resolve(val);
		};
		const sock = net.createConnection({ path: sockPath });
		const timer = setTimeout(() => finish(null), timeoutMs);
		timer.unref();
		let buf = "";
		sock.on("connect", () => {
			try {
				sock.write(JSON.stringify({ operation, data }) + "\n");
			} catch {
				finish(null);
			}
		});
		sock.on("data", (chunk: Buffer) => {
			buf += chunk.toString("utf-8");
			const nl = buf.indexOf("\n");
			if (nl !== -1) {
				try {
					finish(JSON.parse(buf.slice(0, nl)));
				} catch {
					finish(null);
				}
			}
		});
		sock.on("error", () => finish(null));
		sock.on("end", () => finish(null));
	});
}

function readNotesTail(notesPath = "/work/NOTES.md"): string {
	try {
		if (!fs.existsSync(notesPath)) return "";
		const raw = fs.readFileSync(notesPath, "utf-8");
		if (Buffer.byteLength(raw, "utf-8") <= MAX_NOTES_BYTES) return raw.trim();
		const buf = Buffer.from(raw, "utf-8");
		return "...(truncated head)...\n" + buf.subarray(buf.length - MAX_NOTES_BYTES).toString("utf-8").replace(/^\uFFFD/, "").trim();
	} catch {
		return "";
	}
}

async function buildPreservedStateBlock(): Promise<string> {
	const lines: string[] = ["## Preserved Run State Snapshot"];
	const status = await hostSocketCall("status");
	if (status && typeof status === "object") {
		if (typeof status.remaining_sec === "number") {
			const mins = Math.round(status.remaining_sec / 60);
			lines.push(`- Remaining research time: ${status.remaining_sec}s (~${mins}m)`);
		}
		if (typeof status.eval_intake_open === "boolean") {
			lines.push(`- Eval intake open: ${status.eval_intake_open} (closes in ${status.eval_intake_closes_in_sec ?? "?"}s)`);
		}
		const champ = status.dev_champion;
		if (champ && typeof champ === "object") {
			lines.push(`- Current best dev candidate: ${champ.id} (dev_score=${champ.dev_score}, state=${champ.state})`);
		}
	}

	const evalList = await hostSocketCall("eval.list");
	if (evalList && Array.isArray(evalList.evals) && evalList.evals.length > 0) {
		const scored = evalList.evals
			.filter((e: any) => e && e.state === "scored")
			.slice(-15)
			.map((e: any) => `${e.id}: dev=${e.dev_score}${e.delivery?.probe_ok === false ? " (probe_FAIL)" : ""}`);
		if (scored.length > 0) {
			lines.push(`- Scored candidates (${scored.length}): ${scored.join(", ")}`);
		}
	}

	const notesTail = readNotesTail();
	if (notesTail) {
		lines.push("", "### /work/NOTES.md (Latest Excerpt)", "```markdown", notesTail, "```");
	}
	return lines.join("\n");
}

export default function (pi: ExtensionAPI) {
	const compactPercent = Math.min(95, Math.max(50, Number(process.env.GEN2_COMPACT_PERCENT) || DEFAULT_COMPACT_PERCENT));
	let turnsSinceCompact = COMPACT_COOLDOWN_TURNS;
	let compactInFlight = false;

	const triggerCompaction = (ctx: ExtensionContext, customInstructions?: string) => {
		if (compactInFlight) return;
		compactInFlight = true;
		turnsSinceCompact = 0;
		if (ctx.hasUI) {
			ctx.ui.notify("Compaction started", "info");
		}
		ctx.compact({
			customInstructions,
			onComplete: () => {
				compactInFlight = false;
				if (ctx.hasUI) ctx.ui.notify("Compaction completed", "info");
			},
			onError: (err) => {
				compactInFlight = false;
				if (ctx.hasUI) ctx.ui.notify(`Compaction failed: ${err.message}`, "error");
			},
		});
	};

	pi.on("turn_end", (_event, ctx) => {
		turnsSinceCompact += 1;
		if (compactInFlight || turnsSinceCompact < COMPACT_COOLDOWN_TURNS) return;
		const usage = ctx.getContextUsage();
		if (!usage || usage.tokens === null || !usage.contextWindow) return;
		const pct = usage.percent ?? (usage.tokens / usage.contextWindow) * 100;
		if (pct >= compactPercent) {
			triggerCompaction(
				ctx,
				"Preserve exact file paths, measured validation/dev scores, scored candidate IDs, failure causes, and current next experiment.",
			);
		}
	});

	pi.on("session_before_compact", async (event, ctx) => {
		const model = ctx.model;
		if (!model) return;

		const { preparation, signal } = event;
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } = preparation;
		const allMessages = [...messagesToSummarize, ...turnPrefixMessages];
		if (allMessages.length === 0) return;

		const preservedSnapshot = await buildPreservedStateBlock();
		const conversationText = serializeConversation(convertToLlm(allMessages));
		const previousContext = previousSummary ? `\n\nPrevious session summary:\n${previousSummary}` : "";

		const summaryMessages = [
			{
				role: "user" as const,
				content: [
					{
						type: "text" as const,
						text:
							`Summarize this autonomous ML research session concisely in structured Markdown so work can continue seamlessly.${previousContext}\n\n` +
							`Must preserve:\n` +
							`1. Current best candidate ID, dev score, delivery/probe status, and exact checkpoint/code paths\n` +
							`2. Every evaluated experiment (hypothesis, measured score delta, failure reason if any)\n` +
							`3. Key data/contract findings and remaining work/next steps\n` +
							`4. Any active background jobs or subagents\n\n` +
							`<conversation>\n${conversationText}\n</conversation>`,
					},
				],
				timestamp: Date.now(),
			},
		];

		try {
			const response = await ctx.modelRegistry.complete(
				model,
				{ messages: summaryMessages },
				{
					maxTokens: Math.min(4096, model.maxTokens || 4096),
					signal,
					cacheRetention: "none",
					sessionId: uuidv7(),
				},
			);
			const summaryBody = response.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("\n")
				.trim();
			if (!summaryBody) return;

			const combinedSummary = `${summaryBody}\n\n${preservedSnapshot}`;
			return {
				compaction: {
					summary: combinedSummary,
					firstKeptEntryId,
					tokensBefore,
					usage: response.usage,
				},
			};
		} catch {
			// Fall back cleanly to Pi's built-in default compaction on any error.
			return;
		}
	});
}
