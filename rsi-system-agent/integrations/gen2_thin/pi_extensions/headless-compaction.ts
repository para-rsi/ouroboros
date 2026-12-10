/**
 * Gen 2 Headless-Safe Compaction Extension for Pi 1.8.0
 *
 * 1. Relies on Pi 1.8.0's native auto-compaction (`_compactBeforeNextAssistantResponse`
 *    and `_checkCompaction` configured via `/scratch/pi/settings.json` with
 *    `compaction: { enabled: true, reserveTokens, keepRecentTokens }`) instead of
 *    calling manual `ctx.compact()` from `turn_end`. In Pi 1.8.0, `ctx.compact()`
 *    invokes `AgentSession.compact()` -> `await this.abort()`, which immediately
 *    aborts the active headless `-p` / `--mode json` agent loop before compaction
 *    finishes writing the session.
 * 2. On `session_before_compact`, summarizes using the active session model
 *    (`ctx.model`) and appends a deterministic live snapshot of `/work/NOTES.md`,
 *    current best dev score, scored candidate IDs, and remaining research time.
 */

import * as fs from "node:fs";
import * as net from "node:net";
import * as path from "node:path";
import { uuidv7 } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";

const MAX_NOTES_CHARS = 6144;
const MAX_FALSIFIED_CHARS = 4096;
const MIN_SNAPSHOT_CHARS = 256;

interface CompactionBudget {
	notesChars: number;
	falsifiedChars: number;
	totalSnapshotChars: number;
	summaryMaxTokens: number;
}

function readCompactionSettings(contextWindow: number): { reserveTokens: number; keepRecentTokens: number } {
	const fallbackReserve = Math.max(1024, Math.min(Math.floor((contextWindow * 18) / 100), Math.floor(contextWindow / 2)));
	const usable = Math.max(1024, contextWindow - fallbackReserve);
	const fallbackKeep = Math.min(20000, Math.max(1024, Math.floor(usable / 4)));
	const agentDir = process.env.PI_CODING_AGENT_DIR || "/scratch/pi";
	try {
		const settingsPath = path.join(agentDir, "settings.json");
		if (fs.existsSync(settingsPath)) {
			const parsed = JSON.parse(fs.readFileSync(settingsPath, "utf-8"));
			const c = parsed?.compaction;
			if (c && typeof c === "object") {
				const reserve = typeof c.reserveTokens === "number" && c.reserveTokens > 0 ? c.reserveTokens : fallbackReserve;
				const keep = typeof c.keepRecentTokens === "number" && c.keepRecentTokens > 0 ? c.keepRecentTokens : fallbackKeep;
				return { reserveTokens: reserve, keepRecentTokens: keep };
			}
		}
	} catch {
		// fall back to model defaults
	}
	return { reserveTokens: fallbackReserve, keepRecentTokens: fallbackKeep };
}

function computeCompactionBudget(model: any): CompactionBudget {
	const ctxWin = typeof model?.contextWindow === "number" && model.contextWindow > 0 ? model.contextWindow : 200000;
	const modelMaxOut = typeof model?.maxTokens === "number" && model.maxTokens > 0 ? model.maxTokens : 4096;
	const { reserveTokens, keepRecentTokens } = readCompactionSettings(ctxWin);
	const remainingTokens = Math.max(512, ctxWin - reserveTokens - keepRecentTokens);
	// Reserve ~35% of post-compaction free window for preserved snapshot and ~35% for LLM summary body
	const snapshotTokenCap = Math.max(192, Math.floor(remainingTokens * 0.35));
	// Conservative ~1 char ~= 1 token for CJK/mixed markdown so low-window models never overflow
	const maxDefaultTotal = MAX_NOTES_CHARS + MAX_FALSIFIED_CHARS + 1024;
	const totalSnapshotChars = Math.min(maxDefaultTotal, Math.max(MIN_SNAPSHOT_CHARS, snapshotTokenCap));
	const bodyBudget = Math.max(0, totalSnapshotChars - 220);
	const falsifiedChars = Math.min(MAX_FALSIFIED_CHARS, Math.floor(bodyBudget * 0.4));
	const notesChars = Math.min(MAX_NOTES_CHARS, Math.max(0, bodyBudget - falsifiedChars));
	const summaryMaxTokens = Math.max(256, Math.min(4096, modelMaxOut, Math.floor(remainingTokens * 0.35)));
	return { notesChars, falsifiedChars, totalSnapshotChars, summaryMaxTokens };
}

function truncateTailCodePoints(text: string, maxChars: number): string {
	if (maxChars <= 0) return "";
	const trimmed = text.trim();
	const chars = Array.from(trimmed);
	if (chars.length <= maxChars) return trimmed;
	const prefix = "...(truncated head)...\n";
	const keep = Math.max(1, maxChars - Array.from(prefix).length);
	return prefix + chars.slice(chars.length - keep).join("").trim();
}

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

function readTailChars(filePath: string, maxChars: number): string {
	try {
		if (maxChars <= 0 || !fs.existsSync(filePath)) return "";
		const raw = fs.readFileSync(filePath, "utf-8").trim();
		const chars = Array.from(raw);
		if (chars.length <= maxChars) return raw;
		return "...(truncated head)...\n" + chars.slice(chars.length - maxChars).join("").trim();
	} catch {
		return "";
	}
}

function readFalsifiedLedger(falsifiedPath = "/work/FALSIFIED.md", maxChars = MAX_FALSIFIED_CHARS): string {
	return readTailChars(falsifiedPath, maxChars);
}

function readNotesTail(notesPath = "/work/NOTES.md", maxChars = MAX_NOTES_CHARS): string {
	return readTailChars(notesPath, maxChars);
}

async function buildPreservedStateBlock(budget?: CompactionBudget): Promise<string> {
	const falsifiedLimit = budget ? budget.falsifiedChars : MAX_FALSIFIED_CHARS;
	const notesLimit = budget ? budget.notesChars : MAX_NOTES_CHARS;
	const lines: string[] = ["## Preserved Run State Snapshot"];
	const status = await hostSocketCall("status", { compact: true });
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

	const workDir = process.env.GEN2_WORK_DIR || "/work";
	const falsifiedLedger = readFalsifiedLedger(path.join(workDir, "FALSIFIED.md"), falsifiedLimit);
	if (falsifiedLedger) {
		lines.push("", "### /work/FALSIFIED.md (Preserved Falsified Ledger)", "```markdown", falsifiedLedger, "```");
	}

	const notesTail = readNotesTail(path.join(workDir, "NOTES.md"), notesLimit);
	if (notesTail) {
		lines.push("", "### /work/NOTES.md (Latest Excerpt)", "```markdown", notesTail, "```");
	}
	const rendered = lines.join("\n");
	if (budget && Array.from(rendered).length > budget.totalSnapshotChars) {
		return truncateTailCodePoints(rendered, budget.totalSnapshotChars);
	}
	return rendered;
}

export default function (pi: ExtensionAPI) {
	// Never call manual ctx.compact() inside turn_end in headless (!ctx.hasUI) mode:
	// Pi 1.8.0's AgentSession.compact() calls this.abort() and terminates `pi -p`
	// before compaction completes. Native auto-compaction runs synchronously via
	// settings.json (`compaction.enabled`, `reserveTokens`, `keepRecentTokens`)
	// and fires `session_before_compact` below without aborting the agent loop.
	pi.on("session_before_compact", async (event, ctx) => {
		const model = ctx.model;
		if (!model) return;

		const { preparation, signal } = event;
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } = preparation;
		const allMessages = [...messagesToSummarize, ...turnPrefixMessages];
		if (allMessages.length === 0) return;

		const budget = computeCompactionBudget(model);
		const preservedSnapshot = await buildPreservedStateBlock(budget);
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
							`2. Every evaluated experiment and falsified hypothesis from /work/FALSIFIED.md (hypothesis, applicability scope, measured score delta, failure reason if any)\n` +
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
					maxTokens: budget.summaryMaxTokens,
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
			if (!summaryBody) {
				return {
					compaction: {
						summary: preservedSnapshot,
						firstKeptEntryId,
						tokensBefore,
					},
				};
			}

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
			// Deterministic fallback: still preserve run state, /work/FALSIFIED.md, and /work/NOTES.md.
			return {
				compaction: {
					summary: preservedSnapshot,
					firstKeptEntryId,
					tokensBefore,
				},
			};
		}
	});
}
