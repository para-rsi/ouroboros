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

const SNAPSHOT_HEADER = "## Preserved Run State Snapshot";
const MAX_SNAPSHOT_CHARS = 2000;
const MAX_COMBINED_SUMMARY_CHARS = 8000;
const MAX_EXCERPT_BYTES = 1200;
const MAX_NOTES_CHARS = 700;
const MAX_FALSIFIED_CHARS = 500;
const MIN_SNAPSHOT_CHARS = 256;
const MAX_SCORED_CANDIDATES = 10;
const TOOL_RESULT_SLIM_CHARS = 600;
const TOOL_RESULT_SLIM_HEAD = 250;
const TOOL_RESULT_SLIM_TAIL = 350;
const WRITE_EDIT_ARGS_SLIM_CHARS = 400;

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
	// Reserve ~35% of post-compaction free window for preserved snapshot, capped at MAX_SNAPSHOT_CHARS (2000)
	const snapshotTokenCap = Math.max(192, Math.floor(remainingTokens * 0.35));
	const totalSnapshotChars = Math.min(MAX_SNAPSHOT_CHARS, Math.max(MIN_SNAPSHOT_CHARS, snapshotTokenCap));
	const bodyBudget = Math.max(0, totalSnapshotChars - 400);
	const falsifiedChars = Math.min(MAX_FALSIFIED_CHARS, Math.floor(bodyBudget * 0.42));
	const notesChars = Math.min(MAX_NOTES_CHARS, Math.max(0, bodyBudget - falsifiedChars));
	const summaryMaxTokens = Math.max(256, Math.min(4096, modelMaxOut, Math.floor(remainingTokens * 0.35)));
	return { notesChars, falsifiedChars, totalSnapshotChars, summaryMaxTokens };
}

function truncateHeadCodePoints(text: string, maxChars: number): string {
	if (maxChars <= 0) return "";
	const trimmed = text.trim();
	const chars = Array.from(trimmed);
	if (chars.length <= maxChars) return trimmed;
	const suffix = "\n...(truncated)...";
	const suffixLen = Array.from(suffix).length;
	if (maxChars <= suffixLen + 4) {
		return chars.slice(0, maxChars).join("");
	}
	return chars.slice(0, maxChars - suffixLen).join("").trimEnd() + suffix;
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

function clipHeadTailCodePoints(text: string, maxChars: number, headTarget: number, tailTarget: number): string {
	const chars = Array.from(text);
	if (chars.length <= maxChars) return text;
	const probeOmitted = Math.max(0, chars.length - maxChars);
	const marker = `\n...[omitted ~${probeOmitted} chars]...\n`;
	const markerLen = Array.from(marker).length;
	const available = Math.max(2, maxChars - markerLen);
	const totalTarget = Math.max(1, headTarget + tailTarget);
	const headKeep = Math.max(1, Math.min(available - 1, Math.round((available * headTarget) / totalTarget)));
	const tailKeep = Math.max(1, available - headKeep);
	return chars.slice(0, headKeep).join("") + marker + chars.slice(chars.length - tailKeep).join("");
}

function slimWriteEditArguments(args: unknown, maxChars = WRITE_EDIT_ARGS_SLIM_CHARS): Record<string, unknown> {
	if (!args || typeof args !== "object" || Array.isArray(args)) {
		return {};
	}
	const src = args as Record<string, unknown>;
	const rawSerialized = Object.entries(src)
		.map(([k, v]) => `${k}=${JSON.stringify(v)}`)
		.join(", ");
	if (Array.from(rawSerialized).length <= maxChars) {
		return src;
	}
	const out: Record<string, unknown> = {};
	const pathVal = typeof src.path === "string" ? src.path : typeof src.file_path === "string" ? src.file_path : null;
	if (pathVal !== null) {
		out.path = Array.from(pathVal).length > 140 ? truncateTailCodePoints(pathVal, 140) : pathVal;
	}
	const otherKeys = Object.keys(src).filter((k) => k !== "path" && k !== "file_path");
	let remaining = Math.max(
		60,
		maxChars - (out.path ? Array.from(`path=${JSON.stringify(out.path)}, `).length : 0),
	);
	const perKeyBudget = Math.max(40, Math.floor(remaining / Math.max(1, otherKeys.length)));
	for (const key of otherKeys) {
		const val = src[key];
		const keyOverhead = Array.from(key).length + 6;
		const valBudget = Math.max(24, perKeyBudget - keyOverhead);
		if (typeof val === "string") {
			const head = Math.max(10, Math.floor(valBudget * 0.45));
			const tail = Math.max(10, valBudget - head);
			out[key] = clipHeadTailCodePoints(val, valBudget, head, tail);
		} else {
			const encoded = JSON.stringify(val);
			if (encoded && Array.from(encoded).length > valBudget) {
				out[key] = clipHeadTailCodePoints(encoded, valBudget, Math.floor(valBudget * 0.5), Math.floor(valBudget * 0.5));
			} else {
				out[key] = val;
			}
		}
		remaining = Math.max(0, remaining - perKeyBudget);
	}
	return out;
}

function preSlimMessagesForSummary(messages: any[]): any[] {
	return messages.map((msg) => {
		if (!msg || typeof msg !== "object") return msg;
		if (msg.role === "toolResult") {
			if (typeof msg.content === "string") {
				const slimmed = clipHeadTailCodePoints(
					msg.content,
					TOOL_RESULT_SLIM_CHARS,
					TOOL_RESULT_SLIM_HEAD,
					TOOL_RESULT_SLIM_TAIL,
				);
				return slimmed === msg.content ? msg : { ...msg, content: slimmed };
			}
			if (Array.isArray(msg.content)) {
				const textParts: string[] = [];
				const nonTextParts: any[] = [];
				for (const part of msg.content) {
					if (part && part.type === "text" && typeof part.text === "string") {
						textParts.push(part.text);
					} else {
						nonTextParts.push(part);
					}
				}
				if (textParts.length === 0) return msg;
				const combined = textParts.join("\n");
				const slimmed = clipHeadTailCodePoints(
					combined,
					TOOL_RESULT_SLIM_CHARS,
					TOOL_RESULT_SLIM_HEAD,
					TOOL_RESULT_SLIM_TAIL,
				);
				if (slimmed === combined && textParts.length === 1) return msg;
				return {
					...msg,
					content: [...nonTextParts, { type: "text", text: slimmed }],
				};
			}
			return msg;
		}
		if (msg.role === "assistant" && Array.isArray(msg.content)) {
			let changed = false;
			const nextContent = msg.content.map((block: any) => {
				if (block && block.type === "toolCall" && (block.name === "write" || block.name === "edit")) {
					const slimmedArgs = slimWriteEditArguments(block.arguments, WRITE_EDIT_ARGS_SLIM_CHARS);
					if (slimmedArgs !== block.arguments) {
						changed = true;
						return { ...block, arguments: slimmedArgs };
					}
				}
				return block;
			});
			return changed ? { ...msg, content: nextContent } : msg;
		}
		return msg;
	});
}

function stripPreviousSnapshot(text: string | undefined): string {
	if (!text || typeof text !== "string") return "";
	const idx = text.indexOf(SNAPSHOT_HEADER);
	const stripped = idx >= 0 ? text.slice(0, idx) : text;
	return stripped.trim();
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

function readTailChars(filePath: string, maxChars: number, maxBytes = MAX_EXCERPT_BYTES): string {
	try {
		if (maxChars <= 0 || maxBytes <= 0 || !fs.existsSync(filePath)) return "";
		const raw = fs.readFileSync(filePath, "utf-8").trim();
		if (!raw) return "";
		const chars = Array.from(raw);
		const prefix = "...(truncated head)...\n";
		const prefixBytes = Buffer.byteLength(prefix, "utf-8");
		const prefixChars = Array.from(prefix).length;
		if (chars.length <= maxChars && Buffer.byteLength(raw, "utf-8") <= maxBytes) {
			return raw;
		}
		const charCap = Math.max(1, maxChars - prefixChars);
		const byteCap = Math.max(1, maxBytes - prefixBytes);
		const picked: string[] = [];
		let usedBytes = 0;
		for (let i = chars.length - 1; i >= 0 && picked.length < charCap; i--) {
			const ch = chars[i];
			const b = Buffer.byteLength(ch, "utf-8");
			if (usedBytes + b > byteCap) break;
			picked.push(ch);
			usedBytes += b;
		}
		picked.reverse();
		return prefix + picked.join("").trim();
	} catch {
		return "";
	}
}

function readFalsifiedLedger(falsifiedPath = "/work/FALSIFIED.md", maxChars = MAX_FALSIFIED_CHARS, maxBytes = MAX_EXCERPT_BYTES): string {
	return readTailChars(falsifiedPath, maxChars, maxBytes);
}

function readNotesTail(notesPath = "/work/NOTES.md", maxChars = MAX_NOTES_CHARS, maxBytes = MAX_EXCERPT_BYTES): string {
	return readTailChars(notesPath, maxChars, maxBytes);
}

function readActiveSubagentsLine(): string | null {
	const root = process.env.GEN2_SUBAGENTS_DIR || "/scratch/subagents";
	try {
		if (!fs.existsSync(root)) return null;
		const entries = fs.readdirSync(root, { withFileTypes: true });
		const active: string[] = [];
		for (const entry of entries) {
			if (!entry.isDirectory()) continue;
			const metaPath = path.join(root, entry.name, "meta.json");
			if (!fs.existsSync(metaPath)) continue;
			try {
				const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
				if (meta && typeof meta === "object" && (meta.status === "running" || meta.slot_held === true)) {
					const jid = String(meta.job_id || entry.name);
					const agent = typeof meta.agent === "string" ? meta.agent : "subagent";
					const turns = typeof meta.turns === "number" ? meta.turns : 0;
					const lastTool = typeof meta.last_tool === "string" && meta.last_tool ? `, last=${meta.last_tool}` : "";
					active.push(`${jid}(${agent}, turns=${turns}${lastTool})`);
				}
			} catch {
				// ignore malformed meta.json
			}
		}
		if (active.length === 0) return null;
		const shown = active.slice(0, 6);
		const extra = active.length > shown.length ? ` +${active.length - shown.length} more` : "";
		return `- Active subagents (${active.length}): ${shown.join(", ")}${extra}`;
	} catch {
		return null;
	}
}

function readActiveBgJobsLine(): string | null {
	const root = process.env.GEN2_BG_JOBS_DIR || "/scratch/bg-jobs";
	try {
		if (!fs.existsSync(root)) return null;
		const entries = fs.readdirSync(root, { withFileTypes: true });
		const active: string[] = [];
		for (const entry of entries) {
			if (!entry.isDirectory()) continue;
			const metaPath = path.join(root, entry.name, "meta.json");
			if (!fs.existsSync(metaPath)) continue;
			try {
				const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
				if (meta && typeof meta === "object" && meta.status === "running") {
					const jid = String(meta.job_id || entry.name);
					active.push(jid);
				}
			} catch {
				// ignore malformed meta.json
			}
		}
		if (active.length === 0) return null;
		const shown = active.slice(0, 6);
		const extra = active.length > shown.length ? ` +${active.length - shown.length} more` : "";
		return `- Active bg jobs (${active.length}): ${shown.join(", ")}${extra}`;
	} catch {
		return null;
	}
}

async function buildPreservedStateBlock(budget?: CompactionBudget): Promise<string> {
	const totalCap = budget ? Math.min(MAX_SNAPSHOT_CHARS, budget.totalSnapshotChars) : MAX_SNAPSHOT_CHARS;
	const headerLines: string[] = [SNAPSHOT_HEADER];
	const status = await hostSocketCall("status", { compact: true });
	if (status && typeof status === "object") {
		if (typeof status.remaining_sec === "number") {
			const mins = Math.round(status.remaining_sec / 60);
			headerLines.push(`- Remaining research time: ${status.remaining_sec}s (~${mins}m)`);
		}
		if (typeof status.eval_intake_open === "boolean") {
			headerLines.push(`- Eval intake open: ${status.eval_intake_open} (closes in ${status.eval_intake_closes_in_sec ?? "?"}s)`);
		}
		const champ = status.dev_champion;
		if (champ && typeof champ === "object") {
			headerLines.push(`- Current best dev candidate: ${champ.id} (dev_score=${champ.dev_score}, state=${champ.state})`);
		}
	}

	// Preserve active subagents and background jobs BEFORE recent scored history so small windows never drop them.
	const activeSubagentsLine = readActiveSubagentsLine();
	if (activeSubagentsLine) {
		headerLines.push(activeSubagentsLine);
	}
	const activeBgJobsLine = readActiveBgJobsLine();
	if (activeBgJobsLine) {
		headerLines.push(activeBgJobsLine);
	}

	const workDir = process.env.GEN2_WORK_DIR || "/work";
	const falsifiedPath = path.join(workDir, "FALSIFIED.md");
	const notesPath = path.join(workDir, "NOTES.md");
	const hasFalsified = fs.existsSync(falsifiedPath);
	const hasNotes = fs.existsSync(notesPath);
	if (hasFalsified || hasNotes) {
		const ptrs: string[] = [];
		if (hasFalsified) ptrs.push("/work/FALSIFIED.md");
		if (hasNotes) ptrs.push("/work/NOTES.md");
		headerLines.push(`- Research ledgers on disk: ${ptrs.join(", ")}`);
	}

	const evalList = await hostSocketCall("eval.list");
	if (evalList && Array.isArray(evalList.evals) && evalList.evals.length > 0) {
		const allScored = evalList.evals
			.filter((e: any) => e && e.state === "scored")
			.slice(-MAX_SCORED_CANDIDATES)
			.map((e: any) => `${e.id}: dev=${e.dev_score}${e.delivery?.probe_ok === false ? " (probe_FAIL)" : ""}`);
		if (allScored.length > 0) {
			const baseHeaderLen = Array.from(headerLines.join("\n")).length;
			const availForScored = totalCap - baseHeaderLen - 1; // 1 for leading "\n"
			if (availForScored > 32) {
				// Dynamically fit as many of the latest scored candidates as remaining budget allows.
				const picked: string[] = [];
				for (let i = allScored.length - 1; i >= 0; i--) {
					const candidate = [allScored[i], ...picked];
					const line = `- Scored candidates (latest ${candidate.length}): ${candidate.join(", ")}`;
					if (Array.from(line).length <= availForScored) {
						picked.unshift(allScored[i]);
					} else {
						break;
					}
				}
				if (picked.length > 0) {
					headerLines.push(`- Scored candidates (latest ${picked.length}): ${picked.join(", ")}`);
				}
			}
		}
	}

	const headerBlock = headerLines.join("\n");
	if (Array.from(headerBlock).length > totalCap) {
		return truncateHeadCodePoints(headerBlock, totalCap);
	}

	const sections: string[] = [headerBlock];
	let remainingChars = Math.max(0, totalCap - Array.from(headerBlock).length);

	const falsifiedHeading = "\n\n### /work/FALSIFIED.md (Preserved Falsified Ledger)\n```markdown\n";
	const notesHeading = "\n\n### /work/NOTES.md (Latest Excerpt)\n```markdown\n";
	const fenceClose = "\n```";
	const falsifiedOverhead = Array.from(falsifiedHeading).length + Array.from(fenceClose).length;
	const notesOverhead = Array.from(notesHeading).length + Array.from(fenceClose).length;

	const budgetFalsifiedCap = budget ? budget.falsifiedChars : MAX_FALSIFIED_CHARS;
	const budgetNotesCap = budget ? budget.notesChars : MAX_NOTES_CHARS;

	let falsifiedBudgetChars = 0;
	let notesBudgetChars = 0;
	if (hasFalsified && hasNotes) {
		const contentSpace = Math.max(0, remainingChars - falsifiedOverhead - notesOverhead);
		falsifiedBudgetChars = Math.min(budgetFalsifiedCap, Math.floor(contentSpace * 0.42));
		notesBudgetChars = Math.min(budgetNotesCap, Math.max(0, contentSpace - falsifiedBudgetChars));
	} else if (hasFalsified) {
		falsifiedBudgetChars = Math.min(budgetFalsifiedCap, Math.max(0, remainingChars - falsifiedOverhead));
	} else if (hasNotes) {
		notesBudgetChars = Math.min(budgetNotesCap, Math.max(0, remainingChars - notesOverhead));
	}

	let remainingExcerptBytes = MAX_EXCERPT_BYTES;
	if (hasFalsified && falsifiedBudgetChars >= 32) {
		const falsifiedByteCap = hasNotes ? Math.min(500, remainingExcerptBytes) : remainingExcerptBytes;
		const falsifiedLedger = readFalsifiedLedger(falsifiedPath, falsifiedBudgetChars, falsifiedByteCap);
		if (falsifiedLedger) {
			const block = `${falsifiedHeading}${falsifiedLedger}${fenceClose}`;
			if (Array.from(block).length <= remainingChars) {
				sections.push(block);
				remainingChars -= Array.from(block).length;
				remainingExcerptBytes = Math.max(0, remainingExcerptBytes - Buffer.byteLength(falsifiedLedger, "utf-8"));
			}
		}
	}

	if (hasNotes && notesBudgetChars >= 32 && remainingExcerptBytes >= 32) {
		const notesMaxChars = Math.min(notesBudgetChars, Math.max(0, remainingChars - notesOverhead));
		if (notesMaxChars >= 32) {
			const notesTail = readNotesTail(notesPath, notesMaxChars, remainingExcerptBytes);
			if (notesTail) {
				const block = `${notesHeading}${notesTail}${fenceClose}`;
				if (Array.from(block).length <= remainingChars) {
					sections.push(block);
					remainingChars -= Array.from(block).length;
				}
			}
		}
	}

	const rendered = sections.join("");
	if (Array.from(rendered).length > totalCap) {
		return truncateHeadCodePoints(rendered, totalCap);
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
		const slimmedMessages = preSlimMessagesForSummary(convertToLlm(allMessages));
		const conversationText = serializeConversation(slimmedMessages);
		const cleanedPreviousSummary = stripPreviousSnapshot(previousSummary);
		const previousContext = cleanedPreviousSummary ? `\n\nPrevious session summary:\n${cleanedPreviousSummary}` : "";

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
			const rawSummaryBody = response.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("\n")
				.trim();
			const summaryBody = stripPreviousSnapshot(rawSummaryBody);
			if (!summaryBody) {
				return {
					compaction: {
						summary: preservedSnapshot,
						firstKeptEntryId,
						tokensBefore,
					},
				};
			}

			const snapshotLen = Array.from(preservedSnapshot).length;
			const maxBodyChars = Math.max(0, MAX_COMBINED_SUMMARY_CHARS - snapshotLen - 2);
			const cappedSummaryBody = truncateHeadCodePoints(summaryBody, maxBodyChars);
			const combinedSummary = cappedSummaryBody
				? `${cappedSummaryBody}\n\n${preservedSnapshot}`
				: preservedSnapshot;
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
