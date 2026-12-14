/**
 * Gen 2 Headless-Safe Output Truncation Extension for Pi 1.8.0
 *
 * Applies tiered per-tool context budgets (spilling 100% of untruncated text
 * to /scratch/tool-logs/<id>.log before returning a compact head + tail preview)
 * and lightweight same-window exact (path, offset, limit) + mtime/size dedup
 * for repeated unchanged `read` calls.
 */

import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

interface ToolBudget {
	maxBytes: number;
	maxLines: number;
	headBytes: number;
	tailBytes: number;
	errorTailBytes?: number;
}

const BASH_LIKE_BUDGET: ToolBudget = {
	maxBytes: 8 * 1024,
	maxLines: 160,
	headBytes: 2560, // 2.5 KB
	tailBytes: 4608, // 4.5 KB
	errorTailBytes: 6 * 1024, // 6 KB when traceback/error detected in tail
};

const READ_BUDGET: ToolBudget = {
	maxBytes: 12 * 1024,
	maxLines: 250,
	headBytes: 4608, // 4.5 KB
	tailBytes: 6656, // 6.5 KB
};

const DEFAULT_BUDGET: ToolBudget = {
	maxBytes: 16 * 1024,
	maxLines: 300,
	headBytes: 5 * 1024,
	tailBytes: 9 * 1024,
};

const ERROR_TAIL_RE = /(?:Traceback|Error:|Exception:|FAILED|exit code [1-9])/;
const MIN_DEDUP_READ_BYTES = 512;
const MAX_READ_CACHE_ENTRIES = 256;

interface ReadCacheEntry {
	absPath: string;
	mtimeMs: number;
	size: number;
	contentSha256: string;
	totalBytes: number;
	totalLines: number;
}

function resolveToolBudget(toolName: string, envMaxBytes: number | null, envMaxLines: number | null): ToolBudget {
	let base: ToolBudget;
	if (toolName === "bash" || toolName === "grep" || toolName === "bg_status") {
		base = BASH_LIKE_BUDGET;
	} else if (toolName === "read") {
		base = READ_BUDGET;
	} else {
		base = DEFAULT_BUDGET;
	}
	const maxBytes = envMaxBytes !== null ? envMaxBytes : base.maxBytes;
	const maxLines = envMaxLines !== null ? envMaxLines : base.maxLines;
	if (envMaxBytes !== null && envMaxBytes !== base.maxBytes) {
		const headBytes = Math.min(base.headBytes, Math.floor(maxBytes * 0.35));
		const tailBytes = Math.min(base.tailBytes, Math.floor(maxBytes * 0.55));
		const errorTailBytes = base.errorTailBytes ? Math.min(base.errorTailBytes, Math.floor(maxBytes * 0.75)) : undefined;
		return { maxBytes, maxLines, headBytes, tailBytes, errorTailBytes };
	}
	return { ...base, maxBytes, maxLines };
}

function resolveToolLogsDir(): string {
	const preferred = process.env.GEN2_TOOL_LOGS_DIR || "/scratch/tool-logs";
	try {
		fs.mkdirSync(preferred, { recursive: true });
		fs.accessSync(preferred, fs.constants.W_OK);
		return preferred;
	} catch {
		const fallback = path.join(os.tmpdir(), "gen2-tool-logs");
		fs.mkdirSync(fallback, { recursive: true });
		return fallback;
	}
}

function utf8SequenceLength(leadByte: number): number {
	if ((leadByte & 0x80) === 0) return 1;
	if ((leadByte & 0xe0) === 0xc0) return 2;
	if ((leadByte & 0xf0) === 0xe0) return 3;
	if ((leadByte & 0xf8) === 0xf0) return 4;
	return 1;
}

function sliceUtf8HeadBuf(buf: Buffer, maxBytes: number): Buffer {
	if (maxBytes <= 0 || buf.length === 0) return Buffer.alloc(0);
	if (buf.length <= maxBytes) return buf;
	let end = maxBytes;
	// Back up if cut splits a multi-byte UTF-8 sequence so decoding never emits U+FFFD
	let scan = end - 1;
	while (scan >= 0 && (buf[scan] & 0xc0) === 0x80) {
		scan -= 1;
	}
	if (scan >= 0) {
		const expectedLen = utf8SequenceLength(buf[scan]);
		if (scan + expectedLen > end) {
			end = scan;
		}
	}
	return buf.subarray(0, end);
}

function sliceUtf8TailBuf(buf: Buffer, maxBytes: number): Buffer {
	if (maxBytes <= 0 || buf.length === 0) return Buffer.alloc(0);
	if (buf.length <= maxBytes) return buf;
	let start = buf.length - maxBytes;
	// Skip leading UTF-8 continuation bytes (10xxxxxx) before decoding to avoid U+FFFD
	while (start < buf.length && (buf[start] & 0xc0) === 0x80) {
		start += 1;
	}
	return buf.subarray(start);
}

function sliceUtf8Head(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf-8");
	if (buf.length <= maxBytes) return text;
	return sliceUtf8HeadBuf(buf, maxBytes).toString("utf-8");
}

function sliceUtf8Tail(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf-8");
	if (buf.length <= maxBytes) return text;
	return sliceUtf8TailBuf(buf, maxBytes).toString("utf-8");
}

function findHeadLineCapByte(buf: Buffer, maxLines: number): number {
	if (maxLines <= 0) return 0;
	let newlines = 0;
	for (let i = 0; i < buf.length; i++) {
		if (buf[i] === 0x0a) {
			newlines += 1;
			if (newlines >= maxLines) {
				return i;
			}
		}
	}
	return buf.length;
}

function findTailLineStartByte(buf: Buffer, maxLines: number): number {
	if (maxLines <= 0) return buf.length;
	let newlines = 0;
	for (let i = buf.length - 1; i >= 0; i--) {
		if (buf[i] === 0x0a) {
			newlines += 1;
			if (newlines >= maxLines) {
				return i + 1;
			}
		}
	}
	return 0;
}

function takeNonOverlappingHeadTail(
	combinedBuf: Buffer,
	headMaxBytes: number,
	tailMaxBytes: number,
	headMaxLines: number,
	tailMaxLines: number,
): { head: string; tail: string; headBytes: number; tailBytes: number } {
	const headLineCap = findHeadLineCapByte(combinedBuf, headMaxLines);
	const headSlice = sliceUtf8HeadBuf(combinedBuf.subarray(0, headLineCap), headMaxBytes);
	const headConsumed = headSlice.length;

	// Tail is taken strictly after headConsumed so head and tail can never overlap.
	let tailPoolStart = headConsumed;
	if (tailPoolStart < combinedBuf.length && combinedBuf[tailPoolStart] === 0x0a) {
		tailPoolStart += 1;
	}
	const tailPool = combinedBuf.subarray(tailPoolStart);
	let tailSlice: Buffer;
	if (tailPool.length === 0 || tailMaxBytes <= 0 || tailMaxLines <= 0) {
		tailSlice = Buffer.alloc(0);
	} else {
		const tailLineStart = findTailLineStartByte(tailPool, tailMaxLines);
		tailSlice = sliceUtf8TailBuf(tailPool.subarray(tailLineStart), tailMaxBytes);
	}

	return {
		head: headSlice.toString("utf-8"),
		tail: tailSlice.toString("utf-8"),
		headBytes: headSlice.length,
		tailBytes: tailSlice.length,
	};
}

function resolveInputPath(rawPath: unknown, cwd?: string): string | null {
	if (typeof rawPath !== "string") return null;
	const trimmed = rawPath.trim();
	if (!trimmed) return null;
	return path.isAbsolute(trimmed) ? path.normalize(trimmed) : path.resolve(cwd || process.cwd(), trimmed);
}

export default function (pi: ExtensionAPI) {
	const rawEnvBytes = Number(process.env.GEN2_TOOL_TRUNCATE_BYTES);
	const envMaxBytes = Number.isFinite(rawEnvBytes) && rawEnvBytes > 0 ? Math.max(4096, rawEnvBytes) : null;
	const rawEnvLines = Number(process.env.GEN2_TOOL_TRUNCATE_LINES);
	const envMaxLines = Number.isFinite(rawEnvLines) && rawEnvLines > 0 ? Math.max(50, rawEnvLines) : null;

	const readCache = new Map<string, ReadCacheEntry>();
	const clearReadCache = () => {
		readCache.clear();
	};
	const invalidateReadPath = (absPath: string) => {
		for (const [key, entry] of readCache.entries()) {
			if (entry.absPath === absPath) {
				readCache.delete(key);
			}
		}
	};

	pi.on("session_before_compact", clearReadCache);
	pi.on("session_compact", clearReadCache);
	pi.on("session_switch", clearReadCache);

	pi.on("tool_result", async (event, ctx) => {
		const toolName = String(event.toolName || "tool");
		if (toolName === "write" || toolName === "edit") {
			const mutatedPath = resolveInputPath(event.input?.path, ctx?.cwd);
			if (mutatedPath) invalidateReadPath(mutatedPath);
		}

		if (!Array.isArray(event.content) || event.content.length === 0) {
			return;
		}
		const textParts: string[] = [];
		const nonTextParts: typeof event.content = [];
		for (const block of event.content) {
			if (block.type === "text" && typeof block.text === "string") {
				textParts.push(block.text);
			} else {
				nonTextParts.push(block);
			}
		}
		if (textParts.length === 0) return;

		const combined = textParts.join("\n");
		const totalBytes = Buffer.byteLength(combined, "utf-8");
		const totalLines = combined.split("\n").length;

		// Lightweight same-window exact (path, offset, limit) + mtime/size duplicate read dedup
		if (toolName === "read" && !event.isError && nonTextParts.length === 0 && totalBytes >= MIN_DEDUP_READ_BYTES) {
			const rawPath = typeof event.input?.path === "string" ? event.input.path.trim() : "";
			const absPath = resolveInputPath(rawPath, ctx?.cwd);
			if (absPath) {
				try {
					const stat = fs.statSync(absPath);
					const offsetVal = event.input?.offset ?? "";
					const limitVal = event.input?.limit ?? "";
					const cacheKey = `${absPath}\0${String(offsetVal)}\0${String(limitVal)}`;
					const contentSha256 = crypto.createHash("sha256").update(combined, "utf-8").digest("hex");
					const prev = readCache.get(cacheKey);
					if (
						prev &&
						prev.mtimeMs === stat.mtimeMs &&
						prev.size === stat.size &&
						prev.contentSha256 === contentSha256
					) {
						const rangeParts: string[] = [];
						if (event.input?.offset !== undefined && event.input?.offset !== null) {
							rangeParts.push(`offset=${event.input.offset}`);
						}
						if (event.input?.limit !== undefined && event.input?.limit !== null) {
							rangeParts.push(`limit=${event.input.limit}`);
						}
						const rangeInfo = rangeParts.length > 0 ? ` (${rangeParts.join(",")})` : "";
						const pointerText =
							`[Duplicate read skipped: ${rawPath}${rangeInfo}, ${totalBytes}B/${totalLines}L unchanged ` +
							`(size=${stat.size}); identical content already in current context window.]`;
						const dedupResult: { content: typeof event.content; structuredContent?: typeof event.structuredContent } = {
							content: [{ type: "text", text: pointerText }],
						};
						if (event.structuredContent !== undefined) {
							dedupResult.structuredContent = event.structuredContent;
						}
						return dedupResult;
					}
					if (readCache.size >= MAX_READ_CACHE_ENTRIES) {
						const oldestKey = readCache.keys().next().value;
						if (oldestKey !== undefined) readCache.delete(oldestKey);
					}
					readCache.set(cacheKey, {
						absPath,
						mtimeMs: stat.mtimeMs,
						size: stat.size,
						contentSha256,
						totalBytes,
						totalLines,
					});
				} catch {
					// File stat unavailable (e.g. virtual or removed path): skip dedup safely
				}
			}
		}

		const budget = resolveToolBudget(toolName, envMaxBytes, envMaxLines);
		if (totalBytes <= budget.maxBytes && totalLines <= budget.maxLines) {
			return;
		}

		const safeTool = toolName.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 32);
		const fileName = `${Date.now()}-${safeTool}-${crypto.randomBytes(3).toString("hex")}.log`;
		const logPath = path.join(resolveToolLogsDir(), fileName);
		let savedNotice = "";
		try {
			fs.writeFileSync(logPath, combined, "utf-8");
			savedNotice = `Full output saved to: ${logPath}`;
		} catch {
			savedNotice = "Full output spill skipped (log path unavailable)";
		}

		const combinedBuf = Buffer.from(combined, "utf-8");
		const tailCheckSlice = sliceUtf8TailBuf(combinedBuf, 12 * 1024).toString("utf-8");
		const hasErrorTail = budget.errorTailBytes !== undefined && ERROR_TAIL_RE.test(tailCheckSlice);

		const formatNotice = (omittedBytes: number) =>
			`... [Output truncated by Gen2 runtime: ${totalBytes.toLocaleString()} bytes / ${totalLines} lines total; ` +
			`${omittedBytes.toLocaleString()} bytes omitted. ${savedNotice}] ...`;

		// Reserve notice overhead in both bytes and lines (middle `\n\n<notice>\n\n` adds 3 lines).
		const probeNoticeBytes = Buffer.byteLength(`\n\n${formatNotice(totalBytes)}\n\n`, "utf-8");
		const targetTotalBytes = Math.min(budget.maxBytes, totalBytes > probeNoticeBytes + 32 ? totalBytes : budget.maxBytes);
		const contentByteBudget = Math.max(0, targetTotalBytes - probeNoticeBytes);

		const desiredTailBytes =
			hasErrorTail && budget.errorTailBytes !== undefined ? budget.errorTailBytes : budget.tailBytes;
		const desiredHeadBytes = budget.headBytes;
		let headBudget: number;
		let tailBudget: number;
		if (hasErrorTail && budget.errorTailBytes !== undefined) {
			tailBudget = Math.min(desiredTailBytes, contentByteBudget);
			headBudget = Math.min(desiredHeadBytes, Math.max(0, contentByteBudget - tailBudget));
		} else {
			const desiredSum = Math.max(1, desiredHeadBytes + desiredTailBytes);
			if (contentByteBudget >= desiredSum) {
				headBudget = desiredHeadBytes;
				tailBudget = desiredTailBytes;
			} else {
				headBudget = Math.floor((contentByteBudget * desiredHeadBytes) / desiredSum);
				tailBudget = Math.max(0, contentByteBudget - headBudget);
			}
		}

		// Middle separator `\n\n<notice>\n\n` contributes 3 extra lines when both head and tail are non-empty.
		const maxContentLines = Math.max(2, budget.maxLines - 3);
		const ratioSum = Math.max(1, headBudget + tailBudget);
		const headLineBudget = Math.max(1, Math.min(maxContentLines - 1, Math.floor((maxContentLines * headBudget) / ratioSum)));
		const tailLineBudget = Math.max(1, maxContentLines - headLineBudget);

		const { head, tail, headBytes, tailBytes } = takeNonOverlappingHeadTail(
			combinedBuf,
			headBudget,
			tailBudget,
			headLineBudget,
			tailLineBudget,
		);
		const omittedBytes = Math.max(0, totalBytes - headBytes - tailBytes);
		const notice = formatNotice(omittedBytes);

		const truncatedText =
			head && tail
				? `${head}\n\n${notice}\n\n${tail}`
				: head
					? `${head}\n\n${notice}`
					: tail
						? `${notice}\n\n${tail}`
						: notice;

		const result: { content: typeof event.content; structuredContent?: typeof event.structuredContent } = {
			content: [...nonTextParts, { type: "text", text: truncatedText }],
		};
		if (event.structuredContent !== undefined) {
			result.structuredContent = event.structuredContent;
		}
		return result;
	});
}
