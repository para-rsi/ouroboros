/**
 * Gen 2 Headless-Safe Output Truncation Extension for Pi 1.8.0
 *
 * Intercepts large text tool outputs (above 24 KB or 400 lines by default),
 * spills the complete untruncated output to /scratch/tool-logs/<id>.log, and
 * returns a compact head + tail preview with the saved path so the model context
 * stays clean without losing error tracebacks or final metrics.
 */

import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DEFAULT_MAX_BYTES = 24 * 1024;
const DEFAULT_MAX_LINES = 400;
const HEAD_BYTES = 8 * 1024;
const TAIL_BYTES = 12 * 1024;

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

function sliceUtf8Head(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf-8");
	if (buf.length <= maxBytes) return text;
	return buf.subarray(0, maxBytes).toString("utf-8").replace(/\uFFFD$/, "");
}

function sliceUtf8Tail(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf-8");
	if (buf.length <= maxBytes) return text;
	return buf.subarray(buf.length - maxBytes).toString("utf-8").replace(/^\uFFFD/, "");
}

export default function (pi: ExtensionAPI) {
	const maxBytes = Math.max(4096, Number(process.env.GEN2_TOOL_TRUNCATE_BYTES) || DEFAULT_MAX_BYTES);
	const maxLines = Math.max(50, Number(process.env.GEN2_TOOL_TRUNCATE_LINES) || DEFAULT_MAX_LINES);

	pi.on("tool_result", async (event) => {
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
		if (totalBytes <= maxBytes && totalLines <= maxLines) {
			return;
		}

		const safeTool = String(event.toolName || "tool").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 32);
		const fileName = `${Date.now()}-${safeTool}-${crypto.randomBytes(3).toString("hex")}.log`;
		const logPath = path.join(resolveToolLogsDir(), fileName);
		let savedNotice = "";
		try {
			fs.writeFileSync(logPath, combined, "utf-8");
			savedNotice = `Full output saved to: ${logPath}`;
		} catch {
			savedNotice = "Full output spill skipped (log path unavailable)";
		}

		const headBudget = Math.min(HEAD_BYTES, Math.floor(maxBytes * 0.35));
		const tailBudget = Math.min(TAIL_BYTES, Math.floor(maxBytes * 0.5));
		const head = sliceUtf8Head(combined, headBudget);
		const tail = sliceUtf8Tail(combined, tailBudget);
		const omittedBytes = Math.max(0, totalBytes - Buffer.byteLength(head, "utf-8") - Buffer.byteLength(tail, "utf-8"));

		const truncatedText =
			`${head}\n\n` +
			`... [Output truncated by Gen2 runtime: ${totalBytes.toLocaleString()} bytes / ${totalLines} lines total; ` +
			`${omittedBytes.toLocaleString()} bytes omitted. ${savedNotice}] ...\n\n` +
			`${tail}`;

		const result: { content: typeof event.content; structuredContent?: typeof event.structuredContent } = {
			content: [...nonTextParts, { type: "text", text: truncatedText }],
		};
		if (event.structuredContent !== undefined) {
			result.structuredContent = event.structuredContent;
		}
		return result;
	});
}
