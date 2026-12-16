import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
type Budget = { maxBytes: number; maxLines: number; headBytes: number; tailBytes: number; errorTailBytes?: number };
const BUDGETS: Record<string, Budget> = {
	bash: { maxBytes: 8192, maxLines: 160, headBytes: 2560, tailBytes: 4608, errorTailBytes: 6144 },
	read: { maxBytes: 12288, maxLines: 250, headBytes: 4608, tailBytes: 6656 },
	default: { maxBytes: 16384, maxLines: 300, headBytes: 5120, tailBytes: 9216 },
};
const ERR_RE = /(?:Traceback|Error:|Exception:|FAILED|exit code [1-9])/;
function resolveBudget(tool: string, envB: number | null, envL: number | null): Budget {
	const base = (tool === "bash" || tool === "grep" || tool === "bg_status") ? BUDGETS.bash : tool === "read" ? BUDGETS.read : BUDGETS.default;
	const maxBytes = envB ?? base.maxBytes, maxLines = envL ?? base.maxLines;
	if (envB === null || envB === base.maxBytes) return { ...base, maxBytes, maxLines };
	return { maxBytes, maxLines, headBytes: Math.min(base.headBytes, Math.floor(maxBytes * 0.35)), tailBytes: Math.min(base.tailBytes, Math.floor(maxBytes * 0.55)), errorTailBytes: base.errorTailBytes ? Math.min(base.errorTailBytes, Math.floor(maxBytes * 0.75)) : undefined };
}
function sliceUtf8(buf: Buffer, maxBytes: number, tail: boolean): Buffer {
	if (maxBytes <= 0 || !buf.length) return Buffer.alloc(0);
	if (buf.length <= maxBytes) return buf;
	if (tail) { let s = buf.length - maxBytes; while (s < buf.length && (buf[s] & 0xc0) === 0x80) s++; return buf.subarray(s); }
	let end = maxBytes, scan = end - 1;
	while (scan >= 0 && (buf[scan] & 0xc0) === 0x80) scan--;
	if (scan >= 0) {
		const b = buf[scan];
		const seq = (b & 0x80) === 0 ? 1 : (b & 0xe0) === 0xc0 ? 2 : (b & 0xf0) === 0xe0 ? 3 : (b & 0xf8) === 0xf0 ? 4 : 1;
		if (scan + seq > end) end = scan;
	}
	return buf.subarray(0, end);
}
function findLineBound(buf: Buffer, maxLines: number, tail: boolean): number {
	if (maxLines <= 0) return tail ? buf.length : 0;
	let nl = 0;
	if (!tail) { for (let i = 0; i < buf.length; i++) if (buf[i] === 0x0a && ++nl >= maxLines) return i; return buf.length; }
	for (let i = buf.length - 1; i >= 0; i--) if (buf[i] === 0x0a && ++nl >= maxLines) return i + 1;
	return 0;
}
const resolvePath = (raw: unknown, cwd?: string) => typeof raw === "string" && raw.trim()
	? (path.isAbsolute(raw.trim()) ? path.normalize(raw.trim()) : path.resolve(cwd || process.cwd(), raw.trim())) : null;
const logsDir = () => {
	const pref = process.env.GEN2_TOOL_LOGS_DIR || "/scratch/tool-logs";
	try { fs.mkdirSync(pref, { recursive: true }); fs.accessSync(pref, fs.constants.W_OK); return pref; }
	catch { const fb = path.join(os.tmpdir(), "gen2-tool-logs"); fs.mkdirSync(fb, { recursive: true }); return fb; }
};
export default function (pi: ExtensionAPI) {
	const nb = Number(process.env.GEN2_TOOL_TRUNCATE_BYTES), nl = Number(process.env.GEN2_TOOL_TRUNCATE_LINES);
	const envB = Number.isFinite(nb) && nb > 0 ? Math.max(4096, nb) : null, envL = Number.isFinite(nl) && nl > 0 ? Math.max(50, nl) : null;
	const cache = new Map<string, { absPath: string; mtimeMs: number; size: number; sha: string }>();
	const clear = () => { cache.clear(); };
	pi.on("session_before_compact", clear); pi.on("session_compact", clear); pi.on("session_switch", clear);
	pi.on("tool_result", async (event, ctx) => {
		const wrap = (content: typeof event.content) => event.structuredContent !== undefined ? { content, structuredContent: event.structuredContent } : { content };
		const tool = String(event.toolName || "tool");
		if (tool === "write" || tool === "edit") {
			const p = resolvePath(event.input?.path, ctx?.cwd);
			if (p) for (const [k, e] of cache.entries()) if (e.absPath === p) cache.delete(k);
		}
		if (!Array.isArray(event.content) || !event.content.length) return;
		const texts: string[] = [], others: typeof event.content = [];
		for (const b of event.content) (b.type === "text" && typeof b.text === "string" ? texts.push(b.text) : others.push(b));
		if (!texts.length) return;
		const combined = texts.join("\n"), totalBytes = Buffer.byteLength(combined, "utf-8"), totalLines = combined.split("\n").length;
		if (tool === "read" && !event.isError && !others.length && totalBytes >= 512) {
			const rawPath = typeof event.input?.path === "string" ? event.input.path.trim() : "", absPath = resolvePath(rawPath, ctx?.cwd);
			if (absPath) {
				try {
					const st = fs.statSync(absPath), off = event.input?.offset ?? "", lim = event.input?.limit ?? "";
					const key = `${absPath}\0${String(off)}\0${String(lim)}`, sha = crypto.createHash("sha256").update(combined, "utf-8").digest("hex");
					const prev = cache.get(key);
					if (prev && prev.mtimeMs === st.mtimeMs && prev.size === st.size && prev.sha === sha) {
						const rp = [off !== "" ? `offset=${off}` : "", lim !== "" ? `limit=${lim}` : ""].filter(Boolean);
						return wrap([{ type: "text", text: `[Duplicate read skipped: ${rawPath}${rp.length ? ` (${rp.join(",")})` : ""}, ${totalBytes}B/${totalLines}L unchanged (size=${st.size}); identical content already in current context window.]` }]);
					}
					if (cache.size >= 256) { const old = cache.keys().next().value; if (old !== undefined) cache.delete(old); }
					cache.set(key, { absPath, mtimeMs: st.mtimeMs, size: st.size, sha });
				} catch {}
			}
		}
		const bud = resolveBudget(tool, envB, envL);
		if (totalBytes <= bud.maxBytes && totalLines <= bud.maxLines) return;
		const logPath = path.join(logsDir(), `${Date.now()}-${tool.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 32)}-${crypto.randomBytes(3).toString("hex")}.log`);
		let saved = "Full output spill skipped (log path unavailable)";
		try { fs.writeFileSync(logPath, combined, "utf-8"); saved = `Full output saved to: ${logPath}`; } catch {}
		const buf = Buffer.from(combined, "utf-8");
		const hasErr = bud.errorTailBytes !== undefined && ERR_RE.test(sliceUtf8(buf, 12288, true).toString("utf-8"));
		const fmt = (o: number) => `... [Output truncated by Gen2 runtime: ${totalBytes.toLocaleString()} bytes / ${totalLines} lines total; ${o.toLocaleString()} bytes omitted. ${saved}] ...`;
		const probeB = Buffer.byteLength(`\n\n${fmt(totalBytes)}\n\n`, "utf-8");
		const cBud = Math.max(0, Math.min(bud.maxBytes, totalBytes > probeB + 32 ? totalBytes : bud.maxBytes) - probeB);
		const wantT = hasErr && bud.errorTailBytes !== undefined ? bud.errorTailBytes : bud.tailBytes;
		let headB: number, tailB: number;
		if (hasErr && bud.errorTailBytes !== undefined) { tailB = Math.min(wantT, cBud); headB = Math.min(bud.headBytes, Math.max(0, cBud - tailB)); }
		else { const s = Math.max(1, bud.headBytes + wantT); headB = cBud >= s ? bud.headBytes : Math.floor((cBud * bud.headBytes) / s); tailB = cBud >= s ? wantT : Math.max(0, cBud - headB); }
		const maxCL = Math.max(2, bud.maxLines - 3), headL = Math.max(1, Math.min(maxCL - 1, Math.floor((maxCL * headB) / Math.max(1, headB + tailB)))), tailL = Math.max(1, maxCL - headL);
		const hS = sliceUtf8(buf.subarray(0, findLineBound(buf, headL, false)), headB, false);
		const tp = buf.subarray(hS.length + (hS.length < buf.length && buf[hS.length] === 0x0a ? 1 : 0));
		const tS = !tp.length || tailB <= 0 || tailL <= 0 ? Buffer.alloc(0) : sliceUtf8(tp.subarray(findLineBound(tp, tailL, true)), tailB, true);
		const head = hS.toString("utf-8"), tail = tS.toString("utf-8"), notice = fmt(Math.max(0, totalBytes - hS.length - tS.length));
		return wrap([...others, { type: "text", text: head && tail ? `${head}\n\n${notice}\n\n${tail}` : head ? `${head}\n\n${notice}` : tail ? `${notice}\n\n${tail}` : notice }]);
	});
}
