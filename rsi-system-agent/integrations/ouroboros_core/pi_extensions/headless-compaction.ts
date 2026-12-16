import * as fs from "node:fs";
import * as net from "node:net";
import * as path from "node:path";
import { uuidv7 } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
const SNAPSHOT_HEADER = "## Preserved Run State Snapshot";
const MAX_SNAP = 2000, MAX_COMBINED = 8000, MAX_EXCERPT = 1200, MAX_NOTES = 700, MAX_FALS = 500;
export const DEFAULT_LEDGER_PACK_FRACTION = 0.55;
const LEDGER_PACK_LEGEND = "[C] = assistant tool calls; [R] = tool result.\n\n";
const LEDGER_PACK_LABELS = new Map<string, readonly [string, string]>([
	["assistant", ["[Assistant tool calls]: ", "[C] "]],
	["toolResult", ["[Tool result]: ", "[R] "]],
]);
type Budget = { notesChars: number; falsifiedChars: number; totalSnapshotChars: number; summaryMaxTokens: number };
type LedgerKind = "NOTES" | "FALSIFIED";
type LedgerRow = { i: number; j: number; call: any; kind: LedgerKind };
type LedgerPackOrder = "ledger" | "recent" | "small";
type LedgerPackOptions = { fraction?: number; order?: LedgerPackOrder; check?: boolean };
type LedgerPackResult = { text: string; messages: any[]; restored: string[] };
export function hostSocketCall(operation: string, data: Record<string, unknown> = {}, timeoutMs = 1200): Promise<any | null> {
	const sockPath = process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
	if (!sockPath || !fs.existsSync(sockPath)) return Promise.resolve(null);
	return new Promise((resolve) => {
		let settled = false, buf = "";
		const done = (v: any | null) => { if (!settled) { settled = true; clearTimeout(t); s.destroy(); resolve(v); } };
		const doneJ = (raw: string) => { try { done(JSON.parse(raw)); } catch { done(null); } };
		const s = net.createConnection({ path: sockPath }), t = setTimeout(() => done(null), timeoutMs); t.unref();
		s.on("connect", () => { try { s.write(JSON.stringify({ operation, data }) + "\n"); } catch { done(null); } });
		s.on("data", (c: Buffer) => { buf += c.toString("utf-8"); const nl = buf.indexOf("\n"); if (nl !== -1) doneJ(buf.slice(0, nl)); });
		s.on("error", () => done(null));
		s.on("end", () => doneJ(!settled && buf.trim() ? buf.trim() : ""));
	});
}
function computeBudget(model: any): Budget {
	const cw = typeof model?.contextWindow === "number" && model.contextWindow > 0 ? model.contextWindow : 200000;
	const mo = typeof model?.maxTokens === "number" && model.maxTokens > 0 ? model.maxTokens : 4096;
	let res = Math.max(1024, Math.min(Math.floor((cw * 18) / 100), Math.floor(cw / 2)));
	let keep = Math.min(20000, Math.max(1024, Math.floor(Math.max(1024, cw - res) / 4)));
	try {
		const sp = path.join(process.env.PI_CODING_AGENT_DIR || "/scratch/pi", "settings.json");
		const c = fs.existsSync(sp) ? JSON.parse(fs.readFileSync(sp, "utf-8"))?.compaction : null;
		if (c && typeof c === "object") {
			if (typeof c.reserveTokens === "number" && c.reserveTokens > 0) res = c.reserveTokens;
			if (typeof c.keepRecentTokens === "number" && c.keepRecentTokens > 0) keep = c.keepRecentTokens;
		}
	} catch {}
	const rem = Math.max(512, cw - res - keep), snap = Math.min(MAX_SNAP, Math.max(256, Math.floor(rem * 0.35)));
	const body = Math.max(0, snap - 400), fals = Math.min(MAX_FALS, Math.floor(body * 0.42));
	return { falsifiedChars: fals, notesChars: Math.min(MAX_NOTES, Math.max(0, body - fals)), totalSnapshotChars: snap, summaryMaxTokens: Math.max(256, Math.min(4096, mo, Math.floor(rem * 0.35))) };
}
function clipCP(text: string, maxC: number, mode: "head" | "tail" | "both", hT = 250, tT = 350): string {
	if (maxC <= 0) return "";
	const raw = mode === "both" ? text : text.trim(), cs = Array.from(raw);
	if (cs.length <= maxC) return raw;
	if (mode === "head") { const suf = "\n...(truncated)...", sl = Array.from(suf).length; return maxC <= sl + 4 ? cs.slice(0, maxC).join("") : cs.slice(0, maxC - sl).join("").trimEnd() + suf; }
	if (mode === "tail") { const pre = "...(truncated head)...\n"; return pre + cs.slice(cs.length - Math.max(1, maxC - Array.from(pre).length)).join("").trim(); }
	const mk = `\n...[omitted ~${Math.max(0, cs.length - maxC)} chars]...\n`, avail = Math.max(2, maxC - Array.from(mk).length);
	const hk = Math.max(1, Math.min(avail - 1, Math.round((avail * hT) / Math.max(1, hT + tT))));
	return cs.slice(0, hk).join("") + mk + cs.slice(cs.length - Math.max(1, avail - hk)).join("");
}
function slimArgs(args: unknown, maxC = 400): Record<string, unknown> {
	if (!args || typeof args !== "object" || Array.isArray(args)) return {};
	const src = args as Record<string, unknown>;
	if (Array.from(Object.entries(src).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")).length <= maxC) return src;
	const out: Record<string, unknown> = {}, pv = typeof src.path === "string" ? src.path : typeof src.file_path === "string" ? src.file_path : null;
	if (pv !== null) out.path = Array.from(pv).length > 140 ? clipCP(pv, 140, "tail") : pv;
	const keys = Object.keys(src).filter((k) => k !== "path" && k !== "file_path");
	const perK = Math.max(40, Math.floor(Math.max(60, maxC - (out.path ? Array.from(`path=${JSON.stringify(out.path)}, `).length : 0)) / Math.max(1, keys.length)));
	for (const k of keys) {
		const v = src[k], vb = Math.max(24, perK - Array.from(k).length - 6);
		if (typeof v === "string") out[k] = clipCP(v, vb, "both", Math.max(10, Math.floor(vb * 0.45)), Math.max(10, vb - Math.floor(vb * 0.45)));
		else { const enc = JSON.stringify(v); out[k] = enc && Array.from(enc).length > vb ? clipCP(enc, vb, "both", Math.floor(vb * 0.5), Math.floor(vb * 0.5)) : v; }
	}
	return out;
}
export function preSlim(msgs: any[]): any[] {
	return msgs.map((m) => {
		if (!m || typeof m !== "object") return m;
		if (m.role === "toolResult") {
			if (typeof m.content === "string") { const s = clipCP(m.content, 600, "both"); return s === m.content ? m : { ...m, content: s }; }
			if (Array.isArray(m.content)) {
				const ts: string[] = [], os: any[] = [];
				for (const p of m.content) (p?.type === "text" && typeof p.text === "string" ? ts.push(p.text) : os.push(p));
				if (!ts.length) return m;
				const comb = ts.join("\n"), s = clipCP(comb, 600, "both");
				return s === comb && ts.length === 1 ? m : { ...m, content: [...os, { type: "text", text: s }] };
			}
		} else if (m.role === "assistant" && Array.isArray(m.content)) {
			let ch = false;
			const next = m.content.map((b: any) => { if (b?.type === "toolCall" && (b.name === "write" || b.name === "edit")) { const sa = slimArgs(b.arguments); if (sa !== b.arguments) { ch = true; return { ...b, arguments: sa }; } } return b; });
			return ch ? { ...m, content: next } : m;
		}
		return m;
	});
}
function ledgerKind(call: any): LedgerKind | undefined {
	if (call?.type !== "toolCall" || (call.name !== "edit" && call.name !== "write")) return undefined;
	const p = call.arguments?.path ?? call.arguments?.file_path;
	if (typeof p !== "string") return undefined;
	const m = /^(?:\/work\/|\.\/)?(NOTES|FALSIFIED)\.md$/.exec(p);
	return m ? (m[1] as LedgerKind) : undefined;
}
export function confirmedLedgerCalls(messages: any[]): LedgerRow[] {
	const calls = new Map<string, { i: number; j: number; call: any } | null>();
	const results = new Map<string, { i: number; m: any } | null>();
	const add = <T,>(map: Map<string, T | null>, id: unknown, item: T) => {
		if (typeof id === "string" && id) map.set(id, map.has(id) ? null : item);
	};
	messages.forEach((m, i) => {
		if (!m || typeof m !== "object") return;
		if (m.role === "toolResult") add(results, m.toolCallId, { i, m });
		if (m.role === "assistant" && Array.isArray(m.content)) {
			m.content.forEach((call: any, j: number) => {
				if (call?.type === "toolCall") add(calls, call.id, { i, j, call });
			});
		}
	});
	const rows: LedgerRow[] = [];
	for (const [id, x] of calls) {
		const y = results.get(id);
		if (!x || !y || y.i <= x.i || y.m.isError !== false || y.m.toolName !== x.call.name) continue;
		const kind = ledgerKind(x.call);
		if (kind) rows.push({ ...x, kind });
	}
	return rows;
}
function frameConversation(messages: any[], serialize: (msgs: any[]) => string): string | null {
	const chunks: string[] = [];
	for (const m of messages) {
		const s = serialize([m]);
		if (!s) continue;
		const tags = LEDGER_PACK_LABELS.get(m?.role);
		if (!tags) { chunks.push(s); continue; }
		const [longTag, shortTag] = tags;
		if (m.role === "assistant") {
			const content = Array.isArray(m.content) ? m.content.filter((b: any) => b?.type === "toolCall") : [];
			if (!content.length) { chunks.push(s); continue; }
			const calls = serialize([{ ...m, content }]);
			if (!calls.startsWith(longTag) || !s.endsWith(calls)) return null;
			chunks.push(s.slice(0, -calls.length) + shortTag + calls.slice(longTag.length));
		} else {
			if (!s.startsWith(longTag)) return null;
			chunks.push(shortTag + s.slice(longTag.length));
		}
	}
	return LEDGER_PACK_LEGEND + chunks.join("\n\n");
}
export function planLedgerPack(raw: any[], slim: any[], serialize: (msgs: any[]) => string): (opts?: LedgerPackOptions) => LedgerPackResult {
	const base = serialize(slim);
	const unchanged: LedgerPackResult = { text: base, messages: slim, restored: [] };
	const single = (call: any) => serialize([{ role: "assistant", content: [call] }]);
	const changes: Array<LedgerRow & { delta: number }> = [];
	for (const row of confirmedLedgerCalls(raw)) {
		const slimBlock = slim[row.i]?.content?.[row.j];
		if (!slimBlock) continue;
		const before = single(slimBlock), after = single(row.call);
		if (before !== after) changes.push({ ...row, delta: Buffer.byteLength(after) - Buffer.byteLength(before) });
	}
	if (!changes.length) return () => unchanged;
	const packed = frameConversation(slim, serialize);
	if (packed === null) return () => unchanged;
	const saved = Buffer.byteLength(base) - Buffer.byteLength(packed);
	return ({ fraction = DEFAULT_LEDGER_PACK_FRACTION, order = "ledger", check = true }: LedgerPackOptions = {}): LedgerPackResult => {
		let balance = Math.floor(saved * fraction);
		if (!(balance > 0)) return unchanged;
		const rows = changes.slice();
		if (order === "recent") rows.reverse();
		else rows.sort((a, b) => (order === "ledger" ? Number(b.kind === "FALSIFIED") - Number(a.kind === "FALSIFIED") : 0) || a.delta - b.delta || b.i - a.i || b.j - a.j);
		const messages = slim.slice(), restored: string[] = [];
		for (const { i, j, call, delta } of rows) {
			if (delta > balance) continue;
			const content = messages[i].content.slice();
			content[j] = call;
			messages[i] = { ...messages[i], content };
			restored.push(call.id);
			balance -= delta;
		}
		if (!restored.length) return unchanged;
		const text = frameConversation(messages, serialize);
		if (!text || Buffer.byteLength(text) > Buffer.byteLength(base) || Array.from(text).length > Array.from(base).length) return unchanged;
		if (check) {
			const expanded = text.slice(LEDGER_PACK_LEGEND.length).replace(/^(\[C\]|\[R\]) /gm, (_, tag) => (tag === "[C]" ? "[Assistant tool calls]: " : "[Tool result]: "));
			if (expanded !== serialize(messages)) return unchanged;
		}
		return { text, messages, restored };
	};
}
export function serializeWithLedgerPack(raw: any[], slim: any[], serialize: (msgs: any[]) => string, opts: LedgerPackOptions = {}): string {
	try {
		return planLedgerPack(raw, slim, serialize)(opts).text;
	} catch {
		return serialize(slim);
	}
}
const stripSnap = (t: string | undefined) => !t || typeof t !== "string" ? "" : (t.includes(SNAPSHOT_HEADER) ? t.slice(0, t.indexOf(SNAPSHOT_HEADER)) : t).trim();
function readTailChars(fp: string, maxC: number, maxB = MAX_EXCERPT): string {
	try {
		if (maxC <= 0 || maxB <= 0 || !fs.existsSync(fp)) return "";
		const raw = fs.readFileSync(fp, "utf-8").trim(), cs = Array.from(raw);
		if (!raw || (cs.length <= maxC && Buffer.byteLength(raw, "utf-8") <= maxB)) return raw;
		const pre = "...(truncated head)...\n", cCap = Math.max(1, maxC - Array.from(pre).length), bCap = Math.max(1, maxB - Buffer.byteLength(pre, "utf-8")), picked: string[] = [];
		for (let i = cs.length - 1, used = 0; i >= 0 && picked.length < cCap; i--) { const b = Buffer.byteLength(cs[i], "utf-8"); if (used + b > bCap) break; picked.push(cs[i]); used += b; }
		return pre + picked.reverse().join("").trim();
	} catch { return ""; }
}
function activeJobsLine(root: string, label: string, fmt: (m: any, d: string) => string | null): string | null {
	try {
		if (!fs.existsSync(root)) return null;
		const act: string[] = [];
		for (const e of fs.readdirSync(root, { withFileTypes: true })) {
			if (!e.isDirectory()) continue;
			const mp = path.join(root, e.name, "meta.json");
			if (fs.existsSync(mp)) try { const s = fmt(JSON.parse(fs.readFileSync(mp, "utf-8")), e.name); if (s) act.push(s); } catch {}
		}
		return act.length ? `- Active ${label} (${act.length}): ${act.slice(0, 6).join(", ")}${act.length > 6 ? ` +${act.length - 6} more` : ""}` : null;
	} catch { return null; }
}
async function buildSnapshot(budget?: Budget): Promise<string> {
	const cap = budget ? Math.min(MAX_SNAP, budget.totalSnapshotChars) : MAX_SNAP, hdr: string[] = [SNAPSHOT_HEADER];
	const st = await hostSocketCall("status", { compact: true });
	if (st && typeof st === "object") {
		if (typeof st.remaining_sec === "number") hdr.push(`- Remaining research time: ${st.remaining_sec}s (~${Math.round(st.remaining_sec / 60)}m)`);
		if (typeof st.eval_intake_open === "boolean") hdr.push(`- Eval intake open: ${st.eval_intake_open} (closes in ${st.eval_intake_closes_in_sec ?? "?"}s)`);
		if (st.dev_champion && typeof st.dev_champion === "object") hdr.push(`- Current best dev candidate: ${st.dev_champion.id} (dev_score=${st.dev_champion.dev_score}, state=${st.dev_champion.state})`);
	}
	const subL = activeJobsLine(process.env.GEN2_SUBAGENTS_DIR || "/scratch/subagents", "subagents", (m, d) =>
		m?.status === "running" || m?.slot_held === true ? `${m.job_id || d}(${typeof m.agent === "string" ? m.agent : "subagent"}, turns=${typeof m.turns === "number" ? m.turns : 0}${m.last_tool ? `, last=${m.last_tool}` : ""})` : null);
	if (subL) hdr.push(subL);
	const bgL = activeJobsLine(process.env.GEN2_BG_JOBS_DIR || "/scratch/bg-jobs", "bg jobs", (m, d) => m?.status === "running" ? String(m.job_id || d) : null);
	if (bgL) hdr.push(bgL);
	const wd = process.env.GEN2_WORK_DIR || "/work", fPath = path.join(wd, "FALSIFIED.md"), nPath = path.join(wd, "NOTES.md");
	const hasF = fs.existsSync(fPath), hasN = fs.existsSync(nPath);
	if (hasF || hasN) hdr.push(`- Research ledgers on disk: ${[hasF && "/work/FALSIFIED.md", hasN && "/work/NOTES.md"].filter(Boolean).join(", ")}`);
	const evList = await hostSocketCall("eval.list");
	if (Array.isArray(evList?.evals)) {
		const scored = evList.evals.filter((e: any) => e?.state === "scored").slice(-10).map((e: any) => `${e.id}: dev=${e.dev_score}${e.delivery?.probe_ok === false ? " (probe_FAIL)" : ""}`);
		const avail = cap - Array.from(hdr.join("\n")).length - 1, picked: string[] = [];
		if (scored.length && avail > 32) {
			for (let i = scored.length - 1; i >= 0; i--) { const c = [scored[i], ...picked]; if (Array.from(`- Scored candidates (latest ${c.length}): ${c.join(", ")}`).length <= avail) picked.unshift(scored[i]); else break; }
			if (picked.length) hdr.push(`- Scored candidates (latest ${picked.length}): ${picked.join(", ")}`);
		}
	}
	const hBlock = hdr.join("\n");
	if (Array.from(hBlock).length > cap) return clipCP(hBlock, cap, "head");
	const secs = [hBlock];
	let remC = Math.max(0, cap - Array.from(hBlock).length), remB = MAX_EXCERPT;
	const fH = "\n\n### /work/FALSIFIED.md (Preserved Falsified Ledger)\n```markdown\n", nH = "\n\n### /work/NOTES.md (Latest Excerpt)\n```markdown\n", cl = "\n```";
	const fOv = Array.from(fH + cl).length, nOv = Array.from(nH + cl).length, space = Math.max(0, remC - (hasF ? fOv : 0) - (hasN ? nOv : 0));
	const fBud = hasF ? Math.min(budget ? budget.falsifiedChars : MAX_FALS, hasN ? Math.floor(space * 0.42) : space) : 0;
	const nBud = hasN ? Math.min(budget ? budget.notesChars : MAX_NOTES, hasF ? Math.max(0, space - fBud) : space) : 0;
	for (const [ok, fp, head, ov, bud, bCap] of [[hasF, fPath, fH, fOv, fBud, hasN ? Math.min(500, remB) : remB], [hasN, nPath, nH, nOv, Math.min(nBud, Math.max(0, remC - nOv)), remB]] as const) {
		if (!ok || bud < 32 || remB < 32) continue;
		const txt = readTailChars(fp, bud, Math.min(bCap, remB));
		if (txt) { const blk = `${head}${txt}${cl}`, bl = Array.from(blk).length; if (bl <= remC) { secs.push(blk); remC -= bl; remB = Math.max(0, remB - Buffer.byteLength(txt, "utf-8")); } }
	}
	const out = secs.join("");
	return Array.from(out).length > cap ? clipCP(out, cap, "head") : out;
}
export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		if (!ctx.model) return;
		const { preparation: { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary }, signal } = event;
		const all = [...messagesToSummarize, ...turnPrefixMessages];
		if (!all.length) return;
		const bud = computeBudget(ctx.model), snap = await buildSnapshot(bud), prev = stripSnap(previousSummary);
		const fb = () => ({ compaction: { summary: snap, firstKeptEntryId, tokensBefore } });
		const rawLlm = convertToLlm(all);
		const packedConv = serializeWithLedgerPack(rawLlm, preSlim(rawLlm), serializeConversation);
		const prompt = `Summarize this autonomous ML research session concisely in structured Markdown so work can continue seamlessly.${prev ? `\n\nPrevious session summary:\n${prev}` : ""}\n\nMust preserve:\n1. Current best candidate ID, dev score, delivery/probe status, and exact checkpoint/code paths\n2. Every evaluated experiment and falsified hypothesis from /work/FALSIFIED.md (hypothesis, applicability scope, measured score delta, failure reason if any)\n3. Key data/contract findings and remaining work/next steps\n4. Any active background jobs or subagents\n\n<conversation>\n${packedConv}\n</conversation>`;
		try {
			const resp = await ctx.modelRegistry.complete(ctx.model, { messages: [{ role: "user" as const, content: [{ type: "text" as const, text: prompt }], timestamp: Date.now() }] }, { maxTokens: bud.summaryMaxTokens, signal, cacheRetention: "none", sessionId: uuidv7() });
			const body = stripSnap(resp.content.filter((c): c is { type: "text"; text: string } => c.type === "text").map((c) => c.text).join("\n"));
			if (!body) return fb();
			const capBody = clipCP(body, Math.max(0, MAX_COMBINED - Array.from(snap).length - 2), "head");
			return { compaction: { summary: capBody ? `${capBody}\n\n${snap}` : snap, firstKeptEntryId, tokensBefore, usage: resp.usage } };
		} catch { return fb(); }
	});
}
