import { spawn, type ChildProcess } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
type BgState = "running" | "completed" | "failed" | "timeout" | "stopped";
export interface DirectorBridge {
	watchersSuppressed?: boolean; shutdownSignaled?: boolean; busyProbes?: Set<() => Record<string, unknown>>;
	watcherControllers?: Set<{ pause: () => void; resume: () => void }>; wakeupCallbacks?: Set<() => void>;
	seenTerminalEvals?: Set<string>; seenTerminalDrs?: Set<string>; evalBaselineLoaded?: boolean; drBaselineLoaded?: boolean;
}
export const DIRECTOR_BRIDGE_KEY = Symbol.for("gen2.director.bridge");
const TERM_EVAL = new Set(["scored", "error", "timeout", "cancelled"]), TERM_DR = new Set(["completed", "failed", "error", "cancelled"]);
export const getDirectorBridge = (): DirectorBridge | null => { const r = (globalThis as Record<symbol, unknown>)[DIRECTOR_BRIDGE_KEY]; return r && typeof r === "object" ? (r as DirectorBridge) : null; };
export const resolveWritableDir = (envVar: string, defDir: string, fbName: string): string => {
	const pref = process.env[envVar] || defDir;
	try { fs.mkdirSync(pref, { recursive: true }); fs.accessSync(pref, fs.constants.W_OK); return pref; }
	catch { const fb = path.join(os.tmpdir(), fbName); fs.mkdirSync(fb, { recursive: true }); return fb; }
};
export const readDiskJobMeta = (rootDir: string, jobId: string): Record<string, unknown> | null => {
	const mp = path.join(rootDir, jobId, "meta.json");
	if (!fs.existsSync(mp)) return null;
	try { const p = JSON.parse(fs.readFileSync(mp, "utf-8")); return p && typeof p === "object" ? p : null; } catch { return null; }
};
export const formatErrorMessage = (err: unknown) => err instanceof Error ? err.message : String(err);
export const jsonToolResult = <T>(payload: T, opts?: { isError?: boolean; pretty?: boolean; details?: unknown }) => {
	const res: any = { content: [{ type: "text" as const, text: JSON.stringify(payload, null, (opts?.pretty ?? true) ? 2 : undefined) }], details: opts && "details" in opts ? opts.details : payload };
	if (opts?.isError) res.isError = true;
	return res;
};
export async function waitBeforeSettle(pi: ExtensionAPI, ctx: ExtensionContext, bridge: DirectorBridge | null, shouldStop: () => boolean, wakeEvents: readonly string[] = ["gen2:wakeup"]): Promise<void> {
	if (shouldStop()) return;
	await new Promise<void>((resolve) => {
		let done = false; const unsubs: Array<() => void> = [];
		const finish = () => { if (!done) { done = true; clearInterval(poll); for (const u of unsubs) u(); bridge?.wakeupCallbacks?.delete(finish); ctx.signal?.removeEventListener("abort", finish); resolve(); } };
		for (const ev of wakeEvents) { const u = pi.events.on(ev, finish); if (typeof u === "function") unsubs.push(u); }
		bridge?.wakeupCallbacks?.add(finish); ctx.signal?.addEventListener("abort", finish, { once: true });
		const poll = setInterval(() => { if (shouldStop()) finish(); }, 250); poll.unref();
	});
}
export function writeJsonAtomic(filePath: string, data: unknown): void {
	try { fs.mkdirSync(path.dirname(filePath), { recursive: true }); const tmp = `${filePath}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.tmp`; fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf-8"); fs.renameSync(tmp, filePath); } catch {}
}
export function killProcessGroup(pid: number | null, immediate = false): void {
	if (!pid || pid <= 0) return;
	const send = (sig: NodeJS.Signals) => { try { process.kill(-pid, sig); return true; } catch { try { process.kill(pid, sig); return true; } catch { return false; } } };
	if (send(immediate ? "SIGKILL" : "SIGTERM") && !immediate) setTimeout(() => { send("SIGKILL"); }, 3000).unref();
}
export function hostSocketCall(operation: string, data: Record<string, unknown> = {}, timeoutMs = 1500): Promise<any | null> {
	const sp = process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
	if (!sp || !fs.existsSync(sp)) return Promise.resolve(null);
	return new Promise((resolve) => {
		let settled = false, buf = "";
		const done = (v: any | null) => { if (!settled) { settled = true; clearTimeout(t); s.destroy(); resolve(v); } };
		const doneJ = (raw: string) => { try { done(JSON.parse(raw)); } catch { done(null); } };
		const s = net.createConnection({ path: sp }), t = setTimeout(() => done(null), timeoutMs); t.unref();
		s.on("connect", () => { try { s.write(JSON.stringify({ operation, data }) + "\n"); } catch { done(null); } });
		s.on("data", (c: Buffer) => { buf += c.toString("utf-8"); const nl = buf.indexOf("\n"); if (nl !== -1) doneJ(buf.slice(0, nl)); });
		s.on("error", () => done(null));
		s.on("end", () => doneJ(!settled && buf.trim() ? buf.trim() : ""));
	});
}
export function readTailLines(filePath: string, maxLines: number, maxReadBytes = 65536, reqComplete = false): string[] {
	try {
		if (!fs.existsSync(filePath)) return [];
		const st = fs.statSync(filePath), rb = Math.min(st.size, maxReadBytes), fd = fs.openSync(filePath, "r"), buf = Buffer.alloc(rb);
		try { fs.readSync(fd, buf, 0, rb, Math.max(0, st.size - rb)); } finally { fs.closeSync(fd); }
		let raw = buf.toString("utf-8");
		if (st.size > rb) { const nl = raw.indexOf("\n"); if (nl < 0) { if (reqComplete) return []; } else raw = raw.slice(nl + 1); }
		return raw.split(/\r?\n/).filter(Boolean).slice(-Math.max(1, maxLines));
	} catch { return []; }
}
const bgRoot = () => resolveWritableDir("GEN2_BG_JOBS_DIR", "/scratch/bg-jobs", "gen2-bg-jobs");
const notesPath = () => process.env.GEN2_INBOX_NOTES || "/inputs/gen2/inbox/notes.jsonl";
const deliveredPath = () => { try { const d = getAgentDir(); fs.mkdirSync(d, { recursive: true }); return path.join(d, "delivered-notes.json"); } catch { return path.join(os.tmpdir(), "gen2-delivered-notes.json"); } };
const readTail = (fp: string, n: number, maxB = 8192) => { const s = readTailLines(fp, n, Math.max(maxB, 32768)).join("\n").trim(); return s.length > maxB ? s.slice(-maxB) : s; };
const normBg = (m: Record<string, unknown>) => ({ ...m, status: m.status === "running" ? "stopped" : m.status, from_previous_session: true });
const serBg = (j: any) => ({ job_id: j.jobId, command: j.command.slice(0, 500), cwd: j.cwd, status: j.status, pid: j.pid, exit_code: j.exitCode, signal: j.signal, started_at: Number(j.startedAt.toFixed(3)), finished_at: j.finishedAt !== null ? Number(j.finishedAt.toFixed(3)) : null, elapsed_sec: Number(Math.max(0, (j.finishedAt ?? Date.now() / 1000) - j.startedAt).toFixed(2)), log_path: j.logPath });
function fmtEvent(kind: "eval" | "dr", r: any): string {
	if (kind === "dr") return [`[host_event:dr] job_id=${r.job_id ?? r.id ?? "unknown"} status=${r.status ?? r.state ?? "unknown"}`, r.provider && `provider=${r.provider}`, r.report_path && `report=${r.report_path}`, r.error && `error=${r.error}`, r.topic && `topic=${String(r.topic).slice(0, 160)}`].filter(Boolean).join(" ");
	const d = r.delivery, t = r.telemetry;
	const p = [`[host_event:eval] eval_id=${r.id ?? "unknown"} state=${r.state ?? "unknown"}`, typeof r.dev_score === "number" && `dev_score=${r.dev_score}`, typeof r.proxy_score === "number" && `proxy_score=${r.proxy_score}`, d && typeof d === "object" && ("probe_ok" in d ? `probe_ok=${d.probe_ok}` : "delivery_ready" in d ? `delivery_ready=${d.delivery_ready}` : ""), d?.failure_reason && `failure_reason=${d.failure_reason}`, r.error && `error=${r.error}`, typeof t?.eval_wall_sec === "number" && `eval_wall=${t.eval_wall_sec}s`, typeof t?.probe_wall_sec === "number" && `probe_wall=${t.probe_wall_sec}s`, typeof t?.peak_vram_mb === "number" && `peak_vram_mb=${t.peak_vram_mb}`].filter(Boolean).join(" ");
	return p + (t?.error_slices && typeof t.error_slices === "object" ? `\nerror_slices: ${JSON.stringify(t.error_slices)}` : "") + (r.note ? `\nnote: ${String(r.note).slice(0, 240)}` : "");
}
export default function (pi: ExtensionAPI) {
	const bridge = getDirectorBridge(), bgJobs = new Map<string, any>();
	const seenE = bridge?.seenTerminalEvals ?? new Set<string>(), seenD = bridge?.seenTerminalDrs ?? new Set<string>();
	const delivered = (() => { try { const d = JSON.parse(fs.readFileSync(deliveredPath(), "utf-8")); return new Set<string>(Array.isArray(d?.delivered_ids) ? d.delivered_ids.filter((x: unknown) => typeof x === "string") : []); } catch { return new Set<string>(); } })();
	let evalBase = Boolean(bridge?.evalBaselineLoaded), drBase = Boolean(bridge?.drBaselineLoaded);
	let shuttingDown = false, finishReq = false, polling = false, paused = Boolean(bridge?.watchersSuppressed);
	let pollTimer: ReturnType<typeof setInterval> | null = null, inboxWatch: fs.FSWatcher | null = null;
	const wake = (source: string, id?: string) => { try { pi.events.emit("gen2:wakeup", { source, id }); } catch {} };
	const checkNotes = () => {
		if (shuttingDown || paused || bridge?.watchersSuppressed || !fs.existsSync(notesPath())) return;
		let raw = ""; try { raw = fs.readFileSync(notesPath(), "utf-8"); } catch { return; }
		const fresh: any[] = [];
		for (const l of raw.split(/\r?\n/)) { if (!l.trim()) continue; try { const n = JSON.parse(l); if (typeof n?.note_id === "string" && n.note_id && !delivered.has(n.note_id)) { delivered.add(n.note_id); fresh.push(n); } } catch {} }
		if (fresh.length) writeJsonAtomic(deliveredPath(), { delivered_ids: Array.from(delivered).sort(), updated_at: Number((Date.now() / 1000).toFixed(3)) });
		for (const n of fresh) {
			const content = `[Owner Note ${n.note_id}${n.ts_utc ? ` (${n.ts_utc})` : ""} from ${n.sender || "owner"}]\n${String(n.text || "").trim()}\n\n(Run \`rsi inbox --ack ${n.note_id}\` to acknowledge.)`;
			try { pi.sendMessage({ customType: "owner_note", content, display: true, details: n }, { triggerTurn: true, deliverAs: "steer" }); wake("owner_note", n.note_id); } catch {}
		}
	};
	const procBatch = (rows: any[] | undefined, kind: "eval" | "dr", states: Set<string>, seen: Set<string>, loaded: boolean, mark: () => void, notifyEx: boolean) => {
		if (!Array.isArray(rows)) return;
		const gid = (r: any) => kind === "eval" ? (typeof r?.id === "string" ? r.id : "") : String(r?.job_id ?? r?.id ?? "");
		const gst = (r: any) => String(kind === "eval" ? (r?.state ?? "") : (r?.status ?? r?.state ?? ""));
		if (!loaded) { mark(); if (!notifyEx) for (const r of rows) { const id = kind === "eval" ? (r?.id ? String(r.id) : "") : gid(r); if (id && states.has(gst(r))) seen.add(id); } }
		for (const r of rows) {
			const id = gid(r);
			if (!id || !states.has(gst(r)) || seen.has(id) || shuttingDown || paused || bridge?.watchersSuppressed) continue;
			seen.add(id);
			try { pi.sendMessage({ customType: "host_event", content: fmtEvent(kind, r), display: true, details: { kind, ...r } }, { triggerTurn: true, deliverAs: "followUp" }); wake(kind === "eval" ? "host_eval" : "host_dr", id); } catch {}
		}
	};
	const poll = async () => {
		if (shuttingDown || polling || paused || bridge?.watchersSuppressed) return;
		polling = true;
		try {
			checkNotes();
			const ex = process.env.GEN2_NOTIFY_EXISTING_ON_START === "1";
			procBatch((await hostSocketCall("eval.list", {}))?.evals, "eval", TERM_EVAL, seenE, evalBase, () => { evalBase = true; if (bridge) bridge.evalBaselineLoaded = true; }, ex);
			procBatch((await hostSocketCall("dr.list", {}))?.jobs, "dr", TERM_DR, seenD, drBase, () => { drBase = true; if (bridge) bridge.drBaselineLoaded = true; }, ex);
		} finally { polling = false; }
	};
	const stopWatch = () => { if (pollTimer) { clearInterval(pollTimer); pollTimer = null; } if (inboxWatch) { try { inboxWatch.close(); } catch {} inboxWatch = null; } };
	const startWatch = () => {
		if (pollTimer || shuttingDown || paused || bridge?.watchersSuppressed) return;
		void poll();
		pollTimer = setInterval(() => { void poll(); }, Math.max(150, Number(process.env.GEN2_EVENT_POLL_MS) || 2500)); pollTimer.unref();
		const dir = path.dirname(notesPath());
		try { if (fs.existsSync(dir)) { inboxWatch = fs.watch(dir, (_e, fn) => { if (!fn || fn === path.basename(notesPath())) checkNotes(); }); inboxWatch.on("error", () => {}); } } catch {}
	};
	const busyProbe = () => ({ runningBgIds: Array.from(bgJobs.values()).filter((j) => j.status === "running").map((j) => j.jobId), finishRequested: finishReq });
	const watchCtrl = { pause: () => { paused = true; stopWatch(); }, resume: () => { paused = false; if (!shuttingDown) startWatch(); } };
	bridge?.busyProbes?.add(busyProbe); bridge?.watcherControllers?.add(watchCtrl);
	const stopBg = (j: any, imm: boolean) => {
		if (j.timeoutTimer) { clearTimeout(j.timeoutTimer); j.timeoutTimer = null; }
		if (j.status !== "running") return false;
		j.stopRequested = true; killProcessGroup(j.pid, imm); j.status = "stopped"; j.finishedAt = Date.now() / 1000;
		writeJsonAtomic(j.metaPath, serBg(j)); return true;
	};
	const onExit = () => cleanup(true);
	const cleanup = (imm = false) => { shuttingDown = true; process.off("exit", onExit); bridge?.busyProbes?.delete(busyProbe); bridge?.watcherControllers?.delete(watchCtrl); stopWatch(); for (const j of bgJobs.values()) stopBg(j, imm); };
	pi.on("session_start", () => { paused = Boolean(bridge?.watchersSuppressed); startWatch(); });
	pi.on("tool_execution_end", (ev) => { if (ev.toolName === "bash" && /"finish_requested":\s*true/.test(JSON.stringify(ev.result ?? ""))) { finishReq = true; try { pi.events.emit("gen2:finish_requested", {}); } catch {} } });
	pi.on("session_shutdown", () => cleanup(false));
	process.on("exit", onExit);
	pi.on("agent_before_settle", async (_e, ctx) => {
		await waitBeforeSettle(pi, ctx, bridge, () => shuttingDown || Boolean(bridge?.shutdownSignaled) || finishReq || Boolean(ctx.signal?.aborted) || ctx.hasPendingMessages() || !Array.from(bgJobs.values()).some((j) => j.status === "running"));
	});
	pi.registerTool({
		name: "bg_start", label: "Background Command Start", description: "Run a shell command asynchronously with automatic followUp wakeup on exit.",
		parameters: Type.Object({ command: Type.String(), cwd: Type.Optional(Type.String()), env: Type.Optional(Type.Record(Type.String(), Type.String())), timeout_sec: Type.Optional(Type.Number()) }),
		async execute(_id, p, _s, _u, ctx) {
			startWatch();
			const jobId = `bg-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`, jobDir = path.join(bgRoot(), jobId);
			fs.mkdirSync(jobDir, { recursive: true });
			const cwd = p.cwd ? path.resolve(ctx.cwd, p.cwd) : ctx.cwd, logPath = path.join(jobDir, "output.log"), metaPath = path.join(jobDir, "meta.json");
			const sh = fs.existsSync("/bin/bash") ? "/bin/bash" : "/bin/sh", fd = fs.openSync(logPath, "a");
			let child: ChildProcess;
			try { child = spawn(sh, [sh === "/bin/bash" ? "-lc" : "-c", p.command], { cwd, env: { ...process.env, ...(p.env || {}) }, detached: true, stdio: ["ignore", fd, fd] }); }
			catch (err) { fs.closeSync(fd); return jsonToolResult({ ok: false, error: formatErrorMessage(err) }, { isError: true, pretty: false, details: { ok: false } }); }
			fs.closeSync(fd);
			const job: any = { jobId, command: p.command, cwd, jobDir, logPath, metaPath, status: "running" as BgState, pid: child.pid ?? null, startedAt: Date.now() / 1000, finishedAt: null, exitCode: null, signal: null, child, timeoutTimer: null, stopRequested: false };
			bgJobs.set(jobId, job); writeJsonAtomic(metaPath, serBg(job));
			let settled = false;
			const fin = (state: BgState, code: number | null, sig: string | null) => {
				if (settled) return; settled = true;
				if (job.timeoutTimer) { clearTimeout(job.timeoutTimer); job.timeoutTimer = null; }
				Object.assign(job, { child: null, status: job.stopRequested ? "stopped" : state, exitCode: code, signal: sig, finishedAt: Date.now() / 1000 });
				const meta = serBg(job); writeJsonAtomic(metaPath, meta);
				if (!shuttingDown && !job.stopRequested) {
					const content = `[bg_done] job_id=${jobId} status=${job.status} exit_code=${job.exitCode ?? "null"} elapsed=${meta.elapsed_sec}s log=${logPath}\ncommand: ${job.command.slice(0, 200)}\n--- output tail ---\n${readTail(logPath, 40, 4096) || "(no output)"}`;
					try { pi.sendMessage({ customType: "bg_done", content, display: true, details: meta }, { triggerTurn: true, deliverAs: "followUp" }); } catch {}
				}
				wake("bg", jobId);
			};
			if (p.timeout_sec && p.timeout_sec > 0 && Number.isFinite(p.timeout_sec)) {
				job.timeoutTimer = setTimeout(() => { if (job.status === "running") { killProcessGroup(job.pid, false); fin("timeout", 124, "SIGTERM"); } }, p.timeout_sec * 1000);
				job.timeoutTimer.unref();
			}
			child.on("error", () => fin("failed", 1, null));
			child.on("close", (code, sig) => fin(job.stopRequested ? "stopped" : code === 0 ? "completed" : "failed", code === 0 ? 0 : (code ?? 1), sig));
			return jsonToolResult({ ok: true, job_id: jobId, pid: job.pid, status: job.status, cwd, log_path: logPath });
		},
	});
	pi.registerTool({
		name: "bg_status", label: "Background Command Status", description: "List all background commands or inspect one job's status and output tail.",
		parameters: Type.Object({ job_id: Type.Optional(Type.String()), tail_lines: Type.Optional(Type.Number()) }),
		async execute(_id, p) {
			const tl = Math.max(1, Math.min(200, Math.floor(p.tail_lines ?? 40)));
			if (p.job_id) {
				const j = bgJobs.get(p.job_id);
				if (j) return jsonToolResult({ ok: true, ...serBg(j), output_tail: readTail(j.logPath, tl) });
				const dm = readDiskJobMeta(bgRoot(), p.job_id);
				if (dm) return jsonToolResult({ ok: true, ...normBg(dm), output_tail: typeof dm.log_path === "string" ? readTail(dm.log_path, tl) : "" });
				return jsonToolResult({ ok: false, error: `Unknown bg job_id: ${p.job_id}` }, { isError: true, pretty: false, details: { ok: false } });
			}
			const list: Record<string, unknown>[] = [], seen = new Set<string>();
			for (const j of bgJobs.values()) { seen.add(j.jobId); list.push(serBg(j)); }
			try { for (const e of fs.readdirSync(bgRoot(), { withFileTypes: true })) if (e.isDirectory() && !seen.has(e.name)) { const dm = readDiskJobMeta(bgRoot(), e.name); if (dm) list.push(normBg(dm)); } } catch {}
			return jsonToolResult({ ok: true, count: list.length, jobs: list });
		},
	});
	pi.registerTool({
		name: "bg_stop", label: "Background Command Stop", description: "Terminate a running background command process group cleanly.",
		parameters: Type.Object({ job_id: Type.String() }),
		async execute(_id, p) {
			const j = bgJobs.get(p.job_id);
			if (!j) return jsonToolResult({ ok: false, error: `Unknown bg job_id: ${p.job_id}` }, { isError: true, pretty: false, details: { ok: false } });
			const wr = stopBg(j, false);
			if (wr) wake("bg_stop", j.jobId);
			return jsonToolResult({ ok: true, job_id: j.jobId, was_running: wr, status: j.status });
		},
	});
}
