import { spawn, type ChildProcess } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { CONFIG_DIR_NAME, getAgentDir, parseFrontmatter } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { formatErrorMessage, getDirectorBridge, jsonToolResult, killProcessGroup, readDiskJobMeta, readTailLines, resolveWritableDir, waitBeforeSettle, writeJsonAtomic } from "./async-runtime.ts";
type SubState = "running" | "completed" | "failed" | "timeout" | "stopped" | "rate_limited_retryable";
const DEF_TO = 1800, DEF_MAX_C = 6, PREVIEW_C = 400, MAX_RESUME = 2, LOG_MAX_B = 1536, EV_PREV_B = 200;
const AUTO_PROMPT = "上一轮遭遇上游瞬态断流，请从断点继续未完成步骤，不要重复已完成的工作。";
const STALE_MSG = "Subagent job_id no longer active after session restart; start a fresh subagent_start if needed";
const PERM_RE = /\b(?:budget_exhausted|alt_worker_call_cap_reached|alt_worker_director_only|alt_worker_endpoint_forbidden|alt_worker_quota_low|auth_hard_error|route_mismatch|policy_rejected|content_policy|quota_exhausted|insufficient_quota|invalid_api_key|model_not_allowed|permission_denied)\b/i;
const RETRY_RE = /\b(?:budget_in_flight|max_concurrent_subagents_reached|alt_worker_concurrency_limit)\b/i;
const TRANS_RE = /(?:in-stream error|\bgateway_rejected\b|\bbudget_in_flight\b|上游断流|\bUND_ERR_SOCKET\b|Connection closed|\bTransferEncodingError\b|stream ended before a terminal response event|\bupstream_disconnected\b)/i;
const H429_RE = /(?:(?:\bhttp(?:\/1\.[01]|\/2)?\s*|\bstatus(?:\s+code)?\s*[:=]?\s*|\berror\s*[:=]?\s*)429\b|\b429\s+too\s+many\s+requests\b|\btoo\s+many\s+requests\b|\brate[_ -]?limit(?:ed|ing)?\b)/i;
const maxConc = () => { const n = Number.parseInt((process.env.GEN2_MAX_CONCURRENT_SUBAGENTS || "").trim(), 10); return Number.isFinite(n) && n > 0 ? n : DEF_MAX_C; };
const retryTxt = (e: string | null, st: string) => { const c = `${e || ""}\n${st || ""}`; return !c.trim() || PERM_RE.test(c) ? "" : c; };
const isRateLim = (e: string | null, st: string, rtc: number) => { const c = retryTxt(e, st); return Boolean(c && (RETRY_RE.test(c) || (rtc === 0 && H429_RE.test(c)))); };
const backoffMs = (i: number) => { const ps = (process.env.GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS || "").split(",").map((s) => Number.parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n) && n >= 0); const a = ps.length ? ps : [5000, 15000]; return a[Math.min(i, a.length - 1)]; };
const subRoot = () => resolveWritableDir("GEN2_SUBAGENTS_DIR", "/scratch/subagents", "gen2-subagents");
const normDisk = (m: Record<string, unknown>) => ({ ...m, status: m.status === "running" ? "stopped" : m.status, active: false, from_previous_session: true, ...(m.status === "running" ? { stale_after_restart: true, note: STALE_MSG } : {}) });
const truncUtf8 = (t: string, mb: number) => { const b = Buffer.from(t, "utf-8"); if (b.length <= mb) return t; return mb <= 3 ? b.subarray(0, Math.max(0, mb)).toString("utf-8").replace(/\uFFFD$/, "") : b.subarray(0, mb - 3).toString("utf-8").replace(/\uFFFD$/, "") + "..."; };
const colWs = (s: string) => s.replace(/\s+/g, " ").trim();
const extText = (m: any) => typeof m?.content === "string" ? m.content : Array.isArray(m?.content) ? m.content.filter((p: any) => p?.type === "text" && typeof p.text === "string").map((p: any) => p.text).join("\n").trim() : "";
function truncExtPath(): string | null {
	const cs = [(process.env.GEN2_OUTPUT_TRUNCATION_EXT || "").trim()];
	try { if (typeof __dirname === "string" && __dirname) cs.push(path.join(__dirname, "output-truncation.ts")); } catch {}
	try { if (typeof import.meta?.url === "string" && import.meta.url.startsWith("file://")) cs.push(path.join(path.dirname(fileURLToPath(import.meta.url)), "output-truncation.ts")); } catch {}
	cs.push("/inputs/pi-extensions/output-truncation.ts");
	return cs.find((c) => c && fs.existsSync(c)) ?? null;
}
function discoverProfiles(cwd: string): Map<string, any> {
	const dirs = ["/inputs/gen2/agents", path.join(getAgentDir(), "agents")];
	for (let c = cwd; ;) { const cand = path.join(c, CONFIG_DIR_NAME, "agents"); try { if (fs.statSync(cand).isDirectory()) { dirs.push(cand); break; } } catch {} const p = path.dirname(c); if (p === c) break; c = p; }
	const map = new Map<string, any>();
	for (const dir of dirs) {
		if (!fs.existsSync(dir)) continue;
		let es: fs.Dirent[]; try { es = fs.readdirSync(dir, { withFileTypes: true }); } catch { continue; }
		for (const e of es) {
			if (!e.name.endsWith(".md") || (!e.isFile() && !e.isSymbolicLink())) continue;
			try {
				const { frontmatter: fm, body } = parseFrontmatter<Record<string, unknown>>(fs.readFileSync(path.join(dir, e.name), "utf-8"));
				if (typeof fm.name !== "string" || !fm.name.trim()) continue;
				const rt = Array.isArray(fm.tools) ? fm.tools : typeof fm.tools === "string" ? fm.tools.split(",") : [];
				const tools = rt.filter((t): t is string => typeof t === "string").map((t) => t.trim()).filter(Boolean);
				map.set(fm.name.trim(), { name: fm.name.trim(), tools: tools.length ? tools : undefined, model: typeof fm.model === "string" && fm.model.trim() ? fm.model.trim() : undefined, callerScope: typeof fm.caller_scope === "string" && fm.caller_scope.trim() ? fm.caller_scope.trim() : undefined, systemPrompt: body.trim() });
			} catch {}
		}
	}
	return map;
}
function piInvoke(args: string[]): { command: string; args: string[] } {
	const eb = (process.env.GEN2_PI_CLI_BIN || "").trim(); if (eb && fs.existsSync(eb)) return { command: eb, args };
	const cur = process.argv[1], base = cur ? path.basename(cur) : "";
	if (cur && !cur.startsWith("/$bunfs/root/") && !/^[A-Za-z]:[\\/]~BUN[\\/]root[\\/]/.test(cur) && (base === "cli.js" || base === "pi") && fs.existsSync(cur)) return { command: process.execPath, args: [cur, ...args] };
	const bin = `${(process.env.RSI_PI_RUNTIME_DIR || "").trim() || "/mnt/zt/disk4/runtimes/pi-1.10.0"}/bin/pi`;
	return { command: fs.existsSync(bin) ? bin : "pi", args };
}
function sumEvents(fp: string, maxEv: number): string[] {
	const sums = readTailLines(fp, maxEv, 262144, true).map((line) => {
		try {
			const ev = JSON.parse(line); if (!ev || typeof ev !== "object" || Array.isArray(ev)) return "";
			const rt = ev.timestamp ?? ev.ts ?? ev.message?.timestamp;
			const ts = typeof rt === "number" && Number.isFinite(rt) && rt > 0 ? new Date(rt > 1e12 ? rt : rt * 1000).toISOString().slice(11, 19) + "Z" : typeof rt === "string" ? rt.trim().slice(0, 24) : "";
			const tool = (typeof ev.toolName === "string" && ev.toolName) || (typeof ev.tool_name === "string" && ev.tool_name) || (Array.isArray(ev.message?.content) ? ev.message.content.find((p: any) => p?.type === "toolCall" && typeof p.name === "string")?.name : "") || "";
			const rawT = ev.message && typeof ev.message === "object" ? extText(ev.message) : typeof ev.text === "string" ? ev.text : "";
			const rawE = (typeof ev.message?.errorMessage === "string" && ev.message.errorMessage) || (typeof ev.errorMessage === "string" && ev.errorMessage) || (typeof ev.error === "string" && ev.error) || (ev.message?.stopReason === "error" ? "stopReason=error" : "");
			return [ts && `[${ts}]`, typeof ev.type === "string" && ev.type ? ev.type : "event", tool && `tool=${tool}`, rawT && `text=${JSON.stringify(truncUtf8(colWs(rawT), EV_PREV_B))}`, rawE && `error=${JSON.stringify(truncUtf8(colWs(rawE), EV_PREV_B))}`].filter(Boolean).join(" ");
		} catch { return ""; }
	}).filter(Boolean);
	const out: string[] = [];
	for (let i = sums.length - 1, used = 0; i >= 0; i--) {
		const cost = Buffer.byteLength(sums[i], "utf-8") + 4;
		if (out.length && used + cost > LOG_MAX_B) break;
		if (!out.length && cost > LOG_MAX_B) { out.unshift(truncUtf8(sums[i], Math.max(64, LOG_MAX_B - 16))); break; }
		out.unshift(sums[i]); used += cost;
	}
	return out;
}
const serMeta = (j: any): Record<string, unknown> => ({ job_id: j.jobId, agent: j.agent, model: j.model ?? null, status: j.status, pid: j.pid, workdir: j.workdir, gpu: j.gpu ?? null, round: j.round, turns: j.turns, tool_calls: j.toolCalls, round_tool_calls: j.roundToolCalls, slot_held: j.slotHeld, terminating: j.terminating, last_tool: j.lastTool, exit_code: j.exitCode, retryable: j.retryable, failure_kind: j.failureKind, started_at: Number(j.startedAt.toFixed(3)), finished_at: j.finishedAt !== null ? Number(j.finishedAt.toFixed(3)) : null, elapsed_sec: Number(Math.max(0, (j.finishedAt ?? Date.now() / 1000) - j.startedAt).toFixed(2)), log_path: j.logPath, stderr_path: j.stderrPath, session_path: j.sessionPath, inbox_path: j.inboxPath, error_message: j.errorMessage, transient_errors: j.transientErrors, auto_resume_count: j.autoResumeCount, final_output_preview: j.finalOutput.slice(0, 4000) });
function dirOnlyIds(profs: Map<string, any>): Set<string> {
	const ids = new Set<string>();
	for (const p of profs.values()) if ((p.callerScope === "director_only" || p.name === "alt-worker") && p.model) {
		const r = p.model.includes("/") ? p.model.slice(p.model.indexOf("/") + 1) : p.model;
		const id = (r.includes(":") ? r.slice(0, r.indexOf(":")) : r).trim(); if (id) ids.add(id);
	}
	return ids;
}
function prepChildDir(parentDir: string, job: any, dirModels: Set<string>): string {
	const cd = path.join(job.jobDir, "agent-dir");
	fs.mkdirSync(cd, { recursive: true, mode: 0o700 }); try { fs.chmodSync(cd, 0o700); } catch {}
	const sp = path.join(parentDir, "settings.json"); if (fs.existsSync(sp)) fs.copyFileSync(sp, path.join(cd, "settings.json"));
	const mp = path.join(parentDir, "models.json");
	if (fs.existsSync(mp)) {
		const doc = JSON.parse(fs.readFileSync(mp, "utf-8")), tok = (process.env.GEN2_ALT_WORKER_TOKEN || "").trim();
		for (const prov of Object.values(doc?.providers || {}) as any[]) {
			if (!prov || !Array.isArray(prov.models)) continue;
			if (!job.isDirectorOnly && dirModels.size) { const f = prov.models.filter((m: any) => !(typeof m?.id === "string" && dirModels.has(m.id))); if (f.length) prov.models = f; }
			for (const m of prov.models) if (m && typeof m === "object") {
				const h = m.headers && typeof m.headers === "object" ? { ...m.headers } : {};
				delete h["X-RSI-Alt-Token"]; delete h["X-RSI-Alt-Session-Id"];
				if (job.isDirectorOnly) { h["X-RSI-Caller-Role"] = "director"; h["X-RSI-Alt-Session-Id"] = `${job.jobId}:r${job.round}`; if (tok) h["X-RSI-Alt-Token"] = tok; }
				else { h["X-RSI-Caller-Role"] = "subagent"; h["X-RSI-Subagent-Job-Id"] = job.jobId; }
				m.headers = h;
			}
		}
		const out = path.join(cd, "models.json");
		fs.writeFileSync(out, JSON.stringify(doc, null, 2) + "\n", { encoding: "utf-8", mode: 0o600 }); try { fs.chmodSync(out, 0o600); } catch {}
	}
	return cd;
}
function resolveWd(req: string | undefined, iso: boolean | undefined, jobDir: string, base: string): string {
	if (req?.trim()) {
		const r = path.resolve(base, req.trim());
		if (fs.existsSync(r)) { if (!fs.statSync(r).isDirectory()) throw new Error(`workdir exists but is not a directory: ${r}`); return r; }
		if (!["/work", "/scratch", os.tmpdir()].some((rt) => r === rt || r.startsWith(rt.endsWith(path.sep) ? rt : rt + path.sep))) throw new Error(`workdir does not exist and cannot be created outside /work or /scratch: ${r}`);
		fs.mkdirSync(r, { recursive: true }); return r;
	}
	if (iso) { const d = path.join(jobDir, "work"); fs.mkdirSync(d, { recursive: true }); return d; }
	return base;
}
function brief(m: Record<string, unknown>, detail = false): Record<string, unknown> {
	const ks = ["job_id", "agent", "status", "active", "round", "elapsed_sec", "exit_code", "retryable", "failure_kind", "stale_after_restart", ...(detail ? ["turns", "tool_calls", "round_tool_calls", "last_tool", "slot_held", "terminating", "from_previous_session"] : [])];
	const o = Object.fromEntries(ks.filter((k) => m[k] !== undefined).map((k) => [k, m[k]]));
	if (detail) for (const k of ["error_message", "final_output_preview", "note"]) if (typeof m[k] === "string" && m[k]) o[k] = (m[k] as string).slice(0, PREVIEW_C);
	return o;
}
export default function (pi: ExtensionAPI) {
	const bridge = getDirectorBridge(), jobs = new Map<string, any>();
	let shuttingDown = false, finishReq = false;
	const unsubFin = pi.events.on("gen2:finish_requested", () => { finishReq = true; });
	const active = (j: any) => j.slotHeld || j.status === "running" || j.terminating;
	const clrT = (j: any) => { if (j.timeoutTimer) { clearTimeout(j.timeoutTimer); j.timeoutTimer = null; } if (j.autoResumeTimer) { clearTimeout(j.autoResumeTimer); j.autoResumeTimer = null; } };
	const actList = () => Array.from(jobs.values()).filter(active);
	const wake = (src: string, id: string) => { try { pi.events.emit("gen2:wakeup", { source: src, job_id: id }); } catch {} };
	const persist = (j: any) => { const m = serMeta(j); writeJsonAtomic(j.metaPath, m); writeJsonAtomic(j.summaryPath, m); return m; };
	const cleanDir = (j: any, d: string) => { if (j.isDirectorOnly) try { fs.rmSync(path.join(d, "models.json"), { force: true }); } catch {} };
	const busyProbe = () => ({ runningSubagentIds: Array.from(jobs.values()).filter((j) => j.status === "running").map((j) => j.jobId), slotHeldSubagentIds: Array.from(jobs.values()).filter((j) => j.slotHeld).map((j) => j.jobId), terminatingSubagentIds: Array.from(jobs.values()).filter((j) => j.terminating).map((j) => j.jobId), finishRequested: finishReq });
	bridge?.busyProbes?.add(busyProbe);
	const checkLim = () => {
		const mc = maxConc(), run = actList();
		return run.length < mc ? null : jsonToolResult({ ok: false, status: "rate_limited_retryable", retryable: true, failure_kind: "infrastructure_rate_limit", error_code: "max_concurrent_subagents_reached", active_subagents: run.length, max_concurrent_subagents: mc, active_job_ids: run.map((j) => j.jobId), error: `Concurrent subagent limit reached (${run.length}/${mc} active). Wait for a running subagent to finish before retrying (not a scientific failure).` }, { isError: true });
	};
	const sendDone = (j: any, meta: Record<string, unknown>, prev: string) => {
		if (shuttingDown || j.stopRequested) return;
		const rt = j.retryable ? " retryable=true failure_kind=infrastructure_rate_limit" : "";
		try { pi.sendMessage({ customType: "subagent_done", content: `[subagent_done] job_id=${j.jobId} agent=${j.agent} status=${j.status}${rt} round=${j.round} elapsed=${meta.elapsed_sec}s${prev ? `\n${prev}` : ""}`, display: true, details: brief(meta) }, { triggerTurn: true, deliverAs: "followUp" }); } catch {}
	};
	const failEarly = (j: any, status: SubState, code: number | null, err: string) => {
		Object.assign(j, { timeoutTriggered: status === "timeout", slotHeld: false, terminating: false, child: null, pid: null, status, exitCode: code, retryable: false, failureKind: null, errorMessage: err, finishedAt: Date.now() / 1000 });
		sendDone(j, persist(j), err.slice(0, PREVIEW_C)); wake("subagent", j.jobId);
	};
	const launch = (job: any, promptText: string, timeoutSec: number, dirModels = new Set<string>(), absDl?: number | null) => {
		const dl = absDl !== undefined ? absDl : (timeoutSec > 0 && Number.isFinite(timeoutSec) ? Date.now() + timeoutSec * 1000 : null);
		const myGen = ++job.generation;
		Object.assign(job, { slotHeld: true, terminating: false, timeoutTriggered: false, roundToolCalls: 0 });
		if (dl !== null && Date.now() >= dl) { failEarly(job, "timeout", 124, `subagent timed out after ${timeoutSec}s`); return; }
		const cd = prepChildDir(getAgentDir(), job, dirModels), te = truncExtPath();
		const args = ["--offline", "--no-mcp", "--no-extensions", ...(te ? ["--extension", te] : []), "--no-skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json", "-p", "--agent-dir", cd, "--session", job.sessionPath];
		if (job.model) args.push("--model", job.model);
		if (job.tools?.length) args.push("--tools", job.tools.join(","));
		if (job.systemPromptPath && fs.existsSync(job.systemPromptPath)) args.push("--append-system-prompt", job.systemPromptPath);
		args.push(promptText);
		const env: NodeJS.ProcessEnv = { ...process.env, PI_CODING_AGENT_DIR: cd, PI_OFFLINE: "1", GEN2_IS_SUBAGENT: "1", GEN2_SUBAGENT_AGENT: job.agent, GEN2_SUBAGENT_JOB_ID: job.jobId, GEN2_SUBAGENT_INBOX: job.inboxPath };
		delete env.GEN2_ALT_WORKER_TOKEN; if (job.gpu) env.CUDA_VISIBLE_DEVICES = job.gpu;
		const inv = piInvoke(args); let child: ChildProcess;
		try { child = spawn(inv.command, inv.args, { cwd: job.workdir, env, detached: true, stdio: ["ignore", "pipe", "pipe"] }); }
		catch (err) { cleanDir(job, cd); throw err; }
		Object.assign(job, { child, pid: child.pid ?? null, status: "running", finishedAt: null, exitCode: null, errorMessage: null, retryable: false, failureKind: null, stopRequested: false });
		writeJsonAtomic(job.metaPath, serMeta(job));
		const ls = fs.createWriteStream(job.logPath, { flags: "a" }), es = fs.createWriteStream(job.stderrPath, { flags: "a" });
		let outB = "", errT = "", settled = false, sawErr = false;
		const parseEv = (l: string) => {
			if (!l.trim() || job.generation !== myGen) return;
			try {
				const ev = JSON.parse(l);
				if (ev?.type === "tool_execution_start" && typeof ev.toolName === "string") { job.toolCalls++; job.roundToolCalls++; job.lastTool = ev.toolName; writeJsonAtomic(job.metaPath, serMeta(job)); }
				else if (ev?.type === "message_end" && ev?.message?.role === "assistant") {
					job.turns++; const t = extText(ev.message); if (t) job.finalOutput = t;
					if (ev.message.stopReason === "error") { job.transientErrors++; sawErr = true; if (ev.message.errorMessage) job.errorMessage = String(ev.message.errorMessage); } else job.errorMessage = null;
					writeJsonAtomic(job.metaPath, serMeta(job));
				}
			} catch {}
		};
		child.stdout?.on("data", (c: Buffer) => { if (job.generation !== myGen) return; ls.write(c); outB += c.toString("utf-8"); for (let nl = outB.indexOf("\n"); nl !== -1; nl = outB.indexOf("\n")) { parseEv(outB.slice(0, nl)); outB = outB.slice(nl + 1); } });
		child.stderr?.on("data", (c: Buffer) => { if (job.generation === myGen) { es.write(c); errT = (errT + c.toString("utf-8")).slice(-4000); } });
		const fin = (state: SubState, code: number | null, errMsg: string | null) => {
			if (settled || job.generation !== myGen) return;
			settled = true; cleanDir(job, cd); if (job.timeoutTimer) { clearTimeout(job.timeoutTimer); job.timeoutTimer = null; }
			if (outB.trim()) { parseEv(outB); outB = ""; }
			ls.end(); es.end();
			Object.assign(job, { child: null, slotHeld: false, terminating: false, exitCode: code, finishedAt: Date.now() / 1000, retryable: false, failureKind: null });
			if (errMsg && !job.errorMessage) job.errorMessage = errMsg;
			if (state === "failed" && !job.errorMessage && errT.trim()) job.errorMessage = errT.trim().slice(-600);
			if (job.stopRequested) job.status = "stopped";
			else if (job.timeoutTriggered || state === "timeout") { job.status = "timeout"; job.exitCode = code ?? 124; }
			else if (state === "failed" && isRateLim(job.errorMessage, errT, job.roundToolCalls)) { job.status = "rate_limited_retryable"; job.retryable = true; job.failureKind = "infrastructure_rate_limit"; }
			else job.status = state;
			sendDone(job, persist(job), (job.finalOutput || job.errorMessage || "").trim().slice(0, PREVIEW_C));
			wake("subagent", job.jobId);
		};
		if (dl !== null) {
			job.timeoutTimer = setTimeout(() => { if (job.generation === myGen && job.slotHeld && !job.terminating) { job.timeoutTriggered = true; job.terminating = true; job.errorMessage = `subagent timed out after ${timeoutSec}s`; writeJsonAtomic(job.metaPath, serMeta(job)); killProcessGroup(job.pid, false); } }, Math.max(1, dl - Date.now()));
			job.timeoutTimer.unref();
		}
		child.on("error", (e) => fin("failed", 1, e.message));
		child.on("close", (code, sig) => {
			if (outB.trim()) { parseEv(outB); outB = ""; }
			if (job.stopRequested) return fin("stopped", code, null);
			if (job.timeoutTriggered) return fin("timeout", code ?? 124, job.errorMessage);
			if (code === 0 && !job.errorMessage) return fin("completed", 0, null);
			const msg = job.errorMessage || (sig ? `terminated by signal ${sig}` : `exited with code ${code}`);
			let hasSess = false; try { hasSess = fs.existsSync(job.sessionPath) && fs.statSync(job.sessionPath).size > 0; } catch {}
			if (!settled && job.generation === myGen && !shuttingDown && !bridge?.shutdownSignaled && !finishReq && !job.stopRequested && !job.timeoutTriggered && job.autoResumeCount < MAX_RESUME && hasSess && TRANS_RE.test(retryTxt(msg, errT))) {
				const bo = backoffMs(job.autoResumeCount);
				if (dl !== null && dl - Date.now() - bo <= 0) { job.timeoutTriggered = true; return fin("timeout", 124, `subagent timed out after ${timeoutSec}s (auto-resume backoff ${bo}ms exceeds deadline)`); }
				settled = true; cleanDir(job, cd); if (job.timeoutTimer) { clearTimeout(job.timeoutTimer); job.timeoutTimer = null; }
				ls.end(); es.end(); Object.assign(job, { child: null, pid: null, exitCode: code, errorMessage: null, status: "running", slotHeld: true });
				job.autoResumeCount++; job.round++; if (!sawErr) job.transientErrors++;
				writeJsonAtomic(job.metaPath, serMeta(job));
				job.autoResumeTimer = setTimeout(() => {
					job.autoResumeTimer = null; if (job.generation !== myGen) return;
					if (shuttingDown || bridge?.shutdownSignaled || finishReq || job.stopRequested || job.timeoutTriggered) {
						Object.assign(job, { slotHeld: false, terminating: false, status: job.stopRequested ? "stopped" : job.timeoutTriggered ? "timeout" : "failed", finishedAt: Date.now() / 1000 });
						if (job.status === "failed" && !job.errorMessage) job.errorMessage = msg;
						persist(job); wake("subagent", job.jobId); return;
					}
					if (dl !== null && Date.now() >= dl) return failEarly(job, "timeout", 124, `subagent timed out after ${timeoutSec}s`);
					try { launch(job, AUTO_PROMPT, dl !== null ? (dl - Date.now()) / 1000 : timeoutSec, dirModels, dl); }
					catch (err) { failEarly(job, "failed", null, formatErrorMessage(err)); }
				}, bo);
				return;
			}
			fin("failed", code ?? 1, msg);
		});
	};
	const onExit = () => cleanup(true);
	const cleanup = (imm = false) => {
		shuttingDown = true; process.off("exit", onExit); if (typeof unsubFin === "function") unsubFin(); bridge?.busyProbes?.delete(busyProbe);
		for (const j of jobs.values()) { clrT(j); if (active(j)) { j.stopRequested = true; killProcessGroup(j.pid, imm); Object.assign(j, { slotHeld: false, terminating: false, status: "stopped", finishedAt: Date.now() / 1000 }); writeJsonAtomic(j.metaPath, serMeta(j)); } }
	};
	pi.on("session_shutdown", () => cleanup(false));
	process.on("exit", onExit);
	pi.on("agent_before_settle", async (_e, ctx) => { await waitBeforeSettle(pi, ctx, bridge, () => shuttingDown || Boolean(bridge?.shutdownSignaled) || finishReq || Boolean(ctx.signal?.aborted) || ctx.hasPendingMessages() || actList().length === 0, ["gen2:wakeup", "gen2:finish_requested"]); });
	pi.registerTool({
		name: "subagent_start", label: "Subagent Start", description: "Spawn a background Pi subagent asynchronously.",
		parameters: Type.Object({ agent: Type.String(), task: Type.String(), workdir: Type.Optional(Type.String()), isolate_workdir: Type.Optional(Type.Boolean()), gpu: Type.Optional(Type.String()), timeout_sec: Type.Optional(Type.Number()) }),
		async execute(_id, p, _s, _u, ctx) {
			const profs = discoverProfiles(ctx.cwd), prof = profs.get(p.agent);
			if (!prof) return jsonToolResult({ ok: false, error: `Unknown agent '${p.agent}'. Available: ${Array.from(profs.keys()).join(", ") || "none"}` }, { isError: true, pretty: false, details: { ok: false } });
			const isDir = prof.callerScope === "director_only" || prof.name === "alt-worker";
			if (isDir && (process.env.GEN2_IS_SUBAGENT === "1" || Boolean(process.env.GEN2_SUBAGENT_JOB_ID)))
				return jsonToolResult({ ok: false, error_code: "alt_worker_director_only", error: `Agent '${prof.name}' is restricted to Director only (caller_scope=director_only); subagents cannot recursively invoke it` }, { isError: true, pretty: false });
			const lim = checkLim(); if (lim) return lim;
			const jobId = `sub-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`, jobDir = path.join(subRoot(), jobId);
			fs.mkdirSync(jobDir, { recursive: true });
			let workdir: string; try { workdir = resolveWd(p.workdir, p.isolate_workdir, jobDir, ctx.cwd); }
			catch (err) { return jsonToolResult({ ok: false, error: formatErrorMessage(err) }, { isError: true, pretty: false, details: { ok: false } }); }
			let spPath: string | undefined;
			if (prof.systemPrompt) { spPath = path.join(jobDir, "system-prompt.md"); fs.writeFileSync(spPath, `${prof.systemPrompt}\n\nIf the parent sends mid-run steering notes, they are appended to \`${path.join(jobDir, "INBOX.md")}\`.\n`, "utf-8"); }
			const job: any = { jobId, agent: prof.name, isDirectorOnly: isDir, model: prof.model, tools: prof.tools, systemPromptPath: spPath, workdir, gpu: p.gpu?.trim() || undefined, jobDir, sessionPath: path.join(jobDir, "session.jsonl"), logPath: path.join(jobDir, "events.jsonl"), stderrPath: path.join(jobDir, "stderr.log"), inboxPath: path.join(jobDir, "INBOX.md"), metaPath: path.join(jobDir, "meta.json"), summaryPath: path.join(jobDir, "summary.json"), status: "running", pid: null, startedAt: Date.now() / 1000, finishedAt: null, exitCode: null, turns: 0, toolCalls: 0, roundToolCalls: 0, round: 1, generation: 0, slotHeld: false, terminating: false, timeoutTriggered: false, lastTool: null, finalOutput: "", errorMessage: null, transientErrors: 0, autoResumeCount: 0, retryable: false, failureKind: null, child: null, timeoutTimer: null, autoResumeTimer: null, stopRequested: false };
			jobs.set(jobId, job);
			try { launch(job, `Task: ${p.task}`, p.timeout_sec ?? DEF_TO, dirOnlyIds(profs)); }
			catch (err) { const errMsg = formatErrorMessage(err); Object.assign(job, { slotHeld: false, terminating: false, child: null, status: "failed", finishedAt: Date.now() / 1000, errorMessage: errMsg }); writeJsonAtomic(job.metaPath, serMeta(job)); return jsonToolResult({ ok: false, job_id: jobId, status: "failed", slot_held: false, error: errMsg }, { isError: true }); }
			return jsonToolResult({ ok: true, job_id: jobId, agent: job.agent, model: job.model ?? null, status: job.status, pid: job.pid, workdir, gpu: job.gpu ?? null, log_path: job.logPath, session_path: job.sessionPath, inbox_path: job.inboxPath });
		},
	});
	pi.registerTool({
		name: "subagent_status", label: "Subagent Status", description: "Summarize active and recent subagents.",
		parameters: Type.Object({ job_id: Type.Optional(Type.String()), full: Type.Optional(Type.Boolean()), tail_lines: Type.Optional(Type.Number()) }),
		async execute(_id, p) {
			const full = p.full === true || (p.job_id !== undefined && p.tail_lines !== undefined), tl = Math.max(1, Math.min(200, Math.floor(p.tail_lines ?? 20)));
			if (p.job_id) {
				const j = jobs.get(p.job_id);
				if (j) { const m = serMeta(j); return jsonToolResult(!full ? { ok: true, ...brief(m, true) } : { ok: true, ...m, final_output: j.finalOutput.slice(0, 8000), recent_log_lines: sumEvents(j.logPath, tl), recent_stderr_lines: readTailLines(j.stderrPath, 10).map((l) => truncUtf8(colWs(l), EV_PREV_B)) }, { pretty: full }); }
				const dm = readDiskJobMeta(subRoot(), p.job_id);
				if (dm) { const nm = normDisk(dm), lp = typeof dm.log_path === "string" ? dm.log_path : ""; return jsonToolResult(!full ? { ok: true, ...brief(nm, true) } : { ok: true, ...nm, recent_log_lines: lp ? sumEvents(lp, tl) : [] }, { pretty: full }); }
				return jsonToolResult({ ok: false, error: `Unknown subagent job_id: ${p.job_id}` }, { isError: true, pretty: false, details: { ok: false } });
			}
			const list: Record<string, unknown>[] = [], seen = new Set<string>();
			for (const j of jobs.values()) { seen.add(j.jobId); list.push({ ...serMeta(j), active: active(j) }); }
			try { for (const e of fs.readdirSync(subRoot(), { withFileTypes: true })) if (e.isDirectory() && !seen.has(e.name)) { const dm = readDiskJobMeta(subRoot(), e.name); if (dm) list.push(normDisk(dm)); } } catch {}
			const act = list.filter((j) => j.active === true), rec = list.filter((j) => j.active !== true).sort((a, b) => Number(b.finished_at ?? b.started_at ?? 0) - Number(a.finished_at ?? a.started_at ?? 0)).slice(0, 6);
			const counts: Record<string, number> = {}; for (const j of list) { const s = String(j.status ?? "unknown"); counts[s] = (counts[s] ?? 0) + 1; }
			return jsonToolResult(full ? { ok: true, count: list.length, subagents: list } : { ok: true, count: list.length, counts, active_count: act.length, max_concurrent_subagents: maxConc(), subagents: [...act, ...rec].map((j) => brief(j)) }, { pretty: full });
		},
	});
	pi.registerTool({
		name: "subagent_send", label: "Subagent Send", description: "Send a follow-up message to an existing subagent.",
		parameters: Type.Object({ job_id: Type.String(), message: Type.String(), timeout_sec: Type.Optional(Type.Number()) }),
		async execute(_id, p, _s, _u, ctx) {
			const j = jobs.get(p.job_id);
			if (!j) { const dm = readDiskJobMeta(subRoot(), p.job_id); return jsonToolResult({ ok: false, job_id: p.job_id, stale_after_restart: Boolean(dm), error: dm ? `${STALE_MSG} (job_id=${p.job_id})` : `Unknown subagent job_id: ${p.job_id}. ${STALE_MSG}` }, { isError: true, pretty: false, details: { ok: false, stale_after_restart: Boolean(dm) } }); }
			if (j.terminating || (j.slotHeld && j.status !== "running")) return jsonToolResult({ ok: false, job_id: j.jobId, status: "rate_limited_retryable", retryable: true, error_code: "subagent_terminating_wait_close", error: "Subagent process from the previous round is still exiting; wait for close before resuming." }, { isError: true });
			if (j.status === "running") { fs.appendFileSync(j.inboxPath, `\n## Parent note (${new Date().toISOString()})\n\n${p.message.trim()}\n`, "utf-8"); return jsonToolResult({ ok: true, job_id: j.jobId, status: "running", delivery: "inbox_written", inbox_path: j.inboxPath, note: "Subagent is currently running; wrote steering note to INBOX.md. Re-send once idle to resume its Pi session directly." }); }
			const lim = checkLim(); if (lim) return lim;
			const prev = { status: j.status, round: j.round, autoResumeCount: j.autoResumeCount }; j.round++; j.autoResumeCount = 0;
			try { launch(j, p.message, p.timeout_sec ?? DEF_TO, dirOnlyIds(discoverProfiles(ctx.cwd))); }
			catch (err) { const errMsg = formatErrorMessage(err); Object.assign(j, { round: prev.round, autoResumeCount: prev.autoResumeCount, slotHeld: false, terminating: false, child: null, status: prev.status === "running" ? "failed" : prev.status, errorMessage: errMsg }); writeJsonAtomic(j.metaPath, serMeta(j)); return jsonToolResult({ ok: false, job_id: j.jobId, status: j.status, error: errMsg }, { isError: true }); }
			return jsonToolResult({ ok: true, job_id: j.jobId, status: "running", delivery: "session_resumed", round: j.round, pid: j.pid, session_path: j.sessionPath, log_path: j.logPath });
		},
	});
	pi.registerTool({
		name: "subagent_stop", label: "Subagent Stop", description: "Terminate a running background subagent process group cleanly.",
		parameters: Type.Object({ job_id: Type.String() }),
		async execute(_id, p) {
			const j = jobs.get(p.job_id);
			if (!j) {
				const dm = readDiskJobMeta(subRoot(), p.job_id);
				if (dm) return jsonToolResult({ ok: true, job_id: p.job_id, was_running: false, status: dm.status === "running" ? "stopped" : dm.status, stale_after_restart: true, note: STALE_MSG });
				return jsonToolResult({ ok: false, error: `Unknown subagent job_id: ${p.job_id}. ${STALE_MSG}` }, { isError: true, pretty: false, details: { ok: false } });
			}
			const wr = j.slotHeld || j.status === "running"; clrT(j);
			if (wr) {
				j.stopRequested = true;
				if (j.child !== null) { j.terminating = true; writeJsonAtomic(j.metaPath, serMeta(j)); killProcessGroup(j.pid, false); }
				else { Object.assign(j, { slotHeld: false, terminating: false, status: "stopped", finishedAt: Date.now() / 1000 }); persist(j); wake("subagent_stop", j.jobId); }
			}
			return jsonToolResult({ ok: true, job_id: j.jobId, was_running: wr, status: j.status, terminating: j.terminating, slot_held: j.slotHeld });
		},
	});
}
