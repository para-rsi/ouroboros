#!/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node
import * as fs from "node:fs";
import * as net from "node:net";
import * as path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const DEFAULT_PI_DIST = `${(process.env.RSI_PI_RUNTIME_DIR || "").trim() || "/mnt/zt/disk4/runtimes/pi-1.10.0"}/node_modules/@earendil-works/pi-coding-agent/dist`;
const BRIDGE_KEY = Symbol.for("gen2.director.bridge");
const imp = (rel) => import(pathToFileURL(path.join((process.env.GEN2_PI_DIST_DIR || "").trim() || DEFAULT_PI_DIST, rel)).href);
export function hostSocketCall(operation, data = {}, timeoutMs = 2500) {
	const sp = process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
	if (!sp || !fs.existsSync(sp)) return Promise.resolve(null);
	return new Promise((resolve) => {
		let settled = false, buf = "";
		const done = (v) => { if (!settled) { settled = true; clearTimeout(t); s.destroy(); resolve(v); } };
		const doneJ = (raw) => { try { done(JSON.parse(raw)); } catch { done(null); } };
		const s = net.createConnection({ path: sp }), t = setTimeout(() => done(null), timeoutMs); t.unref();
		s.on("connect", () => { try { s.write(JSON.stringify({ operation, data }) + "\n"); } catch { done(null); } });
		s.on("data", (c) => { buf += c.toString("utf-8"); const nl = buf.indexOf("\n"); if (nl !== -1) doneJ(buf.slice(0, nl)); });
		s.on("error", () => done(null));
		s.on("end", () => doneJ(!settled && buf.trim() ? buf.trim() : ""));
	});
}
const setWatchers = (b, sup) => { b.watchersSuppressed = sup; for (const c of b.watcherControllers) { try { sup ? c.pause() : c.resume(); } catch {} } };
const signalDown = (b) => { b.shutdownSignaled = true; for (const w of Array.from(b.wakeupCallbacks)) { try { w(); } catch {} } };
function diskJobs(dir, pred) {
	if (!dir || !fs.existsSync(dir)) return 0;
	let n = 0;
	try { for (const e of fs.readdirSync(dir, { withFileTypes: true })) if (e.isDirectory()) { const mp = path.join(dir, e.name, "meta.json"); if (fs.existsSync(mp)) try { if (pred(JSON.parse(fs.readFileSync(mp, "utf-8")))) n++; } catch {} } } catch {}
	return n;
}
function collectBusy(bridge) {
	let bg = 0, sub = 0, finishRequested = false;
	for (const p of bridge.busyProbes) {
		try {
			const r = p(); if (!r || typeof r !== "object") continue;
			if (Array.isArray(r.runningBgIds)) bg += r.runningBgIds.length;
			for (const k of ["runningSubagentIds", "slotHeldSubagentIds", "terminatingSubagentIds"]) if (Array.isArray(r[k])) sub += r[k].length;
			if (r.finishRequested === true) finishRequested = true;
		} catch {}
	}
	return { bg, sub, finishRequested };
}
const ctxTokens = (s) => { try { const u = s.getContextUsage(); return typeof u?.tokens === "number" && Number.isFinite(u.tokens) ? Math.round(u.tokens) : null; } catch { return null; } };
function blockedReason({ turn, session, bridge, sigDown, hostStop, post = false }) {
	if (sigDown || hostStop) return "shutdown_requested";
	const mem = collectBusy(bridge); if (mem.finishRequested) return "finish_requested";
	const msg = turn?.message ?? session.messages.findLast((m) => m.role === "assistant");
	if (msg?.stopReason === "aborted") return "turn_aborted";
	if (msg?.stopReason === "error") return "turn_error";
	if (msg?.stopReason === "length") return "turn_length_truncated";
	if (post && !session.isIdle) return "session_not_idle";
	if (session.isCompacting) return "compacting";
	if (session.retryAttempt > 0) return "retrying";
	if (mem.sub > 0 || diskJobs(process.env.GEN2_SUBAGENTS_DIR || "/scratch/subagents", (m) => m?.status === "running" || m?.slot_held === true || m?.terminating === true) > 0) return "in_flight_subagent";
	if (mem.bg > 0 || diskJobs(process.env.GEN2_BG_JOBS_DIR || "/scratch/bg-jobs", (m) => m?.status === "running") > 0) return "in_flight_bg_job";
	return (session.pendingMessageCount > 0 || session.agent.hasQueuedMessages()) ? "pending_queued_messages" : null;
}
async function commitRetry(payload) {
	let last = null;
	for (const d of [0, 100, 250]) {
		if (d) await new Promise((r) => setTimeout(r, d));
		last = await hostSocketCall("context.commit", payload, 3500);
		if (last && typeof last === "object" && (last.ok === true || last.retryable !== true)) return last;
	}
	return last;
}
const reportFail = (sid, reqId, err) => hostSocketCall("context.fail", { session_id: sid, request_id: reqId, error: String(err || "context_switch_failed").slice(0, 500) }, 2000);
async function main() {
	const [sdk, adMod, fpMod, imMod, og, diag, jev, pm, sh] = await Promise.all(["index.js", "cli/agent-dir-arg.js", "cli/file-processor.js", "cli/initial-message.js", "core/output-guard.js", "modes/diagnostics-stderr.js", "modes/json-event.js", "utils/paths.js", "utils/shell.js"].map(imp));
	const adArg = adMod.applyAgentDirArg(process.argv.slice(2));
	if (adArg.kind === "error") { console.error(`Error: ${adArg.message}`); process.exit(1); }
	const args = adArg.args;
	if (args.includes("--offline") || ["1", "true", "yes", "on"].includes(String(process.env.PI_OFFLINE || "").trim().toLowerCase())) { process.env.PI_OFFLINE = "1"; process.env.PI_SKIP_VERSION_CHECK = "1"; }
	const parsed = sdk.parseArgs(args);
	if (parsed.diagnostics?.length) { for (const d of parsed.diagnostics) console.error(`${d.type === "error" ? "Error" : "Warning"}: ${d.message}`); if (parsed.diagnostics.some((d) => d.type === "error")) process.exit(1); }
	if (parsed.session && parsed.sessionId) { console.error("Error: --session and --session-id are mutually exclusive"); process.exit(1); }
	if (parsed.provider && !parsed.model) { console.error(`Error: --provider requires --model (for example: --provider ${parsed.provider} --model <pattern>)`); process.exit(1); }
	const cwd = process.cwd(), agentDir = sdk.getAgentDir(), mode = parsed.mode === "json" ? "json" : "text";
	og.takeOverStdout();
	const bridge = { watchersSuppressed: true, shutdownSignaled: false, busyProbes: new Set(), watcherControllers: new Set(), wakeupCallbacks: new Set(), seenTerminalEvals: new Set(), seenTerminalDrs: new Set(), evalBaselineLoaded: false, drBaselineLoaded: false };
	globalThis[BRIDGE_KEY] = bridge;
	const sDir = (parsed.sessionDir ? pm.normalizePath(parsed.sessionDir) : undefined) ?? (process.env.PI_SESSION_DIR ? pm.normalizePath(process.env.PI_SESSION_DIR) : undefined) ?? sdk.SettingsManager.create(cwd, agentDir, { projectTrusted: true }).getSessionDir();
	const sm = parsed.session ? sdk.SessionManager.open(pm.resolvePath(parsed.session, cwd), sDir) : parsed.sessionId ? (() => { const ex = sdk.SessionManager.findById?.(cwd, parsed.sessionId, sDir); return ex ? sdk.SessionManager.open(ex, sDir) : sdk.SessionManager.create(cwd, sDir, { id: parsed.sessionId }); })() : sdk.SessionManager.create(cwd, sDir);
	const rp = (ps) => ps?.map((v) => /^(\/|\.\.?\/|~)/.test(v) ? pm.resolvePath(v, cwd) : v);
	const runtime = await sdk.createAgentSessionRuntime(async ({ cwd: c, agentDir: a, sessionManager: rsm, sessionStartEvent }) => {
		const setM = sdk.SettingsManager.create(c, a, { projectTrusted: true });
		const services = await sdk.createAgentSessionServices({
			cwd: c, agentDir: a, settingsManager: setM, modelRuntimeSignal: AbortSignal.timeout(15_000), extensionFlagValues: parsed.unknownFlags,
			resourceLoaderOptions: { additionalExtensionPaths: rp(parsed.extensions), additionalSkillPaths: rp(parsed.skills), additionalPromptTemplatePaths: rp(parsed.promptTemplates), additionalThemePaths: rp(parsed.themes), noExtensions: parsed.noExtensions, disabledBuiltinExtensions: parsed.noMcp ? ["mcp"] : undefined, noSkills: parsed.noSkills, noPromptTemplates: parsed.noPromptTemplates, noThemes: parsed.noThemes, noContextFiles: parsed.noContextFiles, systemPrompt: parsed.systemPrompt, appendSystemPrompt: parsed.appendSystemPrompt },
		});
		const { modelRuntime: mr, resourceLoader: rl } = services;
		const diagnostics = [...services.diagnostics, ...rl.getExtensions().errors.map(({ path: p, error }) => ({ type: "error", message: `Failed to load extension "${p}": ${error}` })), ...(rl.getExtensions().warnings ?? []).map(({ path: p, warning }) => ({ type: "warning", message: `Extension package "${p}": ${warning}` }))];
		const pats = parsed.models ?? setM.getEnabledModels();
		const { scopedModels, diagnostics: msd } = pats?.length ? await sdk.resolveModelScopeWithDiagnostics(pats, mr, { signal: AbortSignal.timeout(15_000) }) : { scopedModels: [], diagnostics: [] };
		diagnostics.push(...msd);
		const opts = {}; let cliThink = false;
		if (parsed.model) {
			const res = sdk.resolveCliModel({ cliProvider: parsed.provider, cliModel: parsed.model, cliThinking: parsed.thinking, inlineApiKey: Boolean(parsed.apiKey), modelRuntime: mr });
			if (res.warning) diagnostics.push({ type: "warning", message: res.warning });
			if (res.error) diagnostics.push({ type: "error", message: res.error });
			if (res.model) { opts.model = res.model; if (!parsed.thinking && res.thinkingLevel) { opts.thinkingLevel = res.thinkingLevel; cliThink = true; } }
		}
		if (parsed.thinking) opts.thinkingLevel = parsed.thinking;
		if (scopedModels.length) opts.scopedModels = scopedModels.map((x) => ({ model: x.model, thinkingLevel: x.thinkingLevel }));
		if (parsed.noTools) opts.noTools = "all"; else if (parsed.noBuiltinTools) opts.noTools = "builtin";
		if (parsed.tools) opts.tools = [...parsed.tools]; if (parsed.excludeTools) opts.excludeTools = [...parsed.excludeTools];
		if (parsed.apiKey && opts.model) await mr.setRuntimeApiKey(opts.model.provider, parsed.apiKey);
		const created = await sdk.createAgentSessionFromServices({ services, sessionManager: rsm, sessionStartEvent, ...opts });
		if (created.session.model && (parsed.thinking !== undefined || cliThink)) created.session.setThinkingLevel(created.session.thinkingLevel);
		if (created.modelFallbackMessage && created.session.model) diagnostics.push({ type: "warning", message: created.modelFallbackMessage });
		return { ...created, services, diagnostics };
	}, { cwd: sm.getCwd(), agentDir, sessionManager: sm });
	diag.writeDiagnosticsToStderr(runtime.takeUnreportedDiagnostics());
	if (runtime.diagnostics.some((d) => d.type === "error") || !runtime.session.model) {
		if (!runtime.session.model) console.error("Error: No model selected or available.");
		await runtime.dispose(); og.restoreStdout(); process.exit(1);
	}
	let stdinContent;
	if (!process.stdin.isTTY) { const ch = []; for await (const c of process.stdin) ch.push(c); const t = Buffer.concat(ch).toString("utf-8"); if (t.length) stdinContent = t; }
	const pf = parsed.fileArgs?.length ? await fpMod.processFileArguments(parsed.fileArgs, { autoResizeImages: runtime.services.settingsManager.getImageAutoResize() }) : { text: "", images: [] };
	const { initialMessage, initialImages } = imMod.buildInitialMessage({ parsed, fileText: pf.text, fileImages: pf.images, stdinContent });
	let exitCode = 0, sigDown = false, hostStop = false, armedReset = null, resumeOnStart = true;
	let cfgComp = runtime.session.settingsManager.getCompactionEnabled(), unsub, unsubBp, disposing, sigCnt = 0;
	const sigOffs = [];
	const restoreComp = (s = runtime.session) => s.settingsManager.applyOverrides({ compaction: { enabled: cfgComp } });
	const emitHdr = () => { if (mode === "json") { const h = runtime.session.sessionManager.getHeader(); if (h) og.writeRawStdout(`${JSON.stringify(h)}\n`); } };
	const dispose = () => (disposing ??= (async () => { signalDown(bridge); unsub?.(); unsubBp?.(); await runtime.dispose(); })());
	for (const sig of ["SIGTERM", "SIGHUP"]) {
		const code = sig === "SIGHUP" ? 129 : 143;
		const h = () => { sigCnt++; sigDown = true; signalDown(bridge); sh.killTrackedDetachedChildren(); if (sigCnt > 1) process.exit(code); void dispose().finally(() => process.exit(code)); };
		process.on(sig, h); sigOffs.push(() => process.off(sig, h));
	}
	const rebind = async () => {
		const s = runtime.session; cfgComp = s.settingsManager.getCompactionEnabled(); unsub?.(); unsubBp?.();
		unsub = s.subscribe((ev) => {
			if (ev.type === "agent_start" && resumeOnStart) { resumeOnStart = false; setWatchers(bridge, false); }
			if (mode === "json") og.writeRawStdout(`${JSON.stringify(jev.toJsonEvent(ev))}\n`);
		});
		unsubBp = mode === "json" ? s.agent.subscribe(async () => { await og.waitForRawStdoutBackpressure(); }) : undefined;
		const baseFin = s.agent.finishTurn;
		s.agent.finishTurn = async (turn, signal) => {
			if (armedReset) { armedReset = null; restoreComp(s); }
			const bd = await baseFin?.(turn, signal);
			if (bd?.action === "end" || sigDown || hostStop) return bd?.action === "end" ? bd : { action: "end" };
			const br = blockedReason({ turn, session: s, bridge, sigDown, hostStop });
			const pr = await hostSocketCall("context.poll", { session_id: s.sessionId, session_file: s.sessionFile, tokens: ctxTokens(s), blocked_reason: br });
			if (!pr || pr.ok !== true) return bd;
			if (pr.stop === true) { hostStop = true; signalDown(bridge); return { action: "end" }; }
			if (pr.ready === true && typeof pr.request_id === "string" && pr.request_id && !br && !collectBusy(bridge).finishRequested && !sigDown) {
				armedReset = { request_id: pr.request_id, generation: pr.generation };
				s.settingsManager.applyOverrides({ compaction: { enabled: false } });
				return { action: "end" };
			}
			return bd;
		};
		await s.bindExtensions({
			mode: mode === "json" ? "json" : "print",
			commandContextActions: {
				waitForIdle: () => s.waitForIdle(), newSession: (o) => runtime.newSession(o),
				fork: async (id, o) => ({ cancelled: (await runtime.fork(id, o)).cancelled }),
				navigateTree: async (id, o) => ({ cancelled: (await s.navigateTree(id, { summarize: o?.summarize, customInstructions: o?.customInstructions, replaceInstructions: o?.replaceInstructions, label: o?.label })).cancelled }),
				switchSession: (p, o) => runtime.switchSession(p, o), reload: () => s.reload(),
			},
			onError: (e) => console.error(`Extension error (${e.extensionPath}): ${e.error}`),
		});
	};
	runtime.setRebindSession(async () => { await rebind(); diag.writeDiagnosticsToStderr(runtime.takeUnreportedDiagnostics()); });
	try {
		emitHdr(); await rebind();
		if ((await hostSocketCall("context.poll", { session_id: runtime.session.sessionId, session_file: runtime.session.sessionFile, tokens: ctxTokens(runtime.session), blocked_reason: null }))?.stop === true) hostStop = true;
		let nextP = initialMessage, nextI = initialImages, cont = false; const rem = [...parsed.messages];
		while (!sigDown && !hostStop) {
			if (cont) { cont = false; await runtime.session.sendCustomMessage({ customType: "context_reset_resumed", content: "上下文重置已取消或暂缓，请基于以上最新状态与工具结果继续当前工作。", display: false }, { triggerTurn: true }); }
			else if (nextP !== undefined) { const p = nextP, i = nextI; nextP = undefined; nextI = undefined; await runtime.session.prompt(p, { images: i }); }
			else if (rem.length) await runtime.session.prompt(rem.shift()); else break;
			if (sigDown || hostStop || collectBusy(bridge).finishRequested) break;
			if (!armedReset) continue;
			const req = armedReset; armedReset = null; setWatchers(bridge, true);
			const pb = blockedReason({ turn: null, session: runtime.session, bridge, sigDown, hostStop, post: true });
			if (pb) {
				restoreComp();
				if ((await hostSocketCall("context.poll", { session_id: runtime.session.sessionId, session_file: runtime.session.sessionFile, tokens: ctxTokens(runtime.session), blocked_reason: pb }))?.stop === true) { hostStop = true; break; }
				if (pb === "turn_error" || pb === "turn_aborted") break;
				resumeOnStart = true; cont = true; continue;
			}
			const prep = await hostSocketCall("context.prepare", { session_id: runtime.session.sessionId, request_id: req.request_id });
			if (prep?.stop === true) { hostStop = true; break; }
			if (!prep || prep.ok !== true || prep.ready !== true || prep.state !== "switching") { restoreComp(); resumeOnStart = true; cont = true; continue; }
			const oldId = runtime.session.sessionId;
			try { if ((await runtime.newSession())?.cancelled) { setWatchers(bridge, false); restoreComp(); await reportFail(oldId, req.request_id, "new_session_cancelled"); exitCode = 1; break; } }
			catch (err) { await reportFail(oldId, req.request_id, err instanceof Error ? err.message : String(err)); exitCode = 1; break; }
			emitHdr();
			const com = await commitRetry({ session_id: oldId, request_id: req.request_id, new_session_id: runtime.session.sessionId, new_session_file: runtime.session.sessionFile });
			if (!com || com.ok !== true) { await reportFail(oldId, req.request_id, com?.error || "context_commit_failed"); exitCode = 1; break; }
			if (com.stop === true) { hostStop = true; break; }
			if (com.state !== "completed" || typeof com.prompt !== "string" || !com.prompt.trim()) { await reportFail(oldId, req.request_id, "invalid_commit_prompt"); exitCode = 1; break; }
			resumeOnStart = true; nextP = com.prompt; nextI = undefined;
		}
		if (mode === "text" && exitCode === 0) {
			const last = runtime.session.state.messages[runtime.session.state.messages.length - 1];
			if (last?.role === "assistant") {
				if (last.stopReason === "error" || last.stopReason === "aborted") { console.error(last.errorMessage || `Request ${last.stopReason}`); exitCode = 1; }
				else { for (const c of last.content) if (c.type === "text") og.writeRawStdout(`${c.text}\n`); if (last.stopReason === "length") { console.error("Response was truncated: the model reached its output token limit."); exitCode = 1; } }
			}
		}
	} catch (err) { console.error(err instanceof Error ? err.message : String(err)); exitCode = 1; }
	finally { await dispose(); for (const f of sigOffs) f(); await og.flushRawStdout(); og.restoreStdout(); }
	if (exitCode !== 0) process.exitCode = exitCode;
}
const isDirect = (() => { if (!process.argv[1]) return false; const self = fileURLToPath(import.meta.url); try { return fs.realpathSync(process.argv[1]) === fs.realpathSync(self); } catch { return path.resolve(process.argv[1]) === path.resolve(self); } })();
if (isDirect) await main();
