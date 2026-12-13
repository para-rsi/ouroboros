#!/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node
/**
 * Gen 2 Single-Process Pi 1.8.0 Director SDK Driver (#357)
 *
 * Drop-in headless runner accepting original `pi` CLI argv (minus leading "pi").
 * Preserves Pi 1.8.0 `--mode json` / `text` stdout events, stderr diagnostics,
 * tools, skills, extensions, compaction settings, and signal/exit semantics while
 * coordinating safe in-container session resets with Host over GEN2_HOST_SOCK
 * (`context.poll` -> `context.prepare` -> `runtime.newSession()` -> `context.commit` / `context.fail`).
 *
 * Host is the single source of truth for generation numbers, timers, token thresholds,
 * manual requests/cancellations, and continuation prompts. This driver never self-triggers
 * resets and never mutates Host private state.
 */

import * as fs from "node:fs";
import * as net from "node:net";
import * as path from "node:path";
import { pathToFileURL } from "node:url";

const DEFAULT_PI_DIST_DIR =
	"/mnt/zt/disk4/runtimes/pi-1.8.0/node_modules/@earendil-works/pi-coding-agent/dist";
const DIRECTOR_BRIDGE_KEY = Symbol.for("gen2.director.bridge");

function resolvePiDistDir() {
	const override = (process.env.GEN2_PI_DIST_DIR || "").trim();
	return override || DEFAULT_PI_DIST_DIR;
}

async function importPiModule(relPath) {
	const full = path.join(resolvePiDistDir(), relPath);
	return await import(pathToFileURL(full).href);
}

function getHostSockPath() {
	return process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
}

function getBgJobsDir() {
	return process.env.GEN2_BG_JOBS_DIR || "/scratch/bg-jobs";
}

function getSubagentsDir() {
	return process.env.GEN2_SUBAGENTS_DIR || "/scratch/subagents";
}

function hostSocketCall(operation, data = {}, timeoutMs = 2500) {
	const sockPath = getHostSockPath();
	if (!sockPath || !fs.existsSync(sockPath)) {
		return Promise.resolve(null);
	}
	return new Promise((resolve) => {
		let settled = false;
		const finish = (val) => {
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
		sock.on("data", (chunk) => {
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
		sock.on("end", () => {
			if (!settled && buf.trim()) {
				try {
					finish(JSON.parse(buf.trim()));
				} catch {
					finish(null);
				}
			} else {
				finish(null);
			}
		});
	});
}

function createDirectorBridge() {
	const bridge = {
		watchersSuppressed: false,
		shutdownSignaled: false,
		busyProbes: new Set(),
		watcherControllers: new Set(),
		wakeupCallbacks: new Set(),
		seenTerminalEvals: new Set(),
		seenTerminalDrs: new Set(),
		evalBaselineLoaded: false,
		drBaselineLoaded: false,
	};
	globalThis[DIRECTOR_BRIDGE_KEY] = bridge;
	return bridge;
}

function suppressWatchers(bridge) {
	bridge.watchersSuppressed = true;
	for (const ctrl of bridge.watcherControllers) {
		try {
			ctrl.pause();
		} catch {
			// ignore
		}
	}
}

function resumeWatchers(bridge) {
	bridge.watchersSuppressed = false;
	for (const ctrl of bridge.watcherControllers) {
		try {
			ctrl.resume();
		} catch {
			// ignore
		}
	}
}

function signalBridgeShutdown(bridge) {
	bridge.shutdownSignaled = true;
	for (const wake of Array.from(bridge.wakeupCallbacks)) {
		try {
			wake();
		} catch {
			// ignore
		}
	}
}

function listDiskRunningBgJobs(dirPath) {
	if (!dirPath || !fs.existsSync(dirPath)) return [];
	const running = [];
	try {
		for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
			if (!entry.isDirectory()) continue;
			const metaPath = path.join(dirPath, entry.name, "meta.json");
			if (!fs.existsSync(metaPath)) continue;
			try {
				const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
				if (meta && meta.status === "running") {
					running.push(String(meta.job_id || entry.name));
				}
			} catch {
				// ignore partial write
			}
		}
	} catch {
		// ignore read errors
	}
	return running;
}

function listDiskActiveSubagents(dirPath) {
	if (!dirPath || !fs.existsSync(dirPath)) return [];
	const active = [];
	try {
		for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
			if (!entry.isDirectory()) continue;
			const metaPath = path.join(dirPath, entry.name, "meta.json");
			if (!fs.existsSync(metaPath)) continue;
			try {
				const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
				if (meta && (meta.status === "running" || meta.slot_held === true || meta.terminating === true)) {
					active.push(String(meta.job_id || entry.name));
				}
			} catch {
				// ignore partial write
			}
		}
	} catch {
		// ignore read errors
	}
	return active;
}

function collectBridgeBusyState(bridge) {
	let runningBgCount = 0;
	let activeSubagentCount = 0;
	let finishRequested = false;
	for (const probe of bridge.busyProbes) {
		try {
			const res = probe();
			if (!res || typeof res !== "object") continue;
			if (Array.isArray(res.runningBgIds)) runningBgCount += res.runningBgIds.length;
			if (Array.isArray(res.runningSubagentIds)) activeSubagentCount += res.runningSubagentIds.length;
			if (Array.isArray(res.slotHeldSubagentIds)) activeSubagentCount += res.slotHeldSubagentIds.length;
			if (Array.isArray(res.terminatingSubagentIds)) activeSubagentCount += res.terminatingSubagentIds.length;
			if (res.finishRequested === true) finishRequested = true;
		} catch {
			// ignore probe error
		}
	}
	return { runningBgCount, activeSubagentCount, finishRequested };
}

function isFinishRequested(bridge) {
	return collectBridgeBusyState(bridge).finishRequested;
}

function getContextWindowTokens(session) {
	try {
		const usage = session.getContextUsage();
		if (usage && typeof usage.tokens === "number" && Number.isFinite(usage.tokens)) {
			return Math.round(usage.tokens);
		}
	} catch {
		// ignore
	}
	return null;
}

function computeBlockedReason({ turn, session, bridge, signalShutdown, hostStopRequested, postSettle = false }) {
	if (signalShutdown || hostStopRequested) return "shutdown_requested";
	const inMem = collectBridgeBusyState(bridge);
	if (inMem.finishRequested) return "finish_requested";

	const msg = turn?.message ?? session.messages.findLast((m) => m.role === "assistant");
	if (msg) {
		if (msg.stopReason === "aborted") return "turn_aborted";
		if (msg.stopReason === "error") return "turn_error";
		if (msg.stopReason === "length") return "turn_length_truncated";
	}
	if (postSettle && !session.isIdle) return "session_not_idle";
	if (session.isCompacting) return "compacting";
	if (session.retryAttempt > 0) return "retrying";

	if (inMem.activeSubagentCount > 0 || listDiskActiveSubagents(getSubagentsDir()).length > 0) {
		return "in_flight_subagent";
	}
	if (inMem.runningBgCount > 0 || listDiskRunningBgJobs(getBgJobsDir()).length > 0) {
		return "in_flight_bg_job";
	}
	if (session.pendingMessageCount > 0 || session.agent.hasQueuedMessages()) {
		return "pending_queued_messages";
	}
	return null;
}

async function readPipedStdin() {
	if (process.stdin.isTTY) return undefined;
	const chunks = [];
	for await (const chunk of process.stdin) {
		chunks.push(chunk);
	}
	const text = Buffer.concat(chunks).toString("utf-8");
	return text.length > 0 ? text : undefined;
}

function isLocalPath(value) {
	return (
		value.startsWith("/") ||
		value.startsWith("./") ||
		value.startsWith("../") ||
		value.startsWith("~")
	);
}

function resolveCliPaths(cwd, paths, resolvePath) {
	return paths?.map((value) => (isLocalPath(value) ? resolvePath(value, cwd) : value));
}

function isTruthyEnvFlag(value) {
	if (!value) return false;
	const v = String(value).trim().toLowerCase();
	return v === "1" || v === "true" || v === "yes" || v === "on";
}

async function commitWithRetry(payload, maxAttempts = 3) {
	const delays = [0, 100, 250];
	let lastRes = null;
	for (let attempt = 0; attempt < maxAttempts; attempt++) {
		if (delays[attempt] > 0) {
			await new Promise((r) => setTimeout(r, delays[attempt]));
		}
		const res = await hostSocketCall("context.commit", payload, 3500);
		lastRes = res;
		if (res && typeof res === "object") {
			// Definitive reply from Host (ok or explicit non-ok rejection) — do not retry blindly on explicit rejection.
			if (res.ok === true) return res;
			if (res.retryable !== true) return res;
		}
	}
	return lastRes;
}

async function reportContextFail(sessionId, requestId, errorMessage) {
	await hostSocketCall(
		"context.fail",
		{
			session_id: sessionId,
			request_id: requestId,
			error: String(errorMessage || "context_switch_failed").slice(0, 500),
		},
		2000
	);
}

async function main() {
	const [
		sdk,
		agentDirMod,
		fileProcMod,
		initMsgMod,
		outputGuardMod,
		diagMod,
		jsonEventMod,
		pathsMod,
		shellMod,
	] = await Promise.all([
		importPiModule("index.js"),
		importPiModule("cli/agent-dir-arg.js"),
		importPiModule("cli/file-processor.js"),
		importPiModule("cli/initial-message.js"),
		importPiModule("core/output-guard.js"),
		importPiModule("modes/diagnostics-stderr.js"),
		importPiModule("modes/json-event.js"),
		importPiModule("utils/paths.js"),
		importPiModule("utils/shell.js"),
	]);

	const {
		parseArgs,
		getAgentDir,
		createAgentSessionRuntime,
		createAgentSessionServices,
		createAgentSessionFromServices,
		SessionManager,
		SettingsManager,
		resolveCliModel,
		resolveModelScopeWithDiagnostics,
	} = sdk;
	const { applyAgentDirArg } = agentDirMod;
	const { processFileArguments } = fileProcMod;
	const { buildInitialMessage } = initMsgMod;
	const {
		takeOverStdout,
		restoreStdout,
		writeRawStdout,
		waitForRawStdoutBackpressure,
		flushRawStdout,
	} = outputGuardMod;
	const { writeDiagnosticsToStderr } = diagMod;
	const { toJsonEvent } = jsonEventMod;
	const { normalizePath, resolvePath } = pathsMod;
	const { killTrackedDetachedChildren } = shellMod;

	const cliArgs = process.argv.slice(2);
	const agentDirArg = applyAgentDirArg(cliArgs);
	if (agentDirArg.kind === "error") {
		console.error(`Error: ${agentDirArg.message}`);
		process.exit(1);
	}
	const args = agentDirArg.args;

	const offlineMode = args.includes("--offline") || isTruthyEnvFlag(process.env.PI_OFFLINE);
	if (offlineMode) {
		process.env.PI_OFFLINE = "1";
		process.env.PI_SKIP_VERSION_CHECK = "1";
	}

	const parsed = parseArgs(args);
	if (parsed.diagnostics && parsed.diagnostics.length > 0) {
		for (const d of parsed.diagnostics) {
			console.error(`${d.type === "error" ? "Error" : "Warning"}: ${d.message}`);
		}
		if (parsed.diagnostics.some((d) => d.type === "error")) {
			process.exit(1);
		}
	}
	if (parsed.session && parsed.sessionId) {
		console.error("Error: --session and --session-id are mutually exclusive");
		process.exit(1);
	}
	if (parsed.provider && !parsed.model) {
		console.error(`Error: --provider requires --model (for example: --provider ${parsed.provider} --model <pattern>)`);
		process.exit(1);
	}

	const cwd = process.cwd();
	const agentDir = getAgentDir();
	const outputMode = parsed.mode === "json" ? "json" : "text";
	takeOverStdout();

	const bridge = createDirectorBridge();
	// Hold off async-runtime watchers during startup until initial prompt enters agent_start,
	// avoiding session_start inbox/host events racing against OPENING.md prompt().
	suppressWatchers(bridge);

	const startupSettingsManager = SettingsManager.create(cwd, agentDir, { projectTrusted: true });
	const envSessionDir = process.env.PI_SESSION_DIR;
	const sessionDir =
		(parsed.sessionDir ? normalizePath(parsed.sessionDir) : undefined) ??
		(envSessionDir ? normalizePath(envSessionDir) : undefined) ??
		startupSettingsManager.getSessionDir();

	let sessionManager;
	if (parsed.session) {
		sessionManager = SessionManager.open(resolvePath(parsed.session, cwd), sessionDir);
	} else if (parsed.sessionId) {
		const existingPath =
			typeof SessionManager.findById === "function"
				? SessionManager.findById(cwd, parsed.sessionId, sessionDir)
				: undefined;
		if (existingPath) {
			sessionManager = SessionManager.open(existingPath, sessionDir);
		} else {
			sessionManager = SessionManager.create(cwd, sessionDir, { id: parsed.sessionId });
		}
	} else {
		sessionManager = SessionManager.create(cwd, sessionDir);
	}

	const resolvedExtensionPaths = resolveCliPaths(cwd, parsed.extensions, resolvePath);
	const resolvedSkillPaths = resolveCliPaths(cwd, parsed.skills, resolvePath);
	const resolvedPromptTemplatePaths = resolveCliPaths(cwd, parsed.promptTemplates, resolvePath);
	const resolvedThemePaths = resolveCliPaths(cwd, parsed.themes, resolvePath);

	const createRuntime = async ({ cwd: rtCwd, agentDir: rtAgentDir, sessionManager: rtSessionManager, sessionStartEvent }) => {
		const settingsManager = SettingsManager.create(rtCwd, rtAgentDir, { projectTrusted: true });
		const services = await createAgentSessionServices({
			cwd: rtCwd,
			agentDir: rtAgentDir,
			settingsManager,
			modelRuntimeSignal: AbortSignal.timeout(15_000),
			extensionFlagValues: parsed.unknownFlags,
			resourceLoaderOptions: {
				additionalExtensionPaths: resolvedExtensionPaths,
				additionalSkillPaths: resolvedSkillPaths,
				additionalPromptTemplatePaths: resolvedPromptTemplatePaths,
				additionalThemePaths: resolvedThemePaths,
				noExtensions: parsed.noExtensions,
				disabledBuiltinExtensions: parsed.noMcp ? ["mcp"] : undefined,
				noSkills: parsed.noSkills,
				noPromptTemplates: parsed.noPromptTemplates,
				noThemes: parsed.noThemes,
				noContextFiles: parsed.noContextFiles,
				systemPrompt: parsed.systemPrompt,
				appendSystemPrompt: parsed.appendSystemPrompt,
			},
		});
		const { modelRuntime, resourceLoader } = services;
		const diagnostics = [
			...services.diagnostics,
			...resourceLoader.getExtensions().errors.map(({ path: p, error }) => ({
				type: "error",
				message: `Failed to load extension "${p}": ${error}`,
			})),
			...(resourceLoader.getExtensions().warnings ?? []).map(({ path: p, warning }) => ({
				type: "warning",
				message: `Extension package "${p}": ${warning}`,
			})),
		];

		const modelPatterns = parsed.models ?? settingsManager.getEnabledModels();
		const { scopedModels, diagnostics: modelScopeDiagnostics } =
			modelPatterns && modelPatterns.length > 0
				? await resolveModelScopeWithDiagnostics(modelPatterns, modelRuntime, {
						signal: AbortSignal.timeout(15_000),
					})
				: { scopedModels: [], diagnostics: [] };
		diagnostics.push(...modelScopeDiagnostics);

		const sessionOptions = {};
		let cliThinkingFromModel = false;
		if (parsed.model) {
			const resolved = resolveCliModel({
				cliProvider: parsed.provider,
				cliModel: parsed.model,
				cliThinking: parsed.thinking,
				inlineApiKey: Boolean(parsed.apiKey),
				modelRuntime,
			});
			if (resolved.warning) diagnostics.push({ type: "warning", message: resolved.warning });
			if (resolved.error) diagnostics.push({ type: "error", message: resolved.error });
			if (resolved.model) {
				sessionOptions.model = resolved.model;
				if (!parsed.thinking && resolved.thinkingLevel) {
					sessionOptions.thinkingLevel = resolved.thinkingLevel;
					cliThinkingFromModel = true;
				}
			}
		}
		if (parsed.thinking) {
			sessionOptions.thinkingLevel = parsed.thinking;
		}
		if (scopedModels.length > 0) {
			sessionOptions.scopedModels = scopedModels.map((sm) => ({
				model: sm.model,
				thinkingLevel: sm.thinkingLevel,
			}));
		}
		if (parsed.noTools) {
			sessionOptions.noTools = "all";
		} else if (parsed.noBuiltinTools) {
			sessionOptions.noTools = "builtin";
		}
		if (parsed.tools) sessionOptions.tools = [...parsed.tools];
		if (parsed.excludeTools) sessionOptions.excludeTools = [...parsed.excludeTools];

		if (parsed.apiKey && sessionOptions.model) {
			await modelRuntime.setRuntimeApiKey(sessionOptions.model.provider, parsed.apiKey);
		}

		const created = await createAgentSessionFromServices({
			services,
			sessionManager: rtSessionManager,
			sessionStartEvent,
			model: sessionOptions.model,
			thinkingLevel: sessionOptions.thinkingLevel,
			scopedModels: sessionOptions.scopedModels,
			tools: sessionOptions.tools,
			excludeTools: sessionOptions.excludeTools,
			noTools: sessionOptions.noTools,
		});
		if (created.session.model && (parsed.thinking !== undefined || cliThinkingFromModel)) {
			created.session.setThinkingLevel(created.session.thinkingLevel);
		}
		if (created.modelFallbackMessage && created.session.model) {
			diagnostics.push({ type: "warning", message: created.modelFallbackMessage });
		}
		return { ...created, services, diagnostics };
	};

	const runtime = await createAgentSessionRuntime(createRuntime, {
		cwd: sessionManager.getCwd(),
		agentDir,
		sessionManager,
	});

	const startupDiagnostics = runtime.takeUnreportedDiagnostics();
	writeDiagnosticsToStderr(startupDiagnostics);
	if (runtime.diagnostics.some((d) => d.type === "error")) {
		await runtime.dispose();
		restoreStdout();
		process.exit(1);
	}
	if (!runtime.session.model) {
		console.error("Error: No model selected or available.");
		await runtime.dispose();
		restoreStdout();
		process.exit(1);
	}

	const stdinContent = await readPipedStdin();
	let fileText = "";
	let fileImages = [];
	if (parsed.fileArgs && parsed.fileArgs.length > 0) {
		const processed = await processFileArguments(parsed.fileArgs, {
			autoResizeImages: runtime.services.settingsManager.getImageAutoResize(),
		});
		fileText = processed.text;
		fileImages = processed.images;
	}
	const { initialMessage, initialImages } = buildInitialMessage({
		parsed,
		fileText,
		fileImages,
		stdinContent,
	});

	let exitCode = 0;
	let signalShutdown = false;
	let hostStopRequested = false;
	let armedReset = null;
	let configuredAutoCompaction = runtime.session.settingsManager.getCompactionEnabled();
	let resumeWatchersOnNextAgentStart = true;

	let unsubscribe;
	let unsubscribeBackpressure;
	let disposing;
	let signalCount = 0;
	const signalCleanupHandlers = [];

	const disposeRuntime = () => {
		disposing ??= (async () => {
			signalBridgeShutdown(bridge);
			unsubscribe?.();
			unsubscribeBackpressure?.();
			await runtime.dispose();
		})();
		return disposing;
	};

	for (const signal of ["SIGTERM", "SIGHUP"]) {
		const sigExitCode = signal === "SIGHUP" ? 129 : 143;
		const handler = () => {
			signalCount++;
			signalShutdown = true;
			signalBridgeShutdown(bridge);
			killTrackedDetachedChildren();
			if (signalCount > 1) {
				process.exit(sigExitCode);
			}
			void disposeRuntime().finally(() => {
				process.exit(sigExitCode);
			});
		};
		process.on(signal, handler);
		signalCleanupHandlers.push(() => process.off(signal, handler));
	}

	const rebindSession = async () => {
		const session = runtime.session;
		configuredAutoCompaction = session.settingsManager.getCompactionEnabled();

		unsubscribe?.();
		unsubscribeBackpressure?.();
		unsubscribe = session.subscribe((event) => {
			if (event.type === "agent_start" && resumeWatchersOnNextAgentStart) {
				resumeWatchersOnNextAgentStart = false;
				resumeWatchers(bridge);
			}
			if (outputMode === "json") {
				writeRawStdout(`${JSON.stringify(toJsonEvent(event))}\n`);
			}
		});
		unsubscribeBackpressure =
			outputMode === "json"
				? session.agent.subscribe(async () => {
						await waitForRawStdoutBackpressure();
					})
				: undefined;

		// Wrap session.agent.finishTurn BEFORE session.prompt() starts so agent.js snapshots
		// our wrapper cleanly. Always await Pi's built-in finishTurn first so extension
		// turn_end boundary handlers run and commit drafts before we poll Host.
		const baseFinishTurn = session.agent.finishTurn;
		session.agent.finishTurn = async (turn, signal) => {
			if (armedReset) {
				armedReset = null;
				session.settingsManager.applyOverrides({ compaction: { enabled: configuredAutoCompaction } });
			}
			const baseDecision = await baseFinishTurn?.(turn, signal);
			if (baseDecision?.action === "end") {
				return baseDecision;
			}
			if (signalShutdown || hostStopRequested) {
				return { action: "end" };
			}
			const blockedReason = computeBlockedReason({
				turn,
				session,
				bridge,
				signalShutdown,
				hostStopRequested,
				postSettle: false,
			});
			const tokens = getContextWindowTokens(session);
			const pollRes = await hostSocketCall("context.poll", {
				session_id: session.sessionId,
				session_file: session.sessionFile,
				tokens,
				blocked_reason: blockedReason,
			});
			if (!pollRes || pollRes.ok !== true) {
				return baseDecision;
			}
			if (pollRes.stop === true) {
				hostStopRequested = true;
				signalBridgeShutdown(bridge);
				return { action: "end" };
			}
			if (
				pollRes.ready === true &&
				typeof pollRes.request_id === "string" &&
				pollRes.request_id.length > 0 &&
				!blockedReason &&
				!isFinishRequested(bridge) &&
				!signalShutdown
			) {
				armedReset = {
					request_id: pollRes.request_id,
					generation: pollRes.generation,
				};
				// Prevent _handlePostAgentRun() from spending a wasted compaction LLM call on the
				// outgoing session, without mutating settings.json on disk.
				session.settingsManager.applyOverrides({ compaction: { enabled: false } });
				return { action: "end" };
			}
			return baseDecision;
		};

		await session.bindExtensions({
			mode: outputMode === "json" ? "json" : "print",
			commandContextActions: {
				waitForIdle: () => session.waitForIdle(),
				newSession: async (opts) => runtime.newSession(opts),
				fork: async (entryId, opts) => {
					const r = await runtime.fork(entryId, opts);
					return { cancelled: r.cancelled };
				},
				navigateTree: async (targetId, opts) => {
					const r = await session.navigateTree(targetId, {
						summarize: opts?.summarize,
						customInstructions: opts?.customInstructions,
						replaceInstructions: opts?.replaceInstructions,
						label: opts?.label,
					});
					return { cancelled: r.cancelled };
				},
				switchSession: async (sessionPath, opts) => runtime.switchSession(sessionPath, opts),
				reload: async () => session.reload(),
			},
			onError: (err) => {
				console.error(`Extension error (${err.extensionPath}): ${err.error}`);
			},
		});
	};

	runtime.setRebindSession(async () => {
		await rebindSession();
		writeDiagnosticsToStderr(runtime.takeUnreportedDiagnostics());
	});

	try {
		if (outputMode === "json") {
			const header = runtime.session.sessionManager.getHeader();
			if (header) {
				writeRawStdout(`${JSON.stringify(header)}\n`);
			}
		}
		await rebindSession();

		// Startup handshake with Host: register initial session_id / session_file and check stop.
		const startPoll = await hostSocketCall("context.poll", {
			session_id: runtime.session.sessionId,
			session_file: runtime.session.sessionFile,
			tokens: getContextWindowTokens(runtime.session),
			blocked_reason: null,
		});
		if (startPoll?.stop === true) {
			hostStopRequested = true;
		}

		let nextPrompt = initialMessage;
		let nextImages = initialImages;
		let useCustomContinue = false;
		const remainingMessages = [...parsed.messages];

		while (!signalShutdown && !hostStopRequested) {
			if (useCustomContinue) {
				useCustomContinue = false;
				await runtime.session.sendCustomMessage(
					{
						customType: "context_reset_resumed",
						content: "上下文重置已取消或暂缓，请基于以上最新状态与工具结果继续当前工作。",
						display: false,
					},
					{ triggerTurn: true }
				);
			} else if (nextPrompt !== undefined) {
				const p = nextPrompt;
				const imgs = nextImages;
				nextPrompt = undefined;
				nextImages = undefined;
				await runtime.session.prompt(p, { images: imgs });
			} else if (remainingMessages.length > 0) {
				const m = remainingMessages.shift();
				await runtime.session.prompt(m);
			} else {
				break;
			}

			if (signalShutdown || hostStopRequested || isFinishRequested(bridge)) {
				break;
			}
			if (!armedReset) {
				continue;
			}

			const pendingReq = armedReset;
			armedReset = null;

			// Pause watchers BEFORE post-settle recheck and context.prepare so the outgoing
			// session cannot consume new inbox notes or Host events right before disposal.
			suppressWatchers(bridge);

			// Post-settle secondary verification: re-check queues, bg jobs, subagents, error/aborted.
			const postBlocked = computeBlockedReason({
				turn: null,
				session: runtime.session,
				bridge,
				signalShutdown,
				hostStopRequested,
				postSettle: true,
			});
			if (postBlocked) {
				runtime.session.settingsManager.applyOverrides({
					compaction: { enabled: configuredAutoCompaction },
				});
				const rePoll = await hostSocketCall("context.poll", {
					session_id: runtime.session.sessionId,
					session_file: runtime.session.sessionFile,
					tokens: getContextWindowTokens(runtime.session),
					blocked_reason: postBlocked,
				});
				if (rePoll?.stop === true) {
					hostStopRequested = true;
					break;
				}
				if (postBlocked === "turn_error" || postBlocked === "turn_aborted") {
					break;
				}
				resumeWatchersOnNextAgentStart = true;
				useCustomContinue = true;
				continue;
			}

			// Host prepare gate: only switch when Host transitions request into state==="switching".
			const prepRes = await hostSocketCall("context.prepare", {
				session_id: runtime.session.sessionId,
				request_id: pendingReq.request_id,
			});
			if (prepRes?.stop === true) {
				hostStopRequested = true;
				break;
			}
			if (!prepRes || prepRes.ok !== true || prepRes.ready !== true || prepRes.state !== "switching") {
				// Cancelled or blocked at Host -> restore in-memory compaction and continue OLD session.
				runtime.session.settingsManager.applyOverrides({
					compaction: { enabled: configuredAutoCompaction },
				});
				resumeWatchersOnNextAgentStart = true;
				useCustomContinue = true;
				continue;
			}

			// Authorized switch: watchers are already suppressed; tear down old session and start new one.
			const oldSessionId = runtime.session.sessionId;
			try {
				const switchRes = await runtime.newSession();
				if (switchRes?.cancelled) {
					resumeWatchers(bridge);
					runtime.session.settingsManager.applyOverrides({
						compaction: { enabled: configuredAutoCompaction },
					});
					await reportContextFail(oldSessionId, pendingReq.request_id, "new_session_cancelled");
					exitCode = 1;
					break;
				}
			} catch (err) {
				await reportContextFail(
					oldSessionId,
					pendingReq.request_id,
					err instanceof Error ? err.message : String(err)
				);
				exitCode = 1;
				break;
			}

			if (outputMode === "json") {
				const newHeader = runtime.session.sessionManager.getHeader();
				if (newHeader) {
					writeRawStdout(`${JSON.stringify(newHeader)}\n`);
				}
			}

			// Commit new session ID/path to Host (idempotent retry on transient socket error).
			const commitRes = await commitWithRetry({
				session_id: oldSessionId,
				request_id: pendingReq.request_id,
				new_session_id: runtime.session.sessionId,
				new_session_file: runtime.session.sessionFile,
			});

			if (!commitRes || commitRes.ok !== true) {
				// Unknown/failed commit: NEVER send continuation prompt! Report fail and exit non-zero.
				await reportContextFail(
					oldSessionId,
					pendingReq.request_id,
					commitRes?.error || "context_commit_failed"
				);
				exitCode = 1;
				break;
			}
			if (commitRes.stop === true) {
				hostStopRequested = true;
				break;
			}
			if (
				commitRes.state !== "completed" ||
				typeof commitRes.prompt !== "string" ||
				!commitRes.prompt.trim()
			) {
				await reportContextFail(oldSessionId, pendingReq.request_id, "invalid_commit_prompt");
				exitCode = 1;
				break;
			}

			resumeWatchersOnNextAgentStart = true;
			nextPrompt = commitRes.prompt;
			nextImages = undefined;
		}

		if (outputMode === "text" && exitCode === 0) {
			const state = runtime.session.state;
			const lastMessage = state.messages[state.messages.length - 1];
			if (lastMessage?.role === "assistant") {
				if (lastMessage.stopReason === "error" || lastMessage.stopReason === "aborted") {
					console.error(lastMessage.errorMessage || `Request ${lastMessage.stopReason}`);
					exitCode = 1;
				} else {
					for (const content of lastMessage.content) {
						if (content.type === "text") {
							writeRawStdout(`${content.text}\n`);
						}
					}
					if (lastMessage.stopReason === "length") {
						console.error("Response was truncated: the model reached its output token limit.");
						exitCode = 1;
					}
				}
			}
		}
	} catch (err) {
		console.error(err instanceof Error ? err.message : String(err));
		exitCode = 1;
	} finally {
		await disposeRuntime();
		for (const cleanup of signalCleanupHandlers) {
			cleanup();
		}
		await flushRawStdout();
		restoreStdout();
	}

	if (exitCode !== 0) {
		process.exitCode = exitCode;
	}
}

await main();
