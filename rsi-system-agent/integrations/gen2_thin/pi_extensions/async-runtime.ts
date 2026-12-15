/**
 * Gen 2 Async Runtime Extension for Pi 1.8.0 (Headless-Safe)
 *
 * 1. Async background shell jobs (`bg_start` / `bg_status` / `bg_stop`) with
 *    process-group isolation, automatic `followUp` wakeup on completion, and
 *    guaranteed cleanup on `session_shutdown`.
 * 2. Automatic Host event push (`rsi eval` and `rsi dr` completions) via
 *    lightweight local Unix-socket polling (/run/rsi/host.sock) — zero LLM tokens.
 * 3. Instant live owner `--note` delivery via `steer` from
 *    /inputs/gen2/inbox/notes.jsonl with deduplication in delivered-notes.json.
 */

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

interface BgJob {
	jobId: string;
	command: string;
	cwd: string;
	jobDir: string;
	logPath: string;
	metaPath: string;
	status: BgState;
	pid: number | null;
	startedAt: number;
	finishedAt: number | null;
	exitCode: number | null;
	signal: string | null;
	child: ChildProcess | null;
	timeoutTimer: ReturnType<typeof setTimeout> | null;
	stopRequested: boolean;
}

const KILL_GRACE_MS = 3000;
const TERMINAL_EVAL_STATES = new Set(["scored", "error", "timeout", "cancelled"]);
const TERMINAL_DR_STATES = new Set(["completed", "failed", "error", "cancelled"]);
export const DIRECTOR_BRIDGE_KEY = Symbol.for("gen2.director.bridge");

export interface DirectorBridge {
	watchersSuppressed?: boolean;
	shutdownSignaled?: boolean;
	busyProbes?: Set<() => Record<string, unknown>>;
	watcherControllers?: Set<{ pause: () => void; resume: () => void }>;
	wakeupCallbacks?: Set<() => void>;
	seenTerminalEvals?: Set<string>;
	seenTerminalDrs?: Set<string>;
	evalBaselineLoaded?: boolean;
	drBaselineLoaded?: boolean;
}

export function getDirectorBridge(): DirectorBridge | null {
	const raw = (globalThis as Record<symbol, unknown>)[DIRECTOR_BRIDGE_KEY];
	return raw && typeof raw === "object" ? (raw as DirectorBridge) : null;
}

export function resolveWritableDir(envVar: string, defaultDir: string, fallbackName: string): string {
	const preferred = process.env[envVar] || defaultDir;
	try {
		fs.mkdirSync(preferred, { recursive: true });
		fs.accessSync(preferred, fs.constants.W_OK);
		return preferred;
	} catch {
		const fallback = path.join(os.tmpdir(), fallbackName);
		fs.mkdirSync(fallback, { recursive: true });
		return fallback;
	}
}

export function readDiskJobMeta(rootDir: string, jobId: string): Record<string, unknown> | null {
	const metaPath = path.join(rootDir, jobId, "meta.json");
	if (!fs.existsSync(metaPath)) return null;
	try {
		const parsed = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
		return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
	} catch {
		return null;
	}
}

export function formatErrorMessage(err: unknown): string {
	return err instanceof Error ? err.message : String(err);
}

export function jsonToolResult<T>(
	payload: T,
	options?: { isError?: boolean; pretty?: boolean; details?: unknown },
) {
	const pretty = options?.pretty ?? true;
	const result: {
		content: Array<{ type: "text"; text: string }>;
		details: unknown;
		isError?: true;
	} = {
		content: [{ type: "text", text: JSON.stringify(payload, null, pretty ? 2 : undefined) }],
		details: options && "details" in options ? options.details : payload,
	};
	if (options?.isError) {
		result.isError = true;
	}
	return result;
}

export async function waitBeforeSettle(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	bridge: DirectorBridge | null,
	shouldStop: () => boolean,
	wakeEvents: readonly string[] = ["gen2:wakeup"],
): Promise<void> {
	if (shouldStop()) {
		return;
	}
	await new Promise<void>((resolve) => {
		let done = false;
		const unsubs: Array<() => void> = [];
		const finish = () => {
			if (done) return;
			done = true;
			clearInterval(poll);
			for (const unsub of unsubs) {
				unsub();
			}
			bridge?.wakeupCallbacks?.delete(finish);
			ctx.signal?.removeEventListener("abort", finish);
			resolve();
		};
		for (const eventName of wakeEvents) {
			const unsub = pi.events.on(eventName, () => finish());
			if (typeof unsub === "function") {
				unsubs.push(unsub);
			}
		}
		bridge?.wakeupCallbacks?.add(finish);
		ctx.signal?.addEventListener("abort", finish, { once: true });
		const poll = setInterval(() => {
			if (shouldStop()) {
				finish();
			}
		}, 250);
		poll.unref();
	});
}

function readDiskBgMeta(jobId: string): Record<string, unknown> | null {
	return readDiskJobMeta(resolveBgRoot(), jobId);
}

function normalizePersistedBgMeta(diskMeta: Record<string, unknown>): Record<string, unknown> {
	const wasRunning = diskMeta.status === "running";
	return {
		...diskMeta,
		status: wasRunning ? "stopped" : diskMeta.status,
		from_previous_session: true,
	};
}

function resolveBgRoot(): string {
	return resolveWritableDir("GEN2_BG_JOBS_DIR", "/scratch/bg-jobs", "gen2-bg-jobs");
}

function getHostSockPath(): string {
	return process.env.GEN2_HOST_SOCK || "/run/rsi/host.sock";
}

function getInboxNotesPath(): string {
	return process.env.GEN2_INBOX_NOTES || "/inputs/gen2/inbox/notes.jsonl";
}

function getDeliveredNotesPath(): string {
	const agentDir = getAgentDir();
	try {
		fs.mkdirSync(agentDir, { recursive: true });
		return path.join(agentDir, "delivered-notes.json");
	} catch {
		return path.join(os.tmpdir(), "gen2-delivered-notes.json");
	}
}

export function writeJsonAtomic(filePath: string, data: unknown): void {
	try {
		fs.mkdirSync(path.dirname(filePath), { recursive: true });
		const tmp = `${filePath}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.tmp`;
		fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf-8");
		fs.renameSync(tmp, filePath);
	} catch {
		// best-effort persistence
	}
}

function readTailText(filePath: string, maxLines: number, maxBytes = 8192): string {
	try {
		if (!fs.existsSync(filePath)) return "";
		const stat = fs.statSync(filePath);
		const size = Math.min(stat.size, Math.max(maxBytes, 32 * 1024));
		const fd = fs.openSync(filePath, "r");
		const buf = Buffer.alloc(size);
		try {
			fs.readSync(fd, buf, 0, size, Math.max(0, stat.size - size));
		} finally {
			fs.closeSync(fd);
		}
		const lines = buf.toString("utf-8").split(/\r?\n/);
		const joined = lines.slice(-Math.max(1, maxLines)).join("\n").trim();
		return joined.length > maxBytes ? joined.slice(-maxBytes) : joined;
	} catch {
		return "";
	}
}

export function killProcessGroup(pid: number | null, immediate = false): void {
	if (!pid || pid <= 0) return;
	try {
		process.kill(-pid, immediate ? "SIGKILL" : "SIGTERM");
	} catch {
		try {
			process.kill(pid, immediate ? "SIGKILL" : "SIGTERM");
		} catch {
			return;
		}
	}
	if (!immediate) {
		const timer = setTimeout(() => {
			try {
				process.kill(-pid, "SIGKILL");
			} catch {
				try {
					process.kill(pid, "SIGKILL");
				} catch {
					// already gone
				}
			}
		}, KILL_GRACE_MS);
		timer.unref();
	}
}

function serializeBgMeta(job: BgJob): Record<string, unknown> {
	const endSec = job.finishedAt ?? Date.now() / 1000;
	return {
		job_id: job.jobId,
		command: job.command.slice(0, 500),
		cwd: job.cwd,
		status: job.status,
		pid: job.pid,
		exit_code: job.exitCode,
		signal: job.signal,
		started_at: Number(job.startedAt.toFixed(3)),
		finished_at: job.finishedAt !== null ? Number(job.finishedAt.toFixed(3)) : null,
		elapsed_sec: Number(Math.max(0, endSec - job.startedAt).toFixed(2)),
		log_path: job.logPath,
	};
}

export function hostSocketCall(operation: string, data: Record<string, unknown> = {}, timeoutMs = 1500): Promise<any | null> {
	const sockPath = getHostSockPath();
	if (!sockPath || !fs.existsSync(sockPath)) {
		return Promise.resolve(null);
	}
	return new Promise((resolve) => {
		let settled = false;
		const finish = (val: any | null) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			sock.destroy();
			resolve(val);
		};
		const finishJson = (raw: string) => {
			try {
				finish(JSON.parse(raw));
			} catch {
				finish(null);
			}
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
				finishJson(buf.slice(0, nl));
			}
		});
		sock.on("error", () => finish(null));
		sock.on("end", () => {
			if (!settled && buf.trim()) {
				finishJson(buf.trim());
			} else {
				finish(null);
			}
		});
	});
}

function loadDeliveredNotes(): Set<string> {
	const filePath = getDeliveredNotesPath();
	try {
		if (!fs.existsSync(filePath)) return new Set();
		const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8"));
		if (Array.isArray(parsed?.delivered_ids)) {
			return new Set(parsed.delivered_ids.filter((x: unknown) => typeof x === "string"));
		}
	} catch {
		// ignore corrupt state
	}
	return new Set();
}

function saveDeliveredNotes(ids: Set<string>): void {
	writeJsonAtomic(getDeliveredNotesPath(), {
		delivered_ids: Array.from(ids).sort(),
		updated_at: Number((Date.now() / 1000).toFixed(3)),
	});
}

function formatEvalNotification(row: any): string {
	const id = String(row.id ?? "unknown");
	const state = String(row.state ?? "unknown");
	const parts: string[] = [`[host_event:eval] eval_id=${id} state=${state}`];
	if (typeof row.dev_score === "number") {
		parts.push(`dev_score=${row.dev_score}`);
	}
	if (typeof row.proxy_score === "number") {
		parts.push(`proxy_score=${row.proxy_score}`);
	}
	const deliv = row.delivery;
	if (deliv && typeof deliv === "object") {
		if ("probe_ok" in deliv) parts.push(`probe_ok=${deliv.probe_ok}`);
		else if ("delivery_ready" in deliv) parts.push(`delivery_ready=${deliv.delivery_ready}`);
		if (deliv.failure_reason) parts.push(`failure_reason=${deliv.failure_reason}`);
	}
	if (row.error) {
		parts.push(`error=${row.error}`);
	}
	const telem = row.telemetry;
	if (telem && typeof telem === "object") {
		if (typeof telem.eval_wall_sec === "number") parts.push(`eval_wall=${telem.eval_wall_sec}s`);
		if (typeof telem.probe_wall_sec === "number") parts.push(`probe_wall=${telem.probe_wall_sec}s`);
		if (typeof telem.peak_vram_mb === "number") parts.push(`peak_vram_mb=${telem.peak_vram_mb}`);
	}
	let msg = parts.join(" ");
	if (telem?.error_slices && typeof telem.error_slices === "object") {
		msg += `\nerror_slices: ${JSON.stringify(telem.error_slices)}`;
	}
	if (row.note) {
		msg += `\nnote: ${String(row.note).slice(0, 240)}`;
	}
	return msg;
}

function formatDrNotification(row: any): string {
	const id = String(row.job_id ?? row.id ?? "unknown");
	const status = String(row.status ?? row.state ?? "unknown");
	const parts: string[] = [`[host_event:dr] job_id=${id} status=${status}`];
	if (row.provider) parts.push(`provider=${row.provider}`);
	if (row.report_path) parts.push(`report=${row.report_path}`);
	if (row.error) parts.push(`error=${row.error}`);
	if (row.topic) parts.push(`topic=${String(row.topic).slice(0, 160)}`);
	return parts.join(" ");
}

const BgStartParams = Type.Object({
	command: Type.String({ description: "Shell command to run asynchronously in the background" }),
	cwd: Type.Optional(Type.String({ description: "Optional working directory (default: current working directory)" })),
	env: Type.Optional(Type.Record(Type.String(), Type.String(), { description: "Optional extra environment variables" })),
	timeout_sec: Type.Optional(Type.Number({ description: "Optional hard timeout in seconds" })),
});

const BgStatusParams = Type.Object({
	job_id: Type.Optional(Type.String({ description: "Specific background job_id; omit to list all background jobs" })),
	tail_lines: Type.Optional(Type.Number({ description: "Number of output tail lines to return (default: 40)" })),
});

const BgStopParams = Type.Object({
	job_id: Type.String({ description: "Background job_id to terminate" }),
});

export default function (pi: ExtensionAPI) {
	const bridge = getDirectorBridge();
	const bgJobs = new Map<string, BgJob>();
	const seenTerminalEvals = bridge?.seenTerminalEvals ?? new Set<string>();
	const seenTerminalDrs = bridge?.seenTerminalDrs ?? new Set<string>();
	const deliveredNotes = loadDeliveredNotes();

	let evalBaselineLoaded = Boolean(bridge?.evalBaselineLoaded);
	let drBaselineLoaded = Boolean(bridge?.drBaselineLoaded);
	let shuttingDown = false;
	let finishRequested = false;
	let pollInFlight = false;
	let watchersPaused = Boolean(bridge?.watchersSuppressed);
	let pollTimer: ReturnType<typeof setInterval> | null = null;
	let inboxWatcher: fs.FSWatcher | null = null;

	const emitWakeup = (source: string, id?: string) => {
		try {
			pi.events.emit("gen2:wakeup", { source, id });
		} catch {
			// ignore
		}
	};

	const hasRunningBg = () => {
		for (const job of bgJobs.values()) {
			if (job.status === "running") return true;
		}
		return false;
	};

	const checkOwnerNotes = () => {
		if (shuttingDown || watchersPaused || bridge?.watchersSuppressed) return;
		const notesPath = getInboxNotesPath();
		if (!fs.existsSync(notesPath)) return;
		let raw: string;
		try {
			raw = fs.readFileSync(notesPath, "utf-8");
		} catch {
			return;
		}
		let changed = false;
		const newNotes: any[] = [];
		for (const line of raw.split(/\r?\n/)) {
			const trimmed = line.trim();
			if (!trimmed) continue;
			try {
				const note = JSON.parse(trimmed);
				const noteId = typeof note?.note_id === "string" ? note.note_id : "";
				if (!noteId || deliveredNotes.has(noteId)) continue;
				deliveredNotes.add(noteId);
				changed = true;
				newNotes.push(note);
			} catch {
				// ignore partial line
			}
		}
		if (changed) {
			saveDeliveredNotes(deliveredNotes);
		}
		for (const note of newNotes) {
			const header = `[Owner Note ${note.note_id}${note.ts_utc ? ` (${note.ts_utc})` : ""} from ${note.sender || "owner"}]`;
			const content = `${header}\n${String(note.text || "").trim()}\n\n(Run \`rsi inbox --ack ${note.note_id}\` to acknowledge.)`;
			try {
				pi.sendMessage(
					{
						customType: "owner_note",
						content,
						display: true,
						details: note,
					},
					{ triggerTurn: true, deliverAs: "steer" },
				);
				emitWakeup("owner_note", note.note_id);
			} catch {
				// session may be closing
			}
		}
	};

	const processHostEventBatch = (
		rows: any[] | undefined,
		options: {
			kind: "eval" | "dr";
			wakeupSource: "host_eval" | "host_dr";
			terminalStates: Set<string>;
			seen: Set<string>;
			baselineLoaded: boolean;
			markBaselineLoaded: () => void;
			notifyExisting: boolean;
			extractId: (row: any) => string;
			extractBaselineId: (row: any) => string;
			extractState: (row: any) => string;
			format: (row: any) => string;
		},
	) => {
		if (!Array.isArray(rows)) return;
		if (!options.baselineLoaded) {
			options.markBaselineLoaded();
			if (!options.notifyExisting) {
				for (const row of rows) {
					const id = options.extractBaselineId(row);
					const state = options.extractState(row);
					if (id && options.terminalStates.has(state)) {
						options.seen.add(id);
					}
				}
			}
		}
		for (const row of rows) {
			const id = options.extractId(row);
			const state = options.extractState(row);
			if (!id || !options.terminalStates.has(state) || options.seen.has(id)) {
				continue;
			}
			if (shuttingDown || watchersPaused || bridge?.watchersSuppressed) {
				break;
			}
			options.seen.add(id);
			try {
				pi.sendMessage(
					{
						customType: "host_event",
						content: options.format(row),
						display: true,
						details: { kind: options.kind, ...row },
					},
					{ triggerTurn: true, deliverAs: "followUp" },
				);
				emitWakeup(options.wakeupSource, id);
			} catch {
				// session closing
			}
		}
	};

	const pollHostEvents = async () => {
		if (shuttingDown || pollInFlight || watchersPaused || bridge?.watchersSuppressed) return;
		pollInFlight = true;
		try {
			checkOwnerNotes();

			const notifyExisting = process.env.GEN2_NOTIFY_EXISTING_ON_START === "1";

			const evalRes = await hostSocketCall("eval.list", {});
			processHostEventBatch(evalRes?.evals, {
				kind: "eval",
				wakeupSource: "host_eval",
				terminalStates: TERMINAL_EVAL_STATES,
				seen: seenTerminalEvals,
				baselineLoaded: evalBaselineLoaded,
				markBaselineLoaded: () => {
					evalBaselineLoaded = true;
					if (bridge) bridge.evalBaselineLoaded = true;
				},
				notifyExisting,
				extractId: (row) => (typeof row?.id === "string" ? row.id : ""),
				extractBaselineId: (row) => (row?.id ? String(row.id) : ""),
				extractState: (row) => String(row?.state ?? ""),
				format: formatEvalNotification,
			});

			const drRes = await hostSocketCall("dr.list", {});
			processHostEventBatch(drRes?.jobs, {
				kind: "dr",
				wakeupSource: "host_dr",
				terminalStates: TERMINAL_DR_STATES,
				seen: seenTerminalDrs,
				baselineLoaded: drBaselineLoaded,
				markBaselineLoaded: () => {
					drBaselineLoaded = true;
					if (bridge) bridge.drBaselineLoaded = true;
				},
				notifyExisting,
				extractId: (row) => String(row?.job_id ?? row?.id ?? ""),
				extractBaselineId: (row) => String(row?.job_id ?? row?.id ?? ""),
				extractState: (row) => String(row?.status ?? row?.state ?? ""),
				format: formatDrNotification,
			});
		} finally {
			pollInFlight = false;
		}
	};

	const stopWatchers = () => {
		if (pollTimer) {
			clearInterval(pollTimer);
			pollTimer = null;
		}
		if (inboxWatcher) {
			try {
				inboxWatcher.close();
			} catch {
				// ignore
			}
			inboxWatcher = null;
		}
	};

	const startWatchers = () => {
		if (pollTimer || shuttingDown || watchersPaused || bridge?.watchersSuppressed) return;
		const intervalMs = Math.max(150, Number(process.env.GEN2_EVENT_POLL_MS) || 2500);
		void pollHostEvents();
		pollTimer = setInterval(() => {
			void pollHostEvents();
		}, intervalMs);
		pollTimer.unref();

		const inboxDir = path.dirname(getInboxNotesPath());
		try {
			if (fs.existsSync(inboxDir)) {
				inboxWatcher = fs.watch(inboxDir, (_eventType, filename) => {
					if (!filename || filename === path.basename(getInboxNotesPath())) {
						checkOwnerNotes();
					}
				});
				inboxWatcher.on("error", () => {
					// fallback polling timer continues
				});
			}
		} catch {
			// polling timer handles delivery cleanly
		}
	};

	const busyProbe = () => ({
		runningBgIds: Array.from(bgJobs.values())
			.filter((j) => j.status === "running")
			.map((j) => j.jobId),
		finishRequested,
	});
	const watcherController = {
		pause: () => {
			watchersPaused = true;
			stopWatchers();
		},
		resume: () => {
			watchersPaused = false;
			if (!shuttingDown) {
				startWatchers();
			}
		},
	};
	bridge?.busyProbes?.add(busyProbe);
	bridge?.watcherControllers?.add(watcherController);

	const stopRunningBgJob = (job: BgJob, immediate: boolean): boolean => {
		if (job.timeoutTimer) {
			clearTimeout(job.timeoutTimer);
			job.timeoutTimer = null;
		}
		if (job.status !== "running") return false;
		job.stopRequested = true;
		killProcessGroup(job.pid, immediate);
		job.status = "stopped";
		job.finishedAt = Date.now() / 1000;
		writeJsonAtomic(job.metaPath, serializeBgMeta(job));
		return true;
	};

	const onProcessExit = () => {
		cleanupAll(true);
	};

	const cleanupAll = (immediate = false) => {
		shuttingDown = true;
		process.off("exit", onProcessExit);
		bridge?.busyProbes?.delete(busyProbe);
		bridge?.watcherControllers?.delete(watcherController);
		stopWatchers();
		for (const job of bgJobs.values()) {
			stopRunningBgJob(job, immediate);
		}
	};

	pi.on("session_start", () => {
		watchersPaused = Boolean(bridge?.watchersSuppressed);
		startWatchers();
	});

	pi.on("tool_execution_end", (event) => {
		if (event.toolName === "bash") {
			const text = JSON.stringify(event.result ?? "");
			if (text.includes('"finish_requested": true') || text.includes('"finish_requested":true')) {
				finishRequested = true;
				try {
					pi.events.emit("gen2:finish_requested", {});
				} catch {
					// ignore
				}
			}
		}
	});

	pi.on("session_shutdown", () => {
		cleanupAll(false);
	});

	process.on("exit", onProcessExit);

	pi.on("agent_before_settle", async (_event, ctx: ExtensionContext) => {
		await waitBeforeSettle(
			pi,
			ctx,
			bridge,
			() =>
				shuttingDown ||
				Boolean(bridge?.shutdownSignaled) ||
				finishRequested ||
				Boolean(ctx.signal?.aborted) ||
				ctx.hasPendingMessages() ||
				!hasRunningBg(),
		);
	});

	pi.registerTool({
		name: "bg_start",
		label: "Background Command Start",
		description:
			"Run a shell command asynchronously in a background process group and return immediately. " +
			"Output is logged to /scratch/bg-jobs/<job_id>/output.log and a followUp wakeup is sent automatically on exit.",
		parameters: BgStartParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			startWatchers();
			const root = resolveBgRoot();
			const jobId = `bg-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`;
			const jobDir = path.join(root, jobId);
			fs.mkdirSync(jobDir, { recursive: true });

			const cwd = params.cwd ? path.resolve(ctx.cwd, params.cwd) : ctx.cwd;
			const logPath = path.join(jobDir, "output.log");
			const metaPath = path.join(jobDir, "meta.json");

			const shell = fs.existsSync("/bin/bash") ? "/bin/bash" : "/bin/sh";
			const shellArgs = shell === "/bin/bash" ? ["-lc", params.command] : ["-c", params.command];
			const env: NodeJS.ProcessEnv = { ...process.env, ...(params.env || {}) };

			const outFd = fs.openSync(logPath, "a");
			let child: ChildProcess;
			try {
				child = spawn(shell, shellArgs, {
					cwd,
					env,
					detached: true,
					stdio: ["ignore", outFd, outFd],
				});
			} catch (err) {
				fs.closeSync(outFd);
				return jsonToolResult({ ok: false, error: formatErrorMessage(err) }, { isError: true, pretty: false, details: { ok: false } });
			}
			fs.closeSync(outFd);

			const job: BgJob = {
				jobId,
				command: params.command,
				cwd,
				jobDir,
				logPath,
				metaPath,
				status: "running",
				pid: child.pid ?? null,
				startedAt: Date.now() / 1000,
				finishedAt: null,
				exitCode: null,
				signal: null,
				child,
				timeoutTimer: null,
				stopRequested: false,
			};
			bgJobs.set(jobId, job);
			writeJsonAtomic(metaPath, serializeBgMeta(job));

			let settled = false;
			const finalize = (state: BgState, code: number | null, sig: string | null) => {
				if (settled) return;
				settled = true;
				if (job.timeoutTimer) {
					clearTimeout(job.timeoutTimer);
					job.timeoutTimer = null;
				}
				job.child = null;
				job.status = job.stopRequested ? "stopped" : state;
				job.exitCode = code;
				job.signal = sig;
				job.finishedAt = Date.now() / 1000;
				const meta = serializeBgMeta(job);
				writeJsonAtomic(metaPath, meta);

				if (!shuttingDown && !job.stopRequested) {
					const tail = readTailText(logPath, 40, 4096) || "(no output)";
					const content =
						`[bg_done] job_id=${job.jobId} status=${job.status} exit_code=${job.exitCode ?? "null"} ` +
						`elapsed=${meta.elapsed_sec}s log=${job.logPath}\n` +
						`command: ${job.command.slice(0, 200)}\n` +
						`--- output tail ---\n${tail}`;
					try {
						pi.sendMessage(
							{
								customType: "bg_done",
								content,
								display: true,
								details: meta,
							},
							{ triggerTurn: true, deliverAs: "followUp" },
						);
					} catch {
						// session closing
					}
				}
				emitWakeup("bg", job.jobId);
			};

			if (params.timeout_sec && params.timeout_sec > 0 && Number.isFinite(params.timeout_sec)) {
				job.timeoutTimer = setTimeout(() => {
					if (job.status === "running") {
						killProcessGroup(job.pid, false);
						finalize("timeout", 124, "SIGTERM");
					}
				}, params.timeout_sec * 1000);
				job.timeoutTimer.unref();
			}

			child.on("error", () => {
				finalize("failed", 1, null);
			});

			child.on("close", (code, sig) => {
				if (job.stopRequested) {
					finalize("stopped", code, sig);
				} else if (code === 0) {
					finalize("completed", 0, sig);
				} else {
					finalize("failed", code ?? 1, sig);
				}
			});

			return jsonToolResult({
				ok: true,
				job_id: job.jobId,
				pid: job.pid,
				status: job.status,
				cwd: job.cwd,
				log_path: job.logPath,
			});
		},
	});

	pi.registerTool({
		name: "bg_status",
		label: "Background Command Status",
		description: "List all background commands or inspect one job's status and output tail.",
		parameters: BgStatusParams,
		async execute(_toolCallId, params) {
			const tailLines = Math.max(1, Math.min(200, Math.floor(params.tail_lines ?? 40)));
			if (params.job_id) {
				const job = bgJobs.get(params.job_id);
				if (job) {
					return jsonToolResult({
						ok: true,
						...serializeBgMeta(job),
						output_tail: readTailText(job.logPath, tailLines, 8192),
					});
				}
				const diskMeta = readDiskBgMeta(params.job_id);
				if (diskMeta) {
					const normalized = normalizePersistedBgMeta(diskMeta);
					const logPath = typeof diskMeta.log_path === "string" ? diskMeta.log_path : "";
					return jsonToolResult({
						ok: true,
						...normalized,
						output_tail: logPath ? readTailText(logPath, tailLines, 8192) : "",
					});
				}
				return jsonToolResult(
					{ ok: false, error: `Unknown bg job_id: ${params.job_id}` },
					{ isError: true, pretty: false, details: { ok: false } },
				);
			}
			const jobsList: Record<string, unknown>[] = [];
			const seen = new Set<string>();
			for (const j of bgJobs.values()) {
				seen.add(j.jobId);
				jobsList.push(serializeBgMeta(j));
			}
			const root = resolveBgRoot();
			try {
				for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
					if (!entry.isDirectory() || seen.has(entry.name)) continue;
					const diskMeta = readDiskBgMeta(entry.name);
					if (!diskMeta) continue;
					jobsList.push(normalizePersistedBgMeta(diskMeta));
				}
			} catch {
				// ignore read errors
			}
			return jsonToolResult({ ok: true, count: jobsList.length, jobs: jobsList });
		},
	});

	pi.registerTool({
		name: "bg_stop",
		label: "Background Command Stop",
		description: "Terminate a running background command process group cleanly (SIGTERM -> SIGKILL after 3s).",
		parameters: BgStopParams,
		async execute(_toolCallId, params) {
			const job = bgJobs.get(params.job_id);
			if (!job) {
				return jsonToolResult(
					{ ok: false, error: `Unknown bg job_id: ${params.job_id}` },
					{ isError: true, pretty: false, details: { ok: false } },
				);
			}
			const wasRunning = stopRunningBgJob(job, false);
			if (wasRunning) {
				emitWakeup("bg_stop", job.jobId);
			}
			return jsonToolResult({ ok: true, job_id: job.jobId, was_running: wasRunning, status: job.status });
		},
	});
}
