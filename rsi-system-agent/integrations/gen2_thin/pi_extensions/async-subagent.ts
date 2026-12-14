/**
 * Gen 2 Async Subagent Extension for Pi 1.8.0 (Headless-Safe)
 *
 * Provides non-blocking subagent execution with automatic followUp wakeup on
 * completion, optional workdir / isolated workdir, optional CUDA_VISIBLE_DEVICES
 * pinning for multi-GPU runs, session resumption via subagent_send, and strict
 * process-group cleanup on shutdown so zero orphan GPU processes survive.
 */

import { spawn, type ChildProcess } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { CONFIG_DIR_NAME, getAgentDir, parseFrontmatter } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

interface AgentProfile {
	name: string;
	description: string;
	tools?: string[];
	model?: string;
	callerScope?: string;
	systemPrompt: string;
	source: string;
	filePath: string;
}

type AgentFrontmatter = {
	name?: unknown;
	description?: unknown;
	tools?: unknown;
	model?: unknown;
	caller_scope?: unknown;
};

type SubagentState = "running" | "completed" | "failed" | "timeout" | "stopped" | "rate_limited_retryable";

interface SubagentJob {
	jobId: string;
	agent: string;
	isDirectorOnly: boolean;
	model?: string;
	tools?: string[];
	systemPromptPath?: string;
	workdir: string;
	gpu?: string;
	jobDir: string;
	sessionPath: string;
	logPath: string;
	stderrPath: string;
	inboxPath: string;
	metaPath: string;
	summaryPath: string;
	status: SubagentState;
	pid: number | null;
	startedAt: number;
	finishedAt: number | null;
	exitCode: number | null;
	turns: number;
	toolCalls: number;
	roundToolCalls: number;
	round: number;
	generation: number;
	slotHeld: boolean;
	terminating: boolean;
	timeoutTriggered: boolean;
	lastTool: string | null;
	finalOutput: string;
	errorMessage: string | null;
	transientErrors: number;
	autoResumeCount: number;
	retryable: boolean;
	failureKind: "infrastructure_rate_limit" | null;
	child: ChildProcess | null;
	timeoutTimer: ReturnType<typeof setTimeout> | null;
	autoResumeTimer: ReturnType<typeof setTimeout> | null;
	stopRequested: boolean;
}

const DEFAULT_SUBAGENT_TIMEOUT_SEC = 1800;
const DEFAULT_MAX_CONCURRENT_SUBAGENTS = 6;
const RECENT_SUBAGENTS = 6;
const STATUS_PREVIEW_CHARS = 400;
const KILL_GRACE_MS = 3000;
const MAX_AUTO_RESUMES = 2;
const DEFAULT_AUTO_RESUME_BACKOFF_MS = [5000, 15000];
const AUTO_RESUME_PROMPT = "上一轮遭遇上游瞬态断流，请从断点继续未完成步骤，不要重复已完成的工作。";
const SUBAGENT_STATUS_LOG_MAX_BYTES = 1536;
const SUBAGENT_STATUS_EVENT_PREVIEW_BYTES = 200;
const DIRECTOR_BRIDGE_KEY = Symbol.for("gen2.director.bridge");

interface DirectorBridge {
	shutdownSignaled?: boolean;
	busyProbes?: Set<() => Record<string, unknown>>;
	wakeupCallbacks?: Set<() => void>;
}

function getDirectorBridge(): DirectorBridge | null {
	const raw = (globalThis as Record<symbol, unknown>)[DIRECTOR_BRIDGE_KEY];
	return raw && typeof raw === "object" ? (raw as DirectorBridge) : null;
}
const STALE_AFTER_RESTART_MSG =
	"Subagent job_id no longer active after session restart; start a fresh subagent_start if needed";
const PERMANENT_NON_RETRYABLE_RE =
	/\b(?:budget_exhausted|alt_worker_call_cap_reached|alt_worker_director_only|alt_worker_endpoint_forbidden|alt_worker_quota_low|auth_hard_error|route_mismatch|policy_rejected|content_policy|quota_exhausted|insufficient_quota|invalid_api_key|model_not_allowed|permission_denied)\b/i;
const RETRYABLE_RELAY_CODE_RE =
	/\b(?:budget_in_flight|max_concurrent_subagents_reached|alt_worker_concurrency_limit)\b/i;
const TRANSIENT_STREAM_RE =
	/(?:in-stream error|\bgateway_rejected\b|\bbudget_in_flight\b|上游断流|\bUND_ERR_SOCKET\b|Connection closed|\bTransferEncodingError\b|stream ended before a terminal response event|\bupstream_disconnected\b)/i;
const EXPLICIT_HTTP_429_RE =
	/(?:(?:\bhttp(?:\/1\.[01]|\/2)?\s*|\bstatus(?:\s+code)?\s*[:=]?\s*|\berror\s*[:=]?\s*)429\b|\b429\s+too\s+many\s+requests\b|\btoo\s+many\s+requests\b|\brate[_ -]?limit(?:ed|ing)?\b)/i;

function resolveMaxConcurrentSubagents(): number {
	const raw = (process.env.GEN2_MAX_CONCURRENT_SUBAGENTS || "").trim();
	if (!raw) return DEFAULT_MAX_CONCURRENT_SUBAGENTS;
	const parsed = Number.parseInt(raw, 10);
	if (!Number.isFinite(parsed) || parsed <= 0) return DEFAULT_MAX_CONCURRENT_SUBAGENTS;
	return parsed;
}

function isRateLimitedRetryableError(errMsg: string | null, stderrTail: string, roundToolCalls: number): boolean {
	const combined = `${errMsg || ""}\n${stderrTail || ""}`;
	if (!combined.trim() || PERMANENT_NON_RETRYABLE_RE.test(combined)) return false;
	if (RETRYABLE_RELAY_CODE_RE.test(combined)) return true;
	return roundToolCalls === 0 && EXPLICIT_HTTP_429_RE.test(combined);
}

function isTransientStreamRetryableError(errMsg: string | null, stderrTail: string): boolean {
	const combined = `${errMsg || ""}\n${stderrTail || ""}`;
	if (!combined.trim() || PERMANENT_NON_RETRYABLE_RE.test(combined)) return false;
	return TRANSIENT_STREAM_RE.test(combined);
}

function resolveAutoResumeBackoffMs(attemptIndex: number): number {
	const raw = (process.env.GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS || "").trim();
	if (raw) {
		const parts = raw
			.split(",")
			.map((s) => Number.parseInt(s.trim(), 10))
			.filter((n) => Number.isFinite(n) && n >= 0);
		if (parts.length > 0) {
			return parts[Math.min(attemptIndex, parts.length - 1)];
		}
	}
	return DEFAULT_AUTO_RESUME_BACKOFF_MS[Math.min(attemptIndex, DEFAULT_AUTO_RESUME_BACKOFF_MS.length - 1)];
}

function resolveOutputTruncationExtPath(): string | null {
	const envPath = (process.env.GEN2_OUTPUT_TRUNCATION_EXT || "").trim();
	if (envPath && fs.existsSync(envPath)) return envPath;
	const candidates: string[] = [];
	try {
		if (typeof __dirname === "string" && __dirname) {
			candidates.push(path.join(__dirname, "output-truncation.ts"));
		}
	} catch {
		// ESM runtime without __dirname
	}
	try {
		if (typeof import.meta?.url === "string" && import.meta.url.startsWith("file://")) {
			candidates.push(path.join(path.dirname(fileURLToPath(import.meta.url)), "output-truncation.ts"));
		}
	} catch {
		// CJS runtime without import.meta.url
	}
	candidates.push("/inputs/pi-extensions/output-truncation.ts");
	for (const cand of candidates) {
		if (cand && fs.existsSync(cand)) return cand;
	}
	return null;
}

function readDiskMeta(jobId: string): Record<string, unknown> | null {
	const diskMetaPath = path.join(resolveSubagentsRoot(), jobId, "meta.json");
	if (!fs.existsSync(diskMetaPath)) return null;
	try {
		const parsed = JSON.parse(fs.readFileSync(diskMetaPath, "utf-8"));
		return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
	} catch {
		return null;
	}
}

function normalizePersistedMeta(diskMeta: Record<string, unknown>): Record<string, unknown> {
	const wasRunning = diskMeta.status === "running";
	return {
		...diskMeta,
		status: wasRunning ? "stopped" : diskMeta.status,
		active: false,
		from_previous_session: true,
		...(wasRunning ? { stale_after_restart: true, note: STALE_AFTER_RESTART_MSG } : {}),
	};
}

function resolveSubagentsRoot(): string {
	const preferred = process.env.GEN2_SUBAGENTS_DIR || "/scratch/subagents";
	try {
		fs.mkdirSync(preferred, { recursive: true });
		fs.accessSync(preferred, fs.constants.W_OK);
		return preferred;
	} catch {
		const fallback = path.join(os.tmpdir(), "gen2-subagents");
		fs.mkdirSync(fallback, { recursive: true });
		return fallback;
	}
}

function parseToolList(value: unknown): string[] | undefined {
	const raw = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
	const tools = raw
		.filter((t): t is string => typeof t === "string")
		.map((t) => t.trim())
		.filter(Boolean);
	return tools.length > 0 ? tools : undefined;
}

function loadAgentsFromDir(dir: string, source: string): AgentProfile[] {
	const out: AgentProfile[] = [];
	if (!fs.existsSync(dir)) return out;
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(dir, { withFileTypes: true });
	} catch {
		return out;
	}
	for (const entry of entries) {
		if (!entry.name.endsWith(".md")) continue;
		if (!entry.isFile() && !entry.isSymbolicLink()) continue;
		const filePath = path.join(dir, entry.name);
		let raw: string;
		try {
			raw = fs.readFileSync(filePath, "utf-8");
		} catch {
			continue;
		}
		try {
			const { frontmatter, body } = parseFrontmatter<AgentFrontmatter>(raw);
			if (typeof frontmatter.name !== "string" || !frontmatter.name.trim()) continue;
			out.push({
				name: frontmatter.name.trim(),
				description: typeof frontmatter.description === "string" ? frontmatter.description.trim() : "",
				tools: parseToolList(frontmatter.tools),
				model: typeof frontmatter.model === "string" && frontmatter.model.trim() ? frontmatter.model.trim() : undefined,
				callerScope:
					typeof frontmatter.caller_scope === "string" && frontmatter.caller_scope.trim()
						? frontmatter.caller_scope.trim()
						: undefined,
				systemPrompt: body.trim(),
				source,
				filePath,
			});
		} catch {
			continue;
		}
	}
	return out;
}

function findProjectAgentsDir(cwd: string): string | null {
	let current = cwd;
	while (true) {
		const cand = path.join(current, CONFIG_DIR_NAME, "agents");
		try {
			if (fs.statSync(cand).isDirectory()) return cand;
		} catch {
			// continue walking up
		}
		const parent = path.dirname(current);
		if (parent === current) return null;
		current = parent;
	}
}

function discoverProfiles(cwd: string): Map<string, AgentProfile> {
	const map = new Map<string, AgentProfile>();
	const searchDirs: Array<{ dir: string; source: string }> = [
		{ dir: "/inputs/gen2/agents", source: "inputs" },
		{ dir: path.join(getAgentDir(), "agents"), source: "user" },
	];
	const projDir = findProjectAgentsDir(cwd);
	if (projDir) searchDirs.push({ dir: projDir, source: "project" });
	for (const { dir, source } of searchDirs) {
		for (const prof of loadAgentsFromDir(dir, source)) {
			map.set(prof.name, prof);
		}
	}
	return map;
}

function getPiInvocation(args: string[]): { command: string; args: string[] } {
	const envPiBin = (process.env.GEN2_PI_CLI_BIN || "").trim();
	if (envPiBin && fs.existsSync(envPiBin)) {
		return { command: envPiBin, args };
	}
	const currentScript = process.argv[1];
	const isBunVirtual =
		currentScript !== undefined &&
		(currentScript.startsWith("/$bunfs/root/") || /^[A-Za-z]:[\\/]~BUN[\\/]root[\\/]/.test(currentScript));
	const base = currentScript ? path.basename(currentScript) : "";
	const isPiCliScript = base === "cli.js" || base === "pi";
	if (currentScript && !isBunVirtual && isPiCliScript && fs.existsSync(currentScript)) {
		return { command: process.execPath, args: [currentScript, ...args] };
	}
	const piBin = "/mnt/zt/disk4/runtimes/pi-1.8.0/bin/pi";
	if (fs.existsSync(piBin)) {
		return { command: piBin, args };
	}
	return { command: "pi", args };
}

function extractTextFromMessage(msg: any): string {
	if (!msg || typeof msg !== "object") return "";
	const content = msg.content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((part: any) => part && part.type === "text" && typeof part.text === "string")
		.map((part: any) => part.text)
		.join("\n")
		.trim();
}

function truncateUtf8Bytes(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf-8");
	if (buf.length <= maxBytes) return text;
	if (maxBytes <= 3) return buf.subarray(0, Math.max(0, maxBytes)).toString("utf-8").replace(/\uFFFD$/, "");
	return buf.subarray(0, maxBytes - 3).toString("utf-8").replace(/\uFFFD$/, "") + "...";
}

function collapseWhitespace(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

function formatCompactTimestamp(raw: unknown): string {
	if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
		const ms = raw > 1e12 ? raw : raw * 1000;
		return new Date(ms).toISOString().slice(11, 19) + "Z";
	}
	if (typeof raw === "string" && raw.trim()) {
		return raw.trim().slice(0, 24);
	}
	return "";
}

function extractFirstToolCallName(msg: any): string {
	if (!msg || !Array.isArray(msg.content)) return "";
	for (const part of msg.content) {
		if (part && part.type === "toolCall" && typeof part.name === "string" && part.name) {
			return part.name;
		}
	}
	return "";
}

function summarizeEventLine(line: string): string {
	try {
		const ev = JSON.parse(line);
		if (ev && typeof ev === "object" && !Array.isArray(ev)) {
			const ts = formatCompactTimestamp(ev.timestamp ?? ev.ts ?? ev.message?.timestamp);
			const type = typeof ev.type === "string" && ev.type ? ev.type : "event";
			const toolName =
				(typeof ev.toolName === "string" && ev.toolName) ||
				(typeof ev.tool_name === "string" && ev.tool_name) ||
				extractFirstToolCallName(ev.message) ||
				"";
			let rawText = "";
			if (ev.message && typeof ev.message === "object") {
				rawText = extractTextFromMessage(ev.message);
			} else if (typeof ev.text === "string") {
				rawText = ev.text;
			}
			const textPreview = rawText ? truncateUtf8Bytes(collapseWhitespace(rawText), SUBAGENT_STATUS_EVENT_PREVIEW_BYTES) : "";
			let rawErr = "";
			if (typeof ev.message?.errorMessage === "string" && ev.message.errorMessage) {
				rawErr = ev.message.errorMessage;
			} else if (typeof ev.errorMessage === "string" && ev.errorMessage) {
				rawErr = ev.errorMessage;
			} else if (typeof ev.error === "string" && ev.error) {
				rawErr = ev.error;
			} else if (ev.message?.stopReason === "error") {
				rawErr = "stopReason=error";
			}
			const errPreview = rawErr ? truncateUtf8Bytes(collapseWhitespace(rawErr), SUBAGENT_STATUS_EVENT_PREVIEW_BYTES) : "";

			const parts: string[] = [];
			if (ts) parts.push(`[${ts}]`);
			parts.push(type);
			if (toolName) parts.push(`tool=${toolName}`);
			if (textPreview) parts.push(`text=${JSON.stringify(textPreview)}`);
			if (errPreview) parts.push(`error=${JSON.stringify(errPreview)}`);
			return parts.join(" ");
		}
	} catch {
		// Never fall back to raw/truncated lines (could expose partial thinkingSignature blobs).
	}
	return "";
}

function readTailLines(filePath: string, maxLines: number, maxReadBytes = 64 * 1024, requireCompleteWindow = false): string[] {
	try {
		if (!fs.existsSync(filePath)) return [];
		const stat = fs.statSync(filePath);
		const readBytes = Math.min(stat.size, maxReadBytes);
		const fd = fs.openSync(filePath, "r");
		const buf = Buffer.alloc(readBytes);
		try {
			fs.readSync(fd, buf, 0, readBytes, Math.max(0, stat.size - readBytes));
		} finally {
			fs.closeSync(fd);
		}
		let raw = buf.toString("utf-8");
		if (stat.size > readBytes) {
			const firstNl = raw.indexOf("\n");
			if (firstNl < 0) {
				if (requireCompleteWindow) return [];
			} else {
				raw = raw.slice(firstNl + 1);
			}
		}
		const lines = raw.split(/\r?\n/).filter((l) => l.length > 0);
		return lines.slice(-Math.max(1, maxLines));
	} catch {
		return [];
	}
}

function readSummarizedLogEvents(
	filePath: string,
	maxEvents: number,
	maxTotalBytes = SUBAGENT_STATUS_LOG_MAX_BYTES,
): string[] {
	const rawLines = readTailLines(filePath, maxEvents, 256 * 1024, true);
	if (rawLines.length === 0) return [];
	const summaries = rawLines.map(summarizeEventLine).filter((s) => s.length > 0);
	const out: string[] = [];
	let usedBytes = 0;
	for (let i = summaries.length - 1; i >= 0; i--) {
		const item = summaries[i];
		const cost = Buffer.byteLength(item, "utf-8") + 4;
		if (out.length > 0 && usedBytes + cost > maxTotalBytes) {
			break;
		}
		if (out.length === 0 && cost > maxTotalBytes) {
			out.unshift(truncateUtf8Bytes(item, Math.max(64, maxTotalBytes - 16)));
			break;
		}
		out.unshift(item);
		usedBytes += cost;
	}
	return out;
}

function writeJsonAtomic(filePath: string, data: unknown): void {
	try {
		fs.mkdirSync(path.dirname(filePath), { recursive: true });
		const tmp = `${filePath}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.tmp`;
		fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf-8");
		fs.renameSync(tmp, filePath);
	} catch {
		// best-effort metadata persistence
	}
}

function killProcessGroup(pid: number | null, immediate = false): void {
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
					// already exited
				}
			}
		}, KILL_GRACE_MS);
		timer.unref();
	}
}

function serializeMeta(job: SubagentJob): Record<string, unknown> {
	const nowSec = Date.now() / 1000;
	const endSec = job.finishedAt ?? nowSec;
	return {
		job_id: job.jobId,
		agent: job.agent,
		model: job.model ?? null,
		status: job.status,
		pid: job.pid,
		workdir: job.workdir,
		gpu: job.gpu ?? null,
		round: job.round,
		turns: job.turns,
		tool_calls: job.toolCalls,
		round_tool_calls: job.roundToolCalls,
		slot_held: job.slotHeld,
		terminating: job.terminating,
		last_tool: job.lastTool,
		exit_code: job.exitCode,
		retryable: job.retryable,
		failure_kind: job.failureKind,
		started_at: Number(job.startedAt.toFixed(3)),
		finished_at: job.finishedAt !== null ? Number(job.finishedAt.toFixed(3)) : null,
		elapsed_sec: Number(Math.max(0, endSec - job.startedAt).toFixed(2)),
		log_path: job.logPath,
		stderr_path: job.stderrPath,
		session_path: job.sessionPath,
		inbox_path: job.inboxPath,
		error_message: job.errorMessage,
		transient_errors: job.transientErrors,
		auto_resume_count: job.autoResumeCount,
		final_output_preview: job.finalOutput.slice(0, 4000),
	};
}

function extractModelId(modelSpec: string | undefined): string | null {
	if (!modelSpec) return null;
	const slashIdx = modelSpec.indexOf("/");
	const rest = slashIdx >= 0 ? modelSpec.slice(slashIdx + 1) : modelSpec;
	const colonIdx = rest.indexOf(":");
	const modelId = (colonIdx >= 0 ? rest.slice(0, colonIdx) : rest).trim();
	return modelId || null;
}

function collectDirectorOnlyModelIds(profiles: Map<string, AgentProfile>): Set<string> {
	const ids = new Set<string>();
	for (const p of profiles.values()) {
		if (p.callerScope === "director_only" || p.name === "alt-worker") {
			const mid = extractModelId(p.model);
			if (mid) ids.add(mid);
		}
	}
	return ids;
}

function cleanupDirectorModelsFile(job: SubagentJob, childAgentDir: string): void {
	if (!job.isDirectorOnly) return;
	try {
		fs.rmSync(path.join(childAgentDir, "models.json"), { force: true });
	} catch {
		// best effort cleanup of temporary director token file
	}
}

function prepareChildAgentDir(
	parentAgentDir: string,
	job: SubagentJob,
	directorOnlyModelIds: Set<string>,
): string {
	// Note on container trust boundary: Director and subagents share the same container UID, so
	// child models.json (mode 0o600, deleted immediately on child exit/error) reduces exposure
	// while Host-side model_relay.py hard caps (max_calls_per_run + USD budget + run deadline)
	// remain the authoritative enforcement boundary.
	const childDir = path.join(job.jobDir, "agent-dir");
	fs.mkdirSync(childDir, { recursive: true, mode: 0o700 });
	try {
		fs.chmodSync(childDir, 0o700);
	} catch {
		// best effort
	}
	for (const fname of ["settings.json"]) {
		const src = path.join(parentAgentDir, fname);
		if (fs.existsSync(src)) {
			fs.copyFileSync(src, path.join(childDir, fname));
		}
	}
	const modelsSrc = path.join(parentAgentDir, "models.json");
	if (fs.existsSync(modelsSrc)) {
		const doc = JSON.parse(fs.readFileSync(modelsSrc, "utf-8"));
		const providers = doc?.providers;
		const altToken = (process.env.GEN2_ALT_WORKER_TOKEN || "").trim();
		if (providers && typeof providers === "object") {
			for (const prov of Object.values(providers) as any[]) {
				if (!prov || typeof prov !== "object" || !Array.isArray(prov.models)) continue;
				if (!job.isDirectorOnly && directorOnlyModelIds.size > 0) {
					const filtered = prov.models.filter(
						(m: any) => !(m && typeof m === "object" && typeof m.id === "string" && directorOnlyModelIds.has(m.id)),
					);
					if (filtered.length > 0) {
						prov.models = filtered;
					}
				}
				for (const m of prov.models) {
					if (!m || typeof m !== "object") continue;
					const prevHeaders = m.headers && typeof m.headers === "object" ? { ...m.headers } : {};
					delete prevHeaders["X-RSI-Alt-Token"];
					delete prevHeaders["X-RSI-Alt-Session-Id"];
					if (job.isDirectorOnly) {
						prevHeaders["X-RSI-Caller-Role"] = "director";
						prevHeaders["X-RSI-Alt-Session-Id"] = `${job.jobId}:r${job.round}`;
						if (altToken) {
							prevHeaders["X-RSI-Alt-Token"] = altToken;
						}
					} else {
						prevHeaders["X-RSI-Caller-Role"] = "subagent";
						prevHeaders["X-RSI-Subagent-Job-Id"] = job.jobId;
					}
					m.headers = prevHeaders;
				}
			}
		}
		const outPath = path.join(childDir, "models.json");
		fs.writeFileSync(outPath, JSON.stringify(doc, null, 2) + "\n", { encoding: "utf-8", mode: 0o600 });
		try {
			fs.chmodSync(outPath, 0o600);
		} catch {
			// best effort
		}
	}
	return childDir;
}

function resolveWorkdir(
	requested: string | undefined,
	isolate: boolean | undefined,
	jobDir: string,
	baseCwd: string,
): string {
	if (requested && requested.trim()) {
		const resolved = path.resolve(baseCwd, requested.trim());
		if (fs.existsSync(resolved)) {
			if (!fs.statSync(resolved).isDirectory()) {
				throw new Error(`workdir exists but is not a directory: ${resolved}`);
			}
			return resolved;
		}
		const allowedCreateRoots = ["/work", "/scratch", os.tmpdir()];
		const canCreate = allowedCreateRoots.some(
			(root) => resolved === root || resolved.startsWith(root.endsWith(path.sep) ? root : root + path.sep),
		);
		if (!canCreate) {
			throw new Error(`workdir does not exist and cannot be created outside /work or /scratch: ${resolved}`);
		}
		fs.mkdirSync(resolved, { recursive: true });
		return resolved;
	}
	if (isolate) {
		const iso = path.join(jobDir, "work");
		fs.mkdirSync(iso, { recursive: true });
		return iso;
	}
	return baseCwd;
}

const StartParams = Type.Object({
	agent: Type.String({ description: "Subagent profile name from /scratch/pi/agents/<agent>.md (e.g. sol-worker)" }),
	task: Type.String({ description: "Clear task description for the subagent" }),
	workdir: Type.Optional(Type.String({ description: "Working directory (created automatically if under /work or /scratch)" })),
	isolate_workdir: Type.Optional(
		Type.Boolean({ description: "If true and workdir is omitted, create an isolated /scratch/subagents/<job_id>/work directory" }),
	),
	gpu: Type.Optional(Type.String({ description: "Optional CUDA_VISIBLE_DEVICES value (e.g. '0' or '1') for multi-GPU isolation" })),
	timeout_sec: Type.Optional(Type.Number({ description: "Optional hard timeout in seconds (default: 1800)" })),
});

const StatusParams = Type.Object({
	job_id: Type.Optional(Type.String({ description: "Inspect a job; omit for counts, active jobs and recent completions" })),
	full: Type.Optional(Type.Boolean({ description: "Include all jobs or the selected job's paths, output and log tail" })),
	tail_lines: Type.Optional(Type.Number({ description: "Request the selected job's full view with this many recent log lines" })),
});

function briefStatus(meta: Record<string, unknown>, detail = false): Record<string, unknown> {
	const keys = ["job_id", "agent", "status", "active", "round", "elapsed_sec", "exit_code", "retryable", "failure_kind", "stale_after_restart"];
	if (detail) keys.push("turns", "tool_calls", "round_tool_calls", "last_tool", "slot_held", "terminating", "from_previous_session");
	const brief = Object.fromEntries(keys.filter((key) => meta[key] !== undefined).map((key) => [key, meta[key]]));
	if (detail) {
		for (const key of ["error_message", "final_output_preview", "note"]) {
			if (typeof meta[key] === "string" && meta[key]) brief[key] = meta[key].slice(0, STATUS_PREVIEW_CHARS);
		}
	}
	return brief;
}

const SendParams = Type.Object({
	job_id: Type.String({ description: "Existing subagent job_id" }),
	message: Type.String({ description: "Follow-up instruction (resumes session asynchronously if idle, or writes INBOX.md if running)" }),
	timeout_sec: Type.Optional(Type.Number({ description: "Optional timeout in seconds when resuming an idle subagent" })),
});

const StopParams = Type.Object({
	job_id: Type.String({ description: "Subagent job_id to stop" }),
});

export default function (pi: ExtensionAPI) {
	const bridge = getDirectorBridge();
	const jobs = new Map<string, SubagentJob>();
	let shuttingDown = false;
	let finishRequested = false;

	const unsubFinishEvent = pi.events.on("gen2:finish_requested", () => {
		finishRequested = true;
	});

	const getRunningJobs = () => {
		const active: SubagentJob[] = [];
		for (const job of jobs.values()) {
			if (job.slotHeld || job.status === "running" || job.terminating) active.push(job);
		}
		return active;
	};

	const hasRunningJobs = () => getRunningJobs().length > 0;

	const busyProbe = () => ({
		runningSubagentIds: Array.from(jobs.values())
			.filter((j) => j.status === "running")
			.map((j) => j.jobId),
		slotHeldSubagentIds: Array.from(jobs.values())
			.filter((j) => j.slotHeld)
			.map((j) => j.jobId),
		terminatingSubagentIds: Array.from(jobs.values())
			.filter((j) => j.terminating)
			.map((j) => j.jobId),
		finishRequested,
	});
	bridge?.busyProbes?.add(busyProbe);

	const checkConcurrencyLimit = () => {
		const maxConcurrent = resolveMaxConcurrentSubagents();
		const running = getRunningJobs();
		if (running.length < maxConcurrent) return null;
		const payload = {
			ok: false,
			status: "rate_limited_retryable" as const,
			retryable: true,
			failure_kind: "infrastructure_rate_limit" as const,
			error_code: "max_concurrent_subagents_reached",
			active_subagents: running.length,
			max_concurrent_subagents: maxConcurrent,
			active_job_ids: running.map((j) => j.jobId),
			error:
				`Concurrent subagent limit reached (${running.length}/${maxConcurrent} active). ` +
				`Wait for a running subagent to finish before retrying (not a scientific failure).`,
		};
		return {
			content: [{ type: "text" as const, text: JSON.stringify(payload, null, 2) }],
			details: payload,
			isError: true,
		};
	};

	const notifyWakeup = (source: string, jobId: string) => {
		try {
			pi.events.emit("gen2:wakeup", { source, job_id: jobId });
		} catch {
			// ignore event bus errors during shutdown
		}
	};

	const launchChild = (
		job: SubagentJob,
		promptText: string,
		timeoutSec: number,
		directorOnlyModelIds: Set<string> = new Set<string>(),
		absoluteDeadlineMs?: number | null,
	) => {
		const roundDeadlineMs =
			absoluteDeadlineMs !== undefined
				? absoluteDeadlineMs
				: timeoutSec > 0 && Number.isFinite(timeoutSec)
					? Date.now() + timeoutSec * 1000
					: null;
		const myGen = job.generation + 1;
		job.generation = myGen;
		job.slotHeld = true;
		job.terminating = false;
		job.timeoutTriggered = false;
		job.roundToolCalls = 0;

		if (roundDeadlineMs !== null && Date.now() >= roundDeadlineMs) {
			job.timeoutTriggered = true;
			job.slotHeld = false;
			job.terminating = false;
			job.child = null;
			job.pid = null;
			job.status = "timeout";
			job.exitCode = 124;
			job.errorMessage = `subagent timed out after ${timeoutSec}s`;
			job.finishedAt = Date.now() / 1000;
			const meta = serializeMeta(job);
			writeJsonAtomic(job.metaPath, meta);
			writeJsonAtomic(job.summaryPath, meta);
			if (!shuttingDown && !job.stopRequested) {
				try {
					pi.sendMessage(
						{
							customType: "subagent_done",
							content:
								`[subagent_done] job_id=${job.jobId} agent=${job.agent} status=timeout round=${job.round} elapsed=${meta.elapsed_sec}s\n` +
								(job.errorMessage || "").slice(0, STATUS_PREVIEW_CHARS),
							display: true,
							details: briefStatus(meta),
						},
						{ triggerTurn: true, deliverAs: "followUp" },
					);
				} catch {
					// session may already be disposed
				}
			}
			notifyWakeup("subagent", job.jobId);
			return;
		}

		const childAgentDir = prepareChildAgentDir(getAgentDir(), job, directorOnlyModelIds);
		const outputTruncationExtPath = resolveOutputTruncationExtPath();
		const args: string[] = [
			"--offline",
			"--no-mcp",
			"--no-extensions",
			...(outputTruncationExtPath ? ["--extension", outputTruncationExtPath] : []),
			"--no-skills",
			"--no-context-files",
			"--no-prompt-templates",
			"--no-themes",
			"--no-approve",
			"--mode",
			"json",
			"-p",
			"--agent-dir",
			childAgentDir,
			"--session",
			job.sessionPath,
		];
		if (job.model) {
			args.push("--model", job.model);
		}
		if (job.tools && job.tools.length > 0) {
			args.push("--tools", job.tools.join(","));
		}
		if (job.systemPromptPath && fs.existsSync(job.systemPromptPath)) {
			args.push("--append-system-prompt", job.systemPromptPath);
		}
		args.push(promptText);

		const env: NodeJS.ProcessEnv = {
			...process.env,
			PI_CODING_AGENT_DIR: childAgentDir,
			PI_OFFLINE: "1",
			GEN2_IS_SUBAGENT: "1",
			GEN2_SUBAGENT_AGENT: job.agent,
			GEN2_SUBAGENT_JOB_ID: job.jobId,
			GEN2_SUBAGENT_INBOX: job.inboxPath,
		};
		delete env.GEN2_ALT_WORKER_TOKEN;
		if (job.gpu !== undefined && job.gpu !== "") {
			env.CUDA_VISIBLE_DEVICES = job.gpu;
		}

		const invocation = getPiInvocation(args);
		let child: ChildProcess;
		try {
			child = spawn(invocation.command, invocation.args, {
				cwd: job.workdir,
				env,
				detached: true,
				stdio: ["ignore", "pipe", "pipe"],
			});
		} catch (err) {
			cleanupDirectorModelsFile(job, childAgentDir);
			throw err;
		}

		job.child = child;
		job.pid = child.pid ?? null;
		job.status = "running";
		job.finishedAt = null;
		job.exitCode = null;
		job.errorMessage = null;
		job.retryable = false;
		job.failureKind = null;
		job.stopRequested = false;
		writeJsonAtomic(job.metaPath, serializeMeta(job));

		const logStream = fs.createWriteStream(job.logPath, { flags: "a" });
		const stderrStream = fs.createWriteStream(job.stderrPath, { flags: "a" });
		let stdoutBuf = "";
		let stderrTail = "";
		let settled = false;
		let sawErrorEventThisRound = false;

		const parseEventLine = (line: string) => {
			if (!line.trim() || job.generation !== myGen) return;
			try {
				const ev = JSON.parse(line);
				if (ev?.type === "tool_execution_start" && typeof ev.toolName === "string") {
					job.toolCalls += 1;
					job.roundToolCalls += 1;
					job.lastTool = ev.toolName;
					writeJsonAtomic(job.metaPath, serializeMeta(job));
				} else if (ev?.type === "message_end" && ev?.message?.role === "assistant") {
					job.turns += 1;
					const txt = extractTextFromMessage(ev.message);
					if (txt) job.finalOutput = txt;
					if (ev.message.stopReason === "error") {
						job.transientErrors += 1;
						sawErrorEventThisRound = true;
						if (ev.message.errorMessage) {
							job.errorMessage = String(ev.message.errorMessage);
						}
					} else {
						// Clear any stale error from an earlier recovered assistant turn.
						job.errorMessage = null;
					}
					writeJsonAtomic(job.metaPath, serializeMeta(job));
				}
			} catch {
				// ignore non-JSON lines
			}
		};

		child.stdout?.on("data", (chunk: Buffer) => {
			if (job.generation !== myGen) return;
			logStream.write(chunk);
			stdoutBuf += chunk.toString("utf-8");
			let nl = stdoutBuf.indexOf("\n");
			while (nl !== -1) {
				const line = stdoutBuf.slice(0, nl);
				stdoutBuf = stdoutBuf.slice(nl + 1);
				parseEventLine(line);
				nl = stdoutBuf.indexOf("\n");
			}
		});

		child.stderr?.on("data", (chunk: Buffer) => {
			if (job.generation !== myGen) return;
			stderrStream.write(chunk);
			stderrTail = (stderrTail + chunk.toString("utf-8")).slice(-4000);
		});

		const finalize = (state: SubagentState, code: number | null, errMsg: string | null) => {
			if (settled || job.generation !== myGen) return;
			settled = true;
			cleanupDirectorModelsFile(job, childAgentDir);
			if (job.timeoutTimer) {
				clearTimeout(job.timeoutTimer);
				job.timeoutTimer = null;
			}
			if (stdoutBuf.trim()) {
				parseEventLine(stdoutBuf);
				stdoutBuf = "";
			}
			logStream.end();
			stderrStream.end();

			job.child = null;
			job.slotHeld = false;
			job.terminating = false;
			job.exitCode = code;
			job.finishedAt = Date.now() / 1000;
			if (errMsg && !job.errorMessage) job.errorMessage = errMsg;
			if (state === "failed" && !job.errorMessage && stderrTail.trim()) {
				job.errorMessage = stderrTail.trim().slice(-600);
			}
			if (job.stopRequested) {
				job.status = "stopped";
				job.retryable = false;
				job.failureKind = null;
			} else if (job.timeoutTriggered || state === "timeout") {
				job.status = "timeout";
				job.exitCode = code ?? 124;
				job.retryable = false;
				job.failureKind = null;
			} else if (state === "failed" && isRateLimitedRetryableError(job.errorMessage, stderrTail, job.roundToolCalls)) {
				job.status = "rate_limited_retryable";
				job.retryable = true;
				job.failureKind = "infrastructure_rate_limit";
			} else {
				job.status = state;
				job.retryable = false;
				job.failureKind = null;
			}

			const meta = serializeMeta(job);
			writeJsonAtomic(job.metaPath, meta);
			writeJsonAtomic(job.summaryPath, meta);

			if (!shuttingDown && !job.stopRequested) {
				const preview = (job.finalOutput || job.errorMessage || "").trim().slice(0, STATUS_PREVIEW_CHARS);
				const retryTag = job.retryable ? " retryable=true failure_kind=infrastructure_rate_limit" : "";
				const content =
					`[subagent_done] job_id=${job.jobId} agent=${job.agent} status=${job.status}${retryTag} round=${job.round} elapsed=${meta.elapsed_sec}s` +
					(preview ? `\n${preview}` : "");
				try {
					pi.sendMessage(
						{
							customType: "subagent_done",
							content,
							display: true,
							details: briefStatus(meta),
						},
						{ triggerTurn: true, deliverAs: "followUp" },
					);
				} catch {
					// session may already be disposed
				}
			}
			notifyWakeup("subagent", job.jobId);
		};

		if (roundDeadlineMs !== null) {
			const remainingMs = Math.max(1, roundDeadlineMs - Date.now());
			job.timeoutTimer = setTimeout(() => {
				if (job.generation === myGen && job.slotHeld && !job.terminating) {
					job.timeoutTriggered = true;
					job.terminating = true;
					job.errorMessage = `subagent timed out after ${timeoutSec}s`;
					writeJsonAtomic(job.metaPath, serializeMeta(job));
					killProcessGroup(job.pid, false);
				}
			}, remainingMs);
			job.timeoutTimer.unref();
		}

		child.on("error", (err) => {
			finalize("failed", 1, err.message);
		});

		child.on("close", (code, sig) => {
			if (stdoutBuf.trim()) {
				parseEventLine(stdoutBuf);
				stdoutBuf = "";
			}
			if (job.stopRequested) {
				finalize("stopped", code, null);
				return;
			}
			if (job.timeoutTriggered) {
				finalize("timeout", code ?? 124, job.errorMessage);
				return;
			}
			if (code === 0 && !job.errorMessage) {
				finalize("completed", 0, null);
				return;
			}

			const msg = job.errorMessage || (sig ? `terminated by signal ${sig}` : `exited with code ${code}`);
			let hasSessionFile = false;
			try {
				hasSessionFile = fs.existsSync(job.sessionPath) && fs.statSync(job.sessionPath).size > 0;
			} catch {
				hasSessionFile = false;
			}
			const canAutoResume =
				!settled &&
				job.generation === myGen &&
				!shuttingDown &&
				!bridge?.shutdownSignaled &&
				!finishRequested &&
				!job.stopRequested &&
				!job.timeoutTriggered &&
				job.autoResumeCount < MAX_AUTO_RESUMES &&
				hasSessionFile &&
				isTransientStreamRetryableError(msg, stderrTail);

			if (canAutoResume) {
				const backoffMs = resolveAutoResumeBackoffMs(job.autoResumeCount);
				const remainingAfterBackoffMs =
					roundDeadlineMs !== null ? roundDeadlineMs - Date.now() - backoffMs : null;
				if (remainingAfterBackoffMs !== null && remainingAfterBackoffMs <= 0) {
					job.timeoutTriggered = true;
					finalize(
						"timeout",
						124,
						`subagent timed out after ${timeoutSec}s (auto-resume backoff ${backoffMs}ms exceeds deadline)`,
					);
					return;
				}
				settled = true;
				cleanupDirectorModelsFile(job, childAgentDir);
				if (job.timeoutTimer) {
					clearTimeout(job.timeoutTimer);
					job.timeoutTimer = null;
				}
				logStream.end();
				stderrStream.end();
				job.child = null;
				job.pid = null;
				job.exitCode = code;
				job.autoResumeCount += 1;
				job.round += 1;
				if (!sawErrorEventThisRound) {
					job.transientErrors += 1;
				}
				job.errorMessage = null;
				job.status = "running";
				job.slotHeld = true;
				writeJsonAtomic(job.metaPath, serializeMeta(job));
				job.autoResumeTimer = setTimeout(() => {
					job.autoResumeTimer = null;
					if (job.generation !== myGen) return;
					if (
						shuttingDown ||
						bridge?.shutdownSignaled ||
						finishRequested ||
						job.stopRequested ||
						job.timeoutTriggered
					) {
						job.slotHeld = false;
						job.terminating = false;
						job.status = job.stopRequested ? "stopped" : job.timeoutTriggered ? "timeout" : "failed";
						if (job.status === "failed" && !job.errorMessage) job.errorMessage = msg;
						job.finishedAt = Date.now() / 1000;
						const meta = serializeMeta(job);
						writeJsonAtomic(job.metaPath, meta);
						writeJsonAtomic(job.summaryPath, meta);
						notifyWakeup("subagent", job.jobId);
						return;
					}
					if (roundDeadlineMs !== null && Date.now() >= roundDeadlineMs) {
						job.timeoutTriggered = true;
						job.slotHeld = false;
						job.terminating = false;
						job.child = null;
						job.pid = null;
						job.status = "timeout";
						job.exitCode = 124;
						job.errorMessage = `subagent timed out after ${timeoutSec}s`;
						job.finishedAt = Date.now() / 1000;
						const meta = serializeMeta(job);
						writeJsonAtomic(job.metaPath, meta);
						writeJsonAtomic(job.summaryPath, meta);
						if (!shuttingDown && !job.stopRequested) {
							try {
								pi.sendMessage(
									{
										customType: "subagent_done",
										content:
											`[subagent_done] job_id=${job.jobId} agent=${job.agent} status=timeout round=${job.round} elapsed=${meta.elapsed_sec}s\n` +
											(job.errorMessage || "").slice(0, STATUS_PREVIEW_CHARS),
										display: true,
										details: briefStatus(meta),
									},
									{ triggerTurn: true, deliverAs: "followUp" },
								);
							} catch {
								// session may already be disposed
							}
						}
						notifyWakeup("subagent", job.jobId);
						return;
					}
					const nextRemainingSec =
						roundDeadlineMs !== null ? (roundDeadlineMs - Date.now()) / 1000 : timeoutSec;
					try {
						launchChild(job, AUTO_RESUME_PROMPT, nextRemainingSec, directorOnlyModelIds, roundDeadlineMs);
					} catch (err) {
						const errText = err instanceof Error ? err.message : String(err);
						job.slotHeld = false;
						job.terminating = false;
						job.child = null;
						job.status = "failed";
						job.errorMessage = errText;
						job.finishedAt = Date.now() / 1000;
						const meta = serializeMeta(job);
						writeJsonAtomic(job.metaPath, meta);
						writeJsonAtomic(job.summaryPath, meta);
						if (!shuttingDown && !job.stopRequested) {
							try {
								pi.sendMessage(
									{
										customType: "subagent_done",
										content:
											`[subagent_done] job_id=${job.jobId} agent=${job.agent} status=failed round=${job.round} elapsed=${meta.elapsed_sec}s\n` +
											errText.slice(0, STATUS_PREVIEW_CHARS),
										display: true,
										details: briefStatus(meta),
									},
									{ triggerTurn: true, deliverAs: "followUp" },
								);
							} catch {
								// session may already be disposed
							}
						}
						notifyWakeup("subagent", job.jobId);
					}
				}, backoffMs);
				return;
			}

			finalize("failed", code ?? 1, msg);
		});
	};

	const onProcessExit = () => {
		cleanupAll(true);
	};

	const cleanupAll = (immediate = false) => {
		shuttingDown = true;
		process.off("exit", onProcessExit);
		unsubFinishEvent();
		bridge?.busyProbes?.delete(busyProbe);
		for (const job of jobs.values()) {
			if (job.timeoutTimer) {
				clearTimeout(job.timeoutTimer);
				job.timeoutTimer = null;
			}
			if (job.autoResumeTimer) {
				clearTimeout(job.autoResumeTimer);
				job.autoResumeTimer = null;
			}
			if (job.slotHeld || job.status === "running" || job.terminating) {
				job.stopRequested = true;
				killProcessGroup(job.pid, immediate);
				job.slotHeld = false;
				job.terminating = false;
				job.status = "stopped";
				job.finishedAt = Date.now() / 1000;
				writeJsonAtomic(job.metaPath, serializeMeta(job));
			}
		}
	};

	pi.on("session_shutdown", () => {
		cleanupAll(false);
	});

	process.on("exit", onProcessExit);

	// In headless print/json mode, keep the session alive if the parent pauses while
	// background subagents are actively running, waking immediately on completion/event.
	pi.on("agent_before_settle", async (_event, ctx: ExtensionContext) => {
		if (
			shuttingDown ||
			bridge?.shutdownSignaled ||
			finishRequested ||
			ctx.signal?.aborted ||
			ctx.hasPendingMessages() ||
			!hasRunningJobs()
		) {
			return;
		}
		await new Promise<void>((resolve) => {
			let done = false;
			const finish = () => {
				if (done) return;
				done = true;
				clearInterval(poll);
				unsubWake();
				unsubFinish();
				bridge?.wakeupCallbacks?.delete(finish);
				ctx.signal?.removeEventListener("abort", finish);
				resolve();
			};
			const unsubWake = pi.events.on("gen2:wakeup", () => finish());
			const unsubFinish = pi.events.on("gen2:finish_requested", () => finish());
			bridge?.wakeupCallbacks?.add(finish);
			ctx.signal?.addEventListener("abort", finish, { once: true });
			const poll = setInterval(() => {
				if (
					shuttingDown ||
					bridge?.shutdownSignaled ||
					finishRequested ||
					ctx.signal?.aborted ||
					ctx.hasPendingMessages() ||
					!hasRunningJobs()
				) {
					finish();
				}
			}, 250);
			poll.unref();
		});
	});

	pi.registerTool({
		name: "subagent_start",
		label: "Subagent Start",
		description:
			"Spawn a background Pi subagent asynchronously and return immediately. " +
			"The parent receives an automatic followUp notification when the subagent completes. " +
			"Supports optional workdir / isolate_workdir and optional gpu (CUDA_VISIBLE_DEVICES) pinning.",
		parameters: StartParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const profiles = discoverProfiles(ctx.cwd);
			const profile = profiles.get(params.agent);
			if (!profile) {
				const avail = Array.from(profiles.keys()).join(", ") || "none";
				return {
					content: [{ type: "text", text: JSON.stringify({ ok: false, error: `Unknown agent '${params.agent}'. Available: ${avail}` }) }],
					details: { ok: false },
					isError: true,
				};
			}

			const isDirectorOnly = profile.callerScope === "director_only" || profile.name === "alt-worker";
			const runningInsideSubagent =
				process.env.GEN2_IS_SUBAGENT === "1" || Boolean(process.env.GEN2_SUBAGENT_JOB_ID);
			if (isDirectorOnly && runningInsideSubagent) {
				const errPayload = {
					ok: false,
					error_code: "alt_worker_director_only",
					error: `Agent '${profile.name}' is restricted to Director only (caller_scope=director_only); subagents cannot recursively invoke it`,
				};
				return {
					content: [{ type: "text", text: JSON.stringify(errPayload) }],
					details: errPayload,
					isError: true,
				};
			}

			const rateLimited = checkConcurrencyLimit();
			if (rateLimited) return rateLimited;

			const root = resolveSubagentsRoot();
			const jobId = `sub-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`;
			const jobDir = path.join(root, jobId);
			fs.mkdirSync(jobDir, { recursive: true });

			let workdir: string;
			try {
				workdir = resolveWorkdir(params.workdir, params.isolate_workdir, jobDir, ctx.cwd);
			} catch (err) {
				return {
					content: [{ type: "text", text: JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }) }],
					details: { ok: false },
					isError: true,
				};
			}

			let systemPromptPath: string | undefined;
			if (profile.systemPrompt) {
				systemPromptPath = path.join(jobDir, "system-prompt.md");
				const extraInboxNote =
					`\n\nIf the parent sends mid-run steering notes, they are appended to \`${path.join(jobDir, "INBOX.md")}\`.`;
				fs.writeFileSync(systemPromptPath, profile.systemPrompt + extraInboxNote + "\n", "utf-8");
			}

			const job: SubagentJob = {
				jobId,
				agent: profile.name,
				isDirectorOnly,
				model: profile.model,
				tools: profile.tools,
				systemPromptPath,
				workdir,
				gpu: params.gpu?.trim() || undefined,
				jobDir,
				sessionPath: path.join(jobDir, "session.jsonl"),
				logPath: path.join(jobDir, "events.jsonl"),
				stderrPath: path.join(jobDir, "stderr.log"),
				inboxPath: path.join(jobDir, "INBOX.md"),
				metaPath: path.join(jobDir, "meta.json"),
				summaryPath: path.join(jobDir, "summary.json"),
				status: "running",
				pid: null,
				startedAt: Date.now() / 1000,
				finishedAt: null,
				exitCode: null,
				turns: 0,
				toolCalls: 0,
				roundToolCalls: 0,
				round: 1,
				generation: 0,
				slotHeld: false,
				terminating: false,
				timeoutTriggered: false,
				lastTool: null,
				finalOutput: "",
				errorMessage: null,
				transientErrors: 0,
				autoResumeCount: 0,
				retryable: false,
				failureKind: null,
				child: null,
				timeoutTimer: null,
				autoResumeTimer: null,
				stopRequested: false,
			};
			jobs.set(jobId, job);

			const directorOnlyModelIds = collectDirectorOnlyModelIds(profiles);
			const timeoutSec = params.timeout_sec ?? DEFAULT_SUBAGENT_TIMEOUT_SEC;
			try {
				launchChild(job, `Task: ${params.task}`, timeoutSec, directorOnlyModelIds);
			} catch (err) {
				const errMsg = err instanceof Error ? err.message : String(err);
				job.slotHeld = false;
				job.terminating = false;
				job.child = null;
				job.status = "failed";
				job.finishedAt = Date.now() / 1000;
				job.errorMessage = errMsg;
				writeJsonAtomic(job.metaPath, serializeMeta(job));
				const errPayload = { ok: false, job_id: job.jobId, status: "failed", slot_held: false, error: errMsg };
				return {
					content: [{ type: "text", text: JSON.stringify(errPayload, null, 2) }],
					details: errPayload,
					isError: true,
				};
			}

			const payload = {
				ok: true,
				job_id: job.jobId,
				agent: job.agent,
				model: job.model ?? null,
				status: job.status,
				pid: job.pid,
				workdir: job.workdir,
				gpu: job.gpu ?? null,
				log_path: job.logPath,
				session_path: job.sessionPath,
				inbox_path: job.inboxPath,
			};
			return {
				content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
				details: payload,
			};
		},
	});

	pi.registerTool({
		name: "subagent_status",
		label: "Subagent Status",
		description: "Summarize active and recent subagents. Set full=true to inspect complete job metadata and logs.",
		parameters: StatusParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const full = params.full === true || (params.job_id !== undefined && params.tail_lines !== undefined);
			const tailLines = Math.max(1, Math.min(200, Math.floor(params.tail_lines ?? 20)));
			if (params.job_id) {
				const job = jobs.get(params.job_id);
				if (job) {
					const meta = serializeMeta(job);
					const payload = !full ? { ok: true, ...briefStatus(meta, true) } : {
						ok: true,
						...meta,
						final_output: job.finalOutput.slice(0, 8000),
						recent_log_lines: readSummarizedLogEvents(job.logPath, tailLines),
						recent_stderr_lines: readTailLines(job.stderrPath, 10).map((l) =>
							truncateUtf8Bytes(collapseWhitespace(l), SUBAGENT_STATUS_EVENT_PREVIEW_BYTES),
						),
					};
					return {
						content: [{ type: "text", text: JSON.stringify(payload, null, full ? 2 : undefined) }],
						details: payload,
					};
				}
				// Check persisted metadata on disk (e.g., from before a session/container restart)
				const diskMeta = readDiskMeta(params.job_id);
				if (diskMeta) {
					const normalized = normalizePersistedMeta(diskMeta);
					const logPath = typeof diskMeta.log_path === "string" ? diskMeta.log_path : "";
					const payload = !full ? { ok: true, ...briefStatus(normalized, true) } : {
						ok: true,
						...normalized,
						recent_log_lines: logPath ? readSummarizedLogEvents(logPath, tailLines) : [],
					};
					return {
						content: [{ type: "text", text: JSON.stringify(payload, null, full ? 2 : undefined) }],
						details: payload,
					};
				}
				return {
					content: [{ type: "text", text: JSON.stringify({ ok: false, error: `Unknown subagent job_id: ${params.job_id}` }) }],
					details: { ok: false },
					isError: true,
				};
			}

			const list: Record<string, unknown>[] = [];
			const seen = new Set<string>();
			for (const job of jobs.values()) {
				seen.add(job.jobId);
				list.push({ ...serializeMeta(job), active: job.slotHeld || job.status === "running" || job.terminating });
			}
			const root = resolveSubagentsRoot();
			try {
				for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
					if (!entry.isDirectory() || seen.has(entry.name)) continue;
					const diskMeta = readDiskMeta(entry.name);
					if (!diskMeta) continue;
					list.push(normalizePersistedMeta(diskMeta));
				}
			} catch {
				// ignore read errors
			}
			const active = list.filter((job) => job.active === true);
			const recent = list.filter((job) => job.active !== true)
				.sort((left, right) => Number(right.finished_at ?? right.started_at ?? 0) - Number(left.finished_at ?? left.started_at ?? 0))
				.slice(0, RECENT_SUBAGENTS);
			const counts: Record<string, number> = {};
			for (const job of list) {
				const state = String(job.status ?? "unknown");
				counts[state] = (counts[state] ?? 0) + 1;
			}
			const payload = full ? { ok: true, count: list.length, subagents: list } : {
				ok: true, count: list.length, counts, active_count: active.length,
				max_concurrent_subagents: resolveMaxConcurrentSubagents(),
				subagents: [...active, ...recent].map((job) => briefStatus(job)),
			};
			return {
				content: [{ type: "text", text: JSON.stringify(payload, null, full ? 2 : undefined) }],
				details: payload,
			};
		},
	});

	pi.registerTool({
		name: "subagent_send",
		label: "Subagent Send",
		description:
			"Send a follow-up message to an existing subagent. Resumes its saved session asynchronously if idle, " +
			"or appends a steering note to its INBOX.md if currently running.",
		parameters: SendParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const job = jobs.get(params.job_id);
			if (!job) {
				const diskMeta = readDiskMeta(params.job_id);
				const error = diskMeta
					? `${STALE_AFTER_RESTART_MSG} (job_id=${params.job_id})`
					: `Unknown subagent job_id: ${params.job_id}. ${STALE_AFTER_RESTART_MSG}`;
				return {
					content: [
						{
							type: "text",
							text: JSON.stringify({
								ok: false,
								job_id: params.job_id,
								stale_after_restart: Boolean(diskMeta),
								error,
							}),
						},
					],
					details: { ok: false, stale_after_restart: Boolean(diskMeta) },
					isError: true,
				};
			}

			if (job.terminating || (job.slotHeld && job.status !== "running")) {
				const payload = {
					ok: false,
					job_id: job.jobId,
					status: "rate_limited_retryable",
					retryable: true,
					error_code: "subagent_terminating_wait_close",
					error: "Subagent process from the previous round is still exiting; wait for close before resuming.",
				};
				return {
					content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
					details: payload,
					isError: true,
				};
			}

			if (job.status === "running") {
				const stamp = new Date().toISOString();
				fs.appendFileSync(job.inboxPath, `\n## Parent note (${stamp})\n\n${params.message.trim()}\n`, "utf-8");
				const payload = {
					ok: true,
					job_id: job.jobId,
					status: "running",
					delivery: "inbox_written",
					inbox_path: job.inboxPath,
					note: "Subagent is currently running; wrote steering note to INBOX.md. Re-send once idle to resume its Pi session directly.",
				};
				return {
					content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
					details: payload,
				};
			}

			const rateLimited = checkConcurrencyLimit();
			if (rateLimited) return rateLimited;

			const prevStatus = job.status;
			const prevRound = job.round;
			const prevAutoResumeCount = job.autoResumeCount;
			job.round += 1;
			job.autoResumeCount = 0;
			const timeoutSec = params.timeout_sec ?? DEFAULT_SUBAGENT_TIMEOUT_SEC;
			const directorOnlyModelIds = collectDirectorOnlyModelIds(discoverProfiles(ctx.cwd));
			try {
				launchChild(job, params.message, timeoutSec, directorOnlyModelIds);
			} catch (err) {
				const errMsg = err instanceof Error ? err.message : String(err);
				job.round = prevRound;
				job.autoResumeCount = prevAutoResumeCount;
				job.slotHeld = false;
				job.terminating = false;
				job.child = null;
				job.status = prevStatus === "running" ? "failed" : prevStatus;
				job.errorMessage = errMsg;
				writeJsonAtomic(job.metaPath, serializeMeta(job));
				const errPayload = { ok: false, job_id: job.jobId, status: job.status, error: errMsg };
				return {
					content: [{ type: "text", text: JSON.stringify(errPayload, null, 2) }],
					details: errPayload,
					isError: true,
				};
			}
			const payload = {
				ok: true,
				job_id: job.jobId,
				status: "running",
				delivery: "session_resumed",
				round: job.round,
				pid: job.pid,
				session_path: job.sessionPath,
				log_path: job.logPath,
			};
			return {
				content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
				details: payload,
			};
		},
	});

	pi.registerTool({
		name: "subagent_stop",
		label: "Subagent Stop",
		description: "Terminate a running background subagent process group cleanly (SIGTERM -> SIGKILL after 3s).",
		parameters: StopParams,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const job = jobs.get(params.job_id);
			if (!job) {
				const diskMeta = readDiskMeta(params.job_id);
				if (diskMeta) {
					const payload = {
						ok: true,
						job_id: params.job_id,
						was_running: false,
						status: diskMeta.status === "running" ? "stopped" : diskMeta.status,
						stale_after_restart: true,
						note: STALE_AFTER_RESTART_MSG,
					};
					return {
						content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
						details: payload,
					};
				}
				return {
					content: [
						{
							type: "text",
							text: JSON.stringify({
								ok: false,
								error: `Unknown subagent job_id: ${params.job_id}. ${STALE_AFTER_RESTART_MSG}`,
							}),
						},
					],
					details: { ok: false },
					isError: true,
				};
			}
			const wasRunning = job.slotHeld || job.status === "running";
			if (job.timeoutTimer) {
				clearTimeout(job.timeoutTimer);
				job.timeoutTimer = null;
			}
			if (job.autoResumeTimer) {
				clearTimeout(job.autoResumeTimer);
				job.autoResumeTimer = null;
			}
			if (wasRunning) {
				job.stopRequested = true;
				if (job.child !== null) {
					job.terminating = true;
					writeJsonAtomic(job.metaPath, serializeMeta(job));
					killProcessGroup(job.pid, false);
				} else {
					job.slotHeld = false;
					job.terminating = false;
					job.status = "stopped";
					job.finishedAt = Date.now() / 1000;
					const meta = serializeMeta(job);
					writeJsonAtomic(job.metaPath, meta);
					writeJsonAtomic(job.summaryPath, meta);
					notifyWakeup("subagent_stop", job.jobId);
				}
			}
			const payload = {
				ok: true,
				job_id: job.jobId,
				was_running: wasRunning,
				status: job.status,
				terminating: job.terminating,
				slot_held: job.slotHeld,
			};
			return {
				content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
				details: payload,
			};
		},
	});
}
