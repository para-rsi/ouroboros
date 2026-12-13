#!/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node
/**
 * #357 P Offline Acceptance Harness for Real Pi 1.8.0 + Gen 2 Director SDK Driver
 *
 * Exercises the real `integrations/gen2_thin/pi_extensions/director.mjs` subprocess
 * and real Gen 2 extensions (`async-runtime.ts`, `async-subagent.ts`,
 * `headless-compaction.ts`, `output-truncation.ts`) against:
 *   - Local loopback 127.0.0.1 OpenAI-compatible synthetic SSE server
 *   - Local Unix domain socket implementing K/CONTRACT.md (`context.poll`,
 *     `context.prepare`, `context.commit`, `context.fail`, `status`, `eval.list`, `dr.list`)
 *
 * Strictly offline, no GPU, no real LLM calls, no credentials, no production mutations.
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "../..");
const EXT_DIR = path.join(REPO_ROOT, "integrations", "gen2_thin", "pi_extensions");

const DIRECTOR_MJS = path.join(EXT_DIR, "director.mjs");
const EXT_ASYNC_RUNTIME = path.join(EXT_DIR, "async-runtime.ts");
const EXT_ASYNC_SUBAGENT = path.join(EXT_DIR, "async-subagent.ts");
const EXT_HEADLESS_COMPACTION = path.join(EXT_DIR, "headless-compaction.ts");
const EXT_OUTPUT_TRUNCATION = path.join(EXT_DIR, "output-truncation.ts");

const NODE_BIN = fs.existsSync("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
	? "/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node"
	: process.execPath;
const PI_BIN = process.env.GEN2_PI_CLI_BIN || "/mnt/zt/disk4/runtimes/pi-1.8.0/bin/pi";
const PI_DIST_DIR =
	process.env.GEN2_PI_DIST_DIR ||
	"/mnt/zt/disk4/runtimes/pi-1.8.0/node_modules/@earendil-works/pi-coding-agent/dist";

// ============================================================================
// Local Synthetic OpenAI-Completions SSE Server
// ============================================================================
class SyntheticModelServer {
	constructor(responder) {
		this.responder = responder;
		this.requests = [];
		this.server = null;
		this.port = null;
	}

	get baseUrl() {
		return `http://127.0.0.1:${this.port}/v1`;
	}

	async start() {
		this.server = http.createServer(async (req, res) => {
			if (req.method !== "POST" || !req.url?.endsWith("/chat/completions")) {
				res.writeHead(404, { "content-type": "application/json" });
				res.end(JSON.stringify({ error: { message: `Unhandled ${req.method} ${req.url}` } }));
				return;
			}
			const chunks = [];
			for await (const chunk of req) chunks.push(chunk);
			const rawBody = Buffer.concat(chunks).toString("utf-8");
			const body = JSON.parse(rawBody);
			const record = {
				index: this.requests.length,
				timestamp: Date.now(),
				headers: { ...req.headers },
				rawBody,
				body,
			};
			this.requests.push(record);

			let spec;
			try {
				spec = await this.responder(record);
			} catch (err) {
				res.writeHead(500, { "content-type": "application/json" });
				res.end(JSON.stringify({ error: { message: err instanceof Error ? err.message : String(err) } }));
				return;
			}
			if (spec.httpStatus && spec.httpStatus >= 400) {
				res.writeHead(spec.httpStatus, { "content-type": "application/json" });
				res.end(JSON.stringify({ error: { message: spec.errorMessage || "synthetic_http_error" } }));
				return;
			}
			if (spec.delayMs && spec.delayMs > 0) {
				await new Promise((r) => setTimeout(r, spec.delayMs));
			}

			const id = `chatcmpl-synth-${record.index + 1}`;
			const model = body.model || "synth-model";
			const created = Math.floor(Date.now() / 1000);
			const usage = spec.usage || { prompt_tokens: 150, completion_tokens: 40, total_tokens: 190 };

			if (body.stream === false) {
				const message = { role: "assistant", content: spec.text ?? null };
				if (spec.toolCalls?.length) {
					message.tool_calls = spec.toolCalls.map((tc) => ({
						id: tc.id,
						type: "function",
						function: {
							name: tc.name,
							arguments: typeof tc.arguments === "string" ? tc.arguments : JSON.stringify(tc.arguments ?? {}),
						},
					}));
				}
				res.writeHead(200, { "content-type": "application/json" });
				res.end(
					JSON.stringify({
						id,
						object: "chat.completion",
						created,
						model,
						choices: [{ index: 0, message, finish_reason: spec.toolCalls?.length ? "tool_calls" : (spec.finishReason || "stop") }],
						usage,
					})
				);
				return;
			}

			res.writeHead(200, {
				"content-type": "text/event-stream",
				"cache-control": "no-cache",
				connection: "keep-alive",
			});
			const sendChunk = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
			sendChunk({
				id,
				object: "chat.completion.chunk",
				created,
				model,
				choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
			});
			if (spec.text) {
				sendChunk({
					id,
					object: "chat.completion.chunk",
					created,
					model,
					choices: [{ index: 0, delta: { content: spec.text }, finish_reason: null }],
				});
			}
			if (spec.toolCalls?.length) {
				for (let i = 0; i < spec.toolCalls.length; i++) {
					const tc = spec.toolCalls[i];
					const argsStr = typeof tc.arguments === "string" ? tc.arguments : JSON.stringify(tc.arguments ?? {});
					sendChunk({
						id,
						object: "chat.completion.chunk",
						created,
						model,
						choices: [
							{
								index: 0,
								delta: {
									tool_calls: [{ index: i, id: tc.id, type: "function", function: { name: tc.name, arguments: "" } }],
								},
								finish_reason: null,
							},
						],
					});
					sendChunk({
						id,
						object: "chat.completion.chunk",
						created,
						model,
						choices: [
							{
								index: 0,
								delta: { tool_calls: [{ index: i, function: { arguments: argsStr } }] },
								finish_reason: null,
							},
						],
					});
				}
			}
			sendChunk({
				id,
				object: "chat.completion.chunk",
				created,
				model,
				choices: [{ index: 0, delta: {}, finish_reason: spec.toolCalls?.length ? "tool_calls" : (spec.finishReason || "stop") }],
				usage,
			});
			res.write("data: [DONE]\n\n");
			res.end();
		});

		await new Promise((resolve, reject) => {
			this.server.once("error", reject);
			this.server.listen(0, "127.0.0.1", () => {
				this.port = this.server.address().port;
				resolve();
			});
		});
		return this.baseUrl;
	}

	async close() {
		if (!this.server) return;
		await new Promise((resolve) => this.server.close(() => resolve()));
		this.server = null;
	}
}

function isCompactionSummaryRequest(record) {
	const msgs = record.body?.messages || [];
	return msgs.some((m) => {
		if (typeof m.content === "string") {
			return m.content.includes("Summarize this autonomous ML research session") || m.content.includes("<conversation>");
		}
		if (Array.isArray(m.content)) {
			return m.content.some(
				(p) =>
					typeof p?.text === "string" &&
					(p.text.includes("Summarize this autonomous ML research session") || p.text.includes("<conversation>"))
			);
		}
		return false;
	});
}

function isSubagentRequest(record) {
	return record.rawBody.includes("You are an offline test subagent.");
}

// ============================================================================
// Mock Host Unix Socket Implementing K/CONTRACT.md Protocol
// ============================================================================
async function startMockHostSocket(sockPath, handler) {
	fs.rmSync(sockPath, { force: true });
	const calls = [];
	const server = net.createServer((conn) => {
		conn.on("error", () => {});
		let buf = "";
		conn.on("data", async (chunk) => {
			buf += chunk.toString("utf-8");
			const nl = buf.indexOf("\n");
			if (nl === -1) return;
			const rawLine = buf.slice(0, nl);
			let req;
			try {
				req = JSON.parse(rawLine);
			} catch {
				conn.end(JSON.stringify({ ok: false, error: "invalid_json" }) + "\n");
				return;
			}
			calls.push({ ts: Date.now(), operation: req.operation, data: req.data || {} });
			try {
				const reply = await handler(req.operation, req.data || {}, calls);
				if (reply === null) {
					// Simulate socket drop / no response
					conn.destroy();
					return;
				}
				conn.end(JSON.stringify(reply) + "\n");
			} catch (err) {
				conn.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }) + "\n");
			}
		});
	});
	await new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(sockPath, resolve);
	});
	return {
		calls,
		close: async () => {
			await new Promise((resolve) => server.close(() => resolve()));
			fs.rmSync(sockPath, { force: true });
		},
	};
}

function makeTempEnv(rootDir, name) {
	const base = path.join(rootDir, name);
	fs.rmSync(base, { recursive: true, force: true });
	const dirs = {
		base,
		work: path.join(base, "work"),
		agent: path.join(base, "agent"),
		agentsDir: path.join(base, "agent", "agents"),
		sessions: path.join(base, "sessions"),
		bgJobs: path.join(base, "bg-jobs"),
		subagents: path.join(base, "subagents"),
		toolLogs: path.join(base, "tool-logs"),
		inboxDir: path.join(base, "inbox"),
		inboxNotes: path.join(base, "inbox", "notes.jsonl"),
		hostSock: path.join(base, "host.sock"),
	};
	for (const d of [
		dirs.work,
		dirs.agent,
		dirs.agentsDir,
		dirs.sessions,
		dirs.bgJobs,
		dirs.subagents,
		dirs.toolLogs,
		dirs.inboxDir,
	]) {
		fs.mkdirSync(d, { recursive: true });
	}
	return dirs;
}

function writePiConfig(dirs, baseUrl, { contextWindow = 20000, compaction = { enabled: true, reserveTokens: 3000, keepRecentTokens: 200 }, retry = null } = {}) {
	const modelsJson = {
		providers: {
			gen2: {
				baseUrl,
				api: "openai-completions",
				apiKey: "synth-offline-key",
				models: [
					{
						id: "synth-model",
						name: "synth-model",
						contextWindow,
						maxTokens: 2048,
						input: ["text"],
						reasoning: false,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
						compat: { supportsUsageInStreaming: true, maxTokensField: "max_completion_tokens" },
					},
				],
			},
		},
	};
	fs.writeFileSync(path.join(dirs.agent, "models.json"), JSON.stringify(modelsJson, null, 2) + "\n", "utf-8");
	const settings = { compaction };
	if (retry) {
		settings.retry = retry;
		settings.providerRetry = { maxRetries: retry.maxRetries ?? 0 };
	}
	fs.writeFileSync(path.join(dirs.agent, "settings.json"), JSON.stringify(settings, null, 2) + "\n", "utf-8");
}

function writeSubagentProfile(dirs, name = "sol-worker") {
	const profile = [
		"---",
		`name: ${name}`,
		"description: Offline synthetic test worker",
		"tools: read, bash, write",
		"model: gen2/synth-model",
		"---",
		"",
		"You are an offline test subagent.",
	].join("\n");
	fs.writeFileSync(path.join(dirs.agentsDir, `${name}.md`), profile + "\n", "utf-8");
}

function buildCleanEnv(dirs, extra = {}) {
	const env = { ...process.env };
	for (const k of ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]) {
		delete env[k];
	}
	return {
		...env,
		NO_PROXY: "127.0.0.1,localhost",
		PI_OFFLINE: "1",
		PI_SKIP_VERSION_CHECK: "1",
		PI_CODING_AGENT_DIR: dirs.agent,
		GEN2_WORK_DIR: dirs.work,
		GEN2_BG_JOBS_DIR: dirs.bgJobs,
		GEN2_SUBAGENTS_DIR: dirs.subagents,
		GEN2_TOOL_LOGS_DIR: dirs.toolLogs,
		GEN2_INBOX_NOTES: dirs.inboxNotes,
		GEN2_HOST_SOCK: dirs.hostSock,
		GEN2_EVENT_POLL_MS: "120",
		GEN2_PI_CLI_BIN: PI_BIN,
		GEN2_PI_DIST_DIR: PI_DIST_DIR,
		...extra,
	};
}

function spawnDirector(dirs, piArgs, { envExtra = {}, onStdoutEvent, timeoutMs = 25000 } = {}) {
	const child = spawn(NODE_BIN, [DIRECTOR_MJS, ...piArgs], {
		cwd: dirs.work,
		env: buildCleanEnv(dirs, envExtra),
		stdio: ["ignore", "pipe", "pipe"],
	});

	let stdoutRaw = "";
	let stderrRaw = "";
	let stdoutBuf = "";
	const stdoutEvents = [];

	child.stdout.on("data", (chunk) => {
		const text = chunk.toString("utf-8");
		stdoutRaw += text;
		stdoutBuf += text;
		let nl = stdoutBuf.indexOf("\n");
		while (nl !== -1) {
			const line = stdoutBuf.slice(0, nl).trim();
			stdoutBuf = stdoutBuf.slice(nl + 1);
			if (line) {
				try {
					const obj = JSON.parse(line);
					stdoutEvents.push(obj);
					onStdoutEvent?.(obj, child);
				} catch {
					// non-json line (e.g. text mode)
				}
			}
			nl = stdoutBuf.indexOf("\n");
		}
	});
	child.stderr.on("data", (chunk) => {
		stderrRaw += chunk.toString("utf-8");
	});

	const done = new Promise((resolve, reject) => {
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
			reject(new Error(`director.mjs timed out after ${timeoutMs}ms\nSTDERR:\n${stderrRaw}`));
		}, timeoutMs);
		child.once("close", (code, signal) => {
			clearTimeout(timer);
			resolve({ code, signal, stdoutRaw, stderrRaw, stdoutEvents });
		});
		child.once("error", (err) => {
			clearTimeout(timer);
			reject(err);
		});
	});

	return { child, done, stdoutEvents };
}

function readJsonl(filePath) {
	if (!filePath || !fs.existsSync(filePath)) return [];
	return fs
		.readFileSync(filePath, "utf-8")
		.split(/\r?\n/)
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l));
}

// ============================================================================
// Test 1: Full end-to-end director.mjs lifecycle
//   - real async-subagent.ts + async-runtime.ts + headless-compaction.ts + output-truncation.ts
//   - manual reset deferred while bg + subagent in-flight
//   - real auto-compaction in Gen 0 -> zero compaction/conversation sentinel in Gen 1 & Gen 2
//   - post-reset bg_status(oldBgId) & subagent_status(oldSubId) both succeed from disk
//   - cross-reset eval terminal cursor continuity & inbox delivered-notes cursor continuity
//   - 2nd consecutive reset triggered by Host token threshold
//   - non-idempotent tool runs exactly once; work files preserved; CLI JSON stdout compatible
// ============================================================================
async function test1_fullLifecycleBgSubagentCompactionTwoResets(rootDir) {
	const dirs = makeTempEnv(rootDir, "t1_full_lifecycle");
	writeSubagentProfile(dirs, "sol-worker");

	const SENTINEL_GEN0 = "SENTINEL_GEN0_CONV_ALPHA_1001";
	const SENTINEL_COMPACT_GEN0 = "SENTINEL_GEN0_COMPACT_OMEGA_2002";
	const SENTINEL_GEN1 = "SENTINEL_GEN1_CONV_BETA_3003";
	const SENTINEL_GEN2 = "SENTINEL_GEN2_CONV_GAMMA_4004";
	const PADDING = "Synthetic research history block for real compaction cut point. ".repeat(55);

	// Pre-populate inbox note-1 BEFORE startup to also verify director.mjs startup watcher suppression
	fs.writeFileSync(
		dirs.inboxNotes,
		JSON.stringify({ note_id: "note-1", sender: "owner", text: "OWNER_NOTE_GEN0_1", ts_utc: "2026-12-14T01:00:00Z" }) + "\n",
		"utf-8"
	);

	const openingPath = path.join(dirs.base, "OPENING.md");
	fs.writeFileSync(
		openingPath,
		`# Opening\n${SENTINEL_GEN0}\n${PADDING}\nRun side-effect bash, bg_start, and subagent_start.\n`,
		"utf-8"
	);

	let directorTurn = 0;
	let subagentCalls = 0;
	let notesWritten = false;
	let capturedBgId = null;
	let capturedSubId = null;
	let gen1BgStatusOk = false;
	let gen1SubStatusOk = false;
	let evalRowState = "running";

	const server = new SyntheticModelServer(async (req) => {
		if (isCompactionSummaryRequest(req)) {
			return {
				text: `Compacted summary with ${SENTINEL_COMPACT_GEN0}`,
				usage: { prompt_tokens: 400, completion_tokens: 40, total_tokens: 440 },
			};
		}
		if (isSubagentRequest(req)) {
			subagentCalls++;
			if (subagentCalls === 1) {
				return {
					text: "Subagent executing work.",
					toolCalls: [
						{
							id: "sub_call_1",
							name: "bash",
							arguments: { command: 'sleep 0.5 && echo "SUBAGENT_OUT_GEN0" > sub_gen0.txt && echo "SUB_OK"' },
						},
					],
				};
			}
			return { text: "Subagent completed sub_gen0.txt cleanly." };
		}

		directorTurn++;
		if (directorTurn === 1) {
			return {
				text: `Gen 0 Turn 1 launching non-idempotent bash, bg_start, and subagent_start. ${PADDING}`,
				toolCalls: [
					{
						id: "call_bash_once",
						name: "bash",
						arguments: {
							command:
								'sleep 0.3 && echo "SIDE_EFFECT_ONCE_TOKEN" >> non_idempotent.log && echo "GEN0_ARTIFACT" > artifact_gen0.txt && echo "BASH_OK"',
						},
					},
					{
						id: "call_bg_gen0",
						name: "bg_start",
						arguments: { command: 'sleep 1.6 && echo "BG_OUT_GEN0" > bg_gen0.txt && echo "BG_OK"' },
					},
					{
						id: "call_sub_gen0",
						name: "subagent_start",
						arguments: { agent: "sol-worker", task: "SYNTH_SUBAGENT_TASK_MARKER write sub_gen0.txt" },
					},
				],
				usage: { prompt_tokens: 400, completion_tokens: 180, total_tokens: 580 },
			};
		}
		if (directorTurn === 2) {
			// High token usage while bg + subagent are still running -> triggers REAL headless-compaction.ts!
			// Include enough text (> keepRecentTokens=200) so prepareCompaction() cuts cleanly after Turn 1.
			return {
				text:
					"Waiting for bg and subagent to finish while recording high window tokens. " +
					"Recent turn analysis kept after compaction cut point. ".repeat(20),
				usage: { prompt_tokens: 17600, completion_tokens: 300, total_tokens: 17900 },
			};
		}
		// Gen 0 wakeup turns (from bg_done / subagent_done / owner_note): keep acknowledging until both bg & subagent finish
		if (req.rawBody.includes(SENTINEL_GEN1)) {
			// Gen 1! First turn checks old bg_status & subagent_status and triggers Host token threshold (tokens >= 1500)
			if (!req.rawBody.includes("GEN1_CHECKED_OLD_IDS")) {
				return {
					text: "GEN1_CHECKED_OLD_IDS inspecting old bg and subagent statuses.",
					toolCalls: [
						{ id: "call_g1_bg_stat", name: "bg_status", arguments: { job_id: capturedBgId } },
						{ id: "call_g1_sub_stat", name: "subagent_status", arguments: { job_id: capturedSubId } },
						{ id: "call_g1_write", name: "write", arguments: { path: "artifact_gen1.txt", content: "GEN1_ARTIFACT\n" } },
					],
					usage: { prompt_tokens: 1600, completion_tokens: 100, total_tokens: 1700 },
				};
			}
			return {
				text: "Gen 1 received host eval and owner note-2 cleanly.",
				usage: { prompt_tokens: 1700, completion_tokens: 50, total_tokens: 1750 },
			};
		}
		if (req.rawBody.includes(SENTINEL_GEN2)) {
			return {
				text: "GEN2_FINAL_CLEAN_REPLY",
				usage: { prompt_tokens: 300, completion_tokens: 30, total_tokens: 330 },
			};
		}
		// Still in Gen 0 (woken by subagent_done / bg_done): write NOTES.md once, then reply with text
		// so hasMoreToolCalls becomes false and queued followUp ([bg_done]) drains cleanly.
		if (!notesWritten) {
			notesWritten = true;
			return {
				text: "Gen 0 recording NOTES.md after async completion.",
				toolCalls: [
					{
						id: `call_notes_${directorTurn}`,
						name: "write",
						arguments: { path: "NOTES.md", content: "# Notes\n- artifact_gen0.txt\n- bg_gen0.txt\n- sub_gen0.txt\n" },
					},
				],
				usage: { prompt_tokens: 900, completion_tokens: 60, total_tokens: 960 },
			};
		}
		return {
			text: "Gen 0 async work acknowledged; ready for safe reset boundary.",
			usage: { prompt_tokens: 920, completion_tokens: 40, total_tokens: 960 },
		};
	});

	const baseUrl = await server.start();
	writePiConfig(dirs, baseUrl, {
		contextWindow: 20000,
		compaction: { enabled: true, reserveTokens: 3000, keepRecentTokens: 200 },
	});

	// Host-side state machine matching K/CONTRACT.md
	const hostState = {
		generation: 0,
		activeSessionId: null,
		activeSessionFile: null,
		pendingRequestId: "req-manual-1", // Armed for Gen 0 -> Gen 1
		state: "pending",
		blockedReasonsSeen: [],
		commits: [],
		tokenResetThreshold: 1500, // Arms Gen 1 -> Gen 2 when Gen 1 reports tokens >= 1500
	};

	const mockHost = await startMockHostSocket(dirs.hostSock, async (op, data) => {
		if (op === "status") {
			return {
				ok: true,
				remaining_sec: 3600,
				eval_intake_open: true,
				eval_intake_closes_in_sec: 3570,
				dev_champion: { id: "cand-0", dev_score: 0.81, state: "scored" },
			};
		}
		if (op === "eval.list") {
			return {
				ok: true,
				evals: [
					{ id: "eval-pre-terminal", state: "scored", dev_score: 0.70 },
					{ id: "eval-during-switch", state: evalRowState, dev_score: 0.85 },
				],
			};
		}
		if (op === "dr.list") {
			return { ok: true, jobs: [] };
		}
		if (op === "context.poll") {
			if (!hostState.activeSessionId) {
				hostState.activeSessionId = data.session_id;
				hostState.activeSessionFile = data.session_file;
			}
			if (data.blocked_reason) {
				hostState.blockedReasonsSeen.push({ gen: hostState.generation, reason: data.blocked_reason });
			}
			// Token-threshold auto-arm in Gen 1 once tokens >= 1500
			if (
				hostState.generation === 1 &&
				!hostState.pendingRequestId &&
				typeof data.tokens === "number" &&
				data.tokens >= hostState.tokenResetThreshold
			) {
				hostState.pendingRequestId = "req-token-2";
				hostState.state = "pending";
			}
			const ready = Boolean(hostState.pendingRequestId && !data.blocked_reason);
			return {
				ok: true,
				generation: hostState.generation,
				state: hostState.pendingRequestId ? hostState.state : "idle",
				request_id: hostState.pendingRequestId,
				ready,
				stop: false,
				blocked_reason: data.blocked_reason || null,
			};
		}
		if (op === "context.prepare") {
			assert.equal(data.session_id, hostState.activeSessionId);
			assert.equal(data.request_id, hostState.pendingRequestId);
			hostState.state = "switching";
			// Simulate eval-during-switch finishing RIGHT during the switch window (Gen 0 -> Gen 1)!
			if (hostState.generation === 0) {
				evalRowState = "scored";
				fs.appendFileSync(
					dirs.inboxNotes,
					JSON.stringify({ note_id: "note-2", sender: "owner", text: "OWNER_NOTE_GEN1_2", ts_utc: "2026-12-14T01:02:00Z" }) + "\n",
					"utf-8"
				);
			}
			return {
				ok: true,
				generation: hostState.generation,
				state: "switching",
				request_id: hostState.pendingRequestId,
				ready: true,
				stop: false,
				blocked_reason: null,
			};
		}
		if (op === "context.commit") {
			assert.equal(data.session_id, hostState.activeSessionId);
			assert.equal(data.request_id, hostState.pendingRequestId);
			const nextGen = hostState.generation + 1;
			hostState.commits.push({
				fromGen: hostState.generation,
				toGen: nextGen,
				request_id: data.request_id,
				old_session_id: data.session_id,
				new_session_id: data.new_session_id,
				new_session_file: data.new_session_file,
				newFileExistedAtCommit: fs.existsSync(data.new_session_file),
			});
			hostState.generation = nextGen;
			hostState.activeSessionId = data.new_session_id;
			hostState.activeSessionFile = data.new_session_file;
			const reqId = hostState.pendingRequestId;
			hostState.pendingRequestId = null;
			hostState.state = "completed";
			const prompt =
				nextGen === 1
					? `Authoritative handoff Gen 1. ${SENTINEL_GEN1}. Check bg_job=${capturedBgId} subagent=${capturedSubId}.`
					: `Authoritative handoff Gen 2. ${SENTINEL_GEN2}. Clean slate verification.`;
			return {
				ok: true,
				generation: nextGen,
				state: "completed",
				request_id: reqId,
				prompt,
				stop: false,
			};
		}
		return { ok: true };
	});

	try {
		const proc = spawnDirector(
			dirs,
			[
				"--offline",
				"--no-mcp",
				"--no-extensions",
				"--extension",
				EXT_ASYNC_RUNTIME,
				"--extension",
				EXT_ASYNC_SUBAGENT,
				"--extension",
				EXT_HEADLESS_COMPACTION,
				"--extension",
				EXT_OUTPUT_TRUNCATION,
				"--no-skills",
				"--no-context-files",
				"--no-prompt-templates",
				"--no-themes",
				"--no-approve",
				"--mode",
				"json",
				"--thinking",
				"off",
				"--agent-dir",
				dirs.agent,
				"--session-dir",
				dirs.sessions,
				"--session-id",
				"t1-gen0-session",
				"--provider",
				"gen2",
				"--model",
				"synth-model",
				"--tools",
				"read,bash,edit,write,find,grep,ls,bg_start,bg_status,bg_stop,subagent_start,subagent_status,subagent_send,subagent_stop",
				`@${openingPath}`,
			],
			{
				onStdoutEvent: (ev) => {
					if (ev.type === "tool_execution_end") {
						if (ev.toolName === "bg_start" && ev.result?.details?.job_id) {
							capturedBgId = ev.result.details.job_id;
						}
						if (ev.toolName === "subagent_start" && ev.result?.details?.job_id) {
							capturedSubId = ev.result.details.job_id;
						}
						if (ev.toolName === "bg_status" && ev.result?.details?.ok === true) {
							gen1BgStatusOk = ev.result.details.from_previous_session === true;
						}
						if (ev.toolName === "subagent_status" && ev.result?.details?.ok === true) {
							gen1SubStatusOk = ev.result.details.from_previous_session === true;
						}
					}
				},
			}
		);

		const res = await proc.done;
		assert.equal(res.code, 0, `director.mjs exited ${res.code}\nSTDERR:\n${res.stderrRaw}`);

		// Verify 2 commits (Gen 0 -> Gen 1 -> Gen 2)
		assert.equal(hostState.commits.length, 2, "Must complete 2 consecutive resets");
		assert.equal(hostState.commits[0].newFileExistedAtCommit, false, "Pi 1.8.0 lazy JSONL flush at commit");

		// Verify distinct session IDs & files & no parentSession
		const sessionHeaders = res.stdoutEvents.filter((e) => e.type === "session");
		assert.equal(sessionHeaders.length, 3, "JSON stdout must emit 3 session headers (Gen 0, 1, 2)");
		const ids = sessionHeaders.map((h) => h.id);
		assert.equal(new Set(ids).size, 3, "All 3 generations must have distinct sessionIds");
		for (const h of sessionHeaders) {
			assert.equal(h.parentSession, undefined, "Resets must create parentless sessions");
		}

		// Verify subagent ran via plain Pi CLI (never director.mjs) and wrote sub_gen0.txt
		assert.ok(subagentCalls >= 2, "Real child Pi subagent must have executed");
		assert.equal(fs.readFileSync(path.join(dirs.work, "sub_gen0.txt"), "utf-8").trim(), "SUBAGENT_OUT_GEN0");
		assert.equal(fs.readFileSync(path.join(dirs.work, "bg_gen0.txt"), "utf-8").trim(), "BG_OUT_GEN0");
		assert.equal(fs.readFileSync(path.join(dirs.work, "artifact_gen0.txt"), "utf-8").trim(), "GEN0_ARTIFACT");
		assert.equal(fs.readFileSync(path.join(dirs.work, "artifact_gen1.txt"), "utf-8").trim(), "GEN1_ARTIFACT");

		// Verify non-idempotent bash ran ONCE
		const nonIdemp = fs.readFileSync(path.join(dirs.work, "non_idempotent.log"), "utf-8").trim().split(/\r?\n/);
		assert.deepEqual(nonIdemp, ["SIDE_EFFECT_ONCE_TOKEN"]);

		// Verify deferral happened while bg/subagent were in-flight
		assert.ok(
			hostState.blockedReasonsSeen.some((b) => b.reason === "in_flight_subagent" || b.reason === "in_flight_bg_job"),
			"Reset must have deferred while bg/subagent were in-flight"
		);

		// Verify post-reset bg_status & subagent_status both succeeded from disk!
		assert.equal(gen1BgStatusOk, true, "Gen 1 bg_status(oldBgId) must succeed from disk with from_previous_session=true");
		assert.equal(gen1SubStatusOk, true, "Gen 1 subagent_status(oldSubId) must succeed from disk with from_previous_session=true");

		// Verify real compaction happened in Gen 0 and sentinels NEVER leaked to Gen 1 / Gen 2!
		const compactReqs = server.requests.filter(isCompactionSummaryRequest);
		assert.equal(compactReqs.length, 1, "Gen 0 must run 1 real auto-compaction before reset");
		const dirReqs = server.requests.filter((r) => !isCompactionSummaryRequest(r) && !isSubagentRequest(r));
		const gen0Reqs = dirReqs.filter((r) => !r.rawBody.includes(SENTINEL_GEN1) && !r.rawBody.includes(SENTINEL_GEN2));
		const gen1Reqs = dirReqs.filter((r) => r.rawBody.includes(SENTINEL_GEN1));
		const gen2Reqs = dirReqs.filter((r) => r.rawBody.includes(SENTINEL_GEN2));

		assert.ok(gen0Reqs.some((r) => r.rawBody.includes(SENTINEL_COMPACT_GEN0)), "Gen 0 saw real compaction sentinel prior to reset");
		assert.ok(gen1Reqs.length >= 1, "Gen 1 made model request(s)");
		assert.ok(gen2Reqs.length >= 1, "Gen 2 made model request(s)");

		for (const r of gen1Reqs) {
			assert.equal(r.rawBody.includes(SENTINEL_GEN0), false, "Gen 1 must NOT contain Gen 0 conversation sentinel");
			assert.equal(r.rawBody.includes(SENTINEL_COMPACT_GEN0), false, "Gen 1 must NOT contain Gen 0 compaction sentinel");
			assert.equal(r.rawBody.includes("OWNER_NOTE_GEN0_1"), false, "Gen 1 must NOT re-deliver Gen 0 inbox note-1");
		}
		// Cross-reset event & inbox continuity in Gen 1!
		assert.ok(
			gen1Reqs.some((r) => r.rawBody.includes("eval-during-switch")),
			"Eval finishing during switch window must be delivered in Gen 1 via shared seenTerminalEvals cursor"
		);
		assert.ok(
			gen1Reqs.some((r) => r.rawBody.includes("OWNER_NOTE_GEN1_2")),
			"New inbox note-2 must be delivered in Gen 1"
		);
		for (const r of gen2Reqs) {
			assert.equal(r.rawBody.includes(SENTINEL_GEN0), false, "Gen 2 must NOT contain Gen 0 sentinel");
			assert.equal(r.rawBody.includes(SENTINEL_COMPACT_GEN0), false, "Gen 2 must NOT contain Gen 0 compaction sentinel");
			assert.equal(r.rawBody.includes(SENTINEL_GEN1), false, "Gen 2 must NOT contain Gen 1 sentinel");
		}

		// Verify 3 persisted JSONL files on disk
		const jsonlFiles = fs.readdirSync(dirs.sessions).filter((f) => f.endsWith(".jsonl"));
		assert.equal(jsonlFiles.length, 3, "3 distinct session JSONL files must persist on disk");

		return {
			passed: true,
			sessionIds: ids,
			commits: hostState.commits,
			blockedReasonsSeen: hostState.blockedReasonsSeen,
			capturedBgId,
			capturedSubId,
			gen1BgStatusOk,
			gen1SubStatusOk,
			nonIdempotentCount: nonIdemp.length,
			compactionCalls: compactReqs.length,
			subagentModelCalls: subagentCalls,
			stdoutEventCount: res.stdoutEvents.length,
		};
	} finally {
		await server.close();
		await mockHost.close();
	}
}

// ============================================================================
// Test 2: Manual cancel between context.poll and context.prepare -> resumes OLD session!
// ============================================================================
async function test2_manualCancelResumesOldSession(rootDir) {
	const dirs = makeTempEnv(rootDir, "t2_manual_cancel");
	let turn = 0;
	const server = new SyntheticModelServer(async () => {
		turn++;
		if (turn === 1) {
			return {
				text: "Running tool before cancelled reset.",
				toolCalls: [
					{
						id: "call_t2_bash",
						name: "bash",
						arguments: { command: 'echo "T2_ONCE" >> t2_side.log && echo "T2_TOOL_RESULT_MARKER"' },
					},
				],
			};
		}
		return { text: "CONTINUED_IN_OLD_SESSION_OK" };
	});
	const baseUrl = await server.start();
	writePiConfig(dirs, baseUrl, { compaction: { enabled: true, reserveTokens: 3000, keepRecentTokens: 200 } });

	let prepareCancelled = false;
	const mockHost = await startMockHostSocket(dirs.hostSock, async (op) => {
		if (op === "context.poll") {
			if (!prepareCancelled && turn >= 1) {
				return { ok: true, generation: 0, state: "pending", request_id: "req-cancel-1", ready: true, stop: false, blocked_reason: null };
			}
			return { ok: true, generation: 0, state: "idle", request_id: null, ready: false, stop: false, blocked_reason: null };
		}
		if (op === "context.prepare") {
			prepareCancelled = true;
			return { ok: true, generation: 0, state: "cancelled", request_id: "req-cancel-1", ready: false, stop: false, blocked_reason: null };
		}
		return { ok: true };
	});

	try {
		const proc = spawnDirector(dirs, [
			"--offline",
			"--no-mcp",
			"--no-extensions",
			"--no-skills",
			"--no-context-files",
			"--no-prompt-templates",
			"--no-themes",
			"--no-approve",
			"--mode",
			"json",
			"--thinking",
			"off",
			"--agent-dir",
			dirs.agent,
			"--session-dir",
			dirs.sessions,
			"--session-id",
			"t2-gen0",
			"--provider",
			"gen2",
			"--model",
			"synth-model",
			"--tools",
			"bash",
			"Run bash then handle cancelled reset",
		]);
		const res = await proc.done;
		assert.equal(res.code, 0, `STDERR:\n${res.stderrRaw}`);
		assert.equal(prepareCancelled, true);
		const headers = res.stdoutEvents.filter((e) => e.type === "session");
		assert.equal(headers.length, 1, "Cancelled prepare must NOT create a new session");
		const jsonlFiles = fs.readdirSync(dirs.sessions).filter((f) => f.endsWith(".jsonl"));
		assert.equal(jsonlFiles.length, 1, "Only 1 session JSONL file on disk");
		assert.equal(server.requests.length, 2, "Turn 2 continued in old session");
		assert.equal(server.requests[1].rawBody.includes("T2_TOOL_RESULT_MARKER"), true, "Old session retained Turn 1 tool result");
		const sideLines = fs.readFileSync(path.join(dirs.work, "t2_side.log"), "utf-8").trim().split(/\r?\n/);
		assert.deepEqual(sideLines, ["T2_ONCE"], "Tool was not replayed");
		return { passed: true, sessionHeaders: headers.length, modelRequests: server.requests.length, sideEffects: sideLines.length };
	} finally {
		await server.close();
		await mockHost.close();
	}
}

// ============================================================================
// Test 3: Queued steering (inbox) + followUp (eval) drain BEFORE reset cutover
// ============================================================================
async function test3_queuedSteerAndFollowUpDrainBeforeReset(rootDir) {
	const dirs = makeTempEnv(rootDir, "t3_queue_drain");
	let evalState = "running";
	let turn = 0;

	const server = new SyntheticModelServer(async (req) => {
		turn++;
		if (turn === 1) {
			return {
				text: "Running bash while owner note and eval completion arrive.",
				toolCalls: [{ id: "call_t3_bash", name: "bash", arguments: { command: "sleep 0.5 && echo T3_BASH_OK" } }],
			};
		}
		if (req.rawBody.includes("GEN1_AFTER_DRAIN")) {
			return { text: "GEN1_CLEAN_AFTER_DRAIN" };
		}
		return { text: `Gen 0 ack turn ${turn}` };
	});
	const baseUrl = await server.start();
	writePiConfig(dirs, baseUrl, { compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 } });

	let gen = 0;
	let activeId = null;
	let pendingReq = "req-t3-1";
	const blockedSeen = [];
	const mockHost = await startMockHostSocket(dirs.hostSock, async (op, data) => {
		if (op === "eval.list") {
			return { ok: true, evals: [{ id: "eval-t3-done", state: evalState, dev_score: 0.91 }] };
		}
		if (op === "dr.list") return { ok: true, jobs: [] };
		if (op === "context.poll") {
			if (!activeId) activeId = data.session_id;
			if (data.blocked_reason) blockedSeen.push(data.blocked_reason);
			return {
				ok: true,
				generation: gen,
				state: pendingReq ? "pending" : "idle",
				request_id: pendingReq,
				ready: Boolean(pendingReq && !data.blocked_reason && turn >= 1),
				stop: false,
				blocked_reason: data.blocked_reason || null,
			};
		}
		if (op === "context.prepare") {
			return { ok: true, generation: gen, state: "switching", request_id: pendingReq, ready: true, stop: false, blocked_reason: null };
		}
		if (op === "context.commit") {
			gen = 1;
			activeId = data.new_session_id;
			pendingReq = null;
			return { ok: true, generation: 1, state: "completed", request_id: data.request_id, prompt: "GEN1_AFTER_DRAIN", stop: false };
		}
		return { ok: true };
	});

	try {
		let injected = false;
		const proc = spawnDirector(
			dirs,
			[
				"--offline",
				"--no-mcp",
				"--no-extensions",
				"--extension",
				EXT_ASYNC_RUNTIME,
				"--no-skills",
				"--no-context-files",
				"--no-prompt-templates",
				"--no-themes",
				"--no-approve",
				"--mode",
				"json",
				"--thinking",
				"off",
				"--agent-dir",
				dirs.agent,
				"--session-dir",
				dirs.sessions,
				"--session-id",
				"t3-gen0",
				"--provider",
				"gen2",
				"--model",
				"synth-model",
				"--tools",
				"bash,bg_start,bg_status,bg_stop",
				"T3_GEN0_SENTINEL start bash",
			],
			{
				onStdoutEvent: (ev) => {
					if (ev.type === "tool_execution_start" && !injected) {
						injected = true;
						// Inject BOTH an owner note (steer) AND a terminal eval (followUp) during Turn 1 bash!
						evalState = "scored";
						fs.writeFileSync(
							dirs.inboxNotes,
							JSON.stringify({ note_id: "note-t3", sender: "owner", text: "STEER_NOTE_T3_BEFORE_RESET", ts_utc: "2026-12-14T01:05:00Z" }) + "\n",
							"utf-8"
						);
					}
				},
			}
		);
		const res = await proc.done;
		assert.equal(res.code, 0, `STDERR:\n${res.stderrRaw}`);
		const gen0Reqs = server.requests.filter((r) => !r.rawBody.includes("GEN1_AFTER_DRAIN"));
		const gen1Reqs = server.requests.filter((r) => r.rawBody.includes("GEN1_AFTER_DRAIN"));
		assert.ok(gen0Reqs.some((r) => r.rawBody.includes("STEER_NOTE_T3_BEFORE_RESET")), "Queued steer note must be delivered before reset");
		assert.ok(gen0Reqs.some((r) => r.rawBody.includes("eval-t3-done")), "Queued followUp eval must be delivered before reset");
		assert.equal(gen1Reqs.length, 1);
		assert.equal(gen1Reqs[0].rawBody.includes("T3_GEN0_SENTINEL"), false);
		assert.equal(gen1Reqs[0].rawBody.includes("STEER_NOTE_T3_BEFORE_RESET"), false);
		return { passed: true, gen0Turns: gen0Reqs.length, gen1Turns: gen1Reqs.length, blockedSeen };
	} finally {
		await server.close();
		await mockHost.close();
	}
}

// ============================================================================
// Test 4: Explicit auto_compact=false + no wasted compaction on simultaneous reset
// ============================================================================
async function test4_compactionHonorsSettingsAndNoWastedCompaction(rootDir) {
	const runCase = async (autoCompactEnabled) => {
		const dirs = makeTempEnv(rootDir, `t4_compact_${autoCompactEnabled ? "on" : "off"}`);
		const PADDING = "Padding text for compaction cut point. ".repeat(55);
		let turn = 0;
		const server = new SyntheticModelServer(async (req) => {
			if (isCompactionSummaryRequest(req)) {
				return { text: "UNEXPECTED_COMPACTION_CALL" };
			}
			turn++;
			if (turn === 1) {
				return {
					text: `Turn 1 generating history. ${PADDING}`,
					toolCalls: [{ id: "c1", name: "bash", arguments: { command: "echo T1" } }],
					usage: { prompt_tokens: 1000, completion_tokens: 300, total_tokens: 1300 },
				};
			}
			if (turn === 2) {
				// Exceeds BOTH compaction threshold (17000) AND Host token reset threshold (15000)
				return {
					text: "Turn 2 crossing threshold.",
					toolCalls: [{ id: "c2", name: "bash", arguments: { command: "echo T2" } }],
					usage: { prompt_tokens: 18400, completion_tokens: 200, total_tokens: 18600 },
				};
			}
			return { text: "GEN1_AFTER_TOKEN_RESET", usage: { prompt_tokens: 300, completion_tokens: 30, total_tokens: 330 } };
		});
		const baseUrl = await server.start();
		writePiConfig(dirs, baseUrl, {
			contextWindow: 20000,
			compaction: { enabled: autoCompactEnabled, reserveTokens: 3000, keepRecentTokens: 200 },
		});

		let gen = 0;
		let pendingReq = null;
		const mockHost = await startMockHostSocket(dirs.hostSock, async (op, data) => {
			if (op === "context.poll") {
				if (gen === 0 && typeof data.tokens === "number" && data.tokens >= 15000 && !pendingReq) {
					pendingReq = "req-tok-simultaneous";
				}
				return {
					ok: true,
					generation: gen,
					state: pendingReq ? "pending" : "idle",
					request_id: pendingReq,
					ready: Boolean(pendingReq && !data.blocked_reason),
					stop: false,
					blocked_reason: data.blocked_reason || null,
				};
			}
			if (op === "context.prepare") {
				return { ok: true, generation: gen, state: "switching", request_id: pendingReq, ready: true, stop: false, blocked_reason: null };
			}
			if (op === "context.commit") {
				gen = 1;
				pendingReq = null;
				return { ok: true, generation: 1, state: "completed", request_id: data.request_id, prompt: "GEN1_CLEAN_TOKEN_RESET", stop: false };
			}
			return { ok: true };
		});

		try {
			const proc = spawnDirector(dirs, [
				"--offline",
				"--no-mcp",
				"--no-extensions",
				"--extension",
				EXT_HEADLESS_COMPACTION,
				"--no-skills",
				"--no-context-files",
				"--no-prompt-templates",
				"--no-themes",
				"--no-approve",
				"--mode",
				"json",
				"--thinking",
				"off",
				"--agent-dir",
				dirs.agent,
				"--session-dir",
				dirs.sessions,
				"--session-id",
				`t4-gen0-${autoCompactEnabled ? "on" : "off"}`,
				"--provider",
				"gen2",
				"--model",
				"synth-model",
				"--tools",
				"bash",
				`Start T4. ${PADDING}`,
			]);
			const res = await proc.done;
			assert.equal(res.code, 0, `STDERR:\n${res.stderrRaw}`);
			const compactCalls = server.requests.filter(isCompactionSummaryRequest).length;
			const diskSettings = JSON.parse(fs.readFileSync(path.join(dirs.agent, "settings.json"), "utf-8"));
			assert.equal(compactCalls, 0, `autoCompact=${autoCompactEnabled}: zero wasted compaction calls on simultaneous reset`);
			assert.equal(diskSettings.compaction.enabled, autoCompactEnabled, "settings.json on disk must never be mutated");
			assert.equal(gen, 1, "Token reset must have completed");
			return { autoCompactEnabled, compactCalls, diskCompactionEnabled: diskSettings.compaction.enabled, gen };
		} finally {
			await server.close();
			await mockHost.close();
		}
	};

	const offCase = await runCase(false);
	const onCase = await runCase(true);
	return { passed: true, autoCompactOff: offCase, autoCompactOnSimultaneousReset: onCase };
}

// ============================================================================
// Test 5: Error deferral, Host stop priority, SIGTERM instant wake from agent_before_settle,
//         and context.commit fail-closed (no prompt + context.fail + non-zero exit)
// ============================================================================
async function test5_errorStopSigtermAndCommitFailClosed(rootDir) {
	// --- 5A: Host stop=true preempts pending reset ---
	const res5a = await (async () => {
		const dirs = makeTempEnv(rootDir, "t5a_host_stop");
		const server = new SyntheticModelServer(async () => ({
			text: "Turn 1",
			toolCalls: [{ id: "c_5a", name: "bash", arguments: { command: "echo STOP_TEST" } }],
		}));
		const baseUrl = await server.start();
		writePiConfig(dirs, baseUrl, { compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 } });
		let pollCount = 0;
		const mockHost = await startMockHostSocket(dirs.hostSock, async (op) => {
			if (op === "context.poll") {
				pollCount++;
				if (pollCount >= 2) {
					return { ok: true, generation: 0, state: "stopped", request_id: "req-stop", ready: true, stop: true, blocked_reason: null };
				}
				return { ok: true, generation: 0, state: "idle", request_id: null, ready: false, stop: false, blocked_reason: null };
			}
			return { ok: true };
		});
		try {
			const proc = spawnDirector(dirs, [
				"--offline", "--no-mcp", "--no-extensions", "--no-skills", "--no-context-files",
				"--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json", "--thinking", "off",
				"--agent-dir", dirs.agent, "--session-dir", dirs.sessions, "--session-id", "t5a-gen0",
				"--provider", "gen2", "--model", "synth-model", "--tools", "bash", "Run stop test",
			]);
			const res = await proc.done;
			assert.equal(res.code, 0);
			assert.equal(fs.readdirSync(dirs.sessions).filter((f) => f.endsWith(".jsonl")).length, 1);
			assert.equal(mockHost.calls.some((c) => c.operation === "context.prepare"), false);
			return { exitCode: res.code, sessionFiles: 1, prepareCalled: false };
		} finally {
			await server.close();
			await mockHost.close();
		}
	})();

	// --- 5B: SIGTERM during agent_before_settle with long bg_start wakes & exits cleanly (< 1.5s) ---
	const res5b = await (async () => {
		const dirs = makeTempEnv(rootDir, "t5b_sigterm_before_settle");
		let turn = 0;
		const server = new SyntheticModelServer(async () => {
			turn++;
			if (turn === 1) {
				return {
					text: "Starting 10s bg job.",
					toolCalls: [{ id: "c_5b_bg", name: "bg_start", arguments: { command: "sleep 10 && echo SHOULD_NOT_FINISH" } }],
				};
			}
			return { text: "Waiting in agent_before_settle." };
		});
		const baseUrl = await server.start();
		writePiConfig(dirs, baseUrl, { compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 } });
		const mockHost = await startMockHostSocket(dirs.hostSock, async () => ({
			ok: true, generation: 0, state: "idle", request_id: null, ready: false, stop: false, blocked_reason: null,
		}));
		try {
			let sigSentAt = null;
			let bgId = null;
			const proc = spawnDirector(
				dirs,
				[
					"--offline", "--no-mcp", "--no-extensions", "--extension", EXT_ASYNC_RUNTIME,
					"--no-skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-approve",
					"--mode", "json", "--thinking", "off", "--agent-dir", dirs.agent, "--session-dir", dirs.sessions,
					"--session-id", "t5b-gen0", "--provider", "gen2", "--model", "synth-model",
					"--tools", "bg_start,bg_status,bg_stop", "Start long bg job",
				],
				{
					onStdoutEvent: (ev, child) => {
						if (ev.type === "tool_execution_end" && ev.toolName === "bg_start") {
							bgId = ev.result?.details?.job_id ?? null;
						}
						if (ev.type === "agent_end" && turn >= 2 && !sigSentAt) {
							setTimeout(() => {
								sigSentAt = Date.now();
								child.kill("SIGTERM");
							}, 150);
						}
					},
				}
			);
			const res = await proc.done;
			assert.ok(sigSentAt !== null, "SIGTERM must have been sent during agent_before_settle");
			const shutdownMs = Date.now() - sigSentAt;
			assert.equal(res.code, 143, `Expected exit 143 on SIGTERM, got code=${res.code} sig=${res.signal}`);
			assert.ok(shutdownMs < 2000, `SIGTERM must wake agent_before_settle immediately (not block 10s), got ${shutdownMs}ms`);
			const meta = JSON.parse(fs.readFileSync(path.join(dirs.bgJobs, bgId, "meta.json"), "utf-8"));
			assert.equal(meta.status, "stopped", "bg job must be cleaned up on SIGTERM");
			return { exitCode: res.code, shutdownMs, bgStatusAfterSigterm: meta.status };
		} finally {
			await server.close();
			await mockHost.close();
		}
	})();

	// --- 5C: stopReason="error" reports blocked_reason="turn_error" and refuses reset ---
	const res5c = await (async () => {
		const dirs = makeTempEnv(rootDir, "t5c_turn_error");
		const server = new SyntheticModelServer(async () => ({ httpStatus: 500, errorMessage: "synthetic_500" }));
		const baseUrl = await server.start();
		writePiConfig(dirs, baseUrl, {
			compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 },
			retry: { enabled: false, maxRetries: 0 },
		});
		const blockedReasons = [];
		const mockHost = await startMockHostSocket(dirs.hostSock, async (op, data) => {
			if (op === "context.poll") {
				if (data.blocked_reason) blockedReasons.push(data.blocked_reason);
				return { ok: true, generation: 0, state: "pending", request_id: "req-err", ready: true, stop: false, blocked_reason: null };
			}
			return { ok: true };
		});
		try {
			const proc = spawnDirector(dirs, [
				"--offline", "--no-mcp", "--no-extensions", "--no-skills", "--no-context-files",
				"--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json", "--thinking", "off",
				"--agent-dir", dirs.agent, "--session-dir", dirs.sessions, "--session-id", "t5c-gen0",
				"--provider", "gen2", "--model", "synth-model", "--tools", "bash", "Trigger 500",
			]);
			const res = await proc.done;
			assert.ok(blockedReasons.includes("turn_error"), `Expected turn_error in ${JSON.stringify(blockedReasons)}`);
			assert.equal(mockHost.calls.some((c) => c.operation === "context.prepare"), false, "Must NOT switch on turn_error");
			return { exitCode: res.code, blockedReasons, prepareCalled: false };
		} finally {
			await server.close();
			await mockHost.close();
		}
	})();

	// --- 5D: context.commit drops socket -> retries 3x -> NO prompt sent -> context.fail -> exit 1 ---
	const res5d = await (async () => {
		const dirs = makeTempEnv(rootDir, "t5d_commit_failclosed");
		let turn = 0;
		const server = new SyntheticModelServer(async () => {
			turn++;
			return { text: `Reply ${turn}` };
		});
		const baseUrl = await server.start();
		writePiConfig(dirs, baseUrl, { compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 } });
		let commitAttempts = 0;
		let failReported = null;
		const mockHost = await startMockHostSocket(dirs.hostSock, async (op, data) => {
			if (op === "context.poll") {
				return {
					ok: true,
					generation: 0,
					state: turn >= 1 ? "pending" : "idle",
					request_id: turn >= 1 ? "req-commit-fail" : null,
					ready: turn >= 1,
					stop: false,
					blocked_reason: null,
				};
			}
			if (op === "context.prepare") {
				return { ok: true, generation: 0, state: "switching", request_id: "req-commit-fail", ready: true, stop: false, blocked_reason: null };
			}
			if (op === "context.commit") {
				commitAttempts++;
				return null; // Simulate socket drop / unknown commit result!
			}
			if (op === "context.fail") {
				failReported = data;
				return { ok: true };
			}
			return { ok: true };
		});
		try {
			const proc = spawnDirector(dirs, [
				"--offline", "--no-mcp", "--no-extensions", "--no-skills", "--no-context-files",
				"--no-prompt-templates", "--no-themes", "--no-approve", "--mode", "json", "--thinking", "off",
				"--agent-dir", dirs.agent, "--session-dir", dirs.sessions, "--session-id", "t5d-gen0",
				"--provider", "gen2", "--model", "synth-model", "--tools", "read", "Trigger commit failure",
			]);
			const res = await proc.done;
			assert.equal(res.code, 1, "Unknown commit failure must exit non-zero (1)");
			assert.equal(commitAttempts, 3, "commit must retry 3 times on transient socket drop");
			assert.equal(server.requests.length, 1, "Must NEVER send Gen 1 continuation prompt when commit fails");
			assert.equal(failReported?.request_id, "req-commit-fail", "Must report context.fail before exiting");
			return { exitCode: res.code, commitAttempts, modelRequests: server.requests.length, failReported };
		} finally {
			await server.close();
			await mockHost.close();
		}
	})();

	return {
		passed: true,
		hostStopPriority: res5a,
		sigtermBeforeSettleInstantWake: res5b,
		turnErrorDeferral: res5c,
		commitFailClosed: res5d,
	};
}

// ============================================================================
// Test 6: Zero process.on("exit") listener leak across 5 consecutive resets
//         with BOTH async-runtime.ts AND async-subagent.ts loaded
// ============================================================================
async function test6_zeroExitListenerLeakAcrossFiveResets(rootDir) {
	const dirs = makeTempEnv(rootDir, "t6_listener_leak");
	const server = new SyntheticModelServer(async () => ({ text: "OK" }));
	const baseUrl = await server.start();
	writePiConfig(dirs, baseUrl, { compaction: { enabled: false, reserveTokens: 3000, keepRecentTokens: 200 } });

	const prevEnv = {
		PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR,
		GEN2_WORK_DIR: process.env.GEN2_WORK_DIR,
		GEN2_BG_JOBS_DIR: process.env.GEN2_BG_JOBS_DIR,
		GEN2_SUBAGENTS_DIR: process.env.GEN2_SUBAGENTS_DIR,
		GEN2_INBOX_NOTES: process.env.GEN2_INBOX_NOTES,
		GEN2_HOST_SOCK: process.env.GEN2_HOST_SOCK,
		PI_OFFLINE: process.env.PI_OFFLINE,
	};
	Object.assign(process.env, {
		PI_CODING_AGENT_DIR: dirs.agent,
		GEN2_WORK_DIR: dirs.work,
		GEN2_BG_JOBS_DIR: dirs.bgJobs,
		GEN2_SUBAGENTS_DIR: dirs.subagents,
		GEN2_INBOX_NOTES: dirs.inboxNotes,
		GEN2_HOST_SOCK: dirs.hostSock,
		PI_OFFLINE: "1",
	});

	const sdk = await import(pathToFileURL(path.join(PI_DIST_DIR, "index.js")).href);
	const {
		createAgentSessionRuntime,
		createAgentSessionServices,
		createAgentSessionFromServices,
		SessionManager,
		SettingsManager,
		resolveCliModel,
	} = sdk;

	const counts = [];
	let runtime = null;
	try {
		const before = process.listenerCount("exit");
		const createRuntime = async ({ cwd, agentDir, sessionManager, sessionStartEvent }) => {
			const settingsManager = SettingsManager.create(cwd, agentDir, { projectTrusted: true });
			const services = await createAgentSessionServices({
				cwd,
				agentDir,
				settingsManager,
				resourceLoaderOptions: {
					additionalExtensionPaths: [EXT_ASYNC_RUNTIME, EXT_ASYNC_SUBAGENT, EXT_HEADLESS_COMPACTION, EXT_OUTPUT_TRUNCATION],
					noExtensions: true,
					disabledBuiltinExtensions: ["mcp"],
					noSkills: true,
					noPromptTemplates: true,
					noThemes: true,
					noContextFiles: true,
				},
			});
			const resolved = resolveCliModel({
				cliProvider: "gen2",
				cliModel: "synth-model",
				cliThinking: "off",
				inlineApiKey: false,
				modelRuntime: services.modelRuntime,
			});
			const created = await createAgentSessionFromServices({
				services,
				sessionManager,
				sessionStartEvent,
				model: resolved.model,
				thinkingLevel: "off",
				tools: ["read", "bash", "bg_start", "bg_status", "bg_stop", "subagent_start", "subagent_status", "subagent_send", "subagent_stop"],
			});
			return { ...created, services, diagnostics: services.diagnostics };
		};

		runtime = await createAgentSessionRuntime(createRuntime, {
			cwd: dirs.work,
			agentDir: dirs.agent,
			sessionManager: SessionManager.create(dirs.work, dirs.sessions, { id: "t6-gen0" }),
		});
		const bind = async () => {
			await runtime.session.bindExtensions({
				mode: "json",
				commandContextActions: {
					waitForIdle: () => runtime.session.waitForIdle(),
					newSession: async (o) => runtime.newSession(o),
					fork: async (e, o) => ({ cancelled: (await runtime.fork(e, o)).cancelled }),
					navigateTree: async () => ({ cancelled: true }),
					switchSession: async (p, o) => runtime.switchSession(p, o),
					reload: async () => runtime.session.reload(),
				},
				onError: () => {},
			});
		};
		runtime.setRebindSession(bind);
		await bind();
		counts.push(process.listenerCount("exit"));

		for (let i = 1; i <= 5; i++) {
			await runtime.newSession();
			counts.push(process.listenerCount("exit"));
		}

		await runtime.dispose();
		runtime = null;
		const afterDispose = process.listenerCount("exit");

		assert.equal(counts[0], before + 2, "Initial load attaches 2 exit listeners (async-runtime + async-subagent)");
		for (let i = 1; i < counts.length; i++) {
			assert.equal(counts[i], counts[0], `Reset #${i} must not leak process.on('exit') listeners (counts=${JSON.stringify(counts)})`);
		}
		assert.equal(afterDispose, before, "dispose() must detach both exit listeners back to baseline");

		return { passed: true, before, countsAcrossSixGens: counts, afterDispose };
	} finally {
		if (runtime) await runtime.dispose();
		for (const [k, v] of Object.entries(prevEnv)) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
		await server.close();
	}
}

async function main() {
	const evidenceOut = process.env.PI_DIRECTOR_EVIDENCE_OUT || "";
	const rootDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-director-357-"));
	const startedAt = new Date().toISOString();
	const results = {};
	const suites = [
		["test1_full_lifecycle_bg_subagent_compaction_two_resets", test1_fullLifecycleBgSubagentCompactionTwoResets],
		["test2_manual_cancel_resumes_old_session", test2_manualCancelResumesOldSession],
		["test3_queued_steer_and_followup_drain_before_reset", test3_queuedSteerAndFollowUpDrainBeforeReset],
		["test4_compaction_honors_settings_and_no_wasted_compaction", test4_compactionHonorsSettingsAndNoWastedCompaction],
		["test5_error_stop_sigterm_and_commit_failclosed", test5_errorStopSigtermAndCommitFailClosed],
		["test6_zero_exit_listener_leak_across_five_resets", test6_zeroExitListenerLeakAcrossFiveResets],
	];

	let allPassed = true;
	try {
		for (const [name, fn] of suites) {
			const t0 = Date.now();
			try {
				const detail = await fn(rootDir);
				results[name] = { ...detail, elapsedMs: Date.now() - t0 };
				console.log(`[PASS] ${name} (${results[name].elapsedMs}ms)`);
			} catch (err) {
				allPassed = false;
				results[name] = {
					passed: false,
					elapsedMs: Date.now() - t0,
					error: err instanceof Error ? err.stack || err.message : String(err),
				};
				console.error(`[FAIL] ${name}:`, err);
			}
		}
	} finally {
		fs.rmSync(rootDir, { recursive: true, force: true });
	}

	const report = {
		startedAt,
		finishedAt: new Date().toISOString(),
		nodeVersion: process.version,
		piVersion: "1.8.0",
		directorPath: DIRECTOR_MJS,
		allPassed,
		results,
	};
	if (evidenceOut) {
		fs.mkdirSync(path.dirname(evidenceOut), { recursive: true });
		fs.writeFileSync(evidenceOut, JSON.stringify(report, null, 2) + "\n", "utf-8");
	}
	if (!allPassed) {
		process.exitCode = 1;
	}
}

await main();
