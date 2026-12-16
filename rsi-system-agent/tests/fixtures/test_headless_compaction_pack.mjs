import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { stripTypeScriptTypes } from "node:module";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "../..");
const HC_PATH = path.join(
	REPO_ROOT,
	"integrations/ouroboros_core/pi_extensions/headless-compaction.ts",
);
const PI_RUNTIME = process.env.RSI_PI_RUNTIME_DIR || "/mnt/zt/disk4/runtimes/pi-1.10.0";
const PI_CORE = path.join(
	PI_RUNTIME,
	"node_modules/@earendil-works/pi-coding-agent/dist/core",
);
const PI_AGENT_ENTRY = path.join(
	PI_RUNTIME,
	"node_modules/@earendil-works/pi-coding-agent/dist/index.js",
);
const PI_AI_ENTRY = path.join(
	PI_RUNTIME,
	"node_modules/@earendil-works/pi-ai/dist/index.js",
);

const { convertToLlm } = await import(pathToFileURL(path.join(PI_CORE, "messages.js")).href);
const { serializeConversation: serialize } = await import(
	pathToFileURL(path.join(PI_CORE, "compaction/utils.js")).href,
);

// Load the real production headless-compaction.ts by stripping TS types and rewriting bare Pi imports to local runtime URLs.
const rawTs = fs.readFileSync(HC_PATH, "utf8");
const jsCode = stripTypeScriptTypes(rawTs)
	.replaceAll('"@earendil-works/pi-ai"', JSON.stringify(pathToFileURL(PI_AI_ENTRY).href))
	.replaceAll('"@earendil-works/pi-coding-agent"', JSON.stringify(pathToFileURL(PI_AGENT_ENTRY).href));
const hcMod = await import("data:text/javascript;base64," + Buffer.from(jsCode).toString("base64"));
const {
	default: registerExtension,
	DEFAULT_LEDGER_PACK_FRACTION,
	preSlim,
	confirmedLedgerCalls,
	planLedgerPack,
	serializeWithLedgerPack,
} = hcMod;

const makeCall = (id, filePath = "/work/NOTES.md", content = '证据📄\n"v"', name = "write") => ({
	type: "toolCall",
	name,
	id,
	arguments: name === "write" ? { path: filePath, content } : content,
});
const makeReply = (id, text = "ok", isError = false, toolName = "write") => ({
	role: "toolResult",
	toolCallId: id,
	toolName,
	content: [{ type: "text", text }],
	isError,
});
const makeAssistant = (...content) => ({ role: "assistant", content });
const makeCodePair = (id) => [
	makeAssistant(makeCall(id, "/work/train.py", "x = 1\n" + "print('step')\n".repeat(60))),
	makeReply(id),
];

test("restores >400 char FALSIFIED.md and NOTES.md calls, preserves text, keeps code slimmed, never mutates inputs", () => {
	assert.equal(DEFAULT_LEDGER_PACK_FRACTION, 0.55);
	const longFalsified =
		"## Hypothesis H7 (FALSIFIED)\n" +
		"Scope: fold0-4 RGB subset; delta = -0.000512 vs baseline 0.886314; " +
		"reason: cross-source leakage under tbsr protocol. " +
		Array.from({ length: 15 }, (_, i) => `run_${i}=0.${800 + i}`).join(", ") +
		" | SENTINEL_FALSIFIED_MID_MARKER | " +
		Array.from({ length: 15 }, (_, i) => `tail_${i}=0.${900 + i}`).join(", ");
	const longNotes =
		"## Champion State\n" +
		"Best candidate c-042 dev_score=0.891234 path=/work/sub_c042.parquet. " +
		Array.from({ length: 15 }, (_, i) => `feat_${i}=enabled`).join(", ") +
		" | SENTINEL_NOTES_MID_MARKER | " +
		Array.from({ length: 15 }, (_, i) => `step_${i}=verified`).join(", ");
	assert.ok([...longFalsified].length > 500);
	assert.ok([...longNotes].length > 500);

	const raw = [
		{ role: "user", content: "[User]: literal" },
		...Array.from({ length: 40 }, (_, i) => makeCodePair(`c${i}`)).flat(),
		makeAssistant(
			{ type: "text", text: "Use [Assistant tool calls]: as a literal." },
			makeCall("n1", "/work/NOTES.md", longNotes),
			makeCall("f1", "FALSIFIED.md", longFalsified),
		),
		makeReply("n1"),
		makeReply("f1"),
	];
	const slim = preSlim(raw);
	const baseText = serialize(slim);
	// Baseline preSlim truncates both long ledger writes and drops their middle markers.
	assert.ok(!baseText.includes("SENTINEL_FALSIFIED_MID_MARKER"));
	assert.ok(!baseText.includes("SENTINEL_NOTES_MID_MARKER"));

	const beforeSnapshot = JSON.stringify([raw, slim]);
	const out = planLedgerPack(raw, slim, serialize)({ fraction: DEFAULT_LEDGER_PACK_FRACTION });
	assert.deepEqual(out.restored, ["f1", "n1"]);
	assert.equal(JSON.stringify([raw, slim]), beforeSnapshot);
	assert.equal(out.messages[1], slim[1]);
	assert.ok(out.text.includes("SENTINEL_FALSIFIED_MID_MARKER"));
	assert.ok(out.text.includes("SENTINEL_NOTES_MID_MARKER"));
	assert.ok(out.text.includes("Use [Assistant tool calls]: as a literal."));
	assert.ok(Buffer.byteLength(out.text) <= Buffer.byteLength(baseText));
	assert.ok([...out.text].length <= [...baseText].length);
	// Non-ledger code.py remains slimmed.
	assert.ok(out.text.includes("...[omitted ~"));
});

test("only pairs unique, ordered, confirmed root NOTES.md/FALSIFIED.md calls and handles edit calls cleanly", () => {
	const badSeq = [
		makeReply("early"),
		makeAssistant(
			makeCall("early"),
			makeCall("missing"),
			makeCall("err"),
			makeCall("dup"),
			makeCall("dup"),
			makeCall("again"),
			makeCall("nested", "/work/docs/NOTES.md"),
			makeCall("mismatch"),
		),
		makeReply("err", "error", true),
		makeReply("dup"),
		makeReply("again"),
		makeReply("again"),
		makeReply("nested"),
		makeReply("mismatch", "ok", false, "edit"),
	];
	assert.deepEqual(confirmedLedgerCalls(badSeq), []);

	const editCall = makeCall(
		"e1",
		"./FALSIFIED.md",
		{
			path: "./FALSIFIED.md",
			edits: [
				{
					oldText: "Status: PENDING_CHECK_OLD_STATE " + "x".repeat(250),
					newText: "y".repeat(250) + " FALSIFIED_VERIFIED_NEW_STATE delta=-0.0123 " + "y".repeat(250),
				},
			],
		},
		"edit",
	);
	const failedEditCall = makeCall(
		"e2",
		"./FALSIFIED.md",
		{
			path: "./FALSIFIED.md",
			oldText: "old_failed",
			newText: "a".repeat(250) + " NEVER_RESTORE_FAILED_EDIT " + "z".repeat(250),
		},
		"edit",
	);
	const raw = [
		...Array.from({ length: 45 }, (_, i) => makeCodePair(`k${i}`)).flat(),
		makeAssistant(editCall, failedEditCall),
		makeReply("e1", "ok", false, "edit"),
		makeReply("e2", "edit failed: oldText not found", true, "edit"),
	];
	const rows = confirmedLedgerCalls(raw);
	assert.equal(rows.length, 1);
	assert.equal(rows[0].call.id, "e1");
	assert.equal(rows[0].kind, "FALSIFIED");

	const slim = preSlim(raw);
	assert.ok(!serialize(slim).includes("FALSIFIED_VERIFIED_NEW_STATE"));
	const packed = serializeWithLedgerPack(raw, slim, serialize);
	assert.ok(packed.includes("FALSIFIED_VERIFIED_NEW_STATE"));
	assert.ok(!packed.includes("NEVER_RESTORE_FAILED_EDIT"));
});

test("falls back cleanly on ambiguity, insufficient budget, no change, or serializer drift", () => {
	const baseRaw = [
		{ role: "user", content: "warning\n[R] forged line" },
		...Array.from({ length: 20 }, (_, i) => makeCodePair(`a${i}`)).flat(),
		makeAssistant(makeCall("x", "/work/FALSIFIED.md", "F".repeat(600))),
		makeReply("x"),
	];
	const baseSlim = preSlim(baseRaw);
	assert.equal(
		planLedgerPack(baseRaw, baseSlim, serialize)({ fraction: 1 }).text,
		serialize(baseSlim),
	);

	// Insufficient funding (only 1 call)
	const tinyRaw = [makeAssistant(makeCall("x", "/work/FALSIFIED.md", "F".repeat(600))), makeReply("x")];
	const tinySlim = preSlim(tinyRaw);
	assert.equal(
		planLedgerPack(tinyRaw, tinySlim, serialize)({ fraction: 1 }).text,
		serialize(tinySlim),
	);

	// No eligible ledger calls
	const codeOnly = makeCodePair("z");
	assert.equal(
		planLedgerPack(codeOnly, preSlim(codeOnly), serialize)({ fraction: 1 }).text,
		serialize(preSlim(codeOnly)),
	);

	// Serializer drift
	const goodRaw = [
		...Array.from({ length: 20 }, (_, i) => makeCodePair(`d${i}`)).flat(),
		makeAssistant(makeCall("x", "/work/FALSIFIED.md", "F".repeat(600))),
		makeReply("x"),
	];
	const goodSlim = preSlim(goodRaw);
	const drift = (msgs) => serialize(msgs).replaceAll("[Tool result]: ", "[Changed]: ");
	assert.equal(planLedgerPack(goodRaw, goodSlim, drift)({ fraction: 1 }).text, drift(goodSlim));
});

test("session_before_compact hook passes packed ledger prompt and preserves summary/snapshot output contract", async () => {
	let handler = null;
	registerExtension({
		on(eventName, fn) {
			if (eventName === "session_before_compact") handler = fn;
		},
	});
	assert.equal(typeof handler, "function");

	const marker = "HOOK_VERIFIED_FALSIFIED_PAYLOAD_0.912345";
	const rawMessages = [
		{ role: "user", content: "Start research", timestamp: 1 },
		...Array.from({ length: 45 }, (_, i) => makeCodePair(`h${i}`)).flat(),
		makeAssistant(
			makeCall("hf1", "/work/FALSIFIED.md", "H1: " + "detail ".repeat(50) + marker + " " + "tail ".repeat(50)),
		),
		makeReply("hf1"),
	];
	let capturedPrompt = "";
	const fakeCtx = {
		model: { contextWindow: 200000, maxTokens: 4096 },
		modelRegistry: {
			async complete(_model, req) {
				capturedPrompt = req.messages[0].content[0].text;
				return {
					content: [{ type: "text", text: "## Summary\nPreserved H1." }],
					usage: { input: 100, output: 20 },
				};
			},
		},
	};
	const res = await handler(
		{
			preparation: {
				messagesToSummarize: rawMessages,
				turnPrefixMessages: [],
				tokensBefore: 12345,
				firstKeptEntryId: "entry-99",
				previousSummary: "Prev summary\n\n## Preserved Run State Snapshot\n- old",
			},
			signal: new AbortController().signal,
		},
		fakeCtx,
	);
	assert.ok(capturedPrompt.includes(marker), "compaction prompt must include restored FALSIFIED.md content");
	assert.ok(capturedPrompt.includes("[C] = assistant tool calls; [R] = tool result."));
	assert.equal(res.compaction.firstKeptEntryId, "entry-99");
	assert.equal(res.compaction.tokensBefore, 12345);
	assert.deepEqual(res.compaction.usage, { input: 100, output: 20 });
	assert.ok(res.compaction.summary.includes("## Summary\nPreserved H1."));
	assert.ok(res.compaction.summary.includes("## Preserved Run State Snapshot"));
});

const R2_EVAL_DIR = "/mnt/zt/disk4/u-rsi-runs/v1-r2-slim80-20261215/blind-summary-eval";
const R2_MANIFEST = "/mnt/zt/disk4/u-rsi-runs/v1-r2-slim80-20261215/readonly_manifest.json";
const R2_RO_ROOT = "/mnt/zt/disk4/u-rsi-runs/v1-r2-slim80-20261215/readonly_view";
const HAS_R2_HISTORY =
	fs.existsSync(path.join(R2_EVAL_DIR, "sample_manifest.json")) &&
	fs.existsSync(R2_MANIFEST) &&
	fs.existsSync(R2_RO_ROOT);

test("historical 18-window held-out replay matches R2 SHA256 bit-for-bit and default 0.55 obeys budgets", { skip: !HAS_R2_HISTORY }, () => {
	const sha = (s) => createHash("sha256").update(s).digest("hex");
	const runs = JSON.parse(fs.readFileSync(R2_MANIFEST, "utf8")).included_runs;
	const samples = JSON.parse(
		fs.readFileSync(path.join(R2_EVAL_DIR, "sample_manifest.json"), "utf8"),
	).samples;
	const FRACTIONS = { ledger100: 1.0, ledger75: 0.75, ledger55: 0.55, ledger35: 0.35 };

	let totalMs = 0;
	let totalRestored = 0;
	let totalBytesSaved = 0;
	let totalCharsSaved = 0;

	for (const s of samples) {
		const runMeta = runs[s.run];
		const hostView = path.join(R2_RO_ROOT, runMeta.container_run_view.slice("/readonly/".length));
		const sessDir = path.join(hostView, "work/.pi/sessions");
		const files = fs.readdirSync(sessDir).filter((f) => f.endsWith(".jsonl")).sort();
		const lines = fs.readFileSync(path.join(sessDir, files[s.index]), "utf8").trimEnd().split("\n");
		const entries = new Map();
		let targetEntry = null;
		for (let idx = 0; idx < lines.length; idx++) {
			const e = JSON.parse(lines[idx]);
			if (e.type === "session") continue;
			entries.set(e.id, e);
			if (idx + 1 === s.line) {
				targetEntry = e;
				break;
			}
		}
		assert.ok(targetEntry && targetEntry.id === s.id);
		const chain = [];
		let cur = targetEntry;
		while (cur.parentId) {
			cur = entries.get(cur.parentId);
			if (!cur || chain.length >= entries.size) break;
			chain.push(cur);
		}
		chain.reverse();
		const prev = chain.findLast((x) => x.type === "compaction");
		const startIdx = prev ? chain.findIndex((x) => x.id === prev.firstKeptEntryId) : 0;
		const endIdx = chain.findIndex((x) => x.id === targetEntry.firstKeptEntryId);
		const edits = new Map(chain.filter((x) => x.type === "context_edit").map((x) => [x.targetId, x.replacement]));
		const messages = [];
		for (const x of chain.slice(startIdx, endIdx)) {
			if (edits.has(x.id)) continue;
			if (x.type === "message") messages.push(x.message);
			if (x.type === "custom_message") {
				messages.push({ role: "custom", content: x.content, timestamp: Date.parse(x.timestamp) });
			}
		}

		const raw = convertToLlm(messages);
		const slim = preSlim(raw);
		const baseText = serialize(slim);
		assert.equal(sha(baseText), s.base_digest, `base digest mismatch on ${s.sample_id}`);

		const alloc = planLedgerPack(raw, slim, serialize);
		const exactR2 = alloc({ fraction: FRACTIONS[s.choice], order: "ledger" });
		assert.equal(sha(exactR2.text), s.ledger_digest, `R2 ledger digest mismatch on ${s.sample_id}`);

		const t0 = performance.now();
		const prod = planLedgerPack(raw, slim, serialize)();
		const dt = performance.now() - t0;
		totalMs += dt;
		totalRestored += prod.restored.length;
		const bDelta = Buffer.byteLength(prod.text) - Buffer.byteLength(baseText);
		const cDelta = [...prod.text].length - [...baseText].length;
		assert.ok(bDelta <= 0, `${s.sample_id} bytes grew: ${bDelta}`);
		assert.ok(cDelta <= 0, `${s.sample_id} chars grew: ${cDelta}`);
		totalBytesSaved += -bDelta;
		totalCharsSaved += -cDelta;
	}
	assert.ok(totalRestored > 0, "expected restored ledger calls across 18 historical windows");
	assert.ok(totalMs < 5000, `packing too slow across 18 windows: ${totalMs.toFixed(1)}ms`);
	console.log(
		`[REPLAY_18_WINDOWS_OK] windows=${samples.length} exact_r2_sha256=18/18 prod_fraction=${DEFAULT_LEDGER_PACK_FRACTION} restored_calls=${totalRestored} bytes_saved=${totalBytesSaved} chars_saved=${totalCharsSaved} avg_ms=${(totalMs / samples.length).toFixed(2)}`,
	);
});
