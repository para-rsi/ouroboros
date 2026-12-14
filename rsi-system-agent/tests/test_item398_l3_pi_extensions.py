"""Item #398: Real Node/Pi 1.8.0 runtime tests for L3 Pi extensions & executor `find` fix."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest

from integrations.gen2_thin.executor import (
    ASYNC_RUNTIME_EXTENSION,
    ASYNC_SUBAGENT_EXTENSION,
    HEADLESS_COMPACTION_EXTENSION,
    OUTPUT_TRUNCATION_EXTENSION,
    Pi,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NODE_24 = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
PI_ROOT = Path("/mnt/zt/disk4/runtimes/pi-1.8.0")
HAS_PI_JITI = NODE_24.is_file() and (PI_ROOT / "node_modules/jiti").is_dir()


def _jiti_bootstrap_js() -> str:
    return f"""
const {{ createJiti }} = require({json.dumps(str(PI_ROOT / "node_modules/jiti"))});
const jiti = createJiti({json.dumps(str(PI_ROOT / "package.json"))}, {{
  interopDefault: true,
  alias: {{
    "@earendil-works/pi-coding-agent": {json.dumps(str(PI_ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/index.js"))},
    "@earendil-works/pi-ai": {json.dumps(str(PI_ROOT / "node_modules/@earendil-works/pi-ai/dist/index.js"))},
    "typebox": {json.dumps(str(PI_ROOT / "node_modules/typebox/build/index.mjs"))},
  }},
}});
"""


# ---------------------------------------------------------------------------
# 1. Patch #1: output-truncation.ts tiered budgets, traceback tail, spill, dedup
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_output_truncation_tiered_budgets_traceback_tail_spill_and_read_dedup(tmp_path: Path) -> None:
    logs_dir = tmp_path / "tool-logs"
    logs_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sample_file = work_dir / "metrics.py"
    sample_file.write_text("# header\n" + ("val = 1234567890\n" * 80), encoding="utf-8")

    driver = tmp_path / "trunc_driver.cjs"
    driver.write_text(
        f"""
const fs = require("node:fs");
const path = require("node:path");
{_jiti_bootstrap_js()}

(async () => {{
  const mod = await jiti.import({json.dumps(str(OUTPUT_TRUNCATION_EXTENSION))});
  const fn = mod.default || mod;
  const handlers = new Map();
  const api = {{
    on: (ev, cb) => {{
      if (!handlers.has(ev)) handlers.set(ev, []);
      handlers.get(ev).push(cb);
    }},
  }};
  fn(api);
  const emit = async (ev, payload, ctx) => {{
    let out;
    for (const cb of handlers.get(ev) || []) {{
      out = await cb(payload, ctx);
    }}
    return out;
  }};
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};

  // A. bash 10KB (>8KB) normal -> truncated + 100% spilled
  const bashNormal = "HEAD_MARK\\n" + "x".repeat(10000) + "\\nTAIL_MARK";
  const bashNormalRes = await emit("tool_result", {{
    toolName: "bash",
    input: {{ command: "echo big" }},
    content: [{{ type: "text", text: bashNormal }}],
    isError: false,
  }}, ctx);
  const bashNormalText = bashNormalRes.content[0].text;
  const spillMatch = bashNormalText.match(/Full output saved to: ([^\\]]+)/);
  const spillExists = Boolean(spillMatch && fs.existsSync(spillMatch[1]));
  const spillMatchesFull = spillExists && fs.readFileSync(spillMatch[1], "utf-8") === bashNormal;

  // A2. grep >160 lines (<8KB) & bg_status >8KB -> truncated
  const grep200Lines = Array.from({{ length: 200 }}, (_, i) => `match.py:${{i + 1}}: hit`).join("\\n");
  const grepRes = await emit("tool_result", {{
    toolName: "grep",
    input: {{ pattern: "hit" }},
    content: [{{ type: "text", text: grep200Lines }}],
    isError: false,
  }}, ctx);
  const bgBig = "BG_HEAD\\n" + "b".repeat(9000) + "\\nBG_TAIL";
  const bgRes = await emit("tool_result", {{
    toolName: "bg_status",
    input: {{ job_id: "bg-1" }},
    content: [{{ type: "text", text: bgBig }}],
    isError: false,
  }}, ctx);

  // B. bash with Traceback near tail (5.2KB traceback after 10KB noise) -> tail expands to 6KB preserving full traceback
  const tracebackBody = "Traceback (most recent call last):\\n" + "  File \\"train.py\\", line 42, in run\\n" + "z".repeat(4900) + "\\nValueError: boom_sentinel_end";
  const bashErr = "START_NOISE\\n" + "n".repeat(10000) + "\\n" + tracebackBody;
  const bashErrRes = await emit("tool_result", {{
    toolName: "bash",
    input: {{ command: "python train.py" }},
    content: [{{ type: "text", text: bashErr }}],
    isError: true,
  }}, ctx);
  const bashErrText = bashErrRes.content[0].text;

  // C. read 10KB (<12KB) -> NOT truncated (proves read has 12KB vs bash 8KB)
  const read10k = "R".repeat(10000);
  const read10kRes = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "nonexistent-synthetic.txt" }},
    content: [{{ type: "text", text: read10k }}],
    isError: false,
  }}, ctx);

  // D. read 15KB (>12KB) -> truncated
  const read15k = "READ_HEAD\\n" + "R".repeat(15000) + "\\nREAD_TAIL";
  const read15kRes = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "nonexistent-synthetic-15k.txt" }},
    content: [{{ type: "text", text: read15k }}],
    isError: false,
  }}, ctx);

  // E. read dedup: exact (path, offset, limit) + unchanged mtime/size -> compact ~180B pointer
  const realContent = fs.readFileSync({json.dumps(str(sample_file))}, "utf-8");
  const r1 = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 1, limit: 80 }},
    content: [{{ type: "text", text: realContent }}],
    isError: false,
  }}, ctx);
  const r2Dup = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 1, limit: 80 }},
    content: [{{ type: "text", text: realContent }}],
    isError: false,
  }}, ctx);
  // Different offset must NOT dedup
  const r3DiffOffset = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 10, limit: 80 }},
    content: [{{ type: "text", text: realContent }}],
    isError: false,
  }}, ctx);

  // F. File change invalidates dedup
  const updatedContent = realContent + "\\n# mutated line\\n";
  fs.writeFileSync({json.dumps(str(sample_file))}, updatedContent, "utf-8");
  const r4AfterMutate = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 1, limit: 80 }},
    content: [{{ type: "text", text: updatedContent }}],
    isError: false,
  }}, ctx);
  // Repeat read after mutation deduplicates again
  const r5DupAgain = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 1, limit: 80 }},
    content: [{{ type: "text", text: updatedContent }}],
    isError: false,
  }}, ctx);

  // G. Compaction invalidates dedup cache
  await emit("session_compact", {{ type: "session_compact" }}, ctx);
  const r6AfterCompact = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "metrics.py", offset: 1, limit: 80 }},
    content: [{{ type: "text", text: updatedContent }}],
    isError: false,
  }}, ctx);

  console.log(JSON.stringify({{
    bashNormalTruncated: Boolean(bashNormalRes),
    bashNormalBytes: Buffer.byteLength(bashNormalText, "utf-8"),
    grepLinesTruncated: Boolean(grepRes),
    bgStatusTruncated: Boolean(bgRes),
    spillExists,
    spillMatchesFull,
    bashErrHasTracebackStart: bashErrText.includes("Traceback (most recent call last):"),
    bashErrHasSentinelEnd: bashErrText.includes("ValueError: boom_sentinel_end"),
    bashErrTailBiggerThanNormal: Buffer.byteLength(bashErrText, "utf-8") > Buffer.byteLength(bashNormalText, "utf-8"),
    read10kUntruncated: read10kRes === undefined,
    read15kTruncated: Boolean(read15kRes),
    r1PassThrough: r1 === undefined,
    r2DupText: r2Dup?.content?.[0]?.text || null,
    r2DupBytes: r2Dup ? Buffer.byteLength(r2Dup.content[0].text, "utf-8") : 0,
    r3DiffOffsetPassThrough: r3DiffOffset === undefined,
    r4AfterMutatePassThrough: r4AfterMutate === undefined,
    r5DupAgainHit: Boolean(r5DupAgain),
    r6AfterCompactPassThrough: r6AfterCompact === undefined,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {**os.environ, "GEN2_TOOL_LOGS_DIR": str(logs_dir)}
    res = subprocess.run([str(NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(res.stdout)

    assert out["bashNormalTruncated"] is True
    assert out["bashNormalBytes"] < 8 * 1024
    assert out["grepLinesTruncated"] is True
    assert out["bgStatusTruncated"] is True
    assert out["spillExists"] is True and out["spillMatchesFull"] is True
    assert out["bashErrHasTracebackStart"] is True
    assert out["bashErrHasSentinelEnd"] is True
    assert out["bashErrTailBiggerThanNormal"] is True
    assert out["read10kUntruncated"] is True
    assert out["read15kTruncated"] is True
    assert out["r1PassThrough"] is True
    assert out["r2DupText"] is not None and "Duplicate read skipped" in out["r2DupText"]
    assert 60 <= out["r2DupBytes"] <= 260
    assert out["r3DiffOffsetPassThrough"] is True
    assert out["r4AfterMutatePassThrough"] is True
    assert out["r5DupAgainHit"] is True
    assert out["r6AfterCompactPassThrough"] is True


# ---------------------------------------------------------------------------
# 2. Patch #1b + #2: async-subagent.ts extension attach, status summary,
#    stale errorMessage clear, transient auto-resume <=2, permanent 0-retry
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_async_subagent_truncation_attach_status_summary_false_fail_and_auto_resume(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    (agent_dir / "agents").mkdir(parents=True)
    (agent_dir / "agents" / "sol-worker.md").write_text(
        "---\nname: sol-worker\ndescription: worker\nmodel: sol-model\n---\nWork.\n",
        encoding="utf-8",
    )
    (agent_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "gen2": {
                        "baseUrl": "http://127.0.0.1:1/v1",
                        "apiKey": "k",
                        "models": [{"id": "sol-model", "api": "openai-responses"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    subagents_dir = tmp_path / "subagents"
    subagents_dir.mkdir()
    scenario_file = tmp_path / "scenario.txt"
    argv_log = tmp_path / "argv.jsonl"
    attempt_counter = tmp_path / "attempt.txt"

    fake_pi = tmp_path / "fake_pi.cjs"
    fake_pi.write_text(
        f"""
const fs = require("node:fs");
const scenario = fs.readFileSync({json.dumps(str(scenario_file))}, "utf-8").trim();
const argv = process.argv.slice(2);
const sessionIdx = argv.indexOf("--session");
const sessionPath = sessionIdx >= 0 ? argv[sessionIdx + 1] : null;
const attempt = Number(fs.existsSync({json.dumps(str(attempt_counter))}) ? fs.readFileSync({json.dumps(str(attempt_counter))}, "utf-8") : "0") + 1;
fs.writeFileSync({json.dumps(str(attempt_counter))}, String(attempt), "utf-8");
fs.appendFileSync({json.dumps(str(argv_log))}, JSON.stringify({{ scenario, attempt, argv }}) + "\\n");

if (sessionPath) {{
  fs.appendFileSync(sessionPath, JSON.stringify({{ type: "session", attempt }}) + "\\n");
}}

if (scenario === "recovered_false_fail") {{
  // Emit a huge encrypted thinkingSignature + transient error turn, then recover cleanly and exit 0
  const hugeSig = "SIG_SECRET_BLOB_" + "A".repeat(22000);
  console.log(JSON.stringify({{
    type: "message_end",
    timestamp: 1765700000000,
    message: {{
      role: "assistant",
      stopReason: "error",
      errorMessage: "Response API in-stream error: upstream hiccup",
      content: [
        {{ type: "thinking", thinking: "secret reasoning", thinkingSignature: hugeSig }},
        {{ type: "text", text: "partial attempt before retry" }},
      ],
    }},
  }}));
  console.log(JSON.stringify({{
    type: "tool_execution_start",
    timestamp: 1765700001000,
    toolName: "bash",
  }}));
  console.log(JSON.stringify({{
    type: "message_end",
    timestamp: 1765700002000,
    message: {{
      role: "assistant",
      stopReason: "stop",
      content: [
        {{ type: "thinking", thinking: "final thought", thinkingSignature: hugeSig }},
        {{ type: "text", text: "All checks passed cleanly." }},
      ],
    }},
  }}));
  process.exit(0);
}} else if (scenario === "transient_then_ok") {{
  if (attempt === 1) {{
    console.log(JSON.stringify({{
      type: "message_end",
      message: {{
        role: "assistant",
        stopReason: "error",
        errorMessage: "litellm.APIError: Response API in-stream error",
        content: [],
      }},
    }}));
    process.exit(1);
  }} else {{
    console.log(JSON.stringify({{
      type: "message_end",
      message: {{
        role: "assistant",
        stopReason: "stop",
        content: [{{ type: "text", text: "Resumed from checkpoint and completed!" }}],
      }},
    }}));
    process.exit(0);
  }}
}} else if (scenario === "transient_always_fail") {{
  console.error("UND_ERR_SOCKET: Connection closed by upstream");
  process.exit(1);
}} else if (scenario === "permanent_budget_exhausted") {{
  console.error("HTTP 429 budget_exhausted: USD cap reached (in-stream error noise)");
  process.exit(1);
}} else if (scenario === "permanent_alt_cap") {{
  console.error("HTTP 429 alt_worker_call_cap_reached: hard cap");
  process.exit(1);
}} else if (scenario === "permanent_policy_rejected") {{
  console.error("HTTP 400 policy_rejected: content blocked");
  process.exit(1);
}} else {{
  process.exit(0);
}}
""",
        encoding="utf-8",
    )
    mock_pi_bin = tmp_path / "mock-pi"
    mock_pi_bin.write_text(f'#!/bin/sh\nexec {shlex.join([str(NODE_24), str(fake_pi)])} "$@"\n', encoding="utf-8")
    mock_pi_bin.chmod(0o700)

    driver = tmp_path / "sub_driver.cjs"
    driver.write_text(
        f"""
const fs = require("node:fs");
{_jiti_bootstrap_js()}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitTerminal(statusTool, jobId, ctx, maxMs = 6000) {{
  const deadline = Date.now() + maxMs;
  while (Date.now() < deadline) {{
    const res = await statusTool.execute("s", {{ job_id: jobId }}, null, null, ctx);
    const d = res.details;
    if (!d.slot_held && d.status !== "running" && !d.terminating) return d;
    await sleep(25);
  }}
  throw new Error("Timed out waiting for job " + jobId);
}}

(async () => {{
  const mod = await jiti.import({json.dumps(str(ASYNC_SUBAGENT_EXTENSION))});
  const fn = mod.default || mod;
  const tools = {{}};
  const messages = [];
  const api = {{
    registerTool: (t) => {{ tools[t.name] = t; }},
    on: () => {{}},
    events: {{ on: () => {{}}, emit: () => {{}} }},
    sendMessage: (m) => {{ messages.push(m); }},
  }};
  fn(api);
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};
  const setScenario = (s) => {{
    fs.writeFileSync({json.dumps(str(scenario_file))}, s, "utf-8");
    fs.writeFileSync({json.dumps(str(attempt_counter))}, "0", "utf-8");
  }};

  // Case 1: Stale errorMessage cleared on subsequent stopReason="stop" -> completed + compact status log without thinkingSignature
  setScenario("recovered_false_fail");
  const r1 = await tools.subagent_start.execute("c1", {{ agent: "sol-worker", task: "t1" }}, null, null, ctx);
  const d1 = await waitTerminal(tools.subagent_status, r1.details.job_id, ctx);
  const full1 = await tools.subagent_status.execute("c1f", {{ job_id: r1.details.job_id, full: true, tail_lines: 20 }}, null, null, ctx);
  const recentLogs1 = full1.details.recent_log_lines || [];
  const recentLogsBytes1 = Buffer.byteLength(JSON.stringify(recentLogs1), "utf-8");

  // Case 2: Transient stream error -> auto-resume via --session and succeed on attempt 2
  setScenario("transient_then_ok");
  const r2 = await tools.subagent_start.execute("c2", {{ agent: "sol-worker", task: "t2" }}, null, null, ctx);
  const d2 = await waitTerminal(tools.subagent_status, r2.details.job_id, ctx);
  const full2 = await tools.subagent_status.execute("c2f", {{ job_id: r2.details.job_id, full: true }}, null, null, ctx);

  // Case 3: Persistent transient error -> max 2 auto-resumes (3 total spawns), then failed
  setScenario("transient_always_fail");
  const r3 = await tools.subagent_start.execute("c3", {{ agent: "sol-worker", task: "t3" }}, null, null, ctx);
  const d3 = await waitTerminal(tools.subagent_status, r3.details.job_id, ctx);
  const full3 = await tools.subagent_status.execute("c3f", {{ job_id: r3.details.job_id, full: true }}, null, null, ctx);

  // Case 4: Permanent errors -> strictly 0 auto-resumes (1 spawn each)
  setScenario("permanent_budget_exhausted");
  const r4 = await tools.subagent_start.execute("c4", {{ agent: "sol-worker", task: "t4" }}, null, null, ctx);
  const d4 = await waitTerminal(tools.subagent_status, r4.details.job_id, ctx);

  setScenario("permanent_alt_cap");
  const r5 = await tools.subagent_start.execute("c5", {{ agent: "sol-worker", task: "t5" }}, null, null, ctx);
  const d5 = await waitTerminal(tools.subagent_status, r5.details.job_id, ctx);

  setScenario("permanent_policy_rejected");
  const r6 = await tools.subagent_start.execute("c6", {{ agent: "sol-worker", task: "t6" }}, null, null, ctx);
  const d6 = await waitTerminal(tools.subagent_status, r6.details.job_id, ctx);

  const argvEntries = fs.readFileSync({json.dumps(str(argv_log))}, "utf-8")
    .trim().split("\\n").filter(Boolean).map((l) => JSON.parse(l));

  console.log(JSON.stringify({{
    d1Status: d1.status,
    d1Error: d1.error_message ?? null,
    full1TransientErrors: full1.details.transient_errors,
    recentLogs1,
    recentLogsBytes1,
    d2Status: d2.status,
    d2Round: d2.round,
    full2AutoResumeCount: full2.details.auto_resume_count,
    d3Status: d3.status,
    full3AutoResumeCount: full3.details.auto_resume_count,
    d4Status: d4.status,
    d5Status: d5.status,
    d6Status: d6.status,
    argvEntries,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_SUBAGENTS_DIR": str(subagents_dir),
        "GEN2_PI_CLI_BIN": str(mock_pi_bin),
        "GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS": "30,60",
    }
    res = subprocess.run([str(NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=25)
    out = json.loads(res.stdout)

    # 1. Subagent launch args: keeps --no-extensions, attaches output-truncation.ts, never loads async-subagent/async-runtime
    first_argv = out["argvEntries"][0]["argv"]
    assert "--no-extensions" in first_argv
    ext_idx = first_argv.index("--extension")
    assert first_argv[ext_idx + 1].endswith("output-truncation.ts")
    assert all("async-subagent" not in a and "async-runtime" not in a for a in first_argv)

    # 2. Stale errorMessage cleared -> completed, zero thinkingSignature leak in subagent_status
    assert out["d1Status"] == "completed"
    assert out["d1Error"] is None
    assert out["full1TransientErrors"] == 1
    logs_joined = "\n".join(out["recentLogs1"])
    assert "SIG_SECRET_BLOB" not in logs_joined
    assert "thinkingSignature" not in logs_joined
    assert "All checks passed cleanly." in logs_joined
    assert out["recentLogsBytes1"] <= 1600

    # 3. Transient error auto-resumes via --session and completes
    assert out["d2Status"] == "completed"
    assert out["full2AutoResumeCount"] == 1
    t2_spawns = [e for e in out["argvEntries"] if e["scenario"] == "transient_then_ok"]
    assert len(t2_spawns) == 2
    assert "--session" in t2_spawns[1]["argv"]
    assert t2_spawns[0]["argv"][t2_spawns[0]["argv"].index("--session") + 1] == t2_spawns[1]["argv"][t2_spawns[1]["argv"].index("--session") + 1]

    # 4. Persistent transient error caps auto-resume at <=2 (3 spawns total)
    assert out["d3Status"] == "failed"
    assert out["full3AutoResumeCount"] == 2
    t3_spawns = [e for e in out["argvEntries"] if e["scenario"] == "transient_always_fail"]
    assert len(t3_spawns) == 3

    # 5. Permanent errors strictly 0 auto-resumes (1 spawn each)
    assert out["d4Status"] == "failed"
    assert out["d5Status"] == "failed"
    assert out["d6Status"] == "failed"
    assert len([e for e in out["argvEntries"] if e["scenario"] == "permanent_budget_exhausted"]) == 1
    assert len([e for e in out["argvEntries"] if e["scenario"] == "permanent_alt_cap"]) == 1
    assert len([e for e in out["argvEntries"] if e["scenario"] == "permanent_policy_rejected"]) == 1


# ---------------------------------------------------------------------------
# 3. Patch #3: headless-compaction.ts pre-slimming & 3x consecutive no-snowball
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_headless_compaction_preslim_and_three_consecutive_compactions_no_snowball(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(
        json.dumps({"compaction": {"enabled": True, "reserveTokens": 48000, "keepRecentTokens": 20000}}),
        encoding="utf-8",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "NOTES.md").write_text("OLD_NOTE " * 600 + "\nLATEST_NOTE_MARKER: feat-v9 +0.012\n", encoding="utf-8")
    (work_dir / "FALSIFIED.md").write_text("OLD_FALS " * 500 + "\nLATEST_FALSIFIED_MARKER: drop-lr-schedule\n", encoding="utf-8")

    subagents_dir = tmp_path / "subagents"
    active_job_dir = subagents_dir / "sub-live-01"
    active_job_dir.mkdir(parents=True)
    (active_job_dir / "meta.json").write_text(
        json.dumps({"job_id": "sub-live-01", "agent": "sol-worker", "status": "running", "slot_held": True, "turns": 7, "last_tool": "bash"}),
        encoding="utf-8",
    )

    sock_path = tmp_path / "host.sock"

    driver = tmp_path / "hc_item398_driver.cjs"
    driver.write_text(
        f"""
const fs = require("node:fs");
const net = require("node:net");
{_jiti_bootstrap_js()}

const sockPath = {json.dumps(str(sock_path))};
const scoredEvals = Array.from({{ length: 14 }}, (_, i) => ({{
  id: `eval-${{String(i + 1).padStart(2, "0")}}`,
  state: "scored",
  dev_score: Number((0.70 + i * 0.01).toFixed(4)),
}}));

const server = net.createServer((conn) => {{
  let buf = "";
  conn.on("data", (chunk) => {{
    buf += chunk.toString("utf-8");
    const nl = buf.indexOf("\\n");
    if (nl < 0) return;
    const req = JSON.parse(buf.slice(0, nl));
    if (req.operation === "status") {{
      conn.end(JSON.stringify({{
        remaining_sec: 5400,
        eval_intake_open: true,
        eval_intake_closes_in_sec: 4800,
        dev_champion: {{ id: "eval-14", dev_score: 0.83, state: "scored" }},
      }}) + "\\n");
    }} else if (req.operation === "eval.list") {{
      conn.end(JSON.stringify({{ evals: scoredEvals }}) + "\\n");
    }} else {{
      conn.end(JSON.stringify({{}}) + "\\n");
    }}
  }});
}});

(async () => {{
  await new Promise((resolve) => server.listen(sockPath, resolve));
  try {{
    const mod = await jiti.import({json.dumps(str(HEADLESS_COMPACTION_EXTENSION))});
    const fn = mod.default || mod;
    let handler = null;
    fn({{ on: (ev, cb) => {{ if (ev === "session_before_compact") handler = cb; }} }});

    const promptsSeen = [];
    const hugeToolResult = "TOOL_HEAD_SENTINEL " + "X".repeat(18000) + " TOOL_TAIL_SENTINEL";
    const hugeWriteContent = "WRITE_HEAD_SENTINEL\\n" + "line = 1\\n".repeat(1200) + "WRITE_TAIL_SENTINEL";
    const bigMessages = [
      {{ role: "user", content: "Run experiment round" }},
      {{
        role: "assistant",
        content: [
          {{ type: "text", text: "Writing script and executing." }},
          {{ type: "toolCall", id: "tc1", name: "write", arguments: {{ path: "/work/train.py", content: hugeWriteContent }} }},
          {{ type: "toolCall", id: "tc2", name: "edit", arguments: {{ path: "/work/eval.py", oldText: "OLD_" + "o".repeat(2000), newText: "NEW_" + "n".repeat(2000) }} }},
        ],
      }},
      {{
        role: "toolResult",
        toolCallId: "tc1",
        toolName: "bash",
        content: [{{ type: "text", text: hugeToolResult }}],
        isError: false,
      }},
    ];

    let prevSummary = undefined;
    const summaries = [];
    for (let round = 1; round <= 3; round++) {{
      const ctx = {{
        cwd: {json.dumps(str(work_dir))},
        model: {{ id: "gpt-6.2-astra", contextWindow: 272000, maxTokens: 16384 }},
        modelRegistry: {{
          complete: async (_model, req) => {{
            const promptText = req.messages[0].content[0].text;
            promptsSeen.push(promptText);
            // Simulate a verbose LLM summary (even attempting to echo a snapshot header)
            const body =
              `# Round ${{round}} Summary\\n` +
              `Champion eval-14 (0.83). ` +
              `Details: ` + "S".repeat(7500) +
              `\\n\\n## Preserved Run State Snapshot\\nSTALE_ECHOED_SNAPSHOT_ROUND_${{round}}`;
            return {{
              content: [{{ type: "text", text: body }}],
              usage: {{ input: 100, output: 50, totalTokens: 150 }},
            }};
          }},
        }},
      }};
      const res = await handler({{
        preparation: {{
          firstKeptEntryId: `entry-${{round}}`,
          tokensBefore: 224000,
          messagesToSummarize: bigMessages,
          turnPrefixMessages: [],
          previousSummary: prevSummary,
        }},
        signal: new AbortController().signal,
      }}, ctx);
      prevSummary = res.compaction.summary;
      summaries.push(prevSummary);
    }}

    const countOccurrences = (haystack, needle) => haystack.split(needle).length - 1;
    console.log(JSON.stringify({{
      prompt1Len: promptsSeen[0].length,
      prompt1HasToolHead: promptsSeen[0].includes("TOOL_HEAD_SENTINEL"),
      prompt1HasToolTail: promptsSeen[0].includes("TOOL_TAIL_SENTINEL"),
      prompt1HasWritePath: promptsSeen[0].includes("/work/train.py"),
      prompt1HasEditPath: promptsSeen[0].includes("/work/eval.py"),
      prompt2HasOldSnapshotHeader: promptsSeen[1].includes("## Preserved Run State Snapshot"),
      prompt3HasOldSnapshotHeader: promptsSeen[2].includes("## Preserved Run State Snapshot"),
      summaryLens: summaries.map((s) => Array.from(s).length),
      snapshotCounts: summaries.map((s) => countOccurrences(s, "## Preserved Run State Snapshot")),
      snapshotLens: summaries.map((s) => Array.from(s.slice(s.indexOf("## Preserved Run State Snapshot"))).length),
      finalHasChampion: summaries[2].includes("eval-14 (dev_score=0.83"),
      finalHasRemainingTime: summaries[2].includes("Remaining research time: 5400s"),
      finalHasActiveSubagent: summaries[2].includes("sub-live-01(sol-worker"),
      finalHasEval14: summaries[2].includes("eval-14: dev=0.83"),
      finalOmitsOldEval01: !summaries[2].includes("eval-01: dev=0.7"),
      finalHasNotesMarker: summaries[2].includes("LATEST_NOTE_MARKER"),
      finalHasFalsifiedMarker: summaries[2].includes("LATEST_FALSIFIED_MARKER"),
      finalHasNoStaleEcho: !summaries[2].includes("STALE_ECHOED_SNAPSHOT"),
    }}));
  }} finally {{
    server.close();
  }}
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_WORK_DIR": str(work_dir),
        "GEN2_SUBAGENTS_DIR": str(subagents_dir),
        "GEN2_HOST_SOCK": str(sock_path),
    }
    res = subprocess.run([str(NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(res.stdout)

    # Pre-slimming cut 18KB toolResult + 10KB write args down dramatically
    assert out["prompt1Len"] < 3500
    assert out["prompt1HasToolHead"] is True and out["prompt1HasToolTail"] is True
    assert out["prompt1HasWritePath"] is True and out["prompt1HasEditPath"] is True

    # Previous snapshots stripped before feeding summary model -> zero snowball across 3 compactions
    assert out["prompt2HasOldSnapshotHeader"] is False
    assert out["prompt3HasOldSnapshotHeader"] is False
    assert out["snapshotCounts"] == [1, 1, 1]
    assert all(n <= 8000 for n in out["summaryLens"])
    assert all(n <= 2000 for n in out["snapshotLens"])
    assert out["finalHasChampion"] is True
    assert out["finalHasRemainingTime"] is True
    assert out["finalHasActiveSubagent"] is True
    assert out["finalHasEval14"] is True
    assert out["finalOmitsOldEval01"] is True
    assert out["finalHasNotesMarker"] is True
    assert out["finalHasFalsifiedMarker"] is True
    assert out["finalHasNoStaleEcho"] is True


# ---------------------------------------------------------------------------
# 4. Patch #4: executor.py removes broken built-in `find` tool
# ---------------------------------------------------------------------------


def test_executor_omits_broken_find_tool_in_director_and_subagent_profiles(tmp_path: Path) -> None:
    pi = Pi(
        model="gpt-6.2-astra",
        api="openai-responses",
        context_window=272000,
        max_output_tokens=16384,
        extensions=(
            ASYNC_RUNTIME_EXTENSION,
            OUTPUT_TRUNCATION_EXTENSION,
            HEADLESS_COMPACTION_EXTENSION,
            ASYNC_SUBAGENT_EXTENSION,
        ),
        subagent_model="gpt-6.2-sol",
        alt_worker_model="claude-fable-5-2",
        alt_worker_api="anthropic-messages",
    )

    argv = pi.argv("sess-no-find")
    tools = argv[argv.index("--tools") + 1].split(",")
    assert "find" not in tools
    for required in ("read", "bash", "edit", "write", "grep", "ls"):
        assert required in tools

    pub = tmp_path / "pub"
    pub.mkdir()
    pi.configure(pub, "# Opening\n")

    sol_md = (pub / "agents" / "sol-worker.md").read_text(encoding="utf-8")
    alt_md = (pub / "agents" / "alt-worker.md").read_text(encoding="utf-8")
    assert "tools: read, bash, edit, write, grep, ls" in sol_md
    assert "find" not in sol_md.split("---", 2)[1]
    assert "tools: read, grep, ls" in alt_md
    assert "find" not in alt_md.split("---", 2)[1]


# ---------------------------------------------------------------------------
# 5. Cross-review fixes (3 P1 + 4 P2) regression tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_review_p1_1_2_3_auto_resume_keeps_event_loop_enforces_deadline_and_redacts_truncated_logs(
    tmp_path: Path,
) -> None:
    # P1 #1 static contract: autoResumeTimer must NOT be unref'd
    sub_src = Path(ASYNC_SUBAGENT_EXTENSION).read_text(encoding="utf-8")
    assert "autoResumeTimer.unref(" not in sub_src

    agent_dir = tmp_path / "agent"
    (agent_dir / "agents").mkdir(parents=True)
    (agent_dir / "agents" / "sol-worker.md").write_text(
        "---\nname: sol-worker\ndescription: worker\nmodel: sol-model\n---\nWork.\n",
        encoding="utf-8",
    )
    (agent_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "gen2": {
                        "baseUrl": "http://127.0.0.1:1/v1",
                        "apiKey": "k",
                        "models": [{"id": "sol-model", "api": "openai-responses"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    subagents_dir = tmp_path / "subagents"
    subagents_dir.mkdir()

    # Fake Pi script shared by P1 #1 and P1 #2
    attempt_file = tmp_path / "attempts.txt"
    mode_file = tmp_path / "mode.txt"
    fake_pi = tmp_path / "fake_pi_p1.cjs"
    fake_pi.write_text(
        f"""
const fs = require("node:fs");
const mode = fs.readFileSync({json.dumps(str(mode_file))}, "utf-8").trim();
const argv = process.argv.slice(2);
const sIdx = argv.indexOf("--session");
if (sIdx >= 0) fs.appendFileSync(argv[sIdx + 1], JSON.stringify({{ type: "session" }}) + "\\n");
const n = Number(fs.existsSync({json.dumps(str(attempt_file))}) ? fs.readFileSync({json.dumps(str(attempt_file))}, "utf-8") : "0") + 1;
fs.writeFileSync({json.dumps(str(attempt_file))}, String(n), "utf-8");

if (mode === "keepalive_resume") {{
  if (n === 1) {{
    console.error("Response API in-stream error");
    process.exit(1);
  }}
  console.log(JSON.stringify({{
    type: "message_end",
    message: {{ role: "assistant", stopReason: "stop", content: [{{ type: "text", text: "RESUMED_OK" }}] }},
  }}));
  process.exit(0);
}} else if (mode === "deadline_exceeded") {{
  setTimeout(() => {{
    console.error("Response API in-stream error");
    process.exit(1);
  }}, 40);
}}
""",
        encoding="utf-8",
    )
    mock_pi_bin = tmp_path / "mock-pi-p1"
    mock_pi_bin.write_text(f'#!/bin/sh\nexec {shlex.join([str(NODE_24), str(fake_pi)])} "$@"\n', encoding="utf-8")
    mock_pi_bin.chmod(0o700)

    # --- P1 #1 live event-loop keepalive proof ---
    # Parent script starts the subagent and returns WITHOUT any polling loop/timer of its own.
    # Because autoResumeTimer is NOT unref'd, Node stays alive through the 180ms backoff and completes round 2.
    mode_file.write_text("keepalive_resume", encoding="utf-8")
    attempt_file.write_text("0", encoding="utf-8")
    keepalive_out = tmp_path / "keepalive_done.json"
    keepalive_driver = tmp_path / "keepalive_driver.cjs"
    keepalive_driver.write_text(
        f"""
const fs = require("node:fs");
{_jiti_bootstrap_js()}
(async () => {{
  const mod = await jiti.import({json.dumps(str(ASYNC_SUBAGENT_EXTENSION))});
  const fn = mod.default || mod;
  const tools = {{}};
  fn({{
    registerTool: (t) => {{ tools[t.name] = t; }},
    on: () => {{}},
    events: {{ on: () => {{}}, emit: () => {{}} }},
    sendMessage: (m) => {{
      fs.writeFileSync({json.dumps(str(keepalive_out))}, JSON.stringify(m), "utf-8");
    }},
  }});
  await tools.subagent_start.execute("k1", {{ agent: "sol-worker", task: "keepalive" }}, null, null, {{ cwd: {json.dumps(str(work_dir))} }});
  // Intentionally return immediately with zero other active handles!
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )
    env_p1_1 = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_SUBAGENTS_DIR": str(subagents_dir),
        "GEN2_PI_CLI_BIN": str(mock_pi_bin),
        "GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS": "180",
    }
    subprocess.run([str(NODE_24), str(keepalive_driver)], env=env_p1_1, capture_output=True, text=True, check=True, timeout=15)
    assert keepalive_out.is_file(), "Parent Node exited prematurely during auto-resume backoff (autoResumeTimer was unref'd!)"
    done_msg = json.loads(keepalive_out.read_text(encoding="utf-8"))
    assert done_msg["details"]["status"] == "completed"
    assert "RESUMED_OK" in done_msg["content"]
    assert int(attempt_file.read_text(encoding="utf-8")) == 2

    # --- P1 #2 absolute deadline enforcement & P1 #3 >256KiB truncated thinkingSignature safety ---
    mode_file.write_text("deadline_exceeded", encoding="utf-8")
    attempt_file.write_text("0", encoding="utf-8")

    # Pre-seed a disk job with a >300KiB truncated single-line event containing thinkingSignature
    giant_job_id = "sub-giant-trunc-log"
    giant_job_dir = subagents_dir / giant_job_id
    giant_job_dir.mkdir(parents=True)
    giant_log = giant_job_dir / "events.jsonl"
    giant_secret = "MEGA_THINKING_SIG_LEAK_" + ("Z" * (300 * 1024))
    giant_log.write_text(
        '{"type":"message_end","message":{"role":"assistant","content":[{"type":"thinking","thinkingSignature":"'
        + giant_secret,
        encoding="utf-8",
    )
    # Also pre-seed a job with a smaller malformed mid-write JSON line containing a signature
    partial_job_id = "sub-partial-json-log"
    partial_job_dir = subagents_dir / partial_job_id
    partial_job_dir.mkdir(parents=True)
    partial_log = partial_job_dir / "events.jsonl"
    partial_log.write_text(
        '{"type":"tool_execution_start","toolName":"bash"}\n'
        '{"type":"message_end","message":{"content":[{"thinkingSignature":"PARTIAL_SECRET_XYZ',
        encoding="utf-8",
    )
    for jid, jdir, lpath in [
        (giant_job_id, giant_job_dir, giant_log),
        (partial_job_id, partial_job_dir, partial_log),
    ]:
        (jdir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": jid,
                    "agent": "sol-worker",
                    "status": "completed",
                    "round": 1,
                    "started_at": 1765700000,
                    "finished_at": 1765700010,
                    "elapsed_sec": 10,
                    "log_path": str(lpath),
                    "session_path": str(jdir / "session.jsonl"),
                }
            ),
            encoding="utf-8",
        )

    p1_23_driver = tmp_path / "p1_23_driver.cjs"
    p1_23_driver.write_text(
        f"""
const fs = require("node:fs");
{_jiti_bootstrap_js()}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitTerminal(statusTool, jobId, ctx, maxMs = 4000) {{
  const deadline = Date.now() + maxMs;
  while (Date.now() < deadline) {{
    const res = await statusTool.execute("s", {{ job_id: jobId }}, null, null, ctx);
    const d = res.details;
    if (!d.slot_held && d.status !== "running" && !d.terminating) return d;
    await sleep(20);
  }}
  throw new Error("Timed out waiting for job " + jobId);
}}
(async () => {{
  const mod = await jiti.import({json.dumps(str(ASYNC_SUBAGENT_EXTENSION))});
  const fn = mod.default || mod;
  const tools = {{}};
  fn({{
    registerTool: (t) => {{ tools[t.name] = t; }},
    on: () => {{}},
    events: {{ on: () => {{}}, emit: () => {{}} }},
    sendMessage: () => {{}},
  }});
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};

  // P1 #2: timeout_sec=0.15 (150ms) with backoff=400ms -> backoff exceeds absolute deadline => immediate timeout, 1 spawn
  const rTo = await tools.subagent_start.execute("t", {{ agent: "sol-worker", task: "tight", timeout_sec: 0.15 }}, null, null, ctx);
  const dTo = await waitTerminal(tools.subagent_status, rTo.details.job_id, ctx);

  // P1 #3: >256KiB truncated single-line log returns [] and leaks zero signature; malformed trailing line is skipped
  const giantStatus = await tools.subagent_status.execute("g", {{ job_id: {json.dumps(giant_job_id)}, full: true, tail_lines: 10 }}, null, null, ctx);
  const partialStatus = await tools.subagent_status.execute("p", {{ job_id: {json.dumps(partial_job_id)}, full: true, tail_lines: 10 }}, null, null, ctx);

  console.log(JSON.stringify({{
    dToStatus: dTo.status,
    dToExitCode: dTo.exit_code,
    dToSlotHeld: dTo.slot_held,
    giantLogs: giantStatus.details.recent_log_lines,
    giantText: giantStatus.content[0].text,
    partialLogs: partialStatus.details.recent_log_lines,
    partialText: partialStatus.content[0].text,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )
    env_p1_23 = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_SUBAGENTS_DIR": str(subagents_dir),
        "GEN2_PI_CLI_BIN": str(mock_pi_bin),
        "GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS": "400",
    }
    res23 = subprocess.run([str(NODE_24), str(p1_23_driver)], env=env_p1_23, capture_output=True, text=True, check=True, timeout=15)
    out23 = json.loads(res23.stdout)

    assert out23["dToStatus"] == "timeout"
    assert out23["dToExitCode"] == 124
    assert out23["dToSlotHeld"] is False
    assert int(attempt_file.read_text(encoding="utf-8")) == 1

    assert out23["giantLogs"] == []
    assert "MEGA_THINKING_SIG_LEAK" not in out23["giantText"]
    assert len(out23["partialLogs"]) == 1 and "tool=bash" in out23["partialLogs"][0]
    assert "PARTIAL_SECRET_XYZ" not in out23["partialText"]


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_review_p2_4_5_6_truncation_hash_dedup_non_overlap_line_cap_and_cjk_utf8(tmp_path: Path) -> None:
    logs_dir = tmp_path / "tool-logs"
    logs_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # P2 #4 setup: same-size file overwritten with preserved mtime (cp -p scenario)
    target = work_dir / "params.txt"
    content_a = "A" * 1024
    content_b = "B" * 1024
    target.write_text(content_a, encoding="utf-8")
    st_orig = target.stat()

    driver = tmp_path / "p2_456_driver.cjs"
    driver.write_text(
        f"""
const fs = require("node:fs");
{_jiti_bootstrap_js()}
(async () => {{
  const mod = await jiti.import({json.dumps(str(OUTPUT_TRUNCATION_EXTENSION))});
  const fn = mod.default || mod;
  const handlers = new Map();
  fn({{
    on: (ev, cb) => {{
      if (!handlers.has(ev)) handlers.set(ev, []);
      handlers.get(ev).push(cb);
    }},
  }});
  const emit = async (ev, payload, ctx) => {{
    let out;
    for (const cb of handlers.get(ev) || []) out = await cb(payload, ctx);
    return out;
  }};
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};

  // P2 #4: read A -> overwrite with same-size B & restore exact atime/mtime -> must NOT dedup
  const r1 = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "params.txt" }},
    content: [{{ type: "text", text: {json.dumps(content_a)} }}],
    isError: false,
  }}, ctx);
  fs.writeFileSync({json.dumps(str(target))}, {json.dumps(content_b)}, "utf-8");
  fs.utimesSync({json.dumps(str(target))}, {st_orig.st_atime_ns / 1e9}, {st_orig.st_mtime_ns / 1e9});
  const r2AfterCpP = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "params.txt" }},
    content: [{{ type: "text", text: {json.dumps(content_b)} }}],
    isError: false,
  }}, ctx);
  const r3SameB = await emit("tool_result", {{
    toolName: "read",
    input: {{ path: "params.txt" }},
    content: [{{ type: "text", text: {json.dumps(content_b)} }}],
    isError: false,
  }}, ctx);

  // P2 #5: 800B / 200 lines input -> truncated <= 800B, <= 160 lines, zero overlap between head and tail
  const lines200 = Array.from({{ length: 200 }}, (_, i) => String(i).padStart(3, "0")).join("\\n") + "\\n"; // 800 bytes, 201 lines
  const rSmallManyLines = await emit("tool_result", {{
    toolName: "bash",
    input: {{ command: "seq 0 199" }},
    content: [{{ type: "text", text: lines200 }}],
    isError: false,
  }}, ctx);
  const truncSmallText = rSmallManyLines.content[0].text;
  const parts = truncSmallText.split(/\\n\\n\\.\\.\\. \\[Output truncated[^\\n]+\\] \\.\\.\\.\\n\\n/);
  const headLines = (parts[0] || "").split("\\n").filter(Boolean);
  const tailLines = (parts[1] || "").split("\\n").filter(Boolean);
  const headSet = new Set(headLines);
  const overlap = tailLines.filter((l) => headSet.has(l));

  // P2 #6: Repeated 3-byte Chinese string & 4-byte emoji -> tail/head truncation produces ZERO U+FFFD
  const cjkInputs = [
    "中".repeat(4000),
    "a" + "中文测试".repeat(1500),
    "ab" + "实验🚀数据".repeat(1500),
  ];
  const cjkResults = [];
  for (const txt of cjkInputs) {{
    const res = await emit("tool_result", {{
      toolName: "bash",
      input: {{ command: "cat cjk.log" }},
      content: [{{ type: "text", text: txt }}],
      isError: false,
    }}, ctx);
    const outTxt = res.content[0].text;
    cjkResults.push({{
      bytes: Buffer.byteLength(outTxt, "utf-8"),
      hasFffd: outTxt.includes("\\uFFFD"),
      hasLoneSurrogate: /[\\uD800-\\uDBFF](?![\\uDC00-\\uDFFF])|(?:^|[^\\uD800-\\uDBFF])[\\uDC00-\\uDFFF]/.test(outTxt),
    }});
  }}

  console.log(JSON.stringify({{
    r1PassThrough: r1 === undefined,
    r2AfterCpPPassThrough: r2AfterCpP === undefined,
    r3SameBDedup: Boolean(r3SameB && r3SameB.content[0].text.includes("Duplicate read skipped")),
    origBytes: Buffer.byteLength(lines200, "utf-8"),
    truncSmallBytes: Buffer.byteLength(truncSmallText, "utf-8"),
    truncSmallLines: truncSmallText.split("\\n").length,
    headLineCount: headLines.length,
    tailLineCount: tailLines.length,
    overlapCount: overlap.length,
    cjkResults,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {**os.environ, "GEN2_TOOL_LOGS_DIR": str(logs_dir)}
    res = subprocess.run([str(NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(res.stdout)

    assert out["r1PassThrough"] is True
    assert out["r2AfterCpPPassThrough"] is True
    assert out["r3SameBDedup"] is True

    assert out["origBytes"] == 800
    assert out["truncSmallBytes"] <= out["origBytes"] <= 8 * 1024
    assert out["truncSmallLines"] <= 160
    assert out["headLineCount"] > 0 and out["tailLineCount"] > 0
    assert out["overlapCount"] == 0

    for item in out["cjkResults"]:
        assert item["bytes"] <= 8 * 1024
        assert item["hasFffd"] is False
        assert item["hasLoneSurrogate"] is False


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
def test_review_p2_7_headless_compaction_small_3072_window_preserves_active_subagents(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(
        json.dumps({"compaction": {"enabled": True, "reserveTokens": 1024, "keepRecentTokens": 1024}}),
        encoding="utf-8",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "NOTES.md").write_text("note " * 300, encoding="utf-8")
    (work_dir / "FALSIFIED.md").write_text("falsified " * 300, encoding="utf-8")

    subagents_dir = tmp_path / "subagents"
    job_dir = subagents_dir / "sub-keep-3072"
    job_dir.mkdir(parents=True)
    (job_dir / "meta.json").write_text(
        json.dumps({"job_id": "sub-keep-3072", "agent": "sol-worker", "status": "running", "slot_held": True, "turns": 4, "last_tool": "bash"}),
        encoding="utf-8",
    )

    sock_path = tmp_path / "host3072.sock"
    driver = tmp_path / "p2_7_driver.cjs"
    driver.write_text(
        f"""
const net = require("node:net");
{_jiti_bootstrap_js()}
const sockPath = {json.dumps(str(sock_path))};
const scoredEvals = Array.from({{ length: 14 }}, (_, i) => ({{
  id: `eval-long-candidate-name-${{String(i + 1).padStart(2, "0")}}`,
  state: "scored",
  dev_score: Number((0.70 + i * 0.01).toFixed(4)),
}}));
const server = net.createServer((conn) => {{
  let buf = "";
  conn.on("data", (chunk) => {{
    buf += chunk.toString("utf-8");
    const nl = buf.indexOf("\\n");
    if (nl < 0) return;
    const req = JSON.parse(buf.slice(0, nl));
    if (req.operation === "status") {{
      conn.end(JSON.stringify({{
        remaining_sec: 3600,
        eval_intake_open: true,
        eval_intake_closes_in_sec: 3000,
        dev_champion: {{ id: "eval-long-candidate-name-14", dev_score: 0.83, state: "scored" }},
      }}) + "\\n");
    }} else if (req.operation === "eval.list") {{
      conn.end(JSON.stringify({{ evals: scoredEvals }}) + "\\n");
    }} else {{
      conn.end(JSON.stringify({{}}) + "\\n");
    }}
  }});
}});

(async () => {{
  await new Promise((resolve) => server.listen(sockPath, resolve));
  try {{
    const mod = await jiti.import({json.dumps(str(HEADLESS_COMPACTION_EXTENSION))});
    const fn = mod.default || mod;
    let handler = null;
    fn({{ on: (ev, cb) => {{ if (ev === "session_before_compact") handler = cb; }} }});
    const res = await handler({{
      preparation: {{
        firstKeptEntryId: "entry-1",
        tokensBefore: 2500,
        messagesToSummarize: [{{ role: "user", content: "hi" }}],
        turnPrefixMessages: [],
      }},
      signal: new AbortController().signal,
    }}, {{
      cwd: {json.dumps(str(work_dir))},
      model: {{ id: "small-m", contextWindow: 3072, maxTokens: 1024 }},
      modelRegistry: {{ complete: async () => {{ throw new Error("force fallback snapshot"); }} }},
    }});
    const snap = res.compaction.summary;
    const idxSub = snap.indexOf("sub-keep-3072");
    const idxScored = snap.indexOf("Scored candidates");
    console.log(JSON.stringify({{
      snapLen: Array.from(snap).length,
      hasActiveSubagent: idxSub >= 0,
      hasChampion: snap.includes("eval-long-candidate-name-14"),
      hasRemainingTime: snap.includes("Remaining research time: 3600s"),
      activeBeforeScored: idxScored < 0 || idxSub < idxScored,
    }}));
  }} finally {{
    server.close();
  }}
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_WORK_DIR": str(work_dir),
        "GEN2_SUBAGENTS_DIR": str(subagents_dir),
        "GEN2_HOST_SOCK": str(sock_path),
    }
    res = subprocess.run([str(NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(res.stdout)

    assert out["snapLen"] <= 358
    assert out["hasActiveSubagent"] is True
    assert out["hasChampion"] is True
    assert out["hasRemainingTime"] is True
    assert out["activeBeforeScored"] is True
