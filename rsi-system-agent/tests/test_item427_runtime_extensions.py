"""Isolated Node 24 / Pi 1.8.0 jiti runtime tests for Item #427 pi_extensions deduplication."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.gen2_ops.run_routing import resolve_runtime_extensions, stage_extensions
from integrations.gen2_thin.executor import (
    ASYNC_RUNTIME_EXTENSION,
    ASYNC_SUBAGENT_EXTENSION,
    HEADLESS_COMPACTION_EXTENSION,
    PI_EXTENSIONS_DIR,
)
from scripts.build_gen2_thin_wheel import build_release
from tests._gen2_test_helpers import (
    HAS_PI_JITI,
    JS_CHECK_TRUNCATION_NON_OVERLAP,
    jiti_bootstrap_js,
    run_node_driver,
)

DIRECTOR_MJS = PI_EXTENSIONS_DIR / "director.mjs"

_JS_MOCK_API = """
function createMockPiApi() {
  const tools = {};
  const handlers = {};
  const messages = [];
  const wakeups = [];
  const listeners = new Map();
  let unsubCount = 0;
  const api = {
    registerTool: (t) => { tools[t.name] = t; },
    on: (ev, cb) => { handlers[ev] = cb; },
    events: {
      on: (ev, cb) => {
        if (!listeners.has(ev)) listeners.set(ev, new Set());
        listeners.get(ev).add(cb);
        return () => {
          listeners.get(ev)?.delete(cb);
          unsubCount += 1;
        };
      },
      emit: (ev, payload) => {
        if (ev === "gen2:wakeup") wakeups.push(payload);
        for (const cb of Array.from(listeners.get(ev) || [])) cb(payload);
      },
    },
    sendMessage: (msg, opts) => { messages.push({ msg, opts }); },
  };
  return { api, tools, handlers, messages, wakeups, listeners, getUnsubCount: () => unsubCount };
}
"""

_JS_JSON_LINE_SERVER = """
async function startJsonLineServer(sockPath, onRequest) {
  const net = require("node:net");
  const server = net.createServer((conn) => {
    let buf = "";
    conn.on("data", (chunk) => {
      buf += chunk.toString("utf-8");
      const nl = buf.indexOf("\\n");
      if (nl === -1) return;
      onRequest(JSON.parse(buf.slice(0, nl)), conn);
    });
  });
  await new Promise((resolve) => server.listen(sockPath, resolve));
  return () => new Promise((resolve) => server.close(resolve));
}
"""


def _setup_subagent_fixture(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    agent_dir = tmp_path / "agent"
    (agent_dir / "agents").mkdir(parents=True)
    for name, extra_fm, model, body in (
        ("sol-worker", "", "gen2/sol-model", "Work.\n"),
        ("alt-worker", "caller_scope: director_only\n", "gen2/alt-model", "Advise.\n"),
    ):
        (agent_dir / "agents" / f"{name}.md").write_text(
            f"---\nname: {name}\ndescription: {name}\n{extra_fm}model: {model}\n---\n{body}",
            encoding="utf-8",
        )
    valid_models = json.dumps({
        "providers": {
            "gen2": {
                "baseUrl": "http://127.0.0.1:1/v1",
                "apiKey": "synthetic",
                "models": [
                    {"id": "sol-model", "api": "openai-responses"},
                    {"id": "alt-model", "api": "anthropic-messages"},
                ],
            }
        }
    })
    (agent_dir / "models.json").write_text(valid_models, encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    return agent_dir, work_dir, tmp_path / "subagents", valid_models


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime or Node 24 not installed")
def test_subagent_lifecycle_success_timeouts_retry_stop_errors_and_notify_once(tmp_path: Path) -> None:
    """Verify async-subagent.ts via positive cli.js jiti driver across success, timeouts, stop, errors, and token isolation."""
    scenario_file = tmp_path / "scenario.txt"
    spawn_log = tmp_path / "spawns.jsonl"
    agent_dir, work_dir, subagents_dir, valid_models = _setup_subagent_fixture(tmp_path)

    # Named cli.js so async-subagent.ts's production getPiInvocation() positively selects it.
    source = f"""
const fs = require("node:fs");
const path = require("node:path");
const emitAssistantText = (text) =>
  console.log(JSON.stringify({{ type: "message_end", message: {{ role: "assistant", content: [{{ type: "text", text }}] }} }}));

if (process.argv.includes("--mode")) {{
  const scenario = fs.readFileSync({json.dumps(str(scenario_file))}, "utf-8").trim();
  const sessIdx = process.argv.indexOf("--session");
  const sessionPath = sessIdx >= 0 ? process.argv[sessIdx + 1] : null;
  const childModelsPath = path.join(process.env.PI_CODING_AGENT_DIR || "", "models.json");
  let modelsMode = null;
  let hasAltHeader = false;
  if (fs.existsSync(childModelsPath)) {{
    modelsMode = fs.statSync(childModelsPath).mode & 0o777;
    hasAltHeader = fs.readFileSync(childModelsPath, "utf-8").includes("X-RSI-Alt-Token");
  }}
  fs.appendFileSync({json.dumps(str(spawn_log))}, JSON.stringify({{
    pid: process.pid,
    jobId: process.env.GEN2_SUBAGENT_JOB_ID,
    scenario,
    hasEnvToken: Boolean(process.env.GEN2_ALT_WORKER_TOKEN),
    modelsMode,
    hasAltHeader,
  }}) + "\\n");

  const errorScenarios = {{
    syntax_line_429: "SyntaxError: invalid syntax at train.py line 429",
    alt_cap_reached: "HTTP 429 alt_worker_call_cap_reached: permanent cap exceeded",
    alt_concurrency_limit: "HTTP 429 alt_worker_concurrency_limit: busy",
    upstream_http_429_zero_tools: "HTTP 429 Too Many Requests: upstream rate limit",
  }};
  if (scenario === "slow_grace") {{
    process.on("SIGTERM", () => setTimeout(() => process.exit(143), 260));
    setInterval(() => {{}}, 1000);
  }} else if (scenario === "hang_unhandled_term") {{
    setInterval(() => {{}}, 1000);
  }} else if (scenario === "ok_one_tool") {{
    console.log(JSON.stringify({{ type: "tool_execution_start", toolName: "bash" }}));
    emitAssistantText("round 1 done");
    process.exit(0);
  }} else if (scenario === "transient_with_stale_output" || scenario === "transient_immediate") {{
    if (sessionPath) fs.writeFileSync(sessionPath, JSON.stringify({{ type: "session", id: scenario }}) + "\\n");
    if (scenario === "transient_with_stale_output") emitAssistantText("ROUND1_STALE_OUTPUT");
    console.error("in-stream error: upstream_disconnected");
    process.exit(1);
  }} else if (scenario === "budget_in_flight_after_tool") {{
    console.log(JSON.stringify({{ type: "tool_execution_start", toolName: "bash" }}));
    console.error("HTTP 429 budget_in_flight: retry later");
    process.exit(1);
  }} else if (scenario in errorScenarios) {{
    console.error(errorScenarios[scenario]);
    process.exit(1);
  }} else {{
    emitAssistantText("ok_done");
    process.exit(0);
  }}
  return;
}}

{jiti_bootstrap_js()}
{_JS_MOCK_API}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitTerminal(statusTool, jobId, ctx, maxMs = 4000) {{
  const deadline = Date.now() + maxMs;
  while (Date.now() < deadline) {{
    const d = (await statusTool.execute("s", {{ job_id: jobId }}, null, null, ctx)).details;
    if (!d.slot_held && d.status !== "running" && !d.terminating) return d;
    await sleep(25);
  }}
  throw new Error("Timed out waiting for job " + jobId);
}}

(async () => {{
  const mod = await jiti.import({json.dumps(str(ASYNC_SUBAGENT_EXTENSION))});
  const mock = createMockPiApi();
  (mod.default || mod)(mock.api);
  const {{ tools, handlers, messages, wakeups }} = mock;
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};
  const setScenario = (s) => fs.writeFileSync({json.dumps(str(scenario_file))}, s, "utf-8");
  const msgsFor = (jid) => messages.filter((m) => m.msg.content.includes(jid));
  const wakesFor = (jid) => wakeups.filter((w) => w.job_id === jid);
  const startJob = (scenario, params) => {{
    setScenario(scenario);
    return tools.subagent_start.execute("t", {{ agent: "sol-worker", ...params }}, null, null, ctx);
  }};
  const runToTerminal = async (scenario, params) => {{
    const res = await startJob(scenario, params);
    const jobId = res.details.job_id;
    return {{ jobId, detail: await waitTerminal(tools.subagent_status, jobId, ctx) }};
  }};

  // 1. Success + notify-only-once + meta/summary receipts
  const okRun = await runToTerminal("ok_one_tool", {{ task: "ok" }});
  const okSummary = JSON.parse(fs.readFileSync(path.join({json.dumps(str(subagents_dir))}, okRun.jobId, "summary.json"), "utf-8"));

  // 2. Stop while running (holds slot during SIGTERM grace, zero subagent_done)
  const rStop = await startJob("slow_grace", {{ task: "hold" }});
  const jStop = rStop.details.job_id;
  await sleep(100);
  const stopRes = await tools.subagent_stop.execute("s", {{ job_id: jStop }}, null, null, ctx);
  const overlapStop = await tools.subagent_start.execute("o", {{ agent: "sol-worker", task: "overlap" }}, null, null, ctx);
  const dStop = await waitTerminal(tools.subagent_status, jStop, ctx);

  // 3a/3b. First-attempt timeout: trapped SIGTERM (exit 143) vs unhandled SIGTERM (exit 124)
  const rTo = await startJob("slow_grace", {{ task: "timeout1", timeout_sec: 0.22 }});
  const jTo = rTo.details.job_id;
  await sleep(300);
  const overlapTo = await tools.subagent_start.execute("o", {{ agent: "sol-worker", task: "to-overlap" }}, null, null, ctx);
  const dTo = await waitTerminal(tools.subagent_status, jTo, ctx);
  const toSigRun = await runToTerminal("hang_unhandled_term", {{ task: "timeout-sig", timeout_sec: 0.18 }});

  // 4a. Retry-before-launch timeout (deterministically hits completeTimeoutBeforeLaunch inside autoResumeTimer)
  process.env.GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS = "150";
  const rRetryTo = await startJob("transient_with_stale_output", {{ task: "retry-to", timeout_sec: 0.45 }});
  const jRetryTo = rRetryTo.details.job_id;
  const waitRound2End = Date.now() + 2000;
  while (Date.now() < waitRound2End) {{
    const st = (await tools.subagent_status.execute("s", {{ job_id: jRetryTo }}, null, null, ctx)).details;
    if (st.round === 2 && st.status === "running") break;
    await sleep(15);
  }}
  const stallUntil = Date.now() + 500;
  while (Date.now() < stallUntil) {{ /* deterministic timer overshoot past roundDeadlineMs */ }}
  const dRetryTo = await waitTerminal(tools.subagent_status, jRetryTo, ctx);
  await sleep(200);
  const retryToSummary = JSON.parse(fs.readFileSync(path.join({json.dumps(str(subagents_dir))}, jRetryTo, "summary.json"), "utf-8"));

  // 4b. Backoff exceeds deadline immediately
  process.env.GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS = "1500";
  const backoffToRun = await runToTerminal("transient_immediate", {{ task: "backoff-to", timeout_sec: 0.5 }});

  // 5. Stop during auto-resume backoff (job.child === null -> cancels timer immediately, zero subagent_done, no 2nd spawn)
  process.env.GEN2_SUBAGENT_AUTO_RESUME_BACKOFF_MS = "1200";
  const rStopBackoff = await startJob("transient_immediate", {{ task: "stop-backoff", timeout_sec: 10 }});
  const jStopBackoff = rStopBackoff.details.job_id;
  await sleep(200);
  const stopBackoffRes = await tools.subagent_stop.execute("s", {{ job_id: jStopBackoff }}, null, null, ctx);
  await sleep(1300);

  // 6. Sync launch failure rolls back slotHeld=false
  fs.writeFileSync({json.dumps(str(agent_dir / "models.json"))}, "{{bad json", "utf-8");
  const badRes = await tools.subagent_start.execute("t", {{ agent: "sol-worker", task: "bad" }}, null, null, ctx);
  fs.writeFileSync({json.dumps(str(agent_dir / "models.json"))}, {json.dumps(valid_models)}, "utf-8");

  // 7. Error classification + multi-round round_tool_calls reset (positive cli.js S7 coverage)
  const classified = {{}};
  for (const sc of ["syntax_line_429", "alt_cap_reached", "budget_in_flight_after_tool", "alt_concurrency_limit"]) {{
    classified[sc] = (await runToTerminal(sc, {{ task: sc }})).detail.status;
  }}
  const mrRun = await runToTerminal("ok_one_tool", {{ task: "r1" }});
  setScenario("upstream_http_429_zero_tools");
  await tools.subagent_send.execute("t", {{ job_id: mrRun.jobId, message: "r2" }}, null, null, ctx);
  const dMr2 = await waitTerminal(tools.subagent_status, mrRun.jobId, ctx);

  // 8. Director-only sensitive token boundary: stripped from env, 0o600 models.json deleted on exit
  const altRun = await runToTerminal("ok", {{ agent: "alt-worker", task: "advise" }});
  const altModelsStillExists = fs.existsSync(path.join({json.dumps(str(subagents_dir))}, altRun.jobId, "agent-dir", "models.json"));

  handlers.session_shutdown?.();
  const spawns = fs.readFileSync({json.dumps(str(spawn_log))}, "utf-8").trim().split("\\n").map((l) => JSON.parse(l));
  const spawnsFor = (jid) => spawns.filter((s) => s.jobId === jid);

  console.log(JSON.stringify({{
    okStatus: okRun.detail.status,
    okSummaryStatus: okSummary.status,
    okMsgCount: msgsFor(okRun.jobId).length,
    okWakeCount: wakesFor(okRun.jobId).length,
    stopSlotHeld: stopRes.details.slot_held,
    stopTerminating: stopRes.details.terminating,
    overlapStopCode: overlapStop.details.error_code,
    stopFinalStatus: dStop.status,
    stopMsgCount: msgsFor(jStop).length,
    overlapToStatus: overlapTo.details.status,
    toFinalStatus: dTo.status,
    toExitCode: dTo.exit_code,
    toMsgCount: msgsFor(jTo).length,
    toSigStatus: toSigRun.detail.status,
    toSigExitCode: toSigRun.detail.exit_code,
    toSigMsgCount: msgsFor(toSigRun.jobId).length,
    retryToStatus: dRetryTo.status,
    retryToRound: dRetryTo.round,
    retryToExitCode: dRetryTo.exit_code,
    retryToSummarySlotHeld: retryToSummary.slot_held,
    retryToMsgCount: msgsFor(jRetryTo).length,
    retryToMsgContent: msgsFor(jRetryTo)[0]?.msg?.content || "",
    retryToSpawns: spawnsFor(jRetryTo).length,
    backoffToStatus: backoffToRun.detail.status,
    backoffToExitCode: backoffToRun.detail.exit_code,
    backoffToMsgCount: msgsFor(backoffToRun.jobId).length,
    backoffToMsgContent: msgsFor(backoffToRun.jobId)[0]?.msg?.content || "",
    backoffToSpawns: spawnsFor(backoffToRun.jobId).length,
    stopBackoffStatus: stopBackoffRes.details.status,
    stopBackoffSlotHeld: stopBackoffRes.details.slot_held,
    stopBackoffMsgCount: msgsFor(jStopBackoff).length,
    stopBackoffSpawns: spawnsFor(jStopBackoff).length,
    stopBackoffWakeSources: wakesFor(jStopBackoff).map((w) => w.source),
    badStatus: badRes.details.status,
    badSlotHeld: badRes.details.slot_held,
    classified,
    dMr1ToolCalls: mrRun.detail.tool_calls,
    dMr2Status: dMr2.status,
    dMr2ToolCalls: dMr2.tool_calls,
    dMr2RoundToolCalls: dMr2.round_tool_calls,
    altStatus: altRun.detail.status,
    altSpawn: spawnsFor(altRun.jobId)[0],
    altModelsStillExists,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""

    out = run_node_driver(
        tmp_path,
        "cli.js",
        source,
        extra_env={
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "GEN2_SUBAGENTS_DIR": str(subagents_dir),
            "GEN2_MAX_CONCURRENT_SUBAGENTS": "1",
            "GEN2_ALT_WORKER_TOKEN": "secret-alt-token-synthetic",
        },
        timeout=30,
    )

    assert (out["okStatus"], out["okSummaryStatus"], out["okMsgCount"], out["okWakeCount"]) == ("completed", "completed", 1, 1)
    assert out["stopSlotHeld"] is True and out["stopTerminating"] is True
    assert out["overlapStopCode"] == "max_concurrent_subagents_reached"
    assert (out["stopFinalStatus"], out["stopMsgCount"]) == ("stopped", 0)

    assert out["overlapToStatus"] == "rate_limited_retryable"
    assert (out["toFinalStatus"], out["toExitCode"], out["toMsgCount"]) == ("timeout", 143, 1)
    assert (out["toSigStatus"], out["toSigExitCode"], out["toSigMsgCount"]) == ("timeout", 124, 1)

    assert (out["retryToStatus"], out["retryToRound"], out["retryToExitCode"], out["retryToSummarySlotHeld"]) == ("timeout", 2, 124, False)
    assert out["retryToMsgCount"] == 1 and out["retryToSpawns"] == 1
    assert "subagent timed out after 0.45s" in out["retryToMsgContent"]
    assert "exceeds deadline" not in out["retryToMsgContent"]
    assert "ROUND1_STALE_OUTPUT" not in out["retryToMsgContent"]

    assert (out["backoffToStatus"], out["backoffToExitCode"], out["backoffToMsgCount"], out["backoffToSpawns"]) == ("timeout", 124, 1, 1)
    assert "exceeds deadline" in out["backoffToMsgContent"]

    assert (out["stopBackoffStatus"], out["stopBackoffSlotHeld"], out["stopBackoffMsgCount"], out["stopBackoffSpawns"]) == ("stopped", False, 0, 1)
    assert out["stopBackoffWakeSources"] == ["subagent_stop"]

    assert out["badStatus"] == "failed" and out["badSlotHeld"] is False
    assert out["classified"] == {
        "syntax_line_429": "failed",
        "alt_cap_reached": "failed",
        "budget_in_flight_after_tool": "rate_limited_retryable",
        "alt_concurrency_limit": "rate_limited_retryable",
    }
    assert (out["dMr1ToolCalls"], out["dMr2Status"], out["dMr2ToolCalls"], out["dMr2RoundToolCalls"]) == (1, "rate_limited_retryable", 1, 0)

    assert out["altStatus"] == "completed"
    assert out["altSpawn"]["hasEnvToken"] is False
    assert out["altSpawn"]["modelsMode"] == 0o600
    assert out["altSpawn"]["hasAltHeader"] is True
    assert out["altModelsStillExists"] is False


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime or Node 24 not installed")
def test_async_runtime_bg_lifecycle_host_events_and_settle_wakeup(tmp_path: Path) -> None:
    """Verify async-runtime.ts bg_start/bg_stop/timeout, eval+dr dedup polling, and agent_before_settle unsubscribe."""
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    sock_path = tmp_path / "host.sock"
    inbox_path = tmp_path / "inbox" / "notes.jsonl"
    inbox_path.parent.mkdir(parents=True)

    source = f"""
{jiti_bootstrap_js()}
{_JS_MOCK_API}
{_JS_JSON_LINE_SERVER}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {{
  let evalState = "running";
  let drState = "running";
  const closeServer = await startJsonLineServer({json.dumps(str(sock_path))}, (req, conn) => {{
    if (req.operation === "eval.list") {{
      conn.end(JSON.stringify({{ ok: true, evals: [{{ id: "eval-old", state: "scored", dev_score: 0.5 }}, {{ id: "eval-new", state: evalState, dev_score: 0.91 }}] }}) + "\\n");
    }} else if (req.operation === "dr.list") {{
      conn.end(JSON.stringify({{ ok: true, jobs: [{{ job_id: "dr-old", status: "completed", topic: "old" }}, {{ job_id: "dr-new", status: drState, topic: "new" }}] }}) + "\\n");
    }} else {{
      conn.end(JSON.stringify({{ ok: true }}) + "\\n");
    }}
  }});

  const mod = await jiti.import({json.dumps(str(ASYNC_RUNTIME_EXTENSION))});
  const mock = createMockPiApi();
  (mod.default || mod)(mock.api);
  const {{ tools, handlers, messages, wakeups, listeners }} = mock;
  const ctx = {{ cwd: {json.dumps(str(tmp_path))}, hasPendingMessages: () => false, signal: new AbortController().signal }};
  const bgDoneFor = (jid) => messages.filter((m) => m.msg.customType === "bg_done" && m.msg.content.includes(jid));

  // 1. Baseline terminal eval/dr must not notify; newly terminal items notify once across polls
  handlers.session_start();
  await sleep(220);
  const baselineHostMsgs = messages.filter((m) => m.msg.customType === "host_event").length;
  evalState = "scored";
  drState = "completed";
  await sleep(450);
  const hostMsgs = messages.filter((m) => m.msg.customType === "host_event");

  // 2. bg_start success + agent_before_settle wakeup & unsubscribe
  const rOk = await tools.bg_start.execute("b1", {{ command: "sleep 0.12 && echo BG_OK" }}, null, null, ctx);
  await handlers.agent_before_settle({{}}, ctx);
  await sleep(80);
  const okBg = (await tools.bg_status.execute("b1s", {{ job_id: rOk.details.job_id }}, null, null, ctx)).details;

  // 3. bg_start timeout -> SIGTERM -> exit 124, bg_done once
  const rTo = await tools.bg_start.execute("b2", {{ command: "sleep 10", timeout_sec: 0.2 }}, null, null, ctx);
  await sleep(450);
  const toBg = (await tools.bg_status.execute("b2s", {{ job_id: rTo.details.job_id }}, null, null, ctx)).details;

  // 4. bg_stop -> stopped, zero bg_done, emits bg_stop wakeup
  const rStop = await tools.bg_start.execute("b3", {{ command: "sleep 10" }}, null, null, ctx);
  await sleep(80);
  const stopRes = (await tools.bg_stop.execute("b3s", {{ job_id: rStop.details.job_id }}, null, null, ctx)).details;
  await sleep(200);

  handlers.session_shutdown();
  await closeServer();

  console.log(JSON.stringify({{
    baselineHostMsgs,
    hostEventKinds: hostMsgs.map((m) => m.msg.details.kind).sort(),
    hostEventCount: hostMsgs.length,
    okBgStatus: okBg.status,
    okBgMsgCount: bgDoneFor(rOk.details.job_id).length,
    unsubCount: mock.getUnsubCount(),
    remainingWakeListeners: (listeners.get("gen2:wakeup") || new Set()).size,
    toBgStatus: toBg.status,
    toBgExitCode: toBg.exit_code,
    toBgMsgCount: bgDoneFor(rTo.details.job_id).length,
    stopWasRunning: stopRes.was_running,
    stopStatus: stopRes.status,
    stopBgMsgCount: bgDoneFor(rStop.details.job_id).length,
    stopWakeCount: wakeups.filter((w) => w.source === "bg_stop" && w.id === rStop.details.job_id).length,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""

    out = run_node_driver(
        tmp_path,
        "rt_driver.cjs",
        source,
        extra_env={
            "PI_CODING_AGENT_DIR": str(agent_dir),
            "GEN2_BG_JOBS_DIR": str(tmp_path / "bg-jobs"),
            "GEN2_HOST_SOCK": str(sock_path),
            "GEN2_INBOX_NOTES": str(inbox_path),
            "GEN2_EVENT_POLL_MS": "150",
        },
        timeout=20,
    )

    assert (out["baselineHostMsgs"], out["hostEventCount"], out["hostEventKinds"]) == (0, 2, ["dr", "eval"])
    assert (out["okBgStatus"], out["okBgMsgCount"]) == ("completed", 1)
    assert out["unsubCount"] >= 1 and out["remainingWakeListeners"] == 0
    assert (out["toBgStatus"], out["toBgExitCode"], out["toBgMsgCount"]) == ("timeout", 124, 1)
    assert (out["stopWasRunning"], out["stopStatus"], out["stopBgMsgCount"], out["stopWakeCount"]) == (True, "stopped", 0, 1)


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime or Node 24 not installed")
def test_host_socket_call_arbitration_across_all_three_modules(tmp_path: Path) -> None:
    """Verify hostSocketCall across async-runtime.ts, headless-compaction.ts, and director.mjs for all response/failure modes."""
    sock_path = tmp_path / "host.sock"
    missing_sock = tmp_path / "nonexistent.sock"

    source = f"""
const {{ pathToFileURL }} = require("node:url");
{jiti_bootstrap_js()}
{_JS_JSON_LINE_SERVER}

(async () => {{
  const closeServer = await startJsonLineServer({json.dumps(str(sock_path))}, (req, conn) => {{
    if (req.operation === "ok_nl") conn.end(JSON.stringify({{ ok: true, mode: "nl" }}) + "\\n");
    else if (req.operation === "ok_eof") conn.end(JSON.stringify({{ ok: true, mode: "eof" }}));
    else if (req.operation === "partial_eof") conn.end('{{"ok": true, "cut":');
    else if (req.operation === "bad_json") conn.end("not-json\\n");
    else if (req.operation === "duplicate_lines") {{
      conn.write(JSON.stringify({{ ok: true, seq: 1 }}) + "\\n");
      conn.end(JSON.stringify({{ ok: true, seq: 2 }}) + "\\n");
    }} else if (req.operation === "drop") conn.destroy();
    // "hang" intentionally never responds so timeout fires
  }});

  const rtMod = await jiti.import({json.dumps(str(ASYNC_RUNTIME_EXTENSION))});
  const hcMod = await jiti.import({json.dumps(str(HEADLESS_COMPACTION_EXTENSION))});
  const dirMod = await import(pathToFileURL({json.dumps(str(DIRECTOR_MJS))}).href);

  const results = {{}};
  for (const [name, fn] of [
    ["async-runtime", rtMod.hostSocketCall],
    ["headless-compaction", hcMod.hostSocketCall],
    ["director", dirMod.hostSocketCall],
  ]) {{
    process.env.GEN2_HOST_SOCK = {json.dumps(str(sock_path))};
    const okNl = await fn("ok_nl", {{}}, 500);
    const okEof = await fn("ok_eof", {{}}, 500);
    const partialEof = await fn("partial_eof", {{}}, 500);
    const badJson = await fn("bad_json", {{}}, 500);
    const dupLines = await fn("duplicate_lines", {{}}, 500);
    const drop = await fn("drop", {{}}, 500);
    const t0 = Date.now();
    const hang = await fn("hang", {{}}, 120);
    const hangMs = Date.now() - t0;
    process.env.GEN2_HOST_SOCK = {json.dumps(str(missing_sock))};
    const missing = await fn("ok_nl", {{}}, 500);
    results[name] = {{ okNl, okEof, partialEof, badJson, dupLines, drop, hang, hangMs, missing }};
  }}

  await closeServer();
  console.log(JSON.stringify(results));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""

    results = run_node_driver(tmp_path, "sock_driver.cjs", source, timeout=20)
    for name in ("async-runtime", "headless-compaction", "director"):
        r = results[name]
        assert r["okNl"] == {"ok": True, "mode": "nl"}, name
        assert r["okEof"] == {"ok": True, "mode": "eof"}, name
        assert r["partialEof"] is None and r["badJson"] is None and r["drop"] is None and r["missing"] is None, name
        assert r["dupLines"] == {"ok": True, "seq": 1}, name
        assert r["hang"] is None and r["hangMs"] < 1000, name


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime or Node 24 not installed")
def test_pure_wheel_packaging_co_staging_and_single_file_mounts(tmp_path: Path) -> None:
    """Verify pure wheel packaging, co-staged read-only import, single-file mounts, line-aligned truncation, and zero side-effect listeners."""
    wheel_out = tmp_path / "wheel_out"
    manifest = build_release(wheel_out)
    assert manifest["purity_check"]["ok"] is True and manifest["purity_check"]["leaks"] == []
    extracted = tmp_path / "wheel_extracted"
    with zipfile.ZipFile(wheel_out / manifest["wheel_filename"], "r") as zf:
        zf.extractall(extracted)
    wheel_ext_dir = extracted / "gen2_thin" / "pi_extensions"
    for fname in ("async-runtime.ts", "async-subagent.ts", "director.mjs", "headless-compaction.ts", "output-truncation.ts"):
        assert (wheel_ext_dir / fname).is_file()

    # Single-file mounts: headless-compaction.ts ALONE and output-truncation.ts ALONE
    single_hc = tmp_path / "single_hc" / "headless-compaction.ts"
    single_hc.parent.mkdir()
    shutil.copy2(wheel_ext_dir / "headless-compaction.ts", single_hc)
    single_trunc = tmp_path / "single_trunc" / "output-truncation.ts"
    single_trunc.parent.mkdir()
    shutil.copy2(wheel_ext_dir / "output-truncation.ts", single_trunc)

    # Co-staged read-only directory via production stage_extensions()
    run_dir = tmp_path / "staged_run"
    run_dir.mkdir()
    staged_dir, _ = stage_extensions((*resolve_runtime_extensions(), ASYNC_SUBAGENT_EXTENSION, str(DIRECTOR_MJS)), run_dir)
    assert staged_dir is not None

    sock_path = tmp_path / "hc.sock"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "NOTES.md").write_text("# Notes\n- Best: cand-99\n", encoding="utf-8")

    # Exact 63-char logDir path length counterexample: sheared fragments "05" come from disjoint lines 052 & 105
    log_dir_63_root = Path(tempfile.mkdtemp(prefix="t427-", dir="/tmp"))
    log_dir_63 = log_dir_63_root / ("p" * (63 - len(str(log_dir_63_root)) - 1))
    assert len(str(log_dir_63)) == 63
    log_dir_63.mkdir(parents=True, exist_ok=True)

    source = f"""
const {{ pathToFileURL }} = require("node:url");
{jiti_bootstrap_js()}
{_JS_MOCK_API}
{_JS_JSON_LINE_SERVER}
{JS_CHECK_TRUNCATION_NON_OVERLAP}

(async () => {{
  const closeServer = await startJsonLineServer({json.dumps(str(sock_path))}, (req, conn) => {{
    if (req.operation === "status") {{
      conn.end(JSON.stringify({{ ok: true, remaining_sec: 1200, dev_champion: {{ id: "e-single-42", dev_score: 0.99, state: "scored" }} }}) + "\\n");
    }} else if (req.operation === "eval.list") {{
      conn.end(JSON.stringify({{ ok: true, evals: [{{ id: "e-single-42", state: "scored", dev_score: 0.99 }}] }}) + "\\n");
    }} else {{
      conn.end(JSON.stringify({{ ok: true }}) + "\\n");
    }}
  }});

  const exitBeforeImport = process.listenerCount("exit");
  const stagedSubDefault = await jiti.import({json.dumps(str(staged_dir / "async-subagent.ts"))}, {{ default: true }});
  const stagedRtDefault = await jiti.import({json.dumps(str(staged_dir / "async-runtime.ts"))}, {{ default: true }});
  const exitAfterImportOnly = process.listenerCount("exit");

  const rtMock = createMockPiApi();
  const subMock = createMockPiApi();
  stagedRtDefault(rtMock.api);
  stagedSubDefault(subMock.api);
  const exitAfterRegister = process.listenerCount("exit");
  rtMock.handlers.session_shutdown?.();
  subMock.handlers.session_shutdown?.();
  const exitAfterShutdown = process.listenerCount("exit");

  // Single-file headless-compaction.ts mount (NO sibling async-runtime.ts)
  const hcMock = createMockPiApi();
  (await jiti.import({json.dumps(str(single_hc))}, {{ default: true }}))(hcMock.api);
  const compactRes = await hcMock.handlers.session_before_compact(
    {{
      preparation: {{ firstKeptEntryId: "e1", tokensBefore: 4000, messagesToSummarize: [{{ role: "user", content: "hi" }}], turnPrefixMessages: [] }},
      signal: new AbortController().signal,
    }},
    {{
      cwd: {json.dumps(str(work_dir))},
      model: {{ id: "m", contextWindow: 16000, maxTokens: 2048 }},
      modelRegistry: {{ complete: async () => {{ throw new Error("offline fallback"); }} }},
    }},
  );

  // Single-file output-truncation.ts mount (NO sibling files) + 63-char path-length source-byte-interval check
  const fs = require("node:fs");
  const truncMock = createMockPiApi();
  (await jiti.import({json.dumps(str(single_trunc))}, {{ default: true }}))(truncMock.api);
  const truncRes = await truncMock.handlers.tool_result(
    {{ toolName: "bash", content: [{{ type: "text", text: "x".repeat(20000) }}] }},
    {{ cwd: {json.dumps(str(work_dir))} }},
  );
  const lines200 = Array.from({{ length: 200 }}, (_, i) => String(i).padStart(3, "0")).join("\\n") + "\\n";
  const mlRes = await truncMock.handlers.tool_result(
    {{ toolName: "bash", content: [{{ type: "text", text: lines200 }}] }},
    {{ cwd: {json.dumps(str(work_dir))} }},
  );
  const mlTxt = mlRes.content[0].text;
  const parts = mlTxt.split(/\\n\\n\\.\\.\\. \\[Output truncated[^\\n]+\\] \\.\\.\\.\\n\\n/);
  const head = parts[0] || "";
  const tail = parts[1] || "";
  const mlRangeCheck = checkTruncationNonOverlap(lines200, head, tail);
  const mlNegOverlap = checkTruncationNonOverlap(lines200, lines200.slice(0, 440), lines200.slice(400));
  const mlHeadTrail = head.slice(head.lastIndexOf("\\n") + 1);
  const mlTailLead = tail.slice(0, tail.indexOf("\\n"));
  const mlSpill = mlTxt.match(/Full output saved to: ([^\\]]+)\\]/);
  const mlSpillIntact = Boolean(mlSpill && fs.readFileSync(mlSpill[1], "utf-8") === lines200);

  // Wheel-extracted director.mjs import via plain Node ESM (must NOT run main())
  const dirMod = await import(pathToFileURL({json.dumps(str(wheel_ext_dir / "director.mjs"))}).href);
  const dirStatus = await dirMod.hostSocketCall("status", {{}}, 500);

  await closeServer();
  console.log(JSON.stringify({{
    stagedSubIsFn: typeof stagedSubDefault === "function",
    stagedRtIsFn: typeof stagedRtDefault === "function",
    exitDeltaImportOnly: exitAfterImportOnly - exitBeforeImport,
    exitDeltaAfterRegister: exitAfterRegister - exitBeforeImport,
    exitDeltaAfterShutdown: exitAfterShutdown - exitBeforeImport,
    singleHcSummary: compactRes.compaction.summary,
    singleTruncated: Boolean(truncRes && truncRes.content[0].text.includes("Output truncated by Gen2 runtime")),
    mlBytes: Buffer.byteLength(mlTxt, "utf-8"),
    mlLines: mlTxt.split("\\n").length,
    mlRangeCheck,
    mlNegOverlap,
    mlHeadTrail,
    mlTailLead,
    mlSpillIntact,
    dirStatusChampion: dirStatus?.dev_champion?.id || null,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""

    try:
        out = run_node_driver(
            tmp_path,
            "compat_driver.cjs",
            source,
            extra_env={
                "GEN2_HOST_SOCK": str(sock_path),
                "GEN2_WORK_DIR": str(work_dir),
                "GEN2_TOOL_LOGS_DIR": str(log_dir_63),
            },
            timeout=25,
        )
        assert out["stagedSubIsFn"] is True and out["stagedRtIsFn"] is True
        assert (out["exitDeltaImportOnly"], out["exitDeltaAfterRegister"], out["exitDeltaAfterShutdown"]) == (0, 2, 0)
        assert "e-single-42" in out["singleHcSummary"] and "cand-99" in out["singleHcSummary"]
        assert out["singleTruncated"] is True
        assert out["mlBytes"] <= 800 and out["mlLines"] <= 160 and out["mlSpillIntact"] is True
        assert out["mlHeadTrail"] == "05" and out["mlTailLead"] == "05"
        assert out["mlRangeCheck"]["startsWithHead"] is True and out["mlRangeCheck"]["endsWithTail"] is True
        assert (out["mlRangeCheck"]["headEnd"], out["mlRangeCheck"]["tailStart"]) == (210, 421)
        assert out["mlRangeCheck"]["rangesDisjoint"] is True and out["mlRangeCheck"]["completeOverlapCount"] == 0
        assert out["mlNegOverlap"]["rangesDisjoint"] is False and out["mlNegOverlap"]["completeOverlapCount"] > 0
        assert out["dirStatusChampion"] == "e-single-42"
    finally:
        shutil.rmtree(log_dir_63_root, ignore_errors=True)
        os.chmod(staged_dir, 0o755)
        for item in staged_dir.iterdir():
            os.chmod(item, 0o644)
