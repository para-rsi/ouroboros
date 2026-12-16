import test from "node:test";
import assert from "node:assert/strict";

import {
  GEN1_ACTIVE_OR_CRASHED_STATUSES,
  GEN1_LIVE_RUNNING_STATUSES,
  aggregateCompetitionActivity,
  classifyPhanthyQuota,
  classifyPiUltraStatus,
  computeOverviewRunningCount,
  computeStandingsStats,
  formatBeatOsStat,
  getCompetitionActivity,
  getGen2LifecycleInfo,
  isGen1ActiveOrCrashed,
  isGen1LiveRunning,
  isHarvestJobActive,
} from "../web/js/format.js";
import { buildUnifiedPool, getPresetSlugs, resolveActiveFocus } from "../web/js/focus.js";
import { renderStrategy, stBuildStrategyItems } from "../web/js/compare.js";
import { eval4Lights, renderDeliveryGuardStrip, renderGen2RunsSection, renderRsiResearchLineView } from "../web/js/gen2_ui.js";
import { renderOverview } from "../web/js/overview.js";
import {
  applyGpuBorrowMode,
  applyMemoryPreset,
  applyNamedTemplate,
  applyStartModePreset,
  buildPreflightPayload,
  computeLiveDeliveryPreview,
  computeLivePurityTag,
  createInitialLauncherState,
  ensureLauncherSelection,
  getBorrowDefaultMinFree,
  getBorrowMinFreeFloor,
  isAgyForbiddenIdentifier,
  normalizeExplicitDirection,
  renderLauncher,
  renderStartpointPanel,
  resolveAllowedRouteModes,
  resolveTrustedDirection,
  validateGpuBorrowMinFree,
  validatePositiveIntTimeout,
} from "../web/js/launcher.js";

function makeStubElement(id = "", tagName = "DIV") {
  const classes = new Set();
  const attrs = new Map();
  return {
    id,
    tagName,
    innerHTML: "",
    textContent: "",
    title: "",
    value: "",
    style: {},
    dataset: {},
    classList: {
      add: (...cs) => cs.forEach((c) => classes.add(c)),
      remove: (...cs) => cs.forEach((c) => classes.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c);
          else classes.add(c);
        } else if (force) {
          classes.add(c);
        } else {
          classes.delete(c);
        }
      },
      contains: (c) => classes.has(c),
      values: () => Array.from(classes),
    },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
    addEventListener: () => {},
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    focus: () => {},
  };
}

function setupMinimalDom(theme) {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevLocalStorage = globalThis.localStorage;
  const docEl = makeStubElement("", "HTML");
  docEl.setAttribute("data-theme", theme);
  const byId = new Map();
  const doc = {
    documentElement: docEl,
    body: makeStubElement("", "BODY"),
    visibilityState: "visible",
    activeElement: null,
    getElementById: (id) => {
      if (!byId.has(id)) byId.set(id, makeStubElement(id));
      return byId.get(id);
    },
    addEventListener: () => {},
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: (tag) => makeStubElement("", String(tag || "DIV").toUpperCase()),
  };
  const win = {
    innerWidth: 1280,
    location: { hash: "#/", search: "" },
    addEventListener: () => {},
    scrollTo: () => {},
    scrollBy: () => {},
  };
  const store = new Map();
  const ls = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
  globalThis.document = doc;
  globalThis.window = win;
  globalThis.localStorage = ls;
  const restore = () => {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
    if (prevWin === undefined) delete globalThis.window;
    else globalThis.window = prevWin;
    if (prevLocalStorage === undefined) delete globalThis.localStorage;
    else globalThis.localStorage = prevLocalStorage;
  };
  return { env: { doc, win, byId }, restore };
}

async function withMinimalDomAsync(theme, fn) {
  const { env, restore } = setupMinimalDom(theme);
  try {
    return await fn(env);
  } finally {
    restore();
  }
}

function withMinimalDom(theme, fn) {
  const { env, restore } = setupMinimalDom(theme);
  try {
    return fn(env);
  } finally {
    restore();
  }
}

// ── ① Gen 2 lifecycle: running vs waiting vs followup+box_stopped vs exited/crashed + heartbeat_stale ──

test("Item #1: Gen 2 lifecycle distinguishes running, waiting, followup+box_stopped, heartbeat_stale, and real exit/crash", () => {
  const running = getGen2LifecycleInfo({ phase: "research", effective_status: "running", holds_gpu_lease: true });
  assert.equal(running.isActive, true);
  assert.equal(running.isRunning, true);
  assert.equal(running.isWaiting, false);
  assert.equal(running.holdsGpuLease, true);

  for (const wPhase of ["waiting_for_platform", "waiting_for_help", "waiting_for_quota"]) {
    // Even legacy payload where backend hadn't mapped waiting_for_platform to effective_status="running"
    const w = getGen2LifecycleInfo({ phase: wPhase, effective_status: wPhase });
    assert.equal(w.isActive, true, `${wPhase} must be active`);
    assert.equal(w.isWaiting, true, `${wPhase} must be waiting`);
    assert.equal(w.isCrashed, false);
    assert.ok(w.waitingLabel.length > 0);
  }

  const followupStopped = getGen2LifecycleInfo({
    phase: "platform_followup",
    effective_status: "running",
    box_stopped: true,
    holds_gpu_lease: false,
  });
  assert.equal(followupStopped.isActive, true);
  assert.equal(followupStopped.isFollowup, true);
  assert.equal(followupStopped.isBoxStopped, true);
  assert.equal(followupStopped.holdsGpuLease, false);

  // 400s heartbeat stale warns only, never kills active status
  const staleLive = getGen2LifecycleInfo({
    phase: "research",
    effective_status: "running",
    heartbeat_stale: true,
  });
  assert.equal(staleLive.isActive, true);
  assert.equal(staleLive.heartbeatStale, true);

  // Real exit without sealing -> crashed, NOT active; unconfirmed container removal preserves gpu lease flag
  const crashedHold = getGen2LifecycleInfo({
    phase: "exited",
    effective_status: "crashed",
    lifecycle_state: "crashed",
    holds_gpu_lease: true,
  });
  assert.equal(crashedHold.isActive, false);
  assert.equal(crashedHold.isCrashed, true);
  assert.equal(crashedHold.holdsGpuLease, true);

  const sealed = getGen2LifecycleInfo({ phase: "sealed", effective_status: "completed", lifecycle_state: "sealed" });
  assert.equal(sealed.isActive, false);
  assert.equal(sealed.isCompleted, true);
  assert.equal(sealed.isCrashed, false);

  const stopped = getGen2LifecycleInfo({ phase: "stopped", effective_status: "stopped" });
  assert.equal(stopped.isActive, false);
  assert.equal(stopped.isCrashed, false);

  const html = renderGen2RunsSection(
    [
      {
        run_id: "gen2-wait-1",
        competition: "name-that-llm",
        phase: "waiting_for_platform",
        effective_status: "running",
        worker: "GPU52",
        gpu_indices: [0],
      },
      {
        run_id: "gen2-followup-1",
        competition: "name-that-llm",
        phase: "platform_followup",
        effective_status: "running",
        box_stopped: true,
        holds_gpu_lease: false,
        worker: "GPU52",
        gpu_indices: [1],
      },
      {
        run_id: "gen2-stale-1",
        competition: "name-that-llm",
        phase: "research",
        effective_status: "running",
        heartbeat_stale: true,
      },
      {
        run_id: "gen2-crash-1",
        competition: "name-that-llm",
        phase: "exited",
        effective_status: "crashed",
        holds_gpu_lease: true,
        worker: "GPU52",
        gpu_indices: [2],
        last_error: "writer exited without sealing",
      },
    ],
    1796800500,
    { collapseFinished: true, finishedOpen: true }
  );
  assert.match(html, /3 路运行中 · 1 已结束/);
  assert.match(html, /等待平台/);
  assert.match(html, /已停箱·不占卡/);
  assert.match(html, /心跳延迟/);
  assert.match(html, /仍占卡\(待确认\)/);
  assert.match(html, /GPU52#2/); // crashed with holds_gpu_lease keeps GPU tag
  assert.doesNotMatch(html, /GPU52#1/); // followup+box_stopped does not claim GPU
});

// ── ② Quota unknown/error/zero & route preview ──

test("Item #2: Phanthy quota separates ok (incl. valid 0), unknown (null), error (false), and monthly/daily reserve", () => {
  const qErr = classifyPhanthyQuota({ available: false, quota_state: "error", error: "timeout" });
  assert.equal(qErr.state, "error");
  assert.equal(qErr.remaining, null);

  const qUnkNull = classifyPhanthyQuota({ available: null, quota_state: "unknown", total_remaining_credits: null });
  assert.equal(qUnkNull.state, "unknown");
  assert.equal(qUnkNull.remaining, null);

  // Legacy empty payload with available:true but missing numeric credits -> still unknown, NOT 0
  const qUnkEmpty = classifyPhanthyQuota({ available: true });
  assert.equal(qUnkEmpty.state, "unknown");
  assert.equal(qUnkEmpty.remaining, null);

  // Valid zero -> ok with remaining=0 (NOT unknown, NOT offline!)
  const qZero = classifyPhanthyQuota({
    available: true,
    quota_state: "ok",
    window_kind: "daily",
    total_remaining_credits: 0,
    total_credits: 10000,
    utilization_pct: 100,
  });
  assert.equal(qZero.state, "ok");
  assert.equal(qZero.remaining, 0);
  assert.equal(qZero.reserve, 8000);

  // Monthly default reserve 150000 vs explicit 0 reserve
  const qMonthly = classifyPhanthyQuota({
    available: true,
    window_kind: "monthly",
    total_remaining_credits: 200000,
    total_credits: 500000,
  });
  assert.equal(qMonthly.state, "ok");
  assert.equal(qMonthly.reserve, 150000);

  const qExplicitZeroReserve = classifyPhanthyQuota({
    available: true,
    window_kind: "monthly",
    total_remaining_credits: 500,
    default_reserve_credits: 0,
  });
  assert.equal(qExplicitZeroReserve.reserve, 0);
});

test("Item #2: Pool routing resolves pr-o-6.2-sol alias, limits custom models to single-pool, rejects myagy-test", () => {
  const prCat = {
    model_aliases: {
      "phanrouter-pr-o-6.2-sol": "gpt-6.2-sol",
      "pr-o-6.2-sol": "gpt-6.2-sol",
    },
    role_compat: {
      director: {
        "gpt-6.2-sol": [
          "personal_then_rsi",
          "personal_then_subscription",
          "personal_only",
          "rsi_only",
          "subscription_only",
        ],
      },
      subagent: {
        "gpt-6.2-sol": ["personal_then_rsi", "personal_only", "rsi_only"],
      },
      alt_worker: {
        "claude-opus-5-5": ["personal_only"],
      },
    },
    custom_single_pool_modes: {
      director: ["rsi_only", "personal_only"],
      subagent: ["rsi_only", "personal_only"],
      visual_judge: ["rsi_only", "personal_only"],
      alt_worker: [],
    },
  };

  assert.deepEqual(resolveAllowedRouteModes(prCat, "director", "pr-o-6.2-sol"), [
    "personal_then_rsi",
    "personal_then_subscription",
    "personal_only",
    "rsi_only",
    "subscription_only",
  ]);
  // Fallback alias even if older catalog omits pr-o-6.2-sol
  const oldCat = { ...prCat, model_aliases: {} };
  assert.deepEqual(resolveAllowedRouteModes(oldCat, "subagent", "PR-O-6.2-sol"), [
    "personal_then_rsi",
    "personal_only",
    "rsi_only",
  ]);

  assert.deepEqual(resolveAllowedRouteModes(prCat, "director", "custom-local-model"), ["rsi_only", "personal_only"]);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "alt_worker", "custom-local-model"), []);
  assert.equal(isAgyForbiddenIdentifier("myagy-test"), true);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "director", "myagy-test"), []);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "subagent", "antigravity-pro"), []);
});

// ── ③ Purity tag & legacy Host downgrade warning ──

test("Item #3: Purity tag classifies greenfield+materials as custom_hybrid, empty as pure, warm with sources as carryover, resume as resume", () => {
  const target = {
    id: "ntl",
    line: "kaggle",
    tree_available: true,
    supported_params: [
      "start_mode",
      "startpoint_id",
      "tree_enabled",
      "dev_brief_id",
      "isolate_cache",
      "memory_sources",
    ],
    defaults: {
      start_mode: "warm",
      startpoint_id: "clean_sp",
      tree_enabled: false,
      dev_brief_id: "none",
      isolate_cache: true,
      memory_sources: [],
    },
    startpoints: [
      { id: "clean_sp", label: "Clean", startpoint_kind: "clean_skeleton" },
      { id: "warm_sp", label: "Warm", startpoint_kind: "history_carryover" },
    ],
    capabilities: { clean_startpoint_id: "clean_sp" },
  };

  // greenfield + clean + isolate + materials -> custom_hybrid
  const stHybrid = createInitialLauncherState();
  stHybrid.overrides = {
    start_mode: "greenfield",
    startpoint_id: "clean_sp",
    tree_enabled: false,
    dev_brief_id: "none",
    isolate_cache: true,
    memory_sources: [{ source_id: "run:r1", parts: ["materials"] }],
  };
  assert.equal(computeLivePurityTag(stHybrid, target), "custom_hybrid");

  // greenfield + clean + isolate + empty sources -> greenfield_pure
  const stPure = createInitialLauncherState();
  stPure.overrides = {
    start_mode: "greenfield",
    startpoint_id: "clean_sp",
    tree_enabled: false,
    dev_brief_id: "none",
    isolate_cache: true,
    memory_sources: [],
  };
  assert.equal(computeLivePurityTag(stPure, target), "greenfield_pure");

  // warm + clean + isolate + non-empty sources -> warm_carryover (NEVER warm_stripped_clean)
  const stWarmMem = createInitialLauncherState();
  stWarmMem.overrides = {
    start_mode: "warm",
    startpoint_id: "clean_sp",
    tree_enabled: false,
    dev_brief_id: "none",
    isolate_cache: true,
    memory_sources: [{ source_id: "run:r1", parts: ["materials"] }],
  };
  assert.equal(computeLivePurityTag(stWarmMem, target), "warm_carryover");

  // resume -> resume
  const stResume = createInitialLauncherState();
  stResume.overrides = { start_mode: "resume" };
  assert.equal(computeLivePurityTag(stResume, target), "resume");
});

// ── ④ Effective timeouts & validation ──

test("Item #4: Timeout validator rejects bool, non-int, 0, negative, and out-of-range values", () => {
  assert.equal(validatePositiveIntTimeout(300, { min: 10, max: 3600 }).ok, true);
  assert.equal(validatePositiveIntTimeout(0, { min: 10, max: 3600 }).ok, false);
  assert.equal(validatePositiveIntTimeout(-5, { min: 10, max: 3600 }).ok, false);
  assert.equal(validatePositiveIntTimeout(12.5, { min: 10, max: 3600 }).ok, false);
  assert.equal(validatePositiveIntTimeout(true, { min: 10, max: 3600 }).ok, false);
  assert.equal(validatePositiveIntTimeout(null, { min: 10, max: 3600 }).ok, false);
  assert.equal(validatePositiveIntTimeout(99999, { min: 10, max: 3600 }).ok, false);
});

// ── ⑤ Gen1+Gen2 unified competition activity across Overview, Focus, Compare (no double-count, dedup, crashed != running) ──

test("Item #5: Empty Gen1 + 1 active Gen2 gives 1/1 everywhere, Focus active, Compare not idle, no double-counting, cross-gen dedup, crashed != running", () => {
  const now = 1796800500;
  const deadline10d = new Date((now + 10 * 86400) * 1000).toISOString();

  // Case A: Backend v2 unified fields (s.running_count=1) + same Gen2 run present in gen2_runs -> MUST NOT double count to 2!
  const v2Data = {
    generated_at: now,
    summary: { active_count: 0, gen1_running_count: 0, gen1_crashed_count: 0, gen2_active_count: 1, total_running_count: 1 },
    runs: [],
    gen2_runs: [
      {
        run_id: "gen2-ntl-001",
        line: "kaggle",
        competition: "ntl",
        phase: "waiting_for_platform",
        effective_status: "running",
        updated_at: now - 30,
      },
      {
        run_id: "darvin-run-001",
        line: "darvin",
        competition: "action314",
        phase: "research",
        effective_status: "running",
        updated_at: now - 10,
      },
    ],
    standings: [
      {
        competition: "name-that-llm",
        group: "board",
        direction: "max",
        my_public: 0.91,
        open_source_best: 0.85,
        deadline: deadline10d,
        ended: false,
        total_runs: 1,
        running_count: 1,
        crashed_count: 0,
        active_count: 1,
        latest_activity_epoch: now - 30,
      },
    ],
  };

  assert.equal(computeOverviewRunningCount(v2Data.summary, v2Data.runs, v2Data.gen2_runs), 1);
  const poolV2 = buildUnifiedPool(v2Data, now);
  assert.equal(poolV2.bySlug.get("name-that-llm").isActiveRun, true);
  assert.equal(poolV2.bySlug.get("name-that-llm").runningCount, 1);
  assert.equal(poolV2.bySlug.get("name-that-llm").totalRuns, 1);
  assert.equal(poolV2.counts.actionable, 1);
  assert.deepEqual(getPresetSlugs("actionable", poolV2), ["name-that-llm"]);

  const stratV2 = stBuildStrategyItems(v2Data, "board", now);
  assert.equal(stratV2.length, 1);
  assert.equal(stratV2[0].activeCount, 1);
  assert.equal(stratV2[0].totalRuns, 1);

  // Case B: Legacy backend omitting running_count (active_count=0, total_runs=0) + 1 active Gen2 run -> fallback still finds 1/1!
  const legacyData = {
    generated_at: now,
    summary: { active_count: 0, gen2_active_count: 0 },
    runs: [],
    gen2_runs: [
      {
        run_id: "gen2-ntl-legacy",
        line: "kaggle",
        competition: "ntl",
        phase: "waiting_for_platform",
        effective_status: "waiting_for_platform",
        updated_at: now - 20,
      },
    ],
    standings: [
      {
        competition: "name-that-llm",
        group: "board",
        direction: "max",
        my_public: 0.91,
        open_source_best: 0.85,
        deadline: deadline10d,
        ended: false,
        total_runs: 0,
        active_count: 0,
      },
    ],
  };
  assert.equal(computeOverviewRunningCount(legacyData.summary, legacyData.runs, legacyData.gen2_runs), 1);
  const poolLeg = buildUnifiedPool(legacyData, now);
  assert.equal(poolLeg.bySlug.get("name-that-llm").isActiveRun, true);
  assert.equal(poolLeg.bySlug.get("name-that-llm").runningCount, 1);
  const stratLeg = stBuildStrategyItems(legacyData, "board", now);
  assert.equal(stratLeg[0].activeCount, 1);
  assert.equal(stratLeg[0].totalRuns, 1);

  // Case C: Cross-gen duplicate same run_id -> deduplicated to 1!
  const dupData = {
    runs: [{ run_id: "shared-run-9", competition: "name-that-llm", effective_status: "running", last_activity_epoch: now - 100 }],
    gen2_runs: [
      { run_id: "shared-run-9", line: "kaggle", competition: "ntl", phase: "research", effective_status: "running", updated_at: now - 50 },
      { run_id: "research-99", line: "research", competition: "name-that-llm", phase: "research", effective_status: "running", updated_at: now - 10 },
    ],
  };
  const aggDup = aggregateCompetitionActivity(dupData);
  assert.deepEqual(aggDup.get("name-that-llm"), { total: 1, running: 1, crashed: 0, latestEpoch: now - 50 });
  assert.equal(
    computeOverviewRunningCount({ active_count: 1, gen1_running_count: 1, gen2_active_count: 1 }, dupData.runs, [dupData.gen2_runs[0]]),
    1
  );

  // Case D: Only crashed run -> NOT running (running=0, crashed=1), Focus not active; Gen1 ACTIVE_OR_CRASHED preserves crash visibility
  const crashedData = {
    generated_at: now,
    summary: { active_count: 1, gen1_running_count: 0, gen1_crashed_count: 1, gen2_active_count: 0 },
    runs: [{ run_id: "g1-crash", competition: "name-that-llm", effective_status: "crashed", last_activity_epoch: now - 60 }],
    gen2_runs: [{ run_id: "g2-crash", line: "kaggle", competition: "name-that-llm", phase: "exited", effective_status: "crashed", updated_at: now - 40 }],
    standings: [
      {
        competition: "name-that-llm",
        group: "board",
        deadline: deadline10d,
        total_runs: 2,
        running_count: 0,
        crashed_count: 2,
        active_count: 0,
      },
    ],
  };
  assert.equal(isGen1ActiveOrCrashed("crashed"), true);
  assert.equal(isGen1LiveRunning("crashed"), false);
  assert.equal(GEN1_ACTIVE_OR_CRASHED_STATUSES.has("crashed"), true);
  assert.equal(GEN1_LIVE_RUNNING_STATUSES.has("crashed"), false);
  assert.equal(computeOverviewRunningCount(crashedData.summary, crashedData.runs, crashedData.gen2_runs), 0);
  const poolCrash = buildUnifiedPool(crashedData, now);
  assert.equal(poolCrash.bySlug.get("name-that-llm").isActiveRun, false);
  const actCrash = getCompetitionActivity(crashedData.standings[0], aggregateCompetitionActivity(crashedData));
  assert.equal(actCrash.running, 0);
  assert.equal(actCrash.crashed, 2);
});

// ── ⑥ LIVE clearing & post-seal public_lb_verified (incl. 0) ──

test("Item #6: Cleared dev_champion does not resurrect stale score, empty queues clear, post-seal public_lb_verified (incl. 0) renders", () => {
  const html = renderGen2RunsSection(
    [
      {
        run_id: "gen2-cleared-1",
        competition: "name-that-llm",
        phase: "sealed",
        effective_status: "completed",
        dev_champion: null,
        dev_score: 0.99, // stale legacy field must NOT be resurrected
        public_lb_verified: { score: 0, ref: "998877" }, // valid numeric 0!
        eval_queue: {},
        tool_errors: {},
      },
      {
        run_id: "gen2-cleared-2",
        competition: "name-that-llm",
        phase: "research",
        effective_status: "running",
        dev_champion: { id: null, dev_score: null, delivery_probe_ok: null },
        public_lb_verified: { score: 0.9123, ref: "112233" },
        eval_queue: {},
        tool_errors: {},
      },
    ],
    1796800500,
    { collapseFinished: false }
  );
  assert.doesNotMatch(html, /0\.99/);
  assert.match(html, /LB 0<\/span>/);
  assert.match(html, /LB 0\.9123<\/span>/);
  assert.doesNotMatch(html, /工具报错/);
  assert.doesNotMatch(html, /eval /);
  assert.doesNotMatch(html, /部署门禁/);
});

// ── ⑦ Unified beatOs across Overview, Focus, Compare (1/1 and 0/0, never || total) ──

test("Item #7: beatOs counts only OS-comparable set, never mixes Top1 or uses || total when osComparable=0", () => {
  const standingsMixed = [
    {
      competition: "comp-a",
      group: "board",
      direction: "max",
      my_public: 0.9,
      open_source_best: 0.85,
      lb_top1: 0.95,
      rank: 2,
      total_teams: 100,
    },
    {
      competition: "comp-b",
      group: "board",
      direction: "max",
      my_public: 0.99,
      open_source_best: null,
      lb_top1: 0.99,
      rank: 1,
      total_teams: 100,
    },
  ];
  const stMixed = computeStandingsStats(standingsMixed);
  assert.equal(stMixed.beatOs, 1);
  assert.equal(stMixed.osComparable, 1);
  assert.equal(stMixed.top1, 1);
  assert.equal(formatBeatOsStat(stMixed).ratioText, "1/1");

  const standingsNoOs = [
    { competition: "comp-x", group: "board", direction: "max", my_public: 0.99, open_source_best: null, lb_top1: 0.99, rank: 1, total_teams: 50 },
    { competition: "comp-y", group: "board", direction: "max", my_public: 0.80, open_source_best: null, lb_top1: 0.95, rank: 5, total_teams: 50 },
  ];
  const stNoOs = computeStandingsStats(standingsNoOs);
  assert.equal(stNoOs.beatOs, 0);
  assert.equal(stNoOs.osComparable, 0);
  assert.equal(stNoOs.top1, 1);
  assert.equal(formatBeatOsStat(stNoOs).ratioText, "0/0");
  assert.equal(formatBeatOsStat(stNoOs).hasComparable, false);

  // Verify Strategy page renders 1/1 for mixed (NOT 2/1!) and 0/0 for all-no-OS (NOT 0/2!)
  withMinimalDom("paper", () => {
    const c1 = makeStubElement("app");
    const dataMixed = { generated_at: 1796800500, standings: standingsMixed, runs: [], gen2_runs: [] };
    const pool = buildUnifiedPool(dataMixed, 1796800500);
    const activeFocus = resolveActiveFocus({ mode: "preset", presetId: "board" }, pool);
    renderStrategy(c1, dataMixed, { strategyScope: "focus" }, { activeFocus, focusPool: pool });
    assert.match(c1.innerHTML, /1<small>\/1<\/small>/);
    assert.doesNotMatch(c1.innerHTML, /2<small>\/1<\/small>/);

    const c2 = makeStubElement("app");
    const dataNoOs = { generated_at: 1796800500, standings: standingsNoOs, runs: [], gen2_runs: [] };
    const pool2 = buildUnifiedPool(dataNoOs, 1796800500);
    const af2 = resolveActiveFocus({ mode: "preset", presetId: "board" }, pool2);
    renderStrategy(c2, dataNoOs, { strategyScope: "focus" }, { activeFocus: af2, focusPool: pool2 });
    assert.match(c2.innerHTML, /0<small>\/0<\/small>/);
    assert.doesNotMatch(c2.innerHTML, /0<small>\/2<\/small>/);

    // Overview classic theme KPI bar + hero deck
    const ov1 = makeStubElement("app");
    renderOverview(ov1, { ...dataNoOs, summary: { active_count: 0, gen2_active_count: 0 } }, { activeLine: "all" }, { activeFocus: af2, focusPool: pool2 });
    assert.match(ov1.innerHTML, /0<small>\/0<\/small>/);
    assert.match(ov1.innerHTML, /无可比/);
    assert.doesNotMatch(ov1.innerHTML, /0<small>\/2<\/small>/);
    assert.doesNotMatch(ov1.innerHTML, /0<\/em>\/2 领先开源/);
  });

  // Overview arch theme (lonelypixel) hero line1
  withMinimalDom("lonelypixel", () => {
    const ovArch = makeStubElement("app");
    const dataMixed = { generated_at: 1796800500, standings: standingsMixed, runs: [], gen2_runs: [], summary: { active_count: 0, gen2_active_count: 1 } };
    const pool = buildUnifiedPool(dataMixed, 1796800500);
    const af = resolveActiveFocus({ mode: "preset", presetId: "board" }, pool);
    renderOverview(ovArch, dataMixed, { activeLine: "all" }, { activeFocus: af, focusPool: pool });
    assert.match(ovArch.innerHTML, /1\/1 领先开源/);
    assert.doesNotMatch(ovArch.innerHTML, /1\/2 领先开源/);
  });
});

// ── ⑧ Explicit direction only, fail-closed manual fallback when missing/conflicting ──

test("Item #8: Delivery selection uses explicit trusted direction (-1 picks lower for pinball & Santa), preserves T0 ties, falls back to manual when unknown/conflict", () => {
  assert.equal(normalizeExplicitDirection(-1), -1);
  assert.equal(normalizeExplicitDirection("minimize"), -1);
  assert.equal(normalizeExplicitDirection(1), 1);
  assert.equal(normalizeExplicitDirection("maximize"), 1);
  assert.equal(normalizeExplicitDirection(null), null);
  assert.equal(normalizeExplicitDirection(0), null);
  assert.equal(normalizeExplicitDirection(false), null);

  const makeTarget = ({ line = "kaggle", metric, direction, direction_source = "validation_lock", spDir = undefined, spScore = 0.5, sources }) => ({
    id: "t1",
    line,
    metric,
    direction,
    direction_source,
    supported_params: ["start_mode", "startpoint_id", "memory_sources", "memory_delivery_mode"],
    defaults: { start_mode: "warm", startpoint_id: "sp0", memory_sources: [], memory_delivery_mode: "manual" },
    startpoints: [{ id: "sp0", label: "Baseline SP", metric, direction: spDir, t0_dev_score: spScore }],
    memory_sources: sources,
  });

  const pinballTarget = makeTarget({
    metric: "pinball",
    direction: -1,
    spScore: 0.5,
    sources: [
      { source_id: "run:high", part_details: { delivery: { available: true, verified: true, metric: "pinball", dev_score: 0.8 } } },
      { source_id: "run:low", part_details: { delivery: { available: true, verified: true, metric: "pinball", dev_score: 0.2 } } },
    ],
  });
  const stPin = createInitialLauncherState();
  stPin.catalog = { targets: [pinballTarget], param_schema: [{ key: "memory_delivery_mode", type: "select", default: "manual" }, { key: "memory_sources", type: "json", default: [] }] };
  stPin.line = "kaggle";
  stPin.targetId = "t1";
  stPin.overrides = {
    memory_delivery_mode: "best_selected",
    memory_sources: [
      { source_id: "run:high", parts: ["delivery"] },
      { source_id: "run:low", parts: ["delivery"] },
    ],
  };
  const pvPin = computeLiveDeliveryPreview(stPin, pinballTarget, pinballTarget.startpoints[0], stPin.overrides.memory_sources);
  assert.equal(pvPin.effectiveMode, "best_selected");
  assert.equal(pvPin.direction, -1);
  assert.equal(pvPin.devScore, 0.2);
  assert.match(pvPin.winnerLabel, /run:low/);

  // Santa 2026 Metric with explicit -1 -> smaller wins; tie with T0 keeps T0!
  const santaTarget = makeTarget({
    metric: "Santa 2026 Metric",
    direction: -1,
    spScore: 100,
    sources: [
      { source_id: "run:tie", part_details: { delivery: { available: true, verified: true, metric: "Santa 2026 Metric", dev_score: 100 } } },
    ],
  });
  const pvSantaTie = computeLiveDeliveryPreview(stPin, santaTarget, santaTarget.startpoints[0], [{ source_id: "run:tie", parts: ["delivery"] }]);
  assert.equal(pvSantaTie.fallback, true);
  assert.equal(pvSantaTie.devScore, 100);

  // Missing direction EVEN FOR metric="rmse" MUST NOT guess -1 -> forces manual in preview AND buildPreflightPayload!
  const missingDirTarget = makeTarget({
    metric: "rmse",
    direction: null,
    direction_source: "unknown",
    spScore: 0.5,
    sources: [
      { source_id: "run:a", part_details: { delivery: { available: true, verified: true, metric: "rmse", dev_score: 0.1 } } },
    ],
  });
  const stMiss = createInitialLauncherState();
  stMiss.catalog = {
    targets: [missingDirTarget],
    param_schema: [
      { key: "memory_delivery_mode", type: "select", default: "manual" },
      { key: "memory_sources", type: "json", default: [] },
    ],
  };
  stMiss.line = "kaggle";
  stMiss.targetId = "t1";
  stMiss.overrides = {
    memory_delivery_mode: "best_selected",
    memory_sources: [{ source_id: "run:a", parts: ["delivery"] }],
  };
  const pvMiss = computeLiveDeliveryPreview(stMiss, missingDirTarget, missingDirTarget.startpoints[0], stMiss.overrides.memory_sources);
  assert.equal(pvMiss.mode, "manual");
  assert.equal(pvMiss.effectiveMode, "manual");
  assert.equal(pvMiss.forcedManual, true);
  assert.equal(pvMiss.direction, null);
  assert.ok(pvMiss.directionWarning);

  const pfPayload = buildPreflightPayload(stMiss);
  assert.equal(pfPayload.overrides.memory_delivery_mode, "manual");

  // Full inherit preset must NOT enable best_selected when direction is unknown
  const stPreset = createInitialLauncherState();
  stPreset.overrides = { memory_sources: [{ source_id: "run:a", parts: ["delivery"] }] };
  applyMemoryPreset(stPreset, missingDirTarget, "full_inherit");
  assert.equal(stPreset.overrides.memory_delivery_mode, "manual");

  // Conflicting direction between target and startpoint -> conflict -> forced manual
  const conflictTarget = makeTarget({ metric: "custom", direction: 1, spDir: -1, sources: [] });
  const confRes = resolveTrustedDirection(conflictTarget, conflictTarget.startpoints[0], []);
  assert.equal(confRes.direction, null);
  assert.equal(confRes.status, "conflict");

  // Darvin manual startpoint stays untouched when direction is null; receipt direction works for Darvin
  const darvinReceiptTarget = makeTarget({
    line: "darvin",
    metric: "action_acc",
    direction: null,
    direction_source: "unknown",
    spScore: 0.7,
    sources: [
      { source_id: "run:d1", part_details: { delivery: { available: true, verified: true, metric: "action_acc", dev_score: 0.85, direction: 1 } } },
    ],
  });
  const dDir = resolveTrustedDirection(darvinReceiptTarget, darvinReceiptTarget.startpoints[0], [{ source_id: "run:d1", parts: ["delivery"] }]);
  assert.equal(dDir.direction, 1);
  assert.equal(dDir.source, "receipt");
});

// ── ⑨ Final selection status & Delivery Guard 4 lights ──

test("Item #9: Delivery guard and Gen2 cards distinguish confirmed, critical_6h, urgent_24h, pending, unknown, and not_applicable", () => {
  assert.equal(eval4Lights({ manual_selection_status: "confirmed" }).manual.cls, "ok");
  assert.equal(eval4Lights({ manual_selection_status: "critical_6h" }).manual.cls, "crit");
  assert.equal(eval4Lights({ manual_selection_status: "urgent_24h" }).manual.cls, "crit");
  assert.equal(eval4Lights({ manual_selection_status: "not_applicable" }).manual.txt, "终选 无需");

  // unknown MUST NOT fall into "终选 无需"!
  const unk = eval4Lights({ manual_selection_status: "unknown", final_selection_warnings: ["缺 deadline"] });
  assert.equal(unk.manual.cls, "warn");
  assert.match(unk.manual.txt, /未知/);
  assert.doesNotMatch(unk.manual.txt, /无需/);
  assert.match(unk.manual.tip, /缺 deadline/);

  const stripHtml = renderDeliveryGuardStrip({
    summary: { crit_count: 1, warn_count: 1, ok_count: 0, duplicate_fp_count: 0, urgent_manual_count: 1, probe_failed_count: 0, circuit_breakers_open: 0 },
    items: [
      { scope: "gen2_run", run_id: "g2-unk", manual_selection_status: "unknown", overall_level: "warn", final_selection_warnings: ["missing deadline"] },
    ],
  });
  assert.match(stripHtml, /终选 未知\/待核/);
  assert.match(stripHtml, /missing deadline/);

  const g2Html = renderGen2RunsSection(
    [
      {
        run_id: "g2-fs-warn",
        competition: "name-that-llm",
        phase: "research",
        effective_status: "running",
        final_selection_status: "urgent_24h",
        final_selection: { status: "urgent_24h", confirmed: false, warnings: ["legacy private root only"] },
      },
      {
        run_id: "g2-fs-unk",
        competition: "name-that-llm",
        phase: "research",
        effective_status: "running",
        final_selection_status: "unknown",
        final_selection: { status: "unknown", confirmed: false, warnings: ["missing deadline"] },
      },
    ],
    1796800500,
    { collapseFinished: false }
  );
  assert.match(g2Html, /24h 待终选!/);
  assert.match(g2Html, /终选待核\(未知\)/);
});

// ── Harvest is_active consumption + legacy fallback ──

test("Harvest: consumes backend boolean is_active first and falls back only when missing", () => {
  assert.equal(isHarvestJobActive({ phase: "custom_new_phase", is_active: true }), true);
  assert.equal(isHarvestJobActive({ phase: "queued", is_active: false }), false);
  assert.equal(isHarvestJobActive({ phase: "kernel_wait" }), true);
  assert.equal(isHarvestJobActive({ phase: "scored" }), false);
  assert.equal(isHarvestJobActive({ phase: "failed" }), false);
  assert.equal(isHarvestJobActive(null), false);
});

// ── Launcher preflight rendering smoke (③ legacy Host purity downgrade, ④ effective_timeouts, ② quota unknown) ──

test("Launcher render smoke: displays effective purity + legacy Host downgrade warning, effective_timeouts, and direction warning", () => {
  withMinimalDom("lonelypixel", () => {
    const container = makeStubElement("app");
    const st = createInitialLauncherState();
    st.catalog = {
      targets: [
        {
          id: "darvin-vop",
          slug: "vop294",
          name: "VOP 294",
          line: "darvin",
          runner_kind: "darvin",
          supported_params: ["start_mode", "startpoint_id", "score_timeout", "delivery_timeout", "memory_sources", "memory_delivery_mode"],
          defaults: { start_mode: "greenfield", startpoint_id: "clean", score_timeout: 120, delivery_timeout: 60, memory_sources: [], memory_delivery_mode: "manual" },
          startpoints: [{ id: "clean", label: "Clean", startpoint_kind: "clean_skeleton" }],
          capabilities: { clean_startpoint_id: "clean", supports_greenfield: true },
        },
      ],
      param_schema: [
        { key: "score_timeout", label: "打分超时", group: "time_budget", type: "number", default: 120, min: 10, max: 3600, unit: "s", lines: ["darvin"] },
        { key: "delivery_timeout", label: "交付超时", group: "time_budget", type: "number", default: 60, min: 10, max: 3600, unit: "s", lines: ["darvin"] },
      ],
      param_groups: [{ id: "time_budget", label: "时间预算" }],
    };
    st.line = "darvin";
    st.targetId = "darvin-vop";
    ensureLauncherSelection(st);
    st.preflight = {
      ok: true,
      plan_id: "lplan-test",
      plan_hash: "abc123",
      preflight_mode: "host_profile",
      purity_tag: "greenfield_pure",
      effective_purity_tag: "custom_hybrid",
      host_purity_tag: "greenfield_pure",
      purity_downgrade_warning: "旧 Host 报 greenfield_pure，实际有效降级为 custom_hybrid",
      effective_timeouts: { score_timeout: 120, delivery_timeout: 60, source: "board_contract" },
      contract_warnings: ["wheel version mismatch"],
      pool_routing_summary: {
        window_kind: "monthly",
        quota_state: "unknown",
        quota_available: null,
        roles: [{ role: "subagent", route_mode: "personal_then_rsi", legs: [{ pool: "personal", upstream_model: "gpt-6.2-sol" }] }],
      },
      memory_summary: {
        sources: [{ source_id: "run:1" }],
        delivery_mode: "manual",
        direction: null,
        direction_status: "unknown",
        direction_warning: "缺方向已回退手选",
        delivery_resolution: { reason: "回退手选" },
      },
      summary: { pass: 2, warn: 1, fail: 0 },
      checks: [],
      resolved_params: [{ key: "score_timeout", label: "打分超时", value: 120, source: "override", is_hidden: false, unit: "s" }],
      hidden_active_params: [],
      diff_from_default: [],
      mounted_readonly_files: [],
      command_preview: { workdir: "/tmp", shell_preview: "python run.py" },
    };

    st.jobsData = {
      jobs: [],
      runs: [
        {
          run_id: "g2-console-clear",
          line: "kaggle",
          phase: "sealed",
          effective_status: "completed",
          dev_champion: null,
          dev_score: 0.99,
          public_lb_verified: { score: 0 },
        },
        {
          run_id: "g2-console-wait",
          line: "kaggle",
          phase: "waiting_for_quota",
          effective_status: "running",
          heartbeat_stale: true,
        },
        {
          run_id: "g2-console-followup",
          line: "kaggle",
          phase: "platform_followup",
          effective_status: "running",
          box_stopped: true,
          holds_gpu_lease: false,
        },
      ],
    };

    renderLauncher(
      container,
      st,
      {
        applyHtml: (el, html) => {
          el.innerHTML = html;
          return true;
        },
        rerender: () => {},
      },
      1796800500
    );
    assert.match(container.innerHTML, /Host 原报 greenfield_pure/);
    assert.match(container.innerHTML, /纯净度有效降级警告/);
    assert.match(container.innerHTML, /有效时限 · 打分 <strong>120s<\/strong> · 交付 <strong>60s<\/strong>/);
    assert.match(container.innerHTML, /个人池留底 150000 分/);
    assert.match(container.innerHTML, /配额未知（不视为可用）/);
    assert.match(container.innerHTML, /缺方向已回退手选/);
    assert.match(container.innerHTML, /wheel version mismatch/);
    assert.doesNotMatch(container.innerHTML, /DEV 0\.99/);
    assert.match(container.innerHTML, /LB 0<\/span>/);
    assert.match(container.innerHTML, /等待配额/);
    assert.match(container.innerHTML, /已停箱·不占卡/);
    assert.match(container.innerHTML, /心跳延迟/);
  });
});

// ── Isolated main.js smoke without dangling timers ──

test("main.js isolated smoke: quota pill 3-state rendering, harvest is_active, and live dot without starting boot timers", async () => {
  const createdTimers = [];
  const origSetInterval = globalThis.setInterval;
  const origSetTimeout = globalThis.setTimeout;
  globalThis.__RSI_BOARD_TEST_NO_BOOT__ = true;
  globalThis.setInterval = (...args) => {
    const id = origSetInterval(...args);
    createdTimers.push({ kind: "interval", id });
    return id;
  };
  globalThis.setTimeout = (...args) => {
    const id = origSetTimeout(...args);
    createdTimers.push({ kind: "timeout", id });
    return id;
  };

  try {
    await withMinimalDomAsync("lonelypixel", async ({ byId }) => {
      const pill = makeStubElement("phanthy-quota-pill");
      const lbl = makeStubElement("phanthy-quota-lbl");
      const val = makeStubElement("phanthy-quota-val");
      const dtl = makeStubElement("phanthy-quota-detail");
      const liveDot = makeStubElement("live-dot");
      byId.set("phanthy-quota-pill", pill);
      byId.set("phanthy-quota-lbl", lbl);
      byId.set("phanthy-quota-val", val);
      byId.set("phanthy-quota-detail", dtl);
      byId.set("live-dot", liveDot);

      const mainMod = await import("../web/js/main.js");
      assert.equal(createdTimers.length, 0, "main.js must not leak boot timers in test mode");

      // Error state (available: false)
      mainMod.renderPhanthyQuotaPill({ available: false, quota_state: "error", error: "http_502" });
      assert.equal(pill.classList.contains("is-offline"), true);
      assert.equal(val.textContent, "离线 / 不可达");

      // Unknown state (available: null) -> distinct from offline and zero!
      mainMod.renderPhanthyQuotaPill({ available: null, quota_state: "unknown", total_remaining_credits: null, error: "quota_payload_unknown" });
      assert.equal(pill.classList.contains("is-warn"), true);
      assert.equal(pill.classList.contains("is-offline"), false);
      assert.equal(val.textContent, "额度未知");

      // Valid zero (available: true, remaining: 0) -> renders 0 and triggers is-crit!
      mainMod.renderPhanthyQuotaPill({
        available: true,
        quota_state: "ok",
        window_kind: "monthly",
        total_remaining_credits: 0,
        total_credits: 500000,
        utilization_pct: 100,
      });
      assert.equal(pill.classList.contains("is-crit"), true);
      assert.equal(lbl.textContent, "8789 月池");
      assert.match(val.textContent, /剩 0\/500k/);

      // Harvest is_active override
      assert.equal(mainMod.hasActiveHarvestJobs([{ phase: "queued", is_active: false }]), false);
      assert.equal(mainMod.hasActiveHarvestJobs([{ phase: "brand_new", is_active: true }]), true);

      // Live dot responds to Gen2 active runs
      mainMod.updateLiveDot({ active_count: 0, gen1_running_count: 0, gen2_active_count: 1 });
      assert.equal(liveDot.classList.contains("pulsing"), true);
      mainMod.updateLiveDot({ active_count: 1, gen1_running_count: 0, gen1_crashed_count: 1, gen2_active_count: 0 });
      assert.equal(liveDot.classList.contains("pulsing"), false);
    });
  } finally {
    for (const t of createdTimers) {
      if (t.kind === "interval") clearInterval(t.id);
      else clearTimeout(t.id);
    }
    globalThis.setInterval = origSetInterval;
    globalThis.setTimeout = origSetTimeout;
    delete globalThis.__RSI_BOARD_TEST_NO_BOOT__;
  }
});

// ── Code review regression suite (NEW-P2-1, NEW-P2-3, NEW-P1-9, BASE-P1-4, BASE-P1-5, NEW-P1-10) ──

test("NEW-P2-1: Known role-incompatible models return [] instead of falling through to custom single-pool", () => {
  const prCat = {
    model_aliases: { "pr-o-6.2-sol": "gpt-6.2-sol" },
    pool_model_map: {
      "gpt-6.2-sol": { personal: "gpt-6.2-sol", rsi_api: "gpt-6.2-sol" },
      "gpt-6.3-astra": { subscription: "gpt-6.3-astra" },
      "claude-opus-5-5": { personal: "claude-opus-5-5", rsi_api: "claude-opus-5-5" },
    },
    role_compat: {
      director: {
        "gpt-6.2-sol": ["personal_then_rsi", "rsi_only", "personal_only"],
        "gpt-6.3-astra": ["subscription_only"],
      },
      subagent: {
        "gpt-6.2-sol": ["personal_then_rsi", "rsi_only", "personal_only"],
        "claude-opus-5-5": ["personal_then_rsi", "rsi_only", "personal_only"],
      },
      alt_worker: {
        "gpt-6.2-sol": ["rsi_only"],
      },
    },
    custom_single_pool_modes: {
      director: ["rsi_only", "personal_only"],
      subagent: ["rsi_only", "personal_only"],
      visual_judge: ["rsi_only", "personal_only"],
      alt_worker: [],
    },
  };

  // Known models excluded from the role MUST return [] (never custom single-pool)
  assert.deepEqual(resolveAllowedRouteModes(prCat, "subagent", "gpt-6.3-astra"), []);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "director", "claude-opus-5-5"), []);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "alt_worker", "gpt-6.3-astra"), []);
  // Unknown role MUST also return []
  assert.deepEqual(resolveAllowedRouteModes(prCat, "unknown_role", "my-custom-model"), []);
  // Truly unknown custom model on supported role still gets role's single-pool modes
  assert.deepEqual(resolveAllowedRouteModes(prCat, "director", "my-custom-model"), ["rsi_only", "personal_only"]);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "subagent", "my-custom-model"), ["rsi_only", "personal_only"]);
  assert.deepEqual(resolveAllowedRouteModes(prCat, "alt_worker", "my-custom-model"), []);
});

test("NEW-P2-3: Resume mode prioritizes frozen resumable_runs timeouts (777/222) without false override badge", () => {
  withMinimalDom("lonelypixel", () => {
    const container = makeStubElement("app");
    const st = createInitialLauncherState();
    const target = {
      id: "kaggle:rogii2",
      slug: "rogii2",
      name: "rogii2",
      line: "kaggle",
      runner_kind: "kaggle_gen2_run",
      defaults: { start_mode: "warm", score_timeout: 300, delivery_timeout: 120 },
      effective_timeouts: { score_timeout: 300, delivery_timeout: 120 },
      supported_params: ["start_mode", "resume_run_id", "score_timeout", "delivery_timeout"],
      startpoints: [{ id: "sp0", label: "sp0" }],
      resumable_runs: [
        { run_id: "run-777", phase: "crashed", label: "run-777", score_timeout: 777, delivery_timeout: 222 },
        { run_id: "run-null-to", phase: "crashed", label: "run-null-to", score_timeout: null, delivery_timeout: null },
      ],
      capabilities: { supports_resume: true },
    };
    st.catalog = {
      lines: [{ id: "kaggle", label: "Kaggle" }],
      targets: [target],
      param_groups: [{ id: "core", label: "核心" }],
      param_schema: [
        { key: "start_mode", label: "模式", type: "select", group: "core", default: "warm", lines: ["kaggle"] },
        { key: "resume_run_id", label: "续跑", type: "select", group: "core", default: "", lines: ["kaggle"] },
        { key: "score_timeout", label: "打分时限", type: "number", group: "core", default: 300, min: 1, lines: ["kaggle"] },
        { key: "delivery_timeout", label: "交付时限", type: "number", group: "core", default: 120, min: 1, lines: ["kaggle"] },
      ],
      view_presets: { essential: ["start_mode", "resume_run_id", "score_timeout", "delivery_timeout"] },
    };
    st.line = "kaggle";
    st.targetId = "kaggle:rogii2";
    st.mode = "manual";
    st.values = { start_mode: "resume", resume_run_id: "run-777", score_timeout: 300, delivery_timeout: 120 };
    st.overrides = {};

    renderLauncher(
      container,
      st,
      { applyHtml: (el, html) => { el.innerHTML = html; return true; }, rerender: () => {} },
      1796800500
    );
    assert.ok(container.innerHTML.includes('value="777"'), "resume form renders frozen score_timeout 777");
    assert.ok(container.innerHTML.includes('value="222"'), "resume form renders frozen delivery_timeout 222");
    assert.ok(!container.innerHTML.includes("已手动覆盖"), "untouched frozen 777/222 must not be marked overridden");

    // Payload in manual+resume must NOT send stale 300/120 clobbering frozen 777/222
    const pl = buildPreflightPayload(st);
    assert.equal(pl.overrides.score_timeout, undefined);
    assert.equal(pl.values.score_timeout, 777);
    assert.equal(pl.values.delivery_timeout, 222);

    // Explicit user override still wins over frozen 777
    st.overrides.score_timeout = 999;
    const plOv = buildPreflightPayload(st);
    assert.equal(plOv.overrides.score_timeout, 999);

    // When resumable run has null frozen timeouts, cleanly falls back to target defaults (300/120)
    delete st.overrides.score_timeout;
    st.values.resume_run_id = "run-null-to";
    renderLauncher(
      container,
      st,
      { applyHtml: (el, html) => { el.innerHTML = html; return true; }, rerender: () => {} },
      1796800500
    );
    assert.ok(container.innerHTML.includes('value="300"'), "null frozen timeout falls back to target 300");
    assert.ok(container.innerHTML.includes('value="120"'), "null frozen timeout falls back to target 120");
  });
});

test("NEW-P1-9: computeOverviewRunningCount uses G3 total_running_count and deduplicates alias+run_id & newer crashed when missing", () => {
  const g1Running = [{ competition: "ntl", run_id: "R1", effective_status: "running", last_activity_epoch: 100 }];
  const g2DupRunning = [
    { competition: "name-that-llm", run_id: "R1", effective_status: "running", lifecycle_state: "active", phase: "research", updated_at: 200 },
  ];
  const g2NewerCrashed = [
    { competition: "name-that-llm", run_id: "R1", effective_status: "crashed", lifecycle_state: "crashed", phase: "exited", updated_at: 200 },
  ];
  const g2DarvinActive = [
    { competition: "action314", line: "darvin", run_id: "D1", effective_status: "running", lifecycle_state: "active", phase: "research", updated_at: 200 },
  ];

  // Authoritative G3 total_running_count always wins
  assert.equal(computeOverviewRunningCount({ total_running_count: 1, gen1_running_count: 1, gen2_active_count: 1 }, g1Running, g2DupRunning), 1);

  // Missing total_running_count: alias + run_id duplicate deduplicates to 1 (never 2!)
  assert.equal(computeOverviewRunningCount({ gen1_running_count: 1, gen2_active_count: 1 }, g1Running, g2DupRunning), 1);

  // Missing total_running_count: newer Gen2 crashed overrides stale Gen1 running -> 0 (never 1!)
  assert.equal(computeOverviewRunningCount({ gen1_running_count: 1, gen2_active_count: 0 }, g1Running, g2NewerCrashed), 0);

  // Non-Kaggle active Gen2 (Darvin) counted independently alongside overridden Kaggle crashed -> 1
  assert.equal(
    computeOverviewRunningCount({ gen1_running_count: 1, gen2_active_count: 1 }, g1Running, [...g2NewerCrashed, ...g2DarvinActive]),
    1
  );

  // Scalar-only legacy fallback (no run arrays, no total_running_count): never blindly sums overlapping gen1 + gen2
  assert.equal(computeOverviewRunningCount({ gen1_running_count: 1, gen2_active_count: 1 }), 1);
  assert.equal(computeOverviewRunningCount({ active_count: 0, gen2_active_count: 2 }), 2);
});

test("BASE-P1-4 & BASE-P1-5: authoritative sealed wins over stale phase; eval4Lights consumes nested final_selection & warnings", () => {
  // BASE-P1-4: authoritative sealed/completed must NOT be flipped to active or crashed by stale LIVE phase
  const sealedStaleResearch = getGen2LifecycleInfo({
    phase: "research",
    effective_status: "completed",
    lifecycle_state: "sealed",
    holds_gpu_lease: false,
  });
  assert.equal(sealedStaleResearch.isCompleted, true);
  assert.equal(sealedStaleResearch.isActive, false);
  assert.equal(sealedStaleResearch.isCrashed, false);

  const sealedStaleExited = getGen2LifecycleInfo({
    phase: "exited",
    effective_status: "completed",
    lifecycle_state: "sealed",
    holds_gpu_lease: false,
  });
  assert.equal(sealedStaleExited.isCompleted, true);
  assert.equal(sealedStaleExited.isCrashed, false);
  assert.equal(sealedStaleExited.isActive, false);

  // Legacy snapshot without effective_status / lifecycle_state still falls back to phase
  const legacyExited = getGen2LifecycleInfo({ phase: "exited" });
  assert.equal(legacyExited.isCrashed, true);
  assert.equal(legacyExited.isCompleted, false);

  // BASE-P1-5: rejected incomplete confirmation (critical_6h) & nested final_selection.status never drop into "无需"
  const nestedCrit = eval4Lights({
    final_selection: {
      status: "critical_6h",
      confirmed: false,
      warnings: ["run_root 确认文件缺少非空 confirmed_refs"],
    },
  });
  assert.equal(nestedCrit.manual.cls, "crit");
  assert.equal(nestedCrit.manual.txt, "6h 急需勾选!");
  assert.match(nestedCrit.manual.tip, /confirmed_refs/);

  // Missing deadline promoted to critical_6h across LIVE/BOARD renders crit badge + tooltip on Gen2 card
  const html = renderGen2RunsSection(
    [
      {
        run_id: "g2-base-p1-5",
        competition: "climx-main-track",
        phase: "sealed",
        effective_status: "completed",
        lifecycle_state: "sealed",
        final_selection_status: "critical_6h",
        final_selection: {
          status: "critical_6h",
          confirmed: false,
          deadline_missing: true,
          warnings: ["missing_competition_deadline_utc: preserved_existing_urgent_status"],
        },
      },
    ],
    1796800500,
    { collapseFinished: false }
  );
  assert.match(html, /6h 急需终选!/);
  assert.match(html, /missing_competition_deadline_utc/);
});

test("NEW-P1-10: Darvin/Kaggle startpoint or receipt direction conflict forces manual in preview and preflight payload", () => {
  const darvinTarget = {
    id: "darvin:vop294",
    slug: "vop294",
    line: "darvin",
    metric: "f1",
    direction: 1,
    supported_params: ["startpoint_id", "memory_sources", "memory_delivery_mode"],
    defaults: { startpoint_id: "champ-sp", memory_sources: [], memory_delivery_mode: "best_selected" },
    startpoints: [{ id: "champ-sp", label: "Sealed Champ", metric: "f1", direction: -1 }],
    memory_sources: [
      { source_id: "run:d-conflict", part_details: { delivery: { verified: true, metric: "f1", direction: -1 } } },
      { source_id: "run:d-status-conflict", part_details: { delivery: { verified: true, metric: "f1", direction_status: "conflict" } } },
    ],
  };

  // Startpoint direction (-1) conflicts with task direction (+1) -> conflict & forced manual
  const spConf = resolveTrustedDirection(darvinTarget, darvinTarget.startpoints[0], []);
  assert.equal(spConf.direction, null);
  assert.equal(spConf.status, "conflict");

  // Verified receipt direction (-1) conflicts with task (+1) -> conflict
  const rcConf = resolveTrustedDirection(darvinTarget, { id: "base", metric: "f1", direction: 1 }, [
    { source_id: "run:d-conflict", parts: ["delivery"] },
  ]);
  assert.equal(rcConf.direction, null);
  assert.equal(rcConf.status, "conflict");

  // Verified receipt explicit direction_status="conflict" -> conflict
  const rcStConf = resolveTrustedDirection(darvinTarget, { id: "base", metric: "f1", direction: 1 }, [
    { source_id: "run:d-status-conflict", parts: ["delivery"] },
  ]);
  assert.equal(rcStConf.direction, null);
  assert.equal(rcStConf.status, "conflict");

  // buildPreflightPayload must force memory_delivery_mode="manual" when direction conflicts
  const st = createInitialLauncherState();
  st.catalog = {
    targets: [darvinTarget],
    param_schema: [
      { key: "startpoint_id", type: "select", default: "champ-sp", lines: ["darvin"] },
      { key: "memory_sources", type: "json", default: [], lines: ["darvin"] },
      { key: "memory_delivery_mode", type: "select", default: "best_selected", lines: ["darvin"] },
    ],
  };
  st.line = "darvin";
  st.targetId = "darvin:vop294";
  st.mode = "default";
  st.overrides = { memory_delivery_mode: "best_selected" };
  const payload = buildPreflightPayload(st);
  assert.equal(payload.overrides.memory_delivery_mode, "manual");
});

// ── Consolidated Launcher & Research Frontend Behavior (migrated from inline Python Node runners) ──

test("Launcher startpoint modes (warm/greenfield/resume), payload visible_keys, and tree_writeback independence", () => {
  const prevEl = globalThis.Element;
  class FakeElement {
    constructor(attrs = {}, props = {}) {
      this._attrs = attrs;
      Object.assign(this, props);
    }
    matches(sel) {
      return sel === "[data-ln-input]" && Object.prototype.hasOwnProperty.call(this._attrs, "data-ln-input");
    }
    getAttribute(k) {
      return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null;
    }
  }
  globalThis.Element = FakeElement;
  try {
    withMinimalDom("dark", () => {
      const kaggleTarget = {
        id: "kaggle:enveda",
        line: "kaggle",
        name: "enveda",
        slug: "enveda",
        metric: "mrr25",
        tree_available: true,
        tree_source_label: "gen2-enveda-180e/u-local/TREE_NEXT.md",
        capabilities: {
          supports_greenfield: true,
          supports_resume: true,
          clean_startpoint_id: "clean:enveda-v3",
          warm_startpoint_id: "task:enveda-v3",
        },
        supported_params: ["start_mode", "startpoint_id", "resume_run_id", "dev_brief_id", "tree_enabled", "tree_writeback_enabled", "isolate_cache", "seconds", "worker"],
        defaults: { start_mode: "warm", startpoint_id: "task:enveda-v3", resume_run_id: "", dev_brief_id: "none", tree_enabled: true, tree_writeback_enabled: true, isolate_cache: false, seconds: 21600, worker: "auto" },
        startpoints: [
          { id: "task:enveda-v3", label: "enveda-v3", kind: "kaggle_task_contract", startpoint_kind: "history_carryover", t0_entry: "enveda-0531.ipynb", t0_dev_score: 0.623, metric: "mrr25", readonly_mounts: ["enveda-public", "enveda-history"], stripped_carryover_mounts: [], has_valid_seed: true },
          { id: "clean:enveda-v3", label: "clean", kind: "kaggle_clean_seed", startpoint_kind: "clean_skeleton", t0_entry: "enveda-0531.ipynb", t0_dev_score: null, metric: "mrr25", readonly_mounts: ["enveda-public"], stripped_carryover_mounts: ["enveda-history"], has_valid_seed: true },
        ],
        dev_briefs: [{ id: "u-brief:1", label: "gen2-enveda-1", source_label: "gen2-enveda-1/u-local/DEV_BRIEF_NEXT.md" }],
        resumable_runs: [{ run_id: "gen2-enveda-1", phase: "fault", worker: "gpu03", label: "gen2-enveda-1" }],
      };
      const darvinNoTreeTarget = {
        id: "darvin:ppt322",
        line: "darvin",
        name: "ppt322",
        slug: "ppt322",
        tree_available: false,
        tree_source_label: null,
        capabilities: { supports_greenfield: true, supports_resume: true, clean_startpoint_id: "darvin-clean:ppt322", warm_startpoint_id: "darvin-default:ppt322" },
        supported_params: ["start_mode", "startpoint_id", "resume_run_id", "tree_enabled", "tree_writeback_enabled", "isolate_cache"],
        defaults: { start_mode: "warm", startpoint_id: "darvin-default:ppt322", resume_run_id: "", tree_enabled: false, tree_writeback_enabled: true, isolate_cache: false },
        startpoints: [{ id: "darvin-default:ppt322", label: "ppt322", kind: "darvin_default", has_valid_seed: true }],
        dev_briefs: [],
        resumable_runs: [],
      };
      const paramSchema = [
        { key: "start_mode", label: "mode", group: "task_start", type: "select", default: "warm", tier: "essential" },
        { key: "startpoint_id", label: "sp", group: "task_start", type: "select", default: "", tier: "essential" },
        { key: "resume_run_id", label: "res", group: "task_start", type: "select", default: "", tier: "essential" },
        { key: "dev_brief_id", label: "brief", group: "task_start", type: "select", default: "none", tier: "essential" },
        { key: "tree_enabled", label: "tree", group: "task_start", type: "boolean", default: true, tier: "essential" },
        { key: "tree_writeback_enabled", label: "wb", group: "task_start", type: "boolean", default: true, tier: "standard" },
        { key: "isolate_cache", label: "iso", group: "task_start", type: "boolean", default: false, tier: "standard" },
        { key: "seconds", label: "sec", group: "time_budget", type: "number", default: 21600, tier: "essential" },
        { key: "worker", label: "worker", group: "compute_gpu", type: "select", default: "auto", tier: "essential" },
      ];
      const st = createInitialLauncherState();
      st.catalog = {
        lines: [{ id: "kaggle", label: "Kaggle", enabled: true }, { id: "darvin", label: "Darvin", enabled: true }],
        targets: [kaggleTarget, darvinNoTreeTarget],
        param_groups: [{ id: "task_start", label: "Start", order: 1 }, { id: "time_budget", label: "Time", order: 2 }, { id: "compute_gpu", label: "GPU", order: 3 }],
        param_schema: paramSchema,
        view_presets: { essential: ["start_mode", "startpoint_id", "resume_run_id", "dev_brief_id", "tree_enabled", "seconds", "worker"], standard: paramSchema.map((p) => p.key), all: paramSchema.map((p) => p.key) },
      };
      st.line = "kaggle";
      st.targetId = "kaggle:enveda";
      st.values = { ...kaggleTarget.defaults };
      st.view = { byLine: { kaggle: { preset: "essential", visibleKeys: null, savedViews: [], activeSavedViewId: null }, darvin: { preset: "essential", visibleKeys: null, savedViews: [], activeSavedViewId: null } } };

      let renderedHtml = "";
      const listeners = {};
      const container = { __lnDelegated: false, addEventListener: (ev, fn) => { listeners[ev] = fn; }, querySelector: (sel) => (sel === ".ln-page" ? {} : null) };
      const handlers = { applyHtml: (_c, h) => { renderedHtml = h; }, rerender: () => renderLauncher(container, st, handlers, 1796800000) };

      renderLauncher(container, st, handlers, 1796800000);
      assert.doesNotMatch(renderedHtml, /data-ln-unlock="startpoint_id"/);
      assert.doesNotMatch(renderedHtml, /data-ln-input="resume_run_id"/);
      const gridPart = renderedHtml.split('class="ln-groups-wrap"')[1] || "";
      assert.doesNotMatch(gridPart, /data-ln-input="startpoint_id"/);

      // Greenfield locks clean_skeleton and omits resume_run_id from visible_keys
      assert.equal(applyStartModePreset(st, kaggleTarget, "greenfield"), true);
      const gfPayload = buildPreflightPayload(st);
      assert.equal(gfPayload.overrides.start_mode, "greenfield");
      assert.equal(gfPayload.overrides.startpoint_id, "clean:enveda-v3");
      assert.ok(!gfPayload.visible_keys.includes("resume_run_id"));
      assert.match(renderStartpointPanel(st, kaggleTarget), /enveda-history/);

      // Resume clears startpoint_id override and includes resume_run_id in visible_keys & panel
      st.overrides.startpoint_id = "task:enveda-v3";
      assert.equal(applyStartModePreset(st, kaggleTarget, "resume"), true);
      assert.equal(st.overrides.resume_run_id, undefined);
      assert.equal(st.overrides.startpoint_id, undefined);
      assert.match(renderStartpointPanel(st, kaggleTarget), /data-ln-input="resume_run_id"/);
      assert.ok(buildPreflightPayload(st).visible_keys.includes("resume_run_id"));

      // Toggling tree_enabled=false does NOT clobber tree_writeback_enabled
      assert.equal(applyStartModePreset(st, kaggleTarget, "warm"), true);
      st.values.tree_writeback_enabled = true;
      delete st.overrides.tree_writeback_enabled;
      listeners.change({ target: new FakeElement({ "data-ln-input": "tree_enabled", "data-ln-type": "boolean" }, { checked: false }) });
      assert.equal(st.overrides.tree_enabled, false);
      assert.equal(st.values.tree_writeback_enabled, true);
      assert.equal(st.overrides.tree_writeback_enabled, undefined);

      // Darvin target with no resumable runs disables resume mode button in panel
      st.line = "darvin";
      st.targetId = "darvin:ppt322";
      st.values = { ...darvinNoTreeTarget.defaults };
      st.overrides = {};
      const darHtml = renderStartpointPanel(st, darvinNoTreeTarget);
      assert.match(darHtml, /data-ln-start-mode="resume"[^>]*disabled/);
    });
  } finally {
    if (prevEl === undefined) delete globalThis.Element;
    else globalThis.Element = prevEl;
  }
});

test("Launcher GPU borrow mode, wide-tier min_free validation, Darvin template rejection, and frozen concurrency resume lock", () => {
  const kaggleTarget = {
    id: "kaggle:name-that-llm",
    line: "kaggle",
    name: "name-that-llm",
    slug: "name-that-llm",
    capabilities: {
      gpu_policy: "required",
      multi_gpu: true,
      max_gpus: 4,
      min_free_gib_floor: 16,
      supports_dynamic_gpu_borrow: true,
      supports_resume: true,
      borrow_min_free_large_gib: 12,
      borrow_min_free_small_gib: 8,
    },
    supported_params: ["start_mode", "resume_run_id", "worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib", "gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs"],
    defaults: { start_mode: "warm", resume_run_id: "", worker: "auto", gpu_enabled: true, gpus: 1, gpu_indices: "", min_free_gib: 16, gpu_borrow_mode: "dedicated", gpu_borrow_allow_idle_serving: false, gpu_borrow_max_concurrent_jobs: 1 },
    startpoints: [{ id: "sp1", label: "T0", min_free_gib: 16 }],
    resumable_runs: [{ run_id: "gen2-ntl-r3", phase: "exited", worker: "gpu16", label: "r3", gpu_borrow_mode: "cpu_dynamic_borrow", gpu_borrow_allow_idle_serving: false, gpu_borrow_max_concurrent_jobs: 3 }],
    dev_briefs: [],
  };
  const darvinTarget = {
    id: "darvin:ppt322",
    line: "darvin",
    capabilities: { supports_dynamic_gpu_borrow: false, dynamic_gpu_borrow_reason: "locked v0.1.2" },
    supported_params: ["start_mode", "worker", "gpu_enabled", "gpus", "gpu_indices"],
    defaults: { start_mode: "warm", worker: "auto", gpu_enabled: true, gpus: 1, gpu_indices: "" },
    startpoints: [],
  };
  const paramSchema = [
    { key: "start_mode", group: "task_start", type: "select", default: "warm", tier: "essential" },
    { key: "resume_run_id", group: "task_start", type: "select", default: "", tier: "essential" },
    { key: "worker", group: "compute_gpu", type: "select", default: "auto", tier: "essential" },
    { key: "gpu_enabled", group: "compute_gpu", type: "boolean", default: true, tier: "essential" },
    { key: "gpus", group: "compute_gpu", type: "number", default: 1, tier: "essential" },
    { key: "gpu_indices", group: "compute_gpu", type: "string", default: "", tier: "essential" },
    { key: "min_free_gib", group: "compute_gpu", type: "number", default: 16, tier: "essential" },
    { key: "gpu_borrow_mode", group: "compute_gpu", type: "select", default: "dedicated", tier: "essential" },
    { key: "gpu_borrow_allow_idle_serving", group: "compute_gpu", type: "boolean", default: false, tier: "essential" },
    { key: "gpu_borrow_max_concurrent_jobs", label: "并发任务数", group: "compute_gpu", type: "number", default: 1, min: 1, max: 8, tier: "essential" },
  ];
  const catalog = {
    lines: [{ id: "kaggle", label: "Kaggle", enabled: true }],
    targets: [kaggleTarget, darvinTarget],
    param_schema: paramSchema,
    param_groups: [{ id: "compute_gpu", label: "GPU", order: 3 }],
    machines: { available: true, items: [] },
  };

  // 1. Incompatible Darvin borrow template rejected without mutating state
  const st1 = { catalog, line: "kaggle", targetId: kaggleTarget.id, mode: "default", values: { ...kaggleTarget.defaults }, overrides: { worker: "gpu03" }, unlockedInDefault: new Set(["worker"]), selectedTemplateId: "orig", toast: null };
  for (const badTpl of [
    { id: "b1", name: "bad-d", line: "darvin", target_id: "darvin:ppt322", mode: "manual", values: { gpu_borrow_mode: "cpu_dynamic_borrow" }, overrides: { gpu_borrow_mode: "cpu_dynamic_borrow" } },
    { id: "b2", name: "bad-d2", line: "darvin", target_id: "darvin:ppt322", mode: "default", values: {}, overrides: { gpu_borrow_allow_idle_serving: true } },
  ]) {
    assert.equal(applyNamedTemplate(st1, badTpl), false);
    assert.equal(st1.line, "kaggle");
    assert.deepEqual(st1.overrides, { worker: "gpu03" });
    assert.equal(st1.toast.kind, "crit");
  }

  // 2. Wide-tier borrow defaults (12 / floor 8 / 7.9 fail) + switching dedicated -> borrow -> dedicated restores gpus/indices/min_free_gib
  const st2 = { catalog, line: "kaggle", targetId: kaggleTarget.id, mode: "default", values: { ...kaggleTarget.defaults, worker: "gpu03", gpus: 2, gpu_indices: "5,6", min_free_gib: 24 }, overrides: { worker: "gpu03", gpus: 2, gpu_indices: "5,6", min_free_gib: 24 }, unlockedInDefault: new Set(["worker", "gpus", "gpu_indices", "min_free_gib"]) };
  assert.equal(applyGpuBorrowMode(st2, kaggleTarget, "cpu_dynamic_borrow"), true);
  assert.equal(getBorrowDefaultMinFree(st2, kaggleTarget), 12);
  assert.equal(getBorrowMinFreeFloor(st2, kaggleTarget), 8);
  assert.equal(st2.values.gpus, 0);
  assert.equal(st2.values.min_free_gib, 12);
  st2.overrides.min_free_gib = st2.values.min_free_gib = 8;
  assert.equal(validateGpuBorrowMinFree(st2, kaggleTarget).ok, true);
  st2.overrides.min_free_gib = st2.values.min_free_gib = 7.9;
  assert.equal(validateGpuBorrowMinFree(st2, kaggleTarget).ok, false);

  assert.equal(applyGpuBorrowMode(st2, kaggleTarget, "dedicated"), true);
  assert.equal(st2.values.gpus, 2);
  assert.equal(st2.values.gpu_indices, "5,6");
  assert.equal(st2.values.min_free_gib, 24);
  assert.equal(st2.values.gpu_borrow_max_concurrent_jobs, 1);

  // 3. Loading a manual borrow template and switching back to dedicated restores dedicated defaults cleanly
  const stTpl = { catalog, line: "kaggle", targetId: kaggleTarget.id, mode: "default", values: { ...kaggleTarget.defaults }, overrides: {}, unlockedInDefault: new Set() };
  assert.equal(applyNamedTemplate(stTpl, { id: "t-b", name: "borrow", line: "kaggle", target_id: kaggleTarget.id, mode: "manual", values: { gpu_borrow_mode: "cpu_dynamic_borrow", gpu_enabled: false, gpus: 0, gpu_indices: "", min_free_gib: 12 }, overrides: { gpu_borrow_mode: "cpu_dynamic_borrow", gpus: 0, gpu_indices: "", min_free_gib: 12 } }), true);
  assert.equal(applyGpuBorrowMode(stTpl, kaggleTarget, "dedicated"), true);
  assert.equal(stTpl.values.gpu_enabled, true);
  assert.equal(stTpl.values.gpus, 1);
  assert.equal(stTpl.values.min_free_gib, 16);

  // 4. Concurrency control visibility, reset, manual resume default omission, and frozen concurrency=3 UI lock
  const st3 = createInitialLauncherState();
  st3.catalog = catalog;
  st3.line = "kaggle";
  st3.targetId = kaggleTarget.id;
  st3.values = { ...kaggleTarget.defaults };
  const renderBox = () => {
    const box = { __lnBound: true, innerHTML: "", addEventListener() {} };
    renderLauncher(box, st3, { applyHtml(c, h) { c.innerHTML = h; } }, Date.now() / 1000);
    return box.innerHTML;
  };
  assert.ok(!renderBox().includes("data-ln-borrow-concurrency"));
  applyGpuBorrowMode(st3, kaggleTarget, "cpu_dynamic_borrow");
  st3.overrides.gpu_borrow_max_concurrent_jobs = st3.values.gpu_borrow_max_concurrent_jobs = 3;
  assert.ok(renderBox().includes("data-ln-borrow-concurrency"));
  applyGpuBorrowMode(st3, kaggleTarget, "dedicated");
  assert.equal(st3.values.gpu_borrow_max_concurrent_jobs, 1);

  st3.overrides.resume_run_id = "gen2-ntl-r3";
  applyStartModePreset(st3, kaggleTarget, "resume");
  const htmlRes = renderBox();
  assert.match(htmlRes, /data-ln-borrow-concurrency="1"[^>]*disabled/);
  assert.match(htmlRes, /<option value="3" selected>/);
  st3.overrides.gpu_borrow_max_concurrent_jobs = 1;
  assert.equal(buildPreflightPayload(st3).overrides.gpu_borrow_max_concurrent_jobs, 1);

  // Manual resume omits untouched form defaults
  const stMan = { catalog, line: "kaggle", targetId: kaggleTarget.id, mode: "manual", values: { ...kaggleTarget.defaults, start_mode: "resume", resume_run_id: "gen2-ntl-r3" }, overrides: { start_mode: "resume", resume_run_id: "gen2-ntl-r3" }, unlockedInDefault: new Set(["resume_run_id"]), views: { kaggle: { preset: "essential", visibleKeys: [] } } };
  const manPayload = buildPreflightPayload(stMan);
  assert.equal(manPayload.values.worker, undefined);
  assert.equal(manPayload.values.gpu_borrow_mode, undefined);
  assert.equal(manPayload.overrides.resume_run_id, "gen2-ntl-r3");
});

test("RSI Research line view wires uiState into Gen 2 AI summary card behaviorally", () => {
  const html = renderRsiResearchLineView(
    { tasks: [], updated_at: 1800000000 },
    [{ run_id: "gen2-res-1", competition: "traffic", phase: "research", effective_status: "running", worker: "gpu16" }],
    1800000010,
    {
      runAiSummaryCache: {
        "gen2-res-1": {
          open: true,
          data: { cached: true, stale: false, summary: { health: "healthy", health_label: "正常推进", headline: "RESEARCH_AI_HEADLINE_OK" } },
        },
      },
    },
  );
  assert.match(html, /RESEARCH_AI_HEADLINE_OK/);
});

test("Item #467: classifyPiUltraStatus & launcher service strip render Pi Google AI Ultra ok, expiring_soon, and expired+AGY fallback across themes (incl. Ardor)", () => {
  const ok = classifyPiUltraStatus({
    ready: true,
    state: "ok",
    elapsed_days: 1.2,
    remaining_days: 5.8,
    relogin_command: "/mnt/zt/disk4/runtimes/pi-1.10.0/bin/pi auth login google-ai-ultra --no-browser",
    fallback_active: false,
  });
  assert.equal(ok.level, "ok");
  assert.match(ok.shortText, /剩 5\.8天/);

  const expSoon = classifyPiUltraStatus({
    ready: true,
    state: "expiring_soon",
    elapsed_days: 6.3,
    remaining_days: 0.7,
    fallback_active: false,
  });
  assert.equal(expSoon.level, "warn");
  assert.match(expSoon.shortText, /需续登/);
  assert.match(expSoon.tooltip, /pi auth login google-ai-ultra --no-browser/);

  const expiredFallback = classifyPiUltraStatus({
    ready: false,
    state: "expired_or_unlinked",
    check_reason: "invalid_grant",
    fallback_active: true,
    active_fallback_alert: { reason: "invalid_grant", run_id: "gen2-smoke-1", ts_iso: "2026-12-16T00:00:00Z" },
  });
  assert.equal(expiredFallback.level, "crit");
  assert.match(expiredFallback.shortText, /借用 AGY/);
  assert.match(expiredFallback.tooltip, /gen2-smoke-1/);

  const hardExpired = classifyPiUltraStatus({
    ready: false,
    state: "expired",
    check_reason: "hard_7d_window_expired",
    elapsed_days: 7.05,
    remaining_days: 0,
    fallback_active: false,
  });
  assert.equal(hardExpired.state, "expired");
  assert.equal(hardExpired.ready, false);
  assert.equal(hardExpired.level, "warn");
  assert.match(hardExpired.shortText, /未登录 \/ 已过期/);

  const probeErr = classifyPiUltraStatus({
    ready: false,
    state: "probe_error",
    check_reason: "probe_timeout_15s",
    fallback_active: false,
  });
  assert.equal(probeErr.state, "probe_error");
  assert.equal(probeErr.level, "offline");
  assert.match(probeErr.shortText, /探针超时/);

  // Verify launcher service strip renders Pi Google AI Ultra pill under Ardor theme and prefers live st.piUltraStatus over stale st.catalog.services.pi_ultra
  withMinimalDom("ardor", () => {
    const c = makeStubElement("app");
    const st = createInitialLauncherState();
    st.catalog = {
      lines: [{ id: "kaggle", label: "Kaggle", enabled: true }],
      targets: [
        {
          id: "t1",
          line: "kaggle",
          name: "Demo",
          slug: "demo",
          supported_params: ["start_mode"],
          defaults: { start_mode: "warm" },
          startpoints: [{ id: "sp1", label: "SP1", startpoint_kind: "clean_skeleton" }],
          profiles: { models: [], gateway_profiles: [], search_profiles: [] },
        },
      ],
      param_groups: [{ id: "task_start", label: "任务" }],
      param_schema: [{ key: "start_mode", label: "方式", group: "task_start", type: "select", default: "warm", lines: ["kaggle"], tier: "essential", options: [{ value: "warm", label: "warm" }] }],
      services: {
        deep_research: { ok: true },
        cockpit: { ok: true },
        systemd_user: { ok: true, state: "running" },
        kaggle_python: { ok: true, version: "3.13" },
        darvin_python: { ok: true, version: "3.13" },
        pi_ultra: {
          ready: false,
          state: "expired_or_unlinked",
          check_reason: "credentials_not_configured",
          fallback_active: true,
          active_fallback_alert: { reason: "credentials_not_configured", run_id: "run-ardor" },
          relogin_command: "/mnt/zt/disk4/runtimes/pi-1.10.0/bin/pi auth login google-ai-ultra --no-browser",
        },
      },
      machines: { cockpit_available: true, items: [] },
    };
    st.line = "kaggle";
    st.targetId = "t1";
    renderLauncher(c, st, { applyHtml: (el, h) => { el.innerHTML = h; } }, 1797000000);
    assert.match(c.innerHTML, /Pi Google AI Ultra/);
    assert.match(c.innerHTML, /is-crit/);
    assert.match(c.innerHTML, /借用 AGY/);

    // Live uiState.piUltraStatus update (re-login recovery) immediately overrides stale st.catalog.services.pi_ultra!
    st.piUltraStatus = {
      ready: true,
      state: "ok",
      elapsed_days: 0.0,
      remaining_days: 7.0,
      fallback_active: false,
      active_fallback_alert: null,
      fetched_at: 1797000100,
    };
    renderLauncher(c, st, { applyHtml: (el, h) => { el.innerHTML = h; } }, 1797000100);
    assert.match(c.innerHTML, /data-svc="pi-ultra"/);
    assert.match(c.innerHTML, /有效 · 剩 7天/);
    assert.doesNotMatch(c.innerHTML, /借用 AGY/);
  });
});
