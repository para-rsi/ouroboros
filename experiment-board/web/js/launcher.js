import { experimentLink } from "./experiments.js?v=20261213-336-337";
import {
  classifyPiUltraStatus,
  defaultQuotaReserve,
  escapeHtml,
  extractGen2Scores,
  fmtDuration,
  fmtRelativeAgo,
  fmtScore,
  getGen2LifecycleInfo,
  shortComp,
} from "./format.js?v=20261213-336-337";

const VIEWS_STORAGE_KEY = "rsi-board-launcher-views-v2";

export const STARTPOINT_PANEL_KEYS = new Set([
  "start_mode",
  "startpoint_id",
  "resume_run_id",
  "dev_brief_id",
  "tree_source_id",
  "tree_enabled",
  "tree_writeback_enabled",
  "isolate_cache",
  "memory_sources",
  "memory_delivery_mode",
  "context_auto_compact",
  "context_reset_interval_min",
  "context_reset_context_tokens",
  "post_run_auto_u_local",
  "post_run_save_assets",
  "post_run_notify",
  "default_skills",
]);

const MEMORY_PART_META = [
  { key: "delivery", short: "冠", label: "交付" },
  { key: "brief", short: "结", label: "结算简报" },
  { key: "tree", short: "树", label: "经验树" },
  { key: "materials", short: "料", label: "历史材料" },
  { key: "skills", short: "技", label: "专用 Skill" },
];

function defaultLineView() {
  return {
    preset: "essential",
    visibleKeys: null,
    savedViews: [],
    activeSavedViewId: null,
  };
}

function normalizeLineView(raw) {
  const fb = defaultLineView();
  if (!raw || typeof raw !== "object") return fb;
  const preset = ["essential", "standard", "all", "custom", "saved"].includes(raw.preset)
    ? raw.preset
    : "essential";
  const visibleKeys = Array.isArray(raw.visibleKeys)
    ? Array.from(new Set(raw.visibleKeys.filter((x) => typeof x === "string" && x.trim())))
    : null;
  const savedViews = Array.isArray(raw.savedViews)
    ? raw.savedViews
        .filter((v) => v && typeof v.id === "string" && typeof v.name === "string" && Array.isArray(v.keys))
        .map((v) => ({
          id: v.id,
          name: v.name.trim().slice(0, 24) || "自定义视图",
          keys: Array.from(new Set(v.keys.filter((x) => typeof x === "string" && x.trim()))),
        }))
    : [];
  const activeSavedViewId =
    typeof raw.activeSavedViewId === "string" && savedViews.some((v) => v.id === raw.activeSavedViewId)
      ? raw.activeSavedViewId
      : null;
  return { preset, visibleKeys, savedViews, activeSavedViewId };
}

export function loadLauncherViewState() {
  const fallback = {
    byLine: {
      kaggle: defaultLineView(),
      darvin: defaultLineView(),
    },
  };
  try {
    const raw = localStorage.getItem(VIEWS_STORAGE_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return fallback;
    if (parsed.byLine && typeof parsed.byLine === "object") {
      return {
        byLine: {
          kaggle: normalizeLineView(parsed.byLine.kaggle),
          darvin: normalizeLineView(parsed.byLine.darvin),
        },
      };
    }
    return fallback;
  } catch {
    return fallback;
  }
}

export function saveLauncherViewState(viewState) {
  try {
    const byLine = (viewState && viewState.byLine) || {};
    localStorage.setItem(
      VIEWS_STORAGE_KEY,
      JSON.stringify({
        byLine: {
          kaggle: normalizeLineView(byLine.kaggle),
          darvin: normalizeLineView(byLine.darvin),
        },
      })
    );
  } catch {
    // ignore storage errors
  }
}

function getLineView(st, line) {
  const l = line === "darvin" ? "darvin" : "kaggle";
  if (!st.view || !st.view.byLine) {
    st.view = loadLauncherViewState();
  }
  if (!st.view.byLine[l]) {
    st.view.byLine[l] = defaultLineView();
  }
  return st.view.byLine[l];
}

export function syncServerViewsToState(st, serverViews) {
  if (!serverViews || typeof serverViews !== "object" || !serverViews.by_line) return;
  const convert = (raw) => {
    if (!raw || typeof raw !== "object") return defaultLineView();
    return normalizeLineView({
      preset: raw.preset || "essential",
      visibleKeys: Array.isArray(raw.visible_keys) ? raw.visible_keys : null,
      activeSavedViewId: raw.active_view_id || null,
      savedViews: Array.isArray(raw.saved_views) ? raw.saved_views : [],
    });
  };
  st.view = {
    byLine: {
      kaggle: convert(serverViews.by_line.kaggle),
      darvin: convert(serverViews.by_line.darvin),
    },
  };
  saveLauncherViewState(st.view);
}

export function createInitialLauncherState() {
  return {
    catalog: null,
    piUltraStatus: null,
    jobsData: null,
    alertsData: { unread_count: 0, alerts: [] },
    templates: [],
    selectedTemplateId: "",
    templateSaveName: "",
    templateSaveDesc: "",
    auth: {
      auth_required: true,
      loopback_only: false,
      configured: true,
      unlocked: false,
      checking: false,
      tokenInput: "",
      error: null,
      promptOpen: false,
    },
    line: "kaggle",
    targetId: "",
    mode: "default", // "default" | "manual"
    values: {},
    overrides: {},
    unlockedInDefault: new Set(),
    view: loadLauncherViewState(),
    formSeq: 0,
    drawerOpen: false,
    drawerSearch: "",
    drawerSaveName: "",
    hiddenSummaryOpen: false,
    openingPreviewOpen: true,
    mountedFilesOpen: false,
    preflight: null,
    preflightLoading: false,
    preflightError: null,
    allowWarnings: false,
    starting: false,
    startResult: null,
    startError: null,
    toast: null,
    noteModal: null, // { runId, text, sending, error }
    stopModal: null, // { runId, unitName, runDir, stopModeLabel, stopModeDetail, stopSignal, canStop, stopDisabledReason, reason, confirmChecked, sending, error }
    contextResetModal: null, // { runId, loading, sending, error, statusData, canReset, disabledReason }
    mainAckModal: null, // { accountInfo, accounts, targetName, confirmChecked, typedText, sending, error }
    pendingPrefill: null,
    memPartGlobals: { delivery: true, brief: true, tree: true, materials: true, skills: true },
    memAdvOpen: false,
    ctxPanelOpen: false,
    legacySingleOpen: false,
  };
}

function getTarget(st) {
  const targets = (st.catalog && st.catalog.targets) || [];
  let t = targets.find((x) => x.id === st.targetId && x.line === st.line);
  if (!t) t = targets.find((x) => x.line === st.line) || targets[0] || null;
  return t;
}

function getEffectiveStartMode(st, target) {
  if (!target) return "warm";
  const raw =
    Object.prototype.hasOwnProperty.call(st.overrides || {}, "start_mode")
      ? st.overrides.start_mode
      : st.mode === "manual" && Object.prototype.hasOwnProperty.call(st.values || {}, "start_mode")
        ? st.values.start_mode
        : (target.defaults && target.defaults.start_mode) || "warm";
  const sm = String(raw || "warm");
  return sm === "greenfield" || sm === "resume" ? sm : "warm";
}

function getSelectedResumableRun(st, target) {
  if (!target || getEffectiveStartMode(st, target) !== "resume") return null;
  const resRuns = Array.isArray(target.resumable_runs) ? target.resumable_runs : [];
  if (!resRuns.length) return null;
  const rid = String(
    (Object.prototype.hasOwnProperty.call(st.overrides || {}, "resume_run_id")
      ? st.overrides.resume_run_id
      : st.values && Object.prototype.hasOwnProperty.call(st.values, "resume_run_id")
        ? st.values.resume_run_id
        : target.defaults && target.defaults.resume_run_id) || ""
  ).trim();
  return resRuns.find((r) => r && r.run_id === rid) || null;
}

function getResumableRunTimeout(resRun, key) {
  if (!resRun || (key !== "score_timeout" && key !== "delivery_timeout")) return null;
  const lp = resRun.launch_policy && typeof resRun.launch_policy === "object" ? resRun.launch_policy : null;
  const candidates = [
    Object.prototype.hasOwnProperty.call(resRun, key) ? resRun[key] : undefined,
    lp ? lp[key] : undefined,
    lp && lp.timing_budget && typeof lp.timing_budget === "object" ? lp.timing_budget[key] : undefined,
    resRun.effective_timeouts && typeof resRun.effective_timeouts === "object" ? resRun.effective_timeouts[key] : undefined,
    resRun.timeouts && typeof resRun.timeouts === "object" ? resRun.timeouts[key] : undefined,
  ];
  for (const v of candidates) {
    if (typeof v === "number" && Number.isFinite(v) && Number.isInteger(v) && v > 0) return v;
  }
  return null;
}

function syncResumeGpuBorrowValues(st, target) {
  const resRun = getSelectedResumableRun(st, target);
  if (!resRun) return;
  for (const k of ["gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs"]) {
    delete st.overrides[k];
    st.unlockedInDefault.delete(k);
    if (Object.prototype.hasOwnProperty.call(resRun, k) && resRun[k] !== undefined && resRun[k] !== null) {
      st.values[k] = resRun[k];
    }
  }
  for (const k of ["score_timeout", "delivery_timeout"]) {
    delete st.overrides[k];
    st.unlockedInDefault.delete(k);
    const frozenVal = getResumableRunTimeout(resRun, k);
    if (frozenVal !== null) {
      st.values[k] = frozenVal;
    }
  }
}

function getSelectedStartpoint(st, target) {
  if (!target) return null;
  const sps = target.startpoints || [];
  const caps = target.capabilities || {};
  const mode = getEffectiveStartMode(st, target);
  const chosenId =
    Object.prototype.hasOwnProperty.call(st.overrides || {}, "startpoint_id")
      ? st.overrides.startpoint_id
      : mode === "greenfield" && caps.clean_startpoint_id
        ? caps.clean_startpoint_id
        : (st.mode === "manual" && Object.prototype.hasOwnProperty.call(st.values || {}, "startpoint_id")
            ? st.values.startpoint_id
            : target.defaults && target.defaults.startpoint_id);
  return sps.find((sp) => sp.id === chosenId) || sps[0] || null;
}

export function ensureLauncherSelection(st) {
  const targets = (st.catalog && st.catalog.targets) || [];
  if (!targets.length) return null;
  let target = targets.find((x) => x.id === st.targetId && x.line === st.line);
  if (!target) {
    target = targets.find((x) => x.line === st.line) || targets[0];
    if (target) {
      st.line = target.line;
      st.targetId = target.id;
      st.values = { ...(target.defaults || {}) };
      st.overrides = {};
      st.unlockedInDefault = new Set();
      st.preflight = null;
      st.preflightError = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
    }
  }
  return target;
}

function findConsoleRun(st, runId) {
  const runs = (st.jobsData && Array.isArray(st.jobsData.runs) && st.jobsData.runs) || [];
  return runs.find((r) => r && r.run_id === runId) || null;
}

function buildStopModalState(st, runId) {
  const r = findConsoleRun(st, runId);
  const canStop = r ? Boolean(r.can_stop) : false;
  return {
    runId,
    unitName: (r && r.unit_name) || "",
    runDir: (r && r.run_dir) || "",
    stopModeLabel: (r && r.stop_mode_label) || "托管停止",
    stopModeDetail:
      (r && r.stop_mode_detail) ||
      "仅支持停止由本面板通过 systemd-run --user 启动并精确绑定 unit 的活动运行。",
    stopSignal: (r && r.stop_signal) || "SIGTERM",
    canStop,
    stopDisabledReason:
      (r && r.stop_disabled_reason) ||
      (!r ? "控制台暂未查询到该运行的托管 unit，请先刷新控制台。" : "非面板托管运行，为防误杀暂不支持前端停机"),
    reason: "owner_board_stop",
    confirmChecked: false,
    sending: false,
    error: null,
  };
}

function buildContextResetModalState(st, runId) {
  const r = findConsoleRun(st, runId);
  const canReset = r ? Boolean(r.can_context_reset) : false;
  return {
    runId,
    canReset,
    disabledReason:
      (r && r.context_reset_disabled_reason) ||
      (!r ? "控制台暂未查询到该运行状态，请点击刷新状态。" : "该轮由旧版运行器启动（无 can_context_reset 能力位），不支持手动清空对话"),
    statusData: (r && r.context_status) || null,
    loading: false,
    sending: false,
    error: null,
  };
}

export function applyLauncherPrefill(st, prefill) {
  if (!prefill || !st.catalog) return;
  const targets = st.catalog.targets || [];
  const wantLine = String(prefill.line || "").trim().toLowerCase();
  const wantComp = String(prefill.competition || "").trim().toLowerCase();
  const wantRunId = String(prefill.runId || "").trim();
  const action = String(prefill.action || "fresh").trim().toLowerCase();

  if (wantLine === "research") {
    st.toast = {
      kind: "warn",
      text: `运行 ${wantRunId || wantComp || ""} 属于 RSI 研究 / Traffic 线，本阶段启动器暂仅开放 Kaggle + Darvin 实盘。`,
    };
    return;
  }

  let matched = null;
  if (wantRunId) {
    matched = targets.find((t) =>
      (t.resumable_runs || []).some((r) => r.run_id === wantRunId)
    );
  }
  if (!matched && wantComp) {
    matched = targets.find(
      (t) =>
        (!wantLine || t.line === wantLine) &&
        (String(t.slug || "").toLowerCase() === wantComp ||
          String(t.name || "").toLowerCase().includes(wantComp) ||
          wantComp.includes(String(t.slug || "").toLowerCase()))
    );
  }
  // Never blindly prefill the first target when a specific run or competition failed to match!
  if (!matched && (wantComp || wantRunId) && action !== "note" && action !== "stop" && action !== "context_reset") {
    st.toast = {
      kind: "warn",
      text: `未在当前启动目录匹配到目标「${wantComp || wantRunId}」，请手动选择对应分线与赛题。`,
    };
    return;
  }
  if (!matched && wantLine && !wantComp && !wantRunId) {
    matched = targets.find((t) => t.line === wantLine);
  }

  if (matched) {
    st.line = matched.line;
    st.targetId = matched.id;
    st.values = { ...(matched.defaults || {}) };
    st.overrides = {};
    st.unlockedInDefault = new Set();
    st.preflight = null;
    st.preflightError = null;
    st.allowWarnings = false;
    st.formSeq = (st.formSeq || 0) + 1;

    const isResumable =
      wantRunId && (matched.resumable_runs || []).some((r) => r.run_id === wantRunId);
    if (action === "resume" && isResumable) {
      st.overrides.start_mode = "resume";
      st.overrides.resume_run_id = wantRunId;
      st.values.start_mode = "resume";
      st.values.resume_run_id = wantRunId;
      if ((matched.supported_params || []).includes("dev_brief_id")) st.values.dev_brief_id = "none";
      st.unlockedInDefault.add("start_mode");
      st.unlockedInDefault.add("resume_run_id");
      syncResumeGpuBorrowValues(st, matched);
      const modeLbl = (matched.capabilities && matched.capabilities.resume_mode_label) || "原地续跑";
      st.toast = {
        kind: "ok",
        text: `已预填 ${modeLbl} 目标：${wantRunId}`,
      };
    } else if (wantRunId) {
      // Bind matching startpoint by round/run_id when available, plus matching U-Local DEV_BRIEF_NEXT.md
      const lowRid = wantRunId.toLowerCase();
      const spMatch = (matched.startpoints || []).find((sp) => {
        const rd = String(sp.round_id || "").toLowerCase();
        return rd && lowRid.includes(rd);
      });
      if (spMatch && spMatch.id !== st.values.startpoint_id) {
        st.overrides.startpoint_id = spMatch.id;
        st.values.startpoint_id = spMatch.id;
        st.unlockedInDefault.add("startpoint_id");
      }
      const uBrief = (matched.dev_briefs || []).find(
        (b) => String(b.source_label || "").split("/")[0].toLowerCase() === lowRid
      );
      if (uBrief) {
        st.overrides.dev_brief_id = uBrief.id;
        st.values.dev_brief_id = uBrief.id;
        st.unlockedInDefault.add("dev_brief_id");
      }
      st.toast = {
        kind: "ok",
        text: `已基于历史 Run ${wantRunId} 载入 ${matched.name}${spMatch ? `（已绑定起点 ${spMatch.round_id || spMatch.id}）` : ""}${uBrief ? "，并带入历史复盘笔记" : ""}`,
      };
    }
  }

  if (action === "note" && wantRunId) {
    st.noteModal = { runId: wantRunId, text: "", sending: false, error: null };
  } else if (action === "stop" && wantRunId) {
    st.stopModal = buildStopModalState(st, wantRunId);
  } else if (action === "context_reset" && wantRunId) {
    st.contextResetModal = buildContextResetModalState(st, wantRunId);
  }
}

function getSupportedSchema(st, target) {
  const schema = (st.catalog && st.catalog.param_schema) || [];
  if (!target) return [];
  const sup = new Set(target.supported_params || []);
  return schema.filter((p) => sup.has(p.key));
}

export function getEffectiveVisibleKeys(st, target) {
  const supported = getSupportedSchema(st, target);
  const supSet = new Set(supported.map((p) => p.key));
  const presets = (st.catalog && st.catalog.view_presets) || {};
  const lineView = getLineView(st, target ? target.line : st.line);

  if (lineView.preset === "all") {
    return supported.map((p) => p.key);
  }
  if (lineView.preset === "standard" && Array.isArray(presets.standard)) {
    return presets.standard.filter((k) => supSet.has(k));
  }
  if (lineView.preset === "essential" && Array.isArray(presets.essential)) {
    return presets.essential.filter((k) => supSet.has(k));
  }
  if (lineView.preset === "saved" && lineView.activeSavedViewId) {
    const found = (lineView.savedViews || []).find((v) => v.id === lineView.activeSavedViewId);
    if (found) return found.keys.filter((k) => supSet.has(k));
  }
  // Explicitly preserve empty custom visibleKeys (`[]`) without bouncing back to essential!
  if (lineView.preset === "custom" && Array.isArray(lineView.visibleKeys)) {
    return lineView.visibleKeys.filter((k) => supSet.has(k));
  }
  if (Array.isArray(lineView.visibleKeys)) {
    return lineView.visibleKeys.filter((k) => supSet.has(k));
  }
  return supported.filter((p) => p.tier === "essential").map((p) => p.key);
}

function getStartpointActiveVisibleKeys(st, target) {
  if (!target) return [];
  const supSet = new Set(target.supported_params || []);
  const mode = getEffectiveStartMode(st, target);
  const out = [];
  for (const k of STARTPOINT_PANEL_KEYS) {
    if (!supSet.has(k)) continue;
    if (k === "resume_run_id" && mode !== "resume") continue;
    out.push(k);
  }
  return out;
}

function syncPreflightVisibility(st, target) {
  if (!st.preflight || !target || st.preflight.target_id !== target.id) return;
  const formVisible = getEffectiveVisibleKeys(st, target).filter((k) => !STARTPOINT_PANEL_KEYS.has(k));
  const visSet = new Set([...formVisible, ...getStartpointActiveVisibleKeys(st, target)]);
  const list = Array.isArray(st.preflight.resolved_params) ? st.preflight.resolved_params : [];
  for (const p of list) {
    p.is_hidden = !visSet.has(p.key);
  }
  st.preflight.hidden_active_params = list.filter((p) => p.is_hidden);
}

const AGY_FORBIDDEN_RE = /(?:antigravity|\bagy\b|agy[-_]|[-_]agy)/i;
const FALLBACK_MODEL_ALIASES = {
  "pr-o-6.2-sol": "gpt-6.2-sol",
  "phanrouter-pr-o-6.2-sol": "gpt-6.2-sol",
};

export function isAgyForbiddenIdentifier(value) {
  if (!value) return false;
  return AGY_FORBIDDEN_RE.test(String(value).trim());
}

export function resolveAllowedRouteModes(prCat, role, rawModel) {
  const modelText = String(rawModel || "").trim();
  if (!modelText || isAgyForbiddenIdentifier(modelText)) return [];
  const roleKey = String(role || "").trim().toLowerCase();
  if (!roleKey) return [];
  const aliases = (prCat && prCat.model_aliases) || {};
  const lower = modelText.toLowerCase();
  const canon = aliases[lower] || FALLBACK_MODEL_ALIASES[lower] || modelText;
  if (isAgyForbiddenIdentifier(canon)) return [];
  const hasRoleCompat = Boolean(prCat && prCat.role_compat && typeof prCat.role_compat === "object");
  const roleTable = hasRoleCompat ? prCat.role_compat[roleKey] : null;
  if (hasRoleCompat && !roleTable) return [];
  if (roleTable && Object.prototype.hasOwnProperty.call(roleTable, canon)) {
    const modes = roleTable[canon];
    return Array.isArray(modes) ? modes.slice() : [];
  }
  // Known model explicitly excluded from this role must NOT fall through into custom single-pool modes.
  const knownModels = prCat && prCat.pool_model_map;
  if (knownModels && typeof knownModels === "object" && Object.prototype.hasOwnProperty.call(knownModels, canon)) {
    return [];
  }
  if (roleKey === "alt_worker") return [];
  const rawCustom = prCat && prCat.custom_single_pool_modes;
  if (rawCustom && typeof rawCustom === "object" && !Array.isArray(rawCustom)) {
    const roleCustom = rawCustom[roleKey];
    if (Array.isArray(roleCustom)) return roleCustom.slice();
    return [];
  }
  if (Array.isArray(rawCustom) && rawCustom.length) {
    return rawCustom.slice();
  }
  return ["rsi_only", "personal_only"];
}

export function validatePositiveIntTimeout(val, param = null) {
  if (typeof val === "boolean" || val === null || val === undefined || val === "") {
    return { ok: false, value: null, message: "时限必须为正整数（拒绝空值或布尔值）" };
  }
  if (typeof val !== "number" || !Number.isFinite(val) || !Number.isInteger(val)) {
    return { ok: false, value: null, message: `时限必须为整数，当前值 ${String(val)} 非法` };
  }
  if (val <= 0) {
    return { ok: false, value: null, message: `时限必须 > 0，当前值 ${val} 非法` };
  }
  const minVal = param && typeof param.min === "number" ? param.min : 1;
  const maxVal = param && typeof param.max === "number" ? param.max : null;
  if (val < minVal) {
    return { ok: false, value: null, message: `时限不可低于下限 ${minVal}s（当前 ${val}s）` };
  }
  if (maxVal !== null && val > maxVal) {
    return { ok: false, value: null, message: `时限不可超过上限 ${maxVal}s（当前 ${val}s）` };
  }
  return { ok: true, value: val, message: "" };
}

export function normalizeExplicitDirection(raw) {
  if (raw === 1 || raw === -1) return raw;
  if (typeof raw === "boolean" || raw === null || raw === undefined) return null;
  if (typeof raw === "number") return null;
  const s = String(raw).trim().toLowerCase();
  if (s === "1" || s === "+1" || s === "max" || s === "maximize" || s === "higher" || s === "higher_is_better") {
    return 1;
  }
  if (s === "-1" || s === "min" || s === "minimize" || s === "lower" || s === "lower_is_better") {
    return -1;
  }
  return null;
}

export function resolveTrustedDirection(target, sp, selectedSources = []) {
  const conflict = (warning) => ({ direction: null, status: "conflict", source: "conflict", warning });
  const hasConflictFlag = (o) =>
    Boolean(
      o &&
        (String(o.direction_source || "").trim().toLowerCase() === "conflict" ||
          String(o.direction_status || "").trim().toLowerCase() === "conflict")
    );
  const spSrc = String((sp && sp.direction_source) || "").trim().toLowerCase();
  const tgSrc = String((target && target.direction_source) || "").trim().toLowerCase();
  if (hasConflictFlag(sp) || hasConflictFlag(target)) {
    return conflict(
      (sp && sp.direction_warning) ||
        (target && target.direction_warning) ||
        "任务与校验锁指标方向冲突，已关闭自动择优并回退手动指定起点。"
    );
  }

  const spDir = normalizeExplicitDirection(sp && sp.direction);
  const tgDir = normalizeExplicitDirection(target && target.direction);
  if (spDir !== null && tgDir !== null && spDir !== tgDir) {
    return conflict("起点与任务声明的指标方向冲突，已关闭自动择优并回退手动指定起点。");
  }

  let trustedDir = spDir !== null ? spDir : tgDir;
  let trustedSource = spDir !== null ? spSrc || "startpoint" : tgDir !== null ? tgSrc || "contract" : "unknown";

  const baseMetric = String((sp && sp.metric) || (target && target.metric) || "").trim().toLowerCase();
  const srcById = new Map(((target && target.memory_sources) || []).map((s) => [s.source_id, s]));
  const receiptDirs = new Set();
  for (const entry of Array.isArray(selectedSources) ? selectedSources : []) {
    if (!entry || !(entry.parts || []).includes("delivery")) continue;
    const src = srcById.get(entry.source_id);
    if (!src) continue;
    const d = (src.part_details && src.part_details.delivery) || {};
    if (!d.verified) continue;
    if (baseMetric && d.metric && String(d.metric).trim().toLowerCase() !== baseMetric) continue;
    if (hasConflictFlag(d)) {
      return conflict(d.direction_warning || "历史交付回执方向冲突，已关闭自动择优并回退手动指定起点。");
    }
    const rDir = normalizeExplicitDirection(d.direction);
    if (rDir !== null) receiptDirs.add(rDir);
  }

  if (receiptDirs.size > 1) {
    return conflict("多条历史交付回执的指标方向互相矛盾，已关闭自动择优并回退手动指定起点。");
  }
  if (receiptDirs.size === 1) {
    const onlyReceiptDir = Array.from(receiptDirs)[0];
    if (trustedDir !== null && onlyReceiptDir !== trustedDir) {
      return conflict("历史交付回执方向与任务/起点方向冲突，已关闭自动择优并回退手动指定起点。");
    }
    if (trustedDir === null && target && target.line === "darvin") {
      trustedDir = onlyReceiptDir;
      trustedSource = "receipt";
    }
  }

  if (trustedDir === null) {
    return {
      direction: null,
      status: "unknown",
      source: "unknown",
      warning:
        (sp && sp.direction_warning) ||
        (target && target.direction_warning) ||
        "缺少可信显式指标方向（direction），已关闭自动择优并回退手动指定起点（禁止按指标名猜测）。",
    };
  }

  return { direction: trustedDir, status: "trusted", source: trustedSource, warning: null };
}

function resolveEffectiveDeliveryMode(target, sp, selectedSources, rawMode) {
  const mode = String(rawMode || "manual");
  if (mode !== "best_selected") return { mode, dirInfo: null, forcedManual: false };
  const dirInfo = resolveTrustedDirection(target, sp, selectedSources);
  if (dirInfo.direction === null) return { mode: "manual", dirInfo, forcedManual: true };
  return { mode: "best_selected", dirInfo, forcedManual: false };
}

function getModelEffortConstraints(st, rawModel) {
  const raw = String(rawModel || "").trim();
  if (!raw) return null;
  const prCat = st && st.catalog && st.catalog.pool_routing_catalog;
  const aliases = (prCat && prCat.model_aliases) || {};
  const canon = aliases[raw.toLowerCase()] || raw;
  const spec = prCat && prCat.model_specs && prCat.model_specs[canon];
  if (spec && Array.isArray(spec.reasoning_efforts) && spec.reasoning_efforts.length) {
    if (!spec.reasoning_efforts.includes("none")) {
      return {
        efforts: spec.reasoning_efforts,
        defaultEffort: spec.default_reasoning_effort || spec.reasoning_efforts[0],
      };
    }
    return null;
  }
  if (canon.toLowerCase() === "deepseek-v4.1-flash-1214") {
    return { efforts: ["low", "high", "max"], defaultEffort: "low" };
  }
  return null;
}

function normalizeEffortForModel(st, rawModel, effort) {
  const cons = getModelEffortConstraints(st, rawModel);
  if (!cons) return effort;
  const low = String(effort || "").trim().toLowerCase();
  if (cons.efforts.includes(low)) return low;
  if (low === "xhigh" && cons.efforts.includes("high")) return "high";
  return cons.defaultEffort || "low";
}

function getParamOptions(st, param, target) {
  if (!target) return param.options || [];
  const caps = target.capabilities || {};
  if (param.key === "start_mode") {
    const resumeLbl = caps.resume_mode_label && String(caps.resume_mode_label).includes("延续")
      ? "新建延续目录 (resume)"
      : "接续中断的运行 (resume)";
    const canGreenfield = caps.supports_greenfield !== false;
    const canResumeTarget = caps.supports_resume !== false && (target.supported_params || []).includes("resume_run_id");
    const baseOpts = [
      { value: "warm", label: "基于已有起点开新轮 (warm)" },
    ];
    if (canGreenfield) {
      baseOpts.push({ value: "greenfield", label: "从零重跑 · 无历史 (greenfield)" });
    }
    if (canResumeTarget) {
      baseOpts.push({ value: "resume", label: resumeLbl });
    }
    return baseOpts;
  }
  if (["dr_default_provider", "dr_allowed_providers"].includes(param.key)) {
    const supported = target.capabilities?.supported_dr_providers;
    if (Array.isArray(supported) && supported.length) {
      return (param.options || []).filter((o) => supported.includes(o.value));
    }
    if (target.line === "darvin") {
      return (param.options || []).filter((o) => o.value !== "gemini_chat" && o.value !== "gpt_researcher");
    }
  }
  if (param.key === "subagent_model") {
    const primary = getEffectiveValue(st, target, {key: "model"});
    const allowed = target.line === "kaggle" ? getSelectedStartpoint(st, target)?.allowed_models
      : primary === "gpt-6.3-astra"
        ? ["phanrouter-deepseek-v4.1-flash-1017", "phanrouter-PR-O-6.2-sol"]
        : null;
    const baseOpts = target.line === "darvin"
      ? (param.options || []).filter((o) => o.value !== "deepseek-v4.1-flash-1214" && o.value !== "phanrouter-deepseek-v4.1-flash-1214")
      : (param.options || []);
    return baseOpts.map(o => {
      const why = allowed?.length && !allowed.includes(o.value) ? "契约未授权"
        : o.value === primary && (target.line === "darvin" || getEffectiveValue(st, target, {key:"subagent_upstream"}) === "gateway")
          ? "独立网关不能与主控同名" : "";
      return why ? {...o, disabled: true, label: o.label + " · " + why} : o;
    });
  }
  if (param.key === "thinking" || param.key === "subagent_thinking") {
    const activeModel = getEffectiveValue(st, target, {
      key: param.key === "thinking" ? "model" : "subagent_model",
      default: "",
    });
    const cons = getModelEffortConstraints(st, activeModel);
    if (cons) {
      return cons.efforts.map((e) => ({ value: e, label: e }));
    }
    return param.options || [];
  }
  if (param.key === "model") {
    const eligible = getSelectedStartpoint(st, target)?.astra63 &&
      getEffectiveStartMode(st, target) !== "resume" &&
      getEffectiveValue(st, target, { key: "quota_policy", default: "pause" }) === "pause" &&
      getEffectiveValue(st, target, { key: "auth_mode", default: "gateway" }) === "subscription";
    const baseModelOpts = target.line === "darvin"
      ? (param.options || []).filter((o) => o.value !== "deepseek-v4.1-flash-1214" && o.value !== "phanrouter-deepseek-v4.1-flash-1214")
      : (param.options || []);
    const options = baseModelOpts.map(o => o.value !== "gpt-6.3-astra" || eligible ? o : {
      ...o, label:"gpt-6.3-astra · 需已绑定的订阅新轮和 pause 策略", disabled:true
    });
    const sp = getSelectedStartpoint(st, target);
    if (target.line === "kaggle" && sp?.model) return options.map(o =>
      o.value === sp.model || o.value === "gpt-6.3-astra" ? o :
        {...o, disabled: true, label: o.label + " · 无对应主控计价契约"});
    return options;
  }
  if (param.key === "startpoint_id") {
    return (target.startpoints || []).map((sp) => ({ value: sp.id, label: sp.label }));
  }
  if (param.key === "resume_run_id") {
    const list = (target.resumable_runs || []).map((r) => ({ value: r.run_id, label: r.label }));
    return list.length ? list : [{ value: "", label: "（当前没有可接续的未封存运行）" }];
  }
  if (param.key === "dev_brief_id") {
    const list = (target.dev_briefs || []).map((b) => ({ value: b.id, label: b.label }));
    return [{ value: "none", label: "不带入" }, ...list];
  }
  if (param.key === "image_profile") {
    if (Array.isArray(target.image_profile_options) && target.image_profile_options.length) {
      return target.image_profile_options;
    }
    return [{ value: "full", label: "full (gen2-dev:full)" }];
  }
  if (param.key === "vision" && caps.vision_can_disable === false) {
    return (param.options || []).filter((o) => o.value !== "off");
  }
  if (param.key === "gateway_profile" || param.key === "subagent_gateway_profile") {
    const list = ((target.profiles && target.profiles.gateway_profiles) || [])
      .filter((p) => p.has_model_gateway !== false)
      .map((p) => ({
        value: p.id,
        label: p.label,
      }));
    return list.length ? list : [{ value: "", label: "（未发现模型网关 Profile）" }];
  }
  if (param.key === "subagent_route_mode" || param.key === "judge_route_mode") {
    const prCat = st.catalog && st.catalog.pool_routing_catalog;
    const role = param.key === "subagent_route_mode" ? "subagent" : "visual_judge";
    let rawModel = "";
    if (role === "subagent") {
      rawModel = String(getEffectiveValue(st, target, { key: "subagent_model", default: "" }) || "").trim();
    } else {
      const jpId = String(getEffectiveValue(st, target, { key: "judge_preset", default: "phanthy_gpt62_sol" }) || "").trim();
      const presetModelMap = {
        phanthy_gpt62_sol: "gpt-6.2-sol",
        gpu03_pr_o_62_sol: "gpt-6.2-sol",
        phanthy_ds1017: "deepseek-v4.1-flash-1017",
        gpu03_ds1017: "deepseek-v4.1-flash-1017",
        phanthy_sonnet55: "claude-sonnet-5-5",
      };
      rawModel = presetModelMap[jpId] || "gpt-6.2-sol";
    }
    if (isAgyForbiddenIdentifier(rawModel)) {
      return [{ value: "", label: "已拒绝：禁止 AGY 模型路由", disabled: true }];
    }
    if (prCat && prCat.role_compat) {
      const allowed = resolveAllowedRouteModes(prCat, role, rawModel);
      const labels = prCat.route_mode_labels || {};
      if (allowed.length) {
        return allowed.map((m) => ({ value: m, label: labels[m] || m }));
      }
      if (rawModel) {
        return [];
      }
    }
    return param.options || [];
  }
  if (param.key === "judge_preset") {
    if (target.line !== "darvin") return [];
    const list = (st.catalog && Array.isArray(st.catalog.judge_presets) && st.catalog.judge_presets.length)
      ? st.catalog.judge_presets
      : (param.options || []);
    return list;
  }
  if (param.key === "search_profile") {
    return ((target.profiles && target.profiles.search_profiles) || [{ id: "none", label: "关闭" }])
      .filter((p) => p.id === "none" || p.has_search_keys !== false)
      .map((p) => ({
        value: p.id,
        label: p.label,
      }));
  }
  return param.options || [];
}

const PURITY_BADGE_MAP = {
  greenfield_pure: {
    label: "纯零历史",
    detail: "无历史代码、长期经验树与复盘笔记，且已开启历史目录隔离 (greenfield_pure)",
    cls: "is-purity-pure",
  },
  warm_carryover: {
    label: "带历史起点/经验",
    detail: "基于已有起点或历史经验继续迭代 (warm_carryover)",
    cls: "is-purity-warm",
  },
  custom_hybrid: {
    label: "混合（从零重跑但带了历史项）",
    detail: "从零重跑模式下手动带入了经验树/复盘笔记或关闭了历史目录隔离 (custom_hybrid)",
    cls: "is-purity-hybrid",
  },
  warm_stripped_clean: {
    label: "已清空历史的新开",
    detail: "新开模式但已剥离全部历史继承项并开启缓存隔离 (warm_stripped_clean)",
    cls: "is-purity-pure",
  },
  resume: {
    label: "断点续跑（配置锁定）",
    detail: "接续未封存的已退出运行，严格沿用原冻结配置 (resume)",
    cls: "is-purity-resume",
  },
};

export function computeLivePurityTag(st, target) {
  if (!target) return "warm_carryover";
  const mode = getEffectiveStartMode(st, target);
  if (mode === "resume") return "resume";
  const sp = getSelectedStartpoint(st, target);
  const spKind = (sp && sp.startpoint_kind) || "history_carryover";
  const caps = target.capabilities || {};
  const treeAvail = target.tree_available !== false || Boolean(caps.tree_locked);
  const hasTree = treeAvail && Boolean(getEffectiveValue(st, target, { key: "tree_enabled", type: "boolean", default: true }));
  const briefId = String(getEffectiveValue(st, target, { key: "dev_brief_id", default: "none" }) || "none");
  const hasBrief = briefId !== "none" && briefId !== "";
  const memSources = getEffectiveValue(st, target, { key: "memory_sources", type: "json", default: [] });
  const hasMem =
    Array.isArray(memSources) &&
    memSources.some((x) => {
      if (!x) return false;
      if (typeof x === "string") return Boolean(x.trim());
      return Boolean(x.source_id && (!Array.isArray(x.parts) || x.parts.length > 0));
    });
  const isolate = Boolean(getEffectiveValue(st, target, { key: "isolate_cache", type: "boolean", default: false }));
  const hasHistSp = Boolean(sp && spKind !== "clean_skeleton");
  if (mode === "greenfield") {
    if (!hasTree && !hasBrief && !hasMem && !hasHistSp && isolate) return "greenfield_pure";
    return "custom_hybrid";
  }
  if (!hasTree && !hasBrief && !hasMem && !hasHistSp && isolate) return "warm_stripped_clean";
  return "warm_carryover";
}

function renderPurityBadge(tag) {
  const meta = PURITY_BADGE_MAP[tag] || { label: String(tag || "warm_carryover"), detail: String(tag || ""), cls: "is-purity-warm" };
  return `<span class="ln-purity-badge ${meta.cls} mono" title="${escapeHtml(meta.detail || meta.label)}">${escapeHtml(meta.label)}</span>`;
}

export function applyStartModePreset(st, target, nextMode) {
  if (!target) return false;
  const caps = target.capabilities || {};
  const sup = new Set(target.supported_params || []);
  if (nextMode === "greenfield" && caps.supports_greenfield === false) {
    st.toast = { kind: "warn", text: `当前目标「${target.name || target.id}」不支持从零重跑模式` };
    return false;
  }
  if (nextMode === "resume" && (caps.supports_resume === false || !sup.has("resume_run_id"))) {
    st.toast = { kind: "warn", text: `当前目标「${target.name || target.id}」不支持续跑模式` };
    return false;
  }
  st.overrides.start_mode = nextMode;
  st.values.start_mode = nextMode;
  st.unlockedInDefault.add("start_mode");

  if (nextMode === "greenfield") {
    delete st.overrides.resume_run_id;
    st.unlockedInDefault.delete("resume_run_id");
    if (caps.clean_startpoint_id && sup.has("startpoint_id")) {
      st.overrides.startpoint_id = caps.clean_startpoint_id;
      st.values.startpoint_id = caps.clean_startpoint_id;
      st.unlockedInDefault.add("startpoint_id");
    }
    if (!caps.tree_locked && sup.has("tree_enabled")) {
      st.overrides.tree_enabled = false;
      st.values.tree_enabled = false;
      st.unlockedInDefault.add("tree_enabled");
    }
    if (sup.has("tree_writeback_enabled")) {
      st.overrides.tree_writeback_enabled = false;
      st.values.tree_writeback_enabled = false;
      st.unlockedInDefault.add("tree_writeback_enabled");
    }
    if (sup.has("isolate_cache")) {
      st.overrides.isolate_cache = true;
      st.values.isolate_cache = true;
      st.unlockedInDefault.add("isolate_cache");
    }
    if (sup.has("memory_sources")) {
      st.overrides.memory_sources = [];
      st.values.memory_sources = [];
      st.unlockedInDefault.add("memory_sources");
    }
    if (sup.has("memory_delivery_mode")) {
      st.overrides.memory_delivery_mode = "manual";
      st.values.memory_delivery_mode = "manual";
    }
  } else if (nextMode === "warm") {
    delete st.overrides.resume_run_id;
    st.unlockedInDefault.delete("resume_run_id");
    if (caps.warm_startpoint_id && sup.has("startpoint_id")) {
      delete st.overrides.startpoint_id;
      st.values.startpoint_id = caps.warm_startpoint_id;
    }
    if (sup.has("tree_enabled")) {
      delete st.overrides.tree_enabled;
      st.values.tree_enabled = Boolean((target.defaults || {}).tree_enabled);
    }
    if (sup.has("tree_writeback_enabled")) {
      delete st.overrides.tree_writeback_enabled;
      st.values.tree_writeback_enabled = Boolean((target.defaults || {}).tree_writeback_enabled);
    }
    if (sup.has("isolate_cache")) {
      delete st.overrides.isolate_cache;
      st.values.isolate_cache = Boolean(target.defaults?.isolate_cache);
    }
    delete st.overrides.start_mode;
    st.values.start_mode = "warm";
  } else if (nextMode === "resume") {
    for (const k of ["startpoint_id", "tree_enabled", "tree_writeback_enabled", "isolate_cache", "memory_sources", "memory_delivery_mode"]) {
      delete st.overrides[k];
      st.unlockedInDefault.delete(k);
      if (target.defaults && Object.prototype.hasOwnProperty.call(target.defaults, k)) {
        st.values[k] = target.defaults[k];
      }
    }
    if (sup.has("resume_run_id")) {
      st.unlockedInDefault.add("resume_run_id");
      const resRuns = Array.isArray(target.resumable_runs) ? target.resumable_runs : [];
      const curRes = String(st.overrides.resume_run_id ?? st.values.resume_run_id ?? "").trim();
      const chosenRes =
        curRes && resRuns.some((r) => r.run_id === curRes)
          ? curRes
          : "";
      if (chosenRes) {
        st.overrides.resume_run_id = chosenRes;
        st.values.resume_run_id = chosenRes;
      }
    }
    syncResumeGpuBorrowValues(st, target);
  }
  delete st.overrides.tree_source_id;
  if (sup.has("tree_source_id")) st.values.tree_source_id = "none";
  if (sup.has("dev_brief_id")) {
    delete st.overrides.dev_brief_id;
    st.values.dev_brief_id = nextMode === "warm" ? (target.defaults?.dev_brief_id || "none") : "none";
  }
  return true;
}

export function applyNamedTemplate(st, tpl) {
  if (!tpl || !st.catalog) return false;
  const targets = st.catalog.targets || [];
  const target = targets.find((t) => t.id === tpl.target_id && t.line === tpl.line);
  if (!target) {
    st.toast = { kind: "warn", text: `模板「${tpl.name}」对应目标 ${tpl.target_id} 当前不可用` };
    return false;
  }
  const caps = target.capabilities || {};
  const tplVals = tpl.values || {};
  const tplOvs = tpl.overrides || {};
  const wantsDynamicBorrow =
    tplVals.gpu_borrow_mode === "cpu_dynamic_borrow" ||
    tplOvs.gpu_borrow_mode === "cpu_dynamic_borrow" ||
    tplVals.gpu_borrow_allow_idle_serving === true ||
    tplOvs.gpu_borrow_allow_idle_serving === true ||
    Number(tplVals.gpu_borrow_max_concurrent_jobs || 1) > 1 ||
    Number(tplOvs.gpu_borrow_max_concurrent_jobs || 1) > 1;
  if (wantsDynamicBorrow && !caps.supports_dynamic_gpu_borrow) {
    const reason =
      caps.dynamic_gpu_borrow_reason || "当前目标不支持跨机动态借卡，需新版 gen2_thin wheel 后启用";
    st.toast = {
      kind: "crit",
      text: `拒绝加载模板「${tpl.name}」：目标 ${target.id} 不支持跨机动态借卡（${reason}），当前表单未修改`,
    };
    return false;
  }
  st._savedDedicatedGpu = null;
  st.line = target.line;
  st.targetId = target.id;
  st.mode = tpl.mode === "manual" ? "manual" : "default";
  const sup = new Set(target.supported_params || []);
  const vals = { ...(target.defaults || {}) };
  const ovs = {};
  const unlocked = new Set();
  for (const [k, v] of Object.entries(tpl.values || {})) {
    if (sup.has(k) && k !== "allow_main_account_explicit_ack") {
      vals[k] = normalizeLauncherTemplateValue(k, v);
    }
  }
  for (const [k, v] of Object.entries(tpl.overrides || {})) {
    if (sup.has(k) && k !== "allow_main_account_explicit_ack") {
      ovs[k] = normalizeLauncherTemplateValue(k, v);
      vals[k] = ovs[k];
      unlocked.add(k);
    }
  }
  // Never auto-enable main account explicit ack when loading a template!
  vals.allow_main_account_explicit_ack = false;
  delete ovs.allow_main_account_explicit_ack;
  st.mainAckModal = null;
  st.values = vals;
  st.overrides = ovs;
  st.unlockedInDefault = unlocked;
  st.selectedTemplateId = tpl.id || "";
  st.preflight = null;
  st.preflightError = null;
  st.allowWarnings = false;
  st.startResult = null;
  st.startError = null;
  st.formSeq = (st.formSeq || 0) + 1;
  st.toast = {
    kind: tpl.includes_main_account ? "warn" : "ok",
    text: tpl.includes_main_account
      ? `已载入模板「${tpl.name}」（包含主号 zhitaoz，发车前必须经高警示红框二次确认）`
      : `已载入命名模板「${tpl.name}」并标注与默认差异`,
  };
  return true;
}

export function getBorrowDefaultMinFree(_st, target) {
  const caps = (target && target.capabilities) || {};
  return Number(caps.borrow_min_free_large_gib) > 0 ? Number(caps.borrow_min_free_large_gib) : 12;
}

export function getBorrowMinFreeFloor(_st, target) {
  const caps = (target && target.capabilities) || {};
  return Number(caps.borrow_min_free_small_gib) > 0 ? Number(caps.borrow_min_free_small_gib) : 8;
}

export function validateGpuBorrowMinFree(st, target) {
  const cpuBorrow = isCpuDynamicBorrowActive(st, target);
  const caps = (target && target.capabilities) || {};
  const sp = getSelectedStartpoint(st, target);
  const floor = cpuBorrow
    ? getBorrowMinFreeFloor(st, target)
    : Number((sp && sp.min_free_gib) || caps.min_free_gib_floor || 16);
  const defVal = cpuBorrow ? getBorrowDefaultMinFree(st, target) : floor;
  const val = Number(getEffectiveValue(st, target, { key: "min_free_gib", type: "number", default: defVal }));
  if (!Number.isFinite(val) || val < floor) {
    const modeTag = cpuBorrow ? "宽档动态借卡（按实际候选卡 80G ≥12 GiB / 24G ≥8 GiB，配置下限 ≥8 GiB）" : "整卡独占契约";
    return {
      ok: false,
      floor,
      value: val,
      message: `${modeTag}显存下限为 ≥${floor} GiB，当前设置 ${Number.isFinite(val) ? val : "?"} GiB 低于门槛`,
    };
  }
  return { ok: true, floor, value: val, message: "" };
}

function normalizeLauncherTemplateValue(key, value) {
  const normalizeProvider = (name) => name === "chatgpt" ? "chatgpt_dr" : name === "gemini" ? "gemini_dr" : (name === "gptr" || name === "gpt-researcher") ? "gpt_researcher" : name;
  if (key === "dr_default_provider") return normalizeProvider(value);
  if (Array.isArray(value)) return key === "dr_allowed_providers" ? value.map(normalizeProvider) : [...value];
  return value;
}

function getDefaultValue(st, target, param) {
  if (param.key === "dev_brief_id" && getEffectiveStartMode(st, target) !== "warm") return "none";
  if (param.key === "min_free_gib" && isCpuDynamicBorrowActive(st, target)) {
    return getBorrowDefaultMinFree(st, target);
  }
  const sp = getSelectedStartpoint(st, target);
  if (target && target.line === "kaggle" && sp) {
    if (param.key === "model" && sp.model) return sp.model;
    if (param.key === "subagent_model" && sp.contract_subagent) return sp.contract_subagent;
    if (param.key === "auth_mode" && sp.auth_mode) return sp.auth_mode;
    if (param.key === "min_free_gib" && typeof sp.min_free_gib === "number") return sp.min_free_gib;
    if (sp.platform_submissions_disabled) {
      if (param.key === "enable_platform" || param.key === "allow_main_account_explicit_ack") return false;
      if (param.key === "submission_accounts") return [];
    }
    if (target && target.line === "kaggle" && Array.isArray(sp.online_tools) && !sp.online_tools.includes("web_search")) {
      if (param.key === "l1_search_enabled") return false;
      if (param.key === "search_profile") return "none";
    }
  }
  if (param.key === "score_timeout" || param.key === "delivery_timeout") {
    const resRun = getSelectedResumableRun(st, target);
    const frozenTimeout = getResumableRunTimeout(resRun, param.key);
    const candidates = [
      frozenTimeout,
      sp && sp.timeouts && Object.prototype.hasOwnProperty.call(sp.timeouts, param.key) ? sp.timeouts[param.key] : undefined,
      target && target.effective_timeouts && Object.prototype.hasOwnProperty.call(target.effective_timeouts, param.key)
        ? target.effective_timeouts[param.key]
        : undefined,
      target && target.timeouts && Object.prototype.hasOwnProperty.call(target.timeouts, param.key) ? target.timeouts[param.key] : undefined,
      target && target.defaults && Object.prototype.hasOwnProperty.call(target.defaults, param.key) ? target.defaults[param.key] : undefined,
    ];
    for (const c of candidates) {
      if (c !== undefined && c !== null) {
        return c;
      }
    }
    return param.default;
  }
  return target && target.defaults && Object.prototype.hasOwnProperty.call(target.defaults, param.key)
    ? target.defaults[param.key]
    : param.default;
}

function isCpuDynamicBorrowActive(st, target) {
  const caps = (target && target.capabilities) || {};
  if (!caps.supports_dynamic_gpu_borrow) return false;
  const resRun = getSelectedResumableRun(st, target);
  const raw =
    Object.prototype.hasOwnProperty.call(st.overrides, "gpu_borrow_mode")
      ? st.overrides.gpu_borrow_mode
      : resRun && resRun.gpu_borrow_mode
        ? resRun.gpu_borrow_mode
        : st.mode === "manual" && Object.prototype.hasOwnProperty.call(st.values, "gpu_borrow_mode")
          ? st.values.gpu_borrow_mode
          : (target && target.defaults && target.defaults.gpu_borrow_mode) || "dedicated";
  return String(raw || "dedicated") === "cpu_dynamic_borrow";
}

export function applyGpuBorrowMode(st, target, nextMode) {
  if (!target) return false;
  const caps = target.capabilities || {};
  if (!caps.supports_dynamic_gpu_borrow) return false;
  const modeVal = nextMode === "cpu_dynamic_borrow" ? "cpu_dynamic_borrow" : "dedicated";
  const defVal = String((target.defaults && target.defaults.gpu_borrow_mode) || "dedicated");
  if (modeVal === defVal) {
    delete st.overrides.gpu_borrow_mode;
    st.unlockedInDefault.delete("gpu_borrow_mode");
  } else {
    st.overrides.gpu_borrow_mode = modeVal;
    st.unlockedInDefault.add("gpu_borrow_mode");
  }
  st.values.gpu_borrow_mode = modeVal;
  if (modeVal === "cpu_dynamic_borrow") {
    const alreadySaved = st._savedDedicatedGpu && st._savedDedicatedGpu.targetId === target.id;
    if (!alreadySaved) {
      st._savedDedicatedGpu = {
        targetId: target.id,
        hasOverrideGpuEnabled: Object.prototype.hasOwnProperty.call(st.overrides, "gpu_enabled"),
        overrideGpuEnabled: st.overrides.gpu_enabled,
        valueGpuEnabled: st.values.gpu_enabled,
        hasOverrideGpus: Object.prototype.hasOwnProperty.call(st.overrides, "gpus"),
        overrideGpus: st.overrides.gpus,
        valueGpus: st.values.gpus,
        hasOverrideGpuIndices: Object.prototype.hasOwnProperty.call(st.overrides, "gpu_indices"),
        overrideGpuIndices: st.overrides.gpu_indices,
        valueGpuIndices: st.values.gpu_indices,
        hasOverrideMinFreeGib: Object.prototype.hasOwnProperty.call(st.overrides, "min_free_gib"),
        overrideMinFreeGib: st.overrides.min_free_gib,
        valueMinFreeGib: st.values.min_free_gib,
        unlockedGpus: st.unlockedInDefault.has("gpus"),
        unlockedGpuIndices: st.unlockedInDefault.has("gpu_indices"),
        unlockedMinFreeGib: st.unlockedInDefault.has("min_free_gib"),
      };
    }
    delete st.overrides.gpu_enabled;
    delete st.overrides.gpus;
    delete st.overrides.gpu_indices;
    delete st.overrides.min_free_gib;
    st.values.gpu_enabled = false;
    st.values.gpus = 0;
    st.values.gpu_indices = "";
    st.values.min_free_gib = getBorrowDefaultMinFree(st, target);
  } else {
    delete st.overrides.gpu_borrow_max_concurrent_jobs;
    st.unlockedInDefault.delete("gpu_borrow_max_concurrent_jobs");
    st.values.gpu_borrow_max_concurrent_jobs = 1;
    const saved = st._savedDedicatedGpu && st._savedDedicatedGpu.targetId === target.id ? st._savedDedicatedGpu : null;
    st._savedDedicatedGpu = null;
    const defGpuEnabled = Boolean((target.defaults && target.defaults.gpu_enabled) ?? true);
    const defGpus = Number((target.defaults && target.defaults.gpus) || 1);
    const defIndices = String((target.defaults && target.defaults.gpu_indices) || "");
    const sp = getSelectedStartpoint(st, target);
    const defMinFree = Number((sp && sp.min_free_gib) || (target.defaults && target.defaults.min_free_gib) || 16);
    if (saved) {
      if (saved.hasOverrideGpuEnabled) st.overrides.gpu_enabled = saved.overrideGpuEnabled;
      else delete st.overrides.gpu_enabled;
      st.values.gpu_enabled = saved.valueGpuEnabled !== undefined ? saved.valueGpuEnabled : defGpuEnabled;

      const restoredGpus = Number(saved.hasOverrideGpus ? saved.overrideGpus : saved.valueGpus);
      if (saved.hasOverrideGpus && restoredGpus >= 1) {
        st.overrides.gpus = restoredGpus;
      } else {
        delete st.overrides.gpus;
      }
      st.values.gpus = restoredGpus >= 1 ? restoredGpus : defGpus;

      const restoredIdx = String((saved.hasOverrideGpuIndices ? saved.overrideGpuIndices : saved.valueGpuIndices) ?? "");
      if (saved.hasOverrideGpuIndices && restoredIdx !== "") {
        st.overrides.gpu_indices = restoredIdx;
      } else {
        delete st.overrides.gpu_indices;
      }
      st.values.gpu_indices = restoredIdx !== "" ? restoredIdx : defIndices;

      const restoredMinFree = Number(saved.hasOverrideMinFreeGib ? saved.overrideMinFreeGib : saved.valueMinFreeGib);
      if (saved.hasOverrideMinFreeGib && Number.isFinite(restoredMinFree) && restoredMinFree > 0) {
        st.overrides.min_free_gib = restoredMinFree;
      } else {
        delete st.overrides.min_free_gib;
      }
      st.values.min_free_gib = Number.isFinite(restoredMinFree) && restoredMinFree > 0 ? restoredMinFree : defMinFree;

      if (saved.unlockedGpus) st.unlockedInDefault.add("gpus");
      if (saved.unlockedGpuIndices) st.unlockedInDefault.add("gpu_indices");
      if (saved.unlockedMinFreeGib) st.unlockedInDefault.add("min_free_gib");
    } else {
      // Returning to dedicated from a loaded manual/borrow template: clear stale borrow-mode overrides & restore dedicated defaults
      delete st.overrides.gpu_enabled;
      delete st.overrides.gpus;
      delete st.overrides.gpu_indices;
      delete st.overrides.min_free_gib;
      st.values.gpu_enabled = defGpuEnabled;
      st.values.gpus = defGpus;
      st.values.gpu_indices = defIndices;
      st.values.min_free_gib = defMinFree;
    }
  }
  return true;
}

function getEffectiveValue(st, target, param) {
  const sp = getSelectedStartpoint(st, target);
  const caps = target?.capabilities || {};
  if ((param.key === "tree_writeback_enabled" || param.key === "post_run_save_assets") && !getEffectiveValue(st, target, {key:"post_run_auto_u_local", default:true}))
    return false;
  if (target?.line === "kaggle" && sp && getEffectiveStartMode(st, target) !== "resume") {
    if (["asset_auto_enabled", "asset_allow_remote_fetch"].includes(param.key)) {
      const policy = getEffectiveValue(st, target, {key:"asset_policy", default:"auto"});
      if (!policy || (policy === "auto" && !sp.asset_policy_available)) return false;
      if (param.key === "asset_allow_remote_fetch" && !getEffectiveValue(st, target, {key:"asset_auto_enabled", default:true})) return false;
    }
    if (["l1_search_enabled", "search_profile"].includes(param.key) && Array.isArray(sp.online_tools) && !sp.online_tools.includes("web_search"))
      return param.key === "search_profile" ? "none" : false;
  }
  const platformBanned = Boolean(sp?.platform_submissions_disabled ?? caps.platform_submissions_disabled);
  if (platformBanned) {
    if (param.key === "enable_platform" || param.key === "allow_main_account_explicit_ack") return false;
    if (param.key === "submission_accounts") return [];
  }
  if (isCpuDynamicBorrowActive(st, target)) {
    if (param.key === "gpu_enabled") return false;
    if (param.key === "gpus") return 0;
    if (param.key === "gpu_indices") return "";
  } else if (param.key === "gpu_borrow_max_concurrent_jobs") {
    return 1;
  }
  const resRun = getSelectedResumableRun(st, target);
  if (resRun && !Object.prototype.hasOwnProperty.call(st.overrides, param.key)) {
    if (
      (param.key === "gpu_borrow_mode" ||
        param.key === "gpu_borrow_allow_idle_serving" ||
        param.key === "gpu_borrow_max_concurrent_jobs") &&
      Object.prototype.hasOwnProperty.call(resRun, param.key) &&
      resRun[param.key] !== undefined &&
      resRun[param.key] !== null
    ) {
      return resRun[param.key];
    }
    if (param.key === "score_timeout" || param.key === "delivery_timeout") {
      const frozenTimeout = getResumableRunTimeout(resRun, param.key);
      if (frozenTimeout !== null) return frozenTimeout;
    }
  }
  const defVal = getDefaultValue(st, target, param);
  let resolvedVal;
  if (st.mode === "manual") {
    if (Object.prototype.hasOwnProperty.call(st.overrides, param.key)) resolvedVal = st.overrides[param.key];
    else if (Object.prototype.hasOwnProperty.call(st.values, param.key)) resolvedVal = st.values[param.key];
    else resolvedVal = defVal;
  } else {
    resolvedVal = Object.prototype.hasOwnProperty.call(st.overrides, param.key) ? st.overrides[param.key] : defVal;
  }
  if (param.key === "thinking" || param.key === "subagent_thinking") {
    const activeModel = getEffectiveValue(st, target, {
      key: param.key === "thinking" ? "model" : "subagent_model",
      default: "",
    });
    return normalizeEffortForModel(st, activeModel, resolvedVal);
  }
  return resolvedVal;
}

function normCompareVal(val, param) {
  if (param.type === "boolean") return Boolean(val);
  if (param.type === "json") {
    try {
      return JSON.stringify(val ?? []);
    } catch {
      return "[]";
    }
  }
  if (param.type === "string_list") {
    return Array.isArray(val) ? val.map((x) => String(x).trim().toLowerCase()).filter(Boolean).join(",") : String(val ?? "").trim();
  }
  if (param.type === "number") {
    const n = Number(val);
    return Number.isFinite(n) ? n : String(val ?? "");
  }
  return String(val ?? "").trim();
}

function isParamOverridden(st, target, param) {
  if (st.mode === "default" && !Object.prototype.hasOwnProperty.call(st.overrides, param.key)) {
    return false;
  }
  const eff = getEffectiveValue(st, target, param);
  const def = getDefaultValue(st, target, param);
  return normCompareVal(eff, param) !== normCompareVal(def, param);
}

function isParamLocked(st, target, param) {
  const caps = (target && target.capabilities) || {};
  const startMode = getEffectiveStartMode(st, target);
  if (target.line === "darvin" && param.key === "quota_limit" &&
      (getEffectiveValue(st, target, {key:"auth_mode"}) !== "subscription" ||
       getEffectiveValue(st, target, {key:"model"}) !== "gpt-6.3-astra")) {
    return { locked: true, reason: "仅 6.3 订阅主控生效" };
  }
  const cpuBorrow = isCpuDynamicBorrowActive(st, target);
  if (cpuBorrow) {
    if (param.key === "gpu_enabled") {
      return { locked: true, reason: "纯 CPU 动态借卡主容器无整卡" };
    }
    if (param.key === "gpu_indices" || param.key === "gpus") {
      return { locked: true, reason: "纯 CPU 动态借卡不锁整卡" };
    }
  } else if (param.key === "gpu_borrow_max_concurrent_jobs") {
    return { locked: true, reason: "仅在纯 CPU + 跨机动态借卡模式生效" };
  }
  if (startMode === "resume") {
    if (
      param.key === "startpoint_id" ||
      param.key === "tree_enabled" ||
      param.key === "tree_writeback_enabled" ||
      param.key === "isolate_cache" ||
      param.key === "gpu_borrow_mode" ||
      param.key === "gpu_borrow_allow_idle_serving" ||
      param.key === "gpu_borrow_max_concurrent_jobs"
    ) {
      return { locked: true, reason: "由原运行冻结锁定" };
    }
  }
  if (startMode === "greenfield" && param.key === "startpoint_id" && caps.clean_startpoint_id) {
    return { locked: true, reason: "从零重跑自动锁定空白骨架" };
  }
  if (param.key === "gpu_enabled" && (caps.gpu_policy === "required" || caps.gpu_policy === "disabled")) {
    return { locked: true, reason: caps.gpu_policy === "required" ? "契约强制 GPU" : "固定 CPU" };
  }
  if (param.key === "auth_mode" && caps.auth_mode_locked) {
    return { locked: true, reason: "契约锁定" };
  }
  if (param.key === "tree_enabled" && caps.tree_locked) {
    return { locked: true, reason: "本赛题强制带入" };
  }
  if (param.key === "tree_enabled" && target && target.tree_available === false) {
    return { locked: true, reason: "本赛题暂无已发布经验树" };
  }
  if (
    param.key === "enable_platform" ||
    param.key === "submission_accounts" ||
    param.key === "allow_main_account_explicit_ack"
  ) {
    const sp = getSelectedStartpoint(st, target);
    const banned = Boolean(sp?.platform_submissions_disabled ?? caps.platform_submissions_disabled);
    if (banned) {
      const why = (sp && sp.platform_submissions_disabled_reason) || caps.platform_submissions_disabled_reason || "契约禁止线上提交";
      return { locked: true, reason: why };
    }
  }
  if (target.line === "darvin" && param.key === "dr_allow_follow_up") return {locked:true, reason:"v0.1.4 不支持网页追问"};
  if (param.key.startsWith("dr_")) {
    if (!getEffectiveValue(st, target, { key: "enable_dr", default: true })) {
      return { locked: true, reason: "L3 已关闭" };
    }
    if (param.key !== "dr_max_per_run" && Number(getEffectiveValue(st, target, { key: "dr_max_per_run", default: 10 })) === 0) {
      return { locked: true, reason: "L3 单轮上限为 0" };
    }
  }
  if (param.key === "asset_auto_enabled" || param.key === "asset_allow_remote_fetch") {
    const policy = getEffectiveValue(st, target, { key: "asset_policy", default: "auto" });
    if (!policy || (policy === "auto" && !getSelectedStartpoint(st, target)?.asset_policy_available)) {
      return { locked: true, reason: "当前起点无资产准入策略" };
    }
    if (param.key === "asset_allow_remote_fetch" && !getEffectiveValue(st, target, { key: "asset_auto_enabled", default: true })) {
      return { locked: true, reason: "资产自动核验已关闭" };
    }
  }
  if (param.key.startsWith("batch_llm_") && param.key !== "batch_llm_enabled" &&
      !getEffectiveValue(st, target, { key: "batch_llm_enabled", default: false })) {
    return { locked: true, reason: "批量推理已关闭" };
  }
  if (["l1_search_enabled", "search_profile"].includes(param.key) && target && target.line === "kaggle") {
    const sp = getSelectedStartpoint(st, target);
    const allowed = Array.isArray(sp && sp.online_tools)
      ? sp.online_tools.includes("web_search")
      : Boolean(caps.web_search_authorized);
    if (!allowed) return { locked: true, reason: "契约未授权 web_search" };
  }
  const gpuOn = Boolean(getEffectiveValue(st, target, { key: "gpu_enabled", type: "boolean", default: true }));
  if (!gpuOn && !cpuBorrow && (param.key === "gpu_indices" || param.key === "min_free_gib" || param.key === "gpus")) {
    return { locked: true, reason: "CPU 模式禁用" };
  }
  return { locked: false, reason: "" };
}

function fmtParamVal(st, val, param, target) {
  if (param.type === "boolean") return val ? "开启 (true)" : "关闭 (false)";
  if (param.type === "json") {
    if (Array.isArray(val)) {
      if (!val.length) return "未选来源（显式空集）";
      return val.map((x) => `${x.source_id}[${(x.parts || []).join(",")}]`).join(" ; ");
    }
    return JSON.stringify(val ?? []);
  }
  if (param.type === "string_list") {
    const arr = Array.isArray(val) ? val : [];
    return arr.length ? arr.join(param.key === "submission_accounts" ? " → " : "、") : "（未选）";
  }
  if (param.type === "select") {
    const opts = getParamOptions(st, param, target);
    const match = opts.find((o) => String(o.value) === String(val));
    if (match) return match.label;
  }
  if (val === "" || val === null || val === undefined) return "自动 / 空";
  return param.unit ? `${val} ${param.unit}` : String(val);
}

export function buildPreflightPayload(st) {
  const target = getTarget(st);
  if (!target) return null;
  const supSet = new Set(target.supported_params || []);
  const formVisible = getEffectiveVisibleKeys(st, target).filter((k) => !STARTPOINT_PANEL_KEYS.has(k));
  const visibleKeys = Array.from(
    new Set([...formVisible, ...getStartpointActiveVisibleKeys(st, target)])
  );
  const cleanOverrides = {};
  for (const [k, v] of Object.entries(st.overrides || {})) {
    if (supSet.has(k)) cleanOverrides[k] = v;
  }
  const effStartMode = String(
    cleanOverrides.start_mode ??
      (st.mode === "manual" ? (st.values || {}).start_mode : undefined) ??
      (target.defaults && target.defaults.start_mode) ??
      "warm"
  );
  const paramByKey = new Map(getSupportedSchema(st, target).map((p) => [p.key, p]));
  // Keep saved choices in the form while omitting credentials and permissions that cannot be active.
  for (const k of Object.keys(cleanOverrides)) {
    if (paramByKey.has(k)) cleanOverrides[k] = getEffectiveValue(st, target, paramByKey.get(k));
  }
  const cleanValues = {};
  if (st.mode === "manual") {
    for (const [k, v] of Object.entries(st.values || {})) {
      if (!supSet.has(k)) continue;
      if (effStartMode === "resume" && !Object.prototype.hasOwnProperty.call(cleanOverrides, k)) {
        const param = paramByKey.get(k);
        if (param) {
          const defVal = getDefaultValue(st, target, param);
          if (normCompareVal(v, param) === normCompareVal(defVal, param)) {
            continue;
          }
        }
      }
      cleanValues[k] = paramByKey.has(k)
        ? getEffectiveValue(st, target, paramByKey.get(k)) : v;
    }
  }
  // Fail-closed direction guard (Item #426 #8): if best_selected is requested but direction is unknown/conflict, force manual!
  if (supSet.has("memory_delivery_mode")) {
    const reqDelivMode =
      cleanOverrides.memory_delivery_mode ??
      (st.mode === "manual" ? cleanValues.memory_delivery_mode : undefined) ??
      getEffectiveValue(st, target, { key: "memory_delivery_mode", default: "manual" });
    if (
      resolveEffectiveDeliveryMode(target, getSelectedStartpoint(st, target), getSelectedMemorySources(st, target), reqDelivMode)
        .forcedManual
    ) {
      cleanOverrides.memory_delivery_mode = "manual";
      if (st.mode === "manual") cleanValues.memory_delivery_mode = "manual";
    }
  }
  return {
    line: target.line,
    target_id: target.id,
    mode: st.mode,
    values: cleanValues,
    overrides: cleanOverrides,
    visible_keys: visibleKeys,
  };
}

function renderAuthBar(auth) {
  const a = auth || { auth_required: true, loopback_only: false, configured: false, unlocked: false, checking: false, tokenInput: "", error: null };
  if (a.loopback_only && !a.auth_required) {
    return `
      <div class="ln-auth-bar is-unlocked mono">
        <span><i class="ln-dot"></i> SSH 隧道本机隔离 · 写入已就绪（127.0.0.1 回环免口令 · 严格同源校验）</span>
      </div>`;
  }
  if (!a.configured) {
    return `
      <div class="ln-err-banner mono" style="margin-top:8px;">
        <strong>写权限未配置 (503 Fail-Closed)</strong>：非本机回环监听必须配置 <code>RSI_BOARD_OPERATOR_TOKEN</code>，所有写操作均已关闭。
      </div>`;
  }
  if (a.unlocked) {
    return `
      <div class="ln-auth-bar is-unlocked mono">
        <span><i class="ln-dot"></i> 操作口令已解锁（全站写操作通用，含 Harvest 提交）</span>
        <button type="button" class="ln-mini-btn" id="btn-ln-auth-lock">一键锁定</button>
      </div>`;
  }
  return `
    <div class="ln-auth-bar is-locked mono">
      <span class="ln-auth-lbl">写操作已锁定：请输入本机操作口令（<code>~/.config/rsi-experiment-board/operator.env</code>）解锁</span>
      <div class="ln-auth-controls">
        <input type="password" id="ln-auth-token-input" class="ln-input mono" placeholder="输入 X-RSI-Operator-Token…" value="${escapeHtml(a.tokenInput || "")}" autocomplete="off" />
        <button type="button" class="ln-btn is-primary" id="btn-ln-auth-unlock" ${a.checking ? "disabled" : ""}>${a.checking ? "校验中…" : "解锁写权限"}</button>
      </div>
      ${a.error ? `<span class="ln-err-txt">${escapeHtml(a.error)}</span>` : ""}
    </div>`;
}

function renderAlertsStrip(alertsData, nowEpoch) {
  const alerts = Array.isArray(alertsData && alertsData.alerts) ? alertsData.alerts : [];
  const unread = alerts.filter((a) => a && !a.read);
  if (!unread.length) return "";
  return `
    <div class="ln-alerts-bar mono">
      <div class="ln-alerts-head">
        <strong>未读完赛 / 异常提醒 (${escapeHtml(String(unread.length))})</strong>
        <button type="button" class="ln-mini-btn" id="btn-ln-alerts-read-all">全部标记已读</button>
      </div>
      <div class="ln-alerts-list">
        ${unread
          .slice(0, 6)
          .map((ev) => {
            const isErr = ev.status === "failed";
            const uTxt = ev.u_local && ev.u_local.attempted ? ` · U-Local:${ev.u_local.status || "?"}` : "";
            return `
              <div class="ln-alert-row ${isErr ? "is-crit" : "is-ok"}">
                <span>
                  <span class="ln-badge ${isErr ? "is-crit" : "is-ok"}">${escapeHtml(ev.status || "done")}</span>
                  <strong>${escapeHtml(ev.run_id || "")}</strong>
                  <span class="t-dim">${escapeHtml(ev.target_name || "")} · phase=${escapeHtml(ev.phase || "?")}${escapeHtml(uTxt)} · ${escapeHtml(fmtRelativeAgo(ev.created_at, nowEpoch))}</span>
                </span>
                <button type="button" class="ln-link-btn" data-ln-read-alert="${escapeHtml(ev.event_id || "")}">已读</button>
              </div>`;
          })
          .join("")}
      </div>
    </div>`;
}

function renderServiceStrip(services, piUltraStatus = null) {
  if (!services) return "";
  const items = [
    {
      label: "Deep Research (18795)",
      ok: Boolean(services.deep_research && services.deep_research.ok),
      txt: services.deep_research && services.deep_research.ok ? "在线" : "离线",
    },
    {
      label: "Cockpit (4016)",
      ok: Boolean(services.cockpit && services.cockpit.ok),
      txt: services.cockpit && services.cockpit.ok ? "在线" : "离线",
    },
    {
      label: "systemd --user",
      ok: Boolean(services.systemd_user && services.systemd_user.ok),
      txt: (services.systemd_user && services.systemd_user.state) || "未知",
    },
    {
      label: "Kaggle Python 3.12+ venv",
      ok: Boolean(services.kaggle_python && services.kaggle_python.ok),
      txt:
        (services.kaggle_python && services.kaggle_python.ok && services.kaggle_python.version) ||
        (services.kaggle_python && services.kaggle_python.error) ||
        "不可用",
    },
    {
      label: "Darvin Python 3.12+ venv",
      ok: Boolean(services.darvin_python && services.darvin_python.ok),
      txt:
        (services.darvin_python && services.darvin_python.ok && services.darvin_python.version) ||
        (services.darvin_python && services.darvin_python.error) ||
        "不可用",
    },
  ];
  const livePiUltra =
    piUltraStatus && typeof piUltraStatus === "object"
      ? piUltraStatus
      : services.pi_ultra && typeof services.pi_ultra === "object"
      ? services.pi_ultra
      : null;
  if (livePiUltra) {
    const piInfo = classifyPiUltraStatus(livePiUltra);
    items.push({
      svc: "pi-ultra",
      label: "Pi Google AI Ultra",
      cls: piInfo.level === "ok" ? "is-ok" : piInfo.level === "crit" ? "is-crit" : "is-warn",
      txt: piInfo.shortText,
      title: piInfo.tooltip,
    });
  }
  return `
    <div class="ln-svc-strip mono">
      ${items
        .map(
          (it) => `
        <span class="ln-svc-pill ${it.cls || (it.ok ? "is-ok" : "is-warn")}"${it.svc ? ` data-svc="${escapeHtml(it.svc)}"` : ""}${it.title ? ` title="${escapeHtml(it.title)}"` : ""}>
          <i class="ln-dot"></i>
          <span>${escapeHtml(it.label)}</span>
          <strong>${escapeHtml(it.txt)}</strong>
        </span>`
        )
        .join("")}
    </div>`;
}

function renderDynamicGpuBorrowBar(st, target) {
  const caps = (target && target.capabilities) || {};
  const supported = Boolean(caps.supports_dynamic_gpu_borrow);
  const isResume = getEffectiveStartMode(st, target) === "resume";
  const controlsDisabled = !supported || isResume;
  const disabledReason = isResume
    ? "续跑模式由原运行冻结锁定，不可修改借卡策略"
    : caps.dynamic_gpu_borrow_reason || "需新版 gen2_thin wheel 后启用（当前锁定只读 v0.1.2）";
  const borrowMode = supported
    ? String(getEffectiveValue(st, target, { key: "gpu_borrow_mode", default: "dedicated" }) || "dedicated")
    : "dedicated";
  const allowIdle = supported
    ? Boolean(getEffectiveValue(st, target, { key: "gpu_borrow_allow_idle_serving", type: "boolean", default: false }))
    : false;
  const isCpuBorrow = supported && borrowMode === "cpu_dynamic_borrow";
  const rawMaxConc = supported
    ? Number(getEffectiveValue(st, target, { key: "gpu_borrow_max_concurrent_jobs", type: "number", default: 1 }) || 1)
    : 1;
  const maxConc = Number.isInteger(rawMaxConc) && rawMaxConc >= 1 && rawMaxConc <= 8 ? rawMaxConc : 1;
  const modeOverridden =
    !isResume && supported && isParamOverridden(st, target, { key: "gpu_borrow_mode", type: "select", default: "dedicated" });
  const idleOverridden =
    !isResume &&
    supported &&
    isParamOverridden(st, target, { key: "gpu_borrow_allow_idle_serving", type: "boolean", default: false });
  const concOverridden =
    !isResume &&
    isCpuBorrow &&
    isParamOverridden(st, target, { key: "gpu_borrow_max_concurrent_jobs", type: "number", default: 1 });

  return `
    <div class="ln-borrow-bar ${supported ? "" : "is-disabled"}">
      <div class="ln-borrow-row">
        <div class="ln-borrow-seg-wrap">
          <span class="ln-borrow-lbl mono">选卡模式</span>
          <div class="ln-mode-switch ln-borrow-seg" role="group" aria-label="选卡模式">
            <button type="button" class="ln-mode-btn ${!isCpuBorrow ? "is-active" : ""}"
              data-ln-borrow-mode="dedicated" ${controlsDisabled ? "disabled" : ""}
              title="${escapeHtml(!controlsDisabled ? "为主容器申请整张 GPU 租约" : disabledReason)}">
              整卡独占模式（锁整张 GPU）
            </button>
            <button type="button" class="ln-mode-btn ${isCpuBorrow ? "is-active" : ""}"
              data-ln-borrow-mode="cpu_dynamic_borrow" ${controlsDisabled ? "disabled" : ""}
              title="${escapeHtml(!controlsDisabled ? "主容器纯 CPU 启动，按需经 rsi gpu run 跨机动态借卡" : disabledReason)}">
              纯 CPU + 跨机动态借卡（不锁整张卡）
            </button>
          </div>
          ${isResume ? `<span class="ln-badge is-def mono">原运行冻结</span>` : modeOverridden ? `<span class="ln-badge is-override mono">已手动覆盖</span>` : ""}
        </div>

        <label class="ln-borrow-toggle mono ${controlsDisabled ? "is-disabled" : ""}"
          title="${escapeHtml(!controlsDisabled ? "安全默认关闭（仅借第 1 顺位纯空卡）；开启后按宽档三顺位开放拼卡：纯空卡 → 自用可拼卡(zengzhitao，留 4G+1.5G) → 他人/闲时可拼卡(留 6G+1.5G)，util<65%，80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB，硬拒孤儿显存/高算力/扎堆卡，严禁触碰他人进程或容器" : disabledReason)}">
          <input type="checkbox" data-ln-borrow-idle="1" ${allowIdle ? "checked" : ""} ${controlsDisabled ? "disabled" : ""} />
          <span>允许宽档共享拼卡（纯空 → 自用 → 他人，util&lt;65%，留 4–6G+1.5G 缓冲）</span>
          ${idleOverridden ? `<span class="ln-badge is-override">已手动覆盖</span>` : ""}
        </label>
      </div>
      ${
        isCpuBorrow
          ? `<div class="ln-borrow-row">
              <div class="ln-borrow-seg-wrap">
                <label class="ln-borrow-lbl mono" for="ln-borrow-conc-select">动态借卡并发任务数（多机多卡）</label>
                <select id="ln-borrow-conc-select" class="ln-select mono" data-ln-borrow-concurrency="1" aria-label="动态借卡并发任务数（多机多卡）" ${controlsDisabled ? "disabled" : ""} title="${escapeHtml(!controlsDisabled ? "设置单场运行的跨机借卡并发上限（1–8）" : disabledReason)}">
                  ${[1, 2, 3, 4, 5, 6, 7, 8]
                    .map(
                      (n) =>
                        `<option value="${n}" ${maxConc === n ? "selected" : ""}>${n} 任务${n === 1 ? "（默认）" : "（多机多卡并发）"}</option>`
                    )
                    .join("")}
                </select>
                ${isResume ? `<span class="ln-badge is-def mono">原运行冻结</span>` : concOverridden ? `<span class="ln-badge is-override mono">已手动覆盖</span>` : ""}
              </div>
              <span class="ln-borrow-lbl">设为 ≥2 时允许单场运行同时跨机借用 GPU16/52/03/81 上的多张空闲 GPU 并行执行任务，每张借卡独立隔离不冲突。</span>
            </div>`
          : ""
      }
      ${
        !supported
          ? `<div class="ln-borrow-disabled-note mono">
              <span class="ln-badge is-def">未启用</span>
              <span>${escapeHtml(disabledReason)}</span>
            </div>`
          : ""
      }
    </div>`;
}

function renderGpuPicker(st, target) {
  const caps = (target && target.capabilities) || {};
  const borrowBarHtml = renderDynamicGpuBorrowBar(st, target);
  if (caps.gpu_policy === "disabled") {
    return `
      <section class="plate ln-gpu-panel">
        <div class="ln-panel-head">
          <div class="ln-panel-title-wrap">
            <h3 class="ln-panel-title">算力节点与显卡能力</h3>
            <span class="ln-sub mono">当前目标 <strong>${escapeHtml(target.slug)}</strong> 为固定 CPU 模式（运行于 ${escapeHtml(caps.fixed_worker || "gpu16")}，不占用 GPU，已禁用选卡控件）</span>
          </div>
        </div>
        ${borrowBarHtml}
      </section>`;
  }

  const machinesData = (st.catalog && st.catalog.machines) || {};
  const machines = Array.isArray(machinesData.items) ? machinesData.items : [];
  const curWorker = String(getEffectiveValue(st, target, { key: "worker", default: "auto" }) || "auto").toLowerCase();
  const curIndices = String(getEffectiveValue(st, target, { key: "gpu_indices", default: "" }) || "").trim();
  const selectedSet = new Set(curIndices ? curIndices.split(",").map((x) => x.trim()) : []);
  const gpuEnabled = Boolean(getEffectiveValue(st, target, { key: "gpu_enabled", type: "boolean", default: caps.gpu_policy === "required" }));
  const isCpuBorrow = isCpuDynamicBorrowActive(st, target);
  const allowIdle = Boolean(getEffectiveValue(st, target, { key: "gpu_borrow_allow_idle_serving", type: "boolean", default: false }));
  const sp = getSelectedStartpoint(st, target);
  const minFreeThreshold = Number(
    getEffectiveValue(st, target, { key: "min_free_gib", type: "number", default: (sp && sp.min_free_gib) || caps.min_free_gib_floor || 16 })
  ) || 16;

  const normHost = (m) => {
    const mid = String(m.machine_id || "").toLowerCase();
    const name = String(m.name || "").toLowerCase();
    if (mid === "local" || name === "gpu16") return "gpu16";
    return name || mid;
  };

  if (isCpuBorrow) {
    const borrowCheck = validateGpuBorrowMinFree(st, target);
    const maxConc = Number(getEffectiveValue(st, target, { key: "gpu_borrow_max_concurrent_jobs", type: "number", default: 1 }) || 1);
    return `
      <section class="plate ln-gpu-panel is-cpu-borrow">
        <div class="ln-panel-head">
          <div class="ln-panel-title-wrap">
            <h3 class="ln-panel-title">算力节点与实时显卡选择</h3>
            <span class="ln-sub mono">
              当前：<strong>${escapeHtml(curWorker)}</strong> · 纯 CPU 起主容器 + 跨机动态借卡（不锁整张卡）· 并发上限 <strong>${escapeHtml(String(maxConc))}</strong> 任务 · 宽档拼卡默认 <strong>${allowIdle ? "开启（三顺位）" : "关闭（仅纯空卡）"}</strong> · 显存下限 <strong>≥${escapeHtml(String(borrowCheck.floor))} GiB</strong>
            </span>
          </div>
          <div class="ln-panel-actions">
            <button type="button" class="ln-btn ${curWorker === "auto" ? "is-active" : ""}" data-ln-pick-host="auto">auto 自动选宿主机</button>
            <button type="button" class="ln-btn" id="btn-ln-refresh-gpu">刷新 4016 显存</button>
          </div>
        </div>
        ${borrowBarHtml}
        <div class="ln-cpu-borrow-box mono">
          <div class="ln-cpu-borrow-hint">
            主容器纯 CPU 启动（不锁整张 GPU），按需通过 <code>rsi gpu probe</code> / <code>rsi gpu run</code> 按<strong>宽档三顺位</strong>跨机借卡：<strong>纯空卡</strong> → <strong>自用可拼卡（zengzhitao，留 4G+1.5G）</strong> → <strong>他人/闲时可拼卡（留 6G+1.5G，禁碰他人进程/容器）</strong>；均要求 <code>util&lt;65%</code>、按实际候选卡 <code>80G 剩 ≥12 GiB / 24G 剩 ≥8 GiB</code>，硬拒孤儿显存 / 高算力 / ≥4 进程扎堆卡（单进程 PyTorch allocator 限额，OOM 自动换卡）。下方仅用于选择主容器 CPU 宿主机：
          </div>
          ${!borrowCheck.ok ? `<div class="ln-borrow-disabled-note"><span class="ln-badge is-crit">显存下限校验失败</span><span>${escapeHtml(borrowCheck.message)}</span></div>` : ""}
          <div class="ln-cpu-host-strip">
            <button type="button" class="ln-btn ${curWorker === "auto" ? "is-active" : ""}" data-ln-pick-host="auto">auto (自动选宿主机)</button>
            ${machines
              .map((m) => {
                const hostKey = normHost(m);
                const online = String(m.status || "").toLowerCase() === "online";
                const isHostSel = curWorker === hostKey;
                const freeCnt = Math.max(0, Number(m.gpu_total || 0) - Number(m.gpu_busy || 0));
                return `
                  <button type="button" class="ln-btn ${isHostSel ? "is-active" : ""} ${online ? "" : "is-offline"}"
                    data-ln-pick-host="${escapeHtml(hostKey)}"
                    title="选择 ${escapeHtml(hostKey)} 作为主容器 CPU 宿主机（不锁卡）">
                    <strong>${escapeHtml(m.name || hostKey.toUpperCase())}</strong>
                    <span class="t-dim">${online ? `${escapeHtml(String(freeCnt))}/${escapeHtml(String(m.gpu_total ?? 0))} 卡闲` : "离线"}</span>
                  </button>`;
              })
              .join("")}
          </div>
        </div>
      </section>`;
  }

  return `
    <section class="plate ln-gpu-panel">
      <div class="ln-panel-head">
        <div class="ln-panel-title-wrap">
          <h3 class="ln-panel-title">算力节点与实时显卡选择</h3>
          <span class="ln-sub mono">
            当前：<strong>${escapeHtml(curWorker)}</strong>${
              gpuEnabled
                ? curIndices
                  ? ` · 指定卡 #${escapeHtml(curIndices)}${caps.multi_gpu ? "" : "（Darvin 单卡）"}`
                  : ` · 自动挑卡（门槛 ≥${escapeHtml(String(minFreeThreshold))} GiB）`
                : " · CPU 模式（点击显卡自动启用 GPU）"
            }
          </span>
        </div>
        <div class="ln-panel-actions">
          <button type="button" class="ln-btn ${curWorker === "auto" ? "is-active" : ""}" data-ln-pick-host="auto">auto 自动选卡</button>
          <button type="button" class="ln-btn" id="btn-ln-refresh-gpu">刷新 4016 显存</button>
        </div>
      </div>
      ${borrowBarHtml}
      ${
        !machines.length
          ? `<div class="ln-empty mono">Cockpit 4016 暂未返回节点信息，仍可选择 auto 或手填节点。</div>`
          : `<div class="ln-gpu-grid">
              ${machines
                .map((m) => {
                  const hostKey = normHost(m);
                  const online = String(m.status || "").toLowerCase() === "online";
                  const isHostSel = curWorker === hostKey;
                  const gpus = Array.isArray(m.gpus) ? m.gpus : [];
                  const freeCnt = Math.max(0, Number(m.gpu_total || 0) - Number(m.gpu_busy || 0));
                  return `
                    <div class="ln-host-card ${isHostSel ? "is-selected" : ""} ${online ? "" : "is-offline"}">
                      <div class="ln-host-head">
                        <button type="button" class="ln-host-pick mono" data-ln-pick-host="${escapeHtml(hostKey)}" title="点击选定此节点（自动挑卡）">
                          <strong>${escapeHtml(m.name || hostKey.toUpperCase())}</strong>
                          <span class="ln-host-meta">${online ? `${escapeHtml(String(freeCnt))}/${escapeHtml(String(m.gpu_total ?? 0))} 闲` : "离线"}</span>
                        </button>
                        <span class="ln-host-vram mono">${escapeHtml(String(m.memory_used_gb ?? "?"))}/${escapeHtml(String(m.memory_total_gb ?? "?"))}G</span>
                      </div>
                      <div class="ln-cards-row">
                        ${gpus
                          .map((g) => {
                            const idx = String(g.index);
                            const tot = Number(g.memory_total_mb) || 1;
                            const used = Number(g.memory_used_mb) || 0;
                            const freeGb = Math.max(0, (tot - used) / 1024);
                            const pct = Math.min(100, Math.round((used / tot) * 100));
                            const cardSel = gpuEnabled && isHostSel && selectedSet.has(idx);
                            const busyCls = freeGb < minFreeThreshold ? "is-busy" : freeGb < minFreeThreshold + 16 ? "is-tight" : "is-free";
                            return `
                              <button type="button" class="ln-gpu-cell ${busyCls} ${cardSel ? "is-selected" : ""}"
                                data-ln-pick-gpu="${escapeHtml(hostKey)}:${escapeHtml(idx)}"
                                title="${escapeHtml(hostKey)} #${escapeHtml(idx)} ${escapeHtml(g.name || "")} · 剩 ${escapeHtml(freeGb.toFixed(1))} GiB / ${escapeHtml((tot / 1024).toFixed(0))} GiB (${escapeHtml(String(pct))}% 已用)">
                                <span class="ln-gpu-idx mono">#${escapeHtml(idx)}</span>
                                <span class="ln-gpu-free mono">${escapeHtml(freeGb.toFixed(0))}G</span>
                                <span class="ln-gpu-bar"><i style="width:${escapeHtml(String(pct))}%"></i></span>
                              </button>`;
                          })
                          .join("")}
                      </div>
                    </div>`;
                })
                .join("")}
            </div>`
      }
    </section>`;
}

function renderParamField(st, target, param) {
  const eff = getEffectiveValue(st, target, param);
  const def = getDefaultValue(st, target, param);
  const overridden = isParamOverridden(st, target, param);
  const lockInfo = isParamLocked(st, target, param);
  const directlyEditable = [
    "start_mode", "gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs",
    "judge_preset", "judge_route_mode", "subagent_route_mode", "personal_reserve_credits",
    "l1_search_enabled", "l2_egress_enabled", "enable_dr", "dr_default_provider",
    "dr_allow_follow_up", "alt_worker_enabled", "enable_platform", "post_run_auto_u_local", "post_run_notify",
    "asset_auto_enabled", "asset_allow_remote_fetch", "batch_llm_enabled", "subagent_enabled", "subagent_model",
    "model", "auth_mode", "fetch_enabled", "paper_enabled", "default_skills", "disable_test_account_final",
  ].includes(param.key);
  const editable = st.mode === "manual" || st.unlockedInDefault.has(param.key) || overridden || directlyEditable;
  const opts = getParamOptions(st, param, target);
  const effValForRender =
    (param.key === "subagent_route_mode" ||
      param.key === "judge_route_mode" ||
      param.key === "thinking" ||
      param.key === "subagent_thinking") &&
    opts.length &&
    !opts.some((o) => o.value === eff)
      ? opts[0].value
      : eff;
  let controlHtml = "";
  if (lockInfo.locked) {
    controlHtml = `
      <div class="ln-ro-row">
        <span class="ln-ro-val mono">${escapeHtml(fmtParamVal(st, eff, param, target))}</span>
        <span class="ln-badge is-def mono">${escapeHtml(lockInfo.reason)}</span>
      </div>`;
  } else if (param.key === "dr_allowed_providers") {
    const selected = new Set(Array.isArray(eff) ? eff : []);
    controlHtml = `
      <div class="ln-acct-list mono">
        ${opts.map((o) => `
          <label class="ln-acct-check">
            <input type="checkbox" data-ln-toggle-dr-provider="${escapeHtml(o.value)}" ${selected.has(o.value) ? "checked" : ""} />
            <strong>${escapeHtml(o.label)}</strong>
          </label>`).join("")}
      </div>`;
  } else if (param.key === "submission_accounts") {
    const pool = Array.isArray(target.account_pool) && target.account_pool.length
      ? target.account_pool
      : ((st.catalog && st.catalog.kaggle_accounts) || []);
    const selected = Array.isArray(eff) ? eff.map((x) => String(x).toLowerCase()) : [];
    const subOn = Boolean(getEffectiveValue(st, target, { key: "enable_platform", type: "boolean", default: false }));
    controlHtml = `
      <div class="ln-acct-picker mono">
        <div class="ln-acct-status-row">
          <span class="t-dim">${subOn ? (selected.length ? `已选顺序：${escapeHtml(selected.join(" → "))}` : "请先选择获准账号") : "已关闭，预选账号不会开启提交"}</span>
        </div>
        <div class="ln-acct-list">
          ${pool
            .map((a) => {
              const name = String(a.account || "").toLowerCase();
              const pos = selected.indexOf(name);
              const checked = pos !== -1;
              const isMain = Boolean(a.is_main || name === "zhitaoz");
              const remTxt = `今日剩 ${a.remaining_today ?? "?"}/${a.daily_limit ?? 5}`;
              const infTxt = a.inflight_count > 0 ? ` · 排队 ${a.inflight_count}` : "";
              const activeTxt = a.active_runs?.length ? ` · 在跑 ${a.active_runs.length} 轮` : "";
              const sp = getSelectedStartpoint(st, target);
              const provisioned = sp?.account_allowlist?.includes(name);
              const poolAllowed = sp?.test_pool && !isMain && getEffectiveStartMode(st, target) !== "resume";
              const blocked = a.enabled === false || a.status === "ineligible" || (sp?.account_allowlist?.length && !provisioned && !poolAllowed);
              const taskTxt = blocked ? " · 账号或起点未授权" : provisioned ? " · 契约账号" : " · 测试池";
              return `
                <div class="ln-acct-row ${isMain ? "is-main-acct" : ""} ${checked ? "is-checked" : ""}">
                  <label class="ln-acct-check">
                    <input type="checkbox" data-ln-toggle-acct="${escapeHtml(name)}" ${checked ? "checked" : ""} ${blocked && !checked ? "disabled" : ""} />
                    <strong>${escapeHtml(name)}</strong>
                    ${isMain ? `<span class="ln-badge is-crit">主号 · 强二次确认</span>` : `<span class="ln-badge is-def">测试号 (${escapeHtml(a.alias || name)})</span>`}
                    <span class="ln-acct-quota">${escapeHtml(remTxt)}${escapeHtml(infTxt)}${escapeHtml(activeTxt)}${escapeHtml(taskTxt)}</span>
                  </label>
                  ${
                    checked && selected.length > 1
                      ? `<div class="ln-acct-order">
                          <span class="t-dim">#${escapeHtml(String(pos + 1))}</span>
                          <button type="button" class="ln-mini-btn" data-ln-move-acct="${escapeHtml(name)}:-1" ${pos === 0 ? "disabled" : ""} title="提高优先级">↑</button>
                          <button type="button" class="ln-mini-btn" data-ln-move-acct="${escapeHtml(name)}:1" ${pos === selected.length - 1 ? "disabled" : ""} title="降低优先级">↓</button>
                        </div>`
                      : checked
                        ? `<span class="t-dim">#1</span>`
                        : ""
                  }
                </div>`;
            })
            .join("")}
        </div>
      </div>`;
  } else if (!editable) {
    controlHtml = `
      <div class="ln-ro-row">
        <span class="ln-ro-val mono">${escapeHtml(fmtParamVal(st, eff, param, target))}</span>
        <button type="button" class="ln-mini-btn mono" data-ln-unlock="${escapeHtml(param.key)}">覆盖此项</button>
      </div>`;
  } else if (param.key === "l2_proxy_url") {
    const presets = (st.catalog && st.catalog.l2_proxy_presets) || param.options || [];
    const curVal = String(eff ?? "");
    const matchesPreset = presets.some((p) => String(p.value) === curVal);
    controlHtml = `
      <div class="ln-proxy-combo">
        <select class="ln-select mono" data-ln-proxy-preset="1">
          ${presets
            .map(
              (o) =>
                `<option value="${escapeHtml(o.value)}" ${String(o.value) === curVal ? "selected" : ""}>${escapeHtml(o.label)}</option>`
            )
            .join("")}
          <option value="__custom__" ${!matchesPreset && curVal ? "selected" : ""}>自定义手动输入…</option>
        </select>
        <input class="ln-input mono" type="text" data-ln-input="l2_proxy_url" data-ln-type="string"
          value="${escapeHtml(curVal)}" placeholder="http(s)://host:port（如 http://127.0.0.1:17891）" />
      </div>`;
  } else if (param.type === "boolean") {
    controlHtml = `
      <label class="ln-check-wrap mono">
        <input type="checkbox" data-ln-input="${escapeHtml(param.key)}" data-ln-type="boolean" ${eff ? "checked" : ""} />
        <span>${eff ? "已开启" : "已关闭"}</span>
      </label>`;
  } else if (param.type === "select") {
    controlHtml = `
      <select class="ln-select mono" data-ln-input="${escapeHtml(param.key)}" data-ln-type="select">
        ${opts
          .map(
            (o) =>
              `<option value="${escapeHtml(o.value)}" ${o.disabled ? "disabled" : ""} ${String(o.value) === String(effValForRender) ? "selected" : ""}>${escapeHtml(o.label)}</option>`
          )
          .join("")}
      </select>`;
  } else if (param.type === "number") {
    const dynMin =
      param.key === "min_free_gib" && isCpuDynamicBorrowActive(st, target)
        ? getBorrowMinFreeFloor(st, target)
        : param.min;
    const minFreeCheck = param.key === "min_free_gib" ? validateGpuBorrowMinFree(st, target) : null;
    const timeoutCheck =
      param.key === "score_timeout" || param.key === "delivery_timeout"
        ? validatePositiveIntTimeout(eff, param)
        : null;
    controlHtml = `
      <div class="ln-num-wrap">
        <input class="ln-input mono" type="number" data-ln-input="${escapeHtml(param.key)}" data-ln-type="number"
          value="${escapeHtml(String(eff ?? ""))}"
          ${dynMin !== undefined ? `min="${escapeHtml(String(dynMin))}"` : ""}
          ${param.max !== undefined ? `max="${escapeHtml(String(param.max))}"` : ""}
          ${param.step !== undefined ? `step="${escapeHtml(String(target.line === "darvin" && param.key === "quota_limit" ? 1 : param.step))}"` : ""} />
        ${param.unit ? `<span class="ln-unit mono">${escapeHtml(param.unit)}</span>` : ""}
      </div>
      ${minFreeCheck && !minFreeCheck.ok ? `<div class="ln-field-risk mono">${escapeHtml(minFreeCheck.message)}</div>` : ""}
      ${timeoutCheck && !timeoutCheck.ok ? `<div class="ln-field-risk mono">${escapeHtml(timeoutCheck.message)}</div>` : ""}`;
  } else {
    const ph =
      param.key === "gpu_indices"
        ? "留空自动 / 如 5 或 0,1"
        : param.key === "l2_allowed_domains"
          ? "如 pypi.org, github.com, huggingface.co"
          : "可选短后缀";
    controlHtml = `
      <input class="ln-input mono" type="text" data-ln-input="${escapeHtml(param.key)}" data-ln-type="string"
        value="${escapeHtml(String(eff ?? ""))}" placeholder="${escapeHtml(ph)}" />`;
  }

  return `
    <div class="ln-field ${overridden ? "is-overridden" : ""}">
      <div class="ln-field-head">
        <label class="ln-field-lbl">
          <span>${escapeHtml(param.label)}</span>
          <code class="ln-cli mono">${escapeHtml(param.cli_flag || "")}</code>
        </label>
        <div class="ln-field-badges mono">
          ${overridden ? `<span class="ln-badge is-override">已手动覆盖</span>` : `<span class="ln-badge is-def">默认</span>`}
          ${
            !lockInfo.locked && (overridden || (st.mode === "default" && st.unlockedInDefault.has(param.key)))
              ? `<button type="button" class="ln-link-btn mono" data-ln-reset="${escapeHtml(param.key)}">恢复默认</button>`
              : ""
          }
        </div>
      </div>
      <div class="ln-field-ctrl">${controlHtml}</div>
      <div class="ln-field-help">
        <span>${escapeHtml(param.help || "")}</span>
        ${overridden ? `<span class="ln-def-ref mono"> · 默认: ${escapeHtml(fmtParamVal(st, def, param, target))}</span>` : ""}
        ${param.risk_hint ? `<span class="ln-risk-txt"> · ${escapeHtml(param.risk_hint)}</span>` : ""}
      </div>
    </div>`;
}

function renderStartpointModeCards(st, target, curMode) {
  const caps = target.capabilities || {};
  const sup = new Set(target.supported_params || []);
  const canGreenfield = caps.supports_greenfield !== false;
  const canRes = caps.supports_resume !== false && sup.has("resume_run_id");
  const resRuns = Array.isArray(target.resumable_runs) ? target.resumable_runs : [];
  const hasResRuns = resRuns.length > 0;
  const isCont = Boolean(caps.resume_mode_label && String(caps.resume_mode_label).includes("延续"));
  const resTitle = isCont ? "新建延续目录" : "接续中断的运行";
  const resDisabledHint = !canRes ? "当前赛题不支持断点续跑" : "当前没有可接续的未封存运行";
  const cards = [
    {
      mode: "warm",
      title: "基于已有起点开新轮",
      sub: "新开一轮实验，带入起点代码与可选历史经验",
      enabled: true,
      titleAttr: "基于已有初始代码/契约开启新一轮 (warm)",
    },
    {
      mode: "greenfield",
      title: "从零重跑（无历史）",
      sub: canGreenfield ? "用空白骨架重跑，自动关闭经验树与历史目录" : "当前目标为固定开发包封装，不支持从零重跑",
      enabled: canGreenfield,
      titleAttr: canGreenfield ? "零历史污染空白骨架重跑 (greenfield)" : "当前目标不支持从零重跑（避免提交后返回 400）",
    },
    {
      mode: "resume",
      title: resTitle,
      sub: !canRes || !hasResRuns ? resDisabledHint : `${isCont ? "基于历史运行新建延续目录" : "接着未封存的已退出运行继续"}（${resRuns.length} 场可选 · 锁定原配置）`,
      enabled: canRes && hasResRuns,
      titleAttr: canRes && hasResRuns ? (caps.resume_mode_label || "接续未封存运行 (resume)") : resDisabledHint,
    },
  ];
  return `
    <div class="ln-sp-modes" role="group" aria-label="启动方式">
      ${cards
        .map(
          (c) => `
        <button type="button" class="ln-sp-mode-card ${curMode === c.mode ? "is-active" : ""} ${c.enabled ? "" : "is-disabled"}"
          data-ln-start-mode="${escapeHtml(c.mode)}" ${c.enabled ? "" : "disabled"} title="${escapeHtml(c.titleAttr)}">
          <div class="ln-sp-mode-title">${escapeHtml(c.title)}</div>
          <div class="ln-sp-mode-sub">${escapeHtml(c.sub)}</div>
        </button>`
        )
        .join("")}
    </div>`;
}

function getSourcePartAvailability(src, spId) {
  const pd = (src && src.part_details) || {};
  const compat = (src && src.compatible_by_startpoint && src.compatible_by_startpoint[spId]) || {};
  const hMap = (src && src.handoff_by_startpoint) || {};
  const hForSp = hMap[spId] || null;
  const deliv = pd.delivery || {};
  const brief = pd.brief || {};
  const tree = pd.tree || {};
  const mats = pd.materials || {};
  const skills = pd.skills || {};
  const treeOk = Boolean(tree.available && compat.tree_compatible !== false);
  const treeReason = !tree.available
    ? (tree.reason || "该轮未写回已核准的经验树")
    : compat.tree_compatible === false
      ? "经验树评测口径与当前起点不同，禁止跨尺合并"
      : "";
  const hasMatForSp = Boolean((mats.mounts && mats.mounts.length && !(hMap && Object.keys(hMap).length && !hForSp && mats.mounts.every((m) => Object.values(hMap).some((h) => h.mount === m)))) || hForSp);
  const matReason = hasMatForSp ? "" : (mats.reason || (Object.keys(hMap).length ? "所附交接资料包仅适用于对应起点" : "该轮无可挂载历史材料"));
  const hasSkillForSp = Boolean(hForSp && hForSp.skill_name);
  const skillReason = hasSkillForSp ? "" : (Object.keys(hMap).length ? "所附专用 Skill 仅适用于对应起点" : (skills.reason || "该轮无登记专用 Skill"));
  return {
    delivery: { ok: Boolean(deliv.available), verified: Boolean(deliv.verified), reason: deliv.reason || (deliv.available ? "" : "无已验证可复用交付") },
    brief: { ok: Boolean(brief.available), reason: brief.reason || (brief.available ? "" : "该轮未写回结算单") },
    tree: { ok: treeOk, reason: treeReason },
    materials: { ok: hasMatForSp, mounts: hForSp ? Array.from(new Set([...(mats.mounts || []), hForSp.mount])) : (mats.mounts || []), reason: matReason },
    skills: { ok: hasSkillForSp, names: hasSkillForSp ? [hForSp.skill_name] : [], reason: skillReason },
    handoff: hForSp,
  };
}

function getSelectedMemorySources(st, target) {
  const raw = getEffectiveValue(st, target, { key: "memory_sources", type: "json", default: [] });
  return Array.isArray(raw) ? raw : [];
}

function setMemorySourcesExplicit(st, target, nextSources) {
  const clean = Array.isArray(nextSources) ? nextSources.map((x) => ({ source_id: x.source_id, parts: [...(x.parts || [])] })) : [];
  st.overrides.memory_sources = clean;
  st.values.memory_sources = clean;
  st.unlockedInDefault.add("memory_sources");
  st.memSourceHint = null;
  if (st.toast && st.toast.kind !== "error") st.toast = null;
  // Keep legacy single-source fields clear when explicit multi-source list is active so they never conflict.
  if (clean.length > 0) {
    if ((target.supported_params || []).includes("dev_brief_id")) {
      st.overrides.dev_brief_id = "none";
      st.values.dev_brief_id = "none";
    }
    if ((target.supported_params || []).includes("tree_source_id")) {
      st.overrides.tree_source_id = "none";
      st.values.tree_source_id = "none";
    }
    const anyTree = clean.some((x) => (x.parts || []).includes("tree"));
    if ((target.supported_params || []).includes("tree_enabled")) {
      st.overrides.tree_enabled = anyTree;
      st.values.tree_enabled = anyTree;
    }
  }
}

export function computeLiveDeliveryPreview(st, target, sp, selectedSources) {
  const dMode = String(getEffectiveValue(st, target, { key: "memory_delivery_mode", default: "manual" }) || "manual");
  const spScore = sp && typeof sp.t0_dev_score === "number" ? sp.t0_dev_score : null;
  const baseMetric = String((sp && sp.metric) || (target && target.metric) || "").toLowerCase();
  const dirInfo = resolveTrustedDirection(target, sp, selectedSources);
  const mk = (overrides) => ({
    mode: "best_selected",
    effectiveMode: "best_selected",
    requestedMode: dMode,
    direction: dirInfo.direction,
    directionStatus: dirInfo.status,
    directionWarning: null,
    winnerLabel: (sp && sp.label) || "当前所选起点",
    devScore: spScore,
    lbScore: null,
    fallback: true,
    forcedManual: false,
    reason: "",
    skipped: [],
    ...overrides,
  });
  if (dMode !== "best_selected") {
    return mk({
      mode: "manual",
      effectiveMode: "manual",
      directionWarning: dirInfo.warning,
      reason: "手动起点模式，直接沿用上方所选初始代码与规则包。",
    });
  }
  if (dirInfo.direction === null) {
    return mk({
      mode: "manual",
      effectiveMode: "manual",
      requestedMode: "best_selected",
      direction: null,
      directionWarning: dirInfo.warning,
      forcedManual: true,
      reason: dirInfo.warning,
    });
  }
  const dir = dirInfo.direction;
  const srcById = new Map(((target && target.memory_sources) || []).map((s) => [s.source_id, s]));
  const eligible = [];
  const skipped = [];
  (Array.isArray(selectedSources) ? selectedSources : []).forEach((entry, idx) => {
    if (!(entry.parts || []).includes("delivery")) return;
    const src = srcById.get(entry.source_id);
    if (!src) return;
    const d = (src.part_details && src.part_details.delivery) || {};
    if (!d.verified) {
      skipped.push(`${src.source_id}（${d.reason || "未通过同尺验证"}）`);
      return;
    }
    if (baseMetric && d.metric && String(d.metric).toLowerCase() !== baseMetric) {
      skipped.push(`${src.source_id}（指标口径不同）`);
      return;
    }
    if (typeof d.dev_score !== "number" || !Number.isFinite(d.dev_score)) {
      skipped.push(`${src.source_id}（缺少实测 DEV 数字分）`);
      return;
    }
    eligible.push({ rank: d.dev_score * dir, idx, src, d });
  });
  if (!eligible.length) {
    return mk({
      requestedMode: "best_selected",
      reason: skipped.length
        ? `无合格同尺已验证交付（跳过：${skipped.slice(0, 3).join("；")}），保留当前有效起点。`
        : "尚未勾选包含已验证交付的历史来源，保留当前有效起点。",
      skipped,
    });
  }
  eligible.sort((a, b) => (b.rank !== a.rank ? b.rank - a.rank : a.idx - b.idx));
  const best = eligible[0];
  if (spScore !== null && best.rank <= spScore * dir) {
    return mk({
      requestedMode: "best_selected",
      reason: `当前起点保底 T0 (${fmtScore(spScore)}) 不低于所选来源最优 (${best.src.source_id} · ${fmtScore(best.d.dev_score)})，保留原起点。`,
      skipped,
    });
  }
  return mk({
    requestedMode: "best_selected",
    winnerLabel: `${best.src.source_id}${best.d.candidate_id ? ` · ${best.d.candidate_id.slice(0, 14)}` : ""}`,
    devScore: best.d.dev_score,
    lbScore: typeof best.d.public_lb_score === "number" ? best.d.public_lb_score : null,
    fallback: false,
    reason: `按可信方向(${dir === -1 ? "越小越好" : "越大越好"})与同尺实测 DEV 选中 ${best.src.source_id}（DEV ${fmtScore(best.d.dev_score)}${typeof best.d.public_lb_score === "number" ? ` · Public LB ${fmtScore(best.d.public_lb_score)}` : ""}），Host 预检将做最终验封。`,
    skipped,
  });
}

function fmtContextStateLabel(state) {
  const s = String(state || "idle").toLowerCase();
  const map = {
    idle: "空闲",
    pending: "排队等待切换",
    switching: "切换中（不可撤回）",
    completed: "已换代",
    cancelled: "已撤回",
    stopped: "已停止",
    failed: "切换失败",
  };
  return map[s] || s;
}

export function applyMemoryPreset(st, target, presetName) {
  if (!target) return false;
  const sup = new Set(target.supported_params || []);
  const caps = target.capabilities || {};
  const curMode = getEffectiveStartMode(st, target);
  const sp = getSelectedStartpoint(st, target);
  const spId = (sp && sp.id) || "";
  if (presetName === "full_inherit") {
    if (curMode !== "warm") {
      st.memSourceHint = "「完整继承」仅适用于开新轮 (warm) 模式。";
      return false;
    }
    const current = getSelectedMemorySources(st, target);
    if (!current.length) {
      st.memSourceHint = "先选择要继承的轮次：请在下方同题历史来源勾选至少 1 轮，再点「完整继承」（禁止隐式抓全局最新）。";
      st.toast = null;
      return false;
    }
    st.memSourceHint = null;
    st.toast = null;
    const srcById = new Map((target.memory_sources || []).map((s) => [s.source_id, s]));
    const expanded = [];
    for (const item of current) {
      const src = srcById.get(item.source_id);
      if (!src) continue;
      const avail = getSourcePartAvailability(src, spId);
      const parts = MEMORY_PART_META.map((m) => m.key).filter((k) => avail[k] && avail[k].ok);
      if (parts.length) expanded.push({ source_id: item.source_id, parts });
    }
    st.memPartGlobals = { delivery: true, brief: true, tree: true, materials: true, skills: true };
    setMemorySourcesExplicit(st, target, expanded);
    const inheritDirInfo = resolveTrustedDirection(target, sp, expanded);
    const inheritDelivMode = inheritDirInfo.direction !== null ? "best_selected" : "manual";
    if (sup.has("memory_delivery_mode")) {
      st.overrides.memory_delivery_mode = inheritDelivMode;
      st.values.memory_delivery_mode = inheritDelivMode;
      st.unlockedInDefault.add("memory_delivery_mode");
    }
    if (sup.has("isolate_cache")) {
      st.overrides.isolate_cache = true;
      st.values.isolate_cache = true;
    }
    if (sup.has("post_run_auto_u_local")) {
      st.overrides.post_run_auto_u_local = true;
      st.values.post_run_auto_u_local = true;
    }
    if (sup.has("post_run_save_assets")) {
      st.overrides.post_run_save_assets = true;
      st.values.post_run_save_assets = true;
    }
    if (sup.has("post_run_notify")) {
      st.overrides.post_run_notify = true;
      st.values.post_run_notify = true;
    }
    if (sup.has("tree_writeback_enabled") && target.line === "kaggle") {
      st.overrides.tree_writeback_enabled = true;
      st.values.tree_writeback_enabled = true;
    }
    st.toast = { kind: "ok", text: `已对所选 ${expanded.length} 个来源应用「完整继承」预设（自动展开可用交付/简报/树/资料/Skill 与轮后留存）。` };
    return true;
  }
  if (presetName === "clean_fresh") {
    if (curMode === "resume") {
      st.toast = { kind: "warn", text: "续跑模式锁定原策略，不可切换为「干净新开」。" };
      return false;
    }
    setMemorySourcesExplicit(st, target, []);
    if (sup.has("memory_delivery_mode")) {
      st.overrides.memory_delivery_mode = "manual";
      st.values.memory_delivery_mode = "manual";
    }
    if (sup.has("dev_brief_id")) {
      st.overrides.dev_brief_id = "none";
      st.values.dev_brief_id = "none";
    }
    if (sup.has("tree_source_id")) {
      st.overrides.tree_source_id = "none";
      st.values.tree_source_id = "none";
    }
    if (sup.has("tree_enabled") && !caps.tree_locked) {
      st.overrides.tree_enabled = false;
      st.values.tree_enabled = false;
    }
    if (sup.has("isolate_cache")) {
      st.overrides.isolate_cache = true;
      st.values.isolate_cache = true;
    }
    st.toast = { kind: "ok", text: "已设为「干净新开」：显式传空历史来源（memory.sources=[]）并开启旧缓存隔离，绝不回退抓取全局最新。" };
    return true;
  }
  if (presetName === "reset_mem") {
    for (const k of [
      "memory_sources", "memory_delivery_mode", "dev_brief_id", "tree_source_id", "tree_enabled",
      "tree_writeback_enabled", "isolate_cache", "context_auto_compact", "context_reset_interval_min",
      "context_reset_context_tokens", "post_run_auto_u_local", "post_run_save_assets", "post_run_notify", "default_skills",
    ]) {
      delete st.overrides[k];
      st.unlockedInDefault.delete(k);
      if (target.defaults && Object.prototype.hasOwnProperty.call(target.defaults, k)) {
        st.values[k] = target.defaults[k];
      }
    }
    st.toast = { kind: "ok", text: "已恢复记忆与上下文默认设置。" };
    return true;
  }
  return false;
}

function renderMemorySourcesZone(st, target, curMode, sp) {
  const spId = (sp && sp.id) || "";
  const caps = target.capabilities || {};
  const sup = new Set(target.supported_params || []);
  const allSources = Array.isArray(target.memory_sources) ? target.memory_sources : [];
  const selected = getSelectedMemorySources(st, target);
  const selMap = new Map(selected.map((x, idx) => [x.source_id, { item: x, idx }]));
  const dMode = String(getEffectiveValue(st, target, { key: "memory_delivery_mode", default: "manual" }) || "manual");
  const delivPreview = computeLiveDeliveryPreview(st, target, sp, selected);
  const memDisabled = curMode === "resume";

  // R18 c89b smart guard: surface matching handoff pack when not yet selected!
  let handoffPromptHtml = "";
  if (curMode === "warm" && spId) {
    const curBrief = String(getEffectiveValue(st, target, { key: "dev_brief_id", default: "none" }) || "none");
    const matchingSrc = allSources.find((s) => s.handoff_by_startpoint && s.handoff_by_startpoint[spId]);
    if (matchingSrc) {
      const h = matchingSrc.handoff_by_startpoint[spId];
      const alreadyPicked =
        (selMap.has(matchingSrc.source_id) && (selMap.get(matchingSrc.source_id).item.parts || []).includes("brief")) ||
        curBrief === h.brief_id;
      if (!alreadyPicked) {
        handoffPromptHtml = `
          <div class="ln-mem-handoff-banner mono">
            <span><strong>配套交接包未选：</strong>当前起点存在「${escapeHtml(h.label)}」（含结算单 / 资料 <code>${escapeHtml(h.mount || "-")}</code> / Skill <code>${escapeHtml(h.skill_name || "-")}</code>），是否一键带入？</span>
            <button type="button" class="ln-mini-btn is-primary mono" data-ln-apply-handoff="${escapeHtml(matchingSrc.source_id)}">一键补全此交接包</button>
          </div>`;
      }
    }
  }

  const isSnapshotSp = Boolean(
    sp && (sp.snapshot || /快照恢复/.test(String(sp.label || "")) || /快照/.test(String(sp.submission_disabled_reason || "")))
  );
  const snapshotBannerHtml =
    isSnapshotSp
      ? `<div class="ln-warn-banner mono" style="margin:0;"><strong>开局工作区快照：</strong>此起点仅在开新轮时复制离线快照并禁止线上提交，不等同于轮内对话自动清空。</div>`
      : "";

  const versionHintHtml =
    caps.supports_memory_v2 === false
      ? `<div class="ln-sp-mem-hint">提示：当前探测到本线运行器为旧版，多源合并/轮内上下文将在新版运行器上线后生效；目前保持默认可正常兼容旧路径。</div>`
      : "";

  const globals = st.memPartGlobals || { delivery: true, brief: true, tree: true, materials: true, skills: true };
  const selectedTreeCount = selected.filter((x) => (x.parts || []).includes("tree")).length;

  const memSourceHintHtml = st.memSourceHint
    ? `<div class="ln-warn-banner mono" id="ln-mem-source-hint" style="margin:6px 0 0;">${escapeHtml(st.memSourceHint)}</div>`
    : "";

  const srcRowsHtml = !allSources.length
    ? `${memSourceHintHtml}<div class="ln-sp-mem-hint">当前赛题暂无历史运行或封存来源（首轮完赛后自动出现；支持上方直接按契约起点运行）。</div>`
    : `${memSourceHintHtml}<div class="ln-mem-src-list">
        ${allSources
          .map((src) => {
            const avail = getSourcePartAvailability(src, spId);
            const selInfo = selMap.get(src.source_id);
            const isSel = Boolean(selInfo);
            const chosenParts = isSel ? new Set(selInfo.item.parts || []) : new Set();
            const deliv = (src.part_details && src.part_details.delivery) || {};
            const anyOk = MEMORY_PART_META.some((m) => avail[m.key] && avail[m.key].ok);
            const pillsHtml = MEMORY_PART_META.map((m) => {
              const info = avail[m.key];
              const isOn = isSel && chosenParts.has(m.key);
              const cls = isOn ? "is-on" : info.ok ? "" : "is-off";
              const title = info.ok
                ? `${m.label}可用${isOn ? "（已勾选）" : ""}`
                : `${m.label}不可用：${info.reason || "无"}`;
              return `<span class="ln-mem-pill ${cls} mono" title="${escapeHtml(title)}">${escapeHtml(m.short)}</span>`;
            }).join("");

            const advHtml =
              isSel && st.memAdvOpen
                ? `<div class="ln-mem-src-adv mono">
                    ${MEMORY_PART_META.map((m) => {
                      const info = avail[m.key];
                      const chk = chosenParts.has(m.key);
                      return `
                        <label class="ln-check-wrap ${!info.ok ? "is-disabled" : ""}" title="${escapeHtml(info.reason || m.label)}">
                          <input type="checkbox" data-ln-mem-part="${escapeHtml(src.source_id)}:${escapeHtml(m.key)}" ${chk ? "checked" : ""} ${!info.ok || memDisabled ? "disabled" : ""} />
                          <span>${escapeHtml(m.label)}</span>
                        </label>`;
                    }).join("")}
                  </div>`
                : "";

            return `
              <div class="ln-mem-src-item ${isSel ? "is-selected" : ""}">
                <div class="ln-mem-src-top">
                  <label class="ln-mem-src-main mono">
                    <input type="checkbox" data-ln-mem-toggle-src="${escapeHtml(src.source_id)}" ${isSel ? "checked" : ""} ${!anyOk || memDisabled ? "disabled" : ""} />
                    ${isSel ? `<span class="ln-badge is-override">#${escapeHtml(String(selInfo.idx + 1))}</span>` : ""}
                    <strong>${escapeHtml(src.label || src.source_id)}</strong>
                    ${typeof deliv.dev_score === "number" ? `<span class="ln-badge is-def">DEV ${escapeHtml(fmtScore(deliv.dev_score))}</span>` : (deliv.available && deliv.reason ? `<span class="ln-badge is-warn" title="${escapeHtml(deliv.reason)}">无实测数字分</span>` : "")}
                    ${typeof deliv.public_lb_score === "number" ? `<span class="ln-badge is-ok">LB ${escapeHtml(fmtScore(deliv.public_lb_score))}</span>` : ""}
                    ${avail.tree && !avail.tree.ok && src.part_details && src.part_details.tree && src.part_details.tree.available ? `<span class="ln-badge is-warn" title="${escapeHtml(avail.tree.reason || "异尺不可带树")}">异尺禁树</span>` : ""}
                    ${avail.handoff ? `<span class="ln-badge is-ok" title="${escapeHtml(avail.handoff.label)}">含配套包:${escapeHtml(avail.handoff.mount)}</span>` : ""}
                  </label>
                  <div class="ln-mem-src-pills">
                    ${pillsHtml}
                    ${
                      isSel && selected.length > 1
                        ? `<button type="button" class="ln-mini-btn mono" data-ln-mem-move="${escapeHtml(src.source_id)}:-1" ${selInfo.idx === 0 ? "disabled" : ""} title="上移合并顺序">↑</button>
                           <button type="button" class="ln-mini-btn mono" data-ln-mem-move="${escapeHtml(src.source_id)}:1" ${selInfo.idx === selected.length - 1 ? "disabled" : ""} title="下移合并顺序">↓</button>`
                        : ""
                    }
                  </div>
                </div>
                ${!anyOk ? `<div class="ln-sp-mem-hint">不可选：${escapeHtml((src.compatible_by_startpoint && src.compatible_by_startpoint[spId] && src.compatible_by_startpoint[spId].reason) || "当前起点无可用产物")}</div>` : ""}
                ${advHtml}
              </div>`;
          })
          .join("")}
      </div>`;

  const isoOn = Boolean(getEffectiveValue(st, target, { key: "isolate_cache", type: "boolean", default: false }));
  const defSkillsOn = Boolean(getEffectiveValue(st, target, { key: "default_skills", type: "boolean", default: true }));
  const contractTreeLabel = target.tree_source_label && !selectedTreeCount ? target.tree_source_label : "";
  const contractTreeOn = Boolean(getEffectiveValue(st, target, { key: "tree_enabled", type: "boolean", default: false }));

  return `
    <div class="ln-mem-zone">
      <div class="ln-mem-zone-head">
        <span class="ln-mem-zone-title"><span class="ln-mem-zone-idx mono">1</span>开局继承（同题显式来源 · 交付 / 简报 / 树 / 资料 / Skill / 隔离）</span>
        <span class="mono t-dim">已选 ${escapeHtml(String(selected.length))} / ${escapeHtml(String(allSources.length))} 源${selectedTreeCount >= 2 ? ` · 自动合并 ${selectedTreeCount} 棵树` : ""}</span>
      </div>
      ${handoffPromptHtml}
      ${snapshotBannerHtml}
      ${versionHintHtml}

      <div class="ln-mem-delivery-box mono">
        <div class="ln-mem-delivery-row">
          <span><strong>交付起点模式：</strong></span>
          <div class="ln-mem-preset-btns">
            <label class="ln-check-wrap">
              <input type="radio" name="ln-delivery-mode" data-ln-input="memory_delivery_mode" data-ln-type="select" value="manual" ${delivPreview.effectiveMode === "manual" ? "checked" : ""} ${memDisabled ? "disabled" : ""} />
              <span>手动指定起点</span>
            </label>
            <label class="ln-check-wrap" title="${escapeHtml(delivPreview.directionWarning || "按可信显式方向自动匹配所选来源同尺已验证冠军")}">
              <input type="radio" name="ln-delivery-mode" data-ln-input="memory_delivery_mode" data-ln-type="select" value="best_selected" ${delivPreview.effectiveMode === "best_selected" ? "checked" : ""} ${memDisabled || delivPreview.direction === null ? "disabled" : ""} />
              <span>自动匹配所选来源同尺已验证冠军${delivPreview.direction === null ? "（缺可信方向，已回退手选）" : ""}</span>
            </label>
          </div>
        </div>
        ${
          delivPreview.directionWarning
            ? `<div class="ln-warn-banner mono" style="margin:4px 0 0;">${escapeHtml(delivPreview.directionWarning)}</div>`
            : ""
        }
        <div class="ln-sp-mem-hint">
          当前匹配：<strong>${escapeHtml(delivPreview.winnerLabel)}</strong>
          ${delivPreview.devScore !== null ? ` · DEV <strong>${escapeHtml(fmtScore(delivPreview.devScore))}</strong>` : ""}
          ${delivPreview.lbScore !== null ? ` · Public LB <strong>${escapeHtml(fmtScore(delivPreview.lbScore))}</strong>` : ""}
          — ${escapeHtml(delivPreview.reason)}
        </div>
      </div>

      <div class="ln-mem-global-bar mono">
        <div class="ln-mem-global-checks">
          <span class="t-dim">全局继承项：</span>
          ${MEMORY_PART_META.map(
            (m) => `
            <label class="ln-check-wrap">
              <input type="checkbox" data-ln-mem-global="${escapeHtml(m.key)}" ${globals[m.key] ? "checked" : ""} ${memDisabled ? "disabled" : ""} />
              <span>${escapeHtml(m.label)}</span>
            </label>`
          ).join("")}
        </div>
        <div class="ln-mem-preset-btns">
          ${selected.length ? `<button type="button" class="ln-mini-btn mono" id="btn-ln-mem-clear-sources" ${memDisabled ? "disabled" : ""}>清空已选来源</button>` : ""}
          <button type="button" class="ln-mini-btn mono" id="btn-ln-mem-toggle-adv">${st.memAdvOpen ? "收起逐源例外" : "展开逐源例外"}</button>
        </div>
      </div>

      ${srcRowsHtml}

      <div class="ln-sp-mem-grid">
        <div class="ln-sp-mem-card">
          <div class="ln-sp-mem-head"><strong>核心方法论 Skills</strong><span class="ln-badge is-def mono">通用底座</span></div>
          <label class="ln-check-wrap mono">
            <input type="checkbox" data-ln-input="default_skills" data-ln-type="boolean" ${defSkillsOn ? "checked" : ""} ${memDisabled ? "disabled" : ""} />
            <span>加载核心方法论 Skills</span>
          </label>
          <div class="ln-sp-mem-hint">通用科研技能包；专用 Skill（如 quantum-history / rsi-evidence）按上方勾选来源独立加载。</div>
        </div>
        ${
          contractTreeLabel
            ? `<div class="ln-sp-mem-card">
                <div class="ln-sp-mem-head"><strong>合同固定参考树</strong><span class="ln-badge is-def mono">${escapeHtml(contractTreeLabel)}</span></div>
                <label class="ln-check-wrap mono">
                  <input type="checkbox" data-ln-input="tree_enabled" data-ln-type="boolean" ${contractTreeOn ? "checked" : ""} ${memDisabled ? "disabled" : ""} />
                  <span>带入合同固定参考 (${escapeHtml(contractTreeLabel)})</span>
                </label>
                <div class="ln-sp-mem-hint">属于赛题合同固有输入，与历史多源经验树独立区分并标明出处。</div>
              </div>`
            : `<div class="ln-sp-mem-card">
                <div class="ln-sp-mem-head"><strong>新会话与旧单源兼容</strong></div>
                <div class="ln-sp-mem-hint">新开轮 (warm/greenfield) 默认独立新会话。如需按旧单源方式挑选简报/单树：</div>
                <button type="button" class="ln-mini-btn mono" id="btn-ln-toggle-legacy-single">${st.legacySingleOpen ? "收起旧单源选择器" : "展开旧单源选择器"}</button>
              </div>`
        }
        ${
          sup.has("isolate_cache")
            ? `<div class="ln-sp-mem-card">
                <div class="ln-sp-mem-head">
                  <strong>旧缓存与历史目录隔离</strong>
                  ${curMode === "greenfield" && !isoOn ? `<span class="ln-badge is-warn mono">未隔离</span>` : ""}
                </div>
                <label class="ln-check-wrap mono">
                  <input type="checkbox" data-ln-input="isolate_cache" data-ln-type="boolean" ${isoOn ? "checked" : ""} ${memDisabled ? "disabled" : ""} />
                  <span>屏蔽历史参考目录与旧缓存</span>
                </label>
                <div class="ln-sp-mem-hint">${
                  target.line === "darvin"
                    ? "Darvin 当前无共享缓存挂载，仅记录隔离设置。"
                    : "隐藏契约中未显式勾选的 history / prior 目录并隔离旧缓存；显式勾选的历史材料单独只读挂载。"
                }</div>
              </div>`
            : ""
        }
      </div>
      ${st.legacySingleOpen && !selected.length ? renderStartpointMemoryGrid(st, target, curMode) : ""}
    </div>`;
}

function renderInRoundContextZone(st, target, curMode) {
  const caps = target.capabilities || {};
  const autoCompact = Boolean(getEffectiveValue(st, target, { key: "context_auto_compact", type: "boolean", default: true }));
  const intervalMin = Number(getEffectiveValue(st, target, { key: "context_reset_interval_min", type: "number", default: 0 }) || 0);
  const resetTokens = Number(getEffectiveValue(st, target, { key: "context_reset_context_tokens", type: "number", default: 0 }) || 0);
  const locked = curMode === "resume" || caps.supports_memory_v2 === false;
  const lockHint = curMode === "resume"
    ? "续跑模式沿用原轮冻结上下文策略"
    : caps.supports_memory_v2 === false
      ? "当前运行器版本暂未启用 #357 上下文策略（升级新版运行器后开放）"
      : "";
  const badges = [
    `<span class="ln-badge ${autoCompact ? "is-ok" : "is-warn"} mono">自动压缩 ${autoCompact ? "开" : "关"}</span>`,
    `<span class="ln-badge ${intervalMin > 0 ? "is-override" : "is-def"} mono">定时清空 ${intervalMin > 0 ? `每 ${intervalMin} 分钟` : "关"}</span>`,
    `<span class="ln-badge ${resetTokens > 0 ? "is-override" : "is-def"} mono">Token 清空 ${resetTokens > 0 ? `${resetTokens} tok` : "关"}</span>`,
    `<span class="ln-badge ${caps.supports_context_reset ? "is-ok" : "is-def"} mono">手动清空 ${caps.supports_context_reset ? "新版支持" : "旧版未接入"}</span>`,
  ].join(" ");

  return `
    <div class="ln-mem-zone">
      <div class="ln-mem-zone-head">
        <span class="ln-mem-zone-title"><span class="ln-mem-zone-idx mono">2</span>轮内上下文（自动压缩 · 定时/Token 清空 · 手动清空）</span>
        <div class="ln-mem-preset-btns">
          ${badges}
          <button type="button" class="ln-mini-btn mono" id="btn-ln-toggle-ctx-zone">${st.ctxPanelOpen ? "收起设置" : "展开设置"}</button>
        </div>
      </div>
      ${
        st.ctxPanelOpen
          ? `${lockHint ? `<div class="ln-sp-mem-hint">${escapeHtml(lockHint)}</div>` : ""}
             <div class="ln-mem-ctx-grid">
               <div class="ln-sp-mem-card">
                 <div class="ln-sp-mem-head"><strong>轮内自动压缩</strong><code class="ln-cli mono">auto_compact</code></div>
                 <label class="ln-check-wrap mono ${locked ? "is-disabled" : ""}">
                   <input type="checkbox" data-ln-input="context_auto_compact" data-ln-type="boolean" ${autoCompact ? "checked" : ""} ${locked ? "disabled" : ""} />
                   <span>开启原生自动压缩</span>
                 </label>
                 <div class="ln-sp-mem-hint">${autoCompact ? "默认开启，长对话自动压缩防止溢出。" : "警告：关闭后高上下文可能触发溢出风险，建议配合自动或手动清空。"}</div>
               </div>
               <div class="ln-sp-mem-card">
                 <div class="ln-sp-mem-head"><strong>定时自动清空（分钟）</strong><code class="ln-cli mono">reset_interval_sec</code></div>
                 <input class="ln-input mono" type="number" min="0" max="1440" step="5" data-ln-input="context_reset_interval_min" data-ln-type="number" value="${escapeHtml(String(intervalMin))}" ${locked ? "disabled" : ""} />
                 <div class="ln-sp-mem-hint">0 表示关闭；按本代启动墙钟到期在安全批次换新对话（自动转秒写入 Profile）。</div>
               </div>
               <div class="ln-sp-mem-card">
                 <div class="ln-sp-mem-head"><strong>Token 阈值自动清空</strong><code class="ln-cli mono">reset_context_tokens</code></div>
                 <input class="ln-input mono" type="number" min="0" max="2000000" step="10000" data-ln-input="context_reset_context_tokens" data-ln-type="number" value="${escapeHtml(String(resetTokens))}" ${locked ? "disabled" : ""} />
                 <div class="ln-sp-mem-hint">0 表示关闭；支持与定时并用。仅换新对话，保留文件、预算、结果与失败记录，不吞在途任务。</div>
               </div>
             </div>`
          : `<div class="ln-sp-mem-hint">安全批次换新对话：保留工作文件、预算、实验结果与失败记录，不重启容器、不吞在途任务。运行中可在下方控制台或总览卡随时手动清空与撤回。</div>`
      }
    </div>`;
}

function renderPostRunZone(st, target, curMode) {
  const autoU = Boolean(getEffectiveValue(st, target, { key: "post_run_auto_u_local", type: "boolean", default: true }));
  const wbOn = Boolean(getEffectiveValue(st, target, { key: "tree_writeback_enabled", type: "boolean", default: target.line === "kaggle" }));
  const saveAssets = Boolean(getEffectiveValue(st, target, { key: "post_run_save_assets", type: "boolean", default: true }));
  const notifyOn = Boolean(getEffectiveValue(st, target, { key: "post_run_notify", type: "boolean", default: true }));
  const locked = curMode === "resume";
  return `
    <div class="ln-mem-zone">
      <div class="ln-mem-zone-head">
        <span class="ln-mem-zone-title"><span class="ln-mem-zone-idx mono">3</span>轮后收尾（总结 · 经验树回写 · 可复用资产 · 通知）</span>
        <span class="mono t-dim">由 Board ExecStopPost Hook 执行并按 attempt 记回执</span>
      </div>
      <div class="ln-mem-post-grid">
        <div class="ln-sp-mem-card">
          <label class="ln-check-wrap mono ${locked ? "is-disabled" : ""}">
            <input type="checkbox" data-ln-input="post_run_auto_u_local" data-ln-type="boolean" ${autoU ? "checked" : ""} ${locked ? "disabled" : ""} />
            <span><strong>轮后总结 (U-Local)</strong></span>
          </label>
          <div class="ln-sp-mem-hint">完赛自动产出宿主机权威结算单 DEV_BRIEF_NEXT.md。</div>
        </div>
        <div class="ln-sp-mem-card">
          <label class="ln-check-wrap mono ${locked || !autoU ? "is-disabled" : ""}">
            <input type="checkbox" data-ln-input="tree_writeback_enabled" data-ln-type="boolean" ${wbOn ? "checked" : ""} ${locked || !autoU ? "disabled" : ""} />
            <span><strong>经验树回写</strong></span>
          </label>
          <div class="ln-sp-mem-hint">${autoU ? "发布至本轮 u-local/TREE_NEXT.md，不改旧源。" : "已随轮后总结关闭自动禁用。"}</div>
        </div>
        <div class="ln-sp-mem-card">
          <label class="ln-check-wrap mono ${locked || !autoU ? "is-disabled" : ""}">
            <input type="checkbox" data-ln-input="post_run_save_assets" data-ln-type="boolean" ${saveAssets ? "checked" : ""} ${locked || !autoU ? "disabled" : ""} />
            <span><strong>保存可复用资产</strong></span>
          </label>
          <div class="ln-sp-mem-hint">${autoU ? "保留核准制品为后轮可选索引；关闭不删原证据。" : "已随轮后总结关闭自动禁用。"}</div>
        </div>
        <div class="ln-sp-mem-card">
          <label class="ln-check-wrap mono">
            <input type="checkbox" data-ln-input="post_run_notify" data-ln-type="boolean" ${notifyOn ? "checked" : ""} />
            <span><strong>完赛与异常通知</strong></span>
          </label>
          <div class="ln-sp-mem-hint">独立开关：完赛或异常写入完成事件并顶部提醒。</div>
        </div>
      </div>
    </div>`;
}

function renderStartpointMemoryGrid(st, target, curMode) {
  const sup = new Set(target.supported_params || []);
  const caps = target.capabilities || {};
  const cards = [];
  const brief = target.dev_briefs?.find(b => b.id === getEffectiveValue(st, target, {key:"dev_brief_id"}));
  const sourceId = getEffectiveValue(st, target, {key:"tree_source_id"});
  const autoU = getEffectiveValue(st, target, {key:"post_run_auto_u_local", default:true});

  if (sup.has("tree_enabled") || sup.has("tree_writeback_enabled")) {
    const treeAvailable = target.tree_available !== false || Boolean(caps.tree_locked);
    const treeOn = Boolean(getEffectiveValue(st, target, { key: "tree_enabled", type: "boolean", default: true }));
    const wbOn = Boolean(getEffectiveValue(st, target, { key: "tree_writeback_enabled", type: "boolean", default: true }));
    const treeLocked = Boolean(caps.tree_locked || (!treeAvailable && !treeOn));
    const treeNote = brief && !brief.has_tree ? "同轮没有核准的经验树，请关闭读树或更换材料" : caps.tree_locked
      ? "本赛题强制带入长期经验树"
      : !treeAvailable
        ? "本赛题暂无已发布经验树（首轮完赛后自动产出）"
        : target.tree_source_label
          ? `来源：${target.tree_source_label}`
          : "带入赛题跨多轮积累的经验总表 (TREE.md)";
    cards.push(`
      <div class="ln-sp-mem-card">
        <div class="ln-sp-mem-head">
          <strong>赛题长期经验树</strong>
          ${caps.tree_locked ? `<span class="ln-badge is-def mono">强制带入</span>` : !treeAvailable ? `<span class="ln-badge is-def mono">暂无树</span>` : ""}
        </div>
        ${
          sup.has("tree_enabled")
            ? `<label class="ln-check-wrap mono ${treeLocked ? "is-disabled" : ""}">
                <input type="checkbox" data-ln-input="tree_enabled" data-ln-type="boolean" ${treeOn ? "checked" : ""} ${treeLocked ? "disabled" : ""} />
                <span>开局带入长期经验树</span>
              </label>`
            : ""
        }
        ${!brief && target.tree_sources?.length ? `<select class="ln-select mono" data-ln-input="tree_source_id" data-ln-type="select">
          <option value="none">${target.line === "darvin" && target.runner_kind === "darvin_ppt322_gen2" ? "契约树" : "请选择历史轮次"}</option>
          ${target.tree_sources.map(t => `<option value="${escapeHtml(t.id)}" ${sourceId === t.id ? "selected" : ""}>${escapeHtml(t.label)}</option>`).join("")}
        </select>` : ""}
        <div class="ln-sp-mem-hint">${escapeHtml(treeNote)}</div>
        ${
          sup.has("tree_writeback_enabled")
            ? `<label class="ln-check-wrap mono ln-sp-subcheck">
                <input type="checkbox" data-ln-input="tree_writeback_enabled" data-ln-type="boolean" ${autoU ? "" : "disabled"} ${wbOn ? "checked" : ""} />
                <span>完赛后更新经验树（供下轮用）</span>
              </label>
              <div class="ln-sp-mem-hint">仅发布到本轮 u-local，不改源。需要开启完赛自动复盘。</div>`
            : ""
        }
      </div>`);
  }

  if (sup.has("dev_brief_id")) {
    const briefs = Array.isArray(target.dev_briefs) ? target.dev_briefs : [];
    const curBrief = String(getEffectiveValue(st, target, { key: "dev_brief_id", default: "none" }) || "none");
    const opts = [{ value: "none", label: "不带入" }, ...briefs.map(b => {
      const blocked = b.task_id && (curMode !== "warm" || getSelectedStartpoint(st, target)?.id !== b.task_id);
      return {value:b.id, disabled:blocked, label:b.label + (blocked ? " · 需要 " + b.task_id : "")};
    })];
    const hasMatch = opts.some((o) => String(o.value) === curBrief);
    cards.push(`
      <div class="ln-sp-mem-card">
        <div class="ln-sp-mem-head">
          <strong>历史结算单或交接包</strong>
          <span class="ln-badge is-def mono">${briefs.length ? `可选 ${briefs.length} 份` : "暂无"}</span>
        </div>
        <select class="ln-select mono" data-ln-input="dev_brief_id" data-ln-type="select">
          ${opts
            .map(
              (o) => `<option value="${escapeHtml(o.value)}" ${o.disabled ? "disabled" : ""} ${String(o.value) === curBrief ? "selected" : ""}>${escapeHtml(o.label)}</option>`
            )
            .join("")}
          ${!hasMatch && curBrief && curBrief !== "none" ? `<option value="${escapeHtml(curBrief)}" selected>${escapeHtml(curBrief)}</option>` : ""}
        </select>
        <div class="ln-sp-mem-hint">${brief ? escapeHtml(brief.source_label + (brief.mount ? " · /inputs/" + brief.mount + " · " + brief.skill : "")) : "不自动读取历史。"} 读树开启时仅使用同轮树。</div>
      </div>`);
  }

  if (sup.has("isolate_cache")) {
    const isoOn = Boolean(getEffectiveValue(st, target, { key: "isolate_cache", type: "boolean", default: false }));
    cards.push(`
      <div class="ln-sp-mem-card">
        <div class="ln-sp-mem-head">
          <strong>历史参考目录与旧缓存</strong>
          ${curMode === "greenfield" && !isoOn ? `<span class="ln-badge is-warn mono">未隔离</span>` : ""}
        </div>
        <label class="ln-check-wrap mono">
          <input type="checkbox" data-ln-input="isolate_cache" data-ln-type="boolean" ${isoOn ? "checked" : ""} />
          <span>屏蔽历史目录与旧缓存</span>
        </label>
        <div class="ln-sp-mem-hint">${
          target.line === "darvin" ? "当前运行器无共享缓存挂载，仅记录隔离设置。" : curMode === "greenfield"
            ? "从零重跑默认开启，会自动藏掉 history / handoff 等历史参考目录并隔离旧缓存。"
            : "开启后隐藏契约中的 history / prior 等参考目录。显式选择的交接包单独加载。"
        }</div>
      </div>`);
  }

  if (!cards.length) return "";
  return `<div class="ln-sp-mem-grid">${cards.join("")}</div>`;
}

function renderStartpointPreview(st, target, curMode, sp) {
  if (curMode === "resume") {
    const resRuns = Array.isArray(target.resumable_runs) ? target.resumable_runs : [];
    const rid = String(getEffectiveValue(st, target, { key: "resume_run_id", default: "" }) || "");
    const runObj = resRuns.find((r) => r.run_id === rid) || resRuns[0] || null;
    const isCont = runObj && runObj.resume_kind === "new_continuation";
    return `
      <div class="ln-sp-preview mono">
        <div class="ln-sp-preview-rows">
          <div class="ln-sp-preview-line">
            <span class="ln-sp-pv-k">接续目标：</span>
            <strong>${escapeHtml((runObj && runObj.run_id) || rid || "未选择")}</strong>
            ${runObj && runObj.phase ? `<span class="ln-badge is-def">状态: ${escapeHtml(runObj.phase)}</span>` : ""}
            ${runObj && runObj.worker ? `<span class="ln-badge is-def">节点: ${escapeHtml(runObj.worker)}</span>` : ""}
            <span class="ln-badge is-def">${isCont ? "新建延续目录" : "原地续跑（沿用原目录与冻结策略）"}</span>
          </div>
          <div class="ln-sp-preview-line t-dim">实际挂载文件、冻结的起点包与 OPENING.md 全文将在下方「发车体检与预览」中由 Host 原样还原展示。</div>
        </div>
      </div>`;
  }

  const spMetric = (sp && sp.metric) || target.metric || "";
  const spScore = sp && typeof sp.t0_dev_score === "number" ? fmtScore(sp.t0_dev_score) : null;
  const spSplit = sp && sp.fixed_split ? String(sp.fixed_split) : "";
  const allMounts = [...(sp?.readonly_mounts || []), ...(sp?.stripped_carryover_mounts || [])];
  const strippedMounts = getEffectiveValue(st, target, {key:"isolate_cache"})
    ? [...(sp?.carryover_mounts || []), ...(sp?.stripped_carryover_mounts || [])] : [];
  const roMounts = allMounts.filter(k => !strippedMounts.includes(k));

  const sup = new Set(target.supported_params || []);
  const caps = target.capabilities || {};
  const treeAvail = target.tree_available !== false || Boolean(caps.tree_locked);
  const treeOn = treeAvail && Boolean(getEffectiveValue(st, target, { key: "tree_enabled", type: "boolean", default: true }));
  const wbOn = Boolean(getEffectiveValue(st, target, { key: "tree_writeback_enabled", type: "boolean", default: true }));
  const briefId = String(getEffectiveValue(st, target, { key: "dev_brief_id", default: "none" }) || "none");
  const briefObj = (target.dev_briefs || []).find((b) => b.id === briefId);
  const isoOn = Boolean(getEffectiveValue(st, target, { key: "isolate_cache", type: "boolean", default: false }));
  const isClean = Boolean(sp && sp.startpoint_kind === "clean_skeleton");

  const memParts = [];
  if (sp?.snapshot) memParts.push("快照仅复制到本轮工作区，禁止平台提交");
  if (target.line === "darvin") memParts.push("v0.1.4 仅可查资产目录，不支持自动准入、批量推理、Gemini Chat 和追问。平台提交需另行审批。");
  if (sup.has("tree_enabled") || sup.has("tree_writeback_enabled")) {
    const wbTxt = sup.has("tree_writeback_enabled") ? `（完赛${wbOn ? "更新" : "不更新"}）` : "";
    const treeTxt = treeOn
      ? (target.tree_source_label ? `带入 (${escapeHtml(target.tree_source_label)})` : "带入")
      : !treeAvail
        ? "暂无可用树"
        : "不带入";
    memParts.push(`<span>经验树：<strong>${treeTxt}</strong>${wbTxt}</span>`);
  }
  if (sup.has("dev_brief_id")) {
    memParts.push(`<span>复盘笔记：<strong>${briefObj ? escapeHtml(briefObj.source_label || briefObj.label) : "不带入"}</strong></span>`);
  }
  const selMem = getSelectedMemorySources(st, target);
  if (selMem.length) {
    memParts.push(`<span>多源记忆：<strong>${escapeHtml(String(selMem.length))} 源</strong> (${escapeHtml(selMem.map((x) => x.source_id.replace(/^run:/, "")).join(" + "))})</span>`);
  }
  const dModePv = String(getEffectiveValue(st, target, { key: "memory_delivery_mode", default: "manual" }) || "manual");
  if (dModePv === "best_selected") {
    const { forcedManual } = resolveEffectiveDeliveryMode(target, sp, selMem, dModePv);
    memParts.push(
      `<span>交付：<strong>${forcedManual ? "已回退手动指定起点（缺可信方向）" : "自动匹配同尺已验证冠军"}</strong></span>`
    );
  }
  if (sup.has("isolate_cache")) {
    memParts.push(`<span>历史目录隔离：<strong>${isoOn ? "已开启" : "关闭"}</strong></span>`);
  }

  return `
    <div class="ln-sp-preview mono">
      <div class="ln-sp-preview-rows">
        <div class="ln-sp-preview-line">
          <span class="ln-sp-pv-k">初始代码：</span>
          <strong>${escapeHtml((sp && sp.t0_entry) || (isClean ? "空白骨架" : "默认入口"))}</strong>
          ${spScore !== null ? `<span class="ln-badge is-def">T0 ${escapeHtml(spScore)}</span>` : isClean ? `<span class="ln-badge is-ok">零历史空白骨架</span>` : ""}
          ${spMetric ? `<span class="t-dim">指标 ${escapeHtml(spMetric)}</span>` : ""}
          ${spSplit ? `<span class="t-dim">切分 ${escapeHtml(spSplit)}</span>` : ""}
          ${sp && sp.platform_submissions_disabled ? `<span class="ln-badge is-crit" title="${escapeHtml(sp.platform_submissions_disabled_reason || "")}">此契约禁止线上提交</span>` : ""}
        </div>
        ${
          roMounts.length || strippedMounts.length
            ? `<div class="ln-sp-preview-line">
                <span class="ln-sp-pv-k">只读目录：</span>
                <span class="ln-sp-chips">
                  ${roMounts.map((m) => `<span class="ln-sp-chip">${escapeHtml(m)}</span>`).join("")}
                  ${strippedMounts.map((m) => `<span class="ln-sp-chip is-stripped" title="已按隔离设置剥离此目录">已剥离 ${escapeHtml(m)}</span>`).join("")}
                </span>
              </div>`
            : ""
        }
        ${
          memParts.length
            ? `<div class="ln-sp-preview-line">
                <span class="ln-sp-pv-k">带入记忆：</span>
                ${memParts.join(" · ")}
              </div>`
            : ""
        }
      </div>
      <div class="ln-sp-preview-acts">
        <button type="button" class="ln-mini-btn mono" data-ln-inspect-bundle="1">在线浏览起点文件</button>
      </div>
    </div>`;
}

export function renderStartpointPanel(st, target) {
  if (!target) return "";
  const currentSp = getSelectedStartpoint(st, target)?.id;
  const treeSources = (target.tree_sources || []).filter(t => !t.startpoint_ids || t.startpoint_ids.includes(currentSp));
  const briefs = (target.dev_briefs || []).map(b => ({...b, has_tree: treeSources.some(t => t.id === b.source_label?.split("/")[0])}));
  if (target.tree_sources) target = {...target, tree_sources:treeSources, dev_briefs:briefs,
    tree_available: Boolean(target.tree_source_label || treeSources.length)};
  const selected = target.dev_briefs?.find(b => b.id === getEffectiveValue(st, target, {key:"dev_brief_id"}));
  const tree = target.tree_sources?.find(t => t.id === getEffectiveValue(st, target, {key:"tree_source_id"}));
  if (selected || tree) target = {...target, tree_source_label: selected
    ? (selected.has_tree ? selected.source_label.replace("DEV_BRIEF_NEXT.md", "TREE_NEXT.md") : "同轮无已核准树")
    : tree.label};
  const curMode = getEffectiveStartMode(st, target);
  const sp = getSelectedStartpoint(st, target);
  const sup = new Set(target.supported_params || []);
  const purityTag = computeLivePurityTag(st, target);
  const purityMeta = PURITY_BADGE_MAP[purityTag] || {};

  let bodyHtml = "";
  if (curMode === "resume") {
    const resRuns = Array.isArray(target.resumable_runs) ? target.resumable_runs : [];
    const curRes = String(getEffectiveValue(st, target, { key: "resume_run_id", default: "" }) || "");
    const briefs = Array.isArray(target.dev_briefs) ? target.dev_briefs : [];
    const curBrief = String(getEffectiveValue(st, target, { key: "dev_brief_id", default: "none" }) || "none");
    bodyHtml = `
      <div class="ln-sp-body">
        <div class="ln-sp-row">
          <div class="ln-sp-row-head">
            <label class="ln-field-lbl"><span>要接续的历史运行</span><code class="ln-cli mono">startpoint.resume_run_dir</code></label>
          </div>
          <select class="ln-select mono" data-ln-input="resume_run_id" data-ln-type="select">
            ${resRuns.length ? '<option value="">请选择原运行</option>' : ""}
            ${
              resRuns.length
                ? resRuns
                    .map(
                      (r) => `<option value="${escapeHtml(r.run_id)}" ${String(r.run_id) === curRes ? "selected" : ""}>${escapeHtml(r.label)}</option>`
                    )
                    .join("")
                : `<option value="">（当前没有可接续的未封存运行）</option>`
            }
          </select>
          <div class="ln-sp-mem-hint">仅列出未封存、运行进程已退出且原策略文件完整的历史 Run。</div>
        </div>
        <div class="ln-sp-locked-box mono">
          <strong>原配置已冻结锁定：</strong>续跑时会自动沿用所选 Run 的初始代码包、长期经验树与缓存隔离设置，不可中途改写（防止策略漂移）。
        </div>
        ${
          target.line === "darvin" && sup.has("dev_brief_id") && briefs.length
            ? `<div class="ln-sp-row">
                <div class="ln-sp-row-head">
                  <label class="ln-field-lbl"><span>补充单场复盘笔记（可选）</span><code class="ln-cli mono">startpoint.dev_brief_next_path</code></label>
                </div>
                <select class="ln-select mono" data-ln-input="dev_brief_id" data-ln-type="select">
                  <option value="none" ${curBrief === "none" ? "selected" : ""}>不带入</option>
                  ${briefs
                    .map(
                      (b) => `<option value="${escapeHtml(b.id)}" ${String(b.id) === curBrief ? "selected" : ""}>${escapeHtml(b.label)}</option>`
                    )
                    .join("")}
                </select>
              </div>`
            : ""
        }
      </div>`;
  } else if (curMode === "greenfield") {
    const isHybrid = purityTag === "custom_hybrid";
    bodyHtml = `
      <div class="ln-sp-body">
        <div class="ln-sp-row">
          <div class="ln-sp-row-head">
            <label class="ln-field-lbl"><span>初始代码与规则包</span><code class="ln-cli mono">startpoint.startpoint_id</code></label>
            <span class="ln-badge is-ok mono">从零重跑自动锁定空白骨架</span>
          </div>
          <div class="ln-ro-row">
            <span class="ln-ro-val mono">${escapeHtml((sp && sp.label) || "空白起步骨架")}</span>
            <span class="ln-badge is-def mono">已隔离历史代码</span>
          </div>
          <div class="ln-sp-mem-hint">从零重跑模式下自动绑定物理隔离的空白骨架，只保留赛题公开数据。</div>
        </div>
        ${
          isHybrid
            ? `<div class="ln-warn-banner mono" style="margin:0;"><strong>当前已偏离纯零历史：</strong>你在「从零重跑」下额外打开了历史经验或关闭了历史目录隔离，本轮将标记为混合模式。</div>`
            : ""
        }
        ${renderMemorySourcesZone(st, target, curMode, sp)}
        ${renderInRoundContextZone(st, target, curMode)}
        ${renderPostRunZone(st, target, curMode)}
      </div>`;
  } else {
    const sps = Array.isArray(target.startpoints) ? target.startpoints : [];
    const curSpId = String((sp && sp.id) || getEffectiveValue(st, target, { key: "startpoint_id", default: "" }) || "");
    const spOverridden = isParamOverridden(st, target, { key: "startpoint_id", type: "select", default: "" });
    const histSps = sps.filter((x) => x.startpoint_kind !== "clean_skeleton");
    const cleanSps = sps.filter((x) => x.startpoint_kind === "clean_skeleton");
    const renderSpOpt = (x) => `<option value="${escapeHtml(x.id)}" ${String(x.id) === curSpId ? "selected" : ""}>${escapeHtml(x.label)}</option>`;
    bodyHtml = `
      <div class="ln-sp-body">
        ${
          sup.has("startpoint_id")
            ? `<div class="ln-sp-row">
                <div class="ln-sp-row-head">
                  <label class="ln-field-lbl"><span>初始代码与规则包</span><code class="ln-cli mono">startpoint.startpoint_id</code></label>
                  <div class="ln-field-badges mono">
                    ${spOverridden ? `<span class="ln-badge is-override">已手动调整</span><button type="button" class="ln-link-btn mono" data-ln-reset="startpoint_id">恢复默认</button>` : `<span class="ln-badge is-def">默认起点</span>`}
                  </div>
                </div>
                <select class="ln-select mono" data-ln-input="startpoint_id" data-ln-type="select">
                  ${histSps.map(renderSpOpt).join("")}
                  ${cleanSps.length ? `<optgroup label="空白骨架（建议用上方「从零重跑」）">${cleanSps.map(renderSpOpt).join("")}</optgroup>` : ""}
                </select>
                <div class="ln-sp-mem-hint">决定开局给 Agent 的初始代码 (T0)、评测切分与附带只读参考目录。</div>
              </div>`
            : ""
        }
        ${renderMemorySourcesZone(st, target, curMode, sp)}
        ${renderInRoundContextZone(st, target, curMode)}
        ${renderPostRunZone(st, target, curMode)}
      </div>`;
  }

  const invalidSeedBanner =
    curMode !== "resume" && sp && sp.has_valid_seed === false
      ? `<div class="ln-err-banner mono" style="margin-bottom:8px;">当前起点缺少有效基线或锁定分数不匹配，请切换起点。</div>`
      : "";

  const presetBarHtml = `
    <div class="ln-mem-preset-bar mono">
      <div class="ln-mem-preset-btns">
        <span class="t-dim">快捷预设：</span>
        <button type="button" class="ln-mini-btn is-primary" data-ln-mem-preset="full_inherit" ${curMode !== "warm" ? "disabled" : ""} title="基于已选同题来源自动展开交付/简报/经验树/资料/Skill 与轮后留存">完整继承</button>
        <button type="button" class="ln-mini-btn" data-ln-mem-preset="clean_fresh" ${curMode === "resume" ? "disabled" : ""} title="显式传空历史来源 (memory.sources=[]) 并隔离旧缓存，绝不抓取全局最新">干净新开</button>
        <button type="button" class="ln-mini-btn" data-ln-mem-preset="reset_mem">恢复记忆默认</button>
      </div>
      <span class="t-dim">仅同题显式来源 · 禁止跨题与隐式抓全局最新</span>
    </div>`;

  return `
    <section class="plate ln-sp-panel">
      <div class="ln-panel-head">
        <div class="ln-panel-title-wrap">
          <h3 class="ln-panel-title">记忆与上下文管理</h3>
          <span class="ln-sub mono">${escapeHtml(purityMeta.detail || "统一管理开局继承、轮内上下文与轮后收尾")}</span>
        </div>
        <div class="ln-startmode-right mono">
          <span class="t-dim">当前纯净度：</span>
          ${renderPurityBadge(purityTag)}
        </div>
      </div>
      ${invalidSeedBanner}
      ${renderStartpointModeCards(st, target, curMode)}
      ${presetBarHtml}
      ${bodyHtml}
      ${renderStartpointPreview(st, target, curMode, sp)}
    </section>`;
}

function renderParamDrawer(st, target) {
  if (!st.drawerOpen || !target) return "";
  const supported = getSupportedSchema(st, target).filter((p) => !STARTPOINT_PANEL_KEYS.has(p.key));
  const groups = (st.catalog && st.catalog.param_groups) || [];
  const lineView = getLineView(st, target.line);
  const visSet = new Set(getEffectiveVisibleKeys(st, target).filter((k) => !STARTPOINT_PANEL_KEYS.has(k)));
  const q = (st.drawerSearch || "").trim().toLowerCase();

  return `
    <div class="fc-backdrop ln-drawer-backdrop" id="ln-drawer-backdrop">
      <aside class="fc-drawer ln-param-drawer" role="dialog" aria-label="选择展示参数">
        <div class="fc-drawer-head">
          <div>
            <h3 class="fc-drawer-title">选择展示参数（${escapeHtml(target.line.toUpperCase())} 独立视图）</h3>
            <div class="fc-drawer-sub mono">已显示 ${escapeHtml(String(visSet.size))} / 共 ${escapeHtml(String(supported.length))} 项（起点与继承项固定在上方专属面板；隐藏参数仍按生效值运行）</div>
          </div>
          <button type="button" class="fc-close-btn" id="btn-ln-drawer-close" aria-label="关闭">✕</button>
        </div>

        <div class="ln-drawer-presets">
          <div class="ln-preset-row mono">
            <span class="ln-lbl-sm">视图预设：</span>
            <button type="button" class="ln-btn ${lineView.preset === "essential" ? "is-active" : ""}" data-ln-preset="essential">精简核心</button>
            <button type="button" class="ln-btn ${lineView.preset === "standard" ? "is-active" : ""}" data-ln-preset="standard">实盘标准</button>
            <button type="button" class="ln-btn ${lineView.preset === "all" ? "is-active" : ""}" data-ln-preset="all">全部参数</button>
            <button type="button" class="ln-btn" id="btn-ln-clear-all-vis">全部清空</button>
          </div>

          <div class="ln-save-view-row">
            <input type="text" id="ln-save-view-name" class="ln-input mono" placeholder="保存当前勾选为个人视图（如：夜跑常用）" value="${escapeHtml(st.drawerSaveName || "")}" />
            <button type="button" class="ln-btn" id="btn-ln-save-view">保存视图</button>
          </div>

          ${
            (lineView.savedViews || []).length
              ? `<div class="ln-saved-views mono">
                  ${lineView.savedViews
                    .map(
                      (sv) => `
                    <span class="ln-sv-chip ${lineView.preset === "saved" && lineView.activeSavedViewId === sv.id ? "is-active" : ""}">
                      <button type="button" data-ln-load-view="${escapeHtml(sv.id)}">${escapeHtml(sv.name)} (${escapeHtml(String(sv.keys.length))})</button>
                      <button type="button" class="ln-sv-del" data-ln-del-view="${escapeHtml(sv.id)}" title="删除此视图">×</button>
                    </span>`
                    )
                    .join("")}
                </div>`
              : ""
          }

          <input type="search" id="ln-drawer-search" class="ln-input mono" placeholder="按参数名 / CLI 开关关键字过滤…" value="${escapeHtml(st.drawerSearch || "")}" />
        </div>

        <div class="ln-drawer-body">
          ${groups
            .map((g) => {
              const gParams = supported.filter((p) => {
                if (p.group !== g.id) return false;
                if (!q) return true;
                return (
                  p.label.toLowerCase().includes(q) ||
                  p.key.toLowerCase().includes(q) ||
                  String(p.cli_flag || "").toLowerCase().includes(q)
                );
              });
              if (!gParams.length) return "";
              const checkedCount = gParams.filter((p) => visSet.has(p.key)).length;
              return `
                <div class="ln-drawer-group">
                  <div class="ln-dg-head">
                    <strong class="ln-dg-title">${escapeHtml(g.label)} <span class="mono t-dim">(${escapeHtml(String(checkedCount))}/${escapeHtml(String(gParams.length))})</span></strong>
                    <div class="ln-dg-acts mono">
                      <button type="button" class="ln-link-btn" data-ln-group-all="${escapeHtml(g.id)}">全选</button>
                      <button type="button" class="ln-link-btn" data-ln-group-none="${escapeHtml(g.id)}">清空</button>
                    </div>
                  </div>
                  <div class="ln-dg-list">
                    ${gParams
                      .map((p) => {
                        const checked = visSet.has(p.key);
                        const eff = getEffectiveValue(st, target, p);
                        const ov = isParamOverridden(st, target, p);
                        return `
                          <label class="ln-dg-item ${checked ? "is-checked" : ""}">
                            <input type="checkbox" data-ln-toggle-vis="${escapeHtml(p.key)}" ${checked ? "checked" : ""} />
                            <div class="ln-dg-info">
                              <div class="ln-dg-row1">
                                <span>${escapeHtml(p.label)}</span>
                                <code class="mono">${escapeHtml(p.cli_flag || "")}</code>
                                <span class="ln-tier mono">${escapeHtml(p.tier)}</span>
                                ${ov ? `<span class="ln-badge is-override mono">已覆盖</span>` : ""}
                              </div>
                              <div class="ln-dg-row2 mono">生效值: ${escapeHtml(fmtParamVal(st, eff, p, target))}</div>
                            </div>
                          </label>`;
                      })
                      .join("")}
                  </div>
                </div>`;
            })
            .join("")}
        </div>

        <div class="fc-drawer-foot">
          <span class="mono t-dim">Kaggle 与 Darvin 各自独立保存本地视图</span>
          <button type="button" class="ln-btn is-primary" id="btn-ln-drawer-done">完成</button>
        </div>
      </aside>
    </div>`;
}

function renderPreflightSection(st) {
  if (st.preflightLoading) {
    return `<section id="ln-preflight-section" class="plate ln-pf-box"><div class="mono">正在执行发车前体检与命令预览…</div></section>`;
  }
  if (st.preflightError) {
    return `<section id="ln-preflight-section" class="plate ln-pf-box is-fail"><div class="mono">体检失败：${escapeHtml(st.preflightError)}</div></section>`;
  }
  const pf = st.preflight;
  if (!pf) {
    return `
      <section id="ln-preflight-section" class="plate ln-pf-placeholder">
        <div class="mono">点击上方「发车体检与预览」生成服务端短期锁定计划（<code>plan_id</code>，15 分钟有效）、体检表与脱敏完整命令，核对无误后再确认托管启动。</div>
      </section>`;
  }

  const failCnt = Number((pf.summary && pf.summary.fail) || 0);
  const warnCnt = Number((pf.summary && pf.summary.warn) || 0);
  const passCnt = Number((pf.summary && pf.summary.pass) || 0);
  const resolvedParams = Array.isArray(pf.resolved_params) ? pf.resolved_params : [];
  const hiddenParams = Array.isArray(pf.hidden_active_params) ? pf.hidden_active_params : [];
  const diffParams = Array.isArray(pf.diff_from_default) ? pf.diff_from_default : [];
  const mountedFiles = Array.isArray(pf.mounted_readonly_files) ? pf.mounted_readonly_files : [];
  const openingPreview = typeof pf.opening_md_preview === "string" ? pf.opening_md_preview : "";
  const policy = pf.resolved_policy || {};
  const net = policy.network_research || {};
  const platform = policy.platform_policy || {};
  const grants = [
    ["主控", policy.model || pf.launch_profile_preview?.model_routing?.model], ["副手", policy.subagent_model], ["顾问", policy.alt_worker?.enabled && policy.alt_worker.model],
    ["MID", platform.mid_allowed && platform.account_order?.join(" → ")], ["FINAL", platform.final_allowed],
    ["批量", policy.batch_llm?.enabled], ["自动资产", policy.asset_policy?.automatic],
    ["远取", policy.asset_policy?.allow_remote_fetch], ["读树", policy.startpoint?.tree_path],
    ["发布本轮树", pf.post_run?.update_tree_if_uncontested], ["复盘", pf.post_run?.auto_u_local], ["通知", pf.post_run?.notify_on_complete],
    ...Object.entries(net).map(([k,v]) => [k, v?.effective_enabled ?? v?.enabled]),
  ].map(([k,v]) => k + " " + (v === true ? "开" : v || "关")).join(" · ");
  const includesMain = Boolean(pf.includes_main_account);
  const requiresMainAck = Boolean(pf.requires_main_account_ack);
  const nonMainFailCnt = (pf.checks || []).filter(
    (c) => c.status === "fail" && c.id !== "main_account_guard" && !String(c.detail || "").includes("main_account_requires_explicit_ack")
  ).length;
  const authUnlocked = Boolean(st.auth && (st.auth.unlocked || (st.auth.loopback_only && !st.auth.auth_required)));
  const canLaunchNow =
    Boolean(pf.can_start) &&
    Boolean(pf.plan_id) &&
    !requiresMainAck &&
    (warnCnt === 0 || st.allowWarnings) &&
    !st.starting &&
    authUnlocked;
  const canOpenMainAckModal =
    includesMain &&
    nonMainFailCnt === 0 &&
    !st.starting &&
    authUnlocked;

  const effectivePurityTag = pf.effective_purity_tag || pf.purity_tag;
  const hostPurityTag = pf.host_purity_tag || null;
  const purityDowngradeWarning =
    pf.purity_downgrade_warning ||
    (hostPurityTag && effectivePurityTag && hostPurityTag !== effectivePurityTag
      ? `旧版 Host 返回 ${hostPurityTag}，但存在显式历史记忆来源，有效纯净度降级为 ${effectivePurityTag}。`
      : "");

  const effTimeouts = pf.effective_timeouts && typeof pf.effective_timeouts === "object" ? pf.effective_timeouts : null;
  const readTimeout = (key) => {
    const p = resolvedParams.find((x) => x && x.key === key) || null;
    const v = effTimeouts && typeof effTimeouts[key] === "number" ? effTimeouts[key] : p && typeof p.value === "number" ? p.value : null;
    return { val: v, overridden: Boolean(p && p.source === "override") };
  };
  const scTmo = readTimeout("score_timeout");
  const dlTmo = readTimeout("delivery_timeout");
  const effScoreTimeout = scTmo.val;
  const effDeliveryTimeout = dlTmo.val;
  const timeoutSource = effTimeouts && effTimeouts.source ? String(effTimeouts.source) : "";
  const timeoutOverridden = scTmo.overridden || dlTmo.overridden;
  const contractWarnings = Array.isArray(pf.contract_warnings) ? pf.contract_warnings.filter(Boolean) : [];

  return `
    <section id="ln-preflight-section" class="plate ln-pf-box ${failCnt > 0 ? "is-fail" : warnCnt > 0 ? "is-warn" : "is-pass"}">
      <div class="ln-panel-head">
        <div>
          <h3 class="ln-panel-title">
            发车体检与确认卡
            ${renderPurityBadge(effectivePurityTag)}
            ${hostPurityTag && hostPurityTag !== effectivePurityTag ? `<span class="ln-badge is-warn mono" title="保留旧版 Host 原报纯净度以便审计">Host 原报 ${escapeHtml(hostPurityTag)}</span>` : ""}
            <span class="ln-badge is-def mono">${escapeHtml(pf.preflight_mode === "host_profile" ? "Host --preflight-only" : "Wrapper 契约校验")}</span>
          </h3>
          <div class="ln-sub mono">${failCnt ? "预检未通过，以下配置未获准。 " : "Host 预检权限 · "}${pf.resolved_policy ? escapeHtml(grants) : "Host 未返回有效权限，请检查阻断项"}</div>
          <div class="ln-sub mono">拟加载材料 · ${escapeHtml(mountedFiles.map(m => m.container_path).join(" · ") || "无")}</div>
          ${
            effScoreTimeout !== null || effDeliveryTimeout !== null
              ? `<div class="ln-sub mono">
                  有效时限 · 打分 <strong>${effScoreTimeout !== null ? `${escapeHtml(String(effScoreTimeout))}s` : "—"}</strong> · 交付 <strong>${effDeliveryTimeout !== null ? `${escapeHtml(String(effDeliveryTimeout))}s` : "—"}</strong>${timeoutSource ? ` · 来源 ${escapeHtml(timeoutSource)}` : ""}${timeoutOverridden ? ` · <span class="ln-badge is-override">已手动覆盖</span>` : ""}
                </div>`
              : ""
          }
          ${
            pf.pool_routing_summary && Array.isArray(pf.pool_routing_summary.roles) && pf.pool_routing_summary.roles.length
              ? (() => {
                  const prs = pf.pool_routing_summary;
                  const prsRes =
                    typeof prs.personal_reserve_credits === "number" && Number.isFinite(prs.personal_reserve_credits)
                      ? prs.personal_reserve_credits
                      : defaultQuotaReserve(prs.window_kind);
                  const qState = String(prs.quota_state || "").trim().toLowerCase();
                  const qWarn =
                    qState === "unknown" || prs.quota_available === null
                      ? ` · <span class="ln-badge is-warn">配额未知（不视为可用）</span>`
                      : qState === "error" || prs.quota_available === false
                        ? ` · <span class="ln-badge is-crit">配额探测失败</span>`
                        : "";
                  return `<div class="ln-pool-preview mono">
                  <strong>通道池分流预览</strong> · 个人池留底 ${escapeHtml(String(prsRes))} 分（${escapeHtml(String(prs.quota_cache_ttl_sec ?? 60))}s 缓存）${qWarn}<br/>
                  ${prs.roles
                    .map((r) => {
                      const legsTxt = (r.legs || []).map((l) => `${l.pool}:${l.upstream_model}`).join(" → ");
                      return `${escapeHtml(r.role_label || r.role)}：<code>${escapeHtml(r.route_mode)}</code> [${escapeHtml(legsTxt)}]`;
                    })
                    .join(" &nbsp;|&nbsp; ")}
                </div>`;
                })()
              : ""
          }
          ${
            pf.memory_summary
              ? `<div class="ln-sub mono">
                  记忆决议 · 来源 ${escapeHtml(String((pf.memory_summary.sources || []).length))} 项 · 模式 <strong>${escapeHtml(String(pf.memory_summary.delivery_mode || (pf.memory_summary.delivery && pf.memory_summary.delivery.mode) || "manual"))}</strong> · 交付 ${escapeHtml((pf.memory_summary.delivery_resolution && pf.memory_summary.delivery_resolution.reason) || (pf.memory_summary.delivery && pf.memory_summary.delivery.reason) || "-")}
                  ${pf.memory_summary.direction_warning ? ` · <span class="ln-badge is-warn">${escapeHtml(pf.memory_summary.direction_warning)}</span>` : ""}
                  ${pf.memory_summary.merged_tree && pf.memory_summary.merged_tree.enabled ? ` · 合并树 ${escapeHtml(String(pf.memory_summary.merged_tree.source_count))} 源 (${escapeHtml(String(pf.memory_summary.merged_tree.mode || "single"))}${pf.memory_summary.merged_tree.volume_count ? `, ${pf.memory_summary.merged_tree.volume_count}分卷` : ""})` : ""}
                </div>`
              : ""
          }
          ${
            pf.context
              ? `<div class="ln-sub mono">
                  轮内上下文 · 压缩 ${pf.context.auto_compact ? "开" : "关"} · 定时 ${pf.context.reset_interval_sec ? `${Math.round(pf.context.reset_interval_sec / 60)}m` : "关"} · Token ${pf.context.reset_context_tokens || "关"} · 手动清空 ${pf.can_context_reset ? "支持" : "旧版未支持"} · 轮后执行方 ${escapeHtml(pf.post_run_executor || "board_exec_stop_post_hook")}
                </div>`
              : ""
          }
          <div class="ln-sub mono">
            计划 ID <code>${escapeHtml(pf.plan_id || "")}</code> · 指纹 <code>${escapeHtml(pf.plan_hash || "")}</code> · 停止语义 <strong>${escapeHtml(pf.stop_mode_label || "")}</strong>（<code>${escapeHtml(pf.stop_signal || "")}</code>）
          </div>
          <div class="ln-sub mono">
            预计目录 <code>${escapeHtml(pf.run_dir_preview || "")}</code> · 配置文件 <code>${escapeHtml(pf.profile_path_preview || "")}</code>
          </div>
        </div>
        <div class="ln-pf-counts mono">
          <span class="ln-badge is-ok">PASS ${escapeHtml(String(passCnt))}</span>
          <span class="ln-badge ${warnCnt > 0 ? "is-warn" : "is-def"}">WARN ${escapeHtml(String(warnCnt))}</span>
          <span class="ln-badge ${failCnt > 0 ? "is-crit" : "is-def"}">FAIL ${escapeHtml(String(failCnt))}</span>
        </div>
      </div>

      ${
        purityDowngradeWarning
          ? `<div class="ln-warn-banner mono">
              <strong>纯净度有效降级警告：</strong>${escapeHtml(purityDowngradeWarning)}
            </div>`
          : ""
      }
      ${
        contractWarnings.length
          ? `<div class="ln-warn-banner mono">
              <strong>契约版本校验提示：</strong>${escapeHtml(contractWarnings.join("；"))}
            </div>`
          : ""
      }

      ${
        pf.tree_writeback_auto_downgraded
          ? `<div class="ln-warn-banner mono">
              <strong>TREE.md 自动防并发双写保护已生效：</strong>${escapeHtml(pf.tree_writeback_downgrade_reason || "TREE.md 保持只读挂载，已自动关闭回写。")}
            </div>`
          : ""
      }

      <div class="ln-checks-list">
        ${(pf.checks || [])
          .map(
            (c) => `
          <div class="ln-check-row is-${escapeHtml(c.status)}">
            <span class="ln-check-st mono">${escapeHtml(String(c.status || "").toUpperCase())}</span>
            <strong class="ln-check-lbl">${escapeHtml(c.label)}</strong>
            <span class="ln-check-dtl mono">${escapeHtml(c.detail)}</span>
          </div>`
          )
          .join("")}
      </div>

      <div class="ln-pf-subblock">
        <div class="ln-pf-subhead mono">
          <strong>OPENING.md 只读全文预览（来自 Host 单一真源 · 严禁前端编辑 · ${escapeHtml(String(openingPreview.length))} 字符）</strong>
          <button type="button" class="ln-mini-btn mono" id="btn-ln-toggle-opening">${st.openingPreviewOpen ? "收起全文" : "展开查看全文"}</button>
        </div>
        ${
          st.openingPreviewOpen
            ? `<pre class="ln-opening-pre mono">${escapeHtml(openingPreview || "（本次预检未生成 OPENING.md 预览，请先修正上方阻断项）")}</pre>`
            : `<div class="ln-sub mono t-dim" style="padding:6px 0;">已折叠只读预览，点击「展开查看全文」核对容器启动指令。</div>`
        }
      </div>

      <div class="ln-pf-subblock">
        <div class="ln-pf-subhead mono">
          <strong>拟挂载只读文件清单（mounted_readonly_files · 共 ${escapeHtml(String(mountedFiles.length))} 项）</strong>
          <span style="display:inline-flex;gap:8px;flex-wrap:wrap;">
            <button type="button" class="ln-mini-btn mono" data-ln-inspect-bundle="1">在线浏览内容</button>
            <button type="button" class="ln-mini-btn mono" id="btn-ln-toggle-mounts">${st.mountedFilesOpen ? "收起清单" : "展开清单"}</button>
          </span>
        </div>
        ${
          st.mountedFilesOpen
            ? `<div class="table-wrap ln-resolved-wrap">
                <table class="ln-resolved-table mono">
                  <thead>
                    <tr>
                      <th>容器只读路径</th>
                      <th>类型</th>
                      <th>宿主机来源</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${mountedFiles
                      .map(
                        (m) => `
                      <tr>
                        <td><code>${escapeHtml(m.container_path || "")}</code></td>
                        <td><span class="ln-badge is-def">${escapeHtml(m.kind || "")}</span></td>
                        <td><code>${escapeHtml(m.host_path || "")}</code></td>
                      </tr>`
                      )
                      .join("")}
                  </tbody>
                </table>
              </div>`
            : ""
        }
      </div>

      <div class="ln-pf-subblock">
        <div class="ln-pf-subhead mono">
          <strong>真正生效参数核对表（共 ${escapeHtml(String(resolvedParams.length))} 项 · 含 ${escapeHtml(String(hiddenParams.length))} 项隐藏参数 · ${escapeHtml(String(diffParams.length))} 项手动改写）</strong>
        </div>
        <div class="table-wrap ln-resolved-wrap">
          <table class="ln-resolved-table mono">
            <thead>
              <tr>
                <th>参数</th>
                <th>生效值</th>
                <th>来源</th>
                <th>表单可见</th>
                <th>Profile / CLI</th>
              </tr>
            </thead>
            <tbody>
              ${resolvedParams
                .map(
                  (p) => `
                <tr class="${p.source === "override" ? "is-ov-row" : ""} ${p.is_hidden ? "is-hid-row" : ""}">
                  <td>${escapeHtml(p.label)}</td>
                  <td><strong>${escapeHtml(Array.isArray(p.value) ? p.value.join(" → ") : String(p.value))}${p.unit ? ` ${escapeHtml(p.unit)}` : ""}</strong></td>
                  <td>${p.source === "override" ? `<span class="ln-badge is-override">手动覆盖</span>` : `<span class="ln-badge is-def">默认</span>`}</td>
                  <td>${p.is_hidden ? `<span class="ln-badge is-hid">隐藏但生效</span>` : "展示中"}</td>
                  <td><code>${escapeHtml(p.cli_flag || "")}</code></td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="ln-pf-subblock">
        <div class="ln-pf-subhead mono">
          <strong>脱敏完整命令预览（workdir: ${escapeHtml((pf.command_preview && pf.command_preview.workdir) || "")}）</strong>
          <button type="button" class="ln-mini-btn mono" id="btn-ln-copy-cmd">复制预览命令</button>
        </div>
        <pre class="ln-cmd-pre mono">${escapeHtml((pf.command_preview && pf.command_preview.shell_preview) || "")}</pre>
      </div>

      <div class="ln-launch-bar">
        <div class="ln-launch-guards">
          ${
            !authUnlocked
              ? `<span class="ln-err-txt mono">请先在顶部输入操作口令解锁写权限后再发车。</span>`
              : includesMain && nonMainFailCnt === 0
                ? `<span class="ln-err-txt mono"><strong>高警示：</strong>本次发车包含主号 <code>zhitaoz</code>，必须点击右侧红色按钮通过高警示二次确认框（勾选声明 + 输入 <code>zhitaoz</code>）后方可放行。</span>`
                : failCnt > 0
                  ? `<span class="ln-err-txt mono">存在 ${escapeHtml(String(failCnt))} 项 FAIL 阻断项，必须修正后才允许启动。</span>`
                  : warnCnt > 0
                    ? `<label class="ln-check-wrap mono"><input type="checkbox" id="chk-ln-allow-warn" ${st.allowWarnings ? "checked" : ""} /> <span>我已核对全部 ${escapeHtml(String(warnCnt))} 项告警及隐藏参数，确认按 plan_id 托管启动</span></label>`
                    : `<span class="ln-ok-txt mono">全部体检通过，已锁定 gen2-profile/v1 与 systemd-run --user 托管。</span>`
          }
        </div>
        ${
          includesMain
            ? `<button type="button" class="ln-btn is-danger mono" id="btn-ln-open-main-ack" ${canOpenMainAckModal ? "" : "disabled"}>
                ${st.starting ? "正在托管启动…" : "主号 zhitaoz 强确认并启动"}
              </button>`
            : `<button type="button" class="ln-btn is-launch mono" id="btn-ln-confirm-start" ${canLaunchNow ? "" : "disabled"}>
                ${st.starting ? "正在托管启动…" : "确认托管启动 (systemd-run)"}
              </button>`
        }
      </div>

      ${st.startError ? `<div class="ln-err-banner mono">启动失败：${escapeHtml(st.startError)}</div>` : ""}
      ${
        st.startResult
          ? `<div class="ln-ok-banner mono">
              已托管启动！Run ID: <strong>${escapeHtml(st.startResult.run_id || "")}</strong> · Unit: <code>${escapeHtml(st.startResult.unit_name || "")}</code> · Profile: <code>${escapeHtml(st.startResult.launch_profile_path || "")}</code> · 日志: <code>${escapeHtml(st.startResult.stdout_log || "")}</code>
            </div>`
          : ""
      }
    </section>`;
}

function renderConsoleSection(st, nowEpoch) {
  const jobsData = st.jobsData || { jobs: [], runs: [] };
  const runs = Array.isArray(jobsData.runs) ? jobsData.runs : [];
  const jobs = Array.isArray(jobsData.jobs) ? jobsData.jobs : [];

  return `
    <section class="plate ln-console-panel">
      <div class="ln-panel-head">
        <div>
          <h3 class="ln-panel-title">运行中实盘控制台 & 最近操作台账</h3>
          <div class="ln-sub mono">支持在线发便签（<code>--note-file</code> 安全投递）、仅针对本面板精确绑定 unit 的二次确认停机（Kaggle 优雅封存 / Darvin 安全中止清理）以及一键续跑/新开</div>
        </div>
        <button type="button" class="ln-btn" id="btn-ln-refresh-jobs">刷新控制台</button>
      </div>

      <div class="ln-console-grid">
        <div class="ln-console-col">
          <h4 class="ln-col-title mono">实盘 Ouroboros 运行列表 (${escapeHtml(String(runs.length))})</h4>
          ${
            !runs.length
              ? `<div class="ln-empty mono">暂未发现实盘 Ouroboros 运行记录。</div>`
              : `<div class="ln-run-list">
                  ${runs
                    .slice(0, 18)
                    .map((r) => {
                      const lc = getGen2LifecycleInfo(r);
                      const isLive = lc.isActive;
                      const { devScore: devScoreVal, lbScore: lbScoreVal } = extractGen2Scores(r);
                      return `
                        <div class="ln-run-item ${isLive ? "is-live" : ""}">
                          <div class="ln-run-top">
                            <span class="g2-phase mono ${lc.phaseTone}">${isLive ? '<i class="live-mini-dot"></i>' : ""}${escapeHtml(r.phase)}</span>
                            ${lc.isWaiting ? `<span class="ln-badge is-warn mono">${escapeHtml(lc.waitingLabel)}</span>` : ""}
                            ${lc.isFollowup && lc.isBoxStopped && !lc.holdsGpuLease ? `<span class="ln-badge is-def mono">已停箱·不占卡</span>` : ""}
                            ${isLive && lc.heartbeatStale ? `<span class="ln-badge is-warn mono">心跳延迟</span>` : ""}
                            ${lc.isCrashed && lc.holdsGpuLease ? `<span class="ln-badge is-crit mono">仍占卡(待确认)</span>` : ""}
                            <strong class="mono">${escapeHtml(r.run_id)}</strong>
                            ${experimentLink(r, r.line)}
                            <span class="ln-badge is-def mono">${escapeHtml(r.line || "")}</span>
                            ${r.managed ? `<span class="ln-badge is-ok mono">面板托管</span>` : `<span class="ln-badge is-def mono">外部启动</span>`}
                            ${r.context_status ? `<span class="ln-badge ${r.context_status.state === "pending" || r.context_status.state === "switching" ? "is-warn" : "is-def"} mono" title="state=${escapeHtml(r.context_status.state || "idle")}">第 ${escapeHtml(String(r.context_status.generation || 0))} 代 · ${escapeHtml(fmtContextStateLabel(r.context_status.state || "idle"))}${r.context_status.tokens != null ? ` · ${escapeHtml(String(r.context_status.tokens))} tok` : ""}</span>` : ""}
                            ${r.context_status && r.context_status.blocked_reason ? `<span class="ln-badge is-warn mono" title="换代等待原因">阻塞:${escapeHtml(r.context_status.blocked_reason)}</span>` : ""}
                            ${r.worker ? `<span class="mono t-dim">${escapeHtml(r.worker)}</span>` : ""}
                            ${typeof devScoreVal === "number" && Number.isFinite(devScoreVal) ? `<span class="mono">DEV ${escapeHtml(fmtScore(devScoreVal))}</span>` : ""}
                            ${lbScoreVal !== null ? `<span class="mono">LB ${escapeHtml(fmtScore(lbScoreVal))}</span>` : ""}
                            ${isLive && typeof r.remaining_sec === "number" ? `<span class="mono t-dim">剩 ${escapeHtml(fmtDuration(r.remaining_sec))}</span>` : ""}
                          </div>
                          ${isLive && r.telemetry_note ? `<div class="ln-sub mono t-dim" style="margin-top:2px;">遥测提示：${escapeHtml(r.telemetry_note)}</div>` : ""}
                          <div class="ln-run-acts mono">
                            ${
                              r.can_note
                                ? `<button type="button" class="ln-mini-btn is-primary" data-ln-open-note="${escapeHtml(r.run_id)}">发便签</button>`
                                : ""
                            }
                            ${
                              r.can_context_reset
                                ? `<button type="button" class="ln-mini-btn ${r.context_status && r.context_status.state === "pending" ? "is-warn" : ""}" data-ln-open-ctx-reset="${escapeHtml(r.run_id)}">${r.context_status && r.context_status.state === "pending" ? "撤回/查看清空" : "清空对话"}</button>`
                                : isLive
                                  ? `<button type="button" class="ln-mini-btn" disabled title="${escapeHtml(r.context_reset_disabled_reason || "旧轮不支持清空对话")}">清空对话(不支持)</button>`
                                  : ""
                            }
                            ${
                              r.can_stop
                                ? `<button type="button" class="ln-mini-btn is-danger" data-ln-open-stop="${escapeHtml(r.run_id)}">${escapeHtml(r.stop_mode_label || "安全停止")}</button>`
                                : isLive
                                  ? `<button type="button" class="ln-mini-btn" disabled title="${escapeHtml(r.stop_disabled_reason || "不支持前端停机")}">不可前端停机</button>`
                                  : ""
                            }
                            ${
                              r.can_resume
                                ? `<button type="button" class="ln-mini-btn" data-ln-prefill-run="${escapeHtml(r.run_id)}" data-ln-prefill-line="${escapeHtml(r.line || "")}" data-ln-prefill-comp="${escapeHtml(r.competition || "")}" data-ln-prefill-action="resume">${r.resume_kind === "new_continuation" ? "新建延续目录" : "原地续跑"}</button>`
                                : ""
                            }
                            <button type="button" class="ln-mini-btn" data-ln-prefill-run="${escapeHtml(r.run_id)}" data-ln-prefill-line="${escapeHtml(r.line || "")}" data-ln-prefill-comp="${escapeHtml(r.competition || "")}" data-ln-prefill-action="fresh">以此新开</button>
                            <button type="button" class="ln-mini-btn" data-open-gen2-bundle="${escapeHtml(r.run_id)}">资源包</button>
                            <button type="button" class="ln-mini-btn" data-open-gen2-notes="${escapeHtml(r.run_id)}">NOTES</button>
                          </div>
                        </div>`;
                    })
                    .join("")}
                </div>`
          }
        </div>

        <div class="ln-console-col">
          <h4 class="ln-col-title mono">面板操作审计台账 (${escapeHtml(String(jobs.length))})</h4>
          ${
            !jobs.length
              ? `<div class="ln-empty mono">暂无通过面板发起的启动/便签/停止记录。</div>`
              : `<div class="ln-audit-list mono">
                  ${jobs
                    .slice(0, 16)
                    .map((j) => {
                      const sd = j.systemd && j.systemd.active_state ? ` · systemd:${j.systemd.active_state}` : "";
                      const sub =
                        j.detail ||
                        (j.action === "note" && j.chars != null ? `已发送便签 (${j.chars} chars, id=${j.note_id || "-"})` : "") ||
                        j.target_name ||
                        j.unit_name ||
                        j.error ||
                        "";
                      return `
                        <div class="ln-audit-row">
                          <div class="ln-audit-top">
                            <span class="ln-badge ${j.action === "stop" ? "is-warn" : j.status === "failed" ? "is-crit" : "is-ok"}">${escapeHtml(j.action || "start")} · ${escapeHtml(j.status || "")}</span>
                            <strong>${escapeHtml(j.run_id || j.job_id)}</strong>
                            <span class="t-dim">${escapeHtml(fmtRelativeAgo(j.created_at, nowEpoch))}${escapeHtml(sd)}</span>
                          </div>
                          <div class="ln-audit-sub t-dim">${escapeHtml(sub)}</div>
                        </div>`;
                    })
                    .join("")}
                </div>`
          }
        </div>
      </div>
    </section>`;
}

function renderActionModals(st) {
  let html = "";
  if (st.noteModal) {
    const m = st.noteModal;
    html += `
      <div class="hv-modal-backdrop" id="ln-modal-backdrop">
        <div class="hv-modal ln-modal" role="dialog" aria-label="发送实时便签">
          <div class="hv-modal-head">
            <h3 class="hv-modal-title">发送实时便签 (--note-file)</h3>
            <button type="button" class="fc-close-btn" id="btn-ln-modal-close">✕</button>
          </div>
          <div class="mono t-dim" style="margin-bottom:8px;">目标运行：<strong>${escapeHtml(m.runId)}</strong>（以服务端固定身份 <code>owner</code> 写入临时 0600 文件安全投递，不重启容器）</div>
          <textarea id="ln-note-textarea" class="ln-textarea mono" rows="5" placeholder="输入给运行中 Agent 的实时提示或纠偏便签…">${escapeHtml(m.text || "")}</textarea>
          ${m.error ? `<div class="hv-modal-err mono">${escapeHtml(m.error)}</div>` : ""}
          <div class="hv-modal-foot">
            <button type="button" class="ln-btn" id="btn-ln-modal-cancel">取消</button>
            <button type="button" class="ln-btn is-primary" id="btn-ln-note-send" ${m.sending ? "disabled" : ""}>${m.sending ? "发送中…" : "发送便签"}</button>
          </div>
        </div>
      </div>`;
  } else if (st.stopModal) {
    const m = st.stopModal;
    html += `
      <div class="hv-modal-backdrop" id="ln-modal-backdrop">
        <div class="hv-modal ln-modal" role="dialog" aria-label="安全停止确认">
          <div class="hv-modal-head">
            <h3 class="hv-modal-title">${escapeHtml(m.stopModeLabel || "停止实盘运行")}</h3>
            <button type="button" class="fc-close-btn" id="btn-ln-modal-close">✕</button>
          </div>
          ${
            !m.canStop
              ? `<div class="hv-modal-err mono">
                  无法停机：${escapeHtml(m.stopDisabledReason || "非面板托管运行，为防误杀暂不支持前端停机")}
                </div>`
              : `<div class="hv-modal-warn mono">
                  <div><strong>停止模式：</strong>${escapeHtml(m.stopModeLabel)}（<code>${escapeHtml(m.stopSignal)}</code>）</div>
                  <div style="margin-top:4px;">${escapeHtml(m.stopModeDetail)}</div>
                  <div style="margin-top:6px;"><strong>Run ID：</strong><code>${escapeHtml(m.runId)}</code></div>
                  <div><strong>绑定 Unit：</strong><code>${escapeHtml(m.unitName)}</code></div>
                  <div><strong>输出目录：</strong><code>${escapeHtml(m.runDir)}</code></div>
                </div>
                <div style="margin:10px 0;">
                  <label class="ln-field-lbl" style="display:block;margin-bottom:4px;">停止原因（记入审计台账）</label>
                  <input type="text" id="ln-stop-reason" class="ln-input mono" value="${escapeHtml(m.reason || "owner_board_stop")}" />
                </div>
                <label class="ln-check-wrap mono" style="margin:8px 0;">
                  <input type="checkbox" id="chk-ln-stop-confirm" ${m.confirmChecked ? "checked" : ""} />
                  <span>我已核对 Unit 与停止模式，确认停止 ${escapeHtml(m.runId)}</span>
                </label>`
          }
          ${m.error ? `<div class="hv-modal-err mono">${escapeHtml(m.error)}</div>` : ""}
          <div class="hv-modal-foot">
            <button type="button" class="ln-btn" id="btn-ln-modal-cancel">关闭</button>
            ${
              m.canStop
                ? `<button type="button" class="ln-btn is-danger" id="btn-ln-stop-confirm" ${m.sending || !m.confirmChecked ? "disabled" : ""}>${m.sending ? "停止中…" : `确认${escapeHtml(m.stopModeLabel || "停止")}`}</button>`
                : ""
            }
          </div>
        </div>
      </div>`;
  } else if (st.contextResetModal) {
    const m = st.contextResetModal;
    const sd = m.statusData || {};
    const curState = String(sd.state || "idle");
    const isPending = curState === "pending";
    const isSwitching = curState === "switching";
    const hist = Array.isArray(sd.history) ? sd.history : [];
    html += `
      <div class="hv-modal-backdrop" id="ln-modal-backdrop">
        <div class="hv-modal ln-modal" role="dialog" aria-label="安全清空对话管理">
          <div class="hv-modal-head">
            <h3 class="hv-modal-title">安全清空对话（同容器换代 · 不重启容器）</h3>
            <button type="button" class="fc-close-btn" id="btn-ln-modal-close">✕</button>
          </div>
          <div class="mono" style="margin-bottom:8px;font-size:12px;">
            <div><strong>Run ID：</strong><code>${escapeHtml(m.runId)}</code></div>
            <div>
              <strong>当前代：</strong>第 ${escapeHtml(String(sd.generation ?? 0))} 代
              · <strong>状态：</strong><span class="ln-badge ${isPending || isSwitching ? "is-warn" : "is-def"}" title="state=${escapeHtml(curState)}">${escapeHtml(fmtContextStateLabel(curState))}</span>
              ${sd.tokens != null ? ` · <strong>上下文：</strong>${escapeHtml(String(sd.tokens))} tok` : ""}
            </div>
            ${sd.session_id ? `<div><strong>当前会话：</strong><code>${escapeHtml(sd.session_id)}</code></div>` : ""}
            ${sd.request_id ? `<div><strong>请求凭据：</strong><code>${escapeHtml(sd.request_id)}</code></div>` : ""}
            ${sd.blocked_reason ? `<div style="color:var(--rb-warn,#c97a00);"><strong>当前阻塞原因：</strong>${escapeHtml(sd.blocked_reason)}</div>` : ""}
            ${Array.isArray(sd.reasons) && sd.reasons.length ? `<div class="t-dim">触发/等待记录：${escapeHtml(sd.reasons.join(" · "))}</div>` : ""}
          </div>
          ${
            !m.canReset
              ? `<div class="hv-modal-err mono">无法执行清空对话：${escapeHtml(m.disabledReason || "该轮由旧版运行器启动，不支持手动清空对话")}</div>`
              : `<div class="hv-modal-warn mono">
                  清空仅在当前工具批次与在途后台/子任务安全落盘后换新对话，<strong>不重启容器</strong>，完整保留工作文件、预算与截止、实验结果、失败记录与在途任务。
                  ${isSwitching ? "<div style='margin-top:4px;'><strong>已进入 switching 换代阶段，此时不可撤回。</strong></div>" : ""}
                </div>`
          }
          ${
            hist.length
              ? `<div class="ln-ctx-history-list mono">
                  <div class="t-dim"><strong>历史换代凭据（最近 ${escapeHtml(String(hist.length))} 条）</strong></div>
                  ${hist
                    .map(
                      (h) => `
                    <div class="ln-ctx-history-row">
                      <span>第 ${escapeHtml(String(h.generation ?? "-"))} 代 · <code>${escapeHtml(String(h.request_id || "-"))}</code></span>
                      <span title="state=${escapeHtml(String(h.state || "-"))}">${escapeHtml(fmtContextStateLabel(h.state || "-"))} ${h.reason ? `· ${escapeHtml(String(h.reason))}` : ""}</span>
                    </div>`
                    )
                    .join("")}
                </div>`
              : ""
          }
          ${m.error ? `<div class="hv-modal-err mono">${escapeHtml(m.error)}</div>` : ""}
          <div class="hv-modal-foot">
            <button type="button" class="ln-btn" id="btn-ln-modal-cancel">关闭</button>
            <button type="button" class="ln-btn" id="btn-ln-ctx-reset-refresh" ${m.loading || m.sending ? "disabled" : ""}>${m.loading ? "刷新中…" : "刷新状态"}</button>
            ${
              m.canReset && isPending
                ? `<button type="button" class="ln-btn is-danger" id="btn-ln-ctx-reset-cancel" ${m.sending ? "disabled" : ""}>${m.sending ? "撤回中…" : "撤回清空请求"}</button>`
                : m.canReset && !isSwitching
                  ? `<button type="button" class="ln-btn is-primary" id="btn-ln-ctx-reset-request" ${m.sending ? "disabled" : ""}>${m.sending ? "提交中…" : "发起清空对话"}</button>`
                  : ""
            }
          </div>
        </div>
      </div>`;
  } else if (st.mainAckModal) {
    const m = st.mainAckModal;
    const info = m.accountInfo || {};
    const readyToSubmit = Boolean(m.confirmChecked && String(m.typedText || "").trim().toLowerCase() === "zhitaoz" && !m.sending);
    html += `
      <div class="hv-modal-backdrop" id="ln-modal-backdrop">
        <div class="hv-modal ln-modal ln-main-ack-modal" role="dialog" aria-label="主号 zhitaoz 高警示二次确认">
          <div class="hv-modal-head">
            <h3 class="hv-modal-title" style="color:var(--rb-crit);">高警示 · 主号 zhitaoz 线上提交二次确认</h3>
            <button type="button" class="fc-close-btn" id="btn-ln-modal-close">✕</button>
          </div>
          <div class="ln-main-ack-warn mono">
            <div><strong>目标赛题：</strong>${escapeHtml(m.targetName || "")}</div>
            <div><strong>有序提交账号：</strong><code>${escapeHtml((m.accounts || []).join(" → "))}</code></div>
            <div><strong>主号 zhitaoz 今日剩余额度：</strong><strong>${escapeHtml(String(info.remaining_today ?? "?"))} / ${escapeHtml(String(info.daily_limit ?? 5))}</strong>（已用 ${escapeHtml(String(info.used_today ?? 0))}）</div>
            <div style="margin-top:6px;">主号 <code>zhitaoz</code> 为正式主榜参赛账号，提交记录直接计入主号每日配额与排名！请确认已完成本地验证与合规审查。</div>
          </div>
          <label class="ln-check-wrap mono" style="margin:10px 0;">
            <input type="checkbox" id="chk-ln-main-ack" ${m.confirmChecked ? "checked" : ""} />
            <span>我确认本次发车允许使用主号 <code>zhitaoz</code> 提交（已核对今日余量与规则合规）</span>
          </label>
          <div style="margin:10px 0;">
            <label class="ln-field-lbl mono" style="display:block;margin-bottom:4px;">请手动输入 <code>zhitaoz</code> 以解锁主号发车：</label>
            <input type="text" id="ln-main-ack-input" class="ln-input mono" placeholder="输入 zhitaoz" value="${escapeHtml(m.typedText || "")}" autocomplete="off" />
          </div>
          ${m.error ? `<div class="hv-modal-err mono">${escapeHtml(m.error)}</div>` : ""}
          <div class="hv-modal-foot">
            <button type="button" class="ln-btn" id="btn-ln-modal-cancel">取消</button>
            <button type="button" class="ln-btn is-danger" id="btn-ln-main-ack-confirm" ${readyToSubmit ? "" : "disabled"}>
              ${m.sending ? "正在二次校验并启动…" : "确认携带主号 zhitaoz 托管启动"}
            </button>
          </div>
        </div>
      </div>`;
  }
  return html;
}

function bindDelegatedLauncherEvents(container) {
  if (container.__lnDelegated) return;
  container.__lnDelegated = true;

  const getCtx = () => container.__lnCtx || null;

  container.addEventListener("click", (e) => {
    if (!container.querySelector(".ln-page")) return;
    const ctx = getCtx();
    if (!ctx) return;
    const { st, handlers } = ctx;
    const target = getTarget(st);
    const supported = getSupportedSchema(st, target);
    const t = e.target;
    if (!(t instanceof Element)) return;

    // Auth buttons
    if (t.closest("#btn-ln-auth-unlock")) {
      if (st.auth.checking) return;
      const inp = container.querySelector("#ln-auth-token-input");
      const val = inp ? inp.value : st.auth.tokenInput;
      handlers.unlockAuth(val);
      return;
    }
    if (t.closest("#btn-ln-auth-lock")) {
      handlers.lockAuth();
      return;
    }

    // Line switch
    const lineBtn = t.closest("[data-ln-line]");
    if (lineBtn) {
      const nextLine = lineBtn.getAttribute("data-ln-line");
      if (nextLine && nextLine !== st.line) {
        st.line = nextLine;
        st.targetId = "";
        st.preflight = null;
        st.preflightError = null;
        st.startResult = null;
        st.startError = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        ensureLauncherSelection(st);
        handlers.rerender();
      }
      return;
    }

    // Target switch
    const targetBtn = t.closest("[data-ln-target]");
    if (targetBtn) {
      const tid = targetBtn.getAttribute("data-ln-target");
      const found = ((st.catalog && st.catalog.targets) || []).find((x) => x.id === tid);
      if (found && tid !== st.targetId) {
        st._savedDedicatedGpu = null;
        st.targetId = tid;
        st.values = { ...(found.defaults || {}) };
        st.overrides = {};
        st.unlockedInDefault = new Set();
        st.preflight = null;
        st.preflightError = null;
        st.allowWarnings = false;
        st.startResult = null;
        st.startError = null;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    // Mode switch
    const modeBtn = t.closest("[data-ln-mode]");
    if (modeBtn) {
      const m = modeBtn.getAttribute("data-ln-mode");
      if (m && m !== st.mode) {
        st.mode = m;
        if (m === "manual" && target) {
          st.values = { ...(target.defaults || {}), ...st.values, ...st.overrides };
        }
        st.preflight = null;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    if (t.closest("#btn-ln-refresh-gpu")) {
      handlers.refreshCatalog(true);
      return;
    }
    if (t.closest("#btn-ln-refresh-jobs")) {
      handlers.refreshJobs();
      return;
    }
    if (t.closest("#btn-ln-toast-close")) {
      st.toast = null;
      handlers.rerender();
      return;
    }

    // Dynamic GPU borrow mode toggle (dedicated vs cpu_dynamic_borrow)
    const borrowModeBtn = t.closest("[data-ln-borrow-mode]");
    if (borrowModeBtn && target) {
      if (borrowModeBtn.disabled) return;
      const nextMode = borrowModeBtn.getAttribute("data-ln-borrow-mode");
      if (nextMode && applyGpuBorrowMode(st, target, nextMode)) {
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    // GPU host picker
    const hostBtn = t.closest("[data-ln-pick-host]");
    if (hostBtn && target) {
      const caps = target.capabilities || {};
      if (caps.gpu_policy === "disabled") return;
      const host = hostBtn.getAttribute("data-ln-pick-host") || "auto";
      st.overrides.worker = host;
      st.values.worker = host;
      if ((target.supported_params || []).includes("gpu_indices")) {
        st.overrides.gpu_indices = "";
        st.values.gpu_indices = "";
      }
      st.unlockedInDefault.add("worker");
      st.preflight = null;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // GPU card picker (honors single-GPU vs multi-GPU capability & syncs `gpus`)
    const gpuBtn = t.closest("[data-ln-pick-gpu]");
    if (gpuBtn && target) {
      const caps = target.capabilities || {};
      if (caps.gpu_policy === "disabled") return;
      const raw = gpuBtn.getAttribute("data-ln-pick-gpu") || "";
      const [host, idx] = raw.split(":");
      if (!host || idx === undefined) return;
      const curHost = String(getEffectiveValue(st, target, { key: "worker", default: "auto" }) || "").toLowerCase();
      const curRaw = String(getEffectiveValue(st, target, { key: "gpu_indices", default: "" }) || "").trim();
      let nextIndices = idx;
      if (curHost === host && curRaw) {
        const parts = curRaw.split(",").map((x) => x.trim()).filter(Boolean);
        if (parts.includes(idx)) {
          nextIndices = parts.filter((x) => x !== idx).join(",");
        } else if (caps.multi_gpu) {
          const maxGpus = Number(caps.max_gpus || 4);
          if (parts.length < maxGpus) {
            nextIndices = [...parts, idx].sort((a, b) => Number(a) - Number(b)).join(",");
          } else {
            nextIndices = parts.join(",");
          }
        } else {
          // Single-GPU target (Darvin): replace instead of appending
          nextIndices = idx;
        }
      }
      st.overrides.worker = host;
      st.values.worker = host;
      if ((target.supported_params || []).includes("gpu_enabled")) {
        st.overrides.gpu_enabled = true;
        st.values.gpu_enabled = true;
      }
      st.overrides.gpu_indices = nextIndices;
      st.values.gpu_indices = nextIndices;
      const cnt = nextIndices ? nextIndices.split(",").length : 1;
      if ((target.supported_params || []).includes("gpus")) {
        st.overrides.gpus = cnt;
        st.values.gpus = cnt;
      }
      st.unlockedInDefault.add("worker");
      st.unlockedInDefault.add("gpu_indices");
      st.preflight = null;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // Unlock / reset single field / reset all
    const unlockBtn = t.closest("[data-ln-unlock]");
    if (unlockBtn) {
      const k = unlockBtn.getAttribute("data-ln-unlock");
      if (k) {
        st.unlockedInDefault.add(k);
        handlers.rerender();
      }
      return;
    }

    const resetBtn = t.closest("[data-ln-reset]");
    if (resetBtn && target) {
      const k = resetBtn.getAttribute("data-ln-reset");
      if (k) {
        if (k === "gpu_borrow_mode") {
          applyGpuBorrowMode(st, target, String((target.defaults && target.defaults.gpu_borrow_mode) || "dedicated"));
        } else {
          delete st.overrides[k];
          st.unlockedInDefault.delete(k);
          const param = supported.find((p) => p.key === k);
          if (param) st.values[k] = getDefaultValue(st, target, param);
        }
        st.preflight = null;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    if (t.closest("#btn-ln-reset-all") && target) {
      st._savedDedicatedGpu = null;
      st.overrides = {};
      st.values = { ...(target.defaults || {}) };
      st.unlockedInDefault = new Set();
      st.preflight = null;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // Alerts read buttons
    if (t.closest("#btn-ln-alerts-read-all")) {
      if (handlers.markAlertsRead) handlers.markAlertsRead({ all: true });
      return;
    }
    const readAlertBtn = t.closest("[data-ln-read-alert]");
    if (readAlertBtn) {
      const eid = readAlertBtn.getAttribute("data-ln-read-alert");
      if (eid && handlers.markAlertsRead) handlers.markAlertsRead({ event_ids: [eid] });
      return;
    }

    // #357 Memory presets, handoff one-click, reorder, clear, and zone toggles
    const memPresetBtn = t.closest("[data-ln-mem-preset]");
    if (memPresetBtn && target) {
      if (memPresetBtn.disabled) return;
      const pname = memPresetBtn.getAttribute("data-ln-mem-preset");
      const ok = Boolean(pname && applyMemoryPreset(st, target, pname));
      if (ok) {
        st.preflight = null;
        st.preflightNotice = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
      }
      handlers.rerender();
      if (!ok && st.memSourceHint) {
        const hintEl = container.querySelector("#ln-mem-source-hint, .ln-mem-src-list");
        if (hintEl && typeof hintEl.scrollIntoView === "function") {
          hintEl.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }
      return;
    }

    const applyHandoffBtn = t.closest("[data-ln-apply-handoff]");
    if (applyHandoffBtn && target) {
      const sid = applyHandoffBtn.getAttribute("data-ln-apply-handoff");
      const sp = getSelectedStartpoint(st, target);
      const spId = (sp && sp.id) || "";
      const src = (target.memory_sources || []).find((s) => s.source_id === sid);
      if (src) {
        const avail = getSourcePartAvailability(src, spId);
        const parts = MEMORY_PART_META.map((m) => m.key).filter((k) => avail[k] && avail[k].ok);
        const cur = getSelectedMemorySources(st, target).filter((x) => x.source_id !== sid);
        cur.push({ source_id: sid, parts });
        setMemorySourcesExplicit(st, target, cur);
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        st.toast = { kind: "ok", text: `已一键带入配套交接包来源 ${sid}（${parts.join(" / ")}）。` };
        handlers.rerender();
      }
      return;
    }

    const memMoveBtn = t.closest("[data-ln-mem-move]");
    if (memMoveBtn && target) {
      const raw = memMoveBtn.getAttribute("data-ln-mem-move") || "";
      const lastColon = raw.lastIndexOf(":");
      const sid = raw.slice(0, lastColon);
      const dir = Number(raw.slice(lastColon + 1));
      const cur = [...getSelectedMemorySources(st, target)];
      const idx = cur.findIndex((x) => x.source_id === sid);
      const nextIdx = idx + dir;
      if (idx !== -1 && nextIdx >= 0 && nextIdx < cur.length) {
        const tmp = cur[idx];
        cur[idx] = cur[nextIdx];
        cur[nextIdx] = tmp;
        setMemorySourcesExplicit(st, target, cur);
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    if (t.closest("#btn-ln-mem-clear-sources") && target) {
      setMemorySourcesExplicit(st, target, []);
      if ((target.supported_params || []).includes("memory_delivery_mode")) {
        st.overrides.memory_delivery_mode = "manual";
        st.values.memory_delivery_mode = "manual";
      }
      if ((target.supported_params || []).includes("tree_enabled") && !(target.capabilities || {}).tree_locked) {
        st.overrides.tree_enabled = false;
        st.values.tree_enabled = false;
      }
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      st.toast = { kind: "ok", text: "已清空已选历史来源（显式传空 memory.sources=[]，不回退隐式抓取）。" };
      handlers.rerender();
      return;
    }

    if (t.closest("#btn-ln-mem-toggle-adv")) {
      st.memAdvOpen = !st.memAdvOpen;
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-toggle-ctx-zone")) {
      st.ctxPanelOpen = !st.ctxPanelOpen;
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-toggle-legacy-single")) {
      st.legacySingleOpen = !st.legacySingleOpen;
      handlers.rerender();
      return;
    }

    // 3-tier start mode preset buttons
    const spPresetBtn = t.closest("[data-ln-start-mode]");
    if (spPresetBtn && target) {
      if (spPresetBtn.disabled) return;
      const sm = spPresetBtn.getAttribute("data-ln-start-mode");
      if (sm) {
        const applied = applyStartModePreset(st, target, sm);
        if (applied !== false) {
          st.preflight = null;
          st.preflightNotice = null;
          st.allowWarnings = false;
          st.formSeq = (st.formSeq || 0) + 1;
        }
        handlers.rerender();
      }
      return;
    }

    // Named templates bar (load / save / delete)
    const loadTplBtn = t.closest("[data-ln-load-tpl]");
    if (loadTplBtn) {
      const tid = loadTplBtn.getAttribute("data-ln-load-tpl");
      const found = (st.templates || []).find((x) => x.id === tid);
      if (found) {
        applyNamedTemplate(st, found);
        handlers.rerender();
      }
      return;
    }
    const delTplBtn = t.closest("[data-ln-del-tpl]");
    if (delTplBtn) {
      const tid = delTplBtn.getAttribute("data-ln-del-tpl");
      if (tid && handlers.deleteTemplateServer) handlers.deleteTemplateServer({ id: tid });
      return;
    }
    if (t.closest("#btn-ln-save-tpl") && target) {
      const name = (st.templateSaveName || "").trim();
      if (!name) {
        st.toast = { kind: "warn", text: "请输入命名发车模板名称" };
        handlers.rerender();
        return;
      }
      const cleanVals = {};
      const cleanOvs = {};
      for (const p of supported) {
        if (p.key === "allow_main_account_explicit_ack") continue;
        cleanVals[p.key] = getEffectiveValue(st, target, p);
        if (Object.prototype.hasOwnProperty.call(st.overrides, p.key)) {
          cleanOvs[p.key] = st.overrides[p.key];
        }
      }
      if (handlers.saveTemplateServer) {
        handlers.saveTemplateServer({
          name,
          description: (st.templateSaveDesc || "").trim(),
          line: target.line,
          target_id: target.id,
          mode: st.mode,
          values: cleanVals,
          overrides: cleanOvs,
        });
      }
      return;
    }

    // Account priority reorder arrows
    const moveAcctBtn = t.closest("[data-ln-move-acct]");
    if (moveAcctBtn && target) {
      const raw = moveAcctBtn.getAttribute("data-ln-move-acct") || "";
      const [acct, dirStr] = raw.split(":");
      const dir = Number(dirStr);
      const cur = Array.isArray(getEffectiveValue(st, target, { key: "submission_accounts", type: "string_list", default: [] }))
        ? [...getEffectiveValue(st, target, { key: "submission_accounts", type: "string_list", default: [] })]
        : [];
      const idx = cur.indexOf(acct);
      const nextIdx = idx + dir;
      if (idx !== -1 && nextIdx >= 0 && nextIdx < cur.length) {
        const tmp = cur[idx];
        cur[idx] = cur[nextIdx];
        cur[nextIdx] = tmp;
        st.overrides.submission_accounts = cur;
        st.values.submission_accounts = cur;
        st.unlockedInDefault.add("submission_accounts");
        st.preflight = null;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    // OPENING.md & mounted_readonly_files toggles
    if (t.closest("#btn-ln-toggle-opening")) {
      st.openingPreviewOpen = !st.openingPreviewOpen;
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-toggle-mounts")) {
      st.mountedFilesOpen = !st.mountedFilesOpen;
      handlers.rerender();
      return;
    }

    // Hidden summary toggle
    if (t.closest("#btn-ln-toggle-hidden")) {
      st.hiddenSummaryOpen = !st.hiddenSummaryOpen;
      handlers.rerender();
      return;
    }

    // View presets (per-line isolated + server-persisted + syncs preflight card!)
    const presetBtn = t.closest("[data-ln-preset]");
    if (presetBtn && target) {
      const preset = presetBtn.getAttribute("data-ln-preset");
      if (preset) {
        const lv = getLineView(st, target.line);
        lv.preset = preset;
        lv.activeSavedViewId = null;
        lv.visibleKeys = getEffectiveVisibleKeys(st, target);
        saveLauncherViewState(st.view);
        syncPreflightVisibility(st, target);
        if (handlers.saveViewServer) {
          handlers.saveViewServer({ line: target.line, preset, visible_keys: lv.visibleKeys, active_view_id: null });
        }
        handlers.rerender();
      }
      return;
    }

    if (t.closest("#btn-ln-clear-all-vis") && target) {
      const lv = getLineView(st, target.line);
      lv.preset = "custom";
      lv.activeSavedViewId = null;
      lv.visibleKeys = [];
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.saveViewServer) {
        handlers.saveViewServer({ line: target.line, preset: "custom", visible_keys: [], active_view_id: null });
      }
      handlers.rerender();
      return;
    }

    // Drawer open/close
    if (t.closest("#btn-ln-open-drawer")) {
      st.drawerOpen = true;
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-drawer-close") || t.closest("#btn-ln-drawer-done") || t.id === "ln-drawer-backdrop") {
      st.drawerOpen = false;
      handlers.rerender();
      return;
    }

    if (t.closest("#btn-ln-save-view") && target) {
      const name = (st.drawerSaveName || "").trim();
      if (!name) return;
      const lv = getLineView(st, target.line);
      const keys = getEffectiveVisibleKeys(st, target);
      const id = `sv-${Date.now().toString(36)}`;
      lv.savedViews = [...(lv.savedViews || []), { id, name: name.slice(0, 24), keys }];
      lv.preset = "saved";
      lv.activeSavedViewId = id;
      lv.visibleKeys = keys;
      st.drawerSaveName = "";
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.saveViewServer) {
        handlers.saveViewServer({ line: target.line, id, name: name.slice(0, 24), keys, activate: true });
      }
      handlers.rerender();
      return;
    }

    const loadViewBtn = t.closest("[data-ln-load-view]");
    if (loadViewBtn && target) {
      const id = loadViewBtn.getAttribute("data-ln-load-view");
      const lv = getLineView(st, target.line);
      const found = (lv.savedViews || []).find((v) => v.id === id);
      if (found) {
        lv.preset = "saved";
        lv.activeSavedViewId = id;
        lv.visibleKeys = [...found.keys];
        saveLauncherViewState(st.view);
        syncPreflightVisibility(st, target);
        if (handlers.saveViewServer) {
          handlers.saveViewServer({ line: target.line, preset: "saved", active_view_id: id, visible_keys: [...found.keys] });
        }
        handlers.rerender();
      }
      return;
    }

    const delViewBtn = t.closest("[data-ln-del-view]");
    if (delViewBtn && target) {
      const id = delViewBtn.getAttribute("data-ln-del-view");
      const lv = getLineView(st, target.line);
      lv.savedViews = (lv.savedViews || []).filter((v) => v.id !== id);
      if (lv.activeSavedViewId === id) {
        lv.activeSavedViewId = null;
        lv.preset = "essential";
        lv.visibleKeys = null;
      }
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.deleteViewServer) {
        handlers.deleteViewServer({ line: target.line, id });
      }
      handlers.rerender();
      return;
    }

    const grpAllBtn = t.closest("[data-ln-group-all]");
    if (grpAllBtn && target) {
      const gid = grpAllBtn.getAttribute("data-ln-group-all");
      const lv = getLineView(st, target.line);
      const cur = new Set(getEffectiveVisibleKeys(st, target));
      supported.filter((p) => p.group === gid && !STARTPOINT_PANEL_KEYS.has(p.key)).forEach((p) => cur.add(p.key));
      lv.preset = "custom";
      lv.activeSavedViewId = null;
      lv.visibleKeys = Array.from(cur);
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.saveViewServer) {
        handlers.saveViewServer({ line: target.line, preset: "custom", visible_keys: lv.visibleKeys, active_view_id: null });
      }
      handlers.rerender();
      return;
    }

    const grpNoneBtn = t.closest("[data-ln-group-none]");
    if (grpNoneBtn && target) {
      const gid = grpNoneBtn.getAttribute("data-ln-group-none");
      const lv = getLineView(st, target.line);
      const cur = new Set(getEffectiveVisibleKeys(st, target));
      supported.filter((p) => p.group === gid && !STARTPOINT_PANEL_KEYS.has(p.key)).forEach((p) => cur.delete(p.key));
      lv.preset = "custom";
      lv.activeSavedViewId = null;
      lv.visibleKeys = Array.from(cur);
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.saveViewServer) {
        handlers.saveViewServer({ line: target.line, preset: "custom", visible_keys: lv.visibleKeys, active_view_id: null });
      }
      handlers.rerender();
      return;
    }

    // Preflight, bundle inspect, copy, start, main-account red confirmation modal
    if ((t.closest("#btn-ln-inspect-bundle") || t.closest("[data-ln-inspect-bundle]")) && target) {
      if (handlers.openLauncherBundle) {
        const startpointId = String(
          getEffectiveValue(st, target, {
            key: "startpoint_id",
            default: (target.defaults && target.defaults.startpoint_id) || "",
          }) || ""
        );
        const defaultSkills = Boolean(
          getEffectiveValue(st, target, {
            key: "default_skills",
            type: "boolean",
            default: target.defaults && target.defaults.default_skills !== undefined ? target.defaults.default_skills : true,
          })
        );
        const treeEnabled = Boolean(
          getEffectiveValue(st, target, {
            key: "tree_enabled",
            type: "boolean",
            default: target.defaults && target.defaults.tree_enabled !== undefined ? target.defaults.tree_enabled : true,
          })
        );
        const devBriefId = String(
          getEffectiveValue(st, target, {
            key: "dev_brief_id",
            default: (target.defaults && target.defaults.dev_brief_id) || "none",
          }) || "none"
        );
        const selMem = getSelectedMemorySources(st, target);
        const rawMemDMode = getEffectiveValue(st, target, { key: "memory_delivery_mode", default: "manual" });
        const memDMode = resolveEffectiveDeliveryMode(target, getSelectedStartpoint(st, target), selMem, rawMemDMode).mode;
        const bundlePayload = {
          target_id: target.id,
          startpoint_id: startpointId,
          default_skills: defaultSkills,
          tree_enabled: treeEnabled,
          tree_source_id: getEffectiveValue(st, target, {key:"tree_source_id"}),
          isolate_cache: getEffectiveValue(st, target, {key:"isolate_cache"}),
          dev_brief_id: devBriefId,
        };
        if (selMem.length || memDMode === "best_selected") {
          bundlePayload.memory = { sources: selMem, delivery_mode: memDMode };
        }
        handlers.openLauncherBundle(bundlePayload);
      }
      return;
    }
    if (t.closest("#btn-ln-preflight")) {
      if (st.preflightLoading) return;
      handlers.runPreflight();
      return;
    }
    if (t.closest("#btn-ln-copy-cmd")) {
      const txt = st.preflight && st.preflight.command_preview && st.preflight.command_preview.shell_preview;
      if (txt && navigator.clipboard) {
        navigator.clipboard.writeText(txt).catch(() => {});
        st.toast = { kind: "ok", text: "已复制脱敏命令预览到剪贴板" };
        handlers.rerender();
      }
      return;
    }
    if (t.closest("#btn-ln-open-main-ack") && st.preflight) {
      const accts =
        (st.preflight.launch_profile_preview &&
          st.preflight.launch_profile_preview.submission &&
          st.preflight.launch_profile_preview.submission.accounts) ||
        [];
      st.mainAckModal = {
        accountInfo: st.preflight.main_account_info || {},
        accounts: accts,
        targetName: st.preflight.target_name || (target && target.name) || "",
        confirmChecked: false,
        typedText: "",
        sending: false,
        error: null,
      };
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-confirm-start")) {
      if (st.starting) return;
      handlers.confirmStart();
      return;
    }

    // Console actions
    const openNoteBtn = t.closest("[data-ln-open-note]");
    if (openNoteBtn) {
      const rid = openNoteBtn.getAttribute("data-ln-open-note");
      if (rid) {
        st.noteModal = { runId: rid, text: "", sending: false, error: null };
        handlers.rerender();
      }
      return;
    }

    const openCtxResetBtn = t.closest("[data-ln-open-ctx-reset]");
    if (openCtxResetBtn) {
      const rid = openCtxResetBtn.getAttribute("data-ln-open-ctx-reset");
      if (rid) {
        st.contextResetModal = buildContextResetModalState(st, rid);
        handlers.rerender();
        if (handlers.refreshContextResetStatus) handlers.refreshContextResetStatus(rid);
      }
      return;
    }

    const openStopBtn = t.closest("[data-ln-open-stop]");
    if (openStopBtn) {
      const rid = openStopBtn.getAttribute("data-ln-open-stop");
      if (rid) {
        st.stopModal = buildStopModalState(st, rid);
        handlers.rerender();
      }
      return;
    }

    const prefillBtn = t.closest("[data-ln-prefill-run]");
    if (prefillBtn) {
      applyLauncherPrefill(st, {
        runId: prefillBtn.getAttribute("data-ln-prefill-run"),
        line: prefillBtn.getAttribute("data-ln-prefill-line"),
        competition: prefillBtn.getAttribute("data-ln-prefill-comp"),
        action: prefillBtn.getAttribute("data-ln-prefill-action") || "fresh",
      });
      window.scrollTo(0, 0);
      handlers.rerender();
      return;
    }

    const bundleBtn = t.closest("[data-open-gen2-bundle]");
    if (bundleBtn) {
      e.stopPropagation();
      const rid = bundleBtn.getAttribute("data-open-gen2-bundle");
      if (rid && handlers.openGen2Bundle) handlers.openGen2Bundle(rid);
      return;
    }

    const notesBtn = t.closest("[data-open-gen2-notes]");
    if (notesBtn) {
      e.stopPropagation();
      const rid = notesBtn.getAttribute("data-open-gen2-notes");
      if (rid && handlers.openGen2Notes) handlers.openGen2Notes(rid);
      return;
    }

    // Modals close / submit
    if (t.closest("#btn-ln-modal-close") || t.closest("#btn-ln-modal-cancel") || t.id === "ln-modal-backdrop") {
      if (
        (st.noteModal && st.noteModal.sending) ||
        (st.stopModal && st.stopModal.sending) ||
        (st.contextResetModal && st.contextResetModal.sending) ||
        (st.mainAckModal && st.mainAckModal.sending)
      ) {
        return;
      }
      st.noteModal = null;
      st.stopModal = null;
      st.contextResetModal = null;
      st.mainAckModal = null;
      handlers.rerender();
      return;
    }
    if (t.closest("#btn-ln-ctx-reset-refresh")) {
      if (st.contextResetModal && !st.contextResetModal.loading && handlers.refreshContextResetStatus) {
        handlers.refreshContextResetStatus(st.contextResetModal.runId);
      }
      return;
    }
    if (t.closest("#btn-ln-ctx-reset-request")) {
      if (st.contextResetModal && st.contextResetModal.canReset && !st.contextResetModal.sending && handlers.requestContextReset) {
        handlers.requestContextReset(st.contextResetModal.runId);
      }
      return;
    }
    if (t.closest("#btn-ln-ctx-reset-cancel")) {
      if (st.contextResetModal && !st.contextResetModal.sending && handlers.cancelContextReset) {
        const reqId = (st.contextResetModal.statusData && st.contextResetModal.statusData.request_id) || null;
        handlers.cancelContextReset(st.contextResetModal.runId, reqId);
      }
      return;
    }
    if (t.closest("#btn-ln-note-send")) {
      if (st.noteModal && !st.noteModal.sending) {
        handlers.submitNote(st.noteModal.runId, st.noteModal.text);
      }
      return;
    }
    if (t.closest("#btn-ln-stop-confirm")) {
      if (st.stopModal && st.stopModal.canStop && st.stopModal.confirmChecked && !st.stopModal.sending) {
        handlers.confirmStop(st.stopModal.runId, st.stopModal.reason);
      }
      return;
    }
    if (t.closest("#btn-ln-main-ack-confirm")) {
      if (
        st.mainAckModal &&
        st.mainAckModal.confirmChecked &&
        String(st.mainAckModal.typedText || "").trim().toLowerCase() === "zhitaoz" &&
        !st.mainAckModal.sending
      ) {
        if (handlers.confirmMainAccountStart) handlers.confirmMainAccountStart();
      }
      return;
    }
  });

  container.addEventListener("change", (e) => {
    if (!container.querySelector(".ln-page")) return;
    const ctx = getCtx();
    if (!ctx) return;
    const { st, handlers } = ctx;
    const target = getTarget(st);
    const t = e.target;
    if (!(t instanceof Element)) return;

    // #357 Global memory part checkbox toggle
    if (t.matches("[data-ln-mem-global]") && target) {
      const part = t.getAttribute("data-ln-mem-global");
      if (!part) return;
      st.memPartGlobals = { ...(st.memPartGlobals || {}), [part]: Boolean(t.checked) };
      const sp = getSelectedStartpoint(st, target);
      const spId = (sp && sp.id) || "";
      const srcById = new Map((target.memory_sources || []).map((s) => [s.source_id, s]));
      const cur = getSelectedMemorySources(st, target);
      if (cur.length) {
        const next = [];
        for (const item of cur) {
          const src = srcById.get(item.source_id);
          const avail = getSourcePartAvailability(src, spId);
          const setP = new Set(item.parts || []);
          if (t.checked) {
            if (avail[part] && avail[part].ok) setP.add(part);
          } else {
            setP.delete(part);
          }
          if (setP.size) next.push({ source_id: item.source_id, parts: MEMORY_PART_META.map((m) => m.key).filter((k) => setP.has(k)) });
        }
        setMemorySourcesExplicit(st, target, next);
      }
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // #357 Toggle one history source in multi-source list
    if (t.matches("[data-ln-mem-toggle-src]") && target) {
      const sid = t.getAttribute("data-ln-mem-toggle-src");
      if (!sid) return;
      const sp = getSelectedStartpoint(st, target);
      const spId = (sp && sp.id) || "";
      const src = (target.memory_sources || []).find((s) => s.source_id === sid);
      const cur = [...getSelectedMemorySources(st, target)];
      if (t.checked && src) {
        const avail = getSourcePartAvailability(src, spId);
        const globals = st.memPartGlobals || { delivery: true, brief: true, tree: true, materials: true, skills: true };
        let parts = MEMORY_PART_META.map((m) => m.key).filter((k) => globals[k] && avail[k] && avail[k].ok);
        if (!parts.length) {
          parts = MEMORY_PART_META.map((m) => m.key).filter((k) => avail[k] && avail[k].ok);
        }
        if (parts.length && !cur.some((x) => x.source_id === sid)) {
          cur.push({ source_id: sid, parts });
        }
      } else {
        const idx = cur.findIndex((x) => x.source_id === sid);
        if (idx !== -1) cur.splice(idx, 1);
      }
      setMemorySourcesExplicit(st, target, cur);
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // #357 Toggle per-source exception part checkbox
    if (t.matches("[data-ln-mem-part]") && target) {
      const raw = t.getAttribute("data-ln-mem-part") || "";
      const lastColon = raw.lastIndexOf(":");
      const sid = raw.slice(0, lastColon);
      const part = raw.slice(lastColon + 1);
      const cur = getSelectedMemorySources(st, target).map((x) => ({ source_id: x.source_id, parts: [...(x.parts || [])] }));
      const found = cur.find((x) => x.source_id === sid);
      if (found) {
        const setP = new Set(found.parts);
        if (t.checked) setP.add(part);
        else setP.delete(part);
        found.parts = MEMORY_PART_META.map((m) => m.key).filter((k) => setP.has(k));
        const cleaned = cur.filter((x) => x.parts.length > 0);
        setMemorySourcesExplicit(st, target, cleaned);
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    // Dynamic GPU borrow allow_idle_serving toggle in GPU panel
    if (t.matches("[data-ln-borrow-idle]") && target) {
      const caps = target.capabilities || {};
      if (!caps.supports_dynamic_gpu_borrow || t.disabled) return;
      const val = Boolean(t.checked);
      const defVal = Boolean((target.defaults && target.defaults.gpu_borrow_allow_idle_serving) ?? false);
      if (val === defVal) {
        delete st.overrides.gpu_borrow_allow_idle_serving;
        st.unlockedInDefault.delete("gpu_borrow_allow_idle_serving");
      } else {
        st.overrides.gpu_borrow_allow_idle_serving = val;
        st.unlockedInDefault.add("gpu_borrow_allow_idle_serving");
      }
      st.values.gpu_borrow_allow_idle_serving = val;
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // Dynamic GPU borrow max_concurrent_jobs select in GPU panel
    if (t.matches("[data-ln-borrow-concurrency]") && target) {
      const caps = target.capabilities || {};
      if (!caps.supports_dynamic_gpu_borrow || !isCpuDynamicBorrowActive(st, target) || t.disabled) return;
      const parsed = Number.parseInt(String(t.value || "1"), 10);
      const val = Number.isInteger(parsed) && parsed >= 1 && parsed <= 8 ? parsed : 1;
      const defVal = Number((target.defaults && target.defaults.gpu_borrow_max_concurrent_jobs) || 1);
      const isResume = getEffectiveStartMode(st, target) === "resume";
      if (!isResume && val === defVal) {
        delete st.overrides.gpu_borrow_max_concurrent_jobs;
        st.unlockedInDefault.delete("gpu_borrow_max_concurrent_jobs");
      } else {
        st.overrides.gpu_borrow_max_concurrent_jobs = val;
        st.unlockedInDefault.add("gpu_borrow_max_concurrent_jobs");
      }
      st.values.gpu_borrow_max_concurrent_jobs = val;
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    if (t.matches("[data-ln-toggle-dr-provider]") && target) {
      const provider = t.getAttribute("data-ln-toggle-dr-provider");
      const allowed = new Set(getEffectiveValue(st, target, { key: "dr_allowed_providers", default: [] }));
      if (t.checked) allowed.add(provider);
      else allowed.delete(provider);
      if (!allowed.size) {
        st.toast = { kind: "warn", text: "至少保留一个 L3 调研通道" };
        handlers.rerender();
        return;
      }
      st.overrides.dr_allowed_providers = st.values.dr_allowed_providers = [...allowed];
      const defaultProvider = getEffectiveValue(st, target, { key: "dr_default_provider", default: "chatgpt_dr" });
      if (!allowed.has(defaultProvider)) {
        st.overrides.dr_default_provider = st.values.dr_default_provider = [...allowed][0];
      }
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // Kaggle submission account checkbox toggle
    if (t.matches("[data-ln-toggle-acct]") && target) {
      const acct = String(t.getAttribute("data-ln-toggle-acct") || "").toLowerCase();
      if (!acct) return;
      const curRaw = getEffectiveValue(st, target, { key: "submission_accounts", type: "string_list", default: [] });
      const cur = Array.isArray(curRaw) ? [...curRaw] : [];
      if (t.checked) {
        if (!cur.includes(acct)) cur.push(acct);
      } else {
        const idx = cur.indexOf(acct);
        if (idx !== -1) cur.splice(idx, 1);
      }
      st.overrides.submission_accounts = cur;
      st.values.submission_accounts = cur;
      st.unlockedInDefault.add("submission_accounts");
      // Always reset explicit ack whenever account list changes
      delete st.overrides.allow_main_account_explicit_ack;
      st.values.allow_main_account_explicit_ack = false;
      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // L2 proxy preset dropdown
    if (t.matches("[data-ln-proxy-preset]") && target) {
      const val = t.value;
      if (val !== "__custom__") {
        st.overrides.l2_proxy_url = val;
        st.values.l2_proxy_url = val;
        st.unlockedInDefault.add("l2_proxy_url");
        st.preflight = null;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
      }
      return;
    }

    // Param field change
    if (t.matches("[data-ln-input]") && target) {
      const key = t.getAttribute("data-ln-input");
      const dtype = t.getAttribute("data-ln-type");
      if (!key) return;
      let val;
      if (dtype === "boolean") val = Boolean(t.checked);
      else if (dtype === "number") val = t.value === "" ? "" : Number(t.value);
      else val = t.value;

      if (key === "start_mode") {
        applyStartModePreset(st, target, String(val || "warm"));
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
        return;
      }
      if (key === "gpu_borrow_mode") {
        applyGpuBorrowMode(st, target, String(val || "dedicated"));
        st.preflight = null;
        st.allowWarnings = false;
        st.formSeq = (st.formSeq || 0) + 1;
        handlers.rerender();
        return;
      }

      if (key === "dr_default_provider") {
        const allowed = getEffectiveValue(st, target, { key: "dr_allowed_providers", default: [] });
        if (!allowed.includes(val)) {
          st.overrides.dr_allowed_providers = st.values.dr_allowed_providers = [...allowed, val];
        }
      }
      const param = getSupportedSchema(st, target).find((p) => p.key === key);
      const defVal = param ? getDefaultValue(st, target, param) : undefined;
      const keepExplicitResumeVal =
        key === "gpu_borrow_max_concurrent_jobs" && getEffectiveStartMode(st, target) === "resume";
      if (!keepExplicitResumeVal && param && param.type !== "boolean" && !["subagent_model", "model"].includes(key) && normCompareVal(val, param) === normCompareVal(defVal, param)) {
        delete st.overrides[key];
      } else {
        st.overrides[key] = val;
      }
      st.values[key] = val;

      if (key === "resume_run_id") {
        syncResumeGpuBorrowValues(st, target);
      }

      if (key === "model" || key === "subagent_model") {
        const thinkKey = key === "model" ? "thinking" : "subagent_thinking";
        const cons = getModelEffortConstraints(st, val);
        if (cons && (target.supported_params || []).includes(thinkKey)) {
          const curThink = getEffectiveValue(st, target, { key: thinkKey, default: cons.defaultEffort });
          const safeThink = normalizeEffortForModel(st, val, curThink);
          st.values[thinkKey] = safeThink;
          if (Object.prototype.hasOwnProperty.call(st.overrides, thinkKey)) {
            st.overrides[thinkKey] = safeThink;
          }
        }
      }

      if (target.line === "darvin" && (key === "model" || key === "auth_mode") &&
          (getEffectiveValue(st, target, {key:"auth_mode"}) !== "subscription" ||
           getEffectiveValue(st, target, {key:"model"}) !== "gpt-6.3-astra")) {
        delete st.overrides.quota_limit;
        st.values.quota_limit = 0;
      }
      if (key === "dev_brief_id" && val !== "none") {
        delete st.overrides.tree_source_id;
        st.values.tree_source_id = "none";
      }
      if (key === "gpu_enabled" && val === false) {
        st.overrides.gpu_indices = "";
        st.values.gpu_indices = "";
      }
      if (key === "gpu_indices" && typeof val === "string" && (target.supported_params || []).includes("gpus")) {
        const parts = val.split(",").map((x) => x.trim()).filter(Boolean);
        if (parts.length > 0) {
          st.overrides.gpus = parts.length;
          st.values.gpus = parts.length;
        }
      }
      if (key === "startpoint_id" && target.line === "kaggle") {
        // Re-sync contract-locked defaults when switching contract startpoint
        const sp = getSelectedStartpoint(st, target);
        if (sp) {
          const source = getEffectiveValue(st, target, {key:"tree_source_id"});
          if (source && source !== "none" && !target.tree_sources?.some(t => t.id === source && t.startpoint_ids?.includes(sp.id))) {
            st.overrides.tree_source_id = st.values.tree_source_id = "none";
            st.toast = {kind:"warn", text:"原经验树不适用于当前评测口径，请重新选择。"};
          }
          const selectedBrief = target.dev_briefs?.find(b => b.id === getEffectiveValue(st, target, {key:"dev_brief_id"}));
          if (selectedBrief?.task_id && selectedBrief.task_id !== sp.id) {
            st.overrides.dev_brief_id = st.values.dev_brief_id = "none";
            st.toast = {kind:"warn", text:"已移除仅适用于原起点的交接包，请重新选择材料。"};
          }
          // Re-filter selected multi-source parts against new startpoint compatibility (no cross-ruler/stale handoff!)
          const curMem = getSelectedMemorySources(st, target);
          if (curMem.length) {
            const srcById = new Map((target.memory_sources || []).map((s) => [s.source_id, s]));
            const nextMem = [];
            let droppedAny = false;
            for (const item of curMem) {
              const srcObj = srcById.get(item.source_id);
              if (!srcObj) { droppedAny = true; continue; }
              const avail = getSourcePartAvailability(srcObj, sp.id);
              const kept = (item.parts || []).filter((p) => avail[p] && avail[p].ok);
              if (kept.length !== (item.parts || []).length) droppedAny = true;
              if (kept.length) nextMem.push({ source_id: item.source_id, parts: kept });
            }
            if (droppedAny) {
              setMemorySourcesExplicit(st, target, nextMem);
              st.toast = { kind: "warn", text: "切换起点后已自动移除与新评测口径或起点不兼容的记忆分项。" };
            }
          }
          for (const k of ["model", "subagent_model", "l1_search_enabled", "search_profile"]) {
            if (!(k in st.overrides)) st.values[k] = getDefaultValue(st, target, {key:k});
          }
          if (sp.auth_mode) {
            delete st.overrides.auth_mode;
            st.values.auth_mode = sp.auth_mode;
          }
          if (typeof sp.min_free_gib === "number" && !isCpuDynamicBorrowActive(st, target) && !("min_free_gib" in st.overrides)) {
            st.values.min_free_gib = sp.min_free_gib;
          }
        }
      }

      st.preflight = null;
      st.allowWarnings = false;
      st.formSeq = (st.formSeq || 0) + 1;
      handlers.rerender();
      return;
    }

    // Drawer visibility checkbox
    if (t.matches("[data-ln-toggle-vis]") && target) {
      const key = t.getAttribute("data-ln-toggle-vis");
      if (!key) return;
      const lv = getLineView(st, target.line);
      const cur = new Set(getEffectiveVisibleKeys(st, target));
      if (t.checked) cur.add(key);
      else cur.delete(key);
      lv.preset = "custom";
      lv.activeSavedViewId = null;
      lv.visibleKeys = Array.from(cur);
      saveLauncherViewState(st.view);
      syncPreflightVisibility(st, target);
      if (handlers.saveViewServer) {
        handlers.saveViewServer({ line: target.line, preset: "custom", visible_keys: lv.visibleKeys, active_view_id: null });
      }
      handlers.rerender();
      return;
    }

    if (t.id === "chk-ln-allow-warn") {
      st.allowWarnings = Boolean(t.checked);
      handlers.rerender();
      return;
    }

    if (t.id === "chk-ln-stop-confirm" && st.stopModal) {
      st.stopModal.confirmChecked = Boolean(t.checked);
      handlers.rerender();
      return;
    }

    if (t.id === "chk-ln-main-ack" && st.mainAckModal) {
      st.mainAckModal.confirmChecked = Boolean(t.checked);
      handlers.rerender();
      return;
    }
  });

  container.addEventListener("input", (e) => {
    if (!container.querySelector(".ln-page")) return;
    const ctx = getCtx();
    if (!ctx) return;
    const { st, handlers } = ctx;
    const t = e.target;
    if (!(t instanceof Element)) return;

    if (t.id === "ln-auth-token-input") {
      st.auth.tokenInput = t.value;
      return;
    }
    if (t.id === "ln-tpl-save-name") {
      st.templateSaveName = t.value;
      return;
    }
    if (t.id === "ln-tpl-save-desc") {
      st.templateSaveDesc = t.value;
      return;
    }
    if (t.id === "ln-drawer-search") {
      st.drawerSearch = t.value;
      handlers.rerender();
      const again = container.querySelector("#ln-drawer-search");
      if (again) {
        again.focus();
        again.setSelectionRange(again.value.length, again.value.length);
      }
      return;
    }
    if (t.id === "ln-save-view-name") {
      st.drawerSaveName = t.value;
      return;
    }
    if (t.id === "ln-note-textarea" && st.noteModal) {
      st.noteModal.text = t.value;
      return;
    }
    if (t.id === "ln-stop-reason" && st.stopModal) {
      st.stopModal.reason = t.value;
      return;
    }
    if (t.id === "ln-main-ack-input" && st.mainAckModal) {
      st.mainAckModal.typedText = t.value;
      handlers.rerender();
      const again = container.querySelector("#ln-main-ack-input");
      if (again) {
        again.focus();
        again.setSelectionRange(again.value.length, again.value.length);
      }
      return;
    }
    // P2-7: Increment formSeq on live `input` events (before blur) so in-flight preflights never race with unblurred edits!
    if (t.matches("[data-ln-input]")) {
      const inpKey = t.getAttribute("data-ln-input");
      const inpType = t.getAttribute("data-ln-type");
      if (inpKey && inpType !== "boolean" && inpType !== "select") {
        st.formSeq = (st.formSeq || 0) + 1;
        st.preflight = null;
        st.preflightError = null;
      }
      return;
    }
  });
}

export function renderLauncher(container, st, handlers, nowEpoch) {
  container.__lnCtx = { st, handlers };
  bindDelegatedLauncherEvents(container);

  if (!st.catalog) {
    handlers.applyHtml(container, `<div class="loading-box">正在探测 Kaggle / Darvin 实盘启动目录与显卡状态…</div>`);
    return;
  }

  const target = ensureLauncherSelection(st);
  const targets = (st.catalog.targets || []).filter((t) => t.line === st.line);
  const supported = getSupportedSchema(st, target);
  const formSupported = supported.filter((p) => !STARTPOINT_PANEL_KEYS.has(p.key));
  const groups = st.catalog.param_groups || [];
  const lineView = getLineView(st, target ? target.line : st.line);
  const visKeys = getEffectiveVisibleKeys(st, target);
  const formVisSet = new Set(visKeys.filter((k) => !STARTPOINT_PANEL_KEYS.has(k)));
  const hiddenParams = formSupported.filter((p) => !formVisSet.has(p.key));
  const hiddenOverriddenCount = hiddenParams.filter((p) => isParamOverridden(st, target, p)).length;
  const totalOverriddenCount = supported.filter((p) => isParamOverridden(st, target, p)).length;
  const linesMeta = st.catalog.lines || [];

  const html = `
    <div class="ln-page">
      <section class="plate ln-hero">
        <div class="ln-hero-top">
          <div>
            <h1 class="ln-title">实盘可视化启动与控制台</h1>
            <div class="ln-sub mono">Kaggle + Darvin 双线受控发车 · 全程 <code>shell=False</code> · <code>systemd-run --user</code> 托管 · 主号 <code>zhitaoz</code> 锁定隔离</div>
          </div>
          <div class="ln-line-tabs mono">
            ${linesMeta
              .map((l) => {
                if (!l.enabled) {
                  return `<span class="ln-line-btn is-disabled" title="${escapeHtml(l.note || "预留")}">${escapeHtml(l.label)} <small>预留</small></span>`;
                }
                return `<button type="button" class="ln-line-btn ${st.line === l.id ? "is-active" : ""}" data-ln-line="${escapeHtml(l.id)}">${escapeHtml(l.label)}</button>`;
              })
              .join("")}
          </div>
        </div>
        ${renderAuthBar(st.auth)}
        ${renderAlertsStrip(st.alertsData, nowEpoch)}
        ${renderServiceStrip(st.catalog.services, st.piUltraStatus)}
        ${
          st.toast
            ? `<div class="ln-toast is-${escapeHtml(st.toast.kind || "ok")} mono">
                <span>${escapeHtml(st.toast.text)}</span>
                <button type="button" class="ln-link-btn" id="btn-ln-toast-close">✕</button>
              </div>`
            : ""
        }
      </section>

      <section class="plate ln-target-bar">
        <div class="ln-panel-head">
          <h3 class="ln-panel-title">选择实盘目标 (${st.line === "kaggle" ? "Kaggle 活跃赛题" : "Darvin 实盘榜单"})</h3>
          <span class="ln-sub mono">${escapeHtml(String(targets.length))} 个服务端自动发现白名单目标</span>
        </div>
        <div class="ln-target-grid">
          ${targets
            .map((t) => {
              const active = target && t.id === target.id;
              return `
                <button type="button" class="ln-target-card ${active ? "is-active" : ""}" data-ln-target="${escapeHtml(t.id)}">
                  <div class="ln-tc-name">${escapeHtml(t.line === "kaggle" ? shortComp(t.slug) : t.name)}</div>
                  <div class="ln-tc-slug mono">${escapeHtml(t.slug)}</div>
                  <div class="ln-tc-meta mono">
                    ${t.metric ? `<span>${escapeHtml(t.metric)}</span>` : ""}
                    ${t.test_account ? `<span>小号:${escapeHtml(t.test_account)}</span>` : ""}
                    ${t.online_submit_enabled === false ? `<span>离线0线上提</span>` : ""}
                  </div>
                </button>`;
            })
            .join("")}
        </div>
      </section>

      ${target ? renderGpuPicker(st, target) : ""}
      ${target ? renderStartpointPanel(st, target) : ""}

      ${
        target
          ? `
        <section class="plate ln-form-panel">
          <div class="ln-tpl-bar mono">
            <div class="ln-tpl-list">
              <span class="ln-lbl-sm">命名发车模板 (GPU16 服务端同步 · Bot 可复用)：</span>
              ${
                (st.templates || []).length
                  ? (st.templates || [])
                      .map(
                        (tpl) => `
                      <span class="ln-sv-chip ${st.selectedTemplateId === tpl.id ? "is-active" : ""} ${tpl.includes_main_account ? "is-main-tpl" : ""}">
                        <button type="button" data-ln-load-tpl="${escapeHtml(tpl.id)}" title="${escapeHtml(tpl.description || tpl.target_id)}">
                          ${escapeHtml(tpl.name)}${tpl.includes_main_account ? " [主号]" : ""}
                        </button>
                        <button type="button" class="ln-sv-del" data-ln-del-tpl="${escapeHtml(tpl.id)}" title="删除模板">×</button>
                      </span>`
                      )
                      .join("")
                  : `<span class="t-dim">暂无已保存模板</span>`
              }
            </div>
            <div class="ln-tpl-save">
              <input type="text" id="ln-tpl-save-name" class="ln-input mono" placeholder="模板名（如 quantum-greenfield-6h）" value="${escapeHtml(st.templateSaveName || "")}" />
              <input type="text" id="ln-tpl-save-desc" class="ln-input mono" placeholder="可选备注" value="${escapeHtml(st.templateSaveDesc || "")}" />
              <button type="button" class="ln-btn" id="btn-ln-save-tpl">保存为模板</button>
            </div>
          </div>

          <div class="ln-toolbar">
            <div class="ln-mode-switch mono" role="group" aria-label="参数配置模式">
              <button type="button" class="ln-mode-btn ${st.mode === "default" ? "is-active" : ""}" data-ln-mode="default">
                默认模式（推荐安全预设）
              </button>
              <button type="button" class="ln-mode-btn ${st.mode === "manual" ? "is-active" : ""}" data-ln-mode="manual">
                手动选择模式
              </button>
            </div>

            <div class="ln-toolbar-right mono">
              <button type="button" class="ln-btn is-accent" id="btn-ln-open-drawer">
                选择展示参数 (已显示 ${escapeHtml(String(formVisSet.size))} / 共 ${escapeHtml(String(formSupported.length))})
              </button>
              <div class="ln-quick-presets">
                <button type="button" class="ln-mini-btn ${lineView.preset === "essential" ? "is-active" : ""}" data-ln-preset="essential">精简</button>
                <button type="button" class="ln-mini-btn ${lineView.preset === "standard" ? "is-active" : ""}" data-ln-preset="standard">标准</button>
                <button type="button" class="ln-mini-btn ${lineView.preset === "all" ? "is-active" : ""}" data-ln-preset="all">全部</button>
              </div>
              ${
                totalOverriddenCount > 0
                  ? `<button type="button" class="ln-btn" id="btn-ln-reset-all">恢复全部默认 (${escapeHtml(String(totalOverriddenCount))})</button>`
                  : ""
              }
            </div>
          </div>

          <div class="ln-groups-wrap">
            ${
              formVisSet.size === 0
                ? `<div class="ln-empty mono">当前表单展示参数已清空（0/${escapeHtml(String(formSupported.length))}），可在下方展开隐藏摘要或点击「选择展示参数」重新勾选。</div>`
                : groups
                    .map((g) => {
                      const gFields = formSupported.filter((p) => p.group === g.id && formVisSet.has(p.key));
                      if (!gFields.length) return "";
                      return `
                        <div class="ln-group-block">
                          <div class="ln-group-head">
                            <h4 class="ln-group-title">${escapeHtml(g.label)}</h4>
                            <span class="mono t-dim">${escapeHtml(String(gFields.length))} 项显示中</span>
                          </div>
                          <div class="ln-fields-grid">
                            ${gFields.map((p) => renderParamField(st, target, p)).join("")}
                          </div>
                        </div>`;
                    })
                    .join("")
            }
          </div>

          <div class="ln-hidden-bar">
            <button type="button" class="ln-hidden-toggle mono" id="btn-ln-toggle-hidden" aria-expanded="${st.hiddenSummaryOpen ? "true" : "false"}">
              <span>隐藏但生效的参数摘要：共 ${escapeHtml(String(hiddenParams.length))} 项${hiddenOverriddenCount > 0 ? `（含 ${escapeHtml(String(hiddenOverriddenCount))} 项已手动覆盖！）` : "（均按安全默认值生效）"}</span>
              <span>${st.hiddenSummaryOpen ? "▲ 收起" : "▼ 展开核对"}</span>
            </button>
            ${
              st.hiddenSummaryOpen && hiddenParams.length
                ? `<div class="ln-hidden-chips mono">
                    ${hiddenParams
                      .map((p) => {
                        const eff = getEffectiveValue(st, target, p);
                        const ov = isParamOverridden(st, target, p);
                        return `<span class="ln-hchip ${ov ? "is-override" : ""}"><strong>${escapeHtml(p.label)}</strong>: ${escapeHtml(fmtParamVal(st, eff, p, target))}</span>`;
                      })
                      .join("")}
                  </div>`
                : ""
            }
          </div>

          <div class="ln-form-actions">
            <span class="mono t-dim">发车前必经服务端白名单校验、生成短期 plan_id 并核对所有生效参数</span>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              ${
                st.preflightNotice
                  ? `<span id="ln-preflight-inline-status" class="ln-badge ${st.preflightNotice.kind === "crit" ? "is-crit" : st.preflightNotice.kind === "warn" ? "is-warn" : "is-ok"} mono">${escapeHtml(st.preflightNotice.text)}</span>`
                  : ""
              }
              <button type="button" class="ln-btn mono" id="btn-ln-inspect-bundle">查看资源包 &amp; Skills</button>
              <button type="button" class="ln-btn is-primary mono" id="btn-ln-preflight" ${st.preflightLoading ? "disabled" : ""}>
                ${st.preflightLoading ? "体检中…" : "发车体检与预览"}
              </button>
            </div>
          </div>
        </section>

        ${renderPreflightSection(st)}
      `
          : `<section class="plate ln-empty mono">当前分线暂未发现可启动目标。</section>`
      }

      ${renderConsoleSection(st, nowEpoch)}
    </div>
    ${renderParamDrawer(st, target)}
    ${renderActionModals(st)}
  `;

  handlers.applyHtml(container, html);
}
