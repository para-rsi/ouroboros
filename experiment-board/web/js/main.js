import { bindExperimentNavigation, refreshExperiments, restoreExperimentOrigin } from "./experiments.js?v=20261213-336-337";
import {
  clearOperatorToken,
  deleteLauncherTemplate,
  deleteLauncherView,
  generateOverviewRunningAiSummary,
  generateRunAiSummary,
  getBenchLedger,
  getCompare,
  getCompetitionSummary,
  getEvolution,
  getGen2Bundle,
  getGen2BundleFile,
  getGen2Notes,
  getHarvestJobs,
  getLauncherAlerts,
  getLauncherAuth,
  getLauncherBundle,
  getLauncherBundleFile,
  getLauncherCatalog,
  getLauncherContextResetStatus,
  getLauncherJobs,
  getMleBench,
  getOverview,
  getPhanthyQuota,
  getPiUltraStatus,
  getRunAiSummary,
  getRunDetail,
  getRunLogs,
  getRunResearchReport,
  markLauncherAlertsRead,
  postLauncherContextReset,
  postLauncherNote,
  postLauncherPreflight,
  postLauncherStart,
  postLauncherStop,
  saveLauncherTemplate,
  saveLauncherView,
  setOperatorToken,
  submitHarvest,
  verifyLauncherAuth,
} from "./api.js?v=20261213-336-337";
import { patchStrategySelection, renderCompare, renderQuota, renderStrategy } from "./compare.js?v=20261213-336-337";
import { renderDetail, renderLogBox } from "./detail.js?v=20261213-336-337";
import { renderEvolution } from "./evolution.js?v=20261213-336-337";
import {
  buildUnifiedPool,
  loadFocusState,
  renderFocusDrawer,
  resolveActiveFocus,
  saveFocusState,
} from "./focus.js?v=20261213-336-337";
import {
  classifyPhanthyQuota,
  classifyPiUltraStatus,
  computeOverviewRunningCount,
  escapeHtml,
  getCompRunningCount,
  isHarvestJobActive,
  shortComp,
} from "./format.js?v=20261213-336-337";
import { renderBundleDrawer, renderNotesDrawer } from "./gen2_ui.js?v=20261213-336-337";
import {
  applyLauncherPrefill,
  buildPreflightPayload,
  createInitialLauncherState,
  ensureLauncherSelection,
  renderLauncher,
  syncServerViewsToState,
} from "./launcher.js?v=20261213-336-337";
import { renderMleBench } from "./mlebench.js?v=20261213-336-337";
import {
  patchOverviewSummaryContent,
  patchOverviewSummaryToggle,
  renderOverview,
} from "./overview.js?v=20261213-lonelypixel";

// Save the experiment view before the main hashchange handler replaces it.
bindExperimentNavigation();

const REFRESH_INTERVAL_SEC = 30;

const appEl = document.getElementById("app");
const liveDotEl = document.getElementById("live-dot");
const refreshStatusEl = document.getElementById("refresh-status");
const btnPause = document.getElementById("btn-pause");
const tabOverview = document.getElementById("tab-overview");
const tabStrategy = document.getElementById("tab-strategy");
const tabQuota = document.getElementById("tab-quota");
const tabCompare = document.getElementById("tab-compare");
const tabEvolution = document.getElementById("tab-evolution");
const tabMleBench = document.getElementById("tab-mlebench");
const tabLauncher = document.getElementById("tab-launcher");
const tabDetail = document.getElementById("tab-detail");
const btnRefresh = document.getElementById("btn-refresh");
const styleCtlEl = document.getElementById("style-ctl");
const modeToggleEl = document.getElementById("mode-toggle");
const fsCtlEl = document.getElementById("fs-ctl");
const skinBarWrapEl = document.getElementById("skin-bar-wrap");
const btnBsSkin = document.getElementById("btn-bs-skin");
const bsSkinLabelEl = document.getElementById("bs-skin-label");
const btnBsCta = document.getElementById("btn-bs-cta");
const bsScrollLineEl = document.getElementById("bs-scroll-line");
const supOverviewEl = document.getElementById("sup-overview");
const supQuotaEl = document.getElementById("sup-quota");
const navMoreWrapEl = document.getElementById("nav-more-wrap");
const btnNavMore = document.getElementById("btn-nav-more");
const navMoreMenuEl = document.getElementById("nav-more-menu");
const navMoreLabelEl = document.getElementById("nav-more-label");
const supNavMoreEl = document.getElementById("sup-nav-more");
const btnFocusTrigger = document.getElementById("btn-focus-trigger");
const focusTriggerLabelEl = document.getElementById("focus-trigger-label");
const focusDrawerRootEl = document.getElementById("focus-drawer-root");
const notesDrawerRootEl = document.getElementById("notes-drawer-root");
const bundleDrawerRootEl = document.getElementById("bundle-drawer-root");
const lineCtlEl = document.getElementById("line-ctl");
const phanthyQuotaPillEl = document.getElementById("phanthy-quota-pill");
const phanthyQuotaLblEl = document.getElementById("phanthy-quota-lbl");
const phanthyQuotaValEl = document.getElementById("phanthy-quota-val");
const phanthyQuotaDetailEl = document.getElementById("phanthy-quota-detail");
const piUltraPillEl = document.getElementById("pi-ultra-pill");
const piUltraLblEl = document.getElementById("pi-ultra-lbl");
const piUltraValEl = document.getElementById("pi-ultra-val");
const piUltraDetailEl = document.getElementById("pi-ultra-detail");

function fmtCreditsShort(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return "—";
  if (n >= 1000000) {
    const m = n / 1000000;
    const s = Number.isInteger(m) ? String(m) : m.toFixed(2).replace(/\.?0+$/, "");
    return `${s}M`;
  }
  if (n >= 1000) {
    const k = n / 1000;
    const s = n % 1000 === 0 ? String(Math.round(k)) : k.toFixed(1).replace(/\.0$/, "");
    return `${s}k`;
  }
  return String(Math.round(n));
}

export function renderPhanthyQuotaPill(snap) {
  if (!phanthyQuotaPillEl || !phanthyQuotaValEl) return;
  phanthyQuotaPillEl.classList.remove("is-warn", "is-crit", "is-offline");
  const q = classifyPhanthyQuota(snap);
  const isMonthly = q.isMonthly;
  const isDaily = q.isDaily;
  const poolLbl = isMonthly ? "8789 月池" : (isDaily ? "8789 日池" : "8789 积分池");
  const scopeLbl = isMonthly ? "月池合计" : (isDaily ? "日池合计" : "积分合计");
  const resetLbl = isMonthly ? "月底重置" : (isDaily ? "次日重置" : "周期重置");

  if (q.state === "error") {
    phanthyQuotaPillEl.classList.add("is-offline");
    if (phanthyQuotaLblEl) phanthyQuotaLblEl.textContent = "8789 积分池";
    phanthyQuotaValEl.textContent = "离线 / 不可达";
    if (phanthyQuotaDetailEl) phanthyQuotaDetailEl.textContent = "";
    phanthyQuotaPillEl.title = `个人 PhanthyCode (8789) 配额不可达${q.error ? ` (${q.error})` : ""}；双池模式将自动回退至备池。`;
    return;
  }
  if (q.state === "unknown") {
    phanthyQuotaPillEl.classList.add("is-warn");
    if (phanthyQuotaLblEl) phanthyQuotaLblEl.textContent = poolLbl;
    phanthyQuotaValEl.textContent = "额度未知";
    if (phanthyQuotaDetailEl) phanthyQuotaDetailEl.textContent = "";
    phanthyQuotaPillEl.title = `个人 PhanthyCode (8789) 额度未知（载荷缺有效数值${q.error ? `: ${q.error}` : ""}）；不可当作可用额度，双池模式将保守回退至备池。`;
    return;
  }

  if (phanthyQuotaLblEl) phanthyQuotaLblEl.textContent = poolLbl;

  const rem = q.remaining;
  const lim = q.limit !== null ? q.limit : 0;
  const util = q.utilizationPct !== null ? q.utilizationPct.toFixed(1) : "—";
  const reserve = q.reserve;
  const warnBuf = isMonthly ? Math.max(4000, Math.round(reserve * 0.25)) : 4000;
  const cd = (snap && snap.cloud_desktop) || {};
  const nc = (snap && snap.non_cloud) || {};
  if (rem <= reserve) {
    phanthyQuotaPillEl.classList.add("is-crit");
  } else if (rem <= reserve + warnBuf) {
    phanthyQuotaPillEl.classList.add("is-warn");
  }
  const limTxt = lim > 0 ? fmtCreditsShort(lim) : "—";
  phanthyQuotaValEl.textContent = `剩 ${fmtCreditsShort(rem)}/${limTxt} (${util}% 已用)`;
  if (phanthyQuotaDetailEl) {
    const cdTxt = typeof cd.remaining === "number"
      ? `云桌面 ${fmtCreditsShort(cd.remaining)}${typeof cd.limit === "number" && cd.limit > 0 ? `/${fmtCreditsShort(cd.limit)}` : ""}`
      : "";
    const ncTxt = typeof nc.remaining === "number"
      ? `非云 ${fmtCreditsShort(nc.remaining)}${typeof nc.limit === "number" && nc.limit > 0 ? `/${fmtCreditsShort(nc.limit)}` : ""}`
      : "";
    phanthyQuotaDetailEl.textContent = [cdTxt, ncTxt].filter(Boolean).join(" · ");
  }
  const resetStr = snap && snap.resets_at ? ` · ${resetLbl} ${snap.resets_at}` : "";
  const dp = snap && snap.daily_pacing && typeof snap.daily_pacing === "object" ? snap.daily_pacing : null;
  let pacingLine = "";
  if (dp) {
    if (dp.in_sprint) {
      pacingLine = `月末冲刺期（剩 ${dp.days_left} 天 ≤ ${dp.sprint_days} 天）：单日软限速不限速（今日已耗 ${Number(dp.today_spent || 0).toLocaleString()} 分）`;
    } else if (dp.enabled && typeof dp.daily_soft_cap === "number") {
      pacingLine = `单日节奏（剩 ${dp.days_left} 天 · ${dp.multiplier}x）：今日已耗 ${Number(dp.today_spent || 0).toLocaleString()} / 软限 ${dp.daily_soft_cap.toLocaleString()} 分${dp.soft_capped ? "（已达软限，双池自动溢流备池）" : ""}`;
    }
  }
  const tipParts = [
    `个人 PhanthyCode (8789) ${scopeLbl}：剩 ${rem.toLocaleString()} / ${lim > 0 ? lim.toLocaleString() : "—"} 分（利用率 ${util}%）`,
    typeof cd.remaining === "number" ? `cloud_desktop：${cd.remaining.toLocaleString()} / ${typeof cd.limit === "number" ? cd.limit.toLocaleString() : "—"}` : "",
    typeof nc.remaining === "number" ? `non_cloud：${nc.remaining.toLocaleString()} / ${typeof nc.limit === "number" ? nc.limit.toLocaleString() : "—"}` : "",
    pacingLine,
    `默认留底线：${reserve.toLocaleString()} 分（跌破自动切备池${resetStr}）`,
  ].filter(Boolean);
  phanthyQuotaPillEl.title = tipParts.join("\n");
}

async function refreshPhanthyQuota(force = false) {
  if (!phanthyQuotaPillEl) return;
  try {
    const snap = await getPhanthyQuota(force);
    uiState.phanthyQuota = snap;
    renderPhanthyQuotaPill(snap);
  } catch {
    renderPhanthyQuotaPill({ available: false, error: "fetch_failed" });
  }
}

export function renderPiUltraPill(snap) {
  if (!piUltraPillEl || !piUltraValEl) return;
  piUltraPillEl.classList.remove("is-warn", "is-crit", "is-offline");
  const info = classifyPiUltraStatus(snap);
  if (info.level === "warn") piUltraPillEl.classList.add("is-warn");
  else if (info.level === "crit") piUltraPillEl.classList.add("is-crit");
  else if (info.level === "offline") piUltraPillEl.classList.add("is-offline");
  if (piUltraLblEl) piUltraLblEl.textContent = "Pi Ultra";
  piUltraValEl.textContent = info.shortText;
  if (piUltraDetailEl) piUltraDetailEl.textContent = info.detailText;
  piUltraPillEl.title = info.tooltip;
}

export function syncPiUltraSnapshot(snap, { rerenderLauncher = true } = {}) {
  uiState.piUltraStatus = snap && typeof snap === "object" ? snap : null;
  if (uiState.launcher) {
    uiState.launcher.piUltraStatus = uiState.piUltraStatus;
  }
  renderPiUltraPill(uiState.piUltraStatus);
  if (rerenderLauncher && parseRoute().view === "launcher" && uiState.launcher && uiState.launcher.catalog) {
    const st = uiState.launcher;
    const modalOpen = Boolean(st.drawerOpen || st.noteModal || st.stopModal || st.mainAckModal || st.contextResetModal);
    if (!modalOpen) {
      renderLauncherFromCache();
    } else if (uiState.piUltraStatus && typeof appEl?.querySelector === "function") {
      const pill = appEl.querySelector('.ln-svc-pill[data-svc="pi-ultra"]');
      if (pill) {
        const piInfo = classifyPiUltraStatus(uiState.piUltraStatus);
        pill.className = `ln-svc-pill ${piInfo.level === "ok" ? "is-ok" : piInfo.level === "crit" ? "is-crit" : "is-warn"}`;
        pill.title = piInfo.tooltip;
        const strong = pill.querySelector("strong");
        if (strong) strong.textContent = piInfo.shortText;
      }
    }
  }
}

function mergeCatalogPiUltraSnapshot(cat) {
  const catSnap = cat && cat.services && typeof cat.services.pi_ultra === "object" ? cat.services.pi_ultra : null;
  if (!catSnap) return;
  const cur = uiState.piUltraStatus;
  const curTs = cur && typeof cur.fetched_at === "number" ? cur.fetched_at : -1;
  const catTs = typeof catSnap.fetched_at === "number" ? catSnap.fetched_at : 0;
  if (!cur || catTs >= curTs) {
    syncPiUltraSnapshot(catSnap, { rerenderLauncher: false });
  }
}

async function refreshPiUltraStatus(force = false) {
  if (!piUltraPillEl) return;
  try {
    const snap = await getPiUltraStatus(force);
    syncPiUltraSnapshot(snap, { rerenderLauncher: true });
  } catch {
    renderPiUltraPill(null);
  }
}
const LINE_IDS = new Set(["all", "kaggle", "darvin", "research"]);
const LINE_STORAGE_KEY = "rsi-board-line-v1";

function loadActiveLine() {
  try {
    const raw = (localStorage.getItem(LINE_STORAGE_KEY) || "").trim().toLowerCase();
    return LINE_IDS.has(raw) ? raw : "all";
  } catch {
    return "all";
  }
}

const STYLE_IDS = new Set([
  "lonelypixel",
  "louielouie",
  "basement",
  "paper",
  "term",
  "riso",
  "glass",
  "swiss",
  "blueprint",
  "jp",
  "data",
  "hmi",
  "receipt",
  "ardor",
]);
const STYLE_LABELS = {
  lonelypixel: "瓷白",
  louielouie: "白墙",
  basement: "方阵",
  paper: "报纸",
  term: "终端",
  riso: "孔版",
  glass: "玻璃",
  swiss: "瑞士",
  blueprint: "蓝图",
  jp: "日式",
  data: "数新",
  hmi: "仪表",
  receipt: "小票",
  ardor: "Ardor",
};
const STYLE_STORAGE_VER_KEY = "rsi-board-style-v";
const STYLE_STORAGE_VER = "4";
const STYLE_MANUAL_KEY = "rsi-board-style-manual";
const LP_MODE_KEY = "rsi-board-lp-mode";
const LEGACY_STYLE_MAP = {
  "lonelypixel-dark": "lonelypixel",
  light: "paper",
  "studio-light": "swiss",
  "editorial-paper": "paper",
  dark: "glass",
  "obsidian-dark": "glass",
  "emerald-matrix": "term",
  synthwave: "glass",
  "sunset-warm": "glass",
};
const FS_IDS = new Set(["s", "m", "l", "xl"]);
const EXCLUDED_STORAGE_KEY = "rsi-board-excluded-comps";

function loadExcludedComps() {
  try {
    const raw = localStorage.getItem(EXCLUDED_STORAGE_KEY);
    if (!raw) return new Set();
    const arr = JSON.parse(raw);
    if (Array.isArray(arr)) {
      return new Set(arr.filter((x) => typeof x === "string" && x.trim()));
    }
  } catch {
    // ignore storage errors
  }
  return new Set();
}

function saveExcludedComps(setObj) {
  try {
    localStorage.setItem(EXCLUDED_STORAGE_KEY, JSON.stringify(Array.from(setObj || [])));
  } catch {
    // ignore storage errors
  }
}

const uiState = {
  window: "7d",
  compFilter: "",
  statusFilter: "",
  search: "",
  activeView: "grouped",
  excludedComps: loadExcludedComps(),
  standingsGroup: "board",
  egguoOtherOpen: false,
  egguoStatus: "all",
  egguoType: "all",
  egguoSub: "all",
  egguoSearch: "",
  openSummarySlugs: new Set(),
  openActiveSummarySlugs: new Set(),
  expandedComps: new Set(),
  historyOpen: false,
  openCompareComps: null,
  compareWindow: "all",
  deliveryOnly: false,
  detailCandView: null,
  logSource: "events",
  detailQuestionOpen: false,
  openDecisionKeys: null,
  paused: false,
  lastRunId: null,
  lastRouteKey: "",
  lastOverview: null,
  lastStrategyOverview: null,
  lastDetail: null,
  lastCompare: null,
  strategySelectedSlug: null,
  strategySort: "urgency",
  strategyIncludeEgguo: false,
  strategyScope: "focus",
  quotaFilter: "all",
  quotaSort: "rem_asc",
  quotaIncludeEgguo: false,
  quotaScope: "board",
  openQuotaSlugs: new Set(),
  harvestPendingOpen: false,
  harvestOutsideOpen: false,
  harvestRecentOpen: false,
  gen2FinishedOpen: false,
  harvestModal: null,
  evolutionWindow: "all",
  lastEvolution: null,
  openEvolutionGens: new Set(),
  evolutionResearchComp: "",
  openResearchKey: null,
  researchCache: {},
  runAiSummaryCache: {},
  overviewRunningAiSummary: { loading: false, error: null, data: null, collapsed: false },
  lastMleBench: null,
  lastBenchLedger: null,
  benchSubView: "mlebench",
  mleBatchFilter: "",
  mleTaskFilter: "all",
  openMleTasks: new Set(),
  ledgerBenchmarkFilter: "",
  ledgerPurityFilter: "",
  ledgerCampaignFilter: "",
  ledgerSearch: "",
  ledgerRecordsLimit: 100,
  openLedgerCampaigns: new Set(),
  bsOverviewPane: "board",
  bsBoardMode: null,
  bsBoardSort: "default",
  bsOpenGpuHost: null,
  bsHeroRevealed: false,
  focus: loadFocusState(),
  focusDrawer: {
    open: false,
    search: "",
    sourceFilter: "all",
    saveNameDraft: "",
  },
  activeLine: loadActiveLine(),
  darvinOpenSlug: null,
  gen1EvoOpen: false,
  notesDrawer: {
    open: false,
    runId: null,
    loading: false,
    data: null,
    error: null,
  },
  bundleDrawer: {
    open: false,
    mode: null,
    runId: null,
    launcherParams: null,
    title: null,
    loading: false,
    data: null,
    error: null,
    activeSection: null,
    activePath: null,
    fileLoading: false,
    fileData: null,
    fileError: null,
    filter: "",
    reqSeq: 0,
  },
  launcher: createInitialLauncherState(),
};

let countdown = REFRESH_INTERVAL_SEC;
let loading = false;
let lastFetchAt = 0;
let lastUserInteractAt = 0;
let summaryPollTimer = null;
let harvestPollTimer = null;
let routeFetchSeq = 0;
let launcherCatalogSeq = 0;
let launcherJobsSeq = 0;
let launcherPreflightSeq = 0;

function stopSummaryPoll() {
  if (summaryPollTimer) {
    clearTimeout(summaryPollTimer);
    summaryPollTimer = null;
  }
}

function stopHarvestPoll() {
  if (harvestPollTimer) {
    clearTimeout(harvestPollTimer);
    harvestPollTimer = null;
  }
}

export function hasActiveHarvestJobs(jobsOverride = null) {
  const jobs = Array.isArray(jobsOverride) ? jobsOverride : (uiState.lastOverview && uiState.lastOverview.harvest_jobs) || [];
  return jobs.some((j) => isHarvestJobActive(j));
}

function scheduleHarvestPoll() {
  if (harvestPollTimer || !hasActiveHarvestJobs()) return;
  harvestPollTimer = setTimeout(async () => {
    harvestPollTimer = null;
    if (document.visibilityState === "hidden") return;
    if (!hasActiveHarvestJobs()) return;
    const prevActive = new Set(
      ((uiState.lastOverview && uiState.lastOverview.harvest_jobs) || [])
        .filter((j) => isHarvestJobActive(j))
        .map((j) => j.job_id)
    );
    try {
      const res = await getHarvestJobs();
      if (res && Array.isArray(res.jobs) && uiState.lastOverview) {
        uiState.lastOverview.harvest_jobs = res.jobs;
        uiState.lastOverview.harvest_submit_enabled = Boolean(res.submit_enabled);
        const newlyScored = res.jobs.some((j) => prevActive.has(j.job_id) && j.phase === "scored");
        if (parseRoute().view === "overview" && !uiState.harvestModal) {
          renderOverviewFromCache();
        }
        if (newlyScored && !uiState.harvestModal) {
          refreshNow(false);
          return;
        }
      }
    } catch {
      // ignore transient poll errors
    }
    if (hasActiveHarvestJobs()) {
      scheduleHarvestPoll();
    }
  }, 6000);
}

function getGeneratingOpenSlugs() {
  const src = parseRoute().view === "strategy" ? uiState.lastStrategyOverview || uiState.lastOverview : uiState.lastOverview;
  const summaries = (src && src.summaries) || {};
  const watched = new Set([...uiState.openSummarySlugs, ...uiState.openActiveSummarySlugs]);
  if (parseRoute().view === "strategy" && uiState.strategySelectedSlug) {
    watched.add(uiState.strategySelectedSlug);
  }
  const out = [];
  for (const slug of watched) {
    const s = summaries[slug];
    if (s && s.generating) out.push(slug);
  }
  return out;
}

function scheduleSummaryPoll() {
  if (summaryPollTimer) return;
  const targets = getGeneratingOpenSlugs();
  if (!targets.length) return;
  summaryPollTimer = setTimeout(async () => {
    summaryPollTimer = null;
    if (document.visibilityState === "hidden") return;
    const still = getGeneratingOpenSlugs();
    if (!still.length) return;
    let changed = false;
    for (const slug of still) {
      try {
        const res = await getCompetitionSummary(slug, false);
        if (res) {
          if (uiState.lastOverview) {
            uiState.lastOverview.summaries = uiState.lastOverview.summaries || {};
            uiState.lastOverview.summaries[slug] = res;
          }
          if (uiState.lastStrategyOverview) {
            uiState.lastStrategyOverview.summaries = uiState.lastStrategyOverview.summaries || {};
            uiState.lastStrategyOverview.summaries[slug] = res;
          }
          changed = true;
        }
      } catch {
        // ignore transient poll error; next overview refresh will sync
      }
    }
    const curView = parseRoute().view;
    if (changed && curView === "overview") {
      renderOverviewFromCache();
    } else if (changed && curView === "strategy") {
      renderStrategyFromCache();
    }
    if (getGeneratingOpenSlugs().length) {
      scheduleSummaryPoll();
    }
  }, 3000);
}

async function triggerCompetitionSummary(slug, force) {
  const targetData = uiState.lastOverview || uiState.lastStrategyOverview;
  if (!slug || !targetData) return;
  const syncSummary = (obj) => {
    if (uiState.lastOverview) {
      uiState.lastOverview.summaries = uiState.lastOverview.summaries || {};
      uiState.lastOverview.summaries[slug] = obj;
    }
    if (uiState.lastStrategyOverview) {
      uiState.lastStrategyOverview.summaries = uiState.lastStrategyOverview.summaries || {};
      uiState.lastStrategyOverview.summaries[slug] = obj;
    }
  };
  const rerenderCurrent = () => {
    const v = parseRoute().view;
    if (v === "strategy") {
      if (
        !uiState.lastStrategyHandlers ||
        !patchStrategySelection(appEl, uiState.lastStrategyOverview || uiState.lastOverview, uiState, uiState.lastStrategyHandlers, slug)
      ) {
        renderStrategyFromCache();
      }
    } else if (v === "overview") {
      if (
        !uiState.lastOverviewHandlers ||
        !patchOverviewSummaryContent(appEl, uiState.lastOverview, slug, uiState.lastOverviewHandlers)
      ) {
        renderOverviewFromCache();
      }
    }
  };
  const prev = (targetData.summaries && targetData.summaries[slug]) || { competition: slug, ready: false };
  syncSummary({ ...prev, generating: true, last_error: null });
  rerenderCurrent();
  try {
    const res = await getCompetitionSummary(slug, force);
    if (res) {
      syncSummary(res);
      rerenderCurrent();
      if (res.generating) scheduleSummaryPoll();
    }
  } catch {
    syncSummary({ ...prev, generating: false, last_error: "request_failed" });
    rerenderCurrent();
  }
}

function updateScrollProgress() {
  if (!bsScrollLineEl) return;
  const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
  bsScrollLineEl.style.transform = `scaleX(${ratio.toFixed(4)})`;
}

window.addEventListener(
  "scroll",
  () => {
    lastUserInteractAt = Date.now();
    updateScrollProgress();
  },
  { passive: true }
);
window.addEventListener(
  "pointerdown",
  () => {
    lastUserInteractAt = Date.now();
  },
  { passive: true }
);
window.addEventListener(
  "keydown",
  () => {
    lastUserInteractAt = Date.now();
  },
  { passive: true }
);

let lastGridCols = window.innerWidth <= 560 ? 1 : window.innerWidth <= 960 ? 2 : 3;
window.addEventListener(
  "resize",
  () => {
    updateScrollProgress();
    const cols = window.innerWidth <= 560 ? 1 : window.innerWidth <= 960 ? 2 : 3;
    if (cols !== lastGridCols) {
      lastGridCols = cols;
      const curTh = document.documentElement.getAttribute("data-theme") || "lonelypixel";
      if (
        (curTh === "basement" || curTh === "louielouie" || curTh === "lonelypixel") &&
        parseRoute().view === "overview" &&
        uiState.lastOverview &&
        uiState.openSummarySlugs.size > 0
      ) {
        renderOverviewFromCache();
      }
    }
  },
  { passive: true }
);

function isUserReadingBusy() {
  if (uiState.harvestModal) return true;
  if (uiState.focusDrawer && uiState.focusDrawer.open) return true;
  if (uiState.notesDrawer && uiState.notesDrawer.open) return true;
  if (uiState.bundleDrawer && uiState.bundleDrawer.open) return true;
  if (Date.now() - lastUserInteractAt < 3000) return true;
  try {
    const sel = window.getSelection && window.getSelection();
    if (sel && String(sel).trim().length > 0) return true;
  } catch {
    // ignore
  }
  const activeEl = document.activeElement;
  if (activeEl && (activeEl.tagName === "INPUT" || activeEl.tagName === "SELECT")) {
    return true;
  }
  return false;
}

function applyHtml(container, nextHtml) {
  if (container.__lastHtml === nextHtml) return false;
  const winY = window.scrollY;
  const savedScrolls = new Map();
  container.querySelectorAll("[data-scroll-key]").forEach((el) => {
    const key = el.getAttribute("data-scroll-key");
    if (key) {
      savedScrolls.set(key, {
        top: el.scrollTop,
        left: el.scrollLeft,
        atBottom: el.scrollHeight - el.scrollTop - el.clientHeight <= 24,
      });
    }
  });

  const prevHeight = container.offsetHeight;
  if (prevHeight > 0) container.style.minHeight = `${prevHeight}px`;

  container.innerHTML = nextHtml;
  container.__lastHtml = nextHtml;

  savedScrolls.forEach((pos, key) => {
    const el = container.querySelector(`[data-scroll-key="${key}"]`);
    if (el) {
      el.scrollTop = pos.top;
      el.scrollLeft = pos.left;
      el.__wasAtBottom = pos.atBottom;
    }
  });

  if (Math.abs(window.scrollY - winY) > 1) {
    window.scrollTo(0, winY);
  }
  container.style.minHeight = "";
  return true;
}

function normalizeStyle(raw) {
  if (!raw) return "";
  const k = String(raw).trim().toLowerCase();
  if (STYLE_IDS.has(k)) return k;
  return LEGACY_STYLE_MAP[k] || "";
}

function normalizeLpMode(raw) {
  return String(raw || "").trim().toLowerCase() === "dark" ? "dark" : "light";
}

function getQueryLpMode() {
  try {
    const params = new URLSearchParams(window.location.search || "");
    const rawStyle = String(params.get("style") || params.get("theme") || "").trim().toLowerCase();
    const rawMode = String(params.get("mode") || "").trim().toLowerCase();
    if (rawStyle === "lonelypixel-dark" || rawMode === "dark") return "dark";
    if (rawMode === "light") return "light";
    return "";
  } catch {
    return "";
  }
}

function getQueryStyle() {
  try {
    const params = new URLSearchParams(window.location.search || "");
    return normalizeStyle(params.get("style") || params.get("theme"));
  } catch {
    return "";
  }
}

function getQueryFs() {
  try {
    const params = new URLSearchParams(window.location.search || "");
    const fs = (params.get("fs") || "").trim().toLowerCase();
    return FS_IDS.has(fs) ? fs : "";
  } catch {
    return "";
  }
}

function detectHostDark() {
  try {
    const probe = document.createElement("span");
    probe.style.cssText = "position:absolute;visibility:hidden;color:var(--background, transparent)";
    document.documentElement.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    if (c && c !== "rgba(0, 0, 0, 0)" && c !== "transparent") {
      const cvs = document.createElement("canvas");
      cvs.width = 1;
      cvs.height = 1;
      const ctx = cvs.getContext("2d");
      if (ctx) {
        ctx.fillStyle = c;
        ctx.fillRect(0, 0, 1, 1);
        const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
        if (a > 0) {
          return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 < 0.5;
        }
      }
    }
  } catch {
    // ignore
  }
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}

function closeSkinPopover() {
  if (skinBarWrapEl) skinBarWrapEl.classList.remove("is-open");
  if (btnBsSkin) btnBsSkin.setAttribute("aria-expanded", "false");
}

function closeNavMoreMenu() {
  if (navMoreMenuEl) navMoreMenuEl.classList.remove("open");
  if (btnNavMore) btnNavMore.setAttribute("aria-expanded", "false");
}

function toggleNavMoreMenu() {
  if (!navMoreMenuEl || !btnNavMore) return;
  const next = !navMoreMenuEl.classList.contains("open");
  if (next) closeSkinPopover();
  navMoreMenuEl.classList.toggle("open", next);
  btnNavMore.setAttribute("aria-expanded", String(next));
}

function toggleSkinPopover() {
  if (!skinBarWrapEl || !btnBsSkin) return;
  const next = !skinBarWrapEl.classList.contains("is-open");
  if (next) closeNavMoreMenu();
  skinBarWrapEl.classList.toggle("is-open", next);
  btnBsSkin.setAttribute("aria-expanded", String(next));
}

let bsCtaAction = null;

function getOverviewSourceData() {
  return uiState.lastOverview || uiState.lastStrategyOverview || null;
}

function getFocusContext(data = null) {
  const src = data || getOverviewSourceData();
  const pool = buildUnifiedPool(src || {}, src && src.generated_at);
  const activeFocus = resolveActiveFocus(uiState.focus, pool);
  return { pool, activeFocus };
}

function rerenderActiveViewForFocus() {
  const route = parseRoute();
  const src = getOverviewSourceData();
  if (route.view === "overview" && uiState.lastOverview) {
    if (uiState.focusDrawer.open) syncFocusDrawer(uiState.lastOverview);
    renderOverviewFromCache();
  } else if (route.view === "strategy" && (uiState.lastStrategyOverview || uiState.lastOverview)) {
    if (src) updateBasementChrome(src);
    renderStrategyFromCache();
  } else {
    if (src) updateBasementChrome(src);
    else syncFocusDrawer();
  }
}

function selectFocusPreset(presetId) {
  uiState.focus.mode = "preset";
  uiState.focus.presetId = presetId || "board";
  uiState.focus.activeSavedId = null;
  uiState.standingsGroup = "board";
  uiState.excludedComps.clear();
  saveExcludedComps(uiState.excludedComps);
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function selectFocusSaved(savedId) {
  const exists = (uiState.focus.savedGroups || []).some((g) => g.id === savedId);
  if (!exists) return;
  uiState.focus.mode = "saved";
  uiState.focus.activeSavedId = savedId;
  uiState.standingsGroup = "board";
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function deleteFocusSaved(savedId) {
  uiState.focus.savedGroups = (uiState.focus.savedGroups || []).filter((g) => g.id !== savedId);
  if (uiState.focus.mode === "saved" && uiState.focus.activeSavedId === savedId) {
    uiState.focus.mode = "preset";
    uiState.focus.presetId = "board";
    uiState.focus.activeSavedId = null;
  }
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function saveFocusGroup(name) {
  const trimmed = String(name || "").trim().slice(0, 24);
  if (!trimmed) return;
  const { activeFocus } = getFocusContext();
  const slugs = Array.from(activeFocus.slugSet);
  if (!slugs.length) return;
  const existing = (uiState.focus.savedGroups || []).find((g) => g.name === trimmed);
  let targetId;
  if (existing) {
    existing.slugs = slugs;
    targetId = existing.id;
  } else {
    targetId = `fg_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    uiState.focus.savedGroups = [...(uiState.focus.savedGroups || []), { id: targetId, name: trimmed, slugs }];
  }
  uiState.focus.mode = "saved";
  uiState.focus.activeSavedId = targetId;
  uiState.standingsGroup = "board";
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function toggleFocusSlug(slug) {
  if (!slug) return;
  const { activeFocus } = getFocusContext();
  const nextSet = new Set(activeFocus.slugSet);
  if (nextSet.has(slug)) nextSet.delete(slug);
  else nextSet.add(slug);
  uiState.focus.mode = "custom";
  uiState.focus.customSlugs = Array.from(nextSet);
  uiState.focus.activeSavedId = null;
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function selectFocusMany(slugs) {
  const { activeFocus } = getFocusContext();
  const nextSet = new Set(activeFocus.slugSet);
  for (const s of slugs || []) {
    if (s) nextSet.add(s);
  }
  uiState.focus.mode = "custom";
  uiState.focus.customSlugs = Array.from(nextSet);
  uiState.focus.activeSavedId = null;
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function unselectFocusMany(slugs) {
  const { activeFocus } = getFocusContext();
  const nextSet = new Set(activeFocus.slugSet);
  for (const s of slugs || []) {
    if (s) nextSet.delete(s);
  }
  uiState.focus.mode = "custom";
  uiState.focus.customSlugs = Array.from(nextSet);
  uiState.focus.activeSavedId = null;
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function clearFocusAll() {
  uiState.focus.mode = "custom";
  uiState.focus.customSlugs = [];
  uiState.focus.activeSavedId = null;
  saveFocusState(uiState.focus);
  rerenderActiveViewForFocus();
}

function openFocusDrawer() {
  closeSkinPopover();
  uiState.focusDrawer.open = true;
  if (btnFocusTrigger) btnFocusTrigger.setAttribute("aria-expanded", "true");
  syncFocusDrawer();
}

function applyActiveLineUi() {
  if (!lineCtlEl) return;
  lineCtlEl.querySelectorAll("button[data-line]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-line") === uiState.activeLine));
  });
}

function setActiveLine(line) {
  const next = LINE_IDS.has(line) ? line : "all";
  uiState.activeLine = next;
  uiState.bsOverviewPane = "board";
  try {
    localStorage.setItem(LINE_STORAGE_KEY, next);
  } catch {
    // ignore
  }
  applyActiveLineUi();
  if (parseRoute().view !== "overview") {
    window.location.hash = "#/";
  } else if (uiState.lastOverview) {
    renderOverviewFromCache();
  }
}

function syncNotesDrawer() {
  renderNotesDrawer(notesDrawerRootEl, uiState.notesDrawer, {
    close: closeNotesDrawer,
    refresh: () => {
      if (uiState.notesDrawer.runId) openGen2Notes(uiState.notesDrawer.runId);
    },
  });
}

function closeNotesDrawer() {
  if (!uiState.notesDrawer.open) return;
  uiState.notesDrawer.open = false;
  syncNotesDrawer();
}

function pickDefaultBundleFile(data) {
  const sections = Array.isArray(data && data.sections) ? data.sections : [];
  for (const catSet of [new Set(["research", "skills", "tree"]), null]) {
    for (const sec of sections) {
      if (catSet && !catSet.has(sec.category)) continue;
      const items = Array.isArray(sec.items) ? sec.items : [];
      const firstReadable = items.find((it) => it && it.kind === "file" && it.readable);
      if (firstReadable) {
        return { section: sec.id, path: firstReadable.rel_path };
      }
    }
  }
  return null;
}

function syncBundleDrawer() {
  renderBundleDrawer(bundleDrawerRootEl, uiState.bundleDrawer, {
    close: closeBundleDrawer,
    refresh: () => {
      const b = uiState.bundleDrawer;
      if (b.mode === "run" && b.runId) openGen2Bundle(b.runId);
      else if (b.mode === "launcher" && b.launcherParams) openLauncherBundle(b.launcherParams);
    },
    setFilter: (q) => {
      uiState.bundleDrawer.filter = String(q || "");
    },
    selectFile: (sec, relPath) => selectBundleFile(sec, relPath),
  });
}

function closeBundleDrawer() {
  if (!uiState.bundleDrawer.open) return;
  uiState.bundleDrawer.open = false;
  syncBundleDrawer();
}

async function selectBundleFile(section, relPath) {
  const b = uiState.bundleDrawer;
  if (!b.open || !section || !relPath) return;
  const reqSeq = b.reqSeq;
  b.activeSection = section;
  b.activePath = relPath;
  b.fileLoading = true;
  b.fileData = null;
  b.fileError = null;
  syncBundleDrawer();
  try {
    const payload =
      b.mode === "launcher"
        ? await getLauncherBundleFile({
            ...(b.launcherParams || {}),
            section,
            path: relPath,
          })
        : await getGen2BundleFile(b.runId, section, relPath);
    if (
      uiState.bundleDrawer.open &&
      uiState.bundleDrawer.reqSeq === reqSeq &&
      uiState.bundleDrawer.activeSection === section &&
      uiState.bundleDrawer.activePath === relPath
    ) {
      uiState.bundleDrawer.fileLoading = false;
      uiState.bundleDrawer.fileData = payload;
      uiState.bundleDrawer.fileError = null;
      syncBundleDrawer();
    }
  } catch (err) {
    if (
      uiState.bundleDrawer.open &&
      uiState.bundleDrawer.reqSeq === reqSeq &&
      uiState.bundleDrawer.activeSection === section &&
      uiState.bundleDrawer.activePath === relPath
    ) {
      uiState.bundleDrawer.fileLoading = false;
      uiState.bundleDrawer.fileData = null;
      uiState.bundleDrawer.fileError = (err && err.message) || String(err);
      syncBundleDrawer();
    }
  }
}

async function openGen2Bundle(runId) {
  if (!runId) return;
  closeSkinPopover();
  closeFocusDrawer();
  closeNotesDrawer();
  const nextSeq = (uiState.bundleDrawer.reqSeq || 0) + 1;
  uiState.bundleDrawer = {
    open: true,
    mode: "run",
    runId,
    launcherParams: null,
    title: runId,
    loading: true,
    data: null,
    error: null,
    activeSection: null,
    activePath: null,
    fileLoading: false,
    fileData: null,
    fileError: null,
    filter: "",
    reqSeq: nextSeq,
  };
  syncBundleDrawer();
  try {
    const payload = await getGen2Bundle(runId);
    if (uiState.bundleDrawer.open && uiState.bundleDrawer.reqSeq === nextSeq) {
      uiState.bundleDrawer.loading = false;
      uiState.bundleDrawer.data = payload;
      uiState.bundleDrawer.error = null;
      syncBundleDrawer();
      const defFile = pickDefaultBundleFile(payload);
      if (defFile) selectBundleFile(defFile.section, defFile.path);
    }
  } catch (err) {
    if (uiState.bundleDrawer.open && uiState.bundleDrawer.reqSeq === nextSeq) {
      uiState.bundleDrawer.loading = false;
      uiState.bundleDrawer.data = null;
      uiState.bundleDrawer.error = (err && err.message) || String(err);
      syncBundleDrawer();
    }
  }
}

async function openLauncherBundle(params) {
  if (!params || !params.target_id) return;
  closeSkinPopover();
  closeFocusDrawer();
  closeNotesDrawer();
  const nextSeq = (uiState.bundleDrawer.reqSeq || 0) + 1;
  uiState.bundleDrawer = {
    open: true,
    mode: "launcher",
    runId: null,
    launcherParams: { ...params },
    title: `${params.target_id} · 发车资源包预览`,
    loading: true,
    data: null,
    error: null,
    activeSection: null,
    activePath: null,
    fileLoading: false,
    fileData: null,
    fileError: null,
    filter: "",
    reqSeq: nextSeq,
  };
  syncBundleDrawer();
  try {
    const payload = await getLauncherBundle(params);
    if (uiState.bundleDrawer.open && uiState.bundleDrawer.reqSeq === nextSeq) {
      uiState.bundleDrawer.loading = false;
      uiState.bundleDrawer.data = payload;
      uiState.bundleDrawer.error = null;
      syncBundleDrawer();
      const defFile = pickDefaultBundleFile(payload);
      if (defFile) selectBundleFile(defFile.section, defFile.path);
    }
  } catch (err) {
    if (uiState.bundleDrawer.open && uiState.bundleDrawer.reqSeq === nextSeq) {
      uiState.bundleDrawer.loading = false;
      uiState.bundleDrawer.data = null;
      uiState.bundleDrawer.error = (err && err.message) || String(err);
      syncBundleDrawer();
    }
  }
}

async function openGen2Notes(runId) {
  if (!runId) return;
  closeSkinPopover();
  closeFocusDrawer();
  uiState.notesDrawer = {
    open: true,
    runId,
    loading: true,
    data: null,
    error: null,
  };
  syncNotesDrawer();
  try {
    const payload = await getGen2Notes(runId);
    if (uiState.notesDrawer.open && uiState.notesDrawer.runId === runId) {
      uiState.notesDrawer = {
        open: true,
        runId,
        loading: false,
        data: payload,
        error: null,
      };
      syncNotesDrawer();
    }
  } catch (err) {
    if (uiState.notesDrawer.open && uiState.notesDrawer.runId === runId) {
      uiState.notesDrawer = {
        open: true,
        runId,
        loading: false,
        data: null,
        error: (err && err.message) || String(err),
      };
      syncNotesDrawer();
    }
  }
}

function closeFocusDrawer() {
  if (!uiState.focusDrawer.open) return;
  uiState.focusDrawer.open = false;
  if (btnFocusTrigger) btnFocusTrigger.setAttribute("aria-expanded", "false");
  syncFocusDrawer();
}

function syncFocusDrawer(data = null) {
  const { pool, activeFocus } = getFocusContext(data);
  if (focusTriggerLabelEl) {
    focusTriggerLabelEl.textContent = `Focus · ${activeFocus.shortLabel} (${activeFocus.items.length})`;
  }
  if (btnFocusTrigger) {
    btnFocusTrigger.classList.toggle("is-custom", Boolean(activeFocus.isCustomOrFiltered));
    btnFocusTrigger.setAttribute("aria-expanded", String(Boolean(uiState.focusDrawer.open)));
  }
  renderFocusDrawer(focusDrawerRootEl, pool, uiState.focus, uiState.focusDrawer, {
    close: closeFocusDrawer,
    selectPreset: selectFocusPreset,
    selectSaved: selectFocusSaved,
    deleteSaved: deleteFocusSaved,
    saveGroup: saveFocusGroup,
    toggleSlug: toggleFocusSlug,
    selectMany: selectFocusMany,
    unselectMany: unselectFocusMany,
    clearAll: clearFocusAll,
    setSearch: (v) => {
      uiState.focusDrawer.search = v || "";
      syncFocusDrawer();
    },
    setSourceFilter: (v) => {
      uiState.focusDrawer.sourceFilter = v || "all";
      syncFocusDrawer();
    },
  });
  return { pool, activeFocus };
}

function hasPriorFailedHarvestJob(item, jobs) {
  if (!item || !Array.isArray(jobs) || !jobs.length) return false;
  for (const j of jobs) {
    if (!j || j.competition !== item.competition) continue;
    const sameTarget =
      (item.artifact_path && j.artifact_path && j.artifact_path === item.artifact_path) ||
      (j.run_id === item.run_id && (!item.candidate_id || !j.candidate_id || j.candidate_id === item.candidate_id));
    if (!sameTarget) continue;
    return j.phase === "failed" || j.phase === "rejected_quota";
  }
  return false;
}

function updateBasementChrome(ov) {
  if (!ov) return;
  const { activeFocus } = syncFocusDrawer(ov);
  if (supOverviewEl) {
    supOverviewEl.textContent = `(${activeFocus.items.length})`;
  }
  const hq = ov.harvest_queue || {};
  const allConfirmed = (Array.isArray(hq.confirmed) ? hq.confirmed : []).filter(
    (h) => h && h.source !== "mid_public" && !h.already_on_any_account
  );
  const confirmed = allConfirmed.filter((h) => activeFocus.slugSet.has(h.competition));
  const quotaBadgeTxt = confirmed.length > 0 ? `(${confirmed.length})` : "";
  if (supQuotaEl) {
    supQuotaEl.textContent = quotaBadgeTxt;
  }
  if (supNavMoreEl) {
    supNavMoreEl.textContent = quotaBadgeTxt;
  }
  if (!btnBsCta) return;
  const topHarvest = confirmed[0] || null;
  if (topHarvest && ov.harvest_submit_enabled && topHarvest.artifact_path) {
    btnBsCta.textContent = `提交 ${shortComp(topHarvest.competition)} →`;
    btnBsCta.title = `提交 ${topHarvest.competition} 未上榜本地新解`;
    btnBsCta.classList.remove("hidden");
    bsCtaAction = () => {
      if (parseRoute().view !== "overview") {
        window.location.hash = "#/";
      }
      uiState.bsOverviewPane = "board";
      uiState.harvestModal = {
        item: topHarvest,
        tier: "confirmed",
        retry: hasPriorFailedHarvestJob(topHarvest, ov.harvest_jobs),
        submitting: false,
        error: null,
      };
      renderOverviewFromCache();
    };
    return;
  }
  const gms = Array.isArray(ov.gpu_machines) ? ov.gpu_machines : [];
  const totalGpus = gms.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
  const busyGpus = gms.reduce((acc, m) => acc + (m.gpu_busy || 0), 0);
  if (totalGpus > 0) {
    const freeGpus = Math.max(0, totalGpus - busyGpus);
    btnBsCta.textContent = freeGpus > 0 ? `${freeGpus} 卡空闲 →` : `算力 ${busyGpus}/${totalGpus} →`;
    btnBsCta.title = "切换查看集群算力方阵";
    btnBsCta.classList.remove("hidden");
    bsCtaAction = () => {
      uiState.bsOverviewPane = "gpu";
      if (parseRoute().view !== "overview") {
        window.location.hash = "#/";
      } else {
        renderOverviewFromCache();
      }
    };
  } else {
    btnBsCta.classList.add("hidden");
    bsCtaAction = null;
  }
}

function applyStyle(style, isAuto, lpModeOverride) {
  const eff = STYLE_IDS.has(style) ? style : "lonelypixel";
  const curLp = document.documentElement.getAttribute("data-lp-mode") || "light";
  const lpMode = lpModeOverride === "dark" || lpModeOverride === "light" ? lpModeOverride : normalizeLpMode(curLp);
  document.documentElement.setAttribute("data-theme", eff);
  document.documentElement.setAttribute("data-lp-mode", lpMode);
  document.documentElement.setAttribute("data-style-auto", isAuto ? "1" : "0");
  document.documentElement.setAttribute("data-host-dark", detectHostDark() ? "1" : "0");
  if (styleCtlEl) {
    styleCtlEl.querySelectorAll("button[data-style]").forEach((btn) => {
      const btnStyle = btn.getAttribute("data-style");
      const btnLp = btn.getAttribute("data-lp-pick");
      const pressed = btnLp
        ? eff === "lonelypixel" && btnLp === lpMode
        : btnStyle === eff;
      btn.setAttribute("aria-pressed", String(pressed));
    });
  }
  if (modeToggleEl) {
    modeToggleEl.querySelectorAll("button[data-mode-pick]").forEach((btn) => {
      const mp = btn.getAttribute("data-mode-pick");
      const pressed =
        eff === "lonelypixel"
          ? (mp === "louielouie" && lpMode === "light") || (mp === "basement" && lpMode === "dark")
          : mp === eff;
      btn.setAttribute("aria-pressed", String(pressed));
    });
  }
  if (bsSkinLabelEl) {
    bsSkinLabelEl.textContent =
      eff === "lonelypixel" ? (lpMode === "dark" ? "丝绒黑" : "瓷白") : STYLE_LABELS[eff] || eff;
  }
  closeSkinPopover();
}

function rerenderActiveRouteForTheme() {
  appEl.__lastHtml = "";
  const route = parseRoute();
  if (route.view === "overview" && uiState.lastOverview) renderOverviewFromCache();
  else if (route.view === "detail" && uiState.lastDetail) renderDetailFromCache(route.runId);
  else if (route.view === "strategy" && (uiState.lastStrategyOverview || uiState.lastOverview)) renderStrategyFromCache();
  else if (route.view === "quota" && (uiState.lastStrategyOverview || uiState.lastOverview)) renderQuotaFromCache();
  else if (route.view === "compare" && uiState.lastCompare) renderCompareFromCache();
  else if (route.view === "evolution" && uiState.lastEvolution) renderEvolutionFromCache();
  else if (route.view === "mlebench" && (uiState.lastMleBench || uiState.lastBenchLedger)) renderMleBenchFromCache();
  else if (route.view === "launcher") renderLauncherFromCache();
  updateScrollProgress();
}

function pickUserStyle(pick, lpModePick) {
  if (!STYLE_IDS.has(pick)) return;
  const prev = document.documentElement.getAttribute("data-theme") || "";
  const nextLpMode =
    lpModePick === "dark" || lpModePick === "light"
      ? lpModePick
      : normalizeLpMode(document.documentElement.getAttribute("data-lp-mode"));
  try {
    localStorage.setItem(STYLE_STORAGE_VER_KEY, STYLE_STORAGE_VER);
    localStorage.setItem("rsi-board-style", pick);
    localStorage.setItem(STYLE_MANUAL_KEY, "1");
    if (pick === "lonelypixel") {
      localStorage.setItem(LP_MODE_KEY, nextLpMode);
    }
    localStorage.removeItem("rsi-board-theme");
  } catch {
    // ignore
  }
  applyStyle(pick, false, nextLpMode);
  if (prev !== pick) {
    rerenderActiveRouteForTheme();
  } else {
    updateScrollProgress();
  }
}

function applyFontScale(level) {
  const eff = FS_IDS.has(level) ? level : "m";
  document.documentElement.setAttribute("data-fs", eff);
  if (fsCtlEl) {
    fsCtlEl.querySelectorAll("button[data-fs]").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-fs") === eff));
    });
  }
}

function initTheme() {
  const queryStyle = getQueryStyle();
  const queryLpMode = getQueryLpMode();
  let savedStyle = "";
  let savedVer = "";
  let savedManual = "";
  let savedLpMode = "light";
  try {
    savedStyle = normalizeStyle(
      localStorage.getItem("rsi-board-style") || localStorage.getItem("rsi-board-theme")
    );
    savedVer = localStorage.getItem(STYLE_STORAGE_VER_KEY) || "";
    savedManual = localStorage.getItem(STYLE_MANUAL_KEY) || "";
    savedLpMode = normalizeLpMode(localStorage.getItem(LP_MODE_KEY));
  } catch {
    // ignore storage errors
  }

  if (queryStyle) {
    applyStyle(queryStyle, false, queryLpMode || savedLpMode);
  } else if (savedVer !== STYLE_STORAGE_VER) {
    const next = "lonelypixel";
    const nextLp = "light";
    try {
      localStorage.setItem(STYLE_STORAGE_VER_KEY, STYLE_STORAGE_VER);
      localStorage.setItem("rsi-board-style", next);
      localStorage.setItem(STYLE_MANUAL_KEY, "0");
      localStorage.setItem(LP_MODE_KEY, nextLp);
      localStorage.removeItem("rsi-board-theme");
    } catch {
      // ignore storage errors
    }
    applyStyle(next, true, nextLp);
  } else if (savedStyle) {
    applyStyle(savedStyle, savedManual !== "1" && savedStyle === "lonelypixel", savedLpMode);
  } else {
    applyStyle("lonelypixel", true, "light");
  }

  const queryFs = getQueryFs();
  let savedFs = "";
  try {
    savedFs = (localStorage.getItem("rsi-board-fs") || "").trim().toLowerCase();
  } catch {
    // ignore
  }
  applyFontScale(queryFs || (FS_IDS.has(savedFs) ? savedFs : "m"));

  if (styleCtlEl) {
    styleCtlEl.querySelectorAll("button[data-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        pickUserStyle(btn.getAttribute("data-style"), btn.getAttribute("data-lp-pick"));
      });
    });
  }

  if (modeToggleEl) {
    modeToggleEl.querySelectorAll("button[data-mode-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const curTh = document.documentElement.getAttribute("data-theme") || "lonelypixel";
        const mp = btn.getAttribute("data-mode-pick");
        if (curTh === "lonelypixel") {
          pickUserStyle("lonelypixel", mp === "basement" ? "dark" : "light");
        } else {
          pickUserStyle(mp);
        }
      });
    });
  }

  if (fsCtlEl) {
    fsCtlEl.querySelectorAll("button[data-fs]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pick = btn.getAttribute("data-fs");
        if (!FS_IDS.has(pick)) return;
        try {
          localStorage.setItem("rsi-board-fs", pick);
        } catch {
          // ignore
        }
        applyFontScale(pick);
      });
    });
  }

  if (btnBsSkin) {
    btnBsSkin.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleSkinPopover();
    });
  }

  if (btnBsCta) {
    btnBsCta.addEventListener("click", () => {
      if (typeof bsCtaAction === "function") bsCtaAction();
    });
  }

  if (btnFocusTrigger) {
    btnFocusTrigger.addEventListener("click", (e) => {
      e.stopPropagation();
      if (uiState.focusDrawer.open) closeFocusDrawer();
      else openFocusDrawer();
    });
  }

  if (lineCtlEl) {
    applyActiveLineUi();
    lineCtlEl.querySelectorAll("button[data-line]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setActiveLine(btn.getAttribute("data-line"));
      });
    });
  }

  if (btnNavMore && navMoreMenuEl) {
    btnNavMore.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleNavMoreMenu();
    });
    navMoreMenuEl.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        closeNavMoreMenu();
      });
    });
  }

  document.addEventListener("click", (e) => {
    if (skinBarWrapEl && skinBarWrapEl.classList.contains("is-open")) {
      if (!skinBarWrapEl.contains(e.target) && (!btnBsSkin || !btnBsSkin.contains(e.target))) {
        closeSkinPopover();
      }
    }
    if (navMoreMenuEl && navMoreMenuEl.classList.contains("open")) {
      if (!navMoreWrapEl || !navMoreWrapEl.contains(e.target)) {
        closeNavMoreMenu();
      }
    }
  });

  new MutationObserver(() => {
    document.documentElement.setAttribute("data-host-dark", detectHostDark() ? "1" : "0");
  }).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["style"],
  });
}

function parseRoute() {
  const hash = window.location.hash || "#/";
  if (hash === "#/experiments" || hash.startsWith("#/experiments?")) {
    return { view: "experiments", runId: hash };
  }
  if (hash.startsWith("#/run/")) {
    const rid = decodeURIComponent(hash.slice("#/run/".length));
    if (rid) return { view: "detail", runId: rid };
  }
  if (hash.startsWith("#/strategy")) {
    return { view: "strategy", runId: null };
  }
  if (hash.startsWith("#/quota")) {
    return { view: "quota", runId: null };
  }
  if (hash.startsWith("#/compare")) {
    return { view: "compare", runId: null };
  }
  if (hash.startsWith("#/evolution")) {
    return { view: "evolution", runId: null };
  }
  if (hash.startsWith("#/bench/ledger")) {
    return { view: "mlebench", runId: null, subView: "ledger" };
  }
  if (hash.startsWith("#/bench") || hash.startsWith("#/mlebench")) {
    return { view: "mlebench", runId: null, subView: null };
  }
  if (hash.startsWith("#/launcher")) {
    return { view: "launcher", runId: null };
  }
  if (hash.startsWith("#/group/")) {
    const gid = decodeURIComponent(hash.slice("#/group/".length)).trim();
    if (gid) return { view: "overview", runId: null, standingsGroup: gid };
  }
  return { view: "overview", runId: null };
}

function updateNav(route) {
  document.getElementById("tab-experiments").classList.toggle("active", route.view === "experiments");
  tabOverview.classList.toggle("active", route.view === "overview");
  if (tabStrategy) tabStrategy.classList.toggle("active", route.view === "strategy");
  if (tabQuota) tabQuota.classList.toggle("active", route.view === "quota");
  tabCompare.classList.toggle("active", route.view === "compare");
  if (tabEvolution) tabEvolution.classList.toggle("active", route.view === "evolution");
  if (tabMleBench) tabMleBench.classList.toggle("active", route.view === "mlebench");
  if (tabLauncher) tabLauncher.classList.toggle("active", route.view === "launcher");
  const legacyNavLabels = {
    quota: "提交配额",
    strategy: "战局",
    compare: "对比",
    evolution: "进化",
  };
  const isLegacyView = Object.prototype.hasOwnProperty.call(legacyNavLabels, route.view);
  if (btnNavMore) btnNavMore.classList.toggle("active", isLegacyView);
  if (navMoreLabelEl) navMoreLabelEl.textContent = isLegacyView ? legacyNavLabels[route.view] : "旧视图";
  if (route.view === "detail" && route.runId) {
    if (uiState.lastRunId !== route.runId) {
      uiState.detailQuestionOpen = false;
      uiState.openDecisionKeys = null;
      uiState.openResearchKey = null;
    }
    uiState.lastRunId = route.runId;
    tabDetail.href = `#/run/${encodeURIComponent(route.runId)}`;
    tabDetail.classList.remove("hidden");
    tabDetail.classList.add("active");
  } else if (uiState.lastRunId) {
    tabDetail.classList.remove("hidden");
    tabDetail.classList.remove("active");
  } else {
    tabDetail.classList.add("hidden");
  }
}

export function updateLiveDot(summary) {
  if (!liveDotEl) return;
  if (uiState.paused) {
    liveDotEl.style.background = "var(--rb-fg-3)";
    liveDotEl.classList.remove("pulsing");
    return;
  }
  if (!summary) return;
  const hasCrit = (summary.live_critical_count ?? 0) > 0;
  const hasWarn = (summary.live_warning_count ?? 0) > 0;
  const active =
    computeOverviewRunningCount(
      summary,
      uiState.lastOverview && uiState.lastOverview.runs,
      uiState.lastOverview && uiState.lastOverview.gen2_runs
    ) > 0;
  liveDotEl.style.background = hasCrit
    ? "var(--rb-crit-bright)"
    : hasWarn
      ? "var(--rb-warn-bright)"
      : active
        ? "var(--rb-ok-bright)"
        : "var(--rb-fg-3)";
  liveDotEl.classList.toggle("pulsing", active);
}

function updateStatusText() {
  if (!refreshStatusEl) return;
  if (uiState.paused) {
    refreshStatusEl.textContent = "暂停";
  } else if (document.visibilityState === "hidden") {
    refreshStatusEl.textContent = "后台";
  } else if (loading) {
    refreshStatusEl.textContent = "…";
  } else {
    refreshStatusEl.textContent = `${countdown}s`;
  }
  if (btnPause) {
    btnPause.classList.toggle("is-paused", uiState.paused);
    btnPause.title = uiState.paused ? "已暂停自动刷新，点击恢复" : "自动刷新中（30s），点击暂停";
  }
}

async function loadLogs(runId, forceBottom = false) {
  try {
    const payload = await getRunLogs(runId, uiState.logSource, 120);
    renderLogBox(appEl, payload, null, forceBottom);
  } catch (err) {
    renderLogBox(appEl, null, err.message || String(err), false);
  }
}

function renderOverviewFromCache() {
  if (!uiState.lastOverview) return;
  const activeEl = document.activeElement;
  const keepFocusId =
    activeEl && (activeEl.id === "filter-search" || activeEl.id === "egguo-search") ? activeEl.id : "";
  const selStart = keepFocusId ? activeEl.selectionStart : null;
  const selEnd = keepFocusId ? activeEl.selectionEnd : null;

  const focusCtx = getFocusContext(uiState.lastOverview);
  const overviewHandlers = {
    applyHtml,
    focusPool: focusCtx.pool,
    activeFocus: focusCtx.activeFocus,
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
    openCompetition: (slug) => {
      uiState.openCompareComps = new Set([slug]);
      window.location.hash = "#/compare";
    },
    toggleSummary: (slug) => {
      const wasOpen = uiState.openSummarySlugs.has(slug);
      uiState.openSummarySlugs.clear();
      if (!wasOpen) uiState.openSummarySlugs.add(slug);
      const patched = patchOverviewSummaryToggle(appEl, uiState.lastOverview, uiState, overviewHandlers, slug);
      if (!patched) {
        renderOverviewFromCache();
      } else if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(updateScrollProgress);
      }
      if (wasOpen) return;
      const cur = uiState.lastOverview && uiState.lastOverview.summaries && uiState.lastOverview.summaries[slug];
      if (!cur || (!cur.ready && !cur.generating)) {
        triggerCompetitionSummary(slug, false);
      } else if (cur.generating) {
        scheduleSummaryPoll();
      }
    },
    toggleActiveSummary: (slug) => {
      if (uiState.openActiveSummarySlugs.has(slug)) {
        uiState.openActiveSummarySlugs.delete(slug);
        renderOverviewFromCache();
        return;
      }
      uiState.openActiveSummarySlugs.add(slug);
      renderOverviewFromCache();
      const cur = uiState.lastOverview && uiState.lastOverview.summaries && uiState.lastOverview.summaries[slug];
      if (!cur || (!cur.ready && !cur.generating)) {
        triggerCompetitionSummary(slug, false);
      } else if (cur.generating) {
        scheduleSummaryPoll();
      }
    },
    refreshSummary: (slug) => {
      triggerCompetitionSummary(slug, true);
    },
    toggleExcludeComp: (slug) => {
      toggleFocusSlug(slug);
    },
    clearExcludedComps: () => {
      selectFocusPreset("board");
    },
    toggleFocusSlug,
    selectFocusPreset,
    selectFocusSaved,
    openFocusDrawer,
    toggleHarvestOutside: () => {
      uiState.harvestOutsideOpen = !uiState.harvestOutsideOpen;
      renderOverviewFromCache();
    },
    toggleHarvestPending: () => {
      uiState.harvestPendingOpen = !uiState.harvestPendingOpen;
      renderOverviewFromCache();
    },
    toggleHarvestRecent: () => {
      uiState.harvestRecentOpen = !uiState.harvestRecentOpen;
      renderOverviewFromCache();
    },
    toggleGen2Finished: () => {
      uiState.gen2FinishedOpen = !uiState.gen2FinishedOpen;
      renderOverviewFromCache();
    },
    openHarvestModal: ({ tier, competition, run_id, candidate_id, retry }) => {
      const hq = (uiState.lastOverview && uiState.lastOverview.harvest_queue) || {};
      const list = Array.isArray(hq[tier]) ? hq[tier] : [];
      const item =
        list.find(
          (x) =>
            x.competition === competition &&
            x.run_id === run_id &&
            (!candidate_id || !x.candidate_id || x.candidate_id === candidate_id)
        ) || null;
      if (!item) return;
      const jobs = (uiState.lastOverview && uiState.lastOverview.harvest_jobs) || [];
      uiState.harvestModal = {
        item,
        tier,
        retry: Boolean(retry) || hasPriorFailedHarvestJob(item, jobs),
        submitting: false,
        error: null,
      };
      renderOverviewFromCache();
    },
    closeHarvestModal: () => {
      if (uiState.harvestModal && uiState.harvestModal.submitting) return;
      uiState.harvestModal = null;
      renderOverviewFromCache();
    },
    confirmHarvestSubmit: async () => {
      const m = uiState.harvestModal;
      if (!m || !m.item || m.submitting) return;
      m.submitting = true;
      m.error = null;
      renderOverviewFromCache();
      try {
        const res = await submitHarvest({
          competition: m.item.competition,
          run_id: m.item.run_id,
          candidate_id: m.item.candidate_id || "",
          retry: m.retry,
        });
        uiState.harvestModal = null;
        if (uiState.lastOverview && res && res.job) {
          const prev = Array.isArray(uiState.lastOverview.harvest_jobs) ? uiState.lastOverview.harvest_jobs : [];
          uiState.lastOverview.harvest_jobs = [res.job, ...prev.filter((j) => j.job_id !== res.job.job_id)];
        }
        renderOverviewFromCache();
        scheduleHarvestPoll();
      } catch (err) {
        const code = (err && err.message) || "submit_failed";
        if (err && err.status === 401) {
          uiState.launcher.auth.unlocked = false;
          uiState.launcher.auth.error = "请先在「启动」页顶部输入操作口令解锁写权限（全站通用）";
        }
        if (uiState.lastOverview && err && err.payload && err.payload.job) {
          const prev = Array.isArray(uiState.lastOverview.harvest_jobs) ? uiState.lastOverview.harvest_jobs : [];
          const j = err.payload.job;
          uiState.lastOverview.harvest_jobs = [j, ...prev.filter((x) => x.job_id !== j.job_id)];
        }
        m.submitting = false;
        m.error = err && err.status === 401 ? "未解锁操作口令 (401)：请前往「启动」页输入口令解锁后再提交" : code;
        renderOverviewFromCache();
      }
    },
    setStandingsGroup: (gid, scrollToBoard = false) => {
      uiState.standingsGroup = gid || "board";
      uiState.bsOverviewPane = "board";
      renderOverviewFromCache();
      if (scrollToBoard) {
        const el = document.getElementById("standings-board-section");
        if (el && typeof el.scrollIntoView === "function") {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
    },
    toggleEgguoOther: () => {
      uiState.egguoOtherOpen = !uiState.egguoOtherOpen;
      renderOverviewFromCache();
    },
    setEgguoStatus: (v) => {
      uiState.egguoStatus = v || "all";
      renderOverviewFromCache();
    },
    setEgguoType: (v) => {
      uiState.egguoType = v || "all";
      renderOverviewFromCache();
    },
    setEgguoSub: (v) => {
      uiState.egguoSub = v || "all";
      renderOverviewFromCache();
    },
    setEgguoSearch: (v) => {
      uiState.egguoSearch = v || "";
      renderOverviewFromCache();
    },
    resetEgguoFilters: () => {
      uiState.egguoStatus = "all";
      uiState.egguoType = "all";
      uiState.egguoSub = "all";
      uiState.egguoSearch = "";
      renderOverviewFromCache();
    },
    toggleComp: (comp) => {
      if (uiState.expandedComps.has(comp)) uiState.expandedComps.delete(comp);
      else uiState.expandedComps.add(comp);
      renderOverviewFromCache();
    },
    setActiveView: (mode) => {
      uiState.activeView = mode === "flat" ? "flat" : "grouped";
      renderOverviewFromCache();
    },
    toggleHistory: () => {
      uiState.historyOpen = !uiState.historyOpen;
      renderOverviewFromCache();
    },
    setWindow: (w) => {
      uiState.window = w;
      refreshNow(true);
    },
    setCompFilter: (v) => {
      uiState.compFilter = v;
      renderOverviewFromCache();
    },
    setStatusFilter: (v) => {
      uiState.statusFilter = v;
      renderOverviewFromCache();
    },
    setSearch: (v) => {
      uiState.search = v;
      renderOverviewFromCache();
    },
    setBsOverviewPane: (pane) => {
      uiState.bsOverviewPane = pane === "gpu" ? "gpu" : "board";
      renderOverviewFromCache();
      updateScrollProgress();
    },
    setBsBoardMode: (mode) => {
      uiState.bsBoardMode = mode === "list" ? "list" : "matrix";
      renderOverviewFromCache();
      updateScrollProgress();
    },
    setBsBoardSort: (sortKey) => {
      const nextSort = sortKey || "default";
      if (uiState.bsBoardSort === nextSort) return;
      const reducedMotion = Boolean(
        window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
      );
      const firstRects = new Map();
      if (!reducedMotion) {
        appEl.querySelectorAll(".bs-cell[data-flip-key]").forEach((el) => {
          const k = el.getAttribute("data-flip-key");
          if (k) firstRects.set(k, el.getBoundingClientRect());
        });
      }
      uiState.bsBoardSort = nextSort;
      renderOverviewFromCache();
      if (!reducedMotion && firstRects.size > 0) {
        const animated = [];
        appEl.querySelectorAll(".bs-cell[data-flip-key]").forEach((el) => {
          const k = el.getAttribute("data-flip-key");
          const prev = k ? firstRects.get(k) : null;
          if (!prev) return;
          const next = el.getBoundingClientRect();
          const dx = prev.left - next.left;
          const dy = prev.top - next.top;
          if (Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) {
            el.style.transition = "none";
            el.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
            animated.push(el);
          }
        });
        if (animated.length > 0) {
          void appEl.offsetWidth;
          requestAnimationFrame(() => {
            for (const el of animated) {
              el.style.transition =
                "transform 260ms cubic-bezier(0.22, 1, 0.36, 1), background-color 140ms ease, color 140ms ease";
              el.style.transform = "";
            }
            setTimeout(() => {
              for (const el of animated) {
                el.style.transition = "";
              }
            }, 300);
          });
        }
      }
    },
    toggleBsGpuHost: (hostName) => {
      uiState.bsOpenGpuHost = uiState.bsOpenGpuHost === hostName ? null : hostName;
      renderOverviewFromCache();
    },
    setActiveLine,
    openGen2Notes,
    openGen2Bundle,
    openLauncherAction,
    toggleGen2RunAiSummary,
    generateRunAiSummary: (rid, refresh = false) => triggerRunAiSummary(rid, refresh),
    generateOverviewRunningAiSummary: (refresh = false) => triggerOverviewRunningAiSummary(refresh),
    toggleOverviewRunningAiSummary: () => {
      uiState.overviewRunningAiSummary.collapsed = !uiState.overviewRunningAiSummary.collapsed;
      renderOverviewFromCache();
    },
    toggleDarvinSlug: (slug) => {
      uiState.darvinOpenSlug = uiState.darvinOpenSlug === slug ? null : slug;
      renderOverviewFromCache();
    },
  };
  uiState.lastOverviewHandlers = overviewHandlers;
  renderOverview(appEl, uiState.lastOverview, uiState, overviewHandlers);
  updateBasementChrome(uiState.lastOverview);
  updateScrollProgress();

  if (keepFocusId) {
    const input = document.getElementById(keepFocusId);
    if (input) {
      input.focus();
      if (selStart !== null && selEnd !== null) {
        input.setSelectionRange(selStart, selEnd);
      }
    }
  }
}

function openLauncherAction(prefill) {
  uiState.launcher.pendingPrefill = prefill || null;
  if (parseRoute().view === "launcher") {
    if (uiState.launcher.catalog && uiState.launcher.pendingPrefill) {
      applyLauncherPrefill(uiState.launcher, uiState.launcher.pendingPrefill);
      uiState.launcher.pendingPrefill = null;
      renderLauncherFromCache();
    } else {
      refreshNow(true);
    }
  } else {
    window.location.hash = "#/launcher";
  }
}

function renderLauncherFromCache() {
  const st = uiState.launcher;
  if (uiState.piUltraStatus) {
    st.piUltraStatus = uiState.piUltraStatus;
  }
  const nowEpoch = Math.floor(Date.now() / 1000);
  renderLauncher(
    appEl,
    st,
    {
      applyHtml,
      openGen2Notes,
      openGen2Bundle,
      openLauncherBundle,
      rerender: () => {
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      unlockAuth: async (rawToken) => {
        const tok = String(rawToken || "").trim();
        if (!tok) {
          st.auth.error = "请输入操作口令";
          renderLauncherFromCache();
          return;
        }
        st.auth.checking = true;
        st.auth.error = null;
        renderLauncherFromCache();
        try {
          await verifyLauncherAuth(tok);
          setOperatorToken(tok);
          st.auth.configured = true;
          st.auth.unlocked = true;
          st.auth.tokenInput = "";
          st.auth.error = null;
          st.toast = { kind: "ok", text: "操作口令验证通过，写权限已解锁（全站通用）" };
        } catch (err) {
          st.auth.unlocked = false;
          if (err && err.status === 503) {
            st.auth.configured = false;
            st.auth.error = "服务端未配置操作口令 (503)";
          } else {
            st.auth.error = "口令无效或同源校验失败，请核对后重试";
          }
        } finally {
          st.auth.checking = false;
          if (parseRoute().view === "launcher") renderLauncherFromCache();
        }
      },
      lockAuth: () => {
        clearOperatorToken();
        st.auth.unlocked = false;
        st.auth.tokenInput = "";
        st.auth.error = null;
        st.toast = { kind: "ok", text: "已锁定写权限并清除本地缓存口令" };
        renderLauncherFromCache();
      },
      refreshCatalog: async (forceMachines = false) => {
        const reqSeq = ++launcherCatalogSeq;
        try {
          const [cat, jobs, auth, alerts] = await Promise.all([
            getLauncherCatalog(forceMachines),
            getLauncherJobs().catch(() => st.jobsData),
            getLauncherAuth().catch(() => null),
            getLauncherAlerts().catch(() => st.alertsData),
          ]);
          if (reqSeq !== launcherCatalogSeq || parseRoute().view !== "launcher") return;
          st.catalog = cat;
          mergeCatalogPiUltraSnapshot(cat);
          if (cat && cat.views) syncServerViewsToState(st, cat.views);
          if (cat && Array.isArray(cat.templates)) st.templates = cat.templates;
          if (jobs) st.jobsData = jobs;
          if (alerts) st.alertsData = alerts;
          if (auth) {
            st.auth.auth_required = auth.auth_required !== false;
            st.auth.loopback_only = Boolean(auth.loopback_only);
            st.auth.configured = Boolean(auth.configured);
            st.auth.unlocked = Boolean(auth.unlocked);
          }
          ensureLauncherSelection(st);
          st.toast = { kind: "ok", text: "已刷新节点显存与启动目录" };
        } catch (err) {
          if (reqSeq !== launcherCatalogSeq || parseRoute().view !== "launcher") return;
          st.toast = { kind: "crit", text: `刷新失败：${err.message || String(err)}` };
        }
        renderLauncherFromCache();
      },
      saveViewServer: async (payload) => {
        try {
          const res = await saveLauncherView(payload);
          if (res && res.by_line) syncServerViewsToState(st, res);
        } catch (err) {
          st.toast = { kind: "warn", text: `保存视图至服务端失败（仅保留本地缓存）：${err.message || String(err)}` };
          if (parseRoute().view === "launcher") renderLauncherFromCache();
        }
      },
      deleteViewServer: async (payload) => {
        try {
          const res = await deleteLauncherView(payload);
          if (res && res.by_line) syncServerViewsToState(st, res);
        } catch (err) {
          st.toast = { kind: "warn", text: `删除服务端视图失败：${err.message || String(err)}` };
          if (parseRoute().view === "launcher") renderLauncherFromCache();
        }
      },
      saveTemplateServer: async (payload) => {
        try {
          const res = await saveLauncherTemplate(payload);
          if (res && Array.isArray(res.templates)) {
            st.templates = res.templates;
            st.selectedTemplateId = (res.template && res.template.id) || "";
            st.templateSaveName = "";
            st.templateSaveDesc = "";
            st.toast = { kind: "ok", text: `已保存命名模板「${payload.name}」至 GPU16 服务端` };
          }
        } catch (err) {
          st.toast = { kind: "crit", text: `保存模板失败：${err.message || String(err)}` };
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      deleteTemplateServer: async (payload) => {
        try {
          const res = await deleteLauncherTemplate(payload);
          if (res && Array.isArray(res.templates)) {
            st.templates = res.templates;
            if (st.selectedTemplateId === payload.id) st.selectedTemplateId = "";
            st.toast = { kind: "ok", text: "已删除命名发车模板" };
          }
        } catch (err) {
          st.toast = { kind: "crit", text: `删除模板失败：${err.message || String(err)}` };
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      markAlertsRead: async (payload) => {
        try {
          const res = await markLauncherAlertsRead(payload);
          if (res) st.alertsData = res;
        } catch (err) {
          st.toast = { kind: "crit", text: `标记已读失败：${err.message || String(err)}` };
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      confirmMainAccountStart: async () => {
        if (!st.mainAckModal || st.mainAckModal.sending) return;
        const typedAcct = String(st.mainAckModal.typedText || "").trim().toLowerCase();
        if (!st.mainAckModal.confirmChecked || typedAcct !== "zhitaoz") {
          st.mainAckModal.error = "必须勾选主号确认声明并准确输入 zhitaoz";
          renderLauncherFromCache();
          return;
        }
        st.mainAckModal.sending = true;
        st.mainAckModal.error = null;
        renderLauncherFromCache();
        try {
          const payload = buildPreflightPayload(st);
          if (!payload) throw new Error("missing_target");
          payload.overrides = { ...(payload.overrides || {}), allow_main_account_explicit_ack: true };
          if (payload.mode === "manual") {
            payload.values = { ...(payload.values || {}), allow_main_account_explicit_ack: true };
          }
          const pfAck = await postLauncherPreflight(payload);
          st.preflight = pfAck;
          if (!pfAck || !pfAck.can_start) {
            const fails = (pfAck && pfAck.checks ? pfAck.checks : []).filter((c) => c.status === "fail").map((c) => c.detail);
            throw new Error(fails.join("；") || "preflight_failed");
          }
          const resolvedAccts = (
            (pfAck.launch_profile_preview &&
              pfAck.launch_profile_preview.submission &&
              pfAck.launch_profile_preview.submission.accounts) ||
            []
          ).map((a) => String(a).trim().toLowerCase());
          if (pfAck.includes_main_account && !resolvedAccts.includes("zhitaoz")) {
            throw new Error("main_account_binding_mismatch");
          }
          const res = await postLauncherStart({
            plan_id: pfAck.plan_id,
            plan_hash: pfAck.plan_hash,
            allow_warnings: true,
            allow_main_account_explicit_ack: true,
            main_account_confirm_text: typedAcct,
          });
          st.mainAckModal = null;
          st.startResult = res.job || res;
          st.toast = {
            kind: "ok",
            text: `已通过主号 zhitaoz 二次确认并托管启动：${(res.job && res.job.run_id) || ""}`,
          };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (st.mainAckModal) {
            st.mainAckModal.sending = false;
            st.mainAckModal.error = err.message || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      refreshJobs: async () => {
        const reqSeq = ++launcherJobsSeq;
        try {
          const jobs = await getLauncherJobs();
          if (reqSeq !== launcherJobsSeq || parseRoute().view !== "launcher") return;
          st.jobsData = jobs;
        } catch (err) {
          if (reqSeq !== launcherJobsSeq || parseRoute().view !== "launcher") return;
          st.toast = { kind: "crit", text: `刷新控制台失败：${err.message || String(err)}` };
        }
        renderLauncherFromCache();
      },
      runPreflight: async () => {
        if (st.preflightLoading) return;
        const payload = buildPreflightPayload(st);
        if (!payload) return;
        const reqSeq = ++launcherPreflightSeq;
        const snapFormSeq = st.formSeq || 0;
        const snapTargetId = payload.target_id;
        let shouldScrollPreflight = false;
        st.preflightLoading = true;
        st.preflightError = null;
        st.preflightNotice = null;
        st.startResult = null;
        st.startError = null;
        st.allowWarnings = false;
        renderLauncherFromCache();
        try {
          const res = await postLauncherPreflight(payload);
          if (reqSeq !== launcherPreflightSeq || parseRoute().view !== "launcher") {
            return;
          }
          if ((st.formSeq || 0) !== snapFormSeq || st.targetId !== snapTargetId) {
            st.preflight = null;
            st.preflightError = null;
            const staleNotice = {
              kind: "warn",
              text: "体检期间参数已变更，已放弃旧体检结果，请重新点击「发车体检与预览」",
            };
            st.toast = staleNotice;
            st.preflightNotice = staleNotice;
            return;
          }
          st.preflight = res;
          const passCnt = Number((res && res.summary && res.summary.pass) || 0);
          const warnCnt = Number((res && res.summary && res.summary.warn) || 0);
          const failCnt = Number((res && res.summary && res.summary.fail) || 0);
          const okNotice = {
            kind: failCnt > 0 ? "crit" : warnCnt > 0 ? "warn" : "ok",
            text: `体检完成（PASS ${passCnt} / WARN ${warnCnt} / FAIL ${failCnt}），已在下方展开确认卡`,
          };
          st.toast = okNotice;
          st.preflightNotice = okNotice;
          shouldScrollPreflight = true;
        } catch (err) {
          if (reqSeq !== launcherPreflightSeq || parseRoute().view !== "launcher") return;
          if ((st.formSeq || 0) !== snapFormSeq || st.targetId !== snapTargetId) {
            st.preflight = null;
            st.preflightError = null;
            const staleNotice = {
              kind: "warn",
              text: "体检期间参数已变更，已放弃旧体检结果，请重新点击「发车体检与预览」",
            };
            st.toast = staleNotice;
            st.preflightNotice = staleNotice;
            return;
          }
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "写操作需要操作口令，请先在上方解锁";
          } else if (err && err.status === 503) {
            st.auth.configured = false;
          }
          const reason = err.message || String(err);
          st.preflight = null;
          st.preflightError = reason;
          const errNotice = { kind: "crit", text: `体检失败：${reason}` };
          st.toast = errNotice;
          st.preflightNotice = errNotice;
          shouldScrollPreflight = true;
        } finally {
          if (reqSeq === launcherPreflightSeq) {
            st.preflightLoading = false;
            if (parseRoute().view === "launcher") {
              renderLauncherFromCache();
              if (shouldScrollPreflight) {
                const scrollTarget = () => {
                  const pfEl = document.getElementById("ln-preflight-section");
                  if (pfEl && typeof pfEl.scrollIntoView === "function") {
                    pfEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
                  }
                };
                if (typeof requestAnimationFrame === "function") {
                  requestAnimationFrame(scrollTarget);
                } else {
                  scrollTarget();
                }
              }
            }
          }
        }
      },
      confirmStart: async () => {
        if (st.starting || !st.preflight || !st.preflight.plan_id) return;
        if (st.preflight.includes_main_account) {
          const accts =
            (st.preflight.launch_profile_preview &&
              st.preflight.launch_profile_preview.submission &&
              st.preflight.launch_profile_preview.submission.accounts) ||
            [];
          st.mainAckModal = {
            accountInfo: st.preflight.main_account_info || {},
            accounts: accts,
            targetName: st.preflight.target_name || "",
            confirmChecked: false,
            typedText: "",
            sending: false,
            error: null,
          };
          renderLauncherFromCache();
          return;
        }
        const startPayload = {
          plan_id: st.preflight.plan_id,
          plan_hash: st.preflight.plan_hash,
          allow_warnings: Boolean(st.allowWarnings),
        };
        st.starting = true;
        st.startError = null;
        st.startResult = null;
        renderLauncherFromCache();
        try {
          const res = await postLauncherStart(startPayload);
          st.startResult = res.job || res;
          st.toast = {
            kind: "ok",
            text: `已通过 systemd-run 托管启动：${(res.job && res.job.run_id) || ""}`,
          };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "写操作需要操作口令，请先在上方解锁";
          }
          st.startError = err.message || String(err);
          if (err.payload && err.payload.preflight) {
            st.preflight = err.payload.preflight;
          }
        } finally {
          st.starting = false;
          if (parseRoute().view === "launcher") renderLauncherFromCache();
        }
      },
      submitNote: async (runId, text) => {
        if (!st.noteModal || st.noteModal.sending) return;
        const body = String(text || "").trim();
        if (!body) {
          st.noteModal.error = "便签内容不能为空";
          renderLauncherFromCache();
          return;
        }
        st.noteModal.sending = true;
        st.noteModal.error = null;
        renderLauncherFromCache();
        try {
          await postLauncherNote({ run_id: runId, text: body });
          st.noteModal = null;
          st.toast = { kind: "ok", text: `已向 ${runId} 发送实时便签` };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "发送便签需要操作口令，请先在顶部解锁";
          }
          if (st.noteModal) {
            st.noteModal.sending = false;
            st.noteModal.error = err.message || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      confirmStop: async (runId, reason) => {
        if (!st.stopModal || st.stopModal.sending || !st.stopModal.canStop) return;
        st.stopModal.sending = true;
        st.stopModal.error = null;
        renderLauncherFromCache();
        try {
          const res = await postLauncherStop({ run_id: runId, confirm: true, reason });
          st.stopModal = null;
          st.toast = { kind: "ok", text: res.detail || `已向 ${runId} 发出安全停止信号` };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "停止运行需要操作口令，请先在顶部解锁";
          }
          if (st.stopModal) {
            st.stopModal.sending = false;
            st.stopModal.error = err.message || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      refreshContextResetStatus: async (runId) => {
        if (!st.contextResetModal || st.contextResetModal.runId !== runId) return;
        st.contextResetModal.loading = true;
        st.contextResetModal.error = null;
        renderLauncherFromCache();
        try {
          const data = await getLauncherContextResetStatus(runId);
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.loading = false;
            st.contextResetModal.statusData = data;
            st.contextResetModal.canReset = Boolean(data.can_context_reset);
            if (data.disabled_reason) st.contextResetModal.disabledReason = data.disabled_reason;
          }
        } catch (err) {
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.loading = false;
            st.contextResetModal.error = (err && err.message) || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      requestContextReset: async (runId) => {
        if (!st.contextResetModal || st.contextResetModal.sending || !st.contextResetModal.canReset) return;
        st.contextResetModal.sending = true;
        st.contextResetModal.error = null;
        renderLauncherFromCache();
        try {
          const data = await postLauncherContextReset({ run_id: runId, action: "request" });
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.sending = false;
            st.contextResetModal.statusData = data;
          }
          st.toast = { kind: "ok", text: `已为 ${runId} 登记安全清空对话请求（当前状态：${data.state || "pending"}）` };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "清空对话需要操作口令，请先在顶部解锁";
          }
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.sending = false;
            st.contextResetModal.error = (err && err.message) || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
      cancelContextReset: async (runId, requestId) => {
        if (!st.contextResetModal || st.contextResetModal.sending) return;
        st.contextResetModal.sending = true;
        st.contextResetModal.error = null;
        renderLauncherFromCache();
        try {
          const data = await postLauncherContextReset({ run_id: runId, action: "cancel", request_id: requestId });
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.sending = false;
            st.contextResetModal.statusData = data;
          }
          st.toast = { kind: "ok", text: `已撤回 ${runId} 的待生效清空对话请求` };
          const jSeq = ++launcherJobsSeq;
          const jobs = await getLauncherJobs().catch(() => st.jobsData);
          if (jSeq === launcherJobsSeq) st.jobsData = jobs;
        } catch (err) {
          if (err && err.status === 401) {
            st.auth.unlocked = false;
            st.auth.error = "撤回清空需要操作口令，请先在顶部解锁";
          }
          if (st.contextResetModal && st.contextResetModal.runId === runId) {
            st.contextResetModal.sending = false;
            st.contextResetModal.error = (err && err.message) || String(err);
          }
        }
        if (parseRoute().view === "launcher") renderLauncherFromCache();
      },
    },
    nowEpoch
  );
}

async function toggleResearchReport(runId, filename, rerenderFn) {
  if (!runId || !filename) return;
  const key = `${runId}:::${filename}`;
  if (uiState.openResearchKey === key) {
    uiState.openResearchKey = null;
    rerenderFn();
    return;
  }
  uiState.openResearchKey = key;
  const cached = uiState.researchCache[key];
  if (cached && (cached.content || cached.loading)) {
    rerenderFn();
    return;
  }
  uiState.researchCache[key] = { loading: true };
  rerenderFn();
  try {
    const payload = await getRunResearchReport(runId, filename);
    uiState.researchCache[key] = payload;
  } catch (err) {
    uiState.researchCache[key] = { error: err.message || String(err) };
  }
  rerenderFn();
}

function rerenderActiveAiSummaryView(runId = null) {
  const cur = parseRoute();
  if (cur.view === "detail" && (!runId || cur.runId === runId)) {
    renderDetailFromCache(cur.runId);
    loadLogs(cur.runId, false);
  } else if (cur.view === "overview") {
    renderOverviewFromCache();
  }
}

async function hydrateRunAiSummaryCache(runId) {
  if (!runId) return;
  const existing = uiState.runAiSummaryCache[runId];
  if (existing && existing.loading) return;
  try {
    const payload = await getRunAiSummary(runId);
    const cur = uiState.runAiSummaryCache[runId] || {};
    if (cur.loading) return;
    uiState.runAiSummaryCache[runId] = {
      ...cur,
      loading: false,
      error: null,
      data: payload,
      hydrated: true,
    };
    rerenderActiveAiSummaryView(runId);
  } catch {
    // Cache hydration is best-effort and never triggers LLM calls.
  }
}

async function triggerRunAiSummary(runId, refresh = false) {
  if (!runId) return;
  const prev = uiState.runAiSummaryCache[runId] || {};
  if (prev.loading) return;
  uiState.runAiSummaryCache[runId] = {
    ...prev,
    open: true,
    loading: true,
    error: null,
  };
  rerenderActiveAiSummaryView(runId);
  try {
    const payload = await generateRunAiSummary(runId, refresh);
    uiState.runAiSummaryCache[runId] = {
      open: true,
      loading: false,
      error: null,
      data: payload,
      hydrated: true,
    };
  } catch (err) {
    uiState.runAiSummaryCache[runId] = {
      ...prev,
      open: true,
      loading: false,
      error: (err && err.message) || "ai_summary_upstream_failed",
    };
  }
  rerenderActiveAiSummaryView(runId);
}

async function toggleGen2RunAiSummary(runId) {
  if (!runId) return;
  const prev = uiState.runAiSummaryCache[runId] || {};
  if (prev.open) {
    uiState.runAiSummaryCache[runId] = { ...prev, open: false };
    rerenderActiveAiSummaryView(runId);
    return;
  }
  if (prev.data && prev.data.summary) {
    uiState.runAiSummaryCache[runId] = { ...prev, open: true };
    rerenderActiveAiSummaryView(runId);
    hydrateRunAiSummaryCache(runId);
    return;
  }
  await triggerRunAiSummary(runId, false);
}

async function triggerOverviewRunningAiSummary(refresh = false) {
  const cur = uiState.overviewRunningAiSummary;
  if (cur.loading) return;
  uiState.overviewRunningAiSummary = {
    ...cur,
    loading: true,
    error: null,
    collapsed: false,
  };
  rerenderActiveAiSummaryView();
  try {
    const payload = await generateOverviewRunningAiSummary(refresh);
    uiState.overviewRunningAiSummary = {
      loading: false,
      error: null,
      data: payload,
      collapsed: false,
    };
  } catch (err) {
    uiState.overviewRunningAiSummary = {
      ...cur,
      loading: false,
      error: (err && err.message) || "ai_summary_upstream_failed",
      collapsed: false,
    };
  }
  rerenderActiveAiSummaryView();
}

function renderDetailFromCache(runId) {
  if (!uiState.lastDetail) return;
  renderDetail(appEl, uiState.lastDetail, uiState, {
    applyHtml,
    goOverview: () => {
      window.location.hash = "#/";
    },
    generateRunAiSummary: (rid, refresh = false) => triggerRunAiSummary(rid, refresh),
    setDeliveryOnly: (checked) => {
      uiState.deliveryOnly = checked;
      renderDetailFromCache(runId);
      loadLogs(runId, false);
    },
    setCandView: (mode) => {
      uiState.detailCandView = mode === "list" ? "list" : "tree";
      renderDetailFromCache(runId);
      loadLogs(runId, false);
    },
    setLogSource: (src) => {
      uiState.logSource = src;
      renderDetailFromCache(runId);
      loadLogs(runId, true);
    },
    reloadLogs: () => loadLogs(runId, true),
    toggleResearchReport: (rid, filename) =>
      toggleResearchReport(rid, filename, () => {
        const cur = parseRoute();
        if (cur.view === "detail" && cur.runId === runId) {
          renderDetailFromCache(runId);
          loadLogs(runId, false);
        }
      }),
  });
}

function renderStrategyFromCache() {
  const src = uiState.lastStrategyOverview || uiState.lastOverview;
  if (!src) return;
  const focusCtx = getFocusContext(src);
  const strategyHandlers = {
    applyHtml,
    focusPool: focusCtx.pool,
    activeFocus: focusCtx.activeFocus,
    openFocusDrawer,
    toggleFocusSlug,
    selectFocusPreset,
    selectStrategyComp: (slug) => {
      if (uiState.strategySelectedSlug === slug) return;
      uiState.strategySelectedSlug = slug;
      const patched = patchStrategySelection(appEl, src, uiState, strategyHandlers, slug);
      if (!patched) {
        renderStrategyFromCache();
      } else if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(updateScrollProgress);
      }
      const cur = src.summaries && src.summaries[slug];
      if (!cur || (!cur.ready && !cur.generating)) {
        triggerCompetitionSummary(slug, false);
      } else if (cur.generating) {
        scheduleSummaryPoll();
      }
    },
    setStrategySort: (mode) => {
      uiState.strategySort = mode || "urgency";
      renderStrategyFromCache();
    },
    toggleStrategyEgguo: () => {
      uiState.strategyIncludeEgguo = !uiState.strategyIncludeEgguo;
      uiState.strategyScope = uiState.strategyIncludeEgguo ? "egguo" : "board";
      renderStrategyFromCache();
    },
    setStrategyScope: (scope) => {
      const next = scope || "board";
      uiState.strategyScope = next;
      uiState.strategyIncludeEgguo = next === "egguo";
      uiState.strategySelectedSlug = null;
      renderStrategyFromCache();
    },
    openCompetition: (slug) => {
      uiState.openCompareComps = new Set([slug]);
      window.location.hash = "#/compare";
    },
    refreshSummary: (slug) => {
      triggerCompetitionSummary(slug, true);
    },
    toggleExcludeComp: (slug) => {
      if (!slug) return;
      toggleFocusSlug(slug);
    },
    clearExcludedComps: () => {
      selectFocusPreset("board");
    },
  };
  uiState.lastStrategyHandlers = strategyHandlers;
  renderStrategy(appEl, src, uiState, strategyHandlers);
}

function renderQuotaFromCache() {
  const src = uiState.lastStrategyOverview || uiState.lastOverview;
  if (!src) return;
  renderQuota(appEl, src, uiState, {
    applyHtml,
    setQuotaFilter: (f) => {
      uiState.quotaFilter = f || "all";
      renderQuotaFromCache();
    },
    setQuotaSort: (s) => {
      uiState.quotaSort = s || "rem_asc";
      renderQuotaFromCache();
    },
    toggleQuotaEgguo: () => {
      uiState.quotaIncludeEgguo = !uiState.quotaIncludeEgguo;
      uiState.quotaScope = uiState.quotaIncludeEgguo ? "egguo" : "board";
      renderQuotaFromCache();
    },
    setQuotaScope: (scope) => {
      const next = scope || "board";
      uiState.quotaScope = next;
      uiState.quotaIncludeEgguo = next === "egguo";
      renderQuotaFromCache();
    },
    toggleQuotaRow: (slug) => {
      if (uiState.openQuotaSlugs.has(slug)) uiState.openQuotaSlugs.delete(slug);
      else uiState.openQuotaSlugs.add(slug);
      renderQuotaFromCache();
    },
    openCompetition: (slug) => {
      uiState.openCompareComps = new Set([slug]);
      window.location.hash = "#/compare";
    },
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
  });
}

function renderCompareFromCache() {
  if (!uiState.lastCompare) return;
  renderCompare(appEl, uiState.lastCompare, uiState, {
    applyHtml,
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
    toggleArena: (slug, comps) => {
      if (!uiState.openCompareComps) {
        const anyActive = comps.some((c) => getCompRunningCount(c) > 0);
        uiState.openCompareComps = new Set(
          comps
            .filter((c, idx) => (anyActive ? getCompRunningCount(c) > 0 : idx === 0))
            .map((c) => c.competition)
        );
      }
      if (uiState.openCompareComps.has(slug)) uiState.openCompareComps.delete(slug);
      else uiState.openCompareComps.add(slug);
      renderCompareFromCache();
    },
    setCompareWindow: (w) => {
      uiState.compareWindow = w;
      refreshNow(true);
    },
  });
}

function renderEvolutionFromCache() {
  if (!uiState.lastEvolution) return;
  renderEvolution(appEl, uiState.lastEvolution, uiState, {
    applyHtml,
    setEvolutionWindow: (w) => {
      uiState.evolutionWindow = w;
      refreshNow(true);
    },
    toggleEvolutionGen: (gid) => {
      if (uiState.openEvolutionGens.has(gid)) uiState.openEvolutionGens.delete(gid);
      else uiState.openEvolutionGens.add(gid);
      renderEvolutionFromCache();
    },
    toggleGen1Evo: () => {
      uiState.gen1EvoOpen = !uiState.gen1EvoOpen;
      renderEvolutionFromCache();
    },
    openGen2Notes,
    openGen2Bundle,
    openLauncherAction,
    setEvolutionResearchComp: (slug) => {
      uiState.evolutionResearchComp = slug || "";
      renderEvolutionFromCache();
    },
    openCompetition: (slug) => {
      uiState.openCompareComps = new Set([slug]);
      window.location.hash = "#/compare";
    },
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
    toggleResearchReport: (rid, filename) =>
      toggleResearchReport(rid, filename, () => {
        if (parseRoute().view === "evolution") {
          renderEvolutionFromCache();
        }
      }),
  });
}

function renderMleBenchFromCache() {
  if (!uiState.lastMleBench && !uiState.lastBenchLedger) return;
  const activeEl = document.activeElement;
  const keepFocusId = activeEl && activeEl.id === "ledger-search" ? activeEl.id : "";
  const selStart = keepFocusId ? activeEl.selectionStart : null;
  const selEnd = keepFocusId ? activeEl.selectionEnd : null;

  renderMleBench(appEl, uiState.lastMleBench || {}, uiState, {
    applyHtml,
    ledgerData: uiState.lastBenchLedger,
    setBenchSubView: (view) => {
      uiState.benchSubView = view === "ledger" ? "ledger" : "mlebench";
      renderMleBenchFromCache();
    },
    setMleBatchFilter: (bk) => {
      uiState.mleBatchFilter = bk || "";
      renderMleBenchFromCache();
    },
    setMleTaskFilter: (fk) => {
      uiState.mleTaskFilter = fk || "all";
      renderMleBenchFromCache();
    },
    toggleMleTask: (slug) => {
      if (uiState.openMleTasks.has(slug)) uiState.openMleTasks.delete(slug);
      else uiState.openMleTasks.add(slug);
      renderMleBenchFromCache();
    },
    setLedgerBenchmark: (bm) => {
      uiState.ledgerBenchmarkFilter = uiState.ledgerBenchmarkFilter === bm ? "" : bm || "";
      uiState.ledgerRecordsLimit = 100;
      renderMleBenchFromCache();
    },
    setLedgerPurity: (p) => {
      uiState.ledgerPurityFilter = uiState.ledgerPurityFilter === p ? "" : p || "";
      uiState.ledgerRecordsLimit = 100;
      renderMleBenchFromCache();
    },
    setLedgerCampaign: (cid) => {
      uiState.ledgerCampaignFilter = uiState.ledgerCampaignFilter === cid ? "" : cid || "";
      uiState.ledgerRecordsLimit = 100;
      renderMleBenchFromCache();
    },
    setLedgerSearch: (q) => {
      uiState.ledgerSearch = q || "";
      uiState.ledgerRecordsLimit = 100;
      renderMleBenchFromCache();
    },
    resetLedgerFilters: () => {
      uiState.ledgerBenchmarkFilter = "";
      uiState.ledgerPurityFilter = "";
      uiState.ledgerCampaignFilter = "";
      uiState.ledgerSearch = "";
      uiState.ledgerRecordsLimit = 100;
      renderMleBenchFromCache();
    },
    toggleLedgerCampaign: (cid) => {
      if (!cid) return;
      if (uiState.openLedgerCampaigns.has(cid)) uiState.openLedgerCampaigns.delete(cid);
      else uiState.openLedgerCampaigns.add(cid);
      renderMleBenchFromCache();
    },
    setLedgerRecordsLimit: (limit) => {
      uiState.ledgerRecordsLimit = limit;
      renderMleBenchFromCache();
    },
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
  });

  if (keepFocusId) {
    const input = document.getElementById(keepFocusId);
    if (input) {
      input.focus();
      if (selStart !== null && selEnd !== null) {
        input.setSelectionRange(selStart, selEnd);
      }
    }
  }
}

async function refreshNow(userInitiated = false) {
  if (loading && !userInitiated) return;
  const mySeq = ++routeFetchSeq;
  loading = true;
  updateStatusText();
  const route = parseRoute();
  const routeKey = `${route.view}:${route.runId || ""}:${route.standingsGroup || ""}`;
  const routeChanged = routeKey !== uiState.lastRouteKey;
  uiState.lastRouteKey = routeKey;
  if (route.view === "overview" && route.standingsGroup) {
    uiState.standingsGroup = route.standingsGroup;
  }
  updateNav(route);
  refreshPhanthyQuota(false);
  refreshPiUltraStatus(Boolean(userInitiated));

  try {
    if (route.view === "experiments") {
      stopSummaryPoll();
      await refreshExperiments(appEl, route.runId, () => mySeq === routeFetchSeq);
    } else if (route.view === "overview") {
      const ov = await getOverview(uiState.window);
      if (mySeq !== routeFetchSeq) return;
      uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      renderOverviewFromCache();
      if (getGeneratingOpenSlugs().length) scheduleSummaryPoll();
      if (hasActiveHarvestJobs()) scheduleHarvestPoll();
      if (routeChanged) restoreExperimentOrigin();
    } else if (route.view === "detail") {
      stopSummaryPoll();
      const [detail, ov] = await Promise.all([
        getRunDetail(route.runId),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      if (mySeq !== routeFetchSeq) return;
      uiState.lastDetail = detail;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
        updateBasementChrome(ov);
      }
      renderDetailFromCache(route.runId);
      hydrateRunAiSummaryCache(route.runId);
      if (routeChanged) window.scrollTo(0, 0);
      await loadLogs(route.runId, routeChanged);
    } else if (route.view === "strategy") {
      const ov = await getOverview("all");
      if (mySeq !== routeFetchSeq) return;
      uiState.lastStrategyOverview = ov;
      if (!uiState.lastOverview) uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      updateBasementChrome(ov);
      renderStrategyFromCache();
      if (getGeneratingOpenSlugs().length) scheduleSummaryPoll();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "quota") {
      stopSummaryPoll();
      const ov = await getOverview("all");
      if (mySeq !== routeFetchSeq) return;
      uiState.lastStrategyOverview = ov;
      if (!uiState.lastOverview) uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      updateBasementChrome(ov);
      renderQuotaFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "compare") {
      stopSummaryPoll();
      const [cmp, ov] = await Promise.all([
        getCompare(uiState.compareWindow),
        getOverview(uiState.window),
      ]);
      if (mySeq !== routeFetchSeq) return;
      uiState.lastCompare = cmp;
      uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      updateBasementChrome(ov);
      renderCompareFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "evolution") {
      stopSummaryPoll();
      const [evo, ov] = await Promise.all([
        getEvolution(uiState.evolutionWindow),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      if (mySeq !== routeFetchSeq) return;
      uiState.lastEvolution = evo;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
        updateBasementChrome(ov);
      }
      renderEvolutionFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "mlebench") {
      stopSummaryPoll();
      if (route.subView) {
        uiState.benchSubView = route.subView;
      }
      const [mle, ledger, ov] = await Promise.all([
        getMleBench(),
        getBenchLedger().catch(() => null),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      if (mySeq !== routeFetchSeq) return;
      uiState.lastMleBench = mle;
      if (ledger) uiState.lastBenchLedger = ledger;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
        updateBasementChrome(ov);
      }
      renderMleBenchFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "launcher") {
      stopSummaryPoll();
      const st = uiState.launcher;
      const needCatalog = !st.catalog || userInitiated;
      const catSeq = ++launcherCatalogSeq;
      const jobSeq = ++launcherJobsSeq;
      const [cat, jobs, auth, alerts, ov] = await Promise.all([
        needCatalog ? getLauncherCatalog(userInitiated) : Promise.resolve(st.catalog),
        getLauncherJobs(),
        getLauncherAuth().catch(() => null),
        getLauncherAlerts().catch(() => st.alertsData),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      if (mySeq !== routeFetchSeq || parseRoute().view !== "launcher") return;
      if (catSeq === launcherCatalogSeq) {
        st.catalog = cat;
        mergeCatalogPiUltraSnapshot(cat);
        if (cat && cat.views) syncServerViewsToState(st, cat.views);
        if (cat && Array.isArray(cat.templates)) st.templates = cat.templates;
      }
      if (jobSeq === launcherJobsSeq) st.jobsData = jobs;
      if (alerts) st.alertsData = alerts;
      if (auth) {
        st.auth.auth_required = auth.auth_required !== false;
        st.auth.loopback_only = Boolean(auth.loopback_only);
        st.auth.configured = Boolean(auth.configured);
        st.auth.unlocked = Boolean(auth.unlocked);
      }
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
        updateBasementChrome(ov);
      }
      ensureLauncherSelection(st);
      if (st.pendingPrefill) {
        applyLauncherPrefill(st, st.pendingPrefill);
        st.pendingPrefill = null;
      }
      const mustRender = routeChanged || !appEl.querySelector(".ln-page");
      if (mustRender || (!st.drawerOpen && !st.noteModal && !st.stopModal && !st.mainAckModal && !st.contextResetModal)) {
        renderLauncherFromCache();
      }
      if (routeChanged) restoreExperimentOrigin();
    }
    lastFetchAt = Date.now();
  } catch (err) {
    if (mySeq === routeFetchSeq) {
      applyHtml(appEl, `<div class="plate error-box">加载失败: ${escapeHtml(err.message || String(err))}</div>`);
    }
  } finally {
    if (mySeq === routeFetchSeq) {
      loading = false;
      countdown = REFRESH_INTERVAL_SEC;
      updateStatusText();
    }
  }
}

btnRefresh.addEventListener("click", () => refreshNow(true));
if (piUltraPillEl) {
  piUltraPillEl.addEventListener("click", () => refreshPiUltraStatus(true));
  piUltraPillEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      refreshPiUltraStatus(true);
    }
  });
}

btnPause?.addEventListener("click", () => {
  uiState.paused = !uiState.paused;
  updateLiveDot(uiState.lastOverview && uiState.lastOverview.summary);
  if (!uiState.paused) {
    countdown = REFRESH_INTERVAL_SEC;
    refreshNow(true);
  } else {
    updateStatusText();
  }
});

window.addEventListener("hashchange", () => {
  closeNavMoreMenu();
  uiState.harvestModal = null;
  stopHarvestPoll();
  refreshNow(true);
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeSkinPopover();
    closeNavMoreMenu();
    closeFocusDrawer();
    closeNotesDrawer();
    closeBundleDrawer();
    if (uiState.launcher.drawerOpen || uiState.launcher.noteModal || uiState.launcher.stopModal || uiState.launcher.contextResetModal) {
      uiState.launcher.drawerOpen = false;
      uiState.launcher.noteModal = null;
      uiState.launcher.stopModal = null;
      uiState.launcher.contextResetModal = null;
      if (parseRoute().view === "launcher") renderLauncherFromCache();
    }
    if (uiState.harvestModal && !uiState.harvestModal.submitting) {
      uiState.harvestModal = null;
      renderOverviewFromCache();
    }
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    updateStatusText();
  } else if (!uiState.paused && Date.now() - lastFetchAt > 15000) {
    refreshNow(false);
  } else {
    updateStatusText();
  }
});

if (!(typeof globalThis !== "undefined" && globalThis.__RSI_BOARD_TEST_NO_BOOT__)) {
  setInterval(() => {
    if (uiState.paused || document.visibilityState === "hidden" || loading) return;
    countdown -= 1;
    if (countdown <= 0) {
      if (isUserReadingBusy()) {
        countdown = 3;
        updateStatusText();
        return;
      }
      refreshNow(false);
    } else {
      updateStatusText();
    }
  }, 1000);

  initTheme();
  updateStatusText();
  refreshNow(false);
}
