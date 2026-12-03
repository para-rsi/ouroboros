import {
  getBenchLedger,
  getCompare,
  getCompetitionSummary,
  getEvolution,
  getHarvestJobs,
  getMleBench,
  getOverview,
  getRunDetail,
  getRunLogs,
  getRunResearchReport,
  submitHarvest,
} from "./api.js";
import { renderCompare, renderQuota, renderStrategy } from "./compare.js";
import { renderDetail, renderLogBox } from "./detail.js";
import { renderEvolution } from "./evolution.js";
import { escapeHtml } from "./format.js";
import { renderMleBench } from "./mlebench.js";
import { renderOverview } from "./overview.js";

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
const tabDetail = document.getElementById("tab-detail");
const btnRefresh = document.getElementById("btn-refresh");
const styleCtlEl = document.getElementById("style-ctl");
const fsCtlEl = document.getElementById("fs-ctl");

const STYLE_IDS = new Set([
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
]);
const LEGACY_STYLE_MAP = {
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
const MAIN_HV_ACTIVE_PHASES = new Set([
  "queued",
  "dataset_push",
  "dataset_wait",
  "kernel_push",
  "kernel_wait",
  "submit_pending",
  "score_wait",
]);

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
  strategyScope: "board",
  quotaFilter: "all",
  quotaSort: "rem_asc",
  quotaIncludeEgguo: false,
  quotaScope: "board",
  openQuotaSlugs: new Set(),
  harvestPendingOpen: false,
  harvestModal: null,
  evolutionWindow: "all",
  lastEvolution: null,
  openEvolutionGens: new Set(),
  evolutionResearchComp: "",
  openResearchKey: null,
  researchCache: {},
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
};

let countdown = REFRESH_INTERVAL_SEC;
let loading = false;
let lastFetchAt = 0;
let lastUserInteractAt = 0;
let summaryPollTimer = null;
let harvestPollTimer = null;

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

function hasActiveHarvestJobs() {
  const jobs = (uiState.lastOverview && uiState.lastOverview.harvest_jobs) || [];
  return jobs.some((j) => MAIN_HV_ACTIVE_PHASES.has(j.phase));
}

function scheduleHarvestPoll() {
  if (harvestPollTimer || !hasActiveHarvestJobs()) return;
  harvestPollTimer = setTimeout(async () => {
    harvestPollTimer = null;
    if (document.visibilityState === "hidden") return;
    if (!hasActiveHarvestJobs()) return;
    const prevActive = new Set(
      ((uiState.lastOverview && uiState.lastOverview.harvest_jobs) || [])
        .filter((j) => MAIN_HV_ACTIVE_PHASES.has(j.phase))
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
    if (v === "strategy") renderStrategyFromCache();
    else if (v === "overview") renderOverviewFromCache();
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

window.addEventListener(
  "scroll",
  () => {
    lastUserInteractAt = Date.now();
  },
  { passive: true }
);

function isUserReadingBusy() {
  if (uiState.harvestModal) return true;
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

function applyStyle(style, isAuto) {
  const eff = STYLE_IDS.has(style) ? style : "paper";
  document.documentElement.setAttribute("data-theme", eff);
  document.documentElement.setAttribute("data-style-auto", isAuto ? "1" : "0");
  document.documentElement.setAttribute("data-host-dark", detectHostDark() ? "1" : "0");
  if (styleCtlEl) {
    styleCtlEl.querySelectorAll("button[data-style]").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-style") === eff));
    });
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
  const savedStyle = normalizeStyle(
    localStorage.getItem("rsi-board-style") || localStorage.getItem("rsi-board-theme")
  );
  if (queryStyle) {
    applyStyle(queryStyle, false);
  } else if (savedStyle) {
    applyStyle(savedStyle, false);
  } else {
    applyStyle("paper", true);
  }

  const queryFs = getQueryFs();
  const savedFs = (localStorage.getItem("rsi-board-fs") || "").trim().toLowerCase();
  applyFontScale(queryFs || (FS_IDS.has(savedFs) ? savedFs : "m"));

  if (styleCtlEl) {
    styleCtlEl.querySelectorAll("button[data-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pick = btn.getAttribute("data-style");
        if (!STYLE_IDS.has(pick)) return;
        try {
          localStorage.setItem("rsi-board-style", pick);
          localStorage.removeItem("rsi-board-theme");
        } catch {
          // ignore
        }
        applyStyle(pick, false);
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

  new MutationObserver(() => {
    document.documentElement.setAttribute("data-host-dark", detectHostDark() ? "1" : "0");
  }).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["style"],
  });
}

function parseRoute() {
  const hash = window.location.hash || "#/";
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
  if (hash.startsWith("#/group/")) {
    const gid = decodeURIComponent(hash.slice("#/group/".length)).trim();
    if (gid) return { view: "overview", runId: null, standingsGroup: gid };
  }
  return { view: "overview", runId: null };
}

function updateNav(route) {
  tabOverview.classList.toggle("active", route.view === "overview");
  if (tabStrategy) tabStrategy.classList.toggle("active", route.view === "strategy");
  if (tabQuota) tabQuota.classList.toggle("active", route.view === "quota");
  tabCompare.classList.toggle("active", route.view === "compare");
  if (tabEvolution) tabEvolution.classList.toggle("active", route.view === "evolution");
  if (tabMleBench) tabMleBench.classList.toggle("active", route.view === "mlebench");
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

function updateLiveDot(summary) {
  if (!liveDotEl) return;
  if (uiState.paused) {
    liveDotEl.style.background = "var(--rb-fg-3)";
    liveDotEl.classList.remove("pulsing");
    return;
  }
  if (!summary) return;
  const hasCrit = (summary.live_critical_count ?? 0) > 0;
  const hasWarn = (summary.live_warning_count ?? 0) > 0;
  const active = (summary.active_count ?? 0) > 0;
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

  renderOverview(appEl, uiState.lastOverview, uiState, {
    applyHtml,
    openRun: (rid) => {
      window.location.hash = `#/run/${encodeURIComponent(rid)}`;
    },
    openCompetition: (slug) => {
      uiState.openCompareComps = new Set([slug]);
      window.location.hash = "#/compare";
    },
    toggleSummary: (slug) => {
      if (uiState.openSummarySlugs.has(slug)) {
        uiState.openSummarySlugs.delete(slug);
        renderOverviewFromCache();
        return;
      }
      uiState.openSummarySlugs.add(slug);
      renderOverviewFromCache();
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
      if (!slug) return;
      if (uiState.excludedComps.has(slug)) uiState.excludedComps.delete(slug);
      else uiState.excludedComps.add(slug);
      saveExcludedComps(uiState.excludedComps);
      renderOverviewFromCache();
    },
    clearExcludedComps: () => {
      uiState.excludedComps.clear();
      saveExcludedComps(uiState.excludedComps);
      renderOverviewFromCache();
    },
    toggleHarvestPending: () => {
      uiState.harvestPendingOpen = !uiState.harvestPendingOpen;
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
      uiState.harvestModal = {
        item,
        tier,
        retry: Boolean(retry),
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
        if (uiState.lastOverview && err && err.payload && err.payload.job) {
          const prev = Array.isArray(uiState.lastOverview.harvest_jobs) ? uiState.lastOverview.harvest_jobs : [];
          const j = err.payload.job;
          uiState.lastOverview.harvest_jobs = [j, ...prev.filter((x) => x.job_id !== j.job_id)];
        }
        m.submitting = false;
        m.error = code;
        renderOverviewFromCache();
      }
    },
    setStandingsGroup: (gid, scrollToBoard = false) => {
      uiState.standingsGroup = gid || "board";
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

function renderDetailFromCache(runId) {
  if (!uiState.lastDetail) return;
  renderDetail(appEl, uiState.lastDetail, uiState, {
    applyHtml,
    goOverview: () => {
      window.location.hash = "#/";
    },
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
  renderStrategy(appEl, src, uiState, {
    applyHtml,
    selectStrategyComp: (slug) => {
      uiState.strategySelectedSlug = slug;
      renderStrategyFromCache();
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
      if (uiState.excludedComps.has(slug)) uiState.excludedComps.delete(slug);
      else uiState.excludedComps.add(slug);
      saveExcludedComps(uiState.excludedComps);
      if (uiState.strategySelectedSlug === slug && uiState.excludedComps.has(slug)) {
        uiState.strategySelectedSlug = null;
      }
      renderStrategyFromCache();
    },
    clearExcludedComps: () => {
      uiState.excludedComps.clear();
      saveExcludedComps(uiState.excludedComps);
      renderStrategyFromCache();
    },
  });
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
        const anyActive = comps.some((c) => c.active_count > 0);
        uiState.openCompareComps = new Set(
          comps
            .filter((c, idx) => (anyActive ? c.active_count > 0 : idx === 0))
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
  if (loading) return;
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

  try {
    if (route.view === "overview") {
      const ov = await getOverview(uiState.window);
      uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      renderOverviewFromCache();
      if (getGeneratingOpenSlugs().length) scheduleSummaryPoll();
      if (hasActiveHarvestJobs()) scheduleHarvestPoll();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "detail") {
      stopSummaryPoll();
      const [detail, ov] = await Promise.all([
        getRunDetail(route.runId),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      uiState.lastDetail = detail;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
      }
      renderDetailFromCache(route.runId);
      if (routeChanged) window.scrollTo(0, 0);
      await loadLogs(route.runId, routeChanged);
    } else if (route.view === "strategy") {
      const ov = await getOverview("all");
      uiState.lastStrategyOverview = ov;
      if (!uiState.lastOverview) uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      renderStrategyFromCache();
      if (getGeneratingOpenSlugs().length) scheduleSummaryPoll();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "quota") {
      stopSummaryPoll();
      const ov = await getOverview("all");
      uiState.lastStrategyOverview = ov;
      if (!uiState.lastOverview) uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      renderQuotaFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "compare") {
      stopSummaryPoll();
      const [cmp, ov] = await Promise.all([
        getCompare(uiState.compareWindow),
        getOverview(uiState.window),
      ]);
      uiState.lastCompare = cmp;
      uiState.lastOverview = ov;
      updateLiveDot(ov.summary);
      renderCompareFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    } else if (route.view === "evolution") {
      stopSummaryPoll();
      const [evo, ov] = await Promise.all([
        getEvolution(uiState.evolutionWindow),
        uiState.lastOverview ? Promise.resolve(uiState.lastOverview) : getOverview(uiState.window),
      ]);
      uiState.lastEvolution = evo;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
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
      uiState.lastMleBench = mle;
      if (ledger) uiState.lastBenchLedger = ledger;
      if (ov && ov.summary) {
        uiState.lastOverview = ov;
        updateLiveDot(ov.summary);
      }
      renderMleBenchFromCache();
      if (routeChanged) window.scrollTo(0, 0);
    }
    lastFetchAt = Date.now();
  } catch (err) {
    applyHtml(appEl, `<div class="plate error-box">加载失败: ${escapeHtml(err.message || String(err))}</div>`);
  } finally {
    loading = false;
    countdown = REFRESH_INTERVAL_SEC;
    if (userInitiated && uiState.paused) {
      // Keep paused state on manual refresh
    }
    updateStatusText();
  }
}

btnRefresh.addEventListener("click", () => refreshNow(true));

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
  uiState.harvestModal = null;
  stopHarvestPoll();
  refreshNow(true);
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && uiState.harvestModal && !uiState.harvestModal.submitting) {
    uiState.harvestModal = null;
    renderOverviewFromCache();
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
