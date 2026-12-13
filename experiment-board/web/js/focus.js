import {
  escapeHtml,
  fmtCompactScore,
  fmtScoreLatency,
  getRankPctInfo,
  isScoreStrictlyBetter,
  shortComp,
} from "./format.js?v=20261213-336-337";

const FOCUS_STORAGE_KEY = "rsi-board-focus-v1";
const LEGACY_EXCLUDED_KEY = "rsi-board-excluded-comps";

export const FOCUS_PRESETS = [
  { id: "board", label: "全部主榜", shortLabel: "主榜" },
  { id: "curated", label: "精选新题", shortLabel: "精选" },
  { id: "all", label: "全量追踪", shortLabel: "全量" },
  { id: "urgent14", label: "14 天临门", shortLabel: "14天临门" },
  { id: "beat_os", label: "已超开源", shortLabel: "已超开源" },
  { id: "actionable", label: "待提交 / 运行中", shortLabel: "待提/在跑" },
];

const PRESET_IDS = new Set(FOCUS_PRESETS.map((p) => p.id));

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function parseDeadlineDaysLeft(deadline, ended, nowEpoch) {
  if (ended) return 0;
  if (!deadline) return null;
  const raw = String(deadline).trim();
  const iso = raw.includes("T") ? raw : raw.replace(" ", "T");
  const ms = Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (!Number.isFinite(ms)) return null;
  const nowMs = isFiniteNum(nowEpoch) ? nowEpoch * 1000 : Date.now();
  return (ms - nowMs) / 86400000;
}

export function formatShortDays(daysLeft, ended) {
  if (ended || (isFiniteNum(daysLeft) && daysLeft <= 0)) return "已截榜";
  if (!isFiniteNum(daysLeft)) return "长期";
  if (daysLeft < 1) return `剩 ${Math.max(1, Math.round(daysLeft * 24))}h`;
  if (daysLeft < 10) return `剩 ${daysLeft.toFixed(1).replace(/\.0$/, "")}d`;
  return `剩 ${Math.round(daysLeft)}d`;
}

export function loadFocusState() {
  const def = {
    mode: "preset",
    presetId: "board",
    customSlugs: [],
    activeSavedId: null,
    savedGroups: [],
    migratedLegacyExcluded: null,
  };
  try {
    const raw = localStorage.getItem(FOCUS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        const mode = ["preset", "custom", "saved"].includes(parsed.mode) ? parsed.mode : "preset";
        const presetId = PRESET_IDS.has(parsed.presetId) ? parsed.presetId : "board";
        const customSlugs = Array.isArray(parsed.customSlugs)
          ? Array.from(new Set(parsed.customSlugs.filter((x) => typeof x === "string" && x.trim())))
          : [];
        const savedGroups = Array.isArray(parsed.savedGroups)
          ? parsed.savedGroups
              .filter((g) => g && typeof g.id === "string" && typeof g.name === "string" && Array.isArray(g.slugs))
              .map((g) => ({
                id: g.id,
                name: g.name.trim().slice(0, 24) || "未命名分组",
                slugs: Array.from(new Set(g.slugs.filter((x) => typeof x === "string" && x.trim()))),
              }))
          : [];
        const activeSavedId =
          typeof parsed.activeSavedId === "string" && savedGroups.some((g) => g.id === parsed.activeSavedId)
            ? parsed.activeSavedId
            : null;
        return {
          mode: mode === "saved" && !activeSavedId ? "preset" : mode,
          presetId,
          customSlugs,
          activeSavedId,
          savedGroups,
          migratedLegacyExcluded: null,
        };
      }
    }
    // Smoothly inspect legacy excludedComps on first load when focus state is absent
    const legacyRaw = localStorage.getItem(LEGACY_EXCLUDED_KEY);
    if (legacyRaw) {
      const arr = JSON.parse(legacyRaw);
      if (Array.isArray(arr) && arr.length) {
        def.migratedLegacyExcluded = arr.filter((x) => typeof x === "string" && x.trim());
      }
    }
  } catch {
    // ignore storage errors
  }
  return def;
}

export function saveFocusState(state) {
  try {
    const payload = {
      mode: state.mode || "preset",
      presetId: state.presetId || "board",
      customSlugs: Array.isArray(state.customSlugs) ? state.customSlugs : [],
      activeSavedId: state.activeSavedId || null,
      savedGroups: Array.isArray(state.savedGroups) ? state.savedGroups : [],
    };
    localStorage.setItem(FOCUS_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore storage errors
  }
}

export function buildUnifiedPool(data, nowEpoch) {
  const standings = Array.isArray(data && data.standings) ? data.standings : [];
  const curatedGroups = Array.isArray(data && data.curated_groups) ? data.curated_groups : [];
  const runs = Array.isArray(data && data.runs) ? data.runs : [];
  const hq = (data && data.harvest_queue) || {};
  const confirmedList = (Array.isArray(hq.confirmed) ? hq.confirmed : []).filter(
    (x) => x && x.source !== "mid_public" && !x.already_on_any_account
  );
  const pendingList = Array.isArray(hq.pending_verify) ? hq.pending_verify : [];

  const confirmedSet = new Set(confirmedList.map((x) => x && x.competition).filter(Boolean));
  const pendingSet = new Set(pendingList.map((x) => x && x.competition).filter(Boolean));
  const activeRunSet = new Set(
    runs
      .filter((r) => r && (r.effective_status === "running" || r.effective_status === "closeout" || r.effective_status === "crashed"))
      .map((r) => r.competition)
      .filter(Boolean)
  );

  const bySlug = new Map();
  const order = [];

  for (const s of standings) {
    if (!s || !s.competition) continue;
    const slug = s.competition;
    if (bySlug.has(slug)) continue;
    const isBoard = s.group === "board";
    const isEgguo = s.group === "egguo_other";
    const entry = {
      slug,
      shortName: shortComp(slug),
      title: s.title || slug,
      isBoard,
      isEgguo,
      isCurated: false,
      curatedMeta: null,
      standing: { ...s },
    };
    bySlug.set(slug, entry);
    order.push(slug);
  }

  for (const g of curatedGroups) {
    const allCur = []
      .concat(Array.isArray(g.medal_items) ? g.medal_items : [])
      .concat(Array.isArray(g.special_items) ? g.special_items : [])
      .concat(Array.isArray(g.items) ? g.items : []);
    for (const it of allCur) {
      if (!it || !it.competition) continue;
      const slug = it.competition;
      let entry = bySlug.get(slug);
      if (!entry) {
        entry = {
          slug,
          shortName: shortComp(slug),
          title: it.title || slug,
          isBoard: it.group === "board",
          isEgguo: it.group === "egguo_other",
          isCurated: true,
          curatedMeta: it,
          standing: { ...it },
        };
        bySlug.set(slug, entry);
        order.push(slug);
      } else {
        entry.isCurated = true;
        entry.curatedMeta = it;
        entry.standing = {
          ...it,
          ...entry.standing,
          curated_note: entry.standing.curated_note || it.curated_note,
          status_badge: entry.standing.status_badge || it.status_badge,
          prize_usd: entry.standing.prize_usd ?? it.prize_usd,
          awards_points: entry.standing.awards_points ?? it.awards_points,
          merger_deadline: entry.standing.merger_deadline || it.merger_deadline,
          closing_soon: entry.standing.closing_soon ?? it.closing_soon,
        };
      }
    }
  }

  const items = order.map((slug) => {
    const entry = bySlug.get(slug);
    const s = entry.standing;
    const dir = s.direction || "max";
    const daysLeft = parseDeadlineDaysLeft(s.deadline, s.ended, nowEpoch);
    const ended = Boolean(s.ended || (isFiniteNum(daysLeft) && daysLeft <= 0));
    const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
    const hasHarvestConfirmed = confirmedSet.has(slug);
    const hasHarvestPending = pendingSet.has(slug);
    const isActiveRun = activeRunSet.has(slug) || (s.active_count || 0) > 0;
    const rankInfo = getRankPctInfo(s.rank, s.total_teams);

    const sources = [];
    const sourceLabels = [];
    if (entry.isBoard) {
      sources.push("board");
      sourceLabels.push("主榜");
    }
    if (entry.isCurated) {
      sources.push("curated");
      sourceLabels.push("精选");
    }
    if (entry.isEgguo) {
      sources.push("egguo");
      sourceLabels.push("egguo");
    }
    if (!sources.length) {
      sources.push("other");
      sourceLabels.push("其他");
    }

    const enriched = {
      ...entry,
      dir,
      daysLeft,
      ended,
      beatOs,
      hasHarvestConfirmed,
      hasHarvestPending,
      isActiveRun,
      rankInfo,
      sources,
      sourceLabels,
      hasNumericLb: s.has_numeric_lb !== false || isFiniteNum(s.my_public),
    };
    bySlug.set(slug, enriched);
    return enriched;
  });

  const counts = {
    all: items.length,
    board: items.filter((x) => x.isBoard).length,
    curated: items.filter((x) => x.isCurated).length,
    egguo: items.filter((x) => x.isEgguo).length,
    urgent14: items.filter((x) => !x.ended && isFiniteNum(x.daysLeft) && x.daysLeft > 0 && x.daysLeft <= 14).length,
    beat_os: items.filter((x) => x.beatOs).length,
    actionable: items.filter((x) => x.hasHarvestConfirmed || x.hasHarvestPending || x.isActiveRun).length,
  };

  return { items, bySlug, counts };
}

export function getPresetSlugs(presetId, pool) {
  if (!pool || !Array.isArray(pool.items)) return [];
  if (presetId === "board") return pool.items.filter((x) => x.isBoard).map((x) => x.slug);
  if (presetId === "curated") return pool.items.filter((x) => x.isCurated).map((x) => x.slug);
  if (presetId === "all") return pool.items.map((x) => x.slug);
  if (presetId === "urgent14") {
    return pool.items
      .filter((x) => !x.ended && isFiniteNum(x.daysLeft) && x.daysLeft > 0 && x.daysLeft <= 14)
      .map((x) => x.slug);
  }
  if (presetId === "beat_os") return pool.items.filter((x) => x.beatOs).map((x) => x.slug);
  if (presetId === "actionable") {
    return pool.items
      .filter((x) => x.hasHarvestConfirmed || x.hasHarvestPending || x.isActiveRun)
      .map((x) => x.slug);
  }
  return pool.items.filter((x) => x.isBoard).map((x) => x.slug);
}

export function resolveActiveFocus(focusState, pool) {
  if (!pool || !Array.isArray(pool.items)) {
    return {
      mode: "preset",
      presetId: "board",
      activeSavedId: null,
      slugSet: new Set(),
      items: [],
      standings: [],
      label: "全部主榜",
      shortLabel: "主榜",
      isDefaultBoard: true,
      isCustomOrFiltered: false,
      isEmpty: true,
    };
  }

  // One-time migration from legacy excludedComps when user never configured Focus
  if (
    focusState &&
    Array.isArray(focusState.migratedLegacyExcluded) &&
    focusState.migratedLegacyExcluded.length > 0 &&
    focusState.mode === "preset" &&
    focusState.presetId === "board"
  ) {
    const excl = new Set(focusState.migratedLegacyExcluded);
    const boardSlugs = getPresetSlugs("board", pool).filter((s) => !excl.has(s));
    focusState.migratedLegacyExcluded = null;
    if (boardSlugs.length < pool.counts.board) {
      focusState.mode = "custom";
      focusState.customSlugs = boardSlugs;
      saveFocusState(focusState);
    }
  }

  const mode = (focusState && focusState.mode) || "preset";
  let slugs = [];
  let label = "全部主榜";
  let shortLabel = "主榜";
  let isDefaultBoard = false;
  let activeSavedId = null;

  if (mode === "saved") {
    const grp = (focusState.savedGroups || []).find((g) => g.id === focusState.activeSavedId);
    if (grp) {
      activeSavedId = grp.id;
      slugs = grp.slugs.filter((s) => pool.bySlug.has(s));
      label = grp.name;
      shortLabel = grp.name;
    } else {
      slugs = getPresetSlugs("board", pool);
      isDefaultBoard = true;
    }
  } else if (mode === "custom") {
    slugs = (focusState.customSlugs || []).filter((s) => pool.bySlug.has(s));
    label = "自定义 Focus";
    shortLabel = "自定义";
  } else {
    const pid = PRESET_IDS.has(focusState && focusState.presetId) ? focusState.presetId : "board";
    slugs = getPresetSlugs(pid, pool);
    const meta = FOCUS_PRESETS.find((p) => p.id === pid) || FOCUS_PRESETS[0];
    label = meta.label;
    shortLabel = meta.shortLabel;
    isDefaultBoard = pid === "board";
  }

  const slugSet = new Set(slugs);
  const items = pool.items.filter((x) => slugSet.has(x.slug));
  const standings = items.map((x) => x.standing);

  return {
    mode: isDefaultBoard ? "preset" : mode,
    presetId: focusState && focusState.presetId ? focusState.presetId : "board",
    activeSavedId,
    slugSet,
    items,
    standings,
    label,
    shortLabel,
    isDefaultBoard,
    isCustomOrFiltered: !isDefaultBoard,
    isEmpty: items.length === 0,
  };
}

function setSlotHtmlIfChanged(el, nextHtml) {
  if (!el || el.__lastHtml === nextHtml) return false;
  el.innerHTML = nextHtml;
  el.__lastHtml = nextHtml;
  return true;
}

export function renderFocusDrawer(container, pool, focusState, drawerUi, handlers) {
  if (!container) return;
  if (!drawerUi.open || !pool) {
    if (container.__fcMounted || container.__lastHtml !== "") {
      container.innerHTML = "";
      container.__lastHtml = "";
      container.__fcMounted = false;
      container.__fcListKey = "";
      container.__fcFilterKey = "";
      container.__fcPinnedSelected = null;
    }
    if (typeof document !== "undefined" && document.body) {
      document.body.classList.remove("fc-modal-open");
    }
    return;
  }

  container.__fcCtx = { handlers, drawerUi, pool, focusState, filteredSlugs: [] };
  if (typeof document !== "undefined" && document.body) {
    document.body.classList.add("fc-modal-open");
  }

  if (!container.__fcDelegatedBound) {
    container.__fcDelegatedBound = true;
    container.addEventListener("click", (e) => {
      const ctx = container.__fcCtx;
      if (!ctx) return;
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      if (target.id === "fc-backdrop" || target.closest("#fc-close") || target.closest("#fc-done")) {
        ctx.handlers.close();
        return;
      }
      const presetBtn = target.closest("[data-fc-preset]");
      if (presetBtn) {
        ctx.handlers.selectPreset(presetBtn.getAttribute("data-fc-preset"));
        return;
      }
      const delSavedBtn = target.closest("[data-fc-delete-saved]");
      if (delSavedBtn) {
        e.stopPropagation();
        ctx.handlers.deleteSaved(delSavedBtn.getAttribute("data-fc-delete-saved"));
        return;
      }
      const selSavedBtn = target.closest("[data-fc-select-saved]");
      if (selSavedBtn) {
        ctx.handlers.selectSaved(selSavedBtn.getAttribute("data-fc-select-saved"));
        return;
      }
      const srcBtn = target.closest("[data-fc-src]");
      if (srcBtn) {
        ctx.handlers.setSourceFilter(srcBtn.getAttribute("data-fc-src"));
        return;
      }
      if (target.closest("#fc-search-clear")) {
        const searchEl = container.querySelector("#fc-search");
        if (searchEl) {
          searchEl.value = "";
          searchEl.focus();
        }
        ctx.handlers.setSearch("");
        return;
      }
      const batchSelBtn = target.closest("#fc-select-filtered");
      if (batchSelBtn) {
        const list = Array.isArray(ctx.filteredSlugs) ? ctx.filteredSlugs : [];
        const action = batchSelBtn.getAttribute("data-action");
        if (action === "unselect") {
          if (typeof ctx.handlers.unselectMany === "function") {
            ctx.handlers.unselectMany(list);
          } else {
            for (const slug of list) ctx.handlers.toggleSlug(slug);
          }
        } else {
          ctx.handlers.selectMany(list);
        }
        return;
      }
      if (target.closest("#fc-clear-all")) {
        ctx.handlers.clearAll();
      }
    });

    container.addEventListener("change", (e) => {
      const ctx = container.__fcCtx;
      if (!ctx) return;
      const target = e.target;
      if (target && target.matches && target.matches("input[data-fc-toggle]")) {
        const slug = target.getAttribute("data-fc-toggle");
        if (slug) ctx.handlers.toggleSlug(slug);
      }
    });
  }

  if (!container.__fcMounted) {
    const shellHtml = `
      <div id="fc-backdrop" class="fc-backdrop" role="dialog" aria-modal="true" aria-labelledby="fc-title">
        <div class="fc-drawer">
          <div class="fc-head">
            <div class="fc-head-left">
              <strong id="fc-title" class="fc-title">Focus 赛题选择器</strong>
              <span id="fc-count" class="fc-count mono"></span>
            </div>
            <div class="fc-head-right">
              <button id="fc-reset-board" class="fc-mini-btn mono" type="button" data-fc-preset="board">恢复主榜</button>
              <button id="fc-close" class="fc-close-btn" type="button" aria-label="关闭 Focus 选择器">×</button>
            </div>
          </div>

          <div class="fc-top-controls">
            <div class="fc-presets-strip" id="fc-presets-strip"></div>
            <div class="fc-saved-row hidden" id="fc-saved-row"></div>
          </div>

          <div class="fc-toolbar">
            <div class="fc-search-wrap">
              <input id="fc-search" class="fc-input fc-search" type="search" autocomplete="off" placeholder="" />
              <button id="fc-search-clear" class="fc-search-clear hidden" type="button" aria-label="清空搜索" title="清空搜索">×</button>
            </div>
            <div class="fc-toolbar-row">
              <div class="fc-src-tabs" id="fc-src-tabs" role="tablist"></div>
              <div class="fc-batch-btns mono">
                <button class="fc-mini-btn" type="button" id="fc-select-filtered">全选筛选</button>
                <button class="fc-mini-btn" type="button" id="fc-clear-all">清空</button>
              </div>
            </div>
          </div>

          <div class="fc-list" id="fc-list" data-scroll-key="focus-list"></div>

          <div class="fc-foot">
            <form id="fc-save-form" class="fc-save-form">
              <input id="fc-save-input" class="fc-input" type="text" maxlength="24" autocomplete="off" placeholder="" />
              <button id="fc-save-btn" class="fc-save-btn mono" type="submit">存为分组</button>
            </form>
            <button id="fc-done" class="fc-done-btn mono" type="button">完成</button>
          </div>
        </div>
      </div>`;

    container.innerHTML = shellHtml;
    container.__lastHtml = shellHtml;
    container.__fcMounted = true;
    container.__fcListKey = "";
    container.__fcFilterKey = "";
    container.__fcPinnedSelected = null;

    const searchInput = container.querySelector("#fc-search");
    if (searchInput) {
      let composing = false;
      searchInput.addEventListener("compositionstart", () => {
        composing = true;
      });
      searchInput.addEventListener("compositionend", (e) => {
        composing = false;
        const ctx = container.__fcCtx;
        if (ctx) ctx.handlers.setSearch(e.target.value);
      });
      searchInput.addEventListener("input", (e) => {
        if (composing || e.isComposing) return;
        const ctx = container.__fcCtx;
        if (ctx) ctx.handlers.setSearch(e.target.value);
      });
      searchInput.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && e.target.value) {
          e.stopPropagation();
          e.preventDefault();
          e.target.value = "";
          const ctx = container.__fcCtx;
          if (ctx) ctx.handlers.setSearch("");
        }
      });
    }

    const saveInput = container.querySelector("#fc-save-input");
    saveInput?.addEventListener("input", (e) => {
      const ctx = container.__fcCtx;
      if (ctx) ctx.drawerUi.saveNameDraft = e.target.value;
    });

    container.querySelector("#fc-save-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const ctx = container.__fcCtx;
      if (!ctx) return;
      const inputEl = container.querySelector("#fc-save-input");
      const val = (inputEl ? inputEl.value : ctx.drawerUi.saveNameDraft || "").trim();
      const curResolved = resolveActiveFocus(ctx.focusState, ctx.pool);
      if (!val || curResolved.slugSet.size === 0) return;
      ctx.drawerUi.saveNameDraft = "";
      if (inputEl) inputEl.value = "";
      ctx.handlers.saveGroup(val);
    });
  }

  const resolved = resolveActiveFocus(focusState, pool);
  const activeSet = resolved.slugSet;
  const search = (drawerUi.search || "").trim().toLowerCase();
  const srcFilter = drawerUi.sourceFilter || "all";

  if (srcFilter === "selected") {
    if (!container.__fcPinnedSelected) {
      container.__fcPinnedSelected = new Set(activeSet);
    }
  } else {
    container.__fcPinnedSelected = null;
  }

  const filtered = pool.items.filter((it) => {
    if (srcFilter === "board" && !it.isBoard) return false;
    if (srcFilter === "curated" && !it.isCurated) return false;
    if (srcFilter === "egguo" && !it.isEgguo) return false;
    if (srcFilter === "selected") {
      const pinned = container.__fcPinnedSelected;
      if (!activeSet.has(it.slug) && !(pinned && pinned.has(it.slug))) return false;
    }
    if (search) {
      const hay = `${it.shortName} ${it.slug} ${it.title}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });

  container.__fcCtx.filteredSlugs = filtered.map((x) => x.slug);

  const countEl = container.querySelector("#fc-count");
  setSlotHtmlIfChanged(countEl, `已选 <b>${activeSet.size}</b> / ${pool.counts.all} 场 · ${escapeHtml(resolved.label)}`);

  const resetBtn = container.querySelector("#fc-reset-board");
  if (resetBtn) resetBtn.classList.toggle("hidden", resolved.isDefaultBoard);

  const doneBtn = container.querySelector("#fc-done");
  if (doneBtn) doneBtn.textContent = `完成 (${activeSet.size})`;

  const presetsHtml = FOCUS_PRESETS.map((p) => {
    const cnt = pool.counts[p.id] ?? 0;
    const isOn = resolved.mode === "preset" && resolved.presetId === p.id;
    return `
      <button class="fc-preset-btn ${isOn ? "is-on" : ""}" type="button" data-fc-preset="${escapeHtml(p.id)}">
        <span class="fc-preset-lbl">${escapeHtml(p.label)}</span>
        <span class="fc-preset-cnt mono">${cnt}</span>
      </button>`;
  }).join("");
  setSlotHtmlIfChanged(container.querySelector("#fc-presets-strip"), presetsHtml);

  const savedGroups = Array.isArray(focusState.savedGroups) ? focusState.savedGroups : [];
  const savedRowEl = container.querySelector("#fc-saved-row");
  if (savedRowEl) {
    savedRowEl.classList.toggle("hidden", savedGroups.length === 0);
    if (savedGroups.length > 0) {
      const savedChipsHtml = savedGroups
        .map((g) => {
          const isOn = resolved.mode === "saved" && resolved.activeSavedId === g.id;
          const cnt = g.slugs.filter((s) => pool.bySlug.has(s)).length;
          return `
            <div class="fc-saved-chip ${isOn ? "is-on" : ""}">
              <button class="fc-saved-select" type="button" data-fc-select-saved="${escapeHtml(g.id)}">
                <span>${escapeHtml(g.name)}</span>
                <span class="mono fc-saved-cnt">(${cnt})</span>
              </button>
              <button class="fc-saved-del" type="button" data-fc-delete-saved="${escapeHtml(g.id)}" title="删除分组 ${escapeHtml(g.name)}" aria-label="删除分组">×</button>
            </div>`;
        })
        .join("");
      setSlotHtmlIfChanged(savedRowEl, savedChipsHtml);
    } else {
      setSlotHtmlIfChanged(savedRowEl, "");
    }
  }

  const searchInput = container.querySelector("#fc-search");
  if (searchInput) {
    searchInput.placeholder = `搜索赛题名 / slug（全量 ${pool.counts.all} 场）…`;
    if (document.activeElement !== searchInput && searchInput.value !== (drawerUi.search || "")) {
      searchInput.value = drawerUi.search || "";
    }
  }
  const clearSearchBtn = container.querySelector("#fc-search-clear");
  if (clearSearchBtn) clearSearchBtn.classList.toggle("hidden", !drawerUi.search);

  const sourceTabs = [
    ["all", `全部 (${pool.counts.all})`],
    ["board", `主榜 (${pool.counts.board})`],
    ["curated", `精选 (${pool.counts.curated})`],
    ["egguo", `egguo (${pool.counts.egguo})`],
    ["selected", `仅已选 (${activeSet.size})`],
  ];
  const sourceTabsHtml = sourceTabs
    .map(
      ([k, lbl]) =>
        `<button class="fc-src-btn ${srcFilter === k ? "is-on" : ""}" type="button" data-fc-src="${k}">${escapeHtml(lbl)}</button>`
    )
    .join("");
  setSlotHtmlIfChanged(container.querySelector("#fc-src-tabs"), sourceTabsHtml);

  const batchSelBtn = container.querySelector("#fc-select-filtered");
  if (batchSelBtn) {
    const allFilteredSelected = filtered.length > 0 && filtered.every((x) => activeSet.has(x.slug));
    batchSelBtn.setAttribute("data-action", allFilteredSelected ? "unselect" : "select");
    batchSelBtn.disabled = filtered.length === 0;
    batchSelBtn.textContent = allFilteredSelected
      ? `取消筛选 (${filtered.length})`
      : `全选筛选 (${filtered.length})`;
  }

  const saveInput = container.querySelector("#fc-save-input");
  if (saveInput) {
    saveInput.placeholder = `存当前 ${activeSet.size} 场为分组（如「本周冲金」）…`;
    if (document.activeElement !== saveInput && saveInput.value !== (drawerUi.saveNameDraft || "")) {
      saveInput.value = drawerUi.saveNameDraft || "";
    }
  }
  const saveBtn = container.querySelector("#fc-save-btn");
  if (saveBtn) saveBtn.disabled = activeSet.size === 0;

  const listEl = container.querySelector("#fc-list");
  if (!listEl) return;

  const filterKey = `${srcFilter}\n${search}`;
  const listKey = filtered
    .map((x) => {
      const s = x.standing || {};
      const lat = fmtScoreLatency(s.score_latency);
      return `${x.slug}:${isFiniteNum(s.my_public) ? s.my_public : ""}:${x.isActiveRun ? 1 : 0}:${x.hasHarvestConfirmed ? 1 : 0}:${lat}`;
    })
    .join("\n");

  if (container.__fcListKey === listKey && listEl.querySelector(".fc-item")) {
    listEl.querySelectorAll(".fc-item[data-fc-item]").forEach((el) => {
      const slug = el.getAttribute("data-fc-item");
      const checked = Boolean(slug && activeSet.has(slug));
      el.classList.toggle("is-checked", checked);
      const chk = el.querySelector("input[data-fc-toggle]");
      if (chk && chk.checked !== checked) chk.checked = checked;
    });
    container.__fcFilterKey = filterKey;
    return;
  }

  const prevScrollTop = container.__fcFilterKey === filterKey ? listEl.scrollTop : 0;
  const rowsHtml = filtered.length
    ? filtered
        .map((it) => {
          const checked = activeSet.has(it.slug);
          const s = it.standing;
          const scoreStr = isFiniteNum(s.my_public)
            ? fmtCompactScore(s.my_public)
            : it.hasNumericLb
              ? "未提交"
              : "非数值";
          const dlStr = formatShortDays(it.daysLeft, it.ended);
          const latStr = fmtScoreLatency(s.score_latency);
          const srcTags = it.sourceLabels
            .map((lbl) => `<span class="fc-src-tag ${lbl === "主榜" ? "is-board" : lbl === "精选" ? "is-curated" : "is-egguo"} mono">${escapeHtml(lbl)}</span>`)
            .join("");
          const hotTag = it.hasHarvestConfirmed
            ? `<span class="fc-hot-tag mono">待提交</span>`
            : it.isActiveRun
              ? `<span class="fc-hot-tag mono">在跑</span>`
              : it.beatOs
                ? `<span class="fc-ok-tag mono">超开源</span>`
                : "";
          return `
            <label class="fc-item ${checked ? "is-checked" : ""}" data-fc-item="${escapeHtml(it.slug)}">
              <span class="fc-item-left">
                <input class="fc-check" type="checkbox" data-fc-toggle="${escapeHtml(it.slug)}" ${checked ? "checked" : ""} />
                <span class="fc-item-names">
                  <span class="fc-item-top">
                    <strong class="fc-item-name">${escapeHtml(it.shortName)}</strong>
                    ${srcTags}
                    ${hotTag}
                  </span>
                  <span class="fc-item-slug mono">${escapeHtml(it.slug)}</span>
                </span>
              </span>
              <span class="fc-item-right mono">
                <span class="fc-item-score ${it.beatOs ? "is-hot" : ""}">${escapeHtml(scoreStr)}</span>
                <span class="fc-item-meta">
                  ${latStr ? `<span class="fc-item-lat">出分 ${escapeHtml(latStr)}</span>` : ""}
                  <span class="fc-item-dl ${it.ended ? "is-ended" : isFiniteNum(it.daysLeft) && it.daysLeft <= 14 ? "is-urgent" : ""}">${escapeHtml(dlStr)}</span>
                </span>
              </span>
            </label>`;
        })
        .join("")
    : `<div class="fc-empty mono">当前筛选条件下无匹配赛题</div>`;

  listEl.innerHTML = rowsHtml;
  container.__fcListKey = listKey;
  container.__fcFilterKey = filterKey;
  listEl.scrollTop = prevScrollTop;
}
