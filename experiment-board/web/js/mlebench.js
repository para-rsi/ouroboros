import {
  compColor,
  escapeHtml,
  fmtCompactScore,
  fmtDuration,
  fmtRelativeAgo,
  fmtScore,
  fmtTokens,
  iconChevron,
  shortComp,
  statusDot,
} from "./format.js";

function mleIsNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function mleFmtHours(h) {
  if (!mleIsNum(h)) return "—";
  if (h === 0) return "0h";
  if (h < 10) return `${h.toFixed(1)}h`;
  return `${Math.round(h)}h`;
}

function mleFmtPct(p) {
  if (!mleIsNum(p)) return "—";
  return `${p.toFixed(1).replace(/\.0$/, "")}%`;
}

function mleMedalBadge(grade) {
  if (!grade) return `<span class="mle-badge muted mono">待评</span>`;
  const m = String(grade.medal || "none");
  if (m === "gold") return `<span class="mle-badge gold mono">金牌</span>`;
  if (m === "silver") return `<span class="mle-badge silver mono">银牌</span>`;
  if (m === "bronze") return `<span class="mle-badge bronze mono">铜牌</span>`;
  if (m === "above_median") return `<span class="mle-badge median mono">超中位</span>`;
  if (m === "valid") return `<span class="mle-badge valid mono">有效</span>`;
  return `<span class="mle-badge crit mono">无效</span>`;
}

function mleHitThreshold(score, thresh, isLowerBetter) {
  if (!mleIsNum(score) || !mleIsNum(thresh)) return false;
  return isLowerBetter ? score <= thresh : score >= thresh;
}

function mleRenderThresholds(th, refScore = null, compact = true) {
  if (!th) return `<span class="t-dim mono">—</span>`;
  const lower = Boolean(th.is_lower_better);
  const defs = [
    { key: "gold", lbl: "金", full: "官方金牌线", sc: th.gold_threshold },
    { key: "silver", lbl: "银", full: "官方银牌线", sc: th.silver_threshold },
    { key: "bronze", lbl: "铜", full: "官方铜牌线", sc: th.bronze_threshold },
    { key: "median", lbl: "中", full: "官方中位线", sc: th.median_threshold },
  ];
  const chips = defs
    .filter((d) => mleIsNum(d.sc))
    .map((d) => {
      const hit = mleHitThreshold(refScore, d.sc, lower);
      const tip = `${d.full}: ${fmtScore(d.sc)}${hit ? " · 已达标" : ""}`;
      return `<span class="m-chip ${d.key}${hit ? " is-hit" : ""}" title="${escapeHtml(tip)}"><b class="m-lbl">${d.lbl}</b><span class="m-sc">${escapeHtml(fmtCompactScore(d.sc))}</span></span>`;
    });
  if (!chips.length) return `<span class="t-dim mono">—</span>`;
  return `<span class="medal-chips${compact ? " is-compact" : ""} mono">${chips.join("")}</span>`;
}

function mleRenderTaskBrief(tc) {
  if (!tc) return `<span class="t-dim">初始化</span>`;
  const bits = [];
  if (tc.running) bits.push(`<span class="tb-ok">${tc.running}跑</span>`);
  if (tc.completed) bits.push(`<span>${tc.completed}完</span>`);
  if (tc.blocked) bits.push(`<span class="tb-warn">${tc.blocked}阻</span>`);
  if (tc.failed) bits.push(`<span class="tb-crit">${tc.failed}败</span>`);
  return bits.join('<span class="sep">·</span>') || `<span class="t-dim">初始化</span>`;
}

function mleComputeBudgetRatio(run, nowEpoch) {
  if (
    mleIsNum(run.started_epoch) &&
    mleIsNum(run.deadline_epoch) &&
    run.deadline_epoch > run.started_epoch
  ) {
    const total = run.deadline_epoch - run.started_epoch;
    const elapsed = Math.max(0, run.elapsed_seconds ?? nowEpoch - run.started_epoch);
    const ratio = Math.max(0.04, Math.min(1, elapsed / total));
    const remTxt = mleIsNum(run.remaining_seconds)
      ? `剩 ${fmtDuration(run.remaining_seconds)}`
      : `${fmtDuration(elapsed)} / ${fmtDuration(total)}`;
    const warn = mleIsNum(run.remaining_seconds) && run.remaining_seconds < 2700;
    return { ratio, text: remTxt, warn };
  }
  return { ratio: 0.15, text: fmtDuration(run.elapsed_seconds), warn: false };
}

function mleSummarizeGpuSlots(run) {
  const slots = (run.gpu_binding && run.gpu_binding.slots) || [];
  if (!slots.length) return "";
  return slots.map((s) => `${s.host}#${s.index}`).join(",");
}

function mleMedalRank(m) {
  return { gold: 5, silver: 4, bronze: 3, above_median: 2, valid: 1, none: 0 }[String(m || "").toLowerCase()] || 0;
}

function mlePickBestGrade(runs) {
  let best = null;
  let bestRun = null;
  for (const r of runs) {
    const og = r.official_grade;
    if (!og) continue;
    if (!best) {
      best = og;
      bestRun = r;
      continue;
    }
    const ra = mleMedalRank(og.medal);
    const rb = mleMedalRank(best.medal);
    if (ra > rb) {
      best = og;
      bestRun = r;
    } else if (ra === rb && mleIsNum(og.score) && mleIsNum(best.score)) {
      const lower = og.is_lower_better != null ? og.is_lower_better : best.is_lower_better;
      if (lower ? og.score < best.score : og.score > best.score) {
        best = og;
        bestRun = r;
      }
    }
  }
  if (!best) return null;
  return {
    ...best,
    run_id: bestRun ? bestRun.run_id : null,
    batch_key: bestRun ? bestRun.batch_key : null,
    arm_short: bestRun ? bestRun.arm_short : null,
    seed: bestRun ? bestRun.seed : null,
  };
}

function mleRenderActiveCard(run, nowEpoch) {
  const accent = compColor(run.competition);
  const budget = mleComputeBudgetRatio(run, nowEpoch);
  const gpuTxt = mleSummarizeGpuSlots(run);
  const anoms = run.anomalies || [];
  const hasCrit = anoms.some((a) => a.severity === "critical") || run.effective_status === "crashed";
  const hasWarn = anoms.some((a) => a.severity === "warning");
  const stateCls = hasCrit ? "is-crit" : hasWarn ? "is-warn" : "";
  const th = run.thresholds || null;

  return `
    <article class="plate mle-active-card ${stateCls}" style="--comp-c:${escapeHtml(accent)}" data-run-id="${escapeHtml(run.run_id)}">
      <div class="mle-ac-top">
        <div class="mle-ac-title-wrap">
          <div class="mle-ac-title">
            <span class="comp-dot is-live" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
            <strong>${escapeHtml(shortComp(run.competition))}</strong>
            <span class="prof-tag comp">${escapeHtml(run.arm_short || "run")}</span>
            ${run.seed != null ? `<span class="mle-seed-pill mono">s${escapeHtml(run.seed)}</span>` : ""}
            ${run.round_tag ? `<span class="mle-round-pill mono">${escapeHtml(run.round_tag)}</span>` : ""}
          </div>
          <div class="mle-ac-sub mono t-dim">${escapeHtml(run.title || run.competition)}</div>
        </div>
        <span class="health-tag ${hasCrit ? "crit" : "ok"}">${escapeHtml(run.effective_status)}</span>
      </div>

      <div class="mle-ac-scores">
        <div class="mle-ac-dev">
          <span class="kpi-lbl">实时本地 Dev (${escapeHtml(run.metric_name || "score")}${run.metric_mode ? ` · ${run.metric_mode}` : ""})</span>
          <div class="mle-ac-dev-val mono">
            <strong style="color:${escapeHtml(accent)}">${escapeHtml(fmtScore(run.best_local_score))}</strong>
            ${mleIsNum(run.baseline_score) ? `<span class="t-dim">T0 ${escapeHtml(fmtCompactScore(run.baseline_score))}</span>` : ""}
          </div>
        </div>
        <div class="mle-ac-th">
          <span class="kpi-lbl">官方留出奖线（参考）</span>
          <div>${mleRenderThresholds(th, null, true)}</div>
        </div>
      </div>

      <div class="track-progress">
        <div class="bar-track">
          <div class="bar-fill ${budget.warn ? "warn" : ""}" style="width:${Math.round(budget.ratio * 100)}%"></div>
        </div>
        <div class="track-meta mono">
          <span class="tm-left">
            <span>${escapeHtml(budget.text)}</span>
            <span class="sep">·</span>
            ${mleRenderTaskBrief(run.task_counts)}
          </span>
          <span class="tm-right t-dim">
            ${gpuTxt ? `<span>${escapeHtml(gpuTxt)}</span><span class="sep">·</span>` : ""}
            <span>${escapeHtml(fmtRelativeAgo(run.last_activity_epoch, nowEpoch))}</span>
          </span>
        </div>
      </div>
    </article>`;
}

export function renderMleBench(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at || Date.now() / 1000;
  const allBatches = data.batches || [];
  const allTasks = data.tasks || [];
  const allActive = data.active_runs || [];

  const batchFilter = uiState.mleBatchFilter || "";
  const taskFilter = uiState.mleTaskFilter || "all";
  const openTasks = uiState.openMleTasks instanceof Set ? uiState.openMleTasks : new Set();

  // Filter runs/tasks according to selected batch (if any)
  const scopedTasks = allTasks.map((t) => {
    if (!batchFilter) return t;
    const fRuns = (t.runs || []).filter((r) => r.batch_key === batchFilter || r.batch === batchFilter);
    const fHeld = (t.held_items || []).filter((h) => h.batch === batchFilter);
    const bestGrade = mlePickBestGrade(fRuns);
    const activeCnt = fRuns.filter((r) => r.is_active).length;
    const latestDevRun =
      fRuns.find((r) => r.is_active && mleIsNum(r.best_local_score)) ||
      fRuns.find((r) => mleIsNum(r.best_local_score)) ||
      null;
    const state =
      activeCnt > 0
        ? "running"
        : bestGrade
          ? "graded"
          : fRuns.length
            ? "attempted"
            : fHeld.length
              ? "held"
              : t.prepared
                ? "prepared"
                : "unprepared";
    return {
      ...t,
      runs: fRuns,
      held_items: fHeld,
      runs_count: fRuns.length,
      active_count: activeCnt,
      held_count: fHeld.length,
      best_grade: bestGrade,
      latest_dev: latestDevRun
        ? {
            score: latestDevRun.best_local_score,
            metric_name: latestDevRun.metric_name,
            metric_mode: latestDevRun.metric_mode,
            run_id: latestDevRun.run_id,
            arm_short: latestDevRun.arm_short,
            seed: latestDevRun.seed,
            is_active: latestDevRun.is_active,
          }
        : null,
      state,
    };
  });

  const scopedActive = batchFilter
    ? allActive.filter((r) => r.batch_key === batchFilter || r.batch === batchFilter)
    : allActive;

  // Compute scoped KPI totals
  const liteTasks = scopedTasks.filter((t) => t.split === "lite");
  const liteTotal = liteTasks.length || (data.totals && data.totals.lite_total) || 22;
  const preparedLite = liteTasks.filter((t) => t.prepared).length;
  const attemptedLite = liteTasks.filter((t) => t.runs_count > 0).length;
  const gradedLite = liteTasks.filter((t) => t.best_grade !== null).length;
  const tbGold = liteTasks.filter((t) => t.best_grade && t.best_grade.gold_medal).length;
  const tbSilver = liteTasks.filter((t) => t.best_grade && t.best_grade.silver_medal).length;
  const tbBronze = liteTasks.filter((t) => t.best_grade && t.best_grade.bronze_medal).length;
  const tbAny = tbGold + tbSilver + tbBronze;
  const tbMedian = liteTasks.filter((t) => t.best_grade && t.best_grade.above_median).length;

  let scopedTotalRuns = 0;
  let scopedGradedRuns = 0;
  let scopedValidRuns = 0;
  let scopedMedianRuns = 0;
  let scopedMedalRuns = 0;
  let scopedGpuH = 0;
  let scopedToks = 0;
  let scopedHeld = 0;
  for (const t of scopedTasks) {
    scopedHeld += t.held_count || 0;
    for (const r of t.runs || []) {
      scopedTotalRuns += 1;
      scopedGpuH += Number(r.gpu_hours || 0);
      scopedToks += Number(r.total_tokens || 0);
      if (r.official_grade) {
        scopedGradedRuns += 1;
        if (r.official_grade.valid_submission) scopedValidRuns += 1;
        if (r.official_grade.above_median) scopedMedianRuns += 1;
        if (r.official_grade.any_medal) scopedMedalRuns += 1;
      }
    }
  }
  const taskMedalPct = gradedLite > 0 ? (tbAny * 100) / gradedLite : null;
  const runMedalPct = scopedGradedRuns > 0 ? (scopedMedalRuns * 100) / scopedGradedRuns : null;
  const runMedianPct = scopedGradedRuns > 0 ? (scopedMedianRuns * 100) / scopedGradedRuns : null;
  const runValidPct = scopedGradedRuns > 0 ? (scopedValidRuns * 100) / scopedGradedRuns : null;

  const medalChipsSummary = `
    <span class="medal-chips is-compact mono">
      <span class="m-chip gold${tbGold > 0 ? " is-hit" : ""}"><b class="m-lbl">金</b><span class="m-sc">${tbGold}</span></span>
      <span class="m-chip silver${tbSilver > 0 ? " is-hit" : ""}"><b class="m-lbl">银</b><span class="m-sc">${tbSilver}</span></span>
      <span class="m-chip bronze${tbBronze > 0 ? " is-hit" : ""}"><b class="m-lbl">铜</b><span class="m-sc">${tbBronze}</span></span>
    </span>`;

  // Batch quick filter strip
  const batchPillsHtml = allBatches.length
    ? `
      <div class="mle-batch-bar">
        <button class="mle-pill ${!batchFilter ? "active" : ""}" data-mle-batch="" type="button">全部批次 (${(data.totals && data.totals.total_runs) || 0})</button>
        ${allBatches
          .map(
            (b) =>
              `<button class="mle-pill ${batchFilter === b.batch_key ? "active" : ""}" data-mle-batch="${escapeHtml(b.batch_key)}" type="button">
                ${b.active_runs > 0 ? `<i class="live-mini-dot"></i>` : ""}
                <span>${escapeHtml(b.label)}</span>
                <span class="t-dim mono">${b.runs}</span>
              </button>`
          )
          .join("")}
      </div>`
    : "";

  // Active runs section
  const activeSectionHtml = scopedActive.length
    ? `
      <section class="sec-block">
        <div class="sec-head">
          <h2 class="sec-title">
            <span>在跑 MLE-Bench 实验</span>
            <span class="sec-count mono">${scopedActive.length} 路活跃 · 点击卡片进入详情</span>
          </h2>
        </div>
        <div class="mle-active-grid">
          ${scopedActive.map((r) => mleRenderActiveCard(r, nowEpoch)).join("")}
        </div>
      </section>`
    : "";

  // Batch comparison table
  const batchRowsHtml = allBatches
    .map((b) => {
      const isSel = batchFilter === b.batch_key;
      const g = b.graded_runs || 0;
      return `
        <tr class="clickable ${isSel ? "mle-row-selected" : ""}" data-mle-batch="${escapeHtml(isSel ? "" : b.batch_key)}" title="${escapeHtml(b.handoff_note || "点击按此批次筛选")}">
          <td>
            <div class="mle-batch-cell">
              ${b.active_runs > 0 ? `<span class="comp-dot is-live" style="background:var(--rb-ok-bright)" aria-hidden="true"></span>` : `<span class="comp-dot" style="background:var(--rb-fg-3)" aria-hidden="true"></span>`}
              <div>
                <strong>${escapeHtml(b.label)}</strong>
                ${b.benchmark_scope === "continuation" ? `<span class="mle-round-pill mono">续跑</span>` : ""}
                ${b.crash_graded_runs > 0 ? `<span class="tb-warn mono" style="font-size:10px;">· ${b.crash_graded_runs}异常中断评</span>` : ""}
                ${b.models && b.models.length ? `<div class="t-dim mono" style="font-size:10px;">${escapeHtml(b.models.join(" · "))}${b.p_versions && b.p_versions.length ? ` · ${escapeHtml(b.p_versions[0])}` : ""}</div>` : ""}
              </div>
            </div>
          </td>
          <td class="num mono">${escapeHtml(b.tasks_count)} 题 / <strong>${escapeHtml(b.runs)}</strong> 轮</td>
          <td class="num mono">
            ${b.active_runs > 0 ? `<span class="tb-ok">${b.active_runs}跑</span>` : `<span class="t-dim">0跑</span>`}
            ${b.held_runs > 0 ? ` <span class="tb-warn">· ${b.held_runs}挂起</span>` : ""}
            ${b.interrupted_runs > 0 ? ` <span class="tb-crit">· ${b.interrupted_runs}中断</span>` : ""}
          </td>
          <td class="num mono">${g > 0 ? `${escapeHtml(b.valid_runs)}/${g} <span class="t-dim">(${escapeHtml(mleFmtPct(b.valid_rate_pct))})</span>` : `<span class="t-dim">待评</span>`}</td>
          <td class="num mono">${g > 0 ? `${escapeHtml(b.above_median_runs)}/${g} <span class="t-dim">(${escapeHtml(mleFmtPct(b.above_median_rate_pct))})</span>` : `<span class="t-dim">—</span>`}</td>
          <td class="num mono">
            ${
              g > 0
                ? `<strong class="${(b.clean_any_medal_runs ?? b.any_medal_runs) > 0 ? "tb-ok" : ""}">${escapeHtml(mleFmtPct(b.clean_graded_runs > 0 ? b.clean_any_medal_rate_pct : b.any_medal_rate_pct))}</strong> <span class="t-dim">(${b.gold_runs}金 ${b.silver_runs}银 ${b.bronze_runs}铜)</span>${mleIsNum(b.mean_human_rank_pct) ? `<div class="t-dim" style="font-size:10px;">HumanRank ${escapeHtml(mleFmtPct(b.mean_human_rank_pct))}</div>` : ""}`
                : `<span class="t-dim">—</span>`
            }
          </td>
          <td class="num mono">${escapeHtml(mleFmtHours(b.gpu_hours))}<div class="t-dim" style="font-size:10px;">${escapeHtml(fmtTokens(b.total_tokens))}</div></td>
        </tr>`;
    })
    .join("");

  // Task matrix filtering
  const cntAttempted = scopedTasks.filter((t) => t.runs_count > 0 || t.held_count > 0).length;
  const cntRunning = scopedTasks.filter((t) => t.active_count > 0).length;
  const cntNoMedal = scopedTasks.filter((t) => t.runs_count > 0 && !(t.best_grade && t.best_grade.any_medal)).length;
  const cntPrepIdle = scopedTasks.filter((t) => t.prepared && t.runs_count === 0).length;
  const cntUnprep = scopedTasks.filter((t) => !t.prepared).length;

  const visibleTasks = scopedTasks.filter((t) => {
    if (taskFilter === "attempted") return t.runs_count > 0 || t.held_count > 0;
    if (taskFilter === "running") return t.active_count > 0;
    if (taskFilter === "nomedal") return t.runs_count > 0 && !(t.best_grade && t.best_grade.any_medal);
    if (taskFilter === "prep_idle") return t.prepared && t.runs_count === 0;
    if (taskFilter === "unprepared") return !t.prepared;
    return true;
  });

  const filterDefs = [
    { key: "all", label: `全部 (${scopedTasks.length})` },
    { key: "attempted", label: `已有实验 (${cntAttempted})` },
    { key: "running", label: `在跑 (${cntRunning})` },
    { key: "nomedal", label: `未拿牌待冲 (${cntNoMedal})` },
    { key: "prep_idle", label: `已备未跑 (${cntPrepIdle})` },
    { key: "unprepared", label: `未备数据 (${cntUnprep})` },
  ];

  const taskRowsHtml = visibleTasks
    .map((t) => {
      const accent = compColor(t.slug);
      const isOpen = openTasks.has(t.slug);
      const expandable = t.runs_count > 0 || t.held_count > 0;
      const bg = t.best_grade;
      const refScore = bg && mleIsNum(bg.score) ? bg.score : null;
      const thHtml = mleRenderThresholds(t.thresholds, refScore, true);

      const stateTag =
        t.active_count > 0
          ? `<span class="sb-act mono">${t.active_count}跑</span>`
          : t.held_count > 0
            ? `<span class="mle-state-tag held mono">挂起×${t.held_count}</span>`
            : t.prepared
              ? `<span class="mle-state-tag prep mono">已备</span>`
              : `<span class="mle-state-tag unprep mono">未备</span>`;

      const gradeCellHtml = bg
        ? `
          <div class="mle-grade-val mono">
            <strong>${escapeHtml(fmtScore(bg.score))}</strong>
            ${mleMedalBadge(bg)}
          </div>
          <div class="t-dim mono" style="font-size:10px;">${escapeHtml([bg.arm_short, bg.seed != null ? `s${bg.seed}` : "", mleIsNum(bg.human_rank_pct) ? `HR ${mleFmtPct(bg.human_rank_pct)}` : ""].filter(Boolean).join(" · "))}</div>`
        : t.active_count > 0
          ? `<span class="t-sec mono" style="font-size:11px;">在研中…</span>`
          : `<span class="t-dim mono">—</span>`;

      const dev = t.latest_dev;
      const devCellHtml =
        dev && mleIsNum(dev.score)
          ? `
            <div class="mono ${dev.is_active ? "tb-ok" : ""}">${escapeHtml(fmtScore(dev.score))}</div>
            <div class="t-dim mono" style="font-size:10px;">${escapeHtml(dev.metric_name || "dev")}${dev.seed != null ? ` · s${dev.seed}` : ""}</div>`
          : `<span class="t-dim mono">—</span>`;

      let drawerHtml = "";
      if (isOpen && expandable) {
        const runSubRows = (t.runs || [])
          .map((r) => {
            const og = r.official_grade;
            const statusHtml = r.is_active
              ? `<span class="tb-ok mono">${escapeHtml(r.effective_status)}</span>`
              : `<span class="t-dim mono">${escapeHtml(r.effective_status)}</span>`;
            return `
              <div class="mle-sub-run" data-run-id="${escapeHtml(r.run_id)}">
                <div class="mle-sr-left">
                  ${statusDot(r.effective_status)}
                  <div class="mle-sr-info">
                    <div class="mle-sr-title">
                      <strong>${escapeHtml(r.arm_short || r.batch_label)}</strong>
                      ${r.seed != null ? `<span class="mle-seed-pill mono">seed ${escapeHtml(r.seed)}</span>` : ""}
                      ${r.round_tag ? `<span class="mle-round-pill mono">${escapeHtml(r.round_tag)}</span>` : ""}
                      ${r.benchmark_scope === "continuation" ? `<span class="mle-round-pill mono">续跑</span>` : ""}
                      ${r.grade_contaminated_by_crash ? `<span class="tb-warn mono" style="font-size:10px;">异常中断评</span>` : ""}
                      ${statusHtml}
                    </div>
                    <div class="t-dim mono" style="font-size:10.5px;">
                      ${escapeHtml(r.name)} · ${escapeHtml(r.director_model || "—")} · ${escapeHtml(mleFmtHours(r.gpu_hours))} GPU · ${escapeHtml(fmtTokens(r.total_tokens))} · ${escapeHtml(fmtDuration(r.elapsed_seconds))}
                    </div>
                  </div>
                </div>
                <div class="mle-sr-right mono">
                  <div class="mle-sr-col">
                    <span class="t-dim" style="font-size:9.5px;">Local Dev</span>
                    <span>${mleIsNum(r.best_local_score) ? escapeHtml(fmtScore(r.best_local_score)) : "—"}</span>
                  </div>
                  <div class="mle-sr-col">
                    <span class="t-dim" style="font-size:9.5px;">官方留出分</span>
                    <span class="mle-sr-og">${og && mleIsNum(og.score) ? escapeHtml(fmtScore(og.score)) : "—"} ${og ? mleMedalBadge(og) : ""}${og && mleIsNum(og.human_rank_pct) ? ` <span class="t-dim" style="font-size:10px;">HR ${escapeHtml(mleFmtPct(og.human_rank_pct))}</span>` : ""}</span>
                  </div>
                  <span class="rs-arrow">→</span>
                </div>
              </div>`;
          })
          .join("");

        const heldSubRows = (t.held_items || [])
          .map(
            (h) => `
            <div class="mle-sub-run is-held">
              <div class="mle-sr-left">
                <span class="status-dot blocked" aria-hidden="true"></span>
                <div class="mle-sr-info">
                  <div class="mle-sr-title">
                    <span class="mle-state-tag held mono">已挂起 HELD</span>
                    <strong class="mono">${escapeHtml(h.trial)}</strong>
                    ${h.seed != null ? `<span class="mle-seed-pill mono">seed ${escapeHtml(h.seed)}</span>` : ""}
                  </div>
                  <div class="t-dim mono" style="font-size:10.5px;">${escapeHtml(h.batch)} · ${escapeHtml(h.reason || "")}</div>
                </div>
              </div>
            </div>`
          )
          .join("");

        drawerHtml = `
          <tr class="sb-sum-row mle-drawer-row">
            <td colspan="4">
              <div class="mle-drawer-box">
                ${runSubRows}
                ${heldSubRows}
              </div>
            </td>
          </tr>`;
      }

      return `
        <tr class="sb-row ${expandable ? "clickable" : ""} ${isOpen ? "is-open" : ""} ${!t.prepared ? "is-excluded" : ""}" ${expandable ? `data-toggle-mle-task="${escapeHtml(t.slug)}"` : ""}>
          <td class="sb-comp-cell">
            <div class="sb-comp-main">
              <span class="comp-dot ${t.active_count > 0 ? "is-live" : ""}" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name" title="${escapeHtml(t.slug)}">${escapeHtml(shortComp(t.slug))}</span>
              ${stateTag}
              ${t.runs_count > 0 ? `<span class="t-dim mono" style="font-size:10px;">${t.runs_count}轮</span>` : ""}
              ${expandable ? `<span class="sb-chev ${isOpen ? "open" : ""}">${iconChevron(isOpen ? "up" : "down")}</span>` : ""}
            </div>
            <div class="t-dim mono" style="font-size:10px;padding-left:14px;">${escapeHtml(t.title)}${t.thresholds && t.thresholds.num_teams ? ` · ${t.thresholds.num_teams} 队 · ${t.thresholds.is_lower_better ? "min" : "max"}` : ""}</div>
          </td>
          <td class="sb-num-cell">${gradeCellHtml}</td>
          <td class="sb-medal-cell mono">${thHtml}</td>
          <td class="sb-num-cell">${devCellHtml}</td>
        </tr>${drawerHtml}`;
    })
    .join("");

  const nextHtml = `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>MLE-Bench 分区 · 离线基准战果</span>
          <span class="sec-count mono">严格区分 Local Dev 与官方 Grader 留出分 · 22 道官方 Lite 基准</span>
        </h2>
      </div>

      <div class="plate kpi-strip evo-kpi-strip">
        <div class="kpi-cell">
          <span class="kpi-lbl">Lite 22 题覆盖</span>
          <span class="kpi-num mono">${gradedLite}<small>/${attemptedLite}跑 · ${preparedLite}备 · ${liteTotal}总</small></span>
          <span class="sb-kpi-sub mono">${scopedActive.length} 路在跑 · ${scopedHeld} 路挂起排队</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">官方奖牌率 (赛题最优)</span>
          <span class="kpi-num mono is-ok">${escapeHtml(mleFmtPct(taskMedalPct))}<small> (${tbAny}/${gradedLite || 0})</small></span>
          <span class="sb-kpi-sub">${medalChipsSummary}</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">全 Run 评测表现</span>
          <span class="kpi-num mono">${escapeHtml(mleFmtPct(runMedalPct))}<small> 奖牌</small></span>
          <span class="sb-kpi-sub mono">超中位 ${escapeHtml(mleFmtPct(runMedianPct))} (${scopedMedianRuns}/${scopedGradedRuns}) · 有效 ${escapeHtml(mleFmtPct(runValidPct))} (${scopedValidRuns}/${scopedGradedRuns})</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">累计算力与轮次</span>
          <span class="kpi-num mono">${escapeHtml(mleFmtHours(scopedGpuH))}</span>
          <span class="sb-kpi-sub mono">${scopedTotalRuns} 轮实验 · ${escapeHtml(fmtTokens(scopedToks))} Token</span>
        </div>
      </div>

      ${batchPillsHtml}
    </section>

    ${activeSectionHtml}

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>批次与模型臂对照</span>
          <span class="sec-count mono">点击行可筛选下方 22 题矩阵</span>
        </h2>
      </div>
      <div class="plate table-wrap">
        <table class="evo-table">
          <thead>
            <tr>
              <th>批次 / 武器臂</th>
              <th class="num">覆盖 / 轮次</th>
              <th class="num">运行状态</th>
              <th class="num">有效提交</th>
              <th class="num">超中位率</th>
              <th class="num">官方奖牌率</th>
              <th class="num">GPU / Token</th>
            </tr>
          </thead>
          <tbody>${batchRowsHtml || `<tr><td colspan="7" class="t-dim" style="text-align:center;padding:16px;">暂无 MLE-Bench 批次记录</td></tr>`}</tbody>
        </table>
      </div>
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>MLE-Bench Lite 22 题全景矩阵</span>
          <span class="sec-count mono">展示 ${visibleTasks.length}/${scopedTasks.length} 题 · 点击行展开全部种子/模型臂对比</span>
        </h2>
        <div class="segmented" role="group" aria-label="赛题状态筛选">
          ${filterDefs
            .map(
              (f) =>
                `<button class="seg-btn ${taskFilter === f.key ? "active" : ""}" data-mle-filter="${f.key}" type="button">${escapeHtml(f.label)}</button>`
            )
            .join("")}
        </div>
      </div>
      <div class="plate table-wrap">
        <table class="sb-table mle-task-table">
          <thead>
            <tr>
              <th>赛题 (Lite)</th>
              <th class="num">官方留出最优</th>
              <th class="num sb-medal-th">官方金 / 银 / 铜 / 中位线</th>
              <th class="num">最新本地 Dev</th>
            </tr>
          </thead>
          <tbody>${taskRowsHtml || `<tr><td colspan="4" class="t-dim" style="text-align:center;padding:18px;">该筛选下暂无赛题</td></tr>`}</tbody>
        </table>
      </div>
    </section>`;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-mle-batch]").forEach((el) => {
    el.addEventListener("click", () => {
      const bk = el.getAttribute("data-mle-batch") || "";
      if (handlers.setMleBatchFilter) handlers.setMleBatchFilter(bk);
    });
  });

  container.querySelectorAll("[data-mle-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fk = btn.getAttribute("data-mle-filter") || "all";
      if (handlers.setMleTaskFilter) handlers.setMleTaskFilter(fk);
    });
  });

  container.querySelectorAll("[data-toggle-mle-task]").forEach((row) => {
    row.addEventListener("click", () => {
      const slug = row.getAttribute("data-toggle-mle-task");
      if (slug && handlers.toggleMleTask) handlers.toggleMleTask(slug);
    });
  });

  container.querySelectorAll("[data-run-id]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rid = el.getAttribute("data-run-id");
      if (rid && handlers.openRun) handlers.openRun(rid);
    });
  });
}
