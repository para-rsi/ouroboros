import { renderArcGauge, renderSparkline } from "./charts.js";
import {
  compColor,
  compMonogram,
  computeStandingsStats,
  escapeHtml,
  fmtCompactScore,
  fmtCost,
  fmtCount,
  fmtDeltaChip,
  fmtDuration,
  fmtRelativeAgo,
  fmtScore,
  formatMedalTooltip,
  getRankPctInfo,
  hasMedalCutoffs,
  iconArchive,
  iconChevron,
  isScoreAtLeast,
  isScoreStrictlyBetter,
  nextMedalTarget,
  renderDeadlineBadge,
  renderMedalCountChips,
  renderMedalCutoffs,
  renderRankDelta,
  renderRankPctBadge,
  shortComp,
  shortVer,
  statusDot,
} from "./format.js";

const ACTIVE_SET = new Set(["running", "closeout", "crashed"]);

function isBetterScore(a, b, mode) {
  if (typeof a !== "number" || !Number.isFinite(a)) return false;
  if (typeof b !== "number" || !Number.isFinite(b)) return true;
  return mode === "min" ? a < b : a > b;
}

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function computeTimeBudget(run, nowEpoch) {
  let ratio = 0;
  let text = fmtDuration(run.elapsed_seconds);
  if (
    typeof run.started_epoch === "number" &&
    typeof run.deadline_epoch === "number" &&
    run.deadline_epoch > run.started_epoch
  ) {
    const total = run.deadline_epoch - run.started_epoch;
    const elapsed = Math.max(0, run.elapsed_seconds ?? (nowEpoch - run.started_epoch));
    ratio = Math.max(0, Math.min(1, elapsed / total));
    text =
      typeof run.remaining_seconds === "number"
        ? `剩 ${fmtDuration(run.remaining_seconds)}`
        : `${fmtDuration(elapsed)} / ${fmtDuration(total)}`;
  }
  const warn = typeof run.remaining_seconds === "number" && run.remaining_seconds < 2700;
  return { ratio, text, warn };
}

function summarizeSlots(runs) {
  const seen = new Set();
  const labels = [];
  for (const r of runs) {
    const slots = (r.gpu_binding && r.gpu_binding.slots) || [];
    for (const s of slots) {
      const key = `${s.host}#${s.index}`;
      if (seen.has(key)) continue;
      seen.add(key);
      labels.push(key);
    }
  }
  labels.sort();
  return labels;
}

function stableActiveSort(a, b) {
  const sev = (r) => {
    const anoms = r.anomalies || [];
    if (r.effective_status === "crashed" || anoms.some((x) => x.severity === "critical")) return 2;
    if (anoms.some((x) => x.severity === "warning")) return 1;
    return 0;
  };
  const sa = sev(a);
  const sb = sev(b);
  if (sa !== sb) return sb - sa;
  const ta = typeof a.started_epoch === "number" ? a.started_epoch : 0;
  const tb = typeof b.started_epoch === "number" ? b.started_epoch : 0;
  if (ta !== tb) return tb - ta;
  return String(a.run_id || "").localeCompare(String(b.run_id || ""));
}

function renderTaskBrief(tc) {
  const running = (tc && tc.running) || 0;
  const completed = (tc && tc.completed) || 0;
  const blocked = (tc && tc.blocked) || 0;
  const failed = (tc && tc.failed) || 0;
  const bits = [];
  if (running) bits.push(`<span class="tb-ok">${running}跑</span>`);
  if (completed) bits.push(`<span>${completed}完</span>`);
  if (blocked) bits.push(`<span class="tb-warn">${blocked}阻</span>`);
  if (failed) bits.push(`<span class="tb-crit">${failed}败</span>`);
  return bits.join('<span class="sep">·</span>') || '<span class="t-dim">初始化</span>';
}

function renderBenchmarkRail(bm) {
  if (!bm) return "";
  const dir = bm.direction || "max";
  const my = bm.my_public;
  const os = bm.open_source_best;
  const top1 = bm.lb_top1;
  const top10 = bm.lb_top10;
  const gold = bm.lb_gold;
  const silver = bm.lb_silver;
  const bronze = bm.lb_bronze;
  const useMedals = hasMedalCutoffs(bm);
  const vals = (useMedals ? [my, os, bronze, silver, gold, top1] : [my, os, top1, top10]).filter(isFiniteNum);
  if (vals.length < 2) return "";
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  if (hi - lo <= 1e-12) return "";

  const pctOf = (v) => {
    const raw = dir === "min" ? (hi - v) / (hi - lo) : (v - lo) / (hi - lo);
    return Math.max(4, Math.min(96, 4 + raw * 92));
  };

  const myPct = isFiniteNum(my) ? pctOf(my) : null;
  const osPct = isFiniteNum(os) ? pctOf(os) : null;
  const t10Pct = !useMedals && isFiniteNum(top10) ? pctOf(top10) : null;
  const bronzePct = useMedals && isFiniteNum(bronze) ? pctOf(bronze) : null;
  const silverPct = useMedals && isFiniteNum(silver) ? pctOf(silver) : null;
  const goldPct = useMedals && isFiniteNum(gold) ? pctOf(gold) : null;
  const beatOs = isScoreStrictlyBetter(my, os, dir);
  const tieOrBeatOs = isScoreAtLeast(my, os, dir);
  const fillCls = beatOs ? "ok" : tieOrBeatOs ? "mid" : "chase";

  const tipParts = [
    isFiniteNum(my) ? `我的公榜 ${fmtScore(my)}` : "",
    isFiniteNum(os) ? `开源最高 ${fmtScore(os)}` : "",
    useMedals ? formatMedalTooltip(bm) : isFiniteNum(top10) ? `Top10 ${fmtScore(top10)}` : "",
    isFiniteNum(top1) ? `公榜#1 ${fmtScore(top1)}` : "",
  ].filter(Boolean);

  // Public LB vs Public LB gap storytelling (never mixes local CV!)
  let leftGapHtml = "";
  if (isFiniteNum(my) && isFiniteNum(os)) {
    const gap = Math.abs(my - os);
    if (beatOs) {
      leftGapHtml = `<span class="gap-win">已超开源 ${escapeHtml(fmtCompactScore(gap))}</span>`;
    } else if (tieOrBeatOs) {
      leftGapHtml = `<span class="t-sec">持平开源最高</span>`;
    } else {
      leftGapHtml = `<span class="gap-chase">距开源差 ${escapeHtml(fmtCompactScore(gap))}</span>`;
    }
  }

  let rightGapHtml = "";
  const nextTgt = nextMedalTarget(bm);
  if (nextTgt) {
    const g = Math.abs(nextTgt.score - my);
    if (nextTgt.key === "top1" && (nextTgt.reachedAll || g <= 1e-12)) {
      rightGapHtml = `<span class="gap-win">已达榜首</span>`;
    } else if (nextTgt.reachedAll) {
      rightGapHtml = `<span class="gap-win">已达${escapeHtml(nextTgt.shortLabel)}牌区</span>`;
    } else if (nextTgt.key === "gold" || nextTgt.key === "silver" || nextTgt.key === "bronze") {
      rightGapHtml = `<span class="t-dim">距${escapeHtml(nextTgt.shortLabel)}差 ${escapeHtml(fmtCompactScore(g))}</span>`;
    } else if (nextTgt.key === "top10") {
      rightGapHtml = `<span class="t-dim">距 Top10 差 ${escapeHtml(fmtCompactScore(g))}</span>`;
    } else {
      rightGapHtml = `<span class="t-dim">距榜首 ${escapeHtml(fmtCompactScore(g))}</span>`;
    }
  }

  return `
    <div class="bm-rail" title="${escapeHtml(tipParts.join(" · "))}">
      <div class="bm-rail-track">
        ${myPct !== null ? `<div class="bm-rail-fill ${fillCls}" style="width:${myPct.toFixed(1)}%"></div>` : ""}
        ${osPct !== null ? `<span class="bm-tick os" style="left:${osPct.toFixed(1)}%" title="开源最高 ${escapeHtml(fmtScore(os))}"></span>` : ""}
        ${bronzePct !== null ? `<span class="bm-tick bronze" style="left:${bronzePct.toFixed(1)}%" title="铜牌线${bm.lb_bronze_rank ? ` (#${bm.lb_bronze_rank})` : ""} ${escapeHtml(fmtScore(bronze))}"></span>` : ""}
        ${silverPct !== null ? `<span class="bm-tick silver" style="left:${silverPct.toFixed(1)}%" title="银牌线${bm.lb_silver_rank ? ` (#${bm.lb_silver_rank})` : ""} ${escapeHtml(fmtScore(silver))}"></span>` : ""}
        ${goldPct !== null ? `<span class="bm-tick gold" style="left:${goldPct.toFixed(1)}%" title="金牌线${bm.lb_gold_rank ? ` (#${bm.lb_gold_rank})` : ""} ${escapeHtml(fmtScore(gold))}"></span>` : ""}
        ${t10Pct !== null ? `<span class="bm-tick t10" style="left:${t10Pct.toFixed(1)}%" title="Top 10 ${escapeHtml(fmtScore(top10))}"></span>` : ""}
        ${myPct !== null ? `<span class="bm-dot ${fillCls}" style="left:${myPct.toFixed(1)}%"></span>` : ""}
      </div>
      ${
        leftGapHtml || rightGapHtml
          ? `<div class="bm-gap-line mono"><span>${leftGapHtml}</span><span>${rightGapHtml}</span></div>`
          : ""
      }
    </div>`;
}

function openSourceMetaLabel(bm) {
  if (!bm || !isFiniteNum(bm.open_source_best)) return "";
  if (bm.open_source_source === "kaggle_notebook" || bm.open_source_source === "manifest_notebook") {
    return "开源 Notebook";
  }
  return "公开基线";
}

function openSourceTooltip(bm) {
  if (!bm || !isFiniteNum(bm.open_source_best)) return "暂无开源公开成绩";
  const src = openSourceMetaLabel(bm);
  const ref = bm.open_source_ref ? ` · ${bm.open_source_ref}` : "";
  const title = bm.open_source_title ? ` (${bm.open_source_title})` : "";
  return `${src}: ${fmtScore(bm.open_source_best)}${ref}${title}`;
}

function renderActiveSubRow(run, nowEpoch, showComp = false) {
  const accent = compColor(run.competition);
  const budget = computeTimeBudget(run, nowEpoch);
  const hasDelta =
    typeof run.baseline_score === "number" &&
    typeof run.best_local_score === "number" &&
    Math.abs(run.best_local_score - run.baseline_score) > 1e-12;
  const deltaHtml = hasDelta ? fmtDeltaChip(run.delta_vs_baseline, run.metric_mode) : "";
  const pubHtml =
    typeof run.best_public_score === "number"
      ? `<span class="pub-tag" title="Kaggle Public LB（与本地分独立口径）">LB ${escapeHtml(fmtScore(run.best_public_score))}</span>`
      : "";

  const slots = ((run.gpu_binding && run.gpu_binding.slots) || []).slice(0, 2);
  const gpuText = slots
    .map((s) => {
      const live = s.live;
      const busy = live && (live.memory_used_mb >= 200 || live.utilization_pct >= 5);
      return busy
        ? `${s.host}#${s.index} ${Math.round(live.utilization_pct)}%`
        : `${s.host}#${s.index}`;
    })
    .join(", ");

  const metaParts = [
    showComp ? shortComp(run.competition) : "",
    budget.text,
    gpuText,
    run.model_requests != null ? `${fmtCount(run.model_requests)} req` : "",
    fmtCost(run.cost_usd),
    fmtRelativeAgo(run.last_activity_epoch, nowEpoch),
  ].filter(Boolean);

  const profileTag = run.profile === "competition" ? `<span class="prof-tag comp">实战</span>` : "";
  const midPhaseTag = run.mid_in_flight_phase
    ? `<span class="mid-phase-pill mono" title="Type C / MID 流水线进行中">MID:${escapeHtml(run.mid_in_flight_phase)}</span>`
    : "";

  return `
    <div class="run-subrow" data-run-id="${escapeHtml(run.run_id)}">
      <div class="rs-left">
        ${statusDot(run.effective_status)}
        <div class="rs-info">
          <div class="rs-title">
            <span>${escapeHtml(run.name)}</span>
            ${showComp ? `<span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>` : ""}
            ${profileTag}
            ${run.u_enabled ? `<span class="u-mark">U+</span>` : ""}
            ${midPhaseTag}
          </div>
          <div class="rs-meta mono">
            ${renderTaskBrief(run.task_counts)}
            ${metaParts.length ? `<span class="sep">·</span><span>${escapeHtml(metaParts.join(" · "))}</span>` : ""}
          </div>
        </div>
      </div>
      <div class="rs-right">
        <div class="rs-score-line">
          <span class="rs-score mono">${escapeHtml(fmtScore(run.best_local_score ?? run.baseline_score))}</span>
          ${deltaHtml}
          ${pubHtml}
        </div>
        <span class="rs-arrow" aria-hidden="true">${iconChevron("right")}</span>
      </div>
    </div>`;
}

function groupActiveByComp(activeRuns) {
  const map = new Map();
  for (const r of activeRuns) {
    const key = r.competition || "unknown";
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(r);
  }
  const groups = [];
  for (const [comp, runs] of map.entries()) {
    const mode = runs[0].metric_mode || "max";
    const metricName = runs[0].metric_name || "score";

    let bestRun = runs[0];
    let bestScore = typeof bestRun.best_local_score === "number" ? bestRun.best_local_score : null;
    for (const r of runs) {
      if (isBetterScore(r.best_local_score, bestScore, mode)) {
        bestScore = r.best_local_score;
        bestRun = r;
      }
    }

    let bestPub = null;
    for (const r of runs) {
      if (isBetterScore(r.best_public_score, bestPub, mode)) {
        bestPub = r.best_public_score;
      }
    }

    let hasCrit = false;
    let hasWarn = false;
    const aggTasks = { running: 0, completed: 0, blocked: 0, failed: 0 };
    let tightestRun = runs[0];
    let minRem = Infinity;
    let latestActivity = 0;

    for (const r of runs) {
      const anoms = r.anomalies || [];
      if (r.effective_status === "crashed" || anoms.some((a) => a.severity === "critical")) hasCrit = true;
      if (anoms.some((a) => a.severity === "warning")) hasWarn = true;
      const tc = r.task_counts || {};
      aggTasks.running += tc.running || 0;
      aggTasks.completed += tc.completed || 0;
      aggTasks.blocked += tc.blocked || 0;
      aggTasks.failed += tc.failed || 0;
      if (typeof r.remaining_seconds === "number" && r.remaining_seconds < minRem) {
        minRem = r.remaining_seconds;
        tightestRun = r;
      }
      if (typeof r.last_activity_epoch === "number" && r.last_activity_epoch > latestActivity) {
        latestActivity = r.last_activity_epoch;
      }
    }

    groups.push({
      competition: comp,
      runs,
      mode,
      metricName,
      bestRun,
      bestScore: bestScore ?? bestRun.baseline_score,
      bestPub,
      hasCrit,
      hasWarn,
      aggTasks,
      tightestRun,
      latestActivity,
    });
  }

  groups.sort((a, b) => {
    const aSev = a.hasCrit ? 2 : a.hasWarn ? 1 : 0;
    const bSev = b.hasCrit ? 2 : b.hasWarn ? 1 : 0;
    if (aSev !== bSev) return bSev - aSev;
    if (a.runs.length !== b.runs.length) return b.runs.length - a.runs.length;
    return String(a.competition).localeCompare(String(b.competition));
  });
  return groups;
}

function summaryTagTone(tag) {
  const t = String(tag || "");
  if (!t) return "accent";
  if (/领先|远超|已超|前十|榜首|稳居|破纪录/.test(t)) return "ok";
  if (/零|落后|卡住|报错|退化|无新|急需|失败|未破/.test(t)) return "warn";
  if (/截榜|结束/.test(t)) return "muted";
  return "accent";
}

export function renderSummaryBody(slug, sumObj, hasRuns, nowEpoch, compact = false) {
  const ready = Boolean(sumObj && sumObj.ready);
  const generating = Boolean(sumObj && sumObj.generating);

  if (!ready) {
    if (generating) {
      return `
        <div class="sum-card ${compact ? "is-compact" : ""}">
          <div class="sum-loading">
            <span class="live-dot pulsing" style="width:6px;height:6px;"></span>
            <span>正在生成大白话方案总结…</span>
            <span class="t-dim mono">约 15s · 后台运行</span>
          </div>
        </div>`;
    }
    const errHint = sumObj && sumObj.last_error ? "上次生成失败，可点击重试" : "尚未生成该赛题总结";
    return `
      <div class="sum-card ${compact ? "is-compact" : ""}">
        <div class="sum-empty">
          <span class="t-sec">${escapeHtml(errHint)}</span>
          <button class="sum-refresh-btn" type="button" data-refresh-summary="${escapeHtml(slug)}">立即总结</button>
        </div>
      </div>`;
  }

  const tone = summaryTagTone(sumObj.status_tag);
  const modelLabel = sumObj.model_label || "AI";
  const ago = sumObj.updated_at ? fmtRelativeAgo(sumObj.updated_at, nowEpoch) : "";
  const metaTip = [
    sumObj.model ? `模型: ${sumObj.model}` : "",
    sumObj.latency_s != null ? `耗时 ${sumObj.latency_s}s` : "",
    sumObj.engine === "gateway" ? "自动兜底通道" : "主力通道",
  ]
    .filter(Boolean)
    .join(" · ");

  const rightStatus = generating
    ? `<span class="sum-updating mono"><i class="live-mini-dot"></i>更新中…</span>`
    : `<span class="sum-meta mono" title="${escapeHtml(metaTip)}">${escapeHtml(modelLabel)}${ago ? ` · ${escapeHtml(ago)}` : ""}</span>`;

  const em = sumObj.evidence_meta || {};
  const provBits = [];
  if (Array.isArray(em.runs) && em.runs.length) provBits.push(`近期实验: ${em.runs.join(", ")}`);
  if (em.tree) provBits.push(`研究树: ${em.tree}`);
  if (em.has_note) provBits.push("组合策略笔记");
  if (em.has_live_lb) provBits.push("Kaggle 实时公榜");
  const provHtml = provBits.length
    ? `<details class="sum-prov"><summary>依据来源</summary><div class="sum-prov-body mono">${escapeHtml(provBits.join(" · "))}</div></details>`
    : `<span></span>`;

  const compareBtn =
    hasRuns && !compact
      ? `<button class="sum-link-btn" type="button" data-open-comp="${escapeHtml(slug)}">实验对比 →</button>`
      : "";

  return `
    <div class="sum-card ${compact ? "is-compact" : ""}">
      <div class="sum-head">
        <span class="sum-tag ${tone}">${escapeHtml(sumObj.status_tag)}</span>
        <span class="sum-head-right">
          ${rightStatus}
          <button class="sum-refresh-btn" type="button" data-refresh-summary="${escapeHtml(slug)}" ${generating ? "disabled" : ""} title="重读最新实验、研究树和公榜并重新生成总结">重总结</button>
        </span>
      </div>
      <div class="sum-rows">
        <div class="sum-row">
          <span class="sum-k">现在怎么做</span>
          <span class="sum-v">${escapeHtml(sumObj.strategy)}</span>
        </div>
        <div class="sum-row">
          <span class="sum-k is-warn">卡在哪里</span>
          <span class="sum-v">${escapeHtml(sumObj.blocker)}</span>
        </div>
        <div class="sum-row">
          <span class="sum-k is-next">下一步</span>
          <span class="sum-v">${escapeHtml(sumObj.next_step)}</span>
        </div>
      </div>
      <div class="sum-foot">
        ${provHtml}
        ${compareBtn}
      </div>
    </div>`;
}

function renderTrackCard(group, bm, sumObj, nowEpoch, isExpanded, isSummaryOpen) {
  const accent = compColor(group.competition);
  const best = group.bestRun;
  const hasDelta =
    typeof best.baseline_score === "number" &&
    typeof best.best_local_score === "number" &&
    Math.abs(best.best_local_score - best.baseline_score) > 1e-12;
  const deltaHtml = hasDelta ? fmtDeltaChip(best.delta_vs_baseline, group.mode) : "";

  const budget = computeTimeBudget(group.tightestRun, nowEpoch);
  const timePrefix = group.runs.length > 1 && budget.text.startsWith("剩 ") ? "最短" : "";
  const slotLabels = summarizeSlots(group.runs);
  const gpuSummary =
    slotLabels.length > 1 ? `${slotLabels[0]} +${slotLabels.length - 1}` : slotLabels[0] || "";
  const gpuTip = slotLabels.join(", ");

  const sparkSvg = renderSparkline(best.sparkline, best.baseline_score, accent);
  const stateCls = group.hasCrit ? "is-crit" : group.hasWarn ? "is-warn" : "";
  const statusTag = group.hasCrit
    ? `<span class="state-inline crit">异常</span>`
    : group.hasWarn
      ? `<span class="state-inline warn">提醒</span>`
      : "";

  const hasBm = bm && (isFiniteNum(bm.my_public) || isFiniteNum(bm.open_source_best) || isFiniteNum(bm.lb_top1));
  const rankBadgeHtml = bm ? renderRankPctBadge(bm.rank, bm.total_teams) : "";
  let trioHtml = "";
  if (hasBm) {
    const dir = bm.direction || group.mode;
    const beatOs = isScoreStrictlyBetter(bm.my_public, bm.open_source_best, dir);
    const liveBadge = bm.my_public_source === "live_rsi" ? `<span class="live-micro">实时</span>` : "";
    const rankSub =
      bm.rank && bm.total_teams
        ? `#${bm.rank} / ${bm.total_teams}`
        : beatOs
          ? "已超开源"
          : isFiniteNum(bm.my_public)
            ? "Public LB"
            : "暂无提交";
    const osSub = openSourceMetaLabel(bm) || "—";
    const top1Sub = isFiniteNum(bm.lb_top10)
      ? `Top10 ${fmtCompactScore(bm.lb_top10)}`
      : dir === "min"
        ? "越低越好"
        : "越高越好";

    const medalStripHtml = hasMedalCutoffs(bm)
      ? `<div class="bm-medal-bar">${renderMedalCutoffs(bm, { showRanks: true })}</div>`
      : "";

    trioHtml = `
      <div class="bm-trio">
        <div class="bm-col is-hero">
          <span class="bm-lbl">我的公榜 ${liveBadge}</span>
          <span class="bm-val bm-val-hero mono ${beatOs ? "is-win" : ""}">${escapeHtml(fmtCompactScore(bm.my_public))}</span>
          <span class="bm-sub mono">${escapeHtml(rankSub)}</span>
        </div>
        <div class="bm-col" title="${escapeHtml(openSourceTooltip(bm))}">
          <span class="bm-lbl">开源最高</span>
          <span class="bm-val mono">${escapeHtml(fmtCompactScore(bm.open_source_best))}</span>
          <span class="bm-sub">${escapeHtml(osSub)}</span>
        </div>
        <div class="bm-col">
          <span class="bm-lbl">公榜最高</span>
          <span class="bm-val mono">${escapeHtml(fmtCompactScore(bm.lb_top1))}</span>
          <span class="bm-sub mono">${escapeHtml(top1Sub)}</span>
        </div>
      </div>
      ${medalStripHtml}
      ${renderBenchmarkRail(bm)}`;
  }

  const localLineHtml = hasBm
    ? `
      <div class="local-pulse">
        <span class="lp-left">
          <span class="lp-lbl">本地最优</span>
          <span class="lp-val mono">${escapeHtml(fmtScore(group.bestScore))}</span>
          ${deltaHtml}
        </span>
        <span class="lp-metric mono t-dim">${escapeHtml(group.metricName)} · ${escapeHtml(group.mode)}</span>
      </div>`
    : `
      <div class="track-score-row">
        <div class="track-score-main">
          <span class="track-score mono">${escapeHtml(fmtScore(group.bestScore))}</span>
          ${deltaHtml}
        </div>
        <span class="track-metric mono">${escapeHtml(group.metricName)} · ${escapeHtml(group.mode)}</span>
      </div>`;

  const toggleLabel = isExpanded
    ? `收起 ${group.runs.length} 个实验`
    : group.runs.length === 1
      ? `查看具体实验 · ${group.runs[0].name}`
      : `查看 ${group.runs.length} 个具体实验`;

  const subRowsHtml = isExpanded
    ? `<div class="track-runs">${group.runs.map((r) => renderActiveSubRow(r, nowEpoch, false)).join("")}</div>`
    : "";

  const deadlineHtml =
    bm && bm.deadline
      ? renderDeadlineBadge(bm.deadline, bm.ended, nowEpoch)
      : `<span class="mono t-dim" style="font-size:10px;">${escapeHtml(`${group.metricName} · ${group.mode}`)}</span>`;

  const sumPreviewTag =
    sumObj && sumObj.ready && sumObj.status_tag
      ? `<span class="sum-tag ${summaryTagTone(sumObj.status_tag)} is-mini">${escapeHtml(sumObj.status_tag)}</span>`
      : sumObj && sumObj.generating
        ? `<span class="mono t-dim" style="font-size:10px;">总结生成中…</span>`
        : `<span class="mono t-dim" style="font-size:10px;">查看大白话总结</span>`;

  const activeSummaryDrawer = isSummaryOpen
    ? `<div class="track-sum-wrap">${renderSummaryBody(group.competition, sumObj, true, nowEpoch, true)}</div>`
    : "";

  const hasCompProfile = group.runs.some((r) => r.profile === "competition");
  const hasDynPool = group.runs.some((r) => r.gpu_binding && r.gpu_binding.dynamic_gpu_pool);
  const inFlightMid = group.runs.find((r) => r.mid_in_flight_phase);
  const sq = bm && bm.submission_quota ? bm.submission_quota : null;
  const trackQuotaPill =
    sq && !bm.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
      ? `<span class="sb-quota-pill ${sq.remaining_today === 0 ? "crit" : sq.remaining_today <= 1 ? "warn" : "ok"} mono" title="今日 UTC 剩余提交 ${sq.remaining_today}/${sq.daily_limit}${isFiniteNum(sq.total_remaining_until_deadline) ? ` · 截榜前余 ~${sq.total_remaining_until_deadline} 次` : ""}">余${sq.remaining_today}/${sq.daily_limit}</span>`
      : "";

  return `
    <article class="plate track-card ${stateCls}" style="--comp-c:${escapeHtml(accent)}">
      <div class="track-body">
        <div class="track-head">
          <div class="track-id">
            <span class="comp-emblem mono" aria-hidden="true">${escapeHtml(compMonogram(group.competition))}</span>
            <div class="track-id-text">
              <div class="track-title-group">
                <h3 class="track-name" title="${escapeHtml(group.competition)}">${escapeHtml(shortComp(group.competition))}</h3>
                <span class="track-live-pill mono"><i class="live-mini-dot"></i>${group.runs.length}路</span>
                ${hasCompProfile ? `<span class="prof-tag comp">实战</span>` : ""}
                ${statusTag}
              </div>
              <div class="track-sub-row">
                ${rankBadgeHtml}
                ${deadlineHtml}
                ${trackQuotaPill}
                ${hasDynPool ? `<span class="prof-tag pool">动态池</span>` : ""}
                ${inFlightMid ? `<span class="mid-phase-pill mono">MID:${escapeHtml(inFlightMid.mid_in_flight_phase)}</span>` : ""}
              </div>
            </div>
          </div>
          ${sparkSvg}
        </div>

        ${trioHtml}
        ${localLineHtml}

        <div class="track-progress">
          <div class="bar-track">
            <div class="bar-fill ${budget.warn ? "warn" : ""}" style="width:${Math.max(4, Math.round(budget.ratio * 100))}%"></div>
          </div>
          <div class="track-meta mono">
            <span class="tm-left">
              <span>${escapeHtml(timePrefix + budget.text)}</span>
              <span class="sep">·</span>
              ${renderTaskBrief(group.aggTasks)}
            </span>
            <span class="tm-right t-dim" title="${escapeHtml(gpuTip)}">
              ${gpuSummary ? `<span>${escapeHtml(gpuSummary)}</span><span class="sep">·</span>` : ""}
              <span>${escapeHtml(fmtRelativeAgo(group.latestActivity, nowEpoch))}</span>
            </span>
          </div>
        </div>
      </div>

      <button class="track-toggle track-sum-toggle ${isSummaryOpen ? "open" : ""}" type="button" data-toggle-active-summary="${escapeHtml(group.competition)}" aria-expanded="${isSummaryOpen ? "true" : "false"}">
        <span class="tt-label tt-sum-head">
          <span>方案与卡点</span>
          ${sumPreviewTag}
        </span>
        <span class="tt-chev">${iconChevron(isSummaryOpen ? "up" : "down")}</span>
      </button>
      ${activeSummaryDrawer}

      <button class="track-toggle ${isExpanded ? "open" : ""}" type="button" data-toggle-comp="${escapeHtml(group.competition)}" aria-expanded="${isExpanded ? "true" : "false"}">
        <span class="tt-label">${escapeHtml(toggleLabel)}</span>
        <span class="tt-chev">${iconChevron(isExpanded ? "up" : "down")}</span>
      </button>
      ${subRowsHtml}
    </article>`;
}

function renderStandingsRows(list, summaries, openSummarySlugs, nowEpoch, excludedComps = null, allowExclude = false) {
  return list
    .map((s) => {
      const isExcluded = Boolean(allowExclude && excludedComps && excludedComps.has(s.competition));
      const accent = compColor(s.competition);
      const dir = s.direction || "max";
      const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
      const behindOs = isScoreStrictlyBetter(s.open_source_best, s.my_public, dir);
      const myCls = beatOs ? "is-win" : behindOs ? "is-chase" : "";
      const liveMark = s.my_public_source === "live_rsi" ? `<span class="live-micro">实时</span>` : "";
      const endedMark = s.ended && s.active_count === 0 ? `<span class="ended-micro">截榜</span>` : "";
      const rankInfo = getRankPctInfo(s.rank, s.total_teams);
      const rankLine = s.rank && s.total_teams ? `#${s.rank}/${s.total_teams}` : s.direction === "min" ? "min" : "max";
      const rankDeltaHtml = renderRankDelta(s.rank_delta, s.rank_delta_date);
      const pctBadgeHtml = renderRankPctBadge(s.rank, s.total_teams);
      const sq = s.submission_quota || null;
      const quotaPillHtml =
        sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
          ? `<span class="sb-quota-pill ${sq.remaining_today === 0 ? "crit" : sq.remaining_today <= 1 ? "warn" : "ok"} mono" title="今日 UTC 剩余 ${sq.remaining_today}/${sq.daily_limit} 次${sq.pending_today ? ` (评测中 ${sq.pending_today})` : ""}${isFiniteNum(sq.total_remaining_until_deadline) ? ` · 截榜前余 ~${sq.total_remaining_until_deadline} 次` : ""}">余${sq.remaining_today}/${sq.daily_limit}</span>`
          : "";
      const dlPillHtml = renderDeadlineBadge(s.deadline, s.ended, nowEpoch);
      const pctBarHtml = rankInfo
        ? `<div class="sb-pct-bar"><span class="sb-pct-fill ${rankInfo.tier}" style="width:${rankInfo.barPct.toFixed(0)}%"></span></div>`
        : "";
      const osTag = s.open_source_source === "baseline" ? "基线" : "";
      const medalTip = formatMedalTooltip(s);
      const t10Tip = isFiniteNum(s.lb_top10) ? `Top 10: ${fmtScore(s.lb_top10)}` : "";
      const sumObj = summaries ? summaries[s.competition] : null;
      const isOpen = Boolean(openSummarySlugs && openSummarySlugs.has(s.competition));
      const rowTip = [
        s.title || s.competition,
        sumObj && sumObj.ready && sumObj.status_tag ? `【${sumObj.status_tag}】` : "",
        rankInfo ? `${rankLine} (${rankInfo.label})` : rankLine,
        sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
          ? `今日余 ${sq.remaining_today}/${sq.daily_limit} 次`
          : "",
        openSourceTooltip(s),
        medalTip || t10Tip,
        s.deadline ? `截榜 ${s.deadline} UTC` : "",
        "点击展开方案与卡点总结",
      ]
        .filter(Boolean)
        .join(" | ");

      const hasRuns = (s.total_runs || 0) > 0;
      const sumIndicator =
        sumObj && sumObj.generating
          ? `<span class="sb-sum-dot pulsing" title="方案总结生成中"></span>`
          : `<span class="sb-chev ${isOpen ? "open" : ""}" aria-hidden="true">${iconChevron(isOpen ? "up" : "down")}</span>`;

      const detailRow = isOpen
        ? `<tr class="sb-sum-row"><td colspan="5">${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}</td></tr>`
        : "";

      const excludeBtnHtml = allowExclude
        ? `<button class="sb-excl-btn mono ${isExcluded ? "is-excluded" : ""}" type="button" data-toggle-exclude="${escapeHtml(s.competition)}" title="${isExcluded ? "点击恢复计入统计口径" : "排除此赛题（不计入均分/奖牌/前20%/超开源）"}">${isExcluded ? "已排·恢复" : "排除"}</button>`
        : "";
      const medalCellHtml = renderMedalCutoffs(s, { compact: true }) || `<span class="t-dim mono">—</span>`;
      const rowTone = beatOs ? "ok" : behindOs ? "over" : "mid";
      const rowPct = rankInfo ? rankInfo.barPct.toFixed(1) : "0";

      return `
        <tr class="sb-row clickable ${isOpen ? "is-open" : ""} ${isExcluded ? "is-excluded" : ""}" data-toggle-summary="${escapeHtml(s.competition)}" data-row-tone="${rowTone}" style="--row-pct:${rowPct}%" aria-expanded="${isOpen ? "true" : "false"}" title="${escapeHtml(rowTip)}">
          <td class="sb-comp-cell">
            <div class="sb-comp-main">
              <span class="comp-dot ${s.active_count > 0 ? "is-live" : ""}" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name">${escapeHtml(shortComp(s.competition))}</span>
              ${s.active_count > 0 ? `<span class="sb-act mono">${s.active_count}跑</span>` : endedMark}
              ${excludeBtnHtml}
              ${sumIndicator}
            </div>
            <div class="sb-rank-row mono">
              <span class="sb-sub">${escapeHtml(rankLine)}</span>
              ${rankDeltaHtml}
              ${pctBadgeHtml}
              ${quotaPillHtml}
              ${dlPillHtml}
            </div>
            ${pctBarHtml}
          </td>
          <td class="sb-num-cell mono">
            <div class="sb-val ${myCls}">${escapeHtml(fmtCompactScore(s.my_public))}${liveMark}</div>
          </td>
          <td class="sb-num-cell mono" title="${escapeHtml(openSourceTooltip(s))}">
            <div class="sb-val t-sec">${escapeHtml(fmtCompactScore(s.open_source_best))}</div>
            ${osTag ? `<div class="sb-sub">${osTag}</div>` : ""}
          </td>
          <td class="sb-medal-cell mono" title="${escapeHtml(medalTip || "同步公榜 CSV 后自动显示金/银/铜线")}">
            ${medalCellHtml}
          </td>
          <td class="sb-num-cell mono">
            <div class="sb-val">${escapeHtml(fmtCompactScore(s.lb_top1))}</div>
            ${isFiniteNum(s.lb_top10) ? `<div class="sb-sub">T10 ${escapeHtml(fmtCompactScore(s.lb_top10))}</div>` : ""}
          </td>
        </tr>${detailRow}`;
    })
    .join("");
}

function fmtPrizeCompact(prizeUsd, rewardStr) {
  if (typeof prizeUsd === "number" && Number.isFinite(prizeUsd) && prizeUsd > 0) {
    if (prizeUsd >= 1000) {
      const k = prizeUsd / 1000;
      return `$${Number.isInteger(k) ? k : k.toFixed(1)}K`;
    }
    return `$${prizeUsd}`;
  }
  return rewardStr ? String(rewardStr) : "";
}

function renderCuratedMedalRows(list, summaries, openSummarySlugs, nowEpoch) {
  return list
    .map((s) => {
      const accent = compColor(s.competition);
      const dir = s.direction || "max";
      const hasMy = isFiniteNum(s.my_public);
      const beatOs = hasMy && isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
      const behindOs = hasMy && isScoreStrictlyBetter(s.open_source_best, s.my_public, dir);
      const myCls = beatOs ? "is-win" : behindOs ? "is-chase" : "";
      const liveMark = s.my_public_source === "live_rsi" ? `<span class="live-micro">实时</span>` : "";
      const endedMark = s.ended && s.active_count === 0 ? `<span class="ended-micro">截榜</span>` : "";
      const rankInfo = getRankPctInfo(s.rank, s.total_teams);
      const teamsTxt = isFiniteNum(s.total_teams) ? `${Number(s.total_teams).toLocaleString()}队` : "";
      const rankLine =
        s.rank && s.total_teams
          ? `#${s.rank}/${s.total_teams}`
          : teamsTxt
            ? `${teamsTxt} · ${hasMy ? "已提交" : "未参赛"}`
            : s.direction === "min"
              ? "min"
              : "max";
      const rankDeltaHtml = renderRankDelta(s.rank_delta, s.rank_delta_date);
      const pctBadgeHtml = renderRankPctBadge(s.rank, s.total_teams);
      const sq = s.submission_quota || null;
      const quotaPillHtml =
        sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
          ? `<span class="sb-quota-pill ${sq.remaining_today === 0 ? "crit" : sq.remaining_today <= 1 ? "warn" : "ok"} mono" title="今日 UTC 剩余 ${sq.remaining_today}/${sq.daily_limit} 次">余${sq.remaining_today}/${sq.daily_limit}</span>`
          : isFiniteNum(s.max_daily_submissions)
            ? `<span class="cur-pill mono" title="每日提交上限">日限${s.max_daily_submissions}/天</span>`
            : "";
      const dlPillHtml = renderDeadlineBadge(s.deadline, s.ended, nowEpoch);
      const mergerShort = s.merger_deadline ? String(s.merger_deadline).slice(5, 10) : "";
      const mergerPillHtml = mergerShort
        ? `<span class="cur-pill ${s.closing_soon ? "is-urgent" : ""} mono" title="合队截止 ${escapeHtml(s.merger_deadline)} UTC">合队${escapeHtml(mergerShort)}</span>`
        : "";
      const prizeTxt = fmtPrizeCompact(s.prize_usd, s.reward);
      const catPrizePill = `<span class="cur-pill mono">${escapeHtml([s.category, prizeTxt].filter(Boolean).join(" · "))}</span>`;
      const formatPill = `<span class="cur-pill mono">${s.kernels_only ? "代码赛" : "Type A"}</span>`;
      const medalTagPill = `<span class="cur-pill is-medal mono" title="Kaggle 正式发奖牌赛 (awards_points=true)">正式奖牌</span>`;
      const statusCls = s.closing_soon ? "is-urgent" : s.participation === "new" ? "is-new" : "is-entered";
      const statusPrefix = s.participation === "new" ? "✨ " : s.closing_soon ? "⏰ " : "";
      const statusPill = s.status_badge
        ? `<span class="cur-badge ${statusCls} mono">${statusPrefix}${escapeHtml(s.status_badge)}</span>`
        : "";
      const runsBtn =
        (s.total_runs || 0) > 0
          ? `<button class="cur-runs-btn mono" type="button" data-open-comp="${escapeHtml(s.competition)}" title="点击查看本机 ${s.total_runs} 轮实验对比">本机${s.total_runs}轮${s.tree_path ? " · 有树" : ""} →</button>`
          : "";
      const extLink = s.kaggle_url
        ? `<a class="cur-ext-link mono" href="${escapeHtml(s.kaggle_url)}" target="_blank" rel="noopener noreferrer" data-stop-prop="1" title="在 Kaggle 打开 ${escapeHtml(s.competition)}">Kaggle ↗</a>`
        : "";
      const pctBarHtml = rankInfo
        ? `<div class="sb-pct-bar"><span class="sb-pct-fill ${rankInfo.tier}" style="width:${rankInfo.barPct.toFixed(0)}%"></span></div>`
        : "";
      const osTag = s.open_source_source === "baseline" ? "基线" : "";
      const medalTip = formatMedalTooltip(s);
      const sumObj = summaries ? summaries[s.competition] : null;
      const isOpen = Boolean(openSummarySlugs && openSummarySlugs.has(s.competition));
      const hasRuns = (s.total_runs || 0) > 0;
      const sumIndicator =
        sumObj && sumObj.generating
          ? `<span class="sb-sum-dot pulsing" title="方案总结生成中"></span>`
          : `<span class="sb-chev ${isOpen ? "open" : ""}" aria-hidden="true">${iconChevron(isOpen ? "up" : "down")}</span>`;
      const detailRow = isOpen
        ? `<tr class="sb-sum-row"><td colspan="5">${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}</td></tr>`
        : "";
      const medalCellHtml = renderMedalCutoffs(s, { compact: true }) || `<span class="t-dim mono">—</span>`;
      const rowTone = beatOs ? "ok" : behindOs ? "over" : "mid";
      const rowPct = rankInfo ? rankInfo.barPct.toFixed(1) : "0";
      const myCellHtml = hasMy
        ? `<div class="sb-val ${myCls}">${escapeHtml(fmtCompactScore(s.my_public))}${liveMark}</div>`
        : `<div class="cur-unentered mono">未参赛</div><div class="sb-sub">待侦察</div>`;

      return `
        <tr class="sb-row clickable cur-row ${isOpen ? "is-open" : ""}" data-toggle-summary="${escapeHtml(s.competition)}" data-row-tone="${rowTone}" style="--row-pct:${rowPct}%" aria-expanded="${isOpen ? "true" : "false"}" title="${escapeHtml(`${s.title || s.competition} | 点击展开方案与卡点总结`)}">
          <td class="sb-comp-cell">
            <div class="sb-comp-main">
              <span class="comp-dot ${s.active_count > 0 ? "is-live" : ""}" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name" title="${escapeHtml(s.title || s.competition)}">${escapeHtml(shortComp(s.competition))}</span>
              ${statusPill}
              ${s.active_count > 0 ? `<span class="sb-act mono">${s.active_count}跑</span>` : endedMark}
              ${extLink}
              ${sumIndicator}
            </div>
            <div class="sb-rank-row mono">
              <span class="sb-sub">${escapeHtml(rankLine)}</span>
              ${rankDeltaHtml}
              ${pctBadgeHtml}
              ${quotaPillHtml}
              ${dlPillHtml}
              ${mergerPillHtml}
            </div>
            <div class="cur-meta-row">
              ${medalTagPill}
              ${catPrizePill}
              ${formatPill}
              ${runsBtn}
            </div>
            ${s.curated_note ? `<div class="cur-note">${escapeHtml(s.curated_note)}</div>` : ""}
            ${pctBarHtml}
          </td>
          <td class="sb-num-cell mono">
            ${myCellHtml}
          </td>
          <td class="sb-num-cell mono" title="${escapeHtml(openSourceTooltip(s))}">
            <div class="sb-val t-sec">${escapeHtml(fmtCompactScore(s.open_source_best))}</div>
            ${osTag ? `<div class="sb-sub">${osTag}</div>` : ""}
          </td>
          <td class="sb-medal-cell mono" title="${escapeHtml(medalTip || "同步公榜 CSV 后自动显示金/银/铜线")}">
            ${medalCellHtml}
          </td>
          <td class="sb-num-cell mono">
            <div class="sb-val">${escapeHtml(fmtCompactScore(s.lb_top1))}</div>
            ${isFiniteNum(s.lb_top10) ? `<div class="sb-sub">T10 ${escapeHtml(fmtCompactScore(s.lb_top10))}</div>` : ""}
          </td>
        </tr>${detailRow}`;
    })
    .join("");
}

function renderCuratedSpecialSection(specialItems, summaries, openSummarySlugs, nowEpoch) {
  if (!Array.isArray(specialItems) || !specialItems.length) return "";
  const cardsHtml = specialItems
    .map((s) => {
      const accent = compColor(s.competition);
      const prizeTxt = fmtPrizeCompact(s.prize_usd, s.reward);
      const dlPillHtml = renderDeadlineBadge(s.deadline, s.ended, nowEpoch);
      const mergerShort = s.merger_deadline ? String(s.merger_deadline).slice(5, 10) : "";
      const teamsTxt = isFiniteNum(s.total_teams) ? `${Number(s.total_teams).toLocaleString()} 队` : "—";
      const limitTxt = isFiniteNum(s.max_daily_submissions) ? `日限 ${s.max_daily_submissions}/天` : "";
      const isOpen = Boolean(openSummarySlugs && openSummarySlugs.has(s.competition));
      const sumObj = summaries ? summaries[s.competition] : null;
      const hasRuns = (s.total_runs || 0) > 0;
      const sumDrawer = isOpen
        ? `<div class="cur-special-sum">${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}</div>`
        : "";
      const extLink = s.kaggle_url
        ? `<a class="cur-ext-link mono" href="${escapeHtml(s.kaggle_url)}" target="_blank" rel="noopener noreferrer" data-stop-prop="1">Kaggle ↗</a>`
        : "";

      return `
        <div class="cur-special-card ${isOpen ? "is-open" : ""}" data-toggle-summary="${escapeHtml(s.competition)}" role="button" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}">
          <div class="cur-special-top">
            <div class="cur-special-id">
              <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <strong class="cur-special-name">${escapeHtml(s.title || shortComp(s.competition))}</strong>
              <span class="cur-badge is-special mono">${escapeHtml(s.tier_label || "$400K 特种 · 非奖牌")}</span>
              <span class="cur-badge is-new mono">✨ ${escapeHtml(s.status_badge || "待侦察 / 未参赛")}</span>
            </div>
            <div class="cur-special-actions">
              ${extLink}
              <span class="sb-chev ${isOpen ? "open" : ""}" aria-hidden="true">${iconChevron(isOpen ? "up" : "down")}</span>
            </div>
          </div>
          <div class="cur-meta-row mono">
            <span class="cur-pill is-nonmedal">awards_points=false · 不计入奖牌统计</span>
            <span class="cur-pill">${escapeHtml([s.category, prizeTxt || s.reward].filter(Boolean).join(" · "))}</span>
            <span class="cur-pill">${escapeHtml(teamsTxt)}</span>
            ${limitTxt ? `<span class="cur-pill">${escapeHtml(limitTxt)}</span>` : ""}
            ${s.metric ? `<span class="cur-pill">${escapeHtml(s.metric)}</span>` : ""}
            ${dlPillHtml}
            ${mergerShort ? `<span class="cur-pill" title="合队截止 ${escapeHtml(s.merger_deadline)} UTC">合队 ${escapeHtml(mergerShort)}</span>` : ""}
          </div>
          ${s.curated_note ? `<div class="cur-note">${escapeHtml(s.curated_note)}</div>` : ""}
          ${sumDrawer}
        </div>`;
    })
    .join("");

  return `
    <div class="cur-special-wrap">
      <div class="cur-subhead is-special mono">
        <span>+1 道 · 特种高奖金备选（awards_points=false · 非奖牌）</span>
        <span class="t-dim">独立隔离展示，不混入正式奖牌赛计数</span>
      </div>
      ${cardsHtml}
    </div>`;
}

function renderStandingsBoard(standings, curatedGroups, syncStatus, summaries, summaryStatus, uiState, nowEpoch) {
  const cgList = Array.isArray(curatedGroups) ? curatedGroups : [];
  if ((!standings || !standings.length) && !cgList.length) return "";
  const boardList = (standings || []).filter((s) => s.group === "board");
  const egguoOther = (standings || []).filter((s) => s.group === "egguo_other");
  const egguoScored = egguoOther.filter((s) => s.has_numeric_lb);
  const egguoNonLb = egguoOther.filter((s) => !s.has_numeric_lb);

  const selectedGroupId = uiState.standingsGroup || "board";
  const activeCurated =
    selectedGroupId !== "board" ? cgList.find((g) => g.id === selectedGroupId) || null : null;

  let syncText = "公榜口径";
  if (syncStatus) {
    if (syncStatus.in_flight && !syncStatus.lb_synced_at) {
      syncText = "Kaggle 同步中…";
    } else if (syncStatus.lb_synced_at) {
      syncText = `自动同步 · ${fmtRelativeAgo(syncStatus.lb_synced_at, nowEpoch)}`;
    }
  }

  const sumMetaText =
    summaryStatus && summaryStatus.board_total_count > 0
      ? summaryStatus.in_flight_count > 0
        ? ` · 摘要 ${summaryStatus.board_ready_count}/${summaryStatus.board_total_count} 同步中`
        : summaryStatus.board_ready_count > 0
          ? ` · 点行看方案`
          : ""
      : "";

  const groupSwitcherHtml = cgList.length
    ? `
      <div class="segmented sb-group-switcher" role="tablist" aria-label="赛题分组切换">
        <button class="seg-btn ${!activeCurated ? "active" : ""}" data-standings-group="board" type="button" role="tab" aria-selected="${!activeCurated ? "true" : "false"}">我的榜单 (${boardList.length})</button>
        ${cgList
          .map(
            (g) =>
              `<button class="seg-btn ${activeCurated && activeCurated.id === g.id ? "active" : ""}" data-standings-group="${escapeHtml(g.id)}" type="button" role="tab" aria-selected="${activeCurated && activeCurated.id === g.id ? "true" : "false"}" title="${escapeHtml(g.subtitle || g.name)}">${escapeHtml(g.short_name || g.name)}</button>`
          )
          .join("")}
      </div>`
    : "";

  let group1Html = "";
  if (activeCurated) {
    const counts = activeCurated.counts || {};
    const medalItems = Array.isArray(activeCurated.medal_items)
      ? activeCurated.medal_items
      : (activeCurated.items || []).filter((it) => it.awards_points === true);
    const specialItems = Array.isArray(activeCurated.special_items)
      ? activeCurated.special_items
      : (activeCurated.items || []).filter((it) => it.awards_points === false);
    const medalStats = computeStandingsStats(medalItems);
    const medalPrizeTxt = fmtPrizeCompact(counts.medal_total_prize_usd, "");
    const specialPrizeTxt = fmtPrizeCompact(counts.special_total_prize_usd, "");

    const curatedKpiBar = `
      <div class="sb-kpi-bar cur-kpi-bar">
        <div class="sb-kpi-cell" title="全站正式发 Kaggle 奖牌活榜（严格仅计 awards_points=true）">
          <span class="sb-kpi-lbl">正式奖牌活榜</span>
          <span class="sb-kpi-val mono">${counts.medal_total ?? medalItems.length}<small> 场</small></span>
          <span class="sb-kpi-sub mono">已参赛 ${counts.medal_entered ?? 0} · 新引入 ${counts.medal_new ?? 0}${counts.medal_closing_soon ? ` · 收尾 ${counts.medal_closing_soon}` : ""}</span>
        </div>
        <div class="sb-kpi-cell" title="仅统计 5 道正式奖牌赛的当前金/银/铜牌区，绝不混入非奖牌特种赛">
          <span class="sb-kpi-lbl">奖牌题战况</span>
          <span class="sb-kpi-val mono">${medalStats.medalTotal}<small>/${medalStats.rankedCount || (counts.medal_entered ?? 0)}</small></span>
          <span class="sb-kpi-sub">${renderMedalCountChips(medalStats)}${medalStats.avgScore100 !== null ? ` · 均${medalStats.avgScore100.toFixed(1)}` : ""}</span>
        </div>
        <div class="sb-kpi-cell">
          <span class="sb-kpi-lbl">奖牌池总奖金</span>
          <span class="sb-kpi-val mono is-ok">${escapeHtml(medalPrizeTxt || "$350K")}</span>
          <span class="sb-kpi-sub mono">5 道正式奖牌赛（不含特种赛）</span>
        </div>
        <div class="sb-kpi-cell cur-kpi-special" title="Google $400K 特种高奖金备选（awards_points=false，非奖牌）">
          <span class="sb-kpi-lbl">特种备选 · 非奖牌</span>
          <span class="sb-kpi-val mono">${counts.special_non_medal_total ?? specialItems.length}<small> 场 · ${escapeHtml(specialPrizeTxt || "$400K")}</small></span>
          <span class="sb-kpi-sub mono">awards_points=false · 独立隔离</span>
        </div>
      </div>`;

    group1Html = `
      <section id="standings-board-section" class="sec-block">
        <div class="sec-head sb-sec-head">
          <h2 class="sec-title">
            <span>${escapeHtml(activeCurated.name)}</span>
            <span class="sec-count mono">${escapeHtml(activeCurated.subtitle || "")} · ${escapeHtml(syncText)}</span>
          </h2>
          ${groupSwitcherHtml}
        </div>

        <div class="plate cur-plate">
          ${curatedKpiBar}
          <div class="cur-subhead mono">
            <span>核心 ${medalItems.length} 道 · 全站正式发奖牌活榜 (awards_points=true)</span>
            <span class="t-dim">已参赛 4 题实时复用主库分数/排名/研究树 · 点行看方案</span>
          </div>
          <table class="sb-table cur-table">
            <thead>
              <tr>
                <th>赛题</th>
                <th class="num">我的公榜</th>
                <th class="num">开源最高</th>
                <th class="num sb-medal-th">金 / 银 / 铜线</th>
                <th class="num">公榜最高</th>
              </tr>
            </thead>
            <tbody>${renderCuratedMedalRows(medalItems, summaries, uiState.openSummarySlugs, nowEpoch)}</tbody>
          </table>
          ${renderCuratedSpecialSection(specialItems, summaries, uiState.openSummarySlugs, nowEpoch)}
        </div>
      </section>`;
  } else if (boardList.length || cgList.length) {
    const excludedSet = uiState.excludedComps instanceof Set ? uiState.excludedComps : new Set();
    const includedBoard = boardList.filter((s) => !excludedSet.has(s.competition));
    const excludedBoard = boardList.filter((s) => excludedSet.has(s.competition));
    const boardStats = computeStandingsStats(includedBoard);
    const scoreTip =
      boardStats.avgScore100 !== null
        ? `百分制 = 100 - (rank / total × 100)，越高越好 · 均位前 ${boardStats.avgPct.toFixed(1)}% · 中位百分制 ${boardStats.medianScore100.toFixed(1)} 分（前 ${boardStats.medianPct.toFixed(1)}%）`
        : "暂无有效排名";
    const beatOsPct = boardStats.osComparable > 0 ? Math.round((boardStats.beatOs / boardStats.osComparable) * 100) : 0;

    const boardSummaryStrip =
      boardStats.rankedCount > 0
        ? `
      <div class="sb-kpi-bar">
        <div class="sb-kpi-cell" title="${escapeHtml(scoreTip)}">
          <span class="sb-kpi-lbl">平均百分制</span>
          <span class="sb-kpi-val mono">${boardStats.avgScore100.toFixed(1)}<small>分</small></span>
          <span class="sb-kpi-sub mono">均前${boardStats.avgPct.toFixed(1)}% · 中位${boardStats.medianScore100.toFixed(1)}</span>
        </div>
        <div class="sb-kpi-cell" title="按 Kaggle 官方队数规则统计当前金/银/铜牌区">
          <span class="sb-kpi-lbl">当前奖牌</span>
          <span class="sb-kpi-val mono">${boardStats.medalTotal}<small>/${boardStats.rankedCount}</small></span>
          <span class="sb-kpi-sub">${renderMedalCountChips(boardStats)}</span>
        </div>
        <div class="sb-kpi-cell">
          <span class="sb-kpi-lbl">前 20% 达标</span>
          <span class="sb-kpi-val mono">${boardStats.top20}<small>/${boardStats.rankedCount}</small></span>
          <span class="sb-kpi-sub mono">前10% 共 ${boardStats.top10} 场</span>
        </div>
        <div class="sb-kpi-cell">
          <span class="sb-kpi-lbl">领先开源</span>
          <span class="sb-kpi-val mono is-ok">${boardStats.beatOs}<small>/${boardStats.osComparable || boardStats.total}</small></span>
          <span class="sb-kpi-sub mono">胜率 ${beatOsPct}%</span>
        </div>
      </div>`
        : "";

    const excludedBarHtml = excludedBoard.length
      ? `
      <div class="sb-excl-bar mono">
        <span class="t-dim">统计已排除 ${excludedBoard.length} 场：</span>
        <span class="sb-excl-chips">
          ${excludedBoard
            .map(
              (s) =>
                `<button class="sb-excl-chip" type="button" data-toggle-exclude="${escapeHtml(s.competition)}" title="点击恢复 ${escapeHtml(s.competition)}">${escapeHtml(shortComp(s.competition))} ×</button>`
            )
            .join("")}
        </span>
        <button class="sb-excl-reset" type="button" id="btn-clear-excluded">恢复全部</button>
      </div>`
      : "";

    const boardCountLabel = excludedBoard.length
      ? `${includedBoard.length}/${boardList.length} 场计入`
      : `${boardList.length} 场`;

    group1Html = `
    <section id="standings-board-section" class="sec-block">
      <div class="sec-head sb-sec-head">
        <h2 class="sec-title">
          <span>我的榜单</span>
          <span class="sec-count mono">${boardCountLabel} · ${escapeHtml(syncText)}${escapeHtml(sumMetaText)}</span>
        </h2>
        ${groupSwitcherHtml}
      </div>

      <div class="plate">
        ${boardSummaryStrip}
        ${excludedBarHtml}
        <table class="sb-table">
          <thead>
            <tr>
              <th>赛题</th>
              <th class="num">我的公榜</th>
              <th class="num">开源最高</th>
              <th class="num sb-medal-th">金 / 银 / 铜线</th>
              <th class="num">公榜最高</th>
            </tr>
          </thead>
          <tbody>${renderStandingsRows(boardList, summaries, uiState.openSummarySlugs, nowEpoch, excludedSet, true)}</tbody>
        </table>
      </div>
    </section>`;
  }

  const egguoScoredActive = egguoScored.filter((s) => !s.ended).length;

  const egguoSyncNote =
    syncStatus && syncStatus.egguo_synced_at
      ? ` · egguo 同步 ${fmtRelativeAgo(syncStatus.egguo_synced_at, nowEpoch)}`
      : "";

  const egStatus = uiState.egguoStatus || "all";
  const egType = uiState.egguoType || "all";
  const egSub = uiState.egguoSub || "all";
  const egQuery = (uiState.egguoSearch || "").trim().toLowerCase();
  const hasEgguoFilter =
    egStatus !== "all" || egType !== "all" || egSub !== "all" || egQuery.length > 0;

  const matchesEgguo = (s) => {
    if (egStatus === "active" && s.ended) return false;
    if (egStatus === "ended" && !s.ended) return false;
    if (egType === "numeric" && !s.has_numeric_lb) return false;
    if (egType === "nonlb" && s.has_numeric_lb) return false;
    if (egSub === "submitted" && !isFiniteNum(s.my_public)) return false;
    if (egSub === "unsubmitted" && isFiniteNum(s.my_public)) return false;
    if (egSub === "beat_os") {
      if (!s.has_numeric_lb || !isScoreStrictlyBetter(s.my_public, s.open_source_best, s.direction || "max")) {
        return false;
      }
    }
    if (egSub === "behind_os") {
      if (
        !s.has_numeric_lb ||
        !isFiniteNum(s.my_public) ||
        !isScoreStrictlyBetter(s.open_source_best, s.my_public, s.direction || "max")
      ) {
        return false;
      }
    }
    if (egQuery) {
      const hay = `${shortComp(s.competition)} ${s.competition} ${s.title || ""}`.toLowerCase();
      if (!hay.includes(egQuery)) return false;
    }
    return true;
  };

  const filteredEgguo = egguoOther.filter(matchesEgguo);
  const filteredScored = filteredEgguo.filter((s) => s.has_numeric_lb);
  const filteredNonLb = filteredEgguo.filter((s) => !s.has_numeric_lb);
  const filtScoredActive = filteredScored.filter((s) => !s.ended).length;
  const filtNonActive = filteredNonLb.filter((s) => !s.ended).length;

  let group2BodyHtml = "";
  if (uiState.egguoOtherOpen && egguoOther.length) {
    const controlsHtml = `
      <div class="eg-controls">
        <div class="eg-ctrl-top">
          <div class="segmented" role="group" aria-label="egguo 赛题状态">
            ${[
              ["all", "全部"],
              ["active", "在赛"],
              ["ended", "已截榜"],
            ]
              .map(
                ([val, label]) =>
                  `<button class="seg-btn ${egStatus === val ? "active" : ""}" data-egguo-status="${val}" type="button">${label}</button>`
              )
              .join("")}
          </div>
          <span class="eg-match-wrap mono">
            <span class="t-dim">${hasEgguoFilter ? `匹配 ${filteredEgguo.length}/${egguoOther.length}` : `共 ${egguoOther.length} 场`}</span>
            ${hasEgguoFilter ? `<button id="btn-reset-egguo" class="eg-reset-btn" type="button">重置</button>` : ""}
          </span>
        </div>
        <div class="eg-ctrl-row">
          <input id="egguo-search" class="field eg-search" type="search" placeholder="搜赛题名 / slug…" value="${escapeHtml(uiState.egguoSearch || "")}" />
          <select id="egguo-type" class="field" aria-label="赛道类型">
            <option value="all" ${egType === "all" ? "selected" : ""}>全部赛道</option>
            <option value="numeric" ${egType === "numeric" ? "selected" : ""}>数值公榜</option>
            <option value="nonlb" ${egType === "nonlb" ? "selected" : ""}>非数值/未加入</option>
          </select>
          <select id="egguo-sub" class="field" aria-label="提交进度">
            <option value="all" ${egSub === "all" ? "selected" : ""}>全部进度</option>
            <option value="submitted" ${egSub === "submitted" ? "selected" : ""}>我已提交</option>
            <option value="unsubmitted" ${egSub === "unsubmitted" ? "selected" : ""}>我未提交</option>
            <option value="beat_os" ${egSub === "beat_os" ? "selected" : ""}>已超开源</option>
            <option value="behind_os" ${egSub === "behind_os" ? "selected" : ""}>未超开源</option>
          </select>
        </div>
      </div>`;

    const scoredSection = filteredScored.length
      ? `
        <div class="eg-subhead mono">有数值公榜 · ${filteredScored.length} 场 (${filtScoredActive} 在赛 · ${filteredScored.length - filtScoredActive} 截榜${escapeHtml(egguoSyncNote)})</div>
        <table class="sb-table">
          <thead>
            <tr>
              <th>赛题</th>
              <th class="num">我的公榜</th>
              <th class="num">开源最高</th>
              <th class="num sb-medal-th">金 / 银 / 铜线</th>
              <th class="num">公榜最高</th>
            </tr>
          </thead>
          <tbody>${renderStandingsRows(filteredScored, summaries, uiState.openSummarySlugs, nowEpoch)}</tbody>
        </table>`
      : "";

    const nonLbRows = filteredNonLb
      .map((s) => {
        const accent = compColor(s.competition);
        const dl = s.deadline ? `截榜 ${String(s.deadline).slice(0, 10)}` : "长期/未知";
        const tag = s.ended ? "已截榜" : "未加入/无数值榜";
        return `
          <div class="eg-nonlb-row" title="${escapeHtml(s.title || s.competition)}">
            <span class="eg-nl-left">
              <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name">${escapeHtml(shortComp(s.competition))}</span>
            </span>
            <span class="eg-nl-right mono">
              <span class="t-dim">${escapeHtml(dl)}</span>
              <span class="ended-micro">${escapeHtml(tag)}</span>
            </span>
          </div>`;
      })
      .join("");

    const nonLbSection = filteredNonLb.length
      ? `<div class="eg-subhead mono">非数值 / 未加入赛道 · ${filteredNonLb.length} 场 (${filtNonActive} 未截榜 · ${filteredNonLb.length - filtNonActive} 截榜)</div><div class="eg-nonlb-list">${nonLbRows}</div>`
      : "";

    const emptySection =
      !filteredScored.length && !filteredNonLb.length
        ? `<div class="eg-empty">当前筛选条件下无匹配赛题</div>`
        : "";

    group2BodyHtml = `<div class="eg-drawer">${controlsHtml}${scoredSection}${nonLbSection}${emptySection}</div>`;
  }

  const egguoBarMeta = hasEgguoFilter
    ? `已筛选 ${filteredEgguo.length}/${egguoOther.length} 场`
    : `${egguoOther.length} 场 · ${egguoScoredActive} 在赛数值 · ${egguoNonLb.length} 非数值`;

  const group2Html = egguoOther.length
    ? `
    <section class="plate archive-plate">
      <button id="btn-toggle-egguo" class="archive-bar ${uiState.egguoOtherOpen ? "open" : ""}" type="button" aria-expanded="${uiState.egguoOtherOpen ? "true" : "false"}" title="${escapeHtml(`egguo 统计未入主榜单${egguoSyncNote}`)}">
        <span class="ab-left">
          <span class="ab-title">egguo 统计 · 未在主榜单</span>
          <span class="ab-meta mono">${escapeHtml(egguoBarMeta)}</span>
        </span>
        <span class="ab-right">
          <span>${uiState.egguoOtherOpen ? "收起" : "展开查看"}</span>
          ${iconChevron(uiState.egguoOtherOpen ? "up" : "down")}
        </span>
      </button>
      ${group2BodyHtml}
    </section>`
    : "";

  return `${group1Html}${group2Html}`;
}

const HV_ACTIVE_PHASES = new Set([
  "queued",
  "dataset_push",
  "dataset_wait",
  "kernel_push",
  "kernel_wait",
  "submit_pending",
  "score_wait",
]);

function hvPhaseInfo(job) {
  const ph = String((job && job.phase) || "");
  if (ph === "queued") return { cls: "is-active", text: "排队中…" };
  if (ph === "dataset_push") return { cls: "is-active", text: "上传私有资产…" };
  if (ph === "dataset_wait") return { cls: "is-active", text: "等数据集就绪…" };
  if (ph === "kernel_push") return { cls: "is-active", text: "推送 Kernel…" };
  if (ph === "kernel_wait") {
    const ver = job.kernel_version ? ` v${job.kernel_version}` : "";
    return { cls: "is-active", text: `Kaggle 运行中${ver}…` };
  }
  if (ph === "submit_pending") return { cls: "is-active", text: "正在提交主号…" };
  if (ph === "score_wait") {
    const ref = job.submission_ref ? ` #${job.submission_ref}` : "";
    return { cls: "is-active", text: `评测等分中${ref}…` };
  }
  if (ph === "scored") {
    const sc = typeof job.public_score === "number" ? fmtScore(job.public_score) : "—";
    return { cls: "is-ok", text: `已出分 LB ${sc}` };
  }
  if (ph === "failed" || ph === "rejected_quota") {
    return { cls: "is-err", text: ph === "rejected_quota" ? "配额不足" : "提交失败" };
  }
  return { cls: "is-active", text: ph || "处理中" };
}

function hvMatchJob(item, jobs) {
  if (!item || !Array.isArray(jobs) || !jobs.length) return null;
  for (const j of jobs) {
    if (j.competition !== item.competition) continue;
    if (item.artifact_path && j.artifact_path && j.artifact_path === item.artifact_path) return j;
    if (j.run_id === item.run_id && (!item.candidate_id || !j.candidate_id || j.candidate_id === item.candidate_id)) {
      return j;
    }
  }
  return null;
}

function hvErrorText(code) {
  if (!code) return "";
  const map = {
    daily_quota_exhausted: "主号 zhitaoz 今日提交额度已用完（UTC 00:00 重置）",
    submissions_disabled: "该赛题已关闭提交",
    competition_ended: "该赛题已截榜",
    already_in_flight: "该候选已在提交队列中，无需重复点击",
    already_submitted: "完全相同的产物已提交并出分，已自动拦截防重",
    competition_type_c_busy: "该代码赛已有 Kernel 正在主号运行，请等待当前任务完成",
    harvest_candidate_not_found: "该候选已不在当前收割清单中，请刷新页面",
    artifact_not_found: "本地产物文件不存在",
    missing_artifact_path: "缺少产物文件路径",
  };
  return map[code] || String(code);
}

function renderHarvestModal(modalState, standings) {
  if (!modalState || !modalState.item) return "";
  const it = modalState.item;
  const isConfirmed = modalState.tier === "confirmed";
  const isTypeC = Boolean(it.is_kernels_only);
  const bm = (standings || []).find((s) => s.competition === it.competition) || null;
  const sq = bm && bm.submission_quota ? bm.submission_quota : null;
  const quotaStr =
    sq && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
      ? `今日剩余 ${sq.remaining_today}/${sq.daily_limit} 次`
      : "额度将在提交前由 Kaggle 实时核验";
  const sign = it.direction === "min" ? "-" : "+";
  const scoreRowHtml = isConfirmed
    ? `<span>主号 <b>${escapeHtml(fmtScore(it.primary_public))}</b> → 新分 <b class="is-win">${escapeHtml(fmtScore(it.candidate_score))}</b>（${sign}${escapeHtml(fmtCompactScore(it.gain))}）</span>`
    : `<span>本地 ${escapeHtml(it.metric_name || "dev")}: <b>${escapeHtml(fmtScore(it.local_score))}</b>（${isFiniteNum(it.primary_public) ? `主号当前公榜 ${escapeHtml(fmtScore(it.primary_public))}` : "主号尚无公榜分"}）</span>`;

  return `
    <div id="hv-modal-backdrop" class="hv-modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="hv-modal-title">
      <div class="plate hv-modal">
        <div class="hv-modal-head">
          <strong id="hv-modal-title">${isConfirmed ? "确认收割提交至 Kaggle 主号" : "确认试提本地候选至 Kaggle 主号"}</strong>
          <button id="hv-modal-close" class="util-btn" type="button" aria-label="关闭" ${modalState.submitting ? "disabled" : ""}>×</button>
        </div>
        <div class="hv-modal-body">
          ${
            !isConfirmed
              ? `<div class="hv-modal-warn">⚠️ 此候选来自「待上榜验证」，仅验证过本地分数，尚未确认公榜增益。提交将真实消耗主号 <b>zhitaoz</b> 当日 1 次额度。</div>`
              : ""
          }
          ${
            isTypeC
              ? `<div class="hv-modal-note">⚙️ Type C 代码赛：后台将自动解包并复用 <code>mid_publisher</code> 流水线（私有资产上传 → 推送私有 Kernel → 等待 Kaggle 离线运行 → 正式提交 → 轮询出分），全程异步不阻塞看板。</div>`
              : ""
          }
          <div class="hv-modal-kv mono">
            <div><span class="t-dim">目标赛题</span><strong>${escapeHtml(shortComp(it.competition))} <small class="t-dim">(${escapeHtml(it.competition)})</small></strong></div>
            <div><span class="t-dim">提交账号</span><strong>zhitaoz（主号）· ${escapeHtml(quotaStr)}</strong></div>
            <div><span class="t-dim">提交模式</span><strong>${isTypeC ? "Type C 离线 Kernel 流水线" : "直接文件提交"}</strong></div>
            <div><span class="t-dim">分数对比</span>${scoreRowHtml}</div>
            <div><span class="t-dim">来源实验</span><span>${escapeHtml(it.run_name || it.run_id || "—")}</span></div>
            <div><span class="t-dim">候选产物</span><code class="hv-modal-path">${escapeHtml(it.artifact_path || "—")}</code></div>
          </div>
          ${modalState.error ? `<div class="hv-modal-err mono">${escapeHtml(hvErrorText(modalState.error))}</div>` : ""}
        </div>
        <div class="hv-modal-foot">
          <button id="hv-modal-cancel" class="btn" type="button" ${modalState.submitting ? "disabled" : ""}>取消</button>
          <button id="hv-modal-confirm" class="btn hv-submit-btn" type="button" ${modalState.submitting ? "disabled" : ""}>${modalState.submitting ? "正在入队提交…" : "确认提交到主号"}</button>
        </div>
      </div>
    </div>`;
}

function renderHarvestSection(harvestQueue, harvestJobs, submitEnabled, uiState, nowEpoch) {
  const excludedSet = uiState.excludedComps instanceof Set ? uiState.excludedComps : new Set();
  const allConfirmed = harvestQueue && Array.isArray(harvestQueue.confirmed) ? harvestQueue.confirmed : [];
  const allPending = harvestQueue && Array.isArray(harvestQueue.pending_verify) ? harvestQueue.pending_verify : [];
  const confirmed = allConfirmed.filter((h) => !excludedSet.has(h.competition));
  const pending = allPending.filter((p) => !excludedSet.has(p.competition));
  const hiddenCount = allConfirmed.length - confirmed.length + (allPending.length - pending.length);
  const jobs = Array.isArray(harvestJobs) ? harvestJobs : [];
  const recentCutoff = (nowEpoch || Date.now() / 1000) - 24 * 3600;
  const recentJobs = jobs.filter(
    (j) => HV_ACTIVE_PHASES.has(j.phase) || Number(j.updated_epoch || j.created_epoch || 0) >= recentCutoff
  );
  if (!confirmed.length && !pending.length && !recentJobs.length) return "";

  const matchedJobIds = new Set();

  const renderSubmitAction = (item, tier, job) => {
    if (job) {
      matchedJobIds.add(job.job_id);
      const pInfo = hvPhaseInfo(job);
      if (HV_ACTIVE_PHASES.has(job.phase)) {
        return `<span class="hv-job-pill ${pInfo.cls} mono" title="${escapeHtml(job.last_transient_error || "")}"><i class="live-mini-dot"></i>${escapeHtml(pInfo.text)}</span>`;
      }
      if (job.phase === "scored") {
        return `<span class="hv-job-pill ${pInfo.cls} mono" title="ref:${escapeHtml(job.submission_ref || "")}">${escapeHtml(pInfo.text)}</span>`;
      }
      const retryBtn = submitEnabled
        ? `<button class="sum-refresh-btn hv-submit-btn mono" type="button" data-hv-submit="1" data-hv-tier="${escapeHtml(tier)}" data-hv-comp="${escapeHtml(item.competition)}" data-hv-run="${escapeHtml(item.run_id || "")}" data-hv-cand="${escapeHtml(item.candidate_id || "")}" data-hv-retry="1">重试提交</button>`
        : "";
      return `<span class="hv-job-pill ${pInfo.cls} mono" title="${escapeHtml(job.error || "")}">${escapeHtml(pInfo.text)}</span>${retryBtn}`;
    }
    if (!submitEnabled || !item.artifact_path) return "";
    const label = tier === "confirmed" ? "一键提交主号" : "试提主号";
    return `<button class="sum-refresh-btn hv-submit-btn ${tier === "pending_verify" ? "is-secondary" : ""} mono" type="button" data-hv-submit="1" data-hv-tier="${escapeHtml(tier)}" data-hv-comp="${escapeHtml(item.competition)}" data-hv-run="${escapeHtml(item.run_id || "")}" data-hv-cand="${escapeHtml(item.candidate_id || "")}" data-hv-retry="0">${label}</button>`;
  };

  const confirmedRows = confirmed
    .map((h) => {
      const accent = compColor(h.competition);
      const srcTag =
        h.source === "mid_public"
          ? `<span class="hv-tag mid mono">MID 公榜领先</span>`
          : `<span class="hv-tag typea mono">Type A 本地领先</span>`;
      const sign = h.direction === "min" ? "-" : "+";
      const pathStr = h.artifact_path || "";
      const pathShort = pathStr ? pathStr.split("/").slice(-3).join("/") : "见实验详情 selected/";
      const job = hvMatchJob(h, jobs);
      const errLine =
        job && (job.error || job.last_transient_error)
          ? `<div class="hv-job-err mono">${escapeHtml(job.error || `重试中: ${job.last_transient_error}`)}</div>`
          : "";
      return `
        <div class="hv-row is-confirmed">
          <div class="hv-left">
            <div class="hv-title">
              <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <strong>${escapeHtml(shortComp(h.competition))}</strong>
              ${srcTag}
              ${renderDeadlineBadge(h.deadline, false, nowEpoch)}
            </div>
            <div class="hv-sub mono">
              <span>主号 <b>${escapeHtml(fmtScore(h.primary_public))}</b> → 新分 <b class="is-win">${escapeHtml(fmtScore(h.candidate_score))}</b>（${sign}${escapeHtml(fmtCompactScore(h.gain))}）</span>
              <span class="sep">·</span>
              <span title="${escapeHtml(pathStr)}">${escapeHtml(pathShort)}</span>
            </div>
            ${errLine}
          </div>
          <div class="hv-actions">
            ${renderSubmitAction(h, "confirmed", job)}
            ${pathStr ? `<button class="sum-refresh-btn mono" type="button" data-copy-text="${escapeHtml(pathStr)}" title="复制产物绝对路径">复制路径</button>` : ""}
            ${h.run_id ? `<button class="sum-refresh-btn mono" type="button" data-run-id="${escapeHtml(h.run_id)}">看实验 →</button>` : ""}
          </div>
        </div>`;
    })
    .join("");

  const pendingOpen = Boolean(uiState.harvestPendingOpen);
  const pendingDrawer = pending.length
    ? `
      <div class="hv-pending-wrap">
        <button class="hv-pending-bar" type="button" id="btn-toggle-harvest-pending" aria-expanded="${pendingOpen ? "true" : "false"}">
          <span class="mono">待上榜验证 · ${pending.length} 场 Type B/C 本地涨分候选（未出公榜，支持直接试提主号）</span>
          <span>${iconChevron(pendingOpen ? "up" : "down")}</span>
        </button>
        ${
          pendingOpen
            ? `<div class="hv-pending-list">${pending
                .map((p) => {
                  const accent = compColor(p.competition);
                  const pathStr = p.artifact_path || "";
                  const job = hvMatchJob(p, jobs);
                  const deltaPart =
                    typeof p.local_delta === "number" && Number.isFinite(p.local_delta)
                      ? `（相对基线 ${fmtDeltaChip(p.local_delta, p.direction)}）`
                      : "（可交付新解）";
                  const errLine =
                    job && (job.error || job.last_transient_error)
                      ? `<div class="hv-job-err mono">${escapeHtml(job.error || `重试中: ${job.last_transient_error}`)}</div>`
                      : "";
                  return `
                    <div class="hv-row is-pending">
                      <div class="hv-left">
                        <div class="hv-title">
                          <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                          <strong>${escapeHtml(shortComp(p.competition))}</strong>
                          <span class="hv-tag local mono">${p.is_kernels_only ? "Type C 离线包" : "Type B 本地"}</span>
                          ${renderDeadlineBadge(p.deadline, false, nowEpoch)}
                        </div>
                        <div class="hv-sub mono">
                          <span>本地 ${escapeHtml(p.metric_name || "dev")}: <b>${escapeHtml(fmtScore(p.local_score))}</b>${deltaPart}</span>
                          <span class="sep">·</span>
                          <span>${escapeHtml(p.run_name || "")}</span>
                        </div>
                        ${errLine}
                      </div>
                      <div class="hv-actions">
                        ${renderSubmitAction(p, "pending_verify", job)}
                        ${pathStr ? `<button class="sum-refresh-btn mono" type="button" data-copy-text="${escapeHtml(pathStr)}" title="${escapeHtml(pathStr)}">复制路径</button>` : ""}
                        ${p.run_id ? `<button class="sum-refresh-btn mono" type="button" data-run-id="${escapeHtml(p.run_id)}">看实验 →</button>` : ""}
                      </div>
                    </div>`;
                })
                .join("")}</div>`
            : ""
        }
      </div>`
    : "";

  const extraJobs = recentJobs.filter((j) => !matchedJobIds.has(j.job_id)).slice(0, 10);
  const recentStrip = extraJobs.length
    ? `
      <div class="hv-recent-wrap">
        <div class="hv-recent-title mono t-dim">近期一键提交回执（主号 zhitaoz）</div>
        ${extraJobs
          .map((j) => {
            const pInfo = hvPhaseInfo(j);
            const accent = compColor(j.competition);
            return `
              <div class="hv-recent-row mono">
                <span class="hv-recent-left">
                  <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                  <strong>${escapeHtml(shortComp(j.competition))}</strong>
                  <span class="t-dim">${escapeHtml(j.candidate_id || j.run_name || "")}</span>
                  ${j.submission_ref ? `<span class="t-dim">ref:${escapeHtml(j.submission_ref)}</span>` : ""}
                </span>
                <span class="hv-recent-right">
                  <span class="hv-job-pill ${pInfo.cls}">${escapeHtml(pInfo.text)}</span>
                  <span class="t-dim">${escapeHtml(fmtRelativeAgo(j.updated_epoch || j.created_epoch, nowEpoch))}</span>
                </span>
              </div>`;
          })
          .join("")}
      </div>`
    : "";

  const activeJobsCount = jobs.filter((j) => HV_ACTIVE_PHASES.has(j.phase)).length;
  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>待同步主号 · 收割清单</span>
          <span class="sec-count mono">${confirmed.length} 确定可收割${pending.length ? ` · ${pending.length} 待上榜验证` : ""}${activeJobsCount ? ` · ${activeJobsCount} 项提交进行中` : ""}${hiddenCount ? ` · 已隐藏 ${hiddenCount} 场排除赛题` : ""}</span>
        </h2>
      </div>
      <div class="plate hv-plate">
        ${confirmedRows || `<div class="hv-empty mono t-dim">当前主号 zhitaoz 已同步全部确定领先解，无滞留公榜/Type A 赢家。</div>`}
        ${pendingDrawer}
        ${recentStrip}
      </div>
    </section>`;
}

function ovRenderWaitersStrip(gpuWaiters, nowEpoch) {
  if (!gpuWaiters || !gpuWaiters.length) return "";
  const chips = gpuWaiters
    .slice(0, 6)
    .map((w) => {
      const waitSec =
        typeof w.wait_seconds === "number"
          ? w.wait_seconds
          : typeof w.queued_epoch === "number" && typeof nowEpoch === "number"
            ? Math.max(0, nowEpoch - w.queued_epoch)
            : null;
      const vram = typeof w.mib === "number" && w.mib > 0 ? `${Math.round(w.mib / 1024)}G` : "";
      const hostTxt = w.hosts && w.hosts.length ? w.hosts.join("/") : w.host || "动态池";
      const label = w.run_name || w.resource_owner || w.job_id;
      const tip = `job=${w.job_id}${w.cid ? ` · cid=${w.cid}` : ""} · 目标=${hostTxt}${vram ? ` · 需 ${vram}` : ""}${w.avoid_shared ? " · 独占" : ""}`;
      return `
        <span class="waiter-chip mono" ${w.run_id ? `data-run-id="${escapeHtml(w.run_id)}"` : ""} title="${escapeHtml(tip)}">
          <span class="waiter-dot"></span>
          <strong>${escapeHtml(label)}</strong>
          <span class="t-dim">${escapeHtml([waitSec != null ? `等${fmtDuration(waitSec)}` : "", vram, hostTxt].filter(Boolean).join(" · "))}</span>
        </span>`;
    })
    .join("");
  const extra = gpuWaiters.length > 6 ? `<span class="mono t-dim">+${gpuWaiters.length - 6}</span>` : "";
  return `
    <div class="waiter-strip">
      <span class="waiter-lbl mono">FIFO 等卡 · ${gpuWaiters.length}</span>
      <div class="waiter-chips">${chips}${extra}</div>
    </div>`;
}

function renderHeroDeck(
  summary,
  activeRuns,
  gpuMachines,
  standings,
  curatedGroups,
  gpuWaiters,
  nowEpoch,
  excludedComps = null
) {
  const totalGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
  const busyGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_busy || 0), 0);
  const usedGb = gpuMachines.reduce((acc, m) => acc + (m.memory_used_gb || 0), 0);
  const totalGb = gpuMachines.reduce((acc, m) => acc + (m.memory_total_gb || 0), 0);

  const excl = excludedComps instanceof Set ? excludedComps : new Set();
  const boardList = (standings || []).filter((s) => s.group === "board" && !excl.has(s.competition));
  const boardStats = computeStandingsStats(boardList);
  const beatOsCount = boardStats.beatOs;
  const top20Count = boardStats.top20;
  const activeCount = summary.active_count ?? activeRuns.length;

  const liveCrit = summary.live_critical_count ?? 0;
  const liveWarn = summary.live_warning_count ?? 0;
  const healthHtml =
    liveCrit > 0
      ? `<span class="health-tag crit">${liveCrit} 严重异常</span>`
      : liveWarn > 0
        ? `<span class="health-tag warn">${liveWarn} 条提醒</span>`
        : `<span class="health-tag ok">全部健康</span>`;

  const headlineHtml =
    boardList.length > 0
      ? `主榜 <em class="hl-hot">${beatOsCount}</em>/${boardList.length} 领先开源 · ${
          activeCount > 0 ? `<em class="hl-hot">${activeCount}</em> 路在跑` : "集群待命"
        }`
      : `${activeCount > 0 ? `<em class="hl-hot">${activeCount}</em> 路实验在跑` : "当前无运行中实验"}`;

  const deckParts = [];
  if (boardStats.avgScore100 !== null) {
    deckParts.push(`主榜均分 <b>${boardStats.avgScore100.toFixed(1)}</b>（${boardStats.gold}金 ${boardStats.silver}银 ${boardStats.bronze}铜，前20%共 ${top20Count} 场）`);
  } else if (top20Count > 0) {
    deckParts.push(`<b>${top20Count} 场</b>跻身公榜前 20%`);
  }
  if (totalGpus > 0) {
    deckParts.push(`集群 <b>${busyGpus}/${totalGpus}</b> 卡忙（${Math.round(usedGb)}G / ${Math.round(totalGb)}G 显存）`);
  }
  const egguoCount = (standings || []).filter((s) => s.group === "egguo_other").length;
  if (egguoCount > 0) deckParts.push(`另有 ${egguoCount} 场 egguo 赛题持续追踪`);
  const primaryCurated = Array.isArray(curatedGroups) && curatedGroups.length ? curatedGroups[0] : null;
  const curatedQuickJump = primaryCurated
    ? `<button class="hero-curated-btn mono" type="button" data-jump-group="${escapeHtml(primaryCurated.id)}" title="${escapeHtml(primaryCurated.subtitle || "")}">★ ${escapeHtml(primaryCurated.short_name || primaryCurated.name)} →</button>`
    : "";

  const gaugesHtml =
    totalGpus > 0
      ? `
      <div class="hero-gauges">
        ${renderArcGauge(busyGpus / totalGpus, `${busyGpus}/${totalGpus}`, "集群卡忙", "var(--rb-ok-bright)")}
        <span class="gauge-vsep" aria-hidden="true"></span>
        ${renderArcGauge(totalGb > 0 ? usedGb / totalGb : 0, `${Math.round(usedGb)}G`, `显存 / ${Math.round(totalGb)}G`, "var(--rb-accent)")}
      </div>`
      : "";

  const rackHtml = gpuMachines.length
    ? `
      <div class="rack-matrix">
        ${gpuMachines
          .map((m) => {
            const gpus = m.gpus || [];
            const leds = gpus
              .map((g) => {
                const util = g.utilization_pct || 0;
                const memGb = ((g.memory_used_mb || 0) / 1024).toFixed(1);
                const totGb = Math.round((g.memory_total_mb || 0) / 1024);
                const cls = g.busy ? (util >= 5 ? "compute" : "parked") : "";
                const stateLabel = g.busy ? (util >= 5 ? "算力活跃" : "显存驻留") : "空闲";
                const tip = `${m.name} #${g.index} (${g.name || "GPU"}) · ${memGb}/${totGb}G · util ${Math.round(util)}% · ${g.temperature_c ?? "?"}°C · ${stateLabel}`;
                return `<span class="led-slot ${cls}" title="${escapeHtml(tip)}"></span>`;
              })
              .join("");
            return `
              <div class="rack-cell">
                <div class="rack-head">
                  <span class="rack-name">${escapeHtml(m.name)}</span>
                  <span class="rack-stat mono">${escapeHtml(m.gpu_busy)}/${escapeHtml(m.gpu_total)} · ${escapeHtml(Math.round(m.memory_used_gb))}G</span>
                </div>
                <div class="led-strip">${leds}</div>
              </div>`;
          })
          .join("")}
      </div>`
    : "";

  return `
    <section class="plate hero-plate">
      <div class="hero-top">
        <div class="hero-lead">
          <div class="hero-eyebrow mono">
            <span class="live-dot ${activeRuns.length > 0 ? "pulsing" : ""}" style="width:6px;height:6px;"></span>
            <span>LIVE DISPATCH · RSI TELEMETRY</span>
            ${healthHtml}
            ${curatedQuickJump}
          </div>
          <h1 class="hero-headline">${headlineHtml}</h1>
          ${deckParts.length ? `<p class="hero-deck">${deckParts.join("，")}。</p>` : ""}
        </div>
        ${gaugesHtml}
      </div>

      ${rackHtml}
      ${ovRenderWaitersStrip(gpuWaiters, nowEpoch)}

      <div class="hero-foot mono">
        <span>${escapeHtml(fmtCount(summary.active_requests ?? 0))} 请求 · ${escapeHtml((summary.gpu_allocations || []).length)} 绑定卡${gpuWaiters && gpuWaiters.length ? ` · ${gpuWaiters.length} 等卡` : ""}</span>
        <span class="rack-legend">
          <span><i class="lg-dot compute"></i>算力</span>
          <span><i class="lg-dot parked"></i>显存</span>
          <span><i class="lg-dot idle"></i>空闲</span>
        </span>
      </div>
      <div class="halftone" aria-hidden="true"></div>
    </section>`;
}

export function renderOverview(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at;
  const summary = data.summary || {};
  const alerts = data.alerts || [];
  const runs = data.runs || [];
  const benchmarks = data.benchmarks || {};
  const standings = data.standings || [];
  const curatedGroups = data.curated_groups || [];
  const benchmarkSync = data.benchmark_sync || null;
  const summaries = data.summaries || {};
  const summaryStatus = data.summary_status || null;
  const activeRuns = runs.filter((r) => ACTIVE_SET.has(r.effective_status)).sort(stableActiveSort);
  const gpuMachines = data.gpu_machines || [];
  const gpuWaiters = data.gpu_waiters || [];

  const liveAlerts = alerts.filter(
    (a) => ACTIVE_SET.has(a.effective_status) || a.code !== "RUN_FAILED"
  );

  const groups = groupActiveByComp(activeRuns);
  const archivedPool = runs.filter((r) => !ACTIVE_SET.has(r.effective_status));
  const competitions = Array.from(new Set(archivedPool.map((r) => r.competition).filter(Boolean))).sort();
  const statuses = Array.from(new Set(archivedPool.map((r) => r.effective_status).filter(Boolean))).sort();
  const historyTotal = Math.max(0, (summary.total_discovered ?? runs.length) - activeRuns.length);

  const q = (uiState.search || "").trim().toLowerCase();
  const filteredRuns = archivedPool.filter((r) => {
    if (uiState.compFilter && r.competition !== uiState.compFilter) return false;
    if (uiState.statusFilter && r.effective_status !== uiState.statusFilter) return false;
    if (q) {
      const hay = `${r.name} ${r.batch} ${r.competition} ${r.p_version || ""} ${r.m_version || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const alertHtml = liveAlerts.length
    ? `
      <div class="alert-stack">
        ${liveAlerts
          .map((a) => {
            if (a.code === "DEADLINE_FINAL_SELECTION_UNCONFIRMED" && a.submissions_url) {
              const accts = Array.isArray(a.unconfirmed_accounts) && a.unconfirmed_accounts.length
                ? ` [${a.unconfirmed_accounts.join(", ")}]`
                : "";
              return `
            <a class="alert-row ${escapeHtml(a.severity)}" href="${escapeHtml(a.submissions_url)}" target="_blank" rel="noopener noreferrer">
              <div class="ar-left">
                <span class="ar-tag">${a.severity === "critical" ? "CRIT" : "WARN"}</span>
                <strong>${escapeHtml(a.run_name)}</strong>
                <span class="t-sec">${escapeHtml(a.title)}${escapeHtml(accts)}</span>
              </div>
              <span class="t-dim">Submissions ${iconChevron("right")}</span>
            </a>`;
            }
            return `
            <div class="alert-row ${escapeHtml(a.severity)}" data-run-id="${escapeHtml(a.run_id)}">
              <div class="ar-left">
                <span class="ar-tag">${a.severity === "critical" ? "CRIT" : "WARN"}</span>
                <strong>${escapeHtml(a.run_name)}</strong>
                <span class="t-sec">${escapeHtml(a.title)}</span>
              </div>
              <span class="t-dim">${iconChevron("right")}</span>
            </div>`;
          })
          .join("")}
      </div>`
    : "";

  let activeBodyHtml = `<div class="plate empty-box">当前无运行中实验</div>`;
  if (activeRuns.length) {
    if (uiState.activeView === "flat") {
      activeBodyHtml = `<div class="plate">${activeRuns.map((r) => renderActiveSubRow(r, nowEpoch, true)).join("")}</div>`;
    } else {
      activeBodyHtml = `
        <div class="track-grid">
          ${groups
            .map((g) =>
              renderTrackCard(
                g,
                benchmarks[g.competition],
                summaries[g.competition],
                nowEpoch,
                uiState.expandedComps.has(g.competition),
                uiState.openActiveSummarySlugs && uiState.openActiveSummarySlugs.has(g.competition)
              )
            )
            .join("")}
        </div>`;
    }
  }

  let archiveBodyHtml = "";
  if (uiState.historyOpen) {
    const ledgerRows = filteredRuns
      .slice(0, 60)
      .map((r) => {
        const c = compColor(r.competition);
        const hasDelta =
          typeof r.baseline_score === "number" &&
          typeof r.best_local_score === "number" &&
          Math.abs(r.best_local_score - r.baseline_score) > 1e-12;
        const deltaHtml = hasDelta ? fmtDeltaChip(r.delta_vs_baseline, r.metric_mode) : "";
        const pubHtml =
          typeof r.best_public_score === "number"
            ? `<span class="pub-tag">LB ${escapeHtml(fmtScore(r.best_public_score))}</span>`
            : "";
        const metaBits = [
          shortComp(r.competition),
          shortVer(r.p_version),
          r.model_requests != null ? `${fmtCount(r.model_requests)} req` : "",
          fmtDuration(r.elapsed_seconds),
        ]
          .filter(Boolean)
          .join(" · ");

        return `
          <div class="ledger-row" data-run-id="${escapeHtml(r.run_id)}">
            <div class="lr-left">
              ${statusDot(r.effective_status)}
              <div class="lr-info">
                <div class="lr-title">
                  <span class="comp-dot" style="background:${escapeHtml(c)}" aria-hidden="true"></span>
                  <span>${escapeHtml(r.name)}</span>
                </div>
                <div class="lr-meta mono">${escapeHtml(metaBits)}</div>
              </div>
            </div>
            <div class="lr-right">
              <div class="lr-score-line">
                <span class="lr-score mono">${escapeHtml(fmtScore(r.best_local_score ?? r.baseline_score))}</span>
                ${deltaHtml}
                ${pubHtml}
              </div>
              <div class="lr-time mono">${escapeHtml(fmtRelativeAgo(r.last_activity_epoch, nowEpoch))}</div>
            </div>
          </div>`;
      })
      .join("");

    archiveBodyHtml = `
      <div class="archive-drawer">
        <div class="archive-controls">
          <div class="segmented" role="group" aria-label="时间窗">
            ${["7d", "30d", "all"]
              .map(
                (w) =>
                  `<button class="seg-btn ${uiState.window === w ? "active" : ""}" data-window="${w}" type="button">${w === "7d" ? "7天" : w === "30d" ? "30天" : "全部"}</button>`
              )
              .join("")}
          </div>
          <span class="mono t-dim" style="font-size:11px;">匹配 ${filteredRuns.length} 条</span>
        </div>

        <div class="filter-row">
          <input id="filter-search" class="field" type="search" style="flex:1;min-width:120px;" placeholder="搜索实验名 / 赛题 / 版本…" value="${escapeHtml(uiState.search || "")}" />
          <select id="filter-comp" class="field" aria-label="赛题">
            <option value="">全部赛题</option>
            ${competitions
              .map((c) => `<option value="${escapeHtml(c)}" ${uiState.compFilter === c ? "selected" : ""}>${escapeHtml(shortComp(c))}</option>`)
              .join("")}
          </select>
          <select id="filter-status" class="field" aria-label="状态">
            <option value="">全部状态</option>
            ${statuses
              .map((s) => `<option value="${escapeHtml(s)}" ${uiState.statusFilter === s ? "selected" : ""}>${escapeHtml(s)}</option>`)
              .join("")}
          </select>
        </div>

        <div class="archive-list">
          ${ledgerRows || `<div class="t-dim" style="padding:18px;text-align:center;">无匹配实验</div>`}
        </div>
        ${
          filteredRuns.length > 60
            ? `<div class="archive-more mono">仅展示前 60 条，请使用上方筛选缩小范围</div>`
            : ""
        }
      </div>`;
  }

  const nextHtml = `
    ${renderHeroDeck(summary, activeRuns, gpuMachines, standings, curatedGroups, gpuWaiters, nowEpoch, uiState.excludedComps)}
    ${alertHtml}

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>${uiState.activeView === "flat" ? "运行中实验" : "活跃赛题"}</span>
          <span class="sec-count mono">${uiState.activeView === "flat" ? activeRuns.length : `${groups.length} 赛题 · ${activeRuns.length} 路`}</span>
        </h2>
        ${
          activeRuns.length
            ? `
          <div class="segmented" role="group" aria-label="视图切换">
            <button class="seg-btn ${uiState.activeView !== "flat" ? "active" : ""}" data-active-view="grouped" type="button">赛题</button>
            <button class="seg-btn ${uiState.activeView === "flat" ? "active" : ""}" data-active-view="flat" type="button">明细</button>
          </div>`
            : ""
        }
      </div>
      ${activeBodyHtml}
    </section>

    ${renderHarvestSection(data.harvest_queue, data.harvest_jobs, Boolean(data.harvest_submit_enabled), uiState, nowEpoch)}
    ${renderStandingsBoard(standings, curatedGroups, benchmarkSync, summaries, summaryStatus, uiState, nowEpoch)}

    <section class="plate archive-plate">
      <button id="btn-toggle-history" class="archive-bar ${uiState.historyOpen ? "open" : ""}" type="button" aria-expanded="${uiState.historyOpen ? "true" : "false"}">
        <span class="ab-left">
          <span class="ab-ico">${iconArchive()}</span>
          <span class="ab-title">历史实验归档</span>
          <span class="ab-meta mono">${escapeHtml(historyTotal)} 次归档 · ${escapeHtml(competitions.length)} 赛题</span>
        </span>
        <span class="ab-right">
          <span>${uiState.historyOpen ? "收起" : "展开检索"}</span>
          ${iconChevron(uiState.historyOpen ? "up" : "down")}
        </span>
      </button>
      ${archiveBodyHtml}
    </section>
    ${renderHarvestModal(uiState.harvestModal, standings)}`;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-run-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const rid = el.getAttribute("data-run-id");
      if (rid) handlers.openRun(rid);
    });
  });

  container.querySelectorAll("[data-open-comp]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      const slug = el.getAttribute("data-open-comp");
      if (slug && handlers.openCompetition) handlers.openCompetition(slug);
    });
  });

  container.querySelectorAll("[data-stop-prop]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
    });
  });

  container.querySelectorAll("[data-standings-group]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const gid = btn.getAttribute("data-standings-group");
      if (handlers.setStandingsGroup) handlers.setStandingsGroup(gid, false);
    });
  });

  container.querySelectorAll("[data-jump-group]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const gid = btn.getAttribute("data-jump-group");
      if (handlers.setStandingsGroup) handlers.setStandingsGroup(gid, true);
    });
  });

  container.querySelectorAll("[data-toggle-summary]").forEach((el) => {
    const activate = () => {
      const slug = el.getAttribute("data-toggle-summary");
      if (slug && handlers.toggleSummary) handlers.toggleSummary(slug);
    };
    el.addEventListener("click", activate);
    if (el.tagName !== "TR") {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    }
  });

  container.querySelectorAll("[data-toggle-active-summary]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const slug = btn.getAttribute("data-toggle-active-summary");
      if (slug && handlers.toggleActiveSummary) handlers.toggleActiveSummary(slug);
    });
  });

  container.querySelectorAll("[data-refresh-summary]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const slug = btn.getAttribute("data-refresh-summary");
      if (slug && handlers.refreshSummary) handlers.refreshSummary(slug);
    });
  });

  container.querySelectorAll("[data-toggle-exclude]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const slug = btn.getAttribute("data-toggle-exclude");
      if (slug && handlers.toggleExcludeComp) handlers.toggleExcludeComp(slug);
    });
  });

  container.querySelector("#btn-clear-excluded")?.addEventListener("click", (e) => {
    e.stopPropagation();
    if (handlers.clearExcludedComps) handlers.clearExcludedComps();
  });

  container.querySelector("#btn-toggle-harvest-pending")?.addEventListener("click", () => {
    if (handlers.toggleHarvestPending) handlers.toggleHarvestPending();
  });

  container.querySelectorAll("[data-hv-submit]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!handlers.openHarvestModal) return;
      handlers.openHarvestModal({
        tier: btn.getAttribute("data-hv-tier") || "confirmed",
        competition: btn.getAttribute("data-hv-comp") || "",
        run_id: btn.getAttribute("data-hv-run") || "",
        candidate_id: btn.getAttribute("data-hv-cand") || "",
        retry: btn.getAttribute("data-hv-retry") === "1",
      });
    });
  });

  const modalBackdrop = container.querySelector("#hv-modal-backdrop");
  if (modalBackdrop) {
    modalBackdrop.addEventListener("click", (e) => {
      if (e.target === modalBackdrop && handlers.closeHarvestModal) handlers.closeHarvestModal();
    });
    container.querySelector("#hv-modal-close")?.addEventListener("click", () => {
      if (handlers.closeHarvestModal) handlers.closeHarvestModal();
    });
    container.querySelector("#hv-modal-cancel")?.addEventListener("click", () => {
      if (handlers.closeHarvestModal) handlers.closeHarvestModal();
    });
    container.querySelector("#hv-modal-confirm")?.addEventListener("click", () => {
      if (handlers.confirmHarvestSubmit) handlers.confirmHarvestSubmit();
    });
  }

  container.querySelectorAll("[data-copy-text]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const txt = btn.getAttribute("data-copy-text");
      if (!txt) return;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).catch(() => {});
      }
      const prev = btn.textContent;
      btn.textContent = "已复制";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1200);
    });
  });

  container.querySelector("#btn-toggle-egguo")?.addEventListener("click", () => {
    if (handlers.toggleEgguoOther) handlers.toggleEgguoOther();
  });

  container.querySelectorAll("[data-egguo-status]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (handlers.setEgguoStatus) handlers.setEgguoStatus(btn.getAttribute("data-egguo-status"));
    });
  });
  container.querySelector("#egguo-type")?.addEventListener("change", (e) => {
    if (handlers.setEgguoType) handlers.setEgguoType(e.target.value);
  });
  container.querySelector("#egguo-sub")?.addEventListener("change", (e) => {
    if (handlers.setEgguoSub) handlers.setEgguoSub(e.target.value);
  });
  container.querySelector("#egguo-search")?.addEventListener("input", (e) => {
    if (handlers.setEgguoSearch) handlers.setEgguoSearch(e.target.value);
  });
  container.querySelector("#btn-reset-egguo")?.addEventListener("click", () => {
    if (handlers.resetEgguoFilters) handlers.resetEgguoFilters();
  });

  container.querySelectorAll("[data-toggle-comp]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const comp = btn.getAttribute("data-toggle-comp");
      if (comp) handlers.toggleComp(comp);
    });
  });

  container.querySelectorAll("[data-active-view]").forEach((btn) => {
    btn.addEventListener("click", () => handlers.setActiveView(btn.getAttribute("data-active-view")));
  });

  container.querySelector("#btn-toggle-history")?.addEventListener("click", () => {
    handlers.toggleHistory();
  });

  container.querySelectorAll("[data-window]").forEach((btn) => {
    btn.addEventListener("click", () => handlers.setWindow(btn.getAttribute("data-window")));
  });

  container.querySelector("#filter-comp")?.addEventListener("change", (e) => handlers.setCompFilter(e.target.value));
  container.querySelector("#filter-status")?.addEventListener("change", (e) => handlers.setStatusFilter(e.target.value));
  container.querySelector("#filter-search")?.addEventListener("input", (e) => handlers.setSearch(e.target.value));
}
