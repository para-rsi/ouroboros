import { experimentLink } from "./experiments.js?v=20261213-336-337";
import { renderArcGauge, renderSparkline } from "./charts.js?v=20261213-336-337";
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
  fmtScoreLatency,
  formatMedalTooltip,
  formatScoreLatencyTooltip,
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
} from "./format.js?v=20261213-336-337";
import {
  renderDarvinLineView,
  renderDeliveryGuardStrip,
  renderGen2RunsSection,
  renderRsiResearchLineView,
} from "./gen2_ui.js?v=20261213-336-337";

const ACTIVE_SET = new Set(["running", "closeout", "crashed"]);

function isBetterScore(a, b, mode) {
  if (typeof a !== "number" || !Number.isFinite(a)) return false;
  if (typeof b !== "number" || !Number.isFinite(b)) return true;
  return mode === "min" ? a < b : a > b;
}

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function renderMyPublicBadge(bm) {
  if (!bm) return "";
  if (bm.my_public_source === "live_rsi" || bm.my_public_source === "gen2_live") {
    return `<span class="live-micro">实时</span>`;
  }
  return "";
}

function isUnsubmittedCandidate(h) {
  return Boolean(h && h.source !== "mid_public" && !h.already_on_any_account);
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
            ${experimentLink(run,run.is_mlebench ? "bench" : "kaggle")}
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
  const date = sumObj.updated_at ? new Date(sumObj.updated_at * 1000).toLocaleDateString("zh-CN", {timeZone: "Asia/Shanghai"}) : "";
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
        <span class="sum-tag ${tone}">模型总结 ${date} · ${escapeHtml(sumObj.status_tag)}</span>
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
    const liveBadge = renderMyPublicBadge(bm);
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
      : `<span class="mono t-dim" style="font-size:11px;">${escapeHtml(`${group.metricName} · ${group.mode}`)}</span>`;

  const sumPreviewTag =
    sumObj && sumObj.ready && sumObj.status_tag
      ? `<span class="sum-tag ${summaryTagTone(sumObj.status_tag)} is-mini">历史总结 · ${escapeHtml(sumObj.status_tag)}</span>`
      : sumObj && sumObj.generating
        ? `<span class="mono t-dim" style="font-size:11px;">总结生成中…</span>`
        : `<span class="mono t-dim" style="font-size:11px;">查看大白话总结</span>`;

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

function fmtRewardCompact(rewardStr, prizeUsd = null) {
  if (typeof prizeUsd === "number" && Number.isFinite(prizeUsd) && prizeUsd > 0) {
    if (prizeUsd >= 10000 && Math.abs(prizeUsd % 1000) < 1e-9) {
      return `$${Math.round(prizeUsd / 1000)}K`;
    }
    return `$${Math.round(prizeUsd).toLocaleString("en-US")}`;
  }
  const raw = String(rewardStr || "").trim();
  if (!raw) return "";
  const m = raw.match(/^\$?\s*([\d,]+(?:\.\d+)?)\s*(?:usd)?$/i);
  if (m) {
    const num = Number(m[1].replace(/,/g, ""));
    if (Number.isFinite(num) && num > 0) {
      if (num >= 10000 && Math.abs(num % 1000) < 1e-9) {
        return `$${Math.round(num / 1000)}K`;
      }
      const norm = Number.isInteger(num) ? num : Number(num.toFixed(2));
      return `$${norm.toLocaleString("en-US")}`;
    }
  }
  return raw;
}

function renderAwardBadge(awardsPoints) {
  if (awardsPoints === true) {
    return `<span class="sb-award-pill is-official mono" title="Kaggle 官方奖牌赛 (awards_points=true)">官方牌</span>`;
  }
  if (awardsPoints === false) {
    return `<span class="sb-award-pill is-none mono" title="无 Kaggle 官方奖牌 (awards_points=false)">无牌</span>`;
  }
  return `<span class="sb-award-pill is-unknown mono" title="官方奖牌状态未知">—</span>`;
}

function formatAwardRewardTooltip(s) {
  const parts = [];
  if (s.awards_points === true) parts.push("Kaggle 官方奖牌 (awards_points=true)");
  else if (s.awards_points === false) parts.push("无官方奖牌 (awards_points=false)");
  else parts.push("官方奖牌状态未知");
  if (s.category) parts.push(String(s.category));
  if (s.reward) parts.push(`奖金 ${String(s.reward)}`);
  return parts.join(" · ");
}

function renderStandingsRows(list, summaries, openSummarySlugs, nowEpoch, focusSlugSet = null, showFocusBtn = false) {
  return list
    .map((s) => {
      const inFocus = Boolean(focusSlugSet && focusSlugSet.has(s.competition));
      const accent = compColor(s.competition);
      const dir = s.direction || "max";
      const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
      const behindOs = isScoreStrictlyBetter(s.open_source_best, s.my_public, dir);
      const myCls = beatOs ? "is-win" : behindOs ? "is-chase" : "";
      const liveMark = renderMyPublicBadge(s);
      const endedMark = s.ended && s.active_count === 0 ? `<span class="ended-micro">截榜</span>` : "";
      const rankInfo = getRankPctInfo(s.rank, s.total_teams);
      const rankLine = s.rank && s.total_teams ? `#${s.rank}/${s.total_teams}` : s.has_numeric_lb === false ? "非数值榜" : s.direction === "min" ? "min" : "max";
      const rankDeltaHtml = renderRankDelta(s.rank_delta, s.rank_delta_date);
      const pctBadgeHtml = renderRankPctBadge(s.rank, s.total_teams);
      const sq = s.submission_quota || null;
      const quotaPillHtml =
        sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
          ? `<span class="sb-quota-pill ${sq.remaining_today === 0 ? "crit" : sq.remaining_today <= 1 ? "warn" : "ok"} mono" title="今日 UTC 剩余 ${sq.remaining_today}/${sq.daily_limit} 次${sq.pending_today ? ` (评测中 ${sq.pending_today})` : ""}${isFiniteNum(sq.total_remaining_until_deadline) ? ` · 截榜前余 ~${sq.total_remaining_until_deadline} 次` : ""}">余${sq.remaining_today}/${sq.daily_limit}</span>`
          : "";
      const dlPillHtml = renderDeadlineBadge(s.deadline, s.ended, nowEpoch);
      const sl = s.score_latency || null;
      const latShort = fmtScoreLatency(sl);
      const latTip = formatScoreLatencyTooltip(sl);
      const latSubTxt =
        sl && latShort
          ? typeof sl.avg_total_seconds === "number" && sl.avg_total_seconds - sl.avg_seconds >= 300
            ? `全程 ${fmtScoreLatency(sl.avg_total_seconds)}`
            : `n=${sl.sample_count || 1}`
          : "";
      const pctBarHtml = rankInfo
        ? `<div class="sb-pct-bar"><span class="sb-pct-fill ${rankInfo.tier}" style="width:${rankInfo.barPct.toFixed(0)}%"></span></div>`
        : "";
      const osTag = s.open_source_source === "baseline" ? "基线" : "";
      const medalTip = formatMedalTooltip(s);
      const t10Tip = isFiniteNum(s.lb_top10) ? `Top 10: ${fmtScore(s.lb_top10)}` : "";
      const rewardCompact = fmtRewardCompact(s.reward, s.prize_usd);
      const awardBadgeHtml = renderAwardBadge(s.awards_points);
      const prizeTip = formatAwardRewardTooltip(s);
      const sumObj = summaries ? summaries[s.competition] : null;
      const isOpen = Boolean(openSummarySlugs && openSummarySlugs.has(s.competition));
      const rowTip = [
        s.title || s.competition,
        prizeTip,
        isFiniteNum(s.my_public) && isFiniteNum(s.open_source_best)
          ? `本人公榜 ${fmtScore(s.my_public)} · ${beatOs ? "领先" : behindOs ? "落后" : "持平"}${osTag || "开源"} ${fmtScore(s.open_source_best)}`
          : "",
        rankInfo ? `${rankLine} (${rankInfo.label})` : rankLine,
        sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
          ? `今日余 ${sq.remaining_today}/${sq.daily_limit} 次`
          : "",
        latTip,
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
        ? `<tr class="sb-sum-row" data-sum-slug="${escapeHtml(s.competition)}"><td colspan="7">${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}</td></tr>`
        : "";

      const focusBtnHtml = showFocusBtn
        ? `<button class="fc-star-btn ${inFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(s.competition)}" title="${inFocus ? "点击移出当前 Focus" : "点击加入当前 Focus"}">${inFocus ? "★ 已聚焦" : "☆ 聚焦"}</button>`
        : "";
      const medalCellHtml = renderMedalCutoffs(s, { compact: true }) || `<span class="t-dim mono">—</span>`;
      const rowTone = beatOs ? "ok" : behindOs ? "over" : "mid";
      const rowPct = rankInfo ? rankInfo.barPct.toFixed(1) : "0";

      return `
        <tr class="sb-row clickable ${isOpen ? "is-open" : ""}" data-toggle-summary="${escapeHtml(s.competition)}" data-row-tone="${rowTone}" style="--row-pct:${rowPct}%" aria-expanded="${isOpen ? "true" : "false"}" title="${escapeHtml(rowTip)}">
          <td class="sb-comp-cell">
            <div class="sb-comp-main">
              <span class="comp-dot ${s.active_count > 0 ? "is-live" : ""}" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name">${escapeHtml(shortComp(s.competition))}</span>
              ${s.active_count > 0 ? `<span class="sb-act mono">${s.active_count}跑</span>` : endedMark}
              ${focusBtnHtml}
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
          <td class="sb-prize-cell mono" title="${escapeHtml(prizeTip)}">
            <div class="sb-prize-stack">
              ${awardBadgeHtml}
              <span class="sb-reward-val ${rewardCompact ? "" : "is-empty"}">${escapeHtml(rewardCompact || "—")}</span>
            </div>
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
          <td class="sb-num-cell mono" title="${escapeHtml(latTip || "暂无本地提交计时样本")}">
            <div class="sb-val t-sec">${escapeHtml(latShort || "—")}</div>
            ${latSubTxt ? `<div class="sb-sub">${escapeHtml(latSubTxt)}</div>` : ""}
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

function renderCuratedMedalRows(list, summaries, openSummarySlugs, nowEpoch, focusSlugSet = null) {
  return list
    .map((s) => {
      const inFocus = Boolean(focusSlugSet && focusSlugSet.has(s.competition));
      const focusStarBtn = focusSlugSet
        ? `<button class="fc-star-btn ${inFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(s.competition)}" title="${inFocus ? "点击移出当前 Focus" : "点击加入当前 Focus"}">${inFocus ? "★ 已聚焦" : "☆ 聚焦"}</button>`
        : "";
      const accent = compColor(s.competition);
      const dir = s.direction || "max";
      const hasMy = isFiniteNum(s.my_public);
      const beatOs = hasMy && isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
      const behindOs = hasMy && isScoreStrictlyBetter(s.open_source_best, s.my_public, dir);
      const myCls = beatOs ? "is-win" : behindOs ? "is-chase" : "";
      const liveMark = renderMyPublicBadge(s);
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
      const sl = s.score_latency || null;
      const latShort = fmtScoreLatency(sl);
      const latTip = formatScoreLatencyTooltip(sl);
      const latSubTxt =
        sl && latShort
          ? typeof sl.avg_total_seconds === "number" && sl.avg_total_seconds - sl.avg_seconds >= 300
            ? `全程 ${fmtScoreLatency(sl.avg_total_seconds)}`
            : `n=${sl.sample_count || 1}`
          : "";
      const mergerShort = s.merger_deadline ? String(s.merger_deadline).slice(5, 10) : "";
      const mergerPillHtml = mergerShort
        ? `<span class="cur-pill ${s.closing_soon ? "is-urgent" : ""} mono" title="合队截止 ${escapeHtml(s.merger_deadline)} UTC">合队${escapeHtml(mergerShort)}</span>`
        : "";
      const prizeTxt = fmtPrizeCompact(s.prize_usd, s.reward);
      const catPrizePill = `<span class="cur-pill mono">${escapeHtml([s.category, prizeTxt].filter(Boolean).join(" · "))}</span>`;
      const formatPill = `<span class="cur-pill mono">${s.kernels_only ? "代码赛" : "Type A"}</span>`;
      const medalTagPill = `<span class="cur-pill is-medal mono" title="Kaggle 正式发奖牌赛 (awards_points=true)">正式奖牌</span>`;
      const statusCls = s.closing_soon ? "is-urgent" : s.participation === "new" ? "is-new" : "is-entered";
      const statusPrefix = s.participation === "new" ? "新 · " : s.closing_soon ? "临期 · " : "";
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
        ? `<tr class="sb-sum-row" data-sum-slug="${escapeHtml(s.competition)}"><td colspan="6">${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}</td></tr>`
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
              ${focusStarBtn}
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
          <td class="sb-num-cell mono" title="${escapeHtml(latTip || "暂无本地提交计时样本")}">
            <div class="sb-val t-sec">${escapeHtml(latShort || "—")}</div>
            ${latSubTxt ? `<div class="sb-sub">${escapeHtml(latSubTxt)}</div>` : ""}
          </td>
        </tr>${detailRow}`;
    })
    .join("");
}

function renderCuratedSpecialSection(specialItems, summaries, openSummarySlugs, nowEpoch, focusSlugSet = null) {
  if (!Array.isArray(specialItems) || !specialItems.length) return "";
  const cardsHtml = specialItems
    .map((s) => {
      const inFocus = Boolean(focusSlugSet && focusSlugSet.has(s.competition));
      const focusStarBtn = focusSlugSet
        ? `<button class="fc-star-btn ${inFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(s.competition)}" title="${inFocus ? "点击移出当前 Focus" : "点击加入当前 Focus"}">${inFocus ? "★ 已聚焦" : "☆ 聚焦"}</button>`
        : "";
      const accent = compColor(s.competition);
      const prizeTxt = fmtPrizeCompact(s.prize_usd, s.reward);
      const dlPillHtml = renderDeadlineBadge(s.deadline, s.ended, nowEpoch);
      const latShort = fmtScoreLatency(s.score_latency);
      const latTip = formatScoreLatencyTooltip(s.score_latency);
      const latPillHtml = latShort
        ? `<span class="cur-pill mono" title="${escapeHtml(latTip)}">出分 ${escapeHtml(latShort)}</span>`
        : "";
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
              <span class="cur-badge is-new mono">${escapeHtml(s.status_badge || "待侦察 / 未参赛")}</span>
            </div>
            <div class="cur-special-actions">
              ${focusStarBtn}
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
            ${latPillHtml}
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

function renderStandingsBoard(standings, curatedGroups, syncStatus, summaries, summaryStatus, uiState, nowEpoch, activeFocus = null) {
  const cgList = Array.isArray(curatedGroups) ? curatedGroups : [];
  const focusSet = activeFocus ? activeFocus.slugSet : null;
  if ((!standings || !standings.length) && !cgList.length && (!activeFocus || activeFocus.isEmpty)) return "";
  const boardList = activeFocus ? activeFocus.standings : (standings || []).filter((s) => s.group === "board");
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
        <button class="seg-btn ${!activeCurated ? "active" : ""}" data-standings-group="board" type="button" role="tab" aria-selected="${!activeCurated ? "true" : "false"}">${escapeHtml(activeFocus && activeFocus.isCustomOrFiltered ? `Focus · ${activeFocus.shortLabel}` : "我的榜单")} (${boardList.length})</button>
        ${cgList
          .map(
            (g) =>
              `<button class="seg-btn ${activeCurated && activeCurated.id === g.id ? "active" : ""}" data-standings-group="${escapeHtml(g.id)}" type="button" role="tab" aria-selected="${activeCurated && activeCurated.id === g.id ? "true" : "false"}" title="${escapeHtml(g.subtitle || g.name)}">${escapeHtml(g.short_name || g.name)}</button>`
          )
          .join("")}
        <button class="seg-btn" data-open-focus="1" type="button" title="自由勾选全量赛题">+ 选赛题</button>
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
                <th class="num sb-lat-th">平均出分</th>
              </tr>
            </thead>
            <tbody>${renderCuratedMedalRows(medalItems, summaries, uiState.openSummarySlugs, nowEpoch, focusSet)}</tbody>
          </table>
          ${renderCuratedSpecialSection(specialItems, summaries, uiState.openSummarySlugs, nowEpoch, focusSet)}
        </div>
      </section>`;
  } else if (!activeFocus || !activeFocus.egguoOnly) {
    if (boardList.length || cgList.length || activeFocus) {
    const boardStats = computeStandingsStats(boardList);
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

    const boardTitleLabel =
      activeFocus && activeFocus.isCustomOrFiltered ? `Focus · ${activeFocus.label}` : "我的榜单";
    const boardCountLabel = `${boardList.length} 场`;

    const tableOrEmptyHtml = boardList.length
      ? `
        <table class="sb-table">
          <thead>
            <tr>
              <th>赛题</th>
              <th class="sb-prize-th">奖牌 / 奖金</th>
              <th class="num">我的公榜</th>
              <th class="num">开源最高</th>
              <th class="num sb-medal-th">金 / 银 / 铜线</th>
              <th class="num">公榜最高</th>
              <th class="num sb-lat-th">平均出分</th>
            </tr>
          </thead>
          <tbody>${renderStandingsRows(boardList, summaries, uiState.openSummarySlugs, nowEpoch, focusSet, true)}</tbody>
        </table>`
      : `
        <div class="bs-empty-focus">
          <div class="bs-empty-focus-title">当前 Focus 未选中任何赛题</div>
          <div class="bs-empty-focus-actions">
            <button class="btn" type="button" data-open-focus="1">打开 Focus 选择器</button>
            <button class="btn" type="button" data-focus-preset="board">一键恢复全部主榜</button>
          </div>
        </div>`;

    group1Html = `
    <section id="standings-board-section" class="sec-block">
      <div class="sec-head sb-sec-head">
        <h2 class="sec-title">
          <span>${escapeHtml(boardTitleLabel)}</span>
          <span class="sec-count mono">${boardCountLabel} · ${escapeHtml(syncText)}${escapeHtml(sumMetaText)}</span>
        </h2>
        ${groupSwitcherHtml}
      </div>

      <div class="plate">
        ${boardSummaryStrip}
        ${tableOrEmptyHtml}
      </div>
    </section>`;
    }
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
              <th class="sb-prize-th">奖牌 / 奖金</th>
              <th class="num">我的公榜</th>
              <th class="num">开源最高</th>
              <th class="num sb-medal-th">金 / 银 / 铜线</th>
              <th class="num">公榜最高</th>
              <th class="num sb-lat-th">平均出分</th>
            </tr>
          </thead>
          <tbody>${renderStandingsRows(filteredScored, summaries, uiState.openSummarySlugs, nowEpoch, focusSet, true)}</tbody>
        </table>`
      : "";

    const nonLbRows = filteredNonLb
      .map((s) => {
        const accent = compColor(s.competition);
        const dl = s.deadline ? `截榜 ${String(s.deadline).slice(0, 10)}` : "长期/未知";
        const tag = s.ended ? "已截榜" : "未加入/无数值榜";
        const inFocus = Boolean(focusSet && focusSet.has(s.competition));
        const focusBtn = focusSet
          ? `<button class="fc-star-btn ${inFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(s.competition)}" title="${inFocus ? "移出 Focus" : "加入 Focus"}">${inFocus ? "★ 已聚焦" : "☆ 聚焦"}</button>`
          : "";
        const rewardCompact = fmtRewardCompact(s.reward, s.prize_usd);
        const prizeTip = formatAwardRewardTooltip(s);
        return `
          <div class="eg-nonlb-row" title="${escapeHtml(`${s.title || s.competition} | ${prizeTip}`)}">
            <span class="eg-nl-left">
              <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <span class="sb-comp-name">${escapeHtml(shortComp(s.competition))}</span>
              ${focusBtn}
            </span>
            <span class="eg-nl-right mono">
              ${renderAwardBadge(s.awards_points)}
              <span class="sb-reward-val ${rewardCompact ? "" : "is-empty"}" title="${escapeHtml(prizeTip)}">${escapeHtml(rewardCompact || "—")}</span>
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
  if (ph === "submit_pending") return { cls: "is-active", text: "正在提交 Kaggle…" };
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
  const raw = String(code);
  const map = {
    daily_quota_exhausted: "今日提交额度已用完（UTC 00:00 重置）",
    submissions_disabled: "该赛题已关闭提交",
    competition_ended: "该赛题已截榜",
    already_in_flight: "该候选已在提交队列中，无需重复点击",
    already_submitted: "完全相同的产物已提交并出分，已自动拦截防重",
    previous_attempt_failed_use_retry: "上次提交已消耗配额并失败，请在确认重试后再次提交",
    competition_type_c_busy: "该代码赛已有 Kernel 正在运行，请等待当前任务完成",
    harvest_candidate_not_found: "该候选已不在当前待提交列表中，请刷新页面",
    artifact_not_found: "本地产物文件不存在",
    missing_artifact_path: "缺少产物文件路径",
  };
  if (map[raw]) return map[raw];
  if (raw.startsWith("blocked_unverified")) return "TCB 门禁拦截：该候选尚未出公榜校准，请先验证";
  if (raw.startsWith("blocked_discredited_in_tree")) return "TCB 门禁拦截：该候选在 TREE.md 中已被标记 [DISCREDITED]（公榜倒退）";
  if (raw.startsWith("blocked_discredited")) return "TCB 门禁拦截：该候选公榜已证伪（[DISCREDITED]）";
  if (raw.startsWith("blocked_not_beating_baseline")) return "TCB 门禁拦截：该候选公榜未严格超越当前基线";
  if (raw.startsWith("blocked_identity_mismatch")) return "TCB 门禁拦截：产物指纹/版本与已出分回执不一致";
  if (raw.startsWith("blocked_mixed_source_and_code_change")) return "TCB 门禁拦截：同时修改镜像源与核心代码，请拆分支路验证";
  return raw;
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
  const refBest = isFiniteNum(it.all_accounts_best) ? it.all_accounts_best : it.primary_public;
  const scoreRowHtml = isConfirmed
    ? `<span>当前最佳 <b>${escapeHtml(fmtScore(refBest))}</b> → 新分 <b class="is-win">${escapeHtml(fmtScore(it.candidate_score))}</b>（${sign}${escapeHtml(fmtCompactScore(Math.abs(Number(it.candidate_score) - Number(refBest))))}）</span>`
    : `<span>本地 ${escapeHtml(it.metric_name || "dev")}: <b>${escapeHtml(fmtScore(it.local_score))}</b>（${isFiniteNum(refBest) ? `当前最佳公榜 ${escapeHtml(fmtScore(refBest))}` : "尚无公榜分"}）</span>`;

  return `
    <div id="hv-modal-backdrop" class="hv-modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="hv-modal-title">
      <div class="plate hv-modal">
        <div class="hv-modal-head">
          <strong id="hv-modal-title">${isConfirmed ? "确认提交本地新解至 Kaggle" : "确认试提本地候选至 Kaggle"}</strong>
          <button id="hv-modal-close" class="util-btn" type="button" aria-label="关闭" ${modalState.submitting ? "disabled" : ""}>×</button>
        </div>
        <div class="hv-modal-body">
          ${
            !isConfirmed
              ? `<div class="hv-modal-warn"><strong>注意：</strong>此候选仅验证过本地分数，尚未确认公榜增益。提交将真实消耗当日 1 次 Kaggle 提交额度。</div>`
              : ""
          }
          ${
            isTypeC
              ? `<div class="hv-modal-note"><strong>Type C 代码赛：</strong>后台将自动解包并复用 <code>mid_publisher</code> 流水线（私有资产上传 → 推送私有 Kernel → 等待 Kaggle 离线运行 → 正式提交 → 轮询出分），全程异步不阻塞看板。</div>`
              : ""
          }
          <div class="hv-modal-kv mono">
            <div><span class="t-dim">目标赛题</span><strong>${escapeHtml(shortComp(it.competition))} <small class="t-dim">(${escapeHtml(it.competition)})</small></strong></div>
            <div><span class="t-dim">提交账号</span><strong>zhitaoz · ${escapeHtml(quotaStr)}</strong></div>
            <div><span class="t-dim">提交模式</span><strong>${isTypeC ? "Type C 离线 Kernel 流水线" : "直接文件提交"}</strong></div>
            <div><span class="t-dim">分数对比</span>${scoreRowHtml}</div>
            <div><span class="t-dim">来源实验</span><span>${escapeHtml(it.run_name || it.run_id || "—")}</span></div>
            <div><span class="t-dim">候选产物</span><code class="hv-modal-path">${escapeHtml(it.artifact_path || "—")}</code></div>
          </div>
          ${modalState.error ? `<div class="hv-modal-err mono">${escapeHtml(hvErrorText(modalState.error))}</div>` : ""}
        </div>
        <div class="hv-modal-foot">
          <button id="hv-modal-cancel" class="btn" type="button" ${modalState.submitting ? "disabled" : ""}>取消</button>
          <button id="hv-modal-confirm" class="btn hv-submit-btn" type="button" ${modalState.submitting ? "disabled" : ""}>${modalState.submitting ? "正在入队提交…" : "确认提交"}</button>
        </div>
      </div>
    </div>`;
}

function renderHarvestSection(harvestQueue, harvestJobs, submitEnabled, uiState, nowEpoch, activeFocus = null) {
  const focusSet = activeFocus && activeFocus.slugSet instanceof Set ? activeFocus.slugSet : null;
  const allConfirmed = (harvestQueue && Array.isArray(harvestQueue.confirmed) ? harvestQueue.confirmed : []).filter(
    isUnsubmittedCandidate
  );
  const allPending = harvestQueue && Array.isArray(harvestQueue.pending_verify) ? harvestQueue.pending_verify : [];
  const confirmed = focusSet ? allConfirmed.filter((h) => focusSet.has(h.competition)) : allConfirmed;
  const pending = focusSet ? allPending.filter((p) => focusSet.has(p.competition)) : allPending;
  const outsideConfirmed = focusSet ? allConfirmed.filter((h) => !focusSet.has(h.competition)) : [];
  const outsidePending = focusSet ? allPending.filter((p) => !focusSet.has(p.competition)) : [];
  const jobs = Array.isArray(harvestJobs) ? harvestJobs : [];
  const activeJobs = jobs.filter((j) => HV_ACTIVE_PHASES.has(j.phase));
  const recentCutoff = (nowEpoch || Date.now() / 1000) - 24 * 3600;
  const recentJobs = jobs.filter(
    (j) => HV_ACTIVE_PHASES.has(j.phase) || Number(j.updated_epoch || j.created_epoch || 0) >= recentCutoff
  );
  if (
    !confirmed.length &&
    !pending.length &&
    !outsideConfirmed.length &&
    !outsidePending.length &&
    !activeJobs.length
  ) {
    return "";
  }

  const matchedJobIds = new Set();

  const renderSubmitAction = (item, tier, job) => {
    if (
      tier === "pending_verify" &&
      (item.calibration_only || item.main_promotion_eligible === false) &&
      !(job && (HV_ACTIVE_PHASES.has(job.phase) || job.phase === "scored"))
    ) {
      const tip = "该候选仅验证过本地分数，尚未确认公榜增益";
      if (job) {
        matchedJobIds.add(job.job_id);
        const pInfo = hvPhaseInfo(job);
        return `<span class="hv-job-pill ${pInfo.cls} mono" title="${escapeHtml(job.error || "")}">${escapeHtml(pInfo.text)}</span><span class="hv-tag local mono" title="${tip}">仅本地涨分</span>`;
      }
      return `<span class="hv-tag local mono" title="${tip}">仅本地涨分</span>`;
    }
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
    const label = tier === "confirmed" ? "提交候选" : "试提校准";
    return `<button class="sum-refresh-btn hv-submit-btn ${tier === "pending_verify" ? "is-secondary" : ""} mono" type="button" data-hv-submit="1" data-hv-tier="${escapeHtml(tier)}" data-hv-comp="${escapeHtml(item.competition)}" data-hv-run="${escapeHtml(item.run_id || "")}" data-hv-cand="${escapeHtml(item.candidate_id || "")}" data-hv-retry="0">${label}</button>`;
  };

  const confirmedRows = confirmed
    .map((h) => {
      const accent = compColor(h.competition);
      const srcTag = `<span class="hv-tag typea mono">Type A 本地领先</span>`;
      const sign = h.direction === "min" ? "-" : "+";
      const refBest = isFiniteNum(h.all_accounts_best) ? h.all_accounts_best : h.primary_public;
      const gainVal = isFiniteNum(refBest) ? Math.abs(Number(h.candidate_score) - Number(refBest)) : h.gain;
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
              <span>当前 <b>${escapeHtml(fmtScore(refBest))}</b> → 新分 <b class="is-win">${escapeHtml(fmtScore(h.candidate_score))}</b>（${sign}${escapeHtml(fmtCompactScore(gainVal))}）</span>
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
          <span class="mono">未上榜本地候选 · ${pending.length} 场（仅本地涨分，尚未提交任何账号，点击${pendingOpen ? "收起" : "展开"}）</span>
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

  const hvDedupJobs = (list) => {
    const byKey = new Map();
    const rankOf = (j) => {
      const ph = String((j && j.phase) || "");
      if (HV_ACTIVE_PHASES.has(ph)) return 3;
      if (ph === "scored") return 2;
      return 1;
    };
    for (const j of list) {
      if (!j) continue;
      const key = `${j.competition || ""}::${j.artifact_fingerprint || `${j.run_id || ""}::${j.candidate_id || ""}`}`;
      const prev = byKey.get(key);
      if (!prev) {
        byKey.set(key, j);
        continue;
      }
      const rNew = rankOf(j);
      const rPrev = rankOf(prev);
      const tNew = Number(j.updated_epoch || j.created_epoch || 0);
      const tPrev = Number(prev.updated_epoch || prev.created_epoch || 0);
      if (rNew > rPrev || (rNew === rPrev && tNew > tPrev)) {
        byKey.set(key, j);
      }
    }
    return Array.from(byKey.values());
  };

  const extraJobs = hvDedupJobs(recentJobs)
    .filter((j) => !matchedJobIds.has(j.job_id))
    .slice(0, 10);
  const nowSec = nowEpoch || Date.now() / 1000;
  const urgentRecent = extraJobs.filter(
    (j) => HV_ACTIVE_PHASES.has(j.phase) || nowSec - Number(j.updated_epoch || j.created_epoch || 0) <= 600
  );
  const settledRecent = extraJobs.filter(
    (j) => !HV_ACTIVE_PHASES.has(j.phase) && nowSec - Number(j.updated_epoch || j.created_epoch || 0) > 600
  );
  const renderRecentRow = (j) => {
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
  };
  const recentOpen = Boolean(uiState.harvestRecentOpen);
  const recentStrip =
    urgentRecent.length || settledRecent.length
      ? `
        ${
          urgentRecent.length
            ? `<div class="hv-recent-wrap">
                 <div class="hv-recent-title mono t-dim">进行中 / 刚刚完成的提交回执</div>
                 ${urgentRecent.map(renderRecentRow).join("")}
               </div>`
            : ""
        }
        ${
          settledRecent.length
            ? `<div class="hv-pending-wrap">
                 <button class="hv-pending-bar" type="button" id="btn-toggle-harvest-recent" aria-expanded="${recentOpen ? "true" : "false"}">
                   <span class="mono">近期已完成回执 · ${settledRecent.length} 条（点击${recentOpen ? "收起" : "查看"}）</span>
                   <span>${iconChevron(recentOpen ? "up" : "down")}</span>
                 </button>
                 ${recentOpen ? `<div class="hv-recent-wrap">${settledRecent.map(renderRecentRow).join("")}</div>` : ""}
               </div>`
            : ""
        }`
      : "";

  const outsideTotal = outsideConfirmed.length + outsidePending.length;
  const outsideOpen = Boolean(uiState.harvestOutsideOpen);
  const outsideDrawer = outsideTotal
    ? `
      <div class="hv-outside-wrap">
        <button class="hv-outside-bar" type="button" id="btn-toggle-harvest-outside" aria-expanded="${outsideOpen ? "true" : "false"}">
          <span class="mono">当前 Focus 外另有 ${outsideConfirmed.length ? `${outsideConfirmed.length} 项确定可提交` : ""}${outsideConfirmed.length && outsidePending.length ? " · " : ""}${outsidePending.length ? `${outsidePending.length} 项未上榜本地候选` : ""}，点击${outsideOpen ? "收起" : "查看"}</span>
          <span>${iconChevron(outsideOpen ? "up" : "down")}</span>
        </button>
        ${
          outsideOpen
            ? `<div class="hv-pending-list">
                ${outsideConfirmed
                  .map((h) => {
                    const accent = compColor(h.competition);
                    const sign = h.direction === "min" ? "-" : "+";
                    const refBest = isFiniteNum(h.all_accounts_best) ? h.all_accounts_best : h.primary_public;
                    const gainVal = isFiniteNum(refBest) ? Math.abs(Number(h.candidate_score) - Number(refBest)) : h.gain;
                    const pathStr = h.artifact_path || "";
                    const job = hvMatchJob(h, jobs);
                    return `
                      <div class="hv-row is-confirmed">
                        <div class="hv-left">
                          <div class="hv-title">
                            <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                            <strong>${escapeHtml(shortComp(h.competition))}</strong>
                            <span class="hv-tag mid mono">Focus外 · 确定可提交</span>
                            ${renderDeadlineBadge(h.deadline, false, nowEpoch)}
                          </div>
                          <div class="hv-sub mono">
                            <span>当前 <b>${escapeHtml(fmtScore(refBest))}</b> → 新分 <b class="is-win">${escapeHtml(fmtScore(h.candidate_score))}</b>（${sign}${escapeHtml(fmtCompactScore(gainVal))}）</span>
                          </div>
                        </div>
                        <div class="hv-actions">
                          ${renderSubmitAction(h, "confirmed", job)}
                          <button class="sum-refresh-btn mono" type="button" data-toggle-focus="${escapeHtml(h.competition)}">☆ 加入 Focus</button>
                          ${pathStr ? `<button class="sum-refresh-btn mono" type="button" data-copy-text="${escapeHtml(pathStr)}">复制路径</button>` : ""}
                        </div>
                      </div>`;
                  })
                  .join("")}
                ${outsidePending
                  .map((p) => {
                    const accent = compColor(p.competition);
                    const job = hvMatchJob(p, jobs);
                    return `
                      <div class="hv-row is-pending">
                        <div class="hv-left">
                          <div class="hv-title">
                            <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                            <strong>${escapeHtml(shortComp(p.competition))}</strong>
                            <span class="hv-tag local mono">Focus外 · 未上榜本地候选</span>
                            ${renderDeadlineBadge(p.deadline, false, nowEpoch)}
                          </div>
                          <div class="hv-sub mono">
                            <span>本地 ${escapeHtml(p.metric_name || "dev")}: <b>${escapeHtml(fmtScore(p.local_score))}</b></span>
                            <span class="sep">·</span>
                            <span>${escapeHtml(p.run_name || "")}</span>
                          </div>
                        </div>
                        <div class="hv-actions">
                          ${renderSubmitAction(p, "pending_verify", job)}
                          <button class="sum-refresh-btn mono" type="button" data-toggle-focus="${escapeHtml(p.competition)}">☆ 加入 Focus</button>
                        </div>
                      </div>`;
                  })
                  .join("")}
              </div>`
            : ""
        }
      </div>`
    : "";

  if (!confirmed.length && !outsideConfirmed.length && !activeJobs.length) {
    return `
      <section class="sec-block hv-compact-pending">
        <div class="plate hv-plate">
          ${pendingDrawer}
          ${outsideDrawer}
        </div>
      </section>`;
  }

  const activeJobsCount = activeJobs.length;
  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>未提交本地新解</span>
          <span class="sec-count mono">${confirmed.length} 确定可提交${pending.length ? ` · ${pending.length} 未上榜候选` : ""}${activeJobsCount ? ` · ${activeJobsCount} 项提交进行中` : ""}${outsideTotal ? ` · Focus外 ${outsideTotal} 项` : ""}</span>
        </h2>
      </div>
      <div class="plate hv-plate">
        ${confirmedRows}
        ${pendingDrawer}
        ${outsideDrawer}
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
  activeFocus = null
) {
  const totalGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
  const busyGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_busy || 0), 0);
  const usedGb = gpuMachines.reduce((acc, m) => acc + (m.memory_used_gb || 0), 0);
  const totalGb = gpuMachines.reduce((acc, m) => acc + (m.memory_total_gb || 0), 0);

  const boardList = activeFocus ? activeFocus.standings : (standings || []).filter((s) => s.group === "board");
  const boardStats = computeStandingsStats(boardList);
  const beatOsCount = boardStats.beatOs;
  const top20Count = boardStats.top20;
  const activeCount = (summary.active_count ?? activeRuns.length) + (summary.gen2_active_count || 0);
  const focusPrefix = activeFocus && activeFocus.isCustomOrFiltered ? `Focus · ${escapeHtml(activeFocus.shortLabel)}` : "主榜";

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
      ? `${focusPrefix} <em class="hl-hot">${beatOsCount}</em>/${boardList.length} 领先开源 · ${
          activeCount > 0 ? `<em class="hl-hot">${activeCount}</em> 路在跑` : "集群待命"
        }`
      : `当前 Focus 为空 · <button class="hero-curated-btn mono" type="button" data-focus-preset="board">一键恢复主榜</button>`;

  const deckParts = [];
  if (boardStats.avgScore100 !== null) {
    deckParts.push(`均分 <b>${boardStats.avgScore100.toFixed(1)}</b>（${boardStats.gold}金 ${boardStats.silver}银 ${boardStats.bronze}铜，前20%共 ${top20Count} 场）`);
  } else if (boardList.length > 0) {
    deckParts.push(`当前 Focus 共 <b>${boardList.length} 场</b>（暂无数值公榜排名）`);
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
            <span>LIVE DISPATCH · OUROBOROS TELEMETRY</span>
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

function bsFormatDaysLeft(deadline, ended, nowEpoch) {
  if (ended) return "已截榜";
  if (!deadline) return "长期";
  const raw = String(deadline).trim();
  const iso = raw.includes("T") ? raw : raw.replace(" ", "T");
  const ms = Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (!Number.isFinite(ms)) return raw.slice(5, 10);
  const nowMs = typeof nowEpoch === "number" && Number.isFinite(nowEpoch) ? nowEpoch * 1000 : Date.now();
  const remSec = (ms - nowMs) / 1000;
  if (remSec <= 0) return "已截榜";
  const days = remSec / 86400;
  if (days < 1) return `剩 ${Math.max(1, Math.round(remSec / 3600))}h`;
  if (days < 10) return `剩 ${days.toFixed(1).replace(/\.0$/, "")}d`;
  return `剩 ${Math.round(days)}d`;
}

function bsDeadlineRemainingSec(deadline, ended, nowEpoch) {
  if (ended) return Infinity;
  if (!deadline) return Number.MAX_SAFE_INTEGER / 2;
  const raw = String(deadline).trim();
  const iso = raw.includes("T") ? raw : raw.replace(" ", "T");
  const ms = Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (!Number.isFinite(ms)) return Number.MAX_SAFE_INTEGER / 2;
  const nowMs = typeof nowEpoch === "number" && Number.isFinite(nowEpoch) ? nowEpoch * 1000 : Date.now();
  const rem = (ms - nowMs) / 1000;
  return rem <= 0 ? Infinity : rem;
}

function bsRenderCellSpark(slug, s, standingsHistory) {
  const hist = Array.isArray(standingsHistory) ? standingsHistory : [];
  const scorePts = [];
  const pctPts = [];
  for (const day of hist) {
    const c = day && day.comps && day.comps[slug];
    if (!c) continue;
    if (isFiniteNum(c.my_public)) scorePts.push(c.my_public);
    if (isFiniteNum(c.rank) && isFiniteNum(c.total_teams) && c.total_teams > 0) {
      pctPts.push(100 - (c.rank / c.total_teams) * 100);
    }
  }
  if (isFiniteNum(s.my_public)) {
    if (!scorePts.length || Math.abs(scorePts[scorePts.length - 1] - s.my_public) > 1e-12) {
      scorePts.push(s.my_public);
    }
  }
  const rankInfo = getRankPctInfo(s.rank, s.total_teams);
  if (rankInfo) {
    const curPct = 100 - rankInfo.pct;
    if (!pctPts.length || Math.abs(pctPts[pctPts.length - 1] - curPct) > 0.01) {
      pctPts.push(curPct);
    }
  }

  const drawPoly = (vals, tip) => {
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const span = hi - lo;
    const pts = vals
      .map((v, i) => {
        const x = vals.length === 1 ? 38 : (i / (vals.length - 1)) * 74 + 1;
        const norm = span > 1e-12 ? (v - lo) / span : 0.5;
        const y = 19 - norm * 16;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    return `<svg class="bs-spark" viewBox="0 0 76 22" aria-hidden="true"><title>${escapeHtml(tip)}</title><polyline class="bs-line" points="${pts}"/></svg>`;
  };

  if (scorePts.length >= 2 && Math.max(...scorePts) - Math.min(...scorePts) > 1e-12) {
    return drawPoly(scorePts, `近 ${scorePts.length} 期公榜分走势`);
  }
  if (pctPts.length >= 2 && Math.max(...pctPts) - Math.min(...pctPts) > 0.05) {
    return drawPoly(pctPts, `近 ${pctPts.length} 期排位百分位走势`);
  }
  const barPct = rankInfo ? rankInfo.barPct : 0;
  return `<span class="bs-prog-track" title="${rankInfo ? escapeHtml(`当前 ${rankInfo.label}`) : "暂无排位"}"><i class="bs-prog-fill" style="width:${barPct.toFixed(0)}%"></i></span>`;
}

function bsCellDeltaInfo(s, harvestByComp) {
  const hv = harvestByComp.get(s.competition);
  if (hv) {
    const sign = hv.direction === "min" ? "-" : "+";
    return { text: `${sign}${fmtCompactScore(hv.gain)} 可收`, muted: false };
  }
  const rankInfo = getRankPctInfo(s.rank, s.total_teams);
  if (rankInfo && rankInfo.medalLabel) {
    return { text: `${rankInfo.medalLabel} #${s.rank}/${s.total_teams}`, muted: false };
  }
  const dir = s.direction || "max";
  const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
  if (beatOs && isFiniteNum(s.open_source_best) && Math.abs(s.open_source_best) > 1e-12) {
    const rel = Math.round((Math.abs(s.my_public - s.open_source_best) / Math.abs(s.open_source_best)) * 100);
    if (rel >= 3) return { text: `超开源 +${rel}%`, muted: false };
    return { text: `超开源 ${fmtCompactScore(Math.abs(s.my_public - s.open_source_best))}`, muted: false };
  }
  const nextTgt = nextMedalTarget(s);
  if (nextTgt && !nextTgt.reachedAll && isFiniteNum(s.my_public)) {
    const g = Math.abs(nextTgt.score - s.my_public);
    const sign = dir === "min" ? "+" : "-";
    if (nextTgt.key === "gold" || nextTgt.key === "silver" || nextTgt.key === "bronze") {
      return { text: `距${nextTgt.shortLabel} ${sign}${fmtCompactScore(g)}`, muted: false };
    }
    return { text: `距${nextTgt.shortLabel} ${fmtCompactScore(g)}`, muted: true };
  }
  if (isFiniteNum(s.my_public) && isFiniteNum(s.open_source_best)) {
    return { text: `距开源 ${fmtCompactScore(Math.abs(s.open_source_best - s.my_public))}`, muted: true };
  }
  if (s.rank && s.total_teams) {
    return { text: `#${s.rank}/${s.total_teams}`, muted: true };
  }
  if (s.has_numeric_lb === false && !isFiniteNum(s.my_public)) {
    return { text: s.ended ? "已截榜" : "非数值榜", muted: true };
  }
  if (!isFiniteNum(s.my_public)) {
    return { text: s.ended ? "已截榜" : "未参赛", muted: true };
  }
  return { text: s.ended ? "已截榜" : "—", muted: true };
}

function bsCellSubLine(s, harvestByComp, nowEpoch) {
  const hv = harvestByComp.get(s.competition);
  const dl = bsFormatDaysLeft(s.deadline, s.ended, nowEpoch);
  if (hv) {
    const refBest = isFiniteNum(hv.all_accounts_best) ? hv.all_accounts_best : hv.primary_public;
    return `当前 ${fmtCompactScore(refBest)} · ${dl}`;
  }
  const rankInfo = getRankPctInfo(s.rank, s.total_teams);
  if (s.ended) {
    return s.rank && s.total_teams ? `已截榜 · #${s.rank}/${s.total_teams}` : `已截榜${s.group === "egguo_other" ? " · egguo" : ""}`;
  }
  const dir = s.direction || "max";
  const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
  const nextTgt = nextMedalTarget(s);
  if (beatOs && nextTgt && !nextTgt.reachedAll && (nextTgt.key === "gold" || nextTgt.key === "silver" || nextTgt.key === "bronze")) {
    const g = Math.abs(nextTgt.score - s.my_public);
    const sign = dir === "min" ? "+" : "-";
    return `距${nextTgt.shortLabel} ${sign}${fmtCompactScore(g)} · ${dl}`;
  }
  if (rankInfo) {
    return `${rankInfo.label} · ${dl}`;
  }
  if (s.has_numeric_lb === false) {
    return `egguo · ${dl}`;
  }
  if (isFiniteNum(s.total_teams) && !isFiniteNum(s.my_public)) {
    return `${Number(s.total_teams).toLocaleString()}队 · ${dl}`;
  }
  if (s.direction === "min") return `越低越好 · ${dl}`;
  return dl;
}

function bsSortBoardList(list, sortKey, harvestByComp, nowEpoch) {
  const arr = list.slice();
  if (sortKey === "rank") {
    arr.sort((a, b) => {
      const pa = a.rank && a.total_teams ? a.rank / a.total_teams : 2;
      const pb = b.rank && b.total_teams ? b.rank / b.total_teams : 2;
      if (pa !== pb) return pa - pb;
      return String(a.competition).localeCompare(String(b.competition));
    });
  } else if (sortKey === "deadline") {
    arr.sort((a, b) => {
      const da = bsDeadlineRemainingSec(a.deadline, a.ended, nowEpoch);
      const db = bsDeadlineRemainingSec(b.deadline, b.ended, nowEpoch);
      if (da !== db) return da - db;
      return String(a.competition).localeCompare(String(b.competition));
    });
  } else if (sortKey === "os_gap") {
    const scoreOf = (s) => {
      if (harvestByComp.has(s.competition)) return 1e9;
      if (!isFiniteNum(s.my_public) || !isFiniteNum(s.open_source_best)) return -1e6;
      const dir = s.direction || "max";
      const diff = dir === "min" ? s.open_source_best - s.my_public : s.my_public - s.open_source_best;
      const denom = Math.max(Math.abs(s.open_source_best), 1e-6);
      return diff / denom;
    };
    arr.sort((a, b) => scoreOf(b) - scoreOf(a));
  }
  return arr;
}

function bsRenderCellDrawer(s, harvestByComp, summaries, nowEpoch, inFocus, submitEnabled) {
  const hv = harvestByComp.get(s.competition) || null;
  const dir = s.direction || "max";
  const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
  const rankInfo = getRankPctInfo(s.rank, s.total_teams);
  const rankStr = s.rank && s.total_teams ? `#${s.rank}/${s.total_teams}${rankInfo ? ` · ${rankInfo.label}` : ""}` : s.has_numeric_lb === false ? "非数值公榜" : "暂无排名";
  const sq = s.submission_quota || null;
  const quotaStr =
    sq && !s.ended && isFiniteNum(sq.remaining_today) && isFiniteNum(sq.daily_limit)
      ? `今日余 ${sq.remaining_today}/${sq.daily_limit} 次`
      : s.ended
        ? "已截榜"
        : "—";
  const dlStr = s.deadline ? `${String(s.deadline).slice(0, 16)} UTC (${bsFormatDaysLeft(s.deadline, s.ended, nowEpoch)})` : "长期";
  const sl = s.score_latency || null;
  const latShort = fmtScoreLatency(sl);
  const latTip = formatScoreLatencyTooltip(sl);
  let latSub = "暂无本地计时样本";
  if (sl && latShort) {
    if (sl.sample_count > 1) {
      latSub = `中位 ${fmtScoreLatency(sl.median_seconds)} · ${fmtScoreLatency(sl.min_seconds)}~${fmtScoreLatency(sl.max_seconds)} (n=${sl.sample_count})`;
    } else if (typeof sl.avg_total_seconds === "number" && sl.avg_total_seconds - sl.avg_seconds >= 300) {
      latSub = `含Kernel ${fmtScoreLatency(sl.avg_total_seconds)} (n=1)`;
    } else {
      latSub = "1 次实测样本";
    }
  }
  const medalHtml = renderMedalCutoffs(s, { showRanks: true }) || `<span class="t-dim">—</span>`;
  const sumObj = summaries ? summaries[s.competition] : null;
  const hasRuns = (s.total_runs || 0) > 0;

  const hvBtn =
    hv && submitEnabled && hv.artifact_path
      ? `<button class="bs-btn is-primary" type="button" data-hv-submit="1" data-hv-tier="confirmed" data-hv-comp="${escapeHtml(hv.competition)}" data-hv-run="${escapeHtml(hv.run_id || "")}" data-hv-cand="${escapeHtml(hv.candidate_id || "")}" data-hv-retry="0">一键提交 →</button>`
      : "";
  const compBtn = hasRuns
    ? `<button class="bs-btn" type="button" data-open-comp="${escapeHtml(s.competition)}">实验对比 (${s.total_runs} 轮) →</button>`
    : "";
  const kaggleBtn = s.kaggle_url
    ? `<a class="bs-btn" href="${escapeHtml(s.kaggle_url)}" target="_blank" rel="noopener noreferrer">Kaggle ↗</a>`
    : "";
  const acctList = Array.isArray(s.account_standings) ? s.account_standings : [];
  const acctStripHtml = acctList.length
    ? `<div class="mono" style="font-size:11px;margin:8px 0 10px;display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;color:var(--rb-dim,#8c8c8c);">
        <span>已交账号 (${acctList.length}):</span>
        ${acctList
          .map((a, idx) => {
            const rkPart = a.rank ? ` (#${a.rank})` : "";
            const st = idx === 0 ? "color:var(--rb-text,inherit);font-weight:600;" : "";
            return `<span style="${st}">${escapeHtml(a.account)} ${escapeHtml(fmtScore(a.score))}${escapeHtml(rkPart)}</span>`;
          })
          .join(`<span style="opacity:0.4;">·</span>`)}
      </div>`
    : "";

  return `
    <div class="bs-cell-drawer" data-bs-drawer-slug="${escapeHtml(s.competition)}">
      <div class="bs-drawer-top">
        <div class="bs-drawer-id">
          <span class="bs-drawer-title">${escapeHtml(s.title || shortComp(s.competition))}</span>
          <span class="bs-drawer-slug mono">${escapeHtml(s.competition)}</span>
          ${renderAwardBadge(s.awards_points)}
          ${fmtRewardCompact(s.reward, s.prize_usd) ? `<span class="sb-reward-val mono" title="${escapeHtml(formatAwardRewardTooltip(s))}">${escapeHtml(fmtRewardCompact(s.reward, s.prize_usd))}</span>` : ""}
        </div>
        <div class="bs-drawer-actions">
          ${hvBtn}
          ${compBtn}
          ${kaggleBtn}
          <button class="bs-btn" type="button" data-toggle-focus="${escapeHtml(s.competition)}">${inFocus ? "★ 移出 Focus" : "☆ 加入 Focus"}</button>
          <button class="bs-btn" type="button" data-toggle-summary="${escapeHtml(s.competition)}">收起 ×</button>
        </div>
      </div>

      <div class="bs-drawer-metrics mono">
        <div class="bs-dm-cell">
          <span class="bs-dm-lbl">我的公榜 ${renderMyPublicBadge(s)}</span>
          <span class="bs-dm-val ${beatOs ? "is-hot" : ""}">${escapeHtml(fmtScore(s.my_public))}</span>
          <span class="bs-dm-sub">${escapeHtml(rankStr)} ${renderRankDelta(s.rank_delta, s.rank_delta_date)}</span>
        </div>
        <div class="bs-dm-cell">
          <span class="bs-dm-lbl">开源最高</span>
          <span class="bs-dm-val">${escapeHtml(fmtScore(s.open_source_best))}</span>
          <span class="bs-dm-sub">${escapeHtml(openSourceMetaLabel(s) || "—")}</span>
        </div>
        <div class="bs-dm-cell">
          <span class="bs-dm-lbl">金 / 银 / 铜线</span>
          <span class="bs-dm-val" style="font-size:12px;">${medalHtml}</span>
          <span class="bs-dm-sub">${s.direction === "min" ? "越低越好" : "越高越好"}</span>
        </div>
        <div class="bs-dm-cell">
          <span class="bs-dm-lbl">公榜最高</span>
          <span class="bs-dm-val">${escapeHtml(fmtScore(s.lb_top1))}</span>
          <span class="bs-dm-sub">${isFiniteNum(s.lb_top10) ? `Top10 ${escapeHtml(fmtCompactScore(s.lb_top10))}` : "—"}</span>
        </div>
        <div class="bs-dm-cell">
          <span class="bs-dm-lbl">额度与截榜</span>
          <span class="bs-dm-val" style="font-size:13px;">${escapeHtml(quotaStr)}</span>
          <span class="bs-dm-sub">${escapeHtml(dlStr)}</span>
        </div>
        <div class="bs-dm-cell" title="${escapeHtml(latTip || "暂无本地提交到出分计时样本")}">
          <span class="bs-dm-lbl">平均出分</span>
          <span class="bs-dm-val" style="font-size:13px;">${escapeHtml(latShort || "—")}</span>
          <span class="bs-dm-sub">${escapeHtml(latSub)}</span>
        </div>
      </div>

      ${acctStripHtml}

      ${renderSummaryBody(s.competition, sumObj, hasRuns, nowEpoch, false)}
    </div>`;
}

function bsRenderHero(
  summary,
  activeRuns,
  groups,
  gpuMachines,
  activeFocus,
  harvestQueue,
  uiState,
  deliveryGuard = null,
  gpuLeases = null,
  isLouie = false
) {
  const focusList = activeFocus ? activeFocus.standings : [];
  const focusSet = activeFocus ? activeFocus.slugSet : new Set();
  const boardStats = computeStandingsStats(focusList);
  const confirmedHarvest = ((harvestQueue && harvestQueue.confirmed) || []).filter(
    (h) => isUnsubmittedCandidate(h) && focusSet.has(h.competition)
  );
  const focusActiveRuns = activeRuns.filter((r) => focusSet.has(r.competition));
  const gen2ActiveCount = summary.gen2_active_count || 0;
  const activeCount = (summary.active_count ?? activeRuns.length) + gen2ActiveCount;

  const totalGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
  const busyGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_busy || 0), 0);
  const freeGpus = Math.max(0, totalGpus - busyGpus);
  const gpu52 = gpuMachines.find((m) => m.priority_pool || String(m.name || "").toUpperCase() === "GPU52") || null;
  const gpu52Total = gpu52 ? gpu52.gpu_total || 0 : 0;
  const gpu52Busy = gpu52 ? gpu52.gpu_busy || 0 : 0;
  const gpu52Free = Math.max(0, gpu52Total - gpu52Busy);
  const gpu52Leases = gpu52 ? gpu52.lease_count || 0 : (gpuLeases && gpuLeases.active_count) || 0;

  let line1 = "";
  let line2 = "";
  if (!focusList.length) {
    line1 = "当前 Focus 为空。";
    line2 = `自选赛题或 <span class="bs-accent bs-h1-act" data-focus-preset="board">一键恢复主榜</span>。`;
  } else {
    if (activeFocus.isDefaultBoard) {
      line1 = `${boardStats.beatOs}/${focusList.length} 领先开源。`;
    } else if (boardStats.osComparable > 0) {
      line1 = `${escapeHtml(activeFocus.shortLabel)} ${focusList.length} 场 · ${boardStats.beatOs}/${boardStats.osComparable} 领先开源。`;
    } else {
      line1 = `${escapeHtml(activeFocus.shortLabel)} · ${focusList.length} 场聚焦中。`;
    }

    if (confirmedHarvest.length > 0) {
      const h = confirmedHarvest[0];
      const sign = h.direction === "min" ? "-" : "+";
      const more = confirmedHarvest.length > 1 ? ` 等 ${confirmedHarvest.length} 项` : "";
      line2 = `<span class="bs-accent bs-h1-act" data-hv-submit="1" data-hv-tier="confirmed" data-hv-comp="${escapeHtml(h.competition)}" data-hv-run="${escapeHtml(h.run_id || "")}" data-hv-cand="${escapeHtml(h.candidate_id || "")}" data-hv-retry="0" title="点击确认提交本地新解">${escapeHtml(shortComp(h.competition))} ${sign}${escapeHtml(fmtCompactScore(h.gain))}</span>${more}，确定新解可交。`;
    } else if (focusActiveRuns.length > 0) {
      line2 = `<span class="bs-accent">${focusActiveRuns.length} 路实验在跑</span>，当前 Focus 推进中。`;
    } else if (gen2ActiveCount > 0) {
      line2 = `<span class="bs-accent">${gen2ActiveCount} 路 Ouroboros 在跑</span> · ${boardStats.gold} 金 ${boardStats.silver} 银 ${boardStats.bronze} 铜。`;
    } else if (boardStats.avgScore100 !== null) {
      line2 = `均分 <span class="bs-accent">${boardStats.avgScore100.toFixed(1)}</span> · ${boardStats.gold} 金 ${boardStats.silver} 银 ${boardStats.bronze} 铜。`;
    } else {
      line2 = `共聚焦 <span class="bs-accent">${focusList.length}</span> 场，点击下方榜单查看详情。`;
    }
  }

  const editFocusBtn = `<button class="bs-lead-link" type="button" data-open-focus="1">${activeFocus && activeFocus.isCustomOrFiltered ? `切换 Focus（${escapeHtml(activeFocus.label)}）→` : "自定义 Focus 赛题 →"}</button>`;

  const isFirstReveal = !uiState.bsHeroRevealed;
  uiState.bsHeroRevealed = true;

  if (isLouie) {
    const dgSum = (deliveryGuard && deliveryGuard.summary) || null;
    const dgCrit = dgSum ? dgSum.crit_count || 0 : 0;
    const dgWarn = dgSum ? dgSum.warn_count || 0 : 0;
    const dgCls = dgCrit > 0 ? "ll-coral" : dgWarn > 0 ? "ll-lemon" : "ll-lime";
    const dgText = !dgSum
      ? "保底 4 灯待载入"
      : dgCrit > 0
        ? `保底 4 灯 ${dgCrit} 紧急`
        : dgWarn > 0
          ? `保底 4 灯 ${dgWarn} 项待核`
          : "保底 4 灯全绿";

    const runHlCls = activeCount > 0 ? "ll-sky" : "ll-lime";
    const runHlTxt = activeCount > 0 ? `${activeCount} 路实验在跑` : "0 路在跑 · 待命";
    const gpuHlCls = freeGpus > 0 ? "ll-lime" : "ll-lemon";
    const gpu52Part = gpu52
      ? `GPU52 6×H100（${gpu52Busy}/${gpu52Total} 用 · ${gpu52Leases} 租约）`
      : totalGpus > 0
        ? `${busyGpus}/${totalGpus} 卡在用`
        : "算力待连";
    const clusterFreePart = totalGpus > 0 ? `全集群 ${freeGpus}/${totalGpus} 卡空闲` : "GPU 遥测未连";
    const harvestHl =
      confirmedHarvest.length > 0
        ? `<span class="ll-hl ll-pink">${confirmedHarvest.length} 项待确认可交</span>`
        : `<span class="ll-hl ll-mint">交卷保底就绪</span>`;

    const medalSummary =
      boardStats.avgScore100 !== null
        ? `Focus 均分 <strong>${boardStats.avgScore100.toFixed(1)}</strong>（${boardStats.gold} 金 ${boardStats.silver} 银 ${boardStats.bronze} 铜）`
        : `Focus 聚焦 <strong>${focusList.length}</strong> 场`;

    return `
      <section class="bs-hero ll-hero ${isFirstReveal ? "is-first-reveal" : ""}">
        <h1 class="bs-h1">
          <span class="bs-reveal-line"><span>${line1}</span></span>
          <span class="bs-reveal-line"><span>${line2}</span></span>
        </h1>
        <div class="ll-focus-band">
          <p class="ll-focus-summary">
            当前 <span class="ll-hl ${runHlCls}">${escapeHtml(runHlTxt)}</span>，${medalSummary}；
            <span class="ll-hl ${dgCls}">${escapeHtml(dgText)}</span>；
            <span class="ll-hl ${gpuHlCls}">${escapeHtml(gpu52Part)} · ${escapeHtml(clusterFreePart)}</span>；
            ${harvestHl}。
          </p>
          ${editFocusBtn}
        </div>
      </section>`;
  }

  const leadBits = [];
  if (boardStats.avgScore100 !== null) {
    leadBits.push(`均分 <strong>${boardStats.avgScore100.toFixed(1)}</strong>`);
    leadBits.push(`${boardStats.gold} 金 ${boardStats.silver} 银 ${boardStats.bronze} 铜`);
    if (boardStats.top20 > 0) leadBits.push(`前 20% 共 ${boardStats.top20} 场`);
  } else if (focusList.length > 0) {
    leadBits.push(`已聚焦 <strong>${focusList.length}</strong> 场（暂无数值公榜排名）`);
  }
  if (totalGpus > 0) {
    leadBits.push(`<strong>${busyGpus}/${totalGpus}</strong> 卡在用${freeGpus > 0 ? `（${freeGpus} 闲）` : ""}`);
  }
  leadBits.push(activeCount > 0 ? `${activeCount} 路实验运行中` : "集群待命");

  return `
    <section class="bs-hero ${isFirstReveal ? "is-first-reveal" : ""}">
      <h1 class="bs-h1">
        <span class="bs-reveal-line"><span>${line1}</span></span>
        <span class="bs-reveal-line"><span>${line2}</span></span>
      </h1>
      <div class="bs-lead-row">
        <p class="bs-lead">${leadBits.join(" · ")}。</p>
        ${editFocusBtn}
      </div>
    </section>`;
}

function bsRenderHarvest(harvestQueue, harvestJobs, submitEnabled, uiState, nowEpoch, activeFocus) {
  const rawHtml = renderHarvestSection(harvestQueue, harvestJobs, submitEnabled, uiState, nowEpoch, activeFocus);
  if (!rawHtml) return "";
  return `<div class="bs-harvest-wrap">${rawHtml}</div>`;
}

function bsRenderGpuPane(gpuMachines, gpuWaiters, gpuLeases, uiState, nowEpoch) {
  const machines = Array.isArray(gpuMachines) ? gpuMachines : [];
  const totalGpus = machines.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
  const busyGpus = machines.reduce((acc, m) => acc + (m.gpu_busy || 0), 0);
  const freeGpus = Math.max(0, totalGpus - busyGpus);
  const usedGb = machines.reduce((acc, m) => acc + (m.memory_used_gb || 0), 0);
  const totalGb = machines.reduce((acc, m) => acc + (m.memory_total_gb || 0), 0);
  const activeLeasesCount = (gpuLeases && gpuLeases.active_count) || 0;

  if (!machines.length) {
    return `<section class="bs-gpu-sec"><div class="plate empty-box">暂未获取到算力集群遥测数据</div></section>`;
  }

  // Default expand priority pool (GPU52 6×H100) so H100 Gen 2 leases are immediately inspectable
  const priorityMachine = machines.find((m) => m.priority_pool) || machines[0];
  const openHost = uiState.bsOpenGpuHost === "__none__" ? null : uiState.bsOpenGpuHost || (priorityMachine && priorityMachine.name);
  const cellsHtml = machines
    .map((m) => {
      const free = Math.max(0, (m.gpu_total || 0) - (m.gpu_busy || 0));
      const gpus = Array.isArray(m.gpus) ? m.gpus : [];
      const pipsHtml = gpus
        .map((g) => {
          const util = g.utilization_pct || 0;
          const memGb = ((g.memory_used_mb || 0) / 1024).toFixed(1);
          const totGb = Math.round((g.memory_total_mb || 0) / 1024);
          const cls = g.lease ? "is-compute" : g.busy ? (util >= 5 ? "is-compute" : "is-parked") : "";
          const state = g.lease
            ? `租约 ${g.lease.run_id}`
            : g.busy
              ? util >= 5
                ? "算力活跃"
                : "显存驻留"
              : "空闲可派单";
          const tip = `${m.name} #${g.index} (${g.name || "GPU"}) · ${memGb}/${totGb}G · util ${Math.round(util)}% · ${g.temperature_c ?? "?"}°C · ${state}`;
          return `<span class="bs-gpu-pip ${cls}" title="${escapeHtml(tip)}"></span>`;
        })
        .join("");
      const isOpen = openHost === m.name;
      const isPri = Boolean(m.priority_pool);
      const leaseCnt = Number(m.lease_count || 0);
      const statusText = free > 0 ? `${free} FREE` : "FULL";
      const subText = `${Math.round(m.memory_used_gb || 0)}G/${Math.round(m.memory_total_gb || 0)}G · ${leaseCnt > 0 ? `${leaseCnt} 租约` : `均载 ${Math.round(m.avg_utilization_pct || 0)}%`}`;
      return `
        <div class="bs-cell bs-gpu-cell ${isOpen ? "is-open" : ""} ${isPri ? "is-priority" : ""}" data-bs-gpu-host="${escapeHtml(m.name)}" role="button" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}">
          <div class="bs-top">
            <span class="bs-name-wrap">
              <span class="bs-name">${escapeHtml(m.name)}</span>
              ${isPri ? `<span class="bs-priority-tag">6×H100 优先</span>` : ""}
            </span>
            <span class="bs-delta ${free > 0 ? "" : "is-muted"}">${escapeHtml(statusText)}</span>
          </div>
          <div class="bs-num">${escapeHtml(m.gpu_busy)}/${escapeHtml(m.gpu_total)}</div>
          <div>
            <div class="bs-gpu-bars">${pipsHtml}</div>
            <div class="bs-foot">
              <span class="bs-sub">${escapeHtml(subText)}</span>
              <span class="bs-tag-dim">${isOpen ? "收起" : "看单卡"}</span>
            </div>
          </div>
        </div>`;
    })
    .join("");

  const activeMachine = openHost ? machines.find((m) => m.name === openHost) : null;
  let detailHtml = "";
  if (activeMachine) {
    const gpus = Array.isArray(activeMachine.gpus) ? activeMachine.gpus : [];
    const rows = gpus
      .map((g) => {
        const used = (g.memory_used_mb || 0) / 1024;
        const tot = (g.memory_total_mb || 1) / 1024;
        const pct = Math.max(0, Math.min(100, (used / tot) * 100));
        const util = Math.round(g.utilization_pct || 0);
        const l = g.lease || null;
        const stateCls = l ? "bs-gpu-state-free" : !g.busy ? "bs-gpu-state-free" : util >= 5 ? "bs-gpu-state-busy" : "bs-gpu-state-parked";
        const stateTxt = l ? "Ouroboros 租约" : !g.busy ? "空闲可派单" : util >= 5 ? "算力活跃" : "显存驻留";
        const leaseHtml = l
          ? `<span><strong>${escapeHtml(l.run_id)}</strong>${l.container_name ? ` <span class="t-dim">(${escapeHtml(l.container_name)})</span>` : ""}${typeof l.remaining_sec === "number" ? ` · 剩 ${escapeHtml(fmtDuration(l.remaining_sec))}` : ""} <button class="fc-star-btn is-on" type="button" data-open-gen2-notes="${escapeHtml(l.run_id)}">NOTES</button></span>`
          : `<span class="t-dim">—</span>`;
        return `
          <tr>
            <td>#${escapeHtml(g.index)}</td>
            <td>${escapeHtml(g.name || "GPU")}</td>
            <td><span class="bs-vram-mini"><i class="${pct >= 75 ? "is-hot" : ""}" style="width:${pct.toFixed(0)}%"></i></span>${used.toFixed(1)}G / ${Math.round(tot)}G</td>
            <td>${util}%</td>
            <td>${g.temperature_c != null ? `${Math.round(g.temperature_c)}°C` : "—"}</td>
            <td class="${stateCls}">${stateTxt}</td>
            <td>${leaseHtml}</td>
          </tr>`;
      })
      .join("");
    detailHtml = `
      <div class="bs-gpu-detail">
        <div class="bs-gpu-detail-head mono">
          <span>${escapeHtml(activeMachine.name)}${activeMachine.priority_pool ? " · 6×H100 优先池" : ""} · 单卡与租约调度明细 (${activeMachine.gpu_busy}/${activeMachine.gpu_total} 忙 · ${activeMachine.lease_count || 0} 活租约)</span>
          <button class="bs-btn" type="button" data-bs-gpu-host="__none__">收起 ×</button>
        </div>
        <table class="bs-gpu-table">
          <thead>
            <tr>
              <th>卡号</th>
              <th>型号</th>
              <th>显存占用</th>
              <th>算力负载</th>
              <th>温度</th>
              <th>状态</th>
              <th>实时租约 / Ouroboros 容器 (rsi-global-gpu-sched.json)</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  return `
    <section class="bs-gpu-sec">
      <div class="bs-gpu-summary-bar mono">
        <span>Ouroboros 发车调度台 · <strong>${busyGpus}/${totalGpus}</strong> 卡忙 · <span class="bs-accent">${freeGpus} 卡空闲可派单</span> · <strong>${activeLeasesCount}</strong> 活租约 (<code>rsi-global-gpu-sched.json</code>) · 显存 <strong>${Math.round(usedGb)}G</strong>/${Math.round(totalGb)}G</span>
        <span>GPU52 (6×H100) 优先置顶 · 点格展开单卡</span>
      </div>
      ${ovRenderWaitersStrip(gpuWaiters, nowEpoch)}
      <div class="bs-gpu-grid">${cellsHtml}</div>
      ${detailHtml}
    </section>`;
}

function bsRenderStandingsSection(
  standings,
  curatedGroups,
  standingsHistory,
  harvestQueue,
  submitEnabled,
  syncStatus,
  summaries,
  uiState,
  nowEpoch,
  focusPool,
  activeFocus
) {
  const cgList = Array.isArray(curatedGroups) ? curatedGroups : [];
  const focusList = activeFocus ? activeFocus.standings : (standings || []).filter((s) => s.group === "board");
  const focusSet = activeFocus ? activeFocus.slugSet : new Set(focusList.map((s) => s.competition));
  const egguoOther = (standings || []).filter((s) => s.group === "egguo_other");
  const selectedGroupId = uiState.standingsGroup || "board";
  const activeCurated =
    selectedGroupId !== "board" ? cgList.find((g) => g.id === selectedGroupId) || null : null;

  let syncText = "公榜口径";
  if (syncStatus) {
    if (syncStatus.in_flight && !syncStatus.lb_synced_at) syncText = "同步中…";
    else if (syncStatus.lb_synced_at) syncText = `同步于 ${fmtRelativeAgo(syncStatus.lb_synced_at, nowEpoch)}`;
  }

  const harvestByComp = new Map();
  for (const h of (harvestQueue && harvestQueue.confirmed) || []) {
    if (isUnsubmittedCandidate(h) && h.competition && !harvestByComp.has(h.competition)) {
      harvestByComp.set(h.competition, h);
    }
  }

  const poolCounts = (focusPool && focusPool.counts) || { board: 0, curated: 0, all: 0 };
  const savedGroups = (uiState.focus && Array.isArray(uiState.focus.savedGroups) && uiState.focus.savedGroups) || [];
  const isPreset = (pid) => !activeCurated && activeFocus && activeFocus.mode === "preset" && activeFocus.presetId === pid;
  const showCustomActiveTab =
    !activeCurated &&
    activeFocus &&
    (activeFocus.mode === "custom" ||
      (activeFocus.mode === "preset" && !["board", "curated", "all"].includes(activeFocus.presetId)));

  const savedTabsHtml = savedGroups
    .map((g) => {
      const isOn = !activeCurated && activeFocus && activeFocus.mode === "saved" && activeFocus.activeSavedId === g.id;
      const cnt = focusPool ? g.slugs.filter((s) => focusPool.bySlug.has(s)).length : g.slugs.length;
      return `<button class="bs-tab-btn ${isOn ? "is-on" : ""}" data-focus-saved="${escapeHtml(g.id)}" type="button" role="tab" aria-selected="${isOn ? "true" : "false"}">${escapeHtml(g.name)} (${cnt})</button>`;
    })
    .join("");

  const groupTabsHtml = `
    <div class="bs-tab-strip" role="tablist" aria-label="Focus 快捷切换">
      <button class="bs-tab-btn ${isPreset("board") ? "is-on" : ""}" data-focus-preset="board" type="button" role="tab">主榜 (${poolCounts.board})</button>
      <button class="bs-tab-btn ${isPreset("curated") ? "is-on" : ""}" data-focus-preset="curated" type="button" role="tab">精选 (${poolCounts.curated})</button>
      <button class="bs-tab-btn ${isPreset("all") ? "is-on" : ""}" data-focus-preset="all" type="button" role="tab">全量 (${poolCounts.all})</button>
      ${savedTabsHtml}
      ${showCustomActiveTab ? `<button class="bs-tab-btn is-on" data-open-focus="1" type="button" role="tab">${escapeHtml(activeFocus.shortLabel)} (${focusList.length})</button>` : ""}
      <button class="bs-tab-btn" data-open-focus="1" type="button" title="从全量 ${poolCounts.all} 场中自由勾选或管理分组">+ 选赛题</button>
    </div>`;

  let mainBoardHtml = "";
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

    mainBoardHtml = `
      <section id="standings-board-section" class="bs-board-sec">
        <div class="bs-board-bar">
          <div class="bs-board-bar-left">
            ${groupTabsHtml}
            <span class="bs-sync-note mono">${escapeHtml(activeCurated.subtitle || "")} · ${escapeHtml(syncText)}</span>
          </div>
        </div>
        <div class="plate cur-plate">
          <div class="sb-kpi-bar cur-kpi-bar">
            <div class="sb-kpi-cell">
              <span class="sb-kpi-lbl">正式奖牌活榜</span>
              <span class="sb-kpi-val mono">${counts.medal_total ?? medalItems.length}<small> 场</small></span>
              <span class="sb-kpi-sub mono">已参赛 ${counts.medal_entered ?? 0} · 新引入 ${counts.medal_new ?? 0}</span>
            </div>
            <div class="sb-kpi-cell">
              <span class="sb-kpi-lbl">奖牌题战况</span>
              <span class="sb-kpi-val mono">${medalStats.medalTotal}<small>/${medalStats.rankedCount || (counts.medal_entered ?? 0)}</small></span>
              <span class="sb-kpi-sub">${renderMedalCountChips(medalStats)}${medalStats.avgScore100 !== null ? ` · 均${medalStats.avgScore100.toFixed(1)}` : ""}</span>
            </div>
            <div class="sb-kpi-cell">
              <span class="sb-kpi-lbl">奖牌池总奖金</span>
              <span class="sb-kpi-val mono is-ok">${escapeHtml(medalPrizeTxt || "$350K")}</span>
              <span class="sb-kpi-sub mono">5 道正式奖牌赛</span>
            </div>
            <div class="sb-kpi-cell cur-kpi-special">
              <span class="sb-kpi-lbl">特种备选 · 非奖牌</span>
              <span class="sb-kpi-val mono">${counts.special_non_medal_total ?? specialItems.length}<small> 场 · ${escapeHtml(specialPrizeTxt || "$400K")}</small></span>
              <span class="sb-kpi-sub mono">独立隔离 · 不计入奖牌</span>
            </div>
          </div>
          <table class="sb-table cur-table">
            <thead>
              <tr>
                <th>赛题</th>
                <th class="num">我的公榜</th>
                <th class="num">开源最高</th>
                <th class="num sb-medal-th">金 / 银 / 铜线</th>
                <th class="num">公榜最高</th>
                <th class="num sb-lat-th">平均出分</th>
              </tr>
            </thead>
            <tbody>${renderCuratedMedalRows(medalItems, summaries, uiState.openSummarySlugs, nowEpoch, focusSet)}</tbody>
          </table>
          ${renderCuratedSpecialSection(specialItems, summaries, uiState.openSummarySlugs, nowEpoch, focusSet)}
        </div>
      </section>`;
  } else {
    const sortKey = uiState.bsBoardSort || "default";
    const curBoardTh = document.documentElement.getAttribute("data-theme") || "lonelypixel";
    const isListDefaultTheme = curBoardTh === "louielouie" || curBoardTh === "lonelypixel";
    const boardMode = uiState.bsBoardMode || (isListDefaultTheme ? "list" : "matrix");
    const sortedBoard = bsSortBoardList(focusList, sortKey, harvestByComp, nowEpoch);

    const sortBtnsHtml = `
      <div class="bs-sort-group" role="group" aria-label="排序方式">
        ${[
          ["default", "默认"],
          ["rank", "排名"],
          ["deadline", "截止"],
          ["os_gap", "距开源"],
        ]
          .map(
            ([k, lbl]) =>
              `<button class="bs-sort-btn ${sortKey === k ? "is-on" : ""}" data-bs-sort="${k}" type="button">${lbl}</button>`
          )
          .join("")}
      </div>`;

    const modeBtnsHtml = `
      <div class="bs-sort-group" role="group" aria-label="展示模式">
        <button class="bs-sort-btn ${boardMode === "matrix" ? "is-on" : ""}" data-bs-board-mode="matrix" type="button">方阵</button>
        <button class="bs-sort-btn ${boardMode === "list" ? "is-on" : ""}" data-bs-board-mode="list" type="button">列表</button>
      </div>`;

    let bodyHtml = "";
    if (!sortedBoard.length) {
      bodyHtml = `
        <div class="bs-empty-focus">
          <div class="bs-empty-focus-title">当前 Focus 集合为空</div>
          <div class="bs-empty-focus-sub mono">从全量 ${poolCounts.all} 场赛题中自由挑选，或一键恢复预设口径</div>
          <div class="bs-empty-focus-actions">
            <button class="bs-btn is-primary" type="button" data-open-focus="1">打开 Focus 选择器</button>
            <button class="bs-btn" type="button" data-focus-preset="board">恢复主榜 (${poolCounts.board})</button>
            <button class="bs-btn" type="button" data-focus-preset="all">查看全量 (${poolCounts.all})</button>
          </div>
        </div>`;
    } else if (boardMode === "list") {
      bodyHtml = `
        <div class="plate">
          <table class="sb-table">
            <thead>
              <tr>
                <th>赛题</th>
                <th class="sb-prize-th">奖牌 / 奖金</th>
                <th class="num">我的公榜</th>
                <th class="num">开源最高</th>
                <th class="num sb-medal-th">金 / 银 / 铜线</th>
                <th class="num">公榜最高</th>
                <th class="num sb-lat-th">平均出分</th>
              </tr>
            </thead>
            <tbody>${renderStandingsRows(sortedBoard, summaries, uiState.openSummarySlugs, nowEpoch, focusSet, true)}</tbody>
          </table>
        </div>`;
    } else {
      const cols =
        typeof window !== "undefined"
          ? window.innerWidth <= 560
            ? 1
            : window.innerWidth <= 960
              ? 2
              : 3
          : 3;
      const openSlugs = uiState.openSummarySlugs instanceof Set ? uiState.openSummarySlugs : new Set();
      const parts = [];
      let rowOpenItems = [];
      sortedBoard.forEach((s, idx) => {
        const isOpen = openSlugs.has(s.competition);
        const inFocus = focusSet.has(s.competition);
        const delta = bsCellDeltaInfo(s, harvestByComp);
        const subLine = bsCellSubLine(s, harvestByComp, nowEpoch);
        const sparkHtml = bsRenderCellSpark(s.competition, s, standingsHistory);
        const poolItem = focusPool && focusPool.bySlug ? focusPool.bySlug.get(s.competition) : null;
        const srcMicro =
          poolItem && !poolItem.isBoard
            ? `<span class="bs-tag-dim">${escapeHtml(poolItem.isCurated ? "精选" : "egguo")}</span>`
            : "";
        const microTag =
          s.active_count > 0
            ? `<span class="bs-tag-dim">${s.active_count}跑</span>`
            : srcMicro;
        const latShort = fmtScoreLatency(s.score_latency);
        const latTip = formatScoreLatencyTooltip(s.score_latency);
        const latBadgeHtml = latShort
          ? `<span class="bs-lat-badge mono" title="${escapeHtml(latTip)}">出分 ${escapeHtml(latShort)}</span>`
          : s.group === "board"
            ? `<span class="bs-lat-badge is-empty mono" title="暂无本地提交计时样本">出分 —</span>`
            : "";

        const rewardCompact = fmtRewardCompact(s.reward, s.prize_usd);
        const prizeTip = formatAwardRewardTooltip(s);

        parts.push(`
          <div class="bs-cell ${isOpen ? "is-open" : ""}" data-flip-key="${escapeHtml(s.competition)}" data-toggle-summary="${escapeHtml(s.competition)}" role="button" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}" title="${escapeHtml(`${s.title || s.competition} | ${prizeTip} · 点击展开方案与详情`)}">
            <div class="bs-top">
              <span class="bs-name-wrap">
                <button class="bs-star-btn ${inFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(s.competition)}" title="${inFocus ? "移出当前 Focus" : "加入当前 Focus"}" aria-label="${inFocus ? "移出 Focus" : "加入 Focus"}">${inFocus ? "★" : "☆"}</button>
                <span class="bs-name">${escapeHtml(shortComp(s.competition))}</span>
                ${microTag}
              </span>
              <span class="bs-delta ${delta.muted ? "is-muted" : ""}">${escapeHtml(delta.text)}</span>
            </div>
            <div class="bs-prize-row mono" title="${escapeHtml(prizeTip)}">
              ${renderAwardBadge(s.awards_points)}
              <span class="sb-reward-val ${rewardCompact ? "" : "is-empty"}">${escapeHtml(rewardCompact || "—")}</span>
            </div>
            <div class="bs-num-row">
              <div class="bs-num">${escapeHtml(fmtCompactScore(s.my_public))}</div>
              ${latBadgeHtml}
            </div>
            <div class="bs-foot">
              <span class="bs-sub">${escapeHtml(subLine)}</span>
              ${sparkHtml}
            </div>
          </div>`);

        if (isOpen) rowOpenItems.push(s);
        const isRowEnd = (idx + 1) % cols === 0 || idx === sortedBoard.length - 1;
        if (isRowEnd && rowOpenItems.length) {
          for (const item of rowOpenItems) {
            parts.push(
              bsRenderCellDrawer(
                item,
                harvestByComp,
                summaries,
                nowEpoch,
                focusSet.has(item.competition),
                submitEnabled
              )
            );
          }
          rowOpenItems = [];
        }
      });
      bodyHtml = `<div class="bs-grid">${parts.join("")}</div>`;
    }

    mainBoardHtml = `
      <section id="standings-board-section" class="bs-board-sec">
        <div class="bs-board-bar">
          <div class="bs-board-bar-left">
            ${groupTabsHtml}
            <span class="bs-sync-note mono">${escapeHtml(syncText)} · 点格看详情</span>
          </div>
          <div class="bs-board-bar-right">
            ${sortBtnsHtml}
            ${modeBtnsHtml}
          </div>
        </div>
        ${bodyHtml}
      </section>`;
  }

  // Retain full egguo 34-competition tracker drawer with quick focus toggles
  const egguoHtml = egguoOther.length
    ? renderStandingsBoard(egguoOther, [], syncStatus, summaries, null, uiState, nowEpoch, {
        ...activeFocus,
        standings: [],
        egguoOnly: true,
      })
    : "";

  return `${mainBoardHtml}${egguoHtml}`;
}

export function renderOverview(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at;
  const summary = data.summary || {};
  const alerts = data.alerts || [];
  const runs = data.runs || [];
  const benchmarks = data.benchmarks || {};
  const standings = data.standings || [];
  const standingsHistory = data.standings_history || [];
  const curatedGroups = data.curated_groups || [];
  const benchmarkSync = data.benchmark_sync || null;
  const summaries = data.summaries || {};
  const summaryStatus = data.summary_status || null;
  const activeRuns = runs.filter((r) => ACTIVE_SET.has(r.effective_status)).sort(stableActiveSort);
  const gpuMachines = data.gpu_machines || [];
  const gpuWaiters = data.gpu_waiters || [];
  const gpuLeases = data.gpu_leases || null;
  const gen2Runs = Array.isArray(data.gen2_runs) ? data.gen2_runs : [];
  const deliveryGuard = data.delivery_guard || null;
  const linesData = data.lines || {};
  const darvinData = linesData.darvin || null;
  const rsiResearchData = linesData.rsi_research || null;
  const activeLine = uiState.activeLine || "all";
  const focusPool = handlers.focusPool || null;
  const activeFocus = handlers.activeFocus || null;
  const curTheme = document.documentElement.getAttribute("data-theme") || "lonelypixel";
  const isBasement = curTheme === "basement";
  const isLouie = curTheme === "louielouie";
  const isLonelyPixel = curTheme === "lonelypixel";
  const isArch = isBasement || isLouie || isLonelyPixel;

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
                  ${experimentLink(r,r.is_mlebench ? "bench" : "kaggle")}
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

  let nextHtml = "";
  const gen2ActiveCnt = gen2Runs.filter((r) => r.effective_status === "running").length;
  const darvinBoards = (darvinData && darvinData.boards) || [];
  const darvinScoredCnt = darvinBoards.filter((b) => typeof b.best_score === "number" || (b.online_best && typeof b.online_best.score === "number")).length;
  const rsiCampaigns = (rsiResearchData && rsiResearchData.campaigns) || [];

  const threeLineStripHtml =
    activeLine === "all"
      ? `
        <div class="lines-strip mono">
          <button class="line-chip-cell" type="button" data-switch-line="kaggle">
            <span class="line-chip-lbl">Kaggle 线</span>
            <span class="line-chip-val">${activeFocus ? activeFocus.items.length : 13} 场 Focus</span>
          </button>
          <button class="line-chip-cell" type="button" data-switch-line="darvin">
            <span class="line-chip-lbl">Darvin 线</span>
            <span class="line-chip-val">${darvinBoards.length} 榜 · ${darvinScoredCnt} 已出分</span>
          </button>
          <button class="line-chip-cell" type="button" data-switch-line="research">
            <span class="line-chip-lbl">RSI 研究线</span>
            <span class="line-chip-val">${rsiCampaigns.length} 战役 · disk4</span>
          </button>
          <button class="line-chip-cell" type="button" data-bs-pane="gpu">
            <span class="line-chip-lbl">Ouroboros / H100</span>
            <span class="line-chip-val">${gen2ActiveCnt} 跑 · ${(gpuLeases && gpuLeases.active_count) || 0} 租约</span>
          </button>
        </div>`
      : "";

  if (isArch) {
    const totalGpus = gpuMachines.reduce((acc, m) => acc + (m.gpu_total || 0), 0);
    const activePane = uiState.bsOverviewPane === "gpu" ? "gpu" : "board";
    const bsActiveHtml = activeRuns.length
      ? `
        <section class="bs-active-strip">
          <div class="bs-active-head">
            <span class="bs-active-title">
              <span class="live-dot ${isLouie ? "" : "pulsing"}" style="width:6px;height:6px;"></span>
              <span>${uiState.activeView === "flat" ? "运行中实验" : "活跃赛题"}</span>
              <span class="t-dim mono">${uiState.activeView === "flat" ? activeRuns.length : `${groups.length} 赛题 · ${activeRuns.length} 路`}</span>
            </span>
            <div class="segmented" role="group" aria-label="视图切换">
              <button class="seg-btn ${uiState.activeView !== "flat" ? "active" : ""}" data-active-view="grouped" type="button">赛题</button>
              <button class="seg-btn ${uiState.activeView === "flat" ? "active" : ""}" data-active-view="flat" type="button">明细</button>
            </div>
          </div>
          ${activeBodyHtml}
        </section>`
      : "";

    let heroHtml = "";
    let paneBodyHtml = "";

    if (activePane === "gpu") {
      heroHtml = bsRenderHero(summary, activeRuns, groups, gpuMachines, activeFocus, data.harvest_queue, uiState, deliveryGuard, gpuLeases, isLouie || isLonelyPixel);
      paneBodyHtml = bsRenderGpuPane(gpuMachines, gpuWaiters, gpuLeases, uiState, nowEpoch);
    } else if (activeLine === "darvin") {
      heroHtml = `
        <section class="bs-hero">
          <h1 class="bs-h1">
            <span class="bs-reveal-line"><span>Darvin ${darvinBoards.length} 榜分账。</span></span>
            <span class="bs-reveal-line"><span><span class="bs-accent">${darvinScoredCnt} 榜已出线上分</span> · ${(darvinData && darvinData.disk4_evidence ? darvinData.disk4_evidence.length : 0)} 份 disk4 证据。</span></span>
          </h1>
          <div class="bs-lead-row">
            <p class="bs-lead">SQLite 只读账本（mode=ro）+ MANIFEST.yaml 实时汇聚，零锁写干扰在跑任务。</p>
            <button class="bs-lead-link" type="button" data-switch-line="all">返回三线全览 →</button>
          </div>
        </section>`;
      paneBodyHtml = renderDarvinLineView(darvinData, (darvinData && darvinData.gen2_runs) || [], uiState, nowEpoch);
    } else if (activeLine === "research") {
      const fw = rsiResearchData && rsiResearchData.firewall;
      heroHtml = `
        <section class="bs-hero">
          <h1 class="bs-h1">
            <span class="bs-reveal-line"><span>RSI 研究线 · ${rsiCampaigns.length} 战役。</span></span>
            <span class="bs-reveal-line"><span><span class="bs-accent">${gen2ActiveCnt} 路 Ouroboros 在跑</span>${fw ? ` · 周花费 $${Number(fw.weekly_spend_usd || 0).toFixed(2)}/$${Number(fw.weekly_budget_usd || 25).toFixed(0)}` : ""}。</span></span>
          </h1>
          <div class="bs-lead-row">
            <p class="bs-lead">直连 /mnt/zt/disk4/rsi-research 报告、冻结基线与全量 Bench 总台账。</p>
            <button class="bs-lead-link" type="button" data-switch-line="all">返回三线全览 →</button>
          </div>
        </section>`;
      paneBodyHtml = renderRsiResearchLineView(rsiResearchData, gen2Runs, nowEpoch, uiState);
    } else {
      heroHtml = bsRenderHero(summary, activeRuns, groups, gpuMachines, activeFocus, data.harvest_queue, uiState, deliveryGuard, gpuLeases, isLouie || isLonelyPixel);
      paneBodyHtml = `
        ${threeLineStripHtml}
        ${renderGen2RunsSection(gen2Runs, nowEpoch, {
          title: "Ouroboros / Pi 1.8.0 实跑直显",
          maxItems: 6,
          collapseFinished: true,
          finishedOpen: Boolean(uiState.gen2FinishedOpen),
          uiState,
        })}
        ${renderDeliveryGuardStrip(deliveryGuard, "compact")}
        ${bsRenderHarvest(data.harvest_queue, data.harvest_jobs, Boolean(data.harvest_submit_enabled), uiState, nowEpoch, activeFocus)}
        ${bsRenderStandingsSection(
          standings,
          curatedGroups,
          standingsHistory,
          data.harvest_queue,
          Boolean(data.harvest_submit_enabled),
          benchmarkSync,
          summaries,
          uiState,
          nowEpoch,
          focusPool,
          activeFocus
        )}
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
        </section>`;
    }

    const pillHtml = `
      <div class="bs-pill" role="group" aria-label="总览视图切换">
        <button class="${activePane === "board" ? "is-on" : ""}" data-bs-pane="board" type="button">榜单</button>
        <button class="${activePane === "gpu" ? "is-on" : ""}" data-bs-pane="gpu" type="button">${totalGpus > 0 ? `${totalGpus} 卡算力` : "算力"}</button>
      </div>`;

    nextHtml = `
      ${heroHtml}
      ${alertHtml}
      ${activeLine === "all" || activeLine === "kaggle" ? bsActiveHtml : ""}
      ${paneBodyHtml}
      ${pillHtml}
      ${renderHarvestModal(uiState.harvestModal, standings)}`;
  } else {
    if (activeLine === "darvin") {
      nextHtml = `${renderDarvinLineView(darvinData, (darvinData && darvinData.gen2_runs) || [], uiState, nowEpoch)}`;
    } else if (activeLine === "research") {
      nextHtml = `${renderRsiResearchLineView(rsiResearchData, gen2Runs, nowEpoch, uiState)}`;
    } else {
      nextHtml = `
        ${renderHeroDeck(summary, activeRuns, gpuMachines, standings, curatedGroups, gpuWaiters, nowEpoch, activeFocus)}
        ${threeLineStripHtml}
        ${renderGen2RunsSection(gen2Runs, nowEpoch, {
          title: "Ouroboros / Pi 1.8.0 实跑直显",
          maxItems: 6,
          collapseFinished: true,
          finishedOpen: Boolean(uiState.gen2FinishedOpen),
          uiState,
        })}
        ${renderDeliveryGuardStrip(deliveryGuard, "compact")}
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

        ${renderHarvestSection(data.harvest_queue, data.harvest_jobs, Boolean(data.harvest_submit_enabled), uiState, nowEpoch, activeFocus)}
        ${renderStandingsBoard(standings, curatedGroups, benchmarkSync, summaries, summaryStatus, uiState, nowEpoch, activeFocus)}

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
    }
  }

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-run-id]").forEach((el) => {
    el.addEventListener("click", (event) => {
      if (event.target.closest(".xp-link")) return;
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

  container.querySelectorAll("[data-bs-pane]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (handlers.setBsOverviewPane) handlers.setBsOverviewPane(btn.getAttribute("data-bs-pane"));
    });
  });

  container.querySelectorAll("[data-bs-board-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (handlers.setBsBoardMode) handlers.setBsBoardMode(btn.getAttribute("data-bs-board-mode"));
    });
  });

  container.querySelectorAll("[data-bs-sort]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (handlers.setBsBoardSort) handlers.setBsBoardSort(btn.getAttribute("data-bs-sort"));
    });
  });

  container.querySelectorAll("[data-bs-gpu-host]").forEach((el) => {
    const activate = () => {
      const host = el.getAttribute("data-bs-gpu-host");
      if (host && handlers.toggleBsGpuHost) handlers.toggleBsGpuHost(host);
    };
    el.addEventListener("click", activate);
    if (el.tagName !== "BUTTON") {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    }
  });

  container.querySelectorAll("[data-toggle-focus]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const slug = btn.getAttribute("data-toggle-focus");
      if (slug && handlers.toggleFocusSlug) handlers.toggleFocusSlug(slug);
    });
  });

  container.querySelectorAll("[data-focus-preset]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const pid = btn.getAttribute("data-focus-preset");
      if (pid && handlers.selectFocusPreset) handlers.selectFocusPreset(pid);
    });
  });

  container.querySelectorAll("[data-focus-saved]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const sid = btn.getAttribute("data-focus-saved");
      if (sid && handlers.selectFocusSaved) handlers.selectFocusSaved(sid);
    });
  });

  container.querySelectorAll("[data-open-focus]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (handlers.openFocusDrawer) handlers.openFocusDrawer();
    });
  });

  container.querySelector("#btn-toggle-harvest-outside")?.addEventListener("click", () => {
    if (handlers.toggleHarvestOutside) handlers.toggleHarvestOutside();
  });

  container.querySelector("#btn-toggle-harvest-recent")?.addEventListener("click", () => {
    if (handlers.toggleHarvestRecent) handlers.toggleHarvestRecent();
  });

  container.querySelector("#btn-toggle-gen2-finished")?.addEventListener("click", () => {
    if (handlers.toggleGen2Finished) handlers.toggleGen2Finished();
  });

  container.querySelectorAll("[data-open-gen2-notes]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = btn.getAttribute("data-open-gen2-notes");
      if (rid && handlers.openGen2Notes) handlers.openGen2Notes(rid);
    });
  });

  container.querySelectorAll("[data-open-gen2-bundle]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = btn.getAttribute("data-open-gen2-bundle");
      if (rid && handlers.openGen2Bundle) handlers.openGen2Bundle(rid);
    });
  });

  container.querySelectorAll("[data-gen2-ai-toggle]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = btn.getAttribute("data-gen2-ai-toggle");
      if (rid && handlers.toggleGen2RunAiSummary) handlers.toggleGen2RunAiSummary(rid);
    });
  });

  container.querySelectorAll("[data-run-ai-generate]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = btn.getAttribute("data-run-ai-generate");
      if (rid && handlers.generateRunAiSummary) handlers.generateRunAiSummary(rid, false);
    });
  });

  container.querySelectorAll("[data-run-ai-refresh]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = btn.getAttribute("data-run-ai-refresh");
      if (rid && handlers.generateRunAiSummary) handlers.generateRunAiSummary(rid, true);
    });
  });

  container.querySelectorAll("[data-overview-running-ai]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const mode = btn.getAttribute("data-overview-running-ai");
      if (handlers.generateOverviewRunningAiSummary) {
        handlers.generateOverviewRunningAiSummary(mode === "refresh");
      }
    });
  });

  container.querySelectorAll("[data-overview-running-ai-toggle]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (handlers.toggleOverviewRunningAiSummary) handlers.toggleOverviewRunningAiSummary();
    });
  });

  container.querySelectorAll("[data-launcher-action]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!handlers.openLauncherAction) return;
      handlers.openLauncherAction({
        action: btn.getAttribute("data-launcher-action") || "fresh",
        runId: btn.getAttribute("data-launcher-run") || "",
        line: btn.getAttribute("data-launcher-line") || "",
        competition: btn.getAttribute("data-launcher-comp") || "",
      });
    });
  });

  container.querySelectorAll("[data-switch-line]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const line = btn.getAttribute("data-switch-line");
      if (line && handlers.setActiveLine) handlers.setActiveLine(line);
    });
  });

  container.querySelectorAll("[data-darvin-toggle]").forEach((el) => {
    const activate = () => {
      const slug = el.getAttribute("data-darvin-toggle");
      if (slug && handlers.toggleDarvinSlug) handlers.toggleDarvinSlug(slug);
    };
    el.addEventListener("click", activate);
    if (el.tagName !== "BUTTON") {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    }
  });
}

function findStandingForSlug(data, handlers, slug) {
  if (!slug) return null;
  const pool = handlers && handlers.focusPool;
  const pooled = pool && pool.bySlug ? pool.bySlug.get(slug) : null;
  if (pooled && pooled.standing) return pooled.standing;
  const direct = ((data && data.standings) || []).find((x) => x && x.competition === slug);
  if (direct) return direct;
  for (const g of (data && data.curated_groups) || []) {
    for (const key of ["medal_items", "special_items", "items"]) {
      const found = (Array.isArray(g && g[key]) ? g[key] : []).find((x) => x && x.competition === slug);
      if (found) return found;
    }
  }
  return (data && data.benchmarks && data.benchmarks[slug]) || null;
}

function bindDrawerControls(rootEl, handlers) {
  if (!rootEl || !handlers) return;
  rootEl.querySelectorAll("[data-toggle-summary]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const s = btn.getAttribute("data-toggle-summary");
      if (s && handlers.toggleSummary) handlers.toggleSummary(s);
    });
  });
  rootEl.querySelectorAll("[data-open-comp]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const s = btn.getAttribute("data-open-comp");
      if (s && handlers.openCompetition) handlers.openCompetition(s);
    });
  });
  rootEl.querySelectorAll("[data-toggle-focus]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const s = btn.getAttribute("data-toggle-focus");
      if (s && handlers.toggleFocusSlug) handlers.toggleFocusSlug(s);
    });
  });
  rootEl.querySelectorAll("[data-refresh-summary]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const s = btn.getAttribute("data-refresh-summary");
      if (s && handlers.refreshSummary) handlers.refreshSummary(s);
    });
  });
  rootEl.querySelectorAll("[data-hv-submit]").forEach((btn) => {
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
  rootEl.querySelectorAll("[data-stop-prop]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
    });
  });
}

export function patchOverviewSummaryToggle(container, data, uiState, handlers, slug) {
  if (!container || !data || !uiState || !slug) return false;
  const openSet = uiState.openSummarySlugs instanceof Set ? uiState.openSummarySlugs : new Set();
  const isOpenNow = openSet.has(slug);
  const s = findStandingForSlug(data, handlers, slug);
  if (!s) return false;

  const summaries = data.summaries || {};
  const nowEpoch = data.generated_at;

  const grid = container.querySelector(".bs-grid");
  if (grid) {
    const children = Array.from(grid.children);
    const cells = children.filter((el) => el.classList && el.classList.contains("bs-cell"));
    const clickedCell = cells.find((el) => el.getAttribute("data-toggle-summary") === slug) || null;
    if (clickedCell) {
      const prevTop = clickedCell.getBoundingClientRect().top;

      for (const cell of cells) {
        const cellSlug = cell.getAttribute("data-toggle-summary");
        const active = Boolean(cellSlug && openSet.has(cellSlug));
        cell.classList.toggle("is-open", active);
        cell.setAttribute("aria-expanded", active ? "true" : "false");
      }

      const existingDrawers = children.filter((el) => el.classList && el.classList.contains("bs-cell-drawer"));
      const cols =
        typeof window !== "undefined"
          ? window.innerWidth <= 560
            ? 1
            : window.innerWidth <= 960
              ? 2
              : 3
          : 3;
      const idx = cells.indexOf(clickedCell);
      const rowEndIdx = Math.min(cells.length - 1, Math.floor(idx / cols) * cols + cols - 1);
      const rowEndCell = cells[rowEndIdx];

      const harvestByComp = new Map();
      for (const h of (data.harvest_queue && data.harvest_queue.confirmed) || []) {
        if (isUnsubmittedCandidate(h) && h.competition && !harvestByComp.has(h.competition)) {
          harvestByComp.set(h.competition, h);
        }
      }
      const focusSet = handlers && handlers.activeFocus && handlers.activeFocus.slugSet;
      const inFocus = Boolean(focusSet && focusSet.has(slug));
      const submitEnabled = Boolean(data.harvest_submit_enabled);

      if (!isOpenNow) {
        for (const d of existingDrawers) d.remove();
      } else {
        const tmp = document.createElement("div");
        tmp.innerHTML = bsRenderCellDrawer(s, harvestByComp, summaries, nowEpoch, inFocus, submitEnabled).trim();
        const nextDrawer = tmp.firstElementChild;
        if (!nextDrawer) return false;

        if (existingDrawers.length === 1 && rowEndCell.nextElementSibling === existingDrawers[0]) {
          existingDrawers[0].replaceWith(nextDrawer);
        } else {
          for (const d of existingDrawers) d.remove();
          rowEndCell.insertAdjacentElement("afterend", nextDrawer);
          const nextTop = clickedCell.getBoundingClientRect().top;
          if (Math.abs(nextTop - prevTop) > 1) {
            window.scrollBy(0, nextTop - prevTop);
          }
        }
        bindDrawerControls(nextDrawer, handlers);
      }

      container.__lastHtml = "";
      return true;
    }
  }

  const allRows = Array.from(container.querySelectorAll("tr.sb-row[data-toggle-summary]"));
  const clickedRow = allRows.find((el) => el.getAttribute("data-toggle-summary") === slug) || null;
  if (clickedRow) {
    const prevTop = clickedRow.getBoundingClientRect().top;

    for (const row of allRows) {
      const rSlug = row.getAttribute("data-toggle-summary");
      const active = Boolean(rSlug && openSet.has(rSlug));
      row.classList.toggle("is-open", active);
      row.setAttribute("aria-expanded", active ? "true" : "false");
      const chev = row.querySelector(".sb-chev");
      if (chev) {
        chev.classList.toggle("open", active);
        const svg = chev.querySelector("svg");
        if (svg) svg.style.transform = active ? "rotate(270deg)" : "rotate(90deg)";
      }
    }

    container.querySelectorAll("tr.sb-sum-row").forEach((el) => el.remove());

    if (isOpenNow) {
      const hasRuns = (s.total_runs || 0) > 0;
      const sumHtml = `<tr class="sb-sum-row" data-sum-slug="${escapeHtml(slug)}"><td colspan="6">${renderSummaryBody(slug, summaries[slug], hasRuns, nowEpoch, false)}</td></tr>`;
      clickedRow.insertAdjacentHTML("afterend", sumHtml);
      const insertedRow = clickedRow.nextElementSibling;
      if (insertedRow) bindDrawerControls(insertedRow, handlers);
    }

    const nextTop = clickedRow.getBoundingClientRect().top;
    if (Math.abs(nextTop - prevTop) > 1) {
      window.scrollBy(0, nextTop - prevTop);
    }
    container.__lastHtml = "";
    return true;
  }

  return false;
}

export function patchOverviewSummaryContent(container, data, slug, handlers) {
  if (!container || !data || !slug) return false;
  const s = findStandingForSlug(data, handlers, slug);
  const sumObj = (data.summaries || {})[slug] || null;
  const hasRuns = Boolean(s && (s.total_runs || 0) > 0);
  const bodyHtml = renderSummaryBody(slug, sumObj, hasRuns, data.generated_at, false);

  const drawer = Array.from(container.querySelectorAll(".bs-cell-drawer[data-bs-drawer-slug]")).find(
    (el) => el.getAttribute("data-bs-drawer-slug") === slug
  );
  if (drawer) {
    const card = drawer.querySelector(".sum-card");
    if (card) {
      const tmp = document.createElement("div");
      tmp.innerHTML = bodyHtml.trim();
      const nextCard = tmp.firstElementChild;
      if (nextCard) {
        card.replaceWith(nextCard);
        bindDrawerControls(nextCard, handlers);
        container.__lastHtml = "";
        return true;
      }
    }
  }

  const sumRow = Array.from(container.querySelectorAll("tr.sb-sum-row[data-sum-slug]")).find(
    (el) => el.getAttribute("data-sum-slug") === slug
  );
  if (sumRow && sumRow.firstElementChild) {
    sumRow.firstElementChild.innerHTML = bodyHtml;
    bindDrawerControls(sumRow.firstElementChild, handlers);
    container.__lastHtml = "";
    return true;
  }

  return false;
}
