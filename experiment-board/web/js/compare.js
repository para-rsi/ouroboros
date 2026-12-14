import { renderCompareCharts } from "./charts.js?v=20261213-336-337";
import { renderDeliveryGuardStrip } from "./gen2_ui.js?v=20261213-336-337";
import {
  compColor,
  compMonogram,
  computeMedalRanks,
  computeStandingsStats,
  escapeHtml,
  fmtCompactScore,
  fmtDuration,
  fmtEpoch,
  fmtRelativeAgo,
  fmtScore,
  fmtScoreLatency,
  formatMedalTooltip,
  formatScoreLatencyTooltip,
  getMedalTier,
  getRankPctInfo,
  hasMedalCutoffs,
  iconChevron,
  iconTrophy,
  isScoreAtLeast,
  isScoreStrictlyBetter,
  nextMedalTarget,
  renderDeadlineBadge,
  renderMedalCountChips,
  renderRankPctBadge,
  shortComp,
  shortVer,
  statusDot,
} from "./format.js?v=20261213-336-337";
import { renderSummaryBody } from "./overview.js?v=20261213-336-337";

export function renderCompare(container, data, uiState, handlers) {
  const comps = (data.competitions || []).slice().sort((a, b) => {
    const aAct = a.active_count > 0 ? 0 : 1;
    const bAct = b.active_count > 0 ? 0 : 1;
    if (aAct !== bAct) return aAct - bAct;
    if (a.active_count !== b.active_count) return b.active_count - a.active_count;
    if (a.active_count > 0) return String(a.competition).localeCompare(String(b.competition));
    const ta = a.latest_activity_epoch || 0;
    const tb = b.latest_activity_epoch || 0;
    if (ta !== tb) return tb - ta;
    return String(a.competition).localeCompare(String(b.competition));
  });
  const anyActive = comps.some((c) => c.active_count > 0);

  const cardsHtml = comps.length
    ? comps
        .map((comp, idx) => {
          const accent = compColor(comp.competition);
          const isOpen = uiState.openCompareComps
            ? uiState.openCompareComps.has(comp.competition)
            : anyActive
              ? comp.active_count > 0
              : idx === 0;
          const bestLocalId = comp.best_local && comp.best_local.run_id;
          const bestLocalStr = comp.best_local
            ? `${fmtScore(comp.best_local.score)}`
            : "—";
          const bestPubStr = comp.best_public
            ? `LB ${fmtScore(comp.best_public.score)}`
            : "";
          const bm = comp.benchmark || null;
          const bmMeta = bm
            ? [
                typeof bm.my_public === "number" ? `我的 ${fmtCompactScore(bm.my_public)}` : "",
                typeof bm.open_source_best === "number" ? `开源 ${fmtCompactScore(bm.open_source_best)}` : "",
                typeof bm.lb_top1 === "number" ? `榜首 ${fmtCompactScore(bm.lb_top1)}` : "",
              ]
                .filter(Boolean)
                .join(" · ")
            : "";

          const rows = isOpen
            ? (comp.runs || [])
                .map((r) => {
                  const isChamp = bestLocalId && r.run_id === bestLocalId;
                  const ver = [shortVer(r.p_version), r.u_enabled ? "U+" : ""].filter(Boolean).join(" · ");
                  const pub = typeof r.best_public_score === "number" ? fmtScore(r.best_public_score) : "—";
                  return `
                    <tr class="clickable ${isChamp ? "champ-row" : ""}" data-run-id="${escapeHtml(r.run_id)}">
                      <td>
                        <div style="display:flex;align-items:center;gap:7px;">
                          ${statusDot(r.effective_status)}
                          <div style="min-width:0;">
                            <div style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap;">
                              <strong>${escapeHtml(r.name)}</strong>
                              ${isChamp ? `<span style="color:var(--rb-ok);" title="本赛题本地最优">${iconTrophy()}</span>` : ""}
                            </div>
                            ${ver ? `<div class="mono t-dim" style="font-size:11px;">${escapeHtml(ver)}</div>` : ""}
                          </div>
                        </div>
                      </td>
                      <td class="mono t-sec col-hide-sm">${escapeHtml(fmtScore(r.baseline_score))}</td>
                      <td class="mono"><strong>${escapeHtml(fmtScore(r.best_local_score))}</strong></td>
                      <td class="mono" style="${pub !== "—" ? "color:var(--rb-pub);font-weight:700;" : "color:var(--rb-fg-3);"}">${escapeHtml(pub)}</td>
                      <td class="mono t-dim" style="font-size:11px;white-space:nowrap;">${escapeHtml(fmtDuration(r.elapsed_seconds))}<span class="col-hide-sm"> · ${escapeHtml(fmtEpoch(r.started_epoch, true))}</span></td>
                    </tr>`;
                })
                .join("")
            : "";

          const bodyHtml = isOpen
            ? `
              <div class="arena-body">
                <div class="compare-split">
                  <div>${renderCompareCharts(comp, accent)}</div>
                  <div class="arena-table table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>轮次</th>
                          <th class="col-hide-sm">基线</th>
                          <th>最优本地</th>
                          <th>LB</th>
                          <th>耗时</th>
                        </tr>
                      </thead>
                      <tbody>${rows}</tbody>
                    </table>
                  </div>
                </div>
              </div>`
            : "";

          return `
            <article class="plate arena-plate" style="--comp-c:${escapeHtml(accent)}">
              <button class="arena-head" type="button" data-toggle-arena="${escapeHtml(comp.competition)}" aria-expanded="${isOpen ? "true" : "false"}">
                <div class="ah-left">
                  <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                  <strong class="ah-name" title="${escapeHtml(comp.competition)}">${escapeHtml(shortComp(comp.competition))}</strong>
                  ${comp.active_count > 0 ? `<span class="health-tag ok">${escapeHtml(comp.active_count)} 在跑</span>` : ""}
                  ${bm ? renderRankPctBadge(bm.rank, bm.total_teams) : ""}
                  <span class="mono t-dim" style="font-size:11px;">${escapeHtml(comp.total_count)} 轮${bmMeta ? ` · ${escapeHtml(bmMeta)}` : ` · ${escapeHtml(comp.metric_name)} (${escapeHtml(comp.metric_mode)})`}</span>
                </div>
                <div class="ah-right">
                  <span class="delta-tag up mono" title="${escapeHtml(comp.best_local ? comp.best_local.name : "")}">${iconTrophy()} ${escapeHtml(bestLocalStr)}</span>
                  ${bestPubStr ? `<span class="pub-tag">${escapeHtml(bestPubStr)}</span>` : ""}
                  <span class="t-dim">${iconChevron(isOpen ? "up" : "down")}</span>
                </div>
              </button>
              ${bodyHtml}
            </article>`;
        })
        .join("")
    : `<div class="plate empty-box">当前时间窗内无实验记录</div>`;

  const nextHtml = `
    <div class="sec-head" style="margin-bottom:0;">
      <h1 class="sec-title"><span>同赛题多轮对比</span><span class="sec-count mono">${comps.length} 赛题</span></h1>
      <div class="segmented">
        ${["all", "30d", "7d"]
          .map(
            (w) =>
              `<button class="seg-btn ${uiState.compareWindow === w ? "active" : ""}" data-cmp-window="${w}" type="button">${w === "all" ? "全部" : w === "30d" ? "30天" : "7天"}</button>`
          )
          .join("")}
      </div>
    </div>
    ${cardsHtml}`;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-run-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const rid = el.getAttribute("data-run-id");
      if (rid) handlers.openRun(rid);
    });
  });

  container.querySelectorAll("[data-toggle-arena]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const slug = btn.getAttribute("data-toggle-arena");
      if (slug) handlers.toggleArena(slug, comps);
    });
  });

  container.querySelectorAll("[data-cmp-window]").forEach((btn) => {
    btn.addEventListener("click", () => handlers.setCompareWindow(btn.getAttribute("data-cmp-window")));
  });
}

/* ══════════════════════════════════════════════════════════════════════════
   战局视角 (#/strategy)：四象限星图 + 公榜追赶哑铃图 + 截榜算力节奏带
   严格遵守公榜口径独立原则（绝不混入本地 CV 对比）
   ══════════════════════════════════════════════════════════════════════════ */

function stIsNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function stParseDeadlineDays(dlStr, nowEpoch) {
  if (!dlStr) return null;
  const s = String(dlStr).trim();
  const iso = s.includes("T") ? (s.endsWith("Z") ? s : `${s}Z`) : `${s.replace(" ", "T")}${s.length === 16 ? ":00" : ""}Z`;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  return (ms / 1000 - nowEpoch) / 86400;
}

function stFmtDaysLeft(days) {
  if (!stIsNum(days)) return "未知";
  if (days <= 0) return "已截榜";
  if (days < 1) return `剩 ${Math.max(1, Math.round(days * 24))}h`;
  if (days < 10) return `剩 ${days.toFixed(1).replace(/\.0$/, "")} 天`;
  return `剩 ${Math.round(days)} 天`;
}

function stBuildStrategyItems(data, scope, nowEpoch, activeFocus = null, focusPool = null) {
  const standings = data.standings || [];
  const curatedGroups = Array.isArray(data.curated_groups) ? data.curated_groups : [];
  const runs = data.runs || [];
  const summaries = data.summaries || {};

  const runStats = new Map();
  for (const r of runs) {
    const slug = r.competition;
    if (!slug) continue;
    let cur = runStats.get(slug);
    if (!cur) {
      cur = { total: 0, active: 0, latestEpoch: 0 };
      runStats.set(slug, cur);
    }
    cur.total += 1;
    if (r.effective_status === "running" || r.effective_status === "closeout" || r.effective_status === "crashed") {
      cur.active += 1;
    }
    const ts = stIsNum(r.last_activity_epoch) ? r.last_activity_epoch : stIsNum(r.started_epoch) ? r.started_epoch : 0;
    if (ts > cur.latestEpoch) cur.latestEpoch = ts;
  }

  let targetStandings;
  const curatedMatch = curatedGroups.find((g) => g.id === scope) || null;
  if (scope === "focus" && activeFocus) {
    targetStandings = activeFocus.standings.slice();
  } else if (scope === "all" && focusPool) {
    targetStandings = focusPool.items.map((x) => x.standing);
  } else if (curatedMatch) {
    // Strictly keep formal medal competitions (awards_points=true) in Strategy medal/rank analytics
    targetStandings = (curatedMatch.medal_items || []).slice();
  } else {
    const includeEgguo = scope === "egguo";
    targetStandings = standings.filter((s) => {
      if (s.group === "board") return true;
      if (includeEgguo && s.group === "egguo_other" && s.has_numeric_lb && !s.ended) return true;
      return false;
    });
  }

  return targetStandings.map((s) => {
    const slug = s.competition;
    const dir = s.direction || "max";
    const daysLeft = stParseDeadlineDays(s.deadline, nowEpoch);
    const rankInfo = getRankPctInfo(s.rank, s.total_teams);
    const rs = runStats.get(slug) || { total: s.total_runs || 0, active: s.active_count || 0, latestEpoch: 0 };
    const totalRuns = Math.max(rs.total, s.total_runs || 0);
    const activeCount = Math.max(rs.active, s.active_count || 0);
    const idleDays = rs.latestEpoch > 0 ? Math.max(0, (nowEpoch - rs.latestEpoch) / 86400) : null;
    const beatOs = isScoreStrictlyBetter(s.my_public, s.open_source_best, dir);
    const behindOs = isScoreStrictlyBetter(s.open_source_best, s.my_public, dir);
    const inTop10 = isScoreAtLeast(s.my_public, s.lb_top10, dir);
    const isTop1 = isScoreAtLeast(s.my_public, s.lb_top1, dir) || s.rank === 1;

    // Normalized closeness to breakthrough (lower = closer to next target: OS if behind OS, else next medal/T10, else #1)
    let normGapToNext = 999;
    const useMedals = hasMedalCutoffs(s);
    const nextTgt = nextMedalTarget(s);
    const vals = (
      useMedals
        ? [s.my_public, s.open_source_best, s.lb_bronze, s.lb_silver, s.lb_gold, s.lb_top1]
        : [s.my_public, s.open_source_best, s.lb_top10, s.lb_top1]
    ).filter(stIsNum);
    if (vals.length >= 2 && stIsNum(s.my_public)) {
      const span = Math.max(...vals) - Math.min(...vals);
      const target = behindOs && stIsNum(s.open_source_best)
        ? s.open_source_best
        : nextTgt && !nextTgt.reachedAll && stIsNum(nextTgt.score)
          ? nextTgt.score
          : stIsNum(s.lb_top1)
            ? s.lb_top1
            : null;
      if (stIsNum(target) && span > 1e-12) {
        const rawGap = dir === "min" ? Math.max(0, s.my_public - target) : Math.max(0, target - s.my_public);
        normGapToNext = rawGap / span;
      } else if (isTop1) {
        normGapToNext = 0;
      }
    }

    return {
      slug,
      shortName: shortComp(slug),
      title: s.title || slug,
      group: s.group,
      accent: compColor(slug),
      dir,
      deadline: s.deadline || "",
      daysLeft,
      ended: Boolean(s.ended || (stIsNum(daysLeft) && daysLeft <= 0)),
      rank: s.rank,
      totalTeams: s.total_teams,
      rankInfo,
      rankPct: rankInfo ? rankInfo.pct : null,
      my: s.my_public,
      os: s.open_source_best,
      t10: s.lb_top10,
      t1: s.lb_top1,
      gold: s.lb_gold,
      silver: s.lb_silver,
      bronze: s.lb_bronze,
      goldRank: s.lb_gold_rank,
      silverRank: s.lb_silver_rank,
      bronzeRank: s.lb_bronze_rank,
      useMedals,
      nextTgt,
      standing: s,
      beatOs,
      behindOs,
      inTop10,
      isTop1,
      totalRuns,
      activeCount,
      idleDays,
      normGapToNext,
      sumObj: summaries[slug] || null,
    };
  });
}

function stPlaceLabels(nodes, bounds) {
  const boxes = nodes.map((n) => {
    const w = Math.max(30, n.label.length * 5.6 + 5);
    const h = 11.5;
    const preferLeft = n.cx > bounds.xMax - w - 14;
    const x = preferLeft ? n.cx - n.r - 4 - w : n.cx + n.r + 4;
    const y = n.cy - h / 2;
    return {
      node: n,
      x: Math.max(bounds.xMin, Math.min(bounds.xMax - w, x)),
      y: Math.max(bounds.yMin, Math.min(bounds.yMax - h, y)),
      w,
      h,
      preferLeft,
    };
  });

  for (let iter = 0; iter < 18; iter += 1) {
    // Repel label vs label
    for (let i = 0; i < boxes.length; i += 1) {
      for (let j = i + 1; j < boxes.length; j += 1) {
        const a = boxes[i];
        const b = boxes[j];
        const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        if (ox > -2 && oy > -2) {
          const pushY = (oy + 3) * 0.55;
          if (a.y <= b.y) {
            a.y -= pushY;
            b.y += pushY;
          } else {
            a.y += pushY;
            b.y -= pushY;
          }
          a.y = Math.max(bounds.yMin, Math.min(bounds.yMax - a.h, a.y));
          b.y = Math.max(bounds.yMin, Math.min(bounds.yMax - b.h, b.y));
        }
      }
    }
    // Repel label vs every dot circle
    for (let i = 0; i < boxes.length; i += 1) {
      const b = boxes[i];
      for (let k = 0; k < nodes.length; k += 1) {
        const d = nodes[k];
        if (d === b.node) continue;
        const padR = d.r + 3;
        const nearX = Math.max(b.x, Math.min(d.cx, b.x + b.w));
        const nearY = Math.max(b.y, Math.min(d.cy, b.y + b.h));
        if (Math.hypot(nearX - d.cx, nearY - d.cy) < padR) {
          const dirY = b.y + b.h / 2 >= d.cy ? 1 : -1;
          b.y = Math.max(bounds.yMin, Math.min(bounds.yMax - b.h, b.y + dirY * 5));
        }
      }
    }
  }
  return boxes;
}

function stRenderQuadrantSvg(items, selectedSlug) {
  const plotted = items.filter((c) => stIsNum(c.daysLeft) && c.daysLeft >= 0 && stIsNum(c.rankPct));
  const w = 440;
  const h = 266;
  const pad = { l: 34, r: 12, t: 18, b: 34 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  if (!plotted.length) {
    return `<div class="t-dim" style="padding:24px 0;text-align:center;">暂无含截榜日期与排名的公榜赛题</div>`;
  }

  const maxDays = Math.max(260, ...plotted.map((c) => c.daysLeft * 1.06));
  const logMax = Math.log1p(maxDays);
  const xFn = (days) => pad.l + (Math.log1p(Math.max(0, days)) / logMax) * iw;
  const yFn = (pct) => pad.t + (Math.max(0, Math.min(100, pct)) / 100) * ih;

  const x7 = xFn(7);
  const x21 = xFn(21);
  const y20 = yFn(20);

  const xTicks = [0, 7, 21, 60, 240].filter((d) => d <= maxDays + 5);
  const xGrid = xTicks
    .map((d) => {
      const x = xFn(d).toFixed(1);
      const isRef = d === 21;
      return `
        <line x1="${x}" y1="${pad.t}" x2="${x}" y2="${pad.t + ih}" stroke="${isRef ? "var(--rb-warn)" : "var(--rb-line)"}" stroke-width="${isRef ? "1.1" : "1"}" ${isRef ? 'stroke-dasharray="4 3" opacity="0.7"' : 'opacity="0.65"'} />
        <text x="${x}" y="${pad.t + ih + 13}" text-anchor="middle" fill="${isRef ? "var(--rb-warn)" : "var(--rb-fg-3)"}" font-size="8.8" class="mono">${d === 0 ? "截榜" : `${d}d`}</text>`;
    })
    .join("");

  const yTicks = [0, 20, 50, 80, 100];
  const yGrid = yTicks
    .map((p) => {
      const y = yFn(p).toFixed(1);
      const isRef = p === 20;
      return `
        <line x1="${pad.l}" y1="${y}" x2="${pad.l + iw}" y2="${y}" stroke="${isRef ? "var(--rb-ok)" : "var(--rb-line)"}" stroke-width="${isRef ? "1.1" : "1"}" ${isRef ? 'stroke-dasharray="4 3" opacity="0.65"' : 'opacity="0.65"'} />
        <text x="${pad.l - 5}" y="${(Number(y) + 3).toFixed(1)}" text-anchor="end" fill="${isRef ? "var(--rb-ok)" : "var(--rb-fg-3)"}" font-size="8.8" class="mono">${p}%</text>`;
    })
    .join("");

  const nodes = plotted.map((c) => {
    const cx = xFn(c.daysLeft);
    const cy = yFn(c.rankPct);
    const r = 4.4 + Math.min(5.0, Math.sqrt(Math.max(0, c.totalRuns)) * 1.15);
    const fill = c.beatOs || c.isTop1 ? "var(--rb-ok-bright)" : c.behindOs ? "var(--rb-warn-bright)" : "var(--rb-fg-3)";
    return {
      item: c,
      slug: c.slug,
      label: c.shortName,
      cx,
      cy,
      r,
      fill,
      selected: c.slug === selectedSlug,
    };
  });

  const boxes = stPlaceLabels(nodes, {
    xMin: pad.l + 4,
    xMax: pad.l + iw - 2,
    yMin: pad.t + 2,
    yMax: pad.t + ih - 2,
  });

  const labelSvg = boxes
    .map((b) => {
      const n = b.node;
      const midX = b.x + b.w / 2;
      const midY = b.y + b.h / 2;
      const dist = Math.hypot(midX - n.cx, midY - n.cy);
      const leader =
        dist > n.r + 16
          ? `<line x1="${n.cx.toFixed(1)}" y1="${n.cy.toFixed(1)}" x2="${(b.preferLeft ? b.x + b.w : b.x).toFixed(1)}" y2="${midY.toFixed(1)}" stroke="var(--rb-fg-3)" stroke-width="0.7" opacity="0.45" />`
          : "";
      const txtX = b.preferLeft ? b.x + b.w : b.x;
      const anchor = b.preferLeft ? "end" : "start";
      return `
        ${leader}
        <text x="${txtX.toFixed(1)}" y="${(b.y + 8.5).toFixed(1)}" text-anchor="${anchor}" fill="${n.selected ? "var(--rb-fg)" : "var(--rb-fg-2)"}" font-size="${n.selected ? "9.8" : "9"}" font-weight="${n.selected ? "700" : "500"}" class="st-svg-lbl mono" data-select-strategy="${escapeHtml(n.slug)}">${escapeHtml(n.label)}</text>`;
    })
    .join("");

  const dotsSvg = nodes
    .map((n) => {
      const c = n.item;
      const tip = `${c.shortName} | #${c.rank}/${c.totalTeams} (${c.rankInfo.label}) | ${stFmtDaysLeft(c.daysLeft)} | 本机 ${c.totalRuns} 轮`;
      const activeHalo =
        c.activeCount > 0
          ? `<circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="${(n.r + 4.5).toFixed(1)}" fill="none" stroke="var(--rb-ok-bright)" stroke-width="1.4" class="st-pulse-ring" />`
          : "";
      const selRing = n.selected
        ? `<circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="${(n.r + 3.4).toFixed(1)}" fill="none" stroke="var(--rb-fg)" stroke-width="1.6" />`
        : "";
      return `
        <g class="st-node ${n.selected ? "is-selected" : ""}" data-select-strategy="${escapeHtml(n.slug)}" tabindex="0" role="button" aria-label="${escapeHtml(tip)}">
          <title>${escapeHtml(tip)}</title>
          ${activeHalo}
          ${selRing}
          <circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="${n.r.toFixed(1)}" fill="${n.fill}" fill-opacity="${n.selected ? "1" : "0.86"}" stroke="var(--rb-card-solid)" stroke-width="1.5" />
          ${c.totalRuns === 0 ? `<circle cx="${n.cx.toFixed(1)}" cy="${n.cy.toFixed(1)}" r="1.7" fill="var(--rb-card-solid)" />` : ""}
        </g>`;
    })
    .join("");

  return `
    <svg class="st-quad-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="战局四象限星图">
      <rect x="${pad.l}" y="${pad.t}" width="${Math.max(0, x7 - pad.l).toFixed(1)}" height="${ih}" fill="var(--rb-crit)" fill-opacity="0.065" />
      <text x="${((pad.l + x7) / 2).toFixed(1)}" y="${pad.t + 11}" text-anchor="middle" fill="var(--rb-crit)" font-size="8" opacity="0.8" class="mono">7天临门</text>
      ${xGrid}
      ${yGrid}
      <text x="${(x21 - 5).toFixed(1)}" y="${(y20 - 5).toFixed(1)}" text-anchor="end" fill="var(--rb-ok)" font-size="8.2" opacity="0.72">临门冲前十</text>
      <text x="${(pad.l + iw - 4).toFixed(1)}" y="${pad.t + 11}" text-anchor="end" fill="var(--rb-fg-3)" font-size="8.2" opacity="0.72">前20%稳进</text>
      <text x="${(pad.l + 5).toFixed(1)}" y="${(pad.t + ih - 6).toFixed(1)}" text-anchor="start" fill="var(--rb-warn)" font-size="8.2" opacity="0.82">截榜急追</text>
      <text x="${(pad.l + iw - 4).toFixed(1)}" y="${(pad.t + ih - 6).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="8.2" opacity="0.72">长线攻坚</text>
      <text x="${pad.l - 5}" y="${pad.t - 6}" text-anchor="end" fill="var(--rb-fg-3)" font-size="8" class="mono">排位</text>
      <text x="${(pad.l + iw / 2).toFixed(1)}" y="${h - 4}" text-anchor="middle" fill="var(--rb-fg-3)" font-size="8">距截榜剩余天数（对数刻度）→</text>
      ${labelSvg}
      ${dotsSvg}
    </svg>
    <div class="st-legend mono">
      <span><i class="st-dot ok"></i>已超开源</span>
      <span><i class="st-dot warn"></i>追赶开源</span>
      <span><i class="st-dot hollow"></i>本机0实验</span>
      <span><i class="st-dot ring"></i>GPU在跑</span>
      <span class="t-dim">点圆点切换简报</span>
    </div>`;
}

function stComputeDumbbellPositions(c) {
  const vals = (c.useMedals ? [c.my, c.os, c.bronze, c.silver, c.gold, c.t1] : [c.my, c.os, c.t10, c.t1]).filter(stIsNum);
  if (vals.length < 2) return null;
  const bestVal = c.dir === "min" ? Math.min(...vals) : Math.max(...vals);
  const dist = (v) => Math.max(0, c.dir === "min" ? v - bestVal : bestVal - v);
  const maxD = Math.max(...vals.map(dist));
  if (maxD <= 1e-12) {
    return {
      scaled: false,
      myPct: stIsNum(c.my) ? 95 : null,
      osPct: stIsNum(c.os) ? 95 : null,
      bronzePct: c.useMedals && stIsNum(c.bronze) ? 95 : null,
      silverPct: c.useMedals && stIsNum(c.silver) ? 95 : null,
      goldPct: c.useMedals && stIsNum(c.gold) ? 95 : null,
      t10Pct: !c.useMedals && stIsNum(c.t10) ? 95 : null,
      t1Pct: stIsNum(c.t1) ? 95 : null,
    };
  }
  const raw = (v) => Math.max(0, Math.min(1, 1 - dist(v) / maxD));
  const midRef = c.useMedals ? (stIsNum(c.gold) ? c.gold : c.silver) : c.t10;
  const midRaw = stIsNum(midRef) ? raw(midRef) : null;
  const scaled = midRaw !== null && midRaw > 0.001 && midRaw < 0.28;
  const toPct = (v) => {
    if (!stIsNum(v)) return null;
    const r = raw(v);
    const mapped = scaled ? Math.sqrt(r) : r;
    return 5 + mapped * 90;
  };
  return {
    scaled,
    myPct: toPct(c.my),
    osPct: toPct(c.os),
    bronzePct: c.useMedals ? toPct(c.bronze) : null,
    silverPct: c.useMedals ? toPct(c.silver) : null,
    goldPct: c.useMedals ? toPct(c.gold) : null,
    t10Pct: !c.useMedals ? toPct(c.t10) : null,
    t1Pct: toPct(c.t1),
  };
}

function stRenderDumbbellSection(items, selectedSlug, sortMode) {
  const scored = items.filter((c) => stIsNum(c.my) && (stIsNum(c.os) || stIsNum(c.t1) || stIsNum(c.t10) || c.useMedals));
  const sorted = scored.slice().sort((a, b) => {
    if (sortMode === "gap") {
      if (a.normGapToNext !== b.normGapToNext) return a.normGapToNext - b.normGapToNext;
    } else if (sortMode === "rank") {
      const pa = stIsNum(a.rankPct) ? a.rankPct : 999;
      const pb = stIsNum(b.rankPct) ? b.rankPct : 999;
      if (pa !== pb) return pa - pb;
    } else {
      const da = stIsNum(a.daysLeft) ? a.daysLeft : 9999;
      const db = stIsNum(b.daysLeft) ? b.daysLeft : 9999;
      if (da !== db) return da - db;
    }
    return a.shortName.localeCompare(b.shortName);
  });

  const rowsHtml = sorted
    .map((c) => {
      const pos = stComputeDumbbellPositions(c);
      if (!pos) return "";
      const cls = c.beatOs || c.isTop1 ? "ok" : c.behindOs ? "warn" : "mid";
      const isSel = c.slug === selectedSlug;
      const rankTxt = c.rank && c.totalTeams ? `#${c.rank}/${c.totalTeams}` : "";

      let gapLabel = "";
      const nextTgt = c.nextTgt;
      if (c.isTop1) {
        gapLabel = `<span class="gap-win">暂列 #1</span>`;
      } else if (c.beatOs && stIsNum(c.os)) {
        const nextBit =
          nextTgt && !nextTgt.reachedAll && stIsNum(nextTgt.score)
            ? `<span class="t-dim"> · 距${escapeHtml(nextTgt.shortLabel)} ${escapeHtml(fmtCompactScore(Math.abs(nextTgt.score - c.my)))}</span>`
            : "";
        gapLabel = `<span class="gap-win">超开源 ${escapeHtml(fmtCompactScore(Math.abs(c.my - c.os)))}</span>${nextBit}`;
      } else if (c.behindOs && stIsNum(c.os)) {
        gapLabel = `<span class="gap-chase">距开源差 ${escapeHtml(fmtCompactScore(Math.abs(c.os - c.my)))}</span>`;
      } else if (nextTgt && !nextTgt.reachedAll && stIsNum(nextTgt.score)) {
        gapLabel = `<span class="t-dim">距${escapeHtml(nextTgt.shortLabel)} ${escapeHtml(fmtCompactScore(Math.abs(nextTgt.score - c.my)))}</span>`;
      } else if (stIsNum(c.t1)) {
        gapLabel = `<span class="t-dim">距榜首 ${escapeHtml(fmtCompactScore(Math.abs(c.t1 - c.my)))}</span>`;
      }

      const tip = [
        `${c.shortName} (${c.dir === "min" ? "越低越好" : "越高越好"})`,
        stIsNum(c.my) ? `我 ${fmtScore(c.my)}` : "",
        stIsNum(c.os) ? `开源 ${fmtScore(c.os)}` : "",
        c.useMedals ? formatMedalTooltip(c.standing) : stIsNum(c.t10) ? `T10 ${fmtScore(c.t10)}` : "",
        stIsNum(c.t1) ? `#1 ${fmtScore(c.t1)}` : "",
        pos.scaled ? "刻度经 √ 压缩以便分辨近端差距" : "",
      ]
        .filter(Boolean)
        .join(" · ");

      const numsHtml = c.useMedals
        ? `
            <span>我 <b>${escapeHtml(fmtCompactScore(c.my))}</b></span>
            <span>OS ${escapeHtml(fmtCompactScore(c.os))}</span>
            <span class="m-txt bronze" title="铜牌线${c.bronzeRank ? ` (#${c.bronzeRank})` : ""}">铜 ${escapeHtml(fmtCompactScore(c.bronze))}</span>
            <span class="m-txt silver" title="银牌线${c.silverRank ? ` (#${c.silverRank})` : ""}">银 ${escapeHtml(fmtCompactScore(c.silver))}</span>
            <span class="m-txt gold" title="金牌线${c.goldRank ? ` (#${c.goldRank})` : ""}">金 ${escapeHtml(fmtCompactScore(c.gold))}</span>
            <span>#1 ${escapeHtml(fmtCompactScore(c.t1))}</span>`
        : `
            <span>我 <b>${escapeHtml(fmtCompactScore(c.my))}</b></span>
            <span>OS ${escapeHtml(fmtCompactScore(c.os))}</span>
            <span>T10 ${escapeHtml(fmtCompactScore(c.t10))}</span>
            <span>#1 ${escapeHtml(fmtCompactScore(c.t1))}</span>`;

      return `
        <div class="st-db-row ${isSel ? "is-selected" : ""}" data-select-strategy="${escapeHtml(c.slug)}" title="${escapeHtml(tip)}">
          <div class="st-db-top">
            <span class="st-db-name">
              <span class="comp-dot ${c.activeCount > 0 ? "is-live" : ""}" style="background:${escapeHtml(c.accent)}" aria-hidden="true"></span>
              <strong>${escapeHtml(c.shortName)}</strong>
              ${rankTxt ? `<span class="mono t-dim">${escapeHtml(rankTxt)}</span>` : ""}
              ${pos.scaled ? `<span class="st-micro-tag mono" title="榜首极值远大于中段，此行采用 √ 压缩刻度">√</span>` : ""}
            </span>
            <span class="st-db-gap mono">${gapLabel}</span>
          </div>
          <div class="st-db-track">
            <div class="st-db-rail"></div>
            ${pos.myPct !== null ? `<div class="st-db-fill ${cls}" style="width:${Math.max(0, pos.myPct - 5).toFixed(1)}%"></div>` : ""}
            ${pos.osPct !== null ? `<span class="st-mk os" style="left:${pos.osPct.toFixed(1)}%" title="开源最高 ${escapeHtml(fmtScore(c.os))}"></span>` : ""}
            ${pos.bronzePct !== null ? `<span class="st-mk bronze" style="left:${pos.bronzePct.toFixed(1)}%" title="铜牌线${c.bronzeRank ? ` (#${c.bronzeRank})` : ""} ${escapeHtml(fmtScore(c.bronze))}"></span>` : ""}
            ${pos.silverPct !== null ? `<span class="st-mk silver" style="left:${pos.silverPct.toFixed(1)}%" title="银牌线${c.silverRank ? ` (#${c.silverRank})` : ""} ${escapeHtml(fmtScore(c.silver))}"></span>` : ""}
            ${pos.goldPct !== null ? `<span class="st-mk gold" style="left:${pos.goldPct.toFixed(1)}%" title="金牌线${c.goldRank ? ` (#${c.goldRank})` : ""} ${escapeHtml(fmtScore(c.gold))}"></span>` : ""}
            ${pos.t10Pct !== null ? `<span class="st-mk t10" style="left:${pos.t10Pct.toFixed(1)}%" title="Top 10 ${escapeHtml(fmtScore(c.t10))}"></span>` : ""}
            ${pos.t1Pct !== null ? `<span class="st-mk t1" style="left:${pos.t1Pct.toFixed(1)}%" title="公榜 #1 ${escapeHtml(fmtScore(c.t1))}"></span>` : ""}
            ${pos.myPct !== null ? `<span class="st-mk my ${cls}" style="left:${pos.myPct.toFixed(1)}%" title="我的公榜 ${escapeHtml(fmtScore(c.my))}"></span>` : ""}
          </div>
          <div class="st-db-nums mono">${numsHtml}</div>
        </div>`;
    })
    .join("");

  return `
    <section class="sec-block st-sec">
      <div class="sec-head st-sec-head">
        <h2 class="sec-title">
          <span>公榜追赶哑铃</span>
          <span class="sec-count mono">纯公榜同轴 · 右=#1</span>
        </h2>
        <div class="segmented" role="group" aria-label="哑铃排序">
          ${[
            ["urgency", "紧迫"],
            ["gap", "近突破"],
            ["rank", "排名"],
          ]
            .map(
              ([val, lbl]) =>
                `<button class="seg-btn ${sortMode === val ? "active" : ""}" data-strategy-sort="${val}" type="button">${lbl}</button>`
            )
            .join("")}
        </div>
      </div>
      <div class="plate st-db-plate">
        <div class="st-legend st-db-legend mono">
          <span><i class="st-mk-ico my"></i>我</span>
          <span><i class="st-mk-ico os"></i>OS 开源</span>
          <span><i class="st-mk-ico bronze"></i>铜</span>
          <span><i class="st-mk-ico silver"></i>银</span>
          <span><i class="st-mk-ico gold"></i>金</span>
          <span><i class="st-mk-ico t1"></i>#1 榜首</span>
        </div>
        <div class="st-db-list">${rowsHtml || '<div class="empty-box">暂无可对比公榜成绩</div>'}</div>
      </div>
    </section>`;
}

function stRenderPaceSection(items, selectedSlug) {
  const sorted = items
    .filter((c) => stIsNum(c.daysLeft))
    .slice()
    .sort((a, b) => a.daysLeft - b.daysLeft);

  const maxLog = Math.log1p(Math.max(250, ...sorted.map((c) => Math.max(0, c.daysLeft))));

  const rowsHtml = sorted
    .map((c) => {
      const isSel = c.slug === selectedSlug;
      const urgency = c.daysLeft <= 7 ? "crit" : c.daysLeft <= 21 ? "warn" : "calm";
      const fillPct = c.daysLeft <= 0 ? 100 : Math.max(8, Math.min(100, (1 - Math.log1p(c.daysLeft) / maxLog) * 100));
      const dlShort = c.deadline ? String(c.deadline).slice(5, 10) : "—";

      let momHtml = "";
      if (c.activeCount > 0) {
        momHtml = `<span class="st-mom ok mono"><i class="live-mini-dot"></i>${c.activeCount}路在跑</span>`;
      } else if (c.totalRuns === 0) {
        momHtml = `<span class="st-mom ${c.daysLeft <= 21 ? "crit" : "dim"} mono">0 实验</span>`;
      } else if (stIsNum(c.idleDays)) {
        if (c.idleDays < 1) {
          momHtml = `<span class="st-mom active-recent mono">近${Math.max(1, Math.round(c.idleDays * 24))}h · ${c.totalRuns}轮</span>`;
        } else {
          const idleN = Math.floor(c.idleDays);
          const warnIdle = c.daysLeft <= 21 && idleN >= 2;
          momHtml = `<span class="st-mom ${warnIdle ? "warn" : "dim"} mono">停${idleN}天 · ${c.totalRuns}轮</span>`;
        }
      } else {
        momHtml = `<span class="st-mom dim mono">${c.totalRuns}轮</span>`;
      }

      return `
        <div class="st-pace-row ${isSel ? "is-selected" : ""}" data-select-strategy="${escapeHtml(c.slug)}">
          <div class="st-pace-left">
            <span class="comp-dot ${c.activeCount > 0 ? "is-live" : ""}" style="background:${escapeHtml(c.accent)}" aria-hidden="true"></span>
            <span class="st-pace-name">${escapeHtml(c.shortName)}</span>
            <span class="st-pace-dl mono ${urgency}">${escapeHtml(stFmtDaysLeft(c.daysLeft))}</span>
          </div>
          <div class="st-pace-mid" title="截榜日期 ${escapeHtml(c.deadline)} UTC">
            <div class="st-pace-bar"><i class="st-pace-fill ${urgency}" style="width:${fillPct.toFixed(1)}%"></i></div>
            <span class="st-pace-date mono t-dim">${escapeHtml(dlShort)}</span>
          </div>
          <div class="st-pace-right">${momHtml}</div>
        </div>`;
    })
    .join("");

  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>截榜倒计时 × 算力节奏</span>
          <span class="sec-count mono">越靠前越紧急 · 核对是否停摆</span>
        </h2>
      </div>
      <div class="plate st-pace-plate">${rowsHtml || '<div class="empty-box">暂无截榜日程</div>'}</div>
    </section>`;
}

function stRenderTrendSection(history, allowedSlugSet, includeAll, titleText = "主榜均分与奖牌演进") {
  const hist = Array.isArray(history) ? history : [];
  const points = [];
  for (const snap of hist) {
    if (!snap || !snap.date || !snap.comps) continue;
    let gold = 0;
    let silver = 0;
    let bronze = 0;
    const pcts = [];
    for (const [slug, rec] of Object.entries(snap.comps)) {
      if (!rec) continue;
      if (allowedSlugSet) {
        if (!allowedSlugSet.has(slug)) continue;
      } else {
        const grp = rec.group || "board";
        if (!includeAll && grp !== "board") continue;
      }
      if (typeof rec.rank !== "number" || typeof rec.total_teams !== "number" || rec.rank <= 0 || rec.total_teams <= 0) {
        continue;
      }
      const pct = Math.min(100, Math.max(0.01, (rec.rank / rec.total_teams) * 100));
      pcts.push(pct);
      const tier = getMedalTier(rec.rank, rec.total_teams);
      if (tier === "gold") gold += 1;
      else if (tier === "silver") silver += 1;
      else if (tier === "bronze") bronze += 1;
    }
    if (!pcts.length) continue;
    const avgPct = pcts.reduce((a, b) => a + b, 0) / pcts.length;
    points.push({
      date: snap.date,
      n: pcts.length,
      avgPct,
      avgScore100: 100 - avgPct,
      gold,
      silver,
      bronze,
      medals: gold + silver + bronze,
    });
  }
  if (!points.length) return "";

  const w = 440;
  const h = 148;
  const pad = { l: 34, r: 16, t: 16, b: 26 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const scores = points.map((p) => p.avgScore100);
  const yMin = Math.max(0, Math.floor((Math.min(...scores) - 6) / 5) * 5);
  const yMax = Math.min(100, Math.ceil((Math.max(...scores) + 5) / 5) * 5);
  const ySpan = Math.max(10, yMax - yMin);
  const xFn = (idx) => (points.length === 1 ? pad.l + iw / 2 : pad.l + (idx / (points.length - 1)) * iw);
  const yFn = (val) => pad.t + ih - ((val - yMin) / ySpan) * ih;

  const yTicks = [yMin, Math.round((yMin + yMax) / 2), yMax];
  const yGrid = yTicks
    .map((v) => {
      const y = yFn(v).toFixed(1);
      return `<line x1="${pad.l}" y1="${y}" x2="${pad.l + iw}" y2="${y}" stroke="var(--rb-line)" stroke-width="1" opacity="0.65" />
        <text x="${pad.l - 5}" y="${(Number(y) + 3).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="8.5" class="mono">${v}</text>`;
    })
    .join("");

  const coords = points.map((p, i) => ({ ...p, x: xFn(i), y: yFn(p.avgScore100) }));
  const lineD = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaD =
    coords.length > 1
      ? `${lineD} L${coords[coords.length - 1].x.toFixed(1)},${(pad.t + ih).toFixed(1)} L${coords[0].x.toFixed(1)},${(pad.t + ih).toFixed(1)} Z`
      : "";

  const dotsSvg = coords
    .map((c, i) => {
      const showLbl = points.length <= 7 || i === 0 || i === points.length - 1 || i % Math.ceil(points.length / 5) === 0;
      const tip = `${c.date} | 平均百分制 ${c.avgScore100.toFixed(1)}（均前${c.avgPct.toFixed(1)}%）| ${c.gold}金 ${c.silver}银 ${c.bronze}铜 | 计入 ${c.n} 场`;
      return `
        <g>
          <title>${escapeHtml(tip)}</title>
          <circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.6" fill="var(--rb-ok-bright)" stroke="var(--rb-card-solid)" stroke-width="1.4" />
          <text x="${c.x.toFixed(1)}" y="${(c.y - 6).toFixed(1)}" text-anchor="middle" fill="var(--rb-fg)" font-size="8.2" font-weight="700" class="mono">${c.avgScore100.toFixed(1)}</text>
          ${showLbl ? `<text x="${c.x.toFixed(1)}" y="${pad.t + ih + 14}" text-anchor="middle" fill="var(--rb-fg-3)" font-size="8.2" class="mono">${escapeHtml(c.date.slice(5))}</text>` : ""}
        </g>`;
    })
    .join("");

  const latest = points[points.length - 1];
  const first = points[0];
  const scoreDiff = points.length >= 2 ? latest.avgScore100 - first.avgScore100 : null;
  const diffHtml =
    scoreDiff !== null
      ? `<span class="${scoreDiff >= 0 ? "gap-win" : "gap-chase"}">${scoreDiff >= 0 ? "+" : ""}${scoreDiff.toFixed(1)} 分</span>`
      : `<span class="t-dim">首日基线</span>`;

  return `
    <section class="sec-block st-sec">
      <div class="sec-head st-sec-head">
        <h2 class="sec-title">
          <span>${escapeHtml(titleText)}</span>
          <span class="sec-count mono">${points.length} 个快照日 · ${diffHtml} · 今日 ${latest.gold}金 ${latest.silver}银 ${latest.bronze}铜</span>
        </h2>
      </div>
      <div class="plate st-trend-plate">
        <svg class="st-trend-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="主榜平均百分制演进曲线">
          ${yGrid}
          ${areaD ? `<path d="${areaD}" fill="var(--rb-ok-bright)" fill-opacity="0.11" />` : ""}
          ${coords.length > 1 ? `<path d="${lineD}" fill="none" stroke="var(--rb-ok-bright)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
          ${dotsSvg}
        </svg>
        <div class="st-trend-days mono">
          ${points
            .slice(-6)
            .map(
              (p) =>
                `<span class="st-td-chip" title="${escapeHtml(p.date)} · ${p.n} 场"><b>${escapeHtml(p.date.slice(5))}</b> ${p.avgScore100.toFixed(1)}分 · ${p.gold}金${p.silver}银${p.bronze}铜</span>`
            )
            .join("")}
        </div>
      </div>
    </section>`;
}

function stRenderMedalPushSection(items, selectedSlug, nowEpoch) {
  const candidates = [];
  for (const c of items) {
    if (c.ended || !c.nextTgt || c.nextTgt.reachedAll || !stIsNum(c.my) || !stIsNum(c.nextTgt.score)) continue;
    if (!["bronze", "silver", "gold"].includes(c.nextTgt.key)) continue;
    const rawGap = Math.abs(c.nextTgt.score - c.my);
    const refSpanVals = [c.my, c.os, c.bronze, c.silver, c.gold, c.t1].filter(stIsNum);
    const span = refSpanVals.length >= 2 ? Math.max(...refSpanVals) - Math.min(...refSpanVals) : 0;
    const relGap = span > 1e-12 ? rawGap / span : 1.0;
    const urgBoost = stIsNum(c.daysLeft) ? (c.daysLeft <= 7 ? 0.55 : c.daysLeft <= 21 ? 0.78 : 1.0) : 1.0;
    const idleBoost = c.activeCount === 0 ? 0.92 : 1.0;
    const priorityScore = relGap * urgBoost * idleBoost;
    candidates.push({ c, rawGap, relGap, priorityScore });
  }
  if (!candidates.length) return "";
  candidates.sort((a, b) => a.priorityScore - b.priorityScore);

  const rowsHtml = candidates
    .slice(0, 6)
    .map(({ c, rawGap }) => {
      const curLbl = c.rankInfo && c.rankInfo.medalLabel ? `${c.rankInfo.medalLabel}牌` : "无牌";
      const tgt = c.nextTgt;
      const isSel = c.slug === selectedSlug;
      const stateTag =
        c.activeCount > 0
          ? `<span class="st-mom ok mono"><i class="live-mini-dot"></i>${c.activeCount}路在跑</span>`
          : `<span class="st-mom warn mono">待派卡</span>`;
      return `
        <div class="mp-row ${isSel ? "is-selected" : ""}" data-select-strategy="${escapeHtml(c.slug)}">
          <div class="mp-left">
            <span class="comp-dot ${c.activeCount > 0 ? "is-live" : ""}" style="background:${escapeHtml(c.accent)}" aria-hidden="true"></span>
            <strong>${escapeHtml(c.shortName)}</strong>
            <span class="mp-trans mono">${escapeHtml(curLbl)} → <b class="m-txt ${escapeHtml(tgt.key)}">${escapeHtml(tgt.label)}</b>${tgt.rank ? `<i class="m-rk">(#${tgt.rank})</i>` : ""}</span>
          </div>
          <div class="mp-right mono">
            <span class="mp-gap">仅差 <b>${escapeHtml(fmtCompactScore(rawGap))}</b></span>
            ${renderDeadlineBadge(c.deadline, c.ended, nowEpoch)}
            ${stateTag}
          </div>
        </div>`;
    })
    .join("");

  return `
    <section class="sec-block st-sec">
      <div class="sec-head st-sec-head">
        <h2 class="sec-title">
          <span>临门冲牌优先榜</span>
          <span class="sec-count mono">按距下一块奖牌相对差距 × 截榜紧迫排序</span>
        </h2>
      </div>
      <div class="plate mp-plate">${rowsHtml}</div>
    </section>`;
}

function stRenderInspectorHtml(selected, selectedInFocus, nowEpoch) {
  if (!selected) return "";
  return `
      <div class="st-inspector">
        <div class="st-insp-head">
          <div class="st-insp-id">
            <span class="comp-emblem mono" style="--comp-c:${escapeHtml(selected.accent)}">${escapeHtml(compMonogram(selected.slug))}</span>
            <div class="st-insp-title-wrap">
              <div class="st-insp-name-row">
                <strong>${escapeHtml(selected.shortName)}</strong>
                ${renderRankPctBadge(selected.rank, selected.totalTeams)}
                <span class="st-pace-dl mono ${stIsNum(selected.daysLeft) && selected.daysLeft <= 7 ? "crit" : stIsNum(selected.daysLeft) && selected.daysLeft <= 21 ? "warn" : "calm"}">${escapeHtml(stFmtDaysLeft(selected.daysLeft))}</span>
                <button class="fc-star-btn ${selectedInFocus ? "is-on" : ""}" type="button" data-toggle-focus="${escapeHtml(selected.slug)}" title="${selectedInFocus ? "移出当前 Focus" : "加入当前 Focus"}">${selectedInFocus ? "★ 已聚焦" : "☆ 加入 Focus"}</button>
              </div>
              <div class="st-insp-sub mono t-dim">
                ${selected.rank && selected.totalTeams ? `#${selected.rank}/${selected.totalTeams} · ` : ""}我的 ${escapeHtml(fmtCompactScore(selected.my))} · 开源 ${escapeHtml(fmtCompactScore(selected.os))}${selected.useMedals ? ` · 金 ${escapeHtml(fmtCompactScore(selected.gold))} · 银 ${escapeHtml(fmtCompactScore(selected.silver))} · 铜 ${escapeHtml(fmtCompactScore(selected.bronze))}` : ` · T10 ${escapeHtml(fmtCompactScore(selected.t10))}`} · #1 ${escapeHtml(fmtCompactScore(selected.t1))}
              </div>
            </div>
          </div>
        </div>
        ${renderSummaryBody(selected.slug, selected.sumObj, selected.totalRuns > 0, nowEpoch, false)}
      </div>`;
}

export function patchStrategySelection(container, data, uiState, handlers, slug) {
  if (!container || !data || !slug) return false;
  const insp = container.querySelector(".st-inspector");
  if (!insp) return false;

  const nowEpoch = data.generated_at || Date.now() / 1000;
  const scope = uiState.strategyScope || "focus";
  const activeFocus = handlers && handlers.activeFocus ? handlers.activeFocus : null;
  const focusPool = handlers && handlers.focusPool ? handlers.focusPool : null;
  const items = stBuildStrategyItems(data, scope, nowEpoch, activeFocus, focusPool);
  const selected = items.find((c) => c.slug === slug);
  if (!selected) return false;

  const focusSlugSet = activeFocus ? activeFocus.slugSet : new Set();
  const selectedInFocus = focusSlugSet.has(selected.slug);

  container.querySelectorAll("[data-select-strategy]").forEach((el) => {
    const isSel = el.getAttribute("data-select-strategy") === slug;
    if (el.tagName && el.tagName.toLowerCase() === "text") {
      el.setAttribute("fill", isSel ? "var(--rb-fg)" : "var(--rb-fg-2)");
      el.setAttribute("font-size", isSel ? "9.8" : "9");
      el.setAttribute("font-weight", isSel ? "700" : "500");
    } else {
      el.classList.toggle("is-selected", isSel);
      const circle = el.tagName && el.tagName.toLowerCase() === "g" ? el.querySelector("circle[fill-opacity]") : null;
      if (circle) circle.setAttribute("fill-opacity", isSel ? "1" : "0.86");
    }
  });

  const tmp = document.createElement("div");
  tmp.innerHTML = stRenderInspectorHtml(selected, selectedInFocus, nowEpoch).trim();
  const nextInsp = tmp.firstElementChild;
  if (!nextInsp) return false;
  insp.replaceWith(nextInsp);

  nextInsp.querySelectorAll("[data-toggle-focus]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const s = btn.getAttribute("data-toggle-focus");
      if (s && handlers.toggleFocusSlug) handlers.toggleFocusSlug(s);
    });
  });
  nextInsp.querySelectorAll("[data-open-comp]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const s = btn.getAttribute("data-open-comp");
      if (s && handlers.openCompetition) handlers.openCompetition(s);
    });
  });
  nextInsp.querySelectorAll("[data-refresh-summary]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const s = btn.getAttribute("data-refresh-summary");
      if (s && handlers.refreshSummary) handlers.refreshSummary(s);
    });
  });

  container.__lastHtml = "";
  return true;
}

export function renderStrategy(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at || Date.now() / 1000;
  const curatedGroups = Array.isArray(data.curated_groups) ? data.curated_groups : [];
  const primaryCurated = curatedGroups[0] || null;
  const activeFocus = handlers.activeFocus || null;
  const focusPool = handlers.focusPool || null;
  const scope = uiState.strategyScope || "focus";
  const activeCurated = curatedGroups.find((g) => g.id === scope) || null;
  const sortMode = uiState.strategySort || "urgency";
  const items = stBuildStrategyItems(data, scope, nowEpoch, activeFocus, focusPool);
  const allTotalCount = focusPool ? focusPool.counts.all : (data.standings || []).length;
  const boardTotalCount = (data.standings || []).filter((s) => s.group === "board").length;
  const focusCount = activeFocus ? activeFocus.items.length : boardTotalCount;
  const focusSlugSet = activeFocus ? activeFocus.slugSet : new Set();

  const urgent7 = items.filter((c) => stIsNum(c.daysLeft) && c.daysLeft > 0 && c.daysLeft <= 7);
  const beatOsCount = items.filter((c) => c.beatOs || c.isTop1).length;
  const top20Count = items.filter((c) => stIsNum(c.rankPct) && c.rankPct <= 20).length;
  const stStats = computeStandingsStats(items.map((c) => c.standing));
  const zeroOrIdleUrgent = items.filter(
    (c) => stIsNum(c.daysLeft) && c.daysLeft <= 21 && c.activeCount === 0 && (c.totalRuns === 0 || (stIsNum(c.idleDays) && c.idleDays >= 2))
  );

  // Pick selected competition (default = soonest deadline)
  let selected = items.find((c) => c.slug === uiState.strategySelectedSlug);
  if (!selected) {
    selected = items
      .slice()
      .sort((a, b) => (stIsNum(a.daysLeft) ? a.daysLeft : 9999) - (stIsNum(b.daysLeft) ? b.daysLeft : 9999))[0] || null;
  }
  const selectedSlug = selected ? selected.slug : "";
  const selectedInFocus = Boolean(selected && focusSlugSet.has(selected.slug));

  const inspectorHtml = stRenderInspectorHtml(selected, selectedInFocus, nowEpoch);

  const scopeLabel =
    scope === "focus" && activeFocus
      ? `当前 Focus · ${activeFocus.label} (${focusCount} 场)`
      : scope === "all"
        ? `全量赛题池 (${allTotalCount} 场)`
        : activeCurated
          ? `${activeCurated.short_name || activeCurated.name} (5 正式奖牌)`
          : `主榜 (${boardTotalCount} 场)`;

  const trendAllowedSet =
    scope === "focus" && activeFocus
      ? activeFocus.slugSet
      : activeCurated
        ? new Set((activeCurated.medal_items || []).map((s) => s.competition))
        : null;
  const trendTitle =
    scope === "focus" && activeFocus && activeFocus.isCustomOrFiltered
      ? `Focus (${activeFocus.shortLabel}) 均分与奖牌演进`
      : scope === "all"
        ? "全量赛题均分与奖牌演进"
        : "主榜均分与奖牌演进";

  const focusBarHtml = `
    <div class="plate st-focus-bar">
      <div class="mono">战局口径：<strong>${escapeHtml(scopeLabel)}</strong></div>
      <div class="st-focus-bar-right">
        <div class="segmented" role="group" aria-label="战局口径切换">
          <button class="seg-btn ${scope === "focus" ? "active" : ""}" data-strategy-scope="focus" type="button">仅看 Focus (${focusCount})</button>
          <button class="seg-btn ${scope === "all" ? "active" : ""}" data-strategy-scope="all" type="button">全量 (${allTotalCount})</button>
          <button class="seg-btn ${scope === "board" ? "active" : ""}" data-strategy-scope="board" type="button">主榜 (${boardTotalCount})</button>
          ${primaryCurated ? `<button class="seg-btn ${scope === primaryCurated.id ? "active" : ""}" data-strategy-scope="${escapeHtml(primaryCurated.id)}" type="button">精选奖牌 5</button>` : ""}
        </div>
        <button class="fc-mini-btn mono" type="button" data-open-focus="1">修改 Focus</button>
      </div>
    </div>`;

  const emptyFocusBanner =
    scope === "focus" && items.length === 0
      ? `
        <div class="bs-empty-focus">
          <div class="bs-empty-focus-title">当前 Focus 集合为空</div>
          <div class="bs-empty-focus-actions">
            <button class="bs-btn is-primary" type="button" data-open-focus="1">打开 Focus 选择器</button>
            <button class="bs-btn" type="button" data-strategy-scope="all">切换看全量 (${allTotalCount})</button>
            <button class="bs-btn" type="button" data-focus-preset="board">恢复主榜</button>
          </div>
        </div>`
      : "";

  const nextHtml = `
    ${focusBarHtml}
    ${emptyFocusBanner}
    <section class="plate st-kpi-strip">
      <div class="st-kpi-cell" title="${stStats.avgScore100 !== null ? `百分制 = 100 - rank/total×100 · 均位前${stStats.avgPct.toFixed(1)}% · 中位前${stStats.medianPct.toFixed(1)}%` : ""}">
        <span class="st-kpi-lbl">平均百分制</span>
        <span class="st-kpi-val mono">${stStats.avgScore100 !== null ? `${stStats.avgScore100.toFixed(1)}<small>分</small>` : "—"}</span>
        <span class="st-kpi-sub mono">${stStats.avgPct !== null ? `均前${stStats.avgPct.toFixed(1)}% · 中位${stStats.medianScore100.toFixed(1)}` : "暂无排名"}</span>
      </div>
      <div class="st-kpi-cell" title="按 Kaggle 官方队数规则统计当前金/银/铜牌区">
        <span class="st-kpi-lbl">当前奖牌</span>
        <span class="st-kpi-val mono">${stStats.medalTotal}<small>/${stStats.rankedCount || items.length}</small></span>
        <span class="st-kpi-sub">${renderMedalCountChips(stStats)}</span>
      </div>
      <div class="st-kpi-cell">
        <span class="st-kpi-lbl">已超开源</span>
        <span class="st-kpi-val mono is-ok">${beatOsCount}<small>/${stStats.osComparable || items.length}</small></span>
        <span class="st-kpi-sub mono">前20%共 ${top20Count} 场</span>
      </div>
      <div class="st-kpi-cell">
        <span class="st-kpi-lbl">截榜 / 停摆</span>
        <span class="st-kpi-val mono ${urgent7.length ? "is-crit" : zeroOrIdleUrgent.length ? "is-warn" : ""}">${urgent7.length}<small> 临门</small></span>
        <span class="st-kpi-sub mono">${zeroOrIdleUrgent.length ? `21天内停摆 ${zeroOrIdleUrgent.length} 场` : "冲刺赛均活跃"}</span>
      </div>
    </section>
    ${stRenderTrendSection(data.standings_history, trendAllowedSet, scope === "all" || scope === "egguo", trendTitle)}
    ${stRenderMedalPushSection(items, selectedSlug, nowEpoch)}

    <section class="sec-block st-sec">
      <div class="sec-head st-sec-head">
        <h2 class="sec-title">
          <span>战局四象限</span>
          <span class="sec-count mono">${escapeHtml(scopeLabel)} · 截榜 × 排位</span>
        </h2>
      </div>
      <div class="plate st-quad-plate">
        ${stRenderQuadrantSvg(items, selectedSlug)}
        ${inspectorHtml}
      </div>
    </section>

    ${stRenderDumbbellSection(items, selectedSlug, sortMode)}
    ${stRenderPaceSection(items, selectedSlug)}
  `;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-select-strategy]").forEach((el) => {
    const activate = () => {
      const slug = el.getAttribute("data-select-strategy");
      if (slug) handlers.selectStrategyComp(slug);
    };
    el.addEventListener("click", activate);
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activate();
      }
    });
  });

  container.querySelectorAll("[data-strategy-sort]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handlers.setStrategySort(btn.getAttribute("data-strategy-sort"));
    });
  });

  container.querySelectorAll("[data-strategy-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sc = btn.getAttribute("data-strategy-scope");
      if (handlers.setStrategyScope) handlers.setStrategyScope(sc);
      else if (handlers.toggleStrategyEgguo) handlers.toggleStrategyEgguo();
    });
  });

  container.querySelectorAll("[data-open-comp]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slug = btn.getAttribute("data-open-comp");
      if (slug) handlers.openCompetition(slug);
    });
  });

  container.querySelectorAll("[data-refresh-summary]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slug = btn.getAttribute("data-refresh-summary");
      if (slug) handlers.refreshSummary(slug);
    });
  });

  container.querySelectorAll("[data-toggle-exclude]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slug = btn.getAttribute("data-toggle-exclude");
      if (slug && handlers.toggleExcludeComp) handlers.toggleExcludeComp(slug);
    });
  });

  container.querySelector("#btn-clear-excluded")?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    if (handlers.clearExcludedComps) handlers.clearExcludedComps();
  });

  container.querySelectorAll("[data-toggle-focus]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slug = btn.getAttribute("data-toggle-focus");
      if (slug && handlers.toggleFocusSlug) handlers.toggleFocusSlug(slug);
    });
  });

  container.querySelectorAll("[data-open-focus]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (handlers.openFocusDrawer) handlers.openFocusDrawer();
    });
  });

  container.querySelectorAll("[data-focus-preset]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const pid = btn.getAttribute("data-focus-preset");
      if (pid && handlers.selectFocusPreset) handlers.selectFocusPreset(pid);
    });
  });
}

/* ══════════════════════════════════════════════════════════════════════════
   提交配额视图 (#/quota)：每日剩余提交弹匣 + 7日节奏 + 截榜前总余量预算
   ══════════════════════════════════════════════════════════════════════════ */

function qtRender7dBars(daily7d, labels, dailyLimit) {
  if (!Array.isArray(daily7d) || !daily7d.length) return "";
  const cap = Math.max(1, dailyLimit || 0, ...daily7d);
  const w = 48;
  const h = 14;
  const gap = 2;
  const bw = (w - gap * (daily7d.length - 1)) / daily7d.length;
  const bars = daily7d
    .map((cnt, idx) => {
      const isToday = idx === daily7d.length - 1;
      const bh = cnt > 0 ? Math.max(2.5, (cnt / cap) * (h - 2)) : 1.5;
      const x = (idx * (bw + gap)).toFixed(1);
      const y = (h - bh).toFixed(1);
      const fill =
        cnt === 0
          ? "var(--rb-line-strong)"
          : isToday
            ? "var(--rb-accent)"
            : "var(--rb-fg-3)";
      const op = cnt === 0 ? "0.45" : isToday ? "1" : "0.78";
      return `<rect x="${x}" y="${y}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="1" fill="${fill}" opacity="${op}" />`;
    })
    .join("");
  const tip = daily7d
    .map((c, i) => `${(labels && labels[i]) || `D-${6 - i}`}: ${c}次`)
    .join(" · ");
  const sum7 = daily7d.reduce((a, b) => a + (b || 0), 0);
  return `
    <span class="qt-7d-wrap" title="近 7 个 UTC 日提交分布：${escapeHtml(tip)}">
      <svg class="qt-7d-svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true">${bars}</svg>
      <span class="mono t-dim">7日 ${sum7}次</span>
    </span>`;
}

function qtRenderMagazine(item) {
  const q = item.quota;
  if (item.ended || q.submissions_disabled) {
    return `<div class="qt-mag-rail is-ended mono">${item.ended ? "已截榜 · 停止提交" : "赛题暂禁提交"}</div>`;
  }
  const limit = q.daily_limit;
  if (!stIsNum(limit) || limit <= 0) {
    return `<div class="qt-mag-rail is-syncing mono">等待 Kaggle 同步每日上限…</div>`;
  }

  const used = stIsNum(q.used_today) ? Math.max(0, q.used_today) : null;
  const rem = stIsNum(q.remaining_today) ? Math.max(0, q.remaining_today) : null;
  const pend = Math.max(0, q.pending_today || 0);
  const errCnt = Math.max(0, q.error_today || 0);
  const reserve =
    q.active_mid && stIsNum(q.active_mid.reserve_final)
      ? Math.max(0, q.active_mid.reserve_final)
      : 0;

  const totalSlots = Math.min(limit, 30);
  const scale = limit > 30 ? totalSlots / limit : 1;
  const dispUsed = used === null ? 0 : Math.min(totalSlots, Math.round(used * scale));
  const dispPend = used === null ? 0 : Math.min(dispUsed, Math.round(pend * scale));
  const dispErr = used === null ? 0 : Math.min(Math.max(0, dispUsed - dispPend), Math.round(errCnt * scale));
  const dispDone = Math.max(0, dispUsed - dispPend - dispErr);
  const dispRem = used === null ? 0 : Math.max(0, totalSlots - dispUsed);
  const dispRes = Math.min(dispRem, Math.round(reserve * scale));
  const grouped = totalSlots > 10;

  const cells = [];
  for (let i = 0; i < totalSlots; i += 1) {
    if (grouped && i > 0 && i % 5 === 0) {
      cells.push(`<span class="qt-slot-gap" aria-hidden="true"></span>`);
    }
    let cls = "is-unknown";
    let label = "未同步";
    if (used !== null) {
      if (i < dispDone) {
        cls = "is-used";
        label = "今日已用";
      } else if (i < dispDone + dispErr) {
        cls = "is-err";
        label = "今日失败/报错";
      } else if (i < dispUsed) {
        cls = "is-pend";
        label = "Kaggle 评测中";
      } else {
        const remIdx = i - dispUsed;
        const isRes = dispRes > 0 && remIdx >= dispRem - dispRes;
        const lowCls = rem !== null && rem <= 1 ? "is-avail-low" : "is-avail";
        cls = isRes ? `${lowCls} is-reserve` : lowCls;
        label = isRes ? "剩余可用（Ouroboros 预留终提）" : "剩余可用";
      }
    }
    cells.push(`<span class="qt-slot ${cls}" title="${escapeHtml(label)}"></span>`);
  }

  return `<div class="qt-magazine ${grouped ? "is-dense" : ""}" role="img" aria-label="${escapeHtml(item.shortName)} 每日配额 ${rem ?? "?"}/${limit}">${cells.join("")}</div>`;
}

function qtStatusText(st) {
  const s = String(st || "").toLowerCase();
  if (s === "complete") return { text: "出分", cls: "ok" };
  if (s === "pending") return { text: "评测中", cls: "pend" };
  if (s === "error" || s === "failed") return { text: "失败", cls: "crit" };
  return { text: s || "未知", cls: "dim" };
}

function qtBuildItems(data, scope, nowEpoch) {
  const standings = data.standings || [];
  const curatedGroups = Array.isArray(data.curated_groups) ? data.curated_groups : [];
  const curatedMatch = curatedGroups.find((g) => g.id === scope) || null;
  const includeEgguo = scope === "egguo";
  const filtered = curatedMatch
    ? curatedMatch.items || []
    : standings.filter((s) => {
        if (s.group === "board") return true;
        if (includeEgguo && s.group === "egguo_other" && s.has_numeric_lb && !s.ended) return true;
        return false;
      });

  return filtered.map((s) => {
    const q = s.submission_quota || {};
    const daysLeft = stParseDeadlineDays(s.deadline, nowEpoch);
    const ended = Boolean(s.ended || (stIsNum(daysLeft) && daysLeft <= 0));
    const limit = stIsNum(q.daily_limit) ? q.daily_limit : null;
    const used = stIsNum(q.used_today) ? q.used_today : null;
    const rem = stIsNum(q.remaining_today) ? q.remaining_today : null;
    const totalRem = stIsNum(q.total_remaining_until_deadline)
      ? q.total_remaining_until_deadline
      : null;

    return {
      slug: s.competition,
      shortName: shortComp(s.competition),
      title: s.title || s.competition,
      group: s.group,
      accent: compColor(s.competition),
      ended,
      deadline: s.deadline || "",
      daysLeft,
      awardsPoints: s.awards_points,
      tierLabel: s.tier_label || "",
      kernelsOnly: Boolean(s.kernels_only),
      activeCount: s.active_count || 0,
      totalRuns: s.total_runs || 0,
      subsTotal: stIsNum(s.subs) ? s.subs : 0,
      rank: s.rank,
      totalTeams: s.total_teams,
      quota: q,
      dailyLimit: limit,
      usedToday: used,
      remainingToday: rem,
      pendingToday: q.pending_today || 0,
      totalRemaining: totalRem,
      scoreLatency: s.score_latency || null,
    };
  });
}

function qtRenderRunwaySection(items, openSlugs) {
  const activeWithRunway = items
    .filter((c) => !c.ended && stIsNum(c.totalRemaining) && stIsNum(c.dailyLimit))
    .slice()
    .sort((a, b) => a.totalRemaining - b.totalRemaining || a.shortName.localeCompare(b.shortName));

  if (!activeWithRunway.length) return "";

  const maxLog = Math.log1p(Math.max(30, ...activeWithRunway.map((c) => c.totalRemaining)));

  const rowsHtml = activeWithRunway
    .map((c) => {
      const isOpen = openSlugs.has(c.slug);
      const cls = c.totalRemaining <= 20 ? "crit" : c.totalRemaining <= 60 ? "warn" : "ok";
      const pct = c.totalRemaining <= 0 ? 4 : Math.max(8, Math.min(100, (Math.log1p(c.totalRemaining) / maxLog) * 100));
      const fDays = stIsNum(c.quota.future_utc_days) ? c.quota.future_utc_days : 0;
      const tip = `${c.shortName}：今日剩 ${c.remainingToday}/${c.dailyLimit} + 未来 ${fDays} 天 × ${c.dailyLimit}/天 = 截榜前理论剩 ${c.totalRemaining} 次`;
      return `
        <div class="qt-runway-row ${isOpen ? "is-open" : ""}" data-toggle-quota="${escapeHtml(c.slug)}" title="${escapeHtml(tip)}">
          <div class="qt-rw-left">
            <span class="comp-dot ${c.activeCount > 0 ? "is-live" : ""}" style="background:${escapeHtml(c.accent)}" aria-hidden="true"></span>
            <span class="qt-rw-name">${escapeHtml(c.shortName)}</span>
            <span class="mono t-dim qt-rw-rate">${c.dailyLimit}/天</span>
          </div>
          <div class="qt-rw-track">
            <div class="qt-rw-bar"><i class="qt-rw-fill ${cls}" style="width:${pct.toFixed(1)}%"></i></div>
          </div>
          <div class="qt-rw-right mono">
            <strong class="qt-rw-val ${cls}">~${escapeHtml(c.totalRemaining)}次</strong>
            <span class="t-dim qt-rw-days">${escapeHtml(stFmtDaysLeft(c.daysLeft))}</span>
          </div>
        </div>`;
    })
    .join("");

  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>截榜前总余量预算</span>
          <span class="sec-count mono">由紧到宽 · 今日余 + 未来 UTC 重置</span>
        </h2>
      </div>
      <div class="plate qt-runway-plate">${rowsHtml}</div>
    </section>`;
}

export function renderQuota(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at || Date.now() / 1000;
  const syncStatus = data.benchmark_sync || {};
  const curatedGroups = Array.isArray(data.curated_groups) ? data.curated_groups : [];
  const primaryCurated = curatedGroups[0] || null;
  const scope = uiState.quotaScope || (uiState.quotaIncludeEgguo ? "egguo" : "board");
  const filterMode = uiState.quotaFilter || "all";
  const sortMode = uiState.quotaSort || "rem_asc";
  const openSlugs = uiState.openQuotaSlugs || new Set();

  const items = qtBuildItems(data, scope, nowEpoch);
  const boardTotalCount = (data.standings || []).filter((s) => s.group === "board").length;
  const egguoAvailCount = (data.standings || []).filter(
    (s) => s.group === "egguo_other" && s.has_numeric_lb && !s.ended
  ).length;

  const liveItems = items.filter((c) => !c.ended && !c.quota.submissions_disabled);
  const knownItems = liveItems.filter((c) => stIsNum(c.dailyLimit) && stIsNum(c.remainingToday));
  const sumCap = knownItems.reduce((acc, c) => acc + c.dailyLimit, 0);
  const sumRem = knownItems.reduce((acc, c) => acc + c.remainingToday, 0);
  const sumUsed = knownItems.reduce((acc, c) => acc + (c.usedToday || 0), 0);
  const sumPend = knownItems.reduce((acc, c) => acc + (c.pendingToday || 0), 0);
  const availComps = knownItems.filter((c) => c.remainingToday > 0).length;
  const fullComps = knownItems.filter((c) => c.remainingToday === 0).length;
  const tightComps = knownItems.filter((c) => c.remainingToday > 0 && c.remainingToday <= 2).length;

  const utcResetSec = stIsNum(syncStatus.utc_reset_in_seconds)
    ? syncStatus.utc_reset_in_seconds
    : Math.max(0, 86400 - (Math.floor(nowEpoch) % 86400));
  const utcElapsedPct = Math.max(2, Math.min(99, Math.round(((86400 - utcResetSec) / 86400) * 100)));
  const utcDay =
    syncStatus.utc_day || new Date(nowEpoch * 1000).toISOString().slice(0, 10);

  const filtered = items.filter((c) => {
    if (filterMode === "used") return (c.usedToday || 0) > 0 || c.pendingToday > 0;
    if (filterMode === "tight") return !c.ended && stIsNum(c.remainingToday) && c.remainingToday <= 2;
    if (filterMode === "avail") return !c.ended && stIsNum(c.remainingToday) && c.remainingToday > 0;
    return true;
  });

  const sorted = filtered.slice().sort((a, b) => {
    if (a.ended !== b.ended) return a.ended ? 1 : -1;
    if (sortMode === "used_desc") {
      const ua = stIsNum(a.usedToday) ? a.usedToday : -1;
      const ub = stIsNum(b.usedToday) ? b.usedToday : -1;
      if (ua !== ub) return ub - ua;
    } else if (sortMode === "total_asc") {
      const ta = stIsNum(a.totalRemaining) ? a.totalRemaining : 999999;
      const tb = stIsNum(b.totalRemaining) ? b.totalRemaining : 999999;
      if (ta !== tb) return ta - tb;
    } else if (sortMode === "deadline") {
      const da = stIsNum(a.daysLeft) ? a.daysLeft : 999999;
      const db = stIsNum(b.daysLeft) ? b.daysLeft : 999999;
      if (da !== db) return da - db;
    } else {
      // rem_asc: active or tightest remaining first, unknown after known
      const ra = stIsNum(a.remainingToday) ? a.remainingToday : 9999;
      const rb = stIsNum(b.remainingToday) ? b.remainingToday : 9999;
      if (ra !== rb) return ra - rb;
      if (a.activeCount !== b.activeCount) return b.activeCount - a.activeCount;
    }
    const da = stIsNum(a.daysLeft) ? a.daysLeft : 999999;
    const db = stIsNum(b.daysLeft) ? b.daysLeft : 999999;
    if (da !== db) return da - db;
    return a.shortName.localeCompare(b.shortName);
  });

  const rowsHtml = sorted.length
    ? sorted
        .map((c) => {
          const q = c.quota;
          const isOpen = openSlugs.has(c.slug);
          const dlUrgency =
            stIsNum(c.daysLeft) && c.daysLeft <= 7
              ? "crit"
              : stIsNum(c.daysLeft) && c.daysLeft <= 21
                ? "warn"
                : "calm";

          let heroHtml = `<span class="qt-hero-num is-dim mono">同步中…</span>`;
          if (c.ended) {
            heroHtml = `<span class="qt-hero-num is-ended mono">已截榜</span>`;
          } else if (q.submissions_disabled) {
            heroHtml = `<span class="qt-hero-num is-crit mono">已禁提</span>`;
          } else if (stIsNum(c.remainingToday) && stIsNum(c.dailyLimit)) {
            const tone =
              c.remainingToday === 0
                ? "is-crit"
                : c.remainingToday <= 1 || c.remainingToday / c.dailyLimit <= 0.25
                  ? "is-warn"
                  : "is-ok";
            heroHtml = `<span class="qt-hero-num ${tone} mono">${c.remainingToday === 0 ? "今日已满" : "剩"} <b>${c.remainingToday}</b><small>/${c.dailyLimit}</small></span>`;
          } else if (stIsNum(c.dailyLimit)) {
            heroHtml = `<span class="qt-hero-num is-dim mono">限 ${c.dailyLimit}/天</span>`;
          }

          const usedParts = [];
          if (stIsNum(c.usedToday) && c.usedToday > 0) usedParts.push(`今日已用 ${c.usedToday}`);
          if (c.pendingToday > 0) usedParts.push(`<span class="qt-pend-txt">评测中 ${c.pendingToday}</span>`);
          if ((q.error_today || 0) > 0) usedParts.push(`<span class="qt-err-txt">报错 ${q.error_today}</span>`);
          if (!usedParts.length && stIsNum(c.usedToday)) usedParts.push("今日未交");
          if (c.subsTotal > 0) usedParts.push(`累计 ${c.subsTotal} 次`);

          const runwayHtml =
            !c.ended && stIsNum(c.totalRemaining)
              ? `<span class="qt-runway-pill mono ${c.totalRemaining <= 20 ? "crit" : c.totalRemaining <= 60 ? "warn" : ""}" title="今日剩 ${c.remainingToday} + 未来 ${q.future_utc_days ?? 0} 天 × ${c.dailyLimit}/天">截榜余 ~${c.totalRemaining}次</span>`
              : "";
          const scoredHtml =
            stIsNum(q.num_scored_submissions)
              ? `<span class="mono t-dim">终选${q.num_scored_submissions}</span>`
              : "";

          const am = q.active_mid;
          const activeMidHtml = am
            ? `
              <div class="qt-mid-bar mono" data-open-run="${escapeHtml(am.run_id || "")}" title="点击查看在跑实验详情">
                <span class="qt-mid-left">
                  <i class="live-mini-dot"></i>
                  <strong>${escapeHtml(am.run_name || "Ouroboros 实盘")}</strong>
                  <span>MID ${am.used_mid ?? 0}/${am.max_mid ?? "?"}</span>
                  ${stIsNum(am.reserve_final) ? `<span>预留终提 ${am.reserve_final}</span>` : ""}
                  ${am.in_flight_phase ? `<span class="mid-phase-pill">${escapeHtml(am.in_flight_phase)}</span>` : ""}
                </span>
                <span class="t-dim">${iconChevron("right")}</span>
              </div>`
            : "";

          const latShort = fmtScoreLatency(c.scoreLatency);
          const latTip = formatScoreLatencyTooltip(c.scoreLatency);
          let drawerHtml = "";
          if (isOpen) {
            const recent = Array.isArray(q.recent) ? q.recent.slice(0, 6) : [];
            const recentListHtml = recent.length
              ? recent
                  .map((rec) => {
                    const stInfo = qtStatusText(rec.status);
                    const sc = stIsNum(rec.public_score) ? fmtScore(rec.public_score) : "—";
                    const timeStr = stIsNum(rec.epoch)
                      ? fmtEpoch(rec.epoch, true)
                      : rec.date
                        ? String(rec.date).slice(5, 16).replace("T", " ")
                        : "—";
                    const isTodayRec = rec.utc_day === utcDay;
                    return `
                      <div class="qt-rec-item mono">
                        <span class="qt-rec-left">
                          <span class="qt-rec-st ${stInfo.cls}">${escapeHtml(stInfo.text)}</span>
                          <span>${escapeHtml(timeStr)}</span>
                          ${isTodayRec ? `<span class="qt-today-tag">今日UTC</span>` : ""}
                        </span>
                        <span class="qt-rec-score">${escapeHtml(sc)}</span>
                      </div>`;
                  })
                  .join("")
              : `<div class="t-dim mono" style="font-size:11px;padding:4px 0;">暂无 Kaggle 提交流水（可能尚未加入或等待同步）</div>`;

            const formulaStr =
              !c.ended && stIsNum(c.remainingToday) && stIsNum(c.dailyLimit)
                ? stIsNum(c.totalRemaining)
                  ? `今日余 ${c.remainingToday}/${c.dailyLimit} + 未来 ${q.future_utc_days ?? 0} 个 UTC 日 × ${c.dailyLimit}/天 = 截榜前理论剩 ${c.totalRemaining} 次`
                  : `今日余 ${c.remainingToday}/${c.dailyLimit}（截榜日期未定）`
                : c.ended
                  ? "该赛题已截榜"
                  : "等待同步每日配额规则";
            const srcStr =
              q.source === "kaggle_live"
                ? `Kaggle 实时${q.synced_at ? ` · ${fmtRelativeAgo(q.synced_at, nowEpoch)}` : ""}`
                : q.source === "mid_ledger" || q.source === "mid_ledger_rolled"
                  ? "Ouroboros 本地账本"
                  : "同步中";

            drawerHtml = `
              <div class="qt-drawer">
                <div class="qt-drawer-meta mono">
                  <span>${escapeHtml(formulaStr)}${latTip ? ` · ${escapeHtml(latTip)}` : ""}</span>
                  <span class="t-dim">${escapeHtml(srcStr)}</span>
                </div>
                <div class="qt-rec-list">${recentListHtml}</div>
                ${
                  c.totalRuns > 0
                    ? `<div class="qt-drawer-foot"><button class="sum-link-btn" type="button" data-open-comp="${escapeHtml(c.slug)}">查看本机 ${c.totalRuns} 轮实验对比 →</button></div>`
                    : ""
                }
              </div>`;
          }

          return `
            <article class="qt-row ${isOpen ? "is-open" : ""} ${c.ended ? "is-ended" : ""} ${c.remainingToday === 0 && !c.ended ? "is-full" : ""}">
              <div class="qt-row-hit" data-toggle-quota="${escapeHtml(c.slug)}" role="button" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}">
                <div class="qt-top">
                  <div class="qt-name-wrap">
                    <span class="comp-dot ${c.activeCount > 0 ? "is-live" : ""}" style="background:${escapeHtml(c.accent)}" aria-hidden="true"></span>
                    <strong class="qt-name" title="${escapeHtml(c.title)}">${escapeHtml(c.shortName)}</strong>
                    ${c.activeCount > 0 ? `<span class="sb-act mono">${c.activeCount}跑</span>` : ""}
                    ${c.awardsPoints === false ? `<span class="cur-badge is-special mono">${escapeHtml(c.tierLabel || "$400K 特种 · 非奖牌")}</span>` : ""}
                    ${c.kernelsOnly ? `<span class="qt-type-tag mono" title="仅支持 Kernel 离线提交">Type C</span>` : ""}
                    ${stIsNum(c.daysLeft) && !c.ended ? `<span class="st-pace-dl mono ${dlUrgency}">${escapeHtml(stFmtDaysLeft(c.daysLeft))}</span>` : ""}
                    ${latShort ? `<span class="qt-type-tag mono" title="${escapeHtml(latTip)}">出分 ${escapeHtml(latShort)}</span>` : ""}
                  </div>
                  <div class="qt-right-top">
                    ${heroHtml}
                    <span class="sb-chev ${isOpen ? "open" : ""}" aria-hidden="true">${iconChevron(isOpen ? "up" : "down")}</span>
                  </div>
                </div>

                ${qtRenderMagazine(c)}

                <div class="qt-foot">
                  <div class="qt-foot-left mono">
                    ${qtRender7dBars(q.daily_7d, q.daily_7d_labels, c.dailyLimit)}
                    <span class="t-dim">${usedParts.join(" · ")}</span>
                  </div>
                  <div class="qt-foot-right">
                    ${scoredHtml}
                    ${runwayHtml}
                  </div>
                </div>
              </div>
              ${activeMidHtml}
              ${drawerHtml}
            </article>`;
        })
        .join("")
    : `<div class="empty-box">当前筛选条件下无匹配赛题</div>`;

  const syncLabel = syncStatus.in_flight
    ? `Kaggle 后台同步中…`
    : syncStatus.lb_synced_at
      ? `同步 ${fmtRelativeAgo(syncStatus.lb_synced_at, nowEpoch)}`
      : "待同步";

  const deliveryGuardHtml = renderDeliveryGuardStrip(data.delivery_guard, "full");
  const nextHtml = `
    ${deliveryGuardHtml}
    <section class="plate qt-hero-plate">
      <div class="st-kpi-strip qt-kpi-strip">
        <div class="st-kpi-cell">
          <span class="st-kpi-lbl">今日总余量</span>
          <span class="st-kpi-val mono ${sumCap > 0 && sumRem === 0 ? "is-crit" : "is-ok"}">${knownItems.length ? `${sumRem}<small>/${sumCap}</small>` : "—"}</span>
          <span class="st-kpi-sub mono">${knownItems.length ? `已用 ${sumUsed}${sumPend ? ` · 在评 ${sumPend}` : ""}` : "等待同步"}</span>
        </div>
        <div class="st-kpi-cell">
          <span class="st-kpi-lbl">可提赛题</span>
          <span class="st-kpi-val mono ${fullComps > 0 ? "is-warn" : ""}">${availComps}<small>/${liveItems.length}</small></span>
          <span class="st-kpi-sub mono">${fullComps ? `已满 ${fullComps}` : "无耗尽"}${tightComps ? ` · 紧缺 ${tightComps}` : ""}</span>
        </div>
        <div class="st-kpi-cell">
          <span class="st-kpi-lbl">配额重置</span>
          <span class="st-kpi-val mono">${escapeHtml(fmtDuration(utcResetSec))}</span>
          <span class="st-kpi-sub mono">UTC 00:00 · 北京 08:00</span>
        </div>
      </div>
      <div class="qt-reset-wrap">
        <div class="qt-reset-head mono">
          <span>UTC ${escapeHtml(utcDay)} · 今日窗口已过 ${utcElapsedPct}%</span>
          <span class="t-dim">${syncStatus.in_flight ? `<i class="live-mini-dot"></i> ` : ""}${escapeHtml(syncLabel)}</span>
        </div>
        <div class="qt-reset-track"><i class="qt-reset-fill" style="width:${utcElapsedPct}%"></i></div>
      </div>
    </section>

    <section class="sec-block st-sec">
      <div class="sec-head st-sec-head">
        <h2 class="sec-title">
          <span>每日剩余提交 · 弹匣视图</span>
          <span class="sec-count mono">${filtered.length}/${items.length} 场</span>
        </h2>
        <div class="segmented" role="group" aria-label="配额范围">
          <button class="seg-btn ${scope === "board" ? "active" : ""}" data-quota-scope="board" type="button">主榜 ${boardTotalCount}</button>
          ${primaryCurated ? `<button class="seg-btn ${scope === primaryCurated.id ? "active" : ""}" data-quota-scope="${escapeHtml(primaryCurated.id)}" type="button">精选 5+1</button>` : ""}
          ${egguoAvailCount > 0 ? `<button class="seg-btn ${scope === "egguo" ? "active" : ""}" data-quota-scope="egguo" type="button">+egguo ${egguoAvailCount}</button>` : ""}
        </div>
      </div>

      <div class="plate qt-board-plate">
        <div class="qt-controls">
          <div class="segmented" role="group" aria-label="配额筛选">
            ${[
              ["all", "全部"],
              ["used", "今日动用"],
              ["tight", "紧缺≤2"],
              ["avail", "有余量"],
            ]
              .map(
                ([val, lbl]) =>
                  `<button class="seg-btn ${filterMode === val ? "active" : ""}" data-quota-filter="${val}" type="button">${lbl}</button>`
              )
              .join("")}
          </div>
          <select id="qt-sort" class="field qt-sort-sel" aria-label="配额排序">
            <option value="rem_asc" ${sortMode === "rem_asc" ? "selected" : ""}>按今日剩余最少</option>
            <option value="used_desc" ${sortMode === "used_desc" ? "selected" : ""}>按今日已用最多</option>
            <option value="total_asc" ${sortMode === "total_asc" ? "selected" : ""}>按截榜总余最少</option>
            <option value="deadline" ${sortMode === "deadline" ? "selected" : ""}>按截榜日期紧迫</option>
          </select>
        </div>

        <div class="st-legend qt-legend mono">
          <span><i class="qt-lg-box avail"></i>剩余可用</span>
          <span><i class="qt-lg-box pend"></i>评测中</span>
          <span><i class="qt-lg-box used"></i>今日已用</span>
          <span><i class="qt-lg-box res"></i>终提预留</span>
          <span class="t-dim">点行看近期流水</span>
        </div>

        <div class="qt-list">${rowsHtml}</div>
      </div>
    </section>

    ${qtRenderRunwaySection(items, openSlugs)}
  `;

  const changed = handlers.applyHtml
    ? handlers.applyHtml(container, nextHtml)
    : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-quota-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handlers.setQuotaFilter(btn.getAttribute("data-quota-filter"));
    });
  });

  container.querySelector("#qt-sort")?.addEventListener("change", (ev) => {
    handlers.setQuotaSort(ev.target.value);
  });

  container.querySelectorAll("[data-quota-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sc = btn.getAttribute("data-quota-scope");
      if (handlers.setQuotaScope) handlers.setQuotaScope(sc);
      else if (handlers.toggleQuotaEgguo) handlers.toggleQuotaEgguo();
    });
  });

  container.querySelectorAll("[data-toggle-quota]").forEach((el) => {
    const activate = () => {
      const slug = el.getAttribute("data-toggle-quota");
      if (slug) handlers.toggleQuotaRow(slug);
    };
    el.addEventListener("click", activate);
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activate();
      }
    });
  });

  container.querySelectorAll("[data-open-run]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rid = el.getAttribute("data-open-run");
      if (rid && handlers.openRun) handlers.openRun(rid);
    });
  });

  container.querySelectorAll("[data-open-comp]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slug = btn.getAttribute("data-open-comp");
      if (slug && handlers.openCompetition) handlers.openCompetition(slug);
    });
  });
}
