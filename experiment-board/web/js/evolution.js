import {
  compColor,
  escapeHtml,
  fmtCount,
  fmtEpoch,
  fmtRelativeAgo,
  fmtTokens,
  iconChevron,
  renderDeadlineBadge,
  renderMarkdownSafe,
  renderRankPctBadge,
  shortComp,
} from "./format.js?v=20261213-336-337";
import { renderGen2RunsSection } from "./gen2_ui.js?v=20261213-336-337";

function evoFmtHours(h) {
  if (typeof h !== "number" || !Number.isFinite(h)) return "—";
  if (h === 0) return "0h";
  if (h < 10) return `${h.toFixed(1)}h`;
  return `${Math.round(h)}h`;
}

function evoFmtPct(p) {
  if (typeof p !== "number" || !Number.isFinite(p)) return "—";
  return `${p.toFixed(1).replace(/\.0$/, "")}%`;
}

function evoFmtBytes(b) {
  if (typeof b !== "number" || !Number.isFinite(b) || b <= 0) return "0B";
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}

function evoEffTagCls(tag) {
  if (tag === "公榜涨分") return "ok";
  if (tag === "本地涨分") return "pub";
  if (tag === "高耗待破") return "warn";
  return "muted";
}

function evoRenderResearchViewer(runId, filename, cacheEntry, onClose = false) {
  if (!cacheEntry || cacheEntry.loading) {
    return `<div class="res-viewer"><div class="res-viewer-status mono t-dim">正在读取 ${escapeHtml(filename)} 全文…</div></div>`;
  }
  if (cacheEntry.error) {
    return `<div class="res-viewer"><div class="res-viewer-err mono">读取失败：${escapeHtml(cacheEntry.error)}</div></div>`;
  }
  const metaBits = [
    cacheEntry.filename || filename,
    evoFmtBytes(cacheEntry.bytes),
    cacheEntry.mtime_epoch ? fmtEpoch(cacheEntry.mtime_epoch, true) : "",
    cacheEntry.truncated ? "已截断至前 128 KB" : "",
  ]
    .filter(Boolean)
    .join(" · ");

  return `
    <div class="res-viewer">
      <div class="res-viewer-head mono">
        <span class="t-dim">${escapeHtml(metaBits)}</span>
        <div class="res-viewer-actions">
          ${onClose ? `<button class="sum-refresh-btn mono" type="button" data-res-run="${escapeHtml(runId)}" data-res-file="${escapeHtml(filename)}">收起</button>` : ""}
        </div>
      </div>
      <div class="res-viewer-body">${renderMarkdownSafe(cacheEntry.content || "")}</div>
    </div>`;
}

export function renderEvolution(container, data, uiState, handlers) {
  const nowEpoch = data.generated_at || Date.now() / 1000;
  const totals = data.totals || {};
  const pGens = data.p_generations || [];
  const tiers = data.tier_comparison || [];
  const byModel = data.by_model || [];
  const ledger = data.competition_ledger || [];
  const researchLib = data.research_library || [];
  const curWin = uiState.evolutionWindow || data.window || "all";
  const openGens = uiState.openEvolutionGens instanceof Set ? uiState.openEvolutionGens : new Set();
  const resCompFilter = uiState.evolutionResearchComp || "";
  const openResKey = uiState.openResearchKey || null;
  const resCache = uiState.researchCache || {};

  const winBtns = [
    { key: "all", label: "全部" },
    { key: "30d", label: "30天" },
    { key: "7d", label: "7天" },
  ]
    .map(
      (w) =>
        `<button class="seg-btn ${curWin === w.key ? "active" : ""}" data-evo-window="${w.key}" type="button">${w.label}</button>`
    )
    .join("");

  // 1. P-Generation Comparison Table
  const genRowsHtml = pGens
    .map((g) => {
      const isOpen = openGens.has(g.gen_id);
      const rawList = g.raw_versions || [];
      const expandable = rawList.length > 0;
      const pubRate = g.public_gain_rate_pct;
      const delivRate = g.deliverable_gain_rate_pct;
      const rawRowsHtml =
        isOpen && rawList.length
          ? rawList
              .map(
                (rv) => `
                <tr class="evo-sub-row">
                  <td class="mono evo-sub-indent">└ ${escapeHtml(rv.p_version)}</td>
                  <td class="num mono">${escapeHtml(rv.runs)}</td>
                  <td class="num mono">${escapeHtml(rv.public_gain_runs)}</td>
                  <td class="num mono">${escapeHtml(rv.deliverable_gain_runs)}</td>
                  <td class="num mono t-dim">—</td>
                  <td class="num mono">${escapeHtml(evoFmtHours(rv.gpu_hours))}</td>
                  <td class="num mono t-dim">—</td>
                  <td class="num mono t-dim">—</td>
                </tr>`
              )
              .join("")
          : "";

      return `
        <tr class="evo-gen-row ${expandable ? "clickable" : ""} ${isOpen ? "is-open" : ""}" ${expandable ? `data-toggle-evo-gen="${escapeHtml(g.gen_id)}"` : ""}>
          <td>
            <div class="evo-gen-name">
              <strong>${escapeHtml(g.label)}</strong>
              <span class="t-dim mono" style="font-size:11px;">${rawList.length} 细版</span>
              ${expandable ? `<span class="sb-chev ${isOpen ? "open" : ""}">${iconChevron(isOpen ? "up" : "down")}</span>` : ""}
            </div>
          </td>
          <td class="num mono"><strong>${escapeHtml(g.runs)}</strong><span class="t-dim"> (${escapeHtml(g.completed_runs)}完)</span></td>
          <td class="num mono ${g.public_gain_runs > 0 ? "tb-ok" : "t-dim"}">${escapeHtml(g.public_gain_runs)} <span class="evo-pct">(${escapeHtml(evoFmtPct(pubRate))})</span></td>
          <td class="num mono">${escapeHtml(g.deliverable_gain_runs)} <span class="evo-pct t-dim">(${escapeHtml(evoFmtPct(delivRate))})</span></td>
          <td class="num mono t-sec">${g.avg_elapsed_min != null ? `${escapeHtml(g.avg_elapsed_min)}m` : "—"}</td>
          <td class="num mono">${escapeHtml(evoFmtHours(g.total_gpu_hours))}</td>
          <td class="num mono">${escapeHtml(fmtTokens(g.total_tokens))}</td>
          <td class="num mono t-sec">${g.deanchor_share_pct != null ? `${escapeHtml(evoFmtPct(g.deanchor_share_pct))}` : "—"}${g.research_reports > 0 ? ` · ${g.research_reports}研` : ""}</td>
        </tr>${rawRowsHtml}`;
    })
    .join("");

  // 2. Tier comparison & Model breakdown
  const tierCardsHtml = tiers
    .map((t) => {
      const isDual = t.key === "dual_tier";
      return `
        <div class="evo-tier-card ${isDual ? "is-dual" : ""}">
          <div class="evo-tier-head">
            <strong>${escapeHtml(t.label)}</strong>
            <span class="prof-tag ${isDual ? "comp" : "res"}">${escapeHtml(t.runs)} 轮</span>
          </div>
          <div class="evo-tier-grid mono">
            <div><span class="kpi-lbl">公榜涨分率</span><strong class="${(t.public_gain_rate_pct || 0) > 0 ? "tb-ok" : ""}">${escapeHtml(evoFmtPct(t.public_gain_rate_pct))}</strong><span class="t-dim"> (${escapeHtml(t.public_gain_runs)}/${escapeHtml(t.runs)})</span></div>
            <div><span class="kpi-lbl">本地涨分率</span><strong>${escapeHtml(evoFmtPct(t.deliverable_gain_rate_pct))}</strong><span class="t-dim"> (${escapeHtml(t.deliverable_gain_runs)}/${escapeHtml(t.runs)})</span></div>
            <div><span class="kpi-lbl">GPU 耗时</span><strong>${escapeHtml(evoFmtHours(t.total_gpu_hours))}</strong></div>
            <div><span class="kpi-lbl">总 Token / 轮均</span><strong>${escapeHtml(fmtTokens(t.total_tokens))}</strong><span class="t-dim"> / ${escapeHtml(fmtTokens(t.avg_tokens_per_run))}</span></div>
          </div>
        </div>`;
    })
    .join("");

  const modelRowsHtml = byModel.length
    ? byModel
        .map(
          (m) => `
          <tr>
            <td class="mono"><strong>${escapeHtml(m.model)}</strong></td>
            <td class="num mono">${escapeHtml(fmtCount(m.requests))}</td>
            <td class="num mono ${m.errors > 0 ? "tb-warn" : "t-dim"}">${escapeHtml(m.errors)}</td>
            <td class="num mono t-sec">${escapeHtml(m.runs)}</td>
            <td class="num mono t-sec">${m.avg_p50_s != null ? `${escapeHtml(m.avg_p50_s)}s` : "—"}</td>
          </tr>`
        )
        .join("")
    : "";

  // 3. Competition Spend & Yield Ledger
  const ledgerRowsHtml = ledger
    .map((c) => {
      const accent = compColor(c.competition);
      const tagCls = evoEffTagCls(c.efficiency_tag);
      const rkBadge = renderRankPctBadge(c.rank, c.total_teams);
      return `
        <tr class="clickable" data-open-comp="${escapeHtml(c.competition)}" title="点击前往对比页查看 ${escapeHtml(c.competition)}">
          <td>
            <div class="evo-comp-cell">
              <span class="comp-dot ${c.active_runs > 0 ? "is-live" : ""}" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
              <strong>${escapeHtml(shortComp(c.competition))}</strong>
              ${rkBadge}
              ${renderDeadlineBadge(c.deadline, false, nowEpoch)}
            </div>
          </td>
          <td class="num mono">${escapeHtml(c.runs)}${c.active_runs > 0 ? `<span class="tb-ok"> (${c.active_runs}跑)</span>` : ""}</td>
          <td class="num mono"><strong>${escapeHtml(evoFmtHours(c.gpu_hours))}</strong></td>
          <td class="num mono">${escapeHtml(fmtTokens(c.total_tokens))}<div class="t-dim" style="font-size:11px;">${escapeHtml(fmtTokens(c.input_tokens))} in / ${escapeHtml(fmtTokens(c.output_tokens))} out</div></td>
          <td class="num mono ${c.public_gain_runs > 0 ? "tb-ok" : "t-sec"}">${escapeHtml(c.public_gain_runs)}公 / ${escapeHtml(c.deliverable_gain_runs)}本</td>
          <td class="num mono t-sec">${escapeHtml(c.deanchor_tasks)}破${c.deanchor_wins > 0 ? `(${c.deanchor_wins}胜)` : ""} · ${escapeHtml(c.research_reports)}研</td>
          <td class="num"><span class="evo-eff-tag ${tagCls} mono">${escapeHtml(c.efficiency_tag)}</span></td>
        </tr>`;
    })
    .join("");

  // 4. Cross-competition Research Library
  const compCounts = new Map();
  for (const r of researchLib) {
    const k = r.competition || "unknown";
    compCounts.set(k, (compCounts.get(k) || 0) + 1);
  }
  const compOptionsHtml = Array.from(compCounts.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(
      ([slug, cnt]) =>
        `<option value="${escapeHtml(slug)}" ${resCompFilter === slug ? "selected" : ""}>${escapeHtml(shortComp(slug))} (${cnt})</option>`
    )
    .join("");

  const visibleReports = resCompFilter
    ? researchLib.filter((r) => r.competition === resCompFilter)
    : researchLib;

  const researchRowsHtml = visibleReports.length
    ? visibleReports
        .map((rep) => {
          const accent = compColor(rep.competition);
          const key = `${rep.run_id}:::${rep.filename}`;
          const isOpen = openResKey === key;
          const viewerHtml = isOpen ? evoRenderResearchViewer(rep.run_id, rep.filename, resCache[key], true) : "";
          return `
            <div class="res-item ${isOpen ? "is-open" : ""}">
              <div class="res-row" data-res-run="${escapeHtml(rep.run_id)}" data-res-file="${escapeHtml(rep.filename)}">
                <div class="res-left">
                  <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
                  <div class="res-info">
                    <div class="res-title">${escapeHtml(rep.title || rep.filename)}</div>
                    <div class="res-meta mono t-dim">
                      <span>${escapeHtml(shortComp(rep.competition))}</span>
                      <span class="sep">·</span>
                      <span>${escapeHtml(rep.run_name || rep.run_id)}</span>
                      <span class="sep">·</span>
                      <span>${escapeHtml(rep.filename)}</span>
                    </div>
                  </div>
                </div>
                <div class="res-right mono">
                  <span class="t-dim">${escapeHtml(evoFmtBytes(rep.bytes))}</span>
                  <span class="t-dim">${escapeHtml(fmtRelativeAgo(rep.mtime_epoch, nowEpoch))}</span>
                  <button class="sum-refresh-btn mono" type="button" data-run-id="${escapeHtml(rep.run_id)}">看实验 →</button>
                  <span class="sb-chev ${isOpen ? "open" : ""}">${iconChevron(isOpen ? "up" : "down")}</span>
                </div>
              </div>
              ${viewerHtml}
            </div>`;
        })
        .join("")
    : `<div class="t-dim" style="padding:18px;text-align:center;">该窗口/筛选下暂无深度调研报告</div>`;

  const gen2Runs = Array.isArray(data.gen2_runs) ? data.gen2_runs : [];
  const lineSum = data.lines_summary || {};
  const gen1Open = Boolean(uiState.gen1EvoOpen);

  const threeLineKpiHtml = `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>三线投入产出与 Ouroboros 进化总览</span>
          <span class="sec-count mono">Pi 1.8.0 / Ouroboros 主线 · 第一代数据已收归下方历史归档</span>
        </h2>
      </div>
      <div class="evo-lines-grid mono">
        <div class="evo-line-kpi">
          <span class="evo-line-kpi-lbl">Ouroboros / Pi 1.8.0 实跑</span>
          <span class="evo-line-kpi-val is-hot">${escapeHtml(lineSum.gen2_runs_total ?? gen2Runs.length)}</span>
          <span class="evo-line-kpi-sub">${escapeHtml(lineSum.gen2_runs_active ?? 0)} 路进行中 · /mnt/zt/disk4</span>
        </div>
        <div class="evo-line-kpi">
          <span class="evo-line-kpi-lbl">Kaggle 主线</span>
          <span class="evo-line-kpi-val">${escapeHtml(lineSum.kaggle_board_count ?? 13)} 榜</span>
          <span class="evo-line-kpi-sub">${escapeHtml(lineSum.kaggle_gen1_runs ?? totals.runs ?? 0)} 轮历史实验</span>
        </div>
        <div class="evo-line-kpi">
          <span class="evo-line-kpi-lbl">Darvin 具身/Agent 线</span>
          <span class="evo-line-kpi-val">${escapeHtml(lineSum.darvin_boards ?? 0)} 榜</span>
          <span class="evo-line-kpi-sub">${escapeHtml(lineSum.darvin_succeeded ?? 0)}/${escapeHtml(lineSum.darvin_jobs ?? 0)} 任务成功</span>
        </div>
        <div class="evo-line-kpi">
          <span class="evo-line-kpi-lbl">RSI 研究线</span>
          <span class="evo-line-kpi-val">${escapeHtml(lineSum.rsi_research_campaigns ?? 0)} 战役</span>
          <span class="evo-line-kpi-sub">${lineSum.rsi_firewall ? `周预算 $${Number(lineSum.rsi_firewall.weekly_spend_usd || 0).toFixed(2)}/$${Number(lineSum.rsi_firewall.weekly_budget_usd || 25).toFixed(0)}` : "/mnt/zt/disk4/rsi-research"}</span>
        </div>
      </div>
    </section>`;

  const gen2TrajHtml = gen2Runs.length
    ? renderGen2RunsSection(gen2Runs, nowEpoch, { title: "Ouroboros / Pi 1.8.0 实跑轨迹与 NOTES.md 演进", maxItems: 20 })
    : `<section class="plate empty-box mono">暂未扫描到 Ouroboros 实跑目录</section>`;

  const gen1LegacyBodyHtml = `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>第一代 (Gen 1) 自进化与算力账本</span>
          <span class="sec-count mono">${escapeHtml(totals.runs || 0)} 轮实验 · ${escapeHtml(totals.active_runs || 0)} 路在跑 · 仅统计实测 GPU 与 Token</span>
        </h2>
        <div class="segmented" role="group" aria-label="时间窗口">${winBtns}</div>
      </div>

      <div class="plate kpi-strip evo-kpi-strip">
        <div class="kpi-cell">
          <span class="kpi-lbl">累计 GPU 耗时</span>
          <span class="kpi-num mono">${escapeHtml(evoFmtHours(totals.total_gpu_hours))}</span>
          <span class="sb-kpi-sub mono">${escapeHtml(totals.completed_runs || 0)} 轮已完成 / ${escapeHtml(totals.runs || 0)} 总轮</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">总 Token 消耗</span>
          <span class="kpi-num mono">${escapeHtml(fmtTokens(totals.total_tokens))}</span>
          <span class="sb-kpi-sub mono">${escapeHtml(fmtTokens(totals.total_input_tokens))} in · ${escapeHtml(fmtTokens(totals.total_output_tokens))} out · ${escapeHtml(fmtCount(totals.total_requests || 0))} req</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">公榜涨分胜率</span>
          <span class="kpi-num mono is-ok">${escapeHtml(evoFmtPct(totals.public_gain_rate_pct))}</span>
          <span class="sb-kpi-sub mono">${escapeHtml(totals.public_gain_runs || 0)} 轮公榜破 T0 · ${escapeHtml(totals.deliverable_gain_runs || 0)} 轮本地涨分</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">破壁与深度调研</span>
          <span class="kpi-num mono">${escapeHtml(totals.research_reports || 0)}<small> 篇</small></span>
          <span class="sb-kpi-sub mono">去锚定 ${escapeHtml(totals.deanchor_tasks || 0)}/${escapeHtml(totals.total_nb_tasks || 0)} (${escapeHtml(evoFmtPct(totals.deanchor_share_pct))}) · 原理坍缩 ${escapeHtml(totals.principle_collapse_runs || 0)} 轮</span>
        </div>
      </div>
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>P 代际进化对照表 (P1 / P2 / P3)</span>
          <span class="sec-count mono">点击行展开原始 P 版本细目</span>
        </h2>
      </div>
      <div class="plate table-wrap">
        <table class="evo-table">
          <thead>
            <tr>
              <th>P 代际</th>
              <th class="num">轮次</th>
              <th class="num">公榜破 T0</th>
              <th class="num">本地涨分</th>
              <th class="num">均耗时</th>
              <th class="num">GPU 耗时</th>
              <th class="num">总 Token</th>
              <th class="num">去锚定 / 调研</th>
            </tr>
          </thead>
          <tbody>${genRowsHtml || `<tr><td colspan="8" class="t-dim" style="text-align:center;padding:16px;">暂无实验记录</td></tr>`}</tbody>
        </table>
      </div>
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>模型档位效用 · 双档 vs 单档 (Gen 1)</span>
          <span class="sec-count mono">路由分桶与近窗模型延迟统计</span>
        </h2>
      </div>
      <div class="evo-tier-grid-wrap">${tierCardsHtml}</div>
      ${
        modelRowsHtml
          ? `
        <div class="plate table-wrap" style="margin-top:10px;">
          <table class="evo-table evo-model-tbl">
            <thead>
              <tr><th>模型</th><th class="num">近窗请求</th><th class="num">报错</th><th class="num">覆盖实验数</th><th class="num">均值 P50</th></tr>
            </thead>
            <tbody>${modelRowsHtml}</tbody>
          </table>
        </div>`
          : ""
      }
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>赛题投入与产出账本 (Gen 1)</span>
          <span class="sec-count mono">${ledger.length} 赛题 · 按 GPU 耗时降序 · 点击跳对比</span>
        </h2>
      </div>
      <div class="plate table-wrap">
        <table class="evo-table">
          <thead>
            <tr>
              <th>赛题</th>
              <th class="num">轮次</th>
              <th class="num">GPU 耗时</th>
              <th class="num">Token 消耗</th>
              <th class="num">涨分产出</th>
              <th class="num">破壁 / 调研</th>
              <th class="num">ROI 标签</th>
            </tr>
          </thead>
          <tbody>${ledgerRowsHtml || `<tr><td colspan="7" class="t-dim" style="text-align:center;padding:16px;">暂无赛题账本数据</td></tr>`}</tbody>
        </table>
      </div>
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>跨赛题深度调研报告库</span>
          <span class="sec-count mono">展示 ${visibleReports.length}/${researchLib.length} 篇</span>
        </h2>
        <select id="evo-res-comp" class="filter-select" aria-label="按赛题筛选调研报告">
          <option value="">全部赛题 (${researchLib.length})</option>
          ${compOptionsHtml}
        </select>
      </div>
      <div class="plate res-lib-plate">${researchRowsHtml}</div>
    </section>`;

  const nextHtml = `
    ${threeLineKpiHtml}
    ${gen2TrajHtml}
    <section class="plate archive-plate">
      <button id="btn-toggle-gen1-evo" class="archive-bar ${gen1Open ? "open" : ""}" type="button" aria-expanded="${gen1Open ? "true" : "false"}">
        <span class="ab-left">
          <span class="ab-title">第一代历史归档（Gen 1 · P1/P2/P3 与双档/单档对照）</span>
          <span class="ab-meta mono">${escapeHtml(totals.runs || 0)} 轮 · ${escapeHtml(evoFmtHours(totals.total_gpu_hours))} GPU · ${escapeHtml(researchLib.length)} 篇调研</span>
        </span>
        <span class="ab-right">
          <span>${gen1Open ? "收起归档" : "点击展开"}</span>
          ${iconChevron(gen1Open ? "up" : "down")}
        </span>
      </button>
      ${gen1Open ? `<div class="archive-drawer" style="display:flex;flex-direction:column;gap:16px;padding:14px;">${gen1LegacyBodyHtml}</div>` : ""}
    </section>`;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelectorAll("[data-evo-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const w = btn.getAttribute("data-evo-window");
      if (w && handlers.setEvolutionWindow) handlers.setEvolutionWindow(w);
    });
  });

  container.querySelectorAll("[data-toggle-evo-gen]").forEach((row) => {
    row.addEventListener("click", () => {
      const gid = row.getAttribute("data-toggle-evo-gen");
      if (gid && handlers.toggleEvolutionGen) handlers.toggleEvolutionGen(gid);
    });
  });

  container.querySelectorAll("[data-open-comp]").forEach((row) => {
    row.addEventListener("click", () => {
      const slug = row.getAttribute("data-open-comp");
      if (slug && handlers.openCompetition) handlers.openCompetition(slug);
    });
  });

  container.querySelector("#evo-res-comp")?.addEventListener("change", (ev) => {
    if (handlers.setEvolutionResearchComp) handlers.setEvolutionResearchComp(ev.target.value);
  });

  container.querySelectorAll("[data-run-id]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rid = btn.getAttribute("data-run-id");
      if (rid && handlers.openRun) handlers.openRun(rid);
    });
  });

  container.querySelectorAll("[data-res-run][data-res-file]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target && ev.target.closest && ev.target.closest("[data-run-id]")) return;
      const rid = el.getAttribute("data-res-run");
      const fn = el.getAttribute("data-res-file");
      if (rid && fn && handlers.toggleResearchReport) handlers.toggleResearchReport(rid, fn);
    });
  });

  container.querySelector("#btn-toggle-gen1-evo")?.addEventListener("click", () => {
    if (handlers.toggleGen1Evo) handlers.toggleGen1Evo();
  });

  container.querySelectorAll("[data-open-gen2-notes]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rid = btn.getAttribute("data-open-gen2-notes");
      if (rid && handlers.openGen2Notes) handlers.openGen2Notes(rid);
    });
  });

  container.querySelectorAll("[data-open-gen2-bundle]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const rid = btn.getAttribute("data-open-gen2-bundle");
      if (rid && handlers.openGen2Bundle) handlers.openGen2Bundle(rid);
    });
  });

  container.querySelectorAll("[data-launcher-action]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (!handlers.openLauncherAction) return;
      handlers.openLauncherAction({
        action: btn.getAttribute("data-launcher-action") || "fresh",
        runId: btn.getAttribute("data-launcher-run") || "",
        line: btn.getAttribute("data-launcher-line") || "",
        competition: btn.getAttribute("data-launcher-comp") || "",
      });
    });
  });
}
