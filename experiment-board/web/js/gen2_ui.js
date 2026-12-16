import { experimentLink } from "./experiments.js?v=20261213-336-337";
import {
  defaultQuotaReserve,
  escapeHtml,
  extractGen2Scores,
  fmtCompactScore,
  fmtCost,
  fmtCount,
  fmtDuration,
  fmtEpoch,
  fmtRelativeAgo,
  fmtScore,
  fmtTokens,
  getGen2LifecycleInfo,
  inferGen2Line,
  renderMarkdownSafe,
  shortComp,
} from "./format.js?v=20261213-336-337";

function aiHealthTone(health) {
  const h = String(health || "").toLowerCase();
  if (h === "healthy") return "is-ok";
  if (h === "stalled" || h === "needs_attention") return "is-warn";
  if (h === "error") return "is-crit";
  if (h === "finished") return "is-done";
  return "is-na";
}

function aiErrorMessage(code) {
  const c = String(code || "");
  if (c === "ai_summary_timeout") return "轻量模型响应超时（≤45s），请稍后重试。";
  if (c === "ai_summary_upstream_failed") return "主/备轻量模型暂不可用，请稍后重试。";
  if (c === "run_not_found") return "未找到该实验目录。";
  if (c === "invalid_run_id") return "非法实验 ID。";
  if (c === "operator_auth_required") return "需要解锁操作口令后才能触发 AI 总结。";
  return c ? `生成失败：${c}` : "生成失败，请稍后重试。";
}

export function renderRunAiSummaryCard(runId, entry, nowEpoch, { compact = false } = {}) {
  const st = entry && typeof entry === "object" ? entry : {};
  const loading = Boolean(st.loading);
  const data = st.data && typeof st.data === "object" ? st.data : null;
  const summary = data && data.summary && typeof data.summary === "object" ? data.summary : null;
  const hasSummary = Boolean(summary);
  const stale = Boolean(data && data.stale);
  const modelUsed = data && data.model_used ? String(data.model_used) : "";
  const genAt = data && typeof data.generated_at === "number" ? data.generated_at : null;
  const latencyStr = data && typeof data.latency_s === "number" && data.latency_s > 0 ? `${data.latency_s.toFixed(1)}s` : "";

  const metaBits = [];
  if (modelUsed) metaBits.push(`<span class="ai-sum-badge mono">${escapeHtml(modelUsed)}</span>`);
  if (genAt) {
    metaBits.push(
      `<span class="t-dim mono" title="${escapeHtml(fmtEpoch(genAt, true))}">${escapeHtml(fmtRelativeAgo(genAt, nowEpoch))}${latencyStr ? ` · ${escapeHtml(latencyStr)}` : ""}</span>`
    );
  }
  if (stale) {
    metaBits.push(`<span class="ai-sum-stale mono">有新进展可刷新</span>`);
  }

  const actionBtn = loading
    ? `<button class="bs-btn is-primary" type="button" disabled>总结生成中…</button>`
    : hasSummary
      ? `<button class="bs-btn ${stale ? "is-primary" : ""}" type="button" data-run-ai-refresh="${escapeHtml(runId)}">刷新总结</button>`
      : `<button class="bs-btn is-primary" type="button" data-run-ai-generate="${escapeHtml(runId)}">AI 总结进度</button>`;

  const closeBtn = compact
    ? `<button class="bs-btn" type="button" data-gen2-ai-toggle="${escapeHtml(runId)}">收起</button>`
    : "";

  let bodyHtml = "";
  if (loading && !hasSummary) {
    bodyHtml = `<div class="ai-sum-loading mono">正在读取只读状态与 NOTES/收据，调用轻量模型生成中文进度总结…</div>`;
  } else if (st.error && !hasSummary) {
    bodyHtml = `<div class="ai-sum-err mono">${escapeHtml(aiErrorMessage(st.error))}</div>`;
  } else if (hasSummary) {
    const tone = aiHealthTone(summary.health);
    const progList = Array.isArray(summary.progress_and_findings) ? summary.progress_and_findings : [];
    const riskList = Array.isArray(summary.risks_and_blockers) ? summary.risks_and_blockers : [];
    bodyHtml = `
      ${st.error ? `<div class="ai-sum-err mono" style="margin-bottom:8px;">${escapeHtml(aiErrorMessage(st.error))}</div>` : ""}
      ${loading ? `<div class="ai-sum-loading mono" style="margin-bottom:8px;">正在刷新最新进度总结…</div>` : ""}
      <div class="ai-sum-headline-row">
        <span class="ai-sum-pill ${tone} mono">${escapeHtml(summary.health_label || summary.health || "状态未知")}</span>
        <p class="ai-sum-headline">${escapeHtml(summary.headline || "")}</p>
      </div>
      <div class="ai-sum-grid">
        <div class="ai-sum-block">
          <div class="ai-sum-k mono">当前正在做</div>
          <div class="ai-sum-v">${escapeHtml(summary.current_work || "—")}</div>
        </div>
        <div class="ai-sum-block">
          <div class="ai-sum-k mono">下一步关注</div>
          <div class="ai-sum-v">${escapeHtml(summary.watch_next || "—")}</div>
        </div>
        <div class="ai-sum-block">
          <div class="ai-sum-k mono">进展与发现</div>
          <ul class="ai-sum-ul">
            ${progList.map((x) => `<li>${escapeHtml(x)}</li>`).join("") || `<li class="t-dim">暂无要点</li>`}
          </ul>
        </div>
        <div class="ai-sum-block">
          <div class="ai-sum-k mono">风险与卡点</div>
          ${
            riskList.length
              ? `<ul class="ai-sum-ul is-risk">${riskList.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>`
              : `<div class="ai-sum-v t-dim">暂无明显风险或阻塞项</div>`
          }
        </div>
      </div>`;
  } else if (!compact) {
    bodyHtml = `<div class="ai-sum-empty t-dim">按需调用轻量模型总结该实验的当前阶段、分数趋势、已证伪路线与风险（只读不干扰在跑任务）。</div>`;
  }

  return `
    <section class="${compact ? "ai-sum-card is-compact" : "plate ai-sum-card"}">
      <div class="ai-sum-head">
        <div class="ai-sum-title-wrap">
          <span class="ai-sum-title">AI 进度与轨迹总结</span>
          ${metaBits.join("")}
        </div>
        <div class="ai-sum-actions">
          ${actionBtn}
          ${closeBtn}
        </div>
      </div>
      ${bodyHtml}
    </section>`;
}

export function renderOverviewRunningAiSummaryCard(ovAi, nowEpoch) {
  if (!ovAi || (!ovAi.loading && !ovAi.error && !ovAi.data)) return "";
  const loading = Boolean(ovAi.loading);
  const data = ovAi.data && typeof ovAi.data === "object" ? ovAi.data : null;
  const collapsed = Boolean(ovAi.collapsed);
  const runs = data && Array.isArray(data.runs) ? data.runs : [];
  const genAt = data && typeof data.generated_at === "number" ? data.generated_at : null;
  const modelUsed = data && data.model_used ? String(data.model_used) : "";
  const latencyStr = data && typeof data.latency_s === "number" && data.latency_s > 0 ? `${data.latency_s.toFixed(1)}s` : "";

  const metaBits = [];
  if (data && typeof data.active_count === "number") {
    metaBits.push(`<span class="t-dim mono">${escapeHtml(String(data.active_count))} 路在跑</span>`);
  }
  if (modelUsed) metaBits.push(`<span class="ai-sum-badge mono">${escapeHtml(modelUsed)}</span>`);
  if (genAt) {
    metaBits.push(
      `<span class="t-dim mono" title="${escapeHtml(fmtEpoch(genAt, true))}">${escapeHtml(fmtRelativeAgo(genAt, nowEpoch))}${latencyStr ? ` · ${escapeHtml(latencyStr)}` : ""}</span>`
    );
  }
  if (data && data.cached) {
    metaBits.push(`<span class="t-dim mono">缓存命中</span>`);
  }

  let bodyHtml = "";
  if (!collapsed) {
    if (loading && !data) {
      bodyHtml = `<div class="ai-sum-loading mono">正在汇总全部运行中 Ouroboros 实验的进展与风险…</div>`;
    } else if (ovAi.error && !data) {
      bodyHtml = `<div class="ai-sum-err mono">${escapeHtml(aiErrorMessage(ovAi.error))}</div>`;
    } else if (data) {
      const rowsHtml = runs
        .map((r) => {
          const tone = aiHealthTone(r.health);
          const scoreBit = isNum(r.dev_score) ? `DEV ${fmtScore(r.dev_score)}` : "";
          const costBit = isNum(r.usd_spent) ? `$${r.usd_spent.toFixed(2)}` : "";
          const remBit = isNum(r.remaining_sec) ? `剩 ${fmtDuration(r.remaining_sec)}` : "";
          const metricLine = [scoreBit, costBit, remBit].filter(Boolean).join(" · ");
          return `
            <div class="ai-ov-item">
              <div class="ai-ov-item-top">
                <span class="ai-sum-pill ${tone} mono">${escapeHtml(r.health_label || r.health || "—")}</span>
                <strong class="ai-ov-rid mono">${escapeHtml(r.run_id || "")}</strong>
                ${r.competition ? `<span class="t-dim mono">${escapeHtml(shortComp(r.competition))}</span>` : ""}
                ${metricLine ? `<span class="ai-ov-metrics mono">${escapeHtml(metricLine)}</span>` : ""}
              </div>
              <div class="ai-ov-item-body">
                <span>${escapeHtml(r.headline || "")}</span>
                ${r.watch_next ? `<span class="ai-ov-watch"> · 关注：${escapeHtml(r.watch_next)}</span>` : ""}
              </div>
            </div>`;
        })
        .join("");
      bodyHtml = `
        ${ovAi.error ? `<div class="ai-sum-err mono" style="margin-bottom:8px;">${escapeHtml(aiErrorMessage(ovAi.error))}</div>` : ""}
        ${loading ? `<div class="ai-sum-loading mono" style="margin-bottom:8px;">正在刷新全局汇总…</div>` : ""}
        <p class="ai-ov-digest">${escapeHtml(data.digest || "")}</p>
        ${rowsHtml ? `<div class="ai-ov-list">${rowsHtml}</div>` : ""}`;
    }
  }

  return `
    <div class="plate ai-sum-card ai-ov-card">
      <div class="ai-sum-head">
        <div class="ai-sum-title-wrap">
          <span class="ai-sum-title">在跑实验 AI 全局简报</span>
          ${metaBits.join("")}
        </div>
        <div class="ai-sum-actions">
          <button class="bs-btn" type="button" data-overview-running-ai="refresh" ${loading ? "disabled" : ""}>${loading ? "汇总中…" : "刷新汇总"}</button>
          <button class="bs-btn" type="button" data-overview-running-ai-toggle="1">${collapsed ? "展开" : "收起"}</button>
        </div>
      </div>
      ${bodyHtml}
    </div>`;
}

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function fmtHoursLeft(h) {
  if (!isNum(h)) return "—";
  if (h <= 0) return "已截榜";
  if (h < 24) return `${h.toFixed(1)}h`;
  return `${(h / 24).toFixed(1).replace(/\.0$/, "")}d`;
}

function guardLightCls(state) {
  if (state === "crit") return "is-crit";
  if (state === "warn") return "is-warn";
  if (state === "ok") return "is-ok";
  return "is-na";
}

export function eval4Lights(item) {
  const hetero =
    item.heterogeneous_pair_ok === true
      ? { cls: "ok", txt: "异质双选 ✓" }
      : item.heterogeneous_pair_ok === false
        ? { cls: isNum(item.hours_to_deadline) && item.hours_to_deadline <= 24 ? "crit" : "warn", txt: "同指纹风险 !" }
        : { cls: "na", txt: "异质双选 待核" };

  const ms = String(
    item.manual_selection_status ||
      item.final_selection_status ||
      (item.final_selection && item.final_selection.status) ||
      "not_applicable"
  ).trim();
  const fsWarnings = Array.isArray(item.final_selection_warnings)
    ? item.final_selection_warnings
    : Array.isArray(item.warnings)
      ? item.warnings
      : item.final_selection && Array.isArray(item.final_selection.warnings)
        ? item.final_selection.warnings
        : [];
  const manualTip = fsWarnings.length ? fsWarnings.join("；") : "";
  const manual =
    ms === "confirmed"
      ? { cls: "ok", txt: "手动勾选 ✓", tip: manualTip }
      : ms === "critical_6h"
        ? { cls: "crit", txt: "6h 急需勾选!", tip: manualTip }
        : ms === "urgent_24h"
          ? { cls: "crit", txt: "24h 待勾选!", tip: manualTip }
          : ms === "pending_manual_confirmation"
            ? { cls: isNum(item.hours_to_deadline) && item.hours_to_deadline <= 168 ? "warn" : "na", txt: "待手动勾选", tip: manualTip }
            : ms === "unknown"
              ? { cls: "warn", txt: "终选 未知/待核", tip: manualTip || "缺少截榜时间或终选证据，请人工核对" }
              : ms === "not_applicable"
                ? { cls: "na", txt: "终选 无需", tip: manualTip }
                : { cls: "warn", txt: `终选 ${ms}`, tip: manualTip };

  const probe =
    item.deploy_probe_ok === true
      ? { cls: "ok", txt: "部署门禁 ✓" }
      : item.deploy_probe_ok === false
        ? { cls: "warn", txt: "部署门禁 ✗" }
        : { cls: "na", txt: "部署门禁 —" };

  const breaker = item.circuit_breaker_open
    ? { cls: "crit", txt: `熔断触发${item.circuit_breaker_reason ? `: ${item.circuit_breaker_reason}` : "!"}` }
    : { cls: "ok", txt: "熔断风控 正常" };

  return { hetero, manual, probe, breaker };
}

export function renderDeliveryGuardStrip(deliveryGuard, mode = "full") {
  if (!deliveryGuard || !deliveryGuard.summary) return "";
  const sum = deliveryGuard.summary;
  const items = Array.isArray(deliveryGuard.items) ? deliveryGuard.items : [];

  const heteroTopCls = sum.duplicate_fp_count > 0 ? "is-warn" : "is-ok";
  const manualTopCls = sum.urgent_manual_count > 0 ? "is-crit" : "is-ok";
  const probeTopCls = sum.probe_failed_count > 0 ? "is-warn" : "is-ok";
  const cbTopCls = sum.circuit_breakers_open > 0 ? "is-crit" : "is-ok";

  const topLightsHtml = `
    <div class="dg-lights-bar mono">
      <div class="dg-light-card ${heteroTopCls}">
        <span class="dg-dot"></span>
        <span class="dg-lbl">异质双选 (防同指纹)</span>
        <strong class="dg-val">${sum.duplicate_fp_count > 0 ? `${sum.duplicate_fp_count} 项同指纹` : "无冲突"}</strong>
      </div>
      <div class="dg-light-card ${manualTopCls}">
        <span class="dg-dot"></span>
        <span class="dg-lbl">平台手动勾选</span>
        <strong class="dg-val">${sum.urgent_manual_count > 0 ? `${sum.urgent_manual_count} 项 <24h` : "无24h告警"}</strong>
      </div>
      <div class="dg-light-card ${probeTopCls}">
        <span class="dg-dot"></span>
        <span class="dg-lbl">部署一致性门禁</span>
        <strong class="dg-val">${sum.probe_failed_count > 0 ? `${sum.probe_failed_count} 项未过` : "门禁正常"}</strong>
      </div>
      <div class="dg-light-card ${cbTopCls}">
        <span class="dg-dot"></span>
        <span class="dg-lbl">撤销/409 熔断风控</span>
        <strong class="dg-val">${sum.circuit_breakers_open > 0 ? `${sum.circuit_breakers_open} 路熔断!` : "0 熔断"}</strong>
      </div>
    </div>`;

  if (mode === "compact") {
    const flagged = items.filter((x) => x.overall_level !== "ok").slice(0, 4);
    if (!flagged.length) return "";
    return `
      <section class="dg-sec dg-compact">
        <div class="dg-head mono">
          <span class="dg-title">交卷保底 · 防乌龙红绿灯</span>
          <span class="t-dim">${sum.crit_count} 紧急 · ${sum.warn_count} 待核 · 详见「提交」页</span>
        </div>
        ${topLightsHtml}
      </section>`;
  }

  const visibleRows = items.slice(0, 12);
  const rowsHtml = visibleRows
    .map((it) => {
      const l = eval4Lights(it);
      const name = it.scope === "gen2_run" ? it.run_id : shortComp(it.competition);
      const subUrl = it.submissions_url
        ? `<a class="dg-link mono" href="${escapeHtml(it.submissions_url)}" target="_blank" rel="noopener noreferrer">Submissions ↗</a>`
        : "";
      return `
        <tr class="dg-row ${guardLightCls(it.overall_level)}">
          <td class="mono"><strong>${escapeHtml(name)}</strong>${it.scope === "gen2_run" ? ` <span class="dg-scope">Ouroboros</span>` : ""}</td>
          <td class="mono">${escapeHtml(fmtHoursLeft(it.hours_to_deadline))}</td>
          <td><span class="dg-pill ${guardLightCls(l.hetero.cls)} mono">${escapeHtml(l.hetero.txt)}</span></td>
          <td><span class="dg-pill ${guardLightCls(l.manual.cls)} mono"${l.manual.tip ? ` title="${escapeHtml(l.manual.tip)}"` : ""}>${escapeHtml(l.manual.txt)}</span></td>
          <td><span class="dg-pill ${guardLightCls(l.probe.cls)} mono">${escapeHtml(l.probe.txt)}</span></td>
          <td><span class="dg-pill ${guardLightCls(l.breaker.cls)} mono">${escapeHtml(l.breaker.txt)}</span></td>
          <td class="num">${subUrl}</td>
        </tr>`;
    })
    .join("");

  return `
    <section class="sec-block dg-sec">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>交卷保底 · 防乌龙红绿灯</span>
          <span class="sec-count mono">${sum.crit_count} 紧急 · ${sum.warn_count} 提醒 · ${sum.ok_count} 正常</span>
        </h2>
      </div>
      <div class="plate dg-plate">
        ${topLightsHtml}
        ${
          rowsHtml
            ? `
          <div class="table-wrap">
            <table class="dg-table">
              <thead>
                <tr>
                  <th>赛题 / Ouroboros 运行</th>
                  <th>距截榜</th>
                  <th>异质双选</th>
                  <th>手动勾选</th>
                  <th>部署门禁</th>
                  <th>熔断风控</th>
                  <th class="num">直达</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>`
            : ""
        }
      </div>
    </section>`;
}

export function renderGen2RunsSection(
  gen2Runs,
  nowEpoch,
  { title = "Ouroboros / Pi 1.8.0 实跑直显", maxItems = 12, collapseFinished = false, finishedOpen = false, uiState = null } = {}
) {
  const allRuns = Array.isArray(gen2Runs) ? gen2Runs : [];
  if (!allRuns.length) return "";

  const liveRuns = allRuns.filter((r) => getGen2LifecycleInfo(r).isActive);
  const finishedRuns = allRuns.filter((r) => !getGen2LifecycleInfo(r).isActive);
  const aiMap = (uiState && uiState.runAiSummaryCache) || {};
  const ovAi = (uiState && uiState.overviewRunningAiSummary) || null;
  const ovAiLoading = Boolean(ovAi && ovAi.loading);
  const ovAiBtn = liveRuns.length
    ? `<button class="bs-btn is-primary" type="button" data-overview-running-ai="generate" ${ovAiLoading ? "disabled" : ""}>${ovAiLoading ? "AI 汇总中…" : "AI 一键汇总在跑实验"}</button>`
    : "";
  const ovAiCardHtml = renderOverviewRunningAiSummaryCard(ovAi, nowEpoch);

  const renderCard = (r) => {
    const lc = getGen2LifecycleInfo(r);
    const isLive = lc.isActive;
    const cost = r.cost_summary || {};
    const quota = r.subscription_quota || {};
    const champ = r.dev_champion && typeof r.dev_champion === "object" ? r.dev_champion : null;
    const notes = r.notes || {};
    const breaker = r.submit_circuit_breaker || {};
    const toolErrs = r.tool_errors && typeof r.tool_errors === "object" ? r.tool_errors : {};
    const toolErrCount = Object.values(toolErrs).reduce((a, b) => a + (Number(b) || 0), 0);
    const costErrors = Number(cost.errors || 0);
    const fsStatus = String(r.final_selection_status || (r.final_selection && r.final_selection.status) || "").trim();
    const fsWarnings =
      r.final_selection && Array.isArray(r.final_selection.warnings) ? r.final_selection.warnings : [];
    const fsHasUrgent = fsStatus === "critical_6h" || fsStatus === "urgent_24h" || fsStatus === "unknown";
    const hasRisk = Boolean(
      breaker.open ||
        r.last_error ||
        toolErrCount > 0 ||
        costErrors > 0 ||
        quota.low ||
        quota.pause_until ||
        lc.heartbeatStale ||
        (lc.isCrashed && lc.holdsGpuLease) ||
        fsHasUrgent ||
        fsWarnings.length > 0
    );

    const channelMode =
      cost.upstream_mode === "subscription"
        ? "订阅通道"
        : cost.upstream_mode
          ? `网关(${cost.upstream_mode})`
          : "未标通道";
    const quotaPct = isNum(quota.used_percent) ? `${Math.round(quota.used_percent)}%` : null;
    const spentStr = isNum(cost.usd_spent)
      ? isNum(cost.usd_budget) && cost.usd_budget > 0
        ? `$${cost.usd_spent.toFixed(2)}/$${cost.usd_budget.toFixed(0)}`
        : `$${cost.usd_spent.toFixed(2)}`
      : "—";
    const tokTotal = (Number(cost.input_tokens) || 0) + (Number(cost.output_tokens) || 0);

    const gpuTag = r.worker
      ? `${r.worker}${Array.isArray(r.gpu_indices) && r.gpu_indices.length ? `#${r.gpu_indices.join(",")}` : r.gpus ? `·${r.gpus}卡` : ""}`
      : "";
    const remTxt =
      isLive && isNum(r.remaining_sec) ? `剩 ${fmtDuration(r.remaining_sec)}` : fmtRelativeAgo(r.updated_at, nowEpoch);
    const eq = r.eval_queue && typeof r.eval_queue === "object" ? r.eval_queue : {};
    const eqParts = [];
    if (eq.scored) eqParts.push(`${eq.scored}完`);
    if (eq.running) eqParts.push(`${eq.running}跑`);
    if (eq.queued) eqParts.push(`${eq.queued}队`);

    const probeBadge =
      champ && champ.delivery_probe_ok === true
        ? `<span class="g2-badge is-ok mono">部署门禁 ✓</span>`
        : champ && champ.delivery_probe_ok === false
          ? `<span class="g2-badge is-warn mono" title="${escapeHtml(champ.failure_reason || "")}">部署门禁 ✗</span>`
          : "";

    const lifecycleBadges = [
      lc.isWaiting ? `<span class="g2-badge is-warn mono">${escapeHtml(lc.waitingLabel)}</span>` : "",
      lc.isFollowup && lc.isBoxStopped && !lc.holdsGpuLease
        ? `<span class="g2-badge mono" title="platform_followup 已停箱但仍处于平台跟进活跃态，不占卡">已停箱·不占卡</span>`
        : "",
    ]
      .filter(Boolean)
      .join("");

    const fsTip = fsWarnings.join("；");
    const riskBadges = [
      breaker.open
        ? `<span class="g2-badge is-crit mono">熔断 OPEN · ${escapeHtml(breaker.reason || "409/撤销")}</span>`
        : "",
      fsStatus === "critical_6h"
        ? `<span class="g2-badge is-crit mono"${fsTip ? ` title="${escapeHtml(fsTip)}"` : ""}>6h 急需终选!</span>`
        : fsStatus === "urgent_24h"
          ? `<span class="g2-badge is-crit mono"${fsTip ? ` title="${escapeHtml(fsTip)}"` : ""}>24h 待终选!</span>`
          : fsStatus === "unknown"
            ? `<span class="g2-badge is-warn mono" title="${escapeHtml(fsTip || "缺截榜时间，终选状态未知")}">终选待核(未知)</span>`
            : "",
      fsWarnings.length && !fsHasUrgent
        ? `<span class="g2-badge is-warn mono" title="${escapeHtml(fsTip)}">终选提示</span>`
        : "",
      lc.isActive && lc.heartbeatStale ? `<span class="g2-badge is-warn mono">心跳延迟</span>` : "",
      lc.isCrashed && lc.holdsGpuLease ? `<span class="g2-badge is-crit mono">仍占卡(待确认)</span>` : "",
      quota.pause_until ? `<span class="g2-badge is-warn mono">配额暂停</span>` : "",
      quota.low ? `<span class="g2-badge is-warn mono">配额偏低</span>` : "",
      costErrors > 0 ? `<span class="g2-badge is-crit mono">API报错 ×${costErrors}</span>` : "",
      toolErrCount > 0 ? `<span class="g2-badge is-warn mono">工具报错 ×${toolErrCount}</span>` : "",
      r.last_error ? `<span class="g2-badge is-crit mono">${escapeHtml(String(r.last_error).slice(0, 48))}</span>` : "",
    ]
      .filter(Boolean)
      .join("");

    const notesLines = Number.isFinite(Number(notes.lines)) ? Number(notes.lines) : 0;
    const notesBtn = notes.exists
      ? `<button class="bs-btn ${isLive ? "is-primary" : ""}" type="button" data-open-gen2-notes="${escapeHtml(r.run_id)}">阅读 NOTES.md (${escapeHtml(String(notesLines))}L${notes.latest_heading ? ` · ${escapeHtml(String(notes.latest_heading).slice(0, 18))}` : ""})</button>`
      : `<span class="g2-dim mono">暂无 NOTES.md</span>`;
    const bundleBtn = `<button class="bs-btn" type="button" data-open-gen2-bundle="${escapeHtml(r.run_id)}">资源包/调研</button>`;
    const runAiEntry = aiMap[r.run_id] || null;
    const runAiOpen = Boolean(runAiEntry && (runAiEntry.open || runAiEntry.loading));
    const runAiBtn = `<button class="bs-btn ${runAiOpen ? "is-primary" : ""}" type="button" data-gen2-ai-toggle="${escapeHtml(r.run_id)}">${runAiEntry && runAiEntry.loading ? "AI 总结中…" : runAiOpen ? "收起 AI 总结" : "AI 总结进度"}</button>`;
    const runAiPanelHtml = runAiOpen ? renderRunAiSummaryCard(r.run_id, runAiEntry, nowEpoch, { compact: true }) : "";

    const runLine = inferGen2Line(r);
    const isRealLine = runLine === "kaggle" || runLine === "darvin";
    const quickLauncherBtns = isRealLine
      ? [
          isLive
            ? `<button class="bs-btn" type="button" data-launcher-action="note" data-launcher-run="${escapeHtml(r.run_id)}" data-launcher-line="${escapeHtml(runLine)}" data-launcher-comp="${escapeHtml(r.competition || "")}">发便签</button>`
            : "",
          isLive
            ? `<button class="bs-btn" type="button" data-launcher-action="context_reset" data-launcher-run="${escapeHtml(r.run_id)}" data-launcher-line="${escapeHtml(runLine)}" data-launcher-comp="${escapeHtml(r.competition || "")}" title="查看换代状态或安全清空对话（仅新版托管运行支持）">清空对话</button>`
            : "",
          isLive
            ? `<button class="bs-btn is-danger" type="button" data-launcher-action="stop" data-launcher-run="${escapeHtml(r.run_id)}" data-launcher-line="${escapeHtml(runLine)}" data-launcher-comp="${escapeHtml(r.competition || "")}">安全停止</button>`
            : "",
          `<button class="bs-btn" type="button" data-launcher-action="${!lc.isCompleted && !isLive ? "resume" : "fresh"}" data-launcher-run="${escapeHtml(r.run_id)}" data-launcher-line="${escapeHtml(runLine)}" data-launcher-comp="${escapeHtml(r.competition || "")}">续跑/新开</button>`,
        ]
          .filter(Boolean)
          .join("")
      : "";

    return `
      <article class="g2-card ${isLive ? "is-live" : ""} ${hasRisk ? "is-risk" : ""}">
        <div class="g2-card-top">
          <div class="g2-id">
            <span class="g2-phase mono ${lc.phaseTone}">${isLive ? '<i class="live-mini-dot"></i>' : ""}${escapeHtml(r.phase)}</span>
            ${lifecycleBadges}
            <strong class="g2-run-id mono">${escapeHtml(r.run_id)}</strong>
            ${experimentLink(r, runLine)}
            <span class="g2-comp mono">${escapeHtml(shortComp(r.competition))}</span>
            <span class="g2-mode mono">${escapeHtml(r.mode)}</span>
            ${gpuTag && !(lc.isFollowup && lc.isBoxStopped && !lc.holdsGpuLease) ? `<span class="g2-gpu mono">${escapeHtml(gpuTag)}</span>` : ""}
            ${r.container_name ? `<span class="g2-dim mono">${escapeHtml(r.container_name)}</span>` : ""}
          </div>
          <div class="g2-top-right mono">
            <span>${escapeHtml(remTxt)}</span>
          </div>
        </div>

        <div class="g2-card-mid">
          <div class="g2-score-box">
            <span class="g2-lbl mono">DEV 最优</span>
            ${(() => {
              const sc = extractGen2Scores(r);
              return `<strong class="g2-score mono">${sc.devScore !== null ? escapeHtml(fmtScore(sc.devScore)) : "—"}</strong>
            ${sc.lbScore !== null ? `<span class="g2-lb mono">LB ${escapeHtml(fmtScore(sc.lbScore))}</span>` : ""}`;
            })()}
            ${probeBadge}
            ${eqParts.length ? `<span class="g2-dim mono">eval ${escapeHtml(eqParts.join("/"))}</span>` : ""}
          </div>

          <div class="g2-money-bar mono">
            <span class="g2-chan ${cost.upstream_mode === "subscription" ? "is-sub" : "is-gw"}">${escapeHtml(channelMode)}</span>
            ${cost.model ? `<span>${escapeHtml(cost.model)}</span>` : ""}
            ${quotaPct ? `<span class="${quota.low || Number(quota.used_percent) >= 80 ? "is-warn-txt" : ""}">配额 ${escapeHtml(quotaPct)}</span>` : ""}
            <span>费用 ${escapeHtml(spentStr)}</span>
            ${isNum(cost.requests) ? `<span>${escapeHtml(fmtCount(cost.requests))} req</span>` : ""}
            ${tokTotal > 0 ? `<span>${escapeHtml(fmtTokens(tokTotal))} tok</span>` : ""}
          </div>
          ${(() => {
            const pr = r.pool_routing && typeof r.pool_routing === "object" ? r.pool_routing : null;
            const prs = r.pool_routing_stats && typeof r.pool_routing_stats === "object" ? r.pool_routing_stats : null;
            if (!pr && !prs) return "";
            const chips = [];
            if (pr) {
              const res = isNum(pr.personal_reserve_credits) ? pr.personal_reserve_credits : defaultQuotaReserve(pr.window_kind);
              const roles = pr.roles || {};
              const subM = roles.subagent && roles.subagent.route_mode ? `副手:${roles.subagent.route_mode}` : "";
              const vjM = roles.visual_judge && roles.visual_judge.route_mode ? `裁判:${roles.visual_judge.route_mode}` : "";
              const modeDesc = [subM, vjM].filter(Boolean).join(" · ") || "pool_routing";
              chips.push(`<span class="g2-pool-badge">分流 ${escapeHtml(modeDesc)} · 留底 ${escapeHtml(String(res))}</span>`);
            }
            if (prs) {
              const bpObj = prs.by_pool && typeof prs.by_pool === "object" ? prs.by_pool : null;
              const cbpObj = prs.calls_by_pool && typeof prs.calls_by_pool === "object" ? prs.calls_by_pool : {};
              const poolCount = (pid) => {
                if (bpObj && bpObj[pid] && typeof bpObj[pid] === "object" && bpObj[pid].requests !== undefined) {
                  return Number(bpObj[pid].requests || 0);
                }
                return Number(cbpObj[pid] || 0);
              };
              const pBits = [];
              const cntA = poolCount("personal");
              const cntB = poolCount("rsi_api");
              const cntC = poolCount("subscription");
              if (cntA > 0) pBits.push(`A:${cntA}`);
              if (cntB > 0) pBits.push(`B:${cntB}`);
              if (cntC > 0) pBits.push(`C:${cntC}`);
              if (pBits.length) {
                chips.push(`<span class="g2-pool-badge">通道 ${escapeHtml(pBits.join(" / "))}</span>`);
              }
              let fbCnt = Number(prs.fallbacks ?? prs.total_fallbacks ?? 0);
              let lastReason = prs.last_fallback_reason || "";
              if (prs.by_role && typeof prs.by_role === "object") {
                let roleFbSum = 0;
                for (const rdoc of Object.values(prs.by_role)) {
                  if (!rdoc || typeof rdoc !== "object") continue;
                  roleFbSum += Number(rdoc.fallbacks || 0);
                  if (!lastReason && rdoc.last_fallback_reason) lastReason = String(rdoc.last_fallback_reason);
                }
                if (prs.fallbacks === undefined && prs.total_fallbacks === undefined) {
                  fbCnt = roleFbSum;
                }
              }
              if (fbCnt > 0) {
                const reason = lastReason ? ` (${lastReason})` : "";
                chips.push(`<span class="g2-pool-badge is-fallback">回退 ×${escapeHtml(String(fbCnt))}${escapeHtml(reason)}</span>`);
              }
            }
            return chips.length ? `<div class="g2-pool-row mono">${chips.join("")}</div>` : "";
          })()}
        </div>

        ${riskBadges ? `<div class="g2-risk-row">${riskBadges}</div>` : ""}

        <div class="g2-card-foot">
          <span class="g2-summary-txt mono">${escapeHtml(r.summary_text || "")}</span>
          <div class="g2-actions">${runAiBtn}${quickLauncherBtns}${bundleBtn}${notesBtn}</div>
        </div>
        ${runAiPanelHtml}
      </article>`;
  };

  if (!collapseFinished) {
    const list = allRuns.slice(0, maxItems);
    const activeCnt = list.filter((r) => getGen2LifecycleInfo(r).isActive).length;
    return `
      <section class="sec-block g2-sec">
        <div class="sec-head">
          <h2 class="sec-title">
            <span>${escapeHtml(title)}</span>
            <span class="sec-count mono">${activeCnt} 路运行中 · 共 ${list.length} 条 · /mnt/zt/disk4</span>
          </h2>
          ${ovAiBtn ? `<div class="sec-head-acts">${ovAiBtn}</div>` : ""}
        </div>
        ${ovAiCardHtml}
        <div class="g2-list">${list.map(renderCard).join("")}</div>
      </section>`;
  }

  const liveList = liveRuns.slice(0, maxItems);
  const finishedList = finishedRuns.slice(0, maxItems);
  const doneCnt = finishedRuns.filter((r) => getGen2LifecycleInfo(r).isCompleted).length;
  const errCnt = finishedRuns.length - doneCnt;
  const liveHtml = liveList.length ? `<div class="g2-list">${liveList.map(renderCard).join("")}</div>` : "";
  const finishedDrawer = finishedList.length
    ? `
      <div class="hv-pending-wrap" style="margin-top:${liveList.length ? "8px" : "0"};border:1px solid var(--rb-line, #262626);">
        <button class="hv-pending-bar" type="button" id="btn-toggle-gen2-finished" aria-expanded="${finishedOpen ? "true" : "false"}">
          <span class="mono">已结束 Ouroboros 实跑 · ${finishedList.length} 条（已完成 ${doneCnt}${errCnt ? ` · 异常/中断 ${errCnt}` : ""}，点击${finishedOpen ? "收起" : "查看"}）</span>
          <span class="mono">${finishedOpen ? "▲" : "▼"}</span>
        </button>
        ${finishedOpen ? `<div class="g2-list" style="padding:8px;">${finishedList.map(renderCard).join("")}</div>` : ""}
      </div>`
    : "";

  return `
    <section class="sec-block g2-sec">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>${escapeHtml(title)}</span>
          <span class="sec-count mono">${liveRuns.length} 路运行中${finishedRuns.length ? ` · ${finishedRuns.length} 已结束` : ""} · /mnt/zt/disk4</span>
        </h2>
        ${ovAiBtn ? `<div class="sec-head-acts">${ovAiBtn}</div>` : ""}
      </div>
      ${ovAiCardHtml}
      ${liveHtml}
      ${finishedDrawer}
    </section>`;
}

export function renderDarvinLineView(darvinData, gen2Runs, uiState, nowEpoch) {
  const boards = (darvinData && Array.isArray(darvinData.boards) && darvinData.boards) || [];
  const evidence = (darvinData && Array.isArray(darvinData.disk4_evidence) && darvinData.disk4_evidence) || [];
  const openSlug = uiState.darvinOpenSlug || null;

  const cols =
    typeof window !== "undefined"
      ? window.innerWidth <= 560
        ? 1
        : window.innerWidth <= 960
          ? 2
          : 3
      : 3;

  const parts = [];
  let rowOpen = [];
  boards.forEach((b, idx) => {
    const isOpen = openSlug === b.slug;
    const score = isNum(b.best_score) ? b.best_score : b.online_best && isNum(b.online_best.score) ? b.online_best.score : null;
    const scoreStr = score !== null ? fmtCompactScore(score) : b.round2_submission ? "已提R2" : "待评测";
    const onlineSc = b.online_best && isNum(b.online_best.score) ? b.online_best.score : null;
    let deltaTxt = b.latest_job_status || (b.round2_submission ? `提交 #${b.round2_submission.submission_id}` : "待启动");
    let deltaMuted = true;
    if (score !== null && onlineSc !== null && score > onlineSc + 1e-6) {
      deltaTxt = `+${fmtCompactScore(score - onlineSc)} 破线上`;
      deltaMuted = false;
    } else if (b.active_jobs > 0) {
      deltaTxt = `${b.active_jobs} 评测中`;
      deltaMuted = false;
    } else if (b.succeeded_jobs > 0) {
      deltaTxt = `${b.succeeded_jobs}/${b.job_count} 成功`;
      deltaMuted = false;
    }
    const subLine = [
      b.subnet_id ? `#${b.subnet_id}` : "",
      b.candidate_count ? `${b.candidate_count}候选·${b.binding_count}绑` : `${(b.ledger_runs || []).length} 账本`,
      onlineSc !== null ? `线上 ${fmtCompactScore(onlineSc)}` : "",
    ]
      .filter(Boolean)
      .join(" · ");

    parts.push(`
      <div class="bs-cell ${isOpen ? "is-open" : ""}" data-darvin-toggle="${escapeHtml(b.slug)}" role="button" tabindex="0" aria-expanded="${isOpen ? "true" : "false"}">
        <div class="bs-top">
          <span class="bs-name-wrap">
            <span class="bs-name">${escapeHtml(b.slug)}</span>
            ${b.subnet_id ? `<span class="bs-tag-dim">#${escapeHtml(b.subnet_id)}</span>` : ""}
          </span>
          <span class="bs-delta ${deltaMuted ? "is-muted" : ""}">${escapeHtml(deltaTxt)}</span>
        </div>
        <div class="bs-num">${escapeHtml(scoreStr)}</div>
        <div class="bs-foot">
          <span class="bs-sub">${escapeHtml(subLine || b.title)}</span>
          <span class="bs-tag-dim">${isOpen ? "收起" : "看账本"}</span>
        </div>
      </div>`);

    if (isOpen) rowOpen.push(b);
    if (((idx + 1) % cols === 0 || idx === boards.length - 1) && rowOpen.length) {
      for (const item of rowOpen) {
        const r2 = item.round2_submission;
        const runsRows = (item.ledger_runs || [])
          .map(
            (lr) => `
            <tr>
              <td>${escapeHtml(lr.run_name)}</td>
              <td>${escapeHtml(lr.candidates)} / ${escapeHtml(lr.bindings)}</td>
              <td>${escapeHtml(lr.jobs)}</td>
              <td class="bs-accent">${lr.best_score != null ? escapeHtml(fmtScore(lr.best_score)) : "—"}</td>
              <td>${escapeHtml(lr.latest_status || "—")}</td>
            </tr>`
          )
          .join("");
        parts.push(`
          <div class="bs-cell-drawer">
            <div class="bs-drawer-top">
              <div class="bs-drawer-id">
                <span class="bs-drawer-title">${escapeHtml(item.title)}</span>
                <span class="bs-drawer-slug mono">${escapeHtml(item.slug)} · subnet #${escapeHtml(item.subnet_id ?? "?")}</span>
              </div>
              <button class="bs-btn" type="button" data-darvin-toggle="${escapeHtml(item.slug)}">收起 ×</button>
            </div>
            ${
              r2
                ? `<div class="bs-drawer-metrics mono">
                    <div class="bs-dm-cell"><span class="bs-dm-lbl">Round 2 提交</span><span class="bs-dm-val is-hot">#${escapeHtml(r2.submission_id)} / app ${escapeHtml(r2.model_app_id)}</span><span class="bs-dm-sub">${escapeHtml(r2.model_name || "")}</span></div>
                    <div class="bs-dm-cell"><span class="bs-dm-lbl">本地指标 (MANIFEST)</span><span class="bs-dm-val" style="font-size:12px;">${escapeHtml(r2.dev_metric || "—")}</span><span class="bs-dm-sub">commit ${escapeHtml(r2.commit || "—")}</span></div>
                    <div class="bs-dm-cell"><span class="bs-dm-lbl">账本汇总</span><span class="bs-dm-val">${item.succeeded_jobs}/${item.job_count} 成功</span><span class="bs-dm-sub">${item.candidate_count} 候选 · ${item.local_results_count} 本地记录</span></div>
                  </div>`
                : ""
            }
            ${
              runsRows
                ? `<table class="bs-gpu-table">
                    <thead><tr><th>Ledger 运行目录</th><th>候选 / 绑定</th><th>任务数</th><th>最高分</th><th>终态</th></tr></thead>
                    <tbody>${runsRows}</tbody>
                  </table>`
                : `<div class="t-dim mono">暂无 SQLite 账本任务记录</div>`
            }
          </div>`);
      }
      rowOpen = [];
    }
  });

  const evCards = evidence
    .map(
      (ev) => `
      <div class="g2-card">
        <div class="g2-card-top">
          <div class="g2-id">
            <strong class="g2-run-id mono">${escapeHtml(ev.name)}</strong>
            ${ev.has_manifest ? `<span class="g2-badge is-ok mono">EVIDENCE_MANIFEST</span>` : ""}
            ${ev.receipt_count ? `<span class="g2-badge mono">${escapeHtml(String(ev.receipt_count))} 回执</span>` : ""}
          </div>
          <span class="g2-dim mono">${escapeHtml((ev.created_utc || "").slice(0, 16))}</span>
        </div>
        <div class="g2-ev-title">${escapeHtml(ev.title)}</div>
        ${ev.excerpt ? `<div class="g2-ev-excerpt">${escapeHtml(ev.excerpt)}</div>` : ""}
      </div>`
    )
    .join("");

  return `
    <section class="bs-board-sec">
      <div class="bs-board-bar">
        <div class="bs-board-bar-left">
          <span class="sec-title"><span>Darvin 具身与 Agent 榜单</span><span class="sec-count mono">${boards.length} 榜 · SQLite 只读直连 + MANIFEST.yaml</span></span>
        </div>
      </div>
      <div class="bs-grid">${parts.join("") || '<div class="empty-box">暂未发现 Darvin 榜单配置</div>'}</div>
    </section>
    ${gen2Runs && gen2Runs.length ? renderGen2RunsSection(gen2Runs, nowEpoch, { title: "Darvin 线 Ouroboros 实跑", uiState }) : ""}
    ${
      evCards
        ? `
      <section class="sec-block g2-sec">
        <div class="sec-head">
          <h2 class="sec-title"><span>/mnt/zt/disk4/darvin-rsi 回放与 U-AB 证据</span><span class="sec-count mono">${evidence.length} 份档案</span></h2>
        </div>
        <div class="g2-list">${evCards}</div>
      </section>`
        : ""
    }`;
}

export function renderRsiResearchLineView(rsiData, gen2Runs, nowEpoch, uiState = null) {
  const campaigns = (rsiData && Array.isArray(rsiData.campaigns) && rsiData.campaigns) || [];
  const fw = (rsiData && rsiData.firewall) || null;
  const fb = (rsiData && rsiData.frozen_baselines) || null;

  const fwBar = fw
    ? `
      <div class="bs-gpu-summary-bar mono">
        <span>研究防火墙（${escapeHtml(fw.campaign_id || "rsi-research")}）· 周花费 <strong>$${escapeHtml(Number(fw.weekly_spend_usd || 0).toFixed(2))}</strong> / $${escapeHtml(Number(fw.weekly_budget_usd || 0).toFixed(0))} · Gen 跑次 <strong>${escapeHtml(String(fw.gen_runs ?? 0))}</strong> · 活榜监控 <strong>${escapeHtml(String(fw.active_deadlines ?? 0))}</strong></span>
        <span style="display:inline-flex;gap:8px;">
          <a class="bs-btn is-primary" href="#/mlebench">MLE-Bench 专题 →</a>
          <a class="bs-btn" href="#/bench/ledger">全量 Bench 总台账 →</a>
        </span>
      </div>`
    : `
      <div class="bs-gpu-summary-bar mono">
        <span>RSI 研究线 · /mnt/zt/disk4/rsi-research</span>
        <span style="display:inline-flex;gap:8px;">
          <a class="bs-btn is-primary" href="#/mlebench">MLE-Bench 专题 →</a>
          <a class="bs-btn" href="#/bench/ledger">全量 Bench 总台账 →</a>
        </span>
      </div>`;

  const campCards = campaigns
    .map(
      (c) => `
      <div class="g2-card">
        <div class="g2-card-top">
          <div class="g2-id">
            <span class="g2-phase mono">${escapeHtml(c.status || "archived")}</span>
            <strong class="g2-run-id mono">${escapeHtml(c.id)}</strong>
            ${c.has_final_report ? `<span class="g2-badge is-ok mono">FINAL_REPORT</span>` : ""}
            ${c.has_combined_12 ? `<span class="g2-badge mono">12-SLOTS</span>` : ""}
            ${c.has_proposals ? `<span class="g2-badge mono">PROPOSALS</span>` : ""}
          </div>
          <span class="g2-dim mono">${escapeHtml((c.finished_utc || "").slice(0, 16))}</span>
        </div>
        <div class="g2-ev-title">${escapeHtml(c.title)}</div>
        ${c.model || c.host ? `<div class="g2-dim mono" style="margin-bottom:4px;">${escapeHtml([c.model, c.host].filter(Boolean).join(" · "))}</div>` : ""}
        ${c.excerpt ? `<div class="g2-ev-excerpt">${escapeHtml(c.excerpt)}</div>` : ""}
      </div>`
    )
    .join("");

  const baselineRows =
    fb && Array.isArray(fb.repos) && fb.repos.length
      ? `
        <section class="sec-block">
          <div class="sec-head">
            <h2 class="sec-title"><span>冻结基线仓库快照 (FROZEN_BASELINES.json)</span><span class="sec-count mono">${escapeHtml((fb.frozen_utc || "").slice(0, 19))}</span></h2>
          </div>
          <div class="plate table-wrap">
            <table class="bs-gpu-table">
              <thead><tr><th>仓库</th><th>分支</th><th>Commit</th><th>说明</th></tr></thead>
              <tbody>
                ${fb.repos
                  .map(
                    (r) =>
                      `<tr><td><strong>${escapeHtml(r.name)}</strong></td><td>${escapeHtml(r.branch || "—")}</td><td class="bs-accent">${escapeHtml(r.head_short || "—")}</td><td style="white-space:normal;">${escapeHtml(r.head_subject || "—")}</td></tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </section>`
      : "";

  return `
    <section class="bs-board-sec">
      ${fwBar}
      <div class="g2-list">${campCards || '<div class="empty-box">暂未扫描到 /mnt/zt/disk4/rsi-research 战役</div>'}</div>
    </section>
    ${baselineRows}
    ${gen2Runs && gen2Runs.length ? renderGen2RunsSection(gen2Runs, nowEpoch, { title: "Ouroboros / Pi 1.8.0 实跑轨迹", uiState }) : ""}`;
}

export function renderNotesDrawer(container, notesState, handlers) {
  if (!container) return;
  if (!notesState || !notesState.open) {
    if (container.__lastHtml !== "") {
      container.innerHTML = "";
      container.__lastHtml = "";
    }
    return;
  }

  let bodyHtml = `<div class="fc-empty mono">正在读取只读 NOTES.md…</div>`;
  if (notesState.error) {
    bodyHtml = `<div class="fc-empty mono" style="color:var(--rb-crit);">读取失败：${escapeHtml(notesState.error)}</div>`;
  } else if (notesState.data) {
    bodyHtml = `<div class="notes-md-body">${renderMarkdownSafe(notesState.data.content || "")}</div>`;
  }

  const metaBits = notesState.data
    ? [
        notesState.data.relative_path || "work/NOTES.md",
        `${notesState.data.lines || 0} 行`,
        `${((notesState.data.size_bytes || 0) / 1024).toFixed(1)} KB`,
        notesState.data.truncated ? "已截断至 256 KB" : "",
      ]
        .filter(Boolean)
        .join(" · ")
    : "只读视图";

  const html = `
    <div id="notes-backdrop" class="fc-backdrop" role="dialog" aria-modal="true" aria-labelledby="notes-title">
      <div class="fc-drawer notes-drawer">
        <div class="fc-head">
          <div class="fc-head-left">
            <strong id="notes-title" class="fc-title mono">${escapeHtml(notesState.runId || "NOTES.md")}</strong>
            <span class="fc-count mono">${escapeHtml(metaBits)}</span>
          </div>
          <div class="fc-head-right">
            <button id="notes-refresh" class="fc-mini-btn mono" type="button">刷新</button>
            <button id="notes-close" class="fc-close-btn" type="button" aria-label="关闭 NOTES.md">×</button>
          </div>
        </div>
        <div class="fc-list notes-scroll">${bodyHtml}</div>
      </div>
    </div>`;

  container.innerHTML = html;
  container.__lastHtml = html;

  container.querySelector("#notes-backdrop")?.addEventListener("click", (e) => {
    if (e.target && e.target.id === "notes-backdrop") handlers.close();
  });
  container.querySelector("#notes-close")?.addEventListener("click", () => handlers.close());
  container.querySelector("#notes-refresh")?.addEventListener("click", () => handlers.refresh());
}

function fmtBundleBytes(n) {
  const b = Number(n);
  if (!Number.isFinite(b) || b < 0) return "";
  if (b < 1024) return `${b} B`;
  return `${(b / 1024).toFixed(1)} KB`;
}

function applyBundleDomFilter(container, rawQuery) {
  const q = String(rawQuery || "").trim().toLowerCase();
  const secNodes = container.querySelectorAll(".bundle-section");
  secNodes.forEach((secEl) => {
    const itemNodes = secEl.querySelectorAll("[data-bundle-search]");
    if (!itemNodes.length) {
      secEl.style.display = q ? "none" : "";
      return;
    }
    let visible = 0;
    itemNodes.forEach((itEl) => {
      const hay = String(itEl.getAttribute("data-bundle-search") || "").toLowerCase();
      const hit = !q || hay.includes(q);
      itEl.style.display = hit ? "" : "none";
      if (hit) visible += 1;
    });
    secEl.style.display = !q || visible > 0 ? "" : "none";
  });
}

export function renderBundleDrawer(container, bundleState, handlers) {
  if (!container) return;
  if (!bundleState || !bundleState.open) {
    if (container.__lastHtml !== "") {
      container.innerHTML = "";
      container.__lastHtml = "";
    }
    return;
  }

  const data = bundleState.data || null;
  const skills = Array.isArray(data && data.skills_detected) ? data.skills_detected : [];
  const sections = Array.isArray(data && data.sections) ? data.sections : [];
  const filterQ = String(bundleState.filter || "");

  const skillBadgesHtml = data
    ? skills.length
      ? skills.map((s) => `<span class="bundle-skill-pill mono">Skill · ${escapeHtml(s)}</span>`).join("")
      : `<span class="bundle-skill-pill is-off mono">未挂载 Skills</span>`
    : "";

  const metaBits = data
    ? [
        data.subtitle || "",
        `${data.research_count || 0} 篇调研`,
        `共 ${data.total_files || 0} 项`,
      ]
        .filter(Boolean)
        .join(" · ")
    : "正在加载资源清单…";

  let sidebarHtml = `<div class="fc-empty mono">正在扫描资源包与调研目录…</div>`;
  if (bundleState.error) {
    sidebarHtml = `<div class="fc-empty mono" style="color:var(--rb-crit);">加载失败：${escapeHtml(bundleState.error)}</div>`;
  } else if (data) {
    sidebarHtml = sections
      .map((sec) => {
        const items = Array.isArray(sec.items) ? sec.items : [];
        const itemsHtml = items.length
          ? items
              .map((it) => {
                const searchStr = `${sec.label || ""} ${it.rel_path || ""} ${it.title || ""} ${(it.dir_children || []).join(" ")}`;
                if (it.kind === "dir_summary") {
                  const preview = (it.dir_children || [])
                    .slice(0, 12)
                    .map((c) => `<span class="bundle-child-chip mono">${escapeHtml(c)}</span>`)
                    .join("");
                  const extra = Number(it.child_count || 0) > 12 ? `<span class="bundle-child-chip mono">…+${Number(it.child_count) - 12}</span>` : "";
                  return `
                    <div class="bundle-dir-summary" data-bundle-search="${escapeHtml(searchStr)}">
                      <div class="bundle-item-top mono">
                        <span class="bundle-item-name">${escapeHtml(it.rel_path)}/</span>
                        <span class="bundle-item-meta">${escapeHtml(String(it.child_count || 0))} 项</span>
                      </div>
                      ${preview ? `<div class="bundle-children-wrap">${preview}${extra}</div>` : ""}
                    </div>`;
                }
                const isActive =
                  bundleState.activeSection === sec.id && bundleState.activePath === it.rel_path;
                const sizeTxt = fmtBundleBytes(it.size_bytes);
                if (!it.readable) {
                  return `
                    <div class="bundle-item-static mono" data-bundle-search="${escapeHtml(searchStr)}">
                      <span class="bundle-item-name">${escapeHtml(it.rel_path)}</span>
                      <span class="bundle-item-meta">${escapeHtml(sizeTxt)} · 二进制</span>
                    </div>`;
                }
                return `
                  <button type="button"
                    class="bundle-item-btn mono ${isActive ? "is-active" : ""}"
                    data-bundle-sec="${escapeHtml(sec.id)}"
                    data-bundle-path="${escapeHtml(it.rel_path)}"
                    data-bundle-search="${escapeHtml(searchStr)}">
                    <span class="bundle-item-top">
                      <span class="bundle-item-name">${escapeHtml(it.rel_path)}</span>
                      <span class="bundle-item-meta">${escapeHtml(sizeTxt)}</span>
                    </span>
                    ${it.title ? `<span class="bundle-item-title">${escapeHtml(it.title)}</span>` : ""}
                  </button>`;
              })
              .join("")
          : `<div class="bundle-sec-empty mono">${escapeHtml(sec.summary || "空")}</div>`;

        return `
          <div class="bundle-section ${sec.enabled ? "" : "is-disabled"}">
            <div class="bundle-sec-head mono">
              <strong>${escapeHtml(sec.label || sec.id)}</strong>
              <span>${sec.enabled ? `${escapeHtml(String(items.length))} 项${sec.truncated ? "+" : ""}` : "未启用"}</span>
            </div>
            ${itemsHtml}
          </div>`;
      })
      .join("");
  }

  let viewerHtml = `<div class="fc-empty mono">请在左侧选择文档或代码文件在线预览。</div>`;
  if (bundleState.fileLoading) {
    viewerHtml = `<div class="fc-empty mono">正在读取文件内容…</div>`;
  } else if (bundleState.fileError) {
    viewerHtml = `<div class="fc-empty mono" style="color:var(--rb-crit);">读取失败：${escapeHtml(bundleState.fileError)}</div>`;
  } else if (bundleState.fileData) {
    const fd = bundleState.fileData;
    const fMeta = [
      `${fd.section || ""} / ${fd.rel_path || ""}`,
      `${fd.lines || 0} 行`,
      fmtBundleBytes(fd.size_bytes),
      fd.truncated ? "已截断至 256 KB" : "",
    ]
      .filter(Boolean)
      .join(" · ");
    const renderedContent = fd.is_markdown
      ? `<div class="notes-md-body">${renderMarkdownSafe(fd.content || "")}</div>`
      : `<pre class="bundle-code-pre mono">${escapeHtml(fd.content || "")}</pre>`;
    viewerHtml = `
      <div class="bundle-viewer-head mono">
        <strong>${escapeHtml(fd.name || fd.rel_path || "")}</strong>
        <span>${escapeHtml(fMeta)}</span>
      </div>
      <div class="bundle-viewer-body">${renderedContent}</div>`;
  }

  const html = `
    <div id="bundle-backdrop" class="fc-backdrop" role="dialog" aria-modal="true" aria-labelledby="bundle-title">
      <div class="fc-drawer bundle-drawer">
        <div class="fc-head">
          <div class="fc-head-left">
            <strong id="bundle-title" class="fc-title mono">${escapeHtml((data && data.title) || bundleState.title || "资源包与调研透视")}</strong>
            <span class="fc-count mono">${escapeHtml(metaBits)}</span>
            ${skillBadgesHtml ? `<div class="bundle-skills-row">${skillBadgesHtml}</div>` : ""}
          </div>
          <div class="fc-head-right">
            <button id="bundle-refresh" class="fc-mini-btn mono" type="button">刷新</button>
            <button id="bundle-close" class="fc-close-btn" type="button" aria-label="关闭资源包透视">×</button>
          </div>
        </div>
        <div class="bundle-layout">
          <div class="bundle-sidebar">
            <div class="bundle-filter-bar">
              <input id="bundle-filter-input" class="bundle-filter-input mono" type="search"
                placeholder="筛选文件名、skill、调研标题…" value="${escapeHtml(filterQ)}" />
            </div>
            <div class="bundle-tree-scroll">${sidebarHtml}</div>
          </div>
          <div class="bundle-viewer">${viewerHtml}</div>
        </div>
      </div>
    </div>`;

  const prevInput = container.querySelector("#bundle-filter-input");
  const hadFocus = prevInput && document.activeElement === prevInput;
  const selStart = hadFocus ? prevInput.selectionStart : null;
  const selEnd = hadFocus ? prevInput.selectionEnd : null;

  container.innerHTML = html;
  container.__lastHtml = html;

  const filterEl = container.querySelector("#bundle-filter-input");
  if (filterQ) {
    applyBundleDomFilter(container, filterQ);
  }
  if (hadFocus && filterEl) {
    filterEl.focus();
    if (selStart !== null && selEnd !== null) {
      filterEl.setSelectionRange(selStart, selEnd);
    }
  }

  container.querySelector("#bundle-backdrop")?.addEventListener("click", (e) => {
    if (e.target && e.target.id === "bundle-backdrop") handlers.close();
  });
  container.querySelector("#bundle-close")?.addEventListener("click", () => handlers.close());
  container.querySelector("#bundle-refresh")?.addEventListener("click", () => handlers.refresh());
  filterEl?.addEventListener("input", (e) => {
    const val = e.target ? e.target.value : "";
    if (handlers.setFilter) handlers.setFilter(val);
    applyBundleDomFilter(container, val);
  });
  container.querySelectorAll("[data-bundle-sec][data-bundle-path]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sec = btn.getAttribute("data-bundle-sec");
      const rpath = btn.getAttribute("data-bundle-path");
      if (sec && rpath && handlers.selectFile) handlers.selectFile(sec, rpath);
    });
  });
}
