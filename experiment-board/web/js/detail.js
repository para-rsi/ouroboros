import { renderDualRulerChart, renderLocalScoreChart, renderPublicScoreChart } from "./charts.js?v=20261213-336-337";
import { renderRunAiSummaryCard } from "./gen2_ui.js?v=20261213-336-337";
import {
  compColor,
  escapeHtml,
  fmtCompactScore,
  fmtCost,
  fmtCount,
  fmtDeltaChip,
  fmtDuration,
  fmtEpoch,
  fmtRelativeAgo,
  fmtScore,
  fmtTokens,
  hasMedalCutoffs,
  iconChevron,
  isScoreStrictlyBetter,
  renderMarkdownSafe,
  renderMedalCutoffs,
  renderRankPctBadge,
  shortComp,
  shortVer,
  statusDot,
} from "./format.js?v=20261213-336-337";

const DT_MID_STEPS = [
  { key: "queued", label: "校验" },
  { key: "dataset_push", label: "数据集" },
  { key: "kernel_push", label: "推Kernel" },
  { key: "kernel_wait", label: "Kaggle跑" },
  { key: "submit_pending", label: "提交出分" },
];

const DT_PHASE_STEP_INDEX = {
  queued: 0,
  dataset_push: 1,
  dataset_wait: 1,
  kernel_push: 2,
  kernel_wait: 3,
  submit_pending: 4,
  submit_wait: 4,
  scored: 5,
};

function dtFormatQdRole(role) {
  if (role === "overall_best") return { label: "全局最优", cls: "qd-overall" };
  if (role.startsWith("family_best:")) return { label: `家族:${role.slice(12)}`, cls: "qd-fam" };
  if (role.startsWith("slice_best:")) {
    const raw = role.slice(11).replace(/^(?:slices|fold_slices|source_slices)\./, "");
    return { label: `切片:${raw}`, cls: "qd-slice" };
  }
  return { label: role, cls: "qd-slice" };
}

function dtBuildCandidateTree(cands) {
  const byId = new Map();
  for (const c of cands) byId.set(c.id, c);
  const childrenMap = new Map();
  const roots = [];
  for (const c of cands) {
    const pid = c.code_parent_candidate_id;
    if (pid && pid !== c.id && byId.has(pid)) {
      if (!childrenMap.has(pid)) childrenMap.set(pid, []);
      childrenMap.get(pid).push(c);
    } else {
      roots.push(c);
    }
  }
  const ordered = [];
  const visited = new Set();
  const walk = (node, depth, isLast) => {
    if (visited.has(node.id)) return;
    visited.add(node.id);
    ordered.push({ cand: node, depth, isLast });
    const kids = childrenMap.get(node.id) || [];
    kids.forEach((child, idx) => walk(child, depth + 1, idx === kids.length - 1));
  };
  roots.forEach((r, idx) => walk(r, 0, idx === roots.length - 1));
  for (const c of cands) {
    if (!visited.has(c.id)) ordered.push({ cand: c, depth: 0, isLast: true });
  }
  return ordered;
}

function dtRenderMidCard(s) {
  const phase = String(s.phase || "").toLowerCase();
  const isDedup = phase === "deduped_existing" || phase === "dedup_wait";
  const isFailed = phase === "failed" || phase === "rejected_quota";
  const isScored = phase === "scored";
  const curIdx = DT_PHASE_STEP_INDEX[phase] ?? (isScored ? 5 : 0);
  const skipDs = Boolean(s.skip_dataset_push) || s.is_kernels_only === false;

  const stepsHtml = isDedup
    ? `<div class="mid-dedup-bar mono">${
        phase === "deduped_existing"
          ? `内容哈希命中去重（复用 ${escapeHtml(s.deduped_from || "已有提交")}）· 未消耗配额`
          : `内容哈希一致，等待 ${escapeHtml(s.deduped_from || "前置提交")} 出分 · 未消耗配额`
      }</div>`
    : `<div class="mid-stepper mono" aria-label="MID 流水线阶段">
        ${DT_MID_STEPS.map((st, idx) => {
          let cls = "todo";
          if (idx === 1 && skipDs) {
            cls = "skip";
          } else if (isScored || idx < curIdx) {
            cls = "done";
          } else if (idx === curIdx) {
            cls = isFailed ? "fail" : "active";
          }
          return `<span class="mid-step ${cls}"><i></i>${escapeHtml(st.label)}</span>`;
        }).join("")}
      </div>`;

  const badges = [
    s.is_t0 ? `<span class="prof-tag comp">T0基准</span>` : "",
    phase === "deduped_existing" ? `<span class="qd-pill qd-overall">省配额</span>` : "",
    phase === "dedup_wait" ? `<span class="qd-pill qd-fam">去重等待</span>` : "",
    s.skip_dataset_push && s.is_kernels_only !== false ? `<span class="qd-pill qd-slice">跳数据集</span>` : "",
    s.submission_filename && s.submission_filename !== "submission.csv"
      ? `<span class="qd-pill qd-slice">${escapeHtml(s.submission_filename)}</span>`
      : "",
    s.bundle_fingerprint ? `<span class="t-dim">#${escapeHtml(s.bundle_fingerprint)}</span>` : "",
  ]
    .filter(Boolean)
    .join("");

  return `
    <div class="mid-item-card ${isFailed ? "is-fail" : isScored ? "is-scored" : ""}">
      <div class="mid-item-top">
        <div class="mid-item-id mono">
          <strong>${escapeHtml(s.candidate || s.task_id || "—")}</strong>
          ${badges}
        </div>
        <div class="mid-item-right mono">
          ${
            typeof s.public_score === "number"
              ? `<span class="mid-score">LB ${escapeHtml(fmtScore(s.public_score))}</span>`
              : `<span class="t-sec">${escapeHtml(s.phase || s.submission_status || "—")}</span>`
          }
          ${s.submission_ref ? `<span class="t-dim">ref:${escapeHtml(s.submission_ref)}</span>` : ""}
          <span class="t-dim">${escapeHtml(fmtEpoch(s.updated_epoch, true))}</span>
        </div>
      </div>
      ${stepsHtml}
      ${s.error ? `<div class="mid-err mono">${escapeHtml(s.error)}</div>` : ""}
    </div>`;
}

function dtRenderBoardSection(board, nowEpoch) {
  if (!board || !board.rows || !board.rows.length) return "";
  const rowsHtml = board.rows
    .map((r) => {
      const isT0 = r.candidate === "t0-baseline";
      const hasLb = r.real_lb && r.real_lb !== "-" && r.real_lb !== "pending";
      return `
        <tr class="${isT0 ? "board-t0-row" : ""}">
          <td class="mono">
            <strong>${escapeHtml(r.candidate)}</strong>
            ${r.line && r.line !== "-" ? `<div class="t-dim" style="font-size:11px;">${escapeHtml(r.line)}</div>` : ""}
          </td>
          <td class="mono t-sec">${escapeHtml(r.status)}</td>
          <td class="mono">${escapeHtml(r.local_dev)}</td>
          <td class="mono" style="${hasLb ? "color:var(--rb-pub);font-weight:700;" : "color:var(--rb-fg-3);"}">${escapeHtml(r.real_lb)}</td>
          <td style="font-size:11px;line-height:1.4;">${escapeHtml(r.summary)}</td>
        </tr>`;
    })
    .join("");
  const updTxt = board.mtime_epoch ? ` · ${fmtRelativeAgo(board.mtime_epoch, nowEpoch)}` : "";
  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title"><span>共享协作黑板 · BOARD.md</span><span class="sec-count mono">${board.rows.length} 行${escapeHtml(updTxt)}</span></h2>
      </div>
      <div class="plate table-wrap">
        <table class="board-tbl">
          <thead><tr><th>候选 / 线</th><th>状态</th><th>Local Dev</th><th>Real LB</th><th>结论摘要</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </section>`;
}

function dtFmtBytes(b) {
  if (typeof b !== "number" || !Number.isFinite(b) || b <= 0) return "0B";
  return b >= 1024 ? `${(b / 1024).toFixed(1)} KB` : `${Math.round(b)} B`;
}

function dtRenderExplorationAndResearchSection(detail, uiState) {
  const run = detail.run || {};
  const runId = run.run_id || "";
  const eh = detail.exploration_health || run.exploration_health || null;
  const reports = detail.research_reports || run.research_reports || [];
  const hasHealthData =
    eh &&
    ((eh.total_nb_tasks || 0) > 0 ||
      (eh.deanchor_tasks || 0) > 0 ||
      (eh.deanchor_candidates || 0) > 0 ||
      eh.principle_collapse ||
      eh.anchor_no_gain_streak != null ||
      eh.remaining_gap != null);

  if (!hasHealthData && !reports.length) return "";

  const daShare =
    eh && eh.total_nb_tasks > 0 ? `${Math.round(((eh.deanchor_tasks || 0) * 100) / eh.total_nb_tasks)}%` : "—";
  const openResKey = uiState.openResearchKey || null;
  const resCache = uiState.researchCache || {};
  const nowEpoch = detail.generated_at || Date.now() / 1000;

  const healthStrip = hasHealthData
    ? `
      <div class="exp-health-kpis">
        <div class="rk-cell">
          <span class="kpi-lbl">去锚定任务 (Deanchor)</span>
          <span class="rk-val mono">${escapeHtml(eh.deanchor_tasks || 0)}<small class="t-dim">/${escapeHtml(eh.total_nb_tasks || 0)} (${daShare})</small></span>
        </div>
        <div class="rk-cell">
          <span class="kpi-lbl">破壁候选 / 胜基线</span>
          <span class="rk-val mono ${(eh.deanchor_beat_baseline || 0) > 0 ? "tb-ok" : ""}">${escapeHtml(eh.deanchor_candidates || 0)}<small class="t-dim"> / ${escapeHtml(eh.deanchor_beat_baseline || 0)} 胜</small></span>
        </div>
        <div class="rk-cell">
          <span class="kpi-lbl">引用调研任务</span>
          <span class="rk-val mono">${escapeHtml(eh.research_cited_tasks || 0)}</span>
        </div>
        <div class="rk-cell">
          <span class="kpi-lbl">原理坍缩 / 无增益连击</span>
          <span class="rk-val mono ${eh.principle_collapse ? "tb-crit" : (eh.anchor_no_gain_streak || 0) >= 2 ? "tb-warn" : ""}">
            ${eh.principle_collapse ? "已触发" : "正常"}${eh.anchor_no_gain_streak != null ? ` · 连击 ${escapeHtml(eh.anchor_no_gain_streak)}` : ""}${eh.remaining_gap != null ? ` · 距标 ${escapeHtml(fmtCompactScore(eh.remaining_gap))}` : ""}
          </span>
        </div>
      </div>`
    : "";

  const reportsHtml = reports.length
    ? `<div class="res-list">${reports
        .map((rep) => {
          const key = `${runId}:::${rep.filename}`;
          const isOpen = openResKey === key;
          const cached = resCache[key];
          let viewerHtml = "";
          if (isOpen) {
            if (!cached || cached.loading) {
              viewerHtml = `<div class="res-viewer"><div class="res-viewer-status mono t-dim">正在读取 ${escapeHtml(rep.filename)} 全文…</div></div>`;
            } else if (cached.error) {
              viewerHtml = `<div class="res-viewer"><div class="res-viewer-err mono">读取失败：${escapeHtml(cached.error)}</div></div>`;
            } else {
              const metaStr = [
                cached.filename || rep.filename,
                dtFmtBytes(cached.bytes),
                cached.mtime_epoch ? fmtEpoch(cached.mtime_epoch, true) : "",
                cached.truncated ? "已截断至前 128 KB" : "",
              ]
                .filter(Boolean)
                .join(" · ");
              viewerHtml = `
                <div class="res-viewer">
                  <div class="res-viewer-head mono">
                    <span class="t-dim">${escapeHtml(metaStr)}</span>
                    <button class="sum-refresh-btn mono" type="button" data-res-run="${escapeHtml(runId)}" data-res-file="${escapeHtml(rep.filename)}">收起</button>
                  </div>
                  <div class="res-viewer-body">${renderMarkdownSafe(cached.content || "")}</div>
                </div>`;
            }
          }
          return `
            <div class="res-item ${isOpen ? "is-open" : ""}">
              <div class="res-row" data-res-run="${escapeHtml(runId)}" data-res-file="${escapeHtml(rep.filename)}">
                <div class="res-left">
                  <div class="res-info">
                    <div class="res-title">${escapeHtml(rep.title || rep.filename)}</div>
                    <div class="res-meta mono t-dim">${escapeHtml(rep.filename)}</div>
                  </div>
                </div>
                <div class="res-right mono">
                  <span class="t-dim">${escapeHtml(dtFmtBytes(rep.bytes))}</span>
                  <span class="t-dim">${escapeHtml(fmtRelativeAgo(rep.mtime_epoch, nowEpoch))}</span>
                  <span class="sb-chev ${isOpen ? "open" : ""}">${iconChevron(isOpen ? "up" : "down")}</span>
                </div>
              </div>
              ${viewerHtml}
            </div>`;
        })
        .join("")}</div>`
    : "";

  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title">
          <span>破壁健康与深度调研报告</span>
          <span class="sec-count mono">${reports.length} 篇调研报告${eh && eh.principle_collapse ? " · PRINCIPLE_COLLAPSE" : ""}</span>
        </h2>
      </div>
      <div class="plate exp-health-plate">
        ${healthStrip}
        ${reportsHtml}
      </div>
    </section>`;
}

function dtRenderRoutingSection(rt) {
  if (!rt || !rt.sample_count) return "";
  const total = rt.sample_count;
  const subPct = Math.round(((rt.subscription_count || 0) / total) * 100);
  const cacheStr = typeof rt.cache_hit_pct === "number" ? `${rt.cache_hit_pct.toFixed(1)}%` : "—";
  const reasonStr = typeof rt.reasoning_pct === "number" ? `${rt.reasoning_pct.toFixed(1)}%` : "—";
  const models = rt.by_model || [];
  const modelRows = models
    .map((m) => {
      const isSub = m.upstream === "subscription";
      const upCls = isSub ? "subscription" : "gateway";
      const upLabel = isSub ? "订阅($0)" : m.upstream === "fallback" || m.upstream === "gateway" ? "网关" : m.upstream || "—";
      const latTxt = m.p50_s != null ? `${m.p50_s}s / ${m.p95_s ?? m.p50_s}s` : "—";
      return `
        <tr>
          <td class="mono"><strong>${escapeHtml(m.model)}</strong></td>
          <td class="mono"><span class="up-pill ${upCls}">${escapeHtml(upLabel)}</span></td>
          <td class="mono">${escapeHtml(m.requests)}</td>
          <td class="mono ${m.errors > 0 ? "tb-warn" : "t-dim"}">${escapeHtml(m.errors)}</td>
          <td class="mono t-sec">${escapeHtml(latTxt)}</td>
        </tr>`;
    })
    .join("");

  return `
    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title"><span>路由与缓存遥测</span><span class="sec-count mono">近 ${total} 次请求尾窗</span></h2>
      </div>
      <div class="plate routing-plate">
        <div class="routing-kpis">
          <div class="rk-cell">
            <span class="kpi-lbl">订阅占比</span>
            <span class="rk-val mono ${subPct >= 80 ? "tb-ok" : ""}">${subPct}%</span>
          </div>
          <div class="rk-cell">
            <span class="kpi-lbl">缓存命中</span>
            <span class="rk-val mono">${escapeHtml(cacheStr)}</span>
          </div>
          <div class="rk-cell">
            <span class="kpi-lbl">思考占比</span>
            <span class="rk-val mono t-sec">${escapeHtml(reasonStr)}</span>
          </div>
        </div>
        ${
          modelRows
            ? `<div class="table-wrap"><table class="routing-tbl"><thead><tr><th>模型</th><th>通道</th><th>请求</th><th>报错</th><th>P50 / P95</th></tr></thead><tbody>${modelRows}</tbody></table></div>`
            : ""
        }
      </div>
    </section>`;
}

export function renderDetail(container, detail, uiState, handlers) {
  const run = detail.run;
  const accent = compColor(run.competition);
  const meta = detail.config_meta || {};
  const tasks = detail.tasks || [];
  const candidates = detail.candidates || [];
  const pubSubs = detail.public_submissions || [];
  const decisions = detail.decisions || [];
  const httpErrors = detail.recent_http_errors || [];
  const anoms = run.anomalies || [];
  const routingSummary = detail.routing_summary || null;
  const sharedBoard = detail.shared_board || null;
  const chosenId = meta.chosen_candidate_id || run.chosen_candidate_id || null;
  const isCompetition = (meta.profile || run.profile) === "competition";

  const filteredCands = uiState.deliveryOnly
    ? candidates.filter((c) => c.delivery_valid)
    : candidates;
  const hasLineage = filteredCands.some((c) => c.code_parent_candidate_id);
  const candView = uiState.detailCandView || (hasLineage ? "tree" : "list");

  const anomHtml = anoms.length
    ? `<div class="alert-stack">${anoms
        .map(
          (a) => `
          <div class="alert-row ${escapeHtml(a.severity)}" style="cursor:default;">
            <div class="ar-left">
              <span class="ar-tag">${a.severity === "critical" ? "CRIT" : "WARN"}</span>
              <strong>${escapeHtml(a.title)}</strong>
              <span class="t-sec">${escapeHtml(a.detail)}</span>
            </div>
          </div>`
        )
        .join("")}</div>`
    : "";

  const metaBits = [
    meta.p_version ? `P:${shortVer(meta.p_version)}` : "",
    meta.m_version ? `M:${shortVer(meta.m_version)}` : "",
    meta.u_enabled ? "U+" : "",
    run.phase ? `${run.phase} r${run.revision ?? "?"}` : "",
    run.director_model || "",
    run.model_requests != null ? `${fmtCount(run.model_requests)} req` : "",
    run.input_tokens != null ? `${fmtTokens(run.input_tokens)} in / ${fmtTokens(run.output_tokens)} out` : "",
    fmtCost(run.cost_usd),
  ].filter(Boolean);

  const deltaHtml = fmtDeltaChip(run.delta_vs_baseline, run.metric_mode);
  const showPubSection = run.mid_enabled || pubSubs.length > 0;
  const dualRulerHtml = renderDualRulerChart(
    candidates,
    meta.t0_public_score ?? run.t0_public_score,
    run.baseline_score,
    meta.metric_name || run.metric_name,
    meta.metric_mode || run.metric_mode,
    accent,
    chosenId
  );

  const taskRows = tasks
    .map((t) => {
      const act = t.latest_action
        ? `<div class="action-code">[${escapeHtml(t.latest_action.kind)}] ${escapeHtml(t.latest_action.text)}</div>`
        : "";
      const sub = [t.family, t.executor_tier, t.deanchor ? "deanchor" : "", t.reason_code]
        .filter(Boolean)
        .join(" · ");
      return `
        <div class="ledger-row static-row" style="align-items:flex-start;">
          <div class="lr-left" style="align-items:flex-start;">
            <span style="margin-top:5px;">${statusDot(t.status)}</span>
            <div class="lr-info">
              <div class="lr-title mono">${escapeHtml(t.task_id)}</div>
              ${sub ? `<div class="lr-meta mono">${escapeHtml(sub)}</div>` : ""}
              ${act}
            </div>
          </div>
          <div class="lr-right">
            <div class="lr-score mono">${t.best_score != null ? escapeHtml(fmtScore(t.best_score)) : "—"}</div>
            <div class="lr-time mono">${escapeHtml(t.status)}${t.delivery_valid === false ? " · 未交付" : ""}</div>
          </div>
        </div>`;
    })
    .join("");

  const orderedCands =
    candView === "tree"
      ? dtBuildCandidateTree(filteredCands)
      : filteredCands
          .slice()
          .reverse()
          .map((c) => ({ cand: c, depth: 0, isLast: false }));

  const candRows = orderedCands
    .map(({ cand: c, depth, isLast }) => {
      const subStr = Object.entries(c.sub_metrics || {})
        .slice(0, 3)
        .map(([k, v]) => `${k}=${fmtScore(v)}`)
        .join(" · ");
      const dm = c.delivery_meta || null;
      const bundleTag =
        dm && (dm.kernel_sources != null || dm.dataset_sources != null || dm.model_sources != null)
          ? `bundle:${dm.kernel_sources || 0}K/${dm.dataset_sources || 0}D/${dm.model_sources || 0}M`
          : "";
      const bits = [
        c.is_baseline ? "基线" : "",
        candView === "list" && c.code_parent_candidate_id ? `← ${c.code_parent_candidate_id}` : "",
        c.family && c.family !== "baseline" ? c.family : "",
        c.children_count > 0 ? `${c.children_count}子代` : "",
        bundleTag,
        !c.eval_valid ? "eval_fail" : "",
        subStr,
      ]
        .filter(Boolean)
        .join(" · ");

      const qdRoles = c.qd_roles || [];
      const shownRoles = qdRoles.slice(0, 2).map((r) => {
        const info = dtFormatQdRole(r);
        return `<span class="qd-pill ${info.cls}">${escapeHtml(info.label)}</span>`;
      });
      if (qdRoles.length > 2) {
        shownRoles.push(
          `<span class="qd-pill qd-slice" title="${escapeHtml(qdRoles.slice(2).join(", "))}">+${qdRoles.length - 2}</span>`
        );
      }
      const isChosen = chosenId && c.id === chosenId;
      const indentPx = candView === "tree" ? Math.min(depth, 5) * 14 : 0;
      const branchPrefix =
        candView === "tree" && depth > 0
          ? `<span class="tree-branch mono" aria-hidden="true">${isLast ? "└─" : "├─"}</span>`
          : "";

      return `
        <div class="ledger-row static-row ${isChosen ? "is-chosen-cand" : ""}">
          <div class="lr-left" style="${indentPx ? `padding-left:${indentPx}px;` : ""}">
            ${branchPrefix}
            <span class="status-dot ${c.delivery_valid ? "running" : "blocked"}" title="${c.delivery_valid ? "可交付" : "未交付"}"></span>
            <div class="lr-info">
              <div class="lr-title mono">
                <span>${escapeHtml(c.id)}</span>
                ${isChosen ? `<span class="prof-tag comp">主选</span>` : ""}
                ${shownRoles.join("")}
              </div>
              ${bits ? `<div class="lr-meta mono">${escapeHtml(bits)}</div>` : ""}
            </div>
          </div>
          <div class="lr-right">
            <div class="lr-score-line">
              <span class="lr-score mono">${escapeHtml(fmtScore(c.score))}</span>
              ${typeof c.public_score === "number" ? `<span class="pub-tag mono">LB ${escapeHtml(fmtScore(c.public_score))}</span>` : ""}
            </div>
            <div class="lr-time mono">${escapeHtml(c.timestamp_epoch ? fmtEpoch(c.timestamp_epoch, true) : `#${c.order + 1}`)}</div>
          </div>
        </div>`;
    })
    .join("");

  const midCardsHtml = pubSubs.slice().reverse().map(dtRenderMidCard).join("");
  const midMetaBits = [
    `mid ${run.used_mid ?? "—"}/${run.max_mid ?? "—"}`,
    (meta.mid_deduped_saved || run.mid_deduped_saved) > 0
      ? `省配额 ${meta.mid_deduped_saved || run.mid_deduped_saved} 次`
      : "",
    typeof (meta.t0_public_score ?? run.t0_public_score) === "number"
      ? `T0 ${fmtCompactScore(meta.t0_public_score ?? run.t0_public_score)}`
      : "",
    meta.submission_filename && meta.submission_filename !== "submission.csv" ? meta.submission_filename : "",
  ]
    .filter(Boolean)
    .join(" · ");

  const decHtml = decisions.length
    ? `<div class="timeline" data-scroll-key="detail-timeline">${decisions
        .map((d, idx) => {
          const act = String(d.action || "").toLowerCase();
          const dotCls = act === "wait" ? "wait" : act === "closeout" ? "closeout" : "";
          const dKey = `${d.owner || ""}:${d.started_epoch || idx}:${d.action || ""}`;
          const isOpen = uiState.openDecisionKeys ? uiState.openDecisionKeys.has(dKey) : idx === 0;
          return `
            <details class="tl-item" data-dec-key="${escapeHtml(dKey)}" ${isOpen ? "open" : ""}>
              <span class="tl-dot ${dotCls}" aria-hidden="true"></span>
              <summary>
                <span class="tl-head-left">
                  <span class="mono">${escapeHtml(d.owner)}</span>
                  <span class="tl-action mono">${escapeHtml(d.action || "?")}</span>
                  ${d.dispatched_tasks && d.dispatched_tasks.length ? `<span class="mono t-sec" style="font-weight:400;font-size:11px;">${escapeHtml(d.dispatched_tasks.join(", "))}</span>` : ""}
                </span>
                <span class="mono t-dim" style="font-weight:400;font-size:11px;">${escapeHtml(fmtEpoch(d.started_epoch, true))}</span>
              </summary>
              <div class="tl-body">
                ${d.reason ? `<div>${escapeHtml(d.reason)}</div>` : ""}
                ${d.idle_rationale ? `<div class="t-dim" style="margin-top:3px;">${escapeHtml(d.idle_rationale)}</div>` : ""}
              </div>
            </details>`;
        })
        .join("")}</div>`
    : `<div class="t-dim" style="padding:14px;text-align:center;">暂无 Director 决策记录</div>`;

  const errHtml = httpErrors.length
    ? `
      <section class="sec-block">
        <div class="sec-head"><h2 class="sec-title"><span>近期 HTTP 错误</span><span class="sec-count mono">${httpErrors.length}</span></h2></div>
        <div class="plate table-wrap">
          <table>
            <thead><tr><th>#</th><th>Owner</th><th>HTTP</th><th>Model</th><th>Time</th></tr></thead>
            <tbody>
              ${httpErrors
                .slice()
                .reverse()
                .map(
                  (e) => `
                  <tr>
                    <td class="mono">${escapeHtml(e.index)}</td>
                    <td class="mono">${escapeHtml(e.owner || "—")}</td>
                    <td><span class="state-inline warn mono">${escapeHtml(e.http_status)}</span></td>
                    <td class="mono">${escapeHtml(e.model || "—")}</td>
                    <td class="mono t-dim">${escapeHtml(fmtEpoch(e.ended_epoch || e.started_epoch, true))}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </section>`
    : "";

  const isRunning = run.effective_status === "running" || run.effective_status === "closeout";
  const statusCls = run.effective_status === "failed" || run.effective_status === "crashed" ? "crit" : isRunning ? "ok" : "";
  const bm = detail.benchmark || null;
  const mleMeta = detail.mlebench_meta || null;
  const og = run.official_grade || null;
  const mleTh =
    (mleMeta && mleMeta.thresholds) ||
    (og && typeof og.gold_threshold === "number"
      ? {
          gold_threshold: og.gold_threshold,
          silver_threshold: og.silver_threshold,
          bronze_threshold: og.bronze_threshold,
          median_threshold: og.median_threshold,
          is_lower_better: og.is_lower_better,
        }
      : null);
  const mleStripHtml =
    run.is_mlebench || og || mleMeta
      ? (() => {
          const medalLabel = og
            ? og.gold_medal
              ? "金牌"
              : og.silver_medal
                ? "银牌"
                : og.bronze_medal
                  ? "铜牌"
                  : og.above_median
                    ? "超中位"
                    : og.valid_submission
                      ? "有效"
                      : "无效"
            : "待官方评测";
          const medalCls = og
            ? og.gold_medal
              ? "gold"
              : og.silver_medal
                ? "silver"
                : og.bronze_medal
                  ? "bronze"
                  : og.above_median
                    ? "median"
                    : "valid"
            : "muted";
          const thChips = mleTh
            ? [
                { k: "gold", l: "金", v: mleTh.gold_threshold },
                { k: "silver", l: "银", v: mleTh.silver_threshold },
                { k: "bronze", l: "铜", v: mleTh.bronze_threshold },
                { k: "median", l: "中", v: mleTh.median_threshold },
              ]
                .filter((x) => typeof x.v === "number" && Number.isFinite(x.v))
                .map((x) => {
                  const hit =
                    og &&
                    typeof og.score === "number" &&
                    (mleTh.is_lower_better ? og.score <= x.v : og.score >= x.v);
                  return `<span class="m-chip ${x.k}${hit ? " is-hit" : ""}"><b class="m-lbl">${x.l}</b><span class="m-sc">${escapeHtml(fmtCompactScore(x.v))}</span></span>`;
                })
                .join("")
            : "";
          return `
            <section class="plate detail-mle-strip">
              <div class="dmle-left">
                <span class="prof-tag comp">MLE-Bench${mleMeta && mleMeta.split ? ` · ${escapeHtml(mleMeta.split)}` : ""}</span>
                ${run.seed != null ? `<span class="mle-seed-pill mono">seed ${escapeHtml(run.seed)}</span>` : ""}
                <span class="dmle-score mono">
                  官方留出分：<strong>${og && typeof og.score === "number" ? escapeHtml(fmtScore(og.score)) : "待结题评分"}</strong>
                </span>
                <span class="mle-badge ${medalCls} mono">${medalLabel}</span>
              </div>
              <div class="dmle-right">
                ${thChips ? `<span class="medal-chips is-compact mono">${thChips}</span>` : ""}
                <a class="sum-refresh-btn mono" href="#/mlebench" style="text-decoration:none;">MLE-Bench 分区 →</a>
              </div>
            </section>`;
        })()
      : "";
  const bmStripHtml =
    bm && (typeof bm.my_public === "number" || typeof bm.open_source_best === "number" || typeof bm.lb_top1 === "number")
      ? `
      <section class="plate detail-bm-strip">
        <div class="bm-trio" style="margin:0;border:0;padding:9px 12px;">
          <div class="bm-col is-hero">
            <span class="bm-lbl">我的公榜 ${
              bm.my_public_source === "live_rsi" || bm.my_public_source === "gen2_live"
                ? `<span class="live-micro">实时</span>`
                : ""
            }</span>
            <span class="bm-val bm-val-hero mono ${isScoreStrictlyBetter(bm.my_public, bm.open_source_best, bm.direction) ? "is-win" : ""}">${escapeHtml(fmtCompactScore(bm.my_public))}</span>
            <span class="bm-sub mono" style="display:inline-flex;align-items:center;gap:5px;">
              <span>${escapeHtml(bm.rank && bm.total_teams ? `#${bm.rank}/${bm.total_teams}` : "Public LB")}</span>
              ${renderRankPctBadge(bm.rank, bm.total_teams)}
            </span>
          </div>
          <div class="bm-col" title="${escapeHtml(bm.open_source_ref || "")}">
            <span class="bm-lbl">开源最高</span>
            <span class="bm-val mono">${escapeHtml(fmtCompactScore(bm.open_source_best))}</span>
            <span class="bm-sub">${escapeHtml(bm.open_source_source === "baseline" ? "公开基线" : "Notebook")}</span>
          </div>
          <div class="bm-col">
            <span class="bm-lbl">公榜最高</span>
            <span class="bm-val mono">${escapeHtml(fmtCompactScore(bm.lb_top1))}</span>
            <span class="bm-sub mono">${typeof bm.lb_top10 === "number" ? `Top10 ${escapeHtml(fmtCompactScore(bm.lb_top10))}` : escapeHtml(bm.direction || "")}</span>
          </div>
        </div>
        ${hasMedalCutoffs(bm) ? `<div class="bm-medal-bar detail-medal-bar">${renderMedalCutoffs(bm, { showRanks: true })}</div>` : ""}
      </section>`
      : "";

  const nextHtml = `
    <section class="plate detail-head-plate" style="--comp-c:${escapeHtml(accent)}">
      <div class="dh-top">
        <div class="dh-title-row">
          <button id="btn-back" class="btn" type="button">${iconChevron("left")} 总览</button>
          <span class="comp-dot" style="background:${escapeHtml(accent)}" aria-hidden="true"></span>
          <strong class="dh-name">${escapeHtml(run.name)}</strong>
          <span class="t-dim mono" style="font-size:11px;">${escapeHtml(shortComp(run.competition))}</span>
          <span class="prof-tag ${isCompetition ? "comp" : "res"}">${isCompetition ? "实战模式" : "研究模式"}</span>
          ${run.gpu_binding && run.gpu_binding.dynamic_gpu_pool ? `<span class="prof-tag pool">动态GPU池</span>` : ""}
          <span class="health-tag ${statusCls}">${escapeHtml(run.effective_status)}</span>
        </div>
        <span class="mono t-dim" style="font-size:11px;white-space:nowrap;">${escapeHtml(fmtDuration(run.elapsed_seconds))} · ${escapeHtml(fmtRelativeAgo(run.last_activity_epoch, detail.generated_at))}</span>
      </div>

      ${metaBits.length ? `<div class="mono t-sec" style="font-size:11px;line-height:1.5;">${escapeHtml(metaBits.join(" · "))}</div>` : ""}

      ${
        meta.goal_md
          ? `<details id="detail-question" class="dh-question" ${uiState.detailQuestionOpen ? "open" : ""}><summary class="t-dim">展开实战目标（GOAL.md）</summary><pre class="goal-pre">${escapeHtml(meta.goal_md)}</pre></details>`
          : meta.task_question
            ? `<details id="detail-question" class="dh-question" ${uiState.detailQuestionOpen ? "open" : ""}><summary class="t-dim">展开实验目标说明</summary><div class="t-sec" style="margin-top:6px;font-size:12px;">${escapeHtml(meta.task_question)}</div></details>`
            : ""
      }
    </section>

    ${renderRunAiSummaryCard(run.run_id, (uiState.runAiSummaryCache && uiState.runAiSummaryCache[run.run_id]) || null, detail.generated_at)}

    <section class="plate kpi-strip">
      <div class="kpi-cell">
        <span class="kpi-lbl">基线 (${escapeHtml(meta.metric_name || run.metric_name)})</span>
        <span class="kpi-num mono">${escapeHtml(fmtScore(run.baseline_score))}</span>
      </div>
      <div class="kpi-cell">
        <span class="kpi-lbl">最优本地</span>
        <div class="kpi-val-line">
          <span class="kpi-num mono" style="color:${escapeHtml(accent)}">${escapeHtml(fmtScore(run.best_local_score))}</span>
          ${deltaHtml}
        </div>
      </div>
      <div class="kpi-cell">
        <span class="kpi-lbl">可交付最优</span>
        <span class="kpi-num mono">${escapeHtml(fmtScore(run.best_deliverable_score))}</span>
      </div>
      <div class="kpi-cell">
        <span class="kpi-lbl">Public LB${typeof (meta.t0_public_score ?? run.t0_public_score) === "number" ? ` (T0 ${escapeHtml(fmtCompactScore(meta.t0_public_score ?? run.t0_public_score))})` : ""}</span>
        <span class="kpi-num mono" style="${typeof run.best_public_score === "number" ? "color:var(--rb-pub);" : ""}">${escapeHtml(fmtScore(run.best_public_score))}</span>
      </div>
    </section>

    ${mleStripHtml}
    ${bmStripHtml}
    ${anomHtml}

    <section class="${showPubSection ? "two-col" : ""}">
      ${renderLocalScoreChart(detail.score_series, run.baseline_score, meta.metric_name || run.metric_name, meta.metric_mode || run.metric_mode, accent)}
      ${showPubSection ? renderPublicScoreChart(pubSubs, meta.metric_mode || run.metric_mode) : ""}
    </section>

    ${dualRulerHtml}
    ${dtRenderBoardSection(sharedBoard, detail.generated_at)}
    ${dtRenderExplorationAndResearchSection(detail, uiState)}

    ${
      showPubSection
        ? `
      <section class="sec-block">
        <div class="sec-head">
          <h2 class="sec-title"><span>Public LB / Type C MID 流水线</span><span class="sec-count mono">${pubSubs.length}</span></h2>
          <span class="mono t-dim" style="font-size:11px;">${escapeHtml(midMetaBits)}</span>
        </div>
        <div class="plate mid-list-plate">${midCardsHtml || `<div class="t-dim" style="padding:14px;text-align:center;">已开启 MID，尚无提交记录</div>`}</div>
      </section>`
        : ""
    }

    ${dtRenderRoutingSection(routingSummary)}

    <section class="sec-block">
      <div class="sec-head"><h2 class="sec-title"><span>Executor 任务线</span><span class="sec-count mono">${tasks.length}</span></h2></div>
      <div class="plate">${taskRows || `<div class="t-dim" style="padding:14px;text-align:center;">暂无任务</div>`}</div>
    </section>

    <section class="sec-block">
      <div class="sec-head">
        <h2 class="sec-title"><span>候选谱系与 QD 前沿</span><span class="sec-count mono">${filteredCands.length}/${candidates.length}</span></h2>
        <div style="display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <div class="segmented" role="group" aria-label="候选视图">
            <button class="seg-btn ${candView === "tree" ? "active" : ""}" data-cand-view="tree" type="button">谱系树</button>
            <button class="seg-btn ${candView === "list" ? "active" : ""}" data-cand-view="list" type="button">时间序</button>
          </div>
          <label class="chk-label">
            <input id="chk-delivery-only" type="checkbox" ${uiState.deliveryOnly ? "checked" : ""} />
            <span>仅可交付</span>
          </label>
        </div>
      </div>
      <div class="plate">${candRows || `<div class="t-dim" style="padding:14px;text-align:center;">暂无候选</div>`}</div>
    </section>

    ${errHtml}

    <section class="two-col">
      <div class="plate panel-pad">
        <div class="sec-head" style="margin-bottom:8px;"><h2 class="sec-title"><span>Director 决策时间线</span><span class="sec-count mono">${decisions.length}</span></h2></div>
        ${decHtml}
      </div>

      <div class="terminal-card">
        <div class="terminal-head">
          <div style="display:inline-flex;align-items:center;gap:8px;">
            <span class="term-dots" aria-hidden="true">
              <span class="term-dot r"></span><span class="term-dot y"></span><span class="term-dot g"></span>
            </span>
            <span class="mono" style="font-size:11px;font-weight:600;color:#cbd5e1;letter-spacing:0.06em;">LOGS</span>
          </div>
          <div style="display:inline-flex;align-items:center;gap:6px;">
            <div class="segmented term-seg">
              ${["events", "stderr", "stdout"]
                .map(
                  (src) =>
                    `<button class="seg-btn ${uiState.logSource === src ? "active" : ""}" data-log-src="${src}" type="button">${src}</button>`
                )
                .join("")}
            </div>
            <button id="btn-reload-log" class="util-btn term-reload" type="button" title="刷新日志" aria-label="刷新日志">
              <svg class="ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7"/><path d="M13.5 2.5v2.8h-2.8"/></svg>
            </button>
          </div>
        </div>
        <div id="log-meta" class="terminal-meta">加载中…</div>
        <pre id="log-content" class="log-pre" data-scroll-key="detail-log">正在读取日志…</pre>
      </div>
    </section>`;

  const changed = handlers.applyHtml ? handlers.applyHtml(container, nextHtml) : ((container.innerHTML = nextHtml), true);
  if (!changed) return;

  container.querySelector("#btn-back")?.addEventListener("click", handlers.goOverview);
  container.querySelectorAll("[data-run-ai-generate]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rid = btn.getAttribute("data-run-ai-generate");
      if (rid && handlers.generateRunAiSummary) handlers.generateRunAiSummary(rid, false);
    });
  });
  container.querySelectorAll("[data-run-ai-refresh]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rid = btn.getAttribute("data-run-ai-refresh");
      if (rid && handlers.generateRunAiSummary) handlers.generateRunAiSummary(rid, true);
    });
  });
  container.querySelector("#chk-delivery-only")?.addEventListener("change", (e) => handlers.setDeliveryOnly(e.target.checked));
  container.querySelectorAll("[data-cand-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (handlers.setCandView) handlers.setCandView(btn.getAttribute("data-cand-view"));
    });
  });
  container.querySelector("#detail-question")?.addEventListener("toggle", (e) => {
    uiState.detailQuestionOpen = e.target.open;
  });
  container.querySelectorAll("[data-dec-key]").forEach((detEl) => {
    detEl.addEventListener("toggle", () => {
      if (!uiState.openDecisionKeys) {
        uiState.openDecisionKeys = new Set();
        container.querySelectorAll("[data-dec-key]").forEach((el) => {
          if (el.open) uiState.openDecisionKeys.add(el.getAttribute("data-dec-key"));
        });
      }
      const key = detEl.getAttribute("data-dec-key");
      if (!key) return;
      if (detEl.open) uiState.openDecisionKeys.add(key);
      else uiState.openDecisionKeys.delete(key);
    });
  });
  container.querySelectorAll("[data-log-src]").forEach((btn) => {
    btn.addEventListener("click", () => handlers.setLogSource(btn.getAttribute("data-log-src")));
  });
  container.querySelectorAll("[data-res-run][data-res-file]").forEach((el) => {
    el.addEventListener("click", () => {
      const rid = el.getAttribute("data-res-run");
      const fn = el.getAttribute("data-res-file");
      if (rid && fn && handlers.toggleResearchReport) handlers.toggleResearchReport(rid, fn);
    });
  });
  container.querySelector("#btn-reload-log")?.addEventListener("click", handlers.reloadLogs);
}

export function renderLogBox(container, logPayload, errMsg, forceBottom = false) {
  const metaEl = container.querySelector("#log-meta");
  const preEl = container.querySelector("#log-content");
  if (!metaEl || !preEl) return;
  if (errMsg) {
    metaEl.textContent = `加载失败: ${errMsg}`;
    preEl.textContent = "";
    return;
  }
  const lines = logPayload.lines || [];
  const nextMeta = `${logPayload.path_label} · ${lines.length} 行 (${logPayload.total_bytes} B)`;
  const nextText = lines.length ? lines.join("\n") : "(空日志)";

  const wasInitialized = preEl.__logInitialized === true;
  const atBottom =
    forceBottom ||
    !wasInitialized ||
    preEl.__wasAtBottom === true ||
    preEl.scrollHeight - preEl.scrollTop - preEl.clientHeight <= 24;
  const prevScrollTop = preEl.scrollTop;

  if (metaEl.textContent !== nextMeta) metaEl.textContent = nextMeta;
  if (preEl.textContent !== nextText) {
    preEl.textContent = nextText;
    if (atBottom) preEl.scrollTop = preEl.scrollHeight;
    else preEl.scrollTop = prevScrollTop;
  } else if (forceBottom) {
    preEl.scrollTop = preEl.scrollHeight;
  }
  preEl.__logInitialized = true;
}
