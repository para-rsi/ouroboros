import { escapeHtml, fmtEpoch, fmtScore } from "./format.js?v=20261213-336-337";

function isLouieTheme() {
  return typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "louielouie";
}

function renderLouieCallout(x, y, label, fillBg = "#D8F56B", svgW = 520) {
  const txt = String(label || "");
  const boxW = Math.max(46, Math.min(132, txt.length * 6.4 + 12));
  const boxH = 16;
  const rx = x + boxW + 8 > svgW - 8 ? Math.max(8, x - boxW - 6) : x + 6;
  const ry = Math.max(4, y - boxH - 4);
  return `
    <g class="ll-chart-callout">
      <rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${boxW.toFixed(1)}" height="${boxH}" fill="${fillBg}" stroke="#111111" stroke-width="0.9" />
      <text x="${(rx + boxW / 2).toFixed(1)}" y="${(ry + 11.2).toFixed(1)}" text-anchor="middle" fill="#111111" font-size="9.5" font-weight="700" class="mono">${escapeHtml(txt)}</text>
    </g>`;
}

function stableGradId(prefix, seed) {
  let h = 2166136261;
  const s = String(seed || "");
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `${prefix}-${h.toString(36)}`;
}

function computeBounds(values) {
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    const pad = Math.abs(min) * 0.05 || 0.05;
    return [min - pad, max + pad];
  }
  const span = max - min;
  return [min - span * 0.14, max + span * 0.14];
}

function buildStepPath(points, xFn, yFn) {
  if (!points.length) return "";
  let d = `M ${xFn(0).toFixed(1)} ${yFn(points[0]).toFixed(1)}`;
  for (let i = 1; i < points.length; i += 1) {
    const prevY = yFn(points[i - 1]).toFixed(1);
    const curX = xFn(i).toFixed(1);
    const curY = yFn(points[i]).toFixed(1);
    d += ` L ${curX} ${prevY} L ${curX} ${curY}`;
  }
  return d;
}

export function renderArcGauge(ratio, valueText, labelText, color = "var(--rb-ok-bright)") {
  const r = 14;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(1, ratio || 0));
  const dash = (clamped * circ).toFixed(2);
  const pct = Math.round(clamped * 100);
  return `
    <div class="gauge-inline">
      <svg class="gauge-ring" width="36" height="36" viewBox="0 0 36 36" aria-label="${escapeHtml(labelText)} ${pct}%">
        <circle cx="18" cy="18" r="${r}" fill="none" stroke="var(--rb-track)" stroke-width="2.8" />
        <circle cx="18" cy="18" r="${r}" fill="none" stroke="${escapeHtml(color)}" stroke-width="2.8"
          stroke-linecap="round" stroke-dasharray="${dash} ${circ.toFixed(2)}"
          transform="rotate(-90 18 18)" />
        <text x="18" y="21" text-anchor="middle" fill="var(--rb-fg)" font-size="8.5" font-weight="700" class="mono">${pct}<tspan font-size="6.2" font-weight="500" opacity="0.65">%</tspan></text>
      </svg>
      <div class="gauge-meta">
        <span class="gauge-val">${escapeHtml(valueText)}</span>
        <span class="gauge-lbl">${escapeHtml(labelText)}</span>
      </div>
    </div>`;
}

export function renderSparkline(points, baselineScore, accentColor = "#3b82f6") {
  const w = 88;
  const h = 28;
  const pad = { l: 3, r: 5, t: 4, b: 4 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  if (!points || !points.length) {
    return `
      <svg class="spark-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="暂无趋势">
        <line x1="${pad.l}" y1="${h / 2}" x2="${w - pad.r}" y2="${h / 2}" stroke="var(--rb-line-strong)" stroke-dasharray="2 3" stroke-width="1" />
      </svg>`;
  }

  const env = points.map((p) => (typeof p.b === "number" && Number.isFinite(p.b) ? p.b : p.s));
  const boundVals = env.slice();
  if (typeof baselineScore === "number" && Number.isFinite(baselineScore)) {
    boundVals.push(baselineScore);
  }

  const vMin = Math.min(...boundVals);
  const vMax = Math.max(...boundVals);
  const hasVariance = points.length >= 2 && Number.isFinite(vMin) && Number.isFinite(vMax) && vMax - vMin > 1e-12;

  if (!hasVariance) {
    const midY = (h / 2).toFixed(1);
    const dots = points
      .slice(-4)
      .map((p, idx, arr) => {
        const cx = (arr.length === 1 ? w - pad.r - 4 : pad.l + ((idx + 1) / (arr.length + 0.2)) * iw).toFixed(1);
        const isLast = idx === arr.length - 1;
        return `<circle cx="${cx}" cy="${midY}" r="${isLast ? 2.2 : 1.4}" fill="${escapeHtml(accentColor)}" opacity="${isLast ? 0.9 : 0.45}" />`;
      })
      .join("");
    return `
      <svg class="spark-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="基线持平">
        <line x1="${pad.l}" y1="${midY}" x2="${w - pad.r}" y2="${midY}" stroke="var(--rb-line-strong)" stroke-dasharray="2 2.5" stroke-width="1" />
        ${dots}
      </svg>`;
  }

  const louie = isLouieTheme();
  const gid = stableGradId("sp", `${accentColor}:${env.length}:${vMin}:${vMax}`);
  const [yMin, yMax] = computeBounds(boundVals);
  const yFn = (v) => pad.t + ih - ((v - yMin) / (yMax - yMin || 1)) * ih;
  const n = points.length;
  const xFn = (i) => pad.l + (i / (n - 1)) * iw;

  let baseSvg = "";
  if (typeof baselineScore === "number" && Number.isFinite(baselineScore)) {
    const by = yFn(baselineScore).toFixed(1);
    baseSvg = `<line x1="${pad.l}" y1="${by}" x2="${w - pad.r}" y2="${by}" stroke="var(--rb-fg-3)" stroke-dasharray="2 2.5" stroke-width="0.9" opacity="0.55" />`;
  }

  const stepPath = buildStepPath(env, xFn, yFn);
  const areaPath = `${stepPath} L ${xFn(n - 1).toFixed(1)} ${(h - pad.b).toFixed(1)} L ${pad.l} ${(h - pad.b).toFixed(1)} Z`;
  const lastX = xFn(n - 1).toFixed(1);
  const lastY = yFn(env[n - 1]).toFixed(1);
  const lineStroke = louie ? "#111111" : escapeHtml(accentColor);

  return `
    <svg class="spark-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="分数趋势">
      ${
        louie
          ? ""
          : `<defs>
              <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="${escapeHtml(accentColor)}" stop-opacity="0.22"/>
                <stop offset="100%" stop-color="${escapeHtml(accentColor)}" stop-opacity="0"/>
              </linearGradient>
            </defs>`
      }
      ${baseSvg}
      ${louie ? "" : `<path d="${areaPath}" fill="url(#${gid})" />`}
      <path d="${stepPath}" fill="none" stroke="${lineStroke}" stroke-width="1.6" stroke-linecap="square" stroke-linejoin="miter" />
      ${louie ? `<rect x="${(Number(lastX) - 2.5).toFixed(1)}" y="${(Number(lastY) - 2.5).toFixed(1)}" width="5" height="5" fill="#99D0FA" stroke="#111111" stroke-width="1" />` : `<circle cx="${lastX}" cy="${lastY}" r="4.2" fill="${escapeHtml(accentColor)}" opacity="0.2" /><circle cx="${lastX}" cy="${lastY}" r="2.1" fill="${escapeHtml(accentColor)}" />`}
    </svg>`;
}

export function renderLocalScoreChart(series, baselineScore, metricName, metricMode, accentColor = "#3b82f6") {
  const w = 520;
  const h = 192;
  const pad = { l: 58, r: 16, t: 16, b: 26 };
  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;

  if (!series || !series.length) {
    return `
      <div class="plate chart-plate">
        <div class="chart-title">
          <span>本地分演进 · <span class="mono t-sec">${escapeHtml(metricName)}</span></span>
        </div>
        <div class="t-dim" style="padding:20px 0;text-align:center;">暂无有效本地评估候选</div>
      </div>`;
  }

  const louie = isLouieTheme();
  const gid = stableGradId("lc", `${metricName}:${accentColor}:${series.length}`);
  const allVals = series.map((p) => p.score);
  if (typeof baselineScore === "number" && Number.isFinite(baselineScore)) {
    allVals.push(baselineScore);
  }
  const [yMin, yMax] = computeBounds(allVals);
  const yFn = (v) => pad.t + innerH - ((v - yMin) / (yMax - yMin || 1)) * innerH;
  const n = series.length;
  const xFn = (i) => (n === 1 ? pad.l + innerW / 2 : pad.l + (i / (n - 1)) * innerW);

  const gridLines = [0, 0.33, 0.67, 1]
    .map((frac) => {
      const val = yMin + (1 - frac) * (yMax - yMin);
      const y = pad.t + frac * innerH;
      return `
        <line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${w - pad.r}" y2="${y.toFixed(1)}" stroke="var(--rb-line)" stroke-width="1" />
        <text x="${pad.l - 7}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="10" class="mono">${escapeHtml(fmtScore(val))}</text>`;
    })
    .join("");

  let baselineSvg = "";
  if (typeof baselineScore === "number" && Number.isFinite(baselineScore)) {
    const by = yFn(baselineScore).toFixed(1);
    baselineSvg = `
      <line x1="${pad.l}" y1="${by}" x2="${w - pad.r}" y2="${by}" stroke="var(--rb-fg-3)" stroke-dasharray="3.5 3.5" stroke-width="1.1" opacity="0.65" />
      <text x="${w - pad.r - 3}" y="${Number(by) - 5}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9.5" class="mono">基线 ${escapeHtml(fmtScore(baselineScore))}</text>`;
  }

  const bestEnv = series.map((p) => p.best_so_far);
  const envPath = buildStepPath(bestEnv, xFn, yFn);
  const baseLineY = (pad.t + innerH).toFixed(1);
  const areaPath =
    n > 1
      ? `${envPath} L ${xFn(n - 1).toFixed(1)} ${baseLineY} L ${xFn(0).toFixed(1)} ${baseLineY} Z`
      : "";

  const lineStroke = louie ? "#111111" : escapeHtml(accentColor);
  let bestIdx = 0;
  for (let i = 1; i < series.length; i += 1) {
    const isBetter = metricMode === "min" ? series[i].score < series[bestIdx].score : series[i].score > series[bestIdx].score;
    if (isBetter) bestIdx = i;
  }
  const peakCallout = louie && series[bestIdx]
    ? renderLouieCallout(xFn(bestIdx), yFn(series[bestIdx].score), `峰值 ${fmtScore(series[bestIdx].score)}`, "#D8F56B", w)
    : "";

  const dots = series
    .map((pt, i) => {
      const cx = xFn(i).toFixed(1);
      const cy = yFn(pt.score).toFixed(1);
      const fill = louie ? (pt.delivery_valid ? "#99D0FA" : "#FFFFFF") : (pt.delivery_valid ? accentColor : "var(--rb-card-solid)");
      const stroke = louie ? "#111111" : (pt.is_baseline ? "var(--rb-fg-3)" : accentColor);
      const tip = `${pt.id} | ${fmtScore(pt.score)} | ${pt.delivery_valid ? "可交付" : "未过交付校验"}${pt.timestamp_epoch ? " | " + fmtEpoch(pt.timestamp_epoch, true) : ""}`;
      return `<circle cx="${cx}" cy="${cy}" r="3.8" fill="${escapeHtml(fill)}" stroke="${escapeHtml(stroke)}" stroke-width="1.6"><title>${escapeHtml(tip)}</title></circle>`;
    })
    .join("");

  return `
    <div class="plate chart-plate">
      <div class="chart-title">
        <span>本地分演进 · <span class="mono t-sec">${escapeHtml(metricName)} (${escapeHtml(metricMode)})</span></span>
        <span class="chart-legend">
          <span>● 可交付</span>
          <span>○ 未交付</span>
        </span>
      </div>
      <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="本地分演进图">
        ${
          louie
            ? `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />
               <line x1="${pad.l}" y1="${(pad.t + innerH).toFixed(1)}" x2="${w - pad.r}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />`
            : `<defs>
                <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="${escapeHtml(accentColor)}" stop-opacity="0.2"/>
                  <stop offset="100%" stop-color="${escapeHtml(accentColor)}" stop-opacity="0"/>
                </linearGradient>
              </defs>`
        }
        ${gridLines}
        ${baselineSvg}
        ${!louie && areaPath ? `<path d="${areaPath}" fill="url(#${gid})" />` : ""}
        <path d="${envPath}" fill="none" stroke="${lineStroke}" stroke-width="${louie ? "1.8" : "2"}" stroke-linejoin="miter" />
        ${dots}
        ${peakCallout}
        <text x="${pad.l}" y="${h - 6}" fill="var(--rb-fg-3)" font-size="9.5" class="mono">#1</text>
        <text x="${w - pad.r}" y="${h - 6}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9.5" class="mono">#${n}</text>
      </svg>
    </div>`;
}

export function renderPublicScoreChart(submissions, metricMode) {
  const scored = (submissions || []).filter(
    (s) =>
      typeof s.public_score === "number" &&
      Number.isFinite(s.public_score) &&
      s.phase !== "deduped_existing"
  );
  const w = 520;
  const h = 192;
  const pad = { l: 58, r: 16, t: 16, b: 26 };
  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;

  if (!scored.length) {
    return `
      <div class="plate chart-plate">
        <div class="chart-title"><span>Public LB（独立口径）</span></div>
        <div class="t-dim" style="padding:20px 0;text-align:center;">暂无已出分公榜提交</div>
      </div>`;
  }

  const louie = isLouieTheme();
  const gid = stableGradId("pb", `${metricMode}:${scored.length}`);
  const vals = scored.map((s) => s.public_score);
  const [yMin, yMax] = computeBounds(vals);
  const yFn = (v) => pad.t + innerH - ((v - yMin) / (yMax - yMin || 1)) * innerH;
  const n = scored.length;
  const xFn = (i) => (n === 1 ? pad.l + innerW / 2 : pad.l + (i / (n - 1)) * innerW);

  const gridLines = [0, 0.33, 0.67, 1]
    .map((frac) => {
      const val = yMin + (1 - frac) * (yMax - yMin);
      const y = pad.t + frac * innerH;
      return `
        <line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${w - pad.r}" y2="${y.toFixed(1)}" stroke="var(--rb-line)" stroke-width="1" />
        <text x="${pad.l - 7}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="10" class="mono">${escapeHtml(fmtScore(val))}</text>`;
    })
    .join("");

  const polyPts = scored.map((s, i) => `${xFn(i).toFixed(1)},${yFn(s.public_score).toFixed(1)}`).join(" ");
  const areaPts =
    n > 1
      ? `${polyPts} ${xFn(n - 1).toFixed(1)},${(pad.t + innerH).toFixed(1)} ${xFn(0).toFixed(1)},${(pad.t + innerH).toFixed(1)}`
      : "";
  let bestPubIdx = 0;
  for (let i = 1; i < scored.length; i += 1) {
    const isBetter = metricMode === "min" ? scored[i].public_score < scored[bestPubIdx].public_score : scored[i].public_score > scored[bestPubIdx].public_score;
    if (isBetter) bestPubIdx = i;
  }
  const pubCallout = louie && scored[bestPubIdx]
    ? renderLouieCallout(xFn(bestPubIdx), yFn(scored[bestPubIdx].public_score), `LB ${fmtScore(scored[bestPubIdx].public_score)}`, "#B2F0DC", w)
    : "";
  const dots = scored
    .map((s, i) => {
      const cx = xFn(i).toFixed(1);
      const cy = yFn(s.public_score).toFixed(1);
      const tip = `${s.candidate || s.task_id || ""} | Public LB ${fmtScore(s.public_score)} | ref=${s.submission_ref || "-"}`;
      return `<circle cx="${cx}" cy="${cy}" r="4" fill="${louie ? "#B2F0DC" : "var(--rb-pub)"}" stroke="${louie ? "#111111" : "var(--rb-card-solid)"}" stroke-width="1.5"><title>${escapeHtml(tip)}</title></circle>`;
    })
    .join("");

  return `
    <div class="plate chart-plate">
      <div class="chart-title">
        <span>Public LB · <span class="mono t-sec">${escapeHtml(metricMode)}</span></span>
        <span class="chart-legend"><span>${n} 次出分</span></span>
      </div>
      <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Public LB 时序图">
        ${
          louie
            ? `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />
               <line x1="${pad.l}" y1="${(pad.t + innerH).toFixed(1)}" x2="${w - pad.r}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />`
            : `<defs>
                <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#8b5cf6" stop-opacity="0.2"/>
                  <stop offset="100%" stop-color="#8b5cf6" stop-opacity="0"/>
                </linearGradient>
              </defs>`
        }
        ${gridLines}
        ${!louie && areaPts ? `<polygon points="${areaPts}" fill="url(#${gid})" />` : ""}
        ${n > 1 ? `<polyline points="${polyPts}" fill="none" stroke="${louie ? "#111111" : "var(--rb-pub)"}" stroke-width="${louie ? "1.8" : "2"}" />` : ""}
        ${dots}
        ${pubCallout}
        <text x="${pad.l}" y="${h - 6}" fill="var(--rb-fg-3)" font-size="9.5" class="mono">#1</text>
        <text x="${w - pad.r}" y="${h - 6}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9.5" class="mono">#${n}</text>
      </svg>
    </div>`;
}

export function renderCompareCharts(comp, accentColor = "#3b82f6") {
  const runs = comp.runs || [];
  const localPts = runs
    .map((r, i) => ({ idx: i, run: r, val: r.best_local_score }))
    .filter((p) => typeof p.val === "number" && Number.isFinite(p.val));

  const pubPts = runs
    .map((r, i) => ({ idx: i, run: r, val: r.best_public_score }))
    .filter((p) => typeof p.val === "number" && Number.isFinite(p.val));

  const louie = isLouieTheme();
  const renderLineBox = (title, pts, color) => {
    const w = 420;
    const h = 148;
    const pad = { l: 54, r: 14, t: 12, b: 22 };
    const innerW = w - pad.l - pad.r;
    const innerH = h - pad.t - pad.b;

    if (!pts.length) {
      return `<div class="sub-chart"><div class="chart-title"><span>${escapeHtml(title)}</span></div><div class="t-dim" style="padding:10px 0;">暂无数值</div></div>`;
    }

    const gid = stableGradId("cmp", `${title}:${color}:${pts.length}`);
    const vals = pts.map((p) => p.val);
    const [yMin, yMax] = computeBounds(vals);
    const yFn = (v) => pad.t + innerH - ((v - yMin) / (yMax - yMin || 1)) * innerH;
    const n = pts.length;
    const xFn = (i) => (n === 1 ? pad.l + innerW / 2 : pad.l + (i / (n - 1)) * innerW);

    const grid = [0, 0.5, 1]
      .map((frac) => {
        const val = yMin + (1 - frac) * (yMax - yMin);
        const y = pad.t + frac * innerH;
        return `
          <line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${w - pad.r}" y2="${y.toFixed(1)}" stroke="var(--rb-line)" stroke-width="1" />
          <text x="${pad.l - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9.5" class="mono">${escapeHtml(fmtScore(val))}</text>`;
      })
      .join("");

    const poly = pts.map((p, i) => `${xFn(i).toFixed(1)},${yFn(p.val).toFixed(1)}`).join(" ");
    const areaPts =
      n > 1
        ? `${poly} ${xFn(n - 1).toFixed(1)},${(pad.t + innerH).toFixed(1)} ${xFn(0).toFixed(1)},${(pad.t + innerH).toFixed(1)}`
        : "";
    let bestIdx = 0;
    for (let i = 1; i < pts.length; i += 1) {
      const better = comp.metric_mode === "min" ? pts[i].val < pts[bestIdx].val : pts[i].val > pts[bestIdx].val;
      if (better) bestIdx = i;
    }
    const callout = louie && pts[bestIdx]
      ? renderLouieCallout(xFn(bestIdx), yFn(pts[bestIdx].val), fmtScore(pts[bestIdx].val), title.includes("Public") ? "#B2F0DC" : "#99D0FA", w)
      : "";
    const dots = pts
      .map((p, i) => {
        const tip = `${p.run.name}: ${fmtScore(p.val)}`;
        return `<circle cx="${xFn(i).toFixed(1)}" cy="${yFn(p.val).toFixed(1)}" r="3.6" fill="${louie ? "#FFE066" : escapeHtml(color)}" stroke="${louie ? "#111111" : "var(--rb-card-solid)"}" stroke-width="1.5"><title>${escapeHtml(tip)}</title></circle>`;
      })
      .join("");

    return `
      <div class="sub-chart">
        <div class="chart-title"><span>${escapeHtml(title)}</span></div>
        <svg class="svg-chart" viewBox="0 0 ${w} ${h}">
          ${
            louie
              ? `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />
                 <line x1="${pad.l}" y1="${(pad.t + innerH).toFixed(1)}" x2="${w - pad.r}" y2="${(pad.t + innerH).toFixed(1)}" stroke="#111111" stroke-width="1" />`
              : `<defs>
                  <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="${escapeHtml(color)}" stop-opacity="0.18"/>
                    <stop offset="100%" stop-color="${escapeHtml(color)}" stop-opacity="0"/>
                  </linearGradient>
                </defs>`
          }
          ${grid}
          ${!louie && areaPts ? `<polygon points="${areaPts}" fill="url(#${gid})" />` : ""}
          ${n > 1 ? `<polyline points="${poly}" fill="none" stroke="${louie ? "#111111" : escapeHtml(color)}" stroke-width="${louie ? "1.7" : "1.9"}" />` : ""}
          ${dots}
          ${callout}
          <text x="${pad.l}" y="${h - 5}" fill="var(--rb-fg-3)" font-size="9.5">${escapeHtml(pts[0].run.name)}</text>
          ${n > 1 ? `<text x="${w - pad.r}" y="${h - 5}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9.5">${escapeHtml(pts[n - 1].run.name)}</text>` : ""}
        </svg>
      </div>`;
  };

  const parts = [renderLineBox(`跨轮本地最优 (${comp.metric_name} · ${comp.metric_mode})`, localPts, accentColor)];
  if (pubPts.length) {
    parts.push(renderLineBox("跨轮 Public LB（独立轴）", pubPts, "#8b5cf6"));
  }
  return `<div class="compare-charts-col">${parts.join("")}</div>`;
}

export function renderDualRulerChart(
  candidates,
  t0Public,
  baselineLocal,
  metricName,
  metricMode = "max",
  accentColor = "#3b82f6",
  chosenId = null
) {
  const paired = (candidates || []).filter(
    (c) =>
      typeof c.score === "number" &&
      Number.isFinite(c.score) &&
      typeof c.public_score === "number" &&
      Number.isFinite(c.public_score)
  );
  if (!paired.length) return "";

  const w = 440;
  const h = 172;
  const pad = { l: 52, r: 16, t: 16, b: 26 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const xs = paired.map((c) => c.score);
  const ys = paired.map((c) => c.public_score);
  if (typeof baselineLocal === "number" && Number.isFinite(baselineLocal)) xs.push(baselineLocal);
  if (typeof t0Public === "number" && Number.isFinite(t0Public)) ys.push(t0Public);

  const [xMin, xMax] = computeBounds(xs);
  const [yMin, yMax] = computeBounds(ys);
  // Orient both axes so right = better local dev, top = better real Public LB
  const xFn = (v) => {
    const ratio = (v - xMin) / (xMax - xMin || 1);
    return pad.l + (metricMode === "min" ? 1 - ratio : ratio) * iw;
  };
  const yFn = (v) => {
    const ratio = (v - yMin) / (yMax - yMin || 1);
    return pad.t + ih - (metricMode === "min" ? 1 - ratio : ratio) * ih;
  };

  // Concordance check when >= 2 paired points exist
  let agreeHtml = `<span class="mono t-dim">${paired.length} 个双标尺点</span>`;
  if (paired.length >= 2) {
    let concordant = 0;
    let totalPairs = 0;
    for (let i = 0; i < paired.length; i += 1) {
      for (let j = i + 1; j < paired.length; j += 1) {
        const dx = paired[j].score - paired[i].score;
        const dy = paired[j].public_score - paired[i].public_score;
        if (Math.abs(dx) < 1e-12 || Math.abs(dy) < 1e-12) continue;
        totalPairs += 1;
        if ((dx > 0 && dy > 0) || (dx < 0 && dy < 0)) concordant += 1;
      }
    }
    if (totalPairs > 0) {
      const pct = Math.round((concordant / totalPairs) * 100);
      const cls = pct >= 65 ? "tb-ok" : "tb-warn";
      agreeHtml = `<span class="mono ${cls}">${pct >= 65 ? "同向校准" : "存在偏移"} ${pct}%</span>`;
    }
  }

  const yGrid = [0, 0.5, 1]
    .map((frac) => {
      const ratio = 1 - frac;
      const val = metricMode === "min" ? yMax - ratio * (yMax - yMin) : yMin + ratio * (yMax - yMin);
      const y = pad.t + frac * ih;
      return `
        <line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${w - pad.r}" y2="${y.toFixed(1)}" stroke="var(--rb-line)" stroke-width="1" />
        <text x="${pad.l - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--rb-fg-3)" font-size="9" class="mono">${escapeHtml(fmtScore(val))}</text>`;
    })
    .join("");

  let refSvg = "";
  if (typeof t0Public === "number" && Number.isFinite(t0Public)) {
    const ty = yFn(t0Public).toFixed(1);
    refSvg += `
      <line x1="${pad.l}" y1="${ty}" x2="${w - pad.r}" y2="${ty}" stroke="var(--rb-pub)" stroke-dasharray="3 3" stroke-width="1" opacity="0.7" />
      <text x="${w - pad.r - 2}" y="${(Number(ty) - 4).toFixed(1)}" text-anchor="end" fill="var(--rb-pub)" font-size="8.5" class="mono">T0 LB ${escapeHtml(fmtScore(t0Public))}</text>`;
  }
  if (typeof baselineLocal === "number" && Number.isFinite(baselineLocal)) {
    const bx = xFn(baselineLocal).toFixed(1);
    refSvg += `<line x1="${bx}" y1="${pad.t}" x2="${bx}" y2="${pad.t + ih}" stroke="var(--rb-fg-3)" stroke-dasharray="3 3" stroke-width="1" opacity="0.55" />`;
  }

  const dotsSvg = paired
    .map((c) => {
      const cx = xFn(c.score).toFixed(1);
      const cy = yFn(c.public_score).toFixed(1);
      const isChosen = chosenId && c.id === chosenId;
      const tip = `${c.id} | Dev ${fmtScore(c.score)} | Public LB ${fmtScore(c.public_score)}`;
      return `
        <g>
          <title>${escapeHtml(tip)}</title>
          ${isChosen ? `<circle cx="${cx}" cy="${cy}" r="7.2" fill="none" stroke="var(--rb-ok-bright)" stroke-width="1.6" />` : ""}
          <circle cx="${cx}" cy="${cy}" r="4.2" fill="${isChosen ? "var(--rb-ok-bright)" : escapeHtml(accentColor)}" stroke="var(--rb-card-solid)" stroke-width="1.5" />
          <text x="${(Number(cx) + 6).toFixed(1)}" y="${(Number(cy) + 3).toFixed(1)}" fill="var(--rb-fg-2)" font-size="8.5" class="mono">${escapeHtml(c.id)}</text>
        </g>`;
    })
    .join("");

  return `
    <div class="plate chart-plate">
      <div class="chart-title">
        <span>双标尺校准 · <span class="mono t-sec">Dev vs Public LB</span></span>
        <span class="chart-legend">${agreeHtml}</span>
      </div>
      <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="双标尺校准散点图">
        <line x1="${pad.l}" y1="${(pad.t + ih).toFixed(1)}" x2="${(w - pad.r).toFixed(1)}" y2="${pad.t}" stroke="var(--rb-line-strong)" stroke-dasharray="2 4" stroke-width="1" opacity="0.55" />
        ${yGrid}
        ${refSvg}
        ${dotsSvg}
        <text x="${pad.l}" y="${h - 6}" fill="var(--rb-fg-3)" font-size="8.5" class="mono">← Dev 弱 (${escapeHtml(metricName)})</text>
        <text x="${w - pad.r}" y="${h - 6}" text-anchor="end" fill="var(--rb-fg-3)" font-size="8.5" class="mono">Dev 强 · 右上=双优 →</text>
      </svg>
    </div>`;
}
