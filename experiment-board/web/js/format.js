const HTML_ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

const COMP_SHORT_NAMES = {
  "climx-main-track": "climx",
  "gemma-4-developer-agent": "gemma4",
  "gemma-4-developer-agent-paper": "gemma4-paper",
  "low-cost-motor-imagery-decoding-for-rehab-cross-subject": "eeg-mi",
  "low-cost-motor-imagery-decoding-for-rehab": "eeg-single",
  "neurips-2026-smart-buildings": "smart-buildings",
  "memecoins-pump-or-dump": "memecoins",
  "google-verifiable-quantum-circuit-compilation": "quantum",
  "the-3lc-low-light-detection-challenge": "3lc",
  "squares-in-squares": "squares",
  "enveda-CASMI26-molecule-id-mass-spectra": "enveda",
  "misconception-detection-in-k-12-student-math-workings": "math-miscon",
  "soil-grain-size-from-photos": "soil-grain",
  "arc-prize-2026-arc-agi-3": "arc-agi-3",
  "arc-prize-2026-arc-agi-2": "arc-agi-2",
  "arc-prize-2026-paper-track": "arc-paper",
  "name-that-llm": "name-llm",
  "one-dollar": "one-dollar",
  "2026-ieee-big-data-traffic-flow-bench": "traffic-flow",
  "filament-segmentation-2026": "filament",
  "predicting-housing-affordability-in-the-u-s": "us-housing",
  "tabular-time-series-trading-signal-classification": "ts-trading",
  "the-atf-effects": "atf-effects",
  "umud-challenge-muscle-architecture-in-ultrasound-data": "umud-muscle",
  "aibuildfest-2026-own-your-ai": "aibuildfest",
  "flag-os-open-computing-global-challenge-season-2": "flag-os-s2",
  "flag-os-open-computing-global-challenge-track-1": "flag-os-t1",
  "flag-os-open-computing-global-challenge-track-2": "flag-os-t2",
  "nfl-big-data-bowl-2027": "nfl-2027",
  "python-postgre-sql-data-pipeline-optimization-challenge": "pg-pipeline",
  "build-with-ai-smart-automation-robotics-and-vision": "build-robotics",
  "build-arena-human-ai-engineering-challenge": "build-arena",
  "chi-bench": "chi-bench",
  "generalist-gaming-agent": "gaming-agent",
  "mesogeos-plus-one": "mesogeos+1",
  "rogii-2-wellbore-curve-tracing": "rogii-wellbore",
  "santa-2026": "santa-2026",
  sharechat: "sharechat",
  "siclink-mouse-visual-reconstruction-bci-challenge": "siclink-bci",
  "vr-calibration-free-emg-challenge-pieeg": "vr-emg",
  "meddroid-v9-hackathon": "meddroid-v9",
  "physical-engineerings-last-exam": "phys-eng-exam",
  "soccer-feature-design-hackathon": "soccer-feat",
  kagglewars: "kagglewars",
  "hackaton-de-ia-devfest-ayacucho-2026": "devfest-ia",
  // MLE-Bench Lite 22 official tasks
  "aerial-cactus-identification": "cactus",
  "aptos2019-blindness-detection": "aptos2019",
  "denoising-dirty-documents": "denoising-docs",
  "detecting-insults-in-social-commentary": "insults",
  "dog-breed-identification": "dog-breed",
  "dogs-vs-cats-redux-kernels-edition": "dogs-vs-cats",
  "histopathologic-cancer-detection": "histo-cancer",
  "jigsaw-toxic-comment-classification-challenge": "jigsaw-toxic",
  "leaf-classification": "leaf",
  "mlsp-2013-birds": "mlsp-birds",
  "new-york-city-taxi-fare-prediction": "nyc-taxi",
  "nomad2018-predict-transparent-conductors": "nomad2018",
  "plant-pathology-2020-fgvc7": "plant-path-20",
  "random-acts-of-pizza": "pizza",
  "ranzcr-clip-catheter-line-classification": "ranzcr-clip",
  "siim-isic-melanoma-classification": "siim-melanoma",
  "spooky-author-identification": "spooky-author",
  "tabular-playground-series-dec-2021": "tps-dec21",
  "tabular-playground-series-may-2022": "tps-may22",
  "text-normalization-challenge-english-language": "text-norm-en",
  "text-normalization-challenge-russian-language": "text-norm-ru",
  "the-icml-2013-whale-challenge-right-whale-redux": "whale-redux",
};

const COMP_COLORS = {
  obscura: "#6366f1",
  "climx-main-track": "#0ea5e9",
  "gemma-4-developer-agent": "#10b981",
  "neurips-2026-smart-buildings": "#f59e0b",
  "low-cost-motor-imagery-decoding-for-rehab-cross-subject": "#f43f5e",
  "low-cost-motor-imagery-decoding-for-rehab": "#fb7185",
  "memecoins-pump-or-dump": "#f97316",
  "google-verifiable-quantum-circuit-compilation": "#8b5cf6",
  "the-3lc-low-light-detection-challenge": "#14b8a6",
  "enveda-CASMI26-molecule-id-mass-spectra": "#06b6d4",
  "misconception-detection-in-k-12-student-math-workings": "#ec4899",
  "soil-grain-size-from-photos": "#d97706",
  "arc-prize-2026-arc-agi-3": "#3b82f6",
  "name-that-llm": "#8b5cf6",
  "one-dollar": "#10b981",
  sharechat: "#3b82f6",
  "santa-2026": "#ec4899",
  "squares-in-squares": "#6366f1",
  "generalist-gaming-agent": "#14b8a6",
  "physical-engineerings-last-exam": "#d97706",
};

const FALLBACK_PALETTE = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#0ea5e9", "#f43f5e"];

export function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value).replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

export function compColor(slug) {
  if (!slug) return "#3b82f6";
  if (COMP_COLORS[slug]) return COMP_COLORS[slug];
  let h = 0;
  for (let i = 0; i < slug.length; i += 1) h = (h * 31 + slug.charCodeAt(i)) >>> 0;
  return FALLBACK_PALETTE[h % FALLBACK_PALETTE.length];
}

export function iconChevron(dir = "right") {
  const rot = { right: 0, down: 90, left: 180, up: 270 }[dir] || 0;
  return `<svg class="ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="transform:rotate(${rot}deg)"><path d="M6 3.5L10.5 8 6 12.5"/></svg>`;
}

export function iconTrophy() {
  return `<svg class="ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 2.5h7v4a3.5 3.5 0 0 1-7 0v-4z"/><path d="M4.5 4H2.5a1.5 1.5 0 0 0 0 3h2M11.5 4h2a1.5 1.5 0 0 1 0 3h-2M8 10v3.5M5.5 13.5h5"/></svg>`;
}

export function iconArchive() {
  return `<svg class="ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="12" height="3" rx="1"/><path d="M3.2 6v6.5a1 1 0 0 0 1 1h7.6a1 1 0 0 0 1-1V6"/><path d="M6.5 9.2h3"/></svg>`;
}

export function shortComp(slug) {
  if (!slug) return "—";
  return COMP_SHORT_NAMES[slug] || slug;
}

export function shortVer(ver) {
  if (!ver) return "";
  return String(ver).replace(/-20\d{6}$/, "").replace(/^p-paradigm-/, "");
}

export function fmtScore(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs === 0) return "0";
  if (abs < 0.001) return value.toExponential(3);
  if (abs < 10) return value.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
  if (abs < 1000) return value.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  return value.toFixed(2);
}

export function fmtDeltaChip(delta, mode = "max") {
  if (typeof delta !== "number" || !Number.isFinite(delta) || Math.abs(delta) < 1e-12) return "";
  const isImprove = delta > 0;
  const cls = isImprove ? "up" : "dn";
  const sign = mode === "min" ? (isImprove ? "−" : "+") : (isImprove ? "+" : "−");
  return `<span class="delta-tag ${cls}">${sign}${escapeHtml(fmtScore(Math.abs(delta)))}</span>`;
}

export function fmtDuration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "—";
  const neg = seconds < 0;
  const s = Math.max(0, Math.round(Math.abs(seconds)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const remS = s % 60;
  let body;
  if (h >= 1) body = `${h}h${String(m).padStart(2, "0")}m`;
  else if (m >= 1) body = `${m}m`;
  else body = `${remS}s`;
  return neg ? `-${body}` : body;
}

export function fmtScoreLatency(sl) {
  const sec =
    typeof sl === "number"
      ? sl
      : sl && typeof sl.avg_seconds === "number"
        ? sl.avg_seconds
        : null;
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec <= 0) return "";
  if (sec < 90) return `~${Math.round(sec)}s`;
  if (sec < 600) return `~${(sec / 60).toFixed(1).replace(/\.0$/, "")}m`;
  if (sec < 5400) return `~${Math.round(sec / 60)}m`;
  return `~${(sec / 3600).toFixed(1).replace(/\.0$/, "")}h`;
}

export function formatScoreLatencyTooltip(sl) {
  if (!sl || typeof sl.avg_seconds !== "number" || !Number.isFinite(sl.avg_seconds) || sl.avg_seconds <= 0) {
    return "";
  }
  const parts = [`平均出分耗时 ${fmtScoreLatency(sl.avg_seconds)}`];
  const cnt = typeof sl.sample_count === "number" ? sl.sample_count : 1;
  if (
    cnt > 1 &&
    typeof sl.median_seconds === "number" &&
    typeof sl.min_seconds === "number" &&
    typeof sl.max_seconds === "number"
  ) {
    parts.push(`中位 ${fmtScoreLatency(sl.median_seconds)}`);
    parts.push(`区间 ${fmtScoreLatency(sl.min_seconds)}~${fmtScoreLatency(sl.max_seconds)}`);
  }
  if (
    typeof sl.avg_total_seconds === "number" &&
    Number.isFinite(sl.avg_total_seconds) &&
    sl.avg_total_seconds - sl.avg_seconds >= 300
  ) {
    parts.push(`含Kernel全程 ${fmtScoreLatency(sl.avg_total_seconds)}`);
  }
  return `${parts.join(" · ")} (n=${cnt})`;
}

export function fmtEpoch(epoch, short = false) {
  if (typeof epoch !== "number" || !Number.isFinite(epoch)) return "—";
  const d = new Date(epoch * 1000);
  if (Number.isNaN(d.getTime())) return "—";
  const pad = (n) => String(n).padStart(2, "0");
  const md = `${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (short) return `${md} ${hm}`;
  return `${d.getFullYear()}-${md} ${hm}:${pad(d.getSeconds())}`;
}

export function fmtRelativeAgo(epoch, nowEpoch) {
  if (typeof epoch !== "number" || !Number.isFinite(epoch)) return "—";
  const ref = typeof nowEpoch === "number" ? nowEpoch : Date.now() / 1000;
  const diff = Math.max(0, Math.round(ref - epoch));
  if (diff < 60) return "刚刚";
  if (diff < 3600) return `${Math.floor(diff / 60)}m前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h前`;
  return `${Math.floor(diff / 86400)}d前`;
}

export function fmtCount(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return "—";
  if (n >= 10000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

export function fmtCost(costUsd) {
  if (typeof costUsd !== "number" || !Number.isFinite(costUsd)) return "";
  return `$${costUsd.toFixed(costUsd >= 10 ? 2 : 3)}`;
}

export function fmtTokens(n) {
  if (typeof n !== "number" || !Number.isFinite(n)) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(Math.round(n));
}

export function statusDot(status) {
  const s = String(status || "unknown").toLowerCase();
  const cls = ["running", "closeout", "crashed", "failed", "blocked", "completed"].includes(s) ? s : "";
  return `<span class="status-dot ${cls}" title="${escapeHtml(s)}"></span>`;
}

export function isScoreAtLeast(candidate, ref, direction = "max") {
  if (typeof candidate !== "number" || !Number.isFinite(candidate)) return false;
  if (typeof ref !== "number" || !Number.isFinite(ref)) return false;
  return direction === "min" ? candidate <= ref + 1e-12 : candidate >= ref - 1e-12;
}

export function isScoreStrictlyBetter(candidate, ref, direction = "max") {
  if (typeof candidate !== "number" || !Number.isFinite(candidate)) return false;
  if (typeof ref !== "number" || !Number.isFinite(ref)) return false;
  return direction === "min" ? candidate < ref - 1e-12 : candidate > ref + 1e-12;
}

export function fmtCompactScore(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs === 0) return "0";
  if (abs < 0.001) return value.toExponential(2);
  if (abs < 10) return value.toFixed(5).replace(/0+$/, "").replace(/\.$/, "");
  if (abs < 1000) return value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  return value.toFixed(1);
}

const COMP_MONOGRAMS = {
  obscura: "OB",
  "gemma-4-developer-agent": "G4",
  "climx-main-track": "CX",
  "low-cost-motor-imagery-decoding-for-rehab-cross-subject": "EG",
  "low-cost-motor-imagery-decoding-for-rehab": "ES",
  "neurips-2026-smart-buildings": "SB",
  "google-verifiable-quantum-circuit-compilation": "QC",
  "squares-in-squares": "SQ",
  "the-3lc-low-light-detection-challenge": "3L",
  "memecoins-pump-or-dump": "MC",
  "enveda-CASMI26-molecule-id-mass-spectra": "EV",
  "misconception-detection-in-k-12-student-math-workings": "MM",
  "soil-grain-size-from-photos": "SG",
  "arc-prize-2026-arc-agi-3": "AR",
  "name-that-llm": "NL",
  "one-dollar": "1$",
  sharechat: "SC",
  "santa-2026": "SA",
  "generalist-gaming-agent": "GA",
  "physical-engineerings-last-exam": "PE",
};

export function compMonogram(slug) {
  if (!slug) return "RS";
  if (COMP_MONOGRAMS[slug]) return COMP_MONOGRAMS[slug];
  const short = shortComp(slug).replace(/[^a-zA-Z0-9]/g, "");
  return (short.slice(0, 2) || "RS").toUpperCase();
}

export function computeMedalRanks(total) {
  if (typeof total !== "number" || !Number.isFinite(total) || total <= 0) {
    return { gold: null, silver: null, bronze: null };
  }
  const n = Math.floor(total);
  let gold;
  let silver;
  let bronze;
  if (n < 100) {
    gold = Math.floor(n / 10);
    silver = Math.floor((n * 20) / 100);
    bronze = Math.floor((n * 40) / 100);
  } else if (n < 250) {
    gold = 10;
    silver = Math.floor((n * 20) / 100);
    bronze = Math.floor((n * 40) / 100);
  } else if (n < 1000) {
    gold = 10 + Math.floor(n / 500);
    silver = 50;
    bronze = 100;
  } else {
    gold = 10 + Math.floor(n / 500);
    silver = Math.floor((n * 5) / 100);
    bronze = Math.floor((n * 10) / 100);
  }
  const norm = (r) => (r >= 1 ? Math.min(r, n) : null);
  return { gold: norm(gold), silver: norm(silver), bronze: norm(bronze) };
}

export function getMedalTier(rank, total) {
  if (
    typeof rank !== "number" ||
    typeof total !== "number" ||
    !Number.isFinite(rank) ||
    !Number.isFinite(total) ||
    rank <= 0 ||
    total <= 0
  ) {
    return null;
  }
  const cut = computeMedalRanks(total);
  if (cut.gold !== null && rank <= cut.gold) return "gold";
  if (cut.silver !== null && rank <= cut.silver) return "silver";
  if (cut.bronze !== null && rank <= cut.bronze) return "bronze";
  return null;
}

export function getRankPctInfo(rank, total, explicitMedalTier = undefined) {
  if (
    typeof rank !== "number" ||
    typeof total !== "number" ||
    !Number.isFinite(rank) ||
    !Number.isFinite(total) ||
    rank <= 0 ||
    total <= 0
  ) {
    return null;
  }
  const pct = Math.min(100, Math.max(0.01, (rank / total) * 100));
  const pctLabel = `前${pct < 1 ? pct.toFixed(2) : pct.toFixed(1)}%`;
  let medal;
  if (typeof explicitMedalTier === "string") {
    const norm = explicitMedalTier.trim().toLowerCase();
    medal = norm === "gold" || norm === "silver" || norm === "bronze" ? norm : null;
  } else {
    medal = getMedalTier(rank, total);
  }
  const medalLabel = medal === "gold" ? "金" : medal === "silver" ? "银" : medal === "bronze" ? "铜" : "";
  const tier = medal || (pct <= 20 ? "top20" : "base");
  const barPct = Math.max(6, Math.min(100, 100 - pct));
  return { pct, label: pctLabel, medal, medalLabel, tier, barPct };
}

export function renderRankPctBadge(rank, total) {
  const info = getRankPctInfo(rank, total);
  if (!info) return "";
  const text = info.medalLabel ? `${info.medalLabel} · ${info.label}` : info.label;
  const tip = info.medalLabel ? `当前处于${info.medalLabel}牌区 (${info.label})` : info.label;
  return `<span class="pct-badge ${info.tier} mono" title="${escapeHtml(tip)}">${escapeHtml(text)}</span>`;
}

export function hasMedalCutoffs(bm) {
  if (!bm) return false;
  return (
    (typeof bm.lb_gold === "number" && Number.isFinite(bm.lb_gold)) ||
    (typeof bm.lb_silver === "number" && Number.isFinite(bm.lb_silver)) ||
    (typeof bm.lb_bronze === "number" && Number.isFinite(bm.lb_bronze))
  );
}

export function formatMedalTooltip(bm) {
  if (!bm) return "";
  const parts = [];
  const defs = [
    ["金", bm.lb_gold, bm.lb_gold_rank],
    ["银", bm.lb_silver, bm.lb_silver_rank],
    ["铜", bm.lb_bronze, bm.lb_bronze_rank],
  ];
  for (const [lbl, sc, rk] of defs) {
    if (typeof sc === "number" && Number.isFinite(sc)) {
      parts.push(`${lbl}${rk ? `(#${rk})` : ""} ${fmtScore(sc)}`);
    }
  }
  return parts.join(" · ");
}

export function renderMedalCutoffs(bm, opts = {}) {
  if (!hasMedalCutoffs(bm)) return "";
  const dir = bm.direction || "max";
  const my = bm.my_public;
  const showRanks = Boolean(opts.showRanks);
  const compact = Boolean(opts.compact);
  const defs = [
    { key: "gold", lbl: "金", full: "金牌线", sc: bm.lb_gold, rk: bm.lb_gold_rank },
    { key: "silver", lbl: "银", full: "银牌线", sc: bm.lb_silver, rk: bm.lb_silver_rank },
    { key: "bronze", lbl: "铜", full: "铜牌线", sc: bm.lb_bronze, rk: bm.lb_bronze_rank },
  ];
  const chips = defs
    .filter((d) => typeof d.sc === "number" && Number.isFinite(d.sc))
    .map((d) => {
      const hit = isScoreAtLeast(my, d.sc, dir);
      const rkTag = showRanks && d.rk ? `<i class="m-rk">#${d.rk}</i>` : "";
      const tip = `${d.full}${d.rk ? ` (#${d.rk})` : ""}: ${fmtScore(d.sc)}${hit ? " · 已达标" : ""}`;
      return `<span class="m-chip ${d.key}${hit ? " is-hit" : ""}" title="${escapeHtml(tip)}"><b class="m-lbl">${d.lbl}</b>${rkTag}<span class="m-sc">${escapeHtml(fmtCompactScore(d.sc))}</span></span>`;
    });
  if (!chips.length) return "";
  return `<span class="medal-chips${compact ? " is-compact" : ""} mono">${chips.join("")}</span>`;
}

export function nextMedalTarget(bm) {
  if (!bm) return null;
  const dir = bm.direction || "max";
  const my = bm.my_public;
  if (typeof my !== "number" || !Number.isFinite(my)) return null;
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);

  const steps = [
    { key: "bronze", label: "铜牌线", shortLabel: "铜", score: bm.lb_bronze, rank: bm.lb_bronze_rank },
    { key: "silver", label: "银牌线", shortLabel: "银", score: bm.lb_silver, rank: bm.lb_silver_rank },
    { key: "gold", label: "金牌线", shortLabel: "金", score: bm.lb_gold, rank: bm.lb_gold_rank },
  ].filter((s) => isNum(s.score));

  if (steps.length) {
    for (const st of steps) {
      if (!isScoreAtLeast(my, st.score, dir)) {
        return { ...st, reachedAll: false };
      }
    }
    if (isNum(bm.lb_top1)) {
      return {
        key: "top1",
        label: "榜首",
        shortLabel: "#1",
        score: bm.lb_top1,
        rank: 1,
        reachedAll: isScoreAtLeast(my, bm.lb_top1, dir),
      };
    }
    return { ...steps[steps.length - 1], reachedAll: true };
  }

  if (isNum(bm.lb_top10) && !isScoreAtLeast(my, bm.lb_top10, dir)) {
    return { key: "top10", label: "Top10", shortLabel: "T10", score: bm.lb_top10, rank: 10, reachedAll: false };
  }
  if (isNum(bm.lb_top1)) {
    return {
      key: "top1",
      label: "榜首",
      shortLabel: "#1",
      score: bm.lb_top1,
      rank: 1,
      reachedAll: isScoreAtLeast(my, bm.lb_top1, dir),
    };
  }
  return null;
}

export function computeStandingsStats(list) {
  const arr = Array.isArray(list) ? list : [];
  let gold = 0;
  let silver = 0;
  let bronze = 0;
  let top1 = 0;
  let top10 = 0;
  let top20 = 0;
  let beatOs = 0;
  let osComparable = 0;
  const pcts = [];
  const scores100 = [];

  for (const s of arr) {
    if (!s) continue;
    const dir = s.direction || "max";
    if (isScoreAtLeast(s.my_public, s.lb_top1, dir) || s.rank === 1) {
      top1 += 1;
    }
    if (
      typeof s.my_public === "number" &&
      Number.isFinite(s.my_public) &&
      typeof s.open_source_best === "number" &&
      Number.isFinite(s.open_source_best)
    ) {
      osComparable += 1;
      if (isScoreStrictlyBetter(s.my_public, s.open_source_best, dir)) {
        beatOs += 1;
      }
    }
    const info = getRankPctInfo(
      s.rank,
      s.total_teams,
      typeof s.medal_tier === "string" ? s.medal_tier : undefined
    );
    if (!info) continue;
    pcts.push(info.pct);
    scores100.push(100 - info.pct);
    if (info.pct <= 10) top10 += 1;
    if (info.pct <= 20) top20 += 1;
    if (info.medal === "gold") gold += 1;
    else if (info.medal === "silver") silver += 1;
    else if (info.medal === "bronze") bronze += 1;
  }

  const rankedCount = pcts.length;
  const sortedPcts = pcts.slice().sort((a, b) => a - b);
  const avgPct = rankedCount ? pcts.reduce((a, b) => a + b, 0) / rankedCount : null;
  const medianPct = rankedCount
    ? rankedCount % 2 === 1
      ? sortedPcts[(rankedCount - 1) / 2]
      : (sortedPcts[rankedCount / 2 - 1] + sortedPcts[rankedCount / 2]) / 2
    : null;
  const avgScore100 = avgPct !== null ? 100 - avgPct : null;
  const medianScore100 = medianPct !== null ? 100 - medianPct : null;

  return {
    total: arr.length,
    rankedCount,
    gold,
    silver,
    bronze,
    medalTotal: gold + silver + bronze,
    top1,
    top10,
    top20,
    beatOs,
    osComparable,
    avgPct,
    medianPct,
    avgScore100,
    medianScore100,
  };
}

export function formatBeatOsStat(stats) {
  const beatOs = stats && typeof stats.beatOs === "number" && Number.isFinite(stats.beatOs) ? stats.beatOs : 0;
  const osComparable =
    stats && typeof stats.osComparable === "number" && Number.isFinite(stats.osComparable) ? stats.osComparable : 0;
  if (osComparable <= 0) {
    return {
      beatOs: 0,
      osComparable: 0,
      hasComparable: false,
      ratioText: "0/0",
      pct: null,
    };
  }
  return {
    beatOs,
    osComparable,
    hasComparable: true,
    ratioText: `${beatOs}/${osComparable}`,
    pct: Math.round((beatOs / osComparable) * 100),
  };
}

export function renderMedalCountChips(stats) {
  if (!stats) return "";
  const items = [
    { key: "gold", lbl: "金", n: stats.gold || 0 },
    { key: "silver", lbl: "银", n: stats.silver || 0 },
    { key: "bronze", lbl: "铜", n: stats.bronze || 0 },
  ];
  return `<span class="medal-chips is-compact mono">${items
    .map(
      (it) =>
        `<span class="m-chip ${it.key}${it.n > 0 ? " is-hit" : ""}"><b class="m-lbl">${it.lbl}</b><span class="m-sc">${it.n}</span></span>`
    )
    .join("")}</span>`;
}

export function parseDeadlineRemainingSec(deadline, nowEpoch) {
  if (!deadline) return null;
  const raw = String(deadline).trim();
  if (!raw) return null;
  const iso = raw.includes("T") ? raw : raw.replace(" ", "T");
  const ms = Date.parse(iso.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (!Number.isFinite(ms)) return null;
  const nowMs = typeof nowEpoch === "number" && Number.isFinite(nowEpoch) ? nowEpoch * 1000 : Date.now();
  return (ms - nowMs) / 1000;
}

export function renderDeadlineBadge(deadline, ended, nowEpoch) {
  if (!deadline) return "";
  const raw = String(deadline).trim();
  const md = raw.length >= 10 ? raw.slice(5, 10) : raw;
  const remSec = parseDeadlineRemainingSec(raw, nowEpoch);
  if (remSec === null) {
    return `<span class="sb-dl-pill calm mono" title="截止 ${escapeHtml(raw)} UTC">止${escapeHtml(md)}</span>`;
  }
  if (ended || remSec <= 0) {
    return `<span class="sb-dl-pill ended mono" title="已截榜 ${escapeHtml(raw)} UTC">止${escapeHtml(md)}</span>`;
  }
  const days = remSec / 86400;
  let remTxt;
  if (days < 1) {
    remTxt = `剩${Math.max(1, Math.round(remSec / 3600))}h`;
  } else if (days < 10) {
    remTxt = `剩${days.toFixed(1).replace(/\.0$/, "")}天`;
  } else {
    remTxt = `剩${Math.round(days)}天`;
  }
  const cls = days <= 7 ? "crit" : days <= 21 ? "warn" : "calm";
  return `<span class="sb-dl-pill ${cls} mono" title="截止 ${escapeHtml(raw)} UTC（${escapeHtml(remTxt)}）">止${escapeHtml(md)}·${escapeHtml(remTxt)}</span>`;
}

export function renderRankDelta(delta, deltaDate) {
  if (typeof delta !== "number" || !Number.isFinite(delta) || delta === 0) return "";
  const up = delta > 0;
  const arrow = up ? "↑" : "↓";
  const abs = Math.abs(Math.round(delta));
  const tip = `${deltaDate ? `较 ${deltaDate} ` : ""}${up ? "上升" : "下降"} ${abs} 名`;
  return `<span class="rk-delta ${up ? "up" : "down"} mono" title="${escapeHtml(tip)}">${arrow}${abs}</span>`;
}

export function renderMarkdownSafe(rawMd) {
  if (!rawMd) return `<div class="t-dim">空文档</div>`;
  const lines = String(rawMd).replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inCode = false;
  let inList = false;
  const closeList = () => {
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
  };
  const inlineFmt = (s) =>
    escapeHtml(s)
      .replace(/`([^`]+)`/g, '<code class="md-code mono">$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim().startsWith("```")) {
      closeList();
      if (!inCode) {
        inCode = true;
        out.push('<pre class="md-pre mono">');
      } else {
        inCode = false;
        out.push("</pre>");
      }
      continue;
    }
    if (inCode) {
      out.push(`${escapeHtml(line)}\n`);
      continue;
    }
    const trim = line.trim();
    if (!trim) {
      closeList();
      continue;
    }
    const hm = trim.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      closeList();
      const lvl = Math.min(4, hm[1].length + 1);
      out.push(`<h${lvl} class="md-h md-h${hm[1].length}">${inlineFmt(hm[2])}</h${lvl}>`);
      continue;
    }
    if (trim.startsWith("> ")) {
      closeList();
      out.push(`<blockquote class="md-quote">${inlineFmt(trim.slice(2))}</blockquote>`);
      continue;
    }
    if (/^[-*+]\s+/.test(trim)) {
      if (!inList) {
        out.push('<ul class="md-ul">');
        inList = true;
      }
      out.push(`<li>${inlineFmt(trim.replace(/^[-*+]\s+/, ""))}</li>`);
      continue;
    }
    if (/^\d+\.\s+/.test(trim)) {
      if (!inList) {
        out.push('<ul class="md-ul">');
        inList = true;
      }
      out.push(`<li>${inlineFmt(trim)}</li>`);
      continue;
    }
    closeList();
    out.push(`<p class="md-p">${inlineFmt(trim)}</p>`);
  }
  closeList();
  if (inCode) out.push("</pre>");
  return `<div class="md-body">${out.join("")}</div>`;
}

// ── Shared business predicates (Item #426 unified semantics) ──

function isFiniteNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export const GEN1_ACTIVE_OR_CRASHED_STATUSES = new Set(["running", "closeout", "crashed"]);
export const GEN1_LIVE_RUNNING_STATUSES = new Set(["running", "closeout"]);

export function isGen1ActiveOrCrashed(runOrStatus) {
  const s =
    typeof runOrStatus === "string"
      ? runOrStatus
      : runOrStatus && typeof runOrStatus === "object"
        ? runOrStatus.effective_status
        : "";
  return GEN1_ACTIVE_OR_CRASHED_STATUSES.has(String(s || "").trim().toLowerCase());
}

export function isGen1LiveRunning(runOrStatus) {
  const s =
    typeof runOrStatus === "string"
      ? runOrStatus
      : runOrStatus && typeof runOrStatus === "object"
        ? runOrStatus.effective_status
        : "";
  return GEN1_LIVE_RUNNING_STATUSES.has(String(s || "").trim().toLowerCase());
}

export const GEN2_ACTIVE_PHASES = new Set([
  "init",
  "starting",
  "research",
  "submission",
  "waiting_for_platform",
  "waiting_for_help",
  "waiting_for_quota",
  "platform_followup",
]);

export const GEN2_WAITING_PHASES = new Set([
  "waiting_for_platform",
  "waiting_for_help",
  "waiting_for_quota",
]);

export function inferGen2Line(r) {
  if (!r || typeof r !== "object") return "kaggle";
  const rawLine = String(r.line || "").trim().toLowerCase();
  if (rawLine === "kaggle" || rawLine === "darvin" || rawLine === "research") {
    return rawLine;
  }
  const lowId = String(r.run_id || "").toLowerCase();
  const lowTask = String(r.task || r.competition || "").toLowerCase();
  if (lowId.includes("darvin") || lowId.includes("ppt322") || lowId.includes("word") || lowTask.includes("darvin")) {
    return "darvin";
  }
  if (
    lowId.includes("traffic") ||
    lowId.includes("mlebench") ||
    lowId.includes("rsi-research") ||
    lowId.includes("research") ||
    lowTask.includes("traffic") ||
    lowTask.includes("mlebench") ||
    lowTask.includes("research")
  ) {
    return "research";
  }
  return "kaggle";
}

export function getGen2LifecycleInfo(r) {
  if (!r || typeof r !== "object") {
    return {
      phase: "",
      effectiveStatus: "",
      lifecycleState: "",
      isActive: false,
      isRunning: false,
      isWaiting: false,
      isFollowup: false,
      isBoxStopped: false,
      holdsGpuLease: false,
      isCrashed: false,
      isCompleted: false,
      heartbeatStale: false,
      waitingLabel: "",
      phaseTone: "",
    };
  }
  const phase = String(r.phase || "").trim().toLowerCase();
  const effectiveStatus = String(r.effective_status || "").trim().toLowerCase();
  const lifecycleState = String(r.lifecycle_state || "").trim().toLowerCase();

  // Prioritize authoritative server lifecycle_state / effective_status over stale raw phase (BASE-P1-4).
  const hasAuthCompleted =
    lifecycleState === "sealed" ||
    effectiveStatus === "completed" ||
    effectiveStatus === "completed_with_error";
  const hasAuthCrashed =
    !hasAuthCompleted &&
    (lifecycleState === "crashed" ||
      lifecycleState === "fault" ||
      effectiveStatus === "crashed" ||
      effectiveStatus === "failed");
  const hasAuthActive =
    !hasAuthCompleted &&
    !hasAuthCrashed &&
    (lifecycleState === "active" ||
      lifecycleState === "running" ||
      lifecycleState === "waiting" ||
      lifecycleState === "followup" ||
      effectiveStatus === "running");
  const hasAuth = hasAuthCompleted || hasAuthCrashed || hasAuthActive;

  const isCrashed =
    hasAuthCrashed ||
    (!hasAuth && (phase === "fault" || phase === "exited" || phase === "expired"));

  const isCompleted =
    hasAuthCompleted ||
    (!hasAuth && !isCrashed && (phase === "sealed" || phase === "stopped"));

  const isActive =
    hasAuthActive ||
    (!hasAuth && !isCrashed && !isCompleted && GEN2_ACTIVE_PHASES.has(phase));

  const isWaiting = isActive && GEN2_WAITING_PHASES.has(phase);
  const isFollowup = isActive && phase === "platform_followup";
  const isBoxStopped = r.box_stopped === true;
  const holdsGpuLease =
    typeof r.holds_gpu_lease === "boolean" ? r.holds_gpu_lease : isActive && !(isFollowup && isBoxStopped);
  const heartbeatStale = Boolean(r.heartbeat_stale);

  const waitingLabel =
    phase === "waiting_for_platform"
      ? "等待平台"
      : phase === "waiting_for_help"
        ? "等待协助"
        : phase === "waiting_for_quota"
          ? "等待配额"
          : "";

  return {
    phase,
    effectiveStatus,
    lifecycleState,
    isActive,
    isRunning: isActive && !isWaiting && !isFollowup,
    isWaiting,
    isFollowup,
    isBoxStopped,
    holdsGpuLease,
    isCrashed,
    isCompleted,
    heartbeatStale,
    waitingLabel,
    phaseTone: isCrashed ? "is-crit" : isActive ? "is-live" : "",
  };
}

export const HV_ACTIVE_PHASES_FALLBACK = new Set([
  "queued",
  "dataset_push",
  "dataset_wait",
  "kernel_push",
  "kernel_wait",
  "submit_pending",
  "score_wait",
]);

export function isHarvestJobActive(job) {
  if (!job || typeof job !== "object") return false;
  if (typeof job.is_active === "boolean") return job.is_active;
  return HV_ACTIVE_PHASES_FALLBACK.has(String(job.phase || ""));
}

const CANONICAL_COMP_ALIASES = {
  enveda: "enveda-CASMI26-molecule-id-mass-spectra",
  gemma4: "gemma-4-developer-agent",
  climx: "climx-main-track",
  "eeg-mi": "low-cost-motor-imagery-decoding-for-rehab-cross-subject",
  "smart-buildings": "neurips-2026-smart-buildings",
  quantum: "google-verifiable-quantum-circuit-compilation",
  squares: "squares-in-squares",
  "3lc": "the-3lc-low-light-detection-challenge",
  memecoins: "memecoins-pump-or-dump",
  rogii2: "rogii-2-wellbore-curve-tracing",
  "rogii-wellbore": "rogii-2-wellbore-curve-tracing",
  ntl: "name-that-llm",
  "name-llm": "name-that-llm",
};

export function canonicalCompSlug(slug) {
  const raw = String(slug || "").trim();
  if (!raw) return "";
  return CANONICAL_COMP_ALIASES[raw] || CANONICAL_COMP_ALIASES[raw.toLowerCase()] || raw;
}

function runActivityEpoch(r) {
  if (!r || typeof r !== "object") return 0;
  for (const k of ["last_activity_epoch", "updated_at", "started_epoch"]) {
    const v = r[k];
    if (isFiniteNumber(v) && v > 0) return v;
  }
  return 0;
}

export function aggregateCompetitionActivity(data) {
  const runs = Array.isArray(data && data.runs) ? data.runs : [];
  const gen2Runs = Array.isArray(data && data.gen2_runs) ? data.gen2_runs : [];
  const byCompRuns = new Map();

  const upsert = (slugRaw, runIdRaw, rec) => {
    const slug = canonicalCompSlug(slugRaw);
    if (!slug) return;
    let map = byCompRuns.get(slug);
    if (!map) {
      map = new Map();
      byCompRuns.set(slug, map);
    }
    const rid = String(runIdRaw || "").trim() || `__anon_${map.size}`;
    const prev = map.get(rid);
    if (!prev) {
      map.set(rid, rec);
      return;
    }
    if (rec.ts > prev.ts || (rec.ts === prev.ts && rec.gen >= prev.gen)) {
      map.set(rid, {
        ...rec,
        ts: Math.max(rec.ts, prev.ts),
      });
    }
  };

  for (const r of runs) {
    if (!r || typeof r !== "object") continue;
    const comp = r.canonical_competition || r.competition;
    if (!comp) continue;
    upsert(comp, r.run_id || r.name, {
      gen: 1,
      running: isGen1LiveRunning(r),
      crashed: String(r.effective_status || "").toLowerCase() === "crashed",
      ts: runActivityEpoch(r),
    });
  }

  for (const r of gen2Runs) {
    if (!r || typeof r !== "object") continue;
    if (inferGen2Line(r) !== "kaggle") continue;
    const comp = r.canonical_competition || r.competition;
    if (!comp) continue;
    const lc = getGen2LifecycleInfo(r);
    upsert(comp, r.run_id || r.name, {
      gen: 2,
      running: lc.isActive,
      crashed: lc.isCrashed,
      ts: runActivityEpoch(r),
    });
  }

  const out = new Map();
  for (const [slug, runMap] of byCompRuns.entries()) {
    let total = 0;
    let running = 0;
    let crashed = 0;
    let latestEpoch = 0;
    for (const rec of runMap.values()) {
      total += 1;
      if (rec.running) running += 1;
      if (rec.crashed) crashed += 1;
      if (rec.ts > latestEpoch) latestEpoch = rec.ts;
    }
    out.set(slug, { total, running, crashed, latestEpoch });
  }
  return out;
}

export function getCompetitionActivity(standing, compAgg) {
  const s = standing && typeof standing === "object" ? standing : {};
  const slug = canonicalCompSlug(s.canonical_competition || s.competition);
  const agg = compAgg && slug ? compAgg.get(slug) || null : null;
  const sLatest = isFiniteNumber(s.latest_activity_epoch) ? s.latest_activity_epoch : 0;

  // Prefer v2 backend unified fields directly without double-adding gen2_runs
  if (isFiniteNumber(s.running_count)) {
    return {
      total: isFiniteNumber(s.total_runs) ? s.total_runs : agg ? agg.total : 0,
      running: s.running_count,
      crashed: isFiniteNumber(s.crashed_count) ? s.crashed_count : agg ? agg.crashed : 0,
      latestEpoch: Math.max(sLatest, agg ? agg.latestEpoch : 0),
    };
  }

  // Conservative legacy fallback when backend omits running_count
  if (agg && agg.total > 0) {
    return {
      total: Math.max(agg.total, isFiniteNumber(s.total_runs) ? s.total_runs : 0),
      running: agg.running,
      crashed: agg.crashed,
      latestEpoch: Math.max(sLatest, agg.latestEpoch),
    };
  }

  return {
    total: isFiniteNumber(s.total_runs) ? s.total_runs : 0,
    running: isFiniteNumber(s.active_count) ? s.active_count : 0,
    crashed: isFiniteNumber(s.crashed_count) ? s.crashed_count : 0,
    latestEpoch: sLatest,
  };
}

export function computeOverviewRunningCount(summary, runs = null, gen2Runs = null) {
  const sum = summary && typeof summary === "object" ? summary : {};
  if (isFiniteNumber(sum.total_running_count)) {
    return Math.max(0, sum.total_running_count);
  }
  const hasRunsArg = Array.isArray(runs);
  const hasGen2Arg = Array.isArray(gen2Runs);

  // When run arrays are available, reuse the canonical competition-level deduplicator
  // (canonicalCompSlug + run_id, newer (ts, gen) wins so newer Gen2 crashed overrides stale Gen1 running),
  // then add active non-Kaggle Gen2 runs separately — matching G3 backend summary.total_running_count.
  if (hasRunsArg || hasGen2Arg) {
    const runList = hasRunsArg ? runs : [];
    const g2List = hasGen2Arg ? gen2Runs : [];
    const compAgg = aggregateCompetitionActivity({ runs: runList, gen2_runs: g2List });
    let total = 0;
    for (const rec of compAgg.values()) {
      total += rec.running;
    }
    // Gen1 live runs without a competition slug (not indexed in compAgg)
    const anonG1Ids = new Set();
    for (const r of runList) {
      if (!r || typeof r !== "object") continue;
      if (r.canonical_competition || r.competition) continue;
      if (isGen1LiveRunning(r)) {
        anonG1Ids.add(String(r.run_id || r.name || `__g1_nocomp_${anonG1Ids.size}`));
      }
    }
    total += anonG1Ids.size;
    // Non-Kaggle Gen2 active runs (darvin / research / mlebench) added independently, deduped by run_id
    const nonKaggleG2Ids = new Set();
    for (const r of g2List) {
      if (!r || typeof r !== "object") continue;
      if (inferGen2Line(r) === "kaggle") continue;
      if (getGen2LifecycleInfo(r).isActive) {
        nonKaggleG2Ids.add(String(r.run_id || r.name || `__g2_nk_${nonKaggleG2Ids.size}`));
      }
    }
    total += nonKaggleG2Ids.size;
    return Math.max(0, total);
  }

  // Scalar-only legacy fallback when total_running_count AND run arrays are all absent:
  // never blindly sum potentially overlapping gen1 + gen2 counts.
  const gen1Scalar = isFiniteNumber(sum.gen1_running_count)
    ? sum.gen1_running_count
    : isFiniteNumber(sum.active_count)
      ? sum.active_count
      : 0;
  const gen2Scalar = isFiniteNumber(sum.gen2_active_count) ? sum.gen2_active_count : 0;
  return Math.max(0, gen1Scalar, gen2Scalar);
}

export function getCompRunningCount(comp) {
  if (!comp || typeof comp !== "object") return 0;
  return isFiniteNumber(comp.running_count) ? comp.running_count : isFiniteNumber(comp.active_count) ? comp.active_count : 0;
}

export function defaultQuotaReserve(windowKind) {
  return String(windowKind || "").trim().toLowerCase() === "monthly" ? 150000 : 8000;
}

export function extractGen2Scores(r) {
  if (!r || typeof r !== "object") return { devScore: null, lbScore: null };
  const rawDev =
    r.dev_champion === null
      ? null
      : r.dev_champion && typeof r.dev_champion === "object" && Object.prototype.hasOwnProperty.call(r.dev_champion, "dev_score")
        ? r.dev_champion.dev_score
        : r.dev_score;
  const rawLb = r.public_lb_verified && typeof r.public_lb_verified === "object" ? r.public_lb_verified.score : null;
  return {
    devScore: isFiniteNumber(rawDev) ? rawDev : null,
    lbScore: isFiniteNumber(rawLb) ? rawLb : null,
  };
}

export function classifyPhanthyQuota(snap) {
  const s = snap && typeof snap === "object" ? snap : null;
  const rawState = s && typeof s.quota_state === "string" ? s.quota_state.trim().toLowerCase() : "";
  const wkRaw = s && typeof s.window_kind === "string" ? s.window_kind.trim().toLowerCase() : "";
  const windowKind = wkRaw === "monthly" || wkRaw === "daily" ? wkRaw : null;
  const rawLim = s && s.total_credits !== undefined && s.total_credits !== null ? s.total_credits : s ? s.total_limit_credits : null;
  const base = {
    windowKind,
    isMonthly: windowKind === "monthly",
    isDaily: windowKind === "daily",
    remaining: null,
    limit: isFiniteNumber(rawLim) ? rawLim : null,
    utilizationPct: s && isFiniteNumber(s.utilization_pct) ? s.utilization_pct : null,
    reserve: s && isFiniteNumber(s.default_reserve_credits) ? s.default_reserve_credits : defaultQuotaReserve(windowKind),
    error: s && s.error ? String(s.error) : null,
  };
  if (!s) return { state: "error", ...base, error: "unavailable" };
  if (rawState === "error" || s.available === false) return { state: "error", ...base };
  if (rawState === "unknown" || s.available === null) return { state: "unknown", ...base };
  if (!isFiniteNumber(s.total_remaining_credits)) {
    return { state: "unknown", ...base, error: base.error || "quota_payload_unknown" };
  }
  return { state: "ok", ...base, remaining: s.total_remaining_credits, error: null };
}

export function classifyPiUltraStatus(snap) {
  const s = snap && typeof snap === "object" ? snap : null;
  const relogin =
    (s && typeof s.relogin_command === "string" && s.relogin_command.trim()) ||
    "/mnt/zt/disk4/runtimes/pi-1.10.0/bin/pi auth login google-ai-ultra --no-browser";
  if (!s) {
    return {
      state: "offline",
      level: "offline",
      ready: false,
      fallbackActive: false,
      remainingDays: null,
      elapsedDays: null,
      shortText: "状态未知",
      detailText: "",
      reloginCommand: relogin,
      tooltip: "Pi Google AI Ultra 登录状态读取失败。",
    };
  }
  const rawState = typeof s.state === "string" ? s.state.trim().toLowerCase() : "";
  const isExpiredState = rawState === "expired_or_unlinked" || rawState === "expired";
  const isProbeError = rawState === "probe_error";
  const ready = s.ready === true && !isExpiredState && !isProbeError;
  const rem = isFiniteNumber(s.remaining_days) ? Math.max(0, s.remaining_days) : null;
  const elapsed = isFiniteNumber(s.elapsed_days) ? Math.max(0, s.elapsed_days) : null;
  const alert = s.active_fallback_alert && typeof s.active_fallback_alert === "object" ? s.active_fallback_alert : null;
  const fallbackActive = Boolean(s.fallback_active || alert);
  const probeStale = Boolean(s.probe_stale);
  const remLabel = rem !== null ? `${rem >= 1 ? rem.toFixed(1).replace(/\.0$/, "") : rem.toFixed(1)}天` : "";
  const alertLine = alert
    ? `临时借用 AGY 告警：${alert.reason || "pi_ultra_unavailable"}${alert.run_id ? ` (run=${alert.run_id})` : ""}${alert.ts_iso ? ` @ ${alert.ts_iso}` : ""}`
    : "";
  const staleLine = probeStale
    ? `最近探针超时/异常（${s.last_probe_error || s.check_reason || "probe_timeout"}），已保留上次确认状态。`
    : "";

  if (isProbeError && !ready) {
    return {
      state: "probe_error",
      level: fallbackActive ? "warn" : "offline",
      ready: false,
      fallbackActive,
      remainingDays: rem,
      elapsedDays: elapsed,
      shortText: "探针超时",
      detailText: "稍后重试",
      reloginCommand: relogin,
      tooltip: [
        `Pi Google AI Ultra 探针临时超时或异常（${s.check_reason || "probe_error"}），不会误判为未登录或切入 AGY。`,
        alertLine,
      ]
        .filter(Boolean)
        .join("\n"),
    };
  }

  if (!ready || isExpiredState) {
    const reason = s.check_reason ? ` (${s.check_reason})` : "";
    return {
      state: rawState === "expired" ? "expired" : "expired_or_unlinked",
      level: fallbackActive ? "crit" : "warn",
      ready: false,
      fallbackActive,
      remainingDays: 0,
      elapsedDays: elapsed,
      shortText: fallbackActive ? "已过期 · 借用 AGY" : "未登录 / 已过期",
      detailText: fallbackActive ? "请续登" : "Gemini 将兜底 AGY",
      reloginCommand: relogin,
      tooltip: [
        `Pi Google AI Ultra 未登录或已过 7 天有效期${reason}。`,
        alertLine || "Gemini 4 Neon 只读顾问将临时兜底 GPU16 agy，续登后自动免重启切回 Pi Ultra。",
        `续登命令：${relogin}`,
      ]
        .filter(Boolean)
        .join("\n"),
    };
  }

  if (rawState === "expiring_soon" || (elapsed !== null && elapsed >= 6.0)) {
    return {
      state: "expiring_soon",
      level: fallbackActive ? "crit" : "warn",
      ready: true,
      fallbackActive,
      remainingDays: rem,
      elapsedDays: elapsed,
      shortText: remLabel ? `剩 ${remLabel} · 需续登` : "满 6 天将过期",
      detailText: fallbackActive ? "临时借用 AGY" : "建议提前续登",
      reloginCommand: relogin,
      tooltip: [
        `Pi Google AI Ultra 有效但已满 6 天（剩 ${remLabel || "<1天"} / 7 天窗口），建议提前续登防静默过期。`,
        alertLine,
        staleLine,
        `续登命令：${relogin}`,
      ]
        .filter(Boolean)
        .join("\n"),
    };
  }

  return {
    state: "ok",
    level: fallbackActive ? "warn" : "ok",
    ready: true,
    fallbackActive,
    remainingDays: rem,
    elapsedDays: elapsed,
    shortText: remLabel ? `有效 · 剩 ${remLabel}` : "有效",
    detailText: fallbackActive ? "近期借用 AGY" : "Gemini 4 Neon",
    reloginCommand: relogin,
    tooltip: [
      `Pi Google AI Ultra 有效（剩 ${remLabel || "≤7天"} / 7 天窗口，Gemini 4 Neon 独立月配额优先）。`,
      alertLine,
      staleLine,
      s.first_seen_at_iso ? `当前 DPoP 公钥首次登录：${s.first_seen_at_iso}` : "",
    ]
      .filter(Boolean)
      .join("\n"),
  };
}
