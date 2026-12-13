import { escapeHtml as h } from "./format.js?v=20261213-336-337";

const home = "#/experiments";
const stages = { dev: "开发", acceptance: "正式验收", platform: "平台 / 公榜", proxy: "探索指标", activity: "后台作业" };
const states = {
  running: "运行中", queued: "排队", waiting_gpu: "候卡", paused: "暂停", completed: "已完成",
  failed: "失败", cancelled: "已取消", unknown: "未知", missing: "缺历史", denied: "无权访问",
  pending: "待评", delivered: "已交付", unmeasured: "未测", skipped: "跳过", rejected: "未晋级",
};
const kinds = { run: "科研轮次", job: "独立测量", archive: "历史记录" };
const lines = { kaggle: "Kaggle", darvin: "Darvin", bench: "Bench" };
const pending = new Set(["queued", "waiting_gpu", "pending"]);
const num = Number.isFinite;
function score(v) {
  if (!num(v)) return "—";
  return v && Math.abs(v)<0.00001 ? v.toExponential(2) : String(+v.toFixed(5));
}
function value(v, delta=false) {
  if (!num(v)) return "—";
  const raw = (delta && v>0 ? "+" : "") + v;
  const label = delta ? signed(v) : score(v);
  return raw===label ? label : `<span title="${raw}" data-exact="${raw}">${label}</span>`;
}
const signed = v => (v > 0 ? "+" : "") + score(v);
const direction = e => ({ max: "越高越好", min: "越低越好" })[e.direction] || "方向未知";
const state = s => states[s] || "未知";
const badge = s => `<span class="xp-badge ${s === "failed" ? "xp-error" : s === "running" ? "xp-live" : ""}">${state(s)}</span>`;
const empty = msg => `<p class="xp-empty">${h(msg)}</p>`;
const warnings = d => d.warnings?.length ? `<p class="xp-empty">${d.warnings.map(h).join("<br>")}</p>` : "";
const key = r => JSON.stringify([r.line, r.target]);
const href = ({line, target, run_id}) => home + "?" + new URLSearchParams({line, target, run_id});
const unique = values => [...new Set(values.filter(Boolean))];
const fmt = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "medium" });
const date = t => num(Date.parse(t)) ? fmt.format(new Date(t)) : "时间未记录";
const when = e => date(e.at) + (e.time_basis === "file" ? "（文件）" : "");
const short = v => v?.length > 30 ? v.slice(0,12)+"…"+v.slice(-6) : v;
const identity = e => [e.candidate, e.attempt && "尝试 " + e.attempt, e.eval_id && e.eval_id!==e.candidate && "评测 " + e.eval_id].filter(Boolean).join(" · ");
const brief = e => identity({...e,candidate:short(e.candidate),eval_id:short(e.eval_id)});
const ruler = e => [stages[e.stage], e.metric || "指标未知", e.version || "版本未知", direction(e), "基线 " + score(e.baseline)].join(" · ");
const evidence = e => [e.label, e.source, num(e.n) && "样本 " + e.n].filter(Boolean).join(" · ") || "出处缺失";
const stageKey = e => e.series ? JSON.stringify([e.stage, e.series,e.metric,e.version,e.direction,e.baseline,e.scale_id,e.n]) : "";
function duration(v) {
  if (!num(v)) return "未记录";
  if (v < 60) return score(v) + " 秒";
  return (v >= 3600 ? Math.floor(v/3600)+" 时 " : "")+Math.floor(v%3600/60)+" 分 "+Math.floor(v%60)+" 秒";
}
function costs(r = {}) {
  r ||= {};
  return [["耗时", duration(r.elapsed_s)], ["Token", num(r.tokens) ? r.tokens.toLocaleString() : "未记录"],
    ["费用", num(r.cost_usd) ? "$" + score(r.cost_usd) : "未记录"], ["GPU 占用时长", duration(r.gpu_s)], ["等待", duration(r.wait_s)]];
}
function strip(items) {
  return `<div class="xp-strip">${items.map(([k,v]) => `<div>${h(k)}<strong class="mono">${h(v)}</strong></div>`).join("")}</div>`;
}

export function experimentLink(r, line) {
  if (!["kaggle", "darvin", "bench"].includes(line) || !r.run_id) return "";
  const url = line === "darvin" || !r.competition
    ? home + "?" + new URLSearchParams({line, lookup: r.run_id, hint: r.competition || ""})
    : href({line, target: r.competition, run_id: r.run_id});
  return `<a class="xp-link" href="${h(url)}">实验明细 ↗</a>`;
}

async function get(path) {
  const res = await fetch("/api/experiments" + path, {cache: "no-store"});
  if (!res.ok) throw res.status;
  return res.json();
}
async function index() {
  const result = await get("?limit=500");
  while (result.items.length < result.total) {
    const page = await get("?limit=500&offset=" + result.items.length);
    if (!page.items.length) throw 503;
    result.items.push(...page.items);
  }
  return result;
}
function select(id, label, entries, value) {
  return `<select data-field="${id}" aria-label="${label}">${[["",label],...entries].map(([k,t]) =>
    `<option value="${h(k)}" ${k === value ? "selected" : ""}>${h(t)}</option>`).join("")}</select>`;
}
function search(id, label, value) {
  return `<input type="search" data-field="${id}" placeholder="${label}" aria-label="${label}" value="${h(value)}">`;
}
function table(headers, rows, id, msg = "暂无记录") {
  return rows.length ? `<div class="xp-scroll" data-scroll="${id}" tabindex="0"><table>
    <thead><tr>${headers.map(t => `<th>${h(t)}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table></div>` : empty(msg);
}
function matches(q, ...parts) {
  return parts.join(" ").toLowerCase().includes((q || "").trim().toLowerCase());
}
function directory(d, s) {
  const items = d.items.filter(r => (!s.target || key(r) === s.target) && (!s.status || r.status === s.status)
    && (!s.kind || r.kind === s.kind) && matches(s.q, r.target, r.title, r.run_id, lines[r.line], state(r.status)));
  return `<div class="xp-heading"><h1>实验明细</h1><span>全部赛题 · 独立于关注列表 · 北京时间</span></div>
    ${warnings(d)}
    <div class="xp-controls">
      ${search("q", "搜索比赛、运行 ID 或状态", s.q)}
      ${select("target", "全部赛题", d.targets.map(t => [key(t), `${lines[t.line]} · ${t.target} (${t.count})`]), s.target)}
      ${select("status","全部状态",unique(d.items.map(r=>r.status)).map(k=>[k,state(k)]),s.status)}
      ${select("kind","全部类型",Object.entries(kinds),s.kind)}
      <button data-reset>清空筛选</button>
    </div>
    <h2>${items.length} 条记录 <small>共 ${d.targets.length} 个赛题 · 按更新时间排列</small></h2>
    ${table(["赛题 / 来源","类型","运行 ID","状态","更新时间",""], items.map(r => `<tr>
      <td>${h(r.target)}<small>${h(lines[r.line])} · ${h(r.source || "出处未记录")}</small></td>
      <td>${h(kinds[r.kind])}</td><td class="mono">${h(r.run_id)}</td><td>${badge(r.status)}</td>
      <td>${date(r.updated_at)}</td><td><a class="xp-link" href="${h(href(r))}">实验明细 →</a></td></tr>`),
      "runs", s.target && d.targets.some(t=>key(t)===s.target && !t.count) ? "该赛题尚无轮次或独立测量。" : d.items.length ? "没有匹配的记录，请调整筛选。" : "暂无可读取的实验记录。")}`;
}

function pointText(e) {
  return [when(e), brief(e), state(e.status), "实测 " + score(e.score), "较基线 " + signed(e.delta), evidence(e)].join(" · ");
}
function chart(events, selected, group) {
  const e = events[0];
  const points = events.filter(p => num(p.score) && num(Date.parse(p.at)));
  const caption = `<h3>${h(ruler(e))}</h3>`;
  if (!points.length) return caption + empty("没有同时具备实测值和时间的记录。");
  const values = points.map(p=>p.score);
  if (num(e.baseline)) values.push(e.baseline);
  const lo = Math.min(...values), hi = Math.max(...values);
  const start = Date.parse(points[0].at), end = Date.parse(points.at(-1).at);
  const x = p => end === start ? 250 : 16 + 468 * (Date.parse(p.at)-start)/(end-start);
  const y = v => hi === lo ? 68 : 118 - 100 * (v-lo)/(hi-lo);
  const active = points.find(p => pointText(p) === selected) || points.at(-1);
  const segments = events.map(p => num(p.score) && num(Date.parse(p.at)) ? x(p)+","+y(p.score) : "").join(" ").split(/ {2,}/);
  return `<div data-chart="${h(group)}">${caption}
    <div class="xp-plot"><div class="mono">${value(hi)}<br>${hi === lo ? "" : value(lo)}</div>
    <svg viewBox="0 0 500 136" aria-label="实测分数随时间变化">
      ${num(e.baseline) ? `<path d="M0 ${y(e.baseline)}H500" stroke="currentColor" stroke-dasharray="6 5" opacity=".55"/>` : ""}
      ${segments.map(seg=>`<polyline fill="none" stroke="currentColor" stroke-width="2" points="${seg}"/>`).join("")}
      ${points.map(p=>`<circle tabindex="0" role="button" aria-label="${h(pointText(p))}" aria-pressed="${p===active}" cx="${x(p)}" cy="${y(p.score)}" r="6"><title>${h(pointText(p))} · 原值 ${p.score}</title></circle>`).join("")}
    </svg></div>
    <div class="xp-axis mono"><span>${date(points[0].at)}</span>${start===end?"":date(points.at(-1).at)}</div>
    <output>${h(pointText(active))}</output></div>`;
}

function recordedCosts(e) {
  if (!e.resources) return "";
  const known = costs(e.resources).filter(([,v])=>v!=="未记录");
  return known.length ? `<small>${h(known.map(([k,v])=>k+" "+v).join(" · "))}</small>` : "";
}
function measurements(rows, id) {
  return table(["候选 / 尝试 / 评测","阶段 / 指标","状态","实测","基线","较基线","时间 / 证据"], rows.map(e => `<tr>
    <td class="mono">${h(e.candidate || "未关联")}<small>${h(identity({...e,candidate:null}))}</small></td>
    <td>${h(stages[e.stage])}${e.stage==="activity" ? "" : ` · ${h(e.metric || "—")}<small>${h(e.version || "版本未知")} · ${direction(e)}</small>`}</td>
    <td>${badge(e.status)}</td><td class="mono">${value(e.score)}</td>
    <td class="mono">${value(e.baseline)}</td><td class="mono">${value(e.delta,true)}</td>
    <td>${when(e)}<small>${h(evidence(e))}</small>${recordedCosts(e)}</td></tr>`),id,"没有匹配的测量记录。");
}
function activity(rows, id) {
  return table(["时间","阶段","状态","候选 / 尝试 / 评测","实测","事件 / 证据"], rows.map(e=>`<tr>
    <td>${when(e)}</td><td>${h(stages[e.stage])}</td><td>${badge(e.status)}</td>
    <td>${h(identity(e) || "未关联")}</td><td class="mono">${value(e.score)}</td>
    <td>${h(evidence(e))}<small>${e.stage === "activity" ? "" : h(ruler(e))}</small>${recordedCosts(e)}</td></tr>`),id);
}
// For activity-only jobs the timeline already contains all stages and attempts.
function jobTimeline(events,s) {
  const rows = events.filter(e=>(!s.result || e.status===s.result)
    && matches(s.candidate,e.candidate,e.eval_id,e.attempt,e.label));
  return `<h2>作业时间线 <small>${rows.length} 条记录 · 申请编号包含未开算的尝试</small></h2>
    <div class="xp-controls">
      ${search("candidate","搜索项目、尝试或事件",s.candidate)}
      ${select("result","全部状态",unique(events.map(e=>e.status)).map(k=>[k,state(k)]),s.result)}
      <button data-reset>清空筛选</button>
    </div>
    ${table(["项目 / 尝试","状态","事件时间","事件 / 来源","实测耗时"], rows.map(e=>
      `<tr><td>${h(identity(e) || "未关联")}</td><td>${badge(e.status)}</td><td>${when(e)}</td>
        <td>${h(e.label)}<small>${h(e.source)}</small></td><td>${duration(e.resources?.elapsed_s)}
        ${recordedCosts({...e,resources:{...e.resources,elapsed_s:null}})}</td></tr>`),"timeline","没有匹配的作业记录。")}`;
}
function jobSummary(e) {
  if (!e || e.source!=="独立测量回执" || e.time_basis!=="event" || !num(Date.parse(e.at))) return "";
  const elapsed = e.resources?.elapsed_s;
  const start = e.status==="running" ? e.at : num(elapsed) ? new Date(Date.parse(e.at)-elapsed*1000).toISOString() : null;
  return strip([["项目",e.candidate || "未记录"], ["尝试",e.attempt || "未记录"],
    ["状态",state(e.status)], ["开始时间",date(start)], ["实测耗时",duration(elapsed)]]);
}
function activityOnly(d) {
  return d.run.kind==="job" && d.events.length && d.events.every(e=>e.stage==="activity" && !num(e.score));
}
function candidates(events, groups, s, job) {
  const rows = events.filter(e => e.candidate && (!s.group || stageKey(e) === s.group)
    && (!s.phase || e.stage === s.phase) && (!s.result || s.result === e.status || (s.result === "blank" && !num(e.score)))
    && matches(s.candidate,e.candidate,e.eval_id,e.attempt));
  const basis = groups.get(s.group)?.[0];
  if (basis && s.order) {
    const sign = (basis.direction === "max" ? -1 : 1) * (s.order === "best" ? 1 : -1);
    rows.sort((a,b)=>num(a.score) && num(b.score) ? sign*(a.score-b.score) : Number(num(b.score))-Number(num(a.score)));
  }
  const options = [...groups].map(([k,v])=>[k,ruler(v[0])+" · "+v[0].series]);
  const candidateKey = e => JSON.stringify([e.attempt,e.candidate]);
  const accepted = new Set(events.filter(e=>e.stage==="acceptance").map(candidateKey));
  const noReceipt = unique(rows.filter(e=>e.stage==="dev" && !accepted.has(candidateKey(e))).map(e=>brief(e)));
  const n = unique(rows.map(e=>JSON.stringify([e.attempt,e.candidate]))).length;
  return `<h2>${job ? "独立测量项目" : "全部候选"} <small>${n} ${job ? "项" : "个候选（按尝试区分）"} · ${rows.length} 条记录</small></h2>
    <div class="xp-controls">
      ${search("candidate","候选、尝试或评测 ID",s.candidate)}
      ${select("phase","全部阶段",Object.entries(stages),s.phase)}
      ${select("result","全部状态",[["blank","无分数"],...unique(events.map(e=>e.status)).map(k=>[k,state(k)])],s.result)}
      ${select("group","选择同一口径排序",options,s.group)}
      ${basis ? select("order","时间顺序",[["best","最优在前"],["worst","最差在前"]],s.order) : ""}
      <button data-reset>清空筛选</button>
    </div>${noReceipt.length ? `<p>未见正式验收记录 · ${h(noReceipt.slice(0,4).join("、"))}${noReceipt.length>4?" 等 "+noReceipt.length+" 项":""}</p>`:""}${measurements(rows,"candidates")}`;
}
function disclosure(id,title,content,s,open=false) {
  return `<details data-panel="${id}" ${(s.open[id] ?? open) ? "open" : ""}><summary>${h(title)}</summary>${content}</details>`;
}
function groupEvents(events) {
  const groups = new Map();
  for (const e of events) {
    const k = stageKey(e);
    if (!k) continue;
    if (!groups.has(k)) groups.set(k,[]);
    groups.get(k).push(e);
  }
  return groups;
}
function detail(d,s) {
  const {run:r,events} = d;
  const groups = groupEvents(events);
  // Queue and start are historical transitions once an evaluation receipt exists.
  const evalKey = e => JSON.stringify([e.attempt,e.candidate,e.eval_id]);
  const tracked = e => (e.eval_id && ["activity","acceptance"].includes(e.stage))
    || (r.kind==="job" && e.stage==="activity" && e.attempt && e.candidate);
  const latestEval = new Map();
  for (const e of events) {
    if (tracked(e)) latestEval.set(evalKey(e),e);
  }
  const ongoing = events.filter(e=>(pending.has(e.status) || e.status==="running")
    && (!tracked(e) || latestEval.get(evalKey(e))===e));
  const jobs = events.filter(e=>e.stage==="activity" || pending.has(e.status) || e.status==="running");
  const latest = events.filter(e=>num(Date.parse(e.at))).at(-1);
  const running = ongoing.filter(e=>e.status==="running").at(-1);
  const current = r.status==="running" && (running || ongoing.at(-1));
  const gains = events.filter(e=>e.series && e.gain > 0);
  const platforms = events.filter(e=>e.stage==="platform");
  const proxies = events.filter(e=>e.stage==="proxy");
  const panels = ["dev","acceptance"].map(stage=>{
    const scales = [...groups].filter(([,g])=>g[0].stage===stage);
    const missing = events.filter(e=>e.stage===stage && (!e.series || !num(e.score) || !num(Date.parse(e.at)))).length;
    return `<section><h2>${stages[stage]}</h2>${scales.map(([k,g])=>{
      const best = g.filter(e=>num(e.score)).reduce((a,e)=>!a || (e.direction==="max" ? e.score>a.score : e.score<a.score) ? e : a,null);
      return `${best ? `<strong>最佳 ${value(best.score)}　较基线 ${value(best.delta,true)}</strong> · ${h(short(best.candidate))}` : ""}
        ${chart(g,s.points[k],k)}`;
    }).join("") || empty("暂无可比测量。")}
    ${missing ? empty(missing+" 条缺少可比口径、时间或分数，详见时间线。") : ""}</section>`;
  }).join("");
  const header = `<div class="xp-heading"><a href="${home}">← 全部赛题</a><span>实验明细 / ${h(lines[r.line])} / ${h(kinds[r.kind])}</span></div>
    <div class="xp-heading"><h1>${h(r.target)}</h1>${badge(r.status)}<strong class="mono">${h(r.run_id)}</strong></div>
    <div class="xp-meta">${r.title && r.title!==r.target ? h(r.title)+" · " : ""}${h(r.source || "出处未记录")} · 更新于 ${date(r.updated_at)} · 北京时间</div>
    <div class="xp-now">${current && current!==latest ? `<strong>进行中记录</strong> ${h([stages[current.stage], brief(current), current.label, state(current.status)].filter(Boolean).join(" · "))}<br>` : ""}
      <strong>${current && current===latest ? "进行中记录" : "最近记录"}</strong> ${latest ? h([when(latest),stages[latest.stage],brief(latest),latest.label,state(latest.status)].filter(Boolean).join(" · ")) : "无带时间的事件"}
      <b>${events.length ? "待评或等待记录 "+ongoing.filter(e=>pending.has(e.status)).length+" 条" : "待评记录未知"}</b></div>
    ${r.kind==="job" ? "<small>尝试编号按来源记录，包含资源申请。申请失败或候卡不计作实际计算。</small>" : ""}
    ${warnings(d)}${events.length?"":empty("该记录没有可展示的轮内事件。")}
    ${activityOnly(d) && !Object.values(d.resources || {}).some(num) ? "" : strip(costs(d.resources))}`;
  if (activityOnly(d)) {
    return header + jobSummary(latest) + `<section data-results>${jobTimeline(events,s)}</section>`;
  }
  return `${header}
    ${events.some(e=>num(e.score)) ? `<button data-precision aria-pressed="${!!s.exact}">${s.exact?"简洁数值":"显示精确值"}</button>` : ""}
    <div class="xp-charts">${panels}</div>
    <small>虚线为基线，正差值代表改善。悬停或点选查看证据。“文件”表示更新时间，非实测时刻。— 表示缺数或不可比。</small>
    ${disclosure("platform","平台 / 公榜 · "+platforms.length,measurements(platforms,"platform"),s)}
    ${disclosure("proxy","探索指标 · "+proxies.length,measurements(proxies,"proxy"),s)}
    <section data-results>${candidates(events,groups,s,r.kind==="job")}</section>
    ${disclosure("gains","逐次突破 · "+gains.length,table(["时间","候选 / 尝试 / 评测","口径","改善","耗时","Token","费用","GPU 占用时长","等待","证据"],
      gains.map(e=>`<tr><td>${when(e)}</td><td>${h(identity(e))}</td><td>${h(ruler(e))}</td><td>${value(e.gain,true)}</td>
      ${costs(e.resources).map(([,v])=>`<td>${h(v)}</td>`).join("")}<td>${h(evidence(e))}</td></tr>`),"gains","暂无有依据的同口径突破。"),s,true)}
    ${disclosure("jobs","后台作业与排队记录 · "+jobs.length,activity(jobs,"jobs"),s,true)}
    ${disclosure("timeline","实验时间线 · "+events.length,activity(events,"timeline"),s,true)}`;
}

let origin;
export function restoreExperimentOrigin() {
  window.scrollTo(0,origin?.hash === location.hash ? origin.y : 0);
  origin = null;
}

function readState(hash) {
  const s = {open:{}, points:{}, scroll:{}};
  try { Object.assign(s,JSON.parse(sessionStorage.getItem("xp:"+hash))); } catch {}
  return s;
}
function snapshot(root,s) {
  s.y = window.scrollY;
  root.querySelectorAll("[data-panel]").forEach(el=>s.open[el.dataset.panel]=el.open);
  root.querySelectorAll("[data-scroll]").forEach(el=>{
    const pos = [el.scrollLeft,el.scrollTop];
    s.scroll[el.dataset.scroll]=pos;
    if (el.dataset.scroll==="runs" && el.scrollTop>0) {
      const row = [...el.querySelectorAll("tbody tr")].find(tr=>tr.offsetTop>=el.scrollTop);
      if (row) pos.push(row.querySelector("a").hash, row.offsetTop-el.scrollTop);
    }
  });
}
function restore(root,s) {
  root.querySelectorAll("[data-scroll]").forEach(el=>{
    const [x,y,hash,offset] = s.scroll[el.dataset.scroll] || [0,0];
    const row = hash && [...el.querySelectorAll("a")].find(a=>a.hash===hash)?.closest("tr");
    el.scrollTo(x,row ? row.offsetTop-offset : y);
  });
  window.scrollTo(0,s.y || 0);
}
function save() {
  const root = document.querySelector(".xp");
  if (!root?.view) return;
  const {s,hash} = root.view;
  snapshot(root,s);
  try { sessionStorage.setItem("xp:"+hash,JSON.stringify(s)); } catch {}
}
export function bindExperimentNavigation() {
  document.addEventListener("click", event => {
    if (event.target.closest("a.xp-link, #tab-experiments") && !location.hash.startsWith(home)) {
      origin = {hash:location.hash, y:window.scrollY};
    }
  });
  window.addEventListener("pagehide",save);
  window.addEventListener("hashchange",save);
}

function draw(root,filter=false) {
  const {data,s} = root.view;
  const body = root.querySelector("article");
  const active = document.activeElement;
  const field = active?.dataset.field;
  const cursor = active?.selectionStart;
  const focusKey = active?.closest("[data-panel]")?.dataset.panel;
  const dot = active?.closest("circle")?.getAttribute("aria-label");
  const editing = filter && field && active.tagName === "INPUT";
  const html = data.run && editing ? `<section data-results>${activityOnly(data) ? jobTimeline(data.events,s) : candidates(data.events, groupEvents(data.events),s,data.run.kind==="job")}</section>`
    : data.run ? detail(data,s) : directory(data,s);
  if (editing) {
    // Keep the original input alive during Chinese IME composition.
    const template = document.createElement("template");
    template.innerHTML = html;
    const sel = data.run ? "[data-results]" : "article";
    const from = data.run ? template.content.querySelector(sel) : template.content;
    const dest = root.querySelector(sel);
    dest.querySelector("h2").replaceWith(from.querySelector("h2"));
    dest.querySelector(":scope > p:not(.xp-empty)")?.remove();
    const notice = from.querySelector("section > p:not(.xp-empty)");
    if (notice) dest.lastElementChild.before(notice);
    dest.lastElementChild.replaceWith(from.lastElementChild);
  } else {
    body.innerHTML = html;
    const next = field ? body.querySelector(`[data-field="${field}"]`)
      : focusKey ? body.querySelector(`[data-panel="${focusKey}"] summary`)
      : dot && [...body.querySelectorAll("circle")].find(el=>el.getAttribute("aria-label")===dot);
    if (next) {
      next.focus({preventScroll:true});
      if (cursor != null) next.setSelectionRange(cursor,cursor);
    }
  }
  if (s.exact) body.querySelectorAll("[data-exact]").forEach(el=>el.textContent=el.dataset.exact);
  restore(root,s);
}
function bind(root) {
  function filter(event) {
    const el = event.target;
    const field = el.dataset.field;
    if (!field && !el.hasAttribute("data-reset")) return;
    const {s} = root.view;
    snapshot(root,s);
    if (field) s[field]=el.value;
    else for (const k of ["q","target","kind","status","group","order","phase","result","candidate"]) delete s[k];
    if (field==="group" || field==="phase") {
      delete s.order;
      delete s[field==="group" ? "phase" : "group"];
    }
    delete s.scroll.runs;
    delete s.scroll.candidates;
    if (root.view.data.run && activityOnly(root.view.data)) delete s.scroll.timeline;
    draw(root,true);
  }
  function point(event) {
    const dot = event.target.closest("circle");
    if (!dot) return;
    const panel = dot.closest("[data-chart]");
    const text = dot.getAttribute("aria-label");
    panel.querySelector("output").textContent = text;
    if (event.type==="mouseover") return;
    panel.querySelectorAll("circle").forEach(el=>el.setAttribute("aria-pressed",el===dot));
    root.view.s.points[panel.dataset.chart]=text;
  }
  root.addEventListener("click",ev=>{
    if (!ev.target.hasAttribute("data-precision")) return;
    const {s} = root.view;
    snapshot(root,s);
    s.exact = !s.exact;
    draw(root);
    root.querySelector("[data-precision]").focus({preventScroll:true});
  });
  root.addEventListener("input",filter);
  root.addEventListener("click",ev=>ev.target.hasAttribute("data-reset") ? filter(ev) : point(ev));
  root.addEventListener("mouseover",point);
  root.addEventListener("mouseout",ev=>{
    const panel = ev.target.closest("[data-chart]");
    if (panel && ev.target.closest("circle")) panel.querySelector("output").textContent = panel.querySelector('[aria-pressed="true"]').getAttribute("aria-label");
  });
  root.addEventListener("keydown",ev=>{
    if (ev.target.closest("circle") && ["Enter"," "].includes(ev.key)) {
      ev.preventDefault();
      point(ev);
    }
  });
}
export async function refreshExperiments(app,hash,current) {
  let root = app.querySelector(".xp");
  if (root?.view.hash !== hash) {
    // Invalidate main.js's render cache before replacing an unchanged overview or launcher.
    app.__lastHtml = null;
    app.innerHTML = '<div class="xp"><div role="status">正在读取实验明细…</div><article></article></div>';
    root = app.firstElementChild;
    root.view = {hash,s:readState(hash)};
    bind(root);
  }
  const view = root.view;
  const status = root.firstElementChild;
  const {line,target,run_id,lookup,hint} = Object.fromEntries(new URLSearchParams(hash.split("?")[1]));
  try {
    if (hash !== home && !lookup && !(line && target && run_id)) throw 400;
    const data = run_id ? await get("/detail?" + new URLSearchParams({line,target,run_id})) : await index();
    if (!current()) return;
    if (lookup) {
      const rows = data.items.filter(r=>r.line===line && r.run_id===lookup);
      const row = rows.find(r=>r.target===hint) || (rows.length===1 && rows[0]);
      if (!row) throw 404;
      location.replace(href(row));
      return;
    }
    if (run_id && (!data.run || href(data.run)!==href({line,target,run_id}))) throw 404;
    status.textContent="";
    if (view.data && JSON.stringify(view.data)===JSON.stringify(data)) return;
    if (view.data) snapshot(root,view.s);
    if (data.run && view.s.group && !groupEvents(data.events).has(view.s.group)) {
      delete view.s.group;
      delete view.s.order;
    }
    view.data=data;
    draw(root);
  } catch (err) {
    if (!current()) return;
    const msg = ({400:"链接参数不完整",403:"无权访问",404:"未找到对应记录或归属不明确"})[err] || "实验明细暂时无法读取";
    status.innerHTML = `${msg}。${view.data ? "保留上次结果。" : ""}<button>重试</button>　<a href="${home}">全部赛题</a>`;
    status.querySelector("button").onclick=()=>document.getElementById("btn-refresh").click();
  }
}
