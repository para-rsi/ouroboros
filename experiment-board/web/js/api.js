const OPERATOR_TOKEN_STORAGE_KEY = "rsi-board-operator-token-v1";

export function getOperatorToken() {
  try {
    return (localStorage.getItem(OPERATOR_TOKEN_STORAGE_KEY) || "").trim();
  } catch {
    return "";
  }
}

export function setOperatorToken(token) {
  const clean = String(token || "").trim();
  try {
    if (clean) localStorage.setItem(OPERATOR_TOKEN_STORAGE_KEY, clean);
    else localStorage.removeItem(OPERATOR_TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

export function clearOperatorToken() {
  try {
    localStorage.removeItem(OPERATOR_TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

function getFetchFn() {
  return typeof window !== "undefined" && window.sidecar && typeof window.sidecar.fetch === "function"
    ? window.sidecar.fetch.bind(window.sidecar)
    : fetch;
}

export async function fetchJson(url, extraHeaders = null) {
  const fetchFn = getFetchFn();
  const headers = { Accept: "application/json", ...(extraHeaders || {}) };
  const resp = await fetchFn(url, {
    method: "GET",
    headers,
    cache: "no-store",
  });
  if (typeof window !== "undefined" && window.__RSI_BOARD_UI_VER__) {
    const serverVer = resp.headers && resp.headers.get("X-RSI-Board-UI-Ver");
    if (serverVer && serverVer !== window.__RSI_BOARD_UI_VER__) {
      window.location.reload();
      return new Promise(() => {});
    }
  }
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const code = (data && data.error) || `HTTP ${resp.status}`;
    const err = new Error(code);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function getOverview(windowParam = "7d") {
  return fetchJson(`/api/overview?window=${encodeURIComponent(windowParam)}`);
}

export function getPhanthyQuota(force = false) {
  return fetchJson(force ? "/api/quota/phanthy?force=1" : "/api/quota/phanthy");
}

export function getPiUltraStatus(force = false) {
  return fetchJson(force ? "/api/status/pi-ultra?force=1" : "/api/status/pi-ultra");
}

export function getRunDetail(runId) {
  return fetchJson(`/api/run?id=${encodeURIComponent(runId)}`);
}

export function getRunLogs(runId, source = "events", tail = 120) {
  return fetchJson(
    `/api/run/logs?id=${encodeURIComponent(runId)}&source=${encodeURIComponent(source)}&tail=${encodeURIComponent(tail)}`
  );
}

export function getCompare(windowParam = "all") {
  return fetchJson(`/api/compare?window=${encodeURIComponent(windowParam)}`);
}

export function getEvolution(windowParam = "all") {
  return fetchJson(`/api/evolution?window=${encodeURIComponent(windowParam)}`);
}

export function getGen2Notes(runId) {
  return fetchJson(`/api/gen2/notes?run_id=${encodeURIComponent(runId)}`);
}

export function getGen2Bundle(runId) {
  return fetchJson(`/api/gen2/bundle?run_id=${encodeURIComponent(runId)}`);
}

export function getGen2BundleFile(runId, section, relPath) {
  const qs = new URLSearchParams({
    run_id: String(runId || ""),
    section: String(section || ""),
    path: String(relPath || ""),
  });
  return fetchJson(`/api/gen2/bundle/file?${qs.toString()}`);
}

export function getMleBench() {
  return fetchJson("/api/mlebench");
}

export function getBenchLedger(params = {}) {
  const qs = new URLSearchParams();
  if (params.benchmark) qs.set("benchmark", params.benchmark);
  if (params.purity) qs.set("purity", params.purity);
  if (params.campaign) qs.set("campaign", params.campaign);
  if (params.q) qs.set("q", params.q);
  const tail = qs.toString();
  return fetchJson(tail ? `/api/bench-ledger?${tail}` : "/api/bench-ledger");
}

export function getRunResearchReport(runId, filename) {
  return fetchJson(
    `/api/run/research?id=${encodeURIComponent(runId)}&file=${encodeURIComponent(filename)}`
  );
}

export function getHarvestJobs() {
  return fetchJson("/api/harvest/jobs");
}

async function postJson(url, payload, { tokenOverride = null } = {}) {
  const fetchFn = getFetchFn();
  const tok = tokenOverride !== null ? String(tokenOverride || "").trim() : getOperatorToken();
  const headers = {
    Accept: "application/json",
    "Content-Type": "application/json",
  };
  if (tok) {
    headers["X-RSI-Operator-Token"] = tok;
  }
  const resp = await fetchFn(url, {
    method: "POST",
    headers,
    body: JSON.stringify(payload || {}),
    cache: "no-store",
  });
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const code = (data && data.error) || `HTTP ${resp.status}`;
    const err = new Error(code);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

function operatorAuthHeaders(tokenOverride = null) {
  const tok = tokenOverride !== null ? String(tokenOverride || "").trim() : getOperatorToken();
  return tok ? { "X-RSI-Operator-Token": tok } : null;
}

export function getLauncherAuth(tokenOverride = null) {
  return fetchJson("/api/launcher/auth", operatorAuthHeaders(tokenOverride));
}

export function verifyLauncherAuth(token) {
  return postJson("/api/launcher/auth/verify", {}, { tokenOverride: token });
}

export function getLauncherCatalog(refresh = false) {
  return fetchJson(
    refresh ? "/api/launcher/catalog?refresh=1" : "/api/launcher/catalog",
    operatorAuthHeaders()
  );
}

export function getLauncherBundle(params = {}) {
  const qs = new URLSearchParams();
  if (params.target_id) qs.set("target_id", String(params.target_id));
  if (params.startpoint_id) qs.set("startpoint_id", String(params.startpoint_id));
  if (params.default_skills !== undefined && params.default_skills !== null) {
    qs.set("default_skills", params.default_skills ? "1" : "0");
  }
  if (params.tree_enabled !== undefined && params.tree_enabled !== null) {
    qs.set("tree_enabled", params.tree_enabled ? "1" : "0");
  }
  if (params.tree_source_id) qs.set("tree_source_id", String(params.tree_source_id));
  if (params.isolate_cache != null) qs.set("isolate_cache", params.isolate_cache ? "1" : "0");
  if (params.dev_brief_id) qs.set("dev_brief_id", String(params.dev_brief_id));
  if (params.memory && typeof params.memory === "object") {
    qs.set("memory", JSON.stringify(params.memory));
  }
  return fetchJson(`/api/launcher/bundle?${qs.toString()}`, operatorAuthHeaders());
}

export function getLauncherBundleFile(params = {}) {
  const qs = new URLSearchParams();
  if (params.target_id) qs.set("target_id", String(params.target_id));
  if (params.section) qs.set("section", String(params.section));
  if (params.path) qs.set("path", String(params.path));
  if (params.startpoint_id) qs.set("startpoint_id", String(params.startpoint_id));
  if (params.default_skills !== undefined && params.default_skills !== null) {
    qs.set("default_skills", params.default_skills ? "1" : "0");
  }
  if (params.tree_enabled !== undefined && params.tree_enabled !== null) {
    qs.set("tree_enabled", String(params.tree_enabled ? "1" : "0"));
  }
  if (params.tree_source_id) qs.set("tree_source_id", String(params.tree_source_id));
  if (params.isolate_cache != null) qs.set("isolate_cache", params.isolate_cache ? "1" : "0");
  if (params.dev_brief_id) qs.set("dev_brief_id", String(params.dev_brief_id));
  if (params.memory && typeof params.memory === "object") {
    qs.set("memory", JSON.stringify(params.memory));
  }
  return fetchJson(`/api/launcher/bundle/file?${qs.toString()}`, operatorAuthHeaders());
}

export function getLauncherJobs() {
  return fetchJson("/api/launcher/jobs", operatorAuthHeaders());
}

export function postLauncherPreflight(payload) {
  return postJson("/api/launcher/preflight", payload);
}

export function postLauncherStart(payload) {
  return postJson("/api/launcher/start", payload);
}

export function postLauncherNote({ run_id, text }) {
  return postJson("/api/launcher/note", { run_id, text });
}

export function postLauncherStop({ run_id, confirm = false, reason = "owner_board_stop" }) {
  return postJson("/api/launcher/stop", { run_id, confirm: Boolean(confirm), reason });
}

export function getLauncherContextResetStatus(run_id) {
  const qs = new URLSearchParams({ run_id: String(run_id || "") });
  return fetchJson(`/api/launcher/context-reset?${qs.toString()}`, operatorAuthHeaders());
}

export function postLauncherContextReset({ run_id, action, request_id = null }) {
  const body = { run_id, action };
  if (request_id) body.request_id = request_id;
  return postJson("/api/launcher/context-reset", body);
}

export function saveLauncherView(payload) {
  return postJson("/api/launcher/views", payload);
}

export function deleteLauncherView(payload) {
  return postJson("/api/launcher/views/delete", payload);
}

export function saveLauncherTemplate(payload) {
  return postJson("/api/launcher/templates", payload);
}

export function deleteLauncherTemplate(payload) {
  return postJson("/api/launcher/templates/delete", payload);
}

export function getLauncherAlerts() {
  return fetchJson("/api/launcher/alerts", operatorAuthHeaders());
}

export function markLauncherAlertsRead(payload) {
  return postJson("/api/launcher/alerts/read", payload);
}

export function submitHarvest({ competition, run_id, candidate_id, retry = false }) {
  return postJson("/api/harvest/submit", {
    competition,
    run_id,
    candidate_id: candidate_id || "",
    retry: Boolean(retry),
  });
}

export async function getCompetitionSummary(slug, refresh = false) {
  const q = `competition=${encodeURIComponent(slug)}${refresh ? "&refresh=1" : ""}`;
  try {
    return await fetchJson(`/api/summary?${q}`);
  } catch (err) {
    if (err && err.status === 404) {
      const ov = await fetchJson(
        `/api/overview?window=7d&summary_comp=${encodeURIComponent(slug)}${refresh ? "&summary_refresh=1" : ""}`
      );
      return (ov && ov.summaries && ov.summaries[slug]) || null;
    }
    throw err;
  }
}

export function getRunAiSummary(runId) {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}/ai-summary`);
}

export function generateRunAiSummary(runId, refresh = false) {
  return postJson(`/api/runs/${encodeURIComponent(runId)}/ai-summary`, {
    refresh: Boolean(refresh),
  });
}

export function generateOverviewRunningAiSummary(refresh = false) {
  return postJson("/api/overview/running-ai-summary", {
    refresh: Boolean(refresh),
  });
}
