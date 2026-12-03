export async function fetchJson(url) {
  const fetchFn =
    typeof window !== "undefined" && window.sidecar && typeof window.sidecar.fetch === "function"
      ? window.sidecar.fetch.bind(window.sidecar)
      : fetch;
  const resp = await fetchFn(url, {
    method: "GET",
    headers: { Accept: "application/json" },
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

export async function submitHarvest({ competition, run_id, candidate_id, retry = false }) {
  const fetchFn =
    typeof window !== "undefined" && window.sidecar && typeof window.sidecar.fetch === "function"
      ? window.sidecar.fetch.bind(window.sidecar)
      : fetch;
  const resp = await fetchFn("/api/harvest/submit", {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      competition,
      run_id,
      candidate_id: candidate_id || "",
      retry: Boolean(retry),
    }),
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
