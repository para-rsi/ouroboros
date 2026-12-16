"""Public Kaggle notebook discovery and host API authentication."""
from contextlib import suppress
import http.cookiejar, json, math, os, re, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import HTTPCookieProcessor, Request, build_opener
from rsi_ml.io import save
BASE, CODE_PATH = "https://www.kaggle.com", re.compile(r"/code/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)\Z")
now = lambda: datetime.now(timezone.utc).isoformat()
def metric_direction(meta, requested="auto"):
    if requested != "auto":
        return requested, "explicit"
    if not isinstance(is_max := (meta.get("evaluationAlgorithm") or {}).get("isMax"), bool):
        raise ValueError("Metric direction unavailable")
    return ("higher" if is_max else "lower"), "evaluationAlgorithm.isMax"
def _collect_rows(pages, *, direction, with_score=True):
    found = {}
    for pl in pages:
        for it in (pl.get("kernels") or []) + (pl.get("pinnedKernels") or []):
            if isinstance(it, dict) and (m := CODE_PATH.fullmatch(it.get("scriptUrl") or "")):
                ok = isinstance(raw := it.get("bestPublicScore"), (int, float)) and not isinstance(raw, bool) and math.isfinite(raw)
                if ok == with_score:
                    found[f"{m.group(1)}/{m.group(2)}"] = {"ref": f"{m.group(1)}/{m.group(2)}", "title": it.get("title") or f"{m.group(1)}/{m.group(2)}", "author": m.group(1), "code_url": BASE + it["scriptUrl"], "public_score": raw if ok else None, "votes": int(it.get("totalVotes") or 0), "current_version_id": it.get("scriptVersionId"), "direction": direction}
    return list(found.values())
ranked_candidates = lambda pages, *, direction: sorted(_collect_rows(pages, direction=direction, with_score=True), key=lambda r: ((-r["public_score"] if direction == "higher" else r["public_score"]), -r["votes"], r["ref"]))
unscored_vote_candidates = lambda pages, *, direction: sorted(_collect_rows(pages, direction=direction, with_score=False), key=lambda r: (-r["votes"], r["ref"]))
class PublicCodeClient:
    def __init__(self, slug="", timeout=30):
        self.cookies, self.timeout = http.cookiejar.CookieJar(), timeout
        self.opener, self.headers = build_opener(HTTPCookieProcessor(self.cookies)), {"User-Agent": "Mozilla/5.0", "Origin": BASE, "Referer": f"{BASE}/competitions/{slug}/code"}
    def _open(self, req):
        for i in range(4):
            try:
                with self.opener.open(req, timeout=self.timeout) as r:
                    return r.read()
            except (HTTPError, URLError, OSError, TimeoutError) as exc:
                if i >= 3 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                    raise
                time.sleep(2 ** i)
    def query(self, svc, pl):
        h = {**self.headers, "Content-Type": "application/json", "Accept": "application/json", **({"X-XSRFToken": unquote(xsrf)} if (xsrf := next((c.value for c in self.cookies if c.name == "XSRF-TOKEN"), None)) else {})}
        if not isinstance(data := json.loads(self._open(Request(f"{BASE}/api/i/{svc}", data=json.dumps(pl).encode(), headers=h)).decode()), dict):
            raise ValueError(f"Unexpected response from {svc}")
        return data
    def competition(self, slug):
        self._open(Request(f"{BASE}/competitions/{slug}/code", headers=self.headers))
        return self.query("competitions.CompetitionService/GetCompetition", {"competitionName": slug})
    def notebooks(self, cid, direction, page, page_size, sort_by=None):
        cmn = {"excludeResultsFilesOutputs": False, "wantOutputFiles": False}
        return self.query("kernels.KernelsService/ListKernels", {"kernelFilterCriteria": {"search": "", "listRequest": {**cmn, "competitionId": cid, "page": page, "pageSize": page_size, "group": "EVERYONE", "sortBy": sort_by or ("SCORE_DESCENDING" if direction == "higher" else "SCORE_ASCENDING"), "modelIds": [], "modelInstanceIds": [], "excludeKernelIds": [], "tagIds": "", "excludeNonAccessedDatasources": True}}, "detailFilterCriteria": {**cmn, "deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING", "kernelIds": [], "outputFileTypes": [], "includeInvalidDataSources": False}, "readMask": "pinnedKernels"})
    def discover(self, slug, direction="auto", *, pages=2, page_size=50):
        meta = self.competition(slug)
        d, dsrc = metric_direction(meta, direction or "auto")
        raw = [self.notebooks(meta["id"], d, p, page_size) for p in range(1, pages + 1)]
        return {"competition": slug, "direction": d, "direction_source": dsrc, "metric": (meta.get("evaluationAlgorithm") or {}).get("name"), "fetched_at": now(), "pages_fetched": len(raw), "stop_reason": "complete", "source_url": f"{BASE}/competitions/{slug}/code", "candidates": ranked_candidates(raw, direction=d)}
def host_kaggle_api():
    if not os.environ.get("KAGGLE_API_TOKEN") and (tok_p := Path.home() / ".config/rsi-secrets/kaggle_api_token").is_file() and (t := tok_p.read_text("utf-8").strip()):
        os.environ["KAGGLE_API_TOKEN"] = t
    from kaggle.api.kaggle_api_extended import KaggleApi
    (api := KaggleApi()).authenticate()
    return api
def current_kernel_version(api, ref):
    with suppress(Exception):
        return next((getattr(it, "current_version_number", None) for it in (api.kernels_list(search=ref.split("/")[-1], user=ref.split("/")[0], page_size=20) or []) if getattr(it, "ref", "") == ref), None)
def prepare_sources(slug, out_dir, *, direction="auto", limit=5, include_unscored=0, client=None, api=None, pages=2, page_size=50):
    (out := Path(out_dir)).mkdir(parents=True, exist_ok=True)
    try:
        disc = (client or PublicCodeClient(slug)).discover(slug, direction=direction)
    except Exception as exc:
        fail = {"status": "discovery_failed", "last_attempt_status": "failed", "competition": slug, "error_type": type(exc).__name__, "error": str(exc), "failed_at": now()}
        save(out / "REFRESH_FAILURE.json", fail), save(out / "LATEST.json", fail)
        raise
    cands = list(disc.get("candidates") or [])
    res = {**disc, "candidates": cands[:max(0, int(limit))] if limit is not None else cands, "include_unscored": int(include_unscored or 0)}
    save(out / "sources.json", res)
    return res
