#!/usr/bin/env python3
"""Fetch public notebook scores from a Kaggle competition Code list."""
import argparse, hashlib, http.cookiejar, json, math, re, sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib import error as _ue, parse as _up, request as _ur
BASE, SLUG, CODE = "https://www.kaggle.com", re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{1,100}\Z"), re.compile(r"/code/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)\Z")
now = lambda: datetime.now(timezone.utc).isoformat()
def competition_slug(v):
    if SLUG.fullmatch(v):
        return v
    p, pts = (u := _up.urlsplit(v)), u.path.strip("/").split("/")
    if p.scheme not in {"http", "https"} or p.netloc not in {"www.kaggle.com", "kaggle.com"} or len(pts) < 2 or pts[0] not in {"competitions", "c"} or not SLUG.fullmatch(pts[1]):
        raise ValueError("Expected Kaggle competition slug or URL")
    if "private" in pts[2:] or any(x.casefold() == "private" for k, vs in _up.parse_qs(p.query).items() if k.casefold() in {"tab", "board", "leaderboard", "leaderboardtype"} for x in vs):
        raise ValueError("Public Score only")
    return pts[1]
def direction_for(meta, req):
    if req != "auto":
        return req, "explicit"
    if not isinstance(m := (meta.get("evaluationAlgorithm") or {}).get("isMax"), bool):
        raise ValueError("Metric direction unavailable")
    return ("higher" if m else "lower"), "evaluationAlgorithm.isMax"
class KagglePages:
    def __init__(self, slug, timeout):
        self.cookies = http.cookiejar.CookieJar()
        self.opener, self.timeout, self.headers = _ur.build_opener(_ur.HTTPCookieProcessor(self.cookies)), timeout, {"User-Agent": "Mozilla/5.0", "Origin": BASE, "Referer": f"{BASE}/competitions/{slug}/code"}
    def query(self, svc, pl):
        h = {**self.headers, "Content-Type": "application/json", "Accept": "application/json", **({"X-XSRFToken": _up.unquote(xsrf)} if (xsrf := next((c.value for c in self.cookies if c.name == "XSRF-TOKEN"), None)) else {})}
        with self.opener.open(_ur.Request(f"{BASE}/api/i/{svc}", data=json.dumps(pl).encode(), headers=h), timeout=self.timeout) as r:
            if not isinstance(data := json.load(r), dict):
                raise ValueError(f"Unexpected response from {svc}")
            return data
    def competition(self, slug):
        with self.opener.open(_ur.Request(f"{BASE}/competitions/{slug}/code", headers=self.headers), timeout=self.timeout) as r:
            r.read()
        return self.query("competitions.CompetitionService/GetCompetition", {"competitionName": slug})
    def notebooks(self, req):
        return self.query("kernels.KernelsService/ListKernels", req)
    def leaderboard(self, cid):
        return self.query("competitions.LeaderboardService/GetLeaderboard", {"competitionId": cid, "leaderboardMode": "LEADERBOARD_MODE_DEFAULT"})
def save_json(folder, name, val):
    (folder / name).write_bytes(raw := (json.dumps(val, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    return {"file": name, "sha256": hashlib.sha256(raw).hexdigest()}
def leaderboard_snapshot(pl, slug, at):
    base, src = {"board": "public", "retrieved_at": at, "time_basis": "response_retrieval_time", "comparison_field": "displayScore", "url": f"{BASE}/competitions/{slug}/leaderboard?tab=public"}, pl.get("publicLeaderboard")
    if not isinstance(src, list) or not src:
        return {**base, "status": "unavailable", "reason": "No publicLeaderboard rows"}, []
    uniq, unr, inv = {}, 0, 0
    for row in src:
        if not isinstance(row, dict):
            inv += 1
        elif type(row.get("rank")) is not int or row["rank"] <= 0:
            unr += 1
        else:
            try:
                sc = Decimal(str(row["displayScore"]).replace(",", ""))
                assert sc.is_finite() and row.get("teamId")
                uniq[row["teamId"]] = {"rank": row["rank"], "score": sc}
            except (KeyError, ValueError, InvalidOperation, AssertionError):
                inv += 1
    rows = list(uniq.values())
    return {**base, "status": "complete" if (bool(rows) and not inv and sorted(r["rank"] for r in rows) == list(range(1, len(rows) + 1))) else "incomplete", "source_rows": len(src), "ranked_teams": len(rows), "excluded_unranked_rows": unr, "invalid_ranked_rows": inv}, rows
def score_position(val, d, snap, rows):
    if snap["status"] != "complete":
        return None
    sc = Decimal(str(val))
    b, eq = sum(r["score"] > sc if d == "higher" else r["score"] < sc for r in rows), [r["rank"] for r in rows if r["score"] == sc]
    return {"kind": "score_estimate", "as_of": snap["retrieved_at"], "total_ranked_teams": snap["ranked_teams"], "strictly_better_teams": b, "same_display_score_teams": len(eq), "score_rank_start": b + 1, "existing_same_score_rank_range": {"first": min(eq), "last": max(eq)} if eq else None, "new_entry_rank_range": {"best": b + 1, "worst": b + 1 + len(eq)}, "comparison_basis": "displayScore", "leaderboard_url": snap["url"]}
def discover(client, slug, req_dir, top, ps, max_pages, out):
    started, meta = now(), client.competition(slug)
    raw, cid = [save_json(out, "competition.json", {"fetched_at": now(), "response": meta})], meta.get("id")
    if type(cid) is not int or cid <= 0 or meta.get("competitionName", slug).casefold() != slug.casefold():
        raise ValueError("Invalid competition metadata")
    d, dsrc = direction_for(meta, req_dir)
    list_u, uniq, seen, stop, cmn = f"{BASE}/competitions/{slug}/code?{_up.urlencode({'sortBy': 'scoreDescending' if d == 'higher' else 'scoreAscending'})}", {}, set(), "page_limit", {"excludeResultsFilesOutputs": False, "wantOutputFiles": False}
    for page in range(1, max_pages + 1):
        req = {"kernelFilterCriteria": {"search": "", "listRequest": {**cmn, "competitionId": cid, "page": page, "pageSize": ps, "group": "EVERYONE", "sortBy": "SCORE_DESCENDING" if d == "higher" else "SCORE_ASCENDING", "modelIds": [], "modelInstanceIds": [], "excludeKernelIds": [], "tagIds": "", "excludeNonAccessedDatasources": True}}, "detailFilterCriteria": {**cmn, "deletedAccessBehavior": "RETURN_NOTHING", "kernelIds": [], "unauthorizedAccessBehavior": "RETURN_NOTHING", "outputFileTypes": [], "includeInvalidDataSources": False}, "readMask": "pinnedKernels"}
        raw.append(save_json(out, f"page-{page:03}.json", {"fetched_at": now(), "request": req, "response": (pl := client.notebooks(req))}))
        norm, pin = pl.get("kernels", []), pl.get("pinnedKernels", [])
        if (pl and not any(k in pl for k in ("kernels", "pinnedKernels", "totalCount"))) or not isinstance(norm, list) or not isinstance(pin, list) or any(not isinstance(i, dict) for i in norm + pin):
            raise ValueError("Code list schema changed")
        for it in norm + pin:
            if (m := CODE.fullmatch(it.get("scriptUrl") or "")):
                sc = v if isinstance(v := it.get("bestPublicScore"), (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
                uniq[BASE + it["scriptUrl"]] = {"title": it.get("title") or "/".join(m.groups()), "author": m.group(1), "code_url": BASE + it["scriptUrl"], "public_score": sc, "evidence_url": list_u, "score_field": "bestPublicScore" if sc is not None else None, "votes": it.get("totalVotes") or 0, "current_version_id": it.get("scriptVersionId"), "best_score_version_id": None}
        if (urls := {i.get("scriptUrl") for i in norm if i.get("scriptUrl")}) and urls <= seen:
            stop = "repeated_page"
            break
        seen.update(urls)
        if len(norm) < ps:
            stop = "end_of_results"
            break
    scored = sorted([i for i in uniq.values() if i["public_score"] is not None], key=lambda i: ((-i["public_score"] if d == "higher" else i["public_score"]), -i["votes"], i["code_url"]))
    try:
        raw.append(save_json(out, "leaderboard.json", {"fetched_at": (at := now()), "response": (lb := client.leaderboard(cid))}))
        snap, lb_rows = leaderboard_snapshot(lb, slug, at)
    except (ValueError, OSError, _ue.URLError, _ue.HTTPError) as err:
        snap, lb_rows = {"board": "public", "status": "unavailable", "retrieved_at": now(), "error": str(err)}, []
        raw.append(save_json(out, "leaderboard-error.json", snap))
    return {"schema_version": 1, "competition": slug, "competition_id": cid, "title": meta.get("title"), "metric": (meta.get("evaluationAlgorithm") or {}).get("name"), "board": "public", "direction": d, "direction_source": dsrc, "direction_label": "越高越好" if d == "higher" else "越低越好", "started_at": started, "fetched_at": now(), "freshness": "live", "list_url": list_u, "code_review": "not_performed", "leaderboard": snap, "coverage": {"pages_fetched": page, "page_size": ps, "max_pages": max_pages, "stop_reason": stop, "unique_notebooks": len(uniq), "scored_notebooks": len(scored), "unscored_notebooks": len(uniq) - len(scored)}, "candidates": [{"discovery_rank": r, **i, "leaderboard_position": score_position(i["public_score"], d, snap, lb_rows)} for r, i in enumerate(scored[:top], 1)], "raw_files": raw}
def main(argv=None):
    p, pos = argparse.ArgumentParser(description=__doc__), lambda v: int(v) if int(v) > 0 else (_ for _ in ()).throw(argparse.ArgumentTypeError("Must be positive"))
    [p.add_argument(fl, **kw) for fl, kw in (("competition", {}), ("--direction", {"choices": ["auto", "higher", "lower"], "default": "auto"}), ("--top", {"type": pos, "default": 10}), ("--page-size", {"type": pos, "default": 50}), ("--max-pages", {"type": pos, "default": 3}), ("--timeout", {"type": pos, "default": 30}), ("--output-dir", {"type": Path, "required": True}))]
    a = p.parse_args(argv)
    try:
        slug, out = competition_slug(a.competition), a.output_dir.expanduser().resolve()
        if out.is_relative_to(Path(__file__).resolve().parents[1]) or (out.exists() and any(out.iterdir())):
            raise ValueError("Use a new or empty output directory outside the skill directory")
        out.mkdir(parents=True, exist_ok=True)
        save_json(out, "result.json", res := discover(KagglePages(slug, a.timeout), slug, a.direction, a.top, a.page_size, a.max_pages, out))
        return print(json.dumps(res, ensure_ascii=False, allow_nan=False)) or 0
    except (ValueError, OSError, _ue.URLError, _ue.HTTPError) as err:
        return print(f"error: {err}", file=sys.stderr) or 1
if __name__ == "__main__":
    sys.exit(main())
