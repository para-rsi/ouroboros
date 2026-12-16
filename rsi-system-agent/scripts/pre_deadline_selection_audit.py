#!/usr/bin/env python3
"""Read-only pre-deadline Kaggle final selection reconciliation & receipt audit."""
from __future__ import annotations
import argparse, json, math, os, re, time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
DEFAULT_POOL_PATH = Path.home() / ".config/kaggle-pool/pool.json"
DEFAULT_PRIMARY_ACCOUNT, KAGGLE_WEB_BASE, DEFAULT_ROOTS = "zhitaoz", "https://www.kaggle.com", ["/mnt/disk3/zengzhitao"]
DEFAULT_HARVEST_JOBS_PATH = Path("/mnt/disk1/zengzhitao/rsi-lab/experiment-board/.cache/harvest_jobs.json")
DEFAULT_BENCHMARK_CACHE_PATH = Path("/mnt/disk1/zengzhitao/rsi-lab/experiment-board/.cache/kaggle_live_cache.json")
DEFAULT_COMPETITION_MEMORY_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions")
DEFAULT_WINDOW_HOURS, DEFAULT_REQUEST_TIMEOUT_SECONDS, DEFAULT_AUDIT_TIMEOUT_SECONDS, DEFAULT_MAX_PAGES = 24.0, 30.0, 120.0, 50
_SKIP = frozenset({".git", ".venv", "__pycache__", "candidates", "mid-staging", "worktree", "pr_worktree", "harvest-staging", "node_modules"})
class _AuditError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code
_AuditAuthError, _AuditIdentityError, _AuditIncompleteError = (type(n, (_AuditError,), {}) for n in ("_AuditAuthError", "_AuditIdentityError", "_AuditIncompleteError"))
_field = lambda o, *ns, default=None: next((v for n in ns if (v := o.get(n) if isinstance(o, dict) else getattr(o, n, None)) is not None), default)
_sanitize_error_reason = lambda exc: exc.code if isinstance(exc, _AuditError) else ("sdk_auth_system_exit" if isinstance(exc, SystemExit) else (f"{type(exc).__name__}(status={st})" if isinstance(st := getattr(getattr(exc, "response", None), "status_code", None), int) else type(exc).__name__))
_is_valid = lambda s: s.get("status") == "complete" and _to_float(s.get("public_score")) is not None and bool(s.get("ref"))
def _to_float(v):
    with suppress(TypeError, ValueError):
        return f if v not in (None, "") and math.isfinite(f := float(v)) else None
def _parse_deadline_epoch(s):
    if not s:
        return None
    t = str(s).strip().replace(" ", "T")
    t = (t[:-1] + "+00:00") if t.endswith("Z") else (t + ":00+00:00" if len(t) == 16 else t)
    with suppress(ValueError):
        dt = datetime.fromisoformat(t)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp := path.with_suffix(path.suffix + f".tmp.{os.getpid()}")).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
def _read_json(path, default):
    with suppress(OSError, ValueError):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return default
def normalize_platform_submission(raw):
    dr, st = _field(raw, "date", "submitted_at", default=""), str(_field(raw, "status") or "").strip().lower().rsplit(".", 1)[-1]
    ds = (dr if dr.tzinfo else dr.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if isinstance(dr, datetime) else str(dr or "").strip()
    nst = "complete" if st in {"complete", "succeeded", "scored"} else ("pending" if st in {"pending", "running", "queued"} else ("error" if st in {"error", "failed"} else (st or "unknown")))
    return {"ref": str(_field(raw, "ref", "submission_ref", "id", default="") or "").strip(), "date": ds, "status": nst, "description": str(_field(raw, "description", "submit_message", default="") or "").strip(), "file_name": str(_field(raw, "file_name", "fileName", default="") or "").strip(), "public_score": _to_float(_field(raw, "public_score", "publicScore")), "private_score": _to_float(_field(raw, "private_score", "privateScore")), "submitted_by": str(_field(raw, "submitted_by", "submittedBy", default="") or "").strip(), "team_name": str(_field(raw, "team_name", "teamName", default="") or "").strip(), "url": str(_field(raw, "url", default="") or "").strip(), "error_description": str(_field(raw, "error_description", "errorDescription", default="") or "").strip()}
class LocalArtifactIndex:
    def __init__(self, records):
        self.records, self.by_ref, self.by_msg, self.by_kv, self.by_ks = records, {}, {}, {}, {}
        for r in records:
            if (ref := str(r.get("submission_ref") or "").strip()) and (ref not in self.by_ref or (not self.by_ref[ref].get("fingerprint") and r.get("fingerprint"))):
                self.by_ref[ref] = r
            msg, krn, kv = str(r.get("submit_message") or "").strip(), str(r.get("kernel") or "").strip().lower(), r.get("kernel_version")
            for ow in ({str(o).strip().lower() for o in (r.get("owner"), r.get("account_name")) if str(o or "").strip()} or {""}):
                msg and self.by_msg.setdefault((ow, msg), []).append(r)
                if krn:
                    sl = krn.split("/", 1)[-1]
                    self.by_ks.setdefault((ow, sl), []).append(r)
                    kv is not None and str(kv).isdigit() and self.by_kv.setdefault((ow, sl, int(kv)), []).append(r)
    @staticmethod
    def _uniq(cs):
        u = {(str(r.get("fingerprint") or ""), str(r.get("artifact_path") or r.get("candidate_id") or "")): r for r in cs}
        return next(iter(u.values())) if len(u) == 1 else None
    def match(self, sub, *, owner="", account_name=""):
        if (ref := str(sub.get("ref") or "").strip()) and ref in self.by_ref:
            return self.by_ref[ref], "submission_ref"
        oks, desc = list(dict.fromkeys([owner.strip().lower(), account_name.strip().lower(), ""])), str(sub.get("description") or "").strip()
        if desc and (dm := next((h for ow in oks if (h := self._uniq(self.by_msg.get((ow, desc), []))) is not None), None)) is not None:
            return dm, "description"
        hay = " ".join((desc.lower(), str(sub.get("file_name") or "").lower(), str(sub.get("url") or "").lower()))
        kvn = int(m.group(1)) if (m := re.search(r"\bkv(\d+)\b", hay)) else None
        for ow in oks:
            for sl in [s for (ro, s) in self.by_ks if ro == ow and s and s in hay]:
                if (hit := self._uniq(self.by_kv.get((ow, sl, kvn), [])) if kvn is not None else self._uniq(self.by_ks.get((ow, sl), []))) is not None:
                    return hit, ("kernel_version" if kvn is not None else "kernel")
        return None, None
def load_local_artifact_index(competition, *, mid_ledger_paths=None, roots=None, harvest_jobs_path=None):
    recs, cl, lps = [], str(competition).strip().lower(), [rp for p in (mid_ledger_paths or []) if (rp := Path(p).expanduser().resolve()).is_file()]
    for rr in roots or []:
        if (root := Path(rr).expanduser()).is_dir():
            for cs, dns, fns in os.walk(root):
                cur = Path(cs)
                if "MID_LEDGER.json" in fns and cur.name == "control" and (rp := (cur / "MID_LEDGER.json").resolve()) not in lps:
                    lps.append(rp)
                dns[:] = [] if len(cur.parts) - len(root.parts) >= 5 else [d for d in dns if d not in _SKIP and not d.startswith(".")]
    add = lambda src, lp, rid, cid, acct, ow, d: {"source": src, "ledger_path": str(lp), "run_id": rid, "candidate_id": cid, "account_name": acct, "owner": ow, "submission_ref": str(d.get("submission_ref") or "").strip() or None, "submit_message": str(d.get("submit_message") or "").strip(), "kernel": str(d.get("kernel") or "").strip() or None, "kernel_version": d.get("kernel_version"), "artifact_path": str(d.get("bundle_dir") or d.get("submission_csv") or d.get("artifact_path") or d.get("workspace") or "").strip() or None, "fingerprint": str(d.get("bundle_fingerprint") or d.get("artifact_fingerprint") or d.get("submission_fingerprint") or "").strip() or None, "public_score": _to_float(d.get("public_score"))}
    for lp in lps:
        if isinstance(d := _read_json(lp, None), dict) and str(d.get("competition") or "").strip().lower() == cl and isinstance(d.get("items"), dict):
            rd = lp.parent.parent
            recs.extend(add("mid_ledger", lp, rd.parent.name if rd.name == "run" else rd.name, str(it.get("candidate") or ik), str(it.get("account_name") or it.get("kaggle_owner") or ""), str(it.get("kaggle_owner") or it.get("account_owner") or ""), it) for ik, it in d["items"].items() if isinstance(it, dict))
    if harvest_jobs_path and (hp := Path(harvest_jobs_path).expanduser()).is_file():
        recs.extend(add("harvest_jobs", hp, str(j.get("run_name") or j.get("run_id") or jid), str(j.get("candidate_id") or jid), ow := str(j.get("kaggle_owner") or DEFAULT_PRIMARY_ACCOUNT), ow, j) for jid, j in ((_read_json(hp, {}) or {}).get("jobs") or {}).items() if isinstance(j, dict) and str(j.get("competition") or "").strip().lower() == cl)
    return LocalArtifactIndex(recs)
def reconcile_submission(sub, index, *, owner="", account_name=""):
    m, meth = index.match(sub, owner=owner, account_name=account_name)
    ap = m.get("artifact_path") if m else None
    ex = bool(ap and Path(ap).exists())
    return {**sub, "match_source": m["source"] if m else "missing_local", "match_method": meth, "local_artifact_path": ap, "artifact_exists_on_disk": ex, "fingerprint": m.get("fingerprint") if m else None, "candidate_id": m.get("candidate_id") if m else None, "run_id": m.get("run_id") if m else None, "kernel": m.get("kernel") if m else None, "missing_local": not ex}
def select_recommended_top2(submissions, *, direction="max", max_selections=None):
    cap, sign, chosen, fps = (max_selections if isinstance(max_selections, int) and max_selections > 0 else 2), (1.0 if str(direction).lower() == "min" else -1.0), [], set()
    for c in sorted([s for s in submissions if _is_valid(s)], key=lambda s: (sign * float(s["public_score"]), -(int(s["ref"]) if str(s["ref"]).isdigit() else 0), str(s.get("date") or ""))):
        if len(chosen) < cap and (not (fp := str(c.get("fingerprint") or "").strip()) or fp not in fps):
            chosen.append(c)
            fp and fps.add(fp)
    return chosen
def validate_confirmed_refs(account_name, confirmed_refs, valid_submissions, *, receipt_fingerprints=None, max_selections=None):
    by_ref, sk = {str(s["ref"]): s for s in valid_submissions if s.get("ref")}, isinstance(max_selections, int) and max_selections > 0
    ma, refs = (int(max_selections) if sk else 2), [str(r).strip() for r in confirmed_refs if str(r or "").strip()]
    exp = min(ma, len(by_ref)) if sk else min(1, len(by_ref))
    if not refs:
        return [{"account": account_name, "reason": "empty_refs", "detail": f"账号 {account_name} 未登记提交编号"}]
    issues = [*([{"account": account_name, "reason": "duplicate_ref", "refs": refs, "detail": f"重复提交编号 {refs}"}] if len(set(refs)) != len(refs) else []), *([{"account": account_name, "reason": "incomplete_selection", "refs": refs, "expected_slots": exp, "max_selections": ma if sk else None, "detail": f"需确认 {exp} 席（上限 {ma}）"}] if not exp <= len(refs) <= ma else [])]
    fps, rfps = {}, receipt_fingerprints if isinstance(receipt_fingerprints, dict) else {}
    for r in refs:
        if r not in by_ref:
            issues.append({"account": account_name, "reason": "invalid_ref", "ref": r, "detail": f"回执编号 {r} 无效"})
        elif (fp := str(by_ref[r].get("fingerprint") or rfps.get(r) or "").strip()):
            fps.setdefault(fp, []).append(r)
    return issues + [{"account": account_name, "reason": "duplicate_fingerprint", "fingerprint": fp, "refs": drs, "detail": f"同一制品指纹 {fp[:12]}"} for fp, drs in fps.items() if len(drs) >= 2]
def load_account_specs(*, primary_account=DEFAULT_PRIMARY_ACCOUNT, pool_path=DEFAULT_POOL_PATH):
    specs, seen = [{"name": primary_account, "owner": primary_account, "is_primary": True}], {primary_account.strip().lower()}
    for acc in ((_read_json(pool_path, {}) or {}).get("accounts") or []) if (pool_path and Path(pool_path).is_file()) else ():
        if isinstance(acc, dict) and acc.get("enabled", True) is not False and (nm := str(acc.get("name") or "").strip()) and nm.lower() not in seen and (ow := str(acc.get("owner") or nm).strip()).lower() not in seen:
            tf = acc.get("token_file")
            specs.append({"name": nm, "owner": ow, "is_primary": False, "token_file": str(p if (p := Path(str(tf)).expanduser()).is_absolute() else (Path(pool_path).parent / p).resolve()) if tf else None, "token_env": str(acc.get("token_env") or "").strip() or None})
            seen.update({nm.lower(), ow.lower()})
    return specs
def _build_quiet_kaggle_client(api, *, username=None, password=None, api_token=None, request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS):
    cli = type(api).build_kaggle_client_with_params(args=[a for a in (getattr(api, "args", None) or []) if a not in ("--verbose", "-v")], username=username, password=password, api_token=api_token, response_processor=api.get_response_processor() if hasattr(api, "get_response_processor") else None)
    if (hc := getattr(cli, "_http_client", None)) is not None:
        hasattr(hc, "_verbose") and setattr(hc, "_verbose", False)
        if callable(oi := getattr(hc, "_init_session", None)):
            def _wrap():
                oi()
                if (s := getattr(hc, "_session", None)) is not None and not getattr(s, "_rsi_timeout_wrapped", False):
                    osend = s.send
                    s.send, s._rsi_timeout_wrapped = (lambda req, **kw: osend(req, **{**kw, "timeout": kw.get("timeout") or float(request_timeout)})), True
            hc._init_session = _wrap
    return cli
def _introspect_token_quiet(api, tok, *, request_timeout):
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    with _build_quiet_kaggle_client(api, request_timeout=request_timeout) as kg:
        (req := IntrospectTokenRequest()).token = tok
        try:
            resp = kg.security.oauth_client.introspect_token(req)
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) in (400, 401, 403, 404):
                return None
            raise
        return str(resp.username).strip() or None if getattr(resp, "active", False) and getattr(resp, "username", None) else None
def _build_readonly_kaggle_api(spec, *, request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS):
    os.environ["VERBOSE"] = os.environ["VERBOSE_OUTPUT"] = "false"
    from kaggle.api.kaggle_api_extended import KaggleApi
    isinstance(getattr(KaggleApi, "args", None), list) and setattr(KaggleApi, "args", [a for a in KaggleApi.args if a not in ("--verbose", "-v")])
    api, exp = KaggleApi(), str(spec.get("owner") or spec.get("name") or "").strip()
    api.args = [a for a in (getattr(api, "args", None) or []) if a not in ("--verbose", "-v")]
    if spec.get("is_primary"):
        try:
            api.authenticate()
        except SystemExit as exc:
            raise _AuditAuthError("sdk_auth_system_exit") from exc
        if not (act := str(api.config_values.get(api.CONFIG_NAME_USER) or "").strip() or ((_introspect_token_quiet(api, t, request_timeout=request_timeout) or "") if (t := str(api.config_values.get(api.CONFIG_NAME_TOKEN) or "").strip()) else "")):
            raise _AuditAuthError("unverified_primary_identity")
    else:
        if not (tok := Path(str(spec["token_file"])).read_text(encoding="utf-8").strip() if spec.get("token_file") and Path(str(spec["token_file"])).is_file() else (None if spec.get("token_file") else str(os.environ.get(str(spec.get("token_env") or "")) or "").strip())):
            raise _AuditAuthError("missing_token_file" if tok is None else "empty_pool_token")
        if not (act := _introspect_token_quiet(api, tok, request_timeout=request_timeout) or ""):
            raise _AuditAuthError("invalid_or_expired_pool_token")
        api.config_values, api._authenticated = {api.CONFIG_NAME_TOKEN: tok, api.CONFIG_NAME_USER: act}, True
    if exp and act.lower() != exp.lower():
        raise _AuditIdentityError(f"identity_mismatch:expected={exp},actual={act}")
    return api, act
def _list_all_submissions_via_client(api, comp, *, page_size=50, max_pages=DEFAULT_MAX_PAGES, request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS, deadline_monotonic=None, request_builder=None):
    def _dreq(c, ps, pt):
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
        from kagglesdk.competitions.types.competition_enums import SubmissionGroup, SubmissionSortBy
        r = ApiListSubmissionsRequest()
        r.competition_name, r.group, r.sort_by, r.page_size = c, SubmissionGroup.SUBMISSION_GROUP_ALL, SubmissionSortBy.SUBMISSION_SORT_BY_DATE, int(ps)
        pt and setattr(r, "page_token", pt)
        return r
    breq, subs, tok, seen = request_builder or _dreq, [], "", set()
    with _build_quiet_kaggle_client(api, username=api.config_values.get(api.CONFIG_NAME_USER), password=api.config_values.get(api.CONFIG_NAME_KEY), api_token=api.config_values.get(api.CONFIG_NAME_TOKEN), request_timeout=request_timeout) as kg:
        for _ in range(max_pages):
            if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
                raise _AuditIncompleteError("audit_timeout_during_pagination")
            resp = kg.competitions.competition_api_client.list_submissions(breq(comp, int(page_size), tok))
            subs.extend(normalize_platform_submission(it) for it in (getattr(resp, "submissions", None) or []) if it is not None)
            if not (nt := str(getattr(resp, "next_page_token", "") or "").strip()):
                return subs
            if nt in seen:
                raise _AuditIncompleteError("pagination_token_loop")
            seen.add(nt), (tok := nt)
    raise _AuditIncompleteError("pagination_max_pages_exceeded")
fetch_submissions_readonly = lambda comp, spec, *, page_size=50, request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS, deadline_monotonic=None: _list_all_submissions_via_client(_build_readonly_kaggle_api(spec, request_timeout=request_timeout)[0], comp, page_size=page_size, request_timeout=request_timeout, deadline_monotonic=deadline_monotonic)
def lookup_cached_competition_meta(comp, cache_path=DEFAULT_BENCHMARK_CACHE_PATH):
    d, out = (_read_json(cache_path, None) if cache_path and cache_path.is_file() else None), {}
    for rec in (((d.get("open_source") or {}).get(comp), (d.get("standings") or {}).get(comp), ((d.get("egguo") if isinstance(d.get("egguo"), dict) else {}).get("competitions") or {}).get(comp)) if isinstance(d, dict) else ()):
        if isinstance(rec, dict):
            rec.get("deadline") and out.setdefault("deadline", str(rec["deadline"]))
            (rd := str(rec.get("direction") or "").strip().lower()) in ("min", "max") and out.setdefault("direction", rd)
            isinstance(rec.get("num_scored_submissions"), int) and rec["num_scored_submissions"] > 0 and out.setdefault("num_scored_submissions", rec["num_scored_submissions"])
    return out
def audit_competition(competition, *, direction="max", deadline=None, max_selections=None, window_hours=DEFAULT_WINDOW_HOURS, audit_timeout_seconds=DEFAULT_AUDIT_TIMEOUT_SECONDS, primary_account=DEFAULT_PRIMARY_ACCOUNT, pool_path=DEFAULT_POOL_PATH, mid_ledger_paths=None, roots=None, harvest_jobs_path=DEFAULT_HARVEST_JOBS_PATH, receipt_path=None, confirm_account=None, confirm_refs=None, confirmed_by="human", confirm_note="", strict=False, now=None, account_specs=None, submissions_fetcher=None):
    now_ts, dl_ep = (time.time() if now is None else float(now)), _parse_deadline_epoch(deadline)
    dl_known, hrs, sk = dl_ep is not None, ((dl_ep - now_ts) / 3600.0 if dl_ep is not None else None), isinstance(max_selections, int) and max_selections > 0
    in_win, ms, mono_dl = hrs is not None and 0.0 <= hrs <= float(window_hours), (int(max_selections) if sk else None), time.monotonic() + max(5.0, float(audit_timeout_seconds))
    idx, specs = load_local_artifact_index(competition, mid_ledger_paths=mid_ledger_paths, roots=roots, harvest_jobs_path=harvest_jobs_path), (account_specs if account_specs is not None else load_account_specs(primary_account=primary_account, pool_path=pool_path))
    fetch, accts, failed, miss_gaps = (submissions_fetcher or (lambda c, sp: fetch_submissions_readonly(c, sp, deadline_monotonic=mono_dl))), {}, [], []
    for sp in specs:
        an, ow = str(sp["name"]), str(sp.get("owner") or sp["name"])
        try:
            if time.monotonic() > mono_dl:
                raise _AuditIncompleteError("audit_timeout_exceeded")
            raw = fetch(competition, sp)
        except (Exception, SystemExit) as exc:
            failed.append({"account": an, "owner": ow, "reason": _sanitize_error_reason(exc)})
            continue
        if not (norm := [normalize_platform_submission(s) for s in (raw or [])]):
            continue
        rec = [reconcile_submission(s, idx, owner=ow, account_name=an) for s in norm]
        val, top = [s for s in rec if _is_valid(s)], select_recommended_top2(rec, direction=direction, max_selections=ms)
        miss_gaps.extend({"account": an, "ref": s["ref"], "public_score": s["public_score"], "date": s["date"], "description": s["description"]} for s in val if s.get("missing_local"))
        accts[an] = {"account": an, "owner": ow, "is_primary": bool(sp.get("is_primary")), "total_submissions": len(rec), "valid_submission_count": len(val), "best_public_score": top[0]["public_score"] if top else None, "recommended_top2": top, "distinct_slots_shortfall": bool(len(val) >= (ts := min(ms or 2, len(val))) and len(top) < ts), "submissions": rec}
    pbest = pe.get("best_public_score") if (pe := next((a for a in accts.values() if a.get("is_primary")), accts.get(primary_account))) else None
    unsync = [{"account": an, "owner": inf["owner"], "account_best_score": inf["best_public_score"], "primary_best_score": pbest, "top_ref": inf["recommended_top2"][0]["ref"], "top_fingerprint": inf["recommended_top2"][0].get("fingerprint"), "top_artifact_path": inf["recommended_top2"][0].get("local_artifact_path")} for an, inf in accts.items() if not inf.get("is_primary") and an.lower() != primary_account.lower() and inf.get("best_public_score") is not None and (pbest is None or (float(inf["best_public_score"]) < float(pbest) if str(direction).lower() == "min" else float(inf["best_public_score"]) > float(pbest)))]
    rp = receipt_path or (DEFAULT_COMPETITION_MEMORY_DIR / competition / "FINAL_SELECTION_RECEIPT.json")
    rcpt = {"accounts": {}, "observed_accounts": {}, **(d if (rp.is_file() and isinstance(d := _read_json(rp, None), dict)) else {}), "schema_version": 1, "competition": competition, "direction": direction, "submissions_url": f"{KAGGLE_WEB_BASE}/competitions/{competition}/submissions"}
    cerr, csaved = None, False
    if confirm_account:
        cl = confirm_account.strip().lower()
        ft, tk = next((f for f in failed if cl in {str(f.get("account") or "").lower(), str(f.get("owner") or "").lower()}), None), next((k for k, v in accts.items() if cl in {k.lower(), str(v.get("owner") or "").lower()}), None)
        if ft is not None or tk is None:
            cerr = f"Account {confirm_account!r} failed fetch ({ft['reason']})." if ft is not None else f"Account {confirm_account!r} has no observed submissions."
        else:
            ai, rr = accts[tk], [r.strip() for r in (confirm_refs or []) if str(r).strip()]
            vs = [s for s in ai["submissions"] if _is_valid(s)]
            if (ci := validate_confirmed_refs(tk, rr, vs, max_selections=ms)):
                cerr = "; ".join(i["detail"] for i in ci)
            else:
                vbr, iso = {str(s["ref"]): s for s in vs}, datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                rcpt["accounts"][tk] = {"account": tk, "owner": ai["owner"], "confirmed_refs": rr, "confirmed_fingerprints": {r: str(vbr[r].get("fingerprint") or "") for r in rr if vbr[r].get("fingerprint")}, "confirmed_scores": {r: vbr[r]["public_score"] for r in rr}, "confirmed_at": iso, "confirmed_epoch": now_ts, "confirmed_by": confirmed_by, "note": confirm_note, "expected_slots": min(ms or 2, len(vs)), "max_selections": ms}
                rcpt.update(updated_at=iso, updated_epoch=now_ts), _atomic_write_json(rp, rcpt)
                csaved = True
    rissues, conf_a, unconf_a = [], [], []
    for an, inf in accts.items():
        if not (vs := [s for s in inf["submissions"] if _is_valid(s)]):
            inf.update(receipt_status="no_valid_submissions", receipt_issues=[])
            continue
        tg = {t.strip().lower() for t in (an, inf["owner"]) if str(t or "").strip()}
        ent = next((v for k, v in (rcpt.get("accounts") or {}).items() if isinstance(v, dict) and ({str(k).strip().lower(), str(v.get("account") or "").strip().lower(), str(v.get("owner") or "").strip().lower()} & tg)), None)
        rl = list(ent.get("confirmed_refs") or []) if (ent and isinstance(ent.get("confirmed_refs"), list)) else []
        iss = [{"account": an, "reason": "unconfirmed_account", "detail": f"账号 {an} 尚未登记最终勾选回执"}] if ent is None else validate_confirmed_refs(an, rl, vs, receipt_fingerprints=ent.get("confirmed_fingerprints"), max_selections=ms)
        inf.update(receipt_issues=iss, receipt_status="unconfirmed" if ent is None else ("invalid" if iss else "confirmed"), **({"confirmed_refs": rl} if ent is not None else {}))
        (rissues.extend(iss) or unconf_a.append(an)) if iss else conf_a.append(an)
    sfail = bool(cerr) or (bool(failed) and (in_win or strict or not dl_known)) or (bool(rissues) and (in_win or strict)) or (not dl_known and strict)
    vst = "failed" if sfail else ("incomplete_unknown_deadline" if not dl_known else ("warn_fetch_failed_outside_window" if failed else ("warn_outside_window" if rissues else "ok")))
    return {"schema_version": 1, "competition": competition, "direction": direction, "deadline": deadline, "deadline_known": dl_known, "hours_to_deadline": round(hrs, 2) if hrs is not None else None, "window_hours": float(window_hours), "within_deadline_window": in_win, "max_selections": ms, "selection_slots_known": sk, "submissions_url": f"{KAGGLE_WEB_BASE}/competitions/{competition}/submissions", "receipt_path": str(rp), "receipt_exists": rp.is_file(), "confirm_saved": csaved, "confirm_error": cerr, "accounts": accts, "failed_accounts": failed, "skipped_accounts": failed, "confirmed_accounts": conf_a, "unconfirmed_accounts": unconf_a, "receipt_issues": rissues, "missing_local_gaps": miss_gaps, "unsynced_primary_gaps": unsync, "status": vst, "exit_code": 2 if sfail else 0}
format_audit_report = lambda rep: "\n".join([f"=== Pre-Deadline Final Selection Audit: {rep['competition']} ===", f"Direction: {rep['direction']} | Max Selections: {rep.get('max_selections') or 'unknown'} | Deadline: {rep.get('deadline') or 'unknown'}", f"Kaggle Submissions URL: {rep['submissions_url']}", f"Receipt File: {rep['receipt_path']} (exists={rep['receipt_exists']})", *(["[WARN] 截止时间未知，请传入 --deadline"] if not rep.get("deadline_known", True) else []), *(["[WARN] 比赛允许席数（num_scored_submissions）未知，请传入 --max-selections"] if not rep.get("selection_slots_known", True) else []), *(["[FETCH FAILED] " + ", ".join(f"{f['account']}={f['reason']}" for f in rep["failed_accounts"])] if rep.get("failed_accounts") else []), *(f"--- Account: {an} (valid={inf['valid_submission_count']}/{inf['total_submissions']}, best={inf['best_public_score']}, receipt={inf.get('receipt_status')}) ---" for an, inf in (rep.get("accounts") or {}).items()), f"Verdict: {rep['status']} (exit_code={rep['exit_code']})"])
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--competition", required=True)
    ap.add_argument("--direction", choices=("max", "min"), default="")
    [ap.add_argument(f, type=t, default=d) for f, t, d in (("--deadline", str, ""), ("--max-selections", int, None), ("--window-hours", float, DEFAULT_WINDOW_HOURS), ("--audit-timeout", float, DEFAULT_AUDIT_TIMEOUT_SECONDS), ("--primary-account", str, DEFAULT_PRIMARY_ACCOUNT), ("--pool-config", Path, DEFAULT_POOL_PATH), ("--harvest-jobs", Path, DEFAULT_HARVEST_JOBS_PATH), ("--receipt", Path, None), ("--offline-submissions-json", Path, None), ("--json-out", Path, None), ("--confirm-account", str, ""), ("--refs", str, ""), ("--confirmed-by", str, "human"), ("--note", str, ""))]
    [ap.add_argument(f, dest=d, action="append", default=[]) for f, d in (("--root", "roots"), ("--mid-ledger", "mid_ledgers"))]
    [ap.add_argument(f, action="store_true") for f in ("--no-pool", "--confirm", "--strict")]
    ap.add_argument("--json", dest="as_json", action="store_true")
    a = ap.parse_args(argv)
    if a.offline_submissions_json is not None and a.confirm_account.strip():
        ap.error("--confirm-account cannot be combined with --offline-submissions-json")
    cm, specs, fetcher = lookup_cached_competition_meta(a.competition), None, None
    if a.offline_submissions_json is not None:
        rm = json.loads(a.offline_submissions_json.read_text(encoding="utf-8"))
        specs, fetcher = [{"name": k, "owner": k, "is_primary": k.lower() == a.primary_account.lower()} for k in rm], (lambda _c, sp, _m=rm: list(_m.get(sp["name"]) or []))
    rep = audit_competition(a.competition, direction=a.direction or str(cm.get("direction") or "max"), deadline=a.deadline or cm.get("deadline"), max_selections=a.max_selections if a.max_selections is not None else cm.get("num_scored_submissions"), window_hours=a.window_hours, audit_timeout_seconds=a.audit_timeout, primary_account=a.primary_account, pool_path=None if a.no_pool else a.pool_config, mid_ledger_paths=a.mid_ledgers, roots=a.roots or (None if a.mid_ledgers else DEFAULT_ROOTS), harvest_jobs_path=a.harvest_jobs, receipt_path=a.receipt, confirm_account=a.confirm_account.strip() or None, confirm_refs=[r.strip() for r in a.refs.split(",") if r.strip()] if a.refs else None, confirmed_by=a.confirmed_by, confirm_note=a.note, strict=a.strict, account_specs=specs, submissions_fetcher=fetcher)
    a.json_out is not None and _atomic_write_json(a.json_out, rep)
    print(json.dumps(rep, indent=2, ensure_ascii=False) if a.as_json else format_audit_report(rep))
    return int(rep["exit_code"])
if __name__ == "__main__":
    raise SystemExit(main())
