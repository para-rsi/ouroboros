"""GPU16 research adapters: WebSearch, WebFetch, and arXiv/OpenAlex PaperSearch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from html import unescape
import json, os, re, subprocess, sys, threading, time, urllib.parse
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from . import academic as _academic_module
from .control_plane import env_file, gpu16_only
from .help_bridge import redact_text
from .kaggle_public_fetch import DEFAULT_KAGGLE_POOL_PATH, KaggleCredentialUnavailable, KagglePublicFetcher, parse_kaggle_public_url, redact_multiline_text
from .proxy_guard import DEFAULT_FETCH_MAX_BYTES, DEFAULT_FETCH_TIMEOUT, DOWNLOAD_PROXY, PAPER_HOSTS, ProxyFetchTransport, SearchTransport, SearchTransportError
SEARCH_KEYS, DEFAULT_FETCH_MAX_CHARS, MAX_FETCH_CHARS, MIN_FETCH_CHARS = {"tavily": "TAVILY_API_KEY", "serper": "SERPER_API_KEY"}, 12000, 50000, 100
SEARCH_PROVIDERS = ("tavily", "serper", "github")
_SEARCH_FAILOVER_PAIR = {"tavily": "serper", "serper": "tavily"}
_GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"
_URL_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/@\s]+@")
def compact_url(value):
    with suppress(ValueError):
        if (u := urlsplit(value or "")).scheme in ("http", "https") and u.hostname and u.username is None:
            return urlunsplit((u.scheme, u.netloc, u.path, "", ""))[:1200]
    return ""
_audit_url = lambda v: "" if not (r := str(v or "").strip()) else (compact_url(r) or redact_text(_URL_USERINFO_RE.sub(r"\1[REDACTED]@", r).split("?", 1)[0].split("#", 1)[0], max_len=240))
def _audit(log, lock, rec):
    if log is not None:
        with lock, suppress(OSError):
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            with Path(log).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
def _scrub_secret(text: str, *secrets: str | None) -> str:
    out = str(text or "")
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[redacted]")
    return out
def _load_gh_token() -> str | None:
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        if tok := str(os.environ.get(var) or "").strip():
            return tok
    try:
        cp = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=2.0, check=False)
        if cp.returncode == 0 and (tok := (cp.stdout or "").strip()):
            return tok.splitlines()[0].strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None
def _search_failure_reason(exc: Exception, *secrets: str | None) -> str:
    code = getattr(exc, "error_code", None)
    status = getattr(exc, "http_status", None)
    if code:
        return redact_text(_scrub_secret(str(code), *secrets), max_len=120)
    if status:
        return f"http_{status}"
    return redact_text(_scrub_secret(f"{type(exc).__name__}:{exc}", *secrets), max_len=120)
class WebSearch:
    def __init__(self, env_path, *, fetch=None, audit_log=None, gh_token_loader=None):
        self.env_path, self.fetch = env_path, fetch or SearchTransport()
        self.audit_log, self._alock = (Path(audit_log) if audit_log else None), threading.Lock()
        self._gh_token_loader = gh_token_loader or _load_gh_token
    def _call_paid_provider(self, provider: str, key: str, query: str, limit: int) -> list[dict]:
        if provider == "tavily":
            rows = self.fetch.post_json("https://api.tavily.com/search", {"query": query, "max_results": limit, "search_depth": "basic"}, {"Authorization": "Bearer " + key}).get("results") or []
            lk, sn = "url", "content"
        else:
            rows = self.fetch.post_json("https://google.serper.dev/search", {"q": query, "num": limit}, {"X-API-KEY": key}).get("organic") or []
            lk, sn = "link", "snippet"
        if not isinstance(rows, list):
            raise ValueError("invalid search response")
        return [{"title": redact_text(_scrub_secret(r.get("title") or "", key), max_len=180), "snippet": redact_text(_scrub_secret(r.get(sn) or "", key), max_len=600), "url": u} for r in rows[:limit] if isinstance(r, dict) and isinstance(r.get(lk), str) and (u := compact_url(_scrub_secret(r[lk], key)))]
    def _search_github(self, query: str, limit: int, t0: float) -> dict:
        url = f"{_GITHUB_SEARCH_URL}?{urllib.parse.urlencode({'q': query.strip(), 'per_page': limit})}"
        base_hdrs = {"Accept": "application/vnd.github+json", "User-Agent": "rsi-lab-research/1.0", "X-GitHub-Api-Version": "2022-11-28"}
        tok = None
        with suppress(Exception):
            tok = self._gh_token_loader()
        hdrs = {**base_hdrs, **({"Authorization": f"Bearer {tok}"} if tok else {})}
        try:
            try:
                payload = self.fetch.get_json(url, hdrs)
            except SearchTransportError as exc:
                if tok and exc.http_status == 401:
                    tok = None
                    payload = self.fetch.get_json(url, base_hdrs)
                else:
                    raise
        except SearchTransportError as exc:
            msg = redact_text(_scrub_secret(str(exc), tok), max_len=240)
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": "github", "actual_provider": "github", "fallback_reason": None, "status": "error", "http_status": exc.http_status, "elapsed_ms": round(1000 * (time.time() - t0)), "error": msg})
            raise SearchTransportError(exc.error_code, msg, http_status=exc.http_status) from None
        except Exception as exc:
            msg = redact_text(_scrub_secret(str(exc), tok), max_len=240)
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": "github", "actual_provider": "github", "fallback_reason": None, "status": "error", "elapsed_ms": round(1000 * (time.time() - t0)), "error": msg})
            raise RuntimeError(msg) from None
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("invalid github search response")
        results = []
        for r in items[:limit]:
            if not isinstance(r, dict):
                continue
            html_url = compact_url(_scrub_secret(str(r.get("html_url") or ""), tok))
            if not html_url:
                continue
            lic = r.get("license")
            lic_id = (lic.get("spdx_id") or lic.get("name")) if isinstance(lic, dict) else None
            if lic_id == "NOASSERTION":
                lic_id = (lic.get("name") if isinstance(lic, dict) else None) or "NOASSERTION"
            results.append({"full_name": redact_text(_scrub_secret(str(r.get("full_name") or ""), tok), max_len=180), "stars": int(r.get("stargazers_count") or 0), "license": str(lic_id) if lic_id else None, "pushed_at": str(r.get("pushed_at") or "") or None, "archived": bool(r.get("archived", False)), "description": redact_text(_scrub_secret(str(r.get("description") or ""), tok), max_len=400), "html_url": html_url})
        _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": "github", "actual_provider": "github", "fallback_reason": None, "status": "ok", "results_count": len(results), "elapsed_ms": round(1000 * (time.time() - t0)), "error": None})
        return {"ok": True, "provider": "github", "requested_provider": "github", "actual_provider": "github", "fallback_reason": None, "search_credits_used": 0, "status": "ok", "results": results}
    def search(self, provider, query, limit=5):
        if provider not in SEARCH_PROVIDERS or not isinstance(query, str) or not 0 < len(query.strip()) <= 1200 or type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("invalid explicit search provider, query, or limit")
        gpu16_only()
        t0 = time.time()
        if provider == "github":
            return self._search_github(query, limit, t0)
        keys = env_file(self.env_path, set(SEARCH_KEYS.values()))
        primary_kn, backup = SEARCH_KEYS[provider], _SEARCH_FAILOVER_PAIR[provider]
        primary_key, backup_key = keys.get(primary_kn), keys.get(SEARCH_KEYS[backup])
        fallback_reason = None
        if primary_key:
            try:
                results = self._call_paid_provider(provider, primary_key, query, limit)
                _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": provider, "actual_provider": provider, "fallback_reason": None, "status": "ok", "results_count": len(results), "elapsed_ms": round(1000 * (time.time() - t0)), "error": None})
                return {"ok": True, "provider": provider, "requested_provider": provider, "actual_provider": provider, "fallback_reason": None, "status": "ok", "results": results}
            except Exception as primary_exc:
                fallback_reason = _search_failure_reason(primary_exc, primary_key, backup_key)
                if not backup_key:
                    _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": provider, "actual_provider": provider, "fallback_reason": None, "status": "error", "http_status": getattr(primary_exc, "http_status", None), "elapsed_ms": round(1000 * (time.time() - t0)), "error": fallback_reason})
                    raise
        elif backup_key:
            fallback_reason = f"missing_{primary_kn.lower()}"
        else:
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": provider, "actual_provider": None, "fallback_reason": None, "status": "missing_provider_credential", "http_status": 401, "elapsed_ms": round(1000 * (time.time() - t0)), "error": f"missing {primary_kn}"})
            return {"ok": False, "provider": provider, "requested_provider": provider, "actual_provider": None, "fallback_reason": None, "status": "missing_provider_credential", "error_code": "missing_provider_credential", "http_status": 401, "message": f"missing {primary_kn}", "results": []}
        try:
            results = self._call_paid_provider(backup, backup_key, query, limit)
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": provider, "actual_provider": backup, "fallback_reason": fallback_reason, "status": "ok", "results_count": len(results), "elapsed_ms": round(1000 * (time.time() - t0)), "error": None})
            return {"ok": True, "provider": backup, "requested_provider": provider, "actual_provider": backup, "fallback_reason": fallback_reason, "status": "ok", "results": results}
        except Exception as backup_exc:
            backup_reason = _search_failure_reason(backup_exc, primary_key, backup_key)
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "search", "requested_provider": provider, "actual_provider": backup, "fallback_reason": fallback_reason, "status": "error", "http_status": getattr(backup_exc, "http_status", None), "elapsed_ms": round(1000 * (time.time() - t0)), "error": backup_reason})
            raise
def _extract_readable_text(raw, ct, url, mc):
    if "pdf" in (c := (ct or "").lower()) or url.lower().endswith(".pdf") or raw[:5] == b"%PDF-":
        code = "import io, sys\nraw = sys.stdin.buffer.read()\ntry:\n import fitz\n print('\\n\\n'.join((p.get_text('text') or '').strip() for p in list(fitz.open(stream=raw, filetype='pdf'))[:12])[:int(sys.argv[1])])\nexcept Exception:\n import pypdf\n print('\\n\\n'.join((p.extract_text() or '').strip() for p in pypdf.PdfReader(io.BytesIO(raw)).pages[:12])[:int(sys.argv[1])])\n"
        try:
            cp = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(mc)], input=raw, capture_output=True, timeout=10.0, check=False)
            return (cp.stdout.decode("utf-8", errors="replace").strip() if cp.returncode == 0 else "") or "[pdf_extraction_unavailable]", "pdf"
        except (OSError, subprocess.SubprocessError):
            return "[pdf_extraction_unavailable]", "pdf"
    txt = raw.decode("utf-8", errors="replace")
    if "html" in c or txt.lstrip()[:32].lower().startswith(("<!doctype html", "<html")):
        clean = re.sub(r"<(script|style|noscript|svg|head|iframe)\b[^>]*>.*?</\1>", " ", txt, flags=re.I | re.S)
        clean = re.sub(r"\n{3,}", "\n\n", "\n".join(re.sub(r"[ \t\r\f\v]+", " ", l).strip() for l in unescape(re.sub(r"<[^>]+>", "\n", clean)).splitlines())).strip()
        return clean[:mc], "html"
    return txt[:mc], ("json" if "json" in c else "text")
class WebFetch:
    def __init__(self, *, transport=None, proxy=DOWNLOAD_PROXY, timeout=DEFAULT_FETCH_TIMEOUT, max_bytes=DEFAULT_FETCH_MAX_BYTES, audit_log=None, kaggle_fetcher=None, kaggle_pool_path=DEFAULT_KAGGLE_POOL_PATH, kaggle_accounts_file=None, kaggle_allowed_accounts=None, kaggle_main_accounts=None, enable_kaggle_fetch=True):
        self.transport, self.audit_log = transport or ProxyFetchTransport(proxy=proxy, max_bytes=max_bytes, timeout=timeout), (Path(audit_log) if audit_log else None)
        self._alock, self._klock, self._kf, self._ek, self.calls = threading.Lock(), threading.Lock(), kaggle_fetcher, bool(enable_kaggle_fetch), 0
        self._kkw = dict(proxy=proxy, pool_path=kaggle_pool_path, accounts_file=kaggle_accounts_file, allowed_accounts=kaggle_allowed_accounts, **({"main_accounts": kaggle_main_accounts} if kaggle_main_accounts is not None else {}))
    close = lambda self: self._kf is not None and hasattr(self._kf, "close") and self._kf.close()
    def fetch(self, url, *, max_chars=DEFAULT_FETCH_MAX_CHARS):
        if not isinstance(url, str) or not (cu := url.strip()):
            raise ValueError("URL must be a non-empty string")
        mc, t0, self.calls = max(MIN_FETCH_CHARS, min(MAX_FETCH_CHARS, int(max_chars or DEFAULT_FETCH_MAX_CHARS))), time.time(), self.calls + 1
        try:
            kres = None
            if (kt := parse_kaggle_public_url(cu)) is not None and self._ek:
                with self._klock:
                    self._kf = self._kf or KagglePublicFetcher(**self._kkw)
                with suppress(KaggleCredentialUnavailable):
                    kres = self._kf.fetch(cu, target=kt, max_chars=mc)
            if kres is not None:
                txt, fu = redact_multiline_text(str(kres.get("text") or "")), str(kres.get("final_url") or kt.canonical_url)
                out = {"ok": True, "url": compact_url(cu) or _audit_url(cu), "final_url": compact_url(fu) or _audit_url(fu), "status": int(kres.get("status", 200)), "content_type": str(kres.get("content_type") or "text/markdown; charset=utf-8"), "extracted_kind": str(kres.get("extracted_kind") or kt.kind), "bytes": int(kres.get("bytes", len(txt.encode()))), "chars": len(txt[:mc]), "truncated": bool(kres.get("truncated")) or len(txt) > mc, "redirects": 0, "text": txt[:mc]}
            else:
                r = self.transport.get(cu)
                raw_t, kind = _extract_readable_text(r["body"], r["content_type"], r["final_url"], mc)
                txt = redact_text(raw_t, max_len=mc + 16)
                out = {"ok": True, "url": compact_url(cu) or _audit_url(cu), "final_url": compact_url(r["final_url"]) or _audit_url(r["final_url"]), "status": r["status"], "content_type": r["content_type"], "extracted_kind": kind, "bytes": r["bytes"], "chars": len(txt[:mc]), "truncated": bool(r["truncated"] or len(txt) > mc), "redirects": r["redirects"], "text": txt[:mc]}
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "fetch", "elapsed_ms": round(1000 * (time.time() - t0)), **{k: out[k] for k in ("url", "final_url", "status", "extracted_kind", "bytes", "chars", "truncated", "redirects")}, "error": None})
            return out
        except Exception as exc:
            _audit(self.audit_log, self._alock, {"timestamp": round(time.time(), 3), "op": "fetch", "elapsed_ms": round(1000 * (time.time() - t0)), "url": _audit_url(url), "status": getattr(exc, "http_status", 403 if isinstance(exc, PermissionError) else 400), "error": redact_text(str(exc), max_len=240)})
            raise
_load_academic_module = lambda: _academic_module
class PaperSearch:
    def __init__(self, *, transport=None, proxy=DOWNLOAD_PROXY, timeout=DEFAULT_FETCH_TIMEOUT, audit_log=None):
        self.transport, self.audit_log, self.calls = transport or ProxyFetchTransport(proxy=proxy, allowed_domains=PAPER_HOSTS, max_bytes=DEFAULT_FETCH_MAX_BYTES, timeout=timeout), (Path(audit_log) if audit_log else None), 0
    _get = lambda self, u: self.transport.get(u, headers={"User-Agent": "rsi-lab-research/1.0"}).get("body", b"").decode("utf-8", errors="replace")
    def search(self, query="", *, limit=6, sort="relevance", year_from=None, arxiv_ids=None, sources=("arxiv", "openalex")):
        mod, items, errs, lim, self.calls = _load_academic_module(), [], {}, max(1, int(limit)), self.calls + 1
        if arxiv_ids and (cl := list(dict.fromkeys(b for a in arxiv_ids if (b := mod._bare_arxiv_id(a))))[:12]):
            try:
                items.extend(mod._parse_arxiv_xml(self._get(f"{mod.ARXIV_API}?{urllib.parse.urlencode({'id_list': ','.join(cl), 'max_results': len(cl)})}")))
            except Exception as exc:
                errs["arxiv_ids"] = str(exc)
        if query and str(query).strip():
            def _run(src):
                if src == "arxiv":
                    q = mod._build_arxiv_query(query)
                    return [] if not q else [p for p in mod._parse_arxiv_xml(self._get(f"{mod.ARXIV_API}?{urllib.parse.urlencode({'search_query': q, 'sortBy': 'submittedDate' if sort == 'date' else 'relevance', 'sortOrder': 'descending', 'max_results': min(30, lim * (2 if year_from else 1))})}")) if year_from is None or p.get("year") is None or p["year"] >= int(year_from)][:lim]
                ps = {"search": query, "per-page": min(25, lim), "select": mod._OPENALEX_SELECT, "sort": "cited_by_count:desc" if sort == "citations" else ("publication_date:desc" if sort == "date" else "relevance_score:desc"), **({"filter": f"from_publication_date:{int(year_from)}-01-01"} if year_from is not None else {})}
                return [p for w in (json.loads(self._get(f"{mod.OPENALEX_API}?{urllib.parse.urlencode(ps)}")).get("results") or []) if (p := mod._parse_openalex_work(w))]
            with ThreadPoolExecutor(max_workers=2) as pool:
                for src, fut in {s: pool.submit(_run, s) for s in ("arxiv", "openalex") if s in sources}.items():
                    try:
                        items.extend(fut.result())
                    except Exception as exc:
                        errs[src] = str(exc)
        papers = mod.dedupe_papers(items)[:lim]
        return {"ok": bool(papers) or not errs, "query": query, "papers": papers, "markdown": mod.format_papers_markdown(papers), "errors": errs}
