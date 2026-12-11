"""Explicit GPU16 research-provider adapter (L1 WebSearch, primary-source WebFetch, arXiv+OpenAlex PaperSearch)."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from html import unescape
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from urllib.parse import urlsplit, urlunsplit

from . import academic as _academic_module
from .control_plane import env_file, gpu16_only
from .help_bridge import redact_text
from .kaggle_public_fetch import (
    DEFAULT_KAGGLE_POOL_PATH,
    KaggleCredentialUnavailable,
    KagglePublicFetcher,
    parse_kaggle_public_url,
    redact_multiline_text,
)
from .proxy_guard import (
    DEFAULT_FETCH_MAX_BYTES,
    DEFAULT_FETCH_TIMEOUT,
    DOWNLOAD_PROXY,
    PAPER_HOSTS,
    ProxyFetchTransport,
    SearchTransport,
    SearchTransportError,
)

SEARCH_KEYS = {'tavily': 'TAVILY_API_KEY', 'serper': 'SERPER_API_KEY'}
DEFAULT_FETCH_MAX_CHARS = 12000
MAX_FETCH_CHARS = 50000
MIN_FETCH_CHARS = 100
PDF_MAX_PAGES = 12
PDF_SUBPROCESS_TIMEOUT_SEC = 10.0
PDF_RLIMIT_AS_BYTES = 768 * 1024 * 1024
_URL_USERINFO_RE = re.compile(r'(?i)([a-z][a-z0-9+.-]*://)[^/@\s]+@')


def compact_url(value):
    try:
        url = urlsplit(value or '')
        if url.scheme in ('http', 'https') and url.hostname and url.username is None:
            return urlunsplit((url.scheme, url.netloc, url.path, '', ''))[:1200]
    except ValueError:
        pass
    return ''


def _sanitize_audit_url(value) -> str:
    """Return a credential-free, query-free URL safe for research-audit.jsonl."""
    raw = str(value or '').strip()
    if not raw:
        return ''
    compacted = compact_url(raw)
    if compacted:
        return compacted
    cleaned = _URL_USERINFO_RE.sub(r'\1[REDACTED]@', raw)
    cleaned = cleaned.split('?', 1)[0].split('#', 1)[0]
    return redact_text(cleaned, max_len=240)


class WebSearch:
    def __init__(self, env_path, *, fetch=None):
        self.env_path, self.fetch = env_path, fetch or SearchTransport()

    def search(self, provider, query, limit=5):
        if (provider not in SEARCH_KEYS or not isinstance(query, str)
                or not 0 < len(query.strip()) <= 1200 or type(limit) is not int or not 1 <= limit <= 10):
            raise ValueError('invalid explicit search provider, query, or result limit')
        gpu16_only()
        key_name = SEARCH_KEYS[provider]
        key = env_file(self.env_path, {key_name}).get(key_name)
        if not key:
            return {
                'ok': False,
                'provider': provider,
                'status': 'missing_provider_credential',
                'error_code': 'missing_provider_credential',
                'http_status': 401,
                'message': f'missing credential {key_name} for {provider}',
                'results': [],
            }
        if provider == 'tavily':
            data = self.fetch.post_json('https://api.tavily.com/search',
                                        {'query': query, 'max_results': limit, 'search_depth': 'basic'},
                                        {'Authorization': 'Bearer ' + key})
            rows, link, snippet = data.get('results') or [], 'url', 'content'
        else:
            data = self.fetch.post_json('https://google.serper.dev/search', {'q': query, 'num': limit}, {'X-API-KEY': key})
            rows, link, snippet = data.get('organic') or [], 'link', 'snippet'
        if not isinstance(rows, list):
            raise ValueError('invalid search response')
        results = []
        for row in rows[:limit]:
            if not isinstance(row, dict) or not isinstance(row.get(link), str):
                continue
            url = compact_url(row[link].replace(key, ''))
            if url:
                title = row.get('title') if isinstance(row.get('title'), str) else ''
                text = row.get(snippet) if isinstance(row.get(snippet), str) else ''
                results.append({'title': redact_text(title.replace(key, '[redacted]'), max_len=180),
                                'snippet': redact_text(text.replace(key, '[redacted]'), max_len=600), 'url': url})
        return {'ok': True, 'provider': provider, 'status': 'ok', 'results': results}


def _append_audit_record(audit_log, lock, record):
    if audit_log is None:
        return
    path = Path(audit_log)
    with lock:
        with suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


class _ReadableHTMLParser(HTMLParser):
    _SKIP_TAGS = frozenset({'script', 'style', 'noscript', 'svg', 'head', 'iframe'})
    _BLOCK_TAGS = frozenset({
        'p', 'div', 'section', 'article', 'main', 'header', 'footer', 'li', 'tr',
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'br', 'hr', 'pre', 'blockquote', 'dt', 'dd',
    })

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append('\n')

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append('\n')

    def handle_data(self, data):
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def text(self):
        raw = unescape(''.join(self._parts))
        lines = [re.sub(r'[ \t\r\f\v]+', ' ', ln).strip() for ln in raw.splitlines()]
        compact = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1 and compact:
                    compact.append('')
            else:
                blank_run = 0
                compact.append(ln)
        return '\n'.join(compact).strip()


_PDF_WORKER_SCRIPT = r"""
import io, resource, sys
max_chars = int(sys.argv[1])
max_pages = int(sys.argv[2])
mem_limit = int(sys.argv[3])
cpu_limit = int(sys.argv[4])
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))
except (OSError, ValueError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
except (OSError, ValueError):
    pass
raw_bytes = sys.stdin.buffer.read()
extracted = None
try:
    import fitz
    doc = fitz.open(stream=raw_bytes, filetype='pdf')
    try:
        chunks = []
        total = 0
        for idx, page in enumerate(doc, 1):
            if idx > max_pages:
                break
            txt = (page.get_text('text') or '').strip()
            if txt:
                piece = f'--- Page {idx} ---\n{txt}'
                chunks.append(piece)
                total += len(piece)
                if total >= max_chars + 1024:
                    break
        extracted = '\n\n'.join(chunks).strip()
    finally:
        doc.close()
except ImportError:
    extracted = None
if extracted is None:
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        chunks = []
        total = 0
        for idx, page in enumerate(reader.pages, 1):
            if idx > max_pages:
                break
            txt = (page.extract_text() or '').strip()
            if txt:
                piece = f'--- Page {idx} ---\n{txt}'
                chunks.append(piece)
                total += len(piece)
                if total >= max_chars + 1024:
                    break
        extracted = '\n\n'.join(chunks).strip()
    except ImportError:
        sys.stderr.write('PDF extraction requires PyMuPDF (fitz) or pypdf on GPU16 host\n')
        sys.exit(2)
sys.stdout.write(extracted)
"""


def _extract_pdf_text(
    raw_bytes: bytes,
    max_chars: int,
    *,
    max_pages: int = PDF_MAX_PAGES,
    timeout: float = PDF_SUBPROCESS_TIMEOUT_SEC,
    mem_limit_bytes: int = PDF_RLIMIT_AS_BYTES,
) -> str:
    """Extract PDF text in a memory/CPU/wall-time/page-bounded isolated subprocess."""
    clean_env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'LANG': 'C.UTF-8',
        'LC_ALL': 'C.UTF-8',
        'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
    }
    cpu_limit = max(2, int(timeout))
    try:
        proc = subprocess.run(
            [
                sys.executable,
                '-c',
                _PDF_WORKER_SCRIPT,
                str(int(max_chars)),
                str(int(max_pages)),
                str(int(mem_limit_bytes)),
                str(cpu_limit),
            ],
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=float(timeout),
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f'PDF extraction timed out after {timeout:.1f}s') from None
    except OSError as exc:
        raise ValueError(f'PDF extraction subprocess failed to start: {exc}') from None
    if proc.returncode != 0:
        err = redact_text(proc.stderr.decode('utf-8', errors='replace').strip(), max_len=180)
        raise ValueError(f'PDF extraction failed (rc={proc.returncode}): {err or "malformed or oversized PDF"}')
    return proc.stdout.decode('utf-8', errors='replace').strip()


def _extract_readable_text(raw_bytes: bytes, content_type: str, final_url: str, max_chars: int) -> tuple[str, str]:
    ct_lower = (content_type or '').lower()
    is_pdf = 'application/pdf' in ct_lower or raw_bytes.startswith(b'%PDF-')
    if is_pdf:
        return _extract_pdf_text(raw_bytes, max_chars), 'pdf'
    decoded = raw_bytes.decode('utf-8', errors='replace')
    is_html = (
        'text/html' in ct_lower
        or 'application/xhtml' in ct_lower
        or (not ct_lower and bool(re.search(r'<(?i:html|body|head|!doctype)\b', decoded[:1024])))
    )
    if is_html:
        parser = _ReadableHTMLParser()
        parser.feed(decoded)
        parser.close()
        return parser.text(), 'html'
    return decoded.strip(), 'text'


class WebFetch:
    """Host-mediated read-only primary-source fetcher (web page, arXiv PDF, GitHub raw, HF card, license)."""

    def __init__(
        self,
        *,
        transport=None,
        proxy=DOWNLOAD_PROXY,
        max_bytes=DEFAULT_FETCH_MAX_BYTES,
        timeout=DEFAULT_FETCH_TIMEOUT,
        audit_log=None,
        max_calls_per_run=None,
        kaggle_read_token_file=None,
        kaggle_pool_path=None,
        kaggle_accounts_file=None,
        kaggle_main_accounts=None,
        kaggle_fetcher=None,
    ):
        self.proxy = proxy
        self.max_bytes = int(max_bytes)
        self.timeout = float(timeout)
        self.transport = transport or ProxyFetchTransport(proxy=proxy, max_bytes=max_bytes, timeout=timeout)
        self.audit_log = Path(audit_log) if audit_log is not None else None
        self.max_calls_per_run = int(max_calls_per_run) if max_calls_per_run is not None else None
        self.kaggle_read_token_file = Path(kaggle_read_token_file) if kaggle_read_token_file is not None else None
        self.kaggle_pool_path = Path(kaggle_pool_path) if kaggle_pool_path is not None else None
        self.kaggle_accounts_file = Path(kaggle_accounts_file) if kaggle_accounts_file is not None else None
        self.kaggle_main_accounts = (
            frozenset(str(x).strip().lower() for x in kaggle_main_accounts if str(x).strip())
            if kaggle_main_accounts is not None
            else None
        )
        self.kaggle_fetcher = kaggle_fetcher
        self._managed_kaggle_fetcher = None
        self._closed = False
        self._lock = threading.Lock()
        self._audit_lock = threading.Lock()
        self.calls = 0

    def close(self) -> None:
        """Close owned/attached Kaggle public fetchers and reap any in-flight subprocesses."""
        with self._lock:
            self._closed = True
            fetchers = []
            for f in (self.kaggle_fetcher, self._managed_kaggle_fetcher):
                if f is not None and f not in fetchers:
                    fetchers.append(f)
        for f in fetchers:
            close_fn = getattr(f, 'close', None)
            if callable(close_fn):
                close_fn()

    def _get_kaggle_fetcher(self):
        if self.kaggle_fetcher is not None:
            return self.kaggle_fetcher
        if self.kaggle_pool_path is None and self.kaggle_read_token_file is None:
            return None
        with self._lock:
            if self._closed:
                raise SearchTransportError('fetch_closed', 'WebFetch is closed', http_status=503)
            if self._managed_kaggle_fetcher is None:
                self._managed_kaggle_fetcher = KagglePublicFetcher(
                    token_file=self.kaggle_read_token_file,
                    pool_path=self.kaggle_pool_path or DEFAULT_KAGGLE_POOL_PATH,
                    accounts_file=self.kaggle_accounts_file,
                    main_accounts=self.kaggle_main_accounts,
                    require_pool_membership=(self.kaggle_pool_path is not None),
                    proxy=self.proxy,
                    timeout=self.timeout,
                    max_bytes=self.max_bytes,
                )
            return self._managed_kaggle_fetcher

    def fetch(self, url, *, max_chars=DEFAULT_FETCH_MAX_CHARS):
        if not isinstance(url, str) or not url.strip() or len(url) > 2048:
            raise ValueError('invalid fetch URL')
        if type(max_chars) is not int or not (MIN_FETCH_CHARS <= max_chars <= MAX_FETCH_CHARS):
            raise ValueError(f'max_chars must be an integer between {MIN_FETCH_CHARS} and {MAX_FETCH_CHARS}')
        gpu16_only()
        quota_exhausted = False
        with self._lock:
            if self.max_calls_per_run is not None and self.calls >= self.max_calls_per_run:
                quota_exhausted = True
            else:
                self.calls += 1
        if quota_exhausted:
            res = {
                'ok': False,
                'status': 'fetch_quota_exhausted',
                'error_code': 'fetch_quota_exhausted',
                'http_status': 429,
                'message': f'fetch call budget exhausted ({self.max_calls_per_run} calls/run)',
            }
            _append_audit_record(self.audit_log, self._audit_lock, {
                'timestamp': round(time.time(), 3), 'op': 'fetch', 'url': _sanitize_audit_url(url),
                'status': 429, 'error': 'fetch_quota_exhausted',
            })
            return res

        started = time.time()
        try:
            clean_url = url.strip()
            kaggle_target = parse_kaggle_public_url(clean_url)
            kres = None
            if kaggle_target is not None:
                fetcher = self._get_kaggle_fetcher()
                if fetcher is not None:
                    try:
                        kres = fetcher.fetch(clean_url, target=kaggle_target, max_chars=max_chars)
                    except KaggleCredentialUnavailable:
                        kres = None
            if kres is not None:
                text = redact_multiline_text(str(kres.get('text') or ''))
                char_truncated = bool(kres.get('truncated')) or len(text) > max_chars
                if len(text) > max_chars:
                    text = text[:max_chars]
                final_url = str(kres.get('final_url') or kaggle_target.canonical_url)
                kind = str(kres.get('extracted_kind') or kaggle_target.kind)
                out = {
                    'ok': True,
                    'url': compact_url(clean_url) or _sanitize_audit_url(clean_url),
                    'final_url': compact_url(final_url) or _sanitize_audit_url(final_url),
                    'status': int(kres.get('status', 200)),
                    'content_type': str(kres.get('content_type') or 'text/markdown; charset=utf-8'),
                    'extracted_kind': kind,
                    'bytes': int(kres.get('bytes', len(text.encode('utf-8')))),
                    'chars': len(text),
                    'truncated': char_truncated,
                    'redirects': 0,
                    'text': text,
                }
            else:
                resp = self.transport.get(clean_url)
                text, kind = _extract_readable_text(resp['body'], resp['content_type'], resp['final_url'], max_chars)
                text = redact_text(text, max_len=max_chars + 16)
                char_truncated = len(text) > max_chars
                if char_truncated:
                    text = text[:max_chars]
                out = {
                    'ok': True,
                    'url': compact_url(clean_url) or _sanitize_audit_url(clean_url),
                    'final_url': compact_url(resp['final_url']) or _sanitize_audit_url(resp['final_url']),
                    'status': resp['status'],
                    'content_type': resp['content_type'],
                    'extracted_kind': kind,
                    'bytes': resp['bytes'],
                    'chars': len(text),
                    'truncated': bool(resp['truncated'] or char_truncated),
                    'redirects': resp['redirects'],
                    'text': text,
                }
            _append_audit_record(self.audit_log, self._audit_lock, {
                'timestamp': round(time.time(), 3),
                'op': 'fetch',
                'elapsed_ms': round(1000 * (time.time() - started)),
                'url': out['url'],
                'final_url': out['final_url'],
                'status': out['status'],
                'extracted_kind': kind,
                'bytes': out['bytes'],
                'chars': out['chars'],
                'truncated': out['truncated'],
                'redirects': out['redirects'],
                'error': None,
            })
            return out
        except Exception as exc:
            _append_audit_record(self.audit_log, self._audit_lock, {
                'timestamp': round(time.time(), 3),
                'op': 'fetch',
                'elapsed_ms': round(1000 * (time.time() - started)),
                'url': _sanitize_audit_url(url),
                'status': getattr(exc, 'http_status', 403 if isinstance(exc, PermissionError) else 400),
                'error': redact_text(str(exc), max_len=240),
            })
            raise


def _load_academic_module():
    return _academic_module


class PaperSearch:
    """Thin constrained-proxy wrapper reusing integrations/gen2_ops/academic.py (arXiv + OpenAlex)."""

    def __init__(
        self,
        *,
        transport=None,
        proxy=DOWNLOAD_PROXY,
        timeout=DEFAULT_FETCH_TIMEOUT,
        audit_log=None,
        max_calls_per_run=None,
    ):
        self.transport = transport or ProxyFetchTransport(
            proxy=proxy,
            allowed_domains=PAPER_HOSTS,
            max_bytes=DEFAULT_FETCH_MAX_BYTES,
            timeout=timeout,
        )
        self.audit_log = Path(audit_log) if audit_log is not None else None
        self.max_calls_per_run = int(max_calls_per_run) if max_calls_per_run is not None else None
        self._lock = threading.Lock()
        self._audit_lock = threading.Lock()
        self.calls = 0

    def _get_text(self, url: str) -> str:
        resp = self.transport.get(
            url,
            headers={'User-Agent': 'rsi-lab-research/1.0 (mailto:research@rsi-lab.local)'},
        )
        return resp['body'].decode('utf-8', errors='replace')

    def _search_arxiv(self, mod, query: str, limit: int, sort: str, year_from):
        built = mod._build_arxiv_query(query)
        if not built:
            return []
        fetch_n = min(30, max(1, int(limit)) * (2 if year_from else 1))
        sort_by = 'submittedDate' if sort == 'date' else 'relevance'
        params = urllib.parse.urlencode({
            'search_query': built,
            'sortBy': sort_by,
            'sortOrder': 'descending',
            'max_results': fetch_n,
        })
        xml_text = self._get_text(f'{mod.ARXIV_API}?{params}')
        papers = mod._parse_arxiv_xml(xml_text)
        if year_from is not None:
            yf = int(year_from)
            papers = [p for p in papers if p.get('year') is None or p['year'] >= yf]
        return papers[:max(1, int(limit))]

    def _fetch_arxiv_by_ids(self, mod, arxiv_ids):
        clean = []
        for aid in arxiv_ids or ():
            bare = mod._bare_arxiv_id(aid)
            if bare and bare not in clean:
                clean.append(bare)
        if not clean:
            return []
        params = urllib.parse.urlencode({'id_list': ','.join(clean[:12]), 'max_results': len(clean[:12])})
        return mod._parse_arxiv_xml(self._get_text(f'{mod.ARXIV_API}?{params}'))

    def _search_openalex(self, mod, query: str, limit: int, sort: str, year_from):
        q = (query or '').strip()
        if not q:
            return []
        params = {
            'search': q,
            'per-page': min(25, max(1, int(limit))),
            'select': mod._OPENALEX_SELECT,
        }
        if year_from is not None:
            params['filter'] = f'from_publication_date:{int(year_from)}-01-01'
        if sort == 'date':
            params['sort'] = 'publication_date:desc'
        elif sort == 'citations':
            params['sort'] = 'cited_by_count:desc'
        data = json.loads(self._get_text(f'{mod.OPENALEX_API}?{urllib.parse.urlencode(params)}'))
        papers = []
        for work in data.get('results') or ():
            parsed = mod._parse_openalex_work(work)
            if parsed:
                papers.append(parsed)
        return papers[:max(1, int(limit))]

    def _resolve_openalex_anchor(self, mod, paper_ref: str):
        ref = (paper_ref or '').strip()
        if not ref:
            return None
        if re.fullmatch(r'W\d+', ref, re.I):
            data = json.loads(self._get_text(f'{mod.OPENALEX_API}/{ref.upper()}?select={mod._OPENALEX_SELECT}'))
            return mod._parse_openalex_work(data)
        bare_arxiv = mod._bare_arxiv_id(ref)
        if bare_arxiv:
            params = urllib.parse.urlencode({
                'filter': f'doi:https://doi.org/10.48550/arxiv.{bare_arxiv}',
                'per-page': 1,
                'select': mod._OPENALEX_SELECT,
            })
            data = json.loads(self._get_text(f'{mod.OPENALEX_API}?{params}'))
            rows = data.get('results') or ()
            if rows:
                return mod._parse_openalex_work(rows[0])
            ax_hits = self._fetch_arxiv_by_ids(mod, [bare_arxiv])
            if ax_hits:
                oa_hits = self._search_openalex(mod, ax_hits[0]['title'], 1, 'relevance', None)
                if oa_hits:
                    return oa_hits[0]
            return None
        doi_m = re.search(r'(10\.\d{4,9}/[^\s]+)', ref)
        if doi_m:
            params = urllib.parse.urlencode({
                'filter': f'doi:https://doi.org/{doi_m.group(1)}',
                'per-page': 1,
                'select': mod._OPENALEX_SELECT,
            })
            data = json.loads(self._get_text(f'{mod.OPENALEX_API}?{params}'))
            rows = data.get('results') or ()
            if rows:
                return mod._parse_openalex_work(rows[0])
        hits = self._search_openalex(mod, ref, 1, 'relevance', None)
        return hits[0] if hits else None

    def _forward_citations(self, mod, paper_ref: str, limit: int, year_from):
        anchor = self._resolve_openalex_anchor(mod, paper_ref)
        if not anchor or not anchor.get('openalex_id'):
            return {'anchor': anchor, 'citations': [], 'warning': f'Anchor work not found in OpenAlex: {paper_ref}'}
        flt = f"cites:{anchor['openalex_id']}"
        if year_from is not None:
            flt += f',from_publication_date:{int(year_from)}-01-01'
        params = urllib.parse.urlencode({
            'filter': flt,
            'sort': 'publication_date:desc',
            'per-page': min(25, max(1, int(limit))),
            'select': mod._OPENALEX_SELECT,
        })
        data = json.loads(self._get_text(f'{mod.OPENALEX_API}?{params}'))
        citing = []
        for work in data.get('results') or ():
            parsed = mod._parse_openalex_work(work)
            if parsed:
                parsed['sources'] = ['openalex_citation']
                parsed['cited_anchor'] = anchor.get('arxiv_id') or anchor.get('openalex_id') or anchor.get('title')
                citing.append(parsed)
        return {'anchor': anchor, 'citations': citing[:max(1, int(limit))]}

    def search(self, *, query='', citations_of=None, limit=8, sort='relevance', year_from=None):
        q = (query or '').strip() if isinstance(query, str) else ''
        cite_ref = (citations_of or '').strip() if isinstance(citations_of, str) else ''
        if not q and not cite_ref:
            raise ValueError('paper search requires --query and/or --citations-of')
        if len(q) > 1200 or len(cite_ref) > 300:
            raise ValueError('paper query or citations_of is too long')
        if type(limit) is not int or not (1 <= limit <= 20):
            raise ValueError('paper limit must be an integer between 1 and 20')
        if sort not in ('relevance', 'date', 'citations'):
            raise ValueError("paper sort must be 'relevance', 'date', or 'citations'")
        gpu16_only()
        quota_exhausted = False
        with self._lock:
            if self.max_calls_per_run is not None and self.calls >= self.max_calls_per_run:
                quota_exhausted = True
            else:
                self.calls += 1
        if quota_exhausted:
            res = {
                'ok': False,
                'status': 'paper_quota_exhausted',
                'error_code': 'paper_quota_exhausted',
                'http_status': 429,
                'message': f'paper search call budget exhausted ({self.max_calls_per_run} calls/run)',
                'papers': [],
            }
            _append_audit_record(self.audit_log, self._audit_lock, {
                'timestamp': round(time.time(), 3), 'op': 'paper', 'query': q[:200],
                'citations_of': cite_ref[:120], 'status': 429, 'error': 'paper_quota_exhausted',
            })
            return res

        started = time.time()
        mod = _load_academic_module()
        tasks = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            if cite_ref:
                tasks.append(('citations', pool.submit(self._forward_citations, mod, cite_ref, limit, year_from)))
            if q:
                ax_sort = 'date' if sort == 'date' else 'relevance'
                tasks.append(('arxiv', pool.submit(self._search_arxiv, mod, q, limit, ax_sort, year_from)))
                tasks.append(('openalex', pool.submit(self._search_openalex, mod, q, limit, sort, year_from)))
            collected = []
            warnings = []
            anchor = None
            succeeded = 0
            for label, fut in tasks:
                try:
                    res = fut.result()
                    succeeded += 1
                    if label == 'citations':
                        anchor = res.get('anchor')
                        if res.get('warning'):
                            warnings.append(res['warning'])
                        collected.extend(res.get('citations') or ())
                    else:
                        collected.extend(res or ())
                except Exception as exc:
                    warnings.append(f'{label}: {type(exc).__name__}: {redact_text(str(exc), max_len=120)}')

        if succeeded == 0 and warnings:
            _append_audit_record(self.audit_log, self._audit_lock, {
                'timestamp': round(time.time(), 3),
                'op': 'paper',
                'elapsed_ms': round(1000 * (time.time() - started)),
                'query': q[:200],
                'citations_of': cite_ref[:120],
                'status': 502,
                'count': 0,
                'error': '; '.join(warnings)[:240],
            })
            raise SearchTransportError(
                'paper_upstream_error',
                'all scholarly sources failed: ' + '; '.join(warnings),
                http_status=502,
            )

        papers = mod.dedupe_papers(collected)
        if sort == 'date':
            papers.sort(key=lambda p: (p.get('published') or '', p.get('cited_by_count') or 0), reverse=True)
        elif sort == 'citations':
            papers.sort(key=lambda p: (p.get('cited_by_count') or 0, p.get('published') or ''), reverse=True)
        papers = papers[:limit]
        header = ''
        if anchor:
            header = f"Anchor: {anchor.get('title')} ({anchor.get('published')}, cites={anchor.get('cited_by_count')}, {anchor.get('url')})\n\n"
        out = {
            'ok': True,
            'status': 'ok',
            'query': q,
            'citations_of': cite_ref or None,
            'count': len(papers),
            'anchor': anchor,
            'papers': papers,
            'text': redact_text(header + mod.format_papers_markdown(papers), max_len=24000),
            'warnings': warnings,
        }
        _append_audit_record(self.audit_log, self._audit_lock, {
            'timestamp': round(time.time(), 3),
            'op': 'paper',
            'elapsed_ms': round(1000 * (time.time() - started)),
            'query': q[:200],
            'citations_of': cite_ref[:120],
            'status': 200,
            'count': len(papers),
            'warnings': warnings,
            'error': None,
        })
        return out
