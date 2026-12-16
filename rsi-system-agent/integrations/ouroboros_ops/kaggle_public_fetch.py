"""Host-side read-only Kaggle public resource fetcher (notebooks, code lists, dataset cards)."""
from __future__ import annotations
import json, os, posixpath, re, socket, ssl
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener
from . import help_protocol as _hp
from .control_plane import gpu16_only
from .help_bridge import redact_text
from .proxy_guard import DEFAULT_FETCH_MAX_BYTES, DOWNLOAD_PROXY, KAGGLE_API_HOST, KAGGLE_FORBIDDEN_FIRST_SEGMENTS, KAGGLE_FORBIDDEN_SUBSEGMENTS, SearchTransportError, check_kaggle_forbidden_url, enforce_proxy, is_kaggle_host, validate_public_fetch_url
KAGGLE_HOSTS, KAGGLE_API_BASE = frozenset({'kaggle.com', 'www.kaggle.com'}), f'https://{KAGGLE_API_HOST}'
FORBIDDEN_FIRST_SEGMENTS, FORBIDDEN_SUBSEGMENTS = KAGGLE_FORBIDDEN_FIRST_SEGMENTS, KAGGLE_FORBIDDEN_SUBSEGMENTS
NOTEBOOK_ALLOWED_TABS, ALLOWED_KERNEL_SORTS, DEFAULT_KERNEL_SORT = frozenset({'code', 'notebook', 'comments'}), frozenset({'dateRun', 'voteCount', 'scoreDescending', 'hotness'}), 'dateRun'
MAX_SEARCH_LEN, MAX_DATASET_FILES, MAX_DATASET_LIST_PAGES, MAX_NOTEBOOK_SOURCE_BYTES, DEFAULT_KAGGLE_FETCH_TIMEOUT = 120, 50, 5, DEFAULT_FETCH_MAX_BYTES, 25.0
DEFAULT_KAGGLE_POOL_PATH, LOCKED_MAIN_ACCOUNT = Path.home() / '.config/kaggle-pool/pool.json', 'zhitaoz'
_SORT_MAP = {'dateRun': 'DATE_RUN', 'voteCount': 'VOTE_COUNT', 'scoreDescending': 'SCORE_DESCENDING', 'hotness': 'HOTNESS'}
_ALLOWED_RPC = frozenset({'/v1/kernels.KernelsApiService/GetKernel', '/v1/kernels.KernelsApiService/ListKernels', '/v1/datasets.DatasetApiService/GetDataset', '/v1/datasets.DatasetApiService/ListDatasets', '/v1/datasets.DatasetApiService/ListDatasetFiles', '/v1/models.ModelApiService/GetModel', '/v1/models.ModelApiService/ListModelInstanceVersionFiles'})
_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_B64_RE = re.compile(r'!\[[^\]]*\]\(\s*data:image/[^)]+\)|<img\b[^>]*data:image/[^>]*>|data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{32,}', re.I)
_is_pub = lambda o: isinstance(o, dict) and ((o['isPrivate'] if 'isPrivate' in o else o.get('is_private')) is False)
_has_priv = lambda o: isinstance(o, dict) and ('isPrivate' in o or 'is_private' in o)
_g = lambda o, *ks, d='': next((o[k] for k in ks if o.get(k) not in (None, '')), d)
KaggleCredentialUnavailable = type('KaggleCredentialUnavailable', (RuntimeError,), {})
@dataclass(frozen=True)
class KagglePublicTarget:
    kind: str
    canonical_url: str
    owner: str = ''
    slug: str = ''
    competition: str = ''
    sort_by: str = DEFAULT_KERNEL_SORT
    search: str = ''
    ref = property(lambda s: f'{s.owner}/{s.slug}' if (s.owner and s.slug) else s.competition)
class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise PermissionError(f'kaggle_redirect_forbidden: HTTP {code}')
def parse_kaggle_public_url(url):
    if not isinstance(url, str) or not (raw := url.strip()) or len(url) > 2048:
        return None
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in raw):
        raise ValueError('fetch URL contains whitespace or control characters')
    p = urlsplit(raw)
    if not is_kaggle_host(host := (p.hostname or '').strip().casefold().rstrip('.')):
        return None
    if p.username is not None or p.password is not None or getattr(p, 'port', None) not in (None, 443):
        raise PermissionError('kaggle_url_forbidden')
    check_kaggle_forbidden_url(p, allow_kaggle_api=False)
    segs = [s for s in posixpath.normpath('/' + unquote(p.path or '/').lstrip('/')).split('/') if s and s != '.']
    if host not in KAGGLE_HOSTS or len(segs) < 3 or not _SLUG_RE.fullmatch(segs[1]):
        return None
    f = segs[0].lower()
    if f in ('competitions', 'c') and len(segs) == 3 and segs[2].lower() == 'code':
        qs = parse_qs(p.query, keep_blank_values=False)
        sb, srch = (qs.get('sort') or qs.get('sortBy') or [DEFAULT_KERNEL_SORT])[0].strip() or DEFAULT_KERNEL_SORT, (qs.get('search') or [''])[0].strip()
        if sb not in ALLOWED_KERNEL_SORTS or len(srch) > MAX_SEARCH_LEN:
            raise ValueError('invalid Kaggle sort or search query')
        return KagglePublicTarget('kaggle_competition_kernels', f'https://www.kaggle.com/competitions/{segs[1]}/code', competition=segs[1], sort_by=sb, search=srch)
    if f in ('code', 'kernels') and _SLUG_RE.fullmatch(segs[2]) and (len(segs) == 3 or (len(segs) == 4 and segs[3].lower() in NOTEBOOK_ALLOWED_TABS)):
        return KagglePublicTarget('kaggle_notebook', f'https://www.kaggle.com/code/{segs[1]}/{segs[2]}', owner=segs[1], slug=segs[2])
    if f == 'datasets' and len(segs) == 3 and _SLUG_RE.fullmatch(segs[2]):
        return KagglePublicTarget('kaggle_dataset', f'https://www.kaggle.com/datasets/{segs[1]}/{segs[2]}', owner=segs[1], slug=segs[2])
    return None
_entry_ids = lambda e: {str(e[k]).strip().lower() for k in ('name', 'owner', 'username', 'account') if isinstance(e.get(k), str) and e[k].strip()}
_entry_is_enabled = lambda e: e.get('enabled', True) is True
_path_main = lambda p, mn: (p.name.lower() == 'kaggle.json' and '.kaggle' in [x.lower() for x in p.parts]) or any(m in p.name.lower() for m in mn if m)
_entry_is_main_account = lambda e, *, main_names=None, main_token_paths=None: str(e.get('role') or '').lower() == 'main' or bool(_entry_ids(e) & (ns := main_names or {LOCKED_MAIN_ACCOUNT})) or (isinstance(r := e.get('token_file'), str) and bool(r.strip()) and (_path_main(Path(r.strip()).expanduser(), ns) or (bool(main_token_paths) and Path(r.strip()).expanduser().resolve() in main_token_paths)))
def _accounts_main_info(accounts_file, main_accounts):
    mn, mps = {LOCKED_MAIN_ACCOUNT} | {str(x).strip().lower() for x in (main_accounts or ()) if x}, set()
    for e in (_load_private_pool_entries(accounts_file) or ()) if accounts_file else ():
        if _entry_is_main_account(e, main_names=mn):
            mn |= _entry_ids(e)
            with suppress(OSError):
                isinstance(r := e.get('token_file'), str) and r.strip() and mps.add(Path(r.strip()).expanduser().resolve())
    return mn, mps
def _load_private_pool_entries(path):
    try:
        p = Path(path).expanduser()
        if not path or p.is_symlink() or not p.is_file() or (st := p.stat()).st_uid != os.getuid() or (st.st_mode & 0o077):
            return None
        accts = (json.loads(p.read_text('utf-8')) or {}).get('accounts')
        rows = [r for r in accts if isinstance(r, dict)] if isinstance(accts, list) else ([{**v, 'name': v.get('name', str(k))} for k, v in accts.items() if isinstance(v, dict)] if isinstance(accts, dict) else [])
        return sorted(rows, key=lambda r: r.get('priority', 999999) if isinstance(r.get('priority'), int) else 999999)
    except (OSError, ValueError, TypeError):
        return None
def _read_token(tf, mn, mps=()):
    if _path_main(tf, mn) or _path_main(tf.resolve(), mn) or tf.resolve() in mps:
        raise PermissionError('kaggle_main_account_forbidden')
    if tf.is_symlink() or not tf.is_absolute() or not tf.is_file() or (st := tf.stat()).st_uid != os.getuid() or (st.st_mode & 0o077):
        raise PermissionError('kaggle_token_file_unavailable')
    if not (tok := tf.read_text('utf-8').strip()) or not tok.isascii() or any(c.isspace() for c in tok):
        raise PermissionError('kaggle_token_file_invalid')
    return tok
def validate_and_load_read_token(token_file, *, pool_path=DEFAULT_KAGGLE_POOL_PATH, accounts_file=None, main_accounts=None, require_pool_membership=False):
    (mn, mps), tf = _accounts_main_info(accounts_file, main_accounts), Path(str(token_file or '')).expanduser()
    tok = _read_token(tf, mn, mps)
    if (entries := _load_private_pool_entries(pool_path)) is not None:
        m = [e for e in entries if isinstance(r := e.get('token_file'), str) and Path(r.strip()).expanduser().resolve() == tf.resolve()]
        if any(_entry_is_main_account(e, main_names=mn, main_token_paths=mps) for e in m):
            raise PermissionError('kaggle_main_account_forbidden')
        if (m and not any(_entry_is_enabled(e) for e in m)) or (require_pool_membership and not m):
            raise PermissionError('kaggle_account_disabled_or_forbidden')
    elif require_pool_membership:
        raise PermissionError('kaggle_pool_unavailable')
    return tok
def resolve_dynamic_read_credential(*, pool_path=DEFAULT_KAGGLE_POOL_PATH, token_file=None, accounts_file=None, main_accounts=None, require_pool_membership=False):
    (mn, mps), entries = _accounts_main_info(accounts_file, main_accounts), (_load_private_pool_entries(pool_path) or [])
    owners = set(mn) | {i for e in entries for i in _entry_ids(e)}
    if token_file is not None:
        try:
            return validate_and_load_read_token(token_file, pool_path=pool_path, accounts_file=accounts_file, main_accounts=main_accounts, require_pool_membership=require_pool_membership), owners
        except PermissionError as e:
            if 'main_account' not in str(e):
                raise KaggleCredentialUnavailable(str(e)) from None
            raise
    for e in entries:
        if _entry_is_enabled(e) and not _entry_is_main_account(e, main_names=mn, main_token_paths=mps) and isinstance(r := e.get('token_file'), str) and r.strip():
            with suppress(OSError, PermissionError):
                return _read_token(Path(r.strip()).expanduser(), mn, mps), owners | _entry_ids(e)
    raise KaggleCredentialUnavailable('kaggle_no_enabled_pool_credential')
def resolve_kaggle_read_token_file(pool_path=DEFAULT_KAGGLE_POOL_PATH, *, accounts_file=None, main_accounts=None):
    mn, mps = _accounts_main_info(accounts_file, main_accounts)
    for e in _load_private_pool_entries(pool_path) or ():
        if _entry_is_enabled(e) and not _entry_is_main_account(e, main_names=mn, main_token_paths=mps) and isinstance(r := e.get('token_file'), str) and r.strip():
            with suppress(OSError, PermissionError):
                return _read_token(tf := Path(r.strip()).expanduser(), mn, mps) and tf
    return None
def redact_multiline_text(text, *, token=None):
    s = str(text or '').replace(token, '[REDACTED]') if token else str(text or '')
    for pat, repl in _hp._CREDENTIAL_PATTERNS:
        s = pat.sub(repl, s)
    return re.sub(r'\[REDACTED\]\]+', '[REDACTED]', s).strip()
strip_base64_images = lambda text: _B64_RE.sub('[base64 image omitted]', text or '')
extract_script_text = lambda raw, meta, owner, slug: f'# Kaggle Notebook: {meta.get("title") or f"{owner}/{slug}"}\nRef: {owner}/{slug}\n\n```{str(meta.get("language") or "python").lower()}\n{strip_base64_images(raw).strip()}\n```'
def extract_notebook_text(raw, meta, owner, slug):
    try:
        nb = json.loads(raw)
    except ValueError:
        return extract_script_text(raw, meta, owner, slug)
    parts, lang = [f'# Kaggle Notebook: {meta.get("title") or f"{owner}/{slug}"}\nRef: {owner}/{slug}'], str(meta.get('language') or 'python').lower()
    for i, c in enumerate(nb.get('cells') if isinstance(nb, dict) and isinstance(nb.get('cells'), list) else (), 1):
        if isinstance(c, dict) and (ct := str(c.get('cell_type') or '').lower()) in ('markdown', 'code') and (body := strip_base64_images(''.join(str(x) for x in c.get('source', '')) if isinstance(c.get('source'), list) else str(c.get('source') or '')).strip()):
            parts.append(f'## [Cell {i} - {ct}]\n' + (f'```{lang}\n{body}\n```' if ct == 'code' else body))
    return '\n\n'.join(parts).strip()
format_competition_kernels_text = lambda comp, sort_by, search, items: '\n'.join([f'# Kaggle Competition Public Code: {comp}', f'Sort: {sort_by} | Count: {len(items)}', '', *(f'{i}. {it.get("title") or it["ref"]} ({it["ref"]}) https://www.kaggle.com/code/{it["ref"]}' for i, it in enumerate(items, 1) if it.get('ref'))]).strip()
format_dataset_card_text = lambda meta, files: '\n'.join([f'# Kaggle Dataset: {meta.get("title") or meta.get("ref", "")}', f'Ref: {meta.get("ref", "")}', *(f'{l}: {meta[k]}' for l, k in (('Owner', 'owner_name'), ('License', 'license_name'), ('Bytes', 'total_bytes')) if meta.get(k) not in (None, '')), *(['', strip_base64_images(str(meta['description'])).strip()] if meta.get('description') else []), *(['', f'## Files ({len(files)})', *(f'- {f.get("name") or "(unnamed)"}' for f in files[:MAX_DATASET_FILES])] if files else [])]).strip()
class KagglePublicFetcher:
    def __init__(self, *, token_file=None, proxy=DOWNLOAD_PROXY, timeout=DEFAULT_KAGGLE_FETCH_TIMEOUT, max_bytes=DEFAULT_FETCH_MAX_BYTES, pool_path=DEFAULT_KAGGLE_POOL_PATH, accounts_file=None, main_accounts=None, require_pool_membership=False, _test_api_base=None, _resolve=socket.getaddrinfo, _denied=None, **kw):
        self.token_file, self.proxy, self.timeout, self.max_bytes = (Path(token_file) if token_file else None), enforce_proxy(proxy), float(timeout), int(max_bytes)
        self.pool_path, self.accounts_file, self.main_accounts, self.require_pool_membership = Path(pool_path), (Path(accounts_file) if accounts_file else None), frozenset(str(x).strip().lower() for x in (main_accounts or ()) if x), bool(require_pool_membership)
        self._test_api_base, self._resolve, self._denied, self._closed = _test_api_base, _resolve, _denied, False
    def close(self):
        self._closed = True
    def _post(self, path, payload, *, tok='', auth=False, timeout=None, max_bytes=None):
        if self._closed or path not in _ALLOWED_RPC:
            raise PermissionError('disallowed_or_closed')
        base, mb, ts = (self._test_api_base or KAGGLE_API_BASE), int(max_bytes or self.max_bytes), float(timeout or self.timeout)
        ctx = ssl.create_default_context()
        ctx.options |= getattr(ssl, 'OP_IGNORE_UNEXPECTED_EOF', 0)
        opener = build_opener(_NoRedirect(), HTTPSHandler(context=ctx), ProxyHandler({'http': self.proxy, 'https': self.proxy} if self._test_api_base is None else {}))
        hdrs = {'Content-Type': 'application/json', 'Accept': 'application/json', 'User-Agent': 'kaggle-api/v1.7.0', **({'Authorization': f'Bearer {tok}'} if auth and tok else {})}
        try:
            with opener.open(Request(base.rstrip('/') + path, data=json.dumps(payload, allow_nan=False).encode(), headers=hdrs, method='POST'), timeout=ts) as r:
                if len(raw := r.read(mb + 1)) > mb:
                    raise SearchTransportError('kaggle_response_too_large', 'too large', http_status=413)
                return json.loads(raw.decode('utf-8')), len(raw)
        except (PermissionError, SearchTransportError):
            raise
        except HTTPError as e:
            if int(e.code) in (401, 403):
                raise PermissionError(f'kaggle_private_resource_forbidden: HTTP {e.code}') from None
            raise SearchTransportError('kaggle_not_found' if e.code == 404 else 'kaggle_transport_error', f'HTTP {e.code}', http_status=int(e.code)) from None
        except (TimeoutError, URLError, OSError, ValueError) as e:
            is_to = isinstance(e, (TimeoutError, socket.timeout)) or isinstance(getattr(e, 'reason', None), (TimeoutError, socket.timeout)) or 'timed out' in str(e).lower()
            raise SearchTransportError('kaggle_fetch_timeout' if is_to else 'kaggle_transport_error', redact_text(str(e).replace(tok, '[REDACTED]') if tok else str(e), max_len=200), http_status=504 if is_to else 502) from None
    def _post_fb(self, path, payload, *, tok, timeout, max_bytes):
        try:
            return self._post(path, payload, tok=tok, auth=False, timeout=timeout, max_bytes=max_bytes)
        except PermissionError:
            if tok:
                return self._post(path, payload, tok=tok, auth=True, timeout=timeout, max_bytes=max_bytes)
            raise
    def asset_version(self, ref, *, timeout):
        gpu16_only()
        ow, sl, *var, ver = ref.split('/')
        flds = {'ownerSlug': ow}
        if var:
            meta, _ = self._post('/v1/models.ModelApiService/GetModel', {**flds, 'modelSlug': sl}, timeout=timeout)
            vs = [v for v in meta.get('instances', ()) if v.get('slug') == var[1] and v.get('framework', '').lower() == 'model_framework_' + var[0].lower()]
            if len(vs) != 1 or vs[0].get('isPrivate') or vs[0].get('gated'):
                raise PermissionError('kaggle_permission_error')
            flds.update(modelSlug=sl, framework=vs[0]['framework'], instanceSlug=var[1], versionNumber=int(ver))
            ep, fk, lic, lv = '/v1/models.ModelApiService/ListModelInstanceVersionFiles', 'files', vs[0].get('licenseName'), vs[0].get('versionNumber')
        else:
            meta, _ = self._post('/v1/datasets.DatasetApiService/GetDataset', {**flds, 'datasetSlug': sl}, timeout=timeout)
            flds.update(datasetSlug=sl, datasetVersionNumber=int(ver))
            ep, fk, lic, lv = '/v1/datasets.DatasetApiService/ListDatasetFiles', 'datasetFiles', meta.get('licenseName'), meta.get('currentVersionNumber')
        if meta.get('ref', '').lower() != f'{ow}/{sl}'.lower() or meta.get('isPrivate') or meta.get('gated'):
            raise PermissionError('kaggle_permission_error')
        pg, _ = self._post(ep, {**flds, 'pageSize': 100}, timeout=timeout)
        return {'ok': True, 'files': pg.get(fk) or [], 'license': lic, 'license_version': lv, 'ref': ref, 'description': meta.get('description', '')}
    def fetch(self, url, *, target=None, max_chars=12000, timeout=None, max_bytes=None):
        gpu16_only()
        if (pt := target if target is not None else parse_kaggle_public_url(url)) is None:
            raise ValueError('URL is not a supported Kaggle public fetch target')
        et, emb = float(self.timeout if timeout is None else timeout), int(self.max_bytes if max_bytes is None else max_bytes)
        tok, loc_owners = resolve_dynamic_read_credential(pool_path=self.pool_path, token_file=self.token_file, accounts_file=self.accounts_file, main_accounts=self.main_accounts, require_pool_membership=self.require_pool_membership)
        if self._test_api_base is None:
            validate_public_fetch_url(f'{KAGGLE_API_BASE}/v1/kernels.KernelsApiService/GetKernel', allowed_domains=(KAGGLE_API_HOST,), denied=self._denied, resolve=self._resolve, allow_kaggle_api=True)
        if pt.kind == 'kaggle_notebook':
            data, rb = self._post_fb('/v1/kernels.KernelsApiService/GetKernel', {'userName': pt.owner, 'kernelSlug': pt.slug}, tok=tok, timeout=et, max_bytes=emb)
            meta, blob = data.get('metadata'), (data.get('blob') if isinstance(data.get('blob'), dict) else {})
            if not _is_pub(meta) or str(meta.get('ref') or '').lower() != pt.ref.lower() or not isinstance(src := blob.get('source'), str):
                raise PermissionError('kaggle_private_resource_forbidden')
            ext_txt = extract_notebook_text(src, meta, pt.owner, pt.slug) if str(meta.get('kernelType') or '').lower() == 'notebook' else extract_script_text(src, meta, pt.owner, pt.slug)
        elif pt.kind == 'kaggle_competition_kernels':
            data, rb = self._post('/v1/kernels.KernelsApiService/ListKernels', {'competition': pt.competition, 'group': 'EVERYONE', 'sortBy': _SORT_MAP.get(pt.sort_by, 'DATE_RUN'), 'pageSize': 25, **({'search': pt.search} if pt.search else {})}, tok=tok, auth=True, timeout=et, max_bytes=emb)
            rows = [r for r in (data.get('kernels') or []) if isinstance(r, dict) and '/' in str(r.get('ref') or '') and _is_pub(r) and str(r.get('ref')).split('/', 1)[0].lower() not in loc_owners]
            ext_txt = format_competition_kernels_text(pt.competition, pt.sort_by, pt.search, rows)
        else:
            dr, _ = self._post_fb('/v1/datasets.DatasetApiService/GetDataset', {'ownerSlug': pt.owner, 'datasetSlug': pt.slug}, tok=tok, timeout=et, max_bytes=emb)
            if str(dr.get('ref') or '').lower() != pt.ref.lower() or not _is_pub(dr):
                raise PermissionError('kaggle_private_resource_forbidden')
            fr, rb = self._post_fb('/v1/datasets.DatasetApiService/ListDatasetFiles', {'ownerSlug': pt.owner, 'datasetSlug': pt.slug, 'pageSize': MAX_DATASET_FILES}, tok=tok, timeout=et, max_bytes=emb)
            ext_txt = format_dataset_card_text({**dr, 'owner_name': _g(dr, 'ownerName', 'owner_name', d=pt.owner), 'license_name': _g(dr, 'licenseName', 'license_name'), 'total_bytes': _g(dr, 'totalBytes', 'total_bytes', d=None)}, [{'name': _g(f, 'name', 'ref'), 'total_bytes': _g(f, 'totalBytes', 'total_bytes', d=None)} for f in (fr.get('datasetFiles') or fr.get('files') or [])[:MAX_DATASET_FILES] if isinstance(f, dict)])
        red = redact_multiline_text(ext_txt, token=tok)
        return {'ok': True, 'url': pt.canonical_url, 'final_url': pt.canonical_url, 'status': 200, 'content_type': 'text/markdown; charset=utf-8', 'extracted_kind': pt.kind, 'bytes': rb, 'chars': len(red[:max_chars]), 'truncated': len(red) > max_chars, 'redirects': 0, 'text': red[:max_chars]}
