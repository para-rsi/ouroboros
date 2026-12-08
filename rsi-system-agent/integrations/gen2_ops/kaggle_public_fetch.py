"""Host-side read-only Kaggle public resource fetcher (notebooks, competition code lists, dataset cards).

Runs the Kaggle SDK inside a short-lived isolated subprocess with a non-main test-pool token
and GPU16's explicit 17891 proxy, enforcing fail-closed public-only gates and token redaction.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import parse_qs, unquote, urlsplit

from .control_plane import gpu16_only
from .help_bridge import redact_text
from .proxy_guard import DIRECT, DOWNLOAD_PROXY, SearchTransportError, enforce_proxy

KAGGLE_HOSTS = frozenset({'kaggle.com', 'www.kaggle.com'})
FORBIDDEN_FIRST_SEGMENTS = frozenset({
    'submissions', 'account', 'settings', 'me', 'notifications', 'messages', 'api',
})
FORBIDDEN_SUBSEGMENTS = frozenset({'submissions', 'settings', 'edit', 'collaborators', 'delete'})
NOTEBOOK_ALLOWED_TABS = frozenset({'code', 'notebook', 'comments'})
ALLOWED_KERNEL_SORTS = frozenset({'dateRun', 'voteCount', 'scoreDescending', 'hotness'})
DEFAULT_KERNEL_SORT = 'dateRun'
MAX_SEARCH_LEN = 120
MAX_DATASET_FILES = 50
MAX_NOTEBOOK_SOURCE_BYTES = 8 * 1024 * 1024
DEFAULT_KAGGLE_FETCH_TIMEOUT = 45.0
DEFAULT_KAGGLE_POOL_PATH = Path.home() / '.config' / 'kaggle-pool' / 'pool.json'
DEFAULT_REPO_VENV_PYTHON = Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python')
LOCKED_MAIN_ACCOUNT = 'zhitaoz'


def _resolve_kaggle_python(python_exe: str | Path | None = None) -> str:
    """Return a Python interpreter that can import `kaggle` (preferring sys.executable, then repo .venv)."""
    if python_exe is not None:
        return str(python_exe)
    if importlib.util.find_spec('kaggle') is not None:
        return sys.executable
    candidates = (
        Path(__file__).resolve().parents[2] / '.venv' / 'bin' / 'python',
        DEFAULT_REPO_VENV_PYTHON,
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return sys.executable

_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_DATA_IMAGE_URI_RE = re.compile(
    r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{32,}',
    re.IGNORECASE,
)
_MD_DATA_IMAGE_RE = re.compile(
    r'!\[[^\]]*\]\(\s*data:image/[a-zA-Z0-9.+-]+;base64,[^)]+\)',
    re.IGNORECASE,
)
_HTML_IMG_DATA_RE = re.compile(
    r'<img\b[^>]*\bsrc\s*=\s*["\']\s*data:image/[a-zA-Z0-9.+-]+;base64,[^"\']+["\'][^>]*>',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KagglePublicTarget:
    kind: str  # 'kaggle_notebook' | 'kaggle_competition_kernels' | 'kaggle_dataset'
    canonical_url: str
    owner: str = ''
    slug: str = ''
    competition: str = ''
    sort_by: str = DEFAULT_KERNEL_SORT
    search: str = ''

    @property
    def ref(self) -> str:
        return f'{self.owner}/{self.slug}' if (self.owner and self.slug) else self.competition


def _has_path_traversal(raw_path: str) -> bool:
    if '\\' in raw_path or '\x00' in raw_path:
        return True
    decoded_once = unquote(raw_path)
    decoded_twice = unquote(decoded_once)
    for variant in (raw_path, decoded_once, decoded_twice):
        if '\\' in variant or '\x00' in variant:
            return True
        if any(seg == '..' for seg in variant.split('/')):
            return True
    return False


def _validate_slug(value: str, label: str) -> str:
    if not _SLUG_RE.fullmatch(value):
        raise ValueError(f'invalid Kaggle {label}: {value!r}')
    return value


def parse_kaggle_public_url(url: str) -> KagglePublicTarget | None:
    """Classify a Kaggle URL into one of the 3 read-only public targets, reject forbidden paths, or return None."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        return None
    raw = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw):
        raise ValueError('fetch URL contains whitespace or control characters')
    parsed = urlsplit(raw)
    hostname = (parsed.hostname or '').strip().casefold().rstrip('.')
    if hostname not in KAGGLE_HOSTS:
        return None

    scheme = (parsed.scheme or '').lower()
    if scheme != 'https':
        raise PermissionError('kaggle_https_required: only https://kaggle.com URLs are allowed')
    if parsed.username is not None or parsed.password is not None:
        raise PermissionError('kaggle_userinfo_forbidden: embedded URL credentials are forbidden')
    try:
        port = parsed.port
    except ValueError:
        raise PermissionError('kaggle_nonstandard_port_forbidden: invalid port in Kaggle URL') from None
    if port not in (None, 443):
        raise PermissionError(f'kaggle_nonstandard_port_forbidden: port {port} is forbidden')

    raw_path = parsed.path or '/'
    if _has_path_traversal(raw_path):
        raise PermissionError('kaggle_path_traversal_forbidden: path traversal in Kaggle URL is forbidden')

    segments = [unquote(seg) for seg in raw_path.split('/') if seg]
    if not segments:
        return None

    first = segments[0].lower()
    if first in FORBIDDEN_FIRST_SEGMENTS:
        raise PermissionError(f'kaggle_private_path_forbidden: Kaggle path /{first} is forbidden')

    # Competition routes: /competitions/<comp>/... or /c/<comp>/...
    if first in ('competitions', 'c'):
        if len(segments) >= 3 and segments[2].lower() in FORBIDDEN_SUBSEGMENTS:
            raise PermissionError(
                f'kaggle_private_path_forbidden: Kaggle competition path /{segments[2].lower()} is forbidden'
            )
        if len(segments) == 3 and segments[2].lower() == 'code':
            comp = _validate_slug(segments[1], 'competition')
            qs = parse_qs(parsed.query, keep_blank_values=False)
            raw_sort = (qs.get('sort') or qs.get('sortBy') or [DEFAULT_KERNEL_SORT])[0].strip()
            if not raw_sort:
                raw_sort = DEFAULT_KERNEL_SORT
            if raw_sort not in ALLOWED_KERNEL_SORTS:
                raise ValueError(
                    f'invalid Kaggle sort parameter {raw_sort!r}; allowed: {sorted(ALLOWED_KERNEL_SORTS)}'
                )
            raw_search = (qs.get('search') or [''])[0].strip()
            if len(raw_search) > MAX_SEARCH_LEN or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_search):
                raise ValueError(f'invalid Kaggle search query (max {MAX_SEARCH_LEN} chars, printable only)')
            return KagglePublicTarget(
                kind='kaggle_competition_kernels',
                canonical_url=f'https://www.kaggle.com/competitions/{comp}/code',
                competition=comp,
                sort_by=raw_sort,
                search=raw_search,
            )
        return None

    # Notebook routes: /code/<owner>/<slug>[/<tab>] or /kernels/<owner>/<slug>[/<tab>]
    if first in ('code', 'kernels'):
        if len(segments) >= 4 and segments[3].lower() in FORBIDDEN_SUBSEGMENTS:
            raise PermissionError(
                f'kaggle_private_path_forbidden: Kaggle notebook path /{segments[3].lower()} is forbidden'
            )
        if len(segments) == 3 or (len(segments) == 4 and segments[3].lower() in NOTEBOOK_ALLOWED_TABS):
            owner = _validate_slug(segments[1], 'notebook owner')
            slug = _validate_slug(segments[2], 'notebook slug')
            return KagglePublicTarget(
                kind='kaggle_notebook',
                canonical_url=f'https://www.kaggle.com/code/{owner}/{slug}',
                owner=owner,
                slug=slug,
            )
        return None

    # Dataset routes: /datasets/<owner>/<slug>
    if first == 'datasets':
        if len(segments) >= 4 and segments[3].lower() in FORBIDDEN_SUBSEGMENTS:
            raise PermissionError(
                f'kaggle_private_path_forbidden: Kaggle dataset path /{segments[3].lower()} is forbidden'
            )
        if len(segments) == 3:
            owner = _validate_slug(segments[1], 'dataset owner')
            slug = _validate_slug(segments[2], 'dataset slug')
            return KagglePublicTarget(
                kind='kaggle_dataset',
                canonical_url=f'https://www.kaggle.com/datasets/{owner}/{slug}',
                owner=owner,
                slug=slug,
            )
        return None

    return None


def _iter_pool_accounts(pool_data: object) -> list[dict]:
    if not isinstance(pool_data, dict):
        return []
    accounts = pool_data.get('accounts')
    if isinstance(accounts, list):
        rows = [row for row in accounts if isinstance(row, dict)]
        rows.sort(key=lambda r: (r.get('priority', 999999) if isinstance(r.get('priority'), int) else 999999))
        return rows
    if isinstance(accounts, dict):
        rows = []
        for key, val in accounts.items():
            if isinstance(val, dict):
                row = dict(val)
                row.setdefault('name', str(key))
                rows.append(row)
        rows.sort(key=lambda r: (r.get('priority', 999999) if isinstance(r.get('priority'), int) else 999999))
        return rows
    return []


def _entry_is_main_account(entry: dict) -> bool:
    role = str(entry.get('role') or '').strip().lower()
    if role == 'main':
        return True
    for key in ('name', 'owner', 'username', 'kaggle_username', 'account'):
        val = entry.get(key)
        if isinstance(val, str) and val.strip().lower() == LOCKED_MAIN_ACCOUNT:
            return True
    token_file = str(entry.get('token_file') or '').strip()
    if token_file and _path_looks_like_main_account(Path(token_file)):
        return True
    return False


def _path_looks_like_main_account(path: Path) -> bool:
    name_low = path.name.lower()
    stem_low = path.stem.lower()
    parts_low = [p.lower() for p in path.parts]
    if stem_low == LOCKED_MAIN_ACCOUNT or LOCKED_MAIN_ACCOUNT in name_low:
        return True
    if LOCKED_MAIN_ACCOUNT in parts_low:
        return True
    # Reject default ~/.kaggle/kaggle.json which commonly stores main account credentials.
    if name_low == 'kaggle.json' and '.kaggle' in parts_low:
        return True
    return False


def _check_regular_token_file(path: Path) -> Path:
    if path.is_symlink():
        raise PermissionError('kaggle_token_file_invalid: token file must not be a symlink')
    if not path.is_absolute():
        raise PermissionError('kaggle_token_file_invalid: token file path must be absolute')
    if not path.is_file():
        raise PermissionError('kaggle_token_file_unavailable: token file does not exist')
    st = path.stat()
    if st.st_uid != os.getuid() or (st.st_mode & 0o077):
        raise PermissionError('kaggle_token_file_insecure: token file must be user-owned 0600/0400')
    return path


def resolve_kaggle_read_token_file(pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH) -> Path | None:
    """Select an enabled, non-main Kaggle test-pool token file for read-only public fetches, or return None."""
    try:
        pp = Path(pool_path).expanduser()
        if pp.is_symlink() or not pp.is_file():
            return None
        st = pp.stat()
        if st.st_uid != os.getuid() or (st.st_mode & 0o077):
            return None
        pool_data = json.loads(pp.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None

    for entry in _iter_pool_accounts(pool_data):
        if entry.get('enabled') is False:
            continue
        if _entry_is_main_account(entry):
            continue
        raw_tf = entry.get('token_file')
        if not isinstance(raw_tf, str) or not raw_tf.strip():
            continue
        tf = Path(raw_tf.strip()).expanduser()
        try:
            checked = _check_regular_token_file(tf)
            token = checked.read_text(encoding='utf-8').strip()
            if token and token.isascii() and token.isprintable() and not any(ch.isspace() for ch in token):
                return checked
        except (OSError, PermissionError):
            continue
    return None


def validate_and_load_read_token(
    token_file: str | Path,
    *,
    pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH,
) -> str:
    """Validate token_file is a safe non-main account token and return the raw token string."""
    if not token_file:
        raise PermissionError('kaggle_token_file_unavailable: missing token_file')
    tf = Path(token_file).expanduser()
    if _path_looks_like_main_account(tf):
        raise PermissionError(
            'kaggle_main_account_forbidden: main account zhitaoz credentials are strictly forbidden for public fetch'
        )
    checked = _check_regular_token_file(tf)
    resolved_tf = checked.resolve()
    if _path_looks_like_main_account(resolved_tf):
        raise PermissionError(
            'kaggle_main_account_forbidden: main account zhitaoz credentials are strictly forbidden for public fetch'
        )

    # Cross-check against pool.json if available to block aliases bound to role=="main" or zhitaoz.
    try:
        pp = Path(pool_path).expanduser()
        if pp.is_file() and not pp.is_symlink():
            pool_data = json.loads(pp.read_text(encoding='utf-8'))
            for entry in _iter_pool_accounts(pool_data):
                entry_tf = entry.get('token_file')
                if not isinstance(entry_tf, str) or not entry_tf.strip():
                    continue
                try:
                    entry_resolved = Path(entry_tf.strip()).expanduser().resolve()
                except OSError:
                    continue
                if entry_resolved == resolved_tf and _entry_is_main_account(entry):
                    raise PermissionError(
                        'kaggle_main_account_forbidden: token belongs to main account / zhitaoz'
                    )
    except PermissionError:
        raise
    except (OSError, ValueError, TypeError):
        pass

    try:
        token = checked.read_text(encoding='utf-8').strip()
    except OSError:
        raise PermissionError('kaggle_token_file_unavailable: unreadable token file') from None
    if not token or not token.isascii() or not token.isprintable() or any(ch.isspace() for ch in token):
        raise PermissionError('kaggle_token_file_invalid: malformed token content')
    return token


def _scrub_token(text: str, token: str | None) -> str:
    cleaned = str(text or '')
    if token:
        cleaned = cleaned.replace(token, '[REDACTED]')
    return cleaned


def redact_multiline_text(text: str, *, token: str | None = None) -> str:
    """Redact literal token and credential shapes via redact_text while preserving newlines and code indentation."""
    scrubbed = _scrub_token(text, token)
    out_lines = []
    for line in scrubbed.splitlines():
        if not line.strip():
            out_lines.append('')
            continue
        indent_len = len(line) - len(line.lstrip(' \t'))
        prefix = line[:indent_len]
        body = redact_text(line[indent_len:])
        out_lines.append(prefix + body)
    return '\n'.join(out_lines).strip()


def strip_base64_images(text: str) -> str:
    """Strip or collapse embedded data:image/...;base64,... payloads from notebook/markdown text."""
    if not text:
        return ''
    out = _MD_DATA_IMAGE_RE.sub('[base64 image omitted]', text)
    out = _HTML_IMG_DATA_RE.sub('[base64 image omitted]', out)
    out = _DATA_IMAGE_URI_RE.sub('[base64 image omitted]', out)
    return out


def _format_notebook_header(meta: dict, owner: str, slug: str) -> str:
    ref = str(meta.get('id') or f'{owner}/{slug}')
    title = str(meta.get('title') or ref)
    language = str(meta.get('language') or 'unknown')
    kernel_type = str(meta.get('kernel_type') or 'unknown')
    ds = [str(x) for x in (meta.get('dataset_sources') or ()) if x]
    ks = [str(x) for x in (meta.get('kernel_sources') or ()) if x]
    cs = [str(x) for x in (meta.get('competition_sources') or ()) if x]
    lines = [
        f'# Kaggle Notebook: {title}',
        f'ref: {ref}',
        f'url: https://www.kaggle.com/code/{owner}/{slug}',
        f'language: {language} | kernel_type: {kernel_type}',
        f'dataset_sources: {", ".join(ds) if ds else "(none)"}',
        f'kernel_sources: {", ".join(ks) if ks else "(none)"}',
    ]
    if cs:
        lines.append(f'competition_sources: {", ".join(cs)}')
    return '\n'.join(lines)


def extract_notebook_text(raw_ipynb: str, meta: dict, owner: str, slug: str) -> str:
    """Extract [markdown] and [code] cells from .ipynb with metadata header and base64 images stripped."""
    header = _format_notebook_header(meta, owner, slug)
    try:
        nb = json.loads(raw_ipynb)
    except ValueError as exc:
        raise ValueError(f'malformed Kaggle notebook JSON: {exc}') from None
    cells = nb.get('cells') if isinstance(nb, dict) else None
    if not isinstance(cells, list):
        raise ValueError('malformed Kaggle notebook: missing cells list')

    parts = [header]
    for idx, cell in enumerate(cells, 1):
        if not isinstance(cell, dict):
            continue
        ctype = str(cell.get('cell_type') or 'raw').lower()
        src = cell.get('source')
        if isinstance(src, list):
            body = ''.join(str(line) for line in src)
        elif isinstance(src, str):
            body = src
        else:
            body = ''
        body = strip_base64_images(body).strip()
        if not body:
            continue
        tag = 'markdown' if ctype == 'markdown' else ('code' if ctype == 'code' else ctype)
        parts.append(f'--- [{tag}] cell {idx} ---\n{body}')
    return '\n\n'.join(parts).strip()


def extract_script_text(raw_code: str, meta: dict, owner: str, slug: str) -> str:
    """Format a plain .py/.r Kaggle script with metadata header."""
    header = _format_notebook_header(meta, owner, slug)
    body = strip_base64_images(raw_code).strip()
    return f'{header}\n\n--- [code] ---\n{body}'.strip()


def format_competition_kernels_text(
    competition: str,
    sort_by: str,
    search: str,
    items: list[dict],
) -> str:
    lines = [
        f'# Kaggle Competition Public Notebooks: {competition}',
        f'url: https://www.kaggle.com/competitions/{competition}/code',
        f'sort_by: {sort_by} | search: {search or "(none)"} | count: {len(items)}',
        '',
    ]
    if not items:
        lines.append('(no public notebooks returned)')
        return '\n'.join(lines)
    for idx, item in enumerate(items, 1):
        ref = str(item.get('ref') or '').strip()
        title = str(item.get('title') or ref).strip()
        author = str(item.get('author') or '').strip()
        votes = item.get('total_votes')
        last_run = str(item.get('last_run_time') or '').strip()
        url = f'https://www.kaggle.com/code/{ref}' if ref else ''
        meta_bits = []
        if author:
            meta_bits.append(f'author={author}')
        if votes is not None:
            meta_bits.append(f'votes={votes}')
        if last_run:
            meta_bits.append(f'last_run={last_run}')
        lines.append(f'{idx}. {title} ({ref})')
        if meta_bits:
            lines.append(f'   {" | ".join(meta_bits)}')
        if url:
            lines.append(f'   {url}')
    return '\n'.join(lines).strip()


def format_dataset_card_text(meta: dict, files: list[dict]) -> str:
    ref = str(meta.get('ref') or '').strip()
    title = str(meta.get('title') or ref).strip()
    subtitle = str(meta.get('subtitle') or '').strip()
    owner = str(meta.get('owner_name') or meta.get('creator_name') or '').strip()
    license_name = str(meta.get('license_name') or 'unknown').strip()
    total_bytes = meta.get('total_bytes')
    last_updated = str(meta.get('last_updated') or '').strip()
    version = meta.get('current_version_number')
    downloads = meta.get('download_count')
    votes = meta.get('vote_count')
    lines = [
        f'# Kaggle Dataset: {title}',
        f'ref: {ref}',
        f'url: https://www.kaggle.com/datasets/{ref}',
    ]
    if subtitle:
        lines.append(f'subtitle: {subtitle}')
    lines.append(
        f'owner: {owner or "unknown"} | license: {license_name} | version: {version} | total_bytes: {total_bytes}'
    )
    if last_updated or downloads is not None or votes is not None:
        lines.append(f'last_updated: {last_updated} | downloads: {downloads} | votes: {votes}')
    lines.append('')
    lines.append(f'## Files (showing up to {MAX_DATASET_FILES}, metadata only — no data downloaded)')
    if not files:
        lines.append('(no files listed)')
    else:
        for f in files[:MAX_DATASET_FILES]:
            name = str(f.get('name') or '').strip()
            size = f.get('total_bytes')
            created = str(f.get('creation_date') or '').strip()
            suffix = f' ({size} bytes{", " + created if created else ""})' if size is not None else ''
            lines.append(f'- {name}{suffix}')
    return '\n'.join(lines).strip()


_KAGGLE_WORKER_SCRIPT = r"""
import json
import os
from pathlib import Path
import ssl
import sys
import time

TRANSIENT_NAMES = {
    'SSLError', 'SSLEOFError', 'SSLZeroReturnError', 'SSLWantReadError',
    'ConnectionError', 'ConnectionResetError', 'ConnectionAbortedError', 'BrokenPipeError',
    'TimeoutError', 'Timeout', 'ConnectTimeout', 'ReadTimeout',
    'ConnectTimeoutError', 'ReadTimeoutError', 'MaxRetryError',
    'ProtocolError', 'RemoteDisconnected', 'ChunkedEncodingError', 'ProxyError',
}


def exc_http_status(exc):
    seen = set()
    queue = [exc]
    for _ in range(16):
        if not queue:
            break
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        resp = getattr(cur, 'response', None)
        for cand in (
            getattr(cur, 'status', None),
            getattr(cur, 'status_code', None),
            getattr(cur, 'code', None),
            getattr(resp, 'status', None),
            getattr(resp, 'status_code', None),
        ):
            if type(cand) is int and cand >= 400:
                return cand
        for attr in ('__cause__', '__context__', 'reason'):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                queue.append(nxt)
    return None


def is_transient(exc):
    seen = set()
    cur = exc
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, (ssl.SSLError, ConnectionError, TimeoutError)):
            return True
        if any(cls.__name__ in TRANSIENT_NAMES for cls in type(cur).__mro__):
            return True
        cur = cur.__cause__ or cur.__context__
    code = exc_http_status(exc)
    return code in (408, 429, 500, 502, 503, 504)


def with_retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except Exception as exc:
            if not is_transient(exc) or attempt >= 2:
                raise
            time.sleep(0.6 * (attempt + 1))


def write_result(result_file, payload):
    Path(result_file).write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding='utf-8')


def main():
    req = json.loads(sys.stdin.read())
    result_file = req['result_file']
    action = req['action']
    locked_main = str(req.get('locked_main_account') or 'zhitaoz').strip().lower()
    max_source_bytes = int(req.get('max_source_bytes') or 8 * 1024 * 1024)
    max_files = int(req.get('max_files') or 50)

    try:
        from kaggle import api
        with_retry(api.authenticate)
        user = str(api.get_config_value(api.CONFIG_NAME_USER) or '').strip()
        if user.lower() == locked_main:
            write_result(result_file, {
                'ok': False,
                'error_type': 'permission',
                'error_code': 'kaggle_main_account_forbidden',
                'http_status': 403,
                'message': 'main account zhitaoz is forbidden for read-only public fetch',
            })
            return

        if action == 'kaggle_notebook':
            ref = f"{req['owner']}/{req['slug']}"
            pull_dir = Path(req['pull_dir'])
            pull_dir.mkdir(parents=True, exist_ok=True)
            with_retry(lambda: api.kernels_pull(ref, path=str(pull_dir), metadata=True, quiet=True))
            meta_path = pull_dir / 'kernel-metadata.json'
            if meta_path.is_symlink() or not meta_path.is_file():
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'kernel-metadata.json missing; fail-closed private gate',
                })
                return
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if not isinstance(meta, dict) or meta.get('is_private') is not False:
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'Kaggle notebook is private or missing explicit is_private=false metadata',
                })
                return

            pull_root = pull_dir.resolve()
            code_path = None
            raw_code_file = meta.get('code_file')
            if isinstance(raw_code_file, str) and raw_code_file.strip():
                cand = (pull_root / raw_code_file.strip())
                if not cand.is_symlink() and cand.is_file():
                    resolved = cand.resolve()
                    if resolved.is_relative_to(pull_root):
                        code_path = resolved
            if code_path is None:
                for p in sorted(pull_root.iterdir()):
                    if p.name == 'kernel-metadata.json' or p.is_symlink() or not p.is_file():
                        continue
                    if p.suffix.lower() in ('.ipynb', '.py', '.r', '.rmd'):
                        code_path = p.resolve()
                        break
            if code_path is None:
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'transport',
                    'error_code': 'kaggle_notebook_source_missing',
                    'http_status': 502,
                    'message': 'pulled public Kaggle notebook contained no readable source file',
                })
                return
            raw_bytes = code_path.read_bytes()
            if len(raw_bytes) > max_source_bytes:
                raw_bytes = raw_bytes[:max_source_bytes]
            write_result(result_file, {
                'ok': True,
                'action': action,
                'meta': meta,
                'code_filename': code_path.name,
                'code_ext': code_path.suffix.lower(),
                'raw_text': raw_bytes.decode('utf-8', errors='replace'),
                'raw_bytes': len(raw_bytes),
            })
            return

        if action == 'kaggle_competition_kernels':
            kwargs = {
                'competition': req['competition'],
                'sort_by': req.get('sort_by') or 'dateRun',
                'mine': False,
                'page_size': 25,
            }
            if req.get('search'):
                kwargs['search'] = req['search']
            rows = with_retry(lambda: api.kernels_list(**kwargs)) or []
            items = []
            for row in rows:
                if row is None:
                    continue
                if getattr(row, 'is_private', None) is True:
                    continue
                items.append({
                    'ref': str(getattr(row, 'ref', '') or ''),
                    'title': str(getattr(row, 'title', '') or ''),
                    'author': str(getattr(row, 'author', '') or ''),
                    'total_votes': getattr(row, 'total_votes', None),
                    'last_run_time': str(getattr(row, 'last_run_time', '') or ''),
                })
            write_result(result_file, {
                'ok': True,
                'action': action,
                'items': items,
            })
            return

        if action == 'kaggle_dataset':
            owner = req['owner']
            slug = req['slug']
            target_ref = f'{owner}/{slug}'.lower()
            matched = None
            if hasattr(api, 'dataset_list_with_response'):
                resp = with_retry(lambda: api.dataset_list_with_response(
                    user=owner, search=slug, mine=False, page_size=50,
                ))
                ds_list = getattr(resp, 'datasets', None) or []
            else:
                ds_list = with_retry(lambda: api.dataset_list(
                    user=owner, search=slug, mine=False,
                )) or []
            for ds in ds_list:
                if ds is None:
                    continue
                ref = str(getattr(ds, 'ref', '') or '').strip()
                if ref.lower() == target_ref:
                    matched = ds
                    break
            if matched is None or getattr(matched, 'is_private', None) is not False:
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'Kaggle dataset is private or not publicly listed; fail-closed refused',
                })
                return

            files_resp = with_retry(lambda: api.dataset_list_files(f'{owner}/{slug}', page_size=max_files))
            raw_files = (
                getattr(files_resp, 'dataset_files', None)
                or getattr(files_resp, 'files', None)
                or []
            )
            files_out = []
            for f in list(raw_files)[:max_files]:
                if f is None:
                    continue
                files_out.append({
                    'name': str(getattr(f, 'name', '') or getattr(f, 'ref', '') or ''),
                    'total_bytes': getattr(f, 'total_bytes', None),
                    'creation_date': str(getattr(f, 'creation_date', '') or ''),
                })
            meta = {
                'ref': str(getattr(matched, 'ref', '') or f'{owner}/{slug}'),
                'title': str(getattr(matched, 'title', '') or ''),
                'subtitle': str(getattr(matched, 'subtitle', '') or ''),
                'owner_name': str(getattr(matched, 'owner_name', '') or getattr(matched, 'creator_name', '') or owner),
                'license_name': str(getattr(matched, 'license_name', '') or ''),
                'total_bytes': getattr(matched, 'total_bytes', None),
                'last_updated': str(getattr(matched, 'last_updated', '') or ''),
                'current_version_number': getattr(matched, 'current_version_number', None),
                'download_count': getattr(matched, 'download_count', None),
                'vote_count': getattr(matched, 'vote_count', None),
                'usability_rating': getattr(matched, 'usability_rating', None),
            }
            write_result(result_file, {
                'ok': True,
                'action': action,
                'meta': meta,
                'files': files_out,
            })
            return

        write_result(result_file, {
            'ok': False,
            'error_type': 'value',
            'error_code': 'kaggle_unsupported_action',
            'http_status': 400,
            'message': f'unsupported action: {action}',
        })
    except Exception as exc:
        code = exc_http_status(exc)
        if code in (401, 403):
            write_result(result_file, {
                'ok': False,
                'error_type': 'permission',
                'error_code': 'kaggle_private_resource_forbidden',
                'http_status': 403,
                'message': f'Kaggle resource forbidden or private (HTTP {code})',
            })
        elif code == 404:
            write_result(result_file, {
                'ok': False,
                'error_type': 'transport',
                'error_code': 'kaggle_not_found',
                'http_status': 404,
                'message': 'Kaggle public resource not found (HTTP 404)',
            })
        elif code == 429:
            write_result(result_file, {
                'ok': False,
                'error_type': 'transport',
                'error_code': 'kaggle_rate_limited',
                'http_status': 429,
                'message': 'Kaggle API rate limited (HTTP 429)',
            })
        else:
            write_result(result_file, {
                'ok': False,
                'error_type': 'transport',
                'error_code': 'kaggle_transport_error',
                'http_status': code if (code and code >= 400) else 502,
                'message': f'{type(exc).__name__}: {str(exc)[:240]}',
            })


if __name__ == '__main__':
    main()
"""


class KagglePublicFetcher:
    """Thread-safe subprocess-isolated read-only fetcher for public Kaggle notebooks, code lists, and dataset cards."""

    def __init__(
        self,
        *,
        token_file: str | Path,
        proxy: str = DOWNLOAD_PROXY,
        timeout: float = DEFAULT_KAGGLE_FETCH_TIMEOUT,
        python_exe: str | Path | None = None,
        pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH,
        runner=subprocess.run,
    ):
        self.token_file = Path(token_file)
        self.proxy = enforce_proxy(proxy)
        self.timeout = max(5.0, float(timeout))
        self.python_exe = _resolve_kaggle_python(python_exe)
        self.pool_path = Path(pool_path)
        self.runner = runner

    def fetch(
        self,
        url: str,
        *,
        target: KagglePublicTarget | None = None,
        max_chars: int = 12000,
    ) -> dict:
        gpu16_only()
        parsed_target = target if target is not None else parse_kaggle_public_url(url)
        if parsed_target is None:
            raise ValueError('URL is not a supported Kaggle public fetch target')

        token = validate_and_load_read_token(self.token_file, pool_path=self.pool_path)
        with tempfile.TemporaryDirectory(prefix='gen2-kaggle-pub-') as tmpdir:
            tmp_path = Path(tmpdir)
            result_file = tmp_path / 'result.json'
            pull_dir = tmp_path / 'pull'
            clean_env = {
                'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
                'LANG': 'C.UTF-8',
                'LC_ALL': 'C.UTF-8',
                'HOME': tmpdir,
                'TMPDIR': tmpdir,
                'KAGGLE_CONFIG_DIR': tmpdir,
                'KAGGLE_API_TOKEN': token,
                'HTTP_PROXY': self.proxy,
                'HTTPS_PROXY': self.proxy,
                'http_proxy': self.proxy,
                'https_proxy': self.proxy,
                'NO_PROXY': DIRECT,
                'no_proxy': DIRECT,
            }
            payload = {
                'action': parsed_target.kind,
                'owner': parsed_target.owner,
                'slug': parsed_target.slug,
                'competition': parsed_target.competition,
                'sort_by': parsed_target.sort_by,
                'search': parsed_target.search,
                'pull_dir': str(pull_dir),
                'result_file': str(result_file),
                'locked_main_account': LOCKED_MAIN_ACCOUNT,
                'max_source_bytes': MAX_NOTEBOOK_SOURCE_BYTES,
                'max_files': MAX_DATASET_FILES,
            }
            try:
                proc = self.runner(
                    [self.python_exe, '-c', _KAGGLE_WORKER_SCRIPT],
                    input=json.dumps(payload, allow_nan=False),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.timeout,
                    env=clean_env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise SearchTransportError(
                    'kaggle_fetch_timeout',
                    f'Kaggle public fetch timed out after {self.timeout:.1f}s',
                    http_status=504,
                ) from None
            except OSError as exc:
                msg = redact_text(_scrub_token(str(exc), token), max_len=240)
                raise SearchTransportError(
                    'kaggle_fetch_subprocess_error',
                    f'Kaggle public fetch subprocess failed to start: {msg}',
                    http_status=502,
                ) from None

            if not result_file.is_file():
                stderr_clean = redact_text(_scrub_token(proc.stderr or '', token), max_len=240)
                raise SearchTransportError(
                    'kaggle_fetch_subprocess_error',
                    f'Kaggle public fetch subprocess exited rc={proc.returncode}: {stderr_clean or "no result produced"}',
                    http_status=502,
                )

            try:
                data = json.loads(result_file.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                msg = redact_text(_scrub_token(str(exc), token), max_len=240)
                raise SearchTransportError(
                    'kaggle_fetch_invalid_result',
                    f'Kaggle public fetch returned invalid JSON: {msg}',
                    http_status=502,
                ) from None

            if not isinstance(data, dict):
                raise SearchTransportError(
                    'kaggle_fetch_invalid_result',
                    'Kaggle public fetch returned non-dict payload',
                    http_status=502,
                )

            if not data.get('ok'):
                err_type = str(data.get('error_type') or 'transport')
                err_code = str(data.get('error_code') or 'kaggle_fetch_error')
                http_status = int(data.get('http_status') or (403 if err_type == 'permission' else 502))
                raw_msg = _scrub_token(str(data.get('message') or err_code), token)
                safe_msg = redact_text(raw_msg, max_len=240)
                if err_type == 'permission' or http_status == 403:
                    raise PermissionError(f'{err_code}: {safe_msg}')
                if err_type == 'value':
                    raise ValueError(f'{err_code}: {safe_msg}')
                raise SearchTransportError(err_code, safe_msg, http_status=http_status)

            raw_bytes = 0
            if parsed_target.kind == 'kaggle_notebook':
                meta = data.get('meta') or {}
                if not isinstance(meta, dict) or meta.get('is_private') is not False:
                    raise PermissionError('kaggle_private_resource_forbidden: notebook is private or unverified')
                raw_text = str(data.get('raw_text') or '')
                raw_bytes = int(data.get('raw_bytes') or len(raw_text.encode('utf-8')))
                code_ext = str(data.get('code_ext') or '').lower()
                if code_ext == '.ipynb' or str(data.get('code_filename') or '').lower().endswith('.ipynb'):
                    extracted = extract_notebook_text(raw_text, meta, parsed_target.owner, parsed_target.slug)
                else:
                    extracted = extract_script_text(raw_text, meta, parsed_target.owner, parsed_target.slug)
            elif parsed_target.kind == 'kaggle_competition_kernels':
                items = [row for row in (data.get('items') or []) if isinstance(row, dict)]
                extracted = format_competition_kernels_text(
                    parsed_target.competition, parsed_target.sort_by, parsed_target.search, items
                )
                raw_bytes = len(extracted.encode('utf-8'))
            elif parsed_target.kind == 'kaggle_dataset':
                meta = data.get('meta') or {}
                files = [row for row in (data.get('files') or []) if isinstance(row, dict)][:MAX_DATASET_FILES]
                extracted = format_dataset_card_text(meta, files)
                raw_bytes = len(extracted.encode('utf-8'))
            else:
                raise ValueError(f'unsupported Kaggle target kind: {parsed_target.kind}')

            redacted = redact_multiline_text(extracted, token=token)
            truncated = len(redacted) > max_chars
            if truncated:
                redacted = redacted[:max_chars]

            return {
                'ok': True,
                'url': parsed_target.canonical_url,
                'final_url': parsed_target.canonical_url,
                'status': 200,
                'content_type': 'text/markdown; charset=utf-8',
                'extracted_kind': parsed_target.kind,
                'bytes': raw_bytes,
                'chars': len(redacted),
                'truncated': truncated,
                'redirects': 0,
                'text': redacted,
            }
