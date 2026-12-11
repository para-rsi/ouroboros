"""Host-side read-only Kaggle public resource fetcher (notebooks, competition code lists, dataset cards).

Runs a stdlib-only HTTPS Kaggle API v1 client inside a short-lived isolated subprocess over GPU16's
explicit 17891 proxy, enforcing:
- Fail-closed public-only visibility verification on raw JSON (prior to reading notebook/file bodies)
- Zero redirect following (allow_redirects=False) + public-IP DNS verification on fixed api.kaggle.com
- Exact caller max_bytes streaming cap (HTTP 413 on overflow, never silently truncating JSON) and timeout
- Dynamic per-fetch non-main pool credential verification & cross-file main-account isolation
- Process-group cancellation & reaping on close() and timeout, plus full token redaction
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import posixpath
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterable
from urllib.parse import parse_qs, unquote, urlsplit

from . import help_protocol as _help_protocol
from ._host import read_object
from .control_plane import gpu16_only
from .help_bridge import redact_text
from .proxy_guard import (
    DEFAULT_FETCH_MAX_BYTES,
    DIRECT,
    DOWNLOAD_PROXY,
    KAGGLE_API_HOST,
    KAGGLE_FORBIDDEN_FIRST_SEGMENTS,
    KAGGLE_FORBIDDEN_SUBSEGMENTS,
    SearchTransportError,
    check_kaggle_forbidden_url,
    enforce_proxy,
    is_kaggle_host,
    validate_public_fetch_url,
)

KAGGLE_HOSTS = frozenset({'kaggle.com', 'www.kaggle.com'})
KAGGLE_API_BASE = f'https://{KAGGLE_API_HOST}'
FORBIDDEN_FIRST_SEGMENTS = KAGGLE_FORBIDDEN_FIRST_SEGMENTS
FORBIDDEN_SUBSEGMENTS = KAGGLE_FORBIDDEN_SUBSEGMENTS
NOTEBOOK_ALLOWED_TABS = frozenset({'code', 'notebook', 'comments'})
ALLOWED_KERNEL_SORTS = frozenset({'dateRun', 'voteCount', 'scoreDescending', 'hotness'})
DEFAULT_KERNEL_SORT = 'dateRun'
MAX_SEARCH_LEN = 120
MAX_DATASET_FILES = 50
MAX_DATASET_LIST_PAGES = 5
MAX_NOTEBOOK_SOURCE_BYTES = DEFAULT_FETCH_MAX_BYTES
DEFAULT_KAGGLE_FETCH_TIMEOUT = 25.0
DEFAULT_KAGGLE_POOL_PATH = Path.home() / '.config' / 'kaggle-pool' / 'pool.json'
LOCKED_MAIN_ACCOUNT = 'zhitaoz'


class KaggleCredentialUnavailable(RuntimeError):
    """Raised when no enabled non-main Kaggle pool credential is currently available."""


def _resolve_kaggle_python(python_exe: str | Path | None = None) -> str:
    """Return the Python interpreter for the stdlib-only Kaggle fetch worker subprocess."""
    if python_exe is not None:
        return str(python_exe)
    return sys.executable


_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_DATA_IMAGE_URI_RE = re.compile(
    r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{32,}',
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
_IDENTITY_KEYS = ('name', 'owner', 'username', 'kaggle_username', 'account', 'alias', 'kaggle_account')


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
    if not is_kaggle_host(hostname):
        return None

    if parsed.username is not None or parsed.password is not None:
        raise PermissionError('kaggle_userinfo_forbidden: embedded URL credentials are forbidden')
    try:
        port = parsed.port
    except ValueError:
        raise PermissionError('kaggle_nonstandard_port_forbidden: invalid port in Kaggle URL') from None
    if port not in (None, 443):
        raise PermissionError(f'kaggle_nonstandard_port_forbidden: port {port} is forbidden')

    # Unified fail-closed Kaggle path/subdomain/HTTPS/traversal guard (covers kaggle.com & *.kaggle.com)
    check_kaggle_forbidden_url(parsed, allow_kaggle_api=False)

    if hostname not in KAGGLE_HOSTS:
        return None

    norm_path = posixpath.normpath('/' + unquote(parsed.path or '/').lstrip('/'))
    segments = [seg for seg in norm_path.split('/') if seg and seg != '.']
    if not segments:
        return None

    first = segments[0].lower()

    # Competition routes: /competitions/<comp>/code or /c/<comp>/code
    if first in ('competitions', 'c'):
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


def _entry_identities(entry: dict) -> set[str]:
    ids: set[str] = set()
    for key in _IDENTITY_KEYS:
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            ids.add(val.strip().lower())
    return ids


def _path_looks_like_main_account(path: Path, *, main_names: Iterable[str] = (LOCKED_MAIN_ACCOUNT,)) -> bool:
    name_low = path.name.lower()
    stem_low = path.stem.lower()
    parts_low = [p.lower() for p in path.parts]
    for main_name in main_names:
        mn = str(main_name or '').strip().lower()
        if not mn:
            continue
        if stem_low == mn or mn in name_low or mn in parts_low:
            return True
    # Reject default ~/.kaggle/kaggle.json which commonly stores main account credentials.
    if name_low == 'kaggle.json' and '.kaggle' in parts_low:
        return True
    return False


def _entry_token_paths(entry: dict) -> set[Path]:
    raw_tf = entry.get('token_file')
    if not isinstance(raw_tf, str) or not raw_tf.strip():
        return set()
    tf = Path(raw_tf.strip()).expanduser()
    paths = {tf}
    with suppress(OSError):
        paths.add(tf.resolve())
    return paths


def _load_accounts_doc_optional(path: str | Path | None) -> list[dict]:
    if not path:
        return []
    try:
        p = Path(path).expanduser()
        if p.is_symlink() or not p.is_file():
            return []
        return _iter_pool_accounts(json.loads(p.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        return []


def _collect_main_account_markers(
    *,
    pool_path: str | Path | None = DEFAULT_KAGGLE_POOL_PATH,
    accounts_file: str | Path | None = None,
    main_accounts: Iterable[str] | None = None,
) -> tuple[set[str], set[Path], set[str]]:
    """Collect all main-account names/aliases/token paths transitively across pool.json, accounts.json, and args."""
    main_names: set[str] = {LOCKED_MAIN_ACCOUNT}
    for raw in main_accounts or ():
        s = str(raw or '').strip().lower()
        if s:
            main_names.add(s)
    main_token_paths: set[Path] = set()
    all_owners: set[str] = set(main_names)

    all_entries: list[dict] = []
    for src in (pool_path, accounts_file):
        all_entries.extend(_load_accounts_doc_optional(src))

    for entry in all_entries:
        all_owners.update(_entry_identities(entry))

    # Fixed-point propagation so cross-file aliases sharing any identity or token_file with a main entry are caught.
    changed = True
    while changed:
        changed = False
        for entry in all_entries:
            role = str(entry.get('role') or '').strip().lower()
            ids = _entry_identities(entry)
            tpaths = _entry_token_paths(entry)
            is_main = (
                role == 'main'
                or bool(ids & main_names)
                or bool(tpaths & main_token_paths)
                or any(_path_looks_like_main_account(tp, main_names=main_names) for tp in tpaths)
            )
            if is_main:
                if not ids.issubset(main_names):
                    main_names.update(ids)
                    changed = True
                if not tpaths.issubset(main_token_paths):
                    main_token_paths.update(tpaths)
                    changed = True

    return main_names, main_token_paths, all_owners


def _entry_is_main_account(
    entry: dict,
    *,
    main_names: set[str] | None = None,
    main_token_paths: set[Path] | None = None,
) -> bool:
    names = main_names if main_names is not None else {LOCKED_MAIN_ACCOUNT}
    tpaths_forbidden = main_token_paths if main_token_paths is not None else set()
    role = str(entry.get('role') or '').strip().lower()
    if role == 'main':
        return True
    ids = _entry_identities(entry)
    if ids & names:
        return True
    tpaths = _entry_token_paths(entry)
    if tpaths & tpaths_forbidden:
        return True
    if any(_path_looks_like_main_account(tp, main_names=names) for tp in tpaths):
        return True
    return False


def _entry_is_enabled(entry: dict) -> bool:
    raw = entry.get('enabled', True)
    return type(raw) is bool and raw is True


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


def _load_private_pool_entries(pool_path: str | Path) -> list[dict] | None:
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
    return _iter_pool_accounts(pool_data)


def resolve_kaggle_read_token_file(
    pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH,
    *,
    accounts_file: str | Path | None = None,
    main_accounts: Iterable[str] | None = None,
) -> Path | None:
    """Select an enabled, non-main Kaggle test-pool token file for read-only public fetches, or return None."""
    entries = _load_private_pool_entries(pool_path)
    if not entries:
        return None
    main_names, main_token_paths, _ = _collect_main_account_markers(
        pool_path=pool_path,
        accounts_file=accounts_file,
        main_accounts=main_accounts,
    )
    for entry in entries:
        if not _entry_is_enabled(entry):
            continue
        if _entry_is_main_account(entry, main_names=main_names, main_token_paths=main_token_paths):
            continue
        raw_tf = entry.get('token_file')
        if not isinstance(raw_tf, str) or not raw_tf.strip():
            continue
        tf = Path(raw_tf.strip()).expanduser()
        if _path_looks_like_main_account(tf, main_names=main_names) or tf in main_token_paths:
            continue
        try:
            checked = _check_regular_token_file(tf)
            resolved = checked.resolve()
            if _path_looks_like_main_account(resolved, main_names=main_names) or resolved in main_token_paths:
                continue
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
    accounts_file: str | Path | None = None,
    main_accounts: Iterable[str] | None = None,
    require_pool_membership: bool = False,
) -> str:
    """Validate token_file is a safe, enabled non-main account token and return the raw token string."""
    if not token_file:
        raise PermissionError('kaggle_token_file_unavailable: missing token_file')
    main_names, main_token_paths, _ = _collect_main_account_markers(
        pool_path=pool_path,
        accounts_file=accounts_file,
        main_accounts=main_accounts,
    )
    tf = Path(token_file).expanduser()
    if _path_looks_like_main_account(tf, main_names=main_names) or tf in main_token_paths:
        raise PermissionError(
            'kaggle_main_account_forbidden: main account credentials are strictly forbidden for public fetch'
        )
    checked = _check_regular_token_file(tf)
    resolved_tf = checked.resolve()
    if _path_looks_like_main_account(resolved_tf, main_names=main_names) or resolved_tf in main_token_paths:
        raise PermissionError(
            'kaggle_main_account_forbidden: main account credentials are strictly forbidden for public fetch'
        )

    # Cross-check against pool.json to block main aliases and disabled/removed pool members.
    entries = _load_private_pool_entries(pool_path)
    if entries is not None:
        matched_entries = []
        for entry in entries:
            if resolved_tf in _entry_token_paths(entry) or tf in _entry_token_paths(entry):
                matched_entries.append(entry)
        for entry in matched_entries:
            if _entry_is_main_account(entry, main_names=main_names, main_token_paths=main_token_paths):
                raise PermissionError(
                    'kaggle_main_account_forbidden: token belongs to main account / zhitaoz'
                )
        if matched_entries and not any(_entry_is_enabled(e) for e in matched_entries):
            raise PermissionError('kaggle_account_disabled: pool member is disabled')
        if require_pool_membership and not any(_entry_is_enabled(e) for e in matched_entries):
            raise PermissionError('kaggle_account_not_in_pool: token is not an enabled member of current pool')
    elif require_pool_membership:
        raise PermissionError('kaggle_pool_unavailable: pool configuration unavailable')

    try:
        token = checked.read_text(encoding='utf-8').strip()
    except OSError:
        raise PermissionError('kaggle_token_file_unavailable: unreadable token file') from None
    if not token or not token.isascii() or not token.isprintable() or any(ch.isspace() for ch in token):
        raise PermissionError('kaggle_token_file_invalid: malformed token content')
    return token


def resolve_dynamic_read_credential(
    *,
    pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH,
    token_file: str | Path | None = None,
    accounts_file: str | Path | None = None,
    main_accounts: Iterable[str] | None = None,
    require_pool_membership: bool = False,
) -> tuple[str, set[str]]:
    """Dynamically re-validate current enabled non-main pool credentials on every fetch.

    Returns (token, local_owners). Raises PermissionError on explicit main-account violations or
    insecure token files, and KaggleCredentialUnavailable when no active non-main credential is
    available (allowing WebFetch to fall back cleanly to unauthenticated ProxyFetchTransport).
    """
    main_names, main_token_paths, all_owners = _collect_main_account_markers(
        pool_path=pool_path,
        accounts_file=accounts_file,
        main_accounts=main_accounts,
    )
    local_owners = set(all_owners) | set(main_names)

    if token_file is not None:
        tf = Path(token_file).expanduser()
        if _path_looks_like_main_account(tf, main_names=main_names) or tf in main_token_paths:
            raise PermissionError(
                'kaggle_main_account_forbidden: main account credentials are strictly forbidden for public fetch'
            )
        if not tf.is_symlink() and not tf.exists():
            raise KaggleCredentialUnavailable('kaggle_token_file_unavailable: configured token file no longer exists')
        try:
            token = validate_and_load_read_token(
                tf,
                pool_path=pool_path,
                accounts_file=accounts_file,
                main_accounts=main_accounts,
                require_pool_membership=require_pool_membership,
            )
            return token, local_owners
        except PermissionError as exc:
            msg = str(exc)
            if (
                'kaggle_account_disabled' in msg
                or 'kaggle_account_not_in_pool' in msg
                or 'kaggle_pool_unavailable' in msg
                or 'kaggle_token_file_unavailable' in msg
            ):
                raise KaggleCredentialUnavailable(msg) from None
            raise

    # Dynamic pool mode: re-read pool.json on every fetch and pick the first currently enabled, non-main member.
    entries = _load_private_pool_entries(pool_path)
    if not entries:
        raise KaggleCredentialUnavailable('kaggle_pool_unavailable: no readable private pool.json entries')

    for entry in entries:
        if not _entry_is_enabled(entry):
            continue
        if _entry_is_main_account(entry, main_names=main_names, main_token_paths=main_token_paths):
            continue
        raw_tf = entry.get('token_file')
        if not isinstance(raw_tf, str) or not raw_tf.strip():
            continue
        tf = Path(raw_tf.strip()).expanduser()
        if _path_looks_like_main_account(tf, main_names=main_names) or tf in main_token_paths:
            continue
        try:
            checked = _check_regular_token_file(tf)
            resolved = checked.resolve()
            if _path_looks_like_main_account(resolved, main_names=main_names) or resolved in main_token_paths:
                continue
            token = checked.read_text(encoding='utf-8').strip()
            if token and token.isascii() and token.isprintable() and not any(ch.isspace() for ch in token):
                local_owners.update(_entry_identities(entry))
                return token, local_owners
        except (OSError, PermissionError):
            continue

    raise KaggleCredentialUnavailable('kaggle_no_enabled_pool_credential: no enabled non-main pool credential available')


def _scrub_token(text: str, token: str | None) -> str:
    cleaned = str(text or '')
    if token:
        cleaned = cleaned.replace(token, '[REDACTED]')
    return cleaned


def redact_multiline_text(text: str, *, token: str | None = None) -> str:
    """Redact literal token and credential shapes while preserving newlines, indentation, and internal code spacing."""
    cleaned = _scrub_token(text, token)
    for pattern, repl in _help_protocol._CREDENTIAL_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r'\[REDACTED\]\]+', '[REDACTED]', cleaned)
    return cleaned.strip()


def strip_base64_images(text: str) -> str:
    """Strip or collapse embedded data:image/...;base64,... payloads from notebook/markdown text."""
    if not text:
        return ''
    out = _MD_DATA_IMAGE_RE.sub('[base64 image omitted]', text)
    out = _HTML_IMG_DATA_RE.sub('[base64 image omitted]', out)
    out = _DATA_IMAGE_URI_RE.sub('[base64 image omitted]', out)
    return out


def _format_notebook_header(meta: dict, owner: str, slug: str) -> str:
    ref = str(meta.get('id') or meta.get('ref') or f'{owner}/{slug}')
    title = str(meta.get('title') or ref)
    language = str(meta.get('language') or 'unknown')
    kernel_type = str(meta.get('kernel_type') or meta.get('kernelType') or 'unknown')
    ds = [str(x) for x in (meta.get('dataset_sources') or meta.get('datasetDataSources') or ()) if x]
    ks = [str(x) for x in (meta.get('kernel_sources') or meta.get('kernelDataSources') or ()) if x]
    cs = [str(x) for x in (meta.get('competition_sources') or meta.get('competitionDataSources') or ()) if x]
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
    description = strip_base64_images(str(meta.get('description') or '')).strip()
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
    if description:
        lines.append('')
        lines.append('## Description')
        lines.append(description[:4000])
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
from http.client import HTTPConnection, HTTPSConnection
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import time
from urllib.parse import urlsplit

ALLOWED_PATHS = frozenset({
    '/v1/kernels.KernelsApiService/GetKernel',
    '/v1/kernels.KernelsApiService/ListKernels',
    '/v1/datasets.DatasetApiService/GetDataset',
    '/v1/datasets.DatasetApiService/ListDatasets',
    '/v1/datasets.DatasetApiService/ListDatasetFiles',
    '/v1/models.ModelApiService/GetModel',
    '/v1/models.ModelApiService/ListModelInstanceVersionFiles',
})

SORT_MAP = {
    'dateRun': 'DATE_RUN',
    'voteCount': 'VOTE_COUNT',
    'scoreDescending': 'SCORE_DESCENDING',
    'hotness': 'HOTNESS',
}

CHUNK_SIZE = 16384


class RedirectForbiddenError(PermissionError):
    def __init__(self, status):
        super().__init__(f'Kaggle API returned redirect HTTP {status}; redirects are strictly forbidden')
        self.http_status = 403


class ResponseTooLargeError(RuntimeError):
    def __init__(self, max_bytes):
        super().__init__(f'Kaggle API response exceeded max_bytes ({max_bytes})')
        self.http_status = 413


class HttpStatusError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.http_status = status


def write_result(result_file, payload):
    Path(result_file).write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding='utf-8')


def is_strict_false_bool(value):
    return type(value) is bool and value is False


def extract_raw_is_private(obj):
    if 'isPrivate' in obj:
        return True, obj['isPrivate']
    if 'is_private' in obj:
        return True, obj['is_private']
    return False, None


class FixedKaggleClient:
    def __init__(self, *, api_base, proxy_url, token, max_bytes, timeout_sec, use_proxy):
        parsed_base = urlsplit(api_base)
        self.scheme = (parsed_base.scheme or '').lower()
        self.host = parsed_base.hostname
        self.port = parsed_base.port or (443 if self.scheme == 'https' else 80)
        self.base_path = (parsed_base.path or '').rstrip('/')
        self.use_proxy = bool(use_proxy)
        parsed_proxy = urlsplit(proxy_url) if proxy_url else None
        self.proxy_host = parsed_proxy.hostname if parsed_proxy else None
        self.proxy_port = parsed_proxy.port if parsed_proxy else None
        self.token = token or ''
        self.max_bytes = int(max_bytes)
        self.timeout_sec = float(timeout_sec)
        self.deadline = time.monotonic() + self.timeout_sec

    def _remaining(self):
        rem = self.deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f'Kaggle public fetch timed out after {self.timeout_sec:.1f}s')
        return rem

    def post_json(self, path, payload, *, auth=False):
        if path not in ALLOWED_PATHS:
            raise PermissionError(f'disallowed Kaggle API path: {path}')
        body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        host_header = (
            self.host
            if (self.scheme == 'https' and self.port == 443) or (self.scheme == 'http' and self.port == 80)
            else f'{self.host}:{self.port}'
        )
        headers = {
            'Host': host_header,
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'Accept-Encoding': 'identity',
            'Connection': 'close',
            'User-Agent': 'kaggle-api/v1.7.0',
            'Content-Length': str(len(body_bytes)),
        }
        if auth and self.token:
            headers['Authorization'] = f'Bearer {self.token}'

        full_path = self.base_path + path
        last_exc = None
        for attempt in range(3):
            tls_retry = False
            while True:
                rem = self._remaining()
                conn = None
                try:
                    if self.use_proxy and self.scheme == 'https':
                        ctx = ssl.create_default_context()
                        ctx.options |= getattr(ssl, 'OP_IGNORE_UNEXPECTED_EOF', 0)
                        if tls_retry:
                            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
                        conn = HTTPSConnection(self.proxy_host, self.proxy_port, timeout=rem, context=ctx)
                        conn.set_tunnel(self.host, self.port)
                        req_target = full_path
                    elif self.use_proxy and self.scheme == 'http':
                        conn = HTTPConnection(self.proxy_host, self.proxy_port, timeout=rem)
                        req_target = f'http://{host_header}{full_path}'
                    elif self.scheme == 'https':
                        ctx = ssl.create_default_context()
                        ctx.options |= getattr(ssl, 'OP_IGNORE_UNEXPECTED_EOF', 0)
                        if tls_retry:
                            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
                        conn = HTTPSConnection(self.host, self.port, timeout=rem, context=ctx)
                        req_target = full_path
                    else:
                        conn = HTTPConnection(self.host, self.port, timeout=rem)
                        req_target = full_path

                    conn.request('POST', req_target, body=body_bytes, headers=headers)
                    resp = conn.getresponse()
                    status = int(resp.status)

                    # Strictly refuse ALL 3xx redirects before reading or following Location (zero cross-origin token leak).
                    if 300 <= status < 400:
                        raise RedirectForbiddenError(status)

                    # Stream response body with exact max_bytes cap and remaining deadline check.
                    chunks = []
                    total = 0
                    while True:
                        rem_chunk = self._remaining()
                        if conn.sock is not None:
                            try:
                                conn.sock.settimeout(rem_chunk)
                            except OSError:
                                pass
                        to_read = min(CHUNK_SIZE, self.max_bytes - total + 1)
                        chunk = resp.read(to_read)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise ResponseTooLargeError(self.max_bytes)
                        chunks.append(chunk)
                    raw = b''.join(chunks)

                    if status >= 400:
                        err_msg = f'Kaggle API returned HTTP {status}'
                        try:
                            jerr = json.loads(raw.decode('utf-8', errors='replace'))
                            if isinstance(jerr, dict):
                                eobj = jerr.get('error') if isinstance(jerr.get('error'), dict) else jerr
                                if isinstance(eobj, dict) and eobj.get('message'):
                                    err_msg = str(eobj['message'])[:240]
                        except ValueError:
                            pass
                        raise HttpStatusError(status, err_msg)

                    try:
                        parsed = json.loads(raw.decode('utf-8'))
                    except ValueError as exc:
                        raise RuntimeError(f'invalid JSON from Kaggle API: {exc}') from None
                    if not isinstance(parsed, dict):
                        raise RuntimeError('Kaggle API returned non-object JSON payload')
                    # Handle embedded error envelopes with HTTP 200 if present.
                    if 'code' in parsed and isinstance(parsed.get('code'), int) and parsed['code'] >= 400:
                        raise HttpStatusError(int(parsed['code']), str(parsed.get('message') or 'Kaggle API error')[:240])
                    return parsed, len(raw)

                except (RedirectForbiddenError, ResponseTooLargeError):
                    raise
                except HttpStatusError as exc:
                    if exc.http_status in (408, 429, 500, 502, 503, 504) and attempt < 2:
                        last_exc = exc
                        break
                    raise
                except ssl.SSLError as exc:
                    if self.scheme == 'https' and not tls_retry:
                        tls_retry = True
                        continue
                    last_exc = exc
                    break
                except (TimeoutError, socket.timeout):
                    raise TimeoutError(f'Kaggle public fetch timed out after {self.timeout_sec:.1f}s') from None
                except OSError as exc:
                    last_exc = exc
                    break
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass

            # Retry backoff bounded by remaining deadline
            if attempt >= 2:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError('Kaggle API request failed')
            sleep_sec = min(0.4 * (attempt + 1), max(0.0, self.deadline - time.monotonic() - 0.1))
            if sleep_sec <= 0:
                if last_exc is not None:
                    raise last_exc
                raise TimeoutError(f'Kaggle public fetch timed out after {self.timeout_sec:.1f}s')
            time.sleep(sleep_sec)


def normalize_dataset_meta(raw, owner, slug):
    return {
        'ref': str(raw.get('ref') or f'{owner}/{slug}'),
        'title': str(raw.get('title') or ''),
        'subtitle': str(raw.get('subtitle') or ''),
        'description': str(raw.get('description') or ''),
        'owner_name': str(raw.get('ownerName') or raw.get('owner_name') or raw.get('creatorName') or raw.get('creator_name') or owner),
        'license_name': str(raw.get('licenseName') or raw.get('license_name') or ''),
        'total_bytes': raw.get('totalBytes') if 'totalBytes' in raw else raw.get('total_bytes'),
        'last_updated': str(raw.get('lastUpdated') or raw.get('last_updated') or ''),
        'current_version_number': raw.get('currentVersionNumber') if 'currentVersionNumber' in raw else raw.get('current_version_number'),
        'download_count': raw.get('downloadCount') if 'downloadCount' in raw else raw.get('download_count'),
        'vote_count': raw.get('voteCount') if 'voteCount' in raw else raw.get('vote_count'),
        'usability_rating': raw.get('usabilityRating') if 'usabilityRating' in raw else raw.get('usability_rating'),
    }


def main():
    req = json.loads(sys.stdin.read())
    result_file = req['result_file']
    action = req['action']
    max_bytes = int(req['max_bytes'])
    timeout_sec = float(req['timeout_sec'])
    max_files = int(req.get('max_files') or 50)
    max_list_pages = int(req.get('max_list_pages') or 5)
    local_owners = {str(x).strip().lower() for x in (req.get('local_owners') or ()) if str(x).strip()}
    token = os.environ.get('KAGGLE_API_TOKEN', '')
    api_base = req['api_base']
    proxy_url = req.get('proxy_url') or ''
    use_proxy = bool(req.get('use_proxy', True))

    client = FixedKaggleClient(
        api_base=api_base,
        proxy_url=proxy_url,
        token=token,
        max_bytes=max_bytes,
        timeout_sec=timeout_sec,
        use_proxy=use_proxy,
    )

    try:
        if action == 'asset_version':
            owner, slug, *variation, version = req['ref'].split('/')
            fields = {'ownerSlug': owner}
            if variation:
                framework, instance = variation
                fields['modelSlug'] = slug
                meta, _ = client.post_json('/v1/models.ModelApiService/GetModel', fields)
                variants = [v for v in meta.get('instances', ()) if v.get('slug') == instance
                            and v.get('framework', '').lower() == 'model_framework_' + framework.lower()]
                if len(variants) != 1 or variants[0].get('isPrivate') or variants[0].get('gated'):
                    raise PermissionError('Kaggle model variation is private, gated or unverified')
                variant = variants[0]
                fields.update(framework=variant['framework'], instanceSlug=instance, versionNumber=int(version))
                endpoint, file_key = '/v1/models.ModelApiService/ListModelInstanceVersionFiles', 'files'
                license_name = variant.get('licenseName')
                # The public model card describes the current variation's license.
                license_version = variant.get('versionNumber')
            else:
                fields['datasetSlug'] = slug
                meta, _ = client.post_json('/v1/datasets.DatasetApiService/GetDataset', fields)
                fields['datasetVersionNumber'] = int(version)
                endpoint, file_key = '/v1/datasets.DatasetApiService/ListDatasetFiles', 'datasetFiles'
                license_name = meta.get('licenseName')
                license_version = meta.get('currentVersionNumber')
            if (meta.get('ref', '').lower() != f'{owner}/{slug}'.lower()
                    or meta.get('isPrivate') or meta.get('gated') or meta.get('isGated')):
                raise PermissionError('Kaggle release is private, gated or unverified')
            files = []
            for _ in range(20):
                page, _ = client.post_json(endpoint, {**fields, 'pageSize': 100})
                files.extend(page.get(file_key) or [])
                if not page.get('nextPageToken'):
                    break
                fields['pageToken'] = page['nextPageToken']
            else:
                raise ValueError('Kaggle file manifest is incomplete')
            write_result(result_file, {
                'ok': True, 'files': files, 'license': license_name,
                'license_version': license_version, 'ref': req['ref'], 'description': meta.get('description', ''),
            })
            return
        if action == 'kaggle_notebook':
            owner = req['owner']
            slug = req['slug']
            expected_ref = f'{owner}/{slug}'.lower()
            payload = {'userName': owner, 'kernelSlug': slug}

            # Try unauthenticated GetKernel first (private notebooks immediately return 403 without sending body or token);
            # fall back to Bearer auth ONLY if the endpoint requires authentication (HTTP 401).
            try:
                data, resp_bytes = client.post_json('/v1/kernels.KernelsApiService/GetKernel', payload, auth=False)
            except HttpStatusError as exc:
                if exc.http_status == 401 and token:
                    data, resp_bytes = client.post_json('/v1/kernels.KernelsApiService/GetKernel', payload, auth=True)
                else:
                    raise

            meta = data.get('metadata')
            if not isinstance(meta, dict):
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'Kaggle notebook metadata missing; fail-closed refused',
                })
                return

            has_flag, raw_is_private = extract_raw_is_private(meta)
            if not has_flag or not is_strict_false_bool(raw_is_private):
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'Kaggle notebook is private or missing explicit boolean isPrivate=false',
                })
                return

            raw_ref = meta.get('ref')
            if not isinstance(raw_ref, str) or raw_ref.strip().lower() != expected_ref:
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'permission',
                    'error_code': 'kaggle_private_resource_forbidden',
                    'http_status': 403,
                    'message': 'Kaggle notebook canonical ref mismatch; fail-closed refused',
                })
                return

            blob = data.get('blob')
            source = blob.get('source') if isinstance(blob, dict) else None
            if not isinstance(source, str) or not source:
                write_result(result_file, {
                    'ok': False,
                    'error_type': 'transport',
                    'error_code': 'kaggle_notebook_source_missing',
                    'http_status': 502,
                    'message': 'public Kaggle notebook response contained no readable source',
                })
                return

            source_bytes = len(source.encode('utf-8'))
            if source_bytes > max_bytes:
                raise ResponseTooLargeError(max_bytes)

            kernel_type = str(meta.get('kernelType') or (blob.get('kernelType') if isinstance(blob, dict) else '') or '').strip().lower()
            language = str(meta.get('language') or (blob.get('language') if isinstance(blob, dict) else '') or 'unknown').strip()
            norm_meta = {
                'id': raw_ref.strip(),
                'ref': raw_ref.strip(),
                'title': str(meta.get('title') or raw_ref.strip()),
                'language': language,
                'kernel_type': kernel_type or 'unknown',
                'is_private': False,
                'dataset_sources': list(meta.get('datasetDataSources') or ()),
                'kernel_sources': list(meta.get('kernelDataSources') or ()),
                'competition_sources': list(meta.get('competitionDataSources') or ()),
            }
            code_ext = '.ipynb' if kernel_type == 'notebook' else ('.py' if language.lower() == 'python' else '.txt')
            write_result(result_file, {
                'ok': True,
                'action': action,
                'meta': norm_meta,
                'code_filename': f'{slug}{code_ext}',
                'code_ext': code_ext,
                'raw_text': source,
                'raw_bytes': resp_bytes,
            })
            return

        if action == 'kaggle_competition_kernels':
            sort_key = str(req.get('sort_by') or 'dateRun')
            sort_enum = SORT_MAP.get(sort_key, 'DATE_RUN')
            payload = {
                'competition': req['competition'],
                'group': 'EVERYONE',
                'sortBy': sort_enum,
                'pageSize': 25,
            }
            if req.get('search'):
                payload['search'] = req['search']
            data, resp_bytes = client.post_json('/v1/kernels.KernelsApiService/ListKernels', payload, auth=True)
            rows = data.get('kernels') if isinstance(data.get('kernels'), list) else []
            any_explicit_flag = any(
                isinstance(r, dict) and ('isPrivate' in r or 'is_private' in r)
                for r in rows
            )
            items = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                ref = str(row.get('ref') or '').strip()
                if '/' not in ref:
                    continue
                has_flag, raw_is_private = extract_raw_is_private(row)
                if has_flag:
                    if not is_strict_false_bool(raw_is_private):
                        continue
                else:
                    # If server populated isPrivate on other rows, drop unknown-visibility rows fail-closed.
                    if any_explicit_flag:
                        continue
                    # Real Kaggle ListKernels(group=EVERYONE) omits isPrivate on list summaries;
                    # verify any row owned by a local pool/main account via unauthenticated GetKernel before keeping.
                    row_owner, row_slug = ref.split('/', 1)
                    if row_owner.strip().lower() in local_owners:
                        try:
                            chk, _ = client.post_json(
                                '/v1/kernels.KernelsApiService/GetKernel',
                                {'userName': row_owner.strip(), 'kernelSlug': row_slug.strip()},
                                auth=False,
                            )
                            cmeta = chk.get('metadata') if isinstance(chk, dict) else None
                            if not isinstance(cmeta, dict):
                                continue
                            chf, cflag = extract_raw_is_private(cmeta)
                            cref = str(cmeta.get('ref') or '').strip().lower()
                            if not chf or not is_strict_false_bool(cflag) or cref != ref.lower():
                                continue
                        except Exception:
                            continue
                items.append({
                    'ref': ref,
                    'title': str(row.get('title') or ''),
                    'author': str(row.get('author') or ''),
                    'total_votes': row.get('totalVotes') if 'totalVotes' in row else row.get('total_votes'),
                    'last_run_time': str(row.get('lastRunTime') or row.get('last_run_time') or ''),
                })
            write_result(result_file, {
                'ok': True,
                'action': action,
                'items': items,
                'raw_bytes': resp_bytes,
            })
            return

        if action == 'kaggle_dataset':
            owner = req['owner']
            slug = req['slug']
            expected_ref = f'{owner}/{slug}'.lower()
            verified_raw = None
            need_list_fallback = False

            # Step A: Exact single-dataset lookup via unauthenticated GetDataset first.
            # Unauthenticated 200 proves public readability server-side with zero pagination gap.
            try:
                ds_raw, _ = client.post_json(
                    '/v1/datasets.DatasetApiService/GetDataset',
                    {'ownerSlug': owner, 'datasetSlug': slug},
                    auth=False,
                )
                raw_ref = ds_raw.get('ref')
                if not isinstance(raw_ref, str) or raw_ref.strip().lower() != expected_ref:
                    write_result(result_file, {
                        'ok': False,
                        'error_type': 'permission',
                        'error_code': 'kaggle_private_resource_forbidden',
                        'http_status': 403,
                        'message': 'Kaggle dataset canonical ref mismatch; fail-closed refused',
                    })
                    return
                has_flag, raw_is_private = extract_raw_is_private(ds_raw)
                if has_flag and not is_strict_false_bool(raw_is_private):
                    write_result(result_file, {
                        'ok': False,
                        'error_type': 'permission',
                        'error_code': 'kaggle_private_resource_forbidden',
                        'http_status': 403,
                        'message': 'Kaggle dataset is private or has non-false isPrivate metadata',
                    })
                    return
                verified_raw = ds_raw
            except HttpStatusError as exc:
                if exc.http_status == 403:
                    write_result(result_file, {
                        'ok': False,
                        'error_type': 'permission',
                        'error_code': 'kaggle_private_resource_forbidden',
                        'http_status': 403,
                        'message': 'Kaggle dataset is private or forbidden (HTTP 403)',
                    })
                    return
                if exc.http_status == 404:
                    write_result(result_file, {
                        'ok': False,
                        'error_type': 'transport',
                        'error_code': 'kaggle_not_found',
                        'http_status': 404,
                        'message': 'Kaggle public dataset not found (HTTP 404)',
                    })
                    return
                if exc.http_status == 401 and token:
                    # Endpoint demanded auth: try authenticated GetDataset and require explicit boolean isPrivate=false.
                    auth_raw, _ = client.post_json(
                        '/v1/datasets.DatasetApiService/GetDataset',
                        {'ownerSlug': owner, 'datasetSlug': slug},
                        auth=True,
                    )
                    raw_ref = auth_raw.get('ref')
                    if not isinstance(raw_ref, str) or raw_ref.strip().lower() != expected_ref:
                        write_result(result_file, {
                            'ok': False,
                            'error_type': 'permission',
                            'error_code': 'kaggle_private_resource_forbidden',
                            'http_status': 403,
                            'message': 'Kaggle dataset canonical ref mismatch; fail-closed refused',
                        })
                        return
                    has_flag, raw_is_private = extract_raw_is_private(auth_raw)
                    if has_flag:
                        if is_strict_false_bool(raw_is_private):
                            verified_raw = auth_raw
                        else:
                            write_result(result_file, {
                                'ok': False,
                                'error_type': 'permission',
                                'error_code': 'kaggle_private_resource_forbidden',
                                'http_status': 403,
                                'message': 'Kaggle dataset is private or has non-false isPrivate metadata',
                            })
                            return
                    else:
                        # Authenticated response omitted isPrivate; do NOT trust it alone—verify via bounded public list.
                        need_list_fallback = True
                elif exc.http_status in (405, 501):
                    need_list_fallback = True
                else:
                    raise

            # Step B: Bounded public ListDatasets pagination (up to max_list_pages via nextPageToken).
            if verified_raw is None and need_list_fallback:
                page_token = ''
                exhausted = False
                for _page in range(max_list_pages):
                    list_payload = {
                        'group': 'DATASET_SELECTION_GROUP_PUBLIC',
                        'user': owner,
                        'search': slug,
                        'pageSize': 50,
                    }
                    if page_token:
                        list_payload['pageToken'] = page_token
                    used_auth = False
                    try:
                        list_resp, _ = client.post_json('/v1/datasets.DatasetApiService/ListDatasets', list_payload, auth=False)
                    except HttpStatusError as exc:
                        if exc.http_status == 401 and token:
                            used_auth = True
                            list_resp, _ = client.post_json('/v1/datasets.DatasetApiService/ListDatasets', list_payload, auth=True)
                        else:
                            raise
                    ds_rows = list_resp.get('datasets') if isinstance(list_resp.get('datasets'), list) else []
                    for ds in ds_rows:
                        if not isinstance(ds, dict):
                            continue
                        ds_ref = str(ds.get('ref') or '').strip().lower()
                        if ds_ref != expected_ref:
                            continue
                        has_flag, raw_is_private = extract_raw_is_private(ds)
                        if used_auth:
                            # Authenticated list response MUST carry explicit boolean isPrivate=false.
                            if not has_flag or not is_strict_false_bool(raw_is_private):
                                write_result(result_file, {
                                    'ok': False,
                                    'error_type': 'permission',
                                    'error_code': 'kaggle_private_resource_forbidden',
                                    'http_status': 403,
                                    'message': 'Kaggle dataset missing explicit boolean isPrivate=false in authenticated listing',
                                })
                                return
                        else:
                            if has_flag and not is_strict_false_bool(raw_is_private):
                                write_result(result_file, {
                                    'ok': False,
                                    'error_type': 'permission',
                                    'error_code': 'kaggle_private_resource_forbidden',
                                    'http_status': 403,
                                    'message': 'Kaggle dataset has non-false isPrivate metadata',
                                })
                                return
                        verified_raw = ds
                        break
                    if verified_raw is not None:
                        break
                    next_tok = str(list_resp.get('nextPageToken') or list_resp.get('next_page_token') or '').strip()
                    if not next_tok:
                        exhausted = True
                        break
                    page_token = next_tok

                if verified_raw is None:
                    if exhausted:
                        write_result(result_file, {
                            'ok': False,
                            'error_type': 'permission',
                            'error_code': 'kaggle_private_resource_forbidden',
                            'http_status': 403,
                            'message': 'Kaggle dataset is private or not publicly listed; fail-closed refused',
                        })
                    else:
                        write_result(result_file, {
                            'ok': False,
                            'error_type': 'transport',
                            'error_code': 'kaggle_visibility_unverified',
                            'http_status': 502,
                            'message': f'Kaggle dataset visibility unverified after {max_list_pages} pagination pages',
                        })
                    return

            # Step C: Only AFTER public visibility is verified, read dataset file list metadata.
            files_payload = {'ownerSlug': owner, 'datasetSlug': slug, 'pageSize': max_files}
            try:
                files_resp, files_bytes = client.post_json('/v1/datasets.DatasetApiService/ListDatasetFiles', files_payload, auth=False)
            except HttpStatusError as exc:
                if exc.http_status == 401 and token:
                    files_resp, files_bytes = client.post_json('/v1/datasets.DatasetApiService/ListDatasetFiles', files_payload, auth=True)
                else:
                    raise
            raw_files = (
                files_resp.get('datasetFiles')
                if isinstance(files_resp.get('datasetFiles'), list)
                else (files_resp.get('files') if isinstance(files_resp.get('files'), list) else [])
            )
            files_out = []
            for f in raw_files[:max_files]:
                if not isinstance(f, dict):
                    continue
                files_out.append({
                    'name': str(f.get('name') or f.get('ref') or ''),
                    'total_bytes': f.get('totalBytes') if 'totalBytes' in f else f.get('total_bytes'),
                    'creation_date': str(f.get('creationDate') or f.get('creation_date') or ''),
                })
            write_result(result_file, {
                'ok': True,
                'action': action,
                'meta': normalize_dataset_meta(verified_raw, owner, slug),
                'files': files_out,
                'raw_bytes': files_bytes,
            })
            return

        write_result(result_file, {
            'ok': False,
            'error_type': 'value',
            'error_code': 'kaggle_unsupported_action',
            'http_status': 400,
            'message': f'unsupported action: {action}',
        })
    except RedirectForbiddenError as exc:
        write_result(result_file, {
            'ok': False,
            'error_type': 'permission',
            'error_code': 'kaggle_redirect_forbidden',
            'http_status': 403,
            'message': str(exc)[:240],
        })
    except ResponseTooLargeError as exc:
        write_result(result_file, {
            'ok': False,
            'error_type': 'transport',
            'error_code': 'kaggle_response_too_large',
            'http_status': 413,
            'message': str(exc)[:240],
        })
    except TimeoutError as exc:
        write_result(result_file, {
            'ok': False,
            'error_type': 'transport',
            'error_code': 'kaggle_fetch_timeout',
            'http_status': 504,
            'message': str(exc)[:240],
        })
    except HttpStatusError as exc:
        code = exc.http_status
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
                'message': f'HTTP {code}: {str(exc)[:220]}',
            })
    except PermissionError as exc:
        write_result(result_file, {
            'ok': False,
            'error_type': 'permission',
            'error_code': 'kaggle_permission_error',
            'http_status': 403,
            'message': str(exc)[:240],
        })
    except Exception as exc:
        write_result(result_file, {
            'ok': False,
            'error_type': 'transport',
            'error_code': 'kaggle_transport_error',
            'http_status': 502,
            'message': f'{type(exc).__name__}: {str(exc)[:220]}',
        })


if __name__ == '__main__':
    main()
"""


def _terminate_and_reap(proc: subprocess.Popen, *, grace_sec: float = 0.6) -> None:
    """Send SIGTERM to proc's process group, wait briefly, then SIGKILL and reap completely."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        with suppress(OSError):
            proc.terminate()
    try:
        proc.wait(timeout=max(0.05, float(grace_sec)))
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        with suppress(OSError):
            proc.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=2.0)


class KagglePublicFetcher:
    """Thread-safe subprocess-isolated read-only fetcher for public Kaggle notebooks, code lists, and dataset cards."""

    def __init__(
        self,
        *,
        token_file: str | Path | None = None,
        proxy: str = DOWNLOAD_PROXY,
        timeout: float = DEFAULT_KAGGLE_FETCH_TIMEOUT,
        max_bytes: int = DEFAULT_FETCH_MAX_BYTES,
        python_exe: str | Path | None = None,
        pool_path: str | Path = DEFAULT_KAGGLE_POOL_PATH,
        accounts_file: str | Path | None = None,
        main_accounts: Iterable[str] | None = None,
        require_pool_membership: bool = False,
        runner=None,
        _test_api_base: str | None = None,
        _resolve=socket.getaddrinfo,
        _denied=None,
    ):
        eff_timeout = float(timeout)
        if eff_timeout <= 0:
            raise ValueError('timeout must be positive')
        eff_max_bytes = int(max_bytes)
        if eff_max_bytes <= 0:
            raise ValueError('max_bytes must be positive')
        self.token_file = Path(token_file) if token_file is not None else None
        self.proxy = enforce_proxy(proxy)
        self.timeout = eff_timeout
        self.max_bytes = eff_max_bytes
        self.python_exe = _resolve_kaggle_python(python_exe)
        self.pool_path = Path(pool_path)
        self.accounts_file = Path(accounts_file) if accounts_file is not None else None
        self.main_accounts = frozenset(str(x).strip().lower() for x in (main_accounts or ()) if str(x).strip())
        self.require_pool_membership = bool(require_pool_membership)
        self.runner = runner
        self._test_api_base = _test_api_base
        self._resolve = _resolve
        self._denied = _denied
        self._proc_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen] = set()
        self._closed = False

    def close(self) -> None:
        """Cancel and reap all in-flight Kaggle fetch subprocesses (safe to call from Host shutdown)."""
        with self._proc_lock:
            self._closed = True
            procs = list(self._active_procs)
        if not procs:
            return
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    with suppress(OSError):
                        proc.terminate()
        deadline = time.monotonic() + 0.6
        for proc in procs:
            if proc.poll() is not None:
                continue
            rem = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    with suppress(OSError):
                        proc.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)
        with self._proc_lock:
            for proc in procs:
                if proc.poll() is not None:
                    self._active_procs.discard(proc)

    def _run_managed_subprocess(
        self,
        cmd: list[str],
        *,
        input_text: str,
        env: dict[str, str],
        timeout: float,
    ):
        with self._proc_lock:
            if self._closed:
                raise SearchTransportError('kaggle_fetch_closed', 'Kaggle public fetcher is closed', http_status=503)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        with self._proc_lock:
            if self._closed:
                _terminate_and_reap(proc)
                raise SearchTransportError('kaggle_fetch_closed', 'Kaggle public fetcher is closed', http_status=503)
            self._active_procs.add(proc)
        try:
            stdout, stderr = proc.communicate(input=input_text, timeout=timeout)
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            _terminate_and_reap(proc)
            raise
        except BaseException:
            _terminate_and_reap(proc)
            raise
        finally:
            with self._proc_lock:
                self._active_procs.discard(proc)
            if proc.poll() is None:
                _terminate_and_reap(proc)

    def asset_version(self, ref, *, timeout):
        """Read an exact model or dataset release without loading any account credentials."""
        gpu16_only()
        validate_public_fetch_url(f'{KAGGLE_API_BASE}/v1/datasets.DatasetApiService/GetDataset',
                                  allowed_domains=(KAGGLE_API_HOST,), allow_kaggle_api=True)
        with tempfile.TemporaryDirectory(prefix='gen2-kaggle-release-') as home:
            result = Path(home) / 'result.json'
            payload = dict(action='asset_version', ref=ref, result_file=str(result), api_base=KAGGLE_API_BASE,
                           proxy_url=self.proxy, max_bytes=self.max_bytes, timeout_sec=timeout)
            try:
                self._run_managed_subprocess([self.python_exe, '-I', '-c', _KAGGLE_WORKER_SCRIPT],
                                             input_text=json.dumps(payload), env={'HOME': home, 'LANG': 'C.UTF-8'},
                                             timeout=timeout)
            except subprocess.TimeoutExpired:
                raise SearchTransportError('kaggle_release_unverified', 'Kaggle release lookup timed out') from None
            try:
                data = read_object(result, "public Kaggle release metadata")
            except ValueError:
                raise SearchTransportError('kaggle_release_unverified', 'Kaggle release metadata unavailable') from None
        if not data.get('ok'):
            if data.get('error_type') == 'permission':
                raise PermissionError(data.get('error_code'))
            raise SearchTransportError('kaggle_release_unverified', 'Kaggle release metadata unavailable')
        return data

    def fetch(
        self,
        url: str,
        *,
        target: KagglePublicTarget | None = None,
        max_chars: int = 12000,
        timeout: float | None = None,
        max_bytes: int | None = None,
    ) -> dict:
        gpu16_only()
        with self._proc_lock:
            if self._closed:
                raise SearchTransportError('kaggle_fetch_closed', 'Kaggle public fetcher is closed', http_status=503)

        parsed_target = target if target is not None else parse_kaggle_public_url(url)
        if parsed_target is None:
            raise ValueError('URL is not a supported Kaggle public fetch target')

        eff_timeout = float(self.timeout if timeout is None else timeout)
        if eff_timeout <= 0:
            raise ValueError('timeout must be positive')
        eff_max_bytes = int(self.max_bytes if max_bytes is None else max_bytes)
        if eff_max_bytes <= 0:
            raise ValueError('max_bytes must be positive')

        # Dynamically verify current enabled non-main pool credentials on every call.
        token, local_owners = resolve_dynamic_read_credential(
            pool_path=self.pool_path,
            token_file=self.token_file,
            accounts_file=self.accounts_file,
            main_accounts=self.main_accounts,
            require_pool_membership=self.require_pool_membership,
        )

        # Validate fixed Kaggle API host resolves strictly to public IP before launching worker (production path).
        api_base = self._test_api_base if self._test_api_base is not None else KAGGLE_API_BASE
        use_proxy = self._test_api_base is None
        if self._test_api_base is None and self.runner is None:
            validate_public_fetch_url(
                f'{KAGGLE_API_BASE}/v1/kernels.KernelsApiService/GetKernel',
                allowed_domains=(KAGGLE_API_HOST,),
                denied=self._denied,
                resolve=self._resolve,
                allow_kaggle_api=True,
            )

        with tempfile.TemporaryDirectory(prefix='gen2-kaggle-pub-') as tmpdir:
            tmp_path = Path(tmpdir)
            result_file = tmp_path / 'result.json'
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
                'result_file': str(result_file),
                'api_base': api_base,
                'proxy_url': self.proxy if use_proxy else '',
                'use_proxy': use_proxy,
                'max_bytes': eff_max_bytes,
                'timeout_sec': eff_timeout,
                'max_files': MAX_DATASET_FILES,
                'max_list_pages': MAX_DATASET_LIST_PAGES,
                'local_owners': sorted(local_owners),
            }
            cmd = [self.python_exe, '-c', _KAGGLE_WORKER_SCRIPT]
            input_json = json.dumps(payload, allow_nan=False)
            try:
                if self.runner is not None:
                    proc = self.runner(
                        cmd,
                        input=input_json,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=eff_timeout,
                        env=clean_env,
                        check=False,
                    )
                else:
                    proc = self._run_managed_subprocess(
                        cmd,
                        input_text=input_json,
                        env=clean_env,
                        timeout=eff_timeout,
                    )
            except subprocess.TimeoutExpired:
                raise SearchTransportError(
                    'kaggle_fetch_timeout',
                    f'Kaggle public fetch timed out after {eff_timeout:.1f}s',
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
                with self._proc_lock:
                    was_closed = self._closed
                if was_closed:
                    raise SearchTransportError('kaggle_fetch_closed', 'Kaggle public fetch cancelled on shutdown', http_status=503)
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

            raw_bytes = int(data.get('raw_bytes') or 0)
            if raw_bytes > eff_max_bytes:
                raise SearchTransportError(
                    'kaggle_response_too_large',
                    f'Kaggle API response exceeded max_bytes ({eff_max_bytes})',
                    http_status=413,
                )

            if parsed_target.kind == 'kaggle_notebook':
                meta = data.get('meta') or {}
                raw_is_priv = meta.get('is_private') if isinstance(meta, dict) else None
                if not isinstance(meta, dict) or type(raw_is_priv) is not bool or raw_is_priv is not False:
                    raise PermissionError('kaggle_private_resource_forbidden: notebook is private or unverified')
                raw_ref = str(meta.get('ref') or meta.get('id') or '').strip().lower()
                if raw_ref != parsed_target.ref.lower():
                    raise PermissionError('kaggle_private_resource_forbidden: notebook canonical ref mismatch')
                raw_text = str(data.get('raw_text') or '')
                if not raw_bytes:
                    raw_bytes = len(raw_text.encode('utf-8'))
                if raw_bytes > eff_max_bytes:
                    raise SearchTransportError(
                        'kaggle_response_too_large',
                        f'Kaggle notebook source exceeded max_bytes ({eff_max_bytes})',
                        http_status=413,
                    )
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
                if not raw_bytes:
                    raw_bytes = len(extracted.encode('utf-8'))
            elif parsed_target.kind == 'kaggle_dataset':
                meta = data.get('meta') or {}
                files = [row for row in (data.get('files') or []) if isinstance(row, dict)][:MAX_DATASET_FILES]
                extracted = format_dataset_card_text(meta, files)
                if not raw_bytes:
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
