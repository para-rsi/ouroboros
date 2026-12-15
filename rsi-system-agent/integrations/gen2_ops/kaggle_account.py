"""Kaggle SDK calls in a fresh process with one GPU16-held account token."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
import csv
from datetime import datetime, timezone
import fnmatch
from hashlib import file_digest, sha1
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time

from gen2_harness.contracts import artifact_items, local_path
from gen2_harness.sandbox import Sandbox, SandboxConfig

from ._host import read_object
from .control_plane import gpu16_only, private_file
from .kaggle_bridge import PlatformRejected, PlatformUnavailable, dataset_upload_not_started
from .kaggle_task import utc_epoch
from .public_asset import _is_attribution
from .proxy_guard import download_environment

_RETRY_BACKOFF_SECONDS = (1.0, 3.0)
_VISIBILITY_MAX_WORKERS = 8
_VISIBILITY_TIMEOUT_SECONDS = 180.0
_PUSH_KERNEL_TIMEOUT_SECONDS = 180.0
_CREATE_DATASET_TIMEOUT_SECONDS = 900.0
_DATASET_LAYOUT_MANIFEST_NAME = '_rsi_layout_manifest.json'
BUILTIN_KAGGLE_DELIVERY_SRC = Path(__file__).resolve().parents[1] / 'kaggle_delivery'
_LEGACY_RESEARCH_HOST_ROOTS = (
    Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host'),
    Path(__file__).resolve().parents[3] / 'rsi-research-host',
)


def resolve_kaggle_delivery_src(research_host=None) -> Path:
    """Resolve the Python source root containing ``rsi_ml``.

    Prioritizes the built-in ``integrations/kaggle_delivery`` package for
    omitted/default values, explicit built-in paths, and legacy
    ``rsi-research-host`` contract paths (even if that directory is absent).
    Explicit custom non-legacy paths are preserved without silently swallowing
    missing or invalid targets.
    """
    builtin = BUILTIN_KAGGLE_DELIVERY_SRC.resolve()
    if research_host is None or not str(research_host).strip():
        return builtin
    resolved = Path(str(research_host).strip()).resolve()
    legacy_roots = {path.resolve() for path in _LEGACY_RESEARCH_HOST_ROOTS}
    legacy_srcs = {path / 'src' for path in legacy_roots}
    if resolved in (builtin, builtin.parent) or resolved in legacy_roots or resolved in legacy_srcs:
        if (builtin / 'rsi_ml/type_c_validator.py').is_file():
            return builtin
    if (resolved / 'rsi_ml/type_c_validator.py').is_file():
        return resolved
    if (resolved / 'src/rsi_ml/type_c_validator.py').is_file():
        return resolved / 'src'
    return resolved / 'src' if (resolved / 'src').is_dir() else resolved


def _ensure_builtin_rsi_ml_on_syspath() -> None:
    from importlib.util import find_spec

    if find_spec('rsi_ml') is None:
        builtin = str(BUILTIN_KAGGLE_DELIVERY_SRC.resolve())
        if builtin not in sys.path and (BUILTIN_KAGGLE_DELIVERY_SRC / 'rsi_ml/type_c_validator.py').is_file():
            sys.path.append(builtin)
_KAGGLE_SDK_IGNORED_ROOT_NAMES = frozenset({
    'dataset-metadata.json',
    'datapackage.json',
    'dataset-cover-image.png',
    'dataset-cover-image.jpg',
    'dataset-cover-image.jpeg',
    'dataset-cover-image.webp',
    'kernel-metadata.json',
    'model-metadata.json',
    'model-instance-metadata.json',
    '.DS_Store',
})
_KAGGLE_SDK_DEFAULT_IGNORE_PATTERNS = (
    '.git/',
    '*/.git/',
    '.cache/',
    '.huggingface/',
    '__pycache__/',
)
_MAX_LIST_PAGES = 20
_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_EXC_NAMES = frozenset({
    'SSLError', 'SSLEOFError', 'SSLZeroReturnError', 'SSLWantReadError',
    'ConnectionError', 'ConnectionResetError', 'ConnectionAbortedError', 'BrokenPipeError',
    'TimeoutError', 'Timeout', 'ConnectTimeout', 'ReadTimeout',
    'ConnectTimeoutError', 'ReadTimeoutError', 'MaxRetryError',
    'ProtocolError', 'RemoteDisconnected', 'ChunkedEncodingError', 'ProxyError',
})


def _resp_json_error(resp) -> tuple[int | None, str]:
    if resp is None:
        return None, ''
    data = None
    json_fn = getattr(resp, 'json', None)
    if callable(json_fn):
        try:
            data = json_fn()
        except Exception:
            data = None
    if data is None:
        text = getattr(resp, 'text', None)
        if isinstance(text, str) and text.lstrip().startswith('{'):
            try:
                data = json.loads(text)
            except ValueError:
                data = None
    if not isinstance(data, dict):
        return None, ''
    code = data.get('code')
    if type(code) is int and code >= 400:
        msg = str(data.get('message') or data.get('error') or '').strip()
        return code, msg
    return None, ''


def _exc_http_error_info(exc: BaseException) -> tuple[int | None, str]:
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
        json_code, json_msg = _resp_json_error(resp)
        if json_code is not None:
            return json_code, json_msg
        for candidate in (
            getattr(cur, 'status', None),
            getattr(cur, 'status_code', None),
            getattr(cur, 'code', None),
            getattr(resp, 'status', None),
            getattr(resp, 'status_code', None),
        ):
            if type(candidate) is int and candidate >= 400:
                return candidate, ''
        for attr in ('__cause__', '__context__', 'reason'):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                queue.append(nxt)
    return None, ''


def _exc_http_status(exc: BaseException) -> int | None:
    code, _msg = _exc_http_error_info(exc)
    return code


def _is_transient_transport_error(exc: BaseException) -> bool:
    seen = set()
    cur: BaseException | None = exc
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, (ssl.SSLError, ConnectionError, TimeoutError)):
            return True
        if any(cls.__name__ in _TRANSIENT_EXC_NAMES for cls in type(cur).__mro__):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _is_transient_platform_error(exc: BaseException) -> bool:
    if _is_transient_transport_error(exc):
        return True
    code = _exc_http_status(exc)
    return code in _TRANSIENT_HTTP_STATUSES


def _unavailable_detail(prefix: str, exc: BaseException) -> str:
    code, json_msg = _exc_http_error_info(exc)
    suffix = f'status_{code}' if code is not None else type(exc).__name__
    if json_msg:
        clean = ' '.join(json_msg.split())[:120]
        return f'{prefix}:{suffix}:{clean}'
    return f'{prefix}:{suffix}'


_VALID_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_SLUG_PAT = r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}'
_SLUG_OR_INVALID_PAT = rf'(?:{_SLUG_PAT}|\[invalid-slug\])'
_UNAPPROVED_GROUP_PAT = (
    rf'(?:dataset_sources|model_sources|kernel_sources)='
    rf'\[{_SLUG_OR_INVALID_PAT}(?:, {_SLUG_OR_INVALID_PAT}){{0,4}}\]'
    rf'(?: \(\+[1-9][0-9]* more\))?'
)
_PUBLIC_DELIVERY_DIAGNOSTIC_RE = re.compile(
    r'^(?:'
    r'type_c_not_private'
    r'|type_c_gpu_required'
    r'|type_c_missing_metadata'
    r'|type_c_missing_code_file'
    r'|type_c_syntax_error'
    r'|type_c_missing_baseline_sources'
    r'|type_c_internet_must_be_disabled'
    r'|type_c_empty_file'
    r'|type_c_broken_symlink'
    r'|type_c_hidden_companion_asset'
    r'|type_c_(?:local_asset_path|asset_not_ready|asset_route_mismatch|asset_original_forbidden|companion_quota_exceeded)'
    r'|type_c_smoke_not_frozen'
    r'|type_c_bundle_rejected'
    r'|type_c_forbidden_pattern(?:: rule#[1-9][0-9]{0,4})?'
    r'|type_c_source_too_large: [0-9]{1,12} > [0-9]{1,12}'
    rf'|type_c_unapproved_source: {_UNAPPROVED_GROUP_PAT}(?:; {_UNAPPROVED_GROUP_PAT}){{0,2}}'
    r'|type_c_staged_smoke_failed(?:: (?:rc=-?[0-9]{1,6}|timeout|schema_invalid))?'
    r'|direct_zip_delivery_rejected'
    r'|csv_schema_invalid'
    r'|delivery_rejected'
    r')$'
)
_FORBID_TEXT_EXTS = frozenset({
    '.py', '.ipynb', '.json', '.sh', '.yaml', '.yml', '.toml',
    '.cfg', '.ini', '.txt', '.csv', '.tsv', '.md',
})
_FORBID_EXCLUDED_NAMES = frozenset({
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json',
    'MID.json', 'MID_FEEDBACK.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
})
_MAX_COMPANION_FORBID_SCAN_BYTES = 8 * 1024 * 1024


def _validate_public_detail(raw: object, *, max_len: int = 240) -> str | None:
    """Accept ONLY strictly allowlisted structured public delivery diagnostics."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > max_len:
        return None
    if _PUBLIC_DELIVERY_DIAGNOSTIC_RE.fullmatch(text) is None:
        return None
    return text


def _format_unapproved_sources_detail(unapproved: dict[str, list[str]]) -> str:
    parts = []
    for kind in ('dataset_sources', 'model_sources', 'kernel_sources'):
        refs = unapproved.get(kind) or []
        if not refs:
            continue
        safe_refs = [
            ref if (isinstance(ref, str) and _VALID_SLUG_RE.fullmatch(ref) and '..' not in ref) else '[invalid-slug]'
            for ref in refs
        ]
        suffix = f' (+{len(safe_refs) - 5} more)' if len(safe_refs) > 5 else ''
        parts.append(f'{kind}=[{", ".join(safe_refs[:5])}]{suffix}')
    if not parts:
        return 'type_c_bundle_rejected'
    return _validate_public_detail(f"type_c_unapproved_source: {'; '.join(parts)}") or 'type_c_bundle_rejected'


def _check_sources_approved(
    meta: dict,
    allowed_raw: object,
    *,
    companion_dataset_ref: str | None = None,
) -> tuple[dict[str, list[str]], str | None]:
    allowed = allowed_raw if isinstance(allowed_raw, dict) else {}
    sources: dict[str, list[str]] = {}
    unapproved: dict[str, list[str]] = {}
    for kind in ('dataset_sources', 'model_sources', 'kernel_sources'):
        raw_refs = meta.get(kind)
        if raw_refs is None:
            raw_refs = []
        if not isinstance(raw_refs, list) or not all(isinstance(x, str) for x in raw_refs):
            return {}, 'type_c_missing_metadata'
        # Companion dataset_ref exemption applies strictly to dataset_sources only.
        refs = [
            ref.strip()
            for ref in raw_refs
            if ref.strip() and not (kind == 'dataset_sources' and companion_dataset_ref and ref.strip() == companion_dataset_ref)
        ]
        sources[kind] = refs
        allowed_kind = allowed.get(kind)
        allowed_set = (
            {x.strip() for x in allowed_kind if isinstance(x, str) and x.strip()}
            if isinstance(allowed_kind, (list, tuple, set, frozenset))
            else set()
        )
        bad = sorted({ref for ref in refs if ref not in allowed_set})
        if bad:
            unapproved[kind] = bad
    if unapproved:
        return sources, _format_unapproved_sources_detail(unapproved)
    return sources, None


def _scan_forbidden_patterns_in_dir(
    root: Path,
    forbid_patterns: object,
    *,
    max_bytes: int = _MAX_COMPANION_FORBID_SCAN_BYTES,
    force_rel: str | None = None,
) -> int | None:
    """Scan plain-text bundle and companion assets for forbid_patterns; return 1-based rule index."""
    if not forbid_patterns or not isinstance(forbid_patterns, (list, tuple)):
        return None
    compiled = [
        (idx, re.compile(str(pat), re.I))
        for idx, pat in enumerate(forbid_patterns, start=1)
        if isinstance(pat, str) and pat
    ]
    if not compiled or not root.is_dir():
        return None
    resolved_root = root.resolve()
    for p in sorted(root.rglob('*')):
        rel_parts = p.relative_to(root).parts
        if any(part in _FORBID_EXCLUDED_NAMES for part in rel_parts):
            continue
        if p.is_symlink():
            if not p.exists() or not p.resolve(strict=False).is_relative_to(resolved_root):
                continue
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        is_forced = bool(force_rel and rel == force_rel)
        if not is_forced:
            if p.suffix.lower() not in _FORBID_TEXT_EXTS:
                continue
            try:
                if p.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if not is_forced and b'\x00' in data[:8192]:
            continue
        text = data.decode('utf-8', errors='replace')
        for idx, pat in compiled:
            if pat.search(text):
                return idx
    return None


def _map_validator_error_to_public_code(raw_error: object) -> str:
    """Map validator/staging exceptions strictly to allowlisted fixed short codes."""
    text = str(raw_error or '')
    if not text:
        return 'type_c_bundle_rejected'
    if 'companion payload exceeds byte limit' in text:
        return 'type_c_companion_quota_exceeded'
    if 'dropped required SOTA' in text:
        return 'type_c_missing_baseline_sources'
    if 'enable_gpu=true' in text:
        return 'type_c_gpu_required'
    if 'enable_internet=false' in text:
        return 'type_c_internet_must_be_disabled'
    if 'Forbidden pattern' in text:
        return 'type_c_forbidden_pattern'
    if 'Declared code_file missing' in text or 'missing code_file' in text or 'Empty or unreadable code_file' in text or 'Unsupported code_file extension' in text or 'code_file is missing' in text or 'code_file escapes' in text:
        return 'type_c_missing_code_file'
    if 'lacks kernel-metadata.json' in text or 'kernel-metadata.json must be a JSON object' in text or 'kernel-metadata.json field' in text:
        return 'type_c_missing_metadata'
    if 'SyntaxError:' in text or 'IndentationError:' in text or 'Notebook missing cells list' in text or 'JSONDecodeError:' in text:
        return 'type_c_syntax_error'
    if 'Empty file inside bundle' in text:
        return 'type_c_empty_file'
    if 'Broken symlink inside bundle' in text:
        return 'type_c_broken_symlink'
    if 'companion directory omitted by Kaggle upload' in text:
        return 'type_c_hidden_companion_asset'
    return 'type_c_bundle_rejected'


def _read_bundle_metadata(root: Path) -> tuple[dict | None, str]:
    for prefix in ('', 'notebook/'):
        meta_path = root / f'{prefix}kernel-metadata.json'
        if meta_path.is_file():
            return read_object(meta_path, 'Type C metadata'), prefix
    return None, ''


def _read_baseline_enable_gpu(baseline: Path | None) -> bool:
    if baseline is None or not baseline.exists():
        return False
    meta, _ = _read_bundle_metadata(baseline)
    return bool(meta.get('enable_gpu', False)) if isinstance(meta, dict) else False


def _stage_asset_settings(source, account, approved, delivery):
    try:
        meta, _ = _read_bundle_metadata(source)
    except ValueError:
        return {}  # The staging validator reports invalid metadata.
    ids = (meta or {}).get('rsi_asset_ids', [])
    if (not isinstance(ids, list) or any(not isinstance(aid, str) or not aid or len(aid) > 512 for aid in ids)
            or len(set(ids)) != len(ids)):
        raise PlatformRejected('type_c_bundle_rejected', public_detail='type_c_missing_metadata')
    if delivery is None and not ids:
        return {}
    receipts = {row['asset_id']: row for row in delivery.ready_assets()} if delivery else {}
    dynamic, originals = {}, {}
    cap = delivery.rules['max_companion_bytes'] if delivery else None
    for aid in ids:
        receipt = receipts.get(aid)
        if not receipt:
            raise PlatformRejected('type_c_bundle_rejected', public_detail='type_c_asset_not_ready')
        route = receipt['kaggle_route']
        if route == 'companion':
            slot = Path(receipt['path']).name
            originals[slot] = str(delivery.visible / slot)
            cap = min(cap, receipt['companion_max_bytes'])
        elif route in ('round_native', 'frozen_native'):
            kind, ref = receipt['kaggle_source_kind'], receipt['kaggle_ref']
            declared = (meta or {}).get(kind)
            if (receipt['kaggle_account'] != account or not isinstance(declared, list)
                    or ref not in declared):
                raise PlatformRejected('type_c_bundle_rejected', public_detail='type_c_asset_route_mismatch')
            if ref not in (approved.get(kind) or []):
                dynamic.setdefault(kind, []).append(ref)
        else:
            raise PlatformRejected('type_c_bundle_rejected', public_detail='type_c_asset_original_forbidden')
    originals_by_size = {}
    for receipt in receipts.values():
        for name, file in receipt['files'].items():
            if file.get('digest') and not _is_attribution(Path(name)):
                originals_by_size.setdefault(file['size'], set()).add(file['digest'])
    return dict(round_asset_sources=dynamic, verified_originals=originals, max_companion_bytes=cap,
                original_digests={size: sorted(digests) for size, digests in originals_by_size.items()})


def _has_unrouted_original(upload, approved_slots, original_digests):
    for path in artifact_items(upload):
        if not path.is_file() or path.relative_to(upload).parts[0] in approved_slots:
            continue
        size = path.stat().st_size
        candidates = original_digests.get(str(size), ())
        for length in {len(digest) for digest in candidates}:
            with path.open('rb') as stream:
                if length == 40:
                    checksum = sha1(f"blob {size}\0".encode(), usedforsecurity=False)
                    digest = file_digest(stream, lambda: checksum).hexdigest()
                else:
                    digest = file_digest(stream, 'sha256').hexdigest()
            if digest in candidates:
                return True
    return False


def _call_with_transient_retry(fn):
    for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_platform_error(exc) or attempt >= len(_RETRY_BACKOFF_SECONDS):
                raise
            time.sleep(_RETRY_BACKOFF_SECONDS[attempt])


class KaggleProcess:
    def __init__(self, python, research_host, accounts_file=None, *, outbox, selection_evidence=None,
                 runner=subprocess.run, direct_zip_submit_timeout=300, csv_submit_timeout=120,
                 create_dataset_timeout=_CREATE_DATASET_TIMEOUT_SECONDS,
                 push_kernel_timeout=_PUSH_KERNEL_TIMEOUT_SECONDS,
                 default_timeout=45,
                 allowed_accounts=None,
                 locked_main_account='zhitaoz',
                 allow_main_account_explicit_ack=False, asset_delivery=None,
                 api_factory=None, owner_map=None):
        if accounts_file is None and api_factory is None:
            raise ValueError('accounts_file or api_factory is required')
        self.python = Path(python)
        self.kaggle_delivery_src = resolve_kaggle_delivery_src(research_host)
        self.research_host = (
            Path(research_host).resolve()
            if research_host is not None and str(research_host).strip()
            else self.kaggle_delivery_src
        )
        self.accounts_file = Path(accounts_file) if accounts_file is not None else None
        self.outbox = Path(outbox)
        self.selection_evidence, self.runner = selection_evidence, runner
        self.direct_zip_submit_timeout = float(direct_zip_submit_timeout)
        self.csv_submit_timeout = float(csv_submit_timeout)
        self.create_dataset_timeout = float(create_dataset_timeout)
        self.push_kernel_timeout = float(push_kernel_timeout)
        self.default_timeout = float(default_timeout)
        self.allowed_accounts = (
            frozenset(str(a).strip().lower() for a in allowed_accounts if str(a).strip())
            if allowed_accounts is not None
            else None
        )
        self.locked_main_account = str(locked_main_account or 'zhitaoz').strip().lower()
        self.allow_main_account_explicit_ack = bool(allow_main_account_explicit_ack)
        self.asset_delivery = asset_delivery
        self.api_factory = api_factory
        self.owner_map = {
            str(k).strip().lower(): str(v).strip().lower()
            for k, v in (owner_map or {}).items()
            if str(k).strip() and str(v).strip()
        }

    @staticmethod
    def _cap_timeout(base, row, *keys):
        if isinstance(row, dict):
            for key in keys:
                override = row.get(key)
                if type(override) in (int, float) and isfinite(override) and override > 0:
                    base = min(base, max(5.0, float(override)))
        return base

    def _timeout_for(self, operation, row):
        if operation in ('create_dataset', 'stage'):
            return self._cap_timeout(self.create_dataset_timeout, row, '_write_timeout_sec')
        if operation == 'visibility':
            return self._cap_timeout(max(_VISIBILITY_TIMEOUT_SECONDS, self.default_timeout), row, '_write_timeout_sec')
        if operation == 'push_kernel':
            return self._cap_timeout(max(self.push_kernel_timeout, self.default_timeout), row, '_write_timeout_sec')
        if operation == 'submit':
            kind = row.get('type') if isinstance(row, dict) else None
            base = self.direct_zip_submit_timeout if kind == 'direct_zip' else self.csv_submit_timeout
            return self._cap_timeout(base, row, '_submit_timeout_sec', '_write_timeout_sec')
        return self.default_timeout

    def _enforce_account_gate(self, account, entry=None):
        acct = str(account or '').strip().lower()
        if not acct:
            raise PlatformRejected('kaggle_account_credentials_unavailable')
        allowed = getattr(self, 'allowed_accounts', None)
        locked_main = str(getattr(self, 'locked_main_account', 'zhitaoz') or 'zhitaoz').strip().lower()
        explicit_ack = bool(getattr(self, 'allow_main_account_explicit_ack', False))
        if allowed is not None and acct not in allowed:
            raise PlatformRejected(f'kaggle_account_not_allowed:{acct}')
        resolved_owner = acct
        role = None
        if isinstance(entry, dict):
            for key in ('owner', 'username', 'kaggle_username', 'account'):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    resolved_owner = val.strip().lower()
                    break
            if isinstance(entry.get('role'), str):
                role = entry['role'].strip().lower()
        if allowed is not None and resolved_owner not in allowed and acct not in allowed:
            raise PlatformRejected(f'kaggle_account_not_allowed:{resolved_owner}')
        is_main = (acct == locked_main or resolved_owner == locked_main or role == 'main')
        if is_main and not explicit_ack:
            raise PlatformRejected('main_account_requires_explicit_ack')
        return resolved_owner

    def _lookup_account_profile(self, account):
        low = str(account or '').strip().lower()
        if self.accounts_file is None:
            if low in self.owner_map:
                return {'owner': self.owner_map[low]}
            raise KeyError(account)
        profiles = read_object(private_file(self.accounts_file), 'GPU16 Kaggle account profiles')['accounts']
        if isinstance(profiles, dict):
            if account in profiles:
                return profiles[account]
            for k, v in profiles.items():
                if str(k).strip().lower() == low:
                    return v
            for v in profiles.values():
                if isinstance(v, dict) and any(
                    str(v.get(key) or '').strip().lower() == low
                    for key in ('owner', 'username', 'kaggle_username', 'account')
                ):
                    return v
        elif isinstance(profiles, list):
            for entry in profiles:
                if not isinstance(entry, dict):
                    continue
                if any(
                    str(entry.get(key) or '').strip().lower() == low
                    for key in ('name', 'owner', 'username', 'kaggle_username', 'account')
                ):
                    return entry
        raise KeyError(account)

    def resolved_owner(self, account):
        gpu16_only()
        self._enforce_account_gate(account)
        try:
            entry = self._lookup_account_profile(account)
        except (OSError, ValueError, TypeError, KeyError):
            raise PlatformRejected('kaggle_account_credentials_unavailable') from None
        return self._enforce_account_gate(account, entry)

    def credentials(self, account):
        gpu16_only()
        # Gate BEFORE reading accounts_file or any token_file.
        self._enforce_account_gate(account)
        try:
            entry = self._lookup_account_profile(account)
        except (OSError, ValueError, TypeError, KeyError):
            raise PlatformRejected('kaggle_account_credentials_unavailable') from None
        # Re-check resolved owner & role from frozen pool BEFORE touching token_file (defeats alias binding to main).
        self._enforce_account_gate(account, entry)
        try:
            token_file = Path(entry['token_file'])
            if not token_file.is_absolute():
                raise ValueError
            token = private_file(token_file).read_text().strip()
            if not token or not token.isascii() or not token.isprintable() or any(ch.isspace() for ch in token):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError):
            raise PlatformRejected('kaggle_account_credentials_unavailable') from None
        return token

    def preflight(self, account):
        self.credentials(account)
        if not self.python.is_file() or not (self.kaggle_delivery_src / 'rsi_ml/type_c_validator.py').is_file():
            raise PlatformRejected('kaggle_sdk_or_research_host_unavailable')
        result = self._invoke('sdk_preflight', {}, authenticated=False)
        if result.get('status') != 'ready':
            raise PlatformRejected('kaggle_sdk_or_research_host_unavailable')

    @staticmethod
    def _handle_reply(reply, *, returncode=0):
        if not isinstance(reply, dict):
            raise ValueError
        if reply.get('rejection') in ('kaggle_account_identity_mismatch', 'external_source_inaccessible',
                                      'type_c_bundle_rejected', 'platform_kernel_version_changed',
                                      'kaggle_sdk_or_research_host_unavailable',
                                      'main_account_requires_explicit_ack'):
            public_detail = _validate_public_detail(reply.get('public_detail'))
            raise PlatformRejected(reply['rejection'], public_detail=public_detail)
        if reply.get('unavailable'):
            raise PlatformUnavailable(
                str(reply['unavailable']),
                precheck_only=bool(reply.get('precheck_only')),
            )
        if returncode:
            raise ValueError
        return reply

    def _invoke(self, operation, row, *, authenticated):
        gpu16_only()
        if self.api_factory is not None and operation != 'sdk_preflight':
            payload_row = {k: v for k, v in row.items() if not str(k).startswith('_')} if isinstance(row, dict) else row
            if authenticated:
                resolved_owner = self.resolved_owner(row['account'])
                if isinstance(payload_row, dict):
                    payload_row = {
                        **payload_row,
                        'expected_owner': resolved_owner,
                        'locked_main_account': str(getattr(self, 'locked_main_account', 'zhitaoz') or 'zhitaoz').strip().lower(),
                        'allow_main_account_explicit_ack': bool(getattr(self, 'allow_main_account_explicit_ack', False)),
                    }
                api = self.api_factory(row['account'])
                try:
                    reply = _sdk(operation, payload_row, api=api)
                except Exception as exc:
                    if _is_transient_platform_error(exc) or _exc_http_status(exc) is not None:
                        raise PlatformUnavailable(_unavailable_detail(f'kaggle_{operation}_unavailable', exc)) from None
                    raise
            elif operation == 'stage':
                reply = _stage_manual(payload_row) if payload_row.get('manual_stage') else _stage(payload_row)
            else:
                raise PlatformRejected('kaggle_sdk_or_research_host_unavailable')
            return self._handle_reply(reply)
        with tempfile.TemporaryDirectory(prefix='gen2-kaggle-') as home:
            env = download_environment(inherited={'HOME': home, 'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})
            env['KAGGLE_CONFIG_DIR'] = home
            env['TMPDIR'] = home
            payload_row = {k: v for k, v in row.items() if not str(k).startswith('_')} if isinstance(row, dict) else row
            if authenticated:
                resolved_owner = self.resolved_owner(row['account'])
                env['KAGGLE_API_TOKEN'] = self.credentials(row['account'])
                if isinstance(payload_row, dict):
                    payload_row = {
                        **payload_row,
                        'expected_owner': resolved_owner,
                        'locked_main_account': str(getattr(self, 'locked_main_account', 'zhitaoz') or 'zhitaoz').strip().lower(),
                        'allow_main_account_explicit_ack': bool(getattr(self, 'allow_main_account_explicit_ack', False)),
                    }
            root = Path(__file__).resolve().parents[2]
            bootstrap = ('import runpy, sys; from pathlib import Path; '
                         'sys.path[:0] = [sys.argv[2], str(Path(sys.argv[3]) / "integrations"), sys.argv[3]]; '
                         'runpy.run_module("integrations.gen2_ops.kaggle_account", run_name="__main__")')
            command = [str(self.python), '-I', '-B', '-c', bootstrap, operation, str(self.kaggle_delivery_src), str(root)]
            upload_ctx = (
                _staged_dataset_upload_dir(payload_row['dataset_dir'])
                if operation == 'create_dataset' and isinstance(payload_row, dict) and payload_row.get('dataset_dir')
                else nullcontext(None)
            )
            with upload_ctx as staged_dir:
                if staged_dir is not None and isinstance(payload_row, dict) and staged_dir != payload_row.get('dataset_dir'):
                    payload_row = {**payload_row, 'dataset_dir': staged_dir}
                try:
                    result = self.runner(command, input=json.dumps(payload_row, allow_nan=False), env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                         timeout=self._timeout_for(operation, row))
                except subprocess.TimeoutExpired:
                    raise PlatformUnavailable(f'kaggle_subprocess_timeout:{operation}') from None
                except OSError:
                    raise PlatformUnavailable('kaggle_subprocess_unavailable') from None
            try:
                reply = json.loads(result.stdout)
                return self._handle_reply(reply, returncode=result.returncode)
            except (ValueError, AttributeError) as error:
                if isinstance(error, PlatformRejected):
                    raise
                raise PlatformUnavailable('kaggle_subprocess_unavailable') from None

    def call(self, operation, row):
        data = self._invoke(operation, row, authenticated=True)
        if operation == 'selection' and self.selection_evidence and not data.get('confirmed_refs'):
            data = self._observed_selection(row, data)
        return data

    def _observed_selection(self, row, data):
        file = Path(self.selection_evidence)
        if not file.is_file():
            return data
        capture = read_object(file, 'Kaggle final selection observation')
        match = next((entry for entry in capture.get('accounts', []) if entry.get('account') == row['account']), {})
        evidence = match.get('evidence')
        if (capture.get('competition') != row['competition'] or match.get('source') != 'operator_platform_capture'
                or not isinstance(evidence, str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,256}', evidence)):
            return data
        try:
            at = utc_epoch(match.get('confirmed_at'))
        except ValueError:
            return data
        if at > datetime.now(timezone.utc).timestamp():
            return data
        # The SDK readback also proves each captured ref is scored on this exact account.
        refs = set(map(str, match.get('confirmed_refs', []))) & set(data.get('scored_refs', []))
        return dict(confirmed_refs=sorted(refs), confirmed_at=at, evidence=evidence)

    def stage(self, row, binding):
        if binding is None:
            owner = self.resolved_owner(row['account'])
            return self._invoke(
                'stage',
                {**row, 'owner': owner, 'outbox': str(self.outbox), 'manual_stage': True},
                authenticated=False,
            )
        task, config = binding.task, binding.task.type_c
        for key in ('smoke_entrypoint', 'smoke_sample'):
            if config[key] not in dict(binding.lock.files):
                raise PlatformRejected('type_c_smoke_not_frozen', public_detail='type_c_smoke_not_frozen')
        binding.lock.verify()
        stage_settings = dict(config)
        run_assets = {}
        if row.get('artifact_path'):
            run_assets = _stage_asset_settings(
                Path(row['artifact_path']), row['account'], config.get('approved_sources') or {},
                getattr(self, 'asset_delivery', None),
            )
        if 'require_baseline_sources' in row:
            stage_settings['require_baseline_sources'] = bool(row['require_baseline_sources'])
        prepared = self._invoke('stage', {**row, 'outbox': str(self.outbox), 'baseline': str(binding.t0),
                                'settings': stage_settings, 'run_assets': run_assets}, authenticated=False)
        kernel = Path(prepared['kernel_dir'])
        dataset = Path(prepared['dataset_dir']) if prepared.get('dataset_dir') else None
        with tempfile.TemporaryDirectory(prefix='gen2-type-c-smoke-') as directory:
            scratch = Path(directory)
            work = scratch / 'work'
            work.mkdir()
            script, sample = scratch / 'smoke.py', scratch / 'sample.csv'
            shutil.copyfile(local_path(binding.root, config['smoke_entrypoint']), script)
            shutil.copyfile(local_path(binding.root, config['smoke_sample']), sample)
            mounts = {'bundle': kernel, 'smoke': script, 'sample': sample}
            argv = ['/usr/bin/python3', '-I', '-B', '/smoke', '--bundle', '/bundle', '--sample', '/sample',
                    '--output', '/work/' + row['filename']]
            allowlist = [kernel]
            if dataset:
                setup = dataset.parent / 'mount_assets.py'
                if not setup.is_file():
                    raise PlatformRejected('type_c_staged_smoke_failed', public_detail='type_c_staged_smoke_failed')
                mounts['assets'] = dataset
                mounts['asset-setup'] = setup
                mounts['companion-smoke'] = Path(__file__).with_name('companion_smoke.py')
                allowlist.extend((dataset, setup))
                argv[3] = '/companion-smoke'
                argv.extend(('--assets', '/assets'))
            sandbox = Sandbox(SandboxConfig(work, scratch / 'state', mounts, home_allowlist=tuple(allowlist)))
            try:
                smoke_timeout = self._cap_timeout(
                    float(config.get('smoke_timeout_seconds', 90)), row, '_write_timeout_sec'
                )
                result = sandbox.run(argv, timeout=smoke_timeout)
            except subprocess.TimeoutExpired:
                raise PlatformRejected(
                    'type_c_staged_smoke_failed',
                    public_detail='type_c_staged_smoke_failed: timeout',
                ) from None
            except (OSError, ValueError, subprocess.SubprocessError):
                raise PlatformRejected(
                    'type_c_staged_smoke_failed',
                    public_detail='type_c_staged_smoke_failed',
                ) from None
            if result.returncode:
                raise PlatformRejected(
                    'type_c_staged_smoke_failed',
                    public_detail=f'type_c_staged_smoke_failed: rc={int(result.returncode)}',
                )
            try:
                output = local_path(work, row['filename'])
                binding.schema.check(output, development=False, expected=sample, limit=5, submission=True)
            except (OSError, ValueError, csv.Error, UnicodeDecodeError):
                raise PlatformRejected(
                    'type_c_staged_smoke_failed',
                    public_detail='type_c_staged_smoke_failed: schema_invalid',
                ) from None
        checks = {
            'static_check': 'passed',
            'candidate_replay': 'passed' if b'RSI_CANDIDATE_REPLAY passed' in result.stdout.splitlines() else 'not_run',
            'platform_verified': False,
        }
        if dataset:
            marker = b'RSI_COMPANION_SMOKE '
            line = next((line for line in result.stdout.splitlines() if line.startswith(marker)), None)
            if line is None:
                raise PlatformRejected('type_c_staged_smoke_failed', public_detail='type_c_staged_smoke_failed')
            checks['companion_assets'] = json.loads(line[len(marker):])
        return {**prepared, 'smoke_checks': checks}

    def asset_visibility(self, competition, account, kind, ref, timeout):
        row = dict(competition=competition, account=account, sources={kind: [ref]}, _write_timeout_sec=timeout)
        return self._invoke('visibility', row, authenticated=True).get('status') == 'ready'


def _stage(payload):
    _ensure_builtin_rsi_ml_on_syspath()
    from rsi_ml.mid_delivery import _check_kernel_source_size, _stage_dataset_and_kernel
    from rsi_ml.type_c_validator import validate_type_c_bundle

    config = payload['settings'] if isinstance(payload.get('settings'), dict) else {}
    run_assets = payload.get('run_assets') or {}
    source = Path(payload['artifact_path'])
    baseline = Path(payload['baseline']) if payload.get('baseline') else None
    try:
        baseline_enable_gpu = _read_baseline_enable_gpu(baseline)
    except ValueError:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_bundle_rejected'}
    effective_require_gpu = bool(config.get('require_gpu', False) or baseline_enable_gpu)
    require_sources_from = baseline if config.get('require_baseline_sources') else None
    forbid_patterns = config.get('forbid_patterns')
    options = dict(forbid_patterns=forbid_patterns,
                   require_sources_from=require_sources_from,
                   require_gpu=effective_require_gpu)

    # Pre-staging metadata, privacy, and source allowlist checks (fail before staging unauthorized sources).
    try:
        source_meta, source_prefix = _read_bundle_metadata(source)
    except ValueError:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_missing_metadata'}
    if source_meta is None:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_missing_metadata'}
    if source_meta.get('is_private') is not True:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_not_private'}
    allowed = dict(config.get('approved_sources') or {})
    for kind, refs in (run_assets.get('round_asset_sources') or {}).items():
        allowed[kind] = [*(allowed.get(kind) or []), *refs]
    _, pre_source_err = _check_sources_approved(source_meta, allowed)
    if pre_source_err is not None:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': pre_source_err}

    code_file_name = source_meta.get('code_file')
    force_rel = f"{source_prefix}{code_file_name.strip()}" if isinstance(code_file_name, str) and code_file_name.strip() else None
    if _scan_forbidden_patterns_in_dir(source, [r"""(?:^|[\s:'"=(,\[]|file://)\\?/assets(?:\\?/|['"])"""],
                                       force_rel=force_rel):
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_local_asset_path'}
    forbid_rule_idx = _scan_forbidden_patterns_in_dir(source, forbid_patterns, force_rel=force_rel)
    if forbid_rule_idx is not None:
        return {
            'rejection': 'type_c_bundle_rejected',
            'public_detail': f'type_c_forbidden_pattern: rule#{forbid_rule_idx}',
        }

    source_check = validate_type_c_bundle(source, **options)
    if not source_check['valid']:
        return {
            'rejection': 'type_c_bundle_rejected',
            'public_detail': _map_validator_error_to_public_code(source_check.get('error')),
        }

    staging = Path(payload['outbox']) / payload['id']
    item = dict(key=payload['id'], run_item_id=payload['id'], bundle_dir=str(source),
                bundle_fingerprint=payload['artifact_sha'])
    max_source_bytes = int(config.get('max_kernel_source_bytes', 950_000) or 0)
    settings = dict(competition=payload['competition'], prefix='gen2',
                    max_kernel_source_bytes=max_source_bytes, companion_staged_smoke=True,
                    max_companion_bytes=run_assets.get('max_companion_bytes'),
                    verified_originals=run_assets.get('verified_originals') or {})
    staging.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        cleanup.callback(shutil.rmtree, staging, ignore_errors=True)
        try:
            upload, kernel, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, staging, payload['account'])
            if upload:
                for slot in settings['verified_originals']:
                    for directory, _, _ in os.walk(upload / slot):
                        # Copying an original preserves its read-only delivery directory mode.
                        # Staging must still be replaceable when this candidate is retried.
                        path = Path(directory)
                        path.chmod(path.stat().st_mode | 0o200)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, SyntaxError) as exc:
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': _map_validator_error_to_public_code(f'{type(exc).__name__}: {exc}'),
            }

        # Scan both staged kernel and companion upload directory for forbid_patterns on plain-text assets.
        for scan_dir, scan_force in (
            (kernel, code_file_name.strip() if isinstance(code_file_name, str) and code_file_name.strip() else None),
            (upload, None),
        ):
            if scan_dir is None:
                continue
            matched_rule = _scan_forbidden_patterns_in_dir(scan_dir, forbid_patterns, force_rel=scan_force)
            if matched_rule is not None:
                return {
                    'rejection': 'type_c_bundle_rejected',
                    'public_detail': f'type_c_forbidden_pattern: rule#{matched_rule}',
                }

        checked = validate_type_c_bundle(kernel, **options)
        if not checked['valid']:
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': _map_validator_error_to_public_code(checked.get('error')),
            }

        try:
            meta = read_object(kernel / 'kernel-metadata.json', 'staged Type C metadata')
        except ValueError:
            return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_missing_metadata'}

        staged_code_file = str(meta.get('code_file') or '').strip()
        if max_source_bytes > 0 and staged_code_file:
            staged_code_path = kernel / staged_code_file
            if staged_code_path.is_file():
                staged_size = staged_code_path.stat().st_size
                if staged_size > max_source_bytes:
                    return {
                        'rejection': 'type_c_bundle_rejected',
                        'public_detail': f'type_c_source_too_large: {staged_size} > {max_source_bytes}',
                    }
        try:
            _check_kernel_source_size(kernel, settings)
            artifact_items(kernel)
            if upload:
                artifact_items(upload)
                if run_assets.get('original_digests') and _has_unrouted_original(
                    upload, settings['verified_originals'], run_assets['original_digests']
                ):
                    return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_asset_original_forbidden'}
        except (RuntimeError, ValueError):
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': 'type_c_bundle_rejected',
            }

        if meta.get('is_private') is not True:
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': 'type_c_not_private',
            }
        sources, post_source_err = _check_sources_approved(
            meta,
            allowed,
            companion_dataset_ref=dataset_ref,
        )
        if post_source_err is not None:
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': post_source_err,
            }
        cleanup.pop_all()
        return {'kernel_ref': kernel_ref, 'kernel_dir': str(kernel), 'sources': sources,
                'dataset_ref': dataset_ref, 'dataset_dir': str(upload) if upload else None}


def _stage_manual(payload):
    """Stage a manual Harvest Type C bundle into the private outbox without requiring a Gen2 validation lock."""
    _ensure_builtin_rsi_ml_on_syspath()
    from rsi_ml.mid_delivery import _check_kernel_source_size, _stage_dataset_and_kernel

    source = Path(payload['artifact_path'])
    try:
        source_meta, _ = _read_bundle_metadata(source)
    except ValueError:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_missing_metadata'}
    if source_meta is None:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_missing_metadata'}
    if source_meta.get('is_private') is not True:
        return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_not_private'}

    staging = Path(payload['outbox']) / payload['id']
    owner = str(payload.get('owner') or payload['account']).strip().lower()
    item = dict(
        key=payload['id'],
        run_item_id=payload['id'],
        bundle_dir=str(source),
        bundle_fingerprint=payload['artifact_sha'],
    )
    settings = dict(
        competition=payload['competition'],
        prefix=str(payload.get('prefix') or 'hv'),
        max_kernel_source_bytes=int(payload.get('max_kernel_source_bytes', 950_000) or 0),
    )
    staging.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        cleanup.callback(shutil.rmtree, staging, ignore_errors=True)
        try:
            upload, kernel, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, staging, owner)
            meta = read_object(kernel / 'kernel-metadata.json', 'staged Type C metadata')
            if meta.get('is_private') is not True:
                return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_not_private'}
            _check_kernel_source_size(kernel, settings)
            artifact_items(kernel)
            if upload:
                artifact_items(upload)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError, SyntaxError) as exc:
            return {
                'rejection': 'type_c_bundle_rejected',
                'public_detail': _map_validator_error_to_public_code(f'{type(exc).__name__}: {exc}'),
            }
        sources = {
            kind: [
                str(ref).strip() for ref in (meta.get(kind) or [])
                if isinstance(ref, str) and ref.strip()
                and not (kind == 'dataset_sources' and dataset_ref and ref.strip().lower() == dataset_ref.lower())
            ]
            for kind in ('dataset_sources', 'model_sources', 'kernel_sources')
        }
        cleanup.pop_all()
        return {
            'kernel_ref': kernel_ref,
            'kernel_dir': str(kernel),
            'sources': sources,
            'dataset_ref': dataset_ref,
            'dataset_dir': str(upload) if upload else None,
        }


def _submissions(api, competition, *, incomplete=None):
    page_size = 50
    token = None
    page_number = 1
    seen_refs = set()
    for _ in range(50):
        if token is not None:
            page = api.competition_submissions(competition, page_token=token, page_size=page_size)
        elif page_number > 1:
            try:
                page = api.competition_submissions(competition, page_number=page_number, page_size=page_size)
            except TypeError:
                if incomplete is not None:
                    incomplete.append('page_number_unsupported')
                return
        else:
            try:
                page = api.competition_submissions(competition, page_token=None, page_size=page_size)
            except TypeError:
                page = api.competition_submissions(competition, page_size=page_size)
        if page is None:
            if incomplete is not None:
                incomplete.append('none_page')
            return
        if isinstance(page, list):
            items = [entry for entry in page if entry is not None]
            if not items:
                return
            new_count = 0
            for entry in items:
                ref = entry.get('ref') if isinstance(entry, dict) else getattr(entry, 'ref', None)
                key = str(ref) if ref is not None else None
                if key is not None:
                    if key in seen_refs:
                        continue
                    seen_refs.add(key)
                new_count += 1
                yield entry
            if new_count == 0:
                if incomplete is not None:
                    incomplete.append('repeated_page')
                return
            if len(page) < page_size:
                return
            page_number += 1
            continue
        entries = getattr(page, 'submissions', None)
        if not isinstance(entries, list):
            if incomplete is not None:
                incomplete.append('missing_submissions_field')
            return
        yield from (entry for entry in entries if entry is not None)
        next_token = getattr(page, 'next_page_token', None)
        if not next_token:
            return
        if next_token == token:
            if incomplete is not None:
                incomplete.append('repeated_page_token')
            return
        token = next_token
    if incomplete is not None:
        incomplete.append('page_cap_reached')


def _state(value):
    raw_name = getattr(value, 'name', value)
    raw = str(raw_name).upper()
    if any(name in raw for name in ('ERROR', 'FAIL', 'CANCEL', 'DELET')):
        return 'failed'
    if any(name in raw for name in ('COMPLET', 'READY', 'SUCCESS')):
        return 'ready'
    return 'pending'


def _default_field(obj, *names, default=None):
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _verify_api_owner(api, expected_owner: str | None) -> str | None:
    want = str(expected_owner or '').strip().lower()
    if not want:
        return None
    get_cfg = getattr(api, 'get_config_value', None)
    raw = get_cfg(getattr(api, 'CONFIG_NAME_USER', 'username')) if callable(get_cfg) else None
    actual = str(raw).strip().lower() if raw is not None else ''
    return None if actual and actual == want else 'kaggle_account_identity_mismatch'


def _iter_owned_submissions(api, competition: str, *, field, expected_owner: str | None = None, incomplete=None):
    want_owner = str(expected_owner or '').strip().lower()
    want_comp = str(competition or '').strip().lower()
    for submission in _submissions(api, competition, incomplete=incomplete):
        sub_comp = str(field(submission, 'competition', 'competition_ref', default='') or '').strip().lower()
        if sub_comp and want_comp and sub_comp != want_comp:
            continue
        sub_owner = str(field(submission, 'kaggle_owner', 'account', 'owner', 'submitted_by', 'submittedBy', default='') or '').strip().lower()
        if sub_owner and want_owner and sub_owner != want_owner:
            continue
        yield submission


def reconcile_submission_detail(api, competition: str, message: str, *, field=None, expected_owner: str | None = None) -> dict:
    """Read-only submission reconcile by exact (account, competition, message); never fabricates absent/unconsumed."""
    if _verify_api_owner(api, expected_owner) is not None:
        return {'ref': None, 'status': 'mismatch', 'reason': 'kaggle_account_identity_mismatch'}
    if not isinstance(message, str) or not message:
        return {'ref': None, 'status': 'unknown', 'reason': 'missing_submission_message'}
    get_field = field or _default_field

    def _scan():
        incomplete = []
        for sub in _iter_owned_submissions(api, competition, field=get_field, expected_owner=expected_owner, incomplete=incomplete):
            if get_field(sub, 'description', 'message') == message:
                ref = get_field(sub, 'ref') or None
                return {'ref': ref} if ref else {'ref': None, 'status': 'pending', 'reason': 'matched_submission_without_ref'}
        if incomplete:
            return {'ref': None, 'status': 'unknown', 'reason': f'submission_list_incomplete:{incomplete[0]}'}
        return {'ref': None, 'status': 'unknown', 'reason': 'kaggle_sdk_cannot_prove_absent_or_unconsumed_quota'}

    return _call_with_transient_retry(_scan)


def poll_submission_score(api, competition: str, ref: str, *, field=None, expected_owner: str | None = None) -> dict:
    """Read-only score lookup for one submission ref filtered by (account, competition)."""
    if _verify_api_owner(api, expected_owner) is not None:
        return {'status': 'mismatch', 'reason': 'kaggle_account_identity_mismatch'}
    get_field = field or _default_field
    want_ref = str(ref or '')

    def _scan():
        for sub in _iter_owned_submissions(api, competition, field=get_field, expected_owner=expected_owner):
            if str(get_field(sub, 'ref', default='')) != want_ref:
                continue
            raw_st = str(get_field(sub, 'status', default='') or '')
            err_desc = str(get_field(sub, 'error_description', 'errorDescription', default='') or '').strip()
            state = _state(raw_st)
            raw_score = get_field(sub, 'public_score', 'publicScore')
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                score = None
            scored = state == 'ready' and score is not None and isfinite(score)
            status = 'scored' if scored else ('failed' if (state in ('failed', 'ready') or err_desc) else 'pending')
            return {'ref': want_ref, 'status': status, 'public_score': score if scored else None, 'raw_status': raw_st, 'error_description': err_desc}
        return {}

    return _call_with_transient_retry(_scan)


def submit_submission_once(
    api, *, competition: str, message: str, is_type_c: bool, artifact_path: str = '',
    kernel_ref: str | None = None, kernel_version: int | None = None, filename: str = 'submission.csv',
    verify_private=None, field=None, expected_owner: str | None = None,
) -> dict:
    """Execute one Kaggle submission call and reconcile once if ref missing; pre_create_failed only on SDK upload proof."""
    if _verify_api_owner(api, expected_owner) is not None:
        return {'rejection': 'kaggle_account_identity_mismatch'}
    get_field = field or _default_field
    if is_type_c:
        if callable(verify_private):
            verify_private(api, kernel_ref, kernel_version)
        result = api.competition_submit_code(
            file_name=filename, message=message, competition=competition,
            kernel=kernel_ref, kernel_version=kernel_version, quiet=True,
        )
    else:
        result = api.competition_submit(file_name=artifact_path, message=message, competition=competition, quiet=True)
    ref = get_field(result, 'ref')
    if not ref:
        upload_failed_msg = getattr(api, 'COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE', 'Could not submit to competition')
        msg = str(get_field(result, 'message', default='') or '')
        if msg and msg == upload_failed_msg:
            return {'status': 'failed_pre_create', 'pre_create_failed': True, 'reason': 'kaggle_upload_failed_before_create', 'detail': msg}
        ref = reconcile_submission_detail(api, competition, message, field=get_field, expected_owner=expected_owner).get('ref')
    return {'ref': ref}


def reconcile_kernel_push_status(
    api, *, kernel_ref: str, expected_owner: str | None = None, kernel_id: int | None = None,
    expected_version: int | None = None, field=None, get_metadata=None,
) -> dict:
    """Read-only reconciliation for one kernel push by exact (owner, kernel_ref[, kernel_id])."""
    if _verify_api_owner(api, expected_owner) is not None:
        return {'status': 'mismatch', 'version': 0, 'reason': 'kaggle_account_identity_mismatch'}
    ref = str(kernel_ref or '').strip()
    owner, _, slug = ref.partition('/')
    if not owner or not slug:
        return {'status': 'unknown', 'version': 0, 'reason': 'invalid_kernel_ref'}
    if expected_owner and owner.strip().lower() != str(expected_owner).strip().lower():
        return {'status': 'mismatch', 'version': 0, 'reason': 'kernel_owner_mismatch'}
    get_field = field or _default_field

    def _from_entry(entry) -> dict:
        ret_ref = str(get_field(entry, 'ref', 'slug', default='') or '').strip()
        if ret_ref and ret_ref.lower() != ref.lower():
            return {'status': 'mismatch', 'version': 0, 'reason': 'kernel_ref_mismatch'}
        kid = _extract_positive_int(entry, 'id', 'kernel_id', 'kernelId')
        if kernel_id and kid and kid != kernel_id:
            return {'status': 'mismatch', 'version': 0, 'reason': 'kernel_id_mismatch'}
        ver = _extract_kernel_version(entry, get_field)
        if ver > 0:
            if expected_version is not None and ver != expected_version:
                return {'status': 'mismatch', 'version': ver, 'reason': 'platform_kernel_version_changed'}
            return {'status': 'found', 'version': ver, **({'kernel_id': kid} if kid else {})}
        return {'status': 'unversioned', 'version': 0, 'exists': True, 'reason': 'kernel_draft_no_version', **({'kernel_id': kid} if kid else {})}

    def _err_unknown(exc: Exception, tag: str) -> dict:
        if _is_transient_platform_error(exc):
            return {'status': 'unknown', 'version': 0, 'unavailable': _unavailable_detail('kaggle_transport_unavailable', exc), 'reason': 'kaggle_transport_unavailable'}
        return {'status': 'unknown', 'version': 0, 'reason': _unavailable_detail(tag, exc)}

    metadata, get_code = None, None
    if callable(get_metadata):
        try:
            metadata = _call_with_transient_retry(lambda: get_metadata(api, ref))
        except Exception as exc:
            get_code = _exc_http_status(exc)
            if _is_transient_platform_error(exc) or get_code not in (403, 404):
                return _err_unknown(exc, 'kaggle_kernel_metadata_error')
    if metadata is not None:
        return _from_entry(metadata)
    try:
        outcome, entry = _probe_owner_kernel_via_list(api, ref, get_field, bound_id=kernel_id)
    except Exception as list_exc:
        return _err_unknown(list_exc, 'kaggle_kernel_list_error')
    if outcome == 'found' and entry is not None:
        return _from_entry(entry)
    if outcome in ('ambiguous', 'unsupported') or get_code == 403:
        return {'status': 'unknown', 'version': 0, 'reason': f'kaggle_kernel_probe_{outcome}'}
    return {'status': 'absent', 'version': 0, 'exists': False, 'reason': 'kernel_not_found'}


def _sdk(operation, row, *, api=None):
    _ensure_builtin_rsi_ml_on_syspath()
    if api is None:
        from kaggle import api
    from rsi_ml.mid_quota import _field, resolve_mid_quota
    from rsi_ml.mid_publisher import _fetch_owner_kernel_metadata, _verify_owner_kernel_private

    def _read_authenticated_user():
        raw_user = api.get_config_value(api.CONFIG_NAME_USER)
        return str(raw_user).strip() if raw_user is not None else ''

    user = _read_authenticated_user()
    if not user:
        authenticate = getattr(api, 'authenticate', None)
        if callable(authenticate):
            for delay in _RETRY_BACKOFF_SECONDS:
                time.sleep(delay)
                try:
                    authenticate()
                except Exception as exc:
                    if not _is_transient_transport_error(exc):
                        break
                user = _read_authenticated_user()
                if user:
                    break
    if not user:
        return {'unavailable': 'kaggle_identity_probe_unavailable'}
    expected_owner = str(row.get('expected_owner') or row['account']).strip().lower()
    if user.lower() != expected_owner:
        return {'rejection': 'kaggle_account_identity_mismatch'}
    locked_main = str(row.get('locked_main_account') or 'zhitaoz').strip().lower()
    if user.lower() == locked_main and not bool(row.get('allow_main_account_explicit_ack', False)):
        return {'rejection': 'main_account_requires_explicit_ack'}
    competition = row['competition']

    def reconcile_detail():
        return reconcile_submission_detail(api, competition, row['message'], field=_field, expected_owner=expected_owner)

    def reconcile():
        return reconcile_detail().get('ref')

    if operation == 'quota':
        try:
            result = _call_with_transient_retry(
                lambda: resolve_mid_quota(
                    competition,
                    api=api,
                    settings=dict(enabled=True, reserve_final=row['reserve_final'], is_kernels_only=row['type'] == 'type_c',
                                  claim_messages=row.get('claim_messages')),
                )
            )
        except Exception as exc:
            if _is_transient_platform_error(exc):
                return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', exc)}
            raise
        return {key: result[key] for key in ('competition', 'source', 'status', 'remaining_today', 'used_today',
                'daily_limit', 'max_mid', 'is_kernels_only', 'submissions_disabled', 'counted_messages', 'claim_days') if key in result}
    if operation == 'create_dataset':
        return _create_dataset_once(api, row, _field)
    if operation == 'dataset_status':
        return _dataset_status(api, row, _field)
    if operation == 'visibility':
        sources = row['sources']
        tasks = [
            ('dataset', ref) for ref in dict.fromkeys(sources.get('dataset_sources') or ())
        ] + [
            ('model', ref) for ref in dict.fromkeys(sources.get('model_sources') or ())
        ] + [
            ('kernel', ref) for ref in dict.fromkeys(sources.get('kernel_sources') or ())
        ]
        if not tasks:
            return {'status': 'ready'}

        def _check_one(kind, ref):
            if kind == 'dataset':
                return bool(_field(_call_with_transient_retry(
                    lambda: api.dataset_list_files(ref, page_size=1)
                ), 'dataset_files', 'files'))
            if kind == 'model':
                if len(ref.split('/')) >= 5:
                    files = _call_with_transient_retry(
                        lambda: api.model_instance_version_files(ref, page_size=1)
                    )
                else:
                    files = _call_with_transient_retry(
                        lambda: api.model_instance_files(ref, page_size=1)
                    )
                return bool(_field(files, 'files'))
            return bool(_call_with_transient_retry(
                lambda: _visible_kernel_source(api, ref, _fetch_owner_kernel_metadata)
            ))

        workers = min(_VISIBILITY_MAX_WORKERS, len(tasks))
        try:
            if workers == 1:
                kind, ref = tasks[0]
                if not _check_one(kind, ref):
                    return {'rejection': 'external_source_inaccessible'}
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(_check_one, kind, ref): (kind, ref) for kind, ref in tasks}
                    for fut in as_completed(futures):
                        if not fut.result():
                            return {'rejection': 'external_source_inaccessible'}
        except (ValueError, PermissionError):
            return {'rejection': 'external_source_inaccessible'}
        except Exception as exc:
            if _is_transient_transport_error(exc):
                return {'unavailable': f'kaggle_visibility_transport_unavailable:{type(exc).__name__}'}
            status_code = getattr(exc, 'status', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
            if status_code in (401, 403, 404):
                return {'rejection': 'external_source_inaccessible'}
            raise
        return {'status': 'ready'}
    if operation == 'push_kernel':
        push_kwargs = {}
        remote_timeout = row.get('session_timeout_seconds')
        if type(remote_timeout) is int and remote_timeout > 0:
            push_kwargs['timeout'] = str(remote_timeout)
        try:
            result = api.kernels_push(row['kernel_dir'], **push_kwargs)
        except Exception as exc:
            code = _exc_http_status(exc)
            if _is_transient_platform_error(exc):
                return {'unavailable': _unavailable_detail('kaggle_push_kernel_transport_unavailable', exc)}
            if code is not None:
                return {'unavailable': _unavailable_detail('kaggle_push_kernel_http_error', exc)}
            raise
        err = _field(result, 'error')
        if err:
            return {'unavailable': f'kaggle_push_kernel_error:{str(err)[:200]}'}
        reply = {'version': _extract_kernel_version(result, _field)}
        kernel_id = _extract_positive_int(result, 'kernel_id', 'kernelId')
        if kernel_id:
            reply['kernel_id'] = kernel_id
        return reply
    if operation == 'kernel_status':
        return _kernel_status(api, row, _field, _fetch_owner_kernel_metadata, _verify_owner_kernel_private)
    if operation == 'reconcile':
        try:
            return reconcile_detail()
        except Exception as exc:
            if _is_transient_platform_error(exc):
                return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', exc)}
            raise
    if operation == 'submit':
        return submit_submission_once(
            api,
            competition=competition,
            message=row['message'],
            is_type_c=row['type'] == 'type_c',
            artifact_path=row.get('artifact_path', ''),
            kernel_ref=row.get('kernel_ref'),
            kernel_version=row.get('kernel_version'),
            filename=row.get('filename', 'submission.csv'),
            verify_private=_verify_owner_kernel_private,
            field=_field,
            expected_owner=expected_owner,
        )

    if operation == 'score':
        try:
            res = poll_submission_score(api, competition, row['ref'], field=_field, expected_owner=expected_owner)
            return {k: res[k] for k in ('ref', 'status', 'public_score') if k in res}
        except Exception as exc:
            if _is_transient_platform_error(exc):
                return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', exc)}
            raise

    def _scan_submissions():
        successes, selected = [], []
        observed_selection_field = False
        for submission in _submissions(api, competition):
            ref = str(_field(submission, 'ref', default=''))
            state = _state(_field(submission, 'status'))
            raw = _field(submission, 'public_score', 'publicScore')
            try:
                score = float(raw)
            except (TypeError, ValueError):
                score = None
            scored = state == 'ready' and score is not None and isfinite(score)
            if operation == 'selection' and scored:
                successes.append(ref)
                flag = _field(submission, 'isSelectedForFinalScoring', 'is_selected_for_final_scoring')
                observed_selection_field |= type(flag) is bool
                if flag is True:
                    selected.append(ref)
        if operation == 'selection':
            data = dict(scored_refs=successes)
            if observed_selection_field:
                data.update(confirmed_refs=selected, confirmed_at=datetime.now(timezone.utc).timestamp(),
                            evidence='Kaggle account submission selection field')
            return data
        return {}

    try:
        return _call_with_transient_retry(_scan_submissions)
    except Exception as exc:
        if _is_transient_transport_error(exc):
            return {'unavailable': f'kaggle_transport_unavailable:{type(exc).__name__}'}
        raise


def _visible_kernel_source(api, ref, get_metadata):
    owner, slug, version = api.parse_kernel_string(ref)
    if not version:
        return get_metadata(api, f'{owner}/{slug}') is not None
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug, request.version_label = owner, slug, version
    with api.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.get_kernel(request).metadata is not None


class _CreateDatasetPrecheckError(RuntimeError):
    def __init__(self, cause: BaseException, *, exists: bool = False, dataset_id: int = 0):
        super().__init__(str(cause))
        self.cause = cause
        self.exists = bool(exists)
        self.dataset_id = int(dataset_id) if dataset_id else 0


def _restore_attr(obj, name, had_instance_attr, original):
    if original is None:
        return
    if had_instance_attr:
        setattr(obj, name, original)
    else:
        try:
            delattr(obj, name)
        except AttributeError:
            pass


def _kaggle_sdk_ignores_root_entry(entry: Path) -> bool:
    """Match Kaggle SDK 2.2.4 upload_files() root-level metadata and ignore filtering."""
    name = entry.name
    if name in _KAGGLE_SDK_IGNORED_ROOT_NAMES:
        return True
    is_dir = entry.is_dir()
    if not (is_dir or entry.is_file()):
        return True
    match_path = f'{name}/' if is_dir else name
    for pattern in _KAGGLE_SDK_DEFAULT_IGNORE_PATTERNS:
        if pattern.endswith('/') and not is_dir:
            continue
        if fnmatch.fnmatch(match_path, pattern):
            return True
    return False


def _single_top_level_subdir(src_dir: Path) -> str | None:
    """Return the sole uploadable top-level subdir name under Kaggle SDK 2.2.4 filtering."""
    if not src_dir.is_dir():
        return None
    if (src_dir / _DATASET_LAYOUT_MANIFEST_NAME).exists():
        return None
    entries = [p for p in src_dir.iterdir() if not _kaggle_sdk_ignores_root_entry(p)]
    if len(entries) == 1 and entries[0].is_dir() and not entries[0].is_symlink():
        return entries[0].name
    return None


def _link_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


@contextmanager
def _staged_dataset_upload_dir(dataset_dir):
    """Stage a single-subdir companion dataset in an isolated temp dir with _rsi_layout_manifest.json.

    Kaggle's ``dataset_create_new(..., dir_mode='zip')`` flattens/strips the sole top-level directory
    when a dataset root has only one subdirectory besides ``dataset-metadata.json``. Adding a small
    root-level manifest in a disposable upload staging dir preserves the directory layout without
    mutating the frozen source directory or overwriting any existing manifest.
    """
    src_dir = Path(dataset_dir)
    single_subdir = _single_top_level_subdir(src_dir)
    if single_subdir is None:
        yield str(src_dir)
        return
    try:
        tmp_ctx = tempfile.TemporaryDirectory(prefix='.gen2-kaggle-upload-', dir=str(src_dir.parent))
    except OSError:
        tmp_ctx = tempfile.TemporaryDirectory(prefix='gen2-kaggle-upload-')
    with tmp_ctx as tmp_name:
        stage_dir = Path(tmp_name)
        for child in src_dir.iterdir():
            dst = stage_dir / child.name
            if child.is_dir() and not child.is_symlink():
                shutil.copytree(child, dst, copy_function=_link_or_copy)
            else:
                _link_or_copy(str(child), str(dst))
        manifest = {
            'schema': 'gen2-kaggle-layout-manifest-v1',
            'purpose': 'preserve_single_top_level_directory_under_kaggle_zip',
            'top_level_dirs': [single_subdir],
        }
        (stage_dir / _DATASET_LAYOUT_MANIFEST_NAME).write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + '\n',
            encoding='utf-8',
        )
        yield str(stage_dir)


def _create_dataset_once(api, row, field):
    """Preserve resumable uploads while enforcing single-shot CreateDataset RPC and strict absent-only precheck."""
    dataset_dir = Path(row['dataset_dir'])
    # Match the SDK ZIP rules used by rsi_ml.mid_delivery without requiring its
    # source tree in the uploader. Existing outbox entries can predate staging checks.
    for asset in dataset_dir.rglob('*'):
        omitted = asset.name == '.git' or (
            asset.name in {'.cache', '.huggingface'} and len(asset.relative_to(dataset_dir).parts) <= 2
        )
        if omitted and asset.is_dir():
            return {'rejection': 'type_c_bundle_rejected', 'public_detail': 'type_c_hidden_companion_asset'}
    obj_dict = getattr(api, '__dict__', {})
    had_retry = 'with_retry' in obj_dict
    orig_with_retry = getattr(api, 'with_retry', None)
    had_status = 'dataset_status' in obj_dict
    orig_status = getattr(api, 'dataset_status', None)
    expected_owner = str(row.get('expected_owner') or row.get('account') or '').strip().lower()
    if 'allow_precheck_403_absent' in row:
        allow_403_absent = bool(row['allow_precheck_403_absent']) and not row.get('dataset_confirmed')
    else:
        allow_403_absent = dataset_upload_not_started(row)

    if callable(orig_with_retry):
        def _single_create_with_retry(func, *args, **kwargs):
            if getattr(func, '__name__', '') == 'create_dataset':
                return func
            return orig_with_retry(func, *args, **kwargs)
        api.with_retry = _single_create_with_retry

    if callable(orig_status):
        def _strict_precheck_status(ref, *args, **kwargs):
            status_exc = None
            try:
                return orig_status(ref, *args, **kwargs)
            except Exception as exc:
                status_exc = exc
            code = _exc_http_status(status_exc)
            if code == 404:
                raise status_exc
            if code == 403:
                try:
                    outcome, entry = _probe_owner_dataset_via_list(
                        api, ref, field, bound_id=row.get('dataset_id'), expected_owner=expected_owner
                    )
                except Exception as list_exc:
                    raise _CreateDatasetPrecheckError(list_exc) from None
                if outcome == 'found':
                    raise _CreateDatasetPrecheckError(
                        status_exc,
                        exists=True,
                        dataset_id=_extract_positive_int(entry, 'id', 'dataset_id'),
                    ) from None
                if outcome == 'absent' and allow_403_absent:
                    raise status_exc
            raise _CreateDatasetPrecheckError(status_exc) from None
        api.dataset_status = _strict_precheck_status

    try:
        with _staged_dataset_upload_dir(row['dataset_dir']) as upload_dir:
            upload = api.dataset_create_new(
                upload_dir, public=False, quiet=True, convert_to_csv=False, dir_mode='zip'
            )
    except _CreateDatasetPrecheckError as precheck_err:
        if precheck_err.exists:
            reply = {'created': False, 'exists': True, 'dataset_confirmed': True}
            if precheck_err.dataset_id:
                reply['dataset_id'] = precheck_err.dataset_id
            return reply
        return {
            'unavailable': _unavailable_detail('kaggle_create_dataset_precheck_unavailable', precheck_err.cause),
            'precheck_only': True,
        }
    except Exception as exc:
        code = _exc_http_status(exc)
        if _is_transient_platform_error(exc):
            return {'unavailable': _unavailable_detail('kaggle_create_dataset_transport_unavailable', exc)}
        if code is not None:
            return {'unavailable': _unavailable_detail('kaggle_create_dataset_http_error', exc)}
        raise
    finally:
        _restore_attr(api, 'with_retry', had_retry, orig_with_retry)
        _restore_attr(api, 'dataset_status', had_status, orig_status)

    err = field(upload, 'error')
    if err:
        return {'unavailable': f'kaggle_create_dataset_error:{str(err)[:200]}'}
    reply = {'created': True}
    dataset_id = _extract_positive_int(upload, 'id', 'dataset_id', 'datasetId')
    if dataset_id:
        reply['dataset_id'] = dataset_id
    return reply


def _extract_positive_int(obj, *names) -> int:
    for name in names:
        raw = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0


def _nonempty_str(obj, *names) -> str:
    for name in names:
        raw = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ''


def _is_anonymous_private_entry(entry) -> bool:
    ref_val = _nonempty_str(entry, 'ref')
    slug_val = _nonempty_str(entry, 'slug')
    if not ref_val and not slug_val:
        return True
    title = _nonempty_str(entry, 'title').lower()
    if title.startswith('[private'):
        return True
    return False


def _entry_matches_ref(entry, owner: str, slug: str, *, bound_id: int | None = None) -> bool:
    if bound_id:
        entry_id = _extract_positive_int(entry, 'id', 'kernel_id', 'dataset_id')
        if entry_id == bound_id:
            return True
    target = f'{owner}/{slug}'.lower()
    owner_low = owner.lower()
    slug_low = slug.lower()
    owner_hint = _nonempty_str(entry, 'owner_ref', 'ownerRef', 'author', 'creator_url', 'creatorUrl').lower()
    for candidate in (_nonempty_str(entry, 'ref'), _nonempty_str(entry, 'slug')):
        if not candidate:
            continue
        cand_low = candidate.lower()
        if cand_low == target:
            return True
        if '/' not in cand_low and cand_low == slug_low:
            if not owner_hint or owner_hint == owner_low or owner_hint.endswith('/' + owner_low):
                return True
    return False


def _extract_kernel_version(metadata, field) -> int:
    raw = field(
        metadata,
        'currentVersionNumber',
        'current_version_number',
        'versionNumber',
        'version_number',
        default=0,
    )
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def _probe_paginated_list(fetch_page, items_attr: str, owner: str, slug: str, *, bound_id: int | None = None):
    token = None
    seen_tokens = set()
    saw_anonymous = False
    for _ in range(_MAX_LIST_PAGES):
        resp = _call_with_transient_retry(lambda t=token: fetch_page(t))
        if resp is None:
            return 'ambiguous', None
        if isinstance(resp, dict):
            rows = resp.get(items_attr)
            next_token = resp.get('next_page_token') or resp.get('nextPageToken') or ''
        else:
            rows = getattr(resp, items_attr, None)
            next_token = getattr(resp, 'next_page_token', None) or getattr(resp, 'nextPageToken', None) or ''
        if not isinstance(rows, (list, tuple)):
            return 'ambiguous', None
        for entry in rows:
            if entry is None:
                continue
            if _entry_matches_ref(entry, owner, slug, bound_id=bound_id):
                return 'found', entry
            if _is_anonymous_private_entry(entry):
                saw_anonymous = True
        if not next_token:
            return ('ambiguous', None) if saw_anonymous else ('absent', None)
        if next_token in seen_tokens:
            return 'ambiguous', None
        seen_tokens.add(next_token)
        token = next_token
    return 'ambiguous', None


def _probe_owner_kernel_via_list(api, ref, field, *, bound_id: int | None = None):
    owner, _, slug = str(ref or '').partition('/')
    if not owner or not slug:
        return 'unsupported', None
    if callable(getattr(api, 'kernels_list_with_response', None)):
        return _probe_paginated_list(
            lambda token: api.kernels_list_with_response(mine=True, search=slug, page_size=50, page_token=token),
            'kernels',
            owner,
            slug,
            bound_id=bound_id,
        )
    if callable(getattr(api, 'kernels_list', None)):
        rows = _call_with_transient_retry(lambda: api.kernels_list(mine=True, search=slug, page_size=50)) or []
        saw_anonymous = False
        for entry in rows:
            if entry is None:
                continue
            if _entry_matches_ref(entry, owner, slug, bound_id=bound_id):
                return 'found', entry
            if _is_anonymous_private_entry(entry):
                saw_anonymous = True
        if saw_anonymous or len(rows) >= 50:
            return 'ambiguous', None
        return 'absent', None
    return 'unsupported', None


def _probe_owner_dataset_via_list(api, ref, field, *, bound_id: int | None = None, expected_owner: str | None = None):
    owner, _, slug = str(ref or '').partition('/')
    if not owner or not slug:
        return 'unsupported', None
    if expected_owner and owner.strip().lower() != str(expected_owner).strip().lower():
        return 'ambiguous', None
    if callable(getattr(api, 'dataset_list_with_response', None)):
        return _probe_paginated_list(
            lambda token: api.dataset_list_with_response(mine=True, search=slug, page_size=50, page_token=token),
            'datasets',
            owner,
            slug,
            bound_id=bound_id,
        )
    if callable(getattr(api, 'dataset_list', None)):
        rows = _call_with_transient_retry(lambda: api.dataset_list(mine=True, search=slug))
        if not isinstance(rows, (list, tuple)):
            return 'ambiguous', None
        saw_anonymous = False
        for entry in rows:
            if entry is None:
                continue
            if _entry_matches_ref(entry, owner, slug, bound_id=bound_id):
                return 'found', entry
            if _is_anonymous_private_entry(entry):
                saw_anonymous = True
        if saw_anonymous or len(rows) >= 20:
            return 'ambiguous', None
        return 'absent', None
    return 'unsupported', None


def _dataset_status(api, row, field):
    ref = row['dataset_ref']
    expected_owner = str(row.get('expected_owner') or row.get('account') or '').strip().lower()
    status_exc = None
    try:
        raw = _call_with_transient_retry(lambda: api.dataset_status(ref))
        return {'status': _state(raw)}
    except Exception as exc:
        status_exc = exc
    code = _exc_http_status(status_exc)
    if _is_transient_platform_error(status_exc):
        return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', status_exc)}
    if code not in (403, 404):
        raise status_exc
    try:
        outcome, entry = _probe_owner_dataset_via_list(
            api, ref, field, bound_id=row.get('dataset_id'), expected_owner=expected_owner
        )
    except Exception as list_exc:
        if _is_transient_platform_error(list_exc):
            return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', list_exc)}
        list_code = _exc_http_status(list_exc)
        if list_code is not None:
            return {'unavailable': _unavailable_detail('kaggle_dataset_list_http_error', list_exc)}
        raise
    if outcome == 'found':
        reply = {'status': 'pending'}
        dataset_id = _extract_positive_int(entry, 'id', 'dataset_id')
        if dataset_id:
            reply['dataset_id'] = dataset_id
        return reply
    if outcome == 'ambiguous':
        return {'unavailable': 'kaggle_dataset_probe_ambiguous'}
    if code == 403 and (outcome != 'absent' or not dataset_upload_not_started(row)):
        return {'unavailable': 'kaggle_dataset_probe_ambiguous:status_403'}
    return {'status': 'absent', 'exists': False, 'reason': 'dataset_not_found'}


def _kernel_status(api, row, field, get_metadata, verify_private):
    ref = row['kernel_ref']
    already_bound = bool(row.get('kernel_version'))
    metadata = None
    get_error_code = None
    try:
        metadata = _call_with_transient_retry(lambda: get_metadata(api, ref))
    except Exception as exc:
        get_error_code = _exc_http_status(exc)
        if _is_transient_platform_error(exc):
            return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', exc)}
        if get_error_code not in (403, 404):
            raise

    if metadata is None:
        try:
            outcome, entry = _probe_owner_kernel_via_list(api, ref, field, bound_id=row.get('kernel_id'))
        except Exception as list_exc:
            if _is_transient_platform_error(list_exc):
                return {'unavailable': _unavailable_detail('kaggle_transport_unavailable', list_exc)}
            list_code = _exc_http_status(list_exc)
            if list_code is not None:
                return {'unavailable': _unavailable_detail('kaggle_kernel_list_http_error', list_exc)}
            raise
        if outcome == 'found':
            version = _extract_kernel_version(entry, field)
            kernel_id = _extract_positive_int(entry, 'id', 'kernel_id')
            if version > 0:
                if row.get('kernel_version', version) != version:
                    return {'rejection': 'platform_kernel_version_changed'}
                reply = {'status': 'pending', 'version': version}
                if kernel_id:
                    reply['kernel_id'] = kernel_id
                return reply
            reply = {'status': 'unversioned', 'version': 0, 'exists': True, 'reason': 'kernel_draft_no_version'}
            if kernel_id:
                reply['kernel_id'] = kernel_id
            return reply
        if outcome == 'ambiguous':
            return {'unavailable': 'kaggle_kernel_probe_ambiguous'}
        if get_error_code == 403:
            return {'unavailable': 'kaggle_kernel_probe_ambiguous:status_403'}
        return {'status': 'absent', 'version': 0, 'exists': False, 'reason': 'kernel_not_found'}

    version = _extract_kernel_version(metadata, field)
    kernel_id = _extract_positive_int(metadata, 'id', 'kernel_id')
    if not version:
        reply = {'status': 'unversioned', 'version': 0, 'exists': True, 'reason': 'kernel_draft_no_version'}
        if kernel_id:
            reply['kernel_id'] = kernel_id
        return reply
    if row.get('kernel_version', version) != version:
        return {'rejection': 'platform_kernel_version_changed'}

    def _bound_pending(warning: str):
        reply = {'status': 'pending', 'version': version, 'probe_warning': warning}
        if kernel_id:
            reply['kernel_id'] = kernel_id
        return reply

    try:
        verify_private(api, ref, version)
    except Exception as exc:
        if _is_transient_platform_error(exc):
            detail = _unavailable_detail('kaggle_transport_unavailable', exc)
            return _bound_pending(detail) if not already_bound else {'unavailable': detail}
        raise
    try:
        raw = _call_with_transient_retry(lambda: api.kernels_status(ref))
    except Exception as exc:
        if _is_transient_platform_error(exc):
            detail = _unavailable_detail('kaggle_transport_unavailable', exc)
            return _bound_pending(detail) if not already_bound else {'unavailable': detail}
        if isinstance(exc, ValueError) or _exc_http_status(exc) in (401, 403, 404):
            detail = 'kaggle_kernel_session_status_unavailable'
            return _bound_pending(detail) if not already_bound else {'unavailable': detail}
        raise
    status = _state(field(raw, 'status', default=''))
    result = dict(status=status, version=version)
    if kernel_id:
        result['kernel_id'] = kernel_id
    if status != 'ready':
        return result
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    owner, slug = ref.split('/', 1)
    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = owner, slug

    def _find_output():
        with api.build_kaggle_client() as client:
            endpoint = client.kernels.kernels_api_client
            request.page_token = None
            while True:
                output = endpoint.list_kernel_session_output(request)
                if any(file.file_name == row['filename'] for file in (output.files or [])):
                    return row['filename']
                if not output.next_page_token:
                    return None
                request.page_token = output.next_page_token

    try:
        matched_filename = _call_with_transient_retry(_find_output)
        if matched_filename:
            result['filename'] = matched_filename
        verify_private(api, ref, version)
    except Exception as exc:
        if _is_transient_platform_error(exc):
            detail = _unavailable_detail('kaggle_transport_unavailable', exc)
            return _bound_pending(detail) if not already_bound else {'unavailable': detail}
        raise
    return result


def sdk_main():
    operation, host_source, repo = sys.argv[1:]
    sys.path[:0] = [host_source, str(Path(repo) / 'integrations'), repo]
    payload = json.load(sys.stdin)
    try:
        with redirect_stdout(sys.stderr):
            if operation == 'sdk_preflight':
                from importlib.util import find_spec
                response = {'status': 'ready'} if all(find_spec(name) for name in ('kaggle', 'kagglesdk', 'rsi_ml')) else {
                    'rejection': 'kaggle_sdk_or_research_host_unavailable'}
            else:
                response = (
                    (_stage_manual(payload) if payload.get('manual_stage') else _stage(payload))
                    if operation == 'stage' else _sdk(operation, payload)
                )
        print(json.dumps(response, allow_nan=False))
        return 0
    except Exception:
        return 1


if __name__ == '__main__':
    sys.exit(sdk_main())
