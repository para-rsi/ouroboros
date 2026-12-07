"""Kaggle SDK calls in a fresh process with one GPU16-held account token."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
from math import isfinite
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
from .kaggle_bridge import PlatformRejected, PlatformUnavailable
from .kaggle_task import utc_epoch
from .proxy_guard import download_environment

_RETRY_BACKOFF_SECONDS = (1.0, 3.0)
_VISIBILITY_MAX_WORKERS = 8
_VISIBILITY_TIMEOUT_SECONDS = 180.0
_PUSH_KERNEL_TIMEOUT_SECONDS = 180.0
_TRANSIENT_EXC_NAMES = frozenset({
    'SSLError', 'SSLEOFError', 'SSLZeroReturnError', 'SSLWantReadError',
    'ConnectionError', 'ConnectionResetError', 'ConnectionAbortedError', 'BrokenPipeError',
    'TimeoutError', 'Timeout', 'ConnectTimeout', 'ReadTimeout',
    'ConnectTimeoutError', 'ReadTimeoutError', 'MaxRetryError',
    'ProtocolError', 'RemoteDisconnected', 'ChunkedEncodingError', 'ProxyError',
})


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


def _call_with_transient_retry(fn):
    for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_transport_error(exc) or attempt >= len(_RETRY_BACKOFF_SECONDS):
                raise
            time.sleep(_RETRY_BACKOFF_SECONDS[attempt])


class KaggleProcess:
    def __init__(self, python, research_host, accounts_file, *, outbox, selection_evidence=None,
                 runner=subprocess.run, direct_zip_submit_timeout=300, csv_submit_timeout=120,
                 default_timeout=45):
        self.python, self.research_host = Path(python), Path(research_host).resolve()
        self.accounts_file, self.outbox = Path(accounts_file), Path(outbox)
        self.selection_evidence, self.runner = selection_evidence, runner
        self.direct_zip_submit_timeout = float(direct_zip_submit_timeout)
        self.csv_submit_timeout = float(csv_submit_timeout)
        self.default_timeout = float(default_timeout)

    def _timeout_for(self, operation, row):
        if operation in ('create_dataset', 'stage'):
            return 900.0
        if operation == 'visibility':
            return max(_VISIBILITY_TIMEOUT_SECONDS, self.default_timeout)
        if operation == 'push_kernel':
            return max(_PUSH_KERNEL_TIMEOUT_SECONDS, self.default_timeout)
        if operation == 'submit':
            kind = row.get('type') if isinstance(row, dict) else None
            base = self.direct_zip_submit_timeout if kind == 'direct_zip' else self.csv_submit_timeout
            override = row.get('_submit_timeout_sec') if isinstance(row, dict) else None
            if type(override) in (int, float) and isfinite(override) and override > 0:
                base = min(base, max(5.0, float(override)))
            return base
        return self.default_timeout

    def credentials(self, account):
        gpu16_only()
        try:
            profiles = read_object(private_file(self.accounts_file), 'GPU16 Kaggle account profiles')['accounts']
            token_file = Path(profiles[account]['token_file'])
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
        if not self.python.is_file() or not (self.research_host / 'src/rsi_ml/type_c_validator.py').is_file():
            raise PlatformRejected('kaggle_sdk_or_research_host_unavailable')
        result = self._invoke('sdk_preflight', {}, authenticated=False)
        if result.get('status') != 'ready':
            raise PlatformRejected('kaggle_sdk_or_research_host_unavailable')

    def _invoke(self, operation, row, *, authenticated):
        gpu16_only()
        with tempfile.TemporaryDirectory(prefix='gen2-kaggle-') as home:
            env = download_environment(inherited={'HOME': home, 'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})
            env['KAGGLE_CONFIG_DIR'] = home
            if authenticated:
                env['KAGGLE_API_TOKEN'] = self.credentials(row['account'])
            root = Path(__file__).resolve().parents[2]
            bootstrap = ('import runpy, sys; from pathlib import Path; '
                         'sys.path[:0] = [sys.argv[2], str(Path(sys.argv[3]) / "integrations"), sys.argv[3]]; '
                         'runpy.run_module("integrations.gen2_ops.kaggle_account", run_name="__main__")')
            command = [str(self.python), '-I', '-B', '-c', bootstrap, operation, str(self.research_host / 'src'), str(root)]
            payload_row = {k: v for k, v in row.items() if not str(k).startswith('_')} if isinstance(row, dict) else row
            try:
                result = self.runner(command, input=json.dumps(payload_row, allow_nan=False), env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     timeout=self._timeout_for(operation, row))
            except (OSError, subprocess.TimeoutExpired):
                raise PlatformUnavailable('kaggle_subprocess_unavailable') from None
            try:
                reply = json.loads(result.stdout)
                if not isinstance(reply, dict):
                    raise ValueError
                if reply.get('rejection') in ('kaggle_account_identity_mismatch', 'external_source_inaccessible',
                                              'type_c_bundle_rejected', 'platform_kernel_version_changed',
                                              'kaggle_sdk_or_research_host_unavailable'):
                    raise PlatformRejected(reply['rejection'])
                if reply.get('unavailable'):
                    raise PlatformUnavailable(str(reply['unavailable']))
                if result.returncode:
                    raise ValueError
                return reply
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
        task, config = binding.task, binding.task.type_c
        for key in ('smoke_entrypoint', 'smoke_sample'):
            if config[key] not in dict(binding.lock.files):
                raise PlatformRejected('type_c_smoke_not_frozen')
        binding.lock.verify()
        prepared = self._invoke('stage', {**row, 'outbox': str(self.outbox), 'baseline': str(binding.t0),
                                'settings': config}, authenticated=False)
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
                mounts['assets'] = dataset
                allowlist.append(dataset)
                argv.extend(('--assets', '/assets'))
            sandbox = Sandbox(SandboxConfig(work, scratch / 'state', mounts, home_allowlist=tuple(allowlist)))
            try:
                result = sandbox.run(argv, timeout=float(config.get('smoke_timeout_seconds', 90)))
                if result.returncode:
                    raise ValueError
                output = local_path(work, row['filename'])
                binding.schema.check(output, development=False, expected=sample, limit=5, submission=True)
            except (OSError, ValueError, subprocess.SubprocessError):
                raise PlatformRejected('type_c_staged_smoke_failed') from None
        return prepared


def _stage(payload):
    from rsi_ml.mid_delivery import _check_kernel_source_size, _stage_dataset_and_kernel
    from rsi_ml.type_c_validator import validate_type_c_bundle

    config = payload['settings']
    source = Path(payload['artifact_path'])
    baseline = Path(payload['baseline'])
    options = dict(forbid_patterns=config.get('forbid_patterns'), require_sources_from=baseline,
                   require_gpu=config.get('require_gpu', False))
    if not validate_type_c_bundle(source, **options)['valid']:
        return {'rejection': 'type_c_bundle_rejected'}
    staging = Path(payload['outbox']) / payload['id']
    staging.mkdir(mode=0o700, parents=True, exist_ok=True)
    item = dict(key=payload['id'], run_item_id=payload['id'], bundle_dir=str(source),
                bundle_fingerprint=payload['artifact_sha'])
    settings = dict(competition=payload['competition'], prefix='gen2',
                    max_kernel_source_bytes=config.get('max_kernel_source_bytes', 950_000))
    upload, kernel, dataset_ref, kernel_ref = _stage_dataset_and_kernel(item, settings, staging, payload['account'])
    checked = validate_type_c_bundle(kernel, **options)
    if not checked['valid']:
        return {'rejection': 'type_c_bundle_rejected'}
    _check_kernel_source_size(kernel, settings)
    artifact_items(kernel)
    if upload:
        artifact_items(upload)
    meta = read_object(kernel / 'kernel-metadata.json', 'staged Type C metadata')
    sources = {kind: [ref for ref in meta.get(kind, []) if ref != dataset_ref]
               for kind in ('dataset_sources', 'model_sources', 'kernel_sources')}
    allowed = config.get('approved_sources', {})
    if meta.get('is_private') is not True or any(set(refs) - set(allowed.get(kind, ())) for kind, refs in sources.items()):
        return {'rejection': 'type_c_bundle_rejected'}
    return {'kernel_ref': kernel_ref, 'kernel_dir': str(kernel), 'sources': sources,
            'dataset_ref': dataset_ref, 'dataset_dir': str(upload) if upload else None}


def _submissions(api, competition):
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
                return
        else:
            page = api.competition_submissions(competition, page_token=None, page_size=page_size)
        if page is None:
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
            if new_count == 0 or len(page) < page_size:
                return
            page_number += 1
            continue
        yield from (entry for entry in (getattr(page, 'submissions', None) or []) if entry is not None)
        next_token = getattr(page, 'next_page_token', None)
        if not next_token or next_token == token:
            return
        token = next_token


def _state(value):
    raw = str(value).upper()
    if any(name in raw for name in ('ERROR', 'FAIL', 'CANCEL')):
        return 'failed'
    if any(name in raw for name in ('COMPLET', 'READY', 'SUCCESS')):
        return 'ready'
    return 'pending'


def _sdk(operation, row):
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
    if user.lower() != str(row['account']).strip().lower():
        return {'rejection': 'kaggle_account_identity_mismatch'}
    competition = row['competition']

    def reconcile():
        def _scan():
            for submission in _submissions(api, competition):
                if _field(submission, 'description', 'message') == row['message']:
                    return _field(submission, 'ref') or None
            return None

        return _call_with_transient_retry(_scan)

    if operation == 'quota':
        try:
            result = _call_with_transient_retry(
                lambda: resolve_mid_quota(
                    competition,
                    api=api,
                    settings=dict(enabled=True, reserve_final=row['reserve_final'], is_kernels_only=row['type'] == 'type_c'),
                )
            )
        except Exception as exc:
            if _is_transient_transport_error(exc):
                return {'unavailable': f'kaggle_transport_unavailable:{type(exc).__name__}'}
            raise
        return {key: result[key] for key in ('competition', 'source', 'status', 'remaining_today', 'used_today',
                'daily_limit', 'max_mid', 'is_kernels_only', 'submissions_disabled') if key in result}
    if operation == 'create_dataset':
        upload = api.dataset_create_new(row['dataset_dir'], public=False, quiet=True, convert_to_csv=False, dir_mode='zip')
        if _field(upload, 'error'):
            raise RuntimeError
        return {}
    if operation == 'dataset_status':
        return {'status': _state(api.dataset_status(row['dataset_ref']))}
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
        result = api.kernels_push(row['kernel_dir'], timeout='120')
        if _field(result, 'error'):
            raise RuntimeError
        return {'version': int(_field(result, 'version_number', 'versionNumber', default=0))}
    if operation == 'kernel_status':
        return _kernel_status(api, row, _field, _fetch_owner_kernel_metadata, _verify_owner_kernel_private)
    if operation == 'reconcile':
        try:
            return {'ref': reconcile()}
        except Exception as exc:
            if _is_transient_transport_error(exc):
                return {'unavailable': f'kaggle_transport_unavailable:{type(exc).__name__}'}
            raise
    if operation == 'submit':
        if row['type'] == 'type_c':
            _verify_owner_kernel_private(api, row['kernel_ref'], row['kernel_version'])
            result = api.competition_submit_code(file_name=row['filename'], message=row['message'], competition=competition,
                                                 kernel=row['kernel_ref'], kernel_version=row['kernel_version'], quiet=True)
        else:
            result = api.competition_submit(file_name=row['artifact_path'], message=row['message'],
                                            competition=competition, quiet=True)
        ref = _field(result, 'ref')
        if not ref:
            upload_failed_msg = getattr(api, 'COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE',
                                        'Could not submit to competition')
            msg = str(_field(result, 'message', default='') or '')
            if msg and msg == upload_failed_msg:
                return {
                    'status': 'failed_pre_create',
                    'pre_create_failed': True,
                    'reason': 'kaggle_upload_failed_before_create',
                    'detail': msg,
                }
            ref = reconcile()
        return {'ref': ref}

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
            if operation == 'score' and ref == row['ref']:
                return dict(ref=ref, status='scored' if scored else 'failed' if state in ('failed', 'ready') else 'pending',
                            public_score=score if scored else None)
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


def _kernel_status(api, row, field, get_metadata, verify_private):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    ref = row['kernel_ref']
    metadata = get_metadata(api, ref)
    if not metadata:
        return {'status': 'pending'}
    version = int(field(metadata, 'currentVersionNumber', 'current_version_number', 'versionNumber', 'version_number', default=0))
    if not version:
        return {'status': 'pending'}
    if row.get('kernel_version', version) != version:
        return {'rejection': 'platform_kernel_version_changed'}
    verify_private(api, ref, version)
    raw = api.kernels_status(ref)
    status = _state(field(raw, 'status', default=''))
    result = dict(status=status, version=version)
    if status != 'ready':
        return result
    owner, slug = ref.split('/', 1)
    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = owner, slug
    with api.build_kaggle_client() as client:
        endpoint = client.kernels.kernels_api_client
        while True:
            output = endpoint.list_kernel_session_output(request)
            if any(file.file_name == row['filename'] for file in (output.files or [])):
                result['filename'] = row['filename']
                break
            if not output.next_page_token:
                break
            request.page_token = output.next_page_token
    verify_private(api, ref, version)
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
                response = _stage(payload) if operation == 'stage' else _sdk(operation, payload)
        print(json.dumps(response, allow_nan=False))
        return 0
    except Exception:
        return 1


if __name__ == '__main__':
    sys.exit(sdk_main())
