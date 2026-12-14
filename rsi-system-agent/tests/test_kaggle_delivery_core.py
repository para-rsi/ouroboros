"""Offline regression tests for built-in integrations/kaggle_delivery (7+1 rsi_ml core).

Migrated and extended from rsi-research-host/tests/test_gen2_core_decoupling.py.
Verifies:
1. Importing the 7+1 active Kaggle delivery core modules from integrations/kaggle_delivery
   loads zero legacy Gen1 modules, never requires rsi-research-host on sys.path, and
   exposes all symbols required by Gen2 callers (kaggle_account.py and harvest_worker.py).
2. mid_delivery._run_local_check() with delivery_validation.command unset/None has zero
   runtime dependency on rsi_ml.candidate_evaluation, while explicit command remains
   strictly fail-closed (never silently passes on missing evaluator or non-True receipt).
3. baseline_sources.host_kaggle_api() and primary prepare_sources() have zero runtime
   dependency on kaggle_read.py, while the legacy web fallback fails closed on invalid
   direction, missing script, or failed subprocess.
4. resolve_kaggle_delivery_src() and KaggleProcess prioritize built-in
   integrations/kaggle_delivery for omitted/default values and legacy rsi-research-host
   contract paths, while failing closed on explicit invalid custom paths.
5. build_gen2_thin_wheel.FORBIDDEN_IMPORTS explicitly blocks rsi_ml and kaggle_delivery.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DELIVERY_SRC = REPO_ROOT / 'integrations' / 'kaggle_delivery'
if str(KAGGLE_DELIVERY_SRC) not in sys.path:
    sys.path.insert(0, str(KAGGLE_DELIVERY_SRC))

from integrations.gen2_ops.kaggle_account import (
    BUILTIN_KAGGLE_DELIVERY_SRC,
    KaggleProcess,
    resolve_kaggle_delivery_src,
)
from integrations.gen2_ops.kaggle_bridge import PlatformRejected
from rsi_ml import baseline_sources, mid_delivery
from scripts.build_gen2_thin_wheel import FORBIDDEN_IMPORTS

ACTIVE_CORE_MODULES = (
    'rsi_ml',
    'rsi_ml.io',
    'rsi_ml.mid_delivery',
    'rsi_ml.mid_publisher',
    'rsi_ml.mid_quota',
    'rsi_ml.type_c_validator',
    'rsi_ml.kaggle_pool',
    'rsi_ml.baseline_sources',
)

GEN1_FORBIDDEN_ON_ACTIVE_IMPORT = (
    'rsi_ml.candidate_evaluation',
    'rsi_ml.native_execution',
    'rsi_ml.resources',
    'rsi_ml.resource_scope',
    'rsi_ml.host_cli',
    'rsi_ml.baseline_3lc',
    'rsi_ml.threelc_job',
    'rsi_ml.baseline_assets',
    'rsi_ml.baseline_gpu_control',
    'rsi_ml.baseline_learning',
    'rsi_ml.baseline_m0',
    'rsi_ml.baseline_requests',
    'rsi_ml.baseline_search',
    'rsi_ml.baseline_status',
    'rsi_ml.gpu_budget',
    'rsi_ml.mountinfo',
    'rsi_ml.preflight',
    'rsi_ml.proxy',
    'rsi_ml.remote_gpu',
    'rsi_ml.squares_delivery',
)


class _BlockModuleFinder:
    """Meta-path import hook that raises ImportError for blocked module names."""

    def __init__(self, blocked: set[str]):
        self.blocked = set(blocked)
        self.attempts: list[str] = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.blocked:
            self.attempts.append(fullname)
            raise ImportError(f'Blocked import by decoupling guard: {fullname}')
        return None


def _make_csv_item(ws: Path) -> dict:
    sub = ws / 'submission.csv'
    sub.write_text('id,target\n1,0.5\n', encoding='utf-8')
    return {
        'key': 'cand-csv-1',
        'candidate': 'cand-csv-1',
        'workspace': str(ws),
        'is_kernels_only': False,
        'request': {'submission_csv': str(sub)},
    }


def _make_bundle_item(ws: Path) -> dict:
    bundle = ws / 'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / 'main.py').write_text('print("ok")\n', encoding='utf-8')
    (bundle / 'kernel-metadata.json').write_text(
        json.dumps({
            'id': 'owner/test-kernel',
            'title': 'test-kernel',
            'code_file': 'main.py',
            'language': 'python',
            'kernel_type': 'script',
            'is_private': True,
            'enable_gpu': False,
            'enable_internet': False,
        }),
        encoding='utf-8',
    )
    return {
        'key': 'cand-bundle-1',
        'candidate': 'cand-bundle-1',
        'workspace': str(ws),
        'is_kernels_only': True,
        'request': {'bundle_dir': str(bundle)},
    }


class KaggleDeliveryCoreTests(unittest.TestCase):
    def test_active_core_imports_zero_gen1_modules_and_preserves_caller_symbols(self):
        probe = r"""
import importlib, json, sys
active = [
    'rsi_ml', 'rsi_ml.io', 'rsi_ml.mid_delivery', 'rsi_ml.mid_publisher',
    'rsi_ml.mid_quota', 'rsi_ml.type_c_validator', 'rsi_ml.kaggle_pool',
    'rsi_ml.baseline_sources',
]
mods = {name: importlib.import_module(name) for name in active}
loaded = sorted(m for m in sys.modules if m == 'rsi_ml' or m.startswith('rsi_ml.'))
required = {
    'rsi_ml.mid_delivery': ['_check_kernel_source_size', '_stage_dataset_and_kernel', '_run_local_check'],
    'rsi_ml.type_c_validator': ['validate_type_c_bundle'],
    'rsi_ml.mid_quota': ['_field', 'resolve_mid_quota'],
    'rsi_ml.mid_publisher': ['_fetch_owner_kernel_metadata', '_verify_owner_kernel_private', '_retry_net', '_advance_item'],
    'rsi_ml.kaggle_pool': ['KaggleAccountPool', 'resolve_pool_path'],
    'rsi_ml.baseline_sources': ['host_kaggle_api'],
    'rsi_ml.io': ['load', 'save'],
}
missing = [f'{m}.{sym}' for m, syms in required.items() for sym in syms if not callable(getattr(mods[m], sym, None))]
print(json.dumps({
    'loaded': loaded,
    'missing': missing,
    'origin': getattr(mods['rsi_ml'], '__file__', ''),
}))
"""
        proc = subprocess.run(
            [sys.executable, '-I', '-c', f'import sys; sys.path.insert(0, {str(KAGGLE_DELIVERY_SRC)!r}); {probe}'],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload['missing'], [])
        self.assertEqual(set(payload['loaded']), set(ACTIVE_CORE_MODULES))
        self.assertIn('integrations/kaggle_delivery/rsi_ml', payload['origin'])
        self.assertNotIn('rsi-research-host', payload['origin'])
        leaked = sorted(set(payload['loaded']) & set(GEN1_FORBIDDEN_ON_ACTIVE_IMPORT))
        self.assertEqual(leaked, [], f'Gen1 modules leaked during active core import: {leaked}')

    def test_mid_delivery_without_command_never_imports_candidate_evaluation(self):
        blocker = _BlockModuleFinder({'rsi_ml.candidate_evaluation', 'rsi_ml.native_execution'})
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k in blocker.blocked}
        sys.meta_path.insert(0, blocker)
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                ws = root / 'ws'
                run_dir = root / 'run'
                ws.mkdir()
                run_dir.mkdir()

                for dv_setting in (None, {}, {'command': None}, {'command': []}):
                    settings = {'delivery_validation': dv_setting} if dv_setting is not None else {}
                    csv_item = _make_csv_item(ws)
                    phase = mid_delivery._run_local_check(csv_item, settings, run_dir)
                    self.assertEqual(phase, 'submit_pending')
                    self.assertNotIn('delivery_check', csv_item)

                bundle_item = _make_bundle_item(ws)
                phase = mid_delivery._run_local_check(bundle_item, {'delivery_validation': {'command': None}}, run_dir)
                self.assertEqual(phase, 'kernel_push')
                self.assertNotIn('delivery_check', bundle_item)
                self.assertEqual(blocker.attempts, [])
        finally:
            sys.meta_path.remove(blocker)
            sys.modules.update(saved)

    def test_mid_delivery_explicit_command_fails_closed_on_invalid_receipt_or_missing_evaluator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / 'ws'
            run_dir = root / 'run'
            ws.mkdir()
            run_dir.mkdir()
            settings = {
                'delivery_validation': {
                    'metric': 'delivery_valid',
                    'mode': 'max',
                    'command': [sys.executable, '-c', 'pass'],
                }
            }

            # 1. evaluate() returning valid=False or non-True must raise (never silently pass).
            for bad_receipt in ({'valid': False}, {}, {'valid': None}, {'valid': 1}):
                fake_ce = types.ModuleType('rsi_ml.candidate_evaluation')
                fake_ce.evaluate = lambda req, _r=bad_receipt: dict(_r)
                with patch.dict(sys.modules, {'rsi_ml.candidate_evaluation': fake_ce}):
                    with self.assertRaisesRegex(ValueError, 'failed delivery validation'):
                        mid_delivery._run_local_check(_make_csv_item(ws), settings, run_dir)

            # 2. Explicit command when candidate_evaluation is absent in built-in 7+1 core fails closed.
            saved = sys.modules.pop('rsi_ml.candidate_evaluation', None)
            try:
                with self.assertRaises(ImportError):
                    mid_delivery._run_local_check(_make_csv_item(ws), settings, run_dir)
            finally:
                if saved is not None:
                    sys.modules['rsi_ml.candidate_evaluation'] = saved

            # 3. Valid receipt from explicit evaluator passes and records delivery_check.
            ok_ce = types.ModuleType('rsi_ml.candidate_evaluation')
            ok_ce.evaluate = lambda req: {'valid': True, 'receipt': str(root / 'ok.json'), 'delivery_valid': 1}
            with patch.dict(sys.modules, {'rsi_ml.candidate_evaluation': ok_ce}):
                item_ok = _make_csv_item(ws)
                phase = mid_delivery._run_local_check(item_ok, settings, run_dir)
                self.assertEqual(phase, 'submit_pending')
                self.assertTrue(item_ok['delivery_check']['valid'])

    def test_baseline_sources_active_paths_do_not_touch_kaggle_read_subprocess(self):
        authenticated = []

        class StubKaggleApi:
            def authenticate(self):
                authenticated.append(True)

        fake_ext = types.ModuleType('kaggle.api.kaggle_api_extended')
        fake_ext.KaggleApi = StubKaggleApi
        fake_api_pkg = types.ModuleType('kaggle.api')
        fake_kaggle_pkg = types.ModuleType('kaggle')

        with patch.dict(
            sys.modules,
            {
                'kaggle': fake_kaggle_pkg,
                'kaggle.api': fake_api_pkg,
                'kaggle.api.kaggle_api_extended': fake_ext,
            },
        ), patch('subprocess.run', side_effect=AssertionError('kaggle_read subprocess must not run')):
            api = baseline_sources.host_kaggle_api()
            self.assertIsInstance(api, StubKaggleApi)
            self.assertEqual(authenticated, [True])

            class StubClient:
                def discover(self, slug, direction=None):
                    return {
                        'competition': slug,
                        'direction': direction or 'higher',
                        'direction_source': 'verified task',
                        'metric': 'auc',
                        'fetched_at': baseline_sources.now(),
                        'pages_fetched': 1,
                        'stop_reason': 'complete',
                        'source_url': 'https://example.invalid',
                        'candidates': [],
                    }

            with tempfile.TemporaryDirectory() as td:
                result = baseline_sources.prepare_sources(
                    'demo-comp', Path(td) / 'out', direction='higher', limit=0,
                    include_unscored=0, client=StubClient(), api=api,
                )
                self.assertEqual(result['competition'], 'demo-comp')
                self.assertEqual(result['candidates'], [])

    def test_baseline_sources_discovery_failure_fails_closed_without_subprocess(self):
        self.assertFalse(hasattr(baseline_sources, '_web_code_list'))

        class FailingClient:
            def discover(self, slug, direction=None):
                raise RuntimeError('api 404')

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'out'
            with patch('subprocess.run', side_effect=AssertionError('retired kaggle_read subprocess must not run')):
                with self.assertRaisesRegex(RuntimeError, 'api 404'):
                    baseline_sources.prepare_sources(
                        'demo-comp', out, direction='higher', client=FailingClient()
                    )
            failure = json.loads((out / 'REFRESH_FAILURE.json').read_text(encoding='utf-8'))
            self.assertEqual(failure['status'], 'discovery_failed')
            self.assertEqual(failure['error_type'], 'RuntimeError')
            self.assertIn('api 404', failure['error'])
            latest = json.loads((out / 'LATEST.json').read_text(encoding='utf-8'))
            self.assertEqual(latest['last_attempt_status'], 'failed')

    def test_thin_wheel_forbids_rsi_ml_and_kaggle_delivery(self):
        self.assertIn('rsi_ml', FORBIDDEN_IMPORTS)
        self.assertIn('kaggle_delivery', FORBIDDEN_IMPORTS)


def test_resolve_kaggle_delivery_src_prioritizes_builtin_and_fails_closed_on_custom_missing(tmp_path, monkeypatch):
    builtin = BUILTIN_KAGGLE_DELIVERY_SRC.resolve()
    assert resolve_kaggle_delivery_src(None) == builtin
    assert resolve_kaggle_delivery_src('') == builtin
    assert resolve_kaggle_delivery_src(builtin) == builtin
    assert resolve_kaggle_delivery_src('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host') == builtin
    assert resolve_kaggle_delivery_src('/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/src') == builtin

    # Custom valid host root is respected (e.g., isolated test fixture).
    custom = tmp_path / 'custom-host'
    (custom / 'src/rsi_ml').mkdir(parents=True)
    (custom / 'src/rsi_ml/type_c_validator.py').write_text('# stub\n', encoding='utf-8')
    assert resolve_kaggle_delivery_src(custom) == (custom / 'src').resolve()

    # Explicit invalid custom host root is NOT silently swallowed.
    missing = tmp_path / 'nonexistent-host'
    assert resolve_kaggle_delivery_src(missing) == missing.resolve()

    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    tok = tmp_path / 'tok'
    tok.write_text('KGAT_fixture_token\n', encoding='utf-8')
    os.chmod(tok, 0o600)
    accts = tmp_path / 'accounts.json'
    accts.write_text(json.dumps({'accounts': {'tester': {'token_file': str(tok), 'role': 'test'}}}), encoding='utf-8')
    os.chmod(accts, 0o600)
    monkeypatch.setattr('integrations.gen2_ops.control_plane.local_private', lambda p: p)

    kp_bad = KaggleProcess(sys.executable, missing, accts, outbox=tmp_path / 'outbox')
    with pytest.raises(PlatformRejected, match='kaggle_sdk_or_research_host_unavailable'):
        kp_bad.preflight('tester')


def test_kaggle_process_invoke_uses_builtin_delivery_even_for_legacy_research_host_path(tmp_path, monkeypatch):
    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    captured = {}

    def fake_runner(command, **kwargs):
        captured['command'] = command
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({'status': 'ready'}))

    kp = KaggleProcess(
        sys.executable,
        '/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host',
        tmp_path / 'accounts.json',
        outbox=tmp_path / 'outbox',
        runner=fake_runner,
    )
    assert kp.kaggle_delivery_src == BUILTIN_KAGGLE_DELIVERY_SRC.resolve()
    res = kp._invoke('sdk_preflight', {}, authenticated=False)
    assert res == {'status': 'ready'}
    assert captured['command'][6] == str(BUILTIN_KAGGLE_DELIVERY_SRC.resolve())
    assert 'rsi-research-host' not in captured['command'][6]


def test_kaggle_process_real_sdk_preflight_isolated_without_legacy_repo(tmp_path, monkeypatch):
    agent_venv_py = Path('/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python')
    if not agent_venv_py.is_file():
        pytest.skip('agent venv python not available')
    monkeypatch.setattr('integrations.gen2_ops.control_plane.current_host', lambda: 'gpu16')
    kp = KaggleProcess(
        agent_venv_py,
        '/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host',
        tmp_path / 'accounts.json',
        outbox=tmp_path / 'outbox',
    )
    res = kp._invoke('sdk_preflight', {}, authenticated=False)
    assert res == {'status': 'ready'}


def test_real_rsi_ml_mid_publisher_csv_pending_timeout_and_reconcile_recovery(tmp_path):
    """Exercise real rsi_ml.mid_publisher._advance_item for CSV submit, pending, timeout recovery, and stalled_timeout."""
    from rsi_ml import mid_publisher

    ws = tmp_path / 'ws'
    run_dir = tmp_path / 'run'
    ws.mkdir()
    (run_dir / 'control').mkdir(parents=True)
    sub_csv = ws / 'submission.csv'
    sub_csv.write_text('id,target\n1,0.75\n', encoding='utf-8')

    class _StubCsvApi:
        def __init__(self, *, fail_submit_once=False, status_seq=('PENDING', 'COMPLETE')):
            self.fail_submit_once = fail_submit_once
            self.status_seq = list(status_seq)
            self.submit_calls = 0
            self.submissions = []

        def get_config_value(self, key):
            return 'tester'

        def competitions_list(self, search=None, page=1):
            return [types.SimpleNamespace(ref='demo-comp', maxDailySubmissions=5)]

        def competition_submissions(self, comp, page_size=50):
            return list(self.submissions)

        def competition_submit(self, file_name, message, competition, quiet=True):
            self.submit_calls += 1
            # Simulate lost response AFTER platform actually accepted submission.
            self.submissions.append(
                types.SimpleNamespace(
                    ref='sub-csv-101',
                    description=message,
                    status=self.status_seq[0],
                    public_score=None,
                    error_description='',
                    date='2026-12-15T00:00:00Z',
                )
            )
            if self.fail_submit_once and self.submit_calls == 1:
                raise ConnectionError('connection reset after submit')
            return types.SimpleNamespace(ref='sub-csv-101')

        def advance_status(self, status, score=None):
            self.submissions[-1].status = status
            self.submissions[-1].public_score = score

    settings = {
        'competition': 'demo-comp',
        'is_kernels_only': False,
        'max_score_wait_seconds': 60,
        'reserve_final': 0,
    }
    item = {
        'key': 't1::csv-cand',
        'run_item_id': 'run1:1:t1::csv-cand',
        'task_id': 't1',
        'candidate': 'csv-cand',
        'workspace': str(ws),
        'is_kernels_only': False,
        'phase': 'queued',
        'quota_consumed': False,
        'account_reserve_final': 0,
        'request': {'submission_csv': str(sub_csv)},
    }
    ledger = {'competition': 'demo-comp', 'is_kernels_only': False, 'quota': {'reserve_final': 0}, 'items': {item['key']: item}}
    api = _StubCsvApi(fail_submit_once=True)

    # 1. queued -> submit_pending (local check)
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'submit_pending'
    # 2. submit_pending -> transient ConnectionError -> reconciled without duplicate submit -> score_wait
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'score_wait'
    assert item['submission_ref'] == 'sub-csv-101'
    assert item['quota_consumed'] is True
    assert api.submit_calls == 1
    # 3. score_wait while platform still PENDING stays in score_wait
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'score_wait'
    # 4. score_wait once COMPLETE transitions to scored
    api.advance_status('COMPLETE', 0.8812)
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'scored'
    assert item['public_score'] == pytest.approx(0.8812)

    # 5. score_wait timeout -> stalled_timeout
    stalled_item = {
        **item,
        'key': 't1::csv-stalled',
        'phase': 'score_wait',
        'score_wait_started_epoch': 1.0,
        'public_score': None,
    }
    api.advance_status('PENDING', None)
    mid_publisher._advance_item(stalled_item, settings, run_dir, ledger, api)
    assert stalled_item['phase'] == 'stalled_timeout'
    assert 'exceeded 60s' in stalled_item['error']


def test_real_rsi_ml_mid_publisher_type_c_privacy_guard_and_pending_flow(tmp_path):
    """Exercise real rsi_ml.mid_publisher Type C kernel_push/kernel_wait/privacy-check/submit/score."""
    from rsi_ml import mid_publisher

    ws = tmp_path / 'ws_tc'
    run_dir = tmp_path / 'run_tc'
    bundle = ws / 'bundle'
    bundle.mkdir(parents=True)
    (run_dir / 'control').mkdir(parents=True)
    (bundle / 'main.py').write_text('print("type_c")\n', encoding='utf-8')
    (bundle / 'kernel-metadata.json').write_text(
        json.dumps({
            'id': 'tester/private-sub',
            'title': 'private-sub',
            'code_file': 'main.py',
            'language': 'python',
            'kernel_type': 'script',
            'is_private': True,
            'enable_gpu': False,
            'enable_internet': False,
        }),
        encoding='utf-8',
    )

    class _StubTypeCApi:
        def __init__(self, *, is_private=True):
            self.is_private = is_private
            self.kernel_status = 'running'
            self.kernel_ref = None
            self.submissions = []

        def get_config_value(self, key):
            return 'tester'

        def competitions_list(self, search=None, page=1):
            return [types.SimpleNamespace(ref='demo-tc', maxDailySubmissions=5)]

        def kernels_push(self, folder, timeout=None):
            meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))
            self.kernel_ref = meta['id']
            return types.SimpleNamespace(ref=self.kernel_ref, versionNumber=3)

        def kernels_status(self, kernel_ref):
            return types.SimpleNamespace(status=self.kernel_status, failureMessage='')

        def kernels_output(self, kernel_ref, path, file_pattern=None, force=True, quiet=True, page_size=50):
            (Path(path) / 'submission.csv').write_text('id,target\n1,0.9\n', encoding='utf-8')

        def kernels_list(self, mine=True, search=None, page_size=20):
            return [{'ref': self.kernel_ref, 'currentVersionNumber': 3, 'isPrivate': self.is_private}]

        def competition_submissions(self, comp, page_size=50):
            return list(self.submissions)

        def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
            self.submissions.append(
                types.SimpleNamespace(
                    ref='sub-tc-202',
                    description=message,
                    status='COMPLETE',
                    public_score=0.9125,
                    error_description='',
                    date='2026-12-15T00:00:00Z',
                )
            )
            return types.SimpleNamespace(ref='sub-tc-202')

    settings = {'competition': 'demo-tc', 'is_kernels_only': True, 'reserve_final': 0}

    def _new_item(key):
        return {
            'key': key,
            'run_item_id': f'run-tc:1:{key}',
            'task_id': 't1',
            'candidate': 'tc-cand',
            'workspace': str(ws),
            'is_kernels_only': True,
            'phase': 'queued',
            'quota_consumed': False,
            'account_reserve_final': 0,
            'request': {'bundle_dir': str(bundle), 'submission_filename': 'submission.csv'},
        }

    # Positive path: queued -> kernel_push -> kernel_wait (running) -> submit_pending (private) -> score_wait -> scored
    item = _new_item('t1::tc-ok')
    ledger = {'competition': 'demo-tc', 'is_kernels_only': True, 'quota': {'reserve_final': 0}, 'items': {item['key']: item}}
    api = _StubTypeCApi(is_private=True)
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'kernel_push'
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'kernel_wait' and item['kernel_version'] == 3
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'kernel_wait'  # still running
    api.kernel_status = 'complete'
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'submit_pending'
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'score_wait' and item['submission_ref'] == 'sub-tc-202'
    mid_publisher._advance_item(item, settings, run_dir, ledger, api)
    assert item['phase'] == 'scored' and item['public_score'] == pytest.approx(0.9125)

    # Negative privacy guard: public kernel (isPrivate=False) must be permanently blocked before submit
    bad_item = _new_item('t1::tc-public')
    bad_api = _StubTypeCApi(is_private=False)
    bad_api.kernel_ref = 'tester/private-sub'
    bad_item.update(phase='submit_pending', kernel='tester/private-sub', kernel_version=3,
                    submission_filename='submission.csv', bundle_fingerprint='fp1')
    mid_publisher._advance_item(bad_item, settings, run_dir, ledger, bad_api)
    assert bad_item['phase'] == 'failed'
    assert 'isPrivate=False' in bad_item['error']
    assert bad_api.submissions == []


if __name__ == '__main__':
    unittest.main()
