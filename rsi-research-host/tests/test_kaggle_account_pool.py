"""Unit tests for host-side Kaggle account pool selection, leases, and failover."""
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rsi_ml import kaggle_pool, mid_publisher


class FakePoolKaggleApi:
    """Per-account fake Kaggle API with isolated submission & kernel state."""

    def __init__(
        self,
        owner,
        *,
        daily_limit=5,
        is_kernels=False,
        disabled=False,
        subs=None,
        probe_error=None,
        submit_error=None,
        public_score='0.777',
    ):
        self.owner = owner
        self.daily_limit = daily_limit
        self.is_kernels = is_kernels
        self.disabled = disabled
        self.subs = list(subs or [])
        self.probe_error = probe_error
        self.submit_error = submit_error
        self.public_score = public_score
        self.calls = []
        self.pushed_datasets = {}
        self.pushed_kernels = {}

    def get_config_value(self, key):
        return self.owner if 'user' in str(key).lower() else None

    def competitions_list(self, search=''):
        self.calls.append(('competitions_list', search))
        return SimpleNamespace(competitions=[SimpleNamespace(
            ref=f'https://www.kaggle.com/competitions/{search}',
            max_daily_submissions=self.daily_limit,
            is_kernels_submissions_only=self.is_kernels,
            submissions_disabled=self.disabled,
        )])

    def competition_submissions(self, competition, page_size=20):
        self.calls.append(('competition_submissions', competition))
        if self.probe_error is not None:
            raise self.probe_error
        return list(self.subs)

    def dataset_create_new(self, folder, public=False, quiet=True, convert_to_csv=False, dir_mode='zip'):
        meta = json.loads((Path(folder) / 'dataset-metadata.json').read_text())
        self.pushed_datasets[meta['id']] = meta
        self.calls.append(('dataset_create_new', meta['id']))
        return SimpleNamespace(ref=meta['id'], error='', status='ok')

    def dataset_status(self, dataset):
        self.calls.append(('dataset_status', dataset))
        return 'ready'

    def kernels_push(self, folder, timeout='3600'):
        meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
        self.pushed_kernels[meta['id']] = meta
        self.calls.append(('kernels_push', meta['id']))
        return SimpleNamespace(ref=meta['id'], version_number=1, error='')

    def kernels_list(self, mine=True, search=None, page_size=20):
        self.calls.append(('kernels_list', search))
        return [
            SimpleNamespace(ref=ref, is_private=bool(meta.get('is_private')), current_version_number=1)
            for ref, meta in self.pushed_kernels.items()
            if not search or search in ref
        ]

    def kernels_status(self, kernel):
        self.calls.append(('kernels_status', kernel))
        return SimpleNamespace(status='COMPLETE', failure_message='')

    def kernels_output(self, kernel, path, file_pattern=None, force=True, quiet=True, page_size=50):
        self.calls.append(('kernels_output', kernel))
        out = Path(path) / 'submission.csv'
        out.write_text('id,target\n1,0.5\n')
        return [str(out)], ''

    def competition_submit(self, file_name, message, competition, quiet=True):
        self.calls.append(('competition_submit', self.owner, message))
        if self.submit_error is not None:
            raise self.submit_error
        ref = f'{self.owner}-{9000 + len(self.subs) + 1}'
        self.subs.append(SimpleNamespace(
            ref=ref,
            description=message,
            status='SubmissionStatus.COMPLETE',
            public_score=self.public_score,
            private_score='0.999-SECRET',
            error_description='',
            date=datetime.now(timezone.utc),
        ))
        return SimpleNamespace(ref=ref, message='ok')

    def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
        self.calls.append(('competition_submit_code', self.owner, kernel, kernel_version))
        if self.submit_error is not None:
            raise self.submit_error
        ref = f'{self.owner}-{9500 + len(self.subs) + 1}'
        self.subs.append(SimpleNamespace(
            ref=ref,
            description=message,
            status='SubmissionStatus.COMPLETE',
            public_score=self.public_score,
            private_score='0.888-SECRET',
            error_description='',
            date=datetime.now(timezone.utc),
        ))
        return SimpleNamespace(ref=ref, message='ok')


def _write_pool(root: Path, accounts: list[dict], *, default_reserve_final: int = 0) -> Path:
    pool_dir = root / 'pool'
    pool_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for a in accounts:
        tok_path = pool_dir / f"{a['name']}.token"
        tok_path.write_text(f"SECRET-TOKEN-{a['name']}\n", encoding='utf-8')
        os.chmod(tok_path, 0o600)
        rendered.append({**a, 'token_file': str(tok_path)})
    pool_path = pool_dir / 'pool.json'
    pool_path.write_text(json.dumps({
        'schema_version': 1,
        'default_reserve_final': default_reserve_final,
        'accounts': rendered,
    }, indent=2), encoding='utf-8')
    os.chmod(pool_path, 0o600)
    return pool_path


def _stage_csv_task(run_dir: Path, tid: str, cand: str, content: str = 'id,y\n1,0.5\n') -> str:
    ws = run_dir / 'tasks' / tid
    ws.mkdir(parents=True, exist_ok=True)
    (ws / 'sub.csv').write_text(content, encoding='utf-8')
    (ws / 'MID.json').write_text(json.dumps({
        'candidate': cand,
        'bundle_dir': '',
        'submission_csv': 'sub.csv',
        'replay_argv': [],
        'replay_gpu_mib': 0,
        'development_evidence': [],
        'source_references': [],
    }), encoding='utf-8')
    return str(ws)


class KaggleAccountPoolTests(unittest.TestCase):
    def test_idle_first_ranking_zero_reserve_and_no_secret_leak(self):
        today = date(2026, 11, 27)
        now_today = datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'busy', 'owner': 'u_busy', 'priority': 1, 'reserve_final': 0},
                {'name': 'idle_low', 'owner': 'u_idle_low', 'priority': 3, 'reserve_final': 0},
                {'name': 'idle_top', 'owner': 'u_idle_top', 'priority': 2, 'reserve_final': 0},
                {'name': 'unentered', 'owner': 'u_unentered', 'priority': 0, 'reserve_final': 0},
            ])
            apis = {
                'busy': FakePoolKaggleApi('u_busy', daily_limit=5, subs=[SimpleNamespace(ref='1', date=now_today)]),
                'idle_low': FakePoolKaggleApi('u_idle_low', daily_limit=5),
                'idle_top': FakePoolKaggleApi('u_idle_top', daily_limit=5),
                'unentered': FakePoolKaggleApi('u_unentered', daily_limit=5, probe_error=RuntimeError('403 Forbidden: RulesAcceptanceRequired')),
            }
            quota = mid_publisher.resolve_mid_quota(
                'climx-like',
                settings={'enabled': True, 'account_pool_file': str(pool_path)},
                utc_today=today,
                api_factory=lambda acc: apis[acc['name']],
            )
            self.assertEqual(quota['status'], 'ready')
            self.assertTrue(quota['pool_mode'])
            self.assertEqual(quota['selected_account'], 'idle_top')
            self.assertEqual(quota['selected_owner'], 'u_idle_top')
            self.assertEqual(quota['max_mid'], 14)  # 5 + 5 + 4
            serialized = json.dumps(quota)
            self.assertNotIn('SECRET-TOKEN', serialized)
            self.assertNotIn('token_file', serialized)

            # Daily limit = 1 with reserve_final = 0 unlocks test pool slots cleanly.
            apis_d1 = {
                'busy': FakePoolKaggleApi('u_busy', daily_limit=1, subs=[SimpleNamespace(ref='1', date=now_today)]),
                'idle_low': FakePoolKaggleApi('u_idle_low', daily_limit=1),
                'idle_top': FakePoolKaggleApi('u_idle_top', daily_limit=1),
                'unentered': FakePoolKaggleApi('u_unentered', daily_limit=1, probe_error=RuntimeError('403 RulesAcceptanceRequired')),
            }
            q_d1 = mid_publisher.resolve_mid_quota(
                'climx-main-track',
                settings={'enabled': True, 'account_pool_file': str(pool_path)},
                utc_today=today,
                api_factory=lambda acc: apis_d1[acc['name']],
            )
            self.assertEqual(q_d1['status'], 'ready')
            self.assertEqual(q_d1['max_mid'], 2)
            self.assertEqual(q_d1['selected_account'], 'idle_top')

    def test_parallel_runs_claim_distinct_accounts_without_collision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            apis = {
                'acct1': FakePoolKaggleApi('owner1', daily_limit=1, public_score='0.81'),
                'acct2': FakePoolKaggleApi('owner2', daily_limit=1, public_score='0.82'),
            }
            factory = lambda acc: apis[acc['name']]
            settings_a = {'enabled': True, 'competition': 'climx-main-track', 'prefix': 'zzt-run-a', 'account_pool_file': str(pool_path)}
            settings_b = {'enabled': True, 'competition': 'climx-main-track', 'prefix': 'zzt-run-b', 'account_pool_file': str(pool_path)}
            run_a = root / 'run_a'
            run_b = root / 'run_b'
            ws_a = _stage_csv_task(run_a, 't1', 'cand-a', 'id,y\n1,0.1\n')
            ws_b = _stage_csv_task(run_b, 't1', 'cand-b', 'id,y\n1,0.2\n')

            # Tick 1: both runs transition queued -> submit_pending before either submits.
            fb_a1 = mid_publisher.step_once(run_a, settings_a, {'t1': ws_a}, api_factory=factory)
            fb_b1 = mid_publisher.step_once(run_b, settings_b, {'t1': ws_b}, api_factory=factory)
            self.assertEqual(fb_a1['items'][0]['account_name'], 'acct1')
            self.assertEqual(fb_b1['items'][0]['account_name'], 'acct2')

            # Tick 2 & 3: both submit and score on their own pinned accounts.
            for _ in range(2):
                fb_a = mid_publisher.step_once(run_a, settings_a, {'t1': ws_a}, api_factory=factory)
                fb_b = mid_publisher.step_once(run_b, settings_b, {'t1': ws_b}, api_factory=factory)
            self.assertEqual(fb_a['items'][0]['phase'], 'scored')
            self.assertEqual(fb_a['items'][0]['public_score'], 0.81)
            self.assertEqual(fb_b['items'][0]['phase'], 'scored')
            self.assertEqual(fb_b['items'][0]['public_score'], 0.82)
            self.assertIn('zzt-run-a', apis['acct1'].subs[0].description)
            self.assertIn('zzt-run-b', apis['acct2'].subs[0].description)
            # Claims should be released after submission/scoring.
            state = json.loads((pool_path.with_name('pool_state.json')).read_text())
            day_map = next(iter(state['days'].values()))
            for acc_entry in day_map.get('climx-main-track', {}).values():
                self.assertEqual(acc_entry.get('claims'), {})

    def test_csv_failover_when_account_exhausted_mid_flight_or_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
                {'name': 'acct3', 'owner': 'owner3', 'priority': 3, 'reserve_final': 0},
            ])
            apis = {
                'acct1': FakePoolKaggleApi('owner1', daily_limit=1),
                'acct2': FakePoolKaggleApi('owner2', daily_limit=1, submit_error=RuntimeError('429 daily submission limit reached')),
                'acct3': FakePoolKaggleApi('owner3', daily_limit=1, public_score='0.905'),
            }
            factory = lambda acc: apis[acc['name']]
            settings = {'enabled': True, 'competition': 'climx-main-track', 'prefix': 'zzt-fo', 'account_pool_file': str(pool_path)}
            run_dir = root / 'run'
            ws = _stage_csv_task(run_dir, 't1', 'cand-fo')

            # Tick 1: claims acct1.
            fb1 = mid_publisher.step_once(run_dir, settings, {'t1': ws}, api_factory=factory)
            self.assertEqual(fb1['items'][0]['phase'], 'submit_pending')
            self.assertEqual(fb1['items'][0]['account_name'], 'acct1')

            # External teammate exhausts acct1 before tick 2!
            apis['acct1'].subs.append(SimpleNamespace(ref='ext-1', date=datetime.now(timezone.utc)))

            # Tick 2: live quota check fails on acct1 -> switches to acct2 -> hits 429 -> switches to acct3 -> submits!
            fb2 = mid_publisher.step_once(run_dir, settings, {'t1': ws}, api_factory=factory)
            self.assertEqual(fb2['items'][0]['phase'], 'score_wait')
            self.assertEqual(fb2['items'][0]['account_name'], 'acct3')
            self.assertEqual(fb2['items'][0]['account_failovers'], 2)

            # Tick 3: polls acct3 and scores!
            fb3 = mid_publisher.step_once(run_dir, settings, {'t1': ws}, api_factory=factory)
            self.assertEqual(fb3['items'][0]['phase'], 'scored')
            self.assertEqual(fb3['items'][0]['public_score'], 0.905)
            self.assertEqual(fb3['items'][0]['account_name'], 'acct3')
            # Verify no secrets leaked into ledger or feedback.
            self.assertNotIn('SECRET-TOKEN', (run_dir / 'control/MID_LEDGER.json').read_text())
            self.assertNotIn('SECRET-TOKEN', (run_dir / 'live/MID_FEEDBACK.json').read_text())

    def test_type_c_failover_restages_under_new_owner_and_scores(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            apis = {
                'acct1': FakePoolKaggleApi('owner1', daily_limit=1, is_kernels=True, public_score='0.41'),
                'acct2': FakePoolKaggleApi('owner2', daily_limit=1, is_kernels=True, public_score='0.52'),
            }
            factory = lambda acc: apis[acc['name']]
            run_dir = root / 'run'
            ws = run_dir / 'tasks' / 't1'
            bundle = ws / 'bundle'
            (bundle / 'weights').mkdir(parents=True)
            (bundle / 'weights/m.bin').write_bytes(b'abc')
            (bundle / 'infer.py').write_text("print('ok')\n")
            (bundle / 'kernel-metadata.json').write_text(json.dumps({
                'code_file': 'infer.py', 'language': 'python', 'kernel_type': 'script',
                'enable_gpu': True, 'enable_internet': False,
            }))
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': 'tc-cand', 'bundle_dir': 'bundle', 'submission_csv': '',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            settings = {
                'enabled': True, 'competition': 'enveda-test', 'is_kernels_only': True,
                'prefix': 'zzt-tc', 'account_pool_file': str(pool_path),
            }

            # Advance acct1 through queued -> dataset_push -> dataset_wait -> kernel_push -> kernel_wait -> submit_pending.
            for _ in range(5):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api_factory=factory)
            self.assertEqual(fb['items'][0]['phase'], 'submit_pending')
            self.assertEqual(fb['items'][0]['account_name'], 'acct1')
            self.assertTrue(fb['items'][0]['kernel'].startswith('owner1/'))

            # Before submit_pending fires, acct1's daily quota gets externally consumed!
            apis['acct1'].subs.append(SimpleNamespace(ref='ext-tc', date=datetime.now(timezone.utc)))

            # Next tick: fails over to acct2 and resets to dataset_push!
            fb_fo = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api_factory=factory)
            self.assertEqual(fb_fo['items'][0]['phase'], 'dataset_push')
            self.assertEqual(fb_fo['items'][0]['account_name'], 'acct2')
            self.assertEqual(fb_fo['items'][0]['account_failovers'], 1)

            # Complete Type C pipeline on acct2.
            for _ in range(6):
                fb_done = mid_publisher.step_once(run_dir, settings, {'t1': str(ws)}, api_factory=factory)
            self.assertEqual(fb_done['items'][0]['phase'], 'scored')
            self.assertEqual(fb_done['items'][0]['account_name'], 'acct2')
            self.assertEqual(fb_done['items'][0]['public_score'], 0.52)
            self.assertTrue(fb_done['items'][0]['dataset'].startswith('owner2/'))
            self.assertTrue(fb_done['items'][0]['kernel'].startswith('owner2/'))

    def test_utc_day_rollover_clears_exhausted_state(self):
        day1 = date(2026, 11, 27)
        day2 = date(2026, 11, 28)
        with tempfile.TemporaryDirectory() as d:
            pool_path = _write_pool(Path(d), [{'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0}])
            pool = kaggle_pool.KaggleAccountPool(pool_path, api_factory=lambda _: FakePoolKaggleApi('owner1', daily_limit=1))
            pool.mark_account_status('climx', 'acct1', exhausted=True, reason='limit', utc_today=day1)

            q1 = mid_publisher.resolve_mid_quota(
                'climx',
                settings={'enabled': True, 'account_pool_file': str(pool_path)},
                utc_today=day1,
                api_factory=lambda _: FakePoolKaggleApi('owner1', daily_limit=1),
            )
            self.assertEqual(q1['max_mid'], 0)

            q2 = mid_publisher.resolve_mid_quota(
                'climx',
                settings={'enabled': True, 'account_pool_file': str(pool_path)},
                utc_today=day2,
                api_factory=lambda _: FakePoolKaggleApi('owner1', daily_limit=1),
            )
            self.assertEqual(q2['max_mid'], 1)
            self.assertEqual(q2['selected_account'], 'acct1')

    def test_launcher_sets_mid_prefix_and_preflight_applies_host_env_file(self):
        import importlib.util
        host_source = Path(__file__).resolve().parents[1]
        lab = Path('/mnt/disk1/zengzhitao/rsi-lab')
        launcher_path = host_source.parent / 'scripts/launch_competition_rsi.py'
        if not launcher_path.is_file():
            launcher_path = lab / 'scripts/launch_competition_rsi.py'
        if not launcher_path.is_file():
            self.skipTest('launch_competition_rsi.py not present')
        agent_source = host_source.parent / 'agent'
        if not (agent_source / 'pyproject.toml').is_file():
            agent_source = lab / 'rsi-system-agent'
        spec = importlib.util.spec_from_file_location('launch_competition_rsi_mod', launcher_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            baseline = root / 'baseline'
            baseline.mkdir()
            (baseline / 'infer.py').write_text("print('ok')\n")
            (baseline / 'kernel-metadata.json').write_text(json.dumps({
                'id': 'owner/k', 'title': 'k', 'code_file': 'infer.py',
                'language': 'python', 'kernel_type': 'script',
                'enable_gpu': False, 'enable_internet': False,
            }))
            goal = root / 'GOAL.md'
            goal.write_text('# Goal\n')
            env_file = root / 'SERVICE_ENV.json'
            env_file.write_text(json.dumps({'RSI_KAGGLE_ACCOUNT_POOL': '/tmp/fake-pool.json'}))
            args = SimpleNamespace(
                competition='climx-main-track',
                run_dir=root / 'run',
                baseline_dir=baseline,
                goal_md=goal,
                metric='dev_score',
                mode='max',
                submission_filename='submission.csv',
                forbid_pattern=[],
                require_sota_sources=False,
                readonly_path=[],
                forbidden_symlink_root=[],
                rule=[],
                score_command=None,
                gpu_pool_policy='',
                gpu_mib=0,
                host_env_file=str(env_file),
                resource_registry='',
                p_path='',
                m_path='',
                blank_m=True,
                t0_public_score=None,
                hours=1.0,
                max_executors=1,
                reserve_final=1,
                mid_prefix='zzt-climx-r1',
                model_name='gpt-6.2-astra',
                worker_model='deepseek-v4.1-flash-1017',
                standard_worker_model='',
                standard_worker_auth='',
                standard_reasoning_effort='',
                standard_max_output_tokens=None,
                frontier_worker_model='',
                frontier_worker_auth='',
                frontier_reasoning_effort='',
                frontier_max_output_tokens=None,
                frontier_fallback_model='',
                max_output_tokens=None,
                fallback_model='gpt-6.2-astra',
                authorization_ref=root / 'AUTH.json',
                codex_bin=root / 'codex',
                codex_auth=root / 'auth.json',
                host_python=Path('/usr/bin/python3'),
                agent_python=Path('/usr/bin/python3'),
                offline_dry_run=False,
                no_auto_prior_art=True,
                no_prior_art_skill=True,
                no_public_kernels_scout=True,
            )
            cfg = mod.build_config(args, host_source, agent_source, root / 'run')
            self.assertEqual(cfg['mid_submissions']['prefix'], 'zzt-climx-r1')
            self.assertEqual(cfg['mcp']['host_environment_file'], str(env_file.resolve()))

            seen_env = {}
            def fake_resolve(comp, settings=None):
                seen_env['pool'] = os.environ.get('RSI_KAGGLE_ACCOUNT_POOL')
                return {'status': 'ready', 'max_mid': 3, 'remaining_today': 3}

            prev = os.environ.get('RSI_KAGGLE_ACCOUNT_POOL')
            try:
                from unittest.mock import patch
                with patch.object(mid_publisher, 'resolve_mid_quota', side_effect=fake_resolve):
                    checks = mod._preflight_four_point(args, host_source)
                self.assertEqual(seen_env['pool'], '/tmp/fake-pool.json')
                self.assertEqual(checks['kaggle_quota']['max_mid'], 3)
                # Env var must be restored after preflight completes.
                self.assertEqual(os.environ.get('RSI_KAGGLE_ACCOUNT_POOL'), prev)
            finally:
                if prev is None:
                    os.environ.pop('RSI_KAGGLE_ACCOUNT_POOL', None)
                else:
                    os.environ['RSI_KAGGLE_ACCOUNT_POOL'] = prev

    def test_type_c_pool_runs_distinct_accounts_in_parallel_without_same_account_collision(self):
        class PendingFirstApi(FakePoolKaggleApi):
            def __init__(self, *args, hold_pending=False, **kwargs):
                super().__init__(*args, **kwargs)
                self.hold_pending = hold_pending

            def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
                res = super().competition_submit_code(file_name, message, competition, kernel, kernel_version, quiet=quiet)
                if self.hold_pending:
                    self.subs[-1].status = 'SubmissionStatus.PENDING'
                    self.subs[-1].public_score = None
                return res

        def _stage_tc_bundle(run_dir: Path, tid: str, cand: str, tag: str) -> str:
            ws = run_dir / 'tasks' / tid
            bundle = ws / 'bundle'
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / 'infer.py').write_text(f"print('{tag}')\n")
            (bundle / 'kernel-metadata.json').write_text(json.dumps({
                'code_file': 'infer.py', 'language': 'python', 'kernel_type': 'script',
                'enable_gpu': True, 'enable_internet': False,
            }))
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': cand, 'bundle_dir': 'bundle', 'submission_csv': '',
                'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
            }))
            return str(ws)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            # acct1 stays PENDING indefinitely (simulating a 5-hour Kaggle Type C notebook);
            # acct2 scores normally.
            apis = {
                'acct1': PendingFirstApi('owner1', daily_limit=5, is_kernels=True, hold_pending=True, public_score='0.72'),
                'acct2': PendingFirstApi('owner2', daily_limit=5, is_kernels=True, hold_pending=False, public_score='0.78'),
            }
            factory = lambda acc: apis[acc['name']]
            run_dir = root / 'run'
            ws0 = _stage_tc_bundle(run_dir, 't0', 'c0', 'v0')
            ws2 = _stage_tc_bundle(run_dir, 't2', 'c2', 'v2')
            ws8 = _stage_tc_bundle(run_dir, 't8', 'c8', 'v8')
            workspaces = {'t0': ws0, 't2': ws2, 't8': ws8}
            settings = {
                'enabled': True, 'competition': 'name-that-llm', 'is_kernels_only': True,
                'max_mid': 3, 'prefix': 'zzt-ntl', 'account_pool_file': str(pool_path),
            }

            # Advance enough ticks for t0 to sit in score_wait on acct1 AND t2 to score on acct2,
            # while t8 waits cleanly in queued and then claims acct2 once t2 finishes!
            fb1 = mid_publisher.step_once(run_dir, settings, workspaces, api_factory=factory)
            by_cand_1 = {x['candidate']: x for x in fb1['items']}
            self.assertEqual(by_cand_1['c0']['account_name'], 'acct1')
            self.assertEqual(by_cand_1['c2']['account_name'], 'acct2')
            self.assertEqual(by_cand_1['c8']['phase'], 'queued')

            # Even if max_in_flight is forced to 3 (> 2 accounts), c8 must stay queued (not rejected_quota)
            # while both acct1 and acct2 are busy with active Type C items!
            settings_3 = {**settings, 'max_in_flight': 3}
            fb2 = mid_publisher.step_once(run_dir, settings_3, workspaces, api_factory=factory)
            by_cand_2 = {x['candidate']: x for x in fb2['items']}
            self.assertEqual(by_cand_2['c8']['phase'], 'queued')

            # Finish pipeline: c0 remains score_wait on acct1, while BOTH c2 and c8 score on acct2!
            fb = fb2
            for _ in range(14):
                fb = mid_publisher.step_once(run_dir, settings, workspaces, api_factory=factory)
            by_cand = {x['candidate']: x for x in fb['items']}
            self.assertEqual(by_cand['c0']['phase'], 'score_wait')
            self.assertEqual(by_cand['c0']['account_name'], 'acct1')
            self.assertEqual(by_cand['c2']['phase'], 'scored')
            self.assertEqual(by_cand['c2']['account_name'], 'acct2')
            self.assertEqual(by_cand['c2']['public_score'], 0.78)
            self.assertEqual(by_cand['c8']['phase'], 'scored')
            self.assertEqual(by_cand['c8']['account_name'], 'acct2')
            self.assertEqual(by_cand['c8']['public_score'], 0.78)
            # acct1 only ever received 1 kernel submission (never collided while in score_wait).
            self.assertEqual(len(apis['acct1'].pushed_kernels), 1)
            self.assertEqual(len(apis['acct2'].pushed_kernels), 2)

    def test_type_c_long_key_checkpoints_do_not_collide_in_staging_or_kernel_push(self):
        class CaptureKernelApi(FakePoolKaggleApi):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.pushed_sources = []

            def kernels_push(self, folder, timeout='3600'):
                meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
                code = (Path(folder) / meta['code_file']).read_text()
                self.pushed_sources.append((meta['id'], code))
                return super().kernels_push(folder, timeout=timeout)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            apis = {
                'acct1': CaptureKernelApi('owner1', daily_limit=5, is_kernels=True, public_score='0.71'),
                'acct2': CaptureKernelApi('owner2', daily_limit=5, is_kernels=True, public_score='0.79'),
            }
            factory = lambda acc: apis[acc['name']]
            run_dir = root / 'run'
            tid = 't8-maskfirst-cap-variant'
            ws = run_dir / 'tasks' / tid
            req_dir = run_dir / 'control' / 'mid-director-requests'
            req_dir.mkdir(parents=True)
            for idx in (1, 2):
                bdir = ws / f'bundle_{idx}'
                bdir.mkdir(parents=True)
                (bdir / 'infer.py').write_text(f"print('CAND_VERSION_{idx}')\n")
                (bdir / 'kernel-metadata.json').write_text(json.dumps({
                    'code_file': 'infer.py', 'language': 'python', 'kernel_type': 'script',
                    'enable_gpu': True, 'enable_internet': False,
                }))
                sub = ws / f'sub_{idx}.csv'
                sub.write_text(f'id,y\n1,0.{idx}\n')
                (req_dir / f'{tid}-{idx}.json').write_text(json.dumps({
                    'task_id': tid, 'workspace': str(ws), 'candidate': f'{tid}-{idx}',
                    'bundle_dir': str(bdir), 'submission_csv': str(sub),
                    'replay_argv': [], 'replay_gpu_mib': 0, 'development_evidence': [], 'source_references': [],
                }))
            val_script = root / 'ok_val.py'
            val_script.write_text(
                "import json, sys; from pathlib import Path\n"
                "Path(sys.argv[4]).write_text(json.dumps({'valid': True, 'delivery_valid': 1.0}))\n"
            )
            import sys as _sys
            settings = {
                'enabled': True, 'competition': 'name-that-llm', 'is_kernels_only': True,
                'max_mid': 2, 'prefix': 'zzt-ntl', 'account_pool_file': str(pool_path),
                'delivery_validation': {
                    'metric': 'delivery_valid', 'mode': 'max',
                    'command': [_sys.executable, str(val_script), '{candidate}', '{workspace}', '{development_candidate}', '{output}'],
                },
            }
            fb = None
            for _ in range(10):
                fb = mid_publisher.step_once(run_dir, settings, {tid: str(ws)}, api_factory=factory)
            by_cand = {x['candidate']: x for x in fb['items']}
            self.assertEqual(by_cand[f'{tid}-1']['phase'], 'scored')
            self.assertEqual(by_cand[f'{tid}-2']['phase'], 'scored')
            self.assertEqual(len(apis['acct1'].pushed_sources), 1)
            self.assertEqual(len(apis['acct2'].pushed_sources), 1)
            # Candidate 1 on acct1 MUST push CAND_VERSION_1; Candidate 2 on acct2 MUST push CAND_VERSION_2!
            self.assertIn('CAND_VERSION_1', apis['acct1'].pushed_sources[0][1])
            self.assertTrue(apis['acct1'].pushed_sources[0][0].startswith('owner1/'))
            self.assertIn('CAND_VERSION_2', apis['acct2'].pushed_sources[0][1])
            self.assertTrue(apis['acct2'].pushed_sources[0][0].startswith('owner2/'))
            ledger = json.loads((run_dir / 'control/MID_LEDGER.json').read_text())
            it1 = ledger['items'][f'{tid}::{tid}-1']
            it2 = ledger['items'][f'{tid}::{tid}-2']
            self.assertNotEqual(it1['kernel_dir'], it2['kernel_dir'])
            self.assertNotEqual(it1['delivery_check']['receipt'], it2['delivery_check']['receipt'])

    def test_type_c_cross_run_pool_occupancy_deferred_failover_and_single_replay(self):
        import sys as _sys

        class TogglePendingApi(FakePoolKaggleApi):
            def __init__(self, *args, hold_pending=False, **kwargs):
                super().__init__(*args, **kwargs)
                self.hold_pending = hold_pending

            def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
                res = super().competition_submit_code(file_name, message, competition, kernel, kernel_version, quiet=quiet)
                if self.hold_pending:
                    self.subs[-1].status = 'SubmissionStatus.PENDING'
                    self.subs[-1].public_score = None
                return res

        def _stage(run_dir: Path, tid: str, cand: str, tag: str, replay_argv=()):
            ws = run_dir / 'tasks' / tid
            b = ws / 'bundle'
            b.mkdir(parents=True, exist_ok=True)
            (b / 'infer.py').write_text(f"print('{tag}')\n")
            (b / 'kernel-metadata.json').write_text(json.dumps({
                'code_file': 'infer.py', 'language': 'python', 'kernel_type': 'script',
                'enable_gpu': True, 'enable_internet': False,
            }))
            (ws / 'MID.json').write_text(json.dumps({
                'candidate': cand, 'bundle_dir': 'bundle', 'submission_csv': '',
                'replay_argv': list(replay_argv), 'replay_gpu_mib': 0,
                'development_evidence': [], 'source_references': [],
            }))
            return str(ws)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            # Part A: Cross-run Type C occupancy + zero duplicate replay while queued
            apis = {
                'acct1': TogglePendingApi('owner1', daily_limit=5, is_kernels=True, hold_pending=True, public_score='0.71'),
                'acct2': TogglePendingApi('owner2', daily_limit=5, is_kernels=True, hold_pending=True, public_score='0.72'),
            }
            factory = lambda acc: apis[acc['name']]
            run_a = root / 'run_a'
            run_b = root / 'run_b'
            ws_a1 = _stage(run_a, 'ta1', 'ca1', 'a1')
            ws_a2 = _stage(run_a, 'ta2', 'ca2', 'a2')
            replay_log = root / 'replay_hits.txt'
            ws_b1 = _stage(
                run_b, 'tb1', 'cb1', 'b1',
                replay_argv=[_sys.executable, '-c', f"open({str(replay_log)!r}, 'a').write('hit\\n')"],
            )
            settings_a = {'enabled': True, 'competition': 'name-that-llm', 'is_kernels_only': True, 'max_mid': 2, 'prefix': 'ra', 'account_pool_file': str(pool_path)}
            settings_b = {'enabled': True, 'competition': 'name-that-llm', 'is_kernels_only': True, 'max_mid': 2, 'max_in_flight': 4, 'prefix': 'rb', 'account_pool_file': str(pool_path)}

            # Run A pushes BOTH acct1 & acct2 into score_wait (PENDING)
            for _ in range(6):
                fb_a = mid_publisher.step_once(run_a, settings_a, {'ta1': ws_a1, 'ta2': ws_a2}, api_factory=factory)
            self.assertEqual({x['phase'] for x in fb_a['items']}, {'score_wait'})

            # Run B polls 3 times while acct1 & acct2 are occupied by Run A (including across UTC midnight!):
            # MUST stay queued (NOT push to acct1/acct2, NOT rejected_quota) AND run replay ONLY ONCE!
            next_utc_day = date(2026, 11, 29)
            for idx in range(3):
                fb_b = mid_publisher.step_once(
                    run_b, settings_b, {'tb1': ws_b1}, api_factory=factory,
                    utc_today=next_utc_day if idx == 2 else None,
                )
            self.assertEqual(fb_b['items'][0]['phase'], 'queued')
            self.assertEqual(len(apis['acct1'].pushed_kernels), 1)
            self.assertEqual(len(apis['acct2'].pushed_kernels), 1)
            self.assertEqual(len(replay_log.read_text().splitlines()), 1)

            # Part B: Release acct1 & test transiently-busy failover on run_c!
            # acct1 completes in run_a -> run_b claims acct1 and scores!
            apis['acct1'].subs[-1].status = 'SubmissionStatus.COMPLETE'
            apis['acct1'].subs[-1].public_score = '0.71'
            apis['acct1'].hold_pending = False
            mid_publisher.step_once(run_a, settings_a, {'ta1': ws_a1, 'ta2': ws_a2}, api_factory=factory)
            for _ in range(6):
                fb_b = mid_publisher.step_once(run_b, settings_b, {'tb1': ws_b1}, api_factory=factory)
            self.assertEqual(fb_b['items'][0]['phase'], 'scored')
            self.assertEqual(fb_b['items'][0]['account_name'], 'acct1')
            # Still only 1 replay execution ever!
            self.assertEqual(len(replay_log.read_text().splitlines()), 1)

            # Part C: Failover when the only alternative account is transiently busy -> defers to queued, later succeeds!
            # Use a fresh pool with equal used_today=0 so acct1 deterministically gets cc1 and acct2 gets cc2.
            pool_path_c = _write_pool(root / 'pool_c', [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            apis_c = {
                'acct1': TogglePendingApi('owner1', daily_limit=5, is_kernels=True, hold_pending=True, public_score='0.80'),
                'acct2': TogglePendingApi('owner2', daily_limit=5, is_kernels=True, submit_error=RuntimeError('429 daily submission limit reached')),
            }
            factory_c = lambda acc: apis_c[acc['name']]
            run_c = root / 'run_c'
            ws_c1 = _stage(run_c, 'tc1', 'cc1', 'c1')
            ws_c2 = _stage(run_c, 'tc2', 'cc2', 'c2')
            settings_c = {'enabled': True, 'competition': 'name-that-llm', 'is_kernels_only': True, 'max_mid': 2, 'prefix': 'rc', 'account_pool_file': str(pool_path_c)}
            for _ in range(6):
                fb_c = mid_publisher.step_once(run_c, settings_c, {'tc1': ws_c1, 'tc2': ws_c2}, api_factory=factory_c)
            by_c = {x['candidate']: x for x in fb_c['items']}
            self.assertEqual(by_c['cc1']['phase'], 'score_wait', by_c)
            # cc2 hit 429 on acct2 while acct1 was transiently busy -> deferred to queued, NOT failed!
            self.assertEqual(by_c['cc2']['phase'], 'queued', by_c['cc2'])

            # Now cc1 finishes on acct1 -> cc2 automatically claims acct1 and scores!
            apis_c['acct1'].subs[-1].status = 'SubmissionStatus.COMPLETE'
            apis_c['acct1'].subs[-1].public_score = '0.80'
            apis_c['acct1'].hold_pending = False
            for _ in range(8):
                fb_c = mid_publisher.step_once(run_c, settings_c, {'tc1': ws_c1, 'tc2': ws_c2}, api_factory=factory_c)
            by_c = {x['candidate']: x for x in fb_c['items']}
            self.assertEqual(by_c['cc1']['phase'], 'scored')
            self.assertEqual(by_c['cc2']['phase'], 'scored')
            self.assertEqual(by_c['cc2']['account_name'], 'acct1')

    def test_http_400_response_body_triggers_eligibility_failover_and_diagnostics(self):
        class FakeHttp400Error(RuntimeError):
            def __init__(self, msg, body):
                super().__init__(msg)
                self.response = SimpleNamespace(status_code=400, text=body)

        elig_exc = FakeHttp400Error(
            '400 Client Error: Bad Request for url: https://api.kaggle.com/v1/competitions.CompetitionApiService/CreateSubmission',
            '{"code": 400, "message": "You must accept the competition rules before submitting."}',
        )
        self.assertTrue(kaggle_pool.is_eligibility_error(elig_exc))
        self.assertIn('accept the competition rules', kaggle_pool.format_api_error(elig_exc))

        bad_file_exc = FakeHttp400Error(
            '400 Client Error: Bad Request for url: https://api.kaggle.com/v1/competitions.CompetitionApiService/CreateSubmission',
            '{"code": 400, "message": "Invalid submission archive member"}',
        )
        self.assertFalse(kaggle_pool.is_eligibility_error(bad_file_exc))
        self.assertIn('Invalid submission archive member', kaggle_pool.format_api_error(bad_file_exc))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_path = _write_pool(root, [
                {'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0},
                {'name': 'acct2', 'owner': 'owner2', 'priority': 2, 'reserve_final': 0},
            ])
            apis = {
                'acct1': FakePoolKaggleApi('owner1', daily_limit=5, submit_error=elig_exc),
                'acct2': FakePoolKaggleApi('owner2', daily_limit=5, public_score='33.31562'),
            }
            factory = lambda acc: apis[acc['name']]

            # Case 1: HTTP 400 with rules-acceptance body automatically fails over to acct2 and scores
            run_dir = root / 'run_elig'
            ws = root / 'ws1'
            ws.mkdir(parents=True)
            sub = ws / 'submission.zip'
            sub.write_bytes(b'PK\x05\x06' + b'\x00' * 18)
            (ws / 'MID.json').write_text(json.dumps({'candidate': 'cand1', 'submission_csv': str(sub)}))
            settings = {
                'enabled': True, 'competition': 'google-verifiable-quantum-circuit-compilation',
                'is_kernels_only': False, 'max_mid': 2, 'prefix': 'q7',
                'account_pool_file': str(pool_path),
            }
            for _ in range(5):
                fb = mid_publisher.step_once(run_dir, settings, {'t1': ws}, api_factory=factory)
            item = fb['items'][0]
            self.assertEqual(item['phase'], 'scored', item)
            self.assertEqual(item['account_name'], 'acct2')
            self.assertEqual(item['public_score'], 33.31562)
            self.assertEqual(item['account_failovers'], 1)
            ledger_doc = json.loads((run_dir / 'control' / 'MID_LEDGER.json').read_text())
            fh = ledger_doc['items']['t1::cand1']['failover_history']
            self.assertEqual(len(fh), 1)
            self.assertIn('accept the competition rules', fh[0]['reason'])

            # Case 2: Non-eligibility HTTP 400 preserves full response body in item['error']
            apis2 = {'acct1': FakePoolKaggleApi('owner1', daily_limit=5, submit_error=bad_file_exc)}
            pool_path2 = _write_pool(root / 'p2', [{'name': 'acct1', 'owner': 'owner1', 'priority': 1, 'reserve_final': 0}])
            run_dir2 = root / 'run_bad'
            settings2 = {**settings, 'account_pool_file': str(pool_path2)}
            for _ in range(4):
                fb2 = mid_publisher.step_once(run_dir2, settings2, {'t1': ws}, api_factory=lambda acc: apis2[acc['name']])
            item2 = fb2['items'][0]
            self.assertEqual(item2['phase'], 'failed')
            self.assertIn('Invalid submission archive member', item2['error'])


if __name__ == '__main__':
    unittest.main()
