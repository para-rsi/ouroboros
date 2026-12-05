"""Offline tests for the blocked-task real-time help request channel."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from rsi_agent import director_help
from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO_ROOT / 'scripts' / 'check_help_requests.py'


def _make_config(base: Path, *, competition: bool = True, condition: str = 'D') -> dict:
    for name in ('p', 'm', 'start'):
        (base / name).mkdir(parents=True, exist_ok=True)
        (base / name / 'INDEX.md').write_text(f'# {name}\n', encoding='utf-8')
    (base / 'p' / 'SKILL.md').write_text('# P fixture\n', encoding='utf-8')
    (base / 'start' / 'solver.py').write_text('print(1)\n', encoding='utf-8')
    cfg = {
        'schema_version': 1,
        'condition': condition,
        'backend': 'simulation',
        'max_executors': 2,
        'budget': {
            'deadline_epoch': time.time() + 600,
            'model_requests': 20,
            'request_bytes': 200000,
            'max_output_tokens': 1024,
            'gpu_seconds': 0,
        },
        'model': {'name': 'fixture', 'base_url': 'http://127.0.0.1:9'},
        'inputs': {
            'p_path': str(base / 'p'),
            'm_path': str(base / 'm'),
            'history_paths': [],
            'p_version': 'fixture-p',
            'm_version': 'fixture-m',
        },
        'task': {
            'question': 'Help channel fixture',
            'hypothesis': 'fixture',
            'startpoint': str(base / 'start'),
            'metrics': {'primary': 'score', 'direction': 'max'},
            'rules': ['fixture'],
            'return_conditions': ['fixture'],
            'boundaries': [],
        },
        'simulation': {'decisions': {}, 'tasks': {}},
    }
    if competition:
        cfg['profile'] = 'competition'
    return cfg


def _make_task(cfg: dict, tid: str, *, line_id: str | None = None, startpoint: str | None = None) -> dict:
    task = dict(cfg['task'], id=tid, budget={'seconds': 120})
    if line_id:
        task['line_id'] = line_id
    if startpoint:
        task['startpoint'] = startpoint
    return task


def _blocked_return(
    tid: str,
    *,
    reason: str,
    conclusion: str = 'Blocked on missing host resource, not an algorithmic refutation.',
    next_plan: str = 'Host: stage the missing dataset mount and isolated scorer, then resume.',
    decision_changed: str = 'Stopped cleanly and documented minimal unblock steps.',
    evidence_refs: list[str] | None = None,
) -> dict:
    ret = failure(tid, reason, status='blocked')
    ret.update(
        action='finish',
        conclusion=conclusion,
        evidence_level='blocked_preflight',
        next_plan=next_plan,
        plan_outcome={
            'what_happened': 'Verified local code and stopped cleanly before surrogate run.',
            'evidence_refs': evidence_refs or ['READINESS_MATRIX.json'],
            'decision_changed': decision_changed,
        },
    )
    return ret


def _run_check(*args: str) -> subprocess.CompletedProcess[str]:
    # Run with system python3 (no PYTHONPATH) to prove zero third-party/venv dependency.
    py = '/usr/bin/python3' if Path('/usr/bin/python3').is_file() else sys.executable
    return subprocess.run(
        [py, str(CHECK_SCRIPT), *args],
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=15,
    )


def _dispatch_and_block(ctrl: Controller, cfg: dict, tid: str, *, line_id: str, ret: dict) -> Path:
    ctrl.dispatch(_make_task(cfg, tid, line_id=line_id))
    entry = ctrl.state['tasks'][tid]
    ws = Path(entry['workspace'])
    ws.mkdir(parents=True, exist_ok=True)
    entry['native_invocations'] = 1
    entry['output'] = str(ws / 'RETURN.json')
    entry['evidence'] = str(ctrl.root / 'native' / tid)
    Path(entry['evidence']).mkdir(parents=True, exist_ok=True)
    ctrl.finish_return(tid, entry, ret)
    return ws


class HelpChannelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_end_to_end_blocked_to_resolved_to_director_resume(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'comp-r1' / 'run'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        # 1. Dispatch task and simulate a blocked receipt.
        ret = _blocked_return(
            't-missing-data',
            reason='Missing input dataset bundle and isolated scorer mount on worker.',
            next_plan='Host: stage unlabeled dev bundle and isolated scorer, then rerun probe.',
        )
        ws = _dispatch_and_block(ctrl, cfg, 't-missing-data', line_id='line-alpha', ret=ret)
        (ws / 'probe.py').write_text('print("ready")\n', encoding='utf-8')

        # 2. Verify control/HELP_REQUESTS.jsonl has an open structured record.
        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        self.assertTrue(help_file.is_file())
        records = director_help.load_help_requests(help_file, strict=True)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec['request_id'], 'help-t-missing-data-1')
        self.assertEqual(rec['task_id'], 't-missing-data')
        self.assertEqual(rec['line_id'], 'line-alpha')
        self.assertEqual(rec['status'], 'open')
        self.assertEqual(rec['action_owner'], director_help.OWNER_HOST_DATA_OR_ENV)
        self.assertFalse(rec['requires_boss_approval'])
        self.assertIn('Missing input dataset bundle', rec['blocker_summary'])
        self.assertIn('stage unlabeled dev bundle', rec['unblock_steps'])
        self.assertTrue(rec['created_at'].endswith('Z'))

        # 3. Remote check script returns 0 (wakeup needed) and prints summary.
        chk_open = _run_check(str(run_dir))
        self.assertEqual(chk_open.returncode, 0, chk_open.stdout + chk_open.stderr)
        self.assertIn('[HELP_CHECK OPEN', chk_open.stdout)
        self.assertIn('help-t-missing-data-1', chk_open.stdout)
        self.assertIn('t-missing-data', chk_open.stdout)
        self.assertIn('host_data_or_env', chk_open.stdout)

        # Also works when given the parent competition dir or wave dir.
        chk_wave = _run_check(str(self.base))
        self.assertEqual(chk_wave.returncode, 0, chk_wave.stdout + chk_wave.stderr)
        self.assertIn('comp-r1', chk_wave.stdout)

        # 4. Simulate Director having handled rev=1 and entered idle wait.
        rev_before_resolve = ctrl.state['revision']
        ctrl.state['last_director_revision'] = rev_before_resolve

        # 5. Operator resolves the help request via CLI --resolve.
        res_proc = _run_check(
            '--resolve', str(run_dir),
            '--id', 'help-t-missing-data-1',
            '--resolution', 'Staged dev bundle and bound isolated scorer.',
            '--by', 'kaggle-session',
            '--resume-hint', 'Reuse probe.py in workspace; dataset mounted at data/dev.',
        )
        self.assertEqual(res_proc.returncode, 0, res_proc.stdout + res_proc.stderr)
        self.assertIn('[HELP_RESOLVE OK]', res_proc.stdout)

        # 6. Check script now returns 1 (no open help requests).
        chk_after = _run_check(str(run_dir))
        self.assertEqual(chk_after.returncode, 1, chk_after.stdout + chk_after.stderr)
        self.assertIn('[HELP_CHECK NONE', chk_after.stdout)
        self.assertIn('resolved=1', chk_after.stdout)

        # 7. Controller sync detects resolution, bumps revision (wakes Director), updates BOARD/live.
        ctrl.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl.state['revision'], rev_before_resolve + 1)
        live_help = read_json(run_dir / 'live' / 'HELP_REQUESTS.json')
        self.assertEqual(live_help['open'], [])
        self.assertEqual(len(live_help['resolved_pending_resume']), 1)
        pending = live_help['resolved_pending_resume'][0]
        self.assertEqual(pending['task_id'], 't-missing-data')
        self.assertEqual(pending['resumable_startpoint'], str(ws))
        self.assertIn('Staged dev bundle', pending['resolution'])
        board_md = (run_dir / 'live' / 'BOARD.md').read_text(encoding='utf-8')
        self.assertIn('Unblocked Tasks Ready to Resume', board_md)
        self.assertIn('t-missing-data', board_md)

        # 8. Director fresh turn sees resolved_pending_resume in prompt & two-anchor brief.
        rev_str = str(ctrl.state['revision'])
        ctrl.config['simulation']['decisions'][rev_str] = {
            'output': {
                'id': 'dec-resume',
                'action': 'wait',
                'based_on_revision': ctrl.state['revision'],
                'reason': 'fixture',
                'evidence_refs': [],
            }
        }
        ctrl.start_director()
        spec0 = read_json(Path(ctrl.state['director']['evidence']) / 'SPEC.json')
        self.assertIn('resolved_pending_resume', spec0['prompt'])
        self.assertIn('Unblocked Tasks Ready to Resume', spec0['prompt'])
        self.assertIn('unblocked_ready=1(t-missing-data)', spec0['prompt'])
        self.assertIn('Staged dev bundle', spec0['prompt'])

        # 9. Director resumed session (delta_update=True in competition mode) ALSO sees help_requests!
        ctrl.config['director_session_reuse'] = True
        work_dir = run_dir / 'director' / 'workspace'
        work_dir.mkdir(parents=True, exist_ok=True)
        ctrl.state['director_session'] = {
            'session': 'sess-reuse-1',
            'turns': 1,
            'last_revision': ctrl.state['revision'] - 1,
            'seen_candidate_ids': [],
            'seen_research_ids': [],
            'task_sigs': {},
            'research_count': 0,
            'model': 'fixture',
            'auth_mode': 'gateway',
            'workspace': str(work_dir),
            'compaction_count': 0,
        }
        ctrl.start_director()
        spec1 = read_json(Path(ctrl.state['director']['evidence']) / 'SPEC.json')
        self.assertTrue(spec1['resume'])
        self.assertIn('"delta_update": true', spec1['prompt'])
        self.assertIn('"help_requests"', spec1['prompt'])
        self.assertIn('resolved_pending_resume', spec1['prompt'])
        self.assertIn('unblocked_ready=1(t-missing-data)', spec1['prompt'])

        # 10. Director re-dispatches continuation task -> request marked resumed, cleared from pending.
        ctrl.dispatch(_make_task(cfg, 't-missing-data-resume', line_id='line-alpha', startpoint=str(ws)))
        self.assertIsNone(ctrl.director_help_context())
        live_after = read_json(run_dir / 'live' / 'HELP_REQUESTS.json')
        self.assertEqual(live_after['resolved_pending_resume'], [])
        self.assertEqual(len(live_after['resumed']), 1)
        self.assertEqual(live_after['resumed'][0]['resumed_by_task_id'], 't-missing-data-resume')

        for proc in ctrl.processes.values():
            proc.wait(timeout=5)

    def test_in_place_status_edit_also_resolves_and_wakes_director(self):
        cfg = _make_config(self.base, competition=False)
        run_dir = self.base / 'run-inplace'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        _dispatch_and_block(
            ctrl,
            cfg,
            't-eval',
            line_id='line-eval',
            ret=_blocked_return(
                't-eval',
                reason='Host evaluation window timed out at 180s; only save-candidate is available.',
                next_plan='Host: authorize a 1200s evaluation window and rerun.',
            ),
        )
        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        recs = director_help.load_help_requests(help_file, strict=True)
        self.assertEqual(recs[0]['action_owner'], director_help.OWNER_HOST_EVAL_OR_TOOLING)
        self.assertFalse(recs[0]['requires_boss_approval'])

        # Simulate manual in-place edit changing status open -> resolved.
        rec = recs[0]
        rec['status'] = 'resolved'
        rec['resolution'] = 'Increased evaluation timeout to 1200s'
        help_file.write_text(json.dumps(rec, ensure_ascii=False) + '\n', encoding='utf-8')

        self.assertEqual(_run_check(str(run_dir)).returncode, 1)
        rev0 = ctrl.state['revision']
        ctrl.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl.state['revision'], rev0 + 1)
        hctx = ctrl.director_help_context()
        self.assertIsNotNone(hctx)
        self.assertEqual(len(hctx['resolved_pending_resume']), 1)
        self.assertEqual(hctx['resolved_pending_resume'][0]['task_id'], 't-eval')

    def test_severe_1_unified_redaction_everywhere_and_before_truncation(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-redact'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        secrets = [
            'sk-supersecretkey1234567890',
            'ghp_abcdef1234567890ABCDEF',
            'mySuperKaggleAutoKey999',
            'topSecretProxyPass',
            'myCookieSessionVal888',
            'myCookieCsrfVal777',
            'myXApiKeySecret666',
            'mySignedAwsSig555',
            'mySignedUrlTok444',
            'manualResolutionCookie333',
            'manualHintXApiKey222',
            'boundaryKaggleAutoKey111',
        ]
        # Place a secret right across the 100-char BOARD truncation boundary to prove redact-before-truncate.
        pad = 'x' * 75
        ret = _blocked_return(
            't-sec',
            reason=(
                f'{pad} KAGGLE_AUTO_API_KEY={secrets[11]} '
                f'Cookie: sid={secrets[4]}; csrf={secrets[5]} '
                f'x-api-key: {secrets[6]} '
                f'Proxy https://user:{secrets[3]}@proxy.local returned 403 '
                f'Authorization: Bearer {secrets[0]} '
                f'KAGGLE_AUTO_API_KEY={secrets[2]} '
                f'url=https://s3.example.com/obj?X-Amz-Signature={secrets[7]}&token={secrets[8]}'
            ),
            next_plan=f'Do not reuse {secrets[1]}; ask boss for whitelist approval.',
        )
        _dispatch_and_block(ctrl, cfg, 't-sec', line_id='line-sec', ret=ret)

        raw_jsonl = (run_dir / 'control' / 'HELP_REQUESTS.jsonl').read_text(encoding='utf-8')
        live_json = (run_dir / 'live' / 'HELP_REQUESTS.json').read_text(encoding='utf-8')
        board_md = (run_dir / 'live' / 'BOARD.md').read_text(encoding='utf-8')
        chk = _run_check(str(run_dir))
        chk_json = _run_check('--json', str(run_dir))

        # Check ENTIRE BOARD.md (including the ordinary terminal-tasks table, not only Help Requests!).
        for blob_name, blob in [
            ('raw_jsonl', raw_jsonl),
            ('live_json', live_json),
            ('full_board_md', board_md),
            ('check_stdout', chk.stdout),
            ('check_json', chk_json.stdout),
        ]:
            for secret in secrets[:9] + [secrets[11]]:
                self.assertNotIn(secret, blob, f'Leaked {secret} in {blob_name}')
        self.assertIn('[REDACTED]', raw_jsonl)

        # Now simulate an in-place manual edit inserting raw credentials into resolution & resume_hint.
        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        recs = director_help.load_help_requests(help_file, strict=True)
        rec = dict(recs[0])
        rec['status'] = 'resolved'
        rec['boss_approved'] = True
        rec['resolution'] = f'Approved with Cookie: sess={secrets[9]} and https://dl.example.com/a?sig={secrets[7]}'
        rec['resume_hint'] = f'Do not pass x-api-key: {secrets[10]} or KAGGLE_AUTO_API_KEY={secrets[2]}'
        help_file.write_text(json.dumps(rec, ensure_ascii=False) + '\n', encoding='utf-8')

        ctrl.sync_help_requests(wake_director=True)
        live_after = (run_dir / 'live' / 'HELP_REQUESTS.json').read_text(encoding='utf-8')
        board_after = (run_dir / 'live' / 'BOARD.md').read_text(encoding='utf-8')

        # Also check Director prompt (including pending-resume feedback and compact_return).
        ctrl.config['simulation']['decisions'][str(ctrl.state['revision'])] = {
            'output': {
                'id': 'dec-redact',
                'action': 'wait',
                'based_on_revision': ctrl.state['revision'],
                'reason': 'fixture',
                'evidence_refs': [],
            }
        }
        ctrl.start_director()
        spec = read_json(Path(ctrl.state['director']['evidence']) / 'SPEC.json')
        for proc in ctrl.processes.values():
            proc.wait(timeout=5)

        for blob_name, blob in [
            ('live_after', live_after),
            ('board_after', board_after),
            ('director_prompt', spec['prompt']),
        ]:
            for secret in secrets:
                self.assertNotIn(secret, blob, f'Leaked {secret} in {blob_name}')

    def test_severe_2_boss_approval_enforced_on_write_consume_and_decision_changed(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-boss'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        # Case A: Standard proxy 403 blocker.
        _dispatch_and_block(
            ctrl,
            cfg,
            't-proxy-403',
            line_id='t-proxy-403',
            ret=_blocked_return(
                't-proxy-403',
                reason='Official download GET returned 403 at proxy CONNECT stage; needs network whitelist.',
            ),
        )
        # Case B: Sensitive request ONLY expressed inside plan_outcome.decision_changed (displayed as unblock_steps).
        _dispatch_and_block(
            ctrl,
            cfg,
            't-dc-whitelist',
            line_id='t-dc-whitelist',
            ret=_blocked_return(
                't-dc-whitelist',
                reason='Missing external reference mirror on worker.',
                conclusion='Cannot fetch external archive locally.',
                next_plan='',
                decision_changed='Request network whitelist / 外网放行 for upstream reference endpoint.',
            ),
        )

        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        recs = director_help.load_help_requests(help_file, strict=True)
        self.assertEqual(len(recs), 2)
        for rec in recs:
            self.assertEqual(rec['action_owner'], director_help.OWNER_BOSS_APPROVAL, rec['task_id'])
            self.assertTrue(rec['requires_boss_approval'], rec['task_id'])
            self.assertFalse(rec['auto_action_allowed'])

        # CLI --resolve without --boss-approved MUST be refused.
        refused = _run_check('--resolve', str(run_dir), '--id', 't-proxy-403', '--resolution', 'tried auto-allow')
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn('boss approval', refused.stderr.lower())

        # In-place manual edit setting status=resolved WITHOUT boss_approved=true (and even trying to strip flag!).
        tampered = []
        for r in recs:
            row = dict(r)
            row['status'] = 'resolved'
            row['resolution'] = 'Hand-edited resolved without boss approval'
            if row['task_id'] == 't-proxy-403':
                row['boss_approved'] = 'true'  # non-bool string MUST NOT bypass strict `is True` check!
            else:
                row['requires_boss_approval'] = False  # downgrade attempt MUST NOT bypass!
                row['action_owner'] = 'host_data_or_env'
            tampered.append(row)
        help_file.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in tampered) + '\n', encoding='utf-8')

        # Precheck MUST STILL alert (exit 0) and flag BOSS_APPROVAL_MISSING!
        chk_tampered = _run_check(str(run_dir))
        self.assertEqual(chk_tampered.returncode, 0, chk_tampered.stdout + chk_tampered.stderr)
        self.assertIn('[HELP_CHECK OPEN', chk_tampered.stdout)
        self.assertIn('[BOSS_APPROVAL_MISSING]', chk_tampered.stdout)
        self.assertIn('open=2', chk_tampered.stdout)

        # Controller MUST NOT move them to resolved_pending_resume or bump revision!
        rev_before = ctrl.state['revision']
        ctrl.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl.state['revision'], rev_before)
        live = read_json(run_dir / 'live' / 'HELP_REQUESTS.json')
        self.assertEqual(live['resolved_pending_resume'], [])
        self.assertEqual(len(live['open']), 2)
        self.assertTrue(all(item.get('boss_approval_missing') for item in live['open']))

        # Now approve BOTH via CLI --boss-approved -> transitions cleanly to resolved!
        for tid in ('t-proxy-403', 't-dc-whitelist'):
            ok = _run_check(
                '--resolve', str(run_dir),
                '--id', tid,
                '--resolution', 'Boss approved official mirror whitelist.',
                '--by', 'boss',
                '--boss-approved',
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        self.assertEqual(_run_check(str(run_dir)).returncode, 1)
        ctrl.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl.state['revision'], rev_before + 1)
        live_ok = read_json(run_dir / 'live' / 'HELP_REQUESTS.json')
        self.assertEqual(live_ok['open'], [])
        self.assertEqual(len(live_ok['resolved_pending_resume']), 2)

    def test_severe_3_io_errors_do_not_crash_main_loop_or_closeout_or_resume(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-io'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        _dispatch_and_block(
            ctrl,
            cfg,
            't-io',
            line_id='line-io',
            ret=_blocked_return('t-io', reason='Missing dataset weights on worker.'),
        )
        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        good_live = read_json(run_dir / 'live' / 'HELP_REQUESTS.json')
        self.assertEqual(len(good_live['open']), 1)

        # 1. Corrupt file with truncated invalid UTF-8 bytes during research AND closeout.
        help_file.write_bytes(b'\xff\xfe{"status":"open"')
        rev0 = ctrl.state['revision']
        payload_research = ctrl.sync_help_requests(wake_director=True, force=True)
        self.assertEqual(len(payload_research['open']), 1)  # Retained last good snapshot!
        self.assertEqual(ctrl.state['revision'], rev0)
        self.assertEqual(read_json(run_dir / 'live' / 'HELP_REQUESTS.json')['open'][0]['task_id'], 't-io')

        # Also survives in closeout phase without raising.
        ctrl.state['phase'] = 'closeout'
        payload_closeout = ctrl.sync_help_requests(wake_director=True, force=True)
        self.assertEqual(len(payload_closeout['open']), 1)

        # 2. Unreadable file (PermissionError via mock) does not crash sync or BOARD refresh.
        with mock.patch.object(Path, 'read_bytes', side_effect=PermissionError('Permission denied')):
            ctrl.sync_help_requests(wake_director=True, force=True)
            ctrl.refresh_shared_board()

        # 3. Initial persist failure in record_blocked_help_request does not crash finish_return.
        ctrl.state['phase'] = 'research'
        with mock.patch.object(director_help, 'append_help_request', side_effect=OSError('Disk full')):
            _dispatch_and_block(
                ctrl,
                cfg,
                't-io-2',
                line_id='line-io-2',
                ret=_blocked_return('t-io-2', reason='Missing interpreter env on host.'),
            )
        self.assertEqual(ctrl.state['tasks']['t-io-2']['status'], 'blocked')

        # 4. Write failure on live/HELP_REQUESTS.json does not crash sync_help_requests.
        help_file.write_text(
            json.dumps({
                'schema_version': 1,
                'request_id': 'help-t-io-1',
                'task_id': 't-io',
                'line_id': 'line-io',
                'status': 'open',
                'blocker_summary': 'Missing dataset weights on worker.',
            }) + '\n',
            encoding='utf-8',
        )
        with mock.patch.object(director_help, '_write_json_atomic', side_effect=OSError('Read-only live fs')):
            ctrl.sync_help_requests(wake_director=True, force=True)

        # 5. Resuming a Controller when HELP_REQUESTS.jsonl has corrupt UTF-8 does not crash __init__/BOARD refresh!
        ctrl.state['phase'] = 'research'
        ctrl.save()
        ctrl.budget.close()
        help_file.write_bytes(b'\x80\x81bad-utf8')
        ctrl_resumed = Controller(run_dir, None, resume=True)
        self.addCleanup(ctrl_resumed.budget.close)
        self.assertTrue((run_dir / 'live' / 'BOARD.md').is_file())

    def test_severe_4_invalid_status_empty_log_and_general_6_missing_newline(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-status'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        _dispatch_and_block(
            ctrl,
            cfg,
            't-st',
            line_id='line-st',
            ret=_blocked_return('t-st', reason='Missing dataset mirror on host.'),
        )
        help_file = run_dir / 'control' / 'HELP_REQUESTS.jsonl'
        orig_text = help_file.read_text(encoding='utf-8')

        # 1. Misspelled status ("resolvd") -> precheck exits 0 (ERROR), Controller retains previous snapshot!
        bad_rec = json.loads(orig_text.strip())
        bad_rec['status'] = 'resolvd'
        help_file.write_text(json.dumps(bad_rec, ensure_ascii=False) + '\n', encoding='utf-8')
        chk_typo = _run_check(str(run_dir))
        self.assertEqual(chk_typo.returncode, 0, chk_typo.stdout + chk_typo.stderr)
        self.assertIn('[HELP_CHECK ERROR', chk_typo.stdout)
        self.assertIn('invalid status', chk_typo.stdout.lower())
        retained = ctrl.sync_help_requests(wake_director=True, force=True)
        self.assertEqual(len(retained['open']), 1)

        # 2. Existing-but-empty / whitespace-only log -> precheck exits 0 (ERROR), Controller retains snapshot!
        for content in ('', '   \n\t\n'):
            help_file.write_text(content, encoding='utf-8')
            chk_empty = _run_check(str(run_dir))
            self.assertEqual(chk_empty.returncode, 0, chk_empty.stdout + chk_empty.stderr)
            self.assertIn('[HELP_CHECK ERROR', chk_empty.stdout)
            retained = ctrl.sync_help_requests(wake_director=True, force=True)
            self.assertEqual(len(retained['open']), 1)

        # 3. General #6: Restore valid single line WITHOUT trailing newline, then CLI --resolve -> valid JSONL!
        help_file.write_text(orig_text.rstrip('\n'), encoding='utf-8')
        self.assertFalse(help_file.read_text(encoding='utf-8').endswith('\n'))
        res = _run_check(
            '--resolve', str(run_dir),
            '--id', 'help-t-st-1',
            '--resolution', 'Staged mirror cleanly.',
            '--by', 'operator',
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        lines = help_file.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 2)
        for ln in lines:
            json.loads(ln)  # Both lines parse cleanly; no glued JSON objects!
        self.assertEqual(_run_check(str(run_dir)).returncode, 1)

        # Also verify append_help_request repairs a missing trailing newline atomically.
        help_file.write_text(help_file.read_text(encoding='utf-8').rstrip('\n'), encoding='utf-8')
        rec2 = director_help.build_help_request(
            't-st-2',
            {'task': {'line_id': 'line-st-2'}, 'workspace': str(run_dir / 'ws2'), 'native_invocations': 1},
            _blocked_return('t-st-2', reason='Missing venv on host.'),
            run_root=run_dir,
        )
        director_help.append_help_request(run_dir, rec2)
        all_recs = director_help.load_help_requests(help_file, strict=True)
        self.assertEqual(len(all_recs), 2)

    def test_severe_5_symlink_loop_enotdir_and_dir_log_trigger_error_exit_0(self):
        # 1. Symlink loop at comp/run -> ERROR, exit 0.
        wave_loop = self.base / 'wave-loop'
        (wave_loop / 'comp-loop').mkdir(parents=True)
        os.symlink('run', wave_loop / 'comp-loop' / 'run')
        chk_loop = _run_check(str(wave_loop))
        self.assertEqual(chk_loop.returncode, 0, chk_loop.stdout + chk_loop.stderr)
        self.assertIn('[HELP_CHECK ERROR', chk_loop.stdout)

        # 2. Symlink loop at HELP_REQUESTS.jsonl itself -> ERROR, exit 0.
        wave_log_loop = self.base / 'wave-log-loop'
        ctrl_dir = wave_log_loop / 'comp-a' / 'run' / 'control'
        ctrl_dir.mkdir(parents=True)
        os.symlink('HELP_REQUESTS.jsonl', ctrl_dir / 'HELP_REQUESTS.jsonl')
        chk_log_loop = _run_check(str(wave_log_loop))
        self.assertEqual(chk_log_loop.returncode, 0, chk_log_loop.stdout + chk_log_loop.stderr)
        self.assertIn('[HELP_CHECK ERROR', chk_log_loop.stdout)

        # 3. ENOTDIR: comp/run is a regular file instead of directory -> ERROR, exit 0.
        wave_enotdir = self.base / 'wave-enotdir'
        (wave_enotdir / 'comp-file').mkdir(parents=True)
        (wave_enotdir / 'comp-file' / 'run').write_text('not a dir\n', encoding='utf-8')
        chk_enotdir = _run_check(str(wave_enotdir))
        self.assertEqual(chk_enotdir.returncode, 0, chk_enotdir.stdout + chk_enotdir.stderr)
        self.assertIn('[HELP_CHECK ERROR', chk_enotdir.stdout)

        # 4. HELP_REQUESTS.jsonl is a directory -> ERROR, exit 0.
        wave_dirlog = self.base / 'wave-dirlog'
        (wave_dirlog / 'comp-dir' / 'run' / 'control' / 'HELP_REQUESTS.jsonl').mkdir(parents=True)
        chk_dirlog = _run_check(str(wave_dirlog))
        self.assertEqual(chk_dirlog.returncode, 0, chk_dirlog.stdout + chk_dirlog.stderr)
        self.assertIn('[HELP_CHECK ERROR', chk_dirlog.stdout)

    def test_general_1_view_read_does_not_consume_resolution_wakeup(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-g1'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        _dispatch_and_block(
            ctrl,
            cfg,
            't-g1',
            line_id='line-g1',
            ret=_blocked_return('t-g1', reason='Missing input data on host.'),
        )
        rev_at_stop = ctrl.state['revision']
        ctrl.state['last_director_revision'] = rev_at_stop
        ctrl.save()
        ctrl.budget.close()

        # Operator resolves while Controller is stopped.
        res = _run_check('--resolve', str(run_dir), '--id', 't-g1', '--resolution', 'Staged input data.')
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

        # Controller resumes -> __init__ calls refresh_shared_board() -> director_help_context().
        # View read MUST NOT consume help_requests_seen_resolved or swallow the wakeup!
        ctrl2 = Controller(run_dir, None, resume=True)
        self.addCleanup(ctrl2.budget.close)
        self.assertEqual(ctrl2.state['revision'], rev_at_stop)
        self.assertEqual(ctrl2.state.get('help_requests_seen_resolved') or [], [])
        # Extra view reads still do not consume.
        self.assertIsNotNone(ctrl2.director_help_context())
        ctrl2.refresh_shared_board()
        self.assertEqual(ctrl2.state.get('help_requests_seen_resolved') or [], [])

        # Main-loop sync in research phase consumes ONCE and bumps revision!
        ctrl2.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl2.state['revision'], rev_at_stop + 1)
        self.assertEqual(ctrl2.state['help_requests_seen_resolved'], ['help-t-g1-1'])

        # Repeating main-loop sync does NOT double-bump revision.
        ctrl2.sync_help_requests(wake_director=True)
        self.assertEqual(ctrl2.state['revision'], rev_at_stop + 1)

    def test_general_4_no_redispatch_guidance_in_closeout_or_non_d_conditions(self):
        # 1. Condition D in closeout phase.
        cfg_d = _make_config(self.base / 'd', competition=True, condition='D')
        run_d = self.base / 'run-closeout'
        ctrl_d = Controller(run_d, cfg_d)
        self.addCleanup(ctrl_d.budget.close)
        _dispatch_and_block(
            ctrl_d,
            cfg_d,
            't-close',
            line_id='line-close',
            ret=_blocked_return('t-close', reason='Missing dataset mirror.'),
        )
        self.assertEqual(_run_check('--resolve', str(run_d), '--id', 't-close', '--resolution', 'Staged late.').returncode, 0)
        ctrl_d.state['phase'] = 'closeout'
        rev_close = ctrl_d.state['revision']
        ctrl_d.sync_help_requests(wake_director=True, force=True)
        ctrl_d.refresh_shared_board()

        self.assertEqual(ctrl_d.state['revision'], rev_close)
        live_d = read_json(run_d / 'live' / 'HELP_REQUESTS.json')
        self.assertFalse(live_d['can_redispatch'])
        item_d = live_d['resolved_pending_resume'][0]
        self.assertNotIn('action_hint', item_d)
        self.assertNotIn('resumable_startpoint', item_d)
        self.assertEqual(item_d['status'], 'resolved')
        board_d = (run_d / 'live' / 'BOARD.md').read_text(encoding='utf-8')
        self.assertNotIn('Ready to Resume', board_d)
        self.assertNotIn('待续任务', board_d)
        self.assertIn('已解封事实', board_d)
        brief_lines = director_help.render_help_brief_lines(ctrl_d.director_help_context())
        self.assertEqual(brief_lines, ['**HELP**: unblocked=1(t-close)'])

        # 2. Condition S (no Director dispatch).
        cfg_s = _make_config(self.base / 's', competition=True, condition='S')
        cfg_s['max_executors'] = 1
        cfg_s['independent_tasks'] = [_make_task(cfg_s, 't-s1', line_id='line-s1')]
        run_s = self.base / 'run-cond-s'
        ctrl_s = Controller(run_s, cfg_s)
        self.addCleanup(ctrl_s.budget.close)
        _dispatch_and_block(
            ctrl_s,
            cfg_s,
            't-s1',
            line_id='line-s1',
            ret=_blocked_return('t-s1', reason='Missing dataset mirror.'),
        )
        self.assertEqual(_run_check('--resolve', str(run_s), '--id', 't-s1', '--resolution', 'Fixed.').returncode, 0)
        ctrl_s.sync_help_requests(wake_director=True, force=True)
        live_s = read_json(run_s / 'live' / 'HELP_REQUESTS.json')
        self.assertFalse(live_s['can_redispatch'])
        self.assertNotIn('action_hint', live_s['resolved_pending_resume'][0])

    def test_general_5_executor_role_distinguishes_blocked_and_stays_under_2kb(self):
        role_path = REPO_ROOT / 'integrations' / 'kaggle-auto' / 'competition_executor_role.md'
        raw = role_path.read_bytes()
        text = raw.decode('utf-8')
        self.assertLess(len(raw), 2048)
        self.assertIn('status=blocked', text)
        self.assertIn('failed', text)

    def test_classification_matrix_and_deduplication(self):
        cases = [
            ('Proxy CONNECT returned 403', '', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Need 开放网络白名单 for external mirror', '', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Need 动用主号 to submit', '', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Missing archive', '', '', 'Request network whitelist from boss', director_help.OWNER_BOSS_APPROVAL, True),
            ('Missing dataset mount and Python venv interpreter', '', '', '', director_help.OWNER_HOST_DATA_OR_ENV, False),
            ('Asset/scorer gap: dataset mirror is missing; local dev proxy shows partial signal', '', '', '', director_help.OWNER_HOST_DATA_OR_ENV, False),
            ('Host evaluation window timed out at 180s; only save-candidate available', '', '', '', director_help.OWNER_HOST_EVAL_OR_TOOLING, False),
            ('Unexpected external lock held by unknown process', '', '', '', director_help.OWNER_OPERATOR_TRIAGE, False),
        ]
        for reason, conc, nplan, dchg, exp_owner, exp_boss in cases:
            cls = director_help.classify_blocker(reason, conc, nplan, decision_changed=dchg)
            self.assertEqual(cls['action_owner'], exp_owner, reason or dchg)
            self.assertEqual(cls['requires_boss_approval'], exp_boss, reason or dchg)
            self.assertFalse(cls['auto_action_allowed'])

        # Deduplication: appending the same open request_id twice writes only one line.
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-dedup'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)
        ctrl.dispatch(_make_task(cfg, 't-dup', line_id='line-dup'))
        entry = ctrl.state['tasks']['t-dup']
        entry['native_invocations'] = 1
        ret = _blocked_return('t-dup', reason='Missing input files on remote host.')
        ctrl.record_blocked_help_request('t-dup', entry, ret)
        ctrl.record_blocked_help_request('t-dup', entry, ret)
        lines = [ln for ln in (run_dir / 'control' / 'HELP_REQUESTS.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)

    def test_check_script_error_conditions_and_non_blocked_isolation(self):
        # Missing path -> exit 0 (error must wake!)
        missing = _run_check(str(self.base / 'does-not-exist'))
        self.assertEqual(missing.returncode, 0)
        self.assertIn('[HELP_CHECK ERROR', missing.stdout)

        # No arguments -> exit 0 (error must wake!)
        no_args = _run_check()
        self.assertEqual(no_args.returncode, 0)
        self.assertIn('[HELP_CHECK ERROR', no_args.stdout)

        # Empty healthy wave dir (no HELP_REQUESTS.jsonl yet) -> exit 1
        wave_dir = self.base / 'wave-empty'
        (wave_dir / 'comp-a' / 'run' / 'control').mkdir(parents=True)
        empty_chk = _run_check(str(wave_dir))
        self.assertEqual(empty_chk.returncode, 1)
        self.assertIn('[HELP_CHECK NONE', empty_chk.stdout)

        # Corrupted JSONL -> exit 0 (error must wake!)
        bad_file = wave_dir / 'comp-a' / 'run' / 'control' / 'HELP_REQUESTS.jsonl'
        bad_file.write_text('{not valid json\n', encoding='utf-8')
        bad_chk = _run_check(str(wave_dir))
        self.assertEqual(bad_chk.returncode, 0)
        self.assertIn('[HELP_CHECK ERROR', bad_chk.stdout)

        # Non-blocked returns (completed / failed / refuted) never create HELP_REQUESTS.jsonl.
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-nonblocked'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)
        for st, tid in [('completed', 't-ok'), ('refuted', 't-ref'), ('failed', 't-fail')]:
            ctrl.dispatch(_make_task(cfg, tid, line_id=tid))
            entry = ctrl.state['tasks'][tid]
            Path(entry['workspace']).mkdir(parents=True, exist_ok=True)
            entry['native_invocations'] = 1
            entry['evidence'] = str(run_dir / 'native' / tid)
            Path(entry['evidence']).mkdir(parents=True, exist_ok=True)
            ret = failure(tid, 'normal outcome', status=st)
            ctrl.finish_return(tid, entry, ret)
        self.assertFalse((run_dir / 'control' / 'HELP_REQUESTS.jsonl').exists())
        self.assertEqual(_run_check(str(run_dir)).returncode, 1)


if __name__ == '__main__':
    unittest.main()
