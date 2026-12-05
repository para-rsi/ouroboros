"""Offline tests for the blocked-task real-time help request channel."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from rsi_agent import director_help
from rsi_agent.bridge import read_json, write_json
from rsi_agent.director import Controller, failure

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO_ROOT / 'scripts' / 'check_help_requests.py'


def _make_config(base: Path, *, competition: bool = True) -> dict:
    for name in ('p', 'm', 'start'):
        (base / name).mkdir(parents=True, exist_ok=True)
        (base / name / 'INDEX.md').write_text(f'# {name}\n', encoding='utf-8')
    (base / 'p' / 'SKILL.md').write_text('# P fixture\n', encoding='utf-8')
    (base / 'start' / 'solver.py').write_text('print(1)\n', encoding='utf-8')
    cfg = {
        'schema_version': 1,
        'condition': 'D',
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
            'decision_changed': 'Stopped cleanly and documented minimal unblock steps.',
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
        ctrl.dispatch(_make_task(cfg, 't-missing-data', line_id='line-alpha'))
        entry = ctrl.state['tasks']['t-missing-data']
        ws = Path(entry['workspace'])
        ws.mkdir(parents=True, exist_ok=True)
        (ws / 'probe.py').write_text('print("ready")\n', encoding='utf-8')
        entry['native_invocations'] = 1
        entry['output'] = str(ws / 'RETURN.json')
        entry['evidence'] = str(run_dir / 'native' / 't-missing-data')
        Path(entry['evidence']).mkdir(parents=True, exist_ok=True)

        ret = _blocked_return(
            't-missing-data',
            reason='Missing input dataset bundle and isolated scorer mount on worker.',
            next_plan='Host: stage unlabeled dev bundle and isolated scorer, then rerun probe.',
        )
        ctrl.finish_return('t-missing-data', entry, ret)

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

        # Wait for spawned simulation helpers so TemporaryDirectory cleanup is race-free.
        for proc in ctrl.processes.values():
            proc.wait(timeout=5)

    def test_in_place_status_edit_also_resolves_and_wakes_director(self):
        cfg = _make_config(self.base, competition=False)
        run_dir = self.base / 'run-inplace'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        ctrl.dispatch(_make_task(cfg, 't-eval', line_id='line-eval'))
        entry = ctrl.state['tasks']['t-eval']
        ws = Path(entry['workspace'])
        ws.mkdir(parents=True, exist_ok=True)
        entry['native_invocations'] = 1
        entry['evidence'] = str(run_dir / 'native' / 't-eval')
        Path(entry['evidence']).mkdir(parents=True, exist_ok=True)
        ctrl.finish_return(
            't-eval',
            entry,
            _blocked_return(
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

    def test_boss_approval_guardrail_for_network_and_main_account(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-boss'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        for tid, reason in [
            ('t-proxy-403', 'Official download GET returned 403 at proxy CONNECT stage; needs network whitelist.'),
            ('t-main-acct', 'Submission quota exhausted; requires 动用主号 / main account permission.'),
        ]:
            ctrl.dispatch(_make_task(cfg, tid, line_id=tid))
            entry = ctrl.state['tasks'][tid]
            Path(entry['workspace']).mkdir(parents=True, exist_ok=True)
            entry['native_invocations'] = 1
            entry['evidence'] = str(run_dir / 'native' / tid)
            Path(entry['evidence']).mkdir(parents=True, exist_ok=True)
            ctrl.finish_return(tid, entry, _blocked_return(tid, reason=reason))

        recs = director_help.load_help_requests(run_dir / 'control' / 'HELP_REQUESTS.jsonl', strict=True)
        self.assertEqual(len(recs), 2)
        for rec in recs:
            self.assertEqual(rec['action_owner'], director_help.OWNER_BOSS_APPROVAL)
            self.assertTrue(rec['requires_boss_approval'])
            self.assertFalse(rec['auto_action_allowed'])
            self.assertIn('boss approval', rec['policy_note'].lower())

        chk = _run_check(str(run_dir))
        self.assertEqual(chk.returncode, 0)
        self.assertIn('[BOSS_APPROVAL]', chk.stdout)
        self.assertIn('boss_approval=2', chk.stdout)

        # Attempting to resolve without --boss-approved MUST be refused!
        refused = _run_check('--resolve', str(run_dir), '--id', 't-proxy-403', '--resolution', 'tried auto-allow')
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn('boss approval', refused.stderr.lower())
        still_open = director_help.load_help_requests(run_dir / 'control' / 'HELP_REQUESTS.jsonl', strict=True)
        self.assertEqual(still_open[0]['status'], 'open')

        # Resolving WITH --boss-approved succeeds.
        approved = _run_check(
            '--resolve', str(run_dir),
            '--id', 't-proxy-403',
            '--resolution', 'Boss approved whitelisting official mirror domain.',
            '--by', 'boss',
            '--boss-approved',
        )
        self.assertEqual(approved.returncode, 0, approved.stdout + approved.stderr)
        after = director_help.load_help_requests(run_dir / 'control' / 'HELP_REQUESTS.jsonl', strict=True)
        self.assertEqual(after[0]['status'], 'resolved')
        self.assertTrue(after[0].get('boss_approved'))
        # Second boss item still open -> check script still returns 0!
        self.assertEqual(_run_check(str(run_dir)).returncode, 0)

    def test_credentials_are_redacted_everywhere(self):
        cfg = _make_config(self.base, competition=True)
        run_dir = self.base / 'run-redact'
        ctrl = Controller(run_dir, cfg)
        self.addCleanup(ctrl.budget.close)

        secrets = [
            'sk-supersecretkey1234567890',
            'ghp_abcdef1234567890ABCDEF',
            'mySuperKaggleKey999',
            'topSecretProxyPass',
        ]
        ctrl.dispatch(_make_task(cfg, 't-sec', line_id='line-sec'))
        entry = ctrl.state['tasks']['t-sec']
        Path(entry['workspace']).mkdir(parents=True, exist_ok=True)
        entry['native_invocations'] = 1
        entry['evidence'] = str(run_dir / 'native' / 't-sec')
        Path(entry['evidence']).mkdir(parents=True, exist_ok=True)
        ret = _blocked_return(
            't-sec',
            reason=(
                f'Proxy https://user:{secrets[3]}@proxy.local returned 403 with '
                f'Authorization: Bearer {secrets[0]} and KAGGLE_KEY={secrets[2]}'
            ),
            next_plan=f'Do not reuse {secrets[1]}; ask boss for whitelist approval.',
        )
        ctrl.finish_return('t-sec', entry, ret)

        raw_jsonl = (run_dir / 'control' / 'HELP_REQUESTS.jsonl').read_text(encoding='utf-8')
        live_json = (run_dir / 'live' / 'HELP_REQUESTS.json').read_text(encoding='utf-8')
        board_md = (run_dir / 'live' / 'BOARD.md').read_text(encoding='utf-8')
        help_board_section = board_md.split('## Help Requests', 1)[1]
        chk = _run_check(str(run_dir))
        for blob in (raw_jsonl, live_json, help_board_section, chk.stdout):
            for secret in secrets:
                self.assertNotIn(secret, blob)
        self.assertIn('[REDACTED]', raw_jsonl)

    def test_classification_matrix_and_deduplication(self):
        cases = [
            ('Proxy CONNECT returned 403', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Need 开放网络白名单 for external mirror', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Need 动用主号 to submit', '', '', director_help.OWNER_BOSS_APPROVAL, True),
            ('Missing dataset mount and Python venv interpreter', '', '', director_help.OWNER_HOST_DATA_OR_ENV, False),
            ('Asset/scorer gap: dataset mirror is missing; local dev proxy shows partial signal', '', '', director_help.OWNER_HOST_DATA_OR_ENV, False),
            ('Host evaluation window timed out at 180s; only save-candidate available', '', '', director_help.OWNER_HOST_EVAL_OR_TOOLING, False),
            ('Unexpected external lock held by unknown process', '', '', director_help.OWNER_OPERATOR_TRIAGE, False),
        ]
        for reason, conc, nplan, exp_owner, exp_boss in cases:
            cls = director_help.classify_blocker(reason, conc, nplan)
            self.assertEqual(cls['action_owner'], exp_owner, reason)
            self.assertEqual(cls['requires_boss_approval'], exp_boss, reason)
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
