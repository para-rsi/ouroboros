"""Dynamic asynchronous Kaggle MID submission publisher plugin."""
from pathlib import Path
import re
import subprocess
import sys
import time

from rsi_agent.bridge import read_json, write_json
from rsi_agent.plugins.plugin_api import ControllerPlugin


class MidPublisherPlugin(ControllerPlugin):
    name = 'mid_publisher'

    def __init__(self, options=None):
        super().__init__(options)
        self.mid_process = None
        self.next_mid_poll_epoch = 0

    def extend_schema(self, role, schema):
        if role == 'director':
            string = {'type': 'string'}
            nullable_string = {'type': ['string', 'null']}
            mid_submit = {
                'anyOf': [
                    {'type': 'null'},
                    {
                        'type': 'object',
                        'properties': {
                            'task_id': string,
                            'candidate': string,
                            'submission_csv': nullable_string,
                            'bundle_dir': nullable_string,
                        },
                        'required': ['task_id', 'candidate', 'submission_csv', 'bundle_dir'],
                        'additionalProperties': False,
                    },
                ]
            }
            schema['properties']['mid_submit'] = mid_submit
            if 'mid_submit' not in schema['required']:
                schema['required'].append('mid_submit')

    def prompt_guidance(self, role, controller):
        if controller is not None and not self.enabled(controller):
            return None
        if controller is not None and hasattr(controller, '_is_competition') and controller._is_competition():
            if role == 'director':
                return (
                    'MID校准已开启（remaining_mid>=1 且已预留 final）：Type C 里程碑直接在 DECISION 中写 '
                    'mid_submit:{task_id,candidate,submission_csv:null,bundle_dir}，宿主异步推 Kaggle 离线运行并回传 public_score。'
                )
            return None
        if role == 'director':
            return (
                '若上下文存在mid_submissions且remaining_mid>=1，说明宿主已按该比赛真实日限额（扣除了当日已用并预留final）'
                '开放异步中途校准名额。需要检验dev/LB是否对齐或隐藏重跑执行链路时，可在DECISION中附加'
                'mid_submit:{task_id,candidate,submission_csv?,bundle_dir?}由宿主异步提交并回传public_score；'
                'candidate可填短ID或candidate_id（如t1:1，宿主自动规范化），省略submission_csv时宿主自动取已通过'
                'delivery_validation的测试集交付文件（切勿传dev_oof.csv）；提交与等待期间保持主研究线继续运行。'
            )
        if role == 'executor':
            return (
                '异步中途校准（mid_submissions）：若任务在control/JOB.json与上下文开放了mid_submissions名额（max_mid>=1），'
                '可通过stage_mid暂存并由mid_status查询宿主异步回传的public_score（仍不得直接提交或上传）。'
            )
        return None

    @staticmethod
    def _mid_config(controller):
        value = controller.config.get('mid_submissions')
        return dict(value) if isinstance(value, dict) else {}

    def enabled(self, controller):
        return bool(self._mid_config(controller).get('enabled'))

    @staticmethod
    def _mid_host_python(controller):
        return (controller.config.get('mcp', {}).get('resource_service_python')
                or controller.config.get('native', {}).get('host_python')
                or sys.executable)

    def _mid_settings(self, controller):
        cfg = self._mid_config(controller)
        comp = cfg.get('competition') or controller.config.get('mcp', {}).get('binding', {}).get('competition')
        return {**cfg, 'competition': comp, 'prefix': cfg.get('prefix') or controller.root.name,
                'delivery_validation': controller.config.get('delivery_validation')}

    def max_slots(self, controller):
        return int((controller.state.get('mid_quota') or {}).get('max_mid', 0) or 0)

    @staticmethod
    def _utc_day_rolled_over(quota_state):
        if not isinstance(quota_state, dict):
            return False
        if quota_state.get('source') == 'controller_fixed':
            return False
        checked = float(quota_state.get('checked_epoch') or 0)
        return checked > 0 and time.gmtime(checked)[:3] < time.gmtime()[:3]

    def ensure_quota(self, controller):
        if not self.enabled(controller):
            return {'status': 'disabled', 'max_mid': 0}
        existing = controller.state.get('mid_quota')
        if isinstance(existing, dict):
            retryable = (
                existing.get('status') == 'quota_unavailable'
                and existing.get('source') in ('live_kaggle_api_error', 'live_kaggle_account_pool_error', None)
            )
            rolled_over = int(existing.get('max_mid', 0) or 0) < 1 and self._utc_day_rolled_over(existing)
            if not retryable and not rolled_over:
                return existing
            if retryable and not rolled_over:
                retry_sec = float(self._mid_config(controller).get('quota_retry_seconds', 120) or 0)
                if time.time() - float(existing.get('checked_epoch') or 0) < retry_sec:
                    return existing
        settings = self._mid_settings(controller)
        control = controller.root / 'control'
        control.mkdir(exist_ok=True)
        settings_path = control / 'MID_SETTINGS.json'
        output_path = control / 'MID_QUOTA.json'
        write_json(settings_path, settings)
        host_source = Path(controller.config.get('native', {}).get('host_source', ''))
        rsi_host = host_source / 'rsi-host'
        if settings.get('competition') and rsi_host.is_file():
            argv = [self._mid_host_python(controller), '-B', str(rsi_host), 'mid-quota',
                    '--competition', str(settings['competition']),
                    '--settings-json', str(settings_path),
                    '--output', str(output_path)]
            env_file = controller.config.get('mcp', {}).get('host_environment_file')
            if env_file and Path(env_file).is_file():
                argv.extend(['--environment-file', str(env_file)])
            try:
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            except (subprocess.TimeoutExpired, OSError) as exc:
                quota = {
                    'status': 'quota_unavailable',
                    'max_mid': 0,
                    'competition': settings.get('competition'),
                    'source': 'live_kaggle_api_error',
                    'checked_epoch': time.time(),
                    'error': f'mid-quota failed: {exc}'[:240],
                }
                write_json(output_path, quota)
            else:
                if proc.returncode == 0 and output_path.is_file():
                    quota = read_json(output_path)
                    quota.setdefault('checked_epoch', time.time())
                else:
                    quota = {'status': 'quota_unavailable', 'max_mid': 0, 'competition': settings.get('competition'),
                             'source': 'live_kaggle_api_error', 'checked_epoch': time.time(),
                             'error': (proc.stderr or proc.stdout)[-240:]}
                    write_json(output_path, quota)
        else:
            mode = settings.get('mode', 'dynamic')
            if mode == 'fixed':
                if 'daily_limit' in settings:
                    daily = max(0, int(settings.get('daily_limit', 0) or 0))
                    used = max(0, int(settings.get('used_today', 0) or 0))
                    reserve = max(1, int(settings.get('reserve_final', 1) or 1))
                    avail = max(0, daily - used - reserve)
                    is_k = bool(settings.get('is_kernels_only', False))
                    if bool(settings.get('submissions_disabled', False)) or avail <= 0:
                        fixed_slots = 0
                    else:
                        cap_raw = settings.get('max_mid', settings.get('mid_cap'))
                        if cap_raw is not None:
                            cap = max(0, int(cap_raw))
                        elif is_k:
                            cap = max(1, daily // 2)
                        else:
                            cap = min(2, max(1, daily // 3))
                        fixed_slots = min(avail, cap)
                else:
                    fixed_slots = max(0, int(settings.get('max_mid', 0) or 0))
            else:
                fixed_slots = 0
            quota = {'status': 'ready' if mode == 'fixed' else 'quota_unavailable',
                     'competition': settings.get('competition'),
                     'max_mid': fixed_slots,
                     'is_kernels_only': bool(settings.get('is_kernels_only', False)),
                     'source': 'controller_fixed' if mode == 'fixed' else 'missing_host_source',
                     'checked_epoch': time.time()}
            write_json(output_path, quota)
        controller.state['mid_quota'] = quota
        controller.event('mid.quota_resolved', quota)
        controller.save()
        return quota

    def feedback_summary(self, controller):
        if not self.enabled(controller):
            return None
        path = controller.root / 'live' / 'MID_FEEDBACK.json'
        if path.is_file():
            return read_json(path)
        max_mid = self.max_slots(controller)
        return {'schema_version': 1, 'competition': self._mid_settings(controller).get('competition'),
                'max_mid': max_mid, 'used_mid': 0, 'remaining_mid': max_mid,
                'quota': controller.state.get('mid_quota'), 'items': []}

    @staticmethod
    def _allowed_mid_roots(controller, tid, entry):
        roots = []
        for raw in (
            entry.get('workspace'),
            controller.root / 'tasks' / tid / 'workspace',
            controller.root / 'candidates',
            controller.root / 'evaluations',
        ):
            if raw:
                p = Path(raw).resolve()
                if p not in roots:
                    roots.append(p)
        return roots

    @staticmethod
    def normalize_candidate_id(raw_cand_str, tid, sub_csv):
        generic_dirs = {'', '.', 'candidate', 'candidates', 'workspace', 'ws', 'output', 'outputs', tid}
        text = str(raw_cand_str or '').strip()
        if ('/' in text or text.lower().endswith(('.csv', '.parquet'))) and not text.endswith(':'):
            p = Path(text)
            text = p.parent.name if p.parent.name not in generic_dirs else p.stem
        if not text and isinstance(sub_csv, str) and sub_csv:
            p = Path(sub_csv)
            text = p.parent.name if p.parent.name not in generic_dirs else p.stem
        text = re.sub(r'[^A-Za-z0-9._-]+', '-', text).lstrip('._-')
        text = text[:64].rstrip('._-')
        if not text or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', text):
            return None
        return text

    def queue_director_mid(self, controller, spec):
        if not self.enabled(controller) or self.max_slots(controller) < 1:
            raise ValueError('This task has no authorized MID submission slots')
        if not isinstance(spec, dict):
            raise ValueError('mid_submit must be an object')
        tid = spec.get('task_id')
        sp_dir = controller.root / 'inputs' / 'startpoint'
        if tid == 't0-baseline' and sp_dir.is_dir():
            ws = sp_dir.resolve()
            entry = {'workspace': str(ws), 'return': {}}
            roots = [ws, (controller.root / 'candidates').resolve(), (controller.root / 'evaluations').resolve()]
        else:
            if not isinstance(tid, str) or tid not in controller.state['tasks']:
                raise ValueError('mid_submit requires a known task_id')
            entry = controller.state['tasks'][tid]
            ws = Path(entry['workspace']).resolve()
            roots = list(self._allowed_mid_roots(controller, tid, entry))
            if sp_dir.is_dir():
                roots.append(sp_dir.resolve())

        raw_cand = spec.get('candidate')
        sub_csv = spec.get('submission_csv')
        raw_cand_str = ''
        if isinstance(raw_cand, dict):
            raw_cand_str = str(raw_cand.get('id') or raw_cand.get('candidate') or '').strip()
            if not sub_csv:
                sub_csv = raw_cand.get('delivery_path') or raw_cand.get('submission_csv') or raw_cand.get('path')
        elif isinstance(raw_cand, str):
            raw_cand_str = raw_cand.strip()
            if not sub_csv and ('/' in raw_cand_str or raw_cand_str.lower().endswith(('.csv', '.parquet'))):
                sub_csv = raw_cand_str
        else:
            raise ValueError('mid_submit requires a short candidate identifier')

        cand = self.normalize_candidate_id(raw_cand_str, tid, sub_csv)
        if not cand:
            raise ValueError('mid_submit requires a short candidate identifier')

        def _pick_owned_file(raw_path, *, reject_oof=False):
            if not isinstance(raw_path, str) or not raw_path:
                return None
            p = Path(raw_path)
            p = (ws / p).resolve() if not p.is_absolute() else p.resolve()
            if not p.is_file() or not any(p.is_relative_to(r) for r in roots):
                return None
            if reject_oof and 'oof' in p.name.lower():
                return None
            return str(p)

        def _pick_owned_test_file(raw_path):
            return _pick_owned_file(raw_path, reject_oof=True)

        def _matches_candidate_id(rec):
            rec_id = str(rec.get('id') or '')
            if not rec_id:
                return False
            return (
                rec_id in (raw_cand_str, cand)
                or self.normalize_candidate_id(rec_id, tid, None) == cand
            )

        is_kernels_only = bool(
            (controller.state.get('mid_quota') or {}).get(
                'is_kernels_only',
                self._mid_config(controller).get('is_kernels_only', False),
            )
        )
        bundle_raw = spec.get('bundle_dir', '')
        bundle_val = ''
        if isinstance(bundle_raw, str) and bundle_raw:
            resolved_bundle = Path(bundle_raw)
            resolved_bundle = (ws / resolved_bundle).resolve() if not resolved_bundle.is_absolute() else resolved_bundle.resolve()
            if not resolved_bundle.is_dir() or not any(resolved_bundle.is_relative_to(r) for r in roots):
                raise ValueError('mid_submit bundle_dir must exist inside the task workspace')
            bundle_val = str(resolved_bundle)

        # On Type C kernels-only competitions, if Director passes both a valid bundle_dir
        # and a dev/source script (e.g. submission_policy.py) in submission_csv,
        # clear submission_csv so Host delivery_validate.py receives the bundle, and only
        # use the script as development_candidate fallback if no candidate OOF pairing exists;
        # NEVER strip explicit submission files (.csv/.parquet/.tsv/.json/.zip).
        stripped_dev_script = ''
        if is_kernels_only and bundle_val and isinstance(sub_csv, str) and sub_csv:
            if Path(sub_csv).suffix.lower() in ('.py', '.ipynb', '.sh'):
                stripped_dev_script = _pick_owned_file(sub_csv) or ''
                sub_csv = ''

        if not sub_csv and not (is_kernels_only and bundle_val):
            ret = entry.get('return') or {}
            dv = ret.get('delivery_validation') or {}
            if dv.get('valid') is True:
                sub_csv = _pick_owned_test_file(dv.get('candidate'))
            if not sub_csv and isinstance(ret.get('candidate'), dict):
                sub_csv = _pick_owned_test_file(ret['candidate'].get('delivery_path'))
            if not sub_csv:
                matched_records = [
                    r for r in reversed(controller.state.get('candidates') or [])
                    if _matches_candidate_id(r)
                ]
                if not matched_records:
                    matched_records = [r for r in reversed(controller.state.get('candidates') or []) if r.get('task_id') == tid]
                for rec in matched_records:
                    c_ret = rec.get('return') or {}
                    c_dv = c_ret.get('delivery_validation') or {}
                    c_obj = c_ret.get('candidate') if isinstance(c_ret.get('candidate'), dict) else {}
                    for candidate_raw in (
                        c_dv.get('candidate') if c_dv.get('valid') is True else None,
                        c_obj.get('delivery_path'),
                        c_obj.get('path'),
                    ):
                        picked = _pick_owned_test_file(candidate_raw)
                        if picked:
                            sub_csv = picked
                            break
                    if sub_csv:
                        break
            if not sub_csv and isinstance(ret.get('candidate'), dict):
                sub_csv = _pick_owned_test_file(ret['candidate'].get('path'))
            if not sub_csv:
                art_candidates = []
                for art in (ret.get('artifacts') or []):
                    if isinstance(art, str) and art.lower().endswith(('.csv', '.parquet')):
                        picked = _pick_owned_test_file(art)
                        if picked:
                            name_l = Path(picked).name.lower()
                            priority = 0 if ('sub' in name_l or 'deliver' in name_l) else 1
                            art_candidates.append((priority, picked))
                if art_candidates:
                    art_candidates.sort(key=lambda item: item[0])
                    sub_csv = art_candidates[0][1]

        resolved_sub = None
        if isinstance(sub_csv, str) and sub_csv:
            cand_sub = Path(sub_csv)
            cand_sub = (ws / cand_sub).resolve() if not cand_sub.is_absolute() else cand_sub.resolve()
            if not cand_sub.is_file() or not any(cand_sub.is_relative_to(r) for r in roots):
                raise ValueError('mid_submit submission_csv must exist inside the task workspace')
            resolved_sub = cand_sub
        elif not (is_kernels_only and bundle_val):
            raise ValueError('mid_submit requires submission_csv or a delivery-validated candidate')

        matched_rec_id = ''
        dev_cand_val = ''
        raw_dev_spec = spec.get('development_candidate')
        if isinstance(raw_dev_spec, str) and raw_dev_spec:
            picked_dev = _pick_owned_file(raw_dev_spec)
            if picked_dev and (resolved_sub is None or Path(picked_dev).resolve() != resolved_sub):
                dev_cand_val = picked_dev
        for rec in reversed(controller.state.get('candidates') or []):
            c_ret = rec.get('return') or {}
            c_obj = c_ret.get('candidate')
            if not isinstance(c_obj, dict):
                continue
            c_deliv = _pick_owned_file(c_obj.get('delivery_path'))
            c_dv_path = _pick_owned_file((c_ret.get('delivery_validation') or {}).get('candidate'))
            matched = (
                _matches_candidate_id(rec)
                or (resolved_sub is not None and c_deliv is not None and Path(c_deliv).resolve() == resolved_sub)
                or (resolved_sub is not None and c_dv_path is not None and Path(c_dv_path).resolve() == resolved_sub)
            )
            if not matched:
                continue
            if not matched_rec_id and rec.get('id'):
                matched_rec_id = str(rec['id'])
            if not dev_cand_val:
                picked_dev = _pick_owned_file(c_obj.get('path'))
                if picked_dev and (resolved_sub is None or Path(picked_dev).resolve() != resolved_sub):
                    dev_cand_val = picked_dev
            if matched_rec_id and dev_cand_val:
                break
        if not dev_cand_val and stripped_dev_script:
            dev_cand_val = stripped_dev_script
        req_path = controller.root / 'control' / 'mid-director-requests' / (cand + '.json')
        payload = {
            'task_id': tid, 'workspace': str(ws), 'candidate': cand,
            'candidate_record_id': matched_rec_id or None,
            'submission_csv': str(resolved_sub) if resolved_sub is not None else '',
            'bundle_dir': bundle_val,
            'replay_argv': list(spec.get('replay_argv') or []),
            'replay_gpu_mib': int(spec.get('replay_gpu_mib', 0) or 0),
            'development_evidence': list(spec.get('development_evidence') or []),
            'source_references': list(spec.get('source_references') or []),
        }
        if dev_cand_val:
            payload['development_candidate'] = dev_cand_val
        if req_path.exists() and read_json(req_path) != payload:
            raise ValueError('MID is already staged for this candidate')
        write_json(req_path, payload)
        self.next_mid_poll_epoch = 0

    def _has_pending_mid_work(self, controller):
        ledger_path = controller.root / 'control' / 'MID_LEDGER.json'
        ledger = read_json(ledger_path) if ledger_path.is_file() else {}
        items = ledger.get('items') or {}
        if any(row.get('phase') not in ('scored', 'failed', 'rejected_quota', 'deduped_existing', 'stalled_timeout') for row in items.values()):
            return True, False
        dir_req = controller.root / 'control' / 'mid-director-requests'
        if dir_req.is_dir():
            for path in dir_req.glob('*.json'):
                payload = read_json(path)
                key = f"{payload.get('task_id')}::{payload.get('candidate') or path.stem}"
                if (prev := items.get(key)) is None or (prev.get('phase') in ('rejected_quota', 'failed') and path.stat().st_mtime_ns > (int(prev.get('request_mtime_ns') or 0) or int(float(prev.get('updated_epoch') or 0) * 1e9))):
                    return True, True
        for tid, entry in controller.state['tasks'].items():
            ws = Path(entry['workspace'])
            if (ws / 'MID.json').is_file():
                payload = read_json(ws / 'MID.json')
                cand = payload.get('candidate')
                if cand and f'{tid}::{cand}' not in items:
                    return True, True
            req_dir = ws / 'control' / 'mid-requests'
            if req_dir.is_dir():
                for path in req_dir.glob('*.json'):
                    payload = read_json(path)
                    cand = payload.get('candidate') or path.stem
                    if f'{tid}::{cand}' not in items:
                        return True, True
        return False, False

    def poll(self, controller):
        if not self.enabled(controller):
            return
        if self.max_slots(controller) < 1:
            quota_state = controller.state.get('mid_quota') or {}
            retryable_err = (
                quota_state.get('status') == 'quota_unavailable'
                and quota_state.get('source') in ('live_kaggle_api_error', 'live_kaggle_account_pool_error', None)
            )
            rolled_over = self._utc_day_rolled_over(quota_state)
            if (retryable_err or rolled_over) and time.time() < controller.config['budget']['deadline_epoch']:
                retry_sec = float(self._mid_config(controller).get('quota_retry_seconds', 120) or 0)
                if rolled_over or time.time() - float(quota_state.get('checked_epoch') or 0) >= retry_sec:
                    self.ensure_quota(controller)
                    if self.max_slots(controller) >= 1:
                        fb_path = controller.root / 'live' / 'MID_FEEDBACK.json'
                        write_json(fb_path, {
                            **(read_json(fb_path) if fb_path.is_file() else {}),
                            'schema_version': 1,
                            'competition': self._mid_settings(controller).get('competition'),
                            'max_mid': self.max_slots(controller),
                            'used_mid': len((read_json(fb_path).get('items') if fb_path.is_file() else []) or []),
                            'remaining_mid': max(0, self.max_slots(controller) - len((read_json(fb_path).get('items') if fb_path.is_file() else []) or [])),
                            'quota': controller.state.get('mid_quota'),
                            'items': (read_json(fb_path).get('items') if fb_path.is_file() else []) or [],
                        })
                        controller.state['revision'] += 1
                        controller.save()
                    else:
                        return
                else:
                    return
            else:
                return
        if self.mid_process is not None and self.mid_process.poll() is None: return
        if (had_proc := self.mid_process is not None) or (controller.root / 'live' / 'MID_FEEDBACK.json').is_file() or (controller.root / 'control' / 'MID_LEDGER.json').is_file():
            self.mid_process = None
            fb_path = controller.root / 'live' / 'MID_FEEDBACK.json'
            if fb_path.is_file() or (controller.root / 'control' / 'MID_LEDGER.json').is_file():
                fb = {'items': list(({f"{r.get('task_id')}::{r.get('candidate')}": r for r in (read_json(fb_path).get('items', []) if fb_path.is_file() else [])} | (read_json(lp).get('items') or {} if (lp := controller.root / 'control' / 'MID_LEDGER.json').is_file() else {})).values())}
                seen = controller.state.setdefault('mid_seen_terminal', {})
                changed = []
                for row in fb.get('items', []):
                    phase = row.get('phase')
                    if phase in ('scored', 'failed', 'rejected_quota', 'deduped_existing', 'stalled_timeout'):
                        key = f"{row.get('task_id')}::{row.get('candidate')}"
                        snap = {'phase': phase, 'public_score': row.get('public_score'), 'error': row.get('error')}
                        if row.get('public_score') is not None:
                            pub_val = float(row['public_score'])
                            scores = controller.state.setdefault('mid_public_scores', {})
                            scores[key] = pub_val
                            if row.get('candidate_record_id'):
                                scores[f"rec::{row['candidate_record_id']}"] = pub_val
                            mode = ((controller.config.get('selection') or {}).get('mode')
                                    or (controller.config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
                            prev_best = controller.state.get('best_public_score')
                            if prev_best is None or (pub_val > prev_best if mode == 'max' else pub_val < prev_best):
                                controller.state['best_public_score'] = pub_val
                        if seen.get(key) != snap:
                            seen[key] = snap
                            changed.append({'key': key, **snap})
                if changed:
                    controller.event('mid.feedback', {'updates': changed})
                    controller.state['revision'] += 1
                    if hasattr(controller, 'refresh_shared_board'):
                        controller.refresh_shared_board()
                    controller.save()
            if had_proc: return
        has_work, has_new = self._has_pending_mid_work(controller)
        if not has_work:
            return
        if not has_new and time.time() < self.next_mid_poll_epoch:
            return
        if time.time() >= controller.config['budget']['deadline_epoch']:
            return
        host_source = Path(controller.config.get('native', {}).get('host_source', ''))
        rsi_host = host_source / 'rsi-host'
        if not rsi_host.is_file():
            return
        control = controller.root / 'control'
        control.mkdir(exist_ok=True)
        settings_path = control / 'MID_SETTINGS.json'
        workspaces_path = control / 'MID_WORKSPACES.json'
        quota_path = control / 'MID_QUOTA.json'
        write_json(settings_path, self._mid_settings(controller))
        ws_map = {tid: e['workspace'] for tid, e in controller.state['tasks'].items() if Path(e['workspace']).is_dir()}
        sp_dir = controller.root / 'inputs' / 'startpoint'
        if sp_dir.is_dir():
            ws_map.setdefault('t0-baseline', str(sp_dir))
        write_json(workspaces_path, ws_map)
        if controller.state.get('mid_quota'):
            write_json(quota_path, controller.state['mid_quota'])
        log_path = control / 'mid-step.log'
        argv = [self._mid_host_python(controller), '-B', str(rsi_host), 'mid-step',
                '--run-dir', str(controller.root), '--settings-json', str(settings_path),
                '--workspaces-json', str(workspaces_path),
                '--deadline-epoch', str(controller.config['budget']['deadline_epoch'])]
        if quota_path.is_file():
            argv.extend(['--quota-json', str(quota_path)])
        env_file = controller.config.get('mcp', {}).get('host_environment_file')
        if env_file and Path(env_file).is_file():
            argv.extend(['--environment-file', str(env_file)])
        with log_path.open('a') as log:
            self.mid_process = subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)
        poll_interval = float(self._mid_config(controller).get('poll_interval_seconds', 20))
        self.next_mid_poll_epoch = time.time() + max(0.5, poll_interval)

    def _maybe_stage_t0_calibration(self, controller):
        cfg = self._mid_config(controller)
        if not self.enabled(controller) or not cfg.get('auto_calibrate_t0'):
            return
        if cfg.get('t0_public_score') is not None or self.max_slots(controller) < 1:
            return
        sp_dir = controller.root / 'inputs' / 'startpoint'
        if not sp_dir.is_dir():
            return
        has_kernel_meta = (sp_dir / 'kernel-metadata.json').is_file() or (sp_dir / 'notebook' / 'kernel-metadata.json').is_file()
        if not has_kernel_meta:
            return
        ledger_path = controller.root / 'control' / 'MID_LEDGER.json'
        if ledger_path.is_file():
            ledger = read_json(ledger_path)
            if 't0-baseline::t0-baseline' in (ledger.get('items') or {}):
                return
        req_path = controller.root / 'control' / 'mid-director-requests' / 't0-baseline.json'
        if req_path.is_file():
            return
        self.queue_director_mid(controller, {
            'task_id': 't0-baseline',
            'candidate': 't0-baseline',
            'submission_csv': None,
            'bundle_dir': str(sp_dir),
        })
        controller.event('mid.t0_calibration_staged', {'bundle_dir': str(sp_dir)})

    def on_init(self, controller, resume):
        self.ensure_quota(controller)
        self._maybe_stage_t0_calibration(controller)

    def on_build_executor_context(self, controller, tid, entry, work, context):
        if self.enabled(controller):
            context['mid_submissions'] = self.feedback_summary(controller)

    def on_build_director_context(self, controller, context):
        if self.enabled(controller):
            context['mid_submissions'] = self.feedback_summary(controller)

    def on_publish_live(self, controller, live_payload):
        if self.enabled(controller):
            live_payload['mid_submissions'] = self.feedback_summary(controller)

    def on_validate_decision(self, controller, decision):
        if decision.get('mid_submit') is not None and controller.state['phase'] == 'closeout':
            raise ValueError('Closeout phase forbids staging new MID submissions')

    def on_apply_decision(self, controller, decision):
        if decision.get('mid_submit') is not None:
            if controller.state['phase'] == 'closeout':
                raise ValueError('Closeout phase forbids staging new MID submissions')
            self.queue_director_mid(controller, decision['mid_submit'])

    def on_tick(self, controller):
        self.poll(controller)

    def on_shutdown(self, controller):
        from rsi_agent.director import stop_owned
        if self.mid_process is not None and self.mid_process.poll() is None:
            stop_owned({'pid': self.mid_process.pid, 'backend': 'subprocess'}, self.mid_process)
            try:
                self.mid_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            self.mid_process = None
