"""Task-scoped research feedback over a private Unix socket."""
from contextlib import contextmanager, suppress
from difflib import unified_diff
from http.server import BaseHTTPRequestHandler
from itertools import chain
import json
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from threading import Thread
import time

from integrations.gen2_ops.help_bridge import redact_text

from .briefs import diagnostic
from .contracts import NOTE_FIELDS, PREDICTION_FIELDS, stored_path
from .gpu_switch import GpuSwitch
from .host_ops_tools import OPS_FIELDS, OnlineOps

MAX_REQUEST = 64 * 1024
DIFF_LIMIT = 32 * 1024
FIELDS = {'artifact', 'entry', 'error_id', 'workspace_base', *NOTE_FIELDS, *PREDICTION_FIELDS}
ROUTES = {'/tools/budget_status': set(), '/tools/evaluate_candidate': {'artifact', 'entry'},
          '/tools/request_gpu_switch': {'reason'}}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *_):
        pass

    def reply(self, status, data):
        raw = json.dumps(data, allow_nan=False).encode()
        with suppress(OSError):
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(raw)

    def parse_request(self):
        if not super().parse_request():
            return False
        path = self.requestline.split()[1]
        if self.command != 'POST' or (path not in ROUTES and
                                     (not path.startswith('/tools/') or path[7:] not in self.server.tools.online.enabled)):
            self.reply(403, {'error': 'forbidden'})
            return False
        return True

    def do_POST(self):
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or self.headers.get('Transfer-Encoding'):
            return self.reply(400, {'error': 'invalid_length'})
        if len(lengths[0]) > 5 or int(lengths[0]) > MAX_REQUEST:
            return self.reply(413, {'error': 'request_too_large'})
        size = int(lengths[0])
        try:
            raw = self.rfile.read(size)
            data = json.loads(raw) if len(raw) == size else None
        except (UnicodeError, ValueError, RecursionError):
            data = None
        name = self.path.removeprefix('/tools/')
        if name in OPS_FIELDS:
            required, allowed = OPS_FIELDS[name]
        else:
            required = ROUTES[self.path]
            allowed = FIELDS if name == 'evaluate_candidate' else required

        def valid_value(key, value):
            if key in ('packages', 'evidence_refs'):
                return isinstance(value, list) and (key != 'packages' or bool(value)) and len(value) <= 32 and all(
                    isinstance(item, str) and 0 < len(item.encode()) <= 256 for item in value)
            if key == 'limit':
                return type(value) is int and 1 <= value <= 100
            return isinstance(value, str)

        if (not isinstance(data, dict) or not required <= data.keys() <= allowed or
                not all(valid_value(key, value) for key, value in data.items())):
            return self.reply(400, {'error': 'invalid_request'})
        try:
            tools = self.server.tools
            if name in OPS_FIELDS:
                result = tools.online.dispatch(name, data)
            elif self.path == '/tools/budget_status':
                result = tools.budget_status()
            elif self.path == '/tools/request_gpu_switch':
                if not data['reason'].strip() or len(data['reason'].encode()) > 1024:
                    return self.reply(400, {'error': 'invalid_reason'})
                result = tools.request_gpu_switch(data['reason'])
            else:
                result = tools.evaluate(data)
        except (ValueError, PermissionError) as exc:
            return self.reply(409, {'error': redact_text(str(exc), max_len=512)})
        except (OSError, RuntimeError, SubprocessError) as exc:
            code = redact_text(str(exc), max_len=512) if name == 'install_packages' else 'host_tool_failed'
            return self.reply(500, {'error': code})
        self.reply(200, result)


def judge_timeout(last_seconds):
    return max(180, int(3 * last_seconds))


def entry_diff(parent_root, candidate_root, parent_entry, candidate_entry):
    def files(root, entry):
        if root.is_file():
            return {entry: root}
        return {entry: root / entry, **{p.relative_to(root).as_posix(): p for p in (root / 'model').rglob('*.py')
                                      if p.is_file()}}

    def lines(path):
        if path is None:
            return []
        with path.open('rb') as stream:
            return stream.read(1024**2).decode(errors='replace').splitlines(keepends=True)

    original, updated = files(parent_root, parent_entry), files(candidate_root, candidate_entry)
    names = sorted(original.keys() | updated.keys(), key=lambda name: (name != candidate_entry, name))
    chunks = (unified_diff(lines(original.get(name)), lines(updated.get(name)),
                           fromfile=f'parent/{name}' if name in original else '/dev/null',
                           tofile=f'candidate/{name}' if name in updated else '/dev/null') for name in names)
    content = bytearray()
    for line in chain.from_iterable(chunks):
        if not line.endswith('\n'):
            line += '\n\\ No newline at end of file\n'
        fragment = line.encode()
        if len(content) + len(fragment) > DIFF_LIMIT:
            marker = b'\n[Diff truncated at 32 KiB]\n'
            return (content + fragment)[:DIFF_LIMIT - len(marker)] + marker
        content.extend(fragment)
    return content


class HostToolsServer:
    def __init__(self, host, judge, work, brief_dir, reserve, seed, error_id=None, *, started=None, gpu=None, platform=None, handoff=None):
        self.host, self.judge, self.work, self.brief_dir = host, judge, work, brief_dir
        self.reserve = self.initial_reserve = reserve
        self.error_id = error_id
        self.started = time.monotonic() if started is None else started
        self.incumbent = seed['Candidate']['id'], seed['Evidence']['target'], 0, 0
        self.last_judge_sec = next((row['seconds'] for row in reversed(host.ledger.of('judge'))
                                    if row['status'] == 'ok' and row['mode'] == 'probe'), 0)
        self.gpu = gpu or GpuSwitch(None, '')
        self.adapter = self.execution_id = self.workspace_base = None
        self.turn_end = float('inf')
        self.bases = {}
        self.last_feedback = None
        self.online = OnlineOps(self, platform=platform)
        self.handoff = handoff
        for feedback in host.ledger.of('candidate_feedback'):
            cid = feedback.get('candidate_id')
            if cid in host.records and feedback.get('probe_ok') and (feedback.get('delta_vs_best') or 0) > 0:
                row = host.records[cid]
                if host._eligible(row, 'target') and row['Evidence']['target'] > self.incumbent[1]:
                    self.incumbent = cid, row['Evidence']['target'], self.incumbent[2] + 1, 0
                    continue
            self.incumbent = (*self.incumbent[:2], self.incumbent[2] + 1, self.incumbent[3] + 1)
        if host.run_state:
            for cid, row in host.records.items():
                score = row['Evidence']['target']
                if host._eligible(row, 'target') and score > self.incumbent[1]:
                    self.incumbent = cid, score, self.incumbent[2], 0
            host.run_state.update(best_candidate_id=self.incumbent[0])

    @contextmanager
    def serve(self):
        with TemporaryDirectory(prefix='gen2-tools-') as directory:
            path = Path(directory) / 'tools.sock'
            with ThreadingUnixStreamServer(str(path), Handler) as server:
                server.tools = self
                path.chmod(0o600)
                thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
                thread.start()
                try:
                    yield path
                finally:
                    server.shutdown()
                    thread.join()

    def begin_turn(self, execution_id, adapter, timeout, workspace_base):
        with self.host.evaluation_lock:
            self.execution_id, self.adapter, self.workspace_base = execution_id, adapter, workspace_base
            self.turn_end = time.monotonic() + timeout
            self.bases = {}
            self.online.restart_at = None

    def end_turn(self):
        with self.host.evaluation_lock:
            self.execution_id, self.adapter, self.turn_end = None, None, float('inf')

    def _sandbox_pid(self):
        return getattr(getattr(self.adapter, 'box', None), 'pid', None)

    def budget_status(self):
        parent, score, count, stalled = self.incumbent
        result = dict(remaining_research_seconds=max(0, min(self.host.remaining() - self.reserve,
                                                            self.turn_end - time.monotonic())),
                      elapsed_seconds=time.monotonic() - self.started, best_s_state=score,
                      best_candidate_id=parent, evaluations_count=count, stalled_evals=stalled,
                      last_evaluation=self.last_feedback)
        return {**result, **self.gpu.status(self._sandbox_pid())}

    def request_gpu_switch(self, reason):
        if self.execution_id and self.turn_end > time.monotonic():
            with self.host.evaluation_lock:
                if self.handoff and self.handoff.pending:
                    return self.handoff.request(reason)
                local = self.gpu.request(reason, self._sandbox_pid())
                if local['status'] == 'no_free_gpu' and self.handoff and self.handoff.enabled:
                    remote = self.handoff.request(reason)
                    if remote['status'] == 'handoff_scheduled':
                        self.online.restart_at = time.monotonic() + 1
                    return remote
                return local
        return dict(status='no_free_gpu', available_free_gpus=[])

    def _diff(self, parent, row):
        def path(record):
            return stored_path(self.host.root, record['Candidate']['id'], self.host._identity(record), area='artifacts')

        before = self.host.records[parent]
        content = entry_diff(path(before), path(row), before['Candidate']['entry'], row['Candidate']['entry'])
        archive = self.brief_dir / 'diffs'
        archive.mkdir(exist_ok=True)
        name = row['Candidate']['id'] + '.diff'
        (archive / name).write_bytes(content)
        temp = self.brief_dir / '.ENTRY.diff.tmp'
        temp.write_bytes(content)
        temp.replace(self.brief_dir / 'ENTRY.diff')
        return '/briefs/diffs/' + name

    def _record_feedback(self, result, live, execution_id):
        self.host.ledger.log('candidate_feedback', invocation=self.host.ops.invocation if live else None,
                             execution_id=execution_id, **result)
        # A gain can pass the queue probe while falling below the ledger's minimum effect threshold.
        if live and result['status'] == 'refuted' and result['probe_ok'] and (result['delta_vs_best'] or 0) > 0:
            result = {**result, 'status': 'minor_gain'}
        self.last_feedback = {key: result[key] for key in ('status', 'probe_ok', 'error_stage')}
        if self.host.run_state:
            self.host.run_state.update(best_candidate_id=self.incumbent[0])
        return {**result, **self.budget_status()}

    def ingest_error(self, execution_id, error, *, salvage=False):
        with self.host.evaluation_lock:
            result = dict(status='invalid', error='contract', error_stage='ingest', stderr=diagnostic(error),
                          salvage=salvage, probe_ok=False, delivery_ready=False)
            return self._record_feedback(result, False, execution_id)

    def evaluate(self, request, *, line=None, execution_id=None, salvage=False):
        with self.host.evaluation_lock:
            live = line is None
            execution_id = self.execution_id if live else execution_id
            parent, best_score, count, stalled = self.incumbent
            result = dict(status='budget_exhausted', candidate_id=None, development_s_state=None, delta_vs_best=None,
                          judge_status=None, evaluation_seconds=0, diff_path=None, error=None, error_stage=None,
                          stderr=None, probe_ok=False, delivery_ready=False, salvage=salvage)
            left = self.host.remaining()
            if live:
                left = min(left - self.reserve, self.turn_end - time.monotonic())
            timeout = left - max(1, 1.5 * self.last_judge_sec)
            if timeout <= 0 or self.host.ledger.of('final'):
                return {**result, **self.budget_status()}
            line = line or f'online-{count + 1}'
            base = request.get('workspace_base') or self.bases.get(request.get('artifact'), self.workspace_base)
            error_id = request.get('error_id', self.error_id)
            if (error_id is not None and error_id not in self.host.error_ids or
                    request.get('workspace_base') and base not in self.host.records and base != self.workspace_base):
                result.update(status='invalid', error='contract', error_stage='ingest',
                              stderr='Use a known error_id or workspace_base from the development feedback.')
                return self._record_feedback(result, live, execution_id)
            if line not in self.host.lines:
                self.host.line(line, parent=parent, error_id=error_id)
            evaluations = len(self.host.ledger.events)
            row = self.host.evaluate(self.work, {**request, 'line_id': line}, execution_id=execution_id,
                                     live=live, timeout=timeout, workspace_base=base, salvage=salvage,
                                     skip_evaluated=not live)
            cid, score = (row['Candidate'] or {}).get('id'), row['Evidence']['target']
            if cid:
                self.bases[request['artifact']] = cid
            if self.host.ledger.events[evaluations]['kind'] == 'reuse' and not live:
                result.update(status='already_evaluated', candidate_id=cid, development_s_state=score)
                return {**result, **self.budget_status()}
            result.update(status=row['status'], candidate_id=cid, development_s_state=score,
                          delta_vs_best=score - best_score if score is not None else None, parent=row['parent'],
                          workspace_base=row['workspace_base'], evaluation_seconds=row['seconds'],
                          error=row['Evidence']['invalid'])
            improved = False
            if row['status'] == 'invalid':
                result.update(error_stage='contract' if result['error'] == 'contract' else 'development',
                              stderr=diagnostic(row['Evidence']['diagnostic']))
            else:
                left = self.host.remaining()
                if live:
                    left = min(left, self.turn_end - time.monotonic())
                if left > 0 and not self.host.ledger.of('final'):
                    acceptance = self.host.judge(cid, self.judge, timeout=min(judge_timeout(self.last_judge_sec), left))
                    result.update(judge_status=acceptance['status'], probe_ok=acceptance['probe_ok'],
                                  error=acceptance['reason'])
                    if acceptance['probe_ok']:
                        self.last_judge_sec = acceptance['seconds']
                        if self.initial_reserve >= 60:
                            self.reserve = max(60, min(self.reserve, self.initial_reserve,
                                                       1.5 * (row['seconds'] + acceptance['seconds'])))
                        improved = score is not None and score > best_score and self.host._eligible(row, 'target')
                    else:
                        if acceptance['reason'] == 'budget':
                            self.last_judge_sec = max(self.last_judge_sec, acceptance['seconds'])
                        result.update(error_stage='judge_probe', stderr=diagnostic(acceptance['diagnostic'] or ''))
                else:
                    result.update(judge_status='skipped', error='budget', error_stage='judge_probe')
                result['diff_path'] = self._diff(row['parent'], row)
            self.incumbent = (cid, score, count + 1, 0) if improved else (parent, best_score, count + 1, stalled + 1)
            return self._record_feedback(result, live, execution_id)
