"""Two task-scoped tools over a private Unix socket."""
from contextlib import contextmanager, suppress
from difflib import unified_diff
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from threading import Thread
import time

from .contracts import NOTE_FIELDS, PREDICTION_FIELDS

MAX_REQUEST = 64 * 1024
FIELDS = {'artifact', 'entry', *NOTE_FIELDS, *PREDICTION_FIELDS}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *_):
        pass

    def reply(self, status, data):
        raw = json.dumps(data, allow_nan=False).encode()
        with suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(raw)

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.command != 'POST' or self.requestline.split()[1] not in ('/tools/budget_status', '/tools/evaluate_candidate'):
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
        budget = self.path == '/tools/budget_status'
        if not isinstance(data, dict) or (data if budget else
                data.keys() - FIELDS or not {'artifact', 'entry'} <= data.keys() or
                any(not isinstance(value, str) for value in data.values())):
            return self.reply(400, {'error': 'invalid_request'})
        try:
            tools = self.server.tools
            result = tools.budget_status() if budget else tools.evaluate(data)
        except (OSError, RuntimeError, ValueError, SubprocessError):
            return self.reply(500, {'error': 'host_evaluation_failed'})
        self.reply(200, result)


class HostToolsServer:
    def __init__(self, host, judge, work, brief_dir, reserve, seed, error_id, *, started=None):
        self.host, self.judge, self.work, self.brief_dir = host, judge, work, brief_dir
        self.reserve, self.error_id = reserve, error_id
        self.started = time.monotonic() if started is None else started
        self.incumbent = seed['Candidate']['id'], seed['Evidence']['target'], 0, 0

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

    def budget_status(self):
        parent, score, count, stalled = self.incumbent
        return dict(remaining_research_seconds=max(0, self.host.remaining() - self.reserve),
                    elapsed_seconds=time.monotonic() - self.started, best_s_state=score,
                    best_candidate_id=parent, evaluations_count=count, stalled_evals=stalled)

    def _diff(self, parent, row):
        def lines(record):
            path = self.host._frozen(record)
            if path.is_dir():
                path /= record['Candidate']['entry']
            return path.read_text(errors='replace').splitlines(keepends=True)

        temp = self.brief_dir / '.ENTRY.diff.tmp'
        entry = row['Candidate']['entry']
        temp.write_text(''.join(unified_diff(lines(self.host.records[parent]), lines(row),
                                            fromfile=f'parent/{entry}', tofile=f'candidate/{entry}')))
        temp.replace(self.brief_dir / 'ENTRY.diff')
        return '/briefs/ENTRY.diff'

    def evaluate(self, request, *, line=None, execution_id=None):
        with self.host.evaluation_lock:
            live = line is None
            parent, best_score, count, stalled = self.incumbent
            result = dict(status='budget_exhausted', candidate_id=None, development_s_state=None,
                          delta_vs_best=None, judge_status=None, evaluation_seconds=0, diff_path=None, error=None)
            timeout = self.host.remaining() - (self.reserve if live else 0)
            if timeout > 0 and not self.host.ledger.of('final'):
                line = line or f'online-{count + 1}'
                if line not in self.host.lines:
                    self.host.line(line, parent=parent, error_id=self.error_id)
                row = self.host.evaluate(self.work, {**request, 'line_id': line}, execution_id=execution_id,
                                         live=live, timeout=timeout)
                cid, score = (row['Candidate'] or {}).get('id'), row['Evidence']['target']
                result.update(status=row['status'], candidate_id=cid, development_s_state=score,
                              delta_vs_best=score - best_score if score is not None else None,
                              evaluation_seconds=row['seconds'], error=row['Evidence']['invalid'])
                improved = False
                if row['status'] != 'invalid':
                    result['diff_path'] = self._diff(parent, row)
                    left = self.host.remaining()
                    if left and not self.host.ledger.of('final'):
                        acceptance = self.host.judge(cid, self.judge, timeout=min(60, left))
                        result.update(judge_status=acceptance['status'], error=acceptance['reason'])
                        improved = (acceptance['status'] == 'ok' and row['status'] == 'promising' and
                                    score is not None and score > best_score)
                    else:
                        result.update(judge_status='skipped', error='budget')
                self.incumbent = (cid, score, count + 1, 0) if improved else (parent, best_score, count + 1, stalled + 1)
            result.update(self.budget_status())
            if result['status'] != 'budget_exhausted':
                self.host.ledger.log('candidate_feedback', invocation=self.host.ops.invocation if live else None, **result)
            return result
