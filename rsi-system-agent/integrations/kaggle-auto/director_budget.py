"""One task-owned admission ledger for every native model request."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from rsi_agent.bridge import read_json, write_json


class ModelBudget:
    def __init__(self, root, config, parent=None):
        self.root, self.config = Path(root), config
        self.parent = parent
        if parent and (config['budget']['deadline_epoch'] > parent.config['budget']['deadline_epoch'] or
                       config['model'] != parent.config['model'] or
                       config['budget']['max_output_tokens'] > parent.config['budget']['max_output_tokens']):
            raise ValueError('A batch condition must keep the shared model and original deadline')
        self.lock = threading.Lock()
        self.path = self.root / 'COST.json'
        self.data = read_json(self.path) if self.path.exists() else {
            'schema_version': 1, 'model_requests': 0, 'request_bytes': 0,
            'input_tokens': None, 'output_tokens': None, 'cost_usd': None,
            'gpu_seconds': 0, 'wall_seconds': 0, 'metering_status': 'unknown',
            'backend': config.get('backend', 'unknown'),
            'model_provider_kind': config.get('model', {}).get('provider_kind', 'real_or_unspecified'),
            'source': 'gateway admission; provider usage when available', 'requests': []}
        self.started = config['started_epoch']
        self.server = None
        self.upstreams = set()
        self.owner_limits = {}
        self.owner_phases = {}
        self.owner_deadlines = {}
        self.owner_workspaces = {}
        self.task_api = None
        self.denied_owners = set()
        self.denied_reasons = {}
        self.save()

    def save(self):
        records = self.data['requests']
        for key in ('input_tokens', 'output_tokens'):
            values = [r.get('usage', {}).get(key) for r in records]
            known = [v for v in values if type(v) is int]
            self.data[key] = sum(known) if known else None
        complete = bool(records) and all(r.get('finished') and
            all(type(r.get('usage', {}).get(k)) is int for k in ('input_tokens', 'output_tokens'))
            for r in records)
        self.data['token_metering_status'] = 'known' if complete else 'partial' if records else 'unknown'
        self.data['metering_status'] = 'partial' if records else 'unknown'
        self.data['token_semantics'] = {'input_tokens': 'provider input_tokens, without cache normalization; raw cache fields remain per request',
                                       'output_tokens': 'provider output_tokens; inclusion of reasoning is unknown',
                                       'cost_usd': 'unknown; no price estimate or actual billing source'}
        self.data['wall_seconds'] = max(0, self.data.get('closed_epoch', time.time()) - self.started)
        write_json(self.path, self.data)

    def exhausted(self):
        b = self.config['budget']
        return ('closed_epoch' in self.data or (self.parent is not None and self.parent.exhausted()) or time.time() >= b['deadline_epoch'] or
                self.data['model_requests'] >= b['model_requests'] or
                self.data['request_bytes'] >= b['request_bytes'])

    def closeout_active(self):
        reserve = self.config.get('closeout', {})
        if self.config.get('condition') != 'D':
            return False
        seconds, requests = reserve.get('seconds', 0), reserve.get('model_requests', 0)
        return ((seconds > 0 and time.time() >= self.config['budget']['deadline_epoch'] - seconds) or
                (requests > 0 and self.data['model_requests'] >= self.config['budget']['model_requests'] - requests))

    def reserve(self, owner, size):
        with self.lock:
            if self.closeout_active() and self.owner_phases.get(owner, 'research') != 'closeout':
                self.denied_owners.add(owner)
                self.denied_reasons[owner] = 'closeout_reserved'
                return None
            own = [r for r in self.data['requests'] if r['owner'] == owner]
            limits = self.owner_limits.get(owner, {})
            if (self.exhausted() or self.data['request_bytes'] + size > self.config['budget']['request_bytes'] or
                len(own) >= limits.get('model_requests', float('inf')) or
                sum(r['request_bytes'] for r in own) + size > limits.get('request_bytes', float('inf'))):
                self.denied_owners.add(owner)
                self.denied_reasons[owner] = 'model_allocation_exhausted'
                return None
            record = {'index': self.data['model_requests'] + 1, 'owner': owner,
                      'started_epoch': time.time(), 'request_bytes': size,
                      'finished': False, 'usage': {}}
            if self.parent:
                shared = self.parent.reserve(self.config['condition'] + '/' + owner, size)
                if shared is None:
                    self.denied_owners.add(owner)
                    self.denied_reasons[owner] = 'batch_budget_exhausted'
                    return None
                record['batch_index'] = shared['index']
                shared['condition'] = self.config['condition']
                shared['evidence_prefix'] = str(self.root / 'model' / str(record['index']))
                with self.parent.lock:
                    self.parent.save()
            self.data['model_requests'] += 1
            self.data['request_bytes'] += size
            self.data['requests'].append(record)
            self.save()  # An interrupted/unknown upstream request still consumes its reservation.
            return record

    def start(self, key):
        budget = self
        if self.config.get('solution_api'):
            from rsi_agent.task_api import TaskAPI
            self.task_api=TaskAPI(self,key)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                owner = self.headers.get('X-RSI-Owner')
                path = self.path.split('?')[0]
                if owner and path.startswith('/task-api/') and budget.task_api:
                    try:body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    except (ValueError,KeyError):self.send_error(400);return
                    code,result=budget.task_api.handle(owner,path.rsplit('/',1)[-1],body)
                    encoded=json.dumps(result,ensure_ascii=False).encode();self.send_response(code)
                    self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(encoded)));self.end_headers();self.wfile.write(encoded);return
                if not owner or path not in ('/v1/messages', '/v1/responses'):
                    self.send_error(404)
                    return
                try:
                    body = self.rfile.read(int(self.headers['Content-Length']))
                    request = json.loads(body)
                    if request['model'] != budget.config['model']['name']:
                        raise ValueError('Model differs from frozen configuration')
                    field = 'max_output_tokens' if path == '/v1/responses' else 'max_tokens'
                    request[field] = min(int(request.get(field) or budget.config['budget']['max_output_tokens']),
                                         budget.config['budget']['max_output_tokens'])
                    if request[field] <= 0:
                        raise ValueError('Output limit must be positive')
                    body = json.dumps(request, ensure_ascii=False).encode()
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)
                    return
                record = budget.reserve(owner, len(body))
                if record is None:
                    self.send_error(429, 'Whole-system budget exhausted')
                    return
                record['protocol'] = 'responses' if path == '/v1/responses' else 'anthropic-messages'
                prefix = budget.root / 'model' / str(record['index'])
                prefix.parent.mkdir(exist_ok=True)
                prefix.with_suffix('.request.json').write_bytes(body)
                headers = {'Content-Type': 'application/json', 'x-api-key': key,
                           'anthropic-version': self.headers.get('anthropic-version', '2023-06-01')}
                if self.headers.get('anthropic-beta'):
                    headers['anthropic-beta'] = self.headers['anthropic-beta']
                if path == '/v1/responses':
                    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
                url = budget.config['model']['base_url'].rstrip('/') + path
                timer = sock = None
                try:
                    try:
                        remote = urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers),
                            timeout=max(1, min(120, budget.config['budget']['deadline_epoch'] - time.time())))
                    except urllib.error.HTTPError as error:
                        remote = error
                    record['http_status'] = remote.status
                    sock = getattr(getattr(getattr(remote, 'fp', None), 'raw', None), '_sock', None)
                    if sock is not None:
                        with budget.lock:
                            budget.upstreams.add(sock)
                        def deadline_reached():
                            record['interrupted'] = 'original_deadline'
                            budget.interrupt(sock)
                        timer = threading.Timer(max(0, budget.config['budget']['deadline_epoch'] - time.time()), deadline_reached)
                        timer.daemon = True
                        timer.start()
                    self.send_response(remote.status)
                    self.send_header('Content-Type', remote.headers.get('Content-Type', 'text/event-stream'))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    with remote, prefix.with_suffix('.response').open('wb') as log:
                        for line in remote:
                            log.write(line)
                            try:
                                event = json.loads(line[6:] if line.startswith(b'data: ') else line)
                                message = event.get('response', event.get('message', event))
                                if message.get('model'):
                                    record['model'] = message['model']
                                for usage in (message.get('usage', {}), event.get('usage', {})):
                                    record['usage'].update(usage)
                            except (ValueError, TypeError, AttributeError):
                                pass
                            try:
                                self.wfile.write(line)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                record['downstream_closed'] = True
                except Exception as error:
                    record['error_type'] = type(error).__name__
                finally:
                    if timer:
                        timer.cancel()
                    with budget.lock:
                        budget.upstreams.discard(sock)
                        record.update(finished=True, ended_epoch=time.time())
                        write_json(prefix.with_suffix('.meta.json'), record)
                        budget.save()
                        if budget.parent:
                            with budget.parent.lock:
                                shared = budget.parent.data['requests'][record['batch_index'] - 1]
                                shared.update({k: v for k, v in record.items() if k not in ('index', 'owner', 'batch_index')})
                                budget.parent.save()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.server.server_port

    @staticmethod
    def interrupt(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self):
        if self.task_api:self.task_api.close()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        with self.lock:
            upstreams = list(self.upstreams)
        for sock in upstreams:
            self.interrupt(sock)
        with self.lock:
            self.data.setdefault('closed_epoch', time.time())
            self.save()
