"""One task-owned admission ledger for every native model request."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from rsi_agent.bridge import read_json, write_json


class ModelBudget:
    def __init__(self, root, config):
        self.root, self.config = Path(root), config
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
        self.owner_limits = {}
        self.owner_phases = {}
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
        return (time.time() >= b['deadline_epoch'] or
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
            self.data['model_requests'] += 1
            self.data['request_bytes'] += size
            self.data['requests'].append(record)
            self.save()  # An interrupted/unknown upstream request still consumes its reservation.
            return record

    def start(self, key):
        budget = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                owner = self.headers.get('X-RSI-Owner')
                if not owner or self.path.split('?')[0] != '/v1/messages':
                    self.send_error(404)
                    return
                try:
                    body = self.rfile.read(int(self.headers['Content-Length']))
                    request = json.loads(body)
                    if request['model'] != budget.config['model']['name']:
                        raise ValueError('Model differs from frozen configuration')
                    request['max_tokens'] = min(int(request['max_tokens']), budget.config['budget']['max_output_tokens'])
                    body = json.dumps(request, ensure_ascii=False).encode()
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)
                    return
                record = budget.reserve(owner, len(body))
                if record is None:
                    self.send_error(429, 'Whole-system budget exhausted')
                    return
                prefix = budget.root / 'model' / str(record['index'])
                prefix.parent.mkdir(exist_ok=True)
                prefix.with_suffix('.request.json').write_bytes(body)
                headers = {'Content-Type': 'application/json', 'x-api-key': key,
                           'anthropic-version': self.headers.get('anthropic-version', '2023-06-01')}
                if self.headers.get('anthropic-beta'):
                    headers['anthropic-beta'] = self.headers['anthropic-beta']
                url = budget.config['model']['base_url'].rstrip('/') + '/v1/messages'
                try:
                    try:
                        remote = urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers),
                            timeout=max(1, min(120, budget.config['budget']['deadline_epoch'] - time.time())))
                    except urllib.error.HTTPError as error:
                        remote = error
                    record['http_status'] = remote.status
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
                                message = event.get('message', event)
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
                    with budget.lock:
                        record.update(finished=True, ended_epoch=time.time())
                        write_json(prefix.with_suffix('.meta.json'), record)
                        budget.save()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.server.server_port

    def close(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        with self.lock:
            self.data.setdefault('closed_epoch', time.time())
            self.save()
