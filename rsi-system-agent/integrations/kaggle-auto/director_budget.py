"""One task-owned admission ledger for every native model request."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from decimal import Decimal, ROUND_CEILING
import ipaddress
import json
import math
import os
import select
import socket
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from rsi_agent.bridge import read_json, write_json

_DEFAULT_WRITE_JSON = write_json
_DIRECT_UPSTREAM_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})
_DIRECT_UPSTREAM_SUFFIXES = ('.phanthy.com', 'phanthy.com')
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _should_bypass_proxy(url):
    host = (urlsplit(str(url or '')).hostname or '').lower().rstrip('.')
    if not host:
        return False
    if host in _DIRECT_UPSTREAM_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_private or addr.is_loopback:
            return True
    except ValueError:
        pass
    if host == 'phanthy.com' or host.endswith('.phanthy.com'):
        return True
    extra = os.environ.get('RSI_MODEL_DIRECT_HOSTS', '')
    for token in extra.split(','):
        entry = token.strip().lower().lstrip('.').rstrip('.')
        if entry and (host == entry or host.endswith('.' + entry)):
            return True
    return False


def _is_localhost_url(url):
    host = (urlsplit(str(url or '')).hostname or '').strip().lower().rstrip('.')
    return host in _DIRECT_UPSTREAM_HOSTS


def _select_upstream_api_key(target_base, *, primary_key, fallback_key=None, is_fallback=False, env=None):
    """Bind local vs remote/cloud credential slots strictly by target endpoint URL."""
    src = os.environ if env is None else env
    local_slot = str(src.get('KAGGLE_AUTO_LOCAL_API_KEY') or '').strip()
    remote_slot = str(src.get('KAGGLE_AUTO_REMOTE_API_KEY') or '').strip()
    fb_key = str(fallback_key or '').strip()
    pri_key = str(primary_key or '').strip()
    is_local = _is_localhost_url(target_base)
    if is_fallback:
        if is_local:
            return local_slot or fb_key or pri_key
        if remote_slot:
            return remote_slot
        if fb_key and fb_key != local_slot:
            return fb_key
        return pri_key if pri_key and pri_key != local_slot else ''
    if is_local:
        return pri_key or local_slot
    # Remote/cloud endpoint (e.g. https://cloud.phanthy.com/phanrouter):
    # never send the local-only API key when primary_key equals the local slot.
    if local_slot and pri_key == local_slot:
        return remote_slot or (fb_key if fb_key and fb_key != local_slot else '')
    return pri_key or remote_slot or fb_key


def _open_upstream(req, *, timeout):
    if _should_bypass_proxy(req.full_url):
        return _DIRECT_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)

_KEEP_USAGE_KEYS = (
    'input_tokens', 'output_tokens', 'total_tokens',
    'prompt_tokens', 'completion_tokens',
    'input_tokens_details', 'output_tokens_details',
    'prompt_tokens_details', 'completion_tokens_details',
    'cache_read_input_tokens', 'cache_creation_input_tokens',
    'cached_tokens', 'reasoning_tokens',
)


def _compact_usage(usage):
    if not isinstance(usage, dict):
        return {}
    return {k: usage[k] for k in _KEEP_USAGE_KEYS if k in usage}


def _write_json_atomic(path, payload_bytes, *, fsync=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        with tmp.open('wb') as stream:
            stream.write(payload_bytes)
            stream.flush()
            if fsync:
                os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class APICloseoutReserved(ValueError):
    pass


class APIFundsPending(ValueError):
    pass


def optional_limit(values, key):
    value = values.get(key)
    return float('inf') if value is None else value


class ModelBudget:
    def __init__(self, root, config, parent=None):
        self.root, self.config = Path(root), config
        self.parent = parent
        if parent and (config['budget']['deadline_epoch'] > parent.config['budget']['deadline_epoch'] or
                       config['model'] != parent.config['model'] or
                       config['budget']['max_output_tokens'] > parent.config['budget']['max_output_tokens']):
            raise ValueError('A batch condition must keep the shared model and original deadline')
        self.lock = parent.lock if parent else threading.RLock()
        self.api_condition=parent.api_condition if parent else threading.Condition(self.lock)
        self.path = self.root / 'COST.json'
        self.data = read_json(self.path) if self.path.exists() else {
            'schema_version': 1, 'model_requests': 0, 'request_bytes': 0,
            'input_tokens': None, 'output_tokens': None, 'cost_usd': None,
            'gpu_seconds': 0, 'wall_seconds': 0, 'metering_status': 'unknown',
            'backend': config.get('backend', 'unknown'),
            'model_provider_kind': config.get('model', {}).get('provider_kind', 'real_or_unspecified'),
            'source': 'gateway admission; provider usage when available', 'requests': []}
        self.started = config['started_epoch']
        self.api_enabled = ('api_usd_limit' in config['budget'] or bool(config.get('api_pricing'))
                            or bool(parent and parent.api_enabled))
        if self.api_enabled:
            limit=config['budget'].get('api_usd_limit')
            if limit is not None and (type(limit) not in (int,float) or not math.isfinite(limit) or limit<0):
                raise ValueError('Declare a finite nonnegative shared API dollar limit')
            self.pricing=config.get('api_pricing',getattr(parent,'pricing',{}))
            if parent and parent.api_enabled and self.pricing!=parent.pricing:
                raise ValueError('Batch conditions must keep the same frozen API prices')
            if self.data.get('api_pricing',self.pricing)!=self.pricing:
                raise ValueError('API price binding changed; preserve this run and use a new budget')
            old_limit=self.data.get('api_dollars',{}).get('limit_usd',limit)
            if old_limit!=limit:
                raise ValueError('API dollar limit changed during recovery')
            self.data['api_pricing']=self.pricing
            files=sorted((self.root/'api-cost').glob('[0-9]*.json'),key=lambda p:int(p.stem))
            self.data['api_reservations']=[read_json(p) for p in files]
            self.api_totals={'settled':Decimal(0),'reserved':Decimal(0),'pending':Decimal(0),
                             'unknown':0,'by_kind':{},'by_owner':{},'by_owner_pending':{}}
            for row in self.data['api_reservations']:
                if row['status']=='reserved':row['status']='unknown'
                if row.get('pricing_overrun'):self.data['api_pricing_fault']=row['index']
                self.adjust_api_totals(row,1)
            def _check_model_price(cfg_item):
                if not isinstance(cfg_item, dict) or not cfg_item.get('name'):
                    return
                if cfg_item.get('auth_mode') == 'chatgpt':
                    fb = cfg_item.get('fallback_model')
                    if isinstance(fb, dict) and fb.get('name'):
                        self.api_price(fb['name'])
                    return
                self.api_price(cfg_item['name'])
            _check_model_price(config['model'])
            _check_model_price(config.get('director_model'))
            for tier_cfg in (config.get('executor_tiers') or {}).values():
                _check_model_price(tier_cfg)
        self.server = None
        self.upstreams = set()
        self.owner_limits = {}
        self.owner_models = {}
        self.owner_phases = {}
        self.owner_deadlines = {}
        self.owner_workspaces = {}
        self.owner_invocations = {}
        self.task_api = None
        self.denied_owners = set()
        self.denied_reasons = {}
        self.primary_exhausted_until = {}
        self._io_lock = threading.Lock()
        self._save_seq = 0
        self._written_seq = 0
        self._last_fsync_epoch = 0.0
        self.save(sync=True)

    def save(self, *, sync=False):
        with self.lock:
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
                                           'cost_usd': 'Provider bill unknown; configured api_dollars separately reports conservative priced usage and reservations'}
            self.data['wall_seconds'] = max(0, self.data.get('closed_epoch', time.time()) - self.started)
            if self.api_enabled:
                self.data['api_dollars']=self.api_dollars()
            # Bulk solution calls have their own small atomic charge records. Do not
            # rewrite a growing 50,000-request money array on every reservation.
            # Snapshot shallowly under self.lock so JSON serialization and disk I/O
            # never block concurrent LLM admission requests.
            snapshot = {k: v for k, v in self.data.items() if k != 'api_reservations'}
            snapshot['requests'] = [
                {**r, 'usage': dict(r['usage'])} if isinstance(r.get('usage'), dict) else dict(r)
                for r in records
            ]
            self._save_seq += 1
            seq = self._save_seq
        payload_bytes = (
            None if write_json is not _DEFAULT_WRITE_JSON
            else json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode('utf-8')
        )
        with self._io_lock:
            if seq < self._written_seq and not sync:
                return
            now = time.time()
            do_fsync = bool(sync or (now - self._last_fsync_epoch >= 10.0))
            if payload_bytes is None:
                write_json(self.path, snapshot)
            else:
                _write_json_atomic(self.path, payload_bytes, fsync=do_fsync)
            if seq > self._written_seq:
                self._written_seq = seq
            if do_fsync:
                self._last_fsync_epoch = now

    def record_external_usage(self, owner, model, usage, *, upstream='codex_subscription',
                              started_epoch=None, ended_epoch=None, session_id=None, native_invocation=None):
        """Record non-gateway CLI turn usage (e.g. Codex subscription) into COST.json."""
        if not isinstance(usage, dict):
            return None
        inp = usage.get('input_tokens')
        out = usage.get('output_tokens')
        if type(inp) is not int or type(out) is not int:
            return None
        norm = {
            'input_tokens': inp,
            'output_tokens': out,
            'total_tokens': inp + out,
        }
        in_details = {}
        if isinstance(usage.get('cached_input_tokens'), int):
            in_details['cached_tokens'] = usage['cached_input_tokens']
        if isinstance(usage.get('cache_write_input_tokens'), int):
            in_details['cache_write_tokens'] = usage['cache_write_input_tokens']
        if in_details:
            norm['input_tokens_details'] = in_details
        if isinstance(usage.get('reasoning_output_tokens'), int):
            norm['output_tokens_details'] = {'reasoning_tokens': usage['reasoning_output_tokens']}
        now = time.time()
        with self.lock:
            record = {
                'index': len(self.data['requests']) + 1,
                'owner': owner,
                'started_epoch': started_epoch or now,
                'ended_epoch': ended_epoch or now,
                'request_bytes': 0,
                'finished': True,
                'usage': norm,
                'api_reservation': None,
                'protocol': upstream,
                'upstream': upstream,
                'http_status': 200,
                'model': model,
                'usage_complete': True,
            }
            if isinstance(session_id, str) and session_id:
                record['session_id'] = session_id
            if type(native_invocation) is int and native_invocation > 0:
                record['native_invocation'] = native_invocation
            self.data['requests'].append(record)
            self.data['model_requests'] += 1
        self.save()
        return record

    def adjust_api_totals(self, row, sign):
        known=row.get('priced_usage_usd') is not None
        amount=Decimal(str(row['priced_usage_usd'] if known else row['reserved_usd']))
        self.api_totals['settled' if known else 'reserved']+=sign*amount
        self.api_totals['unknown']+=sign*int(row['status']=='unknown')
        kind=self.api_totals['by_kind'].setdefault(row['kind'],{'priced_usage_usd':Decimal(0),'requests':0})
        kind['requests']+=sign
        if known:kind['priced_usage_usd']+=sign*amount
        owners=self.api_totals['by_owner'];owners[row['owner']]=owners.get(row['owner'],Decimal(0))+sign*amount
        if row['status']=='reserved' and not known:
            self.api_totals['pending']+=sign*amount
            owners=self.api_totals['by_owner_pending']
            owners[row['owner']]=owners.get(row['owner'],Decimal(0))+sign*amount

    def save_api_charge(self, row):
        write_json(self.root/'api-cost'/(str(row['index'])+'.json'),row)
        write_json(self.root/'live/API_DOLLARS.json',self.api_dollars())

    def api_dollars(self):
        if not self.api_enabled:
            return {'enforced':False,'limit_usd':None,'provider_bill_usd':None}
        with self.lock:
            settled=self.api_totals['settled'];reserved=self.api_totals['reserved'];d=lambda v:Decimal(str(v))
            limit=self.config['budget'].get('api_usd_limit');committed=settled+reserved
            return {'enforced':limit is not None or bool(self.parent and self.parent.api_dollars()['enforced']),
                'limit_usd':limit,'priced_usage_usd':float(settled),
                'reserved_usd':float(reserved),'committed_usd':float(committed),
                'inflight_reserved_usd':float(self.api_totals['pending']),
                'unknown_reserved_usd':float(reserved-self.api_totals['pending']),
                'remaining_usd':max(0,float(d(limit)-committed)) if limit is not None else None,
                'unknown_requests':self.api_totals['unknown'],
                'provider_bill_usd':None,'pricing_fault':bool(self.data.get('api_pricing_fault')),
                'reservation_records':str(self.root/'api-cost/[0-9]*.json'),
                'scope':'Control and solution API together; known prices only, not a provider bill. Missing prices retain token records without a dollar estimate.',
                'by_kind':{kind:{'priced_usage_usd':float(values['priced_usage_usd']),'requests':values['requests']}
                           for kind,values in self.api_totals['by_kind'].items()}}

    def api_price(self, model):
        if not self.api_enabled:
            return None
        try:
            return self.checked_price(self.pricing,model)
        except ValueError:
            if (self.config['budget'].get('api_usd_limit') is not None or
                    (self.parent and self.parent.api_dollars()['enforced'])):
                raise
            return None  # Metering must not turn a time-only run into price admission.

    @staticmethod
    def checked_price(pricing, model):
        price=pricing.get(model)
        if not isinstance(price,dict) or not price.get('source') or price.get('usage_semantics')!='total_tokens':
            raise ValueError('API pricing/total-token billing is not verified for '+model)
        for name in ('input_usd_per_million','output_usd_per_million'):
            value=price.get(name)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('API price must be finite and nonnegative: '+name)
        if any(type(price.get(k)) is not int or price[k]<=0 for k in ('max_input_tokens','max_output_tokens')):
            raise ValueError('API model needs verified input/output billing bounds')
        envelope=price.get('request_input_bound')
        if envelope is not None and (not isinstance(envelope,dict) or not envelope.get('source') or
                type(envelope.get('overhead_tokens')) is not int or envelope['overhead_tokens']<0 or
                type(envelope.get('image_tokens')) is not int or envelope['image_tokens']<=0):
            raise ValueError('Verify the request text/image token envelope before pricing it')
        return price

    @staticmethod
    def dollars(price, inputs, outputs):
        amount=(Decimal(str(price['input_usd_per_million']))*inputs+
                Decimal(str(price['output_usd_per_million']))*outputs)/1_000_000
        return amount.quantize(Decimal('0.000000001'),rounding=ROUND_CEILING)

    def request_input_bound(self, model, request):
        """Bound this request, using only the explicitly verified model envelope.

        UTF-8 bytes overcount byte-tokenized text. Image payloads are replaced
        by the vendor's per-image token ceiling, not counted as base64 text.
        Server-side history and non-image media retain the full context bound.
        """
        price=self.api_price(model)
        if price is None:return None
        full=price['max_input_tokens'];envelope=price.get('request_input_bound')
        if (not envelope or not envelope.get('source') or request.get('previous_response_id') or
                request.get('conversation')):return full
        overhead=envelope.get('overhead_tokens');image_limit=envelope.get('image_tokens')
        if type(overhead) is not int or overhead<0 or type(image_limit) is not int or image_limit<=0:
            raise ValueError('Verify the request text/image token envelope before pricing it')
        images=0;unsupported=False
        def visible(value):
            nonlocal images,unsupported
            if isinstance(value,dict):
                kind=value.get('type')
                if kind in ('image','image_url','input_image'):
                    images+=1
                    return {'type':'image'}
                if kind in ('file','input_file','input_audio','audio','video','video_url','input_video'):
                    unsupported=True
                return {k:visible(v) for k,v in value.items()}
            if isinstance(value,list):return [visible(v) for v in value]
            return value
        text=visible(request)
        if unsupported:return full
        return min(full,overhead+len(json.dumps(text,ensure_ascii=False).encode('utf-8'))+images*image_limit)

    def check_api_admission(self, model, max_output_tokens, owner=None, input_tokens_bound=None):
        price=self.api_price(model)
        if price is None:
            return None
        if type(max_output_tokens) is not int or not 0<max_output_tokens<=price['max_output_tokens']:
            raise ValueError('Requested output exceeds the priced model limit')
        inputs=price['max_input_tokens'] if input_tokens_bound is None else input_tokens_bound
        if type(inputs) is not int or not 0<inputs<=price['max_input_tokens']:
            raise ValueError('Request input bound must fit the verified model context')
        reserved=self.dollars(price,inputs,max_output_tokens)
        committed=self.api_totals['settled']+self.api_totals['reserved']
        limit=self.config['budget'].get('api_usd_limit')
        pending=self.api_totals['pending']
        if self.data.get('api_pricing_fault') and (limit is not None or
                (self.parent and self.parent.api_dollars()['enforced'])):
            raise ValueError('Shared API dollar limit exhausted or pricing bounds violated')
        owner_limit=self.owner_limits.get(owner,{}).get('api_usd_limit')
        if owner_limit is not None:
            spent=self.api_totals['by_owner'].get(owner,Decimal(0))
            if spent+reserved>Decimal(str(owner_limit)):
                refundable=self.api_totals['by_owner_pending'].get(owner,Decimal(0))
                if refundable and spent-refundable+reserved<=Decimal(str(owner_limit)):
                    raise APIFundsPending('Owner API dollar allocation temporarily reserved by in-flight requests')
                raise ValueError('Owner API dollar allocation exhausted')
        if limit is not None and committed+reserved>Decimal(str(limit)):
            if pending and committed-pending+reserved<=Decimal(str(limit)):
                raise APIFundsPending('Shared API dollar limit temporarily reserved by in-flight requests')
            raise ValueError('Shared API dollar limit exhausted')
        closeout_usd=self.config.get('closeout',{}).get('api_usd',0)
        if (limit is not None and closeout_usd and self.owner_phases.get(owner,'research')!='closeout' and
                committed+reserved>Decimal(str(limit))-Decimal(str(closeout_usd))):
            if pending and committed-pending+reserved<=Decimal(str(limit))-Decimal(str(closeout_usd)):
                raise APIFundsPending('Research API funds temporarily reserved by in-flight requests')
            raise APICloseoutReserved('API money is reserved for Director closeout; it is not spent')
        if self.parent:
            self.parent.check_api_admission(model,max_output_tokens,self.config.get('condition','batch')+'/'+str(owner),inputs)
        return reserved

    def reserve_api(self, kind, owner, model, max_output_tokens, request_ref, input_tokens_bound=None):
        with self.lock:
            reserved=self.check_api_admission(model,max_output_tokens,owner,input_tokens_bound)
            if reserved is None:
                return None
            parent_index=self.parent.reserve_api(kind,self.config.get('condition','batch')+'/'+owner,
                model,max_output_tokens,str(self.root/request_ref),input_tokens_bound) if self.parent else None
            rows=self.data['api_reservations'];index=len(rows)+1
            row={'index':index,'kind':kind,'owner':owner,'model':model,'request_ref':request_ref,
                'reserved_usd':float(reserved),'priced_usage_usd':None,'max_output_tokens':max_output_tokens,
                'max_input_tokens':input_tokens_bound or self.api_price(model)['max_input_tokens'],
                'status':'reserved','parent_index':parent_index,'started_epoch':time.time()}
            rows.append(row);self.adjust_api_totals(row,1);self.save_api_charge(row)
            return index

    def settle_api(self, index, usage, protocol, complete=True, http_status=None):
        if index is None:
            return
        with self.lock:
            row=self.data['api_reservations'][index-1];price=self.api_price(row['model'])
            if row['status']=='settled':return
            inputs=usage.get('prompt_tokens') if protocol=='chat-completions' else usage.get('input_tokens')
            outputs=usage.get('completion_tokens') if protocol=='chat-completions' else usage.get('output_tokens')
            if protocol=='anthropic-messages' and type(inputs) is int:
                cached=[usage.get(k,0) for k in ('cache_read_input_tokens','cache_creation_input_tokens')]
                inputs=inputs+sum(cached) if all(type(v) is int and v>=0 for v in cached) else None
            self.adjust_api_totals(row,-1)
            if complete and all(type(v) is int and v>=0 for v in (inputs,outputs)):
                row.update(priced_usage_usd=float(self.dollars(price,inputs,outputs)),status='settled',
                           input_tokens=inputs,output_tokens=outputs)
                if inputs>row.get('max_input_tokens',price['max_input_tokens']) or outputs>row['max_output_tokens']:
                    row['pricing_overrun']=True;self.data['api_pricing_fault']=row['index']
            else:
                row['status']='unknown'  # Keep the full reservation for an incomplete/unknown charge.
                row['unknown_reason']='provider_error_without_usage' if http_status and http_status>=400 else 'incomplete_usage'
            if http_status is not None:row['http_status']=http_status
            row['ended_epoch']=time.time()
            if self.parent:
                self.parent.settle_api(row['parent_index'],usage,protocol,complete,http_status)
            self.adjust_api_totals(row,1);self.save_api_charge(row)
            self.api_condition.notify_all()

    def exhausted(self):
        b = self.config['budget']
        return ('closed_epoch' in self.data or (self.parent is not None and self.parent.exhausted()) or time.time() >= b['deadline_epoch'] or
                self.data['model_requests'] >= optional_limit(b,'model_requests') or
                self.data['request_bytes'] >= optional_limit(b,'request_bytes'))

    def closeout_active(self):
        reserve = self.config.get('closeout', {})
        if self.config.get('condition') != 'D':
            return False
        seconds = max(reserve.get('seconds', 0),
                      self.config.get('delivery_reserve_seconds', 0) if self.config.get('research_stop_policy') == 'fixed-deadline' else 0)
        requests = reserve.get('model_requests', 0)
        dollars=reserve.get('api_usd',0)
        limit=self.config['budget'].get('api_usd_limit')
        durable=(self.api_totals['settled']+self.api_totals['reserved']-self.api_totals['pending']) if self.api_enabled else Decimal(0)
        return (bool(self.data.get('api_closeout_requested')) or
                (dollars>0 and limit is not None and Decimal(str(limit))-durable<=Decimal(str(dollars))) or
                (seconds > 0 and time.time() >= self.config['budget']['deadline_epoch'] - seconds) or
                (requests > 0 and self.data['model_requests'] >= optional_limit(self.config['budget'],'model_requests') - requests))

    def reserve(self, owner, size, model=None, max_output_tokens=None, meter_api=True, input_tokens_bound=None):
        need_save = False
        need_parent_save = False
        record = None
        with self.lock:
            if time.time()>=self.owner_deadlines.get(owner,float('inf')):
                self.denied_owners.add(owner);self.denied_reasons[owner]='owner_deadline'
                return None
            if self.closeout_active() and self.owner_phases.get(owner, 'research') != 'closeout':
                self.denied_owners.add(owner)
                self.denied_reasons[owner] = 'closeout_reserved'
                return None
            own = [r for r in self.data['requests'] if r['owner'] == owner]
            limits = self.owner_limits.get(owner, {})
            if (self.exhausted() or self.data['request_bytes'] + size > optional_limit(self.config['budget'],'request_bytes') or
                len(own) >= optional_limit(limits,'model_requests') or
                sum(r['request_bytes'] for r in own) + size > optional_limit(limits,'request_bytes')):
                self.denied_owners.add(owner)
                self.denied_reasons[owner] = 'model_allocation_exhausted'
                return None
            record = {'index': self.data['model_requests'] + 1, 'owner': owner,
                      'started_epoch': time.time(), 'request_bytes': size,
                      'finished': False, 'usage': {}}
            if owner in self.owner_invocations:
                record['native_invocation'] = self.owner_invocations[owner]
            model=model or self.config['model'].get('name','')
            max_output_tokens=max_output_tokens or self.config['budget'].get('max_output_tokens')
            record['effective_max_output_tokens'] = max_output_tokens
            if meter_api:
                try:self.check_api_admission(model,max_output_tokens,owner,input_tokens_bound)
                except APIFundsPending:
                    raise
                except APICloseoutReserved:
                    self.data['api_closeout_requested']=True
                    self.denied_owners.add(owner);self.denied_reasons[owner]='closeout_reserved'
                    record = None
                    need_save = True
                except ValueError as error:
                    self.denied_owners.add(owner);self.denied_reasons[owner]='api_dollar_admission: '+str(error)
                    return None
            if record is not None:
                if self.parent:
                    shared = self.parent.reserve(self.config['condition'] + '/' + owner, size,meter_api=False)
                    if shared is None:
                        self.denied_owners.add(owner)
                        self.denied_reasons[owner] = 'batch_budget_exhausted'
                        return None
                    record['batch_index'] = shared['index']
                    shared['condition'] = self.config['condition']
                    shared['evidence_prefix'] = str(self.root / 'model' / str(record['index']))
                    need_parent_save = True
                if meter_api:
                    record['api_reservation']=self.reserve_api('control',owner,model,max_output_tokens,'model/'+str(record['index']),input_tokens_bound)
                    if self.parent and record['api_reservation'] is not None:
                        shared['api_reservation']=self.data['api_reservations'][record['api_reservation']-1]['parent_index']
                self.data['model_requests'] += 1
                self.data['request_bytes'] += size
                self.data['requests'].append(record)
                need_save = True
        if need_parent_save and self.parent:
            self.parent.save()
        if need_save:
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
                    is_director = owner == 'director' or str(owner).startswith('director-')
                    active_model_cfg = (
                        (budget.config.get('director_model') or budget.config['model'])
                        if is_director
                        else (budget.owner_models.get(owner) or budget.config['model'])
                    )
                    expected_model = active_model_cfg['name']
                    if request['model'] != expected_model:
                        raise ValueError('Model differs from frozen configuration')
                    field = 'max_output_tokens' if path == '/v1/responses' else 'max_tokens'
                    price=budget.api_price(request['model'])
                    caps = [budget.config['budget']['max_output_tokens']]
                    if price:
                        caps.append(price['max_output_tokens'])
                    if not is_director:
                        tier_cap = active_model_cfg.get('max_output_tokens') if isinstance(active_model_cfg, dict) else None
                        if type(tier_cap) is int and tier_cap > 0:
                            caps.append(tier_cap)
                        owner_cap = (budget.owner_limits.get(owner) or {}).get('max_output_tokens')
                        if type(owner_cap) is int and owner_cap > 0:
                            caps.append(owner_cap)
                    cap = min(caps)
                    request[field] = min(int(request.get(field) or cap), cap)
                    if request[field] <= 0:
                        raise ValueError('Output limit must be positive')
                    body = json.dumps(request, ensure_ascii=False).encode()
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)
                    return
                waiting=time.monotonic()
                while True:
                    readable,_,_=select.select([self.connection],[],[],0)
                    if readable:
                        try:
                            if not self.connection.recv(1,socket.MSG_PEEK):return
                        except OSError:return
                    try:
                        record = budget.reserve(owner, len(body),request['model'],request[field],
                            input_tokens_bound=budget.request_input_bound(request['model'],request))
                        break
                    except APIFundsPending:
                        deadline=min(budget.config['budget']['deadline_epoch'],budget.owner_deadlines.get(owner,float('inf')))
                        if time.time()>=deadline:
                            self.send_error(429,'Original deadline reached while waiting for API funds');return
                        with budget.api_condition:budget.api_condition.wait(timeout=.2)
                if record is None:
                    reason=budget.denied_reasons.get(owner,'Request budget exhausted')
                    own='Owner API dollar allocation exhausted' in reason
                    encoded=json.dumps({'error':{'code':'owner_api_dollar_exhausted' if own else 'budget_admission',
                        'scope':'owner' if own else 'group_or_deadline','message':reason,
                        'owner_api_usd_limit':budget.owner_limits.get(owner,{}).get('api_usd_limit')}}).encode()
                    self.send_response(402 if own else 429)
                    self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(encoded)))
                    self.end_headers();self.wfile.write(encoded)
                    return
                # Stream parsing owns a private record. Publish the completed
                # record under the ledger lock, never mutate a dictionary that
                # the Controller may currently be serializing to COST.json.
                shared_record = record
                record = {**record, 'usage': {}}
                record['admission_wait_seconds']=time.monotonic()-waiting
                record['protocol'] = 'responses' if path == '/v1/responses' else 'anthropic-messages'
                record['effective_max_output_tokens'] = request[field]
                prefix = budget.root / 'model' / str(record['index'])
                prefix.parent.mkdir(exist_ok=True)
                prefix.with_suffix('.request.json').write_bytes(body)
                primary_base = active_model_cfg.get('base_url') or budget.config['model']['base_url']
                fallback_base = active_model_cfg.get('fallback_base_url') or budget.config['model'].get('fallback_base_url')
                fallback_upstream_model = active_model_cfg.get('fallback_upstream_model') or budget.config['model'].get('fallback_upstream_model')
                fallback_key = _select_upstream_api_key(
                    fallback_base, primary_key=key, fallback_key=os.environ.get('KAGGLE_AUTO_FALLBACK_API_KEY'), is_fallback=True
                ) if fallback_base else os.environ.get('KAGGLE_AUTO_FALLBACK_API_KEY')
                use_fallback = bool(fallback_base and fallback_key and time.time() < budget.primary_exhausted_until.get(primary_base, 0.0))
                active_base = fallback_base if use_fallback else primary_base
                active_key = (
                    fallback_key
                    if use_fallback
                    else _select_upstream_api_key(
                        primary_base,
                        primary_key=key,
                        fallback_key=os.environ.get('KAGGLE_AUTO_FALLBACK_API_KEY'),
                        is_fallback=False,
                    )
                )
                record['upstream'] = 'fallback' if use_fallback else 'primary'

                def _fallback_body():
                    if not fallback_upstream_model:
                        return body
                    return json.dumps({**request, 'model': fallback_upstream_model}, ensure_ascii=False).encode()

                def make_headers(tok):
                    if path == '/v1/responses':
                        return {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + tok}
                    h = {'Content-Type': 'application/json', 'x-api-key': tok,
                         'anthropic-version': self.headers.get('anthropic-version', '2023-06-01')}
                    if self.headers.get('anthropic-beta'):
                        h['anthropic-beta'] = self.headers['anthropic-beta']
                    return h

                url = active_base.rstrip('/') + path
                headers = make_headers(active_key)
                req_body = _fallback_body() if use_fallback else body
                req_timeout = max(1, min(240, budget.config['budget']['deadline_epoch'] - time.time()))
                timer = sock = None
                try:
                    remote = None
                    failover_status = None
                    try:
                        remote = _open_upstream(urllib.request.Request(url, data=req_body, headers=headers), timeout=req_timeout)
                    except urllib.error.HTTPError as error:
                        if (not use_fallback and fallback_base and fallback_key
                                and error.code in (401, 402, 403, 429, 502, 503, 504)):
                            failover_status = error.code
                            err_body = ''
                            try:
                                err_body = error.read(1024).decode('utf-8', 'replace').lower()
                            except Exception:
                                pass
                            try:
                                error.close()
                            except Exception:
                                pass
                            is_quota = (error.code in (401, 402) or any(w in err_body for w in ('quota', 'balance', 'credit', 'insufficient', 'exhaust', 'billing', 'limit')))
                            with budget.lock:
                                cooldown = 86400.0 if (error.code in (401, 402) or is_quota) else 300.0
                                budget.primary_exhausted_until[primary_base] = max(budget.primary_exhausted_until.get(primary_base, 0.0), time.time() + cooldown)
                        else:
                            remote = error
                    except urllib.error.URLError:
                        if not use_fallback and fallback_base and fallback_key:
                            failover_status = 'URLError'
                            with budget.lock:
                                budget.primary_exhausted_until[primary_base] = max(budget.primary_exhausted_until.get(primary_base, 0.0), time.time() + 120.0)
                        else:
                            raise
                    if remote is None and failover_status is not None:
                        record['upstream'] = 'fallback'
                        record['primary_failover_status'] = failover_status
                        fb_url = fallback_base.rstrip('/') + path
                        fb_headers = make_headers(fallback_key)
                        try:
                            remote = _open_upstream(urllib.request.Request(fb_url, data=_fallback_body(), headers=fb_headers), timeout=req_timeout)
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
                                    record['usage'].update(_compact_usage(usage))
                                if (event.get('type') in ('response.completed','response.incomplete','response.failed','message_stop') or
                                        message.get('status') in ('completed','incomplete','failed') or message.get('stop_reason')):
                                    record['usage_complete']=True
                            except (ValueError, TypeError, AttributeError):
                                pass
                            try:
                                self.wfile.write(line)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                record['downstream_closed'] = True
                except Exception as error:
                    record['error_type'] = type(error).__name__
                    record['error_detail'] = str(error)[:240]
                finally:
                    if timer:
                        timer.cancel()
                    record.update(finished=True, ended_epoch=time.time())
                    meta_bytes = json.dumps(record, ensure_ascii=False, allow_nan=False).encode('utf-8')
                    _write_json_atomic(prefix.with_suffix('.meta.json'), meta_bytes, fsync=False)
                    with budget.lock:
                        budget.upstreams.discard(sock)
                        shared_record.update(record)
                        budget.settle_api(record.get('api_reservation'),record['usage'],record['protocol'],
                                          record.get('usage_complete',False),record.get('http_status'))
                        if budget.parent:
                            with budget.parent.lock:
                                shared = budget.parent.data['requests'][record['batch_index'] - 1]
                                shared.update({k: v for k, v in record.items() if k not in ('index', 'owner', 'batch_index','api_reservation')})
                    budget.save()
                    if budget.parent:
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
        self.save(sync=True)
