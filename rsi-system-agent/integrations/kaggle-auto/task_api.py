"""Task solution inference through the existing gateway, separate from control calls."""
import base64
import copy
import json
import mimetypes
from pathlib import Path
import re
import threading
import time
from urllib.parse import unquote, urlsplit
import urllib.error
import urllib.request

from rsi_agent.bridge import read_json, write_json
from rsi_agent.director_budget import APIFundsPending


class TaskAPI:
    def __init__(self, budget, key):
        self.budget, self.key = budget, key
        self.settings = budget.config['solution_api']
        self.path = budget.root / 'EXPERIMENT_API_COST.json'
        self.data = read_json(self.path) if self.path.exists() else {
            'forecasts': {}, 'requests': [], 'cost_usd': None,
            'scope': 'Task solution inference/data generation; not autonomous research agents or control requests',
            'token_semantics': 'Provider prompt/completion counts; reasoning/cache details are included, never added twice.'}
        self.data['requests']=[read_json(p) for p in sorted((budget.root/'task-api').glob('*/meta.json'),key=lambda p:int(p.parent.name))]
        self.by_id={(r['owner'],r['id']):r for r in self.data['requests']}
        self.forecast_counts={}
        self.totals={'prompt_tokens':0,'completion_tokens':0};self.known={k:0 for k in self.totals};self.unknown=0
        for row in self.data['requests']:
            self.forecast_counts[row['forecast']]=self.forecast_counts.get(row['forecast'],0)+1
            self.meter(row)
        self.lock = threading.Lock()
        self.sockets = set()
        self.active = set()
        self.closed = False
        self.slots=threading.BoundedSemaphore(self.settings.get('max_concurrent_requests',32))

    def meter(self,row):
        usage=row.get('usage',{})
        for key in self.totals:
            if type(usage.get(key)) is int:self.totals[key]+=usage[key];self.known[key]+=1
        self.unknown+=int(not all(type(usage.get(k)) is int for k in self.totals))

    def save(self):
        for field in self.totals:self.data[field]=self.totals[field] if self.known[field] else None
        self.data['request_count']=len(self.data['requests']);self.data['usage_is_lower_bound']=self.unknown>0
        self.data['shared_api_dollars']=self.budget.api_dollars()
        summary={**self.data,'requests':self.data['requests'][-20:],
                 'complete_request_records':str(self.budget.root/'task-api/*/meta.json')}
        write_json(self.path,summary);write_json(self.budget.root/'live/EXPERIMENT_API_COST.json',summary)

    def check(self, owner):
        deadline = min(self.budget.config['budget']['deadline_epoch'] -
                       self.budget.config.get('delivery_reserve_seconds', 0),
                       self.budget.owner_deadlines.get(owner, float('inf')))
        if (owner not in self.budget.owner_limits or self.closed or 'closed_epoch' in self.data or
                'closed_epoch' in self.budget.data or time.time() >= deadline):
            raise ValueError('Task inference is outside this research owner/window')
        return deadline

    def owner_view(self, owner):
        whole = self.budget.config.get('condition') == 'D' and owner.startswith('director-')
        return {'forecasts': {k:v for k,v in self.data['forecasts'].items() if whole or v['owner']==owner},
                'requests': [r for r in self.data['requests'] if whole or r['owner']==owner][-20:],
                'cost_usd': None, 'separate_from_research_control': True,
                'shared_api_dollars':self.budget.api_dollars()}

    def images(self, owner, payload):
        result = copy.deepcopy(payload)
        image_bytes=0
        roots = [Path(p).resolve() for p in self.settings.get('image_roots', [])]
        workspace = self.budget.owner_workspaces.get(owner)
        if workspace: roots.append(Path(workspace).resolve())
        for message in result.get('messages', []):
            if not isinstance(message.get('content'), list): continue
            for item in message['content']:
                url = item.get('image_url', {}).get('url', '')
                if item.get('type')!='image_url' or not url.startswith('file:'): continue
                path = Path(unquote(urlsplit(url).path)).resolve()
                if not any(path.is_relative_to(root) for root in roots):
                    raise ValueError('Image file is outside registered input/own workspace roots')
                mime = mimetypes.guess_type(path.name)[0] or {
                    '.webp':'image/webp','.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.gif':'image/gif'}.get(path.suffix.lower(),'')
                if not mime.startswith('image/'): raise ValueError('A file image reference must be an image')
                image_bytes+=path.stat().st_size
                if image_bytes>32*1024**2:raise ValueError('Image packet exceeds32MiB; split the request')
                item['image_url']['url'] = 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()
        return result

    def handle(self, owner, action, body):
        if action=='models':
            return 200, {'models':self.settings.get('known_models',[]),
                'unverified_requested':self.settings.get('unverified_models',[]),
                'scope':'DS/GLM Flash class only; a listed ID does not prove live model performance'}
        if action=='cost':
            with self.lock:return 200,self.owner_view(owner)
        try:
            if action=='forecast':
                self.check(owner)
                ident=body['id']
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,96}',ident):raise ValueError('Use a simple forecast ID')
                for field in ('samples','passes','max_requests'):
                    if type(body.get(field)) is not int or body[field]<=0:raise ValueError('Forecast '+field+' before inference')
                if not body.get('purpose'):raise ValueError('Report inference purpose before spending')
                key=owner+'/'+ident
                with self.lock:
                    old=self.data['forecasts'].get(key)
                    if old and old['estimate']!=body:raise ValueError('Use a new ID for a revised forecast')
                    if not old:self.data['forecasts'][key]={'owner':owner,'estimate':body,'reported_epoch':time.time()}
                    self.save()
                return 200,{'status':'reported','forecast_id':ident,'note':'Estimate recorded, not a performance result; actual usage is separate from control calls.'}
            if action!='call':return 404,{'error':'Unknown task inference operation'}
            ident=body['id'];forecast=owner+'/'+body['forecast_id'];payload=body['payload']
            model=payload['model'];family=model.lower().split('/')[-1]
            if not (family.startswith(('deepseek','glm')) and 'flash' in family):raise ValueError('Model is outside this task Flash tier')
            if payload.get('tools') or payload.get('tool_choice'):raise ValueError('Task inference does not launch tool-using research agents')
            with self.lock:
                old=self.by_id.get((owner,ident))
                if old:
                    if read_json(old['request'])!=body:raise ValueError('Request ID already identifies different input')
                    return 200,read_json(old['result']) if old.get('result') else {'status':'running' if (owner,ident) in self.active else 'unknown_interrupted_request','id':ident}
                deadline=self.check(owner)
                estimate=self.data['forecasts'].get(forecast)
                if not estimate:raise ValueError('Report a forecast before task inference')
                used=self.forecast_counts.get(forecast,0)
                if used>=estimate['estimate']['max_requests']:raise ValueError('Declared batch request amount exhausted; report a new forecast')
                if not self.slots.acquire(blocking=False):return 200,{'status':'queued_not_started','id':ident,'note':'No provider call charged; poll the same ID after a short wait'}
                try:
                    request=self.images(owner,payload)
                    deadline=self.check(owner)
                    price=self.budget.api_price(model)
                    if price:
                        fields=[k for k in ('max_tokens','max_completion_tokens') if k in request] or ['max_tokens']
                        limit=min([price['max_output_tokens']]+[int(request[k]) for k in fields if k in request])
                        if limit<=0:raise ValueError('Output limit must be positive')
                        for field in fields:request[field]=limit
                    else:limit=None
                    api_reservation=self.budget.reserve_api('solution',owner,model,limit,
                        'task-api/'+str(len(self.data['requests'])+1),
                        self.budget.request_input_bound(model,request))
                except APIFundsPending:
                    self.slots.release()
                    return 200,{'status':'queued_not_started','id':ident,
                        'note':'API funds temporarily reserved by in-flight requests; no provider call charged, poll the same ID'}
                except Exception:self.slots.release();raise
                request['stream']=False;request.pop('stream_options',None)
                folder=self.budget.root/'task-api'/str(len(self.data['requests'])+1);folder.mkdir(parents=True,exist_ok=True)
                write_json(folder/'request.json',body)
                row={'index':len(self.data['requests'])+1,'id':ident,'owner':owner,'forecast':forecast,
                     'model_requested':model,'started_epoch':time.time(),'request':str(folder/'request.json'),'usage':{},
                     'api_reservation':api_reservation,'effective_output_limit':limit}
                self.data['requests'].append(row);self.by_id[(owner,ident)]=row;self.active.add((owner,ident))
                self.forecast_counts[forecast]=used+1;self.unknown+=1
                write_json(folder/'meta.json',row);self.save()
            # Keep provider parsing private while other requests publish the
            # shared live summary. Commit all completion fields under its lock.
            shared_row=row
            row={**row,'usage':{}}
            url=self.settings['base_url'].rstrip('/')+'/v1/chat/completions'
            headers={'Content-Type':'application/json','Authorization':'Bearer '+self.key}
            sock=timer=None
            try:
                try:remote=urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(request).encode(),headers=headers),timeout=max(1,min(120,deadline-time.time())))
                except urllib.error.HTTPError as error:remote=error
                sock=getattr(getattr(getattr(remote,'fp',None),'raw',None),'_sock',None)
                if sock:
                    with self.lock:self.sockets.add(sock)
                    timer=threading.Timer(max(0,deadline-time.time()),lambda:self.budget.interrupt(sock));timer.daemon=True;timer.start()
                with remote:
                    raw=remote.read().decode(errors='replace').replace(self.key,'[REDACTED]')
                (folder/'provider-response.txt').write_text(raw)
                row['http_status']=remote.status
                try:response=json.loads(raw)
                except ValueError:response={'raw_error':raw[:4000]}
                row.update(http_status=remote.status,model_returned=response.get('model'),usage=response.get('usage') or {})
                result={'status':'completed' if remote.status==200 and not response.get('error') else 'provider_error','id':ident,
                        'http_status':remote.status,'response':response}
            except Exception as error:
                row['error_type']=type(error).__name__;result={'status':'failed','id':ident,'error_type':type(error).__name__}
            finally:
                if timer:timer.cancel()
                with self.lock:self.sockets.discard(sock)
            output=folder/'response.json';write_json(output,result)
            with self.lock:
                row.update(result=str(output),finished=True,ended_epoch=time.time());self.active.discard((owner,ident))
                shared_row.update(row)
                self.budget.settle_api(api_reservation,row.get('usage',{}),'chat-completions',
                                       row.get('http_status') is not None,row.get('http_status'))
                self.unknown-=1;self.meter(row);write_json(folder/'meta.json',row);self.slots.release();self.save()
            return 200,result
        except (ValueError,KeyError,TypeError,OSError) as error:
            return 400,{'status':'rejected','reason':str(error)[:300]}

    def close(self):
        with self.lock:
            self.closed=True;sockets=list(self.sockets);self.data.setdefault('closed_epoch',time.time());self.save()
        for sock in sockets:self.budget.interrupt(sock)
