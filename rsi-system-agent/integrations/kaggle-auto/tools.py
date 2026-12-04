"""Credential-free clients for the currently deployed workspace tool protocol.

Delegates to `rsi_agent.tool_plugins.ToolPluginRegistry` when available (enabling
declarative built-in and custom ToolPlugins), while keeping a self-contained
fallback for standalone frozen `control/mcp-tools.py` execution under `/usr/bin/python3`.
"""
import argparse,json,os,re,time,uuid
from pathlib import Path

PUBLIC_TOOLS = {'web_search', 'web_fetch', 'paper_search', 'deep_research', 'kaggle_read', 'public_sources', 'public_asset'}


def read(path):
 try:return json.loads(Path(path).read_text())
 except FileNotFoundError:return {}


def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False));os.replace(temp,path)


def deadline(workspace):
 policy=read(workspace/'control/BASELINE_SUPPORT.json')
 if not policy or not isinstance(policy.get('deadline_epoch'),(int,float)):
  raise ValueError('No host tool binding: deploy/register the tool service first')
 end=policy['deadline_epoch'];clock=read(workspace/'control/CLOCK.json')
 if clock.get('research_deadline_epoch'):end=min(end,clock['research_deadline_epoch'])
 window=read(workspace/'.engine/research-window.json')
 if window.get('research_deadline_epoch'):end=min(end,window['research_deadline_epoch'])
 if os.environ.get('RSI_NATIVE_DEADLINE_EPOCH'):end=min(end,float(os.environ['RSI_NATIVE_DEADLINE_EPOCH']))
 if time.time()>=end:raise TimeoutError('Original tool/research deadline expired')
 return end


def wait_response(path,end,request_id=None,terminal=False):
 while time.time()<end:
  try:record=read(path)
  except ValueError:record={}
  if record and (request_id is None or record.get('id')==request_id) and (not terminal or record.get('status') not in ('running','pending')):return record
  time.sleep(.2)
 raise TimeoutError('No tool response within the original window')


def _registry(workspace=None):
 extra = read(Path(workspace)/'control/BASELINE_SUPPORT.json').get('tool_plugins') if workspace else None
 try:
  from rsi_agent.tool_plugins.base import ToolPluginRegistry
  return ToolPluginRegistry.load(extra)
 except ImportError:
  if extra:
   raise ValueError('Configured mcp.tool_plugins require rsi_agent in Python environment')
  return None


def request(workspace,tool,args):
 workspace=Path(workspace).resolve()
 req_window=300.0
 if tool=='gpu_control' and isinstance(args,dict) and 'wait_seconds' in args:
  raw_w=args.get('wait_seconds')
  if isinstance(raw_w,(int,float)) and not isinstance(raw_w,bool) and raw_w>0:
   req_window=max(300.0,min(float(raw_w),900.0)+60.0)
 end=min(deadline(workspace),time.time()+req_window)
 available(workspace,tool)
 reg=_registry(workspace)
 if reg is not None:
  return reg.invoke(workspace,tool,args,end)
 if tool=='resources' and not args.get('id'):args={**args,'id':uuid.uuid4().hex}
 if tool in ('web_search','web_fetch','paper_search','deep_research','kaggle_read'):
  rid=uuid.uuid4().hex;folder=workspace/'artifacts/mcp-search'
  write(folder/('req-'+rid+'.json'),{'id':rid,'tool':tool,'arguments':args,'deadline_epoch':end,'created_epoch':time.time()})
  return wait_response(folder/('resp-'+rid+'.json'),end)
 if tool=='mid_status':
  fb=read(workspace/'MID_FEEDBACK.json')
  if fb:return fb
  max_mid=int(read(workspace/'control/JOB.json').get('max_mid',0) or 0)
  return {'status':'not_requested_or_pending','max_mid':max_mid}
 if tool=='stage_mid':
  job=read(workspace/'control/JOB.json')
  max_mid=int(job.get('max_mid',0) or 0)
  if max_mid<1:raise ValueError('This registered task has no MID submission slot')
  cand=args.get('candidate')
  if not isinstance(cand,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}',cand):
   raise ValueError('Use a short candidate identifier for stage_mid')
  req_dir=workspace/'control'/'mid-requests'
  cand_path=req_dir/(cand+'.json');old_cand=read(cand_path)
  if old_cand and old_cand!=args:raise ValueError('MID is already staged; preserve it and its receipt')
  existing=sorted(req_dir.glob('*.json')) if req_dir.is_dir() else []
  legacy=workspace/'MID.json';old_legacy=read(legacy)
  if max_mid==1 and old_legacy and old_legacy!=args:raise ValueError('MID is already staged; preserve it and its receipt')
  if not old_cand and len(existing)>=max_mid:raise ValueError('MID is already staged; preserve it and its receipt')
  if not old_cand:write(cand_path,args)
  if not old_legacy:write(legacy,args)
  staged_count=len(existing)+(0 if old_cand else 1)
  return {'status':'staged','candidate':cand,'staged_count':staged_count,'max_mid':max_mid,'note':'Host must replay/validate/publish. This is not a platform receipt.'}
 kinds={'public_sources':'PUBLIC_SOURCE','public_asset':'PUBLIC_ASSET','gpu_run':'GPU','gpu_control':'GPU_CONTROL','resources':'RESOURCE','3lc_run':'THREELC','3lc_control':'THREELC_CONTROL'}
 if tool not in kinds:raise ValueError('Unknown bound host tool')
 wait_sec=0
 if tool=='gpu_control' and 'wait_seconds' in args:
  raw_wait=args.get('wait_seconds')
  if not isinstance(raw_wait,(int,float)) or isinstance(raw_wait,bool) or raw_wait<0:
   raise ValueError('wait_seconds must be a non-negative number')
  wait_sec=min(float(raw_wait),900.0)
  args={k:v for k,v in args.items() if k!='wait_seconds'}
 rid=args.get('id')
 if not isinstance(rid,str) or not rid:raise ValueError('Use a stable request id and reuse it when polling/recovering')
 kind=kinds[tool]
 receipt=read(workspace/'control/support-receipts'/kind.lower()/(rid+'.json'))
 if receipt:
  if receipt.get('request')!=args:raise ValueError('The request id already names different work; use a new id for changed arguments. For resources, omit id to generate one automatically.')
  if tool=='resources' and receipt.get('status') in ('running','pending'):
   return wait_response(workspace/(kind+'_RESPONSE.json'),end,rid,terminal=True)
  return receipt
 if tool=='gpu_control' and args.get('action')=='status' and wait_sec>0:
  wait_end=min(end-10.0,time.time()+wait_sec)
  target_job=args.get('job_id')
  while time.time()<wait_end:
   gpu_resp=read(workspace/'GPU_RESPONSE.json')
   alloc_job=(gpu_resp.get('result') or {}).get('allocation',{}).get('job_id') if isinstance(gpu_resp.get('result'),dict) else None
   if gpu_resp and (not target_job or gpu_resp.get('job_id')==target_job or alloc_job==target_job) and gpu_resp.get('status') not in ('running','pending'):
    break
   time.sleep(min(2.0,max(0.1,wait_end-time.time())))
 path=workspace/(kind+'_REQUEST.json');response=workspace/(kind+'_RESPONSE.json');old=read(path);previous=read(response)
 if old:
  if old.get('id')==rid and old!=args:raise ValueError('The request id already names different work; use a new id for changed arguments. For resources, omit id to generate one automatically.')
  if old.get('id')!=rid and (previous.get('id')!=old.get('id') or previous.get('status') in ('running','pending')):
   raise ValueError('The previous request is still owned by the host; inspect it before replacing it')
 if old!=args:write(path,args)
 return wait_response(response,end,rid,terminal=tool=='resources')


def schema(properties,required=()):return {'type':'object','properties':properties,'required':list(required)}
S={'type':'string'};I={'type':'integer'};A={'type':'array','items':S}
TOOLS=[
 {'name':'web_search','description':'Search public sources through the bound factual service. No strategy generation.','inputSchema':schema({'query':S,'count':I},['query'])},
 {'name':'web_fetch','description':'Read the requested public page through the bound service. Supports optional offset and max_chars (up to 200000) to paginate large texts without truncation.','inputSchema':schema({'url':S,'offset':I,'max_chars':I},['url'])},
 {'name':'paper_search','description':'Search arXiv and OpenAlex scholarly papers (short 2-5 word queries, sort=relevance|date|citations, optional year_from) or run 1-hop forward citation snowballing via citations_of (arXiv ID, OpenAlex ID, DOI, or title) to uncover recent citing breakthroughs.','inputSchema':schema({'query':S,'citations_of':S,'sources':A,'sort':{'type':'string','enum':['relevance','date','citations']},'year_from':I,'count':I})},
 {'name':'deep_research','description':'Run a host-side 4-step deep literature/web research loop (short-query EN+ZH decomposition -> parallel arXiv + OpenAlex + 1-hop citation snowballing + web search -> targeted fetch -> isolated synthesis) and return a compact cited brief plus saved report_path without bloating context.','inputSchema':schema({'question':S,'seed_papers':A,'domains':A,'year_from':I,'max_papers':I,'fetch_top':I},['question'])},
 {'name':'kaggle_read','description':'Read live rules, discussions, public code and standings (discussion_read/rules support optional offset and max_chars up to 200000). Never submits.','inputSchema':schema({'action':{'type':'string','enum':['rules','leaderboard','discussion_list','discussion_read','code_list','code_read']},'competition':S,'url':S,'ref':S,'version':S,'cell':I,'full':{'type':'boolean'},'sort':S,'direction':S,'page':I,'limit':I,'offset':I,'max_chars':I},['action'])},
 {'name':'public_sources','description':'Request an on-demand public-source snapshot, not a preselected answer.','inputSchema':schema({'id':S},['id'])},
 {'name':'public_asset','description':'Request/poll a public Kaggle dataset (optional files/file_name for targeted single-file download instead of whole archive)/model/kernel_output (alias kernel) asset, HF model (kind=hf, ref=owner/model[@revision], optional allow_patterns/ignore_patterns globs), HF dataset (kind=hf_dataset, ref=owner/dataset[@revision], optional allow_patterns/ignore_patterns), public GitHub repo (kind=github), task-local Python package overlay (kind=python, optional python_version, include_deps=true, exclude_packages), or isolated task-local uv virtualenv (kind=python_venv, ref/packages as PyPI requirements, optional inherit_runtime_site=true/false, exclude_packages — returns workspace_relative_python with zero external symlinks). Reuse id only for identical work.','inputSchema':schema({'id':S,'kind':S,'ref':S,'mode':S,'version':S,'python_version':S,'include_deps':{'type':'boolean'},'exclude_packages':A,'packages':A,'inherit_runtime_site':{'type':'boolean'},'allow_patterns':A,'ignore_patterns':A,'files':A,'file_name':S},['id','kind','ref'])},
 {'name':'gpu_run','description':'Request/poll an owned job. host selects the registered machine/environment; threads and memory_gib allocate from the shared GPU-job group. Reuse id.','inputSchema':schema({'id':S,'command':A,'mib':I,'seconds':I,'host':S,'threads':I,'memory_gib':I,'push_paths':A,'outputs':A},['id','command'])},
 {'name':'gpu_control','description':'Inspect logs/status or stop an owned registered job. For action=status on long-running jobs, pass wait_seconds (up to 900) to wait quietly inside the tool until the job finishes or the window elapses instead of tight-polling.','inputSchema':schema({'id':S,'job_id':S,'action':{'type':'string','enum':['status','logs','stop']},'paths':A,'wait_seconds':I},['id','job_id','action'])},
 {'name':'3lc_run','description':'Run/poll a bounded official 3LC plugin operation (import, train, predict) via the Host service. Reuse id only for identical arguments.','inputSchema':schema({'id':S,'operation':{'type':'string','enum':['import','train','predict']},'data_id':S,'edits_file':S,'train_id':S,'mib':I,'seconds':I,'conf':{'type':'number'},'parameters':{'type':'object'}},['id','operation'])},
 {'name':'3lc_control','description':'Inspect logs/status or stop an owned 3LC job.','inputSchema':schema({'id':S,'request_id':S,'operation':{'type':'string','enum':['status','stop']}},['id','request_id','operation'])},
 {'name':'resources','description':'Inspect live assigned resources, search registered model/data assets (short case-insensitive substring query), prepare read-only execution paths, inspect references, or request a larger budget. Omit id for normal calls; reuse an id only to recover the exact same request, never for a different action or query. execution_access describes direct reuse or host staging: an asset on another local host is not automatically unusable. No training or allocation is implied.','inputSchema':schema({'id':{'type':'string','description':'Optional request identity. Omit for a new request; reuse only with identical arguments.'},'action':{'type':'string','enum':['status','list','search','prepare','references','request_budget']},'query':S,'asset_id':S,'host':S,'reason':S,'resources':{'type':'object'}},['action'])},
 {'name':'stage_mid','description':'Stage an immutable MID manifest only if the task has an authorized slot. It does not submit or add budget.','inputSchema':schema({'candidate':S,'bundle_dir':S,'submission_csv':S,'replay_argv':A,'replay_gpu_mib':I,'development_evidence':A,'source_references':A},['candidate','bundle_dir','submission_csv','replay_argv','development_evidence','source_references'])},
 {'name':'mid_status','description':'Read this workspace own MID feedback. Missing/pending is not a score.','inputSchema':schema({})},
]


def available(workspace,tool=None):
 binding=read(workspace/'control/BASELINE_SUPPORT.json')
 names=binding.get('tool_capabilities')
 reg=_registry(workspace)
 all_tools=reg.all_schemas() if reg is not None else TOOLS
 if names is None:return [item for item in all_tools if item['name']!='resources']  # Legacy hosts do not provide resource discovery.
 if tool and tool not in names:raise ValueError('Tool is not provided by this registered host')
 if reg is not None:
  reg.check_health(workspace,names,requested_tool=tool)
 else:
  needs_resources=('resources' in names) if tool is None else tool=='resources'
  if needs_resources:
   service=read(workspace/'artifacts/resources/service.json')
   if service.get('status')!='running' or time.time()-service.get('checked_epoch',0)>15:
    raise ValueError('The registered resource service is not running; start it before the research agent')
  needs_public=bool(PUBLIC_TOOLS.intersection(names)) if tool is None else tool in PUBLIC_TOOLS
  if needs_public:
   service=read(workspace/'artifacts/mcp-search/service.json')
   if service.get('status')!='running' or time.time()-service.get('checked_epoch',0)>15:
    raise ValueError('The registered research service is not running; start it before the research agent')
 return [item for item in all_tools if item['name'] in names]


def serve(workspace):
 deadline(workspace)  # Required host absence is a startup failure, not silent degraded research.
 available(workspace)
 for line in __import__('sys').stdin:
  message={}
  try:
   message=json.loads(line);mid=message.get('id');method=message.get('method')
   if mid is None:continue
   if method=='initialize':result={'protocolVersion':'2024-11-05','capabilities':{'tools':{}},'serverInfo':{'name':'rsi-current-tools','version':'1'}}
   elif method=='tools/list':result={'tools':available(workspace)}
   elif method=='ping':result={}
   elif method=='tools/call':
    p=message.get('params') or {};record=request(workspace,p['name'],p.get('arguments') or {})
    result={'content':[{'type':'text','text':json.dumps(record,ensure_ascii=False)}],'isError':record.get('status') in ('failed','error')}
   else:raise ValueError('Unsupported MCP method')
   response={'jsonrpc':'2.0','id':mid,'result':result}
  except Exception as error:
   response={'jsonrpc':'2.0','id':message.get('id') if 'message' in locals() else None,'error':{'code':-32000,'message':str(error)}}
  print(json.dumps(response,ensure_ascii=False),flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=Path.cwd());p.add_argument('--serve',action='store_true');p.add_argument('--pythonpath',default='');p.add_argument('tool',nargs='?');p.add_argument('arguments',nargs='?',default='{}');a=p.parse_args()
 if a.pythonpath:
  import sys
  for entry in reversed([x for x in a.pythonpath.split(os.pathsep) if x]):
   if entry not in sys.path:sys.path.insert(0,entry)
 if a.serve:serve(a.workspace.resolve());return 0
 if not a.tool:p.error('Supply --serve or TOOL JSON_ARGUMENTS')
 record=request(a.workspace,a.tool,json.loads(a.arguments));print(json.dumps(record,ensure_ascii=False));return 1 if record.get('status') in ('failed','error') else 0

if __name__=='__main__':raise SystemExit(main())
