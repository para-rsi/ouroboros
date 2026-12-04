"""Small GPU offload bridge for the matched GPU52 pilot. No model credentials leave GPU16."""
from pathlib import Path
import json,re,shlex,subprocess,time

def execution_path(value,mappings):
 p=Path(value)
 for mapping in mappings:
  source=Path(mapping['source'])
  if p.is_relative_to(source):return str(Path(mapping['target'])/p.relative_to(source))
 return str(p)

def resource_usage(rows,start_epoch=0):
 rows=sorted((r for r in rows if r['epoch']>=start_epoch),key=lambda r:r['epoch'])
 return dict(gpu_allocated_seconds_sampled=sum(b['epoch']-a['epoch'] for a,b in zip(rows,rows[1:]) if a.get('own_mib',0)>0),
             gpu_peak_mib_sampled=max((r.get('own_mib',0) for r in rows),default=0),
             gpu_accounting='Seconds with owned CUDA allocation, sampled about3seconds; not GPU compute utilization.')

def relative_path(value):
 p=Path(value)
 if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('Use a relative path inside this workspace')
 return str(p)

def _rsync(cmd,*,allow_vanished=False):
 try:
  proc=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=600)
  rc=getattr(proc,'returncode',0)
  if isinstance(rc,int) and rc!=0 and not (allow_vanished and rc==24):
   raise subprocess.CalledProcessError(rc,cmd,getattr(proc,'stdout',''),getattr(proc,'stderr',''))
 except subprocess.CalledProcessError as error:
  if allow_vanished and error.returncode==24:return
  raise

class RemoteGPU:
 def __init__(self,settings,workspace,evidence):
  self.settings=settings;self.workspace=Path(workspace);self.evidence=Path(evidence)
  self.host=settings['host'];self.base=settings['base'];self.cid=self.workspace.name
  self.remote_work=f'{self.base}/workspaces/{self.cid}'
  self.deadline_clock_offset=0
 def request(self,value):
  deadline=self.settings['deadline_epoch']+(self.deadline_clock_offset if value['op']=='start' else 0)
  value={**value,'cid':self.cid,'gpu':self.settings['gpu'],'gpu_limit_mib':self.settings['gpu_limit_mib'],'deadline_epoch':deadline}
  if self.settings.get('data_view'):value['data_view']=self.settings['data_view']
  if self.settings.get('seed') is not None:value['seed']=self.settings['seed']
  if self.settings.get('kaggle_input'):value['kaggle_input']=self.settings['kaggle_input']
  if self.settings.get('cpu_slot') is not None:value['cpu_slot']=self.settings['cpu_slot']
  if 'readonly_paths' in self.settings:value['readonly_paths']=self.settings['readonly_paths']
  for name in ('threads','memory_gib','cpu_slot','resource_owner','python_bin','disk4_writable_subdirs','writable_archive_paths'):
   if name in self.settings and self.settings[name] is not None:value[name]=self.settings[name]
  command=['/usr/bin/python3',self.base+'/gpu52_job.py']
  if self.settings.get('login_user'):
   command=['sudo','-n','su','-',self.settings['login_user'],'-c',shlex.join(command)]
  timeout_sec=120 if value.get('op')=='start' else 90
  proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',self.host,shlex.join(command)],input=json.dumps(value),capture_output=True,text=True,timeout=timeout_sec)
  if proc.returncode:raise RuntimeError('GPU52 control failed: '+proc.stderr[-2000:])
  return json.loads(proc.stdout)
 def transfer(self,op,paths):
  shared=self.settings.get('shared_workspace',False)
  local_base=Path(self.settings.get('local_base',self.base))
  if shared and self.workspace.resolve()!=(local_base/'workspaces'/self.cid).resolve():
   raise ValueError('Shared workspace must reside under the configured shared workspaces root')
  rels=[]
  for value in paths:
   rel=relative_path(value)
   if rel.split('/')[0] in ['control','.agents','.agent-home'] and op=='pull':raise ValueError('Do not overwrite Host control or frozen Agent files')
   rels.append(rel)
  pulled=[];missing=[];errors={}
  for rel in rels:
   local=self.workspace/rel
   if shared:
    if not local.exists():
     if op=='push':raise ValueError('Missing shared source: '+rel)
     missing.append(rel);errors[rel]='Missing shared output: '+rel;continue
    if op=='pull':pulled.append(rel)
    continue
   if op=='push':
    if not local.exists():raise ValueError('Missing local source: '+rel)
    self.request({'op':'mkdir','path':str(Path(rel).parent)})
    src=str(local);dst=f'{self.host}:{self.remote_work}/{Path(rel).parent}/'
    _rsync(['rsync','-a','-s','--exclude=__pycache__','--exclude=*.pyc','--',src,dst],allow_vanished=True)
   else:
    local.parent.mkdir(parents=True,exist_ok=True)
    src=f'{self.host}:{self.remote_work}/{rel}';dst=str(local.parent)+'/'
    try:
     _rsync(['rsync','-a','-s','--',src,dst])
     pulled.append(rel)
    except subprocess.CalledProcessError as error:
     missing.append(rel)
     errors[rel]=(error.stderr or str(error)).strip()[-500:]
  if missing:
   return {'ok':False,'operation':op,'paths':paths,'pulled':pulled,'missing_outputs':missing,
           'transfer_errors':errors,'error':'Missing or failed remote outputs: '+', '.join(missing),
           **({'transport':'shared_workspace'} if shared else {})}
  return {'ok':True,'operation':op,'paths':paths,**({'pulled':pulled} if op=='pull' else {}),**({'transport':'shared_workspace'} if shared else {})}
 def handle(self,value):
  try:
   op=value['op']
   if op in ['push','pull']:result=self.transfer(op,value['paths'])
   elif op=='start':
    if not re.fullmatch('[a-z0-9-]{1,24}',value['name']):raise ValueError('Job name must use1..24 lowercase letters, digits or hyphens')
    if not value.get('command') or not all(isinstance(a,str) for a in value['command']):raise ValueError('A command argument list is required')
    ready=self.request({'op':'mkdir','path':'.'})
    if not ready.get('ok') or 'server_epoch' not in ready:
     raise ValueError('Remote GPU runtime must provide server_epoch; deploy the matched runtime before starting a job')
    # The server timestamp was taken before this reply arrived, so this bound
    # preserves the local deadline conservatively without changing either clock.
    self.deadline_clock_offset=ready['server_epoch']-time.time()
    if not self.settings.get('shared_workspace'):
     _rsync(['rsync','-a','--exclude=__pycache__','--exclude=*.pyc','--exclude=/artifacts','--exclude=/data','--exclude=/control','--exclude=/.agents','--exclude=/.agent-home','--exclude=/AGENTS.md','--exclude=/POLICY.txt','--exclude=/RUN_STATUS.json',str(self.workspace)+'/',f'{self.host}:{self.remote_work}/'],allow_vanished=True)
    result=self.request(value)
   elif op in ['status','logs','stop']:result=self.request(value)
   else:raise ValueError('Unknown GPU operation')
  except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as e:result={'ok':False,'error':str(e)}
  with (self.evidence/'remote-gpu.jsonl').open('a') as log:log.write(json.dumps({'epoch':time.time(),'request':value,'result':result})+'\n')
  return result
 def close(self):
  result=self.request({'op':'stop_all'})
  if self.settings.get('data_view'):
   exists=subprocess.run(['ssh','-o','BatchMode=yes',self.host,'test','-f',self.remote_work+'/artifacts/gpu-resources.jsonl'],capture_output=True,timeout=30)
   if exists.returncode==0:
    pulled=self.transfer('pull',['artifacts/gpu-resources.jsonl'])
    if pulled.get('ok') and (self.workspace/'artifacts/gpu-resources.jsonl').is_file():
     rows=[json.loads(line) for line in (self.workspace/'artifacts/gpu-resources.jsonl').read_text().splitlines()]
     result.update(resource_usage(rows,self.settings.get('accounting_start_epoch',0)))
    else:result['gpu_allocated_seconds_sampled']=0
   else:result['gpu_allocated_seconds_sampled']=0
  (self.evidence/'remote-cleanup.json').write_text(json.dumps(result,indent=2))
