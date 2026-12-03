"""Copied to the pilot's own GPU52 directory; controls only that pilot's units."""
from pathlib import Path
import fcntl,json,os,re,signal,subprocess,sys,time

os.environ.setdefault('XDG_RUNTIME_DIR','/run/user/'+str(os.getuid()))
os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS','unix:path='+os.environ['XDG_RUNTIME_DIR']+'/bus')
BASE=Path(__file__).resolve().parent
MEMORY_GIB=int(os.environ.get("RSI_GPU_WORKER_MEMORY_GIB", "200"))
CPU_THREADS=int(os.environ.get("RSI_GPU_WORKER_THREADS", "16"))
SHELL_MEMORY_GIB=int(os.environ.get("RSI_GPU_SHELL_MEMORY_GIB", "60"))

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2))

def unit(cid,name):return 'rsi-g52-'+cid+'-'+name+'.service'
def owner_slice(owner):return 'rsi-g52-'+re.sub(r'[^a-zA-Z0-9_]+','_',str(owner))+'.slice'

def manager(command):
 deployment=BASE/'deployment.json'
 mode=json.loads(deployment.read_text()).get('systemd_manager','user') if deployment.is_file() else 'user'
 if mode=='system':
  argv=['sudo','-n',command]
  if command=='systemd-run':argv+=['--property=User='+str(os.getuid()),'--property=Group='+str(os.getgid())]
  return argv
 if mode!='user':raise ValueError('Unknown systemd manager')
 return [command,'--user']

def queue_save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def queue_path(j):return BASE/'jobs'/j['cid']/'queue'/(j['name']+'.json')

def queue_policy(j):
 path=BASE/'gpu-queue.json'
 if not path.exists():return None
 policy=json.loads(path.read_text())
 return policy if j['cid'] in policy['cids'] and str(j['gpu'])==str(policy['gpu']) else None

def pid_alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
 except PermissionError:return True

def live_queue_rows(policy):
 rows=[]
 for cid in policy['cids']:
  for path in (BASE/'jobs'/cid/'queue').glob('*.json'):
   row=json.loads(path.read_text())
   if row['state'] not in ['queued','running']:continue
   if not pid_alive(row['owner_pid']):
    row.update(state='released',released_epoch=time.time(),release_reason='owner_exited');queue_save(path,row);continue
   rows.append(row)
 return rows

def gpu_sample(gpu,owners):
 free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 usage={cid:0 for cid in owners}
 output=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
 for line in output.splitlines():
  pid,mem=(int(x.strip()) for x in line.split(','))
  try:group=Path('/proc/'+str(pid)+'/cgroup').read_text()
  except OSError:continue
  for cid in owners:
   if owner_slice(cid) in group or ('rsi-g52-'+cid+'.slice') in group:usage[cid]+=mem;break
 return dict(free_mib=free,own_mib=usage)

def queue_decision(job,rows,sample):
 running=[r for r in rows if r['state']=='running'];busy={r['cid'] for r in running}
 if job['cid'] in busy:return dict(admit=False,reason='own_arm_busy')
 waiting=sorted((r for r in rows if r['state']=='queued' and r['cid'] not in busy),key=lambda r:(r['queued_epoch'],r['cid'],r['name']))
 if waiting and (waiting[0]['cid'],waiting[0]['name'])!=(job['cid'],job['name']):return dict(admit=False,reason='fifo')
 caps={cid:max(r['gpu_limit_mib'] for r in running if r['cid']==cid) for cid in busy}
 reserve=sum(max(0,cap-sample['own_mib'].get(cid,0)) for cid,cap in caps.items())
 available=sample['free_mib']-reserve
 return dict(admit=available>=job['gpu_limit_mib'],reason='capacity' if available>=job['gpu_limit_mib'] else 'memory',
             uncommitted_free_mib=available,running_arms=len(busy))

def wait_for_gpu(j,stdout):
 policy=queue_policy(j)
 if policy is None:return True
 path=queue_path(j);previous=json.loads(path.read_text()) if path.exists() else {}
 row=dict(cid=j['cid'],name=j['name'],state='queued',queued_epoch=previous.get('queued_epoch',time.time()),
          owner_pid=os.getpid(),gpu=str(j['gpu']),gpu_limit_mib=j['gpu_limit_mib'],deadline_epoch=j['deadline_epoch'])
 reason=None
 while time.time()<j['deadline_epoch']-10:
  with (BASE/'gpu-queue.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);queue_save(path,row)
   rows=live_queue_rows(policy);sample=gpu_sample(j['gpu'],{r['cid'] for r in rows if r['state']=='running'})
   decision=queue_decision(row,rows,sample)
   if decision['admit']:
    row.update(state='running',admitted_epoch=time.time(),waited_seconds=time.time()-row['queued_epoch']);queue_save(path,row)
    print('GPU_QUEUE admitted; waited_seconds='+str(round(row['waited_seconds'],3)),file=stdout,flush=True);return True
   row['wait_reason']=decision['reason'];queue_save(path,row)
  if reason!=decision['reason']:
   reason=decision['reason'];print('GPU_QUEUE queued: '+reason+'; original deadline unchanged',file=stdout,flush=True)
  time.sleep(min(5,max(0,j['deadline_epoch']-time.time()-10)))
 row.update(state='expired',released_epoch=time.time());queue_save(path,row)
 print('GPU_QUEUE expired before command launch; original deadline unchanged',file=stdout,flush=True);return False

def release_gpu(j,code):
 if queue_policy(j) is None or not queue_path(j).exists():return
 with (BASE/'gpu-queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);row=json.loads(queue_path(j).read_text())
  row.update(state='finished',released_epoch=time.time(),exit_code=code);queue_save(queue_path(j),row)

def status(cid,name):
 p=subprocess.run(manager('systemctl')+['show',unit(cid,name),'-p','ActiveState','-p','SubState','-p','ExecMainStatus','-p','ControlGroup'],capture_output=True,text=True)
 result=dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)
 path=queue_path(dict(cid=cid,name=name))
 if path.exists():
  result['gpu_queue']=json.loads(path.read_text())
  if result.get('ActiveState') not in ['active','activating'] and result['gpu_queue']['state'] in ['queued','running']:
   result['gpu_queue']={**result['gpu_queue'],'state':'owner_exited'}
 notice=BASE/'operator-notices'/(cid+'.json')
 if notice.is_file():result['operator_notice']=json.loads(notice.read_text())
 return result

def launch(path):
 j=json.loads(Path(path).read_text());out=Path(j['stdout']);err=Path(j['stderr'])
 with out.open('w') as stdout,err.open('w') as stderr:
  if not wait_for_gpu(j,stdout):return 124
  p=None;parent=unit(j['cid'],j['name'])
  try:
   p=subprocess.Popen(['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child',str(BASE/'python/bin/python3.12'),str(BASE/'namespace.py'),path],stdout=stdout,stderr=stderr)
   while p.poll() is None:
    q=subprocess.run(['nvidia-smi','-i',j['gpu'],'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
    own={}
    for line in q.stdout.splitlines():
     pid,mem=(int(s.strip()) for s in line.split(','))
     try:owned=parent in Path(f'/proc/{pid}/cgroup').read_text()
     except OSError:owned=False
     if owned:own[pid]=mem
    with (Path(j['workspace'])/'artifacts/gpu-resources.jsonl').open('a') as log:log.write(json.dumps({'epoch':time.time(),'own_mib':sum(own.values()),'pids':list(own),'unit':unit(j['cid'],j['name'])})+'\n')
    if sum(own.values())>j['gpu_limit_mib']:
     for pid in own:
      try:os.kill(pid,signal.SIGKILL)
      except ProcessLookupError:pass
    time.sleep(3)
   return p.returncode
  finally:
   if p is not None and p.poll() is None:p.terminate()
   release_gpu(j,p.returncode if p is not None else None)

def handle(v):
 cid=v['cid']
 if not re.fullmatch('[a-z0-9-]{1,65}',cid):raise ValueError('Invalid campaign ID')
 w=BASE/'workspaces'/cid;private=BASE/'jobs'/cid;w.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
 (w/'artifacts').mkdir(exist_ok=True)
 op=v['op']
 if op=='mkdir':
  rel=Path(v['path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid relative path')
  (w/rel).mkdir(parents=True,exist_ok=True);return {'ok':True,'server_epoch':time.time()}
 if op=='stop_all':
  names=[p.stem for p in private.glob('*.json')]
  for name in names:subprocess.run(manager('systemctl')+['stop',unit(cid,name)],capture_output=True)
  return {'ok':True,'stopped':names,'states':{n:status(cid,n) for n in names}}
 name=v['name']
 if not re.fullmatch('[a-z0-9-]{1,24}',name):raise ValueError('Invalid job name')
 if op in ['status','logs','stop'] and not (private/(name+'.json')).exists():raise ValueError('Unknown job; it was not started by this arm')
 if op=='status':return {'ok':True,'name':name,**status(cid,name)}
 if op=='logs':
  def tail(path,limit=20000):
   if not path.exists():return ''
   with path.open('rb') as f:f.seek(max(0,path.stat().st_size-limit));return f.read().decode(errors='replace')
  def inspect_file(rel_str):
   rel=Path(rel_str)
   if rel.is_absolute() or not rel.parts or rel.parts[0]!='artifacts' or '..' in rel.parts:
    raise ValueError('Inspect paths relative to this workspace under artifacts/')
   target=(w/rel).resolve()
   if not target.is_relative_to(w.resolve()):raise ValueError('Requested file leaves the owned GPU workspace')
   if not target.exists():return {'path':rel_str,'exists':False}
   if target.is_dir():return {'path':rel_str,'exists':True,'children':[p.name for p in sorted(target.iterdir())[:40]]}
   st=target.stat()
   return {'path':rel_str,'exists':True,'bytes':st.st_size,'mtime_epoch':st.st_mtime,'tail':tail(target,8000)}
  reply={'ok':True,'stdout':tail(private/(name+'.out')),'stderr':tail(private/(name+'.err')),**status(cid,name)}
  if v.get('paths') is not None:
   reply['files']=[inspect_file(p) for p in v['paths'][:8]]
  if reply.get('operator_notice'):
   reply['stderr']+='\n[HOST RUNTIME NOTICE; not process stderr] '+reply['operator_notice']['message']+'\n'
  return reply
 if op=='stop':
  subprocess.run(manager('systemctl')+['stop',unit(cid,name)],check=True,capture_output=True);return {'ok':True,**status(cid,name)}
 if op!='start':raise ValueError('Unknown operation')
 path=private/(name+'.json')
 if path.exists():raise ValueError('Job name already used; inspect it and choose a new name for a new attempt')
 remaining=int(v['deadline_epoch']-time.time())
 if remaining<=10:return {'ok':False,'error':'Original research deadline expired','not_started':True}
 root=private/(name+'-root');root.mkdir()
 contract_path=w/'control/JOB.json'
 contract=json.loads(contract_path.read_text()) if contract_path.exists() else {}
 owner=str(v.get('resource_owner') or contract.get('resource_owner') or cid)
 if not re.fullmatch('[a-z0-9-]{1,65}',owner):raise ValueError('Invalid resource owner')
 threads=int(v.get('threads',contract.get('threads',CPU_THREADS)));memory_gib=int(v.get('memory_gib',contract.get('memory_gib',MEMORY_GIB)))
 shell=private/(name+'-bash');shell.write_text(f"#!/usr/bin/python3\nimport os,sys,resource\nresource.setrlimit(resource.RLIMIT_DATA,({min(SHELL_MEMORY_GIB,memory_gib)}*1024**3,{min(SHELL_MEMORY_GIB,memory_gib)}*1024**3))\na=[x for x in sys.argv[1:] if x not in ['-l','--login']]\na=['-c' if x=='-lc' else x for x in a]\nos.execv('/opt/rsi/real-bash',['bash','--noprofile','--norc',*a])\n");shell.chmod(0o700)
 base_mounts=json.loads((BASE/'mounts.json').read_text())
 raw_mappings=list(base_mounts)
 if 'readonly_paths' in v:
  raw_mappings+=v['readonly_paths']
 else:
  resource_mounts=w/'control/RESOURCE_MOUNTS.json'
  if resource_mounts.is_file():raw_mappings+=json.loads(resource_mounts.read_text())
  turn_ro_mounts=w/'control/TURN_READONLY_MOUNTS.json'
  if turn_ro_mounts.is_file():raw_mappings+=json.loads(turn_ro_mounts.read_text())
 mappings=[]
 seen_targets=set()
 for m in raw_mappings:
  if isinstance(m,dict):
   src=m.get('source','')
   tgt=os.path.normpath('/'+str(m.get('target',src)).lstrip('/'))
   if m.get('optional') and (not src or not Path(src).exists()):continue
   if tgt in seen_targets:continue
   seen_targets.add(tgt)
   mappings.append({'source':src,'target':m.get('target',src)})
  else:
   tgt=os.path.normpath('/'+str(m).lstrip('/'))
   if tgt in seen_targets:continue
   seen_targets.add(tgt)
   mappings.append(m)
 mappings += [str(w/n) for n in ('control','.agents','artifacts/deps','artifacts/extra-deps') if (w/n).exists()]
 data=Path(v['data_view']) if v.get('data_view') else BASE/'data'
 if v.get('data_view'):
  if not data.is_absolute() or '..' in data.parts or data.is_relative_to(BASE/'jobs'):
   raise ValueError('Data view must be an explicit host directory')
  if not data.is_dir():
   raise ValueError('Data view is missing on target host: '+str(data))
 # Preserve the first logical link target. Resolving an intermediate dataset
 # alias here would leave that alias missing inside the new filesystem root.
 data_link=w/'data'
 target=data_link.readlink() if data_link.is_symlink() else data_link
 data_target=Path(os.path.abspath(target if target.is_absolute() else data_link.parent/target))
 deployment_cfg=json.loads((BASE/'deployment.json').read_text()) if (BASE/'deployment.json').is_file() else {}
 python_bin=v.get('python_bin') or contract.get('python_bin') or deployment_cfg.get('python_bin')
 if not python_bin and (w/'.venv/bin').is_dir():python_bin=str(w/'.venv/bin')
 has_opt_rsi_python=any(isinstance(m,dict) and str(m.get('target','')) in ('/opt/rsi','/opt/rsi/python','/opt/rsi/python3') for m in base_mounts)
 if not python_bin and not has_opt_rsi_python:
  for m in reversed(base_mounts):
   src=Path(m['source'] if isinstance(m,dict) else m);tgt=Path(m.get('target',src) if isinstance(m,dict) else m)
   if (src/'pyvenv.cfg').is_file() and ((src/'bin/python').exists() or (src/'bin/python3').exists()):
    python_bin=str(tgt/'bin');break
 if not python_bin and not has_opt_rsi_python:
  for m in reversed(base_mounts):
   src=Path(m['source'] if isinstance(m,dict) else m);tgt=Path(m.get('target',src) if isinstance(m,dict) else m)
   if (src/'bin/python').exists() or (src/'bin/python3').exists():
    python_bin=str(tgt/'bin');break
 python_bin=python_bin or str(w/'.venv/bin')
 j={**v,'name':name,'rootfs':str(root),'workspace':str(w),'config':'/tmp/empty-codex','python_bin':python_bin,'threads':threads,'tool_memory_gib':memory_gib,'resource_owner':owner,'seed':v.get('seed',2026101401),'readonly':mappings+[{'source':str(data),'target':str(data_target)}],'writable':[str(w)],'socket':None,'bash':str(shell),'command':v['command'],'prompt':'','stdout':str(private/(name+'.out')),'stderr':str(private/(name+'.err'))}
 if v.get('kaggle_input'):
  inputs=Path(v['kaggle_input'])
  if not inputs.is_relative_to(BASE/'public-reference'):raise ValueError('Kaggle input must be this project public reference')
  work=w/'artifacts/kaggle'/name;work.mkdir(parents=True,exist_ok=True)
  j['readonly'].append({'source':str(inputs),'target':'/kaggle/input'})
  j['writable'].append({'source':str(work),'target':'/kaggle/working'})
 save(path,j)
 slice_name=owner_slice(owner)
 try:
  subprocess.run(manager('systemd-run')+['--quiet','--slice='+slice_name,'--unit='+unit(cid,name),'--property=MemoryMax='+str(memory_gib)+'G','--property=CPUQuota='+str(threads*100)+'%','--property=RuntimeMaxSec='+str(remaining),'--property=TimeoutStopSec=10','--property=KillMode=control-group',str(BASE/'python/bin/python3.12'),str(BASE/'gpu52_job.py'),'launch',str(path)],check=True,capture_output=True,text=True)
 except subprocess.CalledProcessError as err:
  path.unlink(missing_ok=True)
  detail=(err.stderr or err.stdout or str(err)).strip()[-400:]
  return {'ok':False,'not_started':True,'error':f'systemd-run failed (rc={err.returncode}): {detail}'}
 subprocess.run(manager('systemctl')+['set-property','--runtime',slice_name,'CPUQuota='+str(threads*100)+'%','MemoryMax='+str(memory_gib)+'G'],check=True,capture_output=True)
 return {'ok':True,'name':name,'unit':unit(cid,name),'workspace':str(w),'deadline_epoch':v['deadline_epoch'],**status(cid,name)}

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='launch':raise SystemExit(launch(sys.argv[2]))
 try:print(json.dumps(handle(json.load(sys.stdin))))
 except subprocess.CalledProcessError as e:
  detail=(e.stderr or e.stdout or str(e)).strip()[-400:]
  print(json.dumps({'ok':False,'error':f'{e}: {detail}'}))
 except Exception as e:print(json.dumps({'ok':False,'error':str(e)}))
