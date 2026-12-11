from pathlib import Path
import json,os,sys,time,subprocess,fcntl
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[2];C=Path(__file__).resolve().parent;HERE=C
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'control/housing-v3-ds41-20261023')]
from rsi_ml.io import save
from rsi_ml.baseline_m0 import validate
from rsi_ml.baseline_learning import MODE as LEARNING_MODE, validate as validate_learning
import ds41_runtime as runtime

def cpu_affinity_properties(spec):
 cores=spec.get('cpu_affinity')
 if cores is None:return []
 if (not isinstance(cores,list) or any(type(x) is not int for x in cores)
     or len(set(cores))!=int(spec['cpu_threads']) or len(cores)!=int(spec['cpu_threads'])
     or not set(cores)<=set(os.sched_getaffinity(0)) or spec.get('cpu_slot',0)!=0):
  raise ValueError('Explicit CPU affinity requires exactly cpu_threads distinct available CPUs and cpu_slot=0')
 return ['--property=CPUAffinity='+' '.join(map(str,cores))]

def _launch(task,dry_run=False):
 spec=next(x for x in json.loads((C/'WORKSPACES.json').read_text()) if x['task']==task);ws=Path(spec['workspace'])
 bound=json.loads((ws/'control/SKILL_BINDING.json').read_text())
 binding=validate_learning(ws) if bound.get('baseline_mode')==LEARNING_MODE else validate(ws)
 learning=bound.get('baseline_mode')==LEARNING_MODE
 admission=json.loads((C/'admission'/f'{task}.json').read_text());assert admission['status']=='passed'
 assert not (C/'jobs'/task/'CLOCK.json').exists(),'Do not create a second clock or launch duplicate service'
 h=json.loads((C/'LAUNCH_HOLD.json').read_text());h.setdefault('admitted_workspaces',[])
 if ws.name not in h['admitted_workspaces']:h['admitted_workspaces'].append(ws.name)
 h['reason']='No fixed actor cap after user correction. Only tasks without actual core data/runtime/publication remain held.';save(C/'LAUNCH_HOLD.json',h)
 route_path=Path('/run/user')/str(os.getuid())/'rsi-m0-codex-route-20261027.json'
 routes=json.loads(route_path.read_text()) if route_path.exists() else {}
 values={}
 for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
  v=os.environ.get('RSI_CODEX_'+key) or routes.get(key) or os.environ.get(key)
  if v:
   u=urlsplit(v);assert u.username is None and u.password is None
   values['RSI_CODEX_'+key]=v
  values[key]='http://127.0.0.1:17891'
 values['NO_PROXY']=values['no_proxy']=','.join(['127.0.0.1,localhost,172.28.4.52,172.28.4.3']+spec.get('no_proxy_hosts',[]))
 p=binding.get('P','p002')
 if learning:
  batch=spec.get('batch_date','20261031');prefix='rsi-learn-'
 else:
  batch='20261030' if p=='p007.1' else '20261027'
  prefix='rsi-m0p0071-' if p=='p007.1' else 'rsi-m0p002-'
 unit=prefix+task+'-'+batch
 args=['systemd-run','--user','--unit='+unit,'--property=RuntimeMaxSec='+str(spec['total_seconds']+spec['score_wait_seconds']+60),'--property=Restart=no','--working-directory='+str(ROOT)]+cpu_affinity_properties(spec)+['--setenv='+k+'='+v for k,v in values.items()]+[str(runtime.ENV/'bin/python'),str(HERE/'runner.py'),task]
 if dry_run:
  print(json.dumps({'dry_run':True,'task':task,'unit':unit+'.service','workspace':str(ws),'P':p,'M':binding.get('M'),'U':binding.get('U'),'argv':args},ensure_ascii=False),flush=True)
  return
 r=subprocess.run(args,capture_output=True,text=True);assert r.returncode==0,r.stderr
 record={'task':task,'unit':unit+'.service','launched_epoch':time.time(),'workspace':str(ws),'P':p,'M':binding.get('M','m000-empty'),'U':binding.get('U','disabled'),'native_session_id':binding['native_session_id'],'research_seconds':spec['research_seconds'],'delivery_seconds':spec['delivery_seconds'],'max_native_starts':spec['max_cli_starts'],'official_submission_max':1}
 started=json.loads((C/'STARTED.json').read_text());started['runs'].append(record);save(C/'STARTED.json',started);print(json.dumps(record),flush=True)

def launch(task,dry_run=False):
 with (C/'COHORT.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _launch(task,dry_run=dry_run)


if __name__=='__main__':
 args=sys.argv[1:];dry='--dry-run' in args
 for task in [a for a in args if not a.startswith('--')]:launch(task,dry_run=dry)
