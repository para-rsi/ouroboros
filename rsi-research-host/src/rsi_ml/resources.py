"""Registered local resources and reusable read-only research views.

Machine paths live in the deployment registry, never in the research method.
This service discovers and prepares assets; it does not select a solver or train.
"""
from pathlib import Path
import argparse,csv,fcntl,json,os,re,shlex,shutil,subprocess,time,threading
from rsi_ml.io import save

def read(path):
    p=Path(path)
    return json.loads(p.read_text()) if p.is_file() else {}

def model_info(path):
    p=Path(path);config=read(p/'config.json');indexes=list(p.glob('*.index.json'))
    names=set()
    for index in indexes:
        names.update(read(index).get('weight_map',{}).values())
    if not names:
        names={f.name for pattern in ('*.safetensors','*.bin','*.gguf','*.pt') for f in p.glob(pattern) if f.is_file()}
    missing=sorted(n for n in names if not (p/n).is_file() or (p/n).stat().st_size==0)
    files=[p/n for n in sorted(names) if (p/n).is_file()]
    quant=config.get('quantization_config') or {};groups=quant.get('config_groups') or {}
    bits=next((v.get('weights',{}).get('num_bits') for v in groups.values() if v.get('weights')),quant.get('bits'))
    card=(p/'README.md').read_text(errors='replace')[:8000] if (p/'README.md').is_file() else ''
    license_match=re.search(r'^license:\s*(.+)$',card,re.M)
    return {'complete_on_disk':bool(names) and not missing,'weight_files':len(names),'weight_bytes':sum(f.stat().st_size for f in files),'missing_weight_files':missing,'architectures':config.get('architectures',[]),'model_type':config.get('model_type'),'declared_components':[k for k in ('vision_config','text_config','audio_config') if isinstance(config.get(k),dict)],'quant_method':quant.get('quant_method'),'weight_bits':bits,'dtype':config.get('dtype') or config.get('torch_dtype') or config.get('text_config',{}).get('dtype'),'license':license_match.group(1).strip() if license_match else None,'runtime_compatibility':'not_checked','source_files':[{'name':f.name,'bytes':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f in files]}

def inspect_asset(asset):
    out=dict(asset);locations=asset.get('locations') or [{'host':asset.get('host','local'),'path':asset['path']}]
    present=[x for x in locations if Path(x['path']).is_dir()]
    out['locations']=locations
    if not present:
        out.update(complete_on_disk=False,unavailable=True);return out
    p=Path(present[0]['path'])
    if asset.get('kind')=='model':
        try:out.update(model_info(p))
        except (OSError,ValueError,TypeError) as e:out.update(complete_on_disk=False,inspection_error=type(e).__name__)
    else:
        required=asset.get('required_paths',[]);missing=[x for x in required if not (p/x).exists()]
        out.update(complete_on_disk=not missing,missing_paths=missing,runtime_compatibility='not_checked')
    out.setdefault('name',p.name)
    return out

def inventory(registry):
    assets=[];seen=set();coverage=[]
    for a in registry.get('assets',[]):
        item=inspect_asset(a);assets.append(item);seen.update(str(Path(x['path']).absolute()) for x in item['locations'])
    for root in registry.get('roots',[]):
        path=Path(root['path']);entry={'name':root['name'],'path':str(path),'exists':path.is_dir(),'depth':root.get('depth',3)};coverage.append(entry)
        if not path.is_dir():continue
        for folder,dirs,files in os.walk(path):
            p=Path(folder);depth=len(p.relative_to(path).parts)
            dirs[:]=[d for d in dirs if d not in {'.git','.cache','__pycache__','.venv'} and not d.endswith(('.partial','.incomplete'))]
            if depth>=root.get('depth',3):dirs[:]=[]
            if 'config.json' not in files and not any(n.endswith(('.gguf','.safetensors.index.json')) for n in files):continue
            dirs[:]=[]
            if str(p.absolute()) in seen:continue
            rel=str(p.relative_to(path));asset={'id':root['name']+'/'+rel,'kind':'model','name':p.name,'locations':[{'host':root.get('host',registry.get('local_host','local')),'path':str(p)}]}
            assets.append(inspect_asset(asset));seen.add(str(p.absolute()))
    for asset in assets:
        access={}
        for label,host in registry.get('hosts',{}).items():
            visible=any(Path(loc['path']).is_dir() and (not host.get('ssh') or loc.get('host')==label or under(loc['path'],registry.get('shared_roots',[]))) for loc in asset['locations'])
            staging=registry.get('shared_store') and under(registry['shared_store'],registry.get('shared_roots',[]))
            mode='incomplete_files' if not asset.get('complete_on_disk') else 'existing_path' if visible else 'stage_to_shared_store' if staging else 'transfer_not_configured'
            access[label]={'prepare_mode':mode,'probe_required':True}
        asset['execution_access']=access
    return {'checked_epoch':time.time(),'assets':assets,'coverage':coverage,'coverage_note':'Only configured roots and depth were scanned; availability is not a model-load or training test. A local-only asset can be staged by prepare; its source host is not a solver restriction.'}

def public_card(item):
    return {k:v for k,v in item.items() if k!='source_files'}

def under(path,roots):
    p=Path(path).resolve()
    return any(p.is_relative_to(Path(r).resolve()) for r in roots)

def target_probe(path,host,expected_files=(),required_paths=()):
    code="""import json,sys,os
from pathlib import Path
p=Path(sys.argv[1]);fs=json.loads(sys.argv[2]);req=json.loads(sys.argv[3])
def readable(q,size=None):
 try:
  if q.is_dir():return os.access(q,os.R_OK|os.X_OK)
  with q.open('rb') as stream:
   stream.read(1)
   return size is None or q.stat().st_size==size
 except OSError:return False
print(json.dumps({'readable':p.is_dir() and all(readable(p/f['name'],f['bytes']) for f in fs) and all(readable(p/n) for n in req),'verified_files':len(fs),'file_read_probed':True}))
"""
    cmd=['/usr/bin/python3','-c',code,str(path),json.dumps(list(expected_files)),json.dumps(list(required_paths))]
    if host.get('ssh'):
        if host.get('login_user'):cmd=['sudo','-n','su','-',host['login_user'],'-c',shlex.join(cmd)]
        proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host['ssh'],shlex.join(cmd)],capture_output=True,text=True,timeout=30)
    else:proc=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
    if proc.returncode:raise RuntimeError('Resource path probe failed on the selected host')
    result=json.loads(proc.stdout)
    if not result.get('readable'):raise ValueError('Asset path is not readable on the selected host')
    return result

def prepare_asset(workspace,registry,asset_id,target=None):
    w=Path(workspace).resolve();items=inventory(registry)['assets'];asset=next((a for a in items if a['id']==asset_id),None)
    if not asset:raise ValueError('Unknown resource id; search the registered inventory')
    if not asset.get('complete_on_disk'):raise ValueError('Asset files are incomplete; this is not a model capability verdict')
    target=target or registry.get('default_target') or registry.get('local_host','local')
    hosts=registry.get('hosts',{});host=hosts.get(target)
    if host is None:raise ValueError('Target host is not registered')
    shared=registry.get('shared_roots',[]);remote=bool(host.get('ssh'));existing=[]
    for loc in asset['locations']:
        p=Path(loc['path'])
        if not p.is_dir():continue
        if not remote or loc.get('host')==target or under(p,shared):existing.append(p)
    transfer={'mode':'existing_path','bytes_copied':0,'hardlinked_files':0}
    if existing:
        source=existing[0]
    else:
        store=Path(registry['shared_store']);store.mkdir(parents=True,exist_ok=True)
        if remote and not under(store,shared):raise ValueError('Shared asset store is not visible to the target host')
        key=re.sub(r'[^A-Za-z0-9_.-]+','-',asset_id);source=store/key;original=Path(next(x['path'] for x in asset['locations'] if Path(x['path']).is_dir()))
        with (store/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not source.exists():
                partial=store/(key+'.partial');partial.mkdir(exist_ok=True)
                if original.stat().st_dev!=store.stat().st_dev:
                    needed=sum(f.stat().st_size for f in original.rglob('*') if f.is_file() and not (partial/f.relative_to(original)).is_file())
                    if shutil.disk_usage(store).free<needed:raise OSError('Not enough free space to stage this asset; existing partial files are preserved')
                def copy(a,b):
                    if Path(b).is_file() and Path(a).stat().st_size==Path(b).stat().st_size:return str(b)
                    if Path(b).exists():Path(b).unlink()
                    try:os.link(a,b);transfer['hardlinked_files']+=1
                    except OSError:shutil.copy2(a,b);transfer['bytes_copied']+=Path(a).stat().st_size
                    return str(b)
                shutil.copytree(original,partial,dirs_exist_ok=True,copy_function=copy,ignore=shutil.ignore_patterns('.git','.cache','*.lock'))
                if asset['kind']=='model' and not model_info(partial)['complete_on_disk']:raise ValueError('Staged model is incomplete')
                partial.rename(source)
            transfer['mode']='shared_store'
    probe=target_probe(source,host,asset.get('source_files',[]),asset.get('required_paths',[]))
    task_deadline=read(w/'control/BASELINE_SUPPORT.json').get('deadline_epoch')
    if task_deadline and time.time()>=task_deadline:raise TimeoutError('Original preparation window exhausted')
    alias=Path('artifacts/resources')/re.sub(r'[^A-Za-z0-9_.-]+','-',asset_id);view=w/alias;view.parent.mkdir(parents=True,exist_ok=True)
    if view.exists() or view.is_symlink():
        if view.resolve()!=source.resolve():raise ValueError('Existing resource view points to another asset; preserve it')
    else:view.symlink_to(source.resolve(),target_is_directory=True)
    refs=read(w/'control/RESOURCE_REFERENCES.json');record={'asset_id':asset_id,'kind':asset['kind'],'name':asset['name'],'host':target,'source_path':str(source.resolve()),'workspace_path':str(alias),'read_only_in_worker':True,'complete_on_disk':True,'target_probe':probe,'transfer':transfer,'checked_epoch':time.time(),'source_record':asset.get('source_record'),'revision':asset.get('revision')}
    refs[asset_id]=record;save(w/'control/RESOURCE_REFERENCES.json',refs)
    mounts=read(w/'control/RESOURCE_MOUNTS.json') or []
    if str(source.resolve()) not in mounts:mounts.append(str(source.resolve()))
    save(w/'control/RESOURCE_MOUNTS.json',mounts)
    (view.parent/'INDEX.md').write_text('# 已接入资源\n\n'+''.join(f"- [{r['name']}]({Path(r['workspace_path']).name})：{r['asset_id']}，执行端只读；来源 {r['source_path']}\n" for r in refs.values()))
    return record

def restore_references(workspace,registry,references):
    return [prepare_asset(workspace,registry,r['asset_id'],r.get('host')) for r in references.values()]

def resource_status(workspace,registry):
    w=Path(workspace);job=read(w/'control/JOB.json');binding=read(w/'control/BASELINE_SUPPORT.json');memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k in ['MemTotal','MemAvailable']:memory[k+'_mib']=int(v.split()[0])//1024
    gpus=[];errors=[]
    for label,host in registry.get('hosts',{}).items():
        if not host.get('gpu_indices'):continue
        cmd=['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits','-i',','.join(map(str,host['gpu_indices']))]
        if host.get('ssh'):cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host['ssh'],shlex.join(cmd)]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            if p.returncode:raise RuntimeError('Device query failed')
            for row in csv.reader(p.stdout.splitlines()):
                gpus.append({'host':label,'index':int(row[0]),'name':row[1].strip(),'total_mib':int(row[2]),'free_mib':int(row[3]),'utilization_percent':int(row[4])})
        except (OSError,subprocess.SubprocessError,RuntimeError) as e:errors.append({'host':label,'error_type':type(e).__name__})
    ledger=read(registry.get('gpu_ledger','/nonexistent'))
    return {'checked_epoch':time.time(),'host_cpu_threads':os.cpu_count(),'host_memory':memory,'task_limits':{k:job[k] for k in ['threads','memory_gib','gpu_mib','gpu_host'] if k in job},'tool_gpu_limit_mib':binding.get('gpu_mib'),'authorized_gpu_pool':gpus,'active_pool_leases':[r for r in ledger.get('reservations',{}).values() if r.get('active')],'query_errors':errors,'provided_apis':registry.get('provided_apis',[]),'note':'Pool availability is a live observation, not a lease or an increase in task quota. gpu_run obtains the actual lease; larger requirements can be requested.'}

def execute(workspace,registry,args):
    action=args.get('action','list')
    if action=='status':return resource_status(workspace,registry)
    if action in ('list','search'):
        result=inventory(registry);q=args.get('query','').lower()
        result['assets']=[public_card(a) for a in result['assets'] if not q or q in json.dumps(public_card(a),ensure_ascii=False).lower()]
        return result
    if action=='prepare':return prepare_asset(workspace,registry,args['asset_id'],args.get('host'))
    if action=='references':return read(Path(workspace)/'control/RESOURCE_REFERENCES.json')
    if action=='request_budget':
        record={'status':'requested_not_granted','requested_epoch':time.time(),'reason':args.get('reason'),'resources':args.get('resources'),'current':resource_status(workspace,registry)['task_limits']};save(Path(workspace)/'RESOURCE_BUDGET_REQUEST.json',record);return record
    raise ValueError('Unknown resource action')

def bind(workspace,registry_path):
    w=Path(workspace);binding=read(w/'control/BASELINE_SUPPORT.json')
    if binding.get('deadline_epoch',0)<=time.time():raise ValueError('Register an unexpired original task binding first')
    registry_path=Path(registry_path).resolve();assert registry_path.is_file()
    old=read(w/'control/RESOURCE_BINDING.json');value={'registry_path':str(registry_path),'deadline_epoch':binding['deadline_epoch']}
    if old and old!=value:raise ValueError('Preserve the existing resource binding and original deadline')
    save(w/'control/RESOURCE_BINDING.json',value)
    names=binding.get('tool_capabilities',['web_search','web_fetch','kaggle_read','public_sources','public_asset','gpu_run','gpu_control','stage_mid','mid_status'])
    if 'resources' not in names:names.append('resources')
    save(w/'control/BASELINE_SUPPORT.json',{**binding,'tool_capabilities':names})

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--registry',type=Path,required=True);ap.add_argument('--once',action='store_true');a=ap.parse_args();bind(a.workspace,a.registry)
    from rsi_ml.baseline_requests import _begin
    heartbeat=a.workspace/'artifacts/resources/service.json'
    stop=threading.Event()
    def beat():
        while not stop.is_set():
            save(heartbeat,{'status':'running','checked_epoch':time.time(),'capabilities':['resources']})
            stop.wait(2)
    heart=threading.Thread(target=beat,daemon=True);heart.start()
    try:
        while True:
            policy=read(a.workspace/'control/RESOURCE_BINDING.json')
            if time.time()>=policy['deadline_epoch']:break
            pending=_begin(a.workspace,'RESOURCE')
            if pending:
                request,record,response,receipt=pending
                try:receipt.update(status='ready',result=execute(a.workspace,read(a.registry),request))
                except Exception as e:receipt.update(status='failed',error_type=type(e).__name__,detail=str(e)[:300])
                receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
            if a.once:break
            time.sleep(.2)
    finally:
        stop.set();heart.join(timeout=3);save(heartbeat,{'status':'stopped','checked_epoch':time.time(),'capabilities':['resources']})

if __name__=='__main__':main()
