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

def _load_pool_policy():
    path_str = os.environ.get('RSI_GPU_POOL_POLICY', '').strip()
    if not path_str:
        return None
    try:
        data = json.loads(Path(path_str).read_text())
        if not isinstance(data, dict) or not isinstance(data.get('hosts'), dict):
            return {'_error': 'MalformedPoolPolicy'}
        return data
    except (OSError, ValueError, TypeError) as error:
        return {'_error': type(error).__name__}

def effective_hosts(registry,binding=None,scan_only=False):
    hosts={k:dict(v) for k,v in registry.get('hosts',{}).items()}
    pools=json.loads(os.environ.get('RSI_GPU_REMOTE_POOLS','{}'))
    for label,pool in pools.items():
        entry=hosts.setdefault(label,{})
        if pool.get('host'):entry.setdefault('ssh',pool['host'])
        if pool.get('login_user'):entry.setdefault('login_user',pool['login_user'])
        if pool.get('indices'):entry['gpu_indices']=list(pool['indices'])
        if pool.get('path_mappings'):entry.setdefault('path_mappings',list(pool['path_mappings']))
    allowed=None
    if binding:
        if binding.get('gpu_hosts'):allowed=set(binding['gpu_hosts'])
        elif binding.get('gpu_host'):allowed={binding['gpu_host']}
    if scan_only and 'RSI_GPU_SCAN_HOSTS' in os.environ:
        scan={h for h in os.environ['RSI_GPU_SCAN_HOSTS'].split(',') if h}
        allowed=scan if allowed is None else (allowed & scan)
    elif scan_only and pools and 'RSI_GPU_SCAN_HOSTS' not in os.environ:
        scan=set(pools)|{k for k,v in registry.get('hosts',{}).items() if v.get('gpu_indices')}
        allowed=scan if allowed is None else (allowed & scan)
    if allowed is not None and scan_only:
        hosts={k:v for k,v in hosts.items() if k in allowed}
    if scan_only:
        policy=_load_pool_policy()
        if policy is not None:
            if '_error' in policy:
                return {}
            filtered={}
            for label,entry in hosts.items():
                hp=policy['hosts'].get(label)
                if not isinstance(hp,dict) or not hp.get('enabled',True):
                    continue
                pol_exc={int(i) for i in (hp.get('exclude_indices') or [])}
                pol_inc={int(i) for i in hp['indices']} if ('indices' in hp and hp['indices'] is not None) else None
                exp_inc={int(i) for i in entry['gpu_indices']} if entry.get('gpu_indices') else None
                if exp_inc is not None and pol_inc is not None:
                    final=sorted((exp_inc & pol_inc) - pol_exc)
                elif pol_inc is not None:
                    final=sorted(pol_inc - pol_exc)
                elif exp_inc is not None:
                    final=sorted(exp_inc - pol_exc)
                else:
                    final=None
                if final is not None and not final:
                    continue
                updated=dict(entry)
                if final is not None:
                    updated['gpu_indices']=final
                elif pol_exc:
                    updated['gpu_exclude_indices']=sorted(pol_exc)
                    updated['gpu_scan_all']=True
                else:
                    updated['gpu_scan_all']=True
                filtered[label]=updated
            return filtered
    return hosts

def target_probe(path,host,expected_files=(),required_paths=()):
    from rsi_ml.remote_gpu import execution_path
    path=execution_path(path,host.get('path_mappings',[]))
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
    explicit_target=target is not None
    binding=read(w/'control/BASELINE_SUPPORT.json')
    hosts=effective_hosts(registry,binding)
    target=target or registry.get('default_target') or registry.get('local_host','local')
    host=hosts.get(target)
    if host is None:raise ValueError('Target host is not registered')
    shared=registry.get('shared_roots',[]);remote=bool(host.get('ssh'))
    pool_hosts=({target:host} if explicit_target else
                {k:h for k,h in effective_hosts(registry,binding,scan_only=True).items()
                 if k==target or h.get('ssh') or h.get('gpu_indices')}) or {target:host}
    multi_host_remote=not explicit_target and any(h.get('ssh') for h in pool_hosts.values())
    existing=[];target_existing=[]
    for loc in asset['locations']:
        p=Path(loc['path'])
        if not p.is_dir():continue
        if not remote or loc.get('host')==target or under(p,shared):target_existing.append(p)
        if all(not h.get('ssh') or loc.get('host')==label or under(p,shared) for label,h in pool_hosts.items()):
            existing.append(p)
    if not existing and not multi_host_remote:
        existing=target_existing
    elif not existing and multi_host_remote and not registry.get('shared_store') and not remote:
        existing=target_existing
    transfer={'mode':'existing_path','bytes_copied':0,'hardlinked_files':0}
    if existing:
        source=existing[0]
    else:
        store=Path(registry['shared_store']);store.mkdir(parents=True,exist_ok=True)
        if (remote or multi_host_remote) and not under(store,shared):raise ValueError('Shared asset store is not visible to the target host')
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
    task_deadline=binding.get('deadline_epoch')
    if task_deadline and time.time()>=task_deadline:raise TimeoutError('Original preparation window exhausted')
    alias=Path('artifacts/resources')/re.sub(r'[^A-Za-z0-9_.-]+','-',asset_id);view=w/alias;view.parent.mkdir(parents=True,exist_ok=True)
    if view.exists() or view.is_symlink():
        if view.resolve()!=source.resolve():raise ValueError('Existing resource view points to another asset; preserve it')
    else:view.symlink_to(source.resolve(),target_is_directory=True)
    from rsi_ml.remote_gpu import execution_path
    execution_paths={label:execution_path(source.resolve(),h.get('path_mappings',[]))
                     for label,h in pool_hosts.items()
                     if not h.get('ssh') or under(source,shared) or any(loc.get('host')==label and Path(loc['path']).resolve()==source.resolve() for loc in asset['locations'])}
    refs=read(w/'control/RESOURCE_REFERENCES.json');record={'asset_id':asset_id,'kind':asset['kind'],'name':asset['name'],'host':target,'source_path':str(source.resolve()),'workspace_path':str(alias),'read_only_in_worker':True,'complete_on_disk':True,'target_probe':probe,'transfer':transfer,'checked_epoch':time.time(),'source_record':asset.get('source_record'),'revision':asset.get('revision'),'execution_path':execution_path(source.resolve(),host.get('path_mappings',[])),'execution_paths':execution_paths}
    active = read(w/'control/RESOURCE_ACTIVE_MOUNTS.json').get('paths', [])
    visible = any(Path(source.resolve()).is_relative_to(Path(path)) for path in active)
    record['native_view'] = 'mounted_at_turn_start' if visible else 'prepared_for_next_native_turn_or_gpu_job'
    record['next_action'] = ('Read the prepared path and verify the required files.' if visible else
        'Use action=checkpoint to continue the native session with the prepared readonly mount, or use the prepared reference in the next GPU job.')
    refs[asset_id]=record;save(w/'control/RESOURCE_REFERENCES.json',refs)
    mounts=read(w/'control/RESOURCE_MOUNTS.json') or []
    if str(source.resolve()) not in mounts:mounts.append(str(source.resolve()))
    save(w/'control/RESOURCE_MOUNTS.json',mounts)
    (view.parent/'INDEX.md').write_text('# 已接入资源\n\n'+''.join(f"- [{r['name']}]({Path(r['workspace_path']).name})：{r['asset_id']}，执行端只读；来源 {r['source_path']}\n" for r in refs.values()))
    return record

def restore_references(workspace,registry,references):
    return [prepare_asset(workspace,registry,r['asset_id'],r.get('host')) for r in references.values()]

def resource_status(workspace,registry):
    w=Path(workspace);job={**read(w/'control/JOB.json'),**read(w/'control/RESOURCE_NATIVE_LIMITS.json')};binding=read(w/'control/BASELINE_SUPPORT.json');memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k in ['MemTotal','MemAvailable']:memory[k+'_mib']=int(v.split()[0])//1024
    gpus=[];errors=[]
    for label,host in effective_hosts(registry,binding,scan_only=True).items():
        if not host.get('gpu_indices') and not host.get('gpu_scan_all'):continue
        cmd=['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits']
        if host.get('gpu_indices'):
            cmd+=['-i',','.join(map(str,host['gpu_indices']))]
        if host.get('ssh'):
            if host.get('login_user'):cmd=['sudo','-n','su','-',host['login_user'],'-c',shlex.join(cmd)]
            cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host['ssh'],shlex.join(cmd)]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            if p.returncode:raise RuntimeError('Device query failed')
            excluded=set(host.get('gpu_exclude_indices') or [])
            for row in csv.reader(p.stdout.splitlines()):
                idx=int(row[0])
                if idx in excluded:continue
                gpus.append({'host':label,'index':idx,'name':row[1].strip(),'total_mib':int(row[2]),'free_mib':int(row[3]),'usable_for_reservation_mib':max(0,int(row[3])-2048),'utilization_percent':int(row[4])})
        except (OSError,subprocess.SubprocessError,RuntimeError) as e:errors.append({'host':label,'error_type':type(e).__name__})
    ledger=read(registry.get('gpu_ledger') or os.environ.get('GPU_SCHED_STATE') or '/nonexistent')
    from rsi_ml.gpu_budget import snapshot, usage
    time_budget = snapshot(w,binding)
    owner = binding.get('gpu_budget_owner',w.name)
    limit = binding.get('gpu_owner_seconds_budget',binding.get('gpu_seconds_budget'))
    allocated = usage(time_budget,owner)
    group_limit = binding.get('gpu_seconds_budget')
    group_remaining = max(0,group_limit-usage(time_budget)) if group_limit is not None else None
    jobs=list(time_budget.get('jobs',{}).values())
    gpu_resources={k:binding[k] for k in ('gpu_hosts','gpu_job_threads_budget','gpu_job_memory_gib_budget','gpu_owner_threads_budget','gpu_owner_memory_gib_budget') if k in binding}
    for name,group_key,owner_key in [('threads','gpu_job_threads_budget','gpu_owner_threads_budget'),('memory_gib','gpu_job_memory_gib_budget','gpu_owner_memory_gib_budget')]:
        if group_key in binding:
            used=sum(j.get('reserved_resources',{}).get(name,0) for j in jobs)
            own=sum(j.get('reserved_resources',{}).get(name,0) for j in jobs if j.get('owner')==owner)
            gpu_resources[name+'_remaining']=max(0,min(binding[group_key]-used,binding.get(owner_key,binding[group_key])-own))
    return {'checked_epoch':time.time(),'host_cpu_threads':os.cpu_count(),'host_memory':memory,'task_limits':{k:job[k] for k in ['threads','memory_gib','gpu_mib','gpu_host'] if k in job},'tool_gpu_limit_mib':binding.get('gpu_mib'),
        'gpu_job_wall_limit_seconds':limit,'gpu_job_wall_remaining_seconds':max(0,min(limit-allocated,group_remaining)) if limit is not None else None,
        'gpu_group_job_wall_limit_seconds':group_limit,'gpu_group_job_wall_remaining_seconds':group_remaining,
        'gpu_job_resources':gpu_resources,
        'authorized_gpu_pool':gpus,'active_pool_leases':[{k:r[k] for k in ('host','index','mib','active','deadline_epoch') if k in r} for r in ledger.get('reservations',{}).values() if r.get('active')],'query_errors':errors,'provided_apis':registry.get('provided_apis',[]),'note':'Pool availability is a live observation, not a lease or an increase in task quota. gpu_run obtains the actual lease; larger requirements can be requested. Allocation memory excludes the2GiB pool margin.'}

def write_context(workspace,registry,native=None):
    """Publish current facts for a native turn; do not choose a research route."""
    w=Path(workspace);control=w/'control';control.mkdir(parents=True,exist_ok=True)
    if native is not None:
        save(control/'RESOURCE_NATIVE_LIMITS.json',{k:native[k] for k in ('threads','memory_gib') if k in native})
    status=resource_status(w,registry)
    status['execution_environments']=registry.get('execution_environments',[])
    # Pool occupancy is relevant; another investigator's workspace/job identity is not.
    status['active_pool_leases']=[{k:r[k] for k in ('host','index','mib','active','deadline_epoch') if k in r}
                                 for r in status['active_pool_leases']]
    status['provided_apis']=[{k:a[k] for k in ('model','protocol','scope','tested_here') if k in a}
                             for a in status['provided_apis']]
    found=inventory(registry);refs=read(control/'RESOURCE_REFERENCES.json')
    active=read(control/'RESOURCE_ACTIVE_MOUNTS.json').get('paths',[])
    prepared=[]
    for value in refs.values():
        mounted=any(Path(value['source_path']).is_relative_to(Path(p)) for p in active)
        prepared.append({**value,'native_view':'mounted_at_turn_start' if mounted else 'prepared_for_next_native_turn_or_gpu_job'})
    assets=[{k:a[k] for k in ('id','name','kind','complete_on_disk','weight_bytes','weight_bits','quant_method',
        'dtype','architectures','declared_components','license','revision','locations','execution_access','runtime_compatibility') if k in a}
        for a in found['assets']]
    binding=read(control/'BASELINE_SUPPORT.json')
    context={'checked_epoch':time.time(),'support_deadline_epoch':binding.get('deadline_epoch'),
        'status':status,'assets':assets,'prepared_references':prepared,'coverage':found['coverage'],
        'coverage_note':found['coverage_note'],'tools':binding.get('tool_capabilities',[]),
        'execution_note':'Native shell and registered GPU hosts are separate execution endpoints. File completeness is not a model-load or training result.'}
    save(control/'RESOURCE_CONTEXT.json',context)
    def cell(value):return str(value).replace('|','\\|').replace('\n',' ')
    lines=['# Host资源事实','',f"核查时间epoch：{context['checked_epoch']:.3f}；原服务截止epoch：{context['support_deadline_epoch']}。",
        '当前观测不增加额度，也不保证独占。文件齐全、执行端可准备、当前原生挂载、实际加载/训练分别判断。',
        '',f"当前任务资源：{json.dumps(status['task_limits'],ensure_ascii=False)}。",
        f"本角色自身GPU作业墙钟剩余/总额（秒）：{status['gpu_job_wall_remaining_seconds']}/{status['gpu_job_wall_limit_seconds']}；单作业显存上限MiB：{status['tool_gpu_limit_mib']}。",
        f"整组共享GPU作业墙钟剩余/总额（秒）：{status['gpu_group_job_wall_remaining_seconds']}/{status['gpu_group_job_wall_limit_seconds']}。本角色自身0/0不表示整组耗尽；Director可在整组剩余额度内向Executor分配。",
        f"GPU服务CPU/内存与可用余量：{json.dumps(status['gpu_job_resources'],ensure_ascii=False)}。训练执行端与当前研究CLI的限额分别计算。",
        '', '| 执行端GPU | 型号 | 总/空闲MiB |','| --- | --- | ---: |']
    lines += [f"| {cell(g['host'])}:{g['index']} | {cell(g['name'])} | {g['total_mib']}/{g['free_mib']} |" for g in status['authorized_gpu_pool']]
    if status['execution_environments']:
        lines += ['', '已登记执行环境（路径与已测范围；不等于模型训练验证）：',json.dumps(status['execution_environments'],ensure_ascii=False)]
    if status['query_errors']:lines += ['', '实时查询缺口：'+json.dumps(status['query_errors'],ensure_ascii=False)]
    lines += ['', '| 资产ID | 类型 | 文件齐全 | 权重GiB/量化 | 执行端准备方式 |', '| --- | --- | --- | --- | --- |']
    for a in assets:
        size=f"{a['weight_bytes']/1024**3:.2f}" if 'weight_bytes' in a else 'unknown'
        modes=', '.join(f"{host}:{access['prepare_mode']}" for host,access in a.get('execution_access',{}).items())
        lines.append('| '+' | '.join(cell(v) for v in (a['id'],a.get('kind'),a.get('complete_on_disk'),
            size+'/'+str(a.get('quant_method') or 'unknown'),modes))+' |')
    lines += ['', '已准备引用：']
    lines += [f"- {cell(r['asset_id'])}：{r['workspace_path']}；执行端{r['host']}；{r['native_view']}。" for r in prepared]
    if not prepared:lines.append('- 当前没有已准备引用。')
    lines += ['', '使用resources的list/search核查资产，prepare返回具体路径；新请求省略id。新增挂载在checkpoint续接或后续GPU作业生效。',
        'gpu_run在登记执行端运行计算；原生shell没有GPU设备或历史路径失效，不能据此判断远端资产不存在。',
        '因资源或成本排除路线前，核对上述当前事实及与该路线有关的最小证据；未核实的条件记unknown。',
        '', '资产位置、覆盖、许可未知项与原始事实：control/RESOURCE_CONTEXT.json。库存只覆盖已登记目录；未列出的资产和外部资料仍可按任务权限调查。']
    if 'public_asset' in context['tools']:
        lines += ['', '缺失Python依赖可用public_asset(kind=python, ref=包名及版本约束)由Host准备到任务目录；按返回路径加入计算端PYTHONPATH，不修改共享环境。依赖传递项、导入兼容和模型加载仍须实测。']
    (control/'RESOURCE_CONTEXT.md').write_text('\n'.join(lines)+'\n')
    return context

def execute(workspace,registry,args):
    action=args.get('action','list')
    if action=='status':return write_context(workspace,registry)['status']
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

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--registry',type=Path,required=True);ap.add_argument('--once',action='store_true');a=ap.parse_args(argv);bind(a.workspace,a.registry)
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
