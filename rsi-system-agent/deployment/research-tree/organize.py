"""Reusable competition-tree jobs over a native Codex organizer, with durable progress."""
from datetime import datetime,timezone
import argparse,fcntl,glob,json,os,re,shutil,signal,subprocess,sys,time
from pathlib import Path
import source_reader

HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parent
DEFAULT_CONFIG={'backend':'codex','executable':'codex','model':None,'reasoning_effort':None,'budget':{'seconds':1200,'max_invocations':4},'max_cost_usd':None}

def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def version(source):
    p=Path(source['path']);s=p.stat();return {'path':str(p.resolve()),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
def now():return datetime.now(timezone.utc).isoformat()
def native_defaults():
    import tomllib
    p=Path(os.environ.get('CODEX_HOME',str(Path.home()/'.codex')))/'config.toml'
    d=tomllib.loads(p.read_text()) if p.exists() else {}
    return {k:d.get(k) for k in ['model','model_provider','model_reasoning_effort']}

def history_catalog(competition,output,all_originals=False):
    """Register the existing per-window first-pass work; keep originals on-demand."""
    old=PACKAGE/'learning/all-competitions-20261109'
    selected=[r for r in read(PACKAGE/'history/CATALOG.json')['records'] if r['slug']==competition]
    if not selected:raise ValueError('No registered historical windows for this competition; supply a materials manifest')
    folder=output.parent/'units'/competition;folder.mkdir(parents=True,exist_ok=True)
    parts=re.split(r'(?m)(?=^## H\d{3} )',(old/'overview-clean'/f'{competition}.md').read_text())
    bywindow={part.split()[1]:part for part in parts if re.match(r'## H\d{3} ',part)}
    sources=[];seen=set()
    def add(ident,path,kind,required=True,**extra):
        p=Path(path)
        if not p.is_file() or str(p.resolve()) in seen:return
        seen.add(str(p.resolve()));sources.append({'id':ident,'path':str(p.resolve()),'kind':kind,'required':required,**extra})
    add('prior-competition-review',old/'candidate-memory/competitions'/f'{competition}.md','prior_review')
    add('prior-reading-scope',old/'reviews'/f'{competition}.md','prior_review')
    for row in selected:
        p=folder/f'{row["id"]}.md';body=bywindow.get(row['id'],'# '+row['id']+'\nNo decision view available; inspect originals.')
        if not p.exists() or p.read_text()!=body:p.write_text(body)
        add(row['id']+'-decisions',p,'window_decision_view',origin=row['source'],window_id=row['id'])
        for i,p in enumerate(row['documents']):
            path=Path(p)
            # Full source documents and native traces remain visible for targeted evidence checks.
            primary=path.name in ('FINAL.json','FROZEN_FINAL.json','RESULT.json')
            add(row['id']+'-document-'+str(i),path,'candidate_manifest' if primary else 'original_document',all_originals or primary,window_id=row['id'])
        for i,p in enumerate(row['raw_traces']):add(row['id']+'-trace-'+str(i),p,'raw_trace',all_originals,window_id=row['id'])
    for i,p in enumerate(sorted((old/'topics'/competition).glob('*.md'))):add('discussion-'+p.stem,p,'discussion')
    for name,item in read(old/'DISCUSSION_FILES.json').get(competition,{}).items():add('cached-'+name[:-3],item['path'],'discussion')
    result={'competition':competition,'scope':('All registered original documents and native traces are required, plus prior reviews and saved discussions; unread material blocks ready.' if all_originals else 'All registered competition windows, existing first-pass interpretations, candidate manifests and saved discussions. Original documents/raw tool traces are on-demand references, not claimed fully reread.'),'historical_windows':[r['id'] for r in selected],'reading_contract':'all_registered_originals_required' if all_originals else 'reuse_prior_reviews_and_required_handoffs; raw traces available on demand','sources':sources}
    write(output,result);return result

def validate_view(view,competition,sources):
    if not (view/'INDEX.md').is_file():raise ValueError('Tree needs a short INDEX.md')
    source_ids={s['id'] for s in sources};nodes={};warnings=[]
    for p in (view/'nodes').glob('*.md'):
        m=re.match(r'<!-- node: (.+) -->',p.read_text())
        if not m:raise ValueError('Node metadata missing: '+str(p))
        d=json.loads(m[1]);ident=d['id']
        if ident in nodes or d['competition']!=competition:raise ValueError('Duplicate node or wrong competition')
        if not d.get('source_ids') or not set(d['source_ids'])<=source_ids:raise ValueError('Node needs registered evidence: '+ident)
        if d['kind'] not in ('question','hypothesis','experiment','insight'):raise ValueError('Unknown node kind')
        for parent in d.get('code_parents',[]):
            if not parent.get('source_id') in source_ids or not parent.get('evidence'):raise ValueError('Code ancestry needs explicit source evidence')
        for a in d.get('artifacts',[]):
            if a['source_id'] not in source_ids:raise ValueError('Artifact lacks source')
            if a['status']=='available' and not Path(a['path']).exists():raise ValueError('Available artifact does not exist: '+a['path'])
        if d['kind']=='experiment' and any(a.get('status')=='available' and a.get('role') in ('code','bundle') for a in d.get('artifacts',[])) and not any(a.get('entrypoint') for a in d.get('artifacts',[])):
            warnings.append('No integrated replay entry recorded for '+ident+'; consult the node limits before inheritance')
        for score in d.get('scores',[]):
            if score['source_id'] not in source_ids:raise ValueError('Score lacks source')
        nodes[ident]=d
    if not nodes:raise ValueError('No interpreted nodes')
    for d in nodes.values():
        if any(p not in nodes for p in d.get('hypothesis_parents',[])):raise ValueError('Broken hypothesis relationship')
        if any(p.get('node_id') and p['node_id'] not in nodes for p in d.get('code_parents',[])):raise ValueError('Broken code relationship')
    for p in view.rglob('*'):
        if p.is_symlink() or (p.is_file() and p.suffix!='.md'):raise ValueError('Research view must be regular Markdown only')
        if p.is_file():
            for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',p.read_text()):
                if not link or '://' in link or link.startswith(('#','/')):continue
                target=(p.parent/link.split('#')[0]).resolve()
                if not target.is_relative_to(view.resolve()):raise ValueError('Relative link leaves research view; use an absolute source link')
                if not target.exists():raise ValueError('Broken view link: '+str(p)+' '+link)
    return {'node_count':len(nodes),'experiment_nodes':sum(d['kind']=='experiment' for d in nodes.values()),'artifact_count':sum(len(d.get('artifacts',[])) for d in nodes.values()),'warnings':warnings}

def coverage(job,sources):
    latest={r['source_id']:r for r in source_reader.rows(job/'READING.jsonl')}
    required=[s for s in sources if s.get('required',True)]
    reviewed=[s for s in required if latest.get(s['id'],{}).get('status')=='reviewed' and source_reader.complete(job,s)]
    return {'required':len(required),'reviewed':len(reviewed),'pending':[s['id'] for s in required if s not in reviewed],'reference_sources':sum(not s.get('required',True) for s in sources),'reading':latest}

def reviewed_ids(meta):
    if 'reviewed_source_ids' in meta:return set(meta['reviewed_source_ids'])
    # The persisted interpretation ledger is authoritative, including earlier native jobs.
    latest={x['source_id']:x for x in source_reader.rows(Path(meta['job'])/'READING.jsonl')}
    return {ident for ident,item in latest.items() if item['status']=='reviewed'}

def command_for(config,job,state):
    cmd=[config.get('executable','codex'),'exec']
    if state.get('session_id'):cmd+=['resume',state['session_id']]
    else:cmd+=['-C',str(job),'-s','workspace-write','-c','approval_policy="never"']
    cmd+=['--json','--skip-git-repo-check','-o',str(job/'LAST_MESSAGE.md')]
    model=config.get('model') or state.get('observed_model') or state.get('native_defaults_at_start',{}).get('model')
    effort=config.get('reasoning_effort') or state.get('native_defaults_at_start',{}).get('model_reasoning_effort')
    if model:cmd+=['-m',model]
    if effort:cmd+=['-c','model_reasoning_effort='+json.dumps(effort)]
    return cmd+['-']

def observe_native_session(state,job):
    """Selected runtime model from native turn context; token usage is not a bill."""
    sid=state.get('session_id')
    if not sid:return
    home=Path(os.environ.get('CODEX_HOME',str(Path.home()/'.codex')))
    matches=list((home/'sessions').glob('**/*'+sid+'*.jsonl'))
    if not matches:return
    for line in matches[-1].open(errors='replace'):
        try:x=json.loads(line)
        except ValueError:continue
        if x.get('type')=='turn_context':
            p=x.get('payload',{});state['observed_model']=p.get('model');state['observed_effort']=p.get('effort',p.get('reasoning_effort'))
    state['native_session_record']=str(matches[-1])

def publish_job(job):
    """Validate already committed organizer output; no new model call or research time."""
    job=Path(job).resolve();state=read(job/'STATE.json')
    if state['status']=='completed':return state['published']
    if state.get('pid'):
        try:os.kill(state['pid'],0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Organizer is still running; cannot finalize concurrently')
    if read(job/'ORGANIZER_RESULT.json').get('status')!='ready':raise ValueError('No committed ready output; cannot finalize a partial interpretation')
    catalog=read(job/'SOURCES.json');sources=catalog['sources'];cv=coverage(job,sources)
    if cv['pending']:raise ValueError('Unread required sources remain; cannot finalize')
    competition=state['spec']['competition'];tree_root=Path(state['spec']['tree_root']);checked=validate_view(job/'candidate',competition,sources)
    for name in ['ARTIFACTS.md','COVERAGE.md']:
        if not (job/'candidate'/name).is_file():raise ValueError('Missing handoff '+name)
    runtime_status=state['status'];observe_native_session(state,job)
    if state.get('native_session_record'):
        for line in Path(state['native_session_record']).open(errors='replace'):
            try:event=json.loads(line)
            except ValueError:continue
            payload=event.get('payload',{})
            if event.get('type')=='event_msg' and payload.get('type')=='token_count' and payload.get('info'):
                state['native_session_total_token_usage']=payload['info'].get('total_token_usage')
    tree_root.mkdir(parents=True,exist_ok=True);current=tree_root/'CURRENT.json'
    with (tree_root/'PUBLISH.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (read(current) if current.exists() else None)!=state['parent']:raise ValueError('Published parent changed; do not replace it')
        number=(state['parent']['revision'] if state['parent'] else 0)+1
        rev=tree_root/'revisions'/f'{number:04d}';rev.mkdir(parents=True);shutil.copytree(job/'candidate',rev/'view')
        parent=read(Path(state['parent']['path']).parent/'META.json') if state['parent'] else None
        meta={'competition':competition,'revision':number,'sources':sources,'source_versions':{**(parent['source_versions'] if parent else {}),**state['source_versions']},'job':str(job),'model':state.get('observed_model'),'usage':state['usage'],'native_session_total_token_usage':state.get('native_session_total_token_usage'),'cost_usd':None,'runtime_status_before_finalization':runtime_status,'native_exit_code':state.get('last_exit_code'),'coverage':{k:v for k,v in cv.items() if k!='reading'},'reviewed_source_ids':sorted((reviewed_ids(parent) if parent else set())|{ident for ident,item in cv['reading'].items() if item['status']=='reviewed'}),'validation':checked}
        write(rev/'META.json',meta);published={'path':str(rev/'view'),'version':competition+'-tree-'+f'{number:04d}','competition':competition,'revision':number};write(current,published)
    state['wall_seconds_scope']='Recorded subprocess completions only; use elapsed_wall_seconds for whole learning job. Prior failed collection can be absent; native token counter is authoritative.'
    state.update(status='completed',published=published,completed_at=now(),runtime_status_before_finalization=runtime_status,finalization='Validated committed Markdown output; native timeout/failure history preserved; no additional model call',elapsed_wall_seconds=time.time()-datetime.fromisoformat(state['created_at']).timestamp());write(job/'STATE.json',state)
    write(job/'HANDOFF.json',{'published':published,'runtime_status_before_finalization':runtime_status,'native_exit_code':state.get('last_exit_code'),'model':state.get('observed_model'),'native_session_total_token_usage':state.get('native_session_total_token_usage'),'validation':checked,'files':[str(p.relative_to(rev/'view')) for p in sorted((rev/'view').rglob('*.md'))]})
    return published

def run_job(mode,competition,materials,tree_root,config_path,job,parent_deadline=None,resume=False):
    job=Path(job).resolve();tree_root=Path(tree_root).resolve();materials=Path(materials).resolve()
    config={**DEFAULT_CONFIG,**read(config_path)} if config_path else dict(DEFAULT_CONFIG)
    if config.get('backend')!='codex':raise ValueError('Supported native organizer backend: codex')
    if config.get('max_cost_usd') is not None:raise ValueError('Native subscription backend does not expose a reliable dollar cap; use time/invocation budget; a dollar-capped backend is not implemented')
    catalog=read(materials)
    if catalog['competition']!=competition:raise ValueError('Materials belong to another competition')
    job.mkdir(parents=True,exist_ok=True)
    with (job/'LOCK').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state_path=job/'STATE.json';spec={'mode':mode,'competition':competition,'materials':str(materials),'tree_root':str(tree_root),'config':config}
        current=tree_root/'CURRENT.json'
        if state_path.exists():
            state=read(state_path)
            # Recover the native UUID even if the supervisor was interrupted before collecting its exit.
            if not state.get('session_id'):
                for event_path in sorted(job.glob('events-*.jsonl')):
                    for line in event_path.read_text(errors='replace').splitlines():
                        try:event=json.loads(line)
                        except ValueError:continue
                        if event.get('type')=='thread.started':state['session_id']=event.get('thread_id')
            if not state.get('usage'):
                recovered=[]
                for event_path in sorted(job.glob('events-*.jsonl')):
                    for line in event_path.read_text(errors='replace').splitlines():
                        try:event=json.loads(line)
                        except ValueError:continue
                        if event.get('type')=='turn.completed':recovered.append(event.get('usage',{}))
                if recovered:state['usage']=recovered;state['usage_recovered_from_native_events']=True
            if state['spec']!=spec:raise ValueError('Resume inputs/config changed; use a new job for a new update')
            if state['status']=='completed':return state['published']
            if state.get('pid'):
                try:os.kill(state['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Original organizer process is still running; do not resume concurrently')
            if not resume:raise ValueError('Existing organizer job requires --resume')
            # Materials used by an interrupted job are immutable; use update for changes.
            if state['source_versions']!={s['id']:version(s) for s in catalog['sources']}:raise ValueError('Source changed during this job; preserve it and register a new update')
        else:
            if resume:raise ValueError('Cannot resume a missing organizer job')
            if mode=='build' and current.exists():raise ValueError('A tree already exists; use update or a different store')
            if mode=='update' and not current.exists():raise ValueError('Update requires a published parent tree')
            parent=read(current) if current.exists() else None
            original_sources=catalog['sources']
            if parent:
                parent_meta=read(Path(parent['path']).parent/'META.json')
                old=parent_meta['source_versions']
                reviewed=reviewed_ids(parent_meta)
                required=[s for s in original_sources if s.get('required',True) and (old.get(s['id'])!=version(s) or s['id'] not in reviewed)]
                # Retain the old source registry; newly updated paths replace that source version.
                all_sources={s['id']:s for s in parent_meta['sources']};all_sources.update({s['id']:s for s in original_sources})
                sources=list(all_sources.values());pending={s['id'] for s in required}
                sources=[dict(s,required=s['id'] in pending) for s in sources]
            else:sources=original_sources
            deadline=time.time()+float(config['budget']['seconds'])
            if parent_deadline is not None:deadline=min(deadline,parent_deadline)
            state={'spec':spec,'status':'prepared','created_at':now(),'deadline_epoch':deadline,'invocations':0,'session_id':None,'usage':[],'cost_usd':None,'cost_basis':'native subscription; monetary spend unavailable','native_defaults_at_start':native_defaults(),'parent':parent,'source_versions':{s['id']:version(s) for s in original_sources}}
            write(state_path,state);write(job/'SOURCES.json',{'competition':competition,'scope':catalog.get('scope'),'historical_windows':catalog.get('historical_windows',[]),'sources':sources})
            if parent:shutil.copytree(parent['path'],job/'candidate')
            else:(job/'candidate/nodes').mkdir(parents=True)
            shutil.copytree(HERE/'skill',job/'.agents/skills/rsi-research-tree',dirs_exist_ok=True)
            (job/'AGENTS.md').write_text('本任务仅整理历史，不执行训练/评测/提交，不调用其他Agent或模型。只写本JOB目录，全部来源只读。使用本地rsi-research-tree Skill，先读JOB.md。\n')
            (job/'JOB.md').write_text(f'''# 专门整理任务\n\n模式：{mode}；比赛：{competition}。原截止：{datetime.fromtimestamp(deadline,timezone.utc).isoformat()}，不延长。\n\n读取 .agents/skills/rsi-research-tree/SKILL.md，按Skill完成本次树。当前工作目录就是此JOB，candidate/为你唯一可写的研究视图。SOURCES.json包含全部获准来源，必读源使用以下工具分段读完、理解并ack；原始大日志/其余文档是按需回查源，真实未通读范围记入COVERAGE.md。既有分场复盘可引用，不需重走已完成研究。\n\n读取命令：{sys.executable} {HERE/'source_reader.py'} --job {job} pending/read/ack；read后接source_id，可用--start与--chars；ack后接source_id --summary '具体理解及不确定性' --nodes 相关节点id。ack与实际暴露范围分别记账。\n\nbuild应覆盖所有历史窗口的问题与主要备选候选，至少能找到每个已交付窗口的真实成品入口；update只修相关分支，保留旧候选。所有source_ids对应SOURCES.json；原始代码/成品需要实际读取manifest或代码核实，不能只由历史简介猜测。最后写INDEX.md、ARTIFACTS.md、COVERAGE.md、nodes/*.md和ORGANIZER_RESULT.json（不在candidate内）。\n\n继续同一JOB时先读现有文件和pending；不要重建或替换已读材料。当前parent：{json.dumps(parent,ensure_ascii=False)}。\n''')
        sources=read(job/'SOURCES.json')['sources']
        if mode=='update' and not any(s.get('required',True) for s in sources):
            state.update(status='completed',published=state['parent'],no_new_materials=True,completed_at=now());write(state_path,state);return state['published']
        if time.time()>=state['deadline_epoch']:state['status']='budget_exhausted';write(state_path,state);raise RuntimeError('Organizer original deadline reached; partial tree preserved')
        if state['invocations']>=int(config['budget']['max_invocations']):raise RuntimeError('Organizer invocation budget exhausted')
        n=state['invocations']+1;events=job/f'events-{n:03d}.jsonl';err=job/f'stderr-{n:03d}.log'
        prompt='Use $rsi-research-tree. Read JOB.md and the existing progress; perform the requested '+mode+' using the skill. Do not train or submit. Write the actual Markdown tree and interpretation acknowledgements, not just a plan. If this is a resumed job, continue existing work.'
        state.update(status='running',invocations=n);write(state_path,state)
        start=time.time();env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        cmd=command_for(config,job,state)
        with events.open('w') as out,err.open('w') as errors:
            process=subprocess.Popen(cmd,cwd=job,stdin=subprocess.PIPE,stdout=out,stderr=errors,text=True,env=env,start_new_session=True)
            state['pid']=process.pid;write(state_path,state)
            process.stdin.write(prompt);process.stdin.close()
            def interrupt(*_):raise KeyboardInterrupt
            handlers={sig:signal.signal(sig,interrupt) for sig in (signal.SIGTERM,signal.SIGINT)}
            try:process.wait(timeout=max(0.1,state['deadline_epoch']-time.time()))
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            finally:
                for sig,handler in handlers.items():signal.signal(sig,handler)
        for line in events.read_text(errors='replace').splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('type')=='thread.started':state['session_id']=event.get('thread_id')
            if event.get('type')=='turn.completed':state['usage'].append(event.get('usage',{}))
        observe_native_session(state,job)
        state['last_exit_code']=process.returncode;state['wall_seconds']=state.get('wall_seconds',0)+time.time()-start
        cv=coverage(job,sources);write(job/'COVERAGE.json',cv)
        state['coverage']={k:v for k,v in cv.items() if k!='reading'}
        result=read(job/'ORGANIZER_RESULT.json') if (job/'ORGANIZER_RESULT.json').exists() else {}
        if process.returncode!=0 or cv['pending'] or result.get('status')!='ready':
            state['status']='budget_exhausted' if time.time()>=state['deadline_epoch'] else 'interrupted' if process.returncode else 'incomplete';write(state_path,state)
            raise RuntimeError('Organizer '+state['status']+'; resume same job within original budget; no tree promoted')
        state['status']='validating';write(state_path,state)
        return publish_job(job)

def seed_round(work,binding):
    root=work/'research'
    if (root/'INDEX.md').exists():return
    if binding:shutil.copytree(binding['path'],root)
    else:
        root.mkdir(parents=True,exist_ok=True);(root/'INDEX.md').write_text('# 本轮研究树\n\n直接研究模式；从当前问题和实际实验建立节点。\n')
    (root/'TREE.md').write_text('# 本轮研究状态\n\n从INDEX.md展开相关历史节点。新增实验、讨论、迟到结果写入本轮节点，保留来源、真实代码父项、成品、配置、分数与成本；长期冻结视图不改。\n')

def prepare_research_tree(original_task,work,resume=False,research_deadline=None):
    work=Path(work);stage=work/'.tree';stage.mkdir(parents=True,exist_ok=True);statepath=stage/'PREPARATION.json'
    if statepath.exists():
        state=read(statepath)
        if state['original_task']!=original_task:raise ValueError('Research task changed during tree preparation/resume')
        if state.get('prepared_task'):return state['prepared_task']
        if not resume:raise ValueError('Existing preparation requires resume')
    else:
        if resume:raise ValueError('Tree preparation state missing')
        state={'original_task':original_task,'started_at':now()};write(statepath,state)
    selected=original_task.get('task',{}).get('research_tree',{'mode':'direct'})
    mode=selected.get('mode','direct');task=json.loads(json.dumps(original_task));binding=None
    if mode=='reuse':
        binding=read(Path(selected['tree_dir'])/'CURRENT.json')
        if binding['competition']!=selected['competition']:raise ValueError('Wrong competition tree')
    elif mode=='build':
        deadline=research_deadline if research_deadline is not None else datetime.fromisoformat(task['deadline_at'].replace('Z','+00:00')).timestamp()
        binding=run_job('build',selected['competition'],selected['materials'],selected['tree_dir'],selected.get('organizer_config'),stage/'organizer',parent_deadline=deadline,resume=(stage/'organizer/STATE.json').exists())
    elif mode!='direct':raise ValueError('research_tree.mode must be direct/reuse/build')
    if binding:
        task.setdefault('task',{})['research_memory']={'path':binding['path'],'version':binding['version']}
    seed_round(work,binding)
    state['prepared_task']=task;state['binding']=binding;state['finished_at']=now();write(statepath,state)
    return task

def return_research(work,task):
    work=Path(work);sources=[];prefix='round-'+str(task['run_id'])+'-'
    frozen=work/'.engine/frozen/memory'
    for p in sorted((work/'research').rglob('*.md')):
        relative=p.relative_to(work/'research');original=frozen/relative
        # Already frozen historical pages are not new evidence in this research round.
        if original.is_file() and original.read_bytes()==p.read_bytes():continue
        sources.append({'id':prefix+str(relative).replace('/','-'),'path':str(p.resolve()),'kind':'research_return','required':True})
    for name in ['EXPERIMENTS.jsonl','.engine/solver-result.json']:
        p=work/name
        if p.is_file():sources.append({'id':prefix+p.name,'path':str(p.resolve()),'kind':'research_result','required':True})
    competition=task.get('task',{}).get('research_tree',{}).get('competition') or task.get('task',{}).get('competition')
    if not competition:
        match=re.search(r'/competitions/([^/?#]+)',task.get('kaggle_url',''))
        competition=match[1] if match else 'unspecified'
    write(work/'.tree/RETURN_MATERIALS.json',{'competition':competition,'scope':'This research round; update with the same organizer skill after release','sources':sources})

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('catalog');p.add_argument('--competition',required=True);p.add_argument('--output',required=True,type=Path);p.add_argument('--all-originals',action='store_true')
    p=sub.add_parser('finalize');p.add_argument('--job',required=True,type=Path)
    for mode in ['build','update']:
        p=sub.add_parser(mode);p.add_argument('--competition',required=True);p.add_argument('--materials',required=True,type=Path);p.add_argument('--tree-dir',required=True,type=Path);p.add_argument('--config',type=Path);p.add_argument('--job',required=True,type=Path);p.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    try:
        if args.action=='finalize':print(json.dumps(publish_job(args.job),ensure_ascii=False))
        elif args.action=='catalog':r=history_catalog(args.competition,args.output.resolve(),args.all_originals);print(json.dumps({'sources':len(r['sources']),'required':sum(s.get('required',True) for s in r['sources']),'windows':r['historical_windows']}))
        else:print(json.dumps(run_job(args.action,args.competition,args.materials,args.tree_dir,args.config,args.job,resume=args.resume),ensure_ascii=False))
    except (ValueError,RuntimeError,OSError) as exc:print(str(exc),file=sys.stderr);return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
