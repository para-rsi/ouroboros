"""Current DS + DeepSeek Harness adapter for kaggle-auto's engine protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from rsi_agent import bridge as common
from rsi_agent.artifacts import RunArtifacts
from rsi_skills import catalog, fingerprint, load_config, open_snapshot

DSH_VERSION='0.2.1-rc.5'
STRATEGY='rsi-agent-dsh-p0071-u004-v1'
HERE=Path(__file__).resolve().parent


def implementation_identity():
    return common.framework_identity(adapter={name:common.digest(HERE/name) for name in
        ('bridge.py','artifacts.py','dsh_bridge.py','dsh_prompt.md','tools.py')})


def strategy_version(skills,framework,command,version):
    fixed=json.dumps([skills,framework,command,version],sort_keys=True)
    return STRATEGY+'-'+hashlib.sha256(fixed.encode()).hexdigest()[:12]


def native_environment(task,work):
    env=common.native_environment(task,work)
    for key in list(env):
        if key.startswith(('ANTHROPIC_','CLAUDE_')):env.pop(key)
    home=work/'.engine/home';state=work/'.engine/dsh-home'
    state.mkdir(exist_ok=True)
    env.update(DSH_HOME=str(state),DSH_AGENTS_HOME=str(state/'agents'),
               DSH_TELEMETRY_DISABLED='1',DSH_TELEMETRY_MODE='DISABLED')
    return env


def write_profile_patch(path,task,work):
    options=dict(task.get('task',{}).get('dsh_model_options',{}))
    if set(options)-{'maxTokens','reasoningEffort','defaultContextWindow'}:
        raise ValueError('Unsupported model option; provider and credential route are task-bound')
    config={'apiKeyEnv':'KAGGLE_AUTO_API_KEY','baseURL':task['model']['base_url'],**options}
    patches=[{'id':'agent-default-model','config':{'provider':'deepseek-official','model':task['model']['name']}},
             {'id':'llm-deepseek','config':config}]
    servers=task.get('task',{}).get('mcp_servers',[])
    for server in servers:
        server=dict(server)
        if set(server)-{'serverName','transport','command','args','cwd','url','toolCallTimeoutMs'}:
            raise ValueError('Use credential-free MCP connection metadata')
        name=server['serverName']
        if server.get('transport')=='stdio':server.setdefault('cwd',str(work))
        server['failOnStartupError']=True
        patches.append({'insert':[{'id':'rsi-mcp-'+name,'name':'@deepseek-ai/dsh-mcp-client','config':server}]})
    common.write_json(path,patches)  # JSON is a valid YAML patch list; no secrets are embedded.


class DshEvents(common.NativeEvents):
    def __init__(self,pipe,log,artifacts,checkpoint,checkpoint_path):
        super().__init__(pipe,log,artifacts)
        self.checkpoint,self.checkpoint_path=checkpoint,checkpoint_path
        self.final=False;self.turn_reason=None
    def consume(self,line):
        super().consume(line)
        try:event=json.loads(line)
        except ValueError:return
        kind=event.get('type')
        if kind=='session':
            sid=event.get('sessionId')
            if not isinstance(sid,str) or not sid:raise ValueError('DSH did not provide a session identity')
            previous=self.checkpoint.get('session_id')
            if previous and sid!=previous:raise ValueError('DSH changed the original session')
            self.checkpoint['session_id']=sid
            common.write_json(self.checkpoint_path,self.checkpoint)
        elif kind=='final':self.final=True
        elif kind=='status' and event.get('phase')=='turn_end':
            reason=event.get('reason')
            self.turn_reason=reason.get('kind') if isinstance(reason,dict) else reason
        elif kind=='status' and event.get('phase')=='step_end':
            usage=event.get('usage') or {};public={}
            for source,target in (('inputTokens','input_tokens'),('outputTokens','output_tokens')):
                if type(usage.get(source)) is int and usage[source]>=0:public[target]=usage[source]
            if public:print(json.dumps({'type':'result','usage':public}),flush=True)
        elif kind=='error' and event.get('code') in ('insufficient_quota','budget_exhausted'):
            self.quota=True
            print(json.dumps({'type':'result','error':{'code':'budget_exhausted'}}),flush=True)


def run(task_path,result_path,work,command,expected_version,skills_id,framework_id,skills_config):
    work=Path(work).resolve();result_path=Path(result_path).resolve();engine=work/'.engine';engine.mkdir(exist_ok=True)
    with (engine/'lock').open('w') as lock:
        import fcntl
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 1
        return run_locked(task_path,result_path,work,command,expected_version,skills_id,framework_id,skills_config)


def run_locked(task_path,result_path,work,command,expected_version,skills_id,framework_id,skills_config):
    engine=work/'.engine';best=None;artifacts=None;process=None;events=None;stopped=False
    def publish(status,error=None):
        value={'engine_protocol_version':1,'status':status}
        if best is not None:value['candidate']=best
        if error:value['error']={'code':error}
        common.write_json(result_path,value)
        if artifacts:artifacts.refresh(status,best)
    def stop(*_):
        nonlocal stopped
        stopped=True
    handlers={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        task=common.read_json(task_path)
        if task.get('engine_protocol_version')!=1 or task['model']['protocol']!='anthropic-messages':
            raise ValueError('DSH current DeepSeek route requires Messages protocol')
        version=strategy_version(skills_id,framework_id,command,expected_version)
        if task['strategy_version']!=version:raise ValueError('Frozen strategy changed')
        instant=datetime.fromisoformat(task['deadline_at'].replace('Z','+00:00'))
        if instant.utcoffset() is None or instant.utcoffset().total_seconds()!=0:raise ValueError('UTC deadline required')
        deadline=instant.timestamp();path=engine/'checkpoint.json';resume=os.environ.get('KAGGLE_AUTO_RESUME')=='1'
        implementation=implementation_identity()
        if framework_id and implementation!=framework_id:raise ValueError('Implementation changed')
        if resume:
            checkpoint=common.read_json(path)
            if checkpoint['task_identity']!=common.identity(task) or checkpoint['implementation']!=implementation:
                raise ValueError('Resume identity changed')
            if checkpoint['native_command']!=command or checkpoint['dsh_version']!=expected_version:raise ValueError('Harness changed')
            for name,sha in checkpoint['files'].items():
                if common.digest(engine/'frozen'/name)!=sha:raise ValueError('Frozen inputs changed')
            if result_path.exists():
                prior=common.read_json(result_path);best=prior.get('candidate')
                if best:best=common.checked_candidate(best,work)
                if prior.get('status')=='completed':return 0
            pid=checkpoint.get('native_pid')
            if pid and common.process_identity(pid)==checkpoint.get('native_identity'):raise ValueError('Original process is active')
            if checkpoint.get('launched') and not checkpoint.get('session_id'):raise ValueError('Ambiguous native startup; do not create another session')
        else:
            if path.exists():raise ValueError('Existing task requires resume')
            if time.time()>=deadline:raise TimeoutError('Original deadline expired')
            config=load_config(skills_config)
            manifest=common.freeze(engine/'frozen',config)
            memory=task.get('task',{}).get('research_memory')
            memory_id='m000'
            if memory:
                source=Path(memory['path']).resolve();memory_id=memory['version']
                if not (source/'INDEX.md').is_file():raise ValueError('Explicit memory view requires INDEX.md')
                target=engine/'frozen/memory';shutil.rmtree(target);target.mkdir()
                manifest={k:v for k,v in manifest.items() if not k.startswith('memory/')}
                for p in source.rglob('*'):
                    if p.is_symlink():raise ValueError('Memory view must contain regular Markdown files')
                    if p.is_file():
                        if p.suffix!='.md':raise ValueError('Pass a researcher memory view, not history/model artifacts')
                        q=target/p.relative_to(source);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
                        manifest[str(q.relative_to(engine/'frozen'))]=common.digest(q)
            checkpoint={'task_identity':common.identity(task),'implementation':implementation,'files':manifest,
                        'native_command':command,'dsh_version':expected_version,'session_id':None,'launched':False,
                        'versions':{'skill':'0.6.1-candidate','P':'p007.1-candidate','U':'u004-candidate','M':memory_id,'harness':'dsh','harness_version':expected_version}}
            common.write_json(engine/'task.json',task);common.write_json(path,checkpoint)
        if time.time()>=deadline:raise TimeoutError('Original deadline expired')
        env=native_environment(task,work)
        check=subprocess.run([*command,'--version'],env=env,cwd=work,capture_output=True,text=True,timeout=min(15,max(.1,deadline-time.time())))
        if check.returncode or check.stdout.strip()!=expected_version:raise ValueError('Installed DSH version does not match registered version')
        snapshot=open_snapshot(engine/'frozen/library')
        if skills_id and snapshot.identity!=skills_id:raise ValueError('Shared skill dependency changed')
        artifacts=RunArtifacts(work,task,checkpoint['versions'],native_log='.engine/dsh.jsonl')
        profile=engine/'dsh-profile.patch.yml';write_profile_patch(profile,task,work)
        prompt=(HERE/'dsh_prompt.md').read_text()+'\n任务合同：.engine/task.json。\n'
        prompt+=snapshot.discover(events=engine/'skill-events.jsonl',scope='agent',relative_to=work)
        argv=[*command,'--profile','headless','--patch',str(profile),'--json']
        if checkpoint.get('session_id'):argv+=['--session-id',checkpoint['session_id']]
        argv+=['-'];checkpoint['launched']=True;common.write_json(path,checkpoint);publish('running')
        with (engine/'dsh.jsonl').open('a') as log:
            process=subprocess.Popen(argv,cwd=work,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            checkpoint.update(native_pid=process.pid,native_identity=common.process_identity(process.pid));common.write_json(path,checkpoint)
            events=DshEvents(process.stdout,log,artifacts,checkpoint,path)
            process.stdin.write(prompt.encode());process.stdin.close()
            last=None
            while True:
                if stopped:return 130
                if time.time()>=deadline:publish('failed','DEADLINE_REACHED');return 1
                exited=process.poll() is not None;events.poll(final=exited);artifacts.refresh()
                if events.quota:publish('budget_exhausted');return 0
                state_path=engine/'solver-result.json'
                try:raw=state_path.read_bytes();state=json.loads(raw)
                except (FileNotFoundError,ValueError):raw=None;state={}
                if raw!=last or exited:
                    if state.get('candidate') is not None:
                        best=common.checked_candidate(state['candidate'],work)
                        if time.time()>=deadline or stopped:return 130 if stopped else 1
                        publish('running')
                    last=raw
                if exited:
                    if process.returncode==0 and events.final and events.turn_reason=='completed' and checkpoint.get('session_id') and state.get('status')=='completed' and best is not None:
                        publish('completed');return 0
                    publish('failed','DSH_NATIVE_FAILED');return 1
                time.sleep(.2)
    except Exception:
        publish('failed','DSH_BRIDGE_FAILED');return 1
    finally:
        if process is not None:common.stop_tree(process)
        if events:events.close()
        if artifacts:
            if artifacts.status=='running':artifacts.refresh('interrupted',best)
            artifacts.event('engine.stopped',{'status':artifacts.status})
        for s,h in handlers.items():signal.signal(s,h)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-engine-config',type=Path)
    parser.add_argument('--dsh-command',default='["dsh"]',help='Native argv JSON, e.g. ["node","/installed/dsh/lib/bin.js"]')
    parser.add_argument('--dsh-version',default=DSH_VERSION)
    parser.add_argument('--skills-config',type=Path,default=common.DEFAULT_SKILLS_CONFIG)
    parser.add_argument('--skills-fingerprint');parser.add_argument('--framework-fingerprint')
    for k in ('task','result','workspace'):parser.add_argument('--'+k,type=Path,default=os.environ.get('KAGGLE_AUTO_'+k.upper()))
    args=parser.parse_args();command=json.loads(args.dsh_command)
    if not isinstance(command,list) or not command or not all(isinstance(x,str) and x for x in command):parser.error('--dsh-command must be a nonempty argv list')
    if args.write_engine_config:
        config=load_config(args.skills_config);sid=fingerprint(catalog(source=config['library_path']));fid=implementation_identity()
        common.write_json(args.write_engine_config,{'name':'rsi-agent','strategy_version':strategy_version(sid,fid,command,args.dsh_version),
            'command':[sys.executable,'-I','-m','rsi_agent.dsh_bridge','--dsh-command',json.dumps(command),'--dsh-version',args.dsh_version,
                       '--skills-config',str(args.skills_config.resolve()),'--skills-fingerprint',sid,'--framework-fingerprint',fid],
            'protocols':['anthropic-messages']});return 0
    if not all((args.task,args.result,args.workspace)):parser.error('Supply task/result/workspace')
    return run(args.task,args.result,args.workspace,command,args.dsh_version,args.skills_fingerprint,args.framework_fingerprint,args.skills_config)

if __name__=='__main__':raise SystemExit(main())
