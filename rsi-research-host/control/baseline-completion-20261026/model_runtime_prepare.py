"""Bounded engineering acceptance; start an approved task only after its real model works."""
from pathlib import Path
import json,sys,time,os,subprocess,shutil,uuid,fcntl
ROOT=Path(__file__).resolve().parents[2];C=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(C),str(ROOT/'control/kaggle19-baseline-20261024')]
from rsi_ml.io import load,save
from stage_files import stage,linktree
from admit_and_launch import launch
import gpu_sched
STORE=Path(os.environ.get('RSI_WORKSPACE_STORE', str(ROOT / 'var')))
MODELS={'arc3':'Qwen3.8-27B-AWQ-INT4','gemma':'google__gemma-4-31B-it-qat-w4a16-ct','misconception':'Qwen__Qwen3.5-9B'}
LIMIT=load(C/'MODEL_PREPARATION_CLOCK.json')['deadline_epoch'] if (C/'MODEL_PREPARATION_CLOCK.json').exists() else 0

def status(task,phase,**fields):save(C/'prep-status'/f'{task}-model.json',{'task':task,'phase':phase,'updated_epoch':time.time(),**fields})

def software_ready():
    rt=STORE/'public-models/runtime313';py=rt/'python/bin/python3.13'
    if not py.exists() or not (rt/'site-packages/torch/version.py').exists():return False
    env={**os.environ,'PYTHONHOME':str(rt/'python'),'PYTHONNOUSERSITE':'1','PYTHONPATH':str(rt/'site-packages')+':'+str(rt/'site-packages/nvidia_cutlass_dsl/python_packages'),'LD_LIBRARY_PATH':str(rt/'python/lib')}
    p=subprocess.run([str(py),'-c','import torch,torchvision,compressed_tensors,accelerate; from transformers import AutoModelForImageTextToText,AutoProcessor; assert torch.__version__.startswith("2.11")'],env=env,capture_output=True,timeout=60)
    save(C/'MODEL_SOFTWARE_STATUS.json',{'ready':p.returncode==0,'source':'read-only copy of existing Python3.13/Torch2.11cu130 software, GPU52 only','checked_epoch':time.time(),'error_tail':p.stderr.decode(errors='replace')[-1000:] if p.returncode else None})
    return p.returncode==0


def model_wrapper(unused=None):
    return """#!/bin/bash
set -e
export PYTHONHOME="$PWD/data/runtime313/python"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/data/runtime313/site-packages:$PWD/data/runtime313/site-packages/nvidia_cutlass_dsl/python_packages:$PWD/artifacts/game-deps${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PYTHONHOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$PWD/artifacts/tmp"
_rsi_tmp_alias="/tmp/rsi-${PWD##*/}"
ln -sfn "$PWD/artifacts/tmp" "$_rsi_tmp_alias"
export TMPDIR="$_rsi_tmp_alias"
exec "$PYTHONHOME/bin/python3.13" "$@"
"""


def probe(task,model):
    ws=STORE/'workspaces'/('model-probe-'+task);ws.mkdir(exist_ok=True);(ws/'artifacts').mkdir(exist_ok=True)
    if not (ws/'data').exists():(ws/'data').symlink_to(STORE/'public-models',target_is_directory=True)
    (ws/'artifacts/model-python').write_text(model_wrapper())
    code='''from pathlib import Path
import json,sys,torch
from PIL import Image
from transformers import AutoModelForImageTextToText,AutoProcessor
path=Path('data')/sys.argv[1]
processor=AutoProcessor.from_pretrained(path,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map={'':0})
messages=[{'role':'user','content':[{'type':'image','image':Image.new('RGB',(64,64),(0,180,0))},{'type':'text','text':'What color is this square? Reply briefly.'}]}]
inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
with torch.no_grad():output=model.generate(**inputs,max_new_tokens=16,do_sample=False)
assert output.shape[1]>inputs['input_ids'].shape[1]
result={'passed':True,'model':str(path),'torch':torch.__version__,'generated_tokens':int(output.shape[1]-inputs['input_ids'].shape[1]),'scope':'real target-model image+text generation; no competition-quality claim'}
Path('artifacts/result.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
'''
    (ws/'artifacts/probe.py').write_text(code)
    job='prep-'+task[:5]+'-'+uuid.uuid4().hex[:8]
    r=gpu_sched.route(job,32768 if task=='misconception' else 73728,['bash','artifacts/model-python','artifacts/probe.py',model],deadline_epoch=min(LIMIT,time.time()+900),workspace=ws,data_view=str(ws/'data'),host='gpu52',push_paths=['artifacts/model-python','artifacts/probe.py'],outputs=['artifacts/result.json'])
    passed=r.get('local',{}).get('rc')==0 or (r.get('turn') or {}).get('completed') is True
    content=load(ws/'artifacts/result.json') if (ws/'artifacts/result.json').exists() else None
    passed=bool(passed and content and content.get('passed'))
    record={'passed':passed,'result':r,'model_result':content,'job_id':job,'native_agent_calls':0,'target_model_inference_calls':1 if content else None,'checked_epoch':time.time()}
    save(C/'model-admission/attempts'/f'{job}.json',record)
    save(C/'model-admission'/f'{task}.json',record)
    return passed,r.get('error')=='allocation'

def activate(task,model):
    if (C/'jobs'/task/'CLOCK.json').exists():
        status(task,'research_already_started');return True
    ws=stage(task)
    if task=='misconception':
        image_result=load(C/'MISCONCEPTION_IMAGE_RESULT.json')
        if not image_result.get('passed'):return False
        fresh=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data'))) / 'misconception-detection-in-k-12-student-math-workings/prepared-20261027/competition_data'
        # stage() previously contained only old public inputs; new first-round data
        # is an explicit fresh directory, leaving that preparation separate.
        current=ws/'data';current.rename(ws/'data-initial-preparation');current.mkdir();linktree(fresh,current)
    linktree(STORE/'public-models/runtime313',ws/'data/runtime313')
    linktree(STORE/'public-models'/model,ws/'data/public-models/active_model')
    (ws/'artifacts/model-python').write_text(model_wrapper())
    if task=='arc3':
        source=ROOT/'runs/arc3-26-base-r1/artifacts/venv312/lib/python3.12/site-packages'
        if not (ws/'artifacts/game-deps').exists():subprocess.run(['cp','-a','--reflink=auto',str(source),str(ws/'artifacts/game-deps')],check=True)
        (ws/'artifacts/model-python').write_text(model_wrapper())
        cpu=(ws/'artifacts/python').read_text().replace('export PYTHONPATH=', 'export PYTHONPATH="$PWD/artifacts/game-deps"\nexport PYTHONPATH=',1)
        (ws/'artifacts/python').write_text(cpu)
        sys.path.insert(0,str(ROOT/'control/housing-v3-ds41-20261023'))
        import ds41_runtime as runtime
        binding=load(ws/'control/SKILL_BINDING.json')
        code="from arc_agi import Arcade,OperationMode; a=Arcade(operation_mode=OperationMode.OFFLINE,environments_dir='data/environment_files',recordings_dir='artifacts/engineering-recordings'); rows=a.get_environments(); assert rows; e=a.make(rows[0].game_id); assert e.reset() is not None; import json;print(json.dumps({'type':'result','is_error':False,'offline_environment_reset':True}))"
        checked=runtime.run_turn(ws,C/'arc3-environment-admission','Official offline environment acceptance; no research model call',binding['native_session_id'],False,time.time()+120,readonly_extra=[str(ws/'artifacts/deps')],command_override=['bash','artifacts/python','-c',code])
        save(C/'ARC3_ENVIRONMENT_ADMISSION.json',checked)
        if not checked['completed']:raise RuntimeError('Actual offline ARC3 environment failed')
    with (C/'COHORT.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        specs=load(C/'WORKSPACES.json')
        for spec in specs:
            if spec['task']==task:
                spec.update(publication='notebook' if task=='arc3' else 'file',output_filename='submission.parquet' if task=='arc3' else 'submission.zip' if task=='gemma' else 'submission.csv',gpu_host='gpu52',gpu_push_paths=['artifacts/model-python']+(['artifacts/game-deps'] if task=='arc3' else []),notebook_seconds=32400)
                save(ws/'control/JOB.json',{k:v for k,v in spec.items() if not k.startswith('prior_')})
        temporary=C/'WORKSPACES.staging.json';save(temporary,specs);temporary.replace(C/'WORKSPACES.json')
    (ws/'control/TASK.md').write_text((C/('TASK_'+task.upper()+'.md')).read_text())
    save(C/'admission'/f'{task}.json',{'task':task,'workspace':str(ws),'status':'passed','checked_epoch':time.time(),'actual_model_acceptance':str(C/'model-admission'/f'{task}.json'),'quality_claim':False})
    launch(task);status(task,'research_launched',workspace=str(ws));return True

if __name__=='__main__':
    pending={t:m for t,m in MODELS.items() if not (C/'jobs'/t/'CLOCK.json').exists()}
    accepted={t for t,m in pending.items() if (C/'model-admission'/f'{t}.json').exists() and load(C/'model-admission'/f'{t}.json').get('passed') and (load(C/'model-admission'/f'{t}.json').get('model_result') or {}).get('model')=='data/'+m}
    for t in pending:status(t,'waiting_preparation',original_engineering_deadline=LIMIT)
    while pending and time.time()<LIMIT:
        if not software_ready():
            for t in pending:status(t,'waiting_isolated_model_software')
            time.sleep(30);continue
        for task,model in list(pending.items()):
            source=STORE/'public-models'/model/'SOURCE.json'
            if not source.exists():
                source_status=C/('MODEL_'+('Qwen3.5-9B' if task=='misconception' else 'gemma-4-31B-it-qat-w4a16-ct')+'.json')
                if task!='arc3' and source_status.exists() and load(source_status).get('stage')=='failed':
                    status(task,'weight_download_failed',evidence=str(source_status));pending.pop(task);continue
                status(task,'waiting_public_weights',model=model);continue
            if task not in accepted:
                status(task,'actual_model_acceptance',model=model)
                try:passed,queued=probe(task,model)
                except Exception as error:status(task,'acceptance_failed',error_type=type(error).__name__);pending.pop(task);continue
                if queued:status(task,'waiting_gpu_allocation');continue
                if not passed:status(task,'acceptance_failed',evidence=str(C/'model-admission'/f'{task}.json'));pending.pop(task);continue
                accepted.add(task)
            if task=='misconception' and (not (C/'MISCONCEPTION_IMAGE_RESULT.json').exists() or not load(C/'MISCONCEPTION_IMAGE_RESULT.json').get('passed')):
                status(task,'model_ready_waiting_images');continue
            try:activate(task,model)
            except Exception as error:status(task,'activation_failed',error_type=type(error).__name__)
            pending.pop(task)
        if pending:time.sleep(30)
    for t in pending:status(t,'engineering_window_ended_without_launch')
