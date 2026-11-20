"""Workspace request bridge, live control and frozen delivery for3LC."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

from rsi_ml.io import load, save
from rsi_ml.baseline_requests import _begin, policy
from rsi_ml.threelc_job import ROOT, SETUP, identifier, completed_receipt, owned_url


def release_folder_allocation(folder, rc=1):
    meta = Path(folder) / 'ALLOCATION.json'
    if not meta.is_file():
        return None
    alloc = load(meta)
    job_id = alloc.get('job_id')
    if not job_id:
        return None
    sched_dir = str(ROOT / 'control/kaggle19-baseline-20261024')
    if sched_dir not in sys.path:
        sys.path.insert(0, sched_dir)
    import gpu_sched
    host = alloc.get('host', 'gpu16')
    return gpu_sched.release(job_id, ended={'kind': 'local' if host == 'gpu16' else host, 'rc': rc})


def stop_remote_unit(folder):
    meta = Path(folder) / 'REMOTE_UNIT.json'
    if not meta.is_file():
        return
    remote = load(meta)
    ssh_host = remote.get('ssh_host')
    remote_unit = remote.get('unit')
    if not ssh_host or not remote_unit:
        return
    uid_env = (
        'XDG_RUNTIME_DIR=/run/user/$(id -u) '
        'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus'
    )
    subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', ssh_host,
         f'{uid_env} systemctl --user stop {shlex.quote(remote_unit)}'],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


def unit_state(unit):
    try:
        result=subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','--value'],capture_output=True,text=True,timeout=15)
    except (OSError,subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode==0 else None


def own_job(workspace,support,receipt):
    folder=Path(receipt['job_folder']).resolve()
    if not folder.is_relative_to(Path(support['threelc']['job_root']).resolve()):raise ValueError('3LC job is outside this study')
    intent=load(folder/'INTENT.json')
    if intent['workspace']!=str(Path(workspace).resolve()) or intent['unit']!=receipt['unit']:
        raise ValueError('3LC job ownership mismatch')
    return folder


def reconcile(workspace,support,request_id):
    record=Path(workspace)/'control/support-receipts/threelc'/(identifier(request_id)+'.json')
    receipt=load(record)
    if receipt.get('status')=='completed' or not receipt.get('job_folder'):return None
    folder=own_job(workspace,support,receipt)
    if (folder/'RESULT.json').exists():
        result=load(folder/'RESULT.json');receipt.update(status=result['status'],result=result,ended_epoch=result['ended_epoch'] if 'ended_epoch' in result else time.time())
    elif (folder/'STOP_REQUEST.json').exists() and unit_state(receipt['unit']) in ('inactive','failed'):
        receipt.update(status='stopped',ended_epoch=time.time())
    else:return None
    save(record,receipt);save(Path(workspace)/'THREELC_RESPONSE.json',receipt)
    save(Path(workspace)/'artifacts/3lc'/request_id/'result.json',receipt)
    return receipt


def stop_running(workspace):
    """Operator shutdown at freeze/deadline; does not renew expired actor access."""
    workspace=Path(workspace);support=load(workspace/'control/BASELINE_SUPPORT.json')
    request=workspace/'THREELC_REQUEST.json'
    if not request.exists() or not support.get('threelc'):return None
    request_id=identifier(load(request)['id'])
    record=workspace/'control/support-receipts/threelc'/(request_id+'.json')
    if not record.exists():return None
    receipt=load(record)
    if not receipt.get('unit') or receipt.get('status')=='completed':return None
    folder=own_job(workspace,support,receipt)
    state=unit_state(receipt['unit'])
    if state is None or state in ('active','activating','deactivating'):
        save(folder/'STOP_REQUEST.json',{'requested_epoch':time.time(),'reason':'research_frozen_or_original_deadline'})
        subprocess.run(['systemctl','--user','stop',receipt['unit']],check=True,timeout=30)
        stop_remote_unit(folder)
    elif (folder/'REMOTE_UNIT.json').is_file():
        stop_remote_unit(folder)
    release_folder_allocation(folder)
    return reconcile(workspace,support,request_id)


def run_child(workspace, request, binding, folder, deadline, receipt_path=None, response_path=None):
    folder = Path(folder);folder.mkdir(parents=True, exist_ok=False)
    unit = 'rsi-3lc-' + uuid.uuid4().hex[:16] + '.service'
    save(folder / 'REQUEST.json', request);save(folder / 'BINDING.json', binding)
    intent = {'unit': unit, 'folder': str(folder), 'workspace': str(Path(workspace).resolve()),
              'request_id': request['id'], 'deadline_epoch': deadline, 'started_epoch': time.time()}
    save(folder / 'INTENT.json', intent)
    if receipt_path:
        receipt=load(receipt_path);receipt.update(unit=unit, job_folder=str(folder))
        save(receipt_path,receipt);save(response_path,receipt)
    args=['systemd-run','--user','--unit='+unit,'--property=Restart=no',
          '--property=RuntimeMaxSec='+str(max(1,int(deadline-time.time()))),
          '--property=MemoryMax=48G','--property=CPUQuota=800%',
          '--property=WorkingDirectory='+str(ROOT),
          '--property=StandardOutput=append:'+str(folder/'stdout.log'),
          '--property=StandardError=append:'+str(folder/'stderr.log'),
          '--setenv=PYTHONPATH='+str(ROOT/'src')]
    for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
        args+=['--setenv='+name+'='+os.environ.get(name,'http://127.0.0.1:17891')]
    no_proxy=os.environ.get('NO_PROXY') or os.environ.get('no_proxy') or '127.0.0.1,localhost,worker,172.28.4.52'
    for part in ('127.0.0.1','localhost','worker','172.28.4.52'):
        if part not in no_proxy.split(','):
            no_proxy=no_proxy+','+part
    for name in ('NO_PROXY','no_proxy'):
        args+=['--setenv='+name+'='+no_proxy]
    for name,value in sorted(os.environ.items()):
        if name.startswith(('RSI_','GPU_SCHED_')) or name in ('TZ','PATH','KAGGLE_CONFIG_DIR'):
            args+=['--setenv='+name+'='+value]
    args += [str(SETUP/'.venv/bin/python'),'-m','rsi_ml.threelc_job','--workspace',str(workspace),
             '--request',str(folder/'REQUEST.json'),'--binding',str(folder/'BINDING.json'),
             '--folder',str(folder),'--deadline',str(deadline),'--unit',unit]
    launched=subprocess.run(args,capture_output=True,text=True,timeout=30)
    save(folder/'START_CALL.json',{'returncode':launched.returncode,'ended_epoch':time.time()})
    if launched.returncode:
        raise RuntimeError('3LC child start failed; retained intent and call receipt')
    while time.time()<deadline+10:
        state=unit_state(unit)
        if state in ('inactive','failed'):break
        time.sleep(2)
    else:
        subprocess.run(['systemctl','--user','stop',unit],check=True,timeout=30)
        stop_remote_unit(folder)
    result=folder/'RESULT.json'
    if not result.exists():
        release_folder_allocation(folder)
        if (folder/'STOP_REQUEST.json').exists():return {'status':'stopped','result':{'unit':unit,'stopped':True}}
        raise RuntimeError('3LC child exited without a completed result; inspect its retained logs')
    value=load(result)
    return {'status':value['status'],'result':value}


def process_3lc(workspace):
    workspace=Path(workspace);support=policy(workspace)
    if not support.get('threelc'):return None
    pending=_begin(workspace,'THREELC')
    if pending is None:
        request=workspace/'THREELC_REQUEST.json'
        return reconcile(workspace,support,load(request)['id']) if request.exists() else None
    request,record,response,receipt=pending
    try:
        identifier(request['id'])
        if request.get('operation') not in ('import','train','predict'):raise ValueError('3LC supports import/train/predict only')
        seconds=float(request.get('seconds',support['deadline_epoch']-time.time()))
        if seconds<=0:raise ValueError('Operation seconds must be positive')
        binding={'gpu_host':support.get('gpu_host','gpu16'),**support['threelc'],'gpu_mib':support['gpu_mib']}
        folder=Path(binding['job_root'])/request['id']
        result=run_child(workspace,request,binding,folder,min(support['deadline_epoch'],time.time()+seconds),record,response)
        receipt=load(record);receipt.update(result)
    except Exception as error:
        receipt=load(record)
        receipt.update(status='failed',error_type=type(error).__name__,error=str(error)[:1000])
        if receipt.get('job_folder') and not (Path(receipt['job_folder'])/'START_CALL.json').exists():
            receipt['status']='start_receipt_unknown'
    receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
    export=workspace/'artifacts/3lc'/request['id']/'result.json';save(export,receipt)
    return receipt


def process_3lc_control(workspace):
    workspace=Path(workspace);support=policy(workspace)
    if 'threelc' not in support:return None
    pending=_begin(workspace,'THREELC_CONTROL')
    if pending is None:return None
    request,record,response,receipt=pending
    try:
        target=identifier(request['request_id'])
        operation=request.get('operation','status')
        job=load(workspace/'control/support-receipts/threelc'/ (target+'.json'))
        folder=Path(job['job_folder']).resolve()
        if not folder.is_relative_to(Path(support['threelc']['job_root']).resolve()):raise ValueError('Control target is outside this study')
        intent=load(folder/'INTENT.json')
        if intent['workspace']!=str(workspace.resolve()) or intent['unit']!=job['unit']:raise ValueError('Control ownership mismatch')
        if operation=='stop':
            save(folder/'STOP_REQUEST.json',{'requested_epoch':time.time(),'control_id':request['id']})
            subprocess.run(['systemctl','--user','stop',job['unit']],check=True,timeout=30)
            stop_remote_unit(folder)
            release_folder_allocation(folder)
        elif operation!='status':raise ValueError('Control operation must be status or stop')
        logs={}
        for name in ('stdout.log','stderr.log','remote-stdout.log','remote-stderr.log','events.jsonl'):
            path=folder/name
            if path.exists():
                with path.open('rb') as stream:
                    stream.seek(max(0,path.stat().st_size-12000));logs[name]=stream.read().decode(errors='replace')
        receipt.update(status='completed',target=target,job=job,logs=logs)
    except Exception as error:
        receipt.update(status='failed',error_type=type(error).__name__,error=str(error)[:1000])
    receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
    return receipt


def deliver(spec, folder, final, clock, status):
    workspace=Path(spec['workspace']);folder=Path(folder)
    support=load(workspace/'control/BASELINE_SUPPORT.json')
    train_id=identifier(final['threelc_train_request_id'])
    trained=completed_receipt(workspace,train_id,'train')
    owned_url(trained['run_url'],support['threelc'],'runs')
    checks=trained.get('provenance') or []
    if len(checks)!=4 or not all(c['ok'] for c in checks):raise ValueError('Frozen3LC selection lacks official verified provenance')
    path=folder/'DELIVERY.json'
    if path.exists():return Path(load(path)['csv'])
    if time.time()>=clock['delivery_deadline_epoch']:raise TimeoutError('Original3LC delivery window exhausted')
    status('frozen_3lc_prediction')
    data_id=final.get('threelc_data_request_id','original')
    completed_receipt(workspace,data_id,'import')
    request={'id':'delivery-final','operation':'predict','train_id':train_id,'data_id':data_id,'conf':float(final.get('confidence',.25)),'mib':int(final.get('replay_gpu_mib',12288))}
    job=folder/'3lc-frozen-prediction'
    # A durable existing intent is reconciled/read, never blindly dispatched again.
    if job.exists():
        if not (job/'RESULT.json').exists():raise RuntimeError('Frozen3LC inference has an unresolved existing intent')
        result={'status':load(job/'RESULT.json')['status'],'result':load(job/'RESULT.json')}
    else:
        result=run_child(workspace,request,{**support['threelc'],'gpu_mib':spec['gpu_mib']},job,clock['delivery_deadline_epoch'])
    if result['status']!='completed':raise RuntimeError('Frozen3LC prediction failed')
    value=result['result'];csv=workspace/value['workspace_csv']
    save(path,{'csv':str(csv),'candidate':final['candidate'],'verified_train_request_id':train_id,
               'provenance':checks,'validation':value['checks'],'replay':str(job/'RESULT.json')})
    return csv
