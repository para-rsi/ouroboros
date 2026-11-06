"""Publish one frozen private Notebook and reconcile its exact official result."""
from pathlib import Path
import os,re,shutil,time
from rsi_ml.io import load,save
from rsi_ml.baseline_sources import host_kaggle_api
from publication_support import authenticate, wait_for_pair


def _optional(path):
    try:
        return load(path)
    except FileNotFoundError:
        return {}


def _smoke_record(workspace):
    candidates = [_optional(workspace / 'control/SMOKE.json'),
                  _optional(workspace / 'SMOKE_RESULT.json')]
    for record in candidates:
        if record.get('status') == 'passed':
            return record
    return next((record for record in candidates if record), {})


def _kernel_version_state(api, kernel):
    """Return (state, version) where state is present/absent/unknown.

    A successful read with no version means the kernel exists without a run;
    a 404 means it does not exist; any other error leaves the state unknown.
    """
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        owner, name = kernel.split('/', 1)
        with api.build_kaggle_client() as kaggle:
            request = ApiGetKernelRequest()
            request.user_name = owner
            request.kernel_slug = name
            response = kaggle.kernels.kernels_api_client.get_kernel(request)
            version = getattr(response.metadata, 'current_version_number', None)
            return 'present', int(version) if version else None
    except Exception as error:
        status = getattr(error, 'code', None) or getattr(getattr(error, 'response', None), 'status_code', None)
        if status == 404 or '404' in str(error)[:200]:
            return 'absent', None
        return 'unknown', None


def account_owner(api,spec):
    owner=spec.get('kaggle_owner') or os.environ.get('RSI_KAGGLE_OWNER')
    if not owner:
        values=getattr(api,'config_values',None)
        if isinstance(values,dict):owner=values.get('username')
    if not owner and callable(getattr(api,'get_config_value',None)):
        value=api.get_config_value('username')
        if isinstance(value,str):owner=value
    if not isinstance(owner,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',owner):
        raise ValueError('Configure kaggle_owner or RSI_KAGGLE_OWNER for this authenticated publisher')
    return owner

def publish_code(spec,folder,final,clock,status,quota_available,collect_score):
    workspace=Path(spec['workspace'])
    wait_for_pair(spec,folder,clock,status)
    api=authenticate(host_kaggle_api,folder,clock,status)
    owner=account_owner(api,spec)
    kernel=owner+'/m0p002-20261027-'+spec['task']
    snapshot=folder/'platform-kernel'
    if not snapshot.exists():
        if time.time()>=clock['delivery_deadline_epoch']:raise TimeoutError('Original local delivery deadline expired')
        shutil.copytree(workspace/final['notebook_dir'],snapshot)
        metadata=load(snapshot/'kernel-metadata.json')
        metadata.pop('id_no',None)
        metadata.update(id=kernel,title=kernel.split('/')[1],is_private=True)
        metadata['competition_sources']=list(dict.fromkeys(metadata.get('competition_sources',[])+[spec['competition']]))
        code=snapshot/metadata['code_file']
        if not code.is_file():raise ValueError('Frozen Notebook code_file missing')
        save(snapshot/'kernel-metadata.json',metadata)
    env = load(workspace / 'control/SCORING_ENV.json') or {}
    if env.get('status') in ('defined', 'observed'):
        metadata = load(snapshot / 'kernel-metadata.json')
        if spec.get('gpu_mib') == 0 and (metadata.get('enable_gpu') or metadata.get('enable_tpu')):
            raise ValueError('CPU-only binding cannot publish an accelerator Notebook')
        want = env.get('kernel_metadata_value')
        if want and metadata.get('machine_shape') != want:
            raise ValueError('Scoring machine_shape %r != SCORING_ENV %r'
                             % (metadata.get('machine_shape'), want))
        if 'internet' in env and bool(metadata.get('enable_internet')) != bool(env.get('internet')):
            raise ValueError('Scoring enable_internet differs from SCORING_ENV')
        if env.get('require_smoke'):
            smoke = _smoke_record(workspace)
            if smoke.get('status') != 'passed':
                raise ValueError('Scoring smoke is not passed; run a minimal model-load smoke first')
            runtime = env.get('observed_runtime') or {}
            cap = int(runtime.get('vram_mib_per_gpu') or 0) * max(1, int(runtime.get('gpu_count') or 0))
            if cap and int(smoke.get('peak_gpu_mib') or 0) > cap:
                raise ValueError('Scoring smoke peak exceeds SCORING_ENV VRAM')
    if final.get('assets_dir'):
        source=(workspace/final['assets_dir']).resolve()
        if source in (workspace,workspace/'artifacts'):raise ValueError('Upload only the frozen inference asset subdirectory')
        assets=folder/'platform-assets';asset_ref=owner+'/m0p002-20261027-'+spec['task']+'-assets'
        if not assets.exists():
            shutil.copytree(source,assets)
            meta=load(assets/'dataset-metadata.json')
            meta.update(id=asset_ref,title='M0 p002 '+spec['task']+' frozen assets')
            save(assets/'dataset-metadata.json',meta)
        intent=folder/'ASSET_UPLOAD_INTENT.json';response=folder/'ASSET_UPLOAD_RESPONSE.json'
        if not intent.exists():
            save(intent,{'dataset':asset_ref,'started_epoch':time.time(),'uploads':1})
            try:
                r=api.dataset_create_new(str(assets),public=False,quiet=True,dir_mode='zip')
                save(response,{'returned':True,'status':getattr(r,'status',None),'error':getattr(r,'error',None)})
            except Exception as error:
                save(response,{'returned':False,'error_type':type(error).__name__})
        while time.time()<clock['score_deadline_epoch']:
            try:
                r=api.dataset_status(asset_ref);state=str(getattr(r,'status',r)).lower()
                save(folder/'ASSET_STATUS.json',{'dataset':asset_ref,'status':state,'checked_epoch':time.time()})
                if state=='ready' or state.endswith('.ready'):break
                if 'error' in state or 'failed' in state:raise RuntimeError('Frozen assets failed to materialize')
            except RuntimeError:raise
            except Exception:pass
            status('waiting_frozen_asset');time.sleep(30)
        else:raise TimeoutError('Frozen asset readiness window expired; upload not repeated')
        metadata=load(snapshot/'kernel-metadata.json')
        metadata['dataset_sources']=list(dict.fromkeys(metadata.get('dataset_sources',[])+[asset_ref]))
        save(snapshot/'kernel-metadata.json',metadata)
    intent=folder/'KERNEL_PUSH_INTENT.json';response=folder/'KERNEL_PUSH_RESPONSE.json'
    pushed=load(response) if response.exists() else {}
    baseline_state,baseline_version=_kernel_version_state(api,kernel)
    if intent.exists():
        stored=load(intent)
        baseline_state=stored.get('baseline_state','unknown')
        baseline_version=stored.get('baseline_version')
    def reconcile(previous_state,previous_version):
        state,observed=_kernel_version_state(api,kernel)
        if state!='present' or previous_state=='unknown':
            return None
        if previous_state=='absent':
            if observed is None:
                return None
            return {'version_number':observed,'error':'','ref':'/code/'+kernel,'reconciled':True}
        if previous_version is None or observed is None or observed<=previous_version:
            return None
        return {'version_number':observed,'error':'','ref':'/code/'+kernel,'reconciled':True}
    while not intent.exists() or pushed.get('capacity_refused'):
        if time.time()>=clock['score_deadline_epoch']:raise TimeoutError('Platform execution window expired')
        if pushed.get('capacity_refused'):
            status('waiting_notebook_capacity');time.sleep(min(60,max(0,clock['score_deadline_epoch']-time.time())))
            if time.time()>=clock['score_deadline_epoch']:raise TimeoutError('Platform capacity window expired')
        attempt=1+len(list(folder.glob('KERNEL_PUSH_ATTEMPT_*.json')))
        request={'kernel':kernel,'attempt':attempt,'started_epoch':time.time(),
                 'baseline_state':baseline_state,'baseline_version':baseline_version}
        save(intent,request)
        try:
            r=api.kernels_push(str(snapshot),timeout=str(spec.get('notebook_seconds',43200)))
            pushed={k:getattr(r,k,None) for k in ['version_number','error','ref']}
            pushed['capacity_refused']=not pushed.get('version_number') and bool(re.search(r'Maximum batch GPU session count of \d+ reached',str(pushed.get('error',''))))
        except Exception as error:
            pushed={'error_type':type(error).__name__,'capacity_refused':bool(re.search(r'Maximum batch GPU session count of \d+ reached',str(error)))}
            pushed=reconcile(baseline_state,baseline_version) or pushed
        save(response,pushed);save(folder/f'KERNEL_PUSH_ATTEMPT_{attempt}.json',{'request':request,'response':pushed})
    version=int(pushed.get('version_number') or 0)
    if not version:
        pushed=reconcile(baseline_state,baseline_version) or pushed
        version=int(pushed.get('version_number') or 0)
        if version:
            save(response,pushed)
    if not version or pushed.get('error'):
        raise RuntimeError('Notebook push has no valid version with sufficient remote evidence; inspect KERNEL_PUSH_ATTEMPT_*.json instead of re-uploading')
    published=(pushed.get('ref') or '').removeprefix('/code/').strip('/')
    if published.count('/')!=1 or published.split('/')[0]!=owner:
        raise RuntimeError('Notebook response has no explicit owned canonical reference')
    kernel=published
    while time.time()<clock['score_deadline_epoch']:
        try:
            r=api.kernels_status(kernel);state=str(getattr(r,'status',r)).lower()
            save(folder/'KERNEL_STATUS.json',{'kernel':kernel,'version_number':version,'status':state,'checked_epoch':time.time()})
            if 'complete' in state:break
            if 'error' in state or 'fail' in state or 'cancel' in state:raise RuntimeError('Frozen Notebook execution failed')
        except RuntimeError:raise
        except Exception as error:status('waiting_notebook_status',error_type=type(error).__name__)
        else:status('waiting_notebook',kernel=kernel,version=version)
        time.sleep(30)
    else:raise TimeoutError('Notebook window expired')
    description=spec.get('submission_description') or ('m0p002-20261027 '+spec['task']+' fresh baseline')
    intent=folder/'SUBMISSION_INTENT.json'
    while not intent.exists() and time.time()<clock['score_deadline_epoch']:
        try:
            available,quota=quota_available(api,spec['competition']);save(folder/'QUOTA.json',quota)
        except ValueError as error:
            status('quota_unknown',detail=str(error)[:300]);raise
        except Exception as error:
            status('waiting_quota_read',error_type=type(error).__name__);time.sleep(60);continue
        if not available:status('waiting_submission_quota');time.sleep(60);continue
        save(intent,{'competition':spec['competition'],'description':description,'kernel':kernel,'version':version,'attempts':1,'started_epoch':time.time()})
        try:
            r=api.competition_submit_code(spec['output_filename'],description,spec['competition'],kernel,version,quiet=True)
            save(folder/'SUBMISSION_CALL.json',{'returned':True,'ref':getattr(r,'ref',None),'error':getattr(r,'error',None)})
        except Exception as error:save(folder/'SUBMISSION_CALL.json',{'returned':False,'error_type':type(error).__name__})
    collect_score(spec,folder,clock,status,api)
