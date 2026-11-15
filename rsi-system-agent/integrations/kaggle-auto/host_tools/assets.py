"""Download requested public Kaggle inputs without exposing host credentials."""
from pathlib import Path
import importlib.metadata,json,os,re,shutil,subprocess,sys,time
from rsi_agent.host_tools.policy import policy,_begin
from rsi_agent.host_tools.io import load,save
CACHE_INDEX=Path(os.environ.get('RSI_PUBLIC_ASSET_CACHE', str(Path.home()/'.cache/rsi/public-assets.json')))


def public_download_environment(kind):
    environment = os.environ.copy()
    proxy = environment.get('RSI_PUBLIC_PROXY')
    if proxy:
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            environment[key] = proxy
    return environment


def _hf_sha(repo, revision='main'):
    """Resolve HF revision using the deployment's public network route."""
    from urllib.request import Request, build_opener, ProxyHandler
    endpoint=os.environ.get('HF_ENDPOINT','https://hf-mirror.com').rstrip('/')
    try:
        proxy=os.environ.get('RSI_PUBLIC_PROXY')
        opener=build_opener(ProxyHandler({'http':proxy,'https':proxy}) if proxy else ProxyHandler())
        from urllib.parse import quote
        url = endpoint+'/api/models/'+repo+'/revision/'+quote(revision, safe='')
        headers = {'User-Agent': 'rsi-assets'}
        token = os.environ.get('HF_TOKEN')
        if not token:
            token_path = Path.home()/'.cache/huggingface/token'
            if token_path.is_file(): token = token_path.read_text().strip()
        if token: headers['Authorization'] = 'Bearer '+token
        with opener.open(Request(url,headers=headers),timeout=25) as response:
            return json.load(response).get('sha')
    except Exception:
        return None


def _latest_kaggle_version(kind, ref):
    from rsi_agent.host_tools.sources import host_kaggle_api
    api = host_kaggle_api()
    if kind == 'dataset':
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        request = ApiGetDatasetRequest()
        request.owner_slug, request.dataset_slug = ref.split('/')
        with api.build_kaggle_client() as client:
            version = client.datasets.dataset_api_client.get_dataset(request).current_version_number
    else:
        from kagglesdk.models.types.model_api_service import ApiGetModelInstanceRequest, ModelFramework
        owner, model, framework, instance = ref.split('/')
        request = ApiGetModelInstanceRequest()
        request.owner_slug, request.model_slug, request.instance_slug = owner, model, instance
        request.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        with api.build_kaggle_client() as client:
            version = client.models.model_api_client.get_model_instance(request).version_number
    if not version: raise ValueError('Current Kaggle asset version is unavailable')
    return str(version)


def _resolve_asset(kind, ref, version=None, mode=None):
    embedded = None
    base_ref = ref
    if kind == 'hf':
        base_ref, _, embedded = ref.partition('@')
    elif kind in ('dataset', 'model'):
        size = 2 if kind == 'dataset' else 4
        parts = ref.split('/')
        if len(parts) == size + 1: base_ref, embedded = '/'.join(parts[:size]), parts[-1]
        elif len(parts) != size: raise ValueError('Invalid Kaggle asset reference')
    if version and embedded and str(version) != embedded:
        raise ValueError('Explicit version conflicts with the version in ref')
    requested = str(version or embedded or '') or None
    mode = mode or ('pinned' if requested else 'latest')
    if mode not in ('pinned', 'latest'): raise ValueError('mode must be pinned or latest')
    if mode == 'latest' and requested:
        raise ValueError('latest mode requires an unversioned ref; use pinned for a specified version')
    if mode == 'pinned' and not requested:
        raise ValueError('Pinned mode requires a version')
    if kind == 'hf':
        revision = requested or 'main'
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _hf_sha(base_ref, revision)
        if not resolved: raise ValueError('HF revision lookup failed; cached version is not confirmed current')
        download_ref = base_ref+'@'+resolved
    else:
        resolved = requested or _latest_kaggle_version(kind, base_ref)
        if not str(resolved).isdigit() or int(resolved) < 1: raise ValueError('Kaggle version must be positive')
        resolved = str(resolved)
        download_ref = base_ref+'/'+resolved
    return base_ref, download_ref, resolved, mode, ('pinned' if requested else 'resolved_remote'), requested


def _asset_latest(base):
    if (base/'LATEST.json').exists(): return load(base/'LATEST.json')
    if (base/'SOURCE.json').exists():
        source = load(base/'SOURCE.json')
        if source.get('status') == 'ready':
            return {'last_usable_snapshot': str(base), 'last_usable_at': source.get('retrieved_epoch')}
    return {}


def process_assets(workspace):
    workspace=Path(workspace);binding=policy(workspace)
    pending=_begin(workspace,'PUBLIC_ASSET')
    if pending is None:return None
    request,record,response,receipt=pending
    base = None
    try:
        kind=request['kind'];ref=request['ref']
        if kind=='python':
            output=workspace/'artifacts/public-assets/python'/request['id']
            result_path=workspace/'control/support-receipts/public_asset'/f"{request['id']}-download.json"
            result=_prepare_python(ref,output,result_path,binding['deadline_epoch'],request.get('version'),
                                   workspace=workspace,python_version=request.get('python_version'))
            receipt.update(status=result['status'],result=result)
            receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
            return receipt
        if kind not in ('dataset','model','hf') or not re.fullmatch(r'[A-Za-z0-9_.\-/@]+',ref) or '..' in ref.split('/') or ref.count('@')>1:
            raise ValueError('Use a Kaggle dataset/model reference, owner/model@revision for HF')
        base=workspace/'artifacts/public-assets'/ref.replace('/','__')
        _, download_ref, resolved, mode, latest_check, requested = _resolve_asset(
            kind, ref, request.get('version'), request.get('mode'))
        output=base/'versions'/resolved if resolved else base
        cache_reused=(output/'SOURCE.json').exists()
        result_path=workspace/'control/support-receipts/public_asset'/f"{request['id']}-download.json"
        environment=public_download_environment(kind)
        command=[sys.executable,'-m','rsi_agent.host_tools.assets',kind,download_ref,str(output),str(result_path)]
        # The service owns this entire process group, including version lookup.
        proc=subprocess.run(command,env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                            timeout=max(.1,binding['deadline_epoch']-time.time()))
        result=load(result_path) if result_path.exists() else {'status':'failed','exit_code':proc.returncode}
        if result.get('files_directory') and Path(result['files_directory']).resolve().is_relative_to(workspace.resolve()):
            result['workspace_relative_directory']=str(Path(result['files_directory']).resolve().relative_to(workspace.resolve()))
        result.update(requested_version=requested,mode=mode,latest_check=latest_check,
                      cache_reused=cache_reused,checked_epoch=time.time())
        if result.get('status')=='ready' and resolved and result.get('resolved_version')!=resolved:
            raise ValueError('Downloaded asset version does not match the resolved request')
        latest=_asset_latest(base)
        if result.get('status')=='ready':
            latest.update(last_attempt_status='ok',last_attempt_at=time.time(),
                          last_usable_snapshot=str(output),last_usable_at=time.time(),
                          latest_check=latest_check,requested_version=requested,mode=mode)
        else:
            latest.update(last_attempt_status='failed',last_attempt_at=time.time(),
                          last_failure={'error_type':result.get('error_type'),'error':result.get('error'),
                                        'http_status':result.get('http_status')},
                          last_usable_snapshot=latest.get('last_usable_snapshot'))
        save(base/'LATEST.json',latest)
        if result.get('status')!='ready':save(base/'FAILED.json',result)
        receipt.update(status=result['status'],result=result)
    except Exception as error:
        receipt.update(status='failed',error_type=type(error).__name__)
        if base is not None:
            latest=_asset_latest(base)
            failure = {'status': 'failed', 'error_type': type(error).__name__,
                       'ref': request.get('ref'), 'checked_epoch': time.time()}
            latest.update(last_attempt_status='failed',last_attempt_at=time.time(),
                          last_failure={'error_type':type(error).__name__})
            save(base/'LATEST.json',latest)
            save(base/'FAILED.json',failure)
    receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt);return receipt


HF_CLI = os.environ.get('HF_CLI', str(Path(sys.executable).parent / 'hf'))

def _prepare_python(ref,output,result_path,deadline,version=None,*,workspace=None,python_version=None):
    """Resolve one requested wheel into a task-local overlay, reusing uv's cache."""
    from packaging.requirements import Requirement
    output=Path(output);target=output/'files';output.mkdir(parents=True,exist_ok=True)
    try:
        requirement=Requirement(ref)
        if requirement.url:raise ValueError('Use a PyPI package requirement, not a direct or authenticated URL')
        if version:
            if requirement.specifier and version not in requirement.specifier:
                raise ValueError('Requested version conflicts with requirement')
            requirement=Requirement(requirement.name+'=='+str(version))
        requested=str(requirement)
        py_ver=python_version or os.environ.get('RSI_TARGET_PYTHON_VERSION')
        if py_ver and not re.fullmatch(r'3\.\d+(?:\.\d+)?',str(py_ver)):
            raise ValueError('python_version must be a Python 3 minor/patch version such as 3.12')
        target_python=os.environ.get('RSI_TARGET_PYTHON') or os.environ.get('RSI_CUDA_PYTHON') or sys.executable
        source=output/'SOURCE.json'
        if source.exists():
            previous=load(source)
            if previous['requested_requirement']!=requested or (py_ver and previous.get('target_python_version')!=str(py_ver)):
                raise ValueError('Preserve the existing package snapshot and use a new request ID')
            save(result_path,previous);return previous
        uv=shutil.which('uv')
        if not uv:raise RuntimeError('uv is required by this Host deployment')
        if time.time()>=deadline:raise TimeoutError('Original asset preparation deadline exhausted')
        python_args=['--python-version',str(py_ver)] if py_ver else ['--python',target_python]
        command=[uv,'--no-config','pip','install',*python_args,'--target',str(target),
            '--no-deps','--no-build','--default-index',os.environ.get('UV_DEFAULT_INDEX','https://pypi.org/simple'),requested]
        save(output/'COMMAND.json',{'argv':command,'deadline_epoch':deadline})
        with (output/'prepare.log').open('a') as log:
            done=subprocess.run(command,env=public_download_environment('python'),stdout=log,
                stderr=subprocess.STDOUT,timeout=max(.1,deadline-time.time()))
        if done.returncode:raise RuntimeError('Python package preparation failed; inspect task-local prepare.log')
        distributions=list(importlib.metadata.distributions(path=[str(target)]))
        matching=[d for d in distributions if re.sub('[-_.]+','-',d.metadata['Name']).lower()==
                  re.sub('[-_.]+','-',requirement.name).lower()]
        if len(matching)!=1:raise ValueError('Prepared package metadata is missing or ambiguous')
        distribution=matching[0]
        if requirement.specifier and distribution.version not in requirement.specifier:
            raise ValueError('Prepared package version differs from the request')
        files=[p for p in target.rglob('*') if p.is_file()]
        result={'status':'ready','kind':'python','requested_requirement':requested,
            'resolved_version':distribution.version,'files_directory':str(target),'file_count':len(files),
            'bytes':sum(p.stat().st_size for p in files),'source_url':'https://pypi.org/project/'+requirement.name+'/'+distribution.version+'/',
            'requires_dist':distribution.requires or [],'dependencies_installed':False,
            'target_runtime_validation':'not_run','preparation_python':str(py_ver) if py_ver else sys.version.split()[0],
            'usage':'Prepend workspace_relative_directory (or files_directory on local runs) to PYTHONPATH in the chosen execution runtime; verify imports and required dependency versions there.',
            'retrieved_epoch':time.time()}
        if py_ver:
            result['target_python_version']=str(py_ver)
        if workspace is not None and target.resolve().is_relative_to(Path(workspace).resolve()):
            result['workspace_relative_directory']=str(target.resolve().relative_to(Path(workspace).resolve()))
        save(source,result);save(result_path,result);return result
    except Exception as error:
        result={'status':'failed','kind':'python','ref':ref,'error_type':type(error).__name__,
                'error':str(error)[:300],'partial_directory':str(output)}
        save(result_path,result);return result


def _download_hf(ref, output, result_path):
    output = Path(output); data = output / 'files'
    try:
        output.mkdir(parents=True, exist_ok=True)
        repo, _, revision = ref.partition('@')
        if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', repo):
            raise ValueError('HF ref must be owner/model[@revision]')
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _hf_sha(repo, revision or 'main')
        if not resolved: raise ValueError('Cannot resolve HF revision')
        if (output / 'SOURCE.json').exists():
            cached = load(output / 'SOURCE.json')
            if cached.get('resolved_version') != resolved:
                raise ValueError('Cached revision is unknown or different; preserve it and use a new snapshot')
            save(result_path, cached); return
        data.mkdir(exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        cached = index.get('hf:'+repo+'@'+resolved)
        if cached:
            source = Path(cached['files_directory'])
            if not source.is_dir(): raise ValueError('Prepared HF cache is missing')
            subprocess.run(['cp', '-a', '--reflink=auto', str(source)+'/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if not files: raise ValueError('Prepared HF cache is empty')
            result = {'status':'ready', 'kind':'hf', 'ref':ref, 'repo':repo,
                      'revision':revision, 'resolved_version':resolved, 'files_directory':str(data),
                      'file_count':len(files), 'bytes':sum(p.stat().st_size for p in files),
                      'prepared_cache_used':True, 'source_url':'https://huggingface.co/'+repo,
                      'retrieved_epoch':time.time()}
            save(output/'SOURCE.json',result);save(result_path,result);return
        environment = os.environ.copy()
        environment['HF_ENDPOINT'] = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')
        environment['HF_HUB_DISABLE_TELEMETRY'] = '1'
        command = [HF_CLI, 'download', repo, '--local-dir', str(data)]
        command += ['--revision', resolved]
        proc = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=4 * 3600)
        if proc.returncode != 0:
            raise RuntimeError('hf download failed: ' + (proc.stderr or proc.stdout)[-300:])
        files = [p for p in data.rglob('*') if p.is_file()]
        if not files:
            raise ValueError('Empty HF download')
        result = {'status': 'ready', 'kind': 'hf', 'ref': ref, 'repo': repo,
                  'revision': revision or 'main', 'resolved_version': resolved, 'files_directory': str(data),
                  'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                  'source_url': 'https://huggingface.co/' + repo,
                  'license': 'see model card; verify before redistribution',
                  'retrieved_epoch': time.time()}
        save(output / 'SOURCE.json', result); save(result_path, result)
    except Exception as error:
        save(result_path, {'status': 'failed', 'kind': 'hf', 'ref': ref,
                           'error_type': type(error).__name__, 'error': str(error)[:300]})


def download(kind,ref,output,result_path):
    import tarfile,zipfile
    from rsi_agent.host_tools.sources import host_kaggle_api
    if kind=='hf':return _download_hf(ref,output,result_path)
    output=Path(output);raw=output/'original';data=output/'files'
    try:
        output.mkdir(parents=True,exist_ok=True)
        parts=ref.split('/')
        size=2 if kind=='dataset' else 4
        resolved=parts[-1] if kind in ('dataset','model') and len(parts)==size+1 else None
        if (output/'SOURCE.json').exists():
            cached=load(output/'SOURCE.json')
            if resolved and cached.get('resolved_version')!=resolved:
                raise ValueError('Cached version is unknown or different; preserve it and use a new snapshot')
            save(result_path,cached);return
        raw.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
        index=load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        cached=index.get(kind+':'+ref)
        if cached:
            source=Path(cached['files_directory'])
            if not source.is_dir():raise ValueError('Prepared public asset files are missing')
            # Writable task assets must not share inodes with immutable public
            # checkpoints: saving a fine-tuned model must never poison the cache.
            subprocess.run(['cp','-a','--reflink=auto',str(source)+'/.',str(data)],check=True)
            files=[p for p in data.rglob('*') if p.is_file()]
            if not files:raise ValueError('Prepared public asset is empty')
            result={'status':'ready','kind':kind,'ref':ref,'files_directory':str(data),
                    'file_count':len(files),'bytes':sum(p.stat().st_size for p in files),
                    'source_url':cached['source_url'],'public_asset_revision':cached.get('version'),
                    'resolved_version':resolved or cached.get('version'),
                    'prepared_cache_used':True,'original_archives':[],
                    'retrieved_epoch':time.time()}
            save(output/'SOURCE.json',result);save(result_path,result);return
        api=host_kaggle_api()
        if kind=='dataset':api.dataset_download_files(ref,str(raw),quiet=True,unzip=False)
        else:api.model_instance_version_download(ref,str(raw),quiet=True,untar=False)
        archives=[p for p in raw.iterdir() if p.is_file()]
        if not archives:raise ValueError('No downloaded archive')
        for p in archives:
            if zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as archive:archive.extractall(data)
            elif tarfile.is_tarfile(p):
                with tarfile.open(p) as archive:archive.extractall(data,filter='data')
            else:raise ValueError('Unrecognized public archive')
        files=[p for p in data.rglob('*') if p.is_file()]
        if not files:raise ValueError('Empty extracted asset')
        result={'status':'ready','kind':kind,'ref':ref,'resolved_version':resolved,'files_directory':str(data),'file_count':len(files),
                'bytes':sum(p.stat().st_size for p in files),'original_archives':[str(p) for p in archives],
                'retrieved_epoch':time.time()}
        save(output/'SOURCE.json',result)
    except Exception as error:
        response=getattr(error,'response',None)
        headers=getattr(response,'headers',None) if response is not None else getattr(error,'headers',None)
        result={'status':'failed','kind':kind,'ref':ref,'error_type':type(error).__name__,
                'http_status':getattr(response,'status_code',getattr(error,'code',None)),
                'retry_after':(headers or {}).get('Retry-After')}
    save(result_path,result)


if __name__=='__main__':
    environment = public_download_environment(sys.argv[1])
    os.environ.clear()
    os.environ.update(environment)
    download(*sys.argv[1:])
