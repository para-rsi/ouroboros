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


DEFAULT_PYTHON_DEP_EXCLUDES = (
    'torch', 'torchvision', 'torchaudio', 'triton',
    'numpy', 'scipy', 'pandas', 'scikit-learn',
)


def _hf_token():
    token = os.environ.get('HF_TOKEN')
    if not token:
        token_path = Path.home() / '.cache/huggingface/token'
        if token_path.is_file():
            token = token_path.read_text().strip()
    return token or None


def _hf_routes():
    """Return ordered (endpoint, proxy_or_none) routes: direct mirror first, then official hub via proxy."""
    proxy = os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    explicit = os.environ.get('HF_ENDPOINT', '').strip().rstrip('/')
    routes = []
    if explicit:
        routes.append((explicit, None if 'hf-mirror.com' in explicit else proxy))
        if explicit != 'https://huggingface.co':
            routes.append(('https://huggingface.co', proxy))
    else:
        routes.append(('https://hf-mirror.com', None))
        routes.append(('https://huggingface.co', proxy))
    return routes


def _hf_sha(repo, revision='main', repo_type='model'):
    """Resolve HF model or dataset revision across direct mirror and official hub routes."""
    from urllib.parse import quote
    from urllib.request import Request, build_opener, ProxyHandler
    api_kind = 'datasets' if repo_type == 'dataset' else 'models'
    headers = {'User-Agent': 'rsi-assets'}
    token = _hf_token()
    if token:
        headers['Authorization'] = 'Bearer ' + token
    for endpoint, proxy in _hf_routes():
        try:
            opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
            url = f"{endpoint}/api/{api_kind}/{repo}/revision/{quote(revision, safe='')}"
            with opener.open(Request(url, headers=headers), timeout=25) as response:
                sha = json.load(response).get('sha')
                if sha:
                    return sha
        except Exception:
            continue
    return None


def _github_sha(repo, revision='HEAD'):
    """Resolve a public GitHub revision to an immutable commit SHA."""
    from urllib.parse import quote
    from urllib.request import ProxyHandler, Request, build_opener
    try:
        proxy = os.environ.get('RSI_PUBLIC_PROXY')
        opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy}) if proxy else ProxyHandler())
        url = f"https://api.github.com/repos/{repo}/commits/{quote(revision, safe='')}"
        headers = {'User-Agent': 'rsi-assets', 'Accept': 'application/vnd.github+json'}
        token = os.environ.get('GITHUB_TOKEN')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        with opener.open(Request(url, headers=headers), timeout=25) as response:
            sha = json.load(response).get('sha')
            return sha if isinstance(sha, str) and re.fullmatch(r'[0-9a-fA-F]{40,64}', sha) else None
    except Exception:
        return None


def _latest_kaggle_version(kind, ref):
    from rsi_agent.host_tools.sources import current_kernel_version, host_kaggle_api
    api = host_kaggle_api()
    if kind == 'kernel_output':
        version = current_kernel_version(api, ref)
    elif kind == 'dataset':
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
    kind = 'kernel_output' if kind == 'kernel' else kind
    embedded = None
    base_ref = ref
    if kind in ('hf', 'hf_dataset', 'github'):
        base_ref, _, embedded = ref.partition('@')
        if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', base_ref):
            raise ValueError(f'Invalid {kind} repository reference')
    elif kind in ('dataset', 'model', 'kernel_output'):
        size = 2 if kind in ('dataset', 'kernel_output') else 4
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
    if kind in ('hf', 'hf_dataset'):
        revision = requested or 'main'
        repo_type = 'dataset' if kind == 'hf_dataset' else 'model'
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _hf_sha(base_ref, revision, repo_type=repo_type)
        if not resolved: raise ValueError('HF revision lookup failed; cached version is not confirmed current')
        download_ref = base_ref+'@'+resolved
    elif kind == 'github':
        revision = requested or 'HEAD'
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _github_sha(base_ref, revision)
        if not resolved: raise ValueError('GitHub revision lookup failed; cached version is not confirmed current')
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
        kind='kernel_output' if request['kind']=='kernel' else request['kind'];ref=request['ref']
        allowed_kinds=binding.get('allowed_asset_kinds')
        if allowed_kinds is not None and kind not in allowed_kinds:
            raise ValueError(f'Asset kind {kind} is disabled by policy; allowed: {allowed_kinds}')
        blocked_terms=[t.lower() for t in binding.get('blocked_asset_substrings',[]) if t]
        if any(term in ref.lower() for term in blocked_terms):
            raise ValueError('Competition-specific asset reference is blocked by policy')
        if kind=='python':
            output=workspace/'artifacts/public-assets/python'/request['id']
            result_path=workspace/'control/support-receipts/public_asset'/f"{request['id']}-download.json"
            result=_prepare_python(ref,output,result_path,binding['deadline_epoch'],request.get('version'),
                                   workspace=workspace,python_version=request.get('python_version'),
                                   include_deps=bool(request.get('include_deps', False)),
                                   exclude_packages=request.get('exclude_packages'))
            receipt.update(status=result['status'],result=result)
            receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
            return receipt
        if kind not in ('dataset','model','kernel_output','hf','hf_dataset','github') or not re.fullmatch(r'[A-Za-z0-9_.\-/@]+',ref) or '..' in ref.split('/') or ref.count('@')>1:
            raise ValueError('Use a Kaggle dataset/model/kernel_output reference, owner/repo[@revision] for hf/hf_dataset, or owner/repo[@revision] for github')
        slug_name = ('hf-dataset__' + ref.replace('/', '__')) if kind == 'hf_dataset' else ref.replace('/', '__')
        base=workspace/'artifacts/public-assets'/slug_name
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
        receipt.update(status='failed',error_type=type(error).__name__,
                       **({'detail':str(error)} if isinstance(error,ValueError) else {}))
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

def _parse_python_requirement(ref, version=None):
    """Parse a PyPI package requirement with stdlib fallback when `packaging` is absent."""
    raw = str(ref or '').strip()
    if not raw:
        raise ValueError('PyPI package requirement is required')
    try:
        from packaging.requirements import Requirement
        req = Requirement(raw)
        if req.url:
            raise ValueError('Use a PyPI package requirement, not a direct or authenticated URL')
        if version:
            if req.specifier and str(version) not in req.specifier:
                raise ValueError('Requested version conflicts with requirement')
            req = Requirement(req.name + '==' + str(version))
        return req.name, str(req), (lambda v: (not req.specifier) or (str(v) in req.specifier))
    except ImportError:
        if '@' in raw or '://' in raw or raw.startswith(('/', '.', '~')):
            raise ValueError('Use a PyPI package requirement, not a direct or authenticated URL')
        m = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[([A-Za-z0-9._,-]+)\])?\s*(.*)', raw)
        if not m:
            raise ValueError(f'Invalid PyPI package requirement: {raw}')
        name, extras, spec = m.group(1), m.group(2), m.group(3).strip()
        if spec and not re.fullmatch(r'([<>!=~]=?\s*[A-Za-z0-9.*+-]+)(\s*,\s*[<>!=~]=?\s*[A-Za-z0-9.*+-]+)*', spec):
            raise ValueError(f'Invalid PyPI version specifier: {spec}')
        def _vkey(v):
            parts = []
            for tok in re.split(r'[._-]', str(v).strip()):
                parts.append((0, int(tok)) if tok.isdigit() else (1, tok.lower()))
            return tuple(parts)
        def _matches(ver, sp=spec):
            if not sp:
                return True
            vk = _vkey(ver)
            for clause in sp.split(','):
                cm = re.fullmatch(r'(==|!=|>=|<=|>|<|~=)\s*([A-Za-z0-9.*+-]+)', clause.strip())
                if not cm:
                    return False
                op, rhs = cm.group(1), cm.group(2)
                if op == '==' and rhs.endswith('.*'):
                    if not str(ver).startswith(rhs[:-1]):
                        return False
                    continue
                rk = _vkey(rhs)
                if op == '==' and vk != rk: return False
                elif op == '!=' and vk == rk: return False
                elif op == '>=' and not (vk >= rk): return False
                elif op == '<=' and not (vk <= rk): return False
                elif op == '>' and not (vk > rk): return False
                elif op == '<' and not (vk < rk): return False
                elif op == '~=' and not (vk >= rk): return False
            return True
        if version:
            if spec and not _matches(str(version), spec):
                raise ValueError('Requested version conflicts with requirement')
            spec = '==' + str(version)
        requested = name + (f'[{extras}]' if extras else '') + spec
        return name, requested, (lambda v, sp=spec: _matches(v, sp))


def _prepare_python(ref,output,result_path,deadline,version=None,*,workspace=None,python_version=None,include_deps=False,exclude_packages=None):
    """Resolve one requested wheel (and optional lightweight deps) into a task-local overlay, reusing uv's cache."""
    output=Path(output);target=output/'files';output.mkdir(parents=True,exist_ok=True)
    try:
        req_name, requested, version_matches = _parse_python_requirement(ref, version)
        py_ver=python_version or os.environ.get('RSI_TARGET_PYTHON_VERSION')
        if py_ver and not re.fullmatch(r'3\.\d+(?:\.\d+)?',str(py_ver)):
            raise ValueError('python_version must be a Python 3 minor/patch version such as 3.12')
        target_python=os.environ.get('RSI_TARGET_PYTHON') or os.environ.get('RSI_CUDA_PYTHON') or sys.executable
        source=output/'SOURCE.json'
        if source.exists():
            previous=load(source)
            if (previous['requested_requirement']!=requested
                    or (py_ver and previous.get('target_python_version')!=str(py_ver))
                    or bool(previous.get('dependencies_installed'))!=bool(include_deps)):
                raise ValueError('Preserve the existing package snapshot and use a new request ID')
            save(result_path,previous);return previous
        uv=shutil.which('uv')
        if not uv:raise RuntimeError('uv is required by this Host deployment')
        if time.time()>=deadline:raise TimeoutError('Original asset preparation deadline exhausted')
        python_args=['--python-version',str(py_ver)] if py_ver else ['--python',target_python]
        dep_args=['--no-deps']
        excluded=[]
        if include_deps:
            dep_args=[]
            raw_excludes=DEFAULT_PYTHON_DEP_EXCLUDES if exclude_packages is None else exclude_packages
            req_norm=re.sub('[-_.]+','-',req_name).lower()
            excluded=[str(p).strip() for p in raw_excludes if str(p).strip() and re.sub('[-_.]+','-',str(p).strip()).lower()!=req_norm]
            if excluded:
                ex_file=output/'excludes.txt'
                ex_file.write_text('\n'.join(excluded)+'\n',encoding='utf-8')
                dep_args=['--excludes',str(ex_file)]
        command=[uv,'--no-config','pip','install',*python_args,'--target',str(target),
            *dep_args,'--no-build','--default-index',os.environ.get('UV_DEFAULT_INDEX','https://pypi.org/simple'),requested]
        save(output/'COMMAND.json',{'argv':command,'deadline_epoch':deadline})
        with (output/'prepare.log').open('a') as log:
            done=subprocess.run(command,env=public_download_environment('python'),stdout=log,
                stderr=subprocess.STDOUT,timeout=max(.1,deadline-time.time()))
        if done.returncode:raise RuntimeError('Python package preparation failed; inspect task-local prepare.log')
        distributions=list(importlib.metadata.distributions(path=[str(target)]))
        matching=[d for d in distributions if re.sub('[-_.]+','-',d.metadata['Name']).lower()==
                  re.sub('[-_.]+','-',req_name).lower()]
        if len(matching)!=1:raise ValueError('Prepared package metadata is missing or ambiguous')
        distribution=matching[0]
        if not version_matches(distribution.version):
            raise ValueError('Prepared package version differs from the request')
        files=[p for p in target.rglob('*') if p.is_file()]
        result={'status':'ready','kind':'python','requested_requirement':requested,
            'resolved_version':distribution.version,'files_directory':str(target),'file_count':len(files),
            'bytes':sum(p.stat().st_size for p in files),'source_url':'https://pypi.org/project/'+req_name+'/'+distribution.version+'/',
            'requires_dist':distribution.requires or [],'dependencies_installed':bool(include_deps),
            'installed_distributions':sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions),
            'excluded_dependencies':excluded,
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


def _download_hf(ref, output, result_path, repo_type='model'):
    output = Path(output); data = output / 'files'
    kind_label = 'hf_dataset' if repo_type == 'dataset' else 'hf'
    try:
        output.mkdir(parents=True, exist_ok=True)
        repo, _, revision = ref.partition('@')
        if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', repo):
            raise ValueError('HF ref must be owner/repo[@revision]')
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _hf_sha(repo, revision or 'main', repo_type=repo_type)
        if not resolved: raise ValueError('Cannot resolve HF revision')
        if (output / 'SOURCE.json').exists():
            cached = load(output / 'SOURCE.json')
            if cached.get('resolved_version') != resolved:
                raise ValueError('Cached revision is unknown or different; preserve it and use a new snapshot')
            save(result_path, cached); return
        data.mkdir(exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        source_url = ('https://huggingface.co/datasets/' if repo_type == 'dataset' else 'https://huggingface.co/') + repo
        cached = index.get(f'{kind_label}:{repo}@{resolved}')
        if cached:
            source = Path(cached['files_directory'])
            if not source.is_dir(): raise ValueError('Prepared HF cache is missing')
            subprocess.run(['cp', '-a', '--reflink=auto', str(source)+'/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if not files: raise ValueError('Prepared HF cache is empty')
            result = {'status':'ready', 'kind':kind_label, 'repo_type':repo_type, 'ref':ref, 'repo':repo,
                      'revision':revision, 'resolved_version':resolved, 'files_directory':str(data),
                      'file_count':len(files), 'bytes':sum(p.stat().st_size for p in files),
                      'prepared_cache_used':True, 'source_url':source_url,
                      'retrieved_epoch':time.time()}
            save(output/'SOURCE.json',result);save(result_path,result);return
        last_err = ''
        used_endpoint = None
        token = _hf_token()
        for endpoint, route_proxy in _hf_routes():
            environment = os.environ.copy()
            for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
                if route_proxy:
                    environment[key] = route_proxy
                else:
                    environment.pop(key, None)
            environment['HF_ENDPOINT'] = endpoint
            environment['HF_HUB_DISABLE_TELEMETRY'] = '1'
            if token:
                environment['HF_TOKEN'] = token
            command = [HF_CLI, 'download', repo]
            if repo_type == 'dataset':
                command += ['--repo-type', 'dataset']
            command += ['--local-dir', str(data), '--revision', resolved]
            proc = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=4 * 3600)
            if proc.returncode == 0:
                used_endpoint = endpoint
                break
            last_err = (proc.stderr or proc.stdout)[-300:]
        if used_endpoint is None:
            raise RuntimeError('hf download failed: ' + last_err)
        files = [p for p in data.rglob('*') if p.is_file()]
        if not files:
            raise ValueError('Empty HF download')
        result = {'status': 'ready', 'kind': kind_label, 'repo_type': repo_type, 'ref': ref, 'repo': repo,
                  'revision': revision or 'main', 'resolved_version': resolved, 'files_directory': str(data),
                  'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                  'source_url': source_url, 'download_endpoint': used_endpoint,
                  'license': 'see model/dataset card; verify before redistribution',
                  'retrieved_epoch': time.time()}
        save(output / 'SOURCE.json', result); save(result_path, result)
    except Exception as error:
        save(result_path, {'status': 'failed', 'kind': kind_label, 'ref': ref,
                           'error_type': type(error).__name__, 'error': str(error)[:300]})


def _download_github(ref, output, result_path):
    import tarfile
    from urllib.request import ProxyHandler, Request, build_opener
    output = Path(output); raw = output / 'original'; data = output / 'files'
    try:
        output.mkdir(parents=True, exist_ok=True)
        repo, _, revision = ref.partition('@')
        if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', repo):
            raise ValueError('GitHub ref must be owner/repo[@revision]')
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else _github_sha(repo, revision or 'HEAD')
        if not resolved:
            raise ValueError('Cannot resolve GitHub revision')
        if (output / 'SOURCE.json').exists():
            cached = load(output / 'SOURCE.json')
            if cached.get('resolved_version') != resolved:
                raise ValueError('Cached revision is unknown or different; preserve it and use a new snapshot')
            save(result_path, cached); return
        raw.mkdir(exist_ok=True); data.mkdir(exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        cached = index.get('github:' + repo + '@' + resolved)
        if cached:
            source = Path(cached['files_directory'])
            if not source.is_dir(): raise ValueError('Prepared GitHub cache is missing')
            subprocess.run(['cp', '-a', '--reflink=auto', str(source) + '/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if not files: raise ValueError('Prepared GitHub cache is empty')
            result = {'status': 'ready', 'kind': 'github', 'ref': ref, 'repo': repo,
                      'revision': revision or 'HEAD', 'resolved_version': resolved, 'files_directory': str(data),
                      'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                      'prepared_cache_used': True, 'source_url': 'https://github.com/' + repo,
                      'retrieved_epoch': time.time()}
            save(output / 'SOURCE.json', result); save(result_path, result); return
        proxy = os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
        opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy}) if proxy else ProxyHandler())
        headers = {'User-Agent': 'rsi-assets'}
        token = os.environ.get('GITHUB_TOKEN')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        archive_path = raw / 'repo.tar.gz'
        with opener.open(Request(f'https://codeload.github.com/{repo}/tar.gz/{resolved}', headers=headers), timeout=300) as resp, \
                archive_path.open('wb') as stream:
            shutil.copyfileobj(resp, stream)
        with tarfile.open(archive_path) as archive:
            members = archive.getmembers()
            roots = {m.name.split('/', 1)[0] for m in members if m.name}
            prefix = (next(iter(roots)) + '/') if len(roots) == 1 else ''
            stripped = []
            for member in members:
                if prefix and member.name == prefix.rstrip('/'):
                    continue
                if prefix and member.name.startswith(prefix):
                    member.name = member.name[len(prefix):]
                if member.name:
                    stripped.append(member)
            archive.extractall(data, members=stripped, filter='data')
        files = [p for p in data.rglob('*') if p.is_file()]
        if not files:
            raise ValueError('Empty GitHub archive')
        result = {'status': 'ready', 'kind': 'github', 'ref': ref, 'repo': repo,
                  'revision': revision or 'HEAD', 'resolved_version': resolved, 'files_directory': str(data),
                  'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                  'original_archives': [str(archive_path)], 'source_url': 'https://github.com/' + repo,
                  'license': 'see repository license notices before redistribution',
                  'retrieved_epoch': time.time()}
        save(output / 'SOURCE.json', result); save(result_path, result)
    except Exception as error:
        response = getattr(error, 'response', None)
        headers = getattr(response, 'headers', None) if response is not None else getattr(error, 'headers', None)
        save(result_path, {'status': 'failed', 'kind': 'github', 'ref': ref,
                           'error_type': type(error).__name__, 'error': str(error)[:300],
                           'http_status': getattr(response, 'status_code', getattr(error, 'code', None)),
                           'retry_after': (headers or {}).get('Retry-After')})


def _download_kernel_output(ref, output, result_path):
    from urllib.request import ProxyHandler, Request, build_opener
    from rsi_agent.host_tools.sources import host_kaggle_api
    output = Path(output); raw = output / 'original'; data = output / 'files'
    try:
        output.mkdir(parents=True, exist_ok=True)
        parts = ref.split('/')
        if len(parts) not in (2, 3):
            raise ValueError('Invalid Kaggle kernel reference')
        owner, slug = parts[0], parts[1]
        resolved = parts[2] if len(parts) == 3 else None
        if (output / 'SOURCE.json').exists():
            cached = load(output / 'SOURCE.json')
            if resolved and cached.get('resolved_version') != resolved:
                raise ValueError('Cached version is unknown or different; preserve it and use a new snapshot')
            save(result_path, cached); return
        raw.mkdir(exist_ok=True); data.mkdir(exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        cached = index.get('kernel_output:' + ref)
        if cached:
            source = Path(cached['files_directory'])
            if not source.is_dir(): raise ValueError('Prepared public asset files are missing')
            subprocess.run(['cp', '-a', '--reflink=auto', str(source) + '/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if not files: raise ValueError('Prepared public asset is empty')
            result = {'status': 'ready', 'kind': 'kernel_output', 'ref': ref, 'files_directory': str(data),
                      'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                      'source_url': cached.get('source_url', f'https://www.kaggle.com/code/{owner}/{slug}'),
                      'public_asset_revision': cached.get('version'),
                      'resolved_version': resolved or cached.get('version'),
                      'score_version_binding': 'not_verified',
                      'prepared_cache_used': True, 'original_archives': [],
                      'retrieved_epoch': time.time()}
            save(output / 'SOURCE.json', result); save(result_path, result); return
        api = host_kaggle_api()
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        items = []
        page_token = None
        log_text = None
        with api.build_kaggle_client() as client:
            while True:
                req = ApiListKernelSessionOutputRequest()
                req.user_name = owner
                req.kernel_slug = slug
                if resolved is not None:
                    req.version_label = 'v' + str(resolved) if str(resolved).isdigit() else str(resolved)
                if page_token:
                    req.page_token = page_token
                req.page_size = 50
                resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
                items.extend(resp.files or [])
                if log_text is None and getattr(resp, 'log', None):
                    log_text = resp.log
                page_token = getattr(resp, 'next_page_token', None)
                if not page_token:
                    break
        if not items:
            raise ValueError('No kernel output files available')
        proxy = os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
        opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy}) if proxy else ProxyHandler())
        root_resolved = data.resolve()
        for item in items:
            rel_name = getattr(item, 'file_name', None) or ''
            url = getattr(item, 'url', None) or ''
            if not rel_name or not url:
                continue
            target = (data / rel_name).resolve()
            if not target.is_relative_to(root_resolved) or target == root_resolved:
                raise ValueError('Unsafe kernel output path')
            target.parent.mkdir(parents=True, exist_ok=True)
            with opener.open(Request(url, headers={'User-Agent': 'rsi-assets'}), timeout=300) as dl, \
                    target.open('wb') as out_f:
                shutil.copyfileobj(dl, out_f)
        if log_text:
            (raw / (slug + '.log')).write_text(log_text, encoding='utf-8')
        files = [p for p in data.rglob('*') if p.is_file()]
        if not files:
            raise ValueError('Empty kernel output')
        result = {'status': 'ready', 'kind': 'kernel_output', 'ref': ref, 'resolved_version': resolved,
                  'files_directory': str(data), 'file_count': len(files),
                  'bytes': sum(p.stat().st_size for p in files), 'original_archives': [],
                  'source_url': f'https://www.kaggle.com/code/{owner}/{slug}',
                  'score_version_binding': 'not_verified',
                  'retrieved_epoch': time.time()}
        save(output / 'SOURCE.json', result); save(result_path, result)
    except Exception as error:
        response = getattr(error, 'response', None)
        headers = getattr(response, 'headers', None) if response is not None else getattr(error, 'headers', None)
        save(result_path, {'status': 'failed', 'kind': 'kernel_output', 'ref': ref,
                           'error_type': type(error).__name__, 'error': str(error)[:300],
                           'http_status': getattr(response, 'status_code', getattr(error, 'code', None)),
                           'retry_after': (headers or {}).get('Retry-After')})


def download(kind,ref,output,result_path):
    import tarfile,zipfile
    from rsi_agent.host_tools.sources import host_kaggle_api
    kind = 'kernel_output' if kind == 'kernel' else kind
    if kind=='hf':return _download_hf(ref,output,result_path,repo_type='model')
    if kind=='hf_dataset':return _download_hf(ref,output,result_path,repo_type='dataset')
    if kind=='github':return _download_github(ref,output,result_path)
    if kind=='kernel_output':return _download_kernel_output(ref,output,result_path)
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
