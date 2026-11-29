"""Download requested public Kaggle inputs without exposing host credentials."""
from pathlib import Path
import hashlib,importlib.metadata,json,os,re,shutil,subprocess,sys,time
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

_DIST_IMPORT_MAP = {'scikit-learn': 'sklearn'}


def _retry_transient(fn, attempts=3, backoff=1.5):
    """Retry transient network/proxy resets (e.g., Errno 104, IncompleteRead, URLError) with bounded backoff."""
    import http.client
    import urllib.error
    last_err = None
    for idx in range(max(1, int(attempts))):
        try:
            return fn()
        except (ConnectionResetError, TimeoutError, http.client.IncompleteRead, urllib.error.URLError, OSError) as err:
            # Do not retry HTTP 4xx client errors (401/403/404)
            if isinstance(err, urllib.error.HTTPError) and 400 <= int(getattr(err, 'code', 0) or 0) < 500:
                raise
            last_err = err
            if idx + 1 >= attempts:
                raise
            time.sleep(backoff * (idx + 1))
    if last_err is not None:
        raise last_err


def _site_has_package(site_dirs, dist_name):
    """Return True if `dist_name` is actually installed in any directory in `site_dirs`."""
    norm = re.sub(r'[-_.]+', '_', str(dist_name).strip()).lower()
    imp = _DIST_IMPORT_MAP.get(str(dist_name).strip().lower(), norm)
    for sd in site_dirs:
        p = Path(sd)
        if not p.is_dir():
            continue
        if (p / imp).is_dir() or (p / f'{imp}.py').is_file():
            return True
        if any(p.glob(f'{norm}-*.dist-info')) or any(p.glob(f'{str(dist_name).strip()}-*.dist-info')):
            return True
    return False


def _probe_venv_capabilities(py_bin):
    """Fast, safe probe of created venv Python capabilities (version, torch, CUDA availability)."""
    py_path = Path(py_bin)
    if not py_path.is_file() or not os.access(py_path, os.X_OK):
        return {'probed': False, 'has_torch': None, 'torch_version': None, 'torch_cuda': None}
    probe_src = (
        "import importlib.util, json, sys; "
        "has_t = importlib.util.find_spec('torch') is not None; "
        "t_ver = None; t_cuda = False\n"
        "if has_t:\n"
        " try:\n"
        "  import torch; t_ver = getattr(torch, '__version__', None); t_cuda = bool(torch.cuda.is_available())\n"
        " except Exception:\n"
        "  has_t = False\n"
        "print(json.dumps({'probed': True, 'python_version': sys.version.split()[0], "
        "'has_torch': has_t, 'torch_version': t_ver, 'torch_cuda': t_cuda}))"
    )
    try:
        done = subprocess.run([str(py_path), '-c', probe_src], capture_output=True, text=True, timeout=20)
        if done.returncode == 0 and done.stdout.strip():
            return json.loads(done.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {'probed': False, 'has_torch': None, 'torch_version': None, 'torch_cuda': None}


def _hf_token():
    token = os.environ.get('HF_TOKEN')
    if not token:
        token_path = Path.home() / '.cache/huggingface/token'
        if token_path.is_file():
            token = token_path.read_text().strip()
    return token or None


def _hf_routes():
    """Return ordered (endpoint, proxy_or_none) routes honoring explicit HF_ENDPOINT or RSI_PUBLIC_PROXY first."""
    explicit_proxy = os.environ.get('RSI_PUBLIC_PROXY')
    proxy = explicit_proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    explicit = os.environ.get('HF_ENDPOINT', '').strip().rstrip('/')
    routes = []
    if explicit:
        routes.append((explicit, None if 'hf-mirror.com' in explicit else proxy))
        if explicit != 'https://huggingface.co':
            routes.append(('https://huggingface.co', proxy))
    elif explicit_proxy:
        routes.append(('https://huggingface.co', explicit_proxy))
        routes.append(('https://hf-mirror.com', None))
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


def _hf_list_files(ref, repo_type='model', max_entries=200):
    """List files and sizes in a HF model/dataset repo without downloading weights."""
    from urllib.parse import quote
    from urllib.request import Request, build_opener, ProxyHandler
    repo, _, revision = ref.partition('@')
    revision = revision or 'main'
    if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', repo):
        raise ValueError('HF ref must be owner/repo[@revision]')
    api_kind = 'datasets' if repo_type == 'dataset' else 'models'
    kind_label = 'hf_dataset' if repo_type == 'dataset' else 'hf'
    headers = {'User-Agent': 'rsi-assets'}
    token = _hf_token()
    if token:
        headers['Authorization'] = 'Bearer ' + token
    last_err = ''
    for endpoint, proxy in _hf_routes():
        try:
            opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
            url = f"{endpoint}/api/{api_kind}/{repo}/tree/{quote(revision, safe='')}?recursive=1"
            with opener.open(Request(url, headers=headers), timeout=25) as response:
                raw = json.load(response)
            if not isinstance(raw, list):
                continue
            entries = []
            total_bytes = 0
            for item in raw:
                if not isinstance(item, dict) or item.get('type') == 'directory':
                    continue
                path = item.get('path')
                if not path:
                    continue
                size = int(item.get('size') or (item.get('lfs') or {}).get('size') or 0)
                total_bytes += size
                entries.append({'path': path, 'size': size})
            entries.sort(key=lambda e: (-e['size'], e['path']))
            return {
                'status': 'ready',
                'kind': kind_label,
                'repo_type': repo_type,
                'list_only': True,
                'ref': ref,
                'repo': repo,
                'revision': revision,
                'endpoint': endpoint,
                'file_count': len(entries),
                'total_bytes': total_bytes,
                'truncated': len(entries) > max_entries,
                'files': entries[:max_entries],
                'checked_epoch': time.time(),
            }
        except Exception as exc:
            last_err = str(exc)[:200]
            continue
    return {
        'status': 'failed',
        'kind': kind_label,
        'list_only': True,
        'ref': ref,
        'error': f'HF list_files failed: {last_err or "all endpoints unreachable"}',
        'checked_epoch': time.time(),
    }


def _find_uv():
    """Resolve uv binary even when systemd/minimal SERVICE_ENV PATH omits conda/local bin."""
    env_uv = os.environ.get('RSI_UV_BIN')
    if env_uv and Path(env_uv).is_file() and os.access(env_uv, os.X_OK):
        return env_uv
    found = shutil.which('uv')
    if found:
        return found
    home = Path.home()
    candidates = [
        Path(sys.executable).resolve().parent / 'uv',
        home / '.local' / 'bin' / 'uv',
        home / '.cargo' / 'bin' / 'uv',
        home / 'miniconda3' / 'bin' / 'uv',
        home / 'mambaforge' / 'bin' / 'uv',
        home / 'anaconda3' / 'bin' / 'uv',
        Path('/usr/local/bin/uv'),
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _github_sha(repo, revision='HEAD'):
    """Resolve a public GitHub revision to an immutable commit SHA (REST API + git ls-remote fallback)."""
    from urllib.parse import quote
    from urllib.request import ProxyHandler, Request, build_opener
    proxy = os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    try:
        opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy}) if proxy else ProxyHandler())
        url = f"https://api.github.com/repos/{repo}/commits/{quote(revision, safe='')}"
        headers = {'User-Agent': 'rsi-assets', 'Accept': 'application/vnd.github+json'}
        token = os.environ.get('GITHUB_TOKEN')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        with _retry_transient(lambda: opener.open(Request(url, headers=headers), timeout=25), attempts=3, backoff=1.0) as response:
            sha = json.load(response).get('sha')
            if isinstance(sha, str) and re.fullmatch(r'[0-9a-fA-F]{40,64}', sha):
                return sha
    except Exception:
        pass
    # Fallback to git ls-remote (no 60 req/hr unauthenticated GitHub REST rate limit)
    try:
        git_bin = shutil.which('git')
        if not git_bin:
            return None
        env = dict(os.environ)
        env['GIT_TERMINAL_PROMPT'] = '0'
        if proxy:
            env.setdefault('HTTPS_PROXY', proxy)
            env.setdefault('https_proxy', proxy)
        done = subprocess.run(
            [git_bin, 'ls-remote', f'https://github.com/{repo}.git', revision],
            capture_output=True, text=True, timeout=25, env=env,
        )
        if done.returncode == 0:
            for line in (done.stdout or '').splitlines():
                parts = line.split()
                if parts and re.fullmatch(r'[0-9a-fA-F]{40,64}', parts[0]):
                    return parts[0]
    except Exception:
        pass
    return None


def _latest_kaggle_version(kind, ref):
    from rsi_agent.host_tools.sources import current_kernel_version, host_kaggle_api
    api = host_kaggle_api()
    if kind == 'kernel_output':
        version = _retry_transient(lambda: current_kernel_version(api, ref), attempts=3, backoff=1.5)
    elif kind == 'dataset':
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        def _fetch_ds():
            request = ApiGetDatasetRequest()
            request.owner_slug, request.dataset_slug = ref.split('/')
            with api.build_kaggle_client() as client:
                return client.datasets.dataset_api_client.get_dataset(request).current_version_number
        version = _retry_transient(_fetch_ds, attempts=3, backoff=1.5)
    else:
        from kagglesdk.models.types.model_api_service import ApiGetModelInstanceRequest, ModelFramework
        owner, model, framework, instance = ref.split('/')
        def _fetch_model():
            request = ApiGetModelInstanceRequest()
            request.owner_slug, request.model_slug, request.instance_slug = owner, model, instance
            request.framework = api.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
            with api.build_kaggle_client() as client:
                return client.models.model_api_client.get_model_instance(request).version_number
        version = _retry_transient(_fetch_model, attempts=3, backoff=1.5)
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
        if allowed_kinds is not None and kind not in allowed_kinds and not (kind == 'python_venv' and 'python' in allowed_kinds):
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
        if kind=='python_venv':
            output=workspace/'artifacts/public-assets/venvs'/request['id']
            result_path=workspace/'control/support-receipts/public_asset'/f"{request['id']}-download.json"
            result=_prepare_python_venv(ref,output,result_path,binding['deadline_epoch'],
                                        packages=request.get('packages'),
                                        workspace=workspace,python_version=request.get('python_version'),
                                        inherit_runtime_site=request.get('inherit_runtime_site'),
                                        exclude_packages=request.get('exclude_packages'))
            receipt.update(status=result['status'],result=result)
            receipt['ended_epoch']=time.time();save(record,receipt);save(response,receipt)
            return receipt
        if kind not in ('dataset','model','kernel_output','hf','hf_dataset','github') or not re.fullmatch(r'[A-Za-z0-9_.\-/@]+',ref) or '..' in ref.split('/') or ref.count('@')>1:
            raise ValueError('Use a Kaggle dataset/model/kernel_output reference, owner/repo[@revision] for hf/hf_dataset, or owner/repo[@revision] for github')
        if kind in ('hf', 'hf_dataset') and bool(request.get('list_files')):
            result = _hf_list_files(ref, repo_type='dataset' if kind == 'hf_dataset' else 'model')
            receipt.update(status=result['status'], result=result)
            receipt['ended_epoch'] = time.time()
            save(record, receipt)
            save(response, receipt)
            return receipt
        slug_name = ('hf-dataset__' + ref.replace('/', '__')) if kind == 'hf_dataset' else ref.replace('/', '__')
        base=workspace/'artifacts/public-assets'/slug_name
        _, download_ref, resolved, mode, latest_check, requested = _resolve_asset(
            kind, ref, request.get('version'), request.get('mode'))
        allow_pats = _normalize_globs(request.get('allow_patterns')) if kind in ('hf', 'hf_dataset') else []
        ignore_pats = _normalize_globs(request.get('ignore_patterns')) if kind in ('hf', 'hf_dataset') else []
        raw_kaggle_files = []
        if kind == 'dataset':
            if request.get('file_name'):
                raw_kaggle_files.append(request['file_name'])
            if request.get('files'):
                raw_kaggle_files.extend(request['files'] if isinstance(request['files'], list) else [request['files']])
        selected_files = _normalize_kaggle_files(raw_kaggle_files) if raw_kaggle_files else []
        pat_tag = _pattern_tag(allow_pats or selected_files, ignore_pats)
        version_dir = (f'{resolved}-{pat_tag}' if pat_tag else resolved) if resolved else None
        output=base/'versions'/version_dir if version_dir else base
        cache_reused=(output/'SOURCE.json').exists()
        result_path=workspace/'control/support-receipts/public_asset'/f"{request['id']}-download.json"
        environment=public_download_environment(kind)
        if allow_pats:
            environment['RSI_HF_ALLOW_PATTERNS'] = json.dumps(allow_pats)
        else:
            environment.pop('RSI_HF_ALLOW_PATTERNS', None)
        if ignore_pats:
            environment['RSI_HF_IGNORE_PATTERNS'] = json.dumps(ignore_pats)
        else:
            environment.pop('RSI_HF_IGNORE_PATTERNS', None)
        if selected_files:
            environment['RSI_KAGGLE_FILES'] = json.dumps(selected_files)
        else:
            environment.pop('RSI_KAGGLE_FILES', None)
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


def _shared_asset_cache_root():
    raw = os.environ.get('RSI_SHARED_ASSET_CACHE', '').strip()
    if raw:
        return Path(raw)
    hf_raw = os.environ.get('RSI_HF_SHARED_CACHE', '').strip()
    if hf_raw:
        return Path(hf_raw) / 'public-assets'
    return None


def _split_requirement_specs(raw):
    """Split comma/newline/whitespace-separated PyPI package specs while preserving version range commas and extras."""
    text = str(raw or '').strip()
    if not text:
        return []
    if '@' in text or '://' in text:
        return [text]
    parts = []
    buf = []
    depth = 0
    for i, ch in enumerate(text):
        if ch == '[':
            depth += 1
            buf.append(ch)
        elif ch == ']':
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in ('\n', ';'):
            tok = ''.join(buf).strip()
            if tok:
                parts.append(tok)
            buf = []
        elif depth == 0 and ch == ',':
            rest = text[i + 1:].lstrip()
            if rest and rest[0] in '<>=!~':
                buf.append(ch)
            else:
                tok = ''.join(buf).strip()
                if tok:
                    parts.append(tok)
                buf = []
        elif depth == 0 and ch in (' ', '\t'):
            rest = text[i + 1:].lstrip()
            cur = ''.join(buf).rstrip()
            if cur and rest and cur[-1] not in '<>=!~,' and rest[0] not in '<>=!~,':
                parts.append(cur)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tok = ''.join(buf).strip()
    if tok:
        parts.append(tok)
    return parts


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
    """Resolve one or more requested wheels (and optional lightweight deps) into a task-local overlay, reusing uv/shared caches."""
    output=Path(output);target=output/'files';output.mkdir(parents=True,exist_ok=True)
    try:
        raw_specs = _split_requirement_specs(ref)
        if not raw_specs:
            raise ValueError('PyPI package requirement is required')
        if len(raw_specs) > 1 and version:
            raise ValueError('Omit top-level version when passing multiple package requirements; pin each requirement directly')
        parsed = [_parse_python_requirement(spec, version if len(raw_specs) == 1 else None) for spec in raw_specs]
        req_names = [p[0] for p in parsed]
        requested_reqs = [p[1] for p in parsed]
        req_name = req_names[0]
        requested = requested_reqs[0] if len(requested_reqs) == 1 else ', '.join(requested_reqs)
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
        dep_args=['--no-deps']
        excluded=[]
        if include_deps:
            dep_args=[]
            raw_excludes=DEFAULT_PYTHON_DEP_EXCLUDES if exclude_packages is None else exclude_packages
            req_norms={re.sub('[-_.]+','-',n).lower() for n in req_names}
            excluded=[str(p).strip() for p in raw_excludes if str(p).strip() and re.sub('[-_.]+','-',str(p).strip()).lower() not in req_norms]
            if excluded:
                ex_file=output/'excludes.txt'
                ex_file.write_text('\n'.join(excluded)+'\n',encoding='utf-8')
                dep_args=['--excludes',str(ex_file)]
        # Optional shared overlay cache across sibling workspaces (zero symlinks via reflink copy)
        shared_root = _shared_asset_cache_root()
        shared_entry = None
        shared_cache_hit = False
        if shared_root is not None:
            key_blob = json.dumps({
                'reqs': sorted(requested_reqs), 'py_ver': str(py_ver or target_python),
                'include_deps': bool(include_deps), 'excluded': sorted(excluded),
            }, sort_keys=True)
            cache_key = hashlib.sha256(key_blob.encode('utf-8')).hexdigest()[:16]
            shared_entry = shared_root / 'python' / cache_key
            if (shared_entry / 'SOURCE.json').is_file() and (shared_entry / 'files').is_dir():
                target.mkdir(parents=True, exist_ok=True)
                subprocess.run(['cp', '-a', '--reflink=auto', str(shared_entry / 'files') + '/.', str(target)], check=True)
                shared_cache_hit = True
        if not shared_cache_hit:
            uv=_find_uv()
            if not uv:raise RuntimeError('uv is required by this Host deployment')
            if time.time()>=deadline:raise TimeoutError('Original asset preparation deadline exhausted')
            python_args=['--python-version',str(py_ver)] if py_ver else ['--python',target_python]
            command=[uv,'--no-config','pip','install',*python_args,'--target',str(target),
                *dep_args,'--no-build','--default-index',os.environ.get('UV_DEFAULT_INDEX','https://pypi.org/simple'),*requested_reqs]
            save(output/'COMMAND.json',{'argv':command,'deadline_epoch':deadline})
            with (output/'prepare.log').open('a') as log:
                done=subprocess.run(command,env=public_download_environment('python'),stdout=log,
                    stderr=subprocess.STDOUT,timeout=max(.1,deadline-time.time()))
            if done.returncode:raise RuntimeError('Python package preparation failed; inspect task-local prepare.log')
        distributions=list(importlib.metadata.distributions(path=[str(target)]))
        matched_primary = None
        for idx, (rname, _, vmatch) in enumerate(parsed):
            matching=[d for d in distributions if re.sub('[-_.]+','-',d.metadata['Name']).lower()==
                      re.sub('[-_.]+','-',rname).lower()]
            if len(matching)!=1:raise ValueError('Prepared package metadata is missing or ambiguous: ' + rname)
            if not vmatch(matching[0].version):
                raise ValueError('Prepared package version differs from the request: ' + rname)
            if idx == 0:
                matched_primary = matching[0]
        distribution=matched_primary
        files=[p for p in target.rglob('*') if p.is_file()]
        if shared_entry is not None and not shared_cache_hit and files:
            tmp_shared = shared_entry.parent / f'.{shared_entry.name}.{os.getpid()}.tmp'
            try:
                if tmp_shared.exists():
                    shutil.rmtree(tmp_shared, ignore_errors=True)
                (tmp_shared / 'files').mkdir(parents=True, exist_ok=True)
                subprocess.run(['cp', '-a', '--reflink=auto', str(target) + '/.', str(tmp_shared / 'files')], check=True)
                save(tmp_shared / 'SOURCE.json', {'status': 'ready', 'requested_requirements': requested_reqs, 'retrieved_epoch': time.time()})
                if not (shared_entry / 'SOURCE.json').is_file():
                    tmp_shared.replace(shared_entry)
                else:
                    shutil.rmtree(tmp_shared, ignore_errors=True)
            except (OSError, subprocess.CalledProcessError):
                shutil.rmtree(tmp_shared, ignore_errors=True)
        result={'status':'ready','kind':'python','requested_requirement':requested,
            'requested_requirements':requested_reqs,
            'resolved_version':distribution.version,'files_directory':str(target),'file_count':len(files),
            'bytes':sum(p.stat().st_size for p in files),'source_url':'https://pypi.org/project/'+req_name+'/'+distribution.version+'/',
            'requires_dist':distribution.requires or [],'dependencies_installed':bool(include_deps),
            'installed_distributions':sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions),
            'excluded_dependencies':excluded,
            'shared_cache_used':shared_cache_hit,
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


def _normalize_globs(value):
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise ValueError('Glob patterns must be a list of non-empty strings')
    cleaned = []
    for item in items:
        s = str(item or '').strip()
        if not s or '..' in s.split('/') or s.startswith('/'):
            raise ValueError(f'Invalid glob pattern: {item!r}')
        cleaned.append(s)
    return cleaned


def _pattern_tag(allow_patterns, ignore_patterns):
    if not allow_patterns and not ignore_patterns:
        return ''
    blob = json.dumps({'allow': sorted(allow_patterns), 'ignore': sorted(ignore_patterns)}, sort_keys=True)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:10]


def _prepare_python_venv(
    ref, output, result_path, deadline, *,
    packages=None, workspace=None, python_version=None,
    inherit_runtime_site=None, exclude_packages=None,
):
    """Create an isolated task-local uv virtualenv with zero external symlinks."""
    output = Path(output)
    venv_dir = output / 'venv'
    output.mkdir(parents=True, exist_ok=True)
    try:
        raw_pkgs = list(packages) if isinstance(packages, list) and packages else _split_requirement_specs(ref)
        if not raw_pkgs:
            raise ValueError('Provide at least one PyPI package requirement in ref or packages')
        parsed = [_parse_python_requirement(p) for p in raw_pkgs]
        req_names = [p[0] for p in parsed]
        requested_reqs = [p[1] for p in parsed]

        py_ver = python_version or os.environ.get('RSI_TARGET_PYTHON_VERSION')
        if py_ver and not re.fullmatch(r'3\.\d+(?:\.\d+)?', str(py_ver)):
            raise ValueError('python_version must be a Python 3 minor/patch version such as 3.12')
        base_python = os.environ.get('RSI_TARGET_PYTHON') or os.environ.get('RSI_CUDA_PYTHON') or sys.executable
        base_sites_raw = os.environ.get('RSI_BASE_SITE_PACKAGES', '')
        base_sites = [s.strip() for s in base_sites_raw.split(':') if s.strip() and Path(s.strip()).is_dir()]
        torch_sites_raw = os.environ.get('RSI_TORCH_SITE_PACKAGES', '')
        torch_sites = [s.strip() for s in re.split(r'[:,]+', torch_sites_raw) if s.strip() and Path(s.strip()).is_dir()]
        inherit = bool(base_sites or torch_sites) if inherit_runtime_site is None else bool(inherit_runtime_site)
        if inherit and torch_sites and not _site_has_package(base_sites, 'torch'):
            for ts in torch_sites:
                if ts not in base_sites:
                    base_sites.append(ts)

        source = output / 'SOURCE.json'
        if source.exists():
            previous = load(source)
            if (previous.get('requested_requirements') != requested_reqs
                    or (py_ver and previous.get('target_python_version') != str(py_ver))
                    or bool(previous.get('inherit_runtime_site')) != inherit):
                raise ValueError('Preserve the existing venv snapshot and use a new request ID')
            save(result_path, previous)
            return previous

        uv = _find_uv()
        if not uv:
            raise RuntimeError('uv is required by this Host deployment')
        if time.time() >= deadline:
            raise TimeoutError('Original asset preparation deadline exhausted')

        py_selector = base_python if (not py_ver or Path(base_python).exists()) else str(py_ver)
        venv_cmd = [uv, '--no-config', 'venv', '--python', py_selector, str(venv_dir)]
        with (output / 'prepare.log').open('a') as log:
            done_v = subprocess.run(venv_cmd, env=public_download_environment('python'), stdout=log,
                                    stderr=subprocess.STDOUT, timeout=max(.1, deadline - time.time()))
        if done_v.returncode:
            raise RuntimeError('uv venv creation failed; inspect task-local prepare.log')

        # Replace external symlink on venv/bin/python with a real file copy so workspace_copy has 0 external symlinks
        py_bin = venv_dir / 'bin/python'
        if py_bin.is_symlink():
            real_py = py_bin.resolve()
            py_bin.unlink()
            shutil.copy2(real_py, py_bin)

        dep_args = []
        excluded = []
        if inherit:
            if exclude_packages is None:
                # Only exclude core packages that are ACTUALLY present in inherited base_sites (fixes F-01 missing torch)
                raw_excludes = [p for p in DEFAULT_PYTHON_DEP_EXCLUDES if _site_has_package(base_sites, p)]
            else:
                raw_excludes = exclude_packages
            req_norms = {re.sub('[-_.]+', '-', n).lower() for n in req_names}
            excluded = [str(p).strip() for p in raw_excludes if str(p).strip() and re.sub('[-_.]+', '-', str(p).strip()).lower() not in req_norms]
            if excluded:
                ex_file = output / 'excludes.txt'
                ex_file.write_text('\n'.join(excluded) + '\n', encoding='utf-8')
                dep_args = ['--excludes', str(ex_file)]
        elif exclude_packages:
            req_norms = {re.sub('[-_.]+', '-', n).lower() for n in req_names}
            excluded = [str(p).strip() for p in exclude_packages if str(p).strip() and re.sub('[-_.]+', '-', str(p).strip()).lower() not in req_norms]
            if excluded:
                ex_file = output / 'excludes.txt'
                ex_file.write_text('\n'.join(excluded) + '\n', encoding='utf-8')
                dep_args = ['--excludes', str(ex_file)]

        install_cmd = [
            uv, '--no-config', 'pip', 'install', '--python', str(py_bin),
            *dep_args, '--no-build', '--default-index',
            os.environ.get('UV_DEFAULT_INDEX', 'https://pypi.org/simple'), *requested_reqs,
        ]
        save(output / 'COMMAND.json', {'venv_argv': venv_cmd, 'install_argv': install_cmd, 'deadline_epoch': deadline})
        with (output / 'prepare.log').open('a') as log:
            done_i = subprocess.run(install_cmd, env=public_download_environment('python'), stdout=log,
                                    stderr=subprocess.STDOUT, timeout=max(.1, deadline - time.time()))
        if done_i.returncode:
            raise RuntimeError('Python venv package install failed; inspect task-local prepare.log')

        site_dirs = sorted(venv_dir.glob('lib/python*/site-packages'))
        site_dir = site_dirs[0] if site_dirs else (venv_dir / 'lib/site-packages')
        if inherit and base_sites and site_dir.is_dir():
            (site_dir / 'rsi_base_fallback.pth').write_text('\n'.join(base_sites) + '\n', encoding='utf-8')

        distributions = list(importlib.metadata.distributions(path=[str(site_dir)])) if site_dir.is_dir() else []
        installed = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions)
        files = [p for p in venv_dir.rglob('*') if p.is_file()]
        runtime_caps = _probe_venv_capabilities(py_bin)
        result = {
            'status': 'ready',
            'kind': 'python_venv',
            'requested_requirements': requested_reqs,
            'python_executable': str(py_bin),
            'venv_directory': str(venv_dir),
            'site_packages': str(site_dir),
            'inherit_runtime_site': inherit,
            'inherited_site_paths': base_sites if inherit else [],
            'excluded_dependencies': excluded,
            'installed_distributions': installed,
            'runtime_capabilities': runtime_caps,
            'file_count': len(files),
            'bytes': sum(p.stat().st_size for p in files),
            'target_runtime_validation': 'probed' if runtime_caps.get('probed') else 'not_run',
            'usage': 'Execute scripts directly with workspace_relative_python (or python_executable); check runtime_capabilities.has_torch/torch_cuda before GPU runs.',
            'retrieved_epoch': time.time(),
        }
        if py_ver:
            result['target_python_version'] = str(py_ver)
        if workspace is not None and py_bin.resolve().is_relative_to(Path(workspace).resolve()):
            result['workspace_relative_python'] = str(py_bin.resolve().relative_to(Path(workspace).resolve()))
            result['workspace_relative_directory'] = str(venv_dir.resolve().relative_to(Path(workspace).resolve()))
        save(source, result)
        save(result_path, result)
        return result
    except Exception as error:
        result = {'status': 'failed', 'kind': 'python_venv', 'ref': ref, 'error_type': type(error).__name__,
                  'error': str(error)[:300], 'partial_directory': str(output)}
        save(result_path, result)
        return result


def _download_hf(ref, output, result_path, repo_type='model', allow_patterns=None, ignore_patterns=None):
    output = Path(output); data = output / 'files'
    kind_label = 'hf_dataset' if repo_type == 'dataset' else 'hf'
    try:
        output.mkdir(parents=True, exist_ok=True)
        repo, _, revision = ref.partition('@')
        if not re.fullmatch(r'[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+', repo):
            raise ValueError('HF ref must be owner/repo[@revision]')
        allow_pats = _normalize_globs(allow_patterns if allow_patterns is not None else json.loads(os.environ.get('RSI_HF_ALLOW_PATTERNS', '[]')))
        ignore_pats = _normalize_globs(ignore_patterns if ignore_patterns is not None else json.loads(os.environ.get('RSI_HF_IGNORE_PATTERNS', '[]')))
        pat_tag = _pattern_tag(allow_pats, ignore_pats)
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
        cache_key = f'{kind_label}:{repo}@{resolved}' + (f'#{pat_tag}' if pat_tag else '')
        cached = index.get(cache_key) if pat_tag else index.get(f'{kind_label}:{repo}@{resolved}')
        if cached:
            source = Path(cached['files_directory'])
            if not source.is_dir(): raise ValueError('Prepared HF cache is missing')
            subprocess.run(['cp', '-a', '--reflink=auto', str(source)+'/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if not files: raise ValueError('Prepared HF cache is empty')
            result = {'status':'ready', 'kind':kind_label, 'repo_type':repo_type, 'ref':ref, 'repo':repo,
                      'revision':revision, 'resolved_version':resolved, 'files_directory':str(data),
                      'allow_patterns':allow_pats, 'ignore_patterns':ignore_pats,
                      'file_count':len(files), 'bytes':sum(p.stat().st_size for p in files),
                      'prepared_cache_used':True, 'source_url':source_url,
                      'retrieved_epoch':time.time()}
            save(output/'SOURCE.json',result);save(result_path,result);return

        # Optional persistent shared HF cache (resumable across runs & tasks, zero duplicate multi-GB downloads)
        shared_root = os.environ.get('RSI_HF_SHARED_CACHE', '').strip()
        shared_entry = None
        if shared_root:
            ver_slug = f'{resolved}-{pat_tag}' if pat_tag else resolved
            shared_entry = Path(shared_root) / kind_label / repo.replace('/', '__') / ver_slug
            if (shared_entry / 'SOURCE.json').is_file() and (shared_entry / 'files').is_dir():
                subprocess.run(['cp', '-a', '--reflink=auto', str(shared_entry / 'files') + '/.', str(data)], check=True)
                files = [p for p in data.rglob('*') if p.is_file()]
                if files:
                    result = {'status': 'ready', 'kind': kind_label, 'repo_type': repo_type, 'ref': ref, 'repo': repo,
                              'revision': revision or 'main', 'resolved_version': resolved, 'files_directory': str(data),
                              'allow_patterns': allow_pats, 'ignore_patterns': ignore_pats,
                              'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                              'shared_cache_used': True, 'source_url': source_url,
                              'retrieved_epoch': time.time()}
                    save(output / 'SOURCE.json', result); save(result_path, result); return
            (shared_entry / 'files').mkdir(parents=True, exist_ok=True)
            dl_target = shared_entry / 'files'
        else:
            dl_target = data

        last_err = ''
        used_endpoint = None
        token = _hf_token()
        routes = _hf_routes()
        for pass_idx in range(2):
            for endpoint, route_proxy in routes:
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
                for pat in allow_pats:
                    command += ['--include', pat]
                for pat in ignore_pats:
                    command += ['--exclude', pat]
                command += ['--local-dir', str(dl_target), '--revision', resolved]
                proc = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=4 * 3600)
                if proc.returncode == 0:
                    used_endpoint = endpoint
                    break
                last_err = (proc.stderr or proc.stdout)[-300:]
            if used_endpoint is not None:
                break
            if pass_idx == 0:
                dl_bytes = sum(p.stat().st_size for p in dl_target.rglob('*') if p.is_file()) if dl_target.is_dir() else 0
                save(result_path, {
                    'status': 'running', 'kind': kind_label, 'ref': ref, 'repo': repo,
                    'attempt': pass_idx + 1, 'downloaded_bytes': dl_bytes, 'last_error': last_err[:160],
                })
                time.sleep(1.5)
        if used_endpoint is None:
            raise RuntimeError('hf download failed: ' + last_err)
        if shared_entry is not None:
            files_shared = [p for p in dl_target.rglob('*') if p.is_file()]
            if not files_shared:
                raise ValueError('Empty HF download')
            save(shared_entry / 'SOURCE.json', {
                'status': 'ready', 'kind': kind_label, 'repo': repo, 'resolved_version': resolved,
                'allow_patterns': allow_pats, 'ignore_patterns': ignore_pats,
                'download_endpoint': used_endpoint, 'file_count': len(files_shared),
                'bytes': sum(p.stat().st_size for p in files_shared), 'retrieved_epoch': time.time(),
            })
            subprocess.run(['cp', '-a', '--reflink=auto', str(dl_target) + '/.', str(data)], check=True)
        files = [p for p in data.rglob('*') if p.is_file()]
        if not files:
            raise ValueError('Empty HF download')
        result = {'status': 'ready', 'kind': kind_label, 'repo_type': repo_type, 'ref': ref, 'repo': repo,
                  'revision': revision or 'main', 'resolved_version': resolved, 'files_directory': str(data),
                  'allow_patterns': allow_pats, 'ignore_patterns': ignore_pats,
                  'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                  'source_url': source_url, 'download_endpoint': used_endpoint,
                  'shared_cache_used': bool(shared_entry is not None),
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
        shared_root = _shared_asset_cache_root()
        shared_entry = (shared_root / 'github' / repo.replace('/', '__') / resolved) if shared_root is not None else None
        if shared_entry is not None and (shared_entry / 'SOURCE.json').is_file() and (shared_entry / 'files').is_dir():
            subprocess.run(['cp', '-a', '--reflink=auto', str(shared_entry / 'files') + '/.', str(data)], check=True)
            files = [p for p in data.rglob('*') if p.is_file()]
            if files:
                result = {'status': 'ready', 'kind': 'github', 'ref': ref, 'repo': repo,
                          'revision': revision or 'HEAD', 'resolved_version': resolved, 'files_directory': str(data),
                          'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                          'shared_cache_used': True, 'source_url': 'https://github.com/' + repo,
                          'license': 'see repository license notices before redistribution',
                          'retrieved_epoch': time.time()}
                save(output / 'SOURCE.json', result); save(result_path, result); return
        proxy = os.environ.get('RSI_PUBLIC_PROXY') or os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
        opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy}) if proxy else ProxyHandler())
        headers = {'User-Agent': 'rsi-assets'}
        token = os.environ.get('GITHUB_TOKEN')
        if token:
            headers['Authorization'] = 'Bearer ' + token
        archive_path = raw / 'repo.tar.gz'
        archive_part = raw / 'repo.tar.gz.part'
        def _fetch_tarball():
            with opener.open(Request(f'https://codeload.github.com/{repo}/tar.gz/{resolved}', headers=headers), timeout=300) as resp, \
                    archive_part.open('wb') as stream:
                shutil.copyfileobj(resp, stream)
            os.replace(archive_part, archive_path)
        _retry_transient(_fetch_tarball, attempts=3, backoff=1.5)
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
        if shared_entry is not None:
            tmp_shared = shared_entry.parent / f'.{shared_entry.name}.{os.getpid()}.tmp'
            try:
                if tmp_shared.exists():
                    shutil.rmtree(tmp_shared, ignore_errors=True)
                (tmp_shared / 'files').mkdir(parents=True, exist_ok=True)
                subprocess.run(['cp', '-a', '--reflink=auto', str(data) + '/.', str(tmp_shared / 'files')], check=True)
                save(tmp_shared / 'SOURCE.json', {'status': 'ready', 'repo': repo, 'resolved_version': resolved, 'retrieved_epoch': time.time()})
                if not (shared_entry / 'SOURCE.json').is_file():
                    tmp_shared.replace(shared_entry)
                else:
                    shutil.rmtree(tmp_shared, ignore_errors=True)
            except (OSError, subprocess.CalledProcessError):
                shutil.rmtree(tmp_shared, ignore_errors=True)
        result = {'status': 'ready', 'kind': 'github', 'ref': ref, 'repo': repo,
                  'revision': revision or 'HEAD', 'resolved_version': resolved, 'files_directory': str(data),
                  'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
                  'original_archives': [str(archive_path)], 'source_url': 'https://github.com/' + repo,
                  'shared_cache_used': False,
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
                resp = _retry_transient(
                    lambda: client.kernels.kernels_api_client.list_kernel_session_output(req),
                    attempts=3, backoff=1.5,
                )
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
            def _dl_one(_url=url, _target=target):
                with opener.open(Request(_url, headers={'User-Agent': 'rsi-assets'}), timeout=300) as dl, \
                        _target.open('wb') as out_f:
                    shutil.copyfileobj(dl, out_f)
            _retry_transient(_dl_one, attempts=3, backoff=1.5)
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


def _normalize_kaggle_files(raw):
    items = []
    seen = set()
    for val in (raw or []):
        s = str(val or '').strip().replace('\\', '/')
        if not s:
            continue
        if s.startswith('/') or Path(s).is_absolute():
            raise ValueError(f'Unsafe Kaggle file path: {val!r}')
        while s.startswith('./'):
            s = s[2:]
        if not s:
            continue
        p = Path(s)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError(f'Unsafe Kaggle file path: {val!r}')
        norm = p.as_posix()
        if norm not in seen:
            seen.add(norm)
            items.append(norm)
    return items


def _record_cache_entry(cache_key, entry):
    try:
        CACHE_INDEX.parent.mkdir(parents=True, exist_ok=True)
        index = load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        if not isinstance(index, dict):
            index = {}
        index[cache_key] = entry
        tmp = CACHE_INDEX.with_suffix(f'.tmp.{os.getpid()}')
        tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(tmp, CACHE_INDEX)
    except OSError:
        pass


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
        selected_files = _normalize_kaggle_files(json.loads(os.environ.get('RSI_KAGGLE_FILES', '[]'))) if kind == 'dataset' else []
        if (output/'SOURCE.json').exists():
            cached=load(output/'SOURCE.json')
            if resolved and cached.get('resolved_version')!=resolved:
                raise ValueError('Cached version is unknown or different; preserve it and use a new snapshot')
            save(result_path,cached);return
        raw.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
        index=load(CACHE_INDEX) if CACHE_INDEX.exists() else {}
        cache_key = f'{kind}:{ref}' if not selected_files else f'{kind}:{ref}:files=' + ','.join(selected_files)
        cached=index.get(cache_key)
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
                    'selected_files':selected_files,
                    'prepared_cache_used':True,'original_archives':[],
                    'retrieved_epoch':time.time()}
            save(output/'SOURCE.json',result);save(result_path,result);return
        api=host_kaggle_api()
        if kind=='dataset' and selected_files:
            ds_ref = '/'.join(parts[:2]) if len(parts) >= 2 else ref
            data_root = data.resolve()
            archives = []
            for idx, fname in enumerate(selected_files):
                sub_raw = raw / f'file_{idx}'
                if sub_raw.exists():
                    shutil.rmtree(sub_raw)
                sub_raw.mkdir(parents=True, exist_ok=True)
                _retry_transient(
                    lambda f=fname, d=sub_raw: api.dataset_download_file(ds_ref, f, path=str(d), force=True, quiet=True),
                    attempts=4,
                    backoff=2.0,
                )
                got = [p for p in sub_raw.iterdir() if p.is_file() and not p.name.endswith('.kaggle-partial')]
                if not got:
                    raise ValueError(f'No file downloaded for {fname}')
                src_file = got[0]
                target = (data / fname).resolve()
                if not target.is_relative_to(data_root) or target == data_root:
                    raise ValueError(f'Unsafe extracted path for {fname}')
                target.parent.mkdir(parents=True, exist_ok=True)
                if src_file.suffix == '.zip' and zipfile.is_zipfile(src_file) and not target.name.endswith('.zip'):
                    archives.append(str(src_file))
                    extract_dir = sub_raw / 'unpacked'
                    extract_dir.mkdir(exist_ok=True)
                    with zipfile.ZipFile(src_file) as archive:
                        archive.extractall(extract_dir)
                    unpacked = extract_dir / Path(fname).name
                    if not unpacked.is_file():
                        cands = [p for p in extract_dir.rglob('*') if p.is_file()]
                        if not cands:
                            raise ValueError(f'Empty archive for {fname}')
                        unpacked = cands[0]
                    shutil.copy2(unpacked, target)
                else:
                    shutil.copy2(src_file, target)
        else:
            if kind=='dataset':
                _retry_transient(lambda: api.dataset_download_files(ref,str(raw),quiet=True,unzip=False),attempts=3,backoff=2.0)
            else:
                _retry_transient(lambda: api.model_instance_version_download(ref,str(raw),quiet=True,untar=False),attempts=3,backoff=2.0)
            archives=[p for p in raw.iterdir() if p.is_file() and not p.name.endswith('.kaggle-partial')]
            if not archives:raise ValueError('No downloaded archive')
            for p in archives:
                if zipfile.is_zipfile(p):
                    with zipfile.ZipFile(p) as archive:archive.extractall(data)
                elif tarfile.is_tarfile(p):
                    with tarfile.open(p) as archive:archive.extractall(data,filter='data')
                else:raise ValueError('Unrecognized public archive')
        files=[p for p in data.rglob('*') if p.is_file()]
        if not files:raise ValueError('Empty extracted asset')
        source_url = f'https://www.kaggle.com/datasets/{"/".join(parts[:2])}' if kind == 'dataset' and len(parts) >= 2 else ref
        result={'status':'ready','kind':kind,'ref':ref,'resolved_version':resolved,'files_directory':str(data),'file_count':len(files),
                'bytes':sum(p.stat().st_size for p in files),'original_archives':[str(p) for p in archives],
                'selected_files':selected_files,'source_url':source_url,
                'retrieved_epoch':time.time()}
        save(output/'SOURCE.json',result)
        _record_cache_entry(cache_key, {'files_directory': str(data.resolve()), 'version': resolved, 'source_url': source_url})
    except Exception as error:
        response=getattr(error,'response',None)
        headers=getattr(response,'headers',None) if response is not None else getattr(error,'headers',None)
        result={'status':'failed','kind':kind,'ref':ref,'error_type':type(error).__name__,
                'error':str(error)[:300],
                'http_status':getattr(response,'status_code',getattr(error,'code',None)),
                'retry_after':(headers or {}).get('Retry-After')}
    save(result_path,result)


if __name__=='__main__':
    environment = public_download_environment(sys.argv[1])
    os.environ.clear()
    os.environ.update(environment)
    download(*sys.argv[1:])
