"""Resolve Kaggle asset versions and retrieve datasets, models, and kernel outputs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from rsi_agent.host_tools import assets_cache
from rsi_agent.host_tools.assets_cache import _record_cache_entry, _retry_transient
from rsi_agent.host_tools.io import load, save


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
        index = load(assets_cache.CACHE_INDEX) if assets_cache.CACHE_INDEX.exists() else {}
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


def download_asset(kind, ref, output, result_path):
    import tarfile
    import zipfile

    from rsi_agent.host_tools.sources import host_kaggle_api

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
        index=load(assets_cache.CACHE_INDEX) if assets_cache.CACHE_INDEX.exists() else {}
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
