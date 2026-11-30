"""Handle public-asset requests, versions, and receipts."""

import json
import os
from pathlib import Path
import re
import shutil as shutil
import subprocess
import sys
import time

from rsi_agent.host_tools import assets_github, assets_huggingface, assets_kaggle
from rsi_agent.host_tools.assets_cache import _retry_transient as _retry_transient
from rsi_agent.host_tools.assets_cache import public_download_environment
from rsi_agent.host_tools.assets_github import _download_github as _download_github, _github_sha as _github_sha
from rsi_agent.host_tools.assets_huggingface import (
    _download_hf as _download_hf,
    _hf_list_files as _hf_list_files,
    _hf_sha as _hf_sha,
)
from rsi_agent.host_tools.assets_kaggle import (
    _latest_kaggle_version as _latest_kaggle_version,
    _normalize_kaggle_files as _normalize_kaggle_files,
)
from rsi_agent.host_tools.assets_python import (
    _find_uv as _find_uv,
    _parse_python_requirement as _parse_python_requirement,
    _prepare_python,
    _prepare_python_venv,
    _split_requirement_specs as _split_requirement_specs,
)
from rsi_agent.host_tools.io import load, save
from rsi_agent.host_tools.policy import _begin, policy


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
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else assets_huggingface._hf_sha(base_ref, revision, repo_type=repo_type)
        if not resolved: raise ValueError('HF revision lookup failed; cached version is not confirmed current')
        download_ref = base_ref+'@'+resolved
    elif kind == 'github':
        revision = requested or 'HEAD'
        resolved = revision if re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else assets_github._github_sha(base_ref, revision)
        if not resolved: raise ValueError('GitHub revision lookup failed; cached version is not confirmed current')
        download_ref = base_ref+'@'+resolved
    else:
        resolved = requested or assets_kaggle._latest_kaggle_version(kind, base_ref)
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
            result = assets_huggingface._hf_list_files(ref, repo_type='dataset' if kind == 'hf_dataset' else 'model')
            receipt.update(status=result['status'], result=result)
            receipt['ended_epoch'] = time.time()
            save(record, receipt)
            save(response, receipt)
            return receipt
        slug_name = ('hf-dataset__' + ref.replace('/', '__')) if kind == 'hf_dataset' else ref.replace('/', '__')
        base=workspace/'artifacts/public-assets'/slug_name
        _, download_ref, resolved, mode, latest_check, requested = _resolve_asset(
            kind, ref, request.get('version'), request.get('mode'))
        allow_pats = assets_huggingface._normalize_globs(request.get('allow_patterns')) if kind in ('hf', 'hf_dataset') else []
        ignore_pats = assets_huggingface._normalize_globs(request.get('ignore_patterns')) if kind in ('hf', 'hf_dataset') else []
        raw_kaggle_files = []
        if kind == 'dataset':
            if request.get('file_name'):
                raw_kaggle_files.append(request['file_name'])
            if request.get('files'):
                raw_kaggle_files.extend(request['files'] if isinstance(request['files'], list) else [request['files']])
        selected_files = assets_kaggle._normalize_kaggle_files(raw_kaggle_files) if raw_kaggle_files else []
        pat_tag = assets_huggingface._pattern_tag(allow_pats or selected_files, ignore_pats)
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


def download(kind, ref, output, result_path):
    if kind in ('hf', 'hf_dataset'):
        repo_type = 'dataset' if kind == 'hf_dataset' else 'model'
        return assets_huggingface._download_hf(ref, output, result_path, repo_type=repo_type)
    if kind == 'github':
        return assets_github._download_github(ref, output, result_path)
    if kind in ('kernel', 'kernel_output'):
        return assets_kaggle._download_kernel_output(ref, output, result_path)
    return assets_kaggle.download_asset(kind, ref, output, result_path)


if __name__=='__main__':
    environment = public_download_environment(sys.argv[1])
    os.environ.clear()
    os.environ.update(environment)
    download(*sys.argv[1:])
