"""Resolve Hugging Face revisions and retrieve files and snapshots."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from rsi_agent.host_tools import assets_cache
from rsi_agent.host_tools.io import load, save

HF_CLI = os.environ.get('HF_CLI', str(Path(sys.executable).parent / 'hf'))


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
        index = load(assets_cache.CACHE_INDEX) if assets_cache.CACHE_INDEX.exists() else {}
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
