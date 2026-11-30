"""Resolve GitHub commits and stage their source archives."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from rsi_agent.host_tools import assets_cache
from rsi_agent.host_tools.assets_cache import _retry_transient, _shared_asset_cache_root
from rsi_agent.host_tools.io import load, save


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
        index = load(assets_cache.CACHE_INDEX) if assets_cache.CACHE_INDEX.exists() else {}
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
