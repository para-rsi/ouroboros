"""Prepare task-local Python packages and uv environments."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from rsi_agent.host_tools.assets_cache import _shared_asset_cache_root, public_download_environment
from rsi_agent.host_tools.io import load, save

DEFAULT_PYTHON_DEP_EXCLUDES = (
    'torch', 'torchvision', 'torchaudio', 'triton',
    'numpy', 'scipy', 'pandas', 'scikit-learn',
)


_DIST_IMPORT_MAP = {'scikit-learn': 'sklearn'}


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
