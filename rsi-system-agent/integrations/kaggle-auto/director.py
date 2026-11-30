"""Task-local S/I/D control using native CLI sessions and Host namespaces.

Research choices live in role instructions. This module owns dispatch identity,
isolated workspaces, one deadline/ledger, returns, and explicit final selection.
"""
import argparse
import copy
import csv
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

from rsi_agent.bridge import METHOD_VERSIONS, execution_policy, process_identity, read_json, write_json
from rsi_agent.director_budget import ModelBudget, optional_limit
from rsi_agent.director_native import host_cli_command, terminate_host_tree
from rsi_agent.director_outcomes import outcome_tags
from rsi_agent.harnesses.base import load_harness
from rsi_agent.mcp_binding import prepare as prepare_mcp
from rsi_agent.plugins.plugin_api import PluginManager
from rsi_agent.plugins.transport_recovery import (
    classify_interruption as native_recovery_reason,
    defer_transport_retry,
    native_retry_session,
    native_session,
    transport_retry_only,
)

HERE = Path(__file__).resolve().parent
ROLE_VERSION = 'director-executor-v17'
TERMINAL = {'completed', 'refuted', 'failed', 'blocked', 'budget_exhausted', 'stopped'}
LARGE_WORKSPACE_FILE_BYTES = 64 * 1024 * 1024
DEFAULT_DIRECTOR_SESSION_MAX_INPUT_TOKENS = 500_000
DEFAULT_DIRECTOR_SESSION_MAX_WINDOW_FRACTION = 0.60
DEFAULT_DIRECTOR_SESSION_MAX_TURNS = 64
DEFAULT_DIRECTOR_COMPACTION_LOOP_LIMIT = 2
TASK_FIELDS = {'id', 'question', 'hypothesis', 'startpoint', 'metrics', 'rules',
               'budget', 'return_conditions', 'boundaries'}
RETURN_FIELDS = {'schema_version', 'task_id', 'status', 'conclusion', 'reason',
                 'evidence_level', 'evaluation', 'negative_findings', 'artifacts', 'raw_records', 'candidate'}


def _find_codex_rollout_file(workspace, session_id):
    """Locate the active Codex rollout JSONL file for session_id under workspace/.agent-home/sessions."""
    if not workspace or not session_id:
        return None
    sess_dir = Path(workspace) / '.agent-home' / 'sessions'
    if not sess_dir.is_dir():
        return None
    needle = str(session_id)
    matches = []
    try:
        for path in sess_dir.rglob('*.jsonl'):
            if needle in path.name and path.is_file():
                try:
                    matches.append((path.stat().st_mtime_ns, path))
                except OSError:
                    continue
    except OSError:
        return None
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[0][1]


def _inspect_codex_rollout(rollout_path):
    """Extract compaction count and single-request context token stats from a Codex rollout JSONL."""
    info = {
        'rollout_path': str(rollout_path) if rollout_path else None,
        'compaction_count': 0,
        'last_input_tokens': None,
        'max_input_tokens': None,
        'model_context_window': None,
    }
    if not rollout_path:
        return info
    path = Path(rollout_path)
    if not path.is_file():
        return info
    try:
        raw_lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return info
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get('type')
        payload = ev.get('payload') if isinstance(ev.get('payload'), dict) else {}
        p_type = payload.get('type')
        if ev_type == 'compacted' or p_type in ('compacted', 'context_compacted'):
            info['compaction_count'] += 1
        elif p_type == 'token_count' and isinstance(payload.get('info'), dict):
            tinfo = payload['info']
            cw = tinfo.get('model_context_window')
            if isinstance(cw, int) and cw > 0:
                info['model_context_window'] = cw
            lu = tinfo.get('last_token_usage')
            if isinstance(lu, dict):
                inp = lu.get('input_tokens')
                # Ignore Codex's synthetic post-compaction 0-input marker so real context length is preserved.
                if isinstance(inp, int) and inp > 0:
                    info['last_input_tokens'] = inp
                    if info['max_input_tokens'] is None or inp > info['max_input_tokens']:
                        info['max_input_tokens'] = inp
    return info


def _is_codex_compaction_error(evidence_dir):
    """Detect Codex remote compaction failure in native evidence events/RESULT."""
    if not evidence_dir:
        return False
    root = Path(evidence_dir)
    for fname in ('RESULT.json', 'events.jsonl'):
        p = root / fname
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding='utf-8', errors='replace').lower()
        except OSError:
            continue
        if 'remote compact' in text or 'error running remote compact' in text:
            return True
    return False


def _live_codex_session_id(evidence_dir, fallback_session=None):
    """Resolve live Codex thread/session ID from EXIT/NATIVE_SESSION or streaming events.jsonl."""
    if evidence_dir:
        resolved = native_session(evidence_dir)
        if resolved:
            return resolved
        ev_path = Path(evidence_dir) / 'events.jsonl'
        if ev_path.is_file():
            try:
                with ev_path.open('r', encoding='utf-8', errors='replace') as fh:
                    for idx, line in enumerate(fh):
                        if idx >= 32:
                            break
                        if 'thread.started' not in line:
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(ev, dict) and ev.get('type') == 'thread.started' and ev.get('thread_id'):
                            return str(ev['thread_id'])
            except OSError:
                pass
    return fallback_session


def _file_sha256_full(path):
    try:
        target = Path(path)
        if not target.is_file():
            return None
        digest = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(65536), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _file_sha256_prefix(path):
    full = _file_sha256_full(path)
    return full[:16] if full else None


_EXCLUDED_BUNDLE_NAMES = frozenset({
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
    'MID.json', 'MID_FEEDBACK.json',
})


def _bundle_dir_stat_sig(bundle_dir):
    """Fast metadata-only tree signature (zero file reads) detecting in-place edits inside a bundle dir."""
    try:
        root = Path(bundle_dir).resolve()
        if not root.is_dir():
            return None
        digest = hashlib.sha256()
        for p in sorted(root.rglob('*')):
            rel_parts = p.relative_to(root).parts
            if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                continue
            if p.is_symlink():
                try:
                    if not p.resolve(strict=False).is_relative_to(root):
                        continue
                except OSError:
                    continue
            if not p.is_file():
                continue
            st = p.stat()
            digest.update(f'{p.relative_to(root).as_posix()}\0{st.st_size}\0{st.st_mtime_ns}\0'.encode('utf-8'))
        return digest.hexdigest()
    except OSError:
        return None


def _bundle_dir_sha256(bundle_dir):
    """Match Host rsi_ml.mid_publisher._compute_bundle_fingerprint byte-for-byte."""
    try:
        root = Path(bundle_dir).resolve()
        if not root.is_dir():
            return None
        digest = hashlib.sha256()
        for p in sorted(root.rglob('*')):
            rel_parts = p.relative_to(root).parts
            if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                continue
            if p.is_symlink():
                try:
                    if not p.resolve(strict=False).is_relative_to(root):
                        continue
                except OSError:
                    continue
            if not p.is_file():
                continue
            digest.update(p.relative_to(root).as_posix().encode('utf-8'))
            digest.update(b'\0')
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            digest.update(b'\0')
        return digest.hexdigest()
    except OSError:
        return None


def _bundle_zip_sha256(zip_path):
    """Compute Host-identical bundle directory fingerprint from a frozen Type C .zip without unpacking."""
    try:
        target = Path(zip_path)
        if not target.is_file() or target.suffix.lower() != '.zip':
            return None
        with zipfile.ZipFile(target, 'r') as zf:
            members = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # Skip symlinks stored inside zip archives (Unix mode S_IFLNK = 0o120000).
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    continue
                raw_parts = tuple(part for part in info.filename.replace('\\', '/').split('/') if part and part != '.')
                if not raw_parts or '..' in raw_parts:
                    continue
                members.append((raw_parts, info))
            if not members:
                return None
            all_paths = {parts for parts, _ in members}
            has_root_km = ('kernel-metadata.json',) in all_paths or ('notebook', 'kernel-metadata.json') in all_paths
            strip_prefix = False
            if not has_root_km:
                tops = {parts[0] for parts, _ in members}
                if len(tops) == 1 and all(len(parts) >= 2 for parts, _ in members):
                    top = next(iter(tops))
                    if (top, 'kernel-metadata.json') in all_paths or (top, 'notebook', 'kernel-metadata.json') in all_paths:
                        strip_prefix = True
            filtered = []
            for parts, info in members:
                rel_parts = parts[1:] if strip_prefix else parts
                if not rel_parts or any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                    continue
                filtered.append((rel_parts, info))
            if not filtered:
                return None
            # Sort by path parts tuple to match Path.rglob('*') ordering identically.
            filtered.sort(key=lambda item: item[0])
            digest = hashlib.sha256()
            for rel_parts, info in filtered:
                digest.update('/'.join(rel_parts).encode('utf-8'))
                digest.update(b'\0')
                with zf.open(info, 'r') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                digest.update(b'\0')
            return digest.hexdigest()
    except (OSError, zipfile.BadZipFile):
        return None


def _freeze_bundle_dir_to_zip(src_dir, target_zip, *, allow_readonly_symlinks=False, forbidden_symlink_roots=()):
    """Freeze a Type C bundle directory into a deterministic submittable .zip matching _bundle_dir_sha256."""
    root = Path(src_dir).resolve()
    if not root.is_dir():
        raise ValueError(f'Bundle directory does not exist: {src_dir}')
    forbidden = [Path(p).resolve() for p in (forbidden_symlink_roots or ())]
    target_zip = Path(target_zip)
    target_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_zip.with_name(f'.{target_zip.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(root.rglob('*')):
                rel_parts = p.relative_to(root).parts
                if any(part in _EXCLUDED_BUNDLE_NAMES for part in rel_parts):
                    continue
                if p.is_symlink():
                    try:
                        resolved = p.resolve(strict=False)
                    except OSError:
                        continue
                    if any(resolved.is_relative_to(fb) for fb in forbidden):
                        raise ValueError(f'Symlink targets forbidden root: {p}')
                    if not resolved.is_relative_to(root):
                        if allow_readonly_symlinks:
                            continue
                        raise ValueError(f'External symlink inside bundle directory: {p}')
                if not p.is_file():
                    continue
                arcname = p.relative_to(root).as_posix()
                info = zipfile.ZipInfo(filename=arcname, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, p.read_bytes())
        tmp.chmod(0o400)
        os.replace(tmp, target_zip)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target_zip


def _delivery_artifact_info(path, submission_filename=None, *, is_kernels_only=False):
    """Resolve the default deliverable filename and full SHA-256 for a file, Type C bundle dir/zip, or delivery.zip."""
    if not path:
        return {'file': None, 'sha256': None}
    target = Path(path)
    if not target.exists():
        return {'file': None, 'sha256': None}
    probe_names = (
        [submission_filename] if submission_filename
        else ['submission.csv', 'submission.parquet', 'submission.zip']
    )
    if target.is_dir():
        if is_kernels_only:
            return {'file': target.name, 'sha256': _bundle_dir_sha256(target)}
        for name in probe_names:
            sub = target / name
            if sub.is_file():
                return {'file': name, 'sha256': _file_sha256_full(sub)}
        return {'file': target.name, 'sha256': None}
    if target.suffix.lower() == '.zip':
        if is_kernels_only:
            z_sha = _bundle_zip_sha256(target)
            if z_sha:
                return {'file': target.name, 'sha256': z_sha}
        try:
            with zipfile.ZipFile(target, 'r') as zf:
                names = [n for n in zf.namelist() if not n.endswith('/')]
                chosen = None
                for want in probe_names:
                    if want == target.name and want.endswith('.zip'):
                        continue
                    if want in names:
                        chosen = want
                        break
                    matches = [n for n in names if n.rsplit('/', 1)[-1] == want]
                    if matches:
                        chosen = matches[0]
                        break
                if chosen:
                    return {'file': chosen, 'sha256': hashlib.sha256(zf.read(chosen)).hexdigest()}
        except (OSError, zipfile.BadZipFile):
            pass
        return {'file': target.name, 'sha256': _file_sha256_full(target)}
    return {'file': target.name, 'sha256': _file_sha256_full(target)}


def _zip_find_member_by_sha256(zip_path, target_sha256):
    """Find a member inside a delivery.zip whose bytes match target_sha256."""
    if not zip_path or not target_sha256:
        return None
    target = Path(zip_path)
    if not target.is_file() or target.suffix.lower() != '.zip':
        return None
    want = str(target_sha256).lower()
    try:
        with zipfile.ZipFile(target, 'r') as zf:
            for name in zf.namelist():
                if name.endswith('/'):
                    continue
                if hashlib.sha256(zf.read(name)).hexdigest().lower() == want:
                    return name
    except (OSError, zipfile.BadZipFile):
        return None
    return None


def _host_python(config):
    return (config.get('native', {}).get('host_python')
            or config.get('mcp', {}).get('resource_service_python')
            or config.get('native', {}).get('python')
            or sys.executable)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(config):
    if config.get('schema_version') != 1 or config.get('condition') not in ('S', 'I', 'D'):
        raise ValueError('Use schema_version 1 and condition S, I or D')
    if config.get('backend') not in ('native', 'simulation'):
        raise ValueError('Choose native or explicitly marked simulation backend')
    if type(config.get('max_executors')) is not int or config['max_executors'] < 1:
        raise ValueError('Declare a positive executor capacity for this task resource binding')
    plugins = PluginManager.from_config(config)
    budget = config['budget']
    if config['backend']=='native':
        if type(config.get('director_idle_turn_seconds',180)) is not int or config.get('director_idle_turn_seconds',180)<=0:
            raise ValueError('Director idle control-turn seconds must be a positive integer')
        policy=config.setdefault('research_stop_policy','fixed-deadline')
        if policy!='fixed-deadline':
            raise ValueError('Native S/I/D research comparisons require fixed-deadline')
        usd=budget.get('api_usd_limit')
        if usd is not None:
            if type(usd) not in (int,float) or not math.isfinite(usd) or usd<0:
                raise ValueError('Shared API dollar limit must be finite and nonnegative')
            priced_model = (config['model'].get('fallback_model')
                            if config['model'].get('auth_mode') == 'chatgpt' else config['model'])
            if priced_model and priced_model.get('name'):
                price=ModelBudget.checked_price(config.get('api_pricing',{}),priced_model['name'])
                if price['max_output_tokens']<budget['max_output_tokens']:
                    raise ValueError('Priced model output bound is below the requested research output limit')
        config.setdefault('delivery_reserve_seconds',config.get('closeout',{}).get('seconds',0))
        if config['condition']=='D' and config.get('closeout',{}).get('seconds',0)!=config['delivery_reserve_seconds']:
            raise ValueError('Use one matching delivery/Director closeout reserve inside the original window')
    plugins.dispatch_hook('validate_config', config)
    execution_policy(config.get('research_stop_policy', 'agent-decides'),config.get('delivery_reserve_seconds',0))
    for key in ('deadline_epoch', 'max_output_tokens'):
        if not positive(budget.get(key)):
            raise ValueError('Explicit positive whole-system budget required: ' + key)
    for key in ('model_requests', 'request_bytes'):
        if budget.get(key) is not None and not positive(budget[key]):
            raise ValueError('Optional budget limit must be positive: ' + key)
    if any(type(budget[k]) is not int for k in ('model_requests', 'request_bytes', 'max_output_tokens') if budget.get(k) is not None):
        raise ValueError('Request, byte and output limits must be integers')
    gpu_seconds = budget.get('gpu_seconds')
    binding = config.get('mcp', {}).get('binding', {})
    if gpu_seconds == 0 and binding.get('gpu_mib',0) and binding.get('gpu_seconds_budget') != 0:
        raise ValueError('CPU-only budget must not retain a GPU service time allocation')
    if gpu_seconds != 0:
        if (type(gpu_seconds) is not int or gpu_seconds <= 0 or
                binding.get('gpu_seconds_budget') != gpu_seconds or not binding.get('gpu_mib')):
            raise ValueError('GPU use requires a matching whole-group Host GPU time/memory binding')
    if config.get('u_enabled', False):
        raise ValueError('U is disabled in architecture comparisons')
    evaluation = config.get('evaluation')
    if evaluation and (not evaluation.get('metric') or evaluation.get('mode') not in ('min', 'max') or
                       not isinstance(evaluation.get('command'), list)):
        raise ValueError('Host evaluation requires an explicit metric, direction and scorer argv')
    delivery = config.get('delivery_validation')
    if delivery and (not evaluation or delivery.get('metric') != 'delivery_valid' or
                     delivery.get('mode') != 'max' or not isinstance(delivery.get('command'), list)):
        raise ValueError('Delivery qualification needs development evaluation and a delivery_valid scorer')
    reserve = config.get('closeout', {})
    if (config['backend']=='native' and config['condition']=='D' and
            budget.get('api_usd_limit') is not None and reserve.get('model_requests',0)):
        dollars=reserve.get('api_usd')
        if type(dollars) not in (int,float) or not math.isfinite(dollars) or not 0<=dollars<=budget['api_usd_limit']:
            raise ValueError('Declare Director closeout API dollars inside the shared limit')
    for key in ('seconds', 'model_requests'):
        value = reserve.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError('Closeout reserves must be nonnegative integers')
    if reserve and config['condition'] != 'D':
        raise ValueError('Director closeout reserve applies to D; S/I keep their own completion contract')
    if reserve.get('model_requests',0) and budget.get('model_requests') is None:
        raise ValueError('Request closeout reserve needs a declared request limit; time-only runs reserve seconds')
    if reserve.get('api_usd',0) and budget.get('api_usd_limit') is None:
        raise ValueError('Dollar closeout reserve needs a declared dollar limit; time-only runs reserve seconds')
    if reserve.get('model_requests', 0) >= optional_limit(budget,'model_requests') or reserve.get('seconds', 0) >= budget['deadline_epoch'] - time.time():
        raise ValueError('Closeout reserve must fit inside this round total')
    if config['backend'] == 'native':
        if not config.get('authorization_ref'):
            raise ValueError('Native execution needs this task\'s budget authorization reference')
        executor = config['native'].get('executor', 'claude')
        load_harness(executor).validate_native_config(config['native'], config)
        preflight = read_json(config['preflight_path'])
        checks = {item['name']: item for item in preflight.get('checks', [])}
        if preflight.get('status') not in ('ready', 'untested') or preflight.get('blockers'):
            raise ValueError('Common preflight is blocked; preserve blockers and untested conditions')
        if checks.get('namespace', {}).get('status') != 'pass':
            raise ValueError('A CPU namespace probe must pass; model routing remains untested until the authorized run')
        if preflight.get('versions', {}).get('host_source') != str(Path(config['native']['host_source']).resolve()):
            raise ValueError('Preflight must check this exact Host source')
        for key in ('deadline_epoch', 'model_requests', 'request_bytes', 'max_output_tokens', 'gpu_seconds'):
            if checks.get('budget.' + key, {}).get('evidence') != budget.get(key):
                raise ValueError('Preflight budget differs: ' + key)
    if config['condition'] in ('S', 'I'):
        tasks = config['independent_tasks']
        if len(tasks) != (1 if config['condition'] == 'S' else config['max_executors']):
            raise ValueError('S needs one task; I needs its declared independent instances')
        if config['condition'] == 'I' and config['selection'].get('mode') not in ('min', 'max'):
            raise ValueError('I selection needs a preregistered metric and min/max direction')
    return config


def bind_startpoint(config):
    config = copy.deepcopy(config)
    if config.get('startpoint_manifest'):
        manifest = read_json(config['startpoint_manifest'])
        selected = manifest['selected']
        if manifest.get('status') != 'ready' or selected['evaluation'].get('valid') is not True:
            raise ValueError('The common starting point needs a valid Host preparation receipt')
        old = config['task']['startpoint']
        config['task']['startpoint'] = selected['startpoint']
        for task in config.get('independent_tasks', []):
            if task['startpoint'] == old:
                task['startpoint'] = selected['startpoint']
        config.setdefault('evaluation', manifest['evaluation'])
    return config


def snapshot(
    source,
    destination,
    workspace_copy=False,
    *,
    large_file_bytes=LARGE_WORKSPACE_FILE_BYTES,
    allow_readonly_symlinks=False,
    forbidden_symlink_roots=(),
):
    """Freeze small research inputs, excluding environments and Git internals."""
    source, destination = Path(source).resolve(), Path(destination)
    if destination.exists():
        return
    forbidden = [Path(r).resolve() for r in (forbidden_symlink_roots or ()) if r]
    excluded = {'.git', '.venv', '__pycache__'}
    if workspace_copy:
        excluded |= {'control', 'artifacts', 'RETURN.json', 'TASK.json', '.mcp.json',
                     'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json', 'SAVE.json',
                     '.agents', '.agent-home', '.engine', '.claude', '.codex',
                     'MID.json', 'MID_FEEDBACK.json'}
    readonly_linked = set()

    def copy_workspace_entry(src, dst):
        src_path = Path(src)
        if workspace_copy and src_path.is_file() and not src_path.is_symlink():
            try:
                st = src_path.stat()
                if st.st_size >= large_file_bytes:
                    if st.st_mode & 0o222:
                        src_path.chmod((st.st_mode & ~0o222) | 0o400)
                        st = src_path.stat()
                    if (st.st_mode & 0o222) == 0:
                        os.link(src, dst)
                        readonly_linked.add(Path(dst).resolve())
                        return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    source_resolved = source.resolve()

    def ignore(folder, names):
        ignored = excluded & set(names)
        if workspace_copy and Path(folder) == source:
            ignored |= {n for n in names if n.endswith(('_REQUEST.json', '_RESPONSE.json'))}
            if 'data' in names and (Path(folder) / 'data').is_symlink():
                ignored.add('data')
        for name in set(names) - ignored:
            entry = Path(folder) / name
            if entry.is_symlink():
                link_target = os.readlink(entry)
                if allow_readonly_symlinks:
                    resolved = entry.resolve(strict=False)
                    if not resolved.exists():
                        raise ValueError('Broken symlink in snapshot source: ' + str(entry))
                    if any(resolved.is_relative_to(f) for f in forbidden):
                        raise ValueError('Symlink targets forbidden root: ' + str(entry))
                    continue
                if workspace_copy and not os.path.isabs(link_target):
                    try:
                        resolved = (entry.parent / link_target).resolve(strict=False)
                        if resolved.is_relative_to(source_resolved):
                            continue
                    except OSError:
                        pass
                raise ValueError('Put data/model symlinks in explicit readonly_paths: ' + str(entry))
        return ignored
    destination.parent.mkdir(parents=True, exist_ok=True)
    preserve_links = bool(workspace_copy or allow_readonly_symlinks)
    with tempfile.TemporaryDirectory(prefix='input-copy-', dir=destination.parent) as staging:
        candidate = Path(staging) / 'complete'
        shutil.copytree(source, candidate, ignore=ignore, symlinks=preserve_links,
                        copy_function=copy_workspace_entry if workspace_copy else shutil.copy2)
        # Owned copies must be writable even when the source snapshot is not,
        # except large immutable files hardlinked from an upstream workspace.
        # Rewrite relative external symlinks to absolute targets so later re-snapshots stay valid.
        for copied in candidate.rglob('*'):
            if copied.is_symlink():
                if allow_readonly_symlinks:
                    rel = copied.relative_to(candidate)
                    orig = source_resolved / rel
                    if orig.is_symlink() and not os.path.isabs(os.readlink(orig)):
                        resolved = orig.resolve(strict=False)
                        if resolved.exists() and not resolved.is_relative_to(source_resolved):
                            copied.unlink()
                            copied.symlink_to(resolved)
                continue
            if copied.is_file() and copied.resolve() in readonly_linked:
                continue
            copied.chmod(copied.stat().st_mode | 0o200)
        candidate.chmod(candidate.stat().st_mode | 0o200)
        candidate.rename(destination)


def git_version(path):
    path = Path(path).resolve()
    # A source export can live inside an unrelated workspace repository.
    # Only a repository tracking this package's marker owns its revision.
    if not (path / 'pyproject.toml').is_file():
        return None
    tracked = subprocess.run(['git', '-C', str(path), 'ls-files', '--error-unmatch', '--', 'pyproject.toml'],
                             capture_output=True, text=True)
    if tracked.returncode:
        return None
    result = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'LOCK').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('This run already has an active controller') from None
        yield


def stop_owned(entry, process=None):
    pid = entry.get('pid')
    known_child = process is not None and process.pid == pid
    if not pid or (not known_child and process_identity(pid) != entry.get('process_identity')):
        return
    if entry.get('backend') == 'native' and terminate_host_tree(
        entry.get('host_source'), pid, host_python=entry.get('host_python')
    ):
        if process:
            process.wait(timeout=3)
        return
    # Each native helper is the leader of a new session, never a shared shell group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGTERM:
            time.sleep(.1)


def failure(task_id, reason, status='failed'):
    return {'schema_version': 1, 'task_id': task_id, 'status': status,
            'conclusion': '', 'reason': reason, 'evidence_level': 'execution_failure',
            'evaluation': {'config': None, 'results': None}, 'negative_findings': [],
            'artifacts': [], 'raw_records': [], 'candidate': None}


def _is_frozen_readonly(path, run_root=None):
    target = Path(path)
    if not target.is_file() or (target.stat().st_mode & 0o222) != 0:
        return False
    if run_root is None:
        return True
    resolved = target.resolve()
    root = Path(run_root).resolve()
    return resolved.is_relative_to(root / 'evaluations') or resolved.is_relative_to(root / 'candidates')


def freeze_file(source, target, *, run_root=None):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return target
        target.unlink()
    if _is_frozen_readonly(source, run_root=run_root):
        try:
            os.link(source, target)
            return target
        except OSError:
            pass
    shutil.copyfile(source, target)
    target.chmod(0o400)
    return target


def freeze_candidate(candidate, folder, *, run_root=None):
    """Keep the scored file and its full bundle together for later inheritance."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    frozen=dict(candidate)
    for field in ('path','delivery_path'):
        if not candidate.get(field):
            continue
        source=Path(candidate[field]);name=source.name
        if field=='delivery_path' and name==Path(candidate['path']).name:
            name='delivery-'+name
        target=folder/name
        freeze_file(source, target, run_root=run_root)
        frozen[field]=str(target)
    return frozen


class Controller:
    def __init__(self, root, config=None, resume=False, budget_parent=None):
        self.root = Path(root).resolve()
        self.processes = {}
        self.async_research_processes = {}
        self._orient_calls_cache = {}
        self.stop_requested = False
        self.gateway_port = None
        self.last_live_publish = 0
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / 'CONFIG.json'
        if resume:
            self.config = read_json(path)
            if config is not None:
                original = dict(self.config)
                original.pop('started_epoch')
                if original != bind_startpoint(config):
                    raise ValueError('Resume configuration changed; the original deadline and conditions remain binding')
            self.plugins = PluginManager.from_config(self.config)
            self.state = read_json(self.root / 'STATE.json')
            self.check_implementation()
            if (self.state.get('status') == 'stopped'
                    and time.time() < float((self.config.get('budget') or {}).get('deadline_epoch', 0) or 0)):
                prev_sel = self.state.pop('selection', None)
                if isinstance(prev_sel, dict) and prev_sel.get('task_id') and prev_sel.get('source'):
                    fallback_saved = {
                        'task_id': prev_sel['task_id'],
                        'candidate_id': prev_sel.get('candidate_id') or prev_sel['task_id'],
                        'path': prev_sel.get('path') or prev_sel['source'],
                        'source': prev_sel['source'],
                        'evaluation': prev_sel.get('evaluation') or {},
                        'saved_epoch': prev_sel.get('locked_epoch') or time.time(),
                    }
                    if prev_sel.get('delivery_source'):
                        fallback_saved['delivery_source'] = prev_sel['delivery_source']
                    if prev_sel.get('delivery_validation'):
                        fallback_saved['delivery_validation'] = prev_sel['delivery_validation']
                    self.state['saved_selection'] = fallback_saved
                self.state['status'] = 'running'
                self.state.pop('reason', None)
                self.state.pop('ended_epoch', None)
                self.state['revision'] = int(self.state.get('revision', 0)) + 1
                res_p = self.root / 'RESULT.json'
                if res_p.is_file():
                    res_p.unlink()
                cost_p = self.root / 'COST.json'
                if cost_p.is_file():
                    cost_d = read_json(cost_p)
                    if isinstance(cost_d, dict) and 'closed_epoch' in cost_d:
                        cost_d.pop('closed_epoch', None)
                        write_json(cost_p, cost_d)
                self.event('resume.reopened_stopped', {'epoch': time.time(), 'preserved_selection': bool(prev_sel)})
                self.save()
            if self.state.get('status') == 'running' and (self.root / 'STOP').exists():
                (self.root / 'STOP').unlink()
                self.event('resume.cleared_stop', {'epoch': time.time()})
        else:
            if path.exists():
                raise ValueError('Existing run requires --resume; do not overwrite results')
            self.config = dict(validate(bind_startpoint(config)), started_epoch=time.time())
            self.plugins = PluginManager.from_config(self.config)
            if self.config['backend'] == 'native':
                for reference in self.config['native'].get('readonly_paths', []):
                    source = reference['source'] if isinstance(reference, dict) else reference
                    if self.root.is_relative_to(Path(source).resolve()):
                        raise ValueError('Readonly resource mapping would expose this run and sibling investigators')
                final=self.config.get('final_evaluation')
                if final:
                    private=[Path(p).resolve() for p in [final['evidence'],*final.get('private_paths',[])]]
                    visible=[self.config['task']['startpoint'],self.config['inputs']['p_path'],self.config['inputs']['m_path'],
                             *self.config['inputs'].get('history_paths',[]),str(self.root/'tasks'),str(self.root/'director')]
                    ws_root=self.default_gpu_workspace_root()
                    if ws_root is not None:visible.append(str(ws_root))
                    shared_root=self.shared_cache_root()
                    if shared_root is not None:visible.append(str(shared_root))
                    visible += [r['source'] if isinstance(r,dict) else r for r in self.config['native'].get('readonly_paths',[])]
                    registry=self.config.get('mcp',{}).get('resource_registry')
                    if registry:
                        resources=read_json(registry)
                        visible += [r['path'] for r in resources.get('roots',[])]
                        visible += [loc['path'] for a in resources.get('assets',[]) for loc in a.get('locations',[])]
                    if any(p.is_relative_to(Path(v).resolve()) for p in private for v in visible):
                        raise ValueError('Private final holdout must not be exposed through inputs, readonly paths or resource inventory')
                if self.config['budget'].get('gpu_seconds', 0) > 0:
                    env_file = self.config.get('mcp', {}).get('host_environment_file')
                    if env_file and Path(env_file).is_file():
                        host_env = read_json(env_file)
                        if isinstance(host_env, dict):
                            shared_ws = str(host_env.get('RSI_GPU_SHARED_WORKSPACE', '')).lower() in ('1', 'true', 'yes', 'on')
                            rbase = host_env.get('RSI_REMOTE_BASE')
                            lbase = host_env.get('RSI_REMOTE_LOCAL_BASE')
                            explicit_ws = self.config.get('native', {}).get('workspace_root')
                            if shared_ws and rbase and explicit_ws:
                                if not Path(explicit_ws).resolve().is_relative_to(Path(rbase).resolve()):
                                    raise ValueError(
                                        f"GPU shared workspace mismatch: workspace_root ({explicit_ws}) "
                                        f"must reside under RSI_REMOTE_BASE ({rbase})"
                                    )
                            if shared_ws and rbase and lbase and Path(rbase).resolve() != Path(lbase).resolve():
                                raise ValueError(
                                    f"GPU shared workspace mismatch: RSI_REMOTE_BASE ({rbase}) != RSI_REMOTE_LOCAL_BASE ({lbase})"
                                )
                            if shared_ws and rbase and self.config.get('profile') == 'competition':
                                rbase_p = Path(rbase).resolve()
                                run_parent = self.root.parent.resolve()
                                if (rbase_p.name == 'gpu-runtime'
                                        and rbase_p.parent.parent == run_parent.parent
                                        and rbase_p.parent != run_parent):
                                    raise ValueError(
                                        f"Cross-round GPU workspace leak: RSI_REMOTE_BASE ({rbase_p}) points to sibling run "
                                        f"{rbase_p.parent.name!r}, expected {run_parent.name!r}"
                                    )
            self.state = {'schema_version': 1, 'status': 'running', 'tasks': {}, 'decisions': {},
                          'director': None, 'revision': 0, 'last_director_revision': -1,
                          'director_invocations': 0, 'director_history': {}, 'phase': 'research'}
            write_json(path, self.config)
            self.prepare_inputs()
            self.save()
        self.budget = ModelBudget(self.root, self.config, parent=budget_parent)
        self.state.setdefault('candidates', [])
        if not resume:
            self.register_baselines()
        for tid, entry in self.state['tasks'].items():
            self.budget.owner_limits[tid] = entry['task']['budget']
            if entry.get('deadline_epoch'):self.budget.owner_deadlines[tid]=entry['deadline_epoch']
            self.budget.owner_workspaces[tid]=entry['workspace']
        self.plugins.dispatch_hook('on_init', self, resume)
        (self.root / 'live').mkdir(exist_ok=True)
        self.refresh_shared_board()
        self.publish_live(force=True)

    def _is_competition(self):
        return self.config.get('profile') == 'competition'

    def _allow_readonly_symlinks(self):
        return bool(self.config.get('allow_readonly_symlinks', self._is_competition()))

    def _forbidden_symlink_roots(self):
        return list(self.config.get('forbidden_symlink_roots') or [])

    def _director_session_reuse_enabled(self):
        default_reuse = (self.config['backend'] == 'native')
        return bool(self.config.get('director_session_reuse', default_reuse))

    def _director_session_token_limit(self, model_context_window=None):
        raw_max = self.config.get('director_session_max_input_tokens', DEFAULT_DIRECTOR_SESSION_MAX_INPUT_TOKENS)
        if raw_max is None or int(raw_max) <= 0:
            limit = None
        else:
            limit = int(raw_max)
        raw_frac = self.config.get('director_session_max_window_fraction', DEFAULT_DIRECTOR_SESSION_MAX_WINDOW_FRACTION)
        if isinstance(model_context_window, int) and model_context_window > 0 and raw_frac is not None:
            try:
                frac = float(raw_frac)
            except (TypeError, ValueError):
                frac = 0.0
            if 0.0 < frac < 1.0:
                window_cap = int(model_context_window * frac)
                if window_cap > 0:
                    limit = window_cap if limit is None else min(limit, window_cap)
        return limit

    def _director_rotation_reason(self, prev_ds, max_reuse_turns):
        """Return (reason, effective_token_limit) if prev_ds should rotate to a fresh session."""
        limit = self._director_session_token_limit(prev_ds.get('model_context_window'))
        if prev_ds.get('compacted_in_turn') or int(prev_ds.get('compaction_count') or 0) > 0:
            return ('codex_compacted', limit)
        measured_in = max(int(prev_ds.get('last_input_tokens') or 0), int(prev_ds.get('max_input_tokens') or 0))
        if limit is not None and measured_in >= limit:
            return ('input_tokens_threshold', limit)
        if int(prev_ds.get('turns', 0)) >= max_reuse_turns:
            return ('max_turns', limit)
        return (None, limit)

    def _collect_director_session_telemetry(self, director, actual_sess):
        """Collect single-request context tokens & compaction count from Codex rollout (or gateway ledger)."""
        workspace_dir = director.get('workspace') or (self.root / 'director' / 'workspace')
        rollout_path = _find_codex_rollout_file(workspace_dir, actual_sess)
        tele = _inspect_codex_rollout(rollout_path)
        if tele['last_input_tokens'] is None:
            owner = director.get('owner')
            if owner and hasattr(self, 'budget') and isinstance(self.budget.data.get('requests'), list):
                for req in self.budget.data['requests']:
                    if not isinstance(req, dict) or req.get('owner') != owner:
                        continue
                    usage = req.get('usage') if isinstance(req.get('usage'), dict) else {}
                    raw_in = usage.get('input_tokens')
                    if isinstance(raw_in, int):
                        cache_r = usage.get('cache_read_input_tokens')
                        cache_c = usage.get('cache_creation_input_tokens')
                        inp = raw_in + (cache_r if isinstance(cache_r, int) else 0) + (cache_c if isinstance(cache_c, int) else 0)
                    else:
                        inp = None
                    if isinstance(inp, int) and inp > 0:
                        tele['last_input_tokens'] = inp
                        if tele['max_input_tokens'] is None or inp > tele['max_input_tokens']:
                            tele['max_input_tokens'] = inp
        baseline = int(director.get('baseline_compacts') or 0)
        tele['compacted_in_turn'] = tele['compaction_count'] > baseline
        tele['new_compacts'] = max(0, tele['compaction_count'] - baseline)
        return tele

    def _director_compaction_loop_check(self, director, *, throttle_seconds=2.0):
        """Monitor active Director rollout for >=N Codex compactions inside one decision turn."""
        if not director or director.get('status') != 'running':
            return None
        now = time.time()
        if throttle_seconds > 0 and (now - float(director.get('_last_compaction_poll') or 0.0)) < throttle_seconds:
            return None
        director['_last_compaction_poll'] = now
        limit = int(self.config.get('director_compaction_loop_limit', DEFAULT_DIRECTOR_COMPACTION_LOOP_LIMIT) or 0)
        if limit < 1:
            return None
        sess = _live_codex_session_id(director.get('evidence'), director.get('session'))
        workspace_dir = director.get('workspace') or (self.root / 'director' / 'workspace')
        rollout_path = _find_codex_rollout_file(workspace_dir, sess)
        if rollout_path is None:
            return None
        info = _inspect_codex_rollout(rollout_path)
        baseline = int(director.get('baseline_compacts') or 0)
        new_compacts = max(0, info['compaction_count'] - baseline)
        if new_compacts >= limit:
            return {
                'session': sess,
                'rollout_path': str(rollout_path),
                'baseline_compacts': baseline,
                'total_compacts': info['compaction_count'],
                'new_compacts': new_compacts,
                'limit': limit,
                'last_input_tokens': info['last_input_tokens'],
            }
        return None

    def _mid_public_score_map(self):
        scores = dict(self.state.get('mid_public_scores') or {})
        fb_path = self.root / 'live' / 'MID_FEEDBACK.json'
        if fb_path.is_file():
            try:
                for row in (read_json(fb_path).get('items') or []):
                    if row.get('public_score') is not None:
                        val = float(row['public_score'])
                        key = f"{row.get('task_id')}::{row.get('candidate')}"
                        scores[key] = val
                        if row.get('candidate_record_id'):
                            scores[f"rec::{row['candidate_record_id']}"] = val
            except (OSError, ValueError, TypeError):
                pass
        return scores

    def _candidate_public_score(self, tid, rec_id=None, scores=None):
        score_map = self._mid_public_score_map() if scores is None else scores
        if not score_map:
            return None
        exact_keys = []
        if rec_id:
            exact_keys.extend([f'rec::{rec_id}', f'{tid}::{rec_id}', f"{tid}::{str(rec_id).replace(':', '-')}"])
        for k in exact_keys:
            val = score_map.get(k)
            if type(val) in (int, float) and math.isfinite(val):
                return float(val)
        same_task_records = [r for r in self.state.get('candidates', []) if r.get('task_id') == tid]
        if len(same_task_records) <= 1:
            direct = score_map.get(f'{tid}::{tid}')
            if type(direct) in (int, float) and math.isfinite(direct):
                return float(direct)
            matching = [
                float(v) for k, v in score_map.items()
                if k.startswith(f'{tid}::') and type(v) in (int, float) and math.isfinite(v)
            ]
            if len(matching) == 1:
                return matching[0]
        return None

    def _submission_filename(self):
        explicit = (self.config.get('mid_submissions') or {}).get('submission_filename')
        if explicit:
            return str(explicit)
        for rec in self.state.get('candidates', []):
            dv_res = ((rec.get('return') or {}).get('delivery_validation') or {}).get('results')
            if isinstance(dv_res, dict) and isinstance(dv_res.get('upload_member'), str) and dv_res['upload_member']:
                return dv_res['upload_member']
        return None

    def _artifact_cache(self):
        cache = getattr(self, '_artifact_info_cache', None)
        if cache is None:
            cache = {}
            self._artifact_info_cache = cache
        return cache

    def _cached_file_sha256(self, path):
        if not path:
            return None
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return None
        if not p.is_file():
            return None
        key = ('file', str(p.resolve()), st.st_size, st.st_mtime_ns)
        cache = self._artifact_cache()
        if key not in cache:
            cache[key] = _file_sha256_full(p)
        return cache[key]

    def _is_kernels_only_competition(self):
        return bool((self.config.get('mid_submissions') or {}).get('is_kernels_only'))

    def _cached_delivery_artifact_info(self, path, submission_filename=None, *, rec=None, is_kernels_only=False):
        if not path:
            return {'file': None, 'sha256': None}
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return {'file': None, 'sha256': None}
        res_str = str(p.resolve())
        is_k = bool(is_kernels_only)
        # For directories, include a metadata-only tree signature so in-place file edits invalidate cached SHA.
        tree_sig = _bundle_dir_stat_sig(p) if p.is_dir() else None
        # Reuse persisted delivery_identity on candidate record when stat/tree signature matches.
        if isinstance(rec, dict):
            saved_id = rec.get('delivery_identity')
            if (isinstance(saved_id, dict)
                    and saved_id.get('path') == res_str
                    and saved_id.get('size') == st.st_size
                    and saved_id.get('mtime_ns') == st.st_mtime_ns
                    and saved_id.get('tree_sig') == tree_sig
                    and saved_id.get('submission_filename') == submission_filename
                    and bool(saved_id.get('is_kernels_only')) == is_k):
                return {'file': saved_id.get('file'), 'sha256': saved_id.get('sha256')}
        key = ('deliv', res_str, st.st_size, st.st_mtime_ns, tree_sig, submission_filename, is_k)
        cache = self._artifact_cache()
        if key not in cache:
            info = _delivery_artifact_info(p, submission_filename, is_kernels_only=is_k)
            cache[key] = info
            if isinstance(rec, dict):
                rec['delivery_identity'] = {
                    'path': res_str,
                    'size': st.st_size,
                    'mtime_ns': st.st_mtime_ns,
                    'tree_sig': tree_sig,
                    'submission_filename': submission_filename,
                    'is_kernels_only': is_k,
                    'file': info['file'],
                    'sha256': info['sha256'],
                }
        return cache[key]

    def _cached_zip_find_member_by_sha256(self, zip_path, target_sha256):
        if not zip_path or not target_sha256:
            return None
        p = Path(zip_path)
        try:
            st = p.stat()
        except OSError:
            return None
        if not p.is_file() or p.suffix.lower() != '.zip':
            return None
        key = ('zip_member', str(p.resolve()), st.st_size, st.st_mtime_ns, str(target_sha256).lower())
        cache = self._artifact_cache()
        if key not in cache:
            cache[key] = _zip_find_member_by_sha256(p, target_sha256)
        return cache[key]

    def _resolve_startpoint_baseline_paths(self):
        """Resolve exact baseline (dev_file, delivery_path, delivery_file_name) matching competition contract."""
        sp = self.root / 'inputs/startpoint'
        if not sp.exists():
            return None
        mid_cfg = self.config.get('mid_submissions') or {}
        is_kernels = bool(mid_cfg.get('is_kernels_only'))
        if is_kernels:
            if not (sp / 'kernel-metadata.json').is_file():
                return None
            return {'dev_file': sp, 'delivery_path': sp, 'delivery_file': sp.name, 'kind': 'type_c_bundle'}

        # Direct-submission contract: locate concrete submission artifact (never silently accept bare directory).
        sub_name = self._submission_filename()
        probe_order = []
        if sub_name:
            probe_order.append(sub_name)
        for cand_name in ('submission.csv', 'submission.parquet', 'submission.zip', 'delivery.zip'):
            if cand_name not in probe_order:
                probe_order.append(cand_name)

        deliv = None
        for name in probe_order:
            candidate_p = sp / name
            if candidate_p.is_file() and candidate_p.stat().st_size > 0:
                deliv = candidate_p
                break
        if deliv is None:
            return None

        dev_file = deliv
        for dev_name in ('dev_oof.csv', 'dev_oof.npz', 'dev_oof.parquet'):
            dp = sp / dev_name
            if dp.is_file() and dp.stat().st_size > 0:
                dev_file = dp
                break
        return {'dev_file': dev_file, 'delivery_path': deliv, 'delivery_file': deliv.name, 'kind': 'direct_file'}

    def _mid_ledger_receipts(self):
        ledger_path = self.root / 'control' / 'MID_LEDGER.json'
        if not ledger_path.is_file():
            return []
        try:
            st = ledger_path.stat()
            cache = self._artifact_cache()
            key = ('mid_ledger', str(ledger_path.resolve()), st.st_size, st.st_mtime_ns)
            if key in cache:
                return cache[key]
            raw = read_json(ledger_path)
        except (OSError, ValueError, TypeError):
            return []
        items = raw.get('items') if isinstance(raw, dict) else None
        if not isinstance(items, dict):
            return []
        receipts = []
        for key_name, item in items.items():
            if not isinstance(item, dict) or item.get('phase') != 'scored':
                continue
            val = item.get('public_score')
            if type(val) not in (int, float) or not math.isfinite(val):
                continue
            sub_csv = str(item.get('submission_csv') or '').strip()
            bundle_dir = str(item.get('bundle_dir') or '').strip()
            item_is_kernels = bool(item.get('is_kernels_only', raw.get('is_kernels_only', False)))
            receipts.append({
                'key': str(item.get('key') or key_name),
                'task_id': str(item.get('task_id') or ''),
                'candidate': str(item.get('candidate') or ''),
                'candidate_record_id': str(item.get('candidate_record_id') or ''),
                'public_score': float(val),
                'is_kernels_only': item_is_kernels,
                'bundle_fingerprint': str(item.get('bundle_fingerprint') or '').strip(),
                'submission_csv': sub_csv,
                'bundle_dir': bundle_dir,
                'scored_file': (
                    (Path(bundle_dir).name if bundle_dir else (Path(sub_csv).name if sub_csv else None))
                    if item_is_kernels
                    else (Path(sub_csv).name if sub_csv else (Path(bundle_dir).name if bundle_dir else None))
                ),
            })
        cache[key] = receipts
        return receipts

    def _t0_public_score(self, scores=None, ledger_receipts=None):
        receipts = self._mid_ledger_receipts() if ledger_receipts is None else ledger_receipts
        t0_receipts = [
            r for r in receipts
            if r.get('task_id') == 't0-baseline' or r.get('key') == 't0-baseline::t0-baseline'
        ]
        if t0_receipts:
            mode = ((self.config.get('selection') or {}).get('mode')
                    or (self.config.get('evaluation') or {}).get('mode')
                    or self.config['task']['metrics'].get('direction', 'max'))
            sign = 1.0 if mode == 'max' else -1.0
            best_t0 = max(
                t0_receipts,
                key=lambda r: (
                    sign * float(r['public_score']),
                    str(r.get('bundle_fingerprint') or ''),
                    str(r.get('scored_file') or ''),
                ),
            )
            return best_t0['public_score'], best_t0.get('bundle_fingerprint') or None, best_t0.get('scored_file'), 'ledger_t0'
        score_map = self._mid_public_score_map() if scores is None else scores
        val = score_map.get('t0-baseline::t0-baseline')
        if type(val) in (int, float) and math.isfinite(val):
            return float(val), None, None, 'state_t0'
        cfg_val = (self.config.get('mid_submissions') or {}).get('t0_public_score')
        if type(cfg_val) in (int, float) and math.isfinite(cfg_val):
            return float(cfg_val), None, None, 'config_t0'
        return None, None, None, None

    def _competition_t0_record(self, scores=None, ledger_receipts=None):
        if not self._is_competition():
            return None
        t0_lb, _, _, t0_src = self._t0_public_score(scores=scores, ledger_receipts=ledger_receipts)
        if t0_lb is None:
            return None
        for r in self.state.get('candidates', []):
            if r.get('id') == 't0-baseline' or r.get('task_id') == 't0-baseline' or r.get('source') == 'host_qualified_startpoint':
                return None
        resolved = self._resolve_startpoint_baseline_paths()
        if resolved is None:
            return None
        deliv = resolved['delivery_path']
        dev_file = resolved['dev_file']
        return {
            'id': 't0-baseline',
            'task_id': 't0-baseline',
            'source': 'host_qualified_startpoint',
            'family': 'baseline',
            'deanchored': False,
            'inspiration_ids': [],
            'followups': [],
            'next_plan': None,
            'plan_status': 'not_applicable',
            'code_parent_candidate_id': None,
            'candidate_sha256': None,
            'return': {
                'status': 'completed',
                'task_id': 't0-baseline',
                'conclusion': f'Current T0 startpoint ({resolved["delivery_file"]}, verified LB={t0_lb:.6g})',
                'candidate': {
                    'path': str(dev_file),
                    'delivery_path': str(deliv),
                    'original_path': str(dev_file),
                },
                'delivery_validation': {
                    'valid': True,
                    'reason': f'Verified startpoint baseline ({t0_src}, {resolved["kind"]}:{resolved["delivery_file"]})',
                },
                'evaluation': {'config': {}, 'results': {}},
            },
        }

    def _all_candidate_records(self, scores=None, ledger_receipts=None):
        rows = list(self.state.get('candidates', []))
        t0_rec = self._competition_t0_record(scores=scores, ledger_receipts=ledger_receipts)
        if t0_rec is not None:
            rows.append(t0_rec)
        return rows

    def _resolve_candidate_lb(self, tid, rec_id, result, *, source=None, rec=None, scores=None, ledger_receipts=None, hash_unscored=False):
        sub_name = self._submission_filename()
        is_kernels_cfg = self._is_kernels_only_competition()
        cand = (result or {}).get('candidate') or {}
        deliv_path = cand.get('delivery_path') or cand.get('path')
        default_file = Path(deliv_path).name if deliv_path else None
        default_sha = None
        if isinstance(rec, dict) and isinstance(rec.get('delivery_identity'), dict):
            saved_id = rec['delivery_identity']
            if bool(saved_id.get('is_kernels_only')) == is_kernels_cfg:
                if saved_id.get('file'):
                    default_file = saved_id['file']
                default_sha = saved_id.get('sha256')

        if tid == 't0-baseline' or rec_id == 't0-baseline' or source == 'host_qualified_startpoint':
            t0_lb, t0_fp, t0_file, t0_src = self._t0_public_score(scores=scores, ledger_receipts=ledger_receipts)
            if t0_lb is not None:
                # Only hash baseline deliverable when small direct file (<= 16 MiB) or when verifying a ledger fingerprint.
                need_t0_hash = bool(t0_fp) or hash_unscored
                if not need_t0_hash and deliv_path and not is_kernels_cfg:
                    try:
                        p_d = Path(deliv_path)
                        if p_d.is_file() and p_d.stat().st_size <= 16 * 1024 * 1024:
                            need_t0_hash = True
                    except OSError:
                        pass
                if need_t0_hash and deliv_path:
                    deliv_info = self._cached_delivery_artifact_info(
                        deliv_path, sub_name, rec=rec, is_kernels_only=is_kernels_cfg,
                    )
                    default_file = deliv_info['file'] or default_file
                    default_sha = deliv_info['sha256']
                scored_sha = t0_fp or default_sha
                # Only assert file_match when comparing against an actual ledger fingerprint.
                file_match = (t0_fp.lower() == default_sha.lower()) if (t0_fp and default_sha) else None
                deliv_exists = bool(deliv_path and Path(deliv_path).exists())
                if file_match is False:
                    return {
                        'public_score': None,
                        'unretrievable_public_score': t0_lb,
                        'scored_file': t0_file or default_file,
                        'scored_sha256': scored_sha,
                        'scored_delivery_path': None,
                        'scored_zip_member': None,
                        'scored_file_available': False,
                        'default_delivery_file': default_file,
                        'default_delivery_sha256': default_sha,
                        'file_match': False,
                        'source': 'ledger_unretrievable',
                    }
                return {
                    'public_score': t0_lb,
                    'unretrievable_public_score': None,
                    'scored_file': t0_file or default_file,
                    'scored_sha256': scored_sha,
                    'scored_delivery_path': deliv_path if deliv_exists else None,
                    'scored_zip_member': None,
                    'scored_file_available': deliv_exists,
                    'default_delivery_file': default_file,
                    'default_delivery_sha256': default_sha,
                    'file_match': file_match,
                    'source': t0_src,
                }

        receipts = self._mid_ledger_receipts() if ledger_receipts is None else ledger_receipts
        matched_receipts = []
        if receipts:
            exact_keys = set()
            if rec_id:
                exact_keys.update({f'{tid}::{rec_id}', f"{tid}::{str(rec_id).replace(':', '-')}"})
            seen_idx = set()
            # Collect ALL matching receipts across exact candidate_record_id, exact key, and single-record task fallback.
            for idx_r, r in enumerate(receipts):
                if rec_id and r.get('candidate_record_id') == rec_id:
                    seen_idx.add(idx_r)
                    matched_receipts.append(r)
            if exact_keys:
                for idx_r, r in enumerate(receipts):
                    if idx_r not in seen_idx and r.get('key') in exact_keys:
                        seen_idx.add(idx_r)
                        matched_receipts.append(r)
            same_task_records = [r for r in self.state.get('candidates', []) if r.get('task_id') == tid]
            if len(same_task_records) <= 1:
                for idx_r, r in enumerate(receipts):
                    if idx_r in seen_idx or r.get('task_id') != tid:
                        continue
                    r_cid = r.get('candidate_record_id')
                    if r_cid and rec_id and r_cid != rec_id:
                        continue
                    seen_idx.add(idx_r)
                    matched_receipts.append(r)

        if matched_receipts:
            mode = ((self.config.get('selection') or {}).get('mode')
                    or (self.config.get('evaluation') or {}).get('mode')
                    or self.config['task']['metrics'].get('direction', 'max'))
            sign = 1.0 if mode == 'max' else -1.0
            evaluated = []
            for matched in matched_receipts:
                receipt_is_kernels = bool(matched.get('is_kernels_only')) or is_kernels_cfg
                r_default_file = default_file
                r_default_sha = default_sha
                if deliv_path:
                    deliv_info = self._cached_delivery_artifact_info(
                        deliv_path, sub_name, rec=rec, is_kernels_only=receipt_is_kernels,
                    )
                    r_default_file = deliv_info['file'] or r_default_file
                    r_default_sha = deliv_info['sha256']
                fp = matched.get('bundle_fingerprint') or None
                sub_csv = matched.get('submission_csv') or None
                bundle_dir = matched.get('bundle_dir') or None
                scored_file = matched.get('scored_file') or r_default_file
                file_match = (fp.lower() == r_default_sha.lower()) if (fp and r_default_sha) else None
                scored_delivery_path = None
                scored_zip_member = None
                if file_match is False:
                    if receipt_is_kernels:
                        if bundle_dir and Path(bundle_dir).is_dir():
                            b_info = self._cached_delivery_artifact_info(
                                bundle_dir, sub_name, is_kernels_only=True,
                            )
                            b_sha = b_info.get('sha256')
                            if not fp or (b_sha and b_sha.lower() == fp.lower()):
                                scored_delivery_path = bundle_dir
                    else:
                        if sub_csv and Path(sub_csv).is_file():
                            csv_sha = self._cached_file_sha256(sub_csv)
                            if not fp or (csv_sha and csv_sha.lower() == fp.lower()):
                                scored_delivery_path = sub_csv
                        if deliv_path and fp:
                            scored_zip_member = self._cached_zip_find_member_by_sha256(deliv_path, fp)
                    scored_file_available = bool(scored_delivery_path or scored_zip_member)
                    if not scored_file_available:
                        evaluated.append({
                            'public_score': None,
                            'unretrievable_public_score': matched['public_score'],
                            'scored_file': scored_file,
                            'scored_sha256': fp or r_default_sha,
                            'scored_delivery_path': None,
                            'scored_zip_member': None,
                            'scored_file_available': False,
                            'default_delivery_file': r_default_file,
                            'default_delivery_sha256': r_default_sha,
                            'file_match': False,
                            'source': 'ledger_unretrievable',
                        })
                        continue
                else:
                    scored_delivery_path = deliv_path if (deliv_path and Path(deliv_path).exists()) else None
                    scored_file_available = bool(scored_delivery_path)
                evaluated.append({
                    'public_score': matched['public_score'],
                    'unretrievable_public_score': None,
                    'scored_file': scored_file,
                    'scored_sha256': fp or r_default_sha,
                    'scored_delivery_path': scored_delivery_path,
                    'scored_zip_member': scored_zip_member,
                    'scored_file_available': scored_file_available,
                    'default_delivery_file': r_default_file,
                    'default_delivery_sha256': r_default_sha,
                    'file_match': file_match,
                    'source': 'ledger_file_mismatch' if file_match is False else 'ledger_exact',
                })

            retrievable = [ev for ev in evaluated if ev['public_score'] is not None and ev['scored_file_available'] is not False]
            if retrievable:
                return max(
                    retrievable,
                    key=lambda ev: (
                        sign * float(ev['public_score']),
                        1 if ev['file_match'] is True else 0,
                        str(ev.get('scored_sha256') or ''),
                        str(ev.get('scored_file') or ''),
                    ),
                )
            return max(
                evaluated,
                key=lambda ev: (
                    sign * float(ev['unretrievable_public_score']) if ev.get('unretrievable_public_score') is not None else -math.inf,
                    str(ev.get('scored_sha256') or ''),
                    str(ev.get('scored_file') or ''),
                ),
            )

        pub_val = self._candidate_public_score(tid, rec_id, scores=scores)
        if pub_val is not None:
            return {
                'public_score': pub_val,
                'unretrievable_public_score': None,
                'scored_file': default_file,
                'scored_sha256': default_sha,
                'scored_delivery_path': deliv_path,
                'scored_zip_member': None,
                'scored_file_available': bool(deliv_path and Path(deliv_path).exists()),
                'default_delivery_file': default_file,
                'default_delivery_sha256': default_sha,
                'file_match': None,
                'source': 'state_score_map',
            }
        # Unscored candidate: do NOT read/hash multi-GB delivery archives on heartbeats or board refreshes!
        if hash_unscored and deliv_path:
            deliv_info = self._cached_delivery_artifact_info(
                deliv_path, sub_name, rec=rec, is_kernels_only=is_kernels_cfg,
            )
            default_file = deliv_info['file'] or default_file
            default_sha = deliv_info['sha256']
        return {
            'public_score': None,
            'unretrievable_public_score': None,
            'scored_file': None,
            'scored_sha256': None,
            'scored_delivery_path': None,
            'scored_zip_member': None,
            'scored_file_available': None,
            'default_delivery_file': default_file,
            'default_delivery_sha256': default_sha,
            'file_match': None,
            'source': None,
        }

    def _marginal_gain(self, result, key):
        if not key or not isinstance(result, dict):
            return None
        for src in (
            result.get('host_feedback'),
            (result.get('evaluation') or {}).get('results'),
            result,
        ):
            if isinstance(src, dict):
                val = src.get(key)
                if type(val) in (int, float) and math.isfinite(val):
                    return float(val)
        return None

    def rank_candidates(self, scores=None, ledger_receipts=None):
        """Unified read-safe ranking across baseline + candidates with cached file-exact LB binding."""
        scores = self._mid_public_score_map() if (scores is None and self._is_competition()) else (scores or {})
        receipts = self._mid_ledger_receipts() if (ledger_receipts is None and self._is_competition()) else (ledger_receipts or [])
        cand_rows = self._all_candidate_records(scores=scores, ledger_receipts=receipts)
        if cand_rows:
            raw_rows = [(idx, row['task_id'], row['return'], row.get('id') or row['task_id'], row) for idx, row in enumerate(cand_rows)]
        else:
            raw_rows = [
                (idx, tid, e['return'], tid, None)
                for idx, (tid, e) in enumerate(self.state.get('tasks', {}).items())
                if (e.get('return') or {}).get('status') in ('completed', 'refuted') and (e.get('return') or {}).get('candidate')
            ]
        rule = self.config.get('selection') or {
            'metric': (self.config.get('evaluation') or {}).get('metric', self.config['task']['metrics'].get('primary', 'dev_score')),
            'mode': (self.config.get('evaluation') or {}).get('mode', self.config['task']['metrics'].get('direction', 'max')),
        }
        metric = rule['metric']
        mode = rule['mode']
        mg_key = rule.get('marginal_gain_key') if isinstance(rule, dict) else None
        need_delivery = bool(self.config.get('delivery_validation'))
        scored = []
        by_id = {}
        for idx, tid, result, rec_id, rec in raw_rows:
            ev_res = (result.get('evaluation') or {}).get('results')
            dev_val = None
            if isinstance(ev_res, dict):
                raw_dev = ev_res.get(metric)
                if type(raw_dev) in (int, float) and math.isfinite(raw_dev) and ev_res.get('valid') is not False:
                    dev_val = float(raw_dev)
            mg_val = self._marginal_gain(result, mg_key) if mg_key else None
            if self._is_competition():
                lb = self._resolve_candidate_lb(
                    tid, rec_id, result,
                    source=(rec or {}).get('source'),
                    rec=rec,
                    scores=scores, ledger_receipts=receipts,
                )
            else:
                lb = {
                    'public_score': None, 'unretrievable_public_score': None,
                    'scored_file': None, 'scored_sha256': None,
                    'scored_delivery_path': None, 'scored_zip_member': None,
                    'scored_file_available': None,
                    'default_delivery_file': None, 'default_delivery_sha256': None,
                    'file_match': None, 'source': None,
                }
            row_item = {
                'idx': idx,
                'id': rec_id,
                'task_id': tid,
                'return': result,
                'record': rec,
                'source': (rec or {}).get('source'),
                'dev_score': dev_val,
                'marginal_gain': mg_val,
                'public_score': lb['public_score'],
                'unretrievable_public_score': lb.get('unretrievable_public_score'),
                'scored_file': lb['scored_file'],
                'scored_sha256': lb['scored_sha256'],
                'scored_delivery_path': lb['scored_delivery_path'],
                'scored_zip_member': lb['scored_zip_member'],
                'scored_file_available': lb.get('scored_file_available'),
                'default_delivery_file': lb['default_delivery_file'],
                'default_delivery_sha256': lb['default_delivery_sha256'],
                'file_match': lb['file_match'],
                'lb_source': lb['source'],
                'delivery_valid': (not need_delivery) or ((result.get('delivery_validation') or {}).get('valid') is True),
            }
            scored.append(row_item)
            by_id[rec_id] = row_item

        incomplete = [
            {'task_id': r['task_id'], 'id': r['id'], 'reason': (r['return'].get('delivery_validation') or {}).get('reason', 'incomplete delivery')}
            for r in scored if not r['delivery_valid']
        ]
        unscored = [r['task_id'] for r in scored if r['public_score'] is None and r['dev_score'] is None]
        lb_tie_break = {'enabled': False, 'applied': False, 'epsilon': 0.0, 'protocol_validity': None, 'band_ids': []}
        if self.config.get('evaluation') or self.config.get('selection') or self.config['condition'] == 'I':
            eligible = [r for r in scored if r['delivery_valid'] and (r['public_score'] is not None or r['dev_score'] is not None)]
            if self._is_competition():
                eligible.sort(key=lambda r: (
                    0 if r['public_score'] is not None else 1,
                    ((-r['public_score'] if mode == 'max' else r['public_score']) if r['public_score'] is not None else float('inf')),
                    (-(r['marginal_gain'] if r['marginal_gain'] is not None else 0.0) if mg_key else 0.0),
                    ((-r['dev_score'] if mode == 'max' else r['dev_score']) if r['dev_score'] is not None else float('inf')),
                    0 if r['id'] == 't0-baseline' else 1,
                    r['idx'],
                    r['task_id'],
                ))
                # Guarded LB noise-band tie-break: ONLY when explicitly configured (lb_tie_epsilon > 0)
                # AND file-exact CV/LB protocol_validity is proven 'predictive' (never overrides unaligned CV!).
                lb_tie_eps = float((self.config.get('selection') or {}).get('lb_tie_epsilon', 0.0) or 0.0)
                if lb_tie_eps > 0.0 and eligible and eligible[0]['public_score'] is not None:
                    from rsi_agent.plugins.hard_gates import compute_protocol_validity
                    pts = [
                        (r['id'], float(r['dev_score']), float(r['public_score']))
                        for r in scored
                        if r['file_match'] is not False and r['dev_score'] is not None and r['public_score'] is not None
                    ]
                    pv = compute_protocol_validity(pts, mode=mode)
                    lb_tie_break.update(enabled=True, epsilon=lb_tie_eps, protocol_validity=pv['status'])
                    if pv['status'] == 'predictive':
                        top_lb = float(eligible[0]['public_score'])
                        sign = 1.0 if mode == 'max' else -1.0
                        in_band = [
                            r for r in eligible
                            if r['public_score'] is not None
                            and r['file_match'] is not False
                            and r['dev_score'] is not None
                            and (sign * (top_lb - float(r['public_score']))) <= lb_tie_eps + 1e-12
                        ]
                        if len(in_band) >= 2:
                            band_ids = {r['id'] for r in in_band}
                            in_band.sort(key=lambda r: (
                                -r['dev_score'] if mode == 'max' else r['dev_score'],
                                -r['public_score'] if mode == 'max' else r['public_score'],
                                0 if r['id'] == 't0-baseline' else 1,
                                r['idx'],
                            ))
                            rest = [r for r in eligible if r['id'] not in band_ids]
                            eligible = in_band + rest
                            lb_tie_break.update(applied=True, band_ids=[r['id'] for r in in_band])
            else:
                eligible.sort(key=lambda r: (
                    (-r['dev_score'] if mode == 'max' else r['dev_score']),
                    r['task_id'],
                ))
        else:
            eligible = [r for r in scored if r['delivery_valid']]
        return {
            'metric': metric,
            'mode': mode,
            'eligible': eligible,
            'scored': scored,
            'by_id': by_id,
            'incomplete': incomplete,
            'unscored': unscored,
            'lb_tie_break': lb_tie_break,
        }

    def _board_path(self):
        return self.root / 'live' / 'board' / 'BOARD.md'

    @staticmethod
    def _candidate_csv_path(rec):
        if not isinstance(rec, dict):
            return None
        cand = (rec.get('return') or {}).get('candidate') or {}
        for key in ('path', 'delivery_path'):
            raw = cand.get(key)
            if not raw:
                continue
            p = Path(raw)
            if p.suffix.lower() == '.csv' and p.is_file():
                return p
        return None

    def _candidate_diversity_vs_best(self, best_rec, cand_rec):
        """Cheap cached prediction-diversity signal vs current best CSV (corr or row diff)."""
        p_best = self._candidate_csv_path(best_rec)
        p_cand = self._candidate_csv_path(cand_rec)
        if p_best is None or p_cand is None:
            return '-'
        try:
            st_b, st_c = p_best.stat(), p_cand.stat()
        except OSError:
            return '-'
        if st_b.st_size > 25 * 1024 * 1024 or st_c.st_size > 25 * 1024 * 1024:
            return '-'
        cache = getattr(self, '_diversity_cache', None)
        if cache is None:
            cache = {}
            self._diversity_cache = cache
        ck = (str(p_best), st_b.st_mtime_ns, st_b.st_size, str(p_cand), st_c.st_mtime_ns, st_c.st_size)
        if ck in cache:
            return cache[ck]
        res = '-'
        try:
            with p_best.open('r', encoding='utf-8', errors='replace', newline='') as fb, \
                 p_cand.open('r', encoding='utf-8', errors='replace', newline='') as fc:
                rb, rc = csv.reader(fb), csv.reader(fc)
                hb = next(rb, None)
                hc = next(rc, None)
                if hb is not None and hc is not None:
                    xs, ys = [], []
                    total_rows = 0
                    diff_rows = 0
                    max_rows = 5000
                    for row_b, row_c in zip(rb, rc):
                        if total_rows >= max_rows:
                            break
                        total_rows += 1
                        if row_b != row_c:
                            diff_rows += 1
                        start_col = 1 if len(row_b) >= 2 and len(row_c) >= 2 else 0
                        for vb, vc in zip(row_b[start_col:], row_c[start_col:]):
                            try:
                                fbv, fcv = float(vb), float(vc)
                                if math.isfinite(fbv) and math.isfinite(fcv):
                                    xs.append(fbv)
                                    ys.append(fcv)
                            except ValueError:
                                pass
                    if total_rows < max_rows and (next(rb, None) is not None or next(rc, None) is not None):
                        res = '-'
                    elif total_rows >= 2:
                        n = len(xs)
                        if n >= 3:
                            mx = sum(xs) / n
                            my = sum(ys) / n
                            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                            dx = sum((x - mx) ** 2 for x in xs)
                            dy = sum((y - my) ** 2 for y in ys)
                            denom = math.sqrt(dx * dy)
                            if denom > 1e-18:
                                r = max(-1.0, min(1.0, num / denom))
                                res = f'corr={r:.3f} [REDUNDANT]' if r > 0.995 else f'corr={r:.3f}'
                            elif diff_rows == 0:
                                res = 'corr=1.000 [REDUNDANT]'
                            else:
                                frac = diff_rows / total_rows
                                res = f'diff={frac * 100:.1f}% [REDUNDANT]' if frac < 0.005 else f'diff={frac * 100:.1f}%'
                        else:
                            frac = diff_rows / total_rows
                            res = f'diff={frac * 100:.1f}% [REDUNDANT]' if frac < 0.005 else f'diff={frac * 100:.1f}%'
        except (OSError, csv.Error, ValueError):
            res = '-'
        cache[ck] = res
        return res

    def _exploration_health(self, scores=None, ranking=None):
        scores = self._mid_public_score_map() if scores is None else scores
        mode = ((self.config.get('selection') or {}).get('mode')
                or (self.config.get('evaluation') or {}).get('mode')
                or (self.config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
        sign = 1.0 if mode == 'max' else -1.0
        common_sp = str((self.root / 'inputs/startpoint').resolve())
        tasks = self.state.get('tasks', {})
        candidates = self.state.get('candidates', [])

        seen_shas = {}
        noop_of = {}
        cand_by_task = {}
        for idx, rec in enumerate(candidates):
            rec_id = rec.get('id') or rec.get('task_id') or str(idx)
            tid = rec.get('task_id', '')
            ret = rec.get('return') or {}
            dev_val, _ = self._primary_score(ret)
            pub_val = self._candidate_public_score(tid, rec_id, scores=scores) if self._is_competition() else None
            sha = rec.get('candidate_sha256')
            if not sha and rec.get('source') != 'host_qualified_startpoint':
                cpath = (ret.get('candidate') or {}).get('path')
                full_sha = self._cached_file_sha256(cpath) if cpath else None
                sha = full_sha[:16] if full_sha else None
            if sha:
                if sha in seen_shas:
                    noop_of[rec_id] = seen_shas[sha]
                else:
                    seen_shas[sha] = rec_id
            cand_by_task.setdefault(tid, []).append((rec_id, dev_val, pub_val, sha, rec))

        if ranking is None:
            ranking = self.rank_candidates(scores=scores)
        top = ranking['eligible'][0] if ranking['eligible'] else None
        best_id = top['id'] if top else None
        best_tid = top['task_id'] if top else None
        best_rec_obj = top.get('record') if top else None
        best_sha = best_rec_obj.get('candidate_sha256') if best_rec_obj else None
        best_family = best_rec_obj.get('family') if best_rec_obj else None
        best_ws = None
        if best_tid and best_tid in tasks:
            best_ws = str(Path(tasks[best_tid]['workspace']).resolve())
        elif top is not None:
            best_ws = common_sp

        # Transitive anchored descendant set rooted at best_ws (excluding deanchor=True branches).
        anchored_ws = {best_ws} if best_ws else {common_sp}
        for entry in tasks.values():
            is_deanchor = bool(entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'))
            src = str(Path(entry.get('source') or (entry.get('task') or {}).get('startpoint') or common_sp).resolve())
            if not is_deanchor and src in anchored_ws and entry.get('workspace'):
                anchored_ws.add(str(Path(entry['workspace']).resolve()))

        stepping_by_fam = {}
        stepping_ws = set()
        if best_rec_obj is None and best_id is not None:
            best_rec_obj = next((r for r in candidates if (r.get('id') or r.get('task_id')) == best_id), None)
        family_elites_by_fam = {}
        for rec in candidates:
            rec_id = rec.get('id') or rec.get('task_id') or ''
            if rec_id in noop_of or rec.get('source') == 'host_qualified_startpoint':
                continue
            tid = rec.get('task_id', '')
            t_entry = tasks.get(tid)
            if not t_entry or t_entry.get('status') not in TERMINAL:
                continue
            ws_path = Path(t_entry['workspace']).resolve()
            if not ws_path.is_dir():
                continue
            ws = str(ws_path)
            dev_val, _ = self._primary_score(rec.get('return') or {})
            if dev_val is None:
                continue
            sha = rec.get('candidate_sha256')
            fam = rec.get('family') or (t_entry.get('task') or {}).get('line_id') or tid
            cand_path = str(((rec.get('return') or {}).get('candidate') or {}).get('path') or ws)
            prev_fe = family_elites_by_fam.get(fam)
            if prev_fe is None or sign * (dev_val - prev_fe['local_dev']) > 1e-12:
                family_elites_by_fam[fam] = {
                    'id': rec_id,
                    'family': fam,
                    'local_dev': dev_val,
                    'artifact': cand_path,
                    'workspace': ws,
                    'diversity': 'BEST' if rec_id == best_id else self._candidate_diversity_vs_best(best_rec_obj, rec),
                }
            if rec_id == best_id:
                continue
            if ws in anchored_ws or ws == common_sp:
                continue
            if best_sha and sha and sha == best_sha:
                continue
            if not best_sha and best_family and fam == best_family:
                continue
            stepping_ws.add(ws)
            prev = stepping_by_fam.get(fam)
            if prev is None or sign * (dev_val - prev['local_dev']) > 1e-12:
                stepping_by_fam[fam] = {'id': rec_id, 'family': fam, 'local_dev': dev_val, 'workspace': ws}

        target_sota = None
        for src_cfg in (self.config.get('selection') or {}, self.config.get('task') or {}):
            raw_t = src_cfg.get('target_sota') if isinstance(src_cfg, dict) else None
            if type(raw_t) in (int, float) and math.isfinite(raw_t):
                target_sota = float(raw_t)
                break
        min_closure_ratio = 0.01
        for src_cfg in (self.config.get('selection') or {}, self.config.get('task') or {}):
            raw_r = src_cfg.get('min_gap_closure_ratio') if isinstance(src_cfg, dict) else None
            if type(raw_r) in (int, float) and math.isfinite(raw_r) and float(raw_r) > 0:
                min_closure_ratio = float(raw_r)
                break

        mg_key = (self.config.get('selection') or {}).get('marginal_gain_key')
        running_dev = None
        running_pub = None
        running_mg = 0.0
        for rec in candidates:
            if rec.get('source') == 'host_qualified_startpoint':
                dv, _ = self._primary_score(rec.get('return') or {})
                if dv is not None and (running_dev is None or sign * (dv - running_dev) > 1e-9):
                    running_dev = dv
                if mg_key:
                    mg0 = self._marginal_gain(rec.get('return') or {}, mg_key)
                    if mg0 is not None and mg0 > running_mg:
                        running_mg = mg0
        streak = 0
        micro_gain_count = 0
        last_gap_closure = None
        deanchor_count = 0
        active_explore = False
        for tid, entry in tasks.items():
            is_deanchor = bool(entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'))
            if is_deanchor:
                deanchor_count += 1
            src = str(Path(entry.get('source') or (entry.get('task') or {}).get('startpoint') or common_sp).resolve())
            is_explore = is_deanchor or (src in stepping_ws) or bool(entry.get('research_explore'))
            if entry.get('status') in ('pending', 'running', 'evaluating'):
                if is_explore:
                    active_explore = True
                continue
            if entry.get('status') not in TERMINAL:
                continue
            prev_dev = running_dev
            prev_pub = running_pub
            improved = False
            meaningful_improved = False
            for _, dv, pv, _, rec_obj in cand_by_task.get(tid, []):
                mg_val = self._marginal_gain(rec_obj.get('return') or {}, mg_key) if mg_key else None
                if mg_key and mg_val is not None and mg_val > running_mg + 1e-9:
                    running_mg = mg_val
                    improved = True
                    meaningful_improved = True
                if dv is not None and (running_dev is None or sign * (dv - running_dev) > 1e-9):
                    gain = sign * (dv - prev_dev) if prev_dev is not None else None
                    rem_gap = sign * (target_sota - prev_dev) if (target_sota is not None and prev_dev is not None) else None
                    running_dev = dv
                    improved = True
                    if not mg_key:
                        if rem_gap is not None and rem_gap > 1e-6 and gain is not None:
                            closure = gain / rem_gap
                            last_gap_closure = closure
                            if closure >= min_closure_ratio:
                                meaningful_improved = True
                        else:
                            meaningful_improved = True
                if pv is not None and (running_pub is None or sign * (pv - running_pub) > 1e-9):
                    gain = sign * (pv - prev_pub) if prev_pub is not None else None
                    rem_gap = sign * (target_sota - prev_pub) if (target_sota is not None and prev_pub is not None) else None
                    running_pub = pv
                    improved = True
                    if rem_gap is not None and rem_gap > 1e-6 and gain is not None:
                        closure = gain / rem_gap
                        last_gap_closure = closure
                        if closure >= min_closure_ratio:
                            meaningful_improved = True
                    else:
                        meaningful_improved = True
            if meaningful_improved or (is_explore and entry.get('status') == 'completed'):
                streak = 0
            else:
                streak += 1
                if improved and not meaningful_improved:
                    micro_gain_count += 1

        current_best = running_pub if running_pub is not None else running_dev
        remaining_gap = (
            sign * (target_sota - current_best)
            if (target_sota is not None and current_best is not None)
            else None
        )
        principle_collapse = bool(
            (target_sota is not None and remaining_gap is not None and remaining_gap > 1e-6 and streak >= 3)
            or (mg_key is not None and streak >= 3)
        )
        stepping_stones = sorted(stepping_by_fam.values(), key=lambda x: -sign * x['local_dev'])[:5]
        family_elites = sorted(family_elites_by_fam.values(), key=lambda x: -sign * x['local_dev'])[:6]
        # Ensemble window: last <=20% of research wall clock when >=2 distinct families exist
        # and no multi-inspiration crossover/ensemble task has been dispatched yet.
        ensemble_window = False
        if self._is_competition() and len(family_elites) >= 2:
            started = float(self.config.get('started_epoch') or 0)
            research_dl = self.research_deadline()
            total_wall = (
                max(0.0, research_dl - started)
                if started > 0
                else float((self.config.get('budget') or {}).get('time_limit_seconds') or 0)
            )
            rem_wall = max(0.0, research_dl - time.time())
            has_crossover = any(
                len((e.get('task') or {}).get('inspiration_ids') or []) >= 2
                and e.get('status') in ('pending', 'running', 'evaluating', 'completed')
                for e in tasks.values()
            )
            if total_wall > 0 and 0 < rem_wall <= 0.20 * total_wall and not has_crossover:
                ensemble_window = True
        return {
            'best_candidate': best_id,
            'best_workspace': best_ws,
            'anchor_no_gain_streak': streak,
            'micro_gain_count': micro_gain_count,
            'marginal_gain_key': mg_key,
            'best_marginal_gain': round(running_mg, 8) if mg_key else None,
            'target_sota': target_sota,
            'remaining_gap': round(remaining_gap, 8) if remaining_gap is not None else None,
            'last_gap_closure_pct': round(last_gap_closure * 100.0, 3) if last_gap_closure is not None else None,
            'principle_collapse': principle_collapse,
            'noop_count': len(noop_of),
            'noop_of': noop_of,
            'deanchor_count': deanchor_count,
            'total_dispatches': len(tasks),
            'active_explore_slot': active_explore,
            'stepping_stones': stepping_stones,
            'stepping_stone_workspaces': sorted(stepping_ws),
            'family_elites': family_elites,
            'ensemble_window': ensemble_window,
            'dual_island_gate_active': streak >= 3 and not active_explore,
        }

    def _has_fresh_deep_research_ref(self, decision):
        prior_refs = {
            str(ref)
            for d in self.state.get('decisions', {}).values()
            if d.get('action') == 'dispatch'
            for ref in (d.get('evidence_refs') or [])
        }
        for ref in (decision.get('evidence_refs') or []):
            sref = str(ref)
            if 'deep-research-' in sref and sref not in prior_refs:
                try:
                    if Path(sref).is_file():
                        return True
                except OSError:
                    pass
        return False

    def _validate_dual_island_dispatch(self, decision):
        """Non-blocking plateau advisory check: records research_explore without forcing blind deanchor."""
        health = self._exploration_health()
        if not health['dual_island_gate_active']:
            return False
        return self._has_fresh_deep_research_ref(decision)

    def _mid_timing_facts(self):
        now = time.time()
        time_to_closeout_min = round(max(0.0, self.research_deadline() - now) / 60.0, 1)
        mid_idle_since_unlock_min = None
        mid_cfg = self.config.get('mid_submissions') or {}
        if mid_cfg.get('enabled'):
            quota = self.state.get('mid_quota') or {}
            max_mid = int(quota.get('max_mid') or 0)
            unlock_ep = quota.get('checked_epoch')
            ledger_path = self.root / 'control' / 'MID_LEDGER.json'
            non_t0_submitted = 0
            if ledger_path.is_file():
                try:
                    raw = read_json(ledger_path)
                    if max_mid <= 0:
                        max_mid = int(raw.get('max_mid') or (raw.get('quota') or {}).get('max_mid') or 0)
                    if unlock_ep is None:
                        unlock_ep = (raw.get('quota') or {}).get('checked_epoch')
                    for item in (raw.get('items') or {}).values():
                        if isinstance(item, dict) and item.get('task_id') != 't0-baseline' and item.get('phase') != 'rejected_quota':
                            non_t0_submitted += 1
                except (OSError, ValueError, TypeError):
                    pass
            if max_mid >= 1 and non_t0_submitted == 0:
                anchor = float(unlock_ep) if unlock_ep is not None else float(self.config.get('started_epoch') or now)
                mid_idle_since_unlock_min = round(max(0.0, now - anchor) / 60.0, 1)
        return {
            'time_to_closeout_min': time_to_closeout_min,
            'mid_idle_since_unlock_min': mid_idle_since_unlock_min,
        }

    @staticmethod
    def _count_pre_run_orientation_calls(events_path):
        """Count tool calls before the first write/train/run action in a native events.jsonl."""
        p = Path(events_path)
        if not p.is_file():
            return None
        run_cmd_re = re.compile(
            r'(?:^|[;&|]\s*)(?:python3?|pytest|uv\s+run|torchrun|accelerate|bash\s+\S+\.sh|sh\s+\S+\.sh)'
            r'|(?:\btee\b|<<\s*[\'"]?[A-Za-z_]|>>?\s*\S+\.(?:py|sh|json|csv|md))',
            re.I,
        )
        orient = 0
        saw_any = False
        try:
            text = p.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return None
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            et = ev.get('type')
            if et == 'item.completed' and isinstance(ev.get('item'), dict):
                it = ev['item']
                itype = it.get('type')
                if itype == 'file_change':
                    return orient if saw_any else 0
                if itype == 'mcp_tool_call':
                    saw_any = True
                    tname = str(it.get('tool') or '')
                    if tname in ('gpu_run', 'stage_mid', '3lc_run'):
                        return orient
                    orient += 1
                elif itype == 'command_execution':
                    saw_any = True
                    cmd = str(it.get('command') or '')
                    if run_cmd_re.search(cmd):
                        return orient
                    orient += 1
            elif et == 'assistant' and isinstance(ev.get('message'), dict):
                for block in (ev['message'].get('content') or []):
                    if not isinstance(block, dict) or block.get('type') != 'tool_use':
                        continue
                    saw_any = True
                    name = str(block.get('name') or '')
                    inp = block.get('input') if isinstance(block.get('input'), dict) else {}
                    if name in ('write_file', 'edit_file', 'submit_final_output') or name.endswith(('gpu_run', 'stage_mid', '3lc_run')):
                        return orient
                    if name in ('bash', 'run_command', 'shell') and run_cmd_re.search(str(inp.get('command') or '')):
                        return orient
                    orient += 1
        return orient if saw_any else None

    def _task_granularity_stats(self):
        """Lightweight task-granularity summary for BOARD.md (new_tasks, wall_med_min, orient_calls_med)."""
        tasks = self.state.get('tasks') or {}
        new_tasks = len(tasks)
        wall_mins = []
        orient_vals = []
        cache = getattr(self, '_orient_calls_cache', None)
        if cache is None:
            cache = {}
            self._orient_calls_cache = cache
        for tid, entry in tasks.items():
            if not isinstance(entry, dict):
                continue
            ret_ep = entry.get('returned_epoch')
            start_ep = entry.get('first_started_epoch')
            if start_ep is None and entry.get('deadline_epoch') and (entry.get('task') or {}).get('budget', {}).get('seconds'):
                start_ep = float(entry['deadline_epoch']) - float(entry['task']['budget']['seconds'])
            if isinstance(ret_ep, (int, float)) and isinstance(start_ep, (int, float)) and ret_ep >= start_ep:
                wall_mins.append((float(ret_ep) - float(start_ep)) / 60.0)
            ev_dir = entry.get('evidence')
            if ev_dir and entry.get('status') in TERMINAL:
                ev_path = Path(ev_dir) / 'events.jsonl'
                if ev_path.is_file():
                    try:
                        st = ev_path.stat()
                        ck = (str(ev_path), st.st_mtime_ns, st.st_size)
                    except OSError:
                        ck = None
                    if ck is not None:
                        if ck not in cache:
                            cache[ck] = self._count_pre_run_orientation_calls(ev_path)
                        val = cache[ck]
                        if val is not None:
                            orient_vals.append(val)

        def _med(vals):
            if not vals:
                return None
            s = sorted(vals)
            m = len(s) // 2
            return float(s[m]) if len(s) % 2 else (s[m - 1] + s[m]) / 2.0

        wall_med = _med(wall_mins)
        orient_med = _med(orient_vals)
        return {
            'new_tasks': new_tasks,
            'returned_tasks': len(wall_mins),
            'wall_med_min': round(wall_med, 1) if wall_med is not None else None,
            'orient_calls_med': round(orient_med, 1) if orient_med is not None else None,
        }

    def _gpu_idle_stats(self):
        """Compute live GPU usage (and idle fraction only for dedicated GPU runs)."""
        gpu_budget = int(self.config['budget'].get('gpu_seconds', 0) or 0)
        if gpu_budget <= 0:
            return None
        started = float(self.config.get('started_epoch') or time.time())
        now = min(time.time(), self.research_deadline())
        elapsed = max(1.0, now - started)
        gpu_wall = float((self.budget.data.get('gpu_job_wall_seconds') or 0.0) if hasattr(self, 'budget') else 0.0)
        binding = (self.config.get('mcp') or {}).get('binding') if isinstance(self.config.get('mcp'), dict) else {}
        is_dedicated = bool(
            self.config.get('gpu_dedicated')
            or str(self.config.get('gpu_mode') or '').lower() == 'dedicated'
            or (isinstance(binding, dict) and str(binding.get('gpu_mode') or '').lower() == 'dedicated')
        )
        out = {
            'gpu_mode': 'dedicated' if is_dedicated else 'on_demand_pool',
            'gpu_wall_seconds': round(gpu_wall, 1),
            'gpu_budget_seconds': gpu_budget,
            'elapsed_seconds': round(elapsed, 1),
        }
        if is_dedicated:
            gpu_slots = max(1, int(self.config.get('gpu_count') or (binding.get('gpu_count') if isinstance(binding, dict) else 0) or 1))
            util = min(1.0, max(0.0, gpu_wall / (elapsed * gpu_slots)))
            idle_frac = round(1.0 - util, 4)
            out.update(
                gpu_slots=gpu_slots,
                gpu_idle_fraction=idle_frac,
                gpu_idle_pct=round(idle_frac * 100.0, 1),
            )
        return out

    def refresh_shared_board(self):
        live = self.root / 'live'
        board_dir = live / 'board'
        board_dir.mkdir(parents=True, exist_ok=True)
        scores = self._mid_public_score_map()
        receipts = self._mid_ledger_receipts() if self._is_competition() else []
        ranking = self.rank_candidates(scores=scores, ledger_receipts=receipts)
        health = self._exploration_health(scores=scores, ranking=ranking)
        noop_of = health['noop_of']
        mode = ((self.config.get('selection') or {}).get('mode')
                or (self.config.get('task') or {}).get('metrics', {}).get('direction', 'max'))
        t0_lb, _, _, _ = self._t0_public_score(scores=scores, ledger_receipts=receipts)
        t0_ranked = ranking['by_id'].get('t0-baseline')
        t0_desc = 'Current T0 startpoint'
        if t0_ranked and t0_ranked.get('default_delivery_file'):
            sha_tag = f"#{t0_ranked['default_delivery_sha256'][:10]}" if t0_ranked.get('default_delivery_sha256') else ''
            t0_desc = f"Current T0 startpoint ({t0_ranked['default_delivery_file']}{sha_tag})"
        t0_row = (
            't0-baseline', 'baseline', 'ready', '-',
            f'{float(t0_lb):.6f}' if type(t0_lb) in (int, float) and math.isfinite(t0_lb) else 'pending',
            t0_desc, str(self.root / 'inputs/startpoint'),
        )
        entries = []
        diag_plugin = self.plugins.get('diagnostics') or self.plugins.get('hard_gates')
        dg = diag_plugin.summary(self, ranking=ranking) if (diag_plugin is not None and hasattr(diag_plugin, 'summary')) else None
        unc_map = (dg.get('candidate_uncertainty') or {}) if isinstance(dg, dict) else {}
        cand_tids = set()
        for idx, rec in enumerate(self.state.get('candidates', [])):
            tid = rec.get('task_id', '')
            cand_tids.add(tid)
            rec_id = rec.get('id', tid)
            if rec_id == 't0-baseline' or tid == 't0-baseline':
                continue
            ret = rec.get('return') or {}
            dev_val, _ = self._primary_score(ret)
            ranked_row = ranking['by_id'].get(rec_id) or {}
            pub_val = ranked_row.get('public_score')
            ws = (self.state.get('tasks', {}).get(tid) or {}).get('workspace', '-')
            line = (self.state.get('tasks', {}).get(tid) or {}).get('task', {}).get('line_id', rec.get('family', '-'))
            summary = str(ret.get('conclusion') or ret.get('reason') or '').replace('\n', ' ').replace('|', '/')[:100]
            if (summary.startswith('Candidate files registered; Host scoring and delivery qualification pending')
                    and dev_val is not None):
                dv_ok = (ret.get('delivery_validation') or {}).get('valid') is not False
                summary = f"Host-verified dev={dev_val:.6f} (delivery={'valid' if dv_ok else 'invalid'})"
            if ranked_row.get('lb_source') == 'ledger_unretrievable' and ranked_row.get('unretrievable_public_score') is not None:
                summary = f"[LB_UNAVAILABLE={ranked_row['unretrievable_public_score']:.6g}] {summary}"[:100]
            elif ranked_row.get('file_match') is False and ranked_row.get('scored_file'):
                summary = f"[LB_FILE={ranked_row['scored_file']}] {summary}"[:100]
            if rec_id in noop_of:
                summary = f"[NO-OP={noop_of[rec_id]}] {summary}"[:100]
            parity_st = (rec.get('parity') or {}).get('status')
            if parity_st in ('FAIL', 'WARN'):
                summary = f"[PARITY_{parity_st}] {summary}"[:100]
            unc = unc_map.get(rec_id)
            if isinstance(unc, dict):
                if unc.get('diff_vs_best'):
                    summary = f"[diff={unc['diff_vs_best']}] {summary}"[:100]
                elif unc.get('approx_se') is not None:
                    summary = f"[±{unc['approx_se']:.3f}, n={unc['n']}] {summary}"[:100]
            entries.append((idx, pub_val, dev_val, (
                str(rec_id), str(line), str(ret.get('status') or '-'),
                f'{dev_val:.6f}' if dev_val is not None else '-',
                f'{pub_val:.6f}' if pub_val is not None else '-',
                summary or '-', str(ws),
            )))
        # Include terminal refuted/failed/blocked/stopped/budget_exhausted tasks with no candidate so peers see dead ends and partial work.
        offset = len(entries)
        for tid, t_entry in self.state.get('tasks', {}).items():
            if tid in cand_tids or t_entry.get('status') not in TERMINAL:
                continue
            ret = t_entry.get('return') or {}
            line = (t_entry.get('task') or {}).get('line_id', tid)
            st_lbl = str(t_entry.get('status') or '-')
            raw_sum = str(ret.get('reason') or ret.get('conclusion') or st_lbl).replace('\n', ' ').replace('|', '/')
            if st_lbl == 'refuted':
                prefix = '[REFUTED] '
            elif ret.get('outcome_group') == 'INFRA_CTRL':
                prefix = '[INFRA_FAILED] '
            elif st_lbl in ('budget_exhausted', 'stopped') and t_entry.get('partial_files'):
                prefix = f"[PARTIAL:{len(t_entry['partial_files'])} files] "
            else:
                prefix = ''
            summary = (prefix + raw_sum)[:100]
            entries.append((offset, None, None, (
                str(tid), str(line), st_lbl, '-', '-',
                summary or '-', str(t_entry.get('workspace', '-')),
            )))
            offset += 1

        # Pin top-5 scored entries (real_LB first, then local_dev) + latest 35 rows.
        scored_entries = [e for e in entries if e[1] is not None or e[2] is not None]
        sign = -1.0 if mode == 'max' else 1.0
        scored_entries.sort(key=lambda e: (
            0 if e[1] is not None else 1,
            sign * e[1] if e[1] is not None else 0.0,
            sign * e[2] if e[2] is not None else 0.0,
            e[0],
        ))
        pinned_ids = {e[0] for e in scored_entries[:5]}
        pinned_rows = [e[3] for e in scored_entries[:5]]
        recent_rows = [e[3] for e in entries if e[0] not in pinned_ids][-35:]
        stones_note = ', '.join(f"{s['family']}({s['id']}={s['local_dev']:.4f})" for s in health['stepping_stones'][:3]) or 'none'
        our_lb_vals = [float(t0_lb)] if (type(t0_lb) in (int, float) and math.isfinite(t0_lb)) else []
        for e in entries:
            if type(e[1]) in (int, float) and math.isfinite(e[1]):
                our_lb_vals.append(float(e[1]))
        our_best_lb = (min(our_lb_vals) if mode == 'min' else max(our_lb_vals)) if our_lb_vals else None
        mid_cfg = self.config.get('mid_submissions') or {}
        pub_sota = mid_cfg.get('public_sota_score')
        pub_ref = str(mid_cfg.get('public_sota_ref') or '').strip()
        lb_compare_note = ''
        if type(pub_sota) in (int, float) and math.isfinite(pub_sota):
            our_txt = f"{our_best_lb:.5f}" if our_best_lb is not None else 'pending'
            ref_txt = f"({pub_ref})" if pub_ref else ''
            pub_ahead = our_best_lb is not None and ((float(pub_sota) < our_best_lb) if mode == 'min' else (float(pub_sota) > our_best_lb))
            ahead_tag = ' **PUBLIC_SOTA_AHEAD**' if pub_ahead else ''
            lb_compare_note = f" | our_best_lb={our_txt} | public_sota_lb={float(pub_sota):.5f}{ref_txt}{ahead_tag}"
        elif our_best_lb is not None:
            lb_compare_note = f" | our_best_lb={our_best_lb:.5f}"
        sota_note = ''
        if health.get('best_marginal_gain') is not None:
            sota_note += f" | marginal_gain={health['best_marginal_gain']:.6f}"
        if health.get('remaining_gap') is not None:
            sota_note += f" | gap_to_sota={health['remaining_gap']:.5f}"
            if health.get('last_gap_closure_pct') is not None:
                sota_note += f"(last_closure={health['last_gap_closure_pct']:.2f}%)"
        if health.get('principle_collapse'):
            sota_note += ' | **PRINCIPLE_COLLAPSE**'
        gate_note = (
            ' | **PLATEAU_ADVISORY** (streak>=3; prefer orthogonal donor+blend gain, Top-K weak subproblem+merge, or crossover over full blind rewrite)'
            if health['dual_island_gate_active'] else ''
        )
        ens_note = (
            f" | **ENSEMBLE_WINDOW** (<=20% budget left, {len(health['family_elites'])} diverse families ready — dispatch 1 standard-tier blend/union task)"
            if health.get('ensemble_window') else ''
        )
        diag_note = ''
        if isinstance(dg, dict):
            pv = dg['protocol_validity']
            pv_str = f"{pv['status']}({pv['concordant_pairs']}/{pv['total_pairs']})" if pv['total_pairs'] else pv['status']
            ex_cnt = len(dg['noop_exhausted_tasks'])
            diag_note = f" | cv_validity={pv_str}" + (f" | noop_flagged={ex_cnt}" if ex_cnt else '')
        timing_note = ''
        if self._is_competition():
            timing = self._mid_timing_facts()
            timing_note = f" | time_to_closeout_min={timing['time_to_closeout_min']:.1f}"
            if timing['mid_idle_since_unlock_min'] is not None:
                timing_note += f" | mid_idle_since_unlock_min={timing['mid_idle_since_unlock_min']:.1f}"
        gran = self._task_granularity_stats()
        gran_note = f" | new_tasks={gran['new_tasks']}"
        if gran['wall_med_min'] is not None:
            gran_note += f" | wall_med={gran['wall_med_min']:.1f}m"
        if gran['orient_calls_med'] is not None:
            gran_note += f" | orient_calls_med={gran['orient_calls_med']:.1f}"
        gpu_stats = self._gpu_idle_stats()
        gpu_note = ''
        if gpu_stats is not None:
            if gpu_stats['gpu_mode'] == 'dedicated':
                gpu_note = f" | gpu_used={gpu_stats['gpu_wall_seconds']:.0f}s/{gpu_stats['gpu_budget_seconds']}s | gpu_idle={gpu_stats['gpu_idle_pct']:.0f}%"
            else:
                gpu_note = f" | gpu_used={gpu_stats['gpu_wall_seconds']:.0f}s/{gpu_stats['gpu_budget_seconds']}s (on-demand)"
        health_line = (
            f"> **Exploration Health**: best={health['best_candidate'] or 't0-baseline'}{lb_compare_note} | "
            f"anchor_no_gain_streak={health['anchor_no_gain_streak']} | no_op={health['noop_count']} | "
            f"deanchor={health['deanchor_count']}/{health['total_dispatches']} | "
            f"stepping_stones={stones_note}{sota_note}{diag_note}{timing_note}{gran_note}{gpu_note}{gate_note}{ens_note}"
        )
        header = [
            '# Shared Progress Board (BOARD.md)',
            '',
            health_line,
            '',
            '| candidate | line | status | local_dev | real_LB | summary | workspace |',
            '|---|---|---|---:|---:|---|---|',
        ]
        all_rows = [t0_row] + pinned_rows + recent_rows
        body_lines = header + [f'| {" | ".join(r)} |' for r in all_rows]
        f_elites = health.get('family_elites') or []
        if len(f_elites) >= 2:
            body_lines += [
                '',
                '## Per-Family / Complementary Elites',
                '| family | candidate | local_dev | diversity_vs_best | artifact |',
                '|---|---|---:|---|---|',
            ]
            for fe in f_elites:
                body_lines.append(
                    f"| {fe['family']} | {fe['id']} | {fe['local_dev']:.6f} | {fe['diversity']} | {fe['artifact']} |"
                )
        content = '\n'.join(body_lines) + '\n'
        (board_dir / 'BOARD.md').write_text(content, encoding='utf-8')
        (live / 'BOARD.md').write_text(content, encoding='utf-8')

    def ensure_competition_t0_baseline(self):
        t0_rec = self._competition_t0_record()
        if t0_rec is None:
            return False
        self.state.setdefault('candidates', []).append(t0_rec)
        self.save()
        return True

    def register_baselines(self):
        manifest=self.root/'inputs/STARTPOINT.json'
        if self.config.get('delivery_validation') and manifest.is_file():
            for baseline in read_json(manifest).get('candidates',[]):
                receipt=baseline['evaluation'];delivery=receipt.get('delivery',{})
                if delivery.get('valid') is not True:
                    continue
                tid='baseline-'+baseline['id'];folder=self.root/'candidates'/tid
                paths=freeze_candidate({'path':receipt['candidate'],'delivery_path':delivery['candidate']},folder)
                result={'status':'completed','task_id':tid,'candidate':paths,'delivery_validation':delivery,
                    'evaluation':{'config':{'metric':receipt['metric'],'mode':receipt['mode'],
                        'protocol':receipt['protocol'],'receipt':baseline['host_evaluation']},
                        'results':{**receipt['results'],receipt['metric']:receipt['value']}},
                    'host_evaluation':baseline['host_evaluation']}
                self.state['candidates'].append({'id':tid,'task_id':tid,'return':result,
                    'candidate_sha256':_file_sha256_prefix(paths.get('path')),
                    'source':'host_qualified_startpoint','next_plan':None,'plan_status':'not_applicable',
                    'code_parent_candidate_id':None,'family':'baseline','deanchored':False,
                    'inspiration_ids':[],'followups':[]})
            self.save()
        self.ensure_competition_t0_baseline()

    def prepare_inputs(self):
        inputs = self.root / 'inputs'
        inputs.mkdir()
        snap_kw = dict(
            allow_readonly_symlinks=self._allow_readonly_symlinks(),
            forbidden_symlink_roots=self._forbidden_symlink_roots(),
        )
        for key in ('p_path', 'm_path'):
            snapshot(self.config['inputs'][key], inputs / key, **snap_kw)
        for i, source in enumerate(self.config['inputs'].get('history_paths', [])):
            snapshot(source, inputs / 'history' / str(i), **snap_kw)
        snapshot(self.config['task']['startpoint'], inputs / 'startpoint', **snap_kw)
        self.plugins.dispatch_hook('on_prepare_inputs', self, inputs)
        zoo_src = self.config['inputs'].get('zoo_path')
        if zoo_src and Path(zoo_src).is_dir():
            snapshot(zoo_src, inputs / 'zoo', workspace_copy=True, **snap_kw)
        goal_src = self.config['inputs'].get('goal_md')
        if goal_src and Path(goal_src).is_file():
            shutil.copyfile(goal_src, inputs / 'GOAL.md')
        disc_src = self.config['inputs'].get('discussions_brief')
        if disc_src and Path(disc_src).is_file():
            shutil.copyfile(disc_src, inputs / 'DISCUSSIONS_BRIEF.md')
        diag_src = self.config['inputs'].get('residual_diagnosis')
        if diag_src and Path(diag_src).is_file():
            shutil.copyfile(diag_src, inputs / 'RESIDUAL_DIAGNOSIS.md')
        if self.config.get('startpoint_manifest'):
            shutil.copyfile(self.config['startpoint_manifest'], inputs / 'STARTPOINT.json')
        manifest_doc = {'root': str(inputs), 'p_path': str(inputs / 'p_path'),
            'p_entrypoint': str(inputs / 'p_path/SKILL.md'), 'm_entrypoint': str(inputs / 'm_path/INDEX.md'),
            'm_path': str(inputs / 'm_path'), 'startpoint': str(inputs / 'startpoint'),
            'history_paths': [str(inputs / 'history' / str(i)) for i, _ in enumerate(self.config['inputs'].get('history_paths', []))]}
        if (inputs / 'GOAL.md').is_file():
            manifest_doc['goal_md'] = str(inputs / 'GOAL.md')
        if (inputs / 'DISCUSSIONS_BRIEF.md').is_file():
            manifest_doc['discussions_brief'] = str(inputs / 'DISCUSSIONS_BRIEF.md')
        if (inputs / 'RESIDUAL_DIAGNOSIS.md').is_file():
            manifest_doc['residual_diagnosis'] = str(inputs / 'RESIDUAL_DIAGNOSIS.md')
        if (inputs / 'deanchor_startpoint').is_dir():
            manifest_doc['deanchor_startpoint'] = str(inputs / 'deanchor_startpoint')
        if (inputs / 'zoo').is_dir():
            manifest_doc['zoo_path'] = str(inputs / 'zoo')
            if (inputs / 'zoo/INDEX.md').is_file():
                manifest_doc['zoo_entrypoint'] = str(inputs / 'zoo/INDEX.md')
        write_json(inputs / 'manifest.json', manifest_doc)
        prepared_path = inputs/'STARTPOINT.json'
        if prepared_path.exists():
            prepared = read_json(prepared_path)
            selected = prepared['selected']
            manifest = read_json(inputs/'manifest.json')
            manifest['prepared_startpoint'] = {'manifest':str(prepared_path),
                'candidate_file':Path(selected['candidate']).name,
                'metric':selected['evaluation']['metric'],'value':selected['evaluation']['value'],
                'valid':selected['evaluation']['valid'],'source_coverage':prepared.get('source_coverage',{}),
                'frontiers':prepared.get('frontiers',{})}
            write_json(inputs/'manifest.json',manifest)
        role_prefix = 'competition_' if self._is_competition() else ''
        for role in ('director', 'executor'):
            shutil.copyfile(HERE / f'{role_prefix}{role}_role.md', inputs / f'{role}_role.md')
        implementation = self.root / 'implementation'
        implementation.mkdir()
        for name in ['director.py','director_native.py','director_budget.py','director_outcomes.py','mcp_binding.py','model_zoo.py','comp_repo.py']+(['task_api.py'] if self.config.get('solution_api') else []):
            shutil.copyfile(HERE / name, implementation / name)
        plugin_files = {}
        for src in self.plugins.source_files():
            plugin_files[str(src)] = __import__('hashlib').sha256(src.read_bytes()).hexdigest()
        write_json(implementation / 'PLUGIN_SNAPSHOT.json', {
            'schema_version': 1, 'plugins': self.plugins.names(), 'files': plugin_files,
        })
        scope = (
            'all' if self.config['backend'] == 'native' and self.config.get('evaluation')
            else ('native' if self.config['backend'] == 'native'
                  else ('evaluation' if self.config.get('evaluation') else None))
        )
        if scope:
            subprocess.run(
                host_cli_command(
                    self.config['native']['host_source'],
                    'implementation-snapshot',
                    '--output', str(implementation),
                    '--scope', scope,
                    host_python=_host_python(self.config),
                ),
                check=True,
                capture_output=True,
                text=True,
            )
        preflight = self.config.get('preflight_path')
        if preflight:
            shutil.copyfile(preflight, inputs / 'PREFLIGHT.json')
        write_json(self.root / 'VERSIONS.json', {
            'code_commit': git_version(HERE.parent.parent), 'methods': {**METHOD_VERSIONS, 'P': self.config['inputs']['p_version']},
            'p_source': self.config['inputs']['p_path'], 'm_source': self.config['inputs']['m_path'],
            'p_version': self.config['inputs']['p_version'], 'm_version': self.config['inputs']['m_version'],
            'role_version': ROLE_VERSION, 'roles': ['inputs/director_role.md', 'inputs/executor_role.md'],
            'method_delivery': 'exact frozen P/M entry text inline; readonly reference paths',
            'closeout': self.config.get('closeout', {}), 'director_feedback_protocol': 'revisioned supersession/v3',
            'research_stop_policy': self.config.get('research_stop_policy', 'agent-decides'),
            'delivery_reserve_seconds': self.config.get('delivery_reserve_seconds', 0),
            'history_sources': self.config['inputs'].get('history_paths', []),
            'host_commit': git_version(self.config.get('native', {}).get('host_source', HERE)),
            'u_enabled': False, 'backend': self.config['backend']})
        self._ensure_orientation_skeleton()

    def save(self):
        director = self.state.get('director')
        if director and director.get('owner'):
            self.state['director_history'][director['owner']] = dict(director)
        write_json(self.root / 'STATE.json', self.state)
        if hasattr(self, 'budget'):
            self.publish_live(force=True)

    @staticmethod
    def _scan_partial_workspace_files(workspace_path, limit=8):
        """Bounded scan of reusable artifacts left behind in a partial/timed-out workspace."""
        if not workspace_path:
            return []
        root = Path(workspace_path)
        if not root.is_dir():
            return []
        skip_dirs = {'.agent-home', 'control', 'artifacts', '__pycache__', '.git', '.agents', 'logs', 'mid-staging'}
        skip_files = {
            'TASK.json', 'RETURN.json', 'SAVE.json', 'CANDIDATE_CHECKPOINT.json',
            'GPU_REQUEST.json', 'GPU_RESPONSE.json', 'GPU_CONTROL_REQUEST.json',
            'GPU_CONTROL_RESPONSE.json', 'MID_FEEDBACK.json', 'checks.json',
        }
        keep_exts = {'.py', '.pkl', '.npz', '.npy', '.pt', '.pth', '.ckpt', '.csv', '.parquet', '.json', '.joblib', '.onnx', '.md'}
        found = []
        root_depth = len(root.parts)
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                cur = Path(dirpath)
                depth = len(cur.parts) - root_depth
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith('.'))
                if depth >= 3:
                    dirnames[:] = []
                for fname in sorted(filenames):
                    if fname in skip_files or fname.startswith('.'):
                        continue
                    if Path(fname).suffix.lower() not in keep_exts:
                        continue
                    found.append(str((cur / fname).relative_to(root)))
                    if len(found) >= limit:
                        return found
        except OSError:
            pass
        return found

    def _task_wrap_up_reserve_seconds(self, budget_seconds):
        raw = self.config.get('task_wrap_up_seconds')
        if raw is not None:
            reserve = max(0.0, float(raw))
        elif self._is_competition() and budget_seconds >= 600:
            reserve = min(300.0, max(120.0, round(float(budget_seconds) * 0.12)))
        else:
            reserve = 0.0
        if reserve <= 0.0 or budget_seconds <= 0:
            return 0.0
        return min(reserve, float(budget_seconds) * 0.45)

    def _enter_task_wrap_up(self, tid, entry, process):
        """Transition a running task into a short file-only delivery_only wrap-up turn before hard deadline."""
        stop_owned(entry, process)
        if self.config['budget'].get('gpu_seconds', 0):
            self.close_gpu_jobs(f"GPU_WRAPUP-{tid}-{entry.get('native_invocations', 0)}.json", workspaces=[entry['workspace']])
        actual = native_session(entry['evidence']) if entry.get('evidence') else None
        if actual:
            entry.update(session=actual, resume=True)
        output = Path(entry.get('output', Path(entry['workspace']) / 'RETURN.json'))
        if output.exists() and entry.get('evidence'):
            archive = Path(entry['evidence']) / 'RETURN.research-end.json'
            if not archive.exists():
                shutil.copyfile(output, archive)
            output.unlink()
        entry.pop('transport_retry_at', None)
        entry.pop('transport_retry_delay', None)
        full_dl = entry.get('full_deadline_epoch') or entry['deadline_epoch']
        entry.update(
            status='pending',
            delivery_only=True,
            resume_pending=True,
            wrap_up_triggered=True,
            deadline_epoch=full_dl,
        )
        self.event('task.wrap_up_started', {
            'task_id': tid,
            'remaining_seconds': round(max(0.0, full_dl - time.time()), 1),
            'native_invocations': entry.get('native_invocations', 0),
        })
        self.save()

    def task_feedback(self, tid, entry):
        active = entry['status'] in ('pending', 'running', 'evaluating')
        previous = entry.get('return')
        pid = entry.get('pid')
        identity = entry.get('process_identity')
        process = self.processes.get(entry.get('owner', tid))
        alive = bool(entry['status'] == 'running' and identity and pid and process_identity(pid) == identity and
                     (process is None or process.poll() is None))
        exec_info = {'source': 'SYSTEM_PROBE', 'native_invocation': entry.get('native_invocations', 0),
            'host_process_alive': alive if entry['status'] == 'running' else None,
            'workspace': entry['workspace'], 'workspace_exists_on_host': Path(entry['workspace']).is_dir(),
            'workspace_access': 'not_mounted_while_active' if active else 'readonly_on_next_director_turn',
            'recovery_in_progress': bool(active and previous and previous.get('native_interruption'))}
        if not active and entry.get('partial_files'):
            exec_info['partial_workspace_available'] = True
            exec_info['partial_files'] = list(entry['partial_files'][:8])
        return {'task': entry['task'], 'status': entry['status'],
            'return': None if active else previous,
            'previous_return': previous if active else None,
            'execution': exec_info}

    def publish_live(self, force=False):
        if not force and time.time() - self.last_live_publish < 2.0:
            return
        now=min(time.time(),self.research_deadline())
        meter=self.state.setdefault('research_capacity',{'last_epoch':self.config['started_epoch'],
            'occupied':0,'slot_seconds':0,'idle_slot_seconds':0})
        elapsed=max(0,now-meter['last_epoch']);capacity=self.config['max_executors']
        meter['slot_seconds']+=capacity*elapsed
        meter['idle_slot_seconds']+=max(0,capacity-meter['occupied'])*elapsed
        meter.update(last_epoch=now,occupied=sum(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values()))
        meter['idle_slot_fraction']=meter['idle_slot_seconds']/meter['slot_seconds'] if meter['slot_seconds'] else None
        meter['scope']='Controller research slots: pending/running/evaluating; GPU utilization is separate'
        with self.budget.lock:
            self.budget.data['research_capacity']=dict(meter)
        folder = self.root / 'live'
        folder.mkdir(exist_ok=True)
        live_payload = {'revision': self.state['revision'], 'phase': self.state['phase'],
            'status': self.state['status'],
            'candidates': [{'task_id': row['task_id'], 'candidate': row['return']['candidate'],
                'evaluation': row['return']['evaluation'],
                'delivery_validation':row['return'].get('delivery_validation')} for row in self.state.get('candidates', [])],
            'tasks': {tid: self.task_feedback(tid, e)
                for tid, e in self.state['tasks'].items()}, 'decisions': self.state['decisions'], 'generated_epoch': time.time()}
        self.plugins.dispatch_hook('on_publish_live', self, live_payload)
        write_json(folder / 'STATE.json', live_payload)
        write_json(folder / 'COST.json', {**self.budget_context(), 'view_only': True,
            'ledger_source': str(self.root / 'COST.json'), 'generated_epoch': time.time()})
        self.last_live_publish = time.time()
        if self.config['budget'].get('gpu_seconds'):
            path=self.root/'control/GPU_BUDGET.json'
            sig=(path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
            last_sig=getattr(self, '_last_gpu_budget_sig', object())
            last_save=getattr(self, '_last_gpu_budget_save', 0.0)
            if sig != last_sig and (force or (time.time() - last_save >= 15.0)):
                ledger=read_json(path) if path.exists() else {}
                jobs=list(ledger.get('jobs',{}).values())
                with self.budget.lock:
                    self.budget.data.update(gpu_seconds=None if jobs else 0,
                        gpu_job_wall_seconds=sum(job.get('charged_seconds',0) for job in jobs),
                        gpu_job_reserved_seconds=sum(job.get('reserved_seconds',0) for job in jobs),
                        gpu_job_wall_by_line={owner:{'charged_seconds':sum(j.get('charged_seconds',0) for j in jobs if j.get('owner')==owner),
                            'reserved_seconds':sum(j.get('reserved_seconds',0) for j in jobs if j.get('owner')==owner)}
                            for owner in {j.get('owner') for j in jobs}})
                self.budget.save()
                self._last_gpu_budget_sig = sig
                self._last_gpu_budget_save = time.time()

    def method_entries(self):
        inputs = self.root / 'inputs'
        return {name: {'path': str(path), 'version': self.config['inputs'][version], 'content': path.read_text()}
                for name, path, version in [('P', inputs / 'p_path/SKILL.md', 'p_version'),
                                             ('M', inputs / 'm_path/INDEX.md', 'm_version')]}

    @staticmethod
    def _strip_frontmatter(text):
        raw = str(text or '')
        if raw.startswith('---\n'):
            end = raw.find('\n---\n', 4)
            if end != -1:
                return raw[end + 5:].lstrip('\n')
        return raw

    def _install_native_skills(self, workspace):
        """Mount frozen P/M sub-skills into <workspace>/.agents/skills for native progressive disclosure."""
        if not self._is_competition():
            return []
        installed = []
        dst_root = Path(workspace) / '.agents' / 'skills'
        for base in (self.root / 'inputs/p_path/skills', self.root / 'inputs/m_path/skills'):
            if not base.is_dir():
                continue
            for skill_dir in sorted(base.iterdir()):
                if not skill_dir.is_dir() or skill_dir.is_symlink() or not (skill_dir / 'SKILL.md').is_file():
                    continue
                target = dst_root / skill_dir.name
                if not target.exists():
                    dst_root.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(skill_dir, target, symlinks=False)
                installed.append(skill_dir.name)
        return installed

    @staticmethod
    def _extract_numeric_eval_slices(res, primary_metric=None, *, limit=8):
        """Extract up to `limit` finite numeric slice metrics from evaluation.results (excluding primary & booleans)."""
        if not isinstance(res, dict):
            return {}
        skip = {primary_metric, 'valid', 'delivery_valid'}
        slices = {}
        for k, v in res.items():
            if k in skip or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(v):
                slices[k] = v
                if len(slices) >= limit:
                    break
        return slices

    @staticmethod
    def _clean_next_plan(val, *, max_len=300):
        if val is None:
            return None
        s = str(val).strip()
        if not s or s.lower() in ('none', 'null', 'n/a'):
            return None
        return s.replace('\n', ' ')[:max_len]

    def _slim_competition_feedback(self, feedback, candidate_pool=None):
        """Lossless feedback slimming: full active + compact latest 3 returned + 1-line index for ALL older terminal tasks."""
        if not isinstance(feedback, dict):
            return feedback, 0
        sel = self.config.get('selection') or {}
        ev_cfg = self.config.get('evaluation') or {}
        primary_metric = sel.get('metric') or ev_cfg.get('metric') or self.config['task']['metrics'].get('primary', 'dev_score')

        # Build chronological return rank map: live returned_epoch > candidate return position > RETURN.json mtime > dispatch order.
        cand_return_pos = {}
        pool_src = candidate_pool if isinstance(candidate_pool, list) else self.state.get('candidates', [])
        for pos, row in enumerate(pool_src):
            if isinstance(row, dict) and row.get('task_id'):
                cand_return_pos[row['task_id']] = pos
        tasks_state = self.state.get('tasks', {})

        def _terminal_recency_key(item):
            orig_idx, tid, view = item
            t_entry = tasks_state.get(tid) if isinstance(tasks_state, dict) else None
            ret_ep = None
            if isinstance(t_entry, dict) and type(t_entry.get('returned_epoch')) in (int, float):
                ret_ep = float(t_entry['returned_epoch'])
            cand_pos = cand_return_pos.get(tid, -1)
            ret_mtime = 0.0
            if ret_ep is None and cand_pos < 0:
                ret_file = self.root / 'tasks' / str(tid) / 'RETURN.json'
                try:
                    if ret_file.is_file():
                        ret_mtime = float(ret_file.stat().st_mtime)
                except OSError:
                    pass
            return (
                1 if ret_ep is not None else 0,
                ret_ep if ret_ep is not None else 0.0,
                cand_pos,
                ret_mtime,
                orig_idx,
            )

        active_items = []
        terminal_items = []
        for idx, (tid, view) in enumerate(feedback.items()):
            if not isinstance(view, dict):
                continue
            st = view.get('status')
            if st in TERMINAL:
                terminal_items.append((idx, tid, view))
            else:
                active_items.append((tid, view))
        terminal_items.sort(key=_terminal_recency_key)
        recent_tids = {tid for _, tid, _ in terminal_items[-3:]}

        def _compact_view(view, *, is_terminal):
            out = {'status': view.get('status')}
            task = view.get('task')
            if isinstance(task, dict):
                t_slim = {
                    k: task[k] for k in ('id', 'line_id', 'executor_tier', 'family', 'deanchor', 'startpoint')
                    if task.get(k) not in (None, '', [], {})
                }
                if not is_terminal and task.get('question'):
                    t_slim['question'] = str(task['question'])[:200]
                if not is_terminal and task.get('budget'):
                    t_slim['budget'] = task['budget']
                out['task'] = t_slim
            ex = view.get('execution')
            if isinstance(ex, dict):
                ex_slim = {k: ex[k] for k in ('workspace', 'native_invocations', 'elapsed_seconds', 'partial_workspace_available', 'partial_files') if ex.get(k) not in (None, [])}
                if ex_slim:
                    out['execution'] = ex_slim
            ret = view.get('return')
            if isinstance(ret, dict):
                ev = ret.get('evaluation') or {}
                res = ev.get('results') if isinstance(ev, dict) else None
                cand = ret.get('candidate') if isinstance(ret.get('candidate'), dict) else None
                dv = ret.get('delivery_validation') if isinstance(ret.get('delivery_validation'), dict) else None
                r_slim = {'status': ret.get('status')}
                if ret.get('conclusion'):
                    r_slim['conclusion'] = str(ret['conclusion'])[:240]
                if ret.get('reason'):
                    r_slim['reason'] = str(ret['reason'])[:160]
                np_txt = self._clean_next_plan(ret.get('next_plan'), max_len=300)
                if np_txt:
                    r_slim['next_plan'] = np_txt
                if ret.get('native_interruption'):
                    r_slim['native_interruption'] = ret['native_interruption']
                if ret.get('outcome_group') and ret.get('status') != 'completed':
                    r_slim['outcome_group'] = ret['outcome_group']
                if isinstance(res, dict):
                    compact_res = {}
                    if primary_metric and primary_metric in res:
                        compact_res[primary_metric] = res[primary_metric]
                    if 'valid' in res:
                        compact_res['valid'] = res['valid']
                    slices = self._extract_numeric_eval_slices(res, primary_metric, limit=8)
                    compact_res.update(slices)
                    if compact_res:
                        r_slim['evaluation_results'] = compact_res
                if cand:
                    r_slim['candidate'] = {k: cand[k] for k in ('path', 'delivery_path') if cand.get(k)}
                if dv and dv.get('valid') is not None:
                    r_slim['delivery_valid'] = dv['valid']
                out['return'] = r_slim
            return out

        def _one_line_terminal(view):
            st = view.get('status')
            row = {'status': st}
            task = view.get('task') if isinstance(view.get('task'), dict) else {}
            if task.get('line_id'):
                row['line_id'] = task['line_id']
            ret = view.get('return') if isinstance(view.get('return'), dict) else {}
            if st != 'completed' and ret.get('outcome_group'):
                row['outcome_group'] = ret['outcome_group']
            res = ((ret.get('evaluation') or {}).get('results'))
            if isinstance(res, dict) and primary_metric in res and type(res[primary_metric]) in (int, float) and math.isfinite(res[primary_metric]):
                row['score'] = res[primary_metric]
            # Preserve failure/block reason verbatim for non-completed tasks so Director never re-dispatches dead ends.
            raw_note = (ret.get('reason') or ret.get('conclusion')) if st != 'completed' else (ret.get('conclusion') or ret.get('reason'))
            if raw_note:
                cap = 160 if st != 'completed' else 100
                row['summary'] = str(raw_note).replace('\n', ' ')[:cap]
            ex = view.get('execution') if isinstance(view.get('execution'), dict) else {}
            if ex.get('partial_files'):
                row['partial_files'] = list(ex['partial_files'][:6])
            return row

        slim_fb = {}
        for tid, view in active_items:
            slim_fb[tid] = _compact_view(view, is_terminal=False)
        for _, tid, view in terminal_items:
            if tid in recent_tids:
                slim_fb[tid] = _compact_view(view, is_terminal=True)
            else:
                slim_fb[tid] = _one_line_terminal(view)
        return slim_fb, 0

    def _slim_competition_candidate_pool(self, pool, phase='research'):
        """Lossless candidate_pool slimming: 1-line index for EVERY candidate + rich slices/next_plan on featured rows."""
        if not isinstance(pool, list):
            return pool, 0
        sel = self.config.get('selection') or {}
        ev_cfg = self.config.get('evaluation') or {}
        metric = sel.get('metric') or ev_cfg.get('metric') or self.config['task']['metrics'].get('primary', 'dev_score')
        mode = sel.get('mode') or ev_cfg.get('mode') or self.config['task']['metrics'].get('direction', 'max')
        sign = 1.0 if mode == 'max' else -1.0

        def _dev_val(item):
            res = ((item.get('evaluation') or {}).get('results'))
            if isinstance(res, dict) and res.get('valid') is not False:
                val = res.get(metric)
                if type(val) in (int, float) and math.isfinite(val):
                    return float(val)
            return None

        indexed = list(enumerate(pool))
        dev_ranked = [
            (sign * dv, idx) for idx, it in indexed
            if isinstance(it, dict) for dv in (_dev_val(it),) if dv is not None
        ]
        dev_ranked.sort(key=lambda x: (-x[0], x[1]))

        featured_indices = set()
        # Always feature t0-baseline, any MID-scored/unretrievable-LB candidate, and overall_best.
        for idx, it in indexed:
            if not isinstance(it, dict):
                continue
            di = it.get('delivery_identity') if isinstance(it.get('delivery_identity'), dict) else {}
            roles = it.get('archive_roles') or []
            if (it.get('id') == 't0-baseline'
                    or it.get('public_score') is not None
                    or di.get('unretrievable_public_score') is not None
                    or 'overall_best' in roles):
                featured_indices.add(idx)

        if phase == 'closeout':
            valid_ranked = [
                idx for _, idx in dev_ranked
                if ((pool[idx].get('delivery_validation') or {}).get('valid') is not False)
            ]
            for idx in valid_ranked[:12]:
                featured_indices.add(idx)
            if not featured_indices:
                featured_indices = set(range(min(len(pool), 12)))
        else:
            for _, idx in dev_ranked[:5]:
                featured_indices.add(idx)
            for idx, _ in indexed[-3:]:
                featured_indices.add(idx)

        slim_items = []
        for idx, it in indexed:
            if not isinstance(it, dict):
                continue
            cand = it.get('candidate') if isinstance(it.get('candidate'), dict) else {}
            dv = it.get('delivery_validation') if isinstance(it.get('delivery_validation'), dict) else {}
            res = ((it.get('evaluation') or {}).get('results'))
            dev_val = _dev_val(it)
            eval_slices = self._extract_numeric_eval_slices(res, metric, limit=8)

            if idx in featured_indices:
                cand_slim = {}
                if cand.get('path'):
                    cand_slim['path'] = cand['path']
                if cand.get('delivery_path') and cand.get('delivery_path') != cand.get('path'):
                    cand_slim['delivery_path'] = cand['delivery_path']
                row = {
                    'id': it.get('id'),
                    'task_id': it.get('task_id'),
                    'dev_score': dev_val,
                    'public_score': it.get('public_score'),
                    'delivery_valid': dv.get('valid'),
                    'candidate': cand_slim,
                }
                for opt_k in ('workspace', 'family', 'parent_id', 'children_count', 'deanchored', 'delivery_identity'):
                    if it.get(opt_k) not in (None, '', [], {}):
                        row[opt_k] = it[opt_k]
                inh = it.get('inheritable_files')
                if phase != 'closeout' and isinstance(inh, list) and inh:
                    row['inheritable_files'] = inh[:8]
                if eval_slices:
                    row['eval_slices'] = eval_slices
                if it.get('conclusion'):
                    row['conclusion'] = str(it['conclusion']).replace('\n', ' ')[:240]
                if phase != 'closeout':
                    np_txt = self._clean_next_plan(it.get('next_plan'), max_len=300)
                    if np_txt:
                        row['next_plan'] = np_txt
            else:
                # Non-featured candidate: keep a compact 1-line index so EVERY stepping stone remains visible.
                row = {
                    'id': it.get('id'),
                    'task_id': it.get('task_id'),
                }
                if it.get('family'):
                    row['family'] = it['family']
                if dev_val is not None:
                    row['dev_score'] = dev_val
                if it.get('public_score') is not None:
                    row['public_score'] = it['public_score']
                if dv.get('valid') is not None:
                    row['delivery_valid'] = dv['valid']
                if it.get('deanchored') is not None:
                    row['deanchored'] = it['deanchored']
            slim_items.append(row)
        return slim_items, 0

    def _collect_prior_findings_docs(self, *, deanchor=False):
        """Deterministically gather PRIOR_FINDINGS*, DISCUSSIONS_BRIEF*, and RESIDUAL_DIAGNOSIS*.md for cacheable prefix."""
        prefixes = ('PRIOR_FINDINGS', 'DISCUSSIONS_BRIEF', 'RESIDUAL_DIAGNOSIS')
        roots = [self.root / 'inputs', self.root / 'inputs/m_path']
        if not deanchor:
            roots.append(self.root / 'inputs/startpoint')
        for item in self.config.get('native', {}).get('readonly_paths', []) or []:
            if deanchor and isinstance(item, dict) and item.get('anchor'):
                continue
            raw = (item.get('source') or item.get('path')) if isinstance(item, dict) else item
            if raw:
                roots.append(Path(raw))
        found = []
        seen = set()
        for src in roots:
            try:
                if src.is_file() and src.name.upper().startswith(prefixes) and src.suffix.lower() == '.md':
                    res = src.resolve()
                    if res not in seen:
                        seen.add(res)
                        found.append(src)
                elif src.is_dir():
                    for p in sorted(src.glob('*.md'), key=lambda x: x.name):
                        if p.is_file() and p.name.upper().startswith(prefixes):
                            res = p.resolve()
                            if res not in seen:
                                seen.add(res)
                                found.append(p)
            except OSError:
                continue
        found.sort(key=lambda p: (p.name, str(p)))
        docs = []
        seen_content = set()
        for p in found:
            try:
                text = p.read_text(encoding='utf-8')
            except OSError:
                continue
            if text.strip():
                sig = (p.name, hashlib.sha256(text.encode('utf-8')).hexdigest())
                if sig in seen_content:
                    continue
                seen_content.add(sig)
                docs.append({'name': p.name, 'path': str(p), 'content': text})
        return docs

    def _research_store_dir(self):
        return self.root / 'live' / 'research'

    def _orientation_path(self):
        return self.root / 'live' / 'orientation' / 'ORIENTATION.md'

    def _ensure_orientation_skeleton(self):
        """Generate Host-maintained live/ORIENTATION.md skeleton once (idempotent)."""
        orient_p = self._orientation_path()
        mirror_p = self.root / 'live' / 'ORIENTATION.md'
        if orient_p.is_file():
            if not mirror_p.is_file():
                try:
                    mirror_p.write_text(orient_p.read_text(encoding='utf-8'), encoding='utf-8')
                except OSError:
                    pass
            return orient_p
        orient_p.parent.mkdir(parents=True, exist_ok=True)
        task_cfg = self.config.get('task') or {}
        metrics = task_cfg.get('metrics') or {}
        native = self.config.get('native') or {}
        mcp_cfg = self.config.get('mcp') or {}
        binding = mcp_cfg.get('binding') if isinstance(mcp_cfg.get('binding'), dict) else {}
        caps = list(mcp_cfg.get('tool_capabilities') or [])
        mid_cfg = self.config.get('mid_submissions') if isinstance(self.config.get('mid_submissions'), dict) else {}
        sp_dir = self.root / 'inputs/startpoint'
        sp_files = []
        if sp_dir.is_dir():
            try:
                sp_files = sorted(p.name for p in sp_dir.iterdir() if not p.name.startswith('.'))[:12]
            except OSError:
                sp_files = []
        data_hint = str(native.get('data_path') or 'workspace/data (if mounted)')
        sub_name = (
            mid_cfg.get('submission_filename')
            or binding.get('submission_filename')
            or ('kernel-metadata.json + offline bundle' if self._is_kernels_only_competition() else 'submission.csv')
        )
        lines = [
            '# Environment & Task Orientation (ORIENTATION.md)',
            '',
            '## Host Facts',
            f"- **Primary Metric**: `{metrics.get('primary', 'score')}` (`direction={metrics.get('direction', 'max')}`)",
            f"- **Data Path**: `{data_hint}`",
            f"- **Startpoint Entries**: {', '.join(f'`{n}`' for n in sp_files) if sp_files else '(none)'}",
            f"- **Delivery Contract**: `{'Type C (kernels-only offline bundle)' if self._is_kernels_only_competition() else 'Direct submission'}` | expected target: `{sub_name}` | `delivery_validation={bool(self.config.get('delivery_validation'))}`",
            f"- **Bound Tools**: {', '.join(caps) if caps else '(local workspace tools)'}",
        ]
        if binding.get('gpu_host') or binding.get('gpu_mib'):
            lines.append(f"- **GPU Pool**: host=`{binding.get('gpu_host') or 'dynamic'}`, gpu_mib=`{binding.get('gpu_mib', 0)}` (pass `wait_seconds=300..900` on `gpu_control(action=status)`)")
        lines += [
            f"- **Shared Research Archive**: `{self._research_store_dir()}` (read-only)",
            '',
            '## Executor-Reported Environment Facts (Append-Only)',
            '',
        ]
        content = '\n'.join(lines)
        orient_p.write_text(content, encoding='utf-8')
        mirror_p.write_text(content, encoding='utf-8')
        return orient_p

    def _append_orientation_env_facts(self, tid, env_facts):
        """Deduplicate and append verified Executor env_facts to ORIENTATION.md (capped at 2 KB)."""
        if not isinstance(env_facts, list) or not env_facts:
            return
        orient_p = self._ensure_orientation_skeleton()
        mirror_p = self.root / 'live' / 'ORIENTATION.md'
        max_bytes = 2048
        try:
            current_text = orient_p.read_text(encoding='utf-8')
        except OSError:
            return
        cur_bytes = len(current_text.encode('utf-8'))
        recorded = self.state.setdefault('orientation_env_facts', [])
        seen_norm = {re.sub(r'\s+', ' ', str(x).strip().lower()) for x in recorded if str(x).strip()}
        new_lines = []
        for raw in env_facts:
            if not isinstance(raw, str):
                continue
            clean = re.sub(r'\s+', ' ', raw.strip())[:160]
            if not clean:
                continue
            norm = clean.lower()
            if norm in seen_norm or norm in current_text.lower():
                continue
            line = f'- [{tid}] {clean}\n'
            line_bytes = len(line.encode('utf-8'))
            if cur_bytes + line_bytes > max_bytes:
                break
            seen_norm.add(norm)
            recorded.append(clean)
            new_lines.append(line)
            cur_bytes += line_bytes
        if not new_lines:
            return
        updated = current_text + ''.join(new_lines)
        orient_p.write_text(updated, encoding='utf-8')
        mirror_p.write_text(updated, encoding='utf-8')

    def _collect_handoff_cards(self, entry):
        """Collect <=2KB HANDOFF.md cards from continued/inspired/required upstream roots. NEVER when deanchor=True."""
        if entry.get('deanchor') or (entry.get('task') or {}).get('deanchor'):
            return [], ''
        candidates = []
        seen_paths = set()

        def _add_root(label, root_path):
            if not root_path:
                return
            p = Path(root_path) / 'HANDOFF.md'
            if not p.is_file():
                return
            try:
                res = p.resolve()
            except OSError:
                return
            if res in seen_paths:
                return
            try:
                raw = p.read_bytes()
            except OSError:
                return
            text = raw[:2048].decode('utf-8', errors='replace').strip()
            if not text:
                return
            seen_paths.add(res)
            candidates.append({'label': label, 'path': str(p), 'content': text})

        if entry.get('workspace_copy') and entry.get('source'):
            _add_root('continued_workspace', entry['source'])
        by_id = {r.get('id'): r for r in self._all_candidate_records() if r.get('id')}
        for cid in (entry.get('inspiration_ids') or []):
            rec = by_id.get(cid)
            if not rec:
                continue
            t_entry = self.state.get('tasks', {}).get(rec['task_id'])
            if t_entry and t_entry.get('workspace'):
                _add_root(f'inspiration:{cid}', t_entry['workspace'])
            cand = (rec.get('return') or {}).get('candidate')
            if isinstance(cand, dict) and cand.get('path'):
                _add_root(f'inspiration:{cid}', Path(cand['path']).parent)
        for dep in (entry.get('resolved_dependencies') or []):
            if isinstance(dep, dict) and dep.get('mount_root'):
                _add_root(f"dependency:{dep.get('candidate_id', '-')}", dep['mount_root'])
        cards = candidates[:3]
        if not cards:
            return [], ''
        parts = []
        for c in cards:
            parts.append(f"### {c['label']} (`{c['path']}`)\n\n{c['content']}")
        return cards, '\n\n'.join(parts)

    def _research_context_hint(self):
        """Derive a concise competition/problem domain anchor for deep_research query disambiguation."""
        parts = []
        mid = self.config.get('mid_submissions')
        comp = str((mid.get('competition') if isinstance(mid, dict) else '') or '').strip()
        if comp:
            parts.append(f'competition={comp}')
        task_name = str((self.config.get('task') or {}).get('name') or '').strip()
        if task_name and task_name.lower() != comp.lower():
            parts.append(task_name)
        goal_file = self.root / 'inputs/GOAL.md'
        if goal_file.is_file():
            try:
                for raw in goal_file.read_text(encoding='utf-8', errors='replace').splitlines():
                    line = re.sub(r'^[#>\-\*\s]+', '', raw).strip()
                    if line:
                        parts.append(line)
                        if len(' | '.join(parts)) >= 180:
                            break
            except OSError:
                pass
        return re.sub(r'\s+', ' ', ' | '.join(parts)).strip()[:240]

    def _collect_linked_research_briefs(self, entry, max_reports=2, max_chars_each=2600):
        """Return compact synthesized bodies (without raw appendix) for dr-* reports linked to this task."""
        refs = [str(r).strip() for r in (entry.get('research_refs') or []) if str(r).strip()]
        if not refs:
            return ''
        store = self._research_store_dir()
        if not store.is_dir():
            return ''
        from rsi_agent.host_tools.deep_research import extract_synthesis_body
        blocks = []
        seen = set()
        for rid in refs:
            if rid in seen or len(blocks) >= max_reports:
                continue
            seen.add(rid)
            p = store / f'{rid}.md'
            if not p.is_file():
                continue
            try:
                body = extract_synthesis_body(p.read_text(encoding='utf-8', errors='replace'), max_chars=max_chars_each)
            except OSError:
                continue
            if body:
                blocks.append(f'### [{rid}] (`{p}`)\n\n{body}')
        return '\n\n---\n\n'.join(blocks)

    def _research_archive_summary(self):
        """Read live/research/INDEX.json plus any running async research jobs."""
        store = self._research_store_dir()
        idx_path = store / 'INDEX.json'
        items = []
        if idx_path.is_file():
            try:
                data = read_json(idx_path)
                if isinstance(data, dict) and isinstance(data.get('items'), list):
                    items = [it for it in data['items'] if isinstance(it, dict)]
            except (OSError, ValueError):
                items = []
        running = [
            j for j in (self.state.get('async_research_jobs') or {}).values()
            if isinstance(j, dict) and j.get('status') == 'running'
        ]
        if not items and not running:
            return [], ''
        lines = [f'档案目录：`{store}`（只读共享，已去重持久化；需要详情可按路径读取全文）。']
        for it in items[-20:]:
            rid = it.get('id') or '-'
            q = str(it.get('question') or '').replace('\n', ' ')[:120]
            rp = it.get('report_path') or (str(store / it['report_file']) if it.get('report_file') else '-')
            lines.append(f'- **[{rid}]** {q} → `{rp}`')
            for sl in (it.get('summary_lines') or [])[:3]:
                lines.append(f'  - {str(sl).replace(chr(10), " ")[:260]}')
        for j in running:
            lines.append(f"- **[RUNNING {j.get('id')}]** {str(j.get('question') or '')[:120]}")
        return items, '\n'.join(lines)

    def _director_notes_markdown(self):
        """Render recent DIRECTOR_NOTES plus all open hypotheses without losing append-only IDs."""
        notes = self.state.get('director_notes') or []
        if not notes:
            return ''
        recent = notes[-12:]
        recent_ids = {n.get('id') for n in recent}
        open_hyps = [n for n in notes if n.get('kind') == 'hypothesis' and n.get('id') not in recent_ids]
        selected = open_hyps + recent
        lines = [f'完整只增日志：`{self.root / "live/DIRECTOR_NOTES.md"}`（共 {len(notes)} 条）。']
        for n in selected:
            refs = ', '.join(str(r) for r in (n.get('refs') or [])[:6])
            ref_tail = f' | refs: {refs}' if refs else ''
            lines.append(f"- [{n.get('id')}] ({n.get('kind')} | rev={n.get('revision')}) {n.get('text')}{ref_tail}")
        return '\n'.join(lines)

    def _record_director_notes_delta(self, decision):
        """Validate and append Director notes_delta entries to live/DIRECTOR_NOTES.md (append-only)."""
        delta = decision.get('notes_delta')
        if delta is None:
            return
        if not isinstance(delta, list):
            raise ValueError('notes_delta must be a list of note objects or null')
        allowed_kinds = {'searched', 'finding', 'hypothesis', 'regime_dead_end'}
        validated = []
        for item in delta:
            if not isinstance(item, dict):
                raise ValueError('Each notes_delta item must be an object with kind, text, refs')
            kind = item.get('kind')
            text = item.get('text')
            refs = item.get('refs') if item.get('refs') is not None else []
            if kind not in allowed_kinds:
                raise ValueError(f'Invalid notes_delta.kind: {kind!r}')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('notes_delta.text must be a non-empty string')
            if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
                raise ValueError('notes_delta.refs must be a list of strings')
            validated.append({
                'kind': kind,
                'text': re.sub(r'\s+', ' ', text.strip())[:300],
                'refs': [r.strip()[:120] for r in refs if r.strip()][:8],
            })
        if not validated:
            return
        notes = self.state.setdefault('director_notes', [])
        live_dir = self.root / 'live'
        live_dir.mkdir(parents=True, exist_ok=True)
        notes_path = live_dir / 'DIRECTOR_NOTES.md'
        if not notes_path.exists():
            notes_path.write_text('# Director Notes (Append-Only)\n\n', encoding='utf-8')
        append_lines = []
        for row in validated:
            nid = f'N{len(notes) + 1}'
            rec = {
                'id': nid,
                'decision_id': decision['id'],
                'revision': self.state['revision'],
                'kind': row['kind'],
                'text': row['text'],
                'refs': row['refs'],
                'epoch': time.time(),
            }
            notes.append(rec)
            ref_tail = f" | refs: {', '.join(row['refs'])}" if row['refs'] else ''
            append_lines.append(
                f"- [{nid}] ({row['kind']} | rev={rec['revision']} | {decision['id']}) {row['text']}{ref_tail}\n"
            )
        with notes_path.open('a', encoding='utf-8') as stream:
            stream.writelines(append_lines)

    def _validate_research_requests(self, decision):
        reqs = decision.get('research_requests')
        if reqs is None:
            return []
        if not isinstance(reqs, list):
            raise ValueError('research_requests must be a list of objects or null')
        if reqs and self.state['phase'] == 'closeout':
            raise ValueError('Closeout forbids new research_requests')
        cleaned = []
        for item in reqs:
            if not isinstance(item, dict):
                raise ValueError('Each research_requests item must be an object')
            q = item.get('question')
            if not isinstance(q, str) or not q.strip():
                raise ValueError('research_requests.question must be a non-empty string')
            domains = item.get('domains') if item.get('domains') is not None else []
            if not isinstance(domains, list) or any(not isinstance(d, str) for d in domains):
                raise ValueError('research_requests.domains must be a list of strings')
            seeds = item.get('seed_papers') if item.get('seed_papers') is not None else []
            if not isinstance(seeds, list) or any(not isinstance(s, str) for s in seeds):
                raise ValueError('research_requests.seed_papers must be a list of strings')
            yf = item.get('year_from')
            if yf is not None and (type(yf) is not int or yf < 1990 or yf > 2100):
                raise ValueError('research_requests.year_from must be an integer year or null')
            cleaned.append({
                'question': q.strip(),
                'domains': [d.strip() for d in domains if d.strip()],
                'seed_papers': [s.strip() for s in seeds if s.strip()],
                'year_from': yf,
            })
        return cleaned

    def _start_async_research_process(self, job):
        store = self._research_store_dir()
        store.mkdir(parents=True, exist_ok=True)
        out_path = Path(job['output_path'])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, '-B', '-m', 'rsi_agent.host_tools.deep_research',
            '--question', job['question'],
            '--store', str(store),
            '--output', str(out_path),
            '--domains-json', json.dumps(job.get('domains') or [], ensure_ascii=False),
            '--seed-papers-json', json.dumps(job.get('seed_papers') or [], ensure_ascii=False),
            '--timeout', str(max(15.0, min(180.0, job['deadline_epoch'] - time.time()))),
        ]
        if job.get('context_hint'):
            cmd += ['--context-hint', str(job['context_hint'])]
        if job.get('year_from') is not None:
            cmd += ['--year-from', str(job['year_from'])]
        log_path = out_path.with_suffix('.log')
        with log_path.open('a', encoding='utf-8') as log:
            return subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)

    def _queue_async_research(self, requests_list, decision_id):
        if not requests_list:
            return
        from rsi_agent.host_tools.deep_research import research_dedup_key
        store = self._research_store_dir()
        store.mkdir(parents=True, exist_ok=True)
        ctx_hint = self._research_context_hint()
        existing_keys = set()
        idx_path = store / 'INDEX.json'
        if idx_path.is_file():
            try:
                for it in (read_json(idx_path).get('items') or []):
                    if isinstance(it, dict) and it.get('normalized_key'):
                        existing_keys.add(it['normalized_key'])
            except (OSError, ValueError):
                pass
        jobs = self.state.setdefault('async_research_jobs', {})
        for j in jobs.values():
            if isinstance(j, dict) and j.get('status') in ('running', 'completed') and j.get('normalized_key'):
                existing_keys.add(j['normalized_key'])
        max_concurrent = int(self.config.get('max_async_research_jobs', 3) or 3)
        active_cnt = sum(1 for j in jobs.values() if isinstance(j, dict) and j.get('status') == 'running')
        for req in requests_list:
            key = research_dedup_key(
                req['question'],
                domains=req['domains'],
                year_from=req['year_from'],
                seed_papers=req.get('seed_papers'),
                context_hint=ctx_hint,
            )
            if key in existing_keys:
                self.event('research.deduped', {'decision_id': decision_id, 'question': req['question'][:160], 'normalized_key': key})
                continue
            if active_cnt >= max_concurrent:
                self.event('research.deferred_cap', {'decision_id': decision_id, 'question': req['question'][:160], 'active': active_cnt})
                break
            jid = f'ar-{len(jobs) + 1}-{uuid.uuid4().hex[:6]}'
            out_path = self.root / 'control/async-research' / f'{jid}.json'
            dl = min(self.research_deadline(), time.time() + 180.0)
            job = {
                'id': jid,
                'decision_id': decision_id,
                'question': req['question'],
                'domains': req['domains'],
                'seed_papers': req.get('seed_papers') or [],
                'year_from': req['year_from'],
                'context_hint': ctx_hint,
                'normalized_key': key,
                'output_path': str(out_path),
                'status': 'running',
                'started_epoch': time.time(),
                'deadline_epoch': dl,
            }
            proc = self._start_async_research_process(job)
            job['pid'] = getattr(proc, 'pid', None)
            jobs[jid] = job
            self.async_research_processes[jid] = proc
            existing_keys.add(key)
            active_cnt += 1
            self.event('research.started', {'job_id': jid, 'decision_id': decision_id, 'question': req['question'][:160]})

    def poll_async_research(self):
        jobs = self.state.get('async_research_jobs')
        if not jobs:
            return
        changed = False
        wake_director = False
        now = time.time()
        for jid, job in list(jobs.items()):
            if not isinstance(job, dict) or job.get('status') != 'running':
                continue
            proc = self.async_research_processes.get(jid)
            out_path = Path(job['output_path'])
            expired = now >= float(job.get('deadline_epoch') or 0)
            done = (proc is not None and proc.poll() is not None) or (proc is None and out_path.is_file())
            if not done and not expired:
                continue
            if expired and proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            self.async_research_processes.pop(jid, None)
            result = {}
            if out_path.is_file():
                try:
                    result = read_json(out_path)
                except (OSError, ValueError):
                    result = {}
            ok = isinstance(result, dict) and result.get('status') == 'ok'
            job['status'] = 'completed' if ok else ('timeout' if expired else 'failed')
            job['ended_epoch'] = time.time()
            if ok:
                job['research_id'] = result.get('research_id')
                job['report_path'] = result.get('store_report_path') or result.get('report_path')
                wake_director = True
            else:
                job['error'] = str(result.get('error') or result.get('error_type') or ('timeout' if expired else 'process_failed'))[:240]
            self.event('research.completed', {
                'job_id': jid,
                'status': job['status'],
                'question': job.get('question', '')[:160],
                'report_path': job.get('report_path'),
            })
            changed = True
        if changed:
            if wake_director and self.state.get('phase') == 'research':
                self.state['revision'] += 1
            self.save()

    def _render_competition_static_prefix(self, role_text, context):
        """Build the byte-identical cacheable static prefix (role + full GOAL + P + M + PRIOR_FINDINGS)."""
        goal_md = context.get('goal_md')
        entries = context.get('frozen_method_entries')
        p_entry = entries.get('P') if isinstance(entries, dict) else None
        m_entry = entries.get('M') if isinstance(entries, dict) else None
        prior_docs = context.get('prior_findings_docs') or []
        sections = [role_text.strip()]
        if goal_md and str(goal_md).strip():
            sections.append('## 本场目标 (GOAL)\n\n' + str(goal_md).strip())
        if isinstance(p_entry, dict) and str(p_entry.get('content') or '').strip():
            p_ver = p_entry.get('version') or 'P'
            sections.append(f'## 研究方法 (P: {p_ver})\n\n' + self._strip_frontmatter(p_entry['content']).strip())
        if isinstance(m_entry, dict) and str(m_entry.get('content') or '').strip():
            m_ver = m_entry.get('version') or 'M'
            sections.append(f'## 跨赛经验索引 (M: {m_ver})\n\n' + self._strip_frontmatter(m_entry['content']).strip())
        for doc in prior_docs:
            if isinstance(doc, dict) and str(doc.get('content') or '').strip():
                sections.append(f"## 历史发现 ({doc.get('name', 'PRIOR_FINDINGS.md')})\n\n" + str(doc['content']).strip())
        return '\n\n'.join(sections)

    def _render_competition_prompt(self, role_text, context):
        """Render competition prompts as a strictly cacheable static prefix plus dynamic Markdown + slim JSON suffix."""
        static_prefix = self._render_competition_static_prefix(role_text, context)
        slim = dict(context)
        slim.pop('goal_md', None)
        slim.pop('prior_findings_docs', None)
        research_md = slim.pop('research_archive_md', None)
        linked_research_md = slim.pop('linked_research_briefs_md', None)
        notes_md = slim.pop('director_notes_md', None)
        orientation_md = slim.pop('orientation_md', None)
        handoff_md = slim.pop('handoff_cards_md', None)
        board_tail = slim.pop('shared_board_tail', None)
        entries = slim.get('frozen_method_entries')
        if isinstance(entries, dict):
            slim['frozen_method_entries'] = {
                k: {mk: mv for mk, mv in v.items() if mk != 'content'}
                for k, v in entries.items()
                if isinstance(v, dict)
            }
        raw_pool = slim.get('candidate_pool')
        if isinstance(slim.get('feedback'), dict):
            slim_fb, fb_omitted = self._slim_competition_feedback(slim['feedback'], candidate_pool=raw_pool)
            slim['feedback'] = slim_fb
            if fb_omitted:
                slim['feedback_omitted_terminal_count'] = fb_omitted
        if isinstance(raw_pool, list):
            slim_pool, pool_omitted = self._slim_competition_candidate_pool(
                raw_pool, phase=str(slim.get('phase') or 'research'),
            )
            slim['candidate_pool'] = slim_pool
            if pool_omitted:
                slim['candidate_pool_omitted_count'] = pool_omitted
        if isinstance(slim.get('previous_decisions'), dict) and len(slim['previous_decisions']) > 6:
            dec_items = list(slim['previous_decisions'].items())
            slim['previous_decisions'] = dict(dec_items[-6:])
            slim['previous_decisions_omitted_count'] = len(dec_items) - 6
        dynamic_sections = []
        if orientation_md and str(orientation_md).strip():
            dynamic_sections.append('## 环境与任务速查 (ORIENTATION.md)\n\n' + str(orientation_md).strip())
        if handoff_md and str(handoff_md).strip():
            dynamic_sections.append('## 上游交接卡片 (HANDOFF.md)\n\n' + str(handoff_md).strip())
        if research_md and str(research_md).strip():
            dynamic_sections.append('## 研究档案索引 (live/research)\n\n' + str(research_md).strip())
        if linked_research_md and str(linked_research_md).strip():
            dynamic_sections.append('## 关联深度调研正文 (Linked Deep Research)\n\n' + str(linked_research_md).strip())
        if notes_md and str(notes_md).strip():
            dynamic_sections.append('## Director 外部记忆 (DIRECTOR_NOTES.md)\n\n' + str(notes_md).strip())
        if board_tail and str(board_tail).strip():
            dynamic_sections.append('## 共享进展板摘要 (BOARD.md)\n\n' + str(board_tail).strip())
        dynamic_sections.append('## 运行态上下文 (JSON)\n\n```json\n' + json.dumps(slim, ensure_ascii=False) + '\n```')
        return static_prefix + '\n\n' + '\n\n'.join(dynamic_sections) + '\n'

    def _mid_plugin(self):
        return self.plugins.get('mid_publisher')

    @property
    def mid_process(self):
        plugin = self._mid_plugin()
        return plugin.mid_process if plugin is not None else None

    @mid_process.setter
    def mid_process(self, value):
        plugin = self._mid_plugin()
        if plugin is not None:
            plugin.mid_process = value

    @property
    def next_mid_poll_epoch(self):
        plugin = self._mid_plugin()
        return plugin.next_mid_poll_epoch if plugin is not None else 0

    @next_mid_poll_epoch.setter
    def next_mid_poll_epoch(self, value):
        plugin = self._mid_plugin()
        if plugin is not None:
            plugin.next_mid_poll_epoch = value

    def _mid_enabled(self):
        plugin = self._mid_plugin()
        return plugin.enabled(self) if plugin is not None else False

    def _mid_feedback_summary(self):
        plugin = self._mid_plugin()
        return plugin.feedback_summary(self) if plugin is not None else None

    def mid_max_slots(self):
        plugin = self._mid_plugin()
        return plugin.max_slots(self) if plugin is not None else 0

    def _ensure_mid_quota(self):
        plugin = self._mid_plugin()
        return plugin.ensure_quota(self) if plugin is not None else {'status': 'disabled', 'max_mid': 0}

    def queue_director_mid(self, spec):
        plugin = self._mid_plugin()
        if plugin is None:
            raise ValueError('mid_publisher plugin is disabled')
        return plugin.queue_director_mid(self, spec)

    def poll_mid_publisher(self):
        plugin = self._mid_plugin()
        if plugin is not None:
            return plugin.poll(self)

    def event(self, name, value):
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'epoch': time.time(), 'type': name, **value}, ensure_ascii=False) + '\n')

    def default_gpu_workspace_root(self):
        explicit = self.config.get('native', {}).get('workspace_root')
        if explicit:
            return Path(explicit)
        if not self.config['budget'].get('gpu_seconds', 0):
            return None
        env_file = self.config.get('mcp', {}).get('host_environment_file')
        if env_file and Path(env_file).is_file():
            host_env = read_json(env_file)
            if str(host_env.get('RSI_GPU_SHARED_WORKSPACE', '')).lower() in ('1', 'true', 'yes', 'on') and host_env.get('RSI_REMOTE_LOCAL_BASE'):
                return Path(host_env['RSI_REMOTE_LOCAL_BASE']) / 'workspaces'
            pools = host_env.get('RSI_GPU_REMOTE_POOLS')
            if isinstance(pools, str):
                try:
                    pools = json.loads(pools)
                except ValueError:
                    pools = None
            if isinstance(pools, dict):
                local_bases = {str(Path(cfg['local_base'])) for cfg in pools.values()
                               if isinstance(cfg, dict) and cfg.get('shared_workspace') and cfg.get('local_base')}
                if len(local_bases) == 1:
                    return Path(next(iter(local_bases))) / 'workspaces'
        return self.root / 'gpu-workspaces'

    def shared_cache_root(self):
        if self.config['condition'] == 'I':
            return None
        ws_root = self.default_gpu_workspace_root()
        return (Path(ws_root).parent / 'shared-cache') if ws_root is not None else (self.root / 'shared-cache')

    def dispatch(self, task):
        if not isinstance(task, dict) or not TASK_FIELDS <= task.keys() or not isinstance(task.get('budget'), dict):
            raise ValueError('Incomplete task contract')
        if not isinstance(task.get('startpoint'), str) or not task['startpoint']:
            raise ValueError('Task startpoint must be a path string')
        tid = task['id']
        if not isinstance(tid, str) or not tid or tid.startswith('director-') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in tid):
            raise ValueError('Use a simple task id')
        old = self.state['tasks'].get(tid)
        if old:
            if old['task'] != task:
                raise ValueError('Task id already identifies different work')
            return  # Repeated report/decision cannot silently restart an executor.
        if self.config['condition'] == 'D' and (self.state['phase'] == 'closeout' or self.budget.closeout_active()):
            raise ValueError('Closeout reserve: new research dispatch is closed')
        occupied = sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values())
        if occupied >= self.config['max_executors']:
            raise ValueError('Active executor limit reached')
        line=task.get('line_id',tid)
        if any(e['status'] in ('pending','running','evaluating') and e['task'].get('line_id',e['task']['id'])==line
               for e in self.state['tasks'].values()):
            raise ValueError('An active hypothesis line already exists; continue it rather than opening a parallel duplicate')
        if not positive(task['budget'].get('seconds')):
            raise ValueError('Every executor needs a bounded allocation within the parent deadline')
        if 'api_usd_cap' in task['budget']:
            raise ValueError('Use task.budget.api_usd_limit for the enforced per-line API dollar allocation; api_usd_cap is not a budget field')
        if self._is_competition() and task['budget'].get('api_usd_limit') == 0:
            task['budget'].pop('api_usd_limit', None)
        if self.config['backend']=='native' and task['budget'].get('api_usd_limit')==0:
            raise ValueError('A native Executor needs API dollars for its control model even when it uses no solution API. Set a positive api_usd_limit or omit it to share the group budget; zero prevents the Executor from thinking')
        for key in ('model_requests', 'request_bytes'):
            limit = task['budget'].get(key)
            total = self.config['budget'].get(key)
            if limit is not None and (total is None or type(limit) is not int or limit <= 0 or limit > total):
                raise ValueError('Executor allocation exceeds the whole-system budget: ' + key)
            if self.config['condition'] == 'I' and total is not None and limit != total // self.config['max_executors']:
                raise ValueError('I instances require fixed equal request/byte allocations without transfer')
        if task['budget'].get('api_usd_limit') is not None and self.config['budget'].get('api_usd_limit') is None:
            raise ValueError('Time-only runs allocate seconds, not per-line API dollars')
        if self.budget.api_enabled:
            total=self.config['budget'].get('api_usd_limit')
            dollars=task['budget'].get('api_usd_limit')
            if self.config['condition']=='I' and total is not None:
                share=total/self.config['max_executors']
                if dollars is not None and dollars!=share:
                    raise ValueError('I instances require fixed equal API dollar allocations without transfer')
                task['budget']['api_usd_limit']=share
            elif dollars is not None and (type(dollars) not in (int,float) or not math.isfinite(dollars) or
                                          dollars<0 or (total is not None and dollars>total)):
                raise ValueError('Executor API dollar allocation exceeds the shared budget')
        gpu_total=self.config['budget'].get('gpu_seconds',0)
        gpu_limit=task['budget'].get('gpu_seconds')
        if gpu_limit is not None and (type(gpu_limit) is not int or not 0 <= gpu_limit <= gpu_total):
            raise ValueError('Executor GPU allocation exceeds the group budget')
        if self.config['condition']=='I' and gpu_limit is not None and gpu_limit!=gpu_total//self.config['max_executors']:
            raise ValueError('I instances require fixed equal GPU allocations without transfer')
        common = (self.root / 'inputs/startpoint').resolve()
        allowed = {str(Path(self.config['task']['startpoint']).resolve()): common, str(common): common}
        if self.config['condition'] != 'I':
            zoo_snap = (self.root / 'inputs/zoo').resolve()
            zoo_orig = Path(self.config['inputs']['zoo_path']).resolve() if self.config['inputs'].get('zoo_path') else None
            if (zoo_snap / 'INDEX.json').is_file():
                try:
                    for fam in read_json(zoo_snap / 'INDEX.json').get('families', []):
                        ws_rel = fam.get('workspace_rel')
                        if not ws_rel:
                            continue
                        snap_ws = (zoo_snap / ws_rel).resolve()
                        if snap_ws.is_dir():
                            allowed[str(snap_ws)] = snap_ws
                            if zoo_orig is not None:
                                allowed[str((zoo_orig / ws_rel).resolve())] = snap_ws
                except (OSError, ValueError, TypeError):
                    pass
        candidate_by_source = {}
        # A new route can start from the common baseline, a returned artifact, or a terminal line's workspace.
        for t_id, t_entry in self.state['tasks'].items():
            if self.config['condition'] == 'I' and t_id != tid:
                continue
            ws = Path(t_entry['workspace']).resolve()
            if t_entry.get('status') in TERMINAL and ws.is_dir():
                allowed[str(ws)] = ws
            result = t_entry.get('return') or {}
            cand = result.get('candidate')
            if isinstance(cand, dict) and cand.get('path'):
                c_dir = Path(cand['path']).resolve().parent
                orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
                target_dir = ws if ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
                allowed[str(c_dir)] = target_dir
                if orig_dir:
                    allowed[str(orig_dir)] = target_dir
        for record in self.state.get('candidates', []):
            if self.config['condition'] == 'I' and record['task_id'] != tid:
                continue
            cand = (record.get('return') or {}).get('candidate')
            if not isinstance(cand, dict) or not cand.get('path'):
                continue
            c_dir = Path(cand['path']).resolve().parent
            orig_dir = Path(cand['original_path']).resolve().parent if cand.get('original_path') else None
            t_entry = self.state['tasks'].get(record['task_id'])
            ws = Path(t_entry['workspace']).resolve() if t_entry else None
            if record.get('source') == 'host_qualified_startpoint':
                target_dir = common
            else:
                target_dir = ws if ws and ws.is_dir() else (orig_dir if orig_dir and orig_dir.is_dir() else c_dir)
            allowed[str(c_dir)] = target_dir
            if orig_dir:
                allowed[str(orig_dir)] = target_dir
            if record.get('id'):
                for key in (str(c_dir), str(orig_dir) if orig_dir else None, str(ws) if ws else None):
                    if key and key not in (str(common), str(Path(self.config['task']['startpoint']).resolve())):
                        candidate_by_source[key] = record['id']
        sp_raw = Path(task['startpoint'])
        source = str((sp_raw if sp_raw.is_absolute() else (self.root / sp_raw)).resolve())
        if source not in allowed:
            raise ValueError('Startpoint is not a common input or an explicitly returned candidate directory')
        resolved_source = allowed[source]
        entry = {'task': task, 'status': 'pending', 'source': str(resolved_source),
                 'workspace_copy': resolved_source != common,
                 'session': str(uuid.uuid4()), 'workspace': str(self.root / 'tasks' / tid / 'workspace')}
        self.plugins.dispatch_hook('on_dispatch', self, task, entry, allowed, candidate_by_source)
        parent_id = candidate_by_source.get(source)
        if parent_id:
            entry['inherited_candidate_id'] = parent_id
            entry['plan_followup_candidate_id'] = parent_id
        if task.get('followup_candidate_id'):
            followup=next((r for r in self.state.get('candidates',[]) if r.get('id')==task['followup_candidate_id']),None)
            if followup is None or (self.config['condition']=='I' and followup['task_id']!=tid):
                raise ValueError('Plan followup must identify an accessible saved candidate')
            entry['plan_followup_candidate_id']=followup['id']
        workspace_root = self.default_gpu_workspace_root()
        if workspace_root:
            # Reuse the session UUID: remote IDs stay unique, lowercase and
            # bounded even when the run/task names contain capitals or '_'.
            name=tid[:24].lower().replace('_','-')+'-'+entry['session']
            entry['workspace'] = str(Path(workspace_root) / name)
        occupied_slots = {e.get('cpu_slot') for e in self.state['tasks'].values() if e['status'] in ('pending', 'running', 'evaluating')}
        entry['cpu_slot'] = next(slot for slot in range(self.config['max_executors']) if slot not in occupied_slots)
        self.state['tasks'][tid] = entry
        self.budget.owner_limits[tid] = task['budget']
        self.save()  # Ownership is durable before launching anything.
        self.event('dispatch', {'task': task})

    def _raw_model_cfg(self, role, entry):
        plugin = self.plugins.get('tier_routing')
        if plugin is not None and hasattr(plugin, 'resolve_raw_model_cfg'):
            return plugin.resolve_raw_model_cfg(self, role, entry)
        if role == 'director':
            return self.config.get('director_model') or self.config['model']
        return self.config['model']

    def _effective_model_cfg(self, model_cfg):
        if (isinstance(model_cfg, dict) and model_cfg.get('auth_mode') == 'chatgpt'
                and time.time() < self.state.get('chatgpt_cooldown_until', 0)):
            fb = model_cfg.get('fallback_model')
            if isinstance(fb, dict) and fb.get('name'):
                return {**fb, 'auth_mode': fb.get('auth_mode') or 'gateway'}
        return model_cfg

    def _resolve_model_cfg(self, role, entry):
        plugin = self.plugins.get('tier_routing')
        if plugin is not None:
            return plugin.resolve_model_cfg(self, role, entry)
        return self._effective_model_cfg(self._raw_model_cfg(role, entry))

    def _record_subscription_usage(self, owner, evidence_dir):
        ev = Path(evidence_dir)
        exit_path = ev / 'EXIT.json'
        if not exit_path.is_file():
            return
        try:
            receipt = read_json(exit_path)
        except (OSError, ValueError):
            return
        if receipt.get('auth_mode') != 'chatgpt' or not isinstance(receipt.get('usage'), dict):
            return
        recorded = self.state.setdefault('subscription_usage_recorded', [])
        key = str(ev)
        if key in recorded:
            return
        raw_usage = receipt['usage']
        usage_to_record = raw_usage
        sess_id = receipt.get('session_id') or native_session(ev)
        sess_watermark = None
        if isinstance(sess_id, str) and sess_id:
            prev_by_sess = self.state.setdefault('subscription_session_usage', {})
            prev = prev_by_sess.get(sess_id)
            usage_keys = (
                'input_tokens', 'output_tokens',
                'cached_input_tokens', 'cache_write_input_tokens', 'reasoning_output_tokens',
            )
            if (isinstance(prev, dict)
                    and type(raw_usage.get('input_tokens')) is int
                    and type(raw_usage.get('output_tokens')) is int
                    and type(prev.get('input_tokens')) is int
                    and type(prev.get('output_tokens')) is int
                    and raw_usage['input_tokens'] >= prev['input_tokens']
                    and raw_usage['output_tokens'] >= prev['output_tokens']):
                delta = {
                    'input_tokens': raw_usage['input_tokens'] - prev['input_tokens'],
                    'output_tokens': raw_usage['output_tokens'] - prev['output_tokens'],
                }
                for opt_key in ('cached_input_tokens', 'cache_write_input_tokens', 'reasoning_output_tokens'):
                    if type(raw_usage.get(opt_key)) is int:
                        prev_v = prev.get(opt_key) if type(prev.get(opt_key)) is int else 0
                        delta[opt_key] = max(0, raw_usage[opt_key] - prev_v)
                usage_to_record = delta
            sess_watermark = {k: raw_usage[k] for k in usage_keys if type(raw_usage.get(k)) is int}
        model_name = self.config['model']['name']
        spec_path = ev / 'SPEC.json'
        if spec_path.is_file():
            try:
                model_name = read_json(spec_path).get('model') or model_name
            except (OSError, ValueError):
                pass
        ended = time.time()
        started = max(0.0, ended - float(receipt.get('seconds') or 0.0))
        if self.budget.record_external_usage(owner, model_name, usage_to_record,
                                             upstream='codex_subscription',
                                             started_epoch=started, ended_epoch=ended):
            recorded.append(key)
            if isinstance(sess_id, str) and sess_id and sess_watermark:
                self.state.setdefault('subscription_session_usage', {})[sess_id] = sess_watermark

    def _handle_subscription_quota(self, role, entry):
        raw_cfg = self._raw_model_cfg(role, entry)
        cooldown = int(raw_cfg.get('cooldown_seconds', 1800)) if isinstance(raw_cfg, dict) else 1800
        until = time.time() + max(60, cooldown)
        self.state['chatgpt_cooldown_until'] = max(self.state.get('chatgpt_cooldown_until', 0), until)
        fb = raw_cfg.get('fallback_model') if isinstance(raw_cfg, dict) else None
        has_fallback = bool(isinstance(fb, dict) and fb.get('name'))
        self.event('chatgpt.subscription_cooldown', {
            'role': role, 'owner': entry.get('owner'), 'cooldown_seconds': cooldown,
            'until_epoch': self.state['chatgpt_cooldown_until'],
            'fallback_model': fb.get('name') if has_fallback else None,
        })
        self.save()
        return has_fallback

    def _archive_children_counts(self):
        plugin = self.plugins.get('archive_lineage')
        return plugin.children_counts(self.state) if plugin is not None else {}

    def _inspiration_records(self, inspiration_ids):
        plugin = self.plugins.get('deanchor_inspirations')
        return plugin.inspiration_records(self, inspiration_ids) if plugin is not None else []

    def role_mcp_config(self, owner, role, entry):
        config=copy.deepcopy(self.config)
        mcp_cfg = config.get('mcp')
        if isinstance(mcp_cfg, dict) and mcp_cfg.get('tool_capabilities'):
            binding = mcp_cfg.setdefault('binding', {})
            if isinstance(binding, dict):
                binding.setdefault('research_store_dir', str(self._research_store_dir()))
                binding.setdefault('paper_search_cache_dir', str(self.root / 'control/paper-search-cache'))
                ctx_hint = self._research_context_hint()
                if ctx_hint:
                    binding.setdefault('research_context_hint', ctx_hint)
        total=config['budget'].get('gpu_seconds',0)
        if total:
            if role=='director':limit=0
            elif config['condition']=='I':limit=total//config['max_executors']
            else:limit=entry['task']['budget'].get('gpu_seconds',total if config['condition']=='S' else 0)
            config['mcp']['binding'].update(gpu_budget_path=str(self.root/'control/GPU_BUDGET.json'),
                gpu_budget_owner='director' if role=='director' else owner,gpu_owner_seconds_budget=limit)
            if config['condition']=='I':
                binding=config['mcp']['binding']
                for group_key,owner_key in [('gpu_job_threads_budget','gpu_owner_threads_budget'),('gpu_job_memory_gib_budget','gpu_owner_memory_gib_budget')]:
                    if group_key in binding:binding[owner_key]=binding[group_key]//config['max_executors']
        return config

    def start(self, owner, role, workspace, prompt, output, entry, fixture=None):
        invocation = entry.get('native_invocations', 0) + 1
        entry['native_invocations'] = invocation
        evidence = self.root / 'native' / owner
        if invocation > 1:
            evidence = evidence / ('round-' + str(invocation))
        evidence.mkdir(parents=True, exist_ok=True)
        task_native = copy.deepcopy(self.config.get('native', {}))
        base_readonly = [str(self.root / 'inputs')]
        model_cfg = self._resolve_model_cfg(role, entry)
        auth_mode = model_cfg.get('auth_mode') or self.config.get('native', {}).get('codex_auth_mode') or 'gateway'
        spec = {'backend': self.config['backend'], 'owner': owner, 'role': role,
                'workspace': str(workspace), 'output': str(output), 'evidence': str(evidence),
                'session': entry['session'],
                'model': model_cfg['name'],
                'auth_mode': auth_mode,
                'protocol': model_cfg.get('protocol') or self.config.get('model', {}).get('protocol', 'responses'),
                'plugins': self.config.get('plugins'),
                'resume': entry.get('resume', False),
                'cpu_slot': entry.get('cpu_slot', 0),
                'native': task_native, 'prompt': prompt,
                'gateway_port': self.gateway_port, 'max_output_tokens': self.config['budget']['max_output_tokens'],
                'deadline_epoch': entry['deadline_epoch'], 'readonly': base_readonly,
                'fixture': fixture}
        if model_cfg.get('reasoning_effort'):
            spec['reasoning_effort'] = model_cfg['reasoning_effort']
        if self.config['backend'] == 'native' and not entry.get('delivery_only'):
            spec['expected_host_commit'] = read_json(self.root / 'VERSIONS.json')['host_commit']
            connection = prepare_mcp(workspace, self.role_mcp_config(owner,role,entry), entry['deadline_epoch'], self.config['native']['host_source'])
            entry['deadline_epoch'] = connection.pop('effective_deadline_epoch', entry['deadline_epoch'])
            spec['deadline_epoch'] = entry['deadline_epoch']
            spec.update(connection)
        if role == 'executor' and self.config['backend'] == 'native':
            host = Path(self.config['native']['host_source'])
            # Expose helper paths reported by the Host snapshot, never hardcoded internal directories.
            snapshot = self.root / 'implementation/HOST_IMPLEMENTATION.json'
            if snapshot.is_file():
                spec['readonly'] += [
                    p for p in read_json(snapshot).get('readonly_helper_paths', []) if Path(p).exists()
                ]
            elif (host / 'rsi-host').exists():
                spec['readonly'].append(str(host / 'rsi-host'))
        if role == 'director' or self.config['condition'] == 'D':
            spec['readonly'] += [e['workspace'] for e in self.state['tasks'].values()
                                 if e['status'] in TERMINAL and Path(e['workspace']).exists()]
        if role == 'director':
            spec['readonly'].append(str(self.root / 'live'))
            spec['readonly'] += [e['evidence'] for e in self.state['tasks'].values()
                                 if e['status'] in TERMINAL and e.get('evidence') and Path(e['evidence']).exists()]
            if (self.root / 'evaluations').exists():
                spec['readonly'].append(str(self.root / 'evaluations'))
            if (self.root / 'candidates').exists():
                spec['readonly'].append(str(self.root / 'candidates'))
        else:
            if (self.config['condition'] == 'D' or self._is_competition()) and (self.root / 'live/board').is_dir():
                spec['readonly'].append(str(self.root / 'live/board'))
            if self.config['condition'] == 'D' or self._is_competition():
                r_dir = self._research_store_dir()
                r_dir.mkdir(parents=True, exist_ok=True)
                spec['readonly'].append(str(r_dir))
                orient_p = self._ensure_orientation_skeleton()
                spec['readonly'].append(str(orient_p.parent))
            mounted_ids = {entry.get('inherited_candidate_id'), entry.get('plan_followup_candidate_id')}
            for record in self.state['candidates']:
                cand = (record.get('return') or {}).get('candidate')
                if not isinstance(cand, dict) or not cand.get('path'):
                    continue
                if record['task_id'] == owner or (self.config['condition'] == 'D' and record.get('id') in mounted_ids):
                    parent = Path(cand['path']).parent
                    if parent.exists() and not parent.is_relative_to(Path(workspace)):
                        spec['readonly'].append(str(parent))
            spec['readonly'] = list(dict.fromkeys(spec['readonly']))
        self.plugins.dispatch_hook('on_start_turn', self, owner, role, workspace, entry, spec)
        active_auth = spec.get('auth_mode') or 'gateway'
        if entry.get('resume') and entry.get('last_auth_mode') and entry['last_auth_mode'] != active_auth:
            spec['resume'] = False
            spec['session'] = str(uuid.uuid4())
            entry['session'] = spec['session']
            entry['resume'] = False
        entry['last_auth_mode'] = active_auth
        if active_auth == 'gateway':
            eff = self._resolve_model_cfg(role, entry)
            if isinstance(eff, dict) and eff.get('name'):
                self.budget.owner_models[owner] = eff
        if self._is_competition():
            self._install_native_skills(workspace)
        spec['readonly'] = list(dict.fromkeys(spec['readonly']))
        write_json(evidence / 'SPEC.json', spec)
        self.budget.owner_phases[owner] = entry.get('phase', 'research')
        self.budget.owner_deadlines[owner]=entry['deadline_epoch']
        self.budget.owner_workspaces[owner]=str(workspace)
        command = [sys.executable, '-m', 'rsi_agent.director_native', str(evidence / 'SPEC.json')]
        with (evidence / 'helper.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        entry.update(pid=process.pid, process_identity=process_identity(process.pid), status='running',
                     owner=owner, output=str(output), evidence=str(evidence), backend=self.config['backend'],
                     host_source=self.config.get('native', {}).get('host_source'),
                     host_python=_host_python(self.config))
        entry.setdefault('first_started_epoch', time.time())
        self.processes[owner] = process
        self.save()

    def start_pending(self):
        native = self.config.get('native', {})
        for tid, entry in self.state['tasks'].items():
            if entry['status'] != 'pending':
                continue
            if 'transport_retry_at' in entry:
                now = time.time()
                if now >= entry['deadline_epoch'] or tid in self.budget.denied_owners or self.budget.exhausted():
                    why = 'allocation_deadline' if now >= entry['deadline_epoch'] else 'model_allocation_exhausted'
                    self.finish_return(tid, entry, failure(tid, why, 'budget_exhausted'))
                    continue
                if now < entry['transport_retry_at']:
                    continue
                entry.pop('transport_retry_at')
            work = Path(entry['workspace'])
            try:
                snapshot(
                    entry['source'],
                    work,
                    workspace_copy=entry.get('workspace_copy', False),
                    allow_readonly_symlinks=self._allow_readonly_symlinks(),
                    forbidden_symlink_roots=self._forbidden_symlink_roots(),
                )
            except ValueError as error:
                self.finish_return(tid, entry, failure(tid, str(error)))
                continue
            binding = self.config.get('mcp', {}).get('binding', {})
            gpu_mib = binding.get('gpu_mib', 0)
            mid_slots = self.mid_max_slots()
            if gpu_mib or mid_slots > 0:
                split_gpu_budget = binding.get(
                    'split_gpu_job_budget_by_executors',
                    self.config.get(
                        'split_gpu_job_budget_by_executors',
                        self.config['backend'] == 'native' and self.config['max_executors'] >= 2,
                    ),
                )
                divisor = (self.config['max_executors']
                           if (self.config['condition'] == 'I' or (self.config['condition'] == 'D' and split_gpu_budget))
                           else 1)
                gpu_threads = binding.get('gpu_job_threads', native.get('gpu_threads',
                    binding['gpu_job_threads_budget'] // divisor if 'gpu_job_threads_budget' in binding else 16))
                gpu_memory = binding.get('gpu_job_memory_gib', native.get('gpu_memory_gib',
                    binding['gpu_job_memory_gib_budget'] // divisor if 'gpu_job_memory_gib_budget' in binding else 128))
                write_json(work/'control/JOB.json', {'resource_owner': work.name,
                    'threads': max(1, gpu_threads), 'memory_gib': max(1, gpu_memory),
                    'cpu_slot': native.get('gpu_cpu_slot'),
                    'gpu_mib': gpu_mib,
                    'gpu_host': binding.get('gpu_host'), 'max_mid': mid_slots, 'max_final': 0})
                data = native.get('data_path')
                if data and not (work/'data').exists():
                    (work/'data').symlink_to(Path(data).resolve(), target_is_directory=True)
            write_json(work / 'TASK.json', entry['task'])
            entry.setdefault('deadline_epoch', min(self.research_deadline(),
                                                  time.time() + entry['task']['budget']['seconds']))
            if self.config['condition'] == 'D' and self.config.get('closeout', {}).get('seconds', 0):
                entry['deadline_epoch'] = min(entry['deadline_epoch'], self.config['budget']['deadline_epoch'] - self.config['closeout']['seconds'])
            if not entry.get('delivery_only') and 'research_cutoff_epoch' not in entry:
                wrap_reserve = self._task_wrap_up_reserve_seconds(entry['task']['budget']['seconds'])
                if wrap_reserve > 0 and (entry['deadline_epoch'] - time.time()) > wrap_reserve + 15.0:
                    entry['full_deadline_epoch'] = entry['deadline_epoch']
                    entry['research_cutoff_epoch'] = entry['deadline_epoch'] - wrap_reserve
            inputs_view = read_json(self.root / 'inputs/manifest.json')
            context = {'task': entry['task'], 'global_task': self.config['task'],
                       'inputs': inputs_view, 'execution_startpoint': str(work),
                       'return_path': str(work / 'RETURN.json'), 'remaining_budget': self.budget_context(),
                       'frozen_method_entries': self.method_entries(),
                       'previous_checkpoint': entry.get('return') if entry.get('resume_pending') else None,
                       'continuation_instruction': {
                           'output_length': '上次回复达到单次输出上限而截断。先核对已有文件和作业，不重做已完成工作；把较长代码与返回拆成小段保存，收尾时先用脚本写精简RETURN.json（控制在2KB内）并缩短最终回复推理与正文，再继续。原输出上限、截止和请求总额不变。',
                           'structured_output_missing': '上次回传为空。核对已有文件和作业回执，写入完整的 RETURN.json，再用简短 JSON 回传。本次只补交，沿用原截止和预算。',
                           'subscription_quota': 'Codex 订阅配额触发冷却，已自动切换至备用模型在同一工作区继续。先核对已有文件、代码与后台 GPU 作业回执，直接续接进度，不重做已完成工作。',
                       }.get(entry.get('return', {}).get('native_interruption')),
                       'research_stop_policy': self.config.get('research_stop_policy', 'agent-decides'),
                       'delivery_only': entry.get('delivery_only',False),
                       'delivery_instruction': ('任务进入收尾窗（只收尾）：先核对现有文件、候选与后台作业回执，将当前最好有效产物用 save_candidate 入档，写出简明 HANDOFF.md（<=2KB，说明已有文件与下一步）并提交精简 RETURN.json。不要开展新实验、训练或额外资源作业。本回合只使用文件工具。' if entry.get('delivery_only') else None),
                       'deadline_epoch': entry['deadline_epoch'], 'condition': self.config['condition']}
            self.plugins.dispatch_hook('on_build_executor_context', self, tid, entry, work, context)
            goal_file = self.root / 'inputs/GOAL.md'
            if goal_file.is_file():
                context['goal_md'] = goal_file.read_text(encoding='utf-8')
            if self._is_competition():
                prior_docs = self._collect_prior_findings_docs(deanchor=bool(entry.get('deanchor')))
                if prior_docs:
                    context['prior_findings_docs'] = prior_docs
            if self.config['condition'] == 'D' or self._is_competition():
                r_dir = self._research_store_dir()
                r_dir.mkdir(parents=True, exist_ok=True)
                context['research_archive_dir'] = str(r_dir)
                _, r_md = self._research_archive_summary()
                if r_md:
                    context['research_archive_md'] = r_md
                linked_r_md = self._collect_linked_research_briefs(entry)
                if linked_r_md:
                    context['linked_research_briefs_md'] = linked_r_md
                orient_p = self._ensure_orientation_skeleton()
                context['orientation_path'] = str(orient_p)
                try:
                    context['orientation_md'] = orient_p.read_text(encoding='utf-8')
                except OSError:
                    pass
                cards, cards_md = self._collect_handoff_cards(entry)
                if cards:
                    context['handoff_cards'] = [{'label': c['label'], 'path': c['path']} for c in cards]
                    context['handoff_cards_md'] = cards_md
            board_file = self._board_path()
            if board_file.is_file():
                context['shared_board_path'] = str(board_file)
                context['shared_board_tail'] = board_file.read_text(encoding='utf-8')[-3000:]
            if self.config['backend'] == 'native':
                context['save_candidate'] = {
                    'command':['python3','-B',str(Path(native['host_source'])/'rsi-host'),
                               'save-candidate','--request','SAVE.json'],
                    'request':{'workspace':str(work),'task_id':tid,
                               'candidate':'DEVELOPMENT_PREDICTIONS','delivery_path':'COMPLETE_DELIVERY_DIRECTORY',
                               'action':'checkpoint'},
                    'scope':'Register existing outputs at the end of the prediction script; Host scoring/qualification still required.'}
            if self.config.get('solution_api'):
                context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
                    'guide':self.config['solution_api'].get('guide'),
                    'purpose':'Task sample prediction/data generation only; report a forecast first, costs separate from control calls; final output must remain offline.'}
            if context['previous_checkpoint'] is None and entry.get('plan_followup_candidate_id'):
                parent=next(r for r in self.state['candidates'] if r.get('id')==entry['plan_followup_candidate_id'])
                context['previous_checkpoint']=parent['return']
            # I never receives other investigators' current findings or per-role metadata.
            if self.config['condition'] == 'I':
                own = [r for r in self.budget.data['requests'] if r['owner'] == tid]
                context['remaining_budget'] = {'allocation': entry['task']['budget'],
                    'spent': {'model_requests': len(own), 'request_bytes': sum(r['request_bytes'] for r in own)},
                    'deadline_epoch': entry['deadline_epoch'],
                    'seconds': max(0, entry['deadline_epoch'] - time.time())}
            if context['previous_checkpoint'] is not None:
                context['previous_checkpoint']={**context['previous_checkpoint'],
                    'research_progress':self.research_progress(tid if self.config['condition'] in ('S','I') else None),
                    'followup_candidate_id':entry.get('plan_followup_candidate_id')}
            if self._is_competition():
                mid_p = self._mid_plugin()
                g = mid_p.prompt_guidance('executor', self) if mid_p is not None else None
                extra_guidance = [g] if g else []
            else:
                extra_guidance = [g for g in self.plugins.dispatch_hook('prompt_guidance', 'executor', self) if g]
            role_text = (self.root / 'inputs/executor_role.md').read_text()
            if extra_guidance:
                role_text = role_text + '\n\n' + '\n\n'.join(extra_guidance)
            if self._is_competition():
                prompt = self._render_competition_prompt(role_text, context)
            else:
                prompt = role_text + '\n' + json.dumps(context, ensure_ascii=False)
            fixture = self.config.get('simulation', {}).get('tasks', {}).get(tid)
            if isinstance(fixture, list):
                fixture = fixture[entry.get('native_invocations', 0)]
            entry.pop('resume_pending', None)
            self.start(tid, 'executor', work, prompt, work / 'RETURN.json', entry, fixture)

    def research_deadline(self):
        reserve = max(self.config.get('delivery_reserve_seconds', 0),
                      self.config.get('closeout', {}).get('seconds', 0) if self.config.get('condition') == 'D' else 0)
        return self.config['budget']['deadline_epoch'] - reserve

    def research_progress(self,tid=None):
        """Verified score arithmetic and current original-budget fractions."""
        path=self.root/'inputs/STARTPOINT.json';manifest=read_json(path) if path.exists() else {}
        settings=self.config.get('evaluation',manifest.get('evaluation',{}));metric=settings.get('metric')
        mode=settings.get('mode',self.config['task']['metrics'].get('direction','max'));sign=1 if mode=='max' else -1
        records=[r for r in self.state.get('candidates',[]) if tid is None or r['task_id']==tid]
        measured=[]
        for row in records:
            path=row['return'].get('host_evaluation')
            if path and Path(path).is_file():
                receipt=read_json(path)
                if receipt.get('valid') is True and (not metric or receipt['metric']==metric):
                    measured.append((receipt['value'],path,row['task_id']))
        best=max(measured,key=lambda row:sign*row[0]) if measured else None
        start=manifest.get('selected',{}).get('evaluation',{}).get('value')
        frontiers=[]
        for kind,reference in manifest.get('frontiers',{}).items():
            if not isinstance(reference,dict):continue
            value=reference.get('value')
            same_family=(settings.get('metric_family') is not None and
                         settings['metric_family']==reference.get('metric_family'))
            if (type(value) in (int,float) and math.isfinite(value) and reference.get('verified') is True and
                    (not metric or reference.get('metric',metric)==metric or same_family)):
                frontiers.append({'kind':kind,**reference})
        known=max(frontiers,key=lambda ref:sign*ref['value']) if frontiers else None
        limits=self.config['budget'];requests=self.budget.data['requests']
        if tid is not None and self.config['condition']=='I':
            request_limit=self.state['tasks'][tid]['task']['budget'].get('model_requests')
            used=sum(r['owner']==tid for r in requests);scope='own_independent_allocation'
        else:request_limit=limits.get('model_requests');used=self.budget.data['model_requests'];scope='whole_condition'
        declared=[t['budget']['seconds'] for t in self.config.get('independent_tasks',[])]
        total_seconds=limits.get('time_limit_seconds') or max(declared or [limits['deadline_epoch']-self.config['started_epoch']])
        seconds=max(0,self.research_deadline()-time.time());left=max(0,request_limit-used) if request_limit is not None else None
        return {'measured_gain_from_startpoint':sign*(best[0]-start) if best and start is not None else None,
            'best_saved_value':best[0] if best else None,'host_receipt':best[1] if best else None,
            'gap_to_known_best':sign*(known['value']-best[0]) if best and known else None,
            'known_best_reference':known,
            'comparison_note':'Gap is descriptive when a platform/page score and local estimator use different protocols; it is not a controlled performance estimate.',
            'remaining_research_seconds':seconds,'remaining_time_fraction':min(1,seconds/total_seconds) if total_seconds>0 else None,
            'remaining_model_requests':left,'remaining_request_fraction':left/request_limit if request_limit is not None else None,
            'request_limit_enforced':request_limit is not None,'request_scope':scope}

    def compact_return(self, value):
        if not value:return None
        evaluation=value.get('evaluation') or {}
        results=evaluation.get('results') or {}
        config=evaluation.get('config') or {}
        delivery=value.get('delivery_validation') or {}
        return {'status':value.get('status'),'reason':str(value.get('reason',''))[:400],
            'conclusion':str(value.get('conclusion',''))[:900],
            'native_interruption':value.get('native_interruption'),
            'candidate':value.get('candidate'),'host_evaluation':value.get('host_evaluation'),
            'evaluation':{'config':{k:config[k] for k in ('metric','mode','receipt') if k in config},
                'results':{k:v for k,v in results.items() if v is None or type(v) in (int,float,bool) or isinstance(v,str) and len(v)<160}},
            'delivery_validation':{'valid':delivery.get('valid'),'reason':str(delivery.get('reason',''))[:300]},
            'next_plan':str(value.get('next_plan',''))[:600],
            'summary_scope':'Prompt projection only; full return remains in live state and original task records.'}

    def start_director(self):
        number = self.state['director_invocations']
        self.state['director_invocations'] += 1
        owner = 'director-' + str(number)
        reuse_enabled = self._director_session_reuse_enabled()
        max_reuse_turns = int(self.config.get('director_session_max_turns', DEFAULT_DIRECTOR_SESSION_MAX_TURNS))
        archive_dir = self.root / 'director' / owner
        archive_dir.mkdir(parents=True, exist_ok=True)
        if reuse_enabled:
            work = self.root / 'director' / 'workspace'
            work.mkdir(parents=True, exist_ok=True)
            output = work / f'DECISION-{number}.json'
        else:
            work = archive_dir
            output = work / 'DECISION.json'
        feedback = {tid: self.task_feedback(tid, e)
                    for tid, e in self.state['tasks'].items()}
        for view in feedback.values():
            view['task']={k:v for k,v in view['task'].items() if k in ('id','line_id','question','hypothesis','startpoint','budget','executor_tier','family','deanchor','inspiration_ids','required_artifacts')}
            for key in ('question','hypothesis'):
                if key in view['task']:view['task'][key]=str(view['task'][key])[:400]
            for key in ('return','previous_return'):view[key]=self.compact_return(view[key])
        decisions={key:{'id':key,'action':d['action'],'based_on_revision':d['based_on_revision'],
            'reason':d['reason'][:320],'task_ids':d.get('task_ids',[t['id'] for t in d.get('tasks',[])])}
            for key,d in self.state['decisions'].items()}
        context = {'task': self.config['task'], 'inputs': read_json(self.root / 'inputs/manifest.json'),
                   'feedback': feedback, 'remaining_budget': self.budget_context(),
                   'frozen_method_entries': self.method_entries(), 'revision': self.state['revision'],
                   'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
                   'live_state_path': str(self.root / 'live/STATE.json'),
                   'live_budget_path': str(self.root / 'live/COST.json'),
                   'previous_decisions': decisions, 'last_rejection': (
                       self.state.get('last_rejection') if self.state.get('last_rejection',{}).get('revision') == self.state['revision']
                       and self.state.get('last_rejection',{}).get('phase') == self.state['phase'] else None),
                   'deadline_epoch': self.config['budget']['deadline_epoch'],
                   'max_executors': self.config['max_executors'], 'decision_path': str(output)}
        context['direction_pool']=self.state.get('direction_pool',[])
        context['feedback_detail_location']={'file':str(self.root/'live/STATE.json'),
            'task_key':'tasks[task_id]','decisions_key':'decisions[decision_id]',
            'usage':'Read one selected record, not the entire state file.'}
        scores_map = self._mid_public_score_map() if self._is_competition() else {}
        ledger_receipts = self._mid_ledger_receipts() if self._is_competition() else []
        ranking = self.rank_candidates(scores=scores_map, ledger_receipts=ledger_receipts) if self._is_competition() else None
        pool_items = []
        for r in self._all_candidate_records(scores=scores_map, ledger_receipts=ledger_receipts):
            entry_item = {
                'id': r.get('id'),
                'task_id': r['task_id'],
                **self.compact_return(r['return']),
            }
            if self._is_competition():
                lb = (ranking['by_id'].get(r.get('id') or r['task_id']) if ranking else None) or self._resolve_candidate_lb(
                    r['task_id'], r.get('id'), r['return'],
                    source=r.get('source'), rec=r, scores=scores_map, ledger_receipts=ledger_receipts,
                )
                entry_item['public_score'] = lb.get('public_score')
                if lb.get('scored_file') or lb.get('default_delivery_file'):
                    deliv_id = {
                        'scored_file': lb.get('scored_file'),
                        'scored_sha256': lb['scored_sha256'][:16] if lb.get('scored_sha256') else None,
                        'default_delivery_file': lb.get('default_delivery_file'),
                        'default_delivery_sha256': lb['default_delivery_sha256'][:16] if lb.get('default_delivery_sha256') else None,
                        'file_match': lb.get('file_match'),
                        'scored_file_available': lb.get('scored_file_available'),
                    }
                    if lb.get('unretrievable_public_score') is not None:
                        deliv_id['unretrievable_public_score'] = lb['unretrievable_public_score']
                    entry_item['delivery_identity'] = deliv_id
            pool_items.append(entry_item)
        context['candidate_pool'] = pool_items
        if self._is_competition():
            if self.state.get('best_public_score') is not None:
                context['best_public_score'] = self.state['best_public_score']
            health = self._exploration_health(scores=scores_map, ranking=ranking)
            timing = self._mid_timing_facts()
            gran = self._task_granularity_stats()
            gpu_stats = self._gpu_idle_stats()
            gpu_extra = {}
            if gpu_stats is not None:
                gpu_extra['gpu_mode'] = gpu_stats['gpu_mode']
                gpu_extra['gpu_wall_seconds'] = gpu_stats['gpu_wall_seconds']
                gpu_extra['gpu_budget_seconds'] = gpu_stats['gpu_budget_seconds']
                if 'gpu_idle_fraction' in gpu_stats:
                    gpu_extra['gpu_idle_fraction'] = gpu_stats['gpu_idle_fraction']
                    gpu_extra['gpu_idle_pct'] = gpu_stats['gpu_idle_pct']
            context['exploration_health'] = {
                **{
                    k: health[k] for k in (
                        'best_candidate', 'anchor_no_gain_streak', 'micro_gain_count',
                        'target_sota', 'remaining_gap', 'last_gap_closure_pct',
                        'principle_collapse', 'noop_count',
                        'deanchor_count', 'total_dispatches', 'active_explore_slot',
                        'dual_island_gate_active', 'stepping_stones', 'family_elites', 'ensemble_window',
                    )
                },
                **timing,
                'task_granularity': gran,
                **gpu_extra,
            }
        context['research_capacity']=self.state.get('research_capacity',{})
        context['idle_control_turn_seconds']=self.config.get('director_idle_turn_seconds',180)
        if self.config.get('solution_api'):
            context['task_inference_api']={'virtual_base':'http://model.rsi/task-api',
                'guide':self.config['solution_api'].get('guide'),'cost':str(self.root/'live/EXPERIMENT_API_COST.json'),
                'purpose':'Available to Executors for task data/model inference; estimates and actual costs separate from research control calls.'}
        context['previous_checkpoint']={'selection':self.state.get('saved_selection'),
            'research_progress':self.research_progress()}
        zoo_index_p = self.root / 'inputs/zoo/INDEX.json'
        if zoo_index_p.is_file():
            try:
                z_idx = read_json(zoo_index_p)
                zoo_root = (self.root / 'inputs/zoo').resolve()
                context['model_zoo'] = {
                    'index_md': str(zoo_root / 'INDEX.md'),
                    'metric': z_idx.get('metric'),
                    'mode': z_idx.get('mode'),
                    'families': [
                        {
                            'family': f.get('family'),
                            'value': f.get('value'),
                            'deanchored': f.get('deanchored'),
                            'candidate_id': f.get('candidate_id'),
                            'source_run': f.get('source_run'),
                            'candidate_path': str(zoo_root / f['candidate_rel']) if f.get('candidate_rel') else None,
                            'delivery_path': str(zoo_root / f['delivery_rel']) if f.get('delivery_rel') else None,
                            'resumable_startpoint': str(zoo_root / f['workspace_rel']) if f.get('workspace_rel') else None,
                        }
                        for f in z_idx.get('families', [])
                    ],
                }
            except (OSError, ValueError, TypeError):
                pass
        self.plugins.dispatch_hook('on_build_director_context', self, context)
        if not self._mid_enabled() and 'mid_submissions' not in context:
            context['mid_submissions'] = {
                'enabled': False,
                'mode': 'offline_only',
                'note': 'MID submissions are disabled for this run; judge strictly by official local evaluation receipts and do not wait for MID quota.',
            }
        goal_file = self.root / 'inputs/GOAL.md'
        if goal_file.is_file():
            context['goal_md'] = goal_file.read_text(encoding='utf-8')
        if self._is_competition():
            prior_docs = self._collect_prior_findings_docs()
            if prior_docs:
                context['prior_findings_docs'] = prior_docs
        r_dir = self._research_store_dir()
        r_dir.mkdir(parents=True, exist_ok=True)
        context['research_archive_dir'] = str(r_dir)
        research_items, research_md = self._research_archive_summary()
        seen_research_ids = [
            str(it.get('id') or it.get('report_file') or '')
            for it in research_items
            if isinstance(it, dict) and (it.get('id') or it.get('report_file'))
        ]
        if research_md:
            context['research_archive_md'] = research_md
        context['director_notes_path'] = str(self.root / 'live/DIRECTOR_NOTES.md')
        notes_md = self._director_notes_markdown()
        if notes_md:
            context['director_notes_md'] = notes_md
            context['director_notes_count'] = len(self.state.get('director_notes') or [])
        board_file = self._board_path()
        if board_file.is_file():
            context['shared_board_path'] = str(board_file)
            context['shared_board_tail'] = board_file.read_text(encoding='utf-8')[-3000:]
        if self._is_competition():
            mid_p = self._mid_plugin()
            g = mid_p.prompt_guidance('director', self) if mid_p is not None else None
            extra_guidance = [g] if g else []
        else:
            extra_guidance = [g for g in self.plugins.dispatch_hook('prompt_guidance', 'director', self) if g]
            if (context.get('model_zoo') or {}).get('families'):
                extra_guidance.append(
                    '模型库与多起点档案（model_zoo）：当前已挂载可复现强基线/历史家族快照，'
                    '可将 startpoint 指向 model_zoo.families[*].resumable_startpoint 直接热继承代码与产物，'
                    '同时保留 deanchor=true 供白纸绿地探索。具体哪些方向热继承、哪些方向去锚破局以及何时跨族融合，'
                    '结合误差切片与残差自主决定。'
                )
        role_text = (self.root / 'inputs/director_role.md').read_text()
        if extra_guidance:
            role_text = role_text + '\n\n' + '\n\n'.join(extra_guidance)

        provisional = {'director_invocation': number, 'phase': self.state['phase']}
        next_model_cfg = self._resolve_model_cfg('director', provisional)
        next_auth = (next_model_cfg.get('auth_mode') if isinstance(next_model_cfg, dict) else None) or self.config.get('native', {}).get('codex_auth_mode') or 'gateway'
        next_model_name = next_model_cfg.get('name') if isinstance(next_model_cfg, dict) else None
        prev_ds = self.state.get('director_session') if reuse_enabled else None
        compatible_prev = bool(
            isinstance(prev_ds, dict)
            and prev_ds.get('session')
            and prev_ds.get('auth_mode') == next_auth
            and prev_ds.get('model') == next_model_name
            and prev_ds.get('workspace') == str(work)
        )
        rot_reason, tok_limit = (
            self._director_rotation_reason(prev_ds, max_reuse_turns)
            if compatible_prev
            else (None, self._director_session_token_limit(None))
        )
        can_resume = compatible_prev and rot_reason is None
        if compatible_prev and rot_reason is not None:
            self.event('director.session_rotated', {
                'reason': rot_reason,
                'prev_session': prev_ds.get('session'),
                'turns': prev_ds.get('turns'),
                'last_input_tokens': prev_ds.get('last_input_tokens'),
                'max_input_tokens': prev_ds.get('max_input_tokens'),
                'token_limit': tok_limit,
                'model_context_window': prev_ds.get('model_context_window'),
                'compaction_count': prev_ds.get('compaction_count', 0),
                'compacted_in_turn': bool(prev_ds.get('compacted_in_turn', False)),
            })
        task_sigs = {
            tid: [e.get('status'), e.get('native_invocations', 0), (e.get('return') or {}).get('host_evaluation')]
            for tid, e in self.state['tasks'].items()
        }
        seen_cand_ids = [r.get('id') for r in self.state.get('candidates', [])]
        research_count = len(self.state.get('async_research_jobs') or {})
        if can_resume:
            prev_sigs = prev_ds.get('task_sigs') or {}
            prev_cands = set(prev_ds.get('seen_candidate_ids') or [])
            changed_tids = [tid for tid, sig in task_sigs.items() if prev_sigs.get(tid) != sig]
            active_tasks = {tid: feedback[tid] for tid, e in self.state['tasks'].items() if e['status'] in ('pending', 'running', 'evaluating')}
            changed_tasks = {tid: feedback[tid] for tid in changed_tids if tid in feedback}
            new_candidates = [c for c in context['candidate_pool'] if c.get('id') not in prev_cands]
            recent_decs = dict(list(decisions.items())[-3:])
            prev_in = max(int(prev_ds.get('last_input_tokens') or 0), int(prev_ds.get('max_input_tokens') or 0))
            delta_ctx = {
                'delta_update': True,
                'revision': self.state['revision'],
                'previous_revision': prev_ds.get('last_revision'),
                'phase': self.state['phase'],
                'closeout': self.config.get('closeout', {}),
                'decision_path': str(output),
                'live_state_path': str(self.root / 'live/STATE.json'),
                'live_budget_path': str(self.root / 'live/COST.json'),
                'director_notes_path': str(self.root / 'live/DIRECTOR_NOTES.md'),
                'director_notes_count': len(self.state.get('director_notes') or []),
                'max_executors': self.config['max_executors'],
                'remaining_budget': context['remaining_budget'],
                'research_capacity': context['research_capacity'],
                'active_tasks': active_tasks,
                'changed_tasks': changed_tasks,
                'new_candidates': new_candidates,
                'candidate_count': len(context['candidate_pool']),
                'recent_decisions': recent_decs,
                'last_rejection': context['last_rejection'],
                'previous_checkpoint': context['previous_checkpoint'],
            }
            if prev_in > 0:
                delta_ctx['session_context_tokens'] = prev_in
            if tok_limit is not None:
                delta_ctx['session_rotation_limit'] = tok_limit
            if tok_limit and prev_in >= int(tok_limit * 0.80):
                delta_ctx['handbook_consolidation_hint'] = (
                    f'当前会话上下文已达 {prev_in}/{tok_limit} tokens，接近主动轮换线；'
                    '本轮请在 notes_delta 补全未闭环假设、关键实测结论与已证伪死路，下轮开新会话时将自动带入完整 DIRECTOR_NOTES.md 手册。'
                )
            if 'mid_feedback' in context:
                delta_ctx['mid_feedback'] = context['mid_feedback']
            if 'exploration_health' in context:
                delta_ctx['exploration_health'] = context['exploration_health']
            if 'archive_frontier' in context:
                delta_ctx['archive_frontier'] = context['archive_frontier']
            prev_research_ids = set(prev_ds.get('seen_research_ids') or [])
            new_research_ids = [rid for rid in seen_research_ids if rid not in prev_research_ids]
            if context.get('research_archive_md') and (
                new_research_ids or research_count != int(prev_ds.get('research_count') or 0)
            ):
                delta_ctx['research_archive_md'] = context['research_archive_md']
                if new_research_ids:
                    delta_ctx['new_research_ids'] = new_research_ids
            if self.state['phase'] == 'closeout':
                delta_ctx['candidate_pool'] = context['candidate_pool']
            prompt = (
                '复用同一 Director 原生会话（增量事实更新；冻结 P/M 与既有历史已在会话上下文中，无需重复通读；'
                '请持续通过 notes_delta 维护 DIRECTOR_NOTES.md 手册以备会话轮换无损交接）。'
                '基于以下最新反馈与余额，将当前 revision 的完整 DECISION JSON 写入 decision_path 并结构化返回。\n'
                + json.dumps(delta_ctx, ensure_ascii=False)
            )
            session_id = prev_ds['session']
            resume_flag = True
            baseline_compacts = int(prev_ds.get('compaction_count') or 0)
        else:
            if self._is_competition():
                prompt = self._render_competition_prompt(role_text, context)
            else:
                prompt = role_text + '\n' + json.dumps(context, ensure_ascii=False)
            session_id = str(uuid.uuid4())
            resume_flag = False
            baseline_compacts = 0

        entry = {
            'owner': owner,
            'status': 'starting',
            'session': session_id,
            'resume': resume_flag,
            'baseline_compacts': baseline_compacts,
            'director_invocation': number,
            'deadline_epoch': self.config['budget']['deadline_epoch'],
            'feedback_revision': self.state['revision'],
            'phase': self.state['phase'],
            'started_epoch': time.time(),
            'archive_output': str(archive_dir / 'DECISION.json'),
            '_snapshot_meta': {
                'seen_candidate_ids': seen_cand_ids,
                'seen_research_ids': seen_research_ids,
                'task_sigs': task_sigs,
                'research_count': research_count,
                'model': next_model_name,
                'auth_mode': next_auth,
                'workspace': str(work),
            },
        }
        self.state['director'] = entry
        self.state['last_director_revision'] = self.state['revision']
        fixture = None
        if self.config['backend'] == 'simulation':
            fixture = self.config['simulation']['decisions'][str(self.state['revision'])]
        self.start(owner, 'director', work, prompt, output, entry, fixture)

    def queue_director_transport(self, entry):
        if (self.budget.exhausted() or entry['owner'] in self.budget.denied_owners
                or time.time() >= entry['deadline_epoch']):
            return False
        evidence = Path(entry['evidence'])
        exit_path = evidence / 'EXIT.json'
        exit_doc = read_json(exit_path) if exit_path.exists() else {}
        session = native_session(evidence)
        nerr = exit_doc.get('native_error')
        nerr_msg = str(nerr.get('message') if isinstance(nerr, dict) else (nerr or '')).lower()
        unrouted_fresh = (
            not session
            or (
                not entry.get('resume')
                and not exit_doc.get('usage')
                and not exit_doc.get('response_models')
                and 'workspace routing discovery failed' in nerr_msg
            )
        )
        if unrouted_fresh:
            entry.update(
                status='pending',
                session=str(uuid.uuid4()),
                resume=False,
                transport_fresh_retry=True,
            )
        else:
            entry.update(
                status='pending',
                session=session,
                resume=True,
                transport_fresh_retry=False,
            )
        defer_transport_retry(entry)
        self.save()
        self.event('director.transport_retry', {
            'owner': entry['owner'],
            'evidence': entry['evidence'],
            'fresh_retry': bool(unrouted_fresh),
            'retry_at': entry['transport_retry_at'],
            'deadline_epoch': entry['deadline_epoch'],
        })
        return True

    def resume_director(self, entry, interruption):
        old = read_json(Path(entry['evidence']) / 'SPEC.json')
        instruction = {
            'provider_transport': '核对原会话的决定、产物及当前反馈后继续，沿用原截止与预算。',
            'structured_output_missing': '上次回传为空。核对已有决定，写入当前 revision 的完整 DECISION.json，再用简短 JSON 回传。沿用原截止和预算。',
        }.get(interruption, '核对已有决定和产物后继续，长输出拆段保存。原输出上限、截止和总预算不变。')
        fresh_retry = bool(entry.pop('transport_fresh_retry', False))
        entry.pop('transport_retry_at', None)
        if interruption != 'provider_transport':
            entry.pop('transport_retry_delay', None)
        if interruption == 'subscription_quota' or (interruption == 'provider_transport' and fresh_retry):
            prompt = old['prompt']
        else:
            prompt = json.dumps({'native_interruption': interruption, 'continuation_instruction': instruction,
                                 'remaining_budget': self.budget_context(), 'revision': self.state['revision']},
                                ensure_ascii=False)
        self.start(entry['owner'], 'director', old['workspace'], prompt, entry['output'], entry)

    def director_review_due(self, entry):
        if (self.config['backend'] != 'native' or self.state['phase'] != 'research' or
                any(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values())):
            entry.pop('idle_since_epoch',None)
            return False
        now=time.time()
        entry.setdefault('idle_since_epoch',now)
        return now-entry['idle_since_epoch'] >= self.config.get('director_idle_turn_seconds',180)

    def review_idle_director(self, entry):
        """Bound an idle control turn, retaining its decision or native session."""
        owner=entry['owner'];evidence=Path(entry['evidence'])
        old=read_json(evidence/'SPEC.json')
        process=self.processes.get(owner)
        stop_owned(entry,process)
        if process:process.wait(timeout=3)
        self.event('director.idle_review',{'owner':owner,'evidence':str(evidence),
            'revision':self.state['revision'],'deadline_epoch':self.config['budget']['deadline_epoch']})
        output=Path(entry['output'])
        if output.is_file():
            try:
                decision=read_json(output)
                entry['status']='completed'
                self.apply_decision(decision)
                return
            except (OSError,ValueError,KeyError,TypeError) as error:
                self.event('director.idle_decision_rejected',{'owner':owner,'reason':str(error)})
        session=native_session(evidence)
        if session:
            entry.update(session=session,resume=True)
        else:
            entry.update(session=str(uuid.uuid4()),resume=False)
        entry['idle_since_epoch']=time.time()
        prompt=('' if session else old['prompt']+'\n')+json.dumps({'control_turn_review':
            '执行槽空闲。先提交可执行DECISION，或给出有依据的等待理由；需要较长调查时可派Executor。'
            '运行中目录未挂载给Director不表示任务消失；previous_return是前一轮结果，当前状态看execution的宿主事实。',
            'revision':self.state['revision'],'live_state_path':str(self.root/'live/STATE.json'),
            'remaining_budget':self.budget_context()},ensure_ascii=False)
        self.start(owner,'director',old['workspace'],prompt,entry['output'],entry)

    def budget_context(self):
        limits = self.config['budget']
        reserve = self.config.get('closeout', {})
        research_deadline = self.research_deadline()
        def remaining(key, reserve_amount=0):
            return max(0, limits[key] - reserve_amount - self.budget.data[key]) if limits.get(key) is not None else None
        total=limits.get('gpu_seconds',0)
        ledger=self.root/'control/GPU_BUDGET.json'
        jobs=list(read_json(ledger).get('jobs',{}).values()) if ledger.exists() else []
        charged=sum(j.get('charged_seconds',0) for j in jobs)
        reserved=sum(j.get('reserved_seconds',0) for j in jobs)
        return {'limits': limits, 'spent': {k: self.budget.data[k] for k in
            ('model_requests', 'request_bytes', 'input_tokens', 'output_tokens', 'cost_usd')},
            'remaining': {'model_requests': remaining('model_requests'),
                          'request_bytes': remaining('request_bytes'),
                          'seconds': max(0, limits['deadline_epoch'] - time.time())},
            'api_dollars':self.budget.api_dollars(),
            'gpu_job_wall':{'limit_seconds':total,'charged_seconds':charged,'reserved_seconds':reserved,
                'group_remaining_seconds':max(0,total-charged-reserved),
                'director_direct_job_limit_seconds':0,
                'scope':'Shared group GPU job wall time; Director may dispatch Executor allocations even though its direct-job limit is zero'},
            'phase': self.state['phase'], 'closeout': self.config.get('closeout', {}),
            'research_remaining': {
                'model_requests': remaining('model_requests',reserve.get('model_requests',0)) if self.state['phase'] == 'research' else 0,
                'seconds': max(0, research_deadline - time.time()) if self.state['phase'] == 'research' else 0},
            'research_deadline_epoch': research_deadline,
            'source': str(self.root / 'live/COST.json')}

    def collect_return(self, tid, entry, reason=None):
        path = Path(entry['output'])
        checkpoint = Path(entry['workspace'])/'CANDIDATE_CHECKPOINT.json'
        checkpoint_owned = False
        checkpoint_mtime_ns = None
        if checkpoint.is_file():
            try:
                checkpoint_mtime_ns = checkpoint.stat().st_mtime_ns
                ckpt_doc = read_json(checkpoint)
                checkpoint_owned = isinstance(ckpt_doc, dict) and ckpt_doc.get('task_id') == tid
            except (OSError, ValueError, TypeError):
                checkpoint_owned = False
                checkpoint_mtime_ns = None
        prev_ckpt_mtime_ns = entry.get('_seen_checkpoint_mtime_ns')
        checkpoint_fresh = checkpoint_mtime_ns is not None and (
            prev_ckpt_mtime_ns is None or checkpoint_mtime_ns != prev_ckpt_mtime_ns
        )
        alive = self.state['status']=='running' and time.time()<self.config['budget']['deadline_epoch']
        can_recover = bool(self.config.get('evaluation')) and checkpoint_owned and checkpoint_fresh and alive
        interruption = native_recovery_reason(entry['evidence'])
        recovered = False
        recovered_source = checkpoint
        output_length_return_recovered = False
        exit_record = {}
        try:
            exit_path = Path(entry['evidence'])/'EXIT.json'
            exit_record = read_json(exit_path) if exit_path.exists() else {}
            self._record_subscription_usage(tid, entry['evidence'])
            script_return = None
            if (exit_record.get('exit_code') != 0 and reason is None and interruption == 'output_length'
                    and alive and path.is_file()):
                try:
                    doc = read_json(path)
                    if isinstance(doc, dict) and RETURN_FIELDS <= doc.keys() and doc.get('task_id') == tid:
                        script_return = doc
                except (OSError, ValueError, TypeError):
                    script_return = None
            if script_return is not None and script_return.get('candidate') is None:
                output_length_return_recovered = True
            elif script_return is not None and script_return.get('candidate') and bool(self.config.get('evaluation')) and not can_recover:
                recovered = True
                recovered_source = path
            elif can_recover and (reason is not None or exit_record.get('exit_code') != 0):
                path = checkpoint; recovered = True; recovered_source = checkpoint
            elif exit_record.get('exit_code') != 0:
                raise ValueError('Native execution failed; preserve any partial artifact')
            try:
                result = read_json(path)
                if not isinstance(result,dict) or not RETURN_FIELDS <= result.keys():
                    raise ValueError('Incomplete RETURN contract')
            except (OSError,ValueError,TypeError):
                if not can_recover or recovered:
                    raise
                path = checkpoint; result = read_json(path); recovered = True; recovered_source = checkpoint
            archive = Path(entry['evidence']) / 'RETURN.raw.json'
            if not archive.exists():
                original = Path(entry['output'])
                shutil.copyfile(original if original.is_file() else path, archive)
            if recovered and recovered_source == checkpoint:
                shutil.copyfile(checkpoint, Path(entry['evidence'])/'CANDIDATE_CHECKPOINT.raw.json')
            if not RETURN_FIELDS <= result.keys() or result['schema_version'] != 1:
                raise ValueError('Incomplete RETURN contract')
            if result['task_id'] != tid or result['status'] not in TERMINAL - {'stopped'}:
                raise ValueError('Return identity/status differs')
            if not {'config', 'results'} <= result['evaluation'].keys():
                raise ValueError('Return needs explicit evaluation configuration and result')
            if any(not isinstance(result[k], list) for k in ('negative_findings', 'artifacts', 'raw_records')):
                raise ValueError('Return evidence references must be arrays')
            candidate = result['candidate']
            if candidate:
                if result['status'] == 'completed' and not self.config.get('evaluation') and any(not isinstance(result['evaluation'][k], dict) or
                        not result['evaluation'][k] for k in ('config', 'results')):
                    raise ValueError('Completed candidate has no recorded evaluation configuration/results')
                workspace_dir = Path(entry['workspace']).resolve()
                value = Path(candidate['path'])
                value = value if value.is_absolute() else workspace_dir / value
                value = value.resolve()
                owned_frozen = next((r for r in reversed(self.state.get('candidates', []))
                    if r.get('task_id') == tid and isinstance((r.get('return') or {}).get('candidate'), dict)
                    and Path(r['return']['candidate']['path']).resolve() == value), None)
                if (not value.is_relative_to(workspace_dir) and owned_frozen is None) or not value.is_file():
                    raise ValueError('Candidate is not an artifact in the owned workspace')
                candidate['path'] = str(value)
                if candidate.get('delivery_path'):
                    delivery = Path(candidate['delivery_path'])
                    delivery = (delivery if delivery.is_absolute() else workspace_dir / delivery).resolve()
                    frozen_delivery = (Path(owned_frozen['return']['candidate']['delivery_path']).resolve()
                        if owned_frozen and owned_frozen['return']['candidate'].get('delivery_path') else None)
                    if not delivery.is_relative_to(workspace_dir) and delivery != frozen_delivery:
                        result['delivery_input_error']='Delivery path is outside the owned workspace'
                        candidate.pop('delivery_path')
                    elif delivery.exists() and not (delivery.is_file() or delivery.is_dir()):
                        result['delivery_input_error']='Delivery must be a file or directory'
                        candidate.pop('delivery_path')
                    else:
                        # Format/missing-content failures belong to the separate
                        # Host qualification, not to development-return parsing.
                        candidate['delivery_path'] = str(delivery)
            if result.get('action', 'finish') not in ('checkpoint', 'finish'):
                raise ValueError('Return action must be checkpoint or finish')
            if output_length_return_recovered:
                result['output_length_return_recovery'] = {
                    'source': str(path), 'native_exit_code': exit_record.get('exit_code')}
            if recovered:
                if result['status']!='completed' or not candidate:
                    raise ValueError('Saved checkpoint must name an existing candidate awaiting Host validation')
                result.update(action='checkpoint', checkpoint_recovery={
                    'source':str(recovered_source),'native_exit_code':exit_record.get('exit_code'),
                    'host_stop_reason':reason,'scope':'Explicit saved files; not a successful native exit or a qualified delivery'})
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            recovered = False
            result = failure(tid, reason or f'Execution/return failure ({type(error).__name__}): {error}; raw output is preserved',
                             'budget_exhausted' if reason == 'allocation_deadline' else 'failed')
        # Recovery is a Host observation, including when a researcher reused an old RETURN.
        result.pop('native_interruption', None)
        if reason and not recovered:
            result = {**result, 'status': 'budget_exhausted' if reason in ('allocation_deadline', 'model_allocation_exhausted', 'original_deadline', 'research_window_closed') else 'failed', 'reason': reason}
        result['native_exit_code'] = exit_record.get('exit_code')
        if reason:
            result['host_stop_reason'] = reason
        denial=self.budget.denied_reasons.get(tid)
        if denial:
            result['budget_denial']={'owner':tid,'reason':denial,
                'owner_api_usd_limit':entry['task']['budget'].get('api_usd_limit'),
                'group_api_dollars':self.budget.api_dollars()}
            result['reason']+='; Host admission: '+denial
        result['backend'] = self.config['backend']
        result['native_records'] = entry['evidence']
        if reason is None and result['status'] == 'failed' and not denial:
            if interruption == 'subscription_quota':
                has_fallback = self._handle_subscription_quota('executor', entry)
                if has_fallback:
                    result['reason'] = ('Codex subscription quota reached; switching to fallback_model via gateway; '
                                        'original error and partial artifacts remain in ' + entry['evidence'])
                    result['native_interruption'] = 'subscription_quota'
                else:
                    result['reason'] = ('Codex subscription quota reached with no fallback_model configured; '
                                        'original error and partial artifacts remain in ' + entry['evidence'])
            elif interruption:
                result['reason'] = ('Native ' + interruption + ' interrupted before a completed RETURN; '
                                    'original error and partial artifacts remain in ' + entry['evidence'])
                if native_retry_session(entry, interruption):
                    result['native_interruption'] = interruption
            elif exit_record.get('failure') == 'CLAUDE_MAX_TURNS':
                result['reason'] = 'Claude reached the configured invocation turn limit; raw output is preserved'
        if checkpoint_mtime_ns is not None:
            entry['_seen_checkpoint_mtime_ns'] = checkpoint_mtime_ns
        if result['status'] in ('completed', 'refuted') and result.get('candidate') and self.config.get('evaluation'):
            self.start_evaluation(tid, entry, result)
            return
        self.finish_return(tid, entry, result)

    def start_evaluation(self, tid, entry, result):
        folder = self.root / 'evaluations' / (tid + '-' + str(entry.get('native_invocations', 0)))
        folder.mkdir(parents=True, exist_ok=True)
        settings = copy.deepcopy(self.config['evaluation'])
        settings.setdefault('known_results', [])
        for record in self.state['candidates']:
            prior = record['return'].get('host_evaluation')
            if prior:
                receipt = read_json(prior)
                settings['known_results'].append({'candidate': receipt['candidate'], 'receipt': prior})
        whole_deadline = self.config['budget']['deadline_epoch']
        if self.config['condition'] in ('S', 'I'):
            eval_deadline = whole_deadline
        else:
            reserve_seconds = max(0, self.config.get('closeout', {}).get('seconds', 0))
            eval_deadline = min(whole_deadline, max(entry['deadline_epoch'], whole_deadline - reserve_seconds // 2))
        request = {'candidate': result['candidate']['path'], 'evaluation': settings,
            'workspace': entry['workspace'], 'evidence': str(folder),
            'deadline_epoch': eval_deadline}
        if self.config.get('delivery_validation'):
            delivery_settings=copy.deepcopy(self.config['delivery_validation'])
            delivery_settings.setdefault('known_results',[])
            for record in self.state['candidates']:
                prior = record['return'].get('delivery_validation') or {}
                if prior.get('valid') and prior.get('candidate') and prior.get('receipt'):
                    delivery_settings['known_results'].append({'candidate': prior['candidate'], 'receipt': prior['receipt']})
            deliv_cand = result['candidate'].get('delivery_path')
            if (isinstance(deliv_cand, str) and deliv_cand
                    and self._is_competition() and not self._is_kernels_only_competition()):
                dp = Path(deliv_cand)
                if dp.is_dir() and not (dp / 'kernel-metadata.json').is_file():
                    expected_sub = str((self.config.get('mid_submissions') or {}).get('submission_filename') or 'submission.csv')
                    if (dp / expected_sub).is_file():
                        deliv_cand = str((dp / expected_sub).resolve())
                    elif (dp / 'submission.csv').is_file():
                        deliv_cand = str((dp / 'submission.csv').resolve())
                    else:
                        csvs = sorted(p for p in dp.iterdir() if p.is_file() and p.suffix.lower() == '.csv')
                        if len(csvs) == 1:
                            deliv_cand = str(csvs[0].resolve())
            request.update(delivery_candidate=deliv_cand,
                           delivery_validation=delivery_settings,
                           delivery_input_error=result.get('delivery_input_error'))
            if self._allow_readonly_symlinks():
                request['allow_readonly_symlinks'] = True
            if self._forbidden_symlink_roots():
                request['forbidden_symlink_roots'] = self._forbidden_symlink_roots()
        write_json(folder / 'REQUEST.json', request)
        source = Path(self.config['native']['host_source'])
        python = self.config['native'].get('host_python', sys.executable)
        command = [python, '-B', str(source / 'rsi-host'), 'evaluate-candidate', '--request', str(folder / 'REQUEST.json')]
        with (folder / 'helper.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        key = tid + ':evaluation'
        self.processes[key] = process
        entry.update(status='evaluating', pending_return=result,
            evaluation={'pid': process.pid, 'process_identity': process_identity(process.pid),
                'backend': 'native', 'host_source': str(source), 'folder': str(folder),
                'owner': key, 'deadline_epoch': eval_deadline})
        self.save()

    def collect_evaluation(self, tid, entry):
        operation = entry['evaluation']
        result = entry.pop('pending_return')
        try:
            receipt_path = Path(operation['folder']) / 'RECEIPT.json'
            receipt = read_json(receipt_path)
            if receipt.get('valid') is not True:
                raise ValueError('Host rejected the candidate')
            result['researcher_evaluation'] = result['evaluation']
            result['evaluation'] = {'config': {'metric': receipt['metric'], 'mode': receipt['mode'],
                'protocol': receipt['protocol'], 'receipt': str(receipt_path)},
                'results': {**receipt['results'], receipt['metric']: receipt['value']}}
            result['candidate'] = {**result['candidate'], 'original_path': result['candidate']['path'],
                                   'path': receipt['candidate']}
            result['host_evaluation'] = str(receipt_path)
            if self.config.get('delivery_validation'):
                result['delivery_validation']=receipt.get('delivery',{'valid':False,'reason':'No Host delivery qualification'})
                result['candidate'].pop('delivery_path',None)
                if result['delivery_validation'].get('valid'):
                    result['candidate']['delivery_path']=result['delivery_validation']['candidate']
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = failure(tid, 'Host candidate evaluation failed: ' + str(error))
            scorer_result = Path(operation['folder'])/'SCORER_RESULT.json'
            if scorer_result.exists():
                result['host_feedback'] = read_json(scorer_result)
            error_path = Path(operation['folder']) / 'ERROR.json'
            if error_path.exists():
                result['reason'] = 'Host candidate evaluation failed: ' + read_json(error_path)['reason']
            result['host_evaluation_error'] = str(error_path)
        self.finish_return(tid, entry, result)

    def _primary_score(self, result):
        ev = (result or {}).get('evaluation') or {}
        res = ev.get('results') or {}
        cfg = ev.get('config') or {}
        metric = cfg.get('metric') or (self.config.get('evaluation') or {}).get('metric') or (self.config.get('selection') or {}).get('metric')
        mode = cfg.get('mode') or (self.config.get('evaluation') or {}).get('mode') or (self.config.get('selection') or {}).get('mode') or self.config['task']['metrics'].get('direction', 'max')
        val = res.get(metric) if (metric and isinstance(res, dict)) else None
        if res.get('valid') is False or type(val) not in (int, float) or not math.isfinite(val):
            return None, mode
        return float(val), mode

    def _update_best_tracker(self, result):
        val, mode = self._primary_score(result)
        if val is None:
            return False
        sign = 1.0 if mode == 'max' else -1.0
        prev = self.state.get('best_tracked_score')
        if prev is None or sign * (val - prev) > 1e-12:
            self.state['best_tracked_score'] = val
            self.state['last_best_epoch'] = time.time()
            return True
        return False

    def _should_defer_director_wake(self, tid, entry, result, requeue, improved):
        if self.config['condition'] != 'D' or self.state['phase'] != 'research':
            return False
        if (requeue and not improved and int(entry.get('consecutive_noop_streak') or 0) >= 1
                and result.get('status') == 'completed' and result.get('action') == 'checkpoint'
                and not result.get('host_evaluation_error') and not result.get('native_interruption')):
            director = self.state.get('director')
            if director and director.get('status') in ('running', 'pending'):
                return True
        coalesce_s = float(self.config.get(
            'director_checkpoint_coalesce_seconds',
            1500 if self.config['backend'] == 'native' else 0,
        ) or 0)
        if coalesce_s <= 0:
            return False
        if not (requeue and result.get('status') == 'completed' and result.get('action') == 'checkpoint'):
            return False
        if result.get('host_evaluation_error') or result.get('native_interruption'):
            return False
        occupied = sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values())
        if occupied < self.config['max_executors']:
            return False
        if improved and self._mid_enabled():
            return False
        last_dir = self.state.get('last_director_completed_epoch') or self.config['started_epoch']
        return (time.time() - last_dir) < coalesce_s

    def _check_early_stop(self):
        early = self.config.get('early_stop')
        if (not isinstance(early, dict) or not early.get('enabled')
                or self.config['condition'] != 'D' or self.state['phase'] != 'research'):
            return False
        tasks = list(self.state['tasks'].values())
        if any(e['status'] == 'evaluating' for e in tasks):
            return False
        candidates = self.state.get('candidates', [])
        if not candidates:
            return False
        now = time.time()
        min_gpu = early.get('on_gpu_exhausted_min_seconds')
        if min_gpu is not None and self.config['budget'].get('gpu_seconds', 0) > 0:
            gpu_ctx = self.budget_context().get('gpu_job_wall') or {}
            rem = float(gpu_ctx.get('group_remaining_seconds', 0))
            resv = float(gpu_ctx.get('reserved_seconds', 0))
            if resv <= 0 and rem < float(min_gpu):
                self.event('early_stop.triggered', {'reason': 'gpu_budget_exhausted', 'gpu_remaining_seconds': rem, 'threshold': float(min_gpu)})
                self.enter_closeout()
                return True
        plateau_s = early.get('plateau_seconds')
        if plateau_s is not None and float(plateau_s) > 0:
            anchor = max(float(self.config['started_epoch']), float(self.state.get('last_best_epoch') or self.config['started_epoch']))
            if (now - anchor) >= float(plateau_s):
                self.event('early_stop.triggered', {'reason': 'score_plateau', 'since_last_best_seconds': round(now - anchor, 1), 'threshold': float(plateau_s)})
                self.enter_closeout()
                return True
        return False

    def finish_return(self, tid, entry, result):
        followup_id=entry.get('plan_followup_candidate_id')
        context=Path(entry.get('evidence') or self.root/'native'/tid)/'RESOURCE_CONTEXT.json'
        if context.is_file():
            facts=read_json(context)
            result['host_resource_facts']={'snapshot':str(context),
                'index':str(context.with_suffix('.md')),'checked_epoch':facts['checked_epoch'],
                'observation_scope':'native_turn_start; refresh in the next native turn',
                'task_limits':facts['status']['task_limits'],
                'gpu_job_wall_remaining_seconds':facts['status']['gpu_job_wall_remaining_seconds'],
                'assets':[{'id':a['id'],'complete_on_disk':a.get('complete_on_disk'),
                           'execution_access':a.get('execution_access',{})} for a in facts['assets']]}
        continuation = (result.get('action') == 'checkpoint' or result.get('host_evaluation_error') or result.get('native_interruption') or
            (self.config['condition'] in ('S','I') and self.config.get('research_stop_policy') == 'fixed-deadline'))
        if result.get('status') in ('completed', 'refuted') and result.get('candidate'):
            if self.config.get('delivery_validation') and result['candidate'].get('delivery_path'):
                result['candidate']=freeze_candidate(result['candidate'],self.root/'candidates'/
                    (tid+'-'+str(entry.get('native_invocations',0))),run_root=self.root)
            elif continuation and not result.get('host_evaluation'):
                original = Path(result['candidate']['path'])
                saved = self.root / 'candidates' / (tid + '-' + str(entry.get('native_invocations', 0))) / original.name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, saved)
                saved.chmod(0o400)
                result['candidate'] = {**result['candidate'], 'path': str(saved), 'original_path': str(original)}
            candidate_id=tid+':'+str(entry.get('native_invocations',0))
            candidate_record = {'id':candidate_id,'task_id':tid,'return':copy.deepcopy(result),
                'candidate_sha256':_file_sha256_prefix((result.get('candidate') or {}).get('path')),
                'next_plan':result.get('next_plan'),
                'plan_status':'recorded' if result.get('next_plan') else 'not_recorded',
                'code_parent_candidate_id':entry.get('inherited_candidate_id'),
                'followups':[]}
            self.plugins.dispatch_hook('on_record_candidate', self, tid, entry, result, candidate_record)
            self.state['candidates'].append(candidate_record)
            entry['plan_followup_candidate_id']=candidate_id
        self.plugins.dispatch_hook('on_finish_return', self, tid, entry, result)
        if result.get('env_facts'):
            self._append_orientation_env_facts(tid, result.get('env_facts'))
        write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
        entry.update(status=result['status'], returned_epoch=time.time(), **{'return': result})
        recovery_enabled = self.plugins.has('transport_recovery')
        noop_limit = int(self.config.get('max_noop_checkpoint_requeues', 2) or 0)
        noop_streak = int(entry.get('consecutive_noop_streak') or 0)
        if not self.plugins.has('diagnostics') and result.get('candidate'):
            shas = [r.get('candidate_sha256') for r in self.state.get('candidates', []) if r.get('task_id') == tid]
            cur_sha = shas[-1] if shas else None
            noop_streak = 0
            if cur_sha:
                for prev_sha in reversed(shas[:-1]):
                    if prev_sha == cur_sha:
                        noop_streak += 1
                    else:
                        break
            entry['consecutive_noop_streak'] = noop_streak
        noop_capped = (
            noop_limit > 0 and result.get('action') == 'checkpoint' and result.get('status') == 'completed'
            and not result.get('host_evaluation_error') and not result.get('native_interruption')
            and noop_streak >= noop_limit
        )
        delivery_done = (
            bool(entry.get('delivery_only')) and result.get('status') in ('completed', 'refuted')
            and not result.get('host_evaluation_error') and not result.get('native_interruption')
        )
        requeue = ((result['status'] == 'completed' or result.get('host_evaluation_error') or (recovery_enabled and result.get('native_interruption'))) and continuation and
                not noop_capped and not delivery_done and
                self.state['status'] == 'running' and not entry.get('stop_requested') and
                (self.state['phase'] == 'research' or (entry.get('delivery_only') and recovery_enabled and result.get('native_interruption'))) and time.time() < entry['deadline_epoch'] and
                tid not in self.budget.denied_owners and not self.budget.exhausted())
        actual_session = native_session(entry['evidence']) if requeue else None
        if requeue and result.get('native_interruption') == 'provider_transport':
            requeue = bool(actual_session) and defer_transport_retry(entry)
        elif requeue and result.get('native_interruption') == 'subscription_quota':
            entry['transport_retry_at'] = min(entry['deadline_epoch'], time.time() + 5)
            requeue = entry['transport_retry_at'] < entry['deadline_epoch']
        if requeue:
            if result.get('native_interruption') == 'subscription_quota':
                entry['session'] = str(uuid.uuid4())
                entry['resume'] = False
            elif actual_session:
                entry['session'] = actual_session
                entry['resume'] = True
            elif self.config['backend'] == 'native' and not entry.get('resume'):
                entry['session'] = str(uuid.uuid4())
                entry['resume'] = False
            output = Path(entry['output'])
            if output.exists():
                archive = Path(entry['evidence']) / 'RETURN.raw.json'
                if not archive.exists():
                    shutil.copyfile(output, archive)
                output.unlink()
            entry.update(status='pending', resume_pending=True)
        else:
            entry.pop('resume_pending', None)
        if noop_capped:
            self.event('task.noop_requeue_stopped', {'task_id': tid, 'consecutive_noop': noop_streak, 'limit': noop_limit})
        retry_only = transport_retry_only(result, bool(requeue))
        if not retry_only:
            entry.pop('transport_retry_delay', None)
            entry.pop('transport_retry_at', None)
        feedback_changed = not (retry_only and self.config['condition'] == 'D' and self.state['phase'] == 'research')
        if followup_id and feedback_changed:
            previous=next((r for r in self.state['candidates'] if r.get('id')==followup_id),None)
            if previous:
                observed={'candidate_id':followup_id,'task_id':tid,'native_invocation':entry.get('native_invocations',0),
                    'planned_next':previous.get('next_plan'),'researcher_reported_outcome':result.get('plan_outcome'),
                    'actual_return_status':result['status'],'reason':result.get('reason'),
                    'host_evaluation':result.get('host_evaluation'),'raw_records':result.get('raw_records',[]),
                    'native_records':entry.get('evidence'),
                    'measured_progress':self.research_progress(tid if self.config['condition'] in ('S','I') else None)}
                previous.setdefault('followups',[]).append(observed)
                self.event('candidate.followup',observed)
        if entry['status'] in TERMINAL:
            if entry['status'] in ('budget_exhausted', 'stopped') and not result.get('candidate'):
                p_files = self._scan_partial_workspace_files(entry.get('workspace'), limit=8)
                if p_files:
                    entry['partial_files'] = p_files
            cleanup=self.close_gpu_jobs('GPU_LINE-'+tid+'-'+str(entry.get('native_invocations',0))+'.json',
                                        workspaces=[entry['workspace']])
            if cleanup is not None:
                entry['gpu_cleanup']=cleanup
                result['resource_cleanup']=cleanup
                write_json(self.root/'tasks'/tid/'RETURN.json',result)
        tags=outcome_tags(result,controller_reason=self.state.get('reason'),
                          delivery_required=bool(self.config.get('delivery_validation')))
        result.update(tags)
        for record in self.state.get('candidates',[]):
            if record['task_id']==tid and record.get('id')==tid+':'+str(entry.get('native_invocations',0)):
                record['return'].update(tags)
        improved = False
        if result.get('status') in ('completed', 'refuted') and result.get('candidate'):
            improved = self._update_best_tracker(result)
        self.refresh_shared_board()
        write_json(self.root/'tasks'/tid/'RETURN.json',result)
        deferred = False
        if feedback_changed:
            if self._should_defer_director_wake(tid, entry, result, bool(requeue), improved):
                deferred = True
                self.state['deferred_director_wake'] = True
                self.event('director.wake_deferred', {
                    'task_id': tid,
                    'occupied': sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values()),
                    'max_executors': self.config['max_executors'],
                })
            else:
                self.state['revision'] += 1
                self.state['deferred_director_wake'] = False
        self.save()
        self.event('return', {'task_id': tid, 'return': result, 'feedback_changed': feedback_changed,
                              'deferred_director_wake': deferred,
                              'transport_retry_at': entry.get('transport_retry_at')})

    def _resolve_final_delivery_for_selection(self, tid, rec_id, source, result, candidate, path):
        """Unified file-exact delivery resolution shared by explicit finish, promote_saved_selection, and choose_best."""
        default_deliv = (
            (candidate.get('delivery_path') or path)
            if (self.config.get('delivery_validation') or self._is_competition())
            else path
        )
        if not self._is_competition():
            return default_deliv, None, None
        lb = self._resolve_candidate_lb(tid, rec_id, result, source=source)
        has_lb_claim = (lb.get('public_score') is not None) or (lb.get('unretrievable_public_score') is not None)
        scored_sha = (lb.get('scored_sha256') or '').lower()
        is_ledger_lb = lb.get('source') in ('ledger_exact', 'ledger_file_mismatch', 'ledger_unretrievable', 'ledger_t0')
        file_match = lb.get('file_match')
        # Re-verify mutable Type C directory bytes directly at final-lock time to prevent same-tick in-place mutation.
        if (has_lb_claim and is_ledger_lb and scored_sha and file_match is not False
                and self._is_kernels_only_competition() and default_deliv and Path(default_deliv).is_dir()):
            live_sha = (_bundle_dir_sha256(default_deliv) or '').lower()
            if live_sha != scored_sha:
                file_match = False
                lb = dict(lb, file_match=False, scored_delivery_path=None, scored_file_available=False)
        if has_lb_claim and file_match is False:
            scored_p = lb.get('scored_delivery_path')
            if scored_p:
                sp = Path(scored_p)
                if sp.is_file():
                    if self._is_kernels_only_competition() and sp.suffix.lower() == '.zip':
                        actual_sha = (_bundle_zip_sha256(scored_p) or '').lower()
                    else:
                        actual_sha = (self._cached_file_sha256(scored_p) or '').lower()
                    if not scored_sha or actual_sha == scored_sha:
                        return scored_p, None, lb
                elif sp.is_dir() and self._is_kernels_only_competition():
                    actual_sha = (_bundle_dir_sha256(scored_p) or '').lower()
                    if not scored_sha or actual_sha == scored_sha:
                        return scored_p, None, lb
            zip_member = lb.get('scored_zip_member')
            if zip_member and default_deliv and Path(default_deliv).is_file() and Path(default_deliv).suffix.lower() == '.zip':
                return default_deliv, zip_member, lb
            raise ValueError(
                f"Verified scored delivery file for {rec_id or tid} "
                f"({lb.get('scored_file') or 'unknown'} sha256={scored_sha[:12] or 'unknown'}) "
                f"is unavailable; refusing to lock mismatched default delivery ({lb.get('default_delivery_file')})"
            )
        if (not self._is_kernels_only_competition()
                and default_deliv and Path(default_deliv).is_file()
                and Path(default_deliv).suffix.lower() == '.zip'
                and scored_sha):
            outer_sha = (self._cached_file_sha256(default_deliv) or '').lower()
            if outer_sha != scored_sha:
                matched_member = self._cached_zip_find_member_by_sha256(default_deliv, scored_sha)
                if matched_member:
                    return default_deliv, matched_member, lb
        return default_deliv, None, lb

    def choose(self, tid, path, final=True, *, finish_status='completed', finish_reason=None):
        resolved_path = str(Path(path).resolve())
        saved = self.state.get('saved_selection')
        if isinstance(saved, dict) and saved.get('path') and resolved_path == str(Path(saved['path']).resolve()):
            saved_tid = saved['task_id']
            if tid == saved_tid or (isinstance(tid, str) and (tid.startswith(saved_tid + ':') or tid.startswith(saved_tid + '-'))):
                tid = saved.get('candidate_id') or saved_tid
                path = saved['source']
                resolved_path = str(Path(path).resolve())
        matches = []
        all_records = self._all_candidate_records()
        for record in all_records:
            cand = (record.get('return') or {}).get('candidate') or {}
            cand_paths = {str(Path(p).resolve()) for p in (cand.get('path'), cand.get('delivery_path'), cand.get('original_path')) if p}
            rec_id = record.get('id', '')
            archive_slug = rec_id.replace(':', '-') if ':' in rec_id else rec_id
            if resolved_path in cand_paths and tid in (record['task_id'], rec_id, archive_slug):
                matches.append((record['task_id'], rec_id or record['task_id'], record.get('source'), record['return']))
        matched_rec_id = None
        matched_source = None
        if matches:
            tid, matched_rec_id, matched_source, result = matches[-1]
            path = result['candidate']['path']
            resolved_path = str(Path(path).resolve())
        else:
            entry = self.state['tasks'].get(tid, {})
            result = entry.get('return', {})
            matched_rec_id = tid
        candidate = result.get('candidate')
        if result.get('status') not in ('completed', 'refuted') or not candidate or resolved_path != str(Path(candidate['path']).resolve()):
            available = [f"{r['task_id']} ({r['return']['candidate']['path']})"
                         for r in all_records
                         if r.get('return', {}).get('status') in ('completed', 'refuted') and (r['return'].get('candidate') or {}).get('path')]
            hint = '; available candidates: ' + ', '.join(available[:8]) if available else ''
            raise ValueError('Final selection must identify a completed or refuted returned candidate' + hint)
        delivery = result.get('delivery_validation', {})
        if self.config.get('delivery_validation') and delivery.get('valid') is not True:
            raise ValueError('Candidate has a development score but no qualified delivery: ' + delivery.get('reason', 'incomplete delivery'))
        if not final:
            if (saved and saved.get('task_id') == tid and saved.get('source') == str(path)):
                return
            target = self.root / 'checkpoints' / str(self.state['revision']) / Path(path).name
            if Path(path).is_dir():
                if target.exists():
                    shutil.rmtree(target)
                snapshot(path, target, allow_readonly_symlinks=self._allow_readonly_symlinks(),
                         forbidden_symlink_roots=self._forbidden_symlink_roots())
            else:
                freeze_file(path, target, run_root=self.root)
            self.state['saved_selection'] = {'task_id': tid, 'candidate_id': matched_rec_id, 'path': str(target), 'source': str(path),
                'evaluation': result['evaluation'], 'saved_epoch': time.time()}
            if self.config.get('delivery_validation'):
                self.state['saved_selection'].update(delivery_source=candidate['delivery_path'], delivery_validation=delivery)
            self.state['revision'] += 1
            self.save()
            return
        selected_path, zip_member_override, lb_info = self._resolve_final_delivery_for_selection(
            tid, matched_rec_id, matched_source, result, candidate, path
        )
        if self.state.get('selection'):
            if self.state['selection']['task_id'] != tid or self.state['selection']['source'] != str(path):
                raise ValueError('Final candidate is already locked')
            self.finish(finish_status, finish_reason)
            return
        # Freeze selected bytes before any final evaluator may read them.
        if zip_member_override and Path(selected_path).is_file() and Path(selected_path).suffix.lower() == '.zip':
            target = self.root / 'selected' / Path(zip_member_override).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            with zipfile.ZipFile(selected_path, 'r') as zf:
                target.write_bytes(zf.read(zip_member_override))
            target.chmod(0o400)
        elif Path(selected_path).is_dir():
            if self._is_competition():
                target = self.root / 'selected' / (Path(selected_path).name + '.zip')
                if target.exists():
                    target.unlink()
                _freeze_bundle_dir_to_zip(
                    selected_path,
                    target,
                    allow_readonly_symlinks=self._allow_readonly_symlinks(),
                    forbidden_symlink_roots=self._forbidden_symlink_roots(),
                )
                scored_sha = (lb_info.get('scored_sha256') or '').lower() if isinstance(lb_info, dict) else ''
                frozen_sha = (_bundle_zip_sha256(target) or '').lower()
                if scored_sha and frozen_sha and frozen_sha != scored_sha:
                    target.unlink(missing_ok=True)
                    raise ValueError(
                        f'Frozen Type C ZIP fingerprint ({frozen_sha[:12]}) does not match verified scored '
                        f'bundle fingerprint ({scored_sha[:12]})'
                    )
            else:
                target = self.root / 'selected' / Path(selected_path).name
                if target.exists():
                    shutil.rmtree(target)
                snapshot(selected_path, target, allow_readonly_symlinks=self._allow_readonly_symlinks(),
                         forbidden_symlink_roots=self._forbidden_symlink_roots())
        else:
            target = self.root / 'selected' / Path(selected_path).name
            freeze_file(selected_path, target, run_root=self.root)
        self.state['selection'] = {'task_id': tid, 'path': str(target), 'source': str(path),
                                   'locked_epoch': time.time(), 'evaluation': result['evaluation']}
        if matched_rec_id:
            self.state['selection']['candidate_id'] = matched_rec_id
        if self.config.get('delivery_validation'):
            self.state['selection'].update(delivery_source=selected_path, delivery_validation=delivery)
        if zip_member_override:
            self.state['selection']['scored_zip_member'] = zip_member_override
        if isinstance(lb_info, dict) and lb_info.get('scored_sha256'):
            self.state['selection']['scored_file'] = lb_info.get('scored_file')
            self.state['selection']['scored_sha256'] = lb_info.get('scored_sha256')
        self.finish(finish_status, finish_reason)

    def promote_saved_selection(self, *, allow_stopped=False, finish_status='completed', finish_reason=None):
        if self.state.get('selection') or self.state['status'] != 'running':
            return False
        if not allow_stopped and (self.stop_requested or (self.root / 'STOP').exists()):
            return False
        saved = self.state.get('saved_selection')
        if saved:
            try:
                self.choose(
                    saved.get('candidate_id') or saved['task_id'],
                    saved['source'],
                    final=True,
                    finish_status=finish_status,
                    finish_reason=finish_reason,
                )
                return True
            except (OSError, ValueError, KeyError, TypeError):
                if self.state.get('selection'):
                    raise
        # Closeout can arrive before the Director checkpoints a selection.
        # Keep its explicit choice first, then reuse the existing Host-qualified
        # queue (including T0); never let an unqualified score become delivery.
        if self.config.get('evaluation') and self.config.get('delivery_validation'):
            return self.choose_best(finish_status=finish_status, finish_reason=finish_reason)
        return False

    def choose_best(self, *, finish_status='completed', finish_reason=None):
        ranking = self.rank_candidates()
        eligible = ranking['eligible']
        if self.config.get('evaluation') or self.config.get('selection') or self.config['condition'] == 'I':
            self.state['selection_audit'] = {
                'metric': ranking['metric'],
                'eligible': [row['task_id'] for row in eligible],
                'lb_tie_break': ranking.get('lb_tie_break'),
                'eligible_ids': [row['id'] for row in eligible],
                'dual_ruler_public_scores': {row['task_id']: row['public_score'] for row in eligible if row['public_score'] is not None},
                'ranked_deliverables': [
                    {
                        'id': row['id'],
                        'task_id': row['task_id'],
                        'public_score': row['public_score'],
                        'dev_score': row['dev_score'],
                        'scored_file': row['scored_file'],
                        'scored_sha256': row['scored_sha256'][:16] if row['scored_sha256'] else None,
                        'default_delivery_file': row['default_delivery_file'],
                        'default_delivery_sha256': row['default_delivery_sha256'][:16] if row['default_delivery_sha256'] else None,
                        'file_match': row['file_match'],
                        'lb_source': row['lb_source'],
                    }
                    for row in eligible[:10]
                ],
                'incomplete_deliveries': ranking['incomplete'],
                'unscored': ranking['unscored'],
            }
        queue = list(eligible[:3])
        baseline = next((row for row in eligible if row.get('source') == 'host_qualified_startpoint'), None)
        if baseline and baseline not in queue:
            queue.append(baseline)
        audit = self.state.setdefault('selection_audit', {})
        audit.update(attempted=[], fallback_rejections=[])
        for row in queue:
            tid = row['task_id']
            rec_id = row['id']
            result = row['return']
            audit['attempted'].append(tid)
            try:
                self.choose(rec_id or tid, result['candidate']['path'], finish_status=finish_status, finish_reason=finish_reason)
                return True
            except (OSError, ValueError) as error:
                # Final/private evaluation is never a reason to try another
                # candidate. Only pre-lock delivery failures may fall through.
                if self.state.get('selection'):
                    raise
                audit['fallback_rejections'].append({'task_id': tid, 'candidate_id': rec_id, 'reason': str(error)})
                self.event('selection.delivery_unavailable', audit['fallback_rejections'][-1])
        return False

    def apply_decision(self, decision):
        if not isinstance(decision, dict) or not {'id', 'action', 'reason', 'evidence_refs', 'based_on_revision'} <= decision.keys():
            raise ValueError('Incomplete Director decision')
        if not isinstance(decision['id'], str) or not decision['id'] or not isinstance(decision['reason'], str) or not isinstance(decision['evidence_refs'], list):
            raise ValueError('Invalid Director decision metadata')
        prior = self.state['decisions'].get(decision['id'])
        if prior:
            if prior != decision:
                raise ValueError('Decision id already identifies different work')
            return
        if type(decision['based_on_revision']) is not int or decision['based_on_revision'] != self.state['revision']:
            raise ValueError('Stale Director decision: feedback revision changed')
        action = decision['action']
        directions=decision.get('directions')
        if directions is not None:
            if not isinstance(directions, list):
                raise ValueError('Direction inventory must be a list')
            if directions:
                if any(not isinstance(row, dict) or not {'id','hypothesis','expected_gain','estimated_cost','evidence_refs'} <= row.keys() for row in directions):
                    raise ValueError('Direction inventory needs its hypothesis, expected gain, cost and evidence')
                self.state.setdefault('direction_pool',[]).append({'decision_id':decision['id'],'directions':copy.deepcopy(directions)})
        if action == 'dispatch':
            tasks = decision.get('tasks')
            if not isinstance(tasks, list) or not tasks or any(not isinstance(t, dict) for t in tasks):
                raise ValueError('Dispatch requires a non-empty tasks list')
        elif action == 'stop':
            task_ids = decision.get('task_ids')
            if not isinstance(task_ids, list) or not task_ids or any(not isinstance(tid, str) or tid not in self.state['tasks'] for tid in task_ids):
                raise ValueError('Stop requires known task_ids')
        elif action in ('finish', 'checkpoint'):
            chosen = decision.get('candidate')
            if chosen is not None and (not isinstance(chosen, dict) or not isinstance(chosen.get('task_id'), str) or not isinstance(chosen.get('path'), str)):
                raise ValueError('Selected candidate requires task_id and path')
        if self.config['backend']=='native' and self.config['condition']=='D' and self.state['phase']=='research':
            if action=='dispatch' and not self.state.get('direction_pool') and not self._is_competition():
                raise ValueError('Record the opening direction inventory before dispatch; no particular method or count is prescribed')
            if action=='dispatch' and any(not t.get('line_id') for t in decision['tasks']):
                raise ValueError('Identify each hypothesis line with a stable line_id, including later handoffs')
            occupied=sum(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values())
            if action=='wait' and occupied<self.config['max_executors'] and not decision.get('idle_rationale'):
                raise ValueError('Explain why no worthwhile direction should occupy the available research slot')
        if self.state['phase'] == 'closeout':
            evaluating = any(e['status'] == 'evaluating' for e in self.state['tasks'].values())
            if action not in (('finish', 'stop', 'wait') if evaluating else ('finish', 'stop')):
                raise ValueError('Closeout requires finish or stopping existing work; no new research')
        research_explore_dispatch = False
        if (self._is_competition() and self.config['condition'] == 'D'
                and self.state['phase'] == 'research' and action == 'dispatch'):
            research_explore_dispatch = self._validate_dual_island_dispatch(decision)
        validated_research_reqs = self._validate_research_requests(decision)
        self.plugins.dispatch_hook('on_validate_decision', self, decision)
        admission_revision = self.state['revision']
        admission_budget = self.budget_context()
        self._record_director_notes_delta(decision)
        if action == 'dispatch':
            dec_dr_ids = re.findall(r'\bdr-\d{8}-\d{6}-[a-f0-9]+\b', ' '.join(str(x) for x in (decision.get('evidence_refs') or [])))
            for task in decision['tasks']:
                self.dispatch(task)
                if task['id'] in self.state['tasks']:
                    if research_explore_dispatch:
                        self.state['tasks'][task['id']]['research_explore'] = True
                    task_dr_ids = re.findall(
                        r'\bdr-\d{8}-\d{6}-[a-f0-9]+\b',
                        f"{task.get('question', '')} {task.get('hypothesis', '')}",
                    )
                    linked_ids = list(dict.fromkeys([*task_dr_ids, *dec_dr_ids]))
                    if linked_ids:
                        self.state['tasks'][task['id']]['research_refs'] = linked_ids[:3]
        elif action == 'stop':
            for tid in decision['task_ids']:
                entry = self.state['tasks'][tid]
                if entry['status'] == 'evaluating':
                    entry['stop_requested'] = True
                    operation = entry['evaluation']
                    stop_owned(operation, self.processes.get(operation['owner']))
                    self.collect_evaluation(tid, entry)
                elif entry['status'] == 'running':
                    stop_owned(entry, self.processes.get(entry.get('owner')))
                    self.collect_return(tid, entry, 'Director stopped this line')
                elif entry['status'] == 'pending':
                    entry['stop_requested']=True
                    self.finish_return(tid,entry,failure(tid,'Director stopped this line'))
        elif action in ('finish', 'checkpoint'):
            chosen = decision.get('candidate')
            if chosen:
                final = action == 'finish' and not (
                    self.config.get('research_stop_policy') == 'fixed-deadline' and
                    self.state['phase'] == 'research' and time.time() < self.research_deadline())
                before=self.state['revision']
                self.choose(chosen['task_id'], chosen['path'], final=final)
                if (not final and self.state['revision']==before and
                        not any(e['status'] in ('pending','running','evaluating') for e in self.state['tasks'].values()) and
                        not decision.get('idle_rationale')):
                    raise ValueError('Candidate already saved; dispatch further work or wait with an explicit idle_rationale instead of repeating finish')
            else:
                if (self.config.get('research_stop_policy')=='fixed-deadline' and
                        self.state['phase']=='research' and time.time()<self.research_deadline()):
                    raise ValueError('The fixed research window remains open; preserve a candidate or explain idle capacity rather than ending without one')
                self.finish('failed', 'Director finished without a valid candidate')
        elif action != 'wait':
            raise ValueError('Unknown Director action')
        self.plugins.dispatch_hook('on_apply_decision', self, decision)
        if validated_research_reqs:
            self._queue_async_research(validated_research_reqs, decision['id'])
        self.state['decisions'][decision['id']] = decision
        self.save()
        self.event('decision', {'decision': decision, 'admission_revision': admission_revision,
                               'admission_budget': admission_budget})

    def finish(self, status, reason=None):
        self.state.update(status=status, reason=reason)
        self.save()
        value = {'engine_protocol_version': 1, 'status': status, 'backend': self.config['backend'],
                 'real_minimal_loop_verified': False, 'selection': self.state.get('selection'),
                 'cost_path': str(self.root / 'COST.json')}
        value['research_process']={'directions':self.state.get('direction_pool',[]),
            'capacity':self.state.get('research_capacity',{}),
            'lines':[{'line_id':e['task'].get('line_id',tid),'task_id':tid,'status':e['status'],
                      'hypothesis':e['task']['hypothesis'],'return_path':str(self.root/'tasks'/tid/'RETURN.json')}
                     for tid,e in self.state['tasks'].items()]}
        if self.state.get('selection'):
            sel_path = Path(self.state['selection']['path'])
            value['candidate'] = {
                'type': 'directory' if sel_path.is_dir() else 'file',
                'path': str(sel_path.relative_to(self.root)),
                'validation': self.state['selection']['evaluation'],
            }
            value['platform_delivery_verified'] = False
            evaluation = self.state['selection']['evaluation']
            receipt_path = evaluation.get('config', {}).get('receipt')
            manifest = self.root / 'inputs/STARTPOINT.json'
            if receipt_path and manifest.exists():
                gains = subprocess.run(
                    host_cli_command(
                        self.config['native']['host_source'],
                        'candidate-gains',
                        '--receipt', str(receipt_path),
                        '--manifest', str(manifest),
                        host_python=_host_python(self.config),
                    ),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                value['gains'] = json.loads(gains.stdout)
        if reason:
            value['error'] = {'code': reason}
        value.update(outcome_tags(value,controller_reason=reason))
        value['tag_source']='SYSTEM_PROBE'
        if reason!='User stop requested':
            value.update(outcome_group='CONTROL',reason_code='CTRL_RUN_'+status.upper(),usable_for_u=False)
        value['outcome_scope']='Run termination only; U trace eligibility is recorded per task return.'
        zoo_export_dir = self.config.get('zoo_export_path')
        if zoo_export_dir:
            try:
                from rsi_agent.model_zoo import export_run_to_zoo
                sel_cfg = self.config.get('selection') or {}
                value['zoo_export'] = export_run_to_zoo(
                    self.root, zoo_export_dir,
                    metric_mode=sel_cfg.get('mode'),
                    metric_name=sel_cfg.get('metric'),
                    require_delivery=bool(self.config.get('delivery_validation')),
                )
            except Exception as error:
                value['zoo_export'] = {'status': 'failed', 'error': str(error)[:240]}
        comp_repo_dir = self.config.get('competition_repo_path')
        if comp_repo_dir:
            try:
                from rsi_agent.comp_repo import export_run_to_repo
                value['competition_repo_commits'] = export_run_to_repo(
                    self.root, comp_repo_dir, zoo_dir=zoo_export_dir,
                )
            except Exception as error:
                value['competition_repo_commits'] = {'status': 'failed', 'error': str(error)[:240]}
        write_json(self.root / 'RESULT.json', value)

    def evaluate_final_once(self):
        settings=self.config.get('final_evaluation')
        if not settings or self.state['status']!='completed' or not self.state.get('selection'):return
        folder=Path(settings['evidence']);folder.mkdir(parents=True,exist_ok=True)
        request={'candidate':self.state['selection']['path'],'workspace':str(self.root),
            'evidence':str(folder),'scope':'final','evaluation':settings['evaluation'],
            'deadline_epoch':self.config['budget']['deadline_epoch']}
        write_json(folder/'REQUEST.json',request)
        native=self.config['native'];source=Path(native['host_source'])
        command=[native.get('host_python',sys.executable),'-B',str(source/'rsi-host'),
                 'evaluate-candidate','--request',str(folder/'REQUEST.json')]
        outcome={'scope':'final','feedback_to_researcher':False}
        try:
            remaining=self.config['budget']['deadline_epoch']-time.time()
            if remaining<=0:raise TimeoutError('Original final-evaluation window exhausted')
            with (folder/'helper.log').open('a') as log:
                process=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
                try:code=process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    if not terminate_host_tree(source, process.pid, host_python=native.get('host_python')):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3);raise
            receipt=folder/'RECEIPT.json'
            if code or not receipt.is_file():raise ValueError('Host final scorer failed; preserve its original evidence')
            outcome.update(status='evaluated',receipt=str(receipt))
        except (OSError,ValueError,TimeoutError,subprocess.TimeoutExpired) as error:
            outcome.update(status='failed',reason=str(error),evidence=str(folder))
        result=read_json(self.root/'RESULT.json');result['final_evaluation']=outcome
        write_json(self.root/'RESULT.json',result)

    def check_implementation(self):
        for name in ['director.py','director_native.py','director_budget.py','director_outcomes.py','mcp_binding.py','model_zoo.py','comp_repo.py']+(['task_api.py'] if self.config.get('solution_api') else []):
            if (self.root / 'implementation' / name).read_bytes() != (HERE / name).read_bytes():
                raise ValueError('Implementation changed since startup; preserve this run and use a new batch')
        plugin_snap = self.root / 'implementation' / 'PLUGIN_SNAPSHOT.json'
        if plugin_snap.is_file():
            recorded = read_json(plugin_snap)
            if recorded.get('plugins') != self.plugins.names():
                raise ValueError('Active plugins changed since startup; preserve this run and use a new batch')
            for src_str, digest in (recorded.get('files') or {}).items():
                src_path = Path(src_str)
                if not src_path.is_file() or __import__('hashlib').sha256(src_path.read_bytes()).hexdigest() != digest:
                    raise ValueError('Plugin implementation changed since startup; preserve this run and use a new batch')
        if self.config['backend'] == 'native' or self.config.get('evaluation'):
            implementation = self.root / 'implementation'
            if not (implementation / 'HOST_IMPLEMENTATION.json').is_file():
                raise ValueError('Host implementation snapshot missing since startup')
            verify = subprocess.run(
                host_cli_command(
                    self.config['native']['host_source'],
                    'implementation-snapshot',
                    '--verify', str(implementation),
                    host_python=_host_python(self.config),
                ),
                capture_output=True,
                text=True,
            )
            if verify.returncode:
                raise ValueError('Host implementation changed since startup')

    def recover(self):
        self.check_implementation()
        if self.state['status'] != 'running':
            return
        for tid, entry in self.state['tasks'].items():
            if entry['status'] == 'evaluating':
                operation = entry['evaluation']
                own = self.processes.get(operation['owner'])
                if own and own.poll() is None:
                    continue
                if process_identity(operation['pid']) == operation['process_identity']:
                    raise ValueError('Original candidate evaluation is still alive')
                self.collect_evaluation(tid, entry)
            if entry['status'] == 'running':
                if process_identity(entry.get('pid', -1)) == entry.get('process_identity') and entry.get('process_identity'):
                    raise ValueError('Original owned process is still alive; stop it before resuming')
                has_exit = Path(entry['output']).exists() or bool(entry.get('evidence') and (Path(entry['evidence']) / 'EXIT.json').exists())
                self.collect_return(tid, entry, None if has_exit else 'Interrupted; explicit redispatch needs a new task id')
        director = self.state.get('director')
        if director and director.get('status') == 'starting':
            director['status'] = 'interrupted'
            director['reason'] = 'Controller recovery: director interrupted before process launch'
            self.state['director_session'] = None
            self.state['last_director_revision'] = -1
            self.save()
        elif director and director.get('status') == 'running':
            if process_identity(director.get('pid', -1)) == director.get('process_identity') and director.get('process_identity'):
                raise ValueError('Original Director process is still alive')
            exit_path = Path(director['evidence']) / 'EXIT.json' if director.get('evidence') else None
            exit_failed = exit_path is not None and exit_path.exists() and read_json(exit_path).get('exit_code') != 0
            if (exit_failed and native_recovery_reason(director['evidence']) == 'provider_transport'
                    and self.queue_director_transport(director)):
                return
            if not exit_failed and Path(director['output']).exists():
                try:
                    self.apply_decision(read_json(director['output']))
                except ValueError as error:
                    self.reject_decision(str(error))
                director['status'] = 'completed'
            else:
                director['status'] = 'interrupted'
                director['reason'] = 'Controller recovery: preserve partial native records'
                self.state['director_session'] = None
                self.state['last_director_revision'] = -1
            self.save()

    def reject_decision(self, reason):
        self.state['last_rejection'] = {'reason': reason, 'revision': self.state['revision'], 'phase': self.state['phase'], 'epoch': time.time()}
        self.event('decision.rejected', self.state['last_rejection'])
        self.state['last_director_revision'] = -1
        self.save()

    def interrupt_director(self, reason):
        entry = self.state.get('director')
        if not entry or entry.get('status') not in ('running', 'pending'):
            return
        if entry['status'] == 'running':
            process = self.processes.get(entry['owner'])
            stop_owned(entry, process)
            if process:
                process.wait(timeout=3)
        entry.pop('transport_retry_at', None)
        entry.update(status='superseded', reason=reason, ended_epoch=time.time())
        self.state['director_session'] = None
        self.event('director.superseded', {'owner': entry['owner'], 'reason': reason,
            'old_revision': entry['feedback_revision'], 'current_revision': self.state['revision']})
        self.state['last_director_revision'] = -1
        self.save()

    def enter_closeout(self):
        if self.state['phase'] == 'closeout':
            return
        self.state['phase'] = 'closeout'
        self.state['revision'] += 1
        self.interrupt_director('closeout_reserve')
        for tid, entry in self.state['tasks'].items():
            if entry['status'] == 'running':
                stop_owned(entry, self.processes.get(entry['owner']))
                self.collect_return(tid, entry, 'research_window_closed')
            elif entry['status'] == 'pending':
                entry.pop('transport_retry_at', None)
                if entry.get('resume_pending') and entry.get('return'):
                    prior = entry['return']
                    entry.pop('resume_pending', None)
                    entry.update(status=prior['status'] if prior.get('status') in TERMINAL else 'budget_exhausted',
                                 closeout_stopped=True)
                else:
                    result = failure(tid, 'Research window closed before launch', 'budget_exhausted')
                    entry.update(status=result['status'], **{'return': result})
                    write_json(self.root / 'tasks' / tid / 'RETURN.json', result)
                self.state['revision'] += 1
        non_evaluating = [e['workspace'] for e in self.state['tasks'].values() if e['status'] != 'evaluating']
        if non_evaluating:
            self.close_gpu_jobs('GPU_RESEARCH_CLOSEOUT.json', workspaces=non_evaluating)
        self.event('closeout', {'budget': self.budget_context()})
        self.state['last_director_revision'] = -1
        self.save()

    def close_gpu_jobs(self, name, workspaces=None):
        if self.config['backend']!='native' or not self.config['budget'].get('gpu_seconds'):
            return
        whole_group=workspaces is None
        workspaces=list(workspaces or [e['workspace'] for e in self.state['tasks'].values()])
        owners={tid for tid,e in self.state['tasks'].items() if e['workspace'] in workspaces}
        ledger=self.root/'control/GPU_BUDGET.json'
        if ledger.exists():
            # Replay/qualification workspaces also charge the originating owner.
            workspaces += [r['workspace'] for r in read_json(ledger).get('jobs',{}).values()
                           if r.get('reserved_seconds',0)>0 and (whole_group or r.get('owner') in owners)]
        workspaces=list(dict.fromkeys(w for w in workspaces if Path(w).exists()))
        if not workspaces:return
        output=self.root/'control'/name
        python=self.config['native'].get('host_python') or self.config['native'].get('python') or sys.executable
        argv=[python,str(Path(self.config['native']['host_source'])/'rsi-host'),
              'close-gpu-jobs','--output',str(output)]
        for workspace in workspaces:argv.extend(['--workspace',workspace])
        environment=self.config.get('mcp',{}).get('host_environment_file')
        if environment:argv.extend(['--environment-file',environment])
        try:
            result=subprocess.run(argv,capture_output=True,text=True,timeout=90)
            if result.returncode!=0 and not output.exists():
                write_json(output,{'status':'unknown','exit_code':result.returncode,
                    'stderr':(result.stderr or '')[-300:],
                    'reason':'Owned GPU reservations are retained until their terminal state is observed'})
            self.event('gpu.closeout',{'receipt':str(output),'exit_code':result.returncode})
            receipt=read_json(output) if output.exists() else {}
            return {'receipt':str(output),'exit_code':result.returncode,
                    'status':receipt.get('status'),'unknown_jobs':receipt.get('unknown_jobs')}
        except (OSError,subprocess.TimeoutExpired) as error:
            write_json(output,{'status':'unknown','error_type':type(error).__name__,
                'reason':'Owned GPU reservations are retained until their terminal state is observed'})
            return {'receipt':str(output),'status':'unknown','error_type':type(error).__name__}

    def independent_closeout(self):
        self.state['phase']='closeout'
        self.state['revision']+=1
        handoff_workspaces=[]
        for tid,entry in self.state['tasks'].items():
            if entry['status']=='evaluating':
                operation=entry['evaluation']
                stop_owned(operation,self.processes.get(operation['owner']))
                self.collect_evaluation(tid,entry)
            if entry['status']=='running':
                stop_owned(entry,self.processes.get(entry.get('owner')))
            prior_return=entry.get('return') or {}
            eligible=(tid not in self.budget.denied_owners and not entry.get('stop_requested') and
                (entry['status'] in ('running','pending') or entry.get('resume_pending') or
                 (entry['status']=='budget_exhausted' and prior_return.get('reason') in ('allocation_deadline','research_window_closed')) or
                 bool(prior_return.get('host_evaluation_error'))))
            if not eligible:
                if entry['status']=='running':
                    self.collect_return(tid,entry,'research_window_closed')
                continue
            handoff_workspaces.append(entry['workspace'])
            actual=native_session(entry['evidence']) if entry.get('evidence') else None
            if actual:
                entry.update(session=actual,resume=True)
            output=Path(entry.get('output',Path(entry['workspace'])/'RETURN.json'))
            if output.exists() and entry.get('evidence'):
                shutil.copyfile(output,Path(entry['evidence'])/'RETURN.research-end.json')
                output.unlink()
            entry.pop('transport_retry_at', None)
            entry.pop('transport_retry_delay', None)
            entry.update(status='pending',delivery_only=True,resume_pending=True,
                phase='closeout',
                research_deadline_epoch=entry.get('deadline_epoch'),
                deadline_epoch=self.config['budget']['deadline_epoch'])
        if handoff_workspaces:
            self.close_gpu_jobs('GPU_RESEARCH_CLOSEOUT.json',workspaces=handoff_workspaces)
        self.event('closeout',{'scope':'independent final handoff','original_deadline':self.config['budget']['deadline_epoch']})
        self.save()

    def run(self):
        self.recover()
        if self.state['status'] != 'running':
            if not (self.root / 'RESULT.json').exists():
                self.finish(self.state['status'], self.state.get('reason'))
            if self.config.get('final_evaluation') and 'final_evaluation' not in read_json(self.root/'RESULT.json'):
                self.evaluate_final_once()
            return
        if self.config['backend'] == 'native':
            key = os.environ.get('KAGGLE_AUTO_API_KEY')
            all_models = [self.config.get('model'), self.config.get('director_model'),
                          *(self.config.get('executor_tiers') or {}).values()]
            all_models = [m for m in all_models if isinstance(m, dict)]
            needs_gateway = any(
                (m.get('auth_mode') or self.config.get('native', {}).get('codex_auth_mode') or 'gateway') != 'chatgpt'
                or bool(m.get('fallback_model'))
                for m in all_models
            ) or bool(self.config.get('solution_api'))
            if not key:
                if needs_gateway:
                    raise ValueError('Set KAGGLE_AUTO_API_KEY for the task-owned gateway')
                key = 'codex-subscription-only'
            self.gateway_port = self.budget.start(key)
        try:
            if self.config['condition'] in ('S', 'I') and not self.state['tasks']:
                for task in self.config['independent_tasks']:
                    self.dispatch(task)
            while self.state['status'] == 'running':
                if self.stop_requested or (self.root / 'STOP').exists() or time.time() >= self.config['budget']['deadline_epoch']:
                    expired = time.time() >= self.config['budget']['deadline_epoch']
                    stop_flag = self.stop_requested or (self.root / 'STOP').exists()
                    if not stop_flag and expired and self.promote_saved_selection():
                        self.event('selection.promoted_from_saved', {'reason': 'original_deadline', 'task_id': self.state['selection']['task_id']})
                        break
                    stop_reason = 'Interrupted' if self.stop_requested else 'User stop requested'
                    if stop_flag and self.promote_saved_selection(allow_stopped=True, finish_status='stopped', finish_reason=stop_reason):
                        self.event('selection.promoted_from_saved', {'reason': stop_reason, 'task_id': self.state['selection']['task_id'], 'status': 'stopped'})
                        break
                    self.finish('budget_exhausted' if expired else 'failed',
                                'Original deadline reached' if expired else stop_reason)
                    break
                for tid, entry in self.state['tasks'].items():
                    if entry['status'] == 'evaluating':
                        operation = entry['evaluation']
                        process = self.processes.get(operation['owner'])
                        if process and process.poll() is not None:
                            self.collect_evaluation(tid, entry)
                        elif time.time() >= operation.get('deadline_epoch', entry['deadline_epoch']):
                            stop_owned(operation, process)
                            self.collect_evaluation(tid, entry)
                        continue
                    if entry['status'] != 'running':
                        continue
                    process = self.processes.get(entry['owner'])
                    done = process and process.poll() is not None
                    now_ep = time.time()
                    expired = now_ep >= entry['deadline_epoch']
                    exhausted = entry['owner'] in self.budget.denied_owners
                    wrap_up_due = (
                        not done
                        and not expired
                        and not exhausted
                        and not entry.get('delivery_only')
                        and not entry.get('stop_requested')
                        and self.state['phase'] == 'research'
                        and entry.get('research_cutoff_epoch') is not None
                        and now_ep >= float(entry['research_cutoff_epoch'])
                        and now_ep < float(entry['deadline_epoch']) - 5.0
                    )
                    if wrap_up_due:
                        self._enter_task_wrap_up(tid, entry, process)
                        continue
                    if done or expired or (exhausted and self.budget.denied_reasons.get(entry['owner']) != 'closeout_reserved'):
                        if expired or exhausted:
                            stop_owned(entry, process)
                        elif process:
                            stop_owned(entry, process)  # Reap any remaining descendants of a failed helper.
                        self.collect_return(tid, entry, None if done else 'allocation_deadline' if expired else 'model_allocation_exhausted')
                if (self.config['condition'] in ('S','I') and self.state['phase']=='research' and
                        time.time()>=self.research_deadline()):
                    if not any(e['status'] == 'evaluating' for e in self.state['tasks'].values()):
                        if self.choose_best():break
                        if time.time()<self.config['budget']['deadline_epoch']:
                            self.independent_closeout()
                if self.config['condition'] == 'D':
                    director_now = self.state.get('director')
                    director_active = bool(director_now and director_now.get('status') in ('running', 'pending'))
                    if self.state['phase'] == 'research' and self.state.get('deferred_director_wake') and not director_active:
                        coalesce_s = float(self.config.get(
                            'director_checkpoint_coalesce_seconds',
                            1500 if self.config['backend'] == 'native' else 0,
                        ) or 0)
                        occupied_now = sum(e['status'] in ('pending', 'running', 'evaluating') for e in self.state['tasks'].values())
                        last_dir_done = self.state.get('last_director_completed_epoch') or self.config['started_epoch']
                        if occupied_now < self.config['max_executors'] or (time.time() - last_dir_done) >= coalesce_s:
                            self.state['deferred_director_wake'] = False
                            self.state['revision'] += 1
                            self.save()
                    if self.state['phase'] == 'research':
                        self._check_early_stop()
                    if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                        self.enter_closeout()
                    director = self.state.get('director')
                    if director and director.get('status') in ('running', 'pending'):
                        waiting_retry = director['status'] == 'pending'
                        process = self.processes.get(director['owner'])
                        done = not waiting_retry and process and process.poll() is not None
                        if not done and (director['feedback_revision'] != self.state['revision'] or director['phase'] != self.state['phase']):
                            self.interrupt_director('new_return_or_phase')
                        elif director['owner'] in self.budget.denied_owners or (waiting_retry and
                                (self.budget.exhausted() or time.time() >= director['deadline_epoch'])):
                            if (self.state['phase'] == 'closeout' or time.time() >= self.research_deadline()) and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'closeout_budget_exhausted', 'task_id': self.state['selection']['task_id']})
                                break
                            self.finish('budget_exhausted', 'Whole-system model budget exhausted during Director turn')
                            break
                        elif waiting_retry:
                            if time.time() >= director['transport_retry_at']:
                                self.resume_director(director, 'provider_transport')
                        elif not done and (loop_hit := self._director_compaction_loop_check(director)) is not None:
                            rev_key = str(self.state['revision'])
                            retries_map = self.state.setdefault('director_compaction_retries', {})
                            retries = int(retries_map.get(rev_key, 0))
                            max_retries = int(self.config.get('director_compaction_max_retries', 1))
                            self.event('director.compaction_loop_aborted', {
                                **(loop_hit or {}),
                                'owner': director['owner'],
                                'resume': bool(director.get('resume')),
                                'retry': retries,
                                'max_retries': max_retries,
                            })
                            if retries < max_retries and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                retries_map[rev_key] = retries + 1
                                self.interrupt_director('compaction_loop')
                                continue
                            stop_owned(director, process)
                            if process:
                                process.wait(timeout=3)
                            self.state['director_session'] = None
                            if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'compaction_loop_exhausted', 'task_id': self.state['selection']['task_id']})
                                break
                            fail_reason = f"Director compaction loop persisted after fresh-session retry ({(loop_hit or {}).get('new_compacts')} compactions)"
                            if self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=fail_reason):
                                self.event('selection.promoted_from_saved', {'reason': 'compaction_loop_exhausted', 'task_id': self.state['selection']['task_id'], 'status': 'failed'})
                                break
                            self.finish('failed', fail_reason)
                            break
                        elif not done and self.director_review_due(director):
                            self.review_idle_director(director)
                            continue
                        elif done:
                            director['status'] = 'completed'
                            try:
                                exit_path = Path(director['evidence']) / 'EXIT.json'
                                if not exit_path.is_file():
                                    raise RuntimeError('Director helper ended before Host exit receipt; inspect ' +
                                                       str(Path(director['evidence']) / 'helper.log'))
                                self._record_subscription_usage(director['owner'], director['evidence'])
                                if read_json(exit_path).get('exit_code') != 0:
                                    self.state['director_session'] = None
                                    if director.get('resume'):
                                        actual_fail_sess = _live_codex_session_id(director['evidence'], director.get('session'))
                                        fail_tele = self._collect_director_session_telemetry(director, actual_fail_sess)
                                        if (fail_tele['compacted_in_turn'] or _is_codex_compaction_error(director['evidence'])) and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                            rev_key = str(self.state['revision'])
                                            retries_map = self.state.setdefault('director_compaction_retries', {})
                                            retries = int(retries_map.get(rev_key, 0))
                                            max_retries = int(self.config.get('director_compaction_max_retries', 1))
                                            if retries < max_retries:
                                                retries_map[rev_key] = retries + 1
                                                self.event('director.compaction_failure_retry', {
                                                    'owner': director['owner'],
                                                    'session': actual_fail_sess,
                                                    'new_compacts': fail_tele['new_compacts'],
                                                    'remote_compact_error': _is_codex_compaction_error(director['evidence']),
                                                    'retry': retries,
                                                })
                                                director['status'] = 'failed'
                                                self.state['last_director_revision'] = -1
                                                self.save()
                                                continue
                                    interruption=(native_recovery_reason(director['evidence'])
                                                  if self.plugins.has('transport_recovery') else None)
                                    if interruption == 'subscription_quota':
                                        has_fallback = self._handle_subscription_quota('director', director)
                                        if has_fallback and not self.budget.exhausted() and time.time() < director['deadline_epoch']:
                                            if director.get('resume'):
                                                # Cannot replay a delta_update prompt onto a brand-new gateway session;
                                                # re-enter start_director() for a full-context turn on fallback_model.
                                                director['status'] = 'failed'
                                                self.state['last_director_revision'] = -1
                                                self.save()
                                                continue
                                            director.update(session=str(uuid.uuid4()), resume=False)
                                            self.resume_director(director, 'subscription_quota')
                                            continue
                                    if interruption == 'provider_transport' and self.queue_director_transport(director):
                                        continue
                                    session = (native_retry_session(director, interruption)
                                               if interruption != 'provider_transport' and not self.budget.exhausted() else None)
                                    if session:
                                        director.update(session=session,resume=True)
                                        self.resume_director(director, interruption)
                                        continue
                                    raise RuntimeError('Director native execution failed; any raw output is retained')
                                decision = read_json(director['output'])
                                archive_out = director.get('archive_output')
                                if archive_out and str(Path(archive_out).resolve()) != str(Path(director['output']).resolve()):
                                    Path(archive_out).parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copyfile(director['output'], archive_out)
                                self.state['last_director_completed_epoch'] = time.time()
                                meta = director.get('_snapshot_meta') or {}
                                actual_sess = _live_codex_session_id(director['evidence'], director.get('session'))
                                if self._director_session_reuse_enabled() and actual_sess:
                                    prev_turns = int((self.state.get('director_session') or {}).get('turns', 0)) if director.get('resume') else 0
                                    tele = self._collect_director_session_telemetry(director, actual_sess)
                                    self.state['director_session'] = {
                                        'session': actual_sess,
                                        'turns': prev_turns + 1,
                                        'last_revision': director['feedback_revision'],
                                        'seen_candidate_ids': meta.get('seen_candidate_ids', []),
                                        'seen_research_ids': meta.get('seen_research_ids', []),
                                        'task_sigs': meta.get('task_sigs', {}),
                                        'research_count': meta.get('research_count', 0),
                                        'model': meta.get('model'),
                                        'auth_mode': meta.get('auth_mode'),
                                        'workspace': meta.get('workspace'),
                                        'last_input_tokens': tele['last_input_tokens'],
                                        'max_input_tokens': tele['max_input_tokens'],
                                        'model_context_window': tele['model_context_window'],
                                        'compaction_count': tele['compaction_count'],
                                        'compacted_in_turn': tele['compacted_in_turn'],
                                    }
                                    self.event('director.session_metrics', {
                                        'owner': director['owner'],
                                        'session': actual_sess,
                                        'resume': bool(director.get('resume')),
                                        'turns': prev_turns + 1,
                                        'last_input_tokens': tele['last_input_tokens'],
                                        'max_input_tokens': tele['max_input_tokens'],
                                        'model_context_window': tele['model_context_window'],
                                        'compaction_count': tele['compaction_count'],
                                        'compacted_in_turn': tele['compacted_in_turn'],
                                    })
                                # A limit may have been reached during this model response.
                                if (self.budget.closeout_active() or (self.config.get('research_stop_policy') == 'fixed-deadline' and time.time() >= self.research_deadline())) and self.state['phase'] != 'closeout':
                                    self.enter_closeout()
                                self.apply_decision(decision)
                            except ValueError as error:
                                self.reject_decision(str(error))
                            except (OSError, RuntimeError, KeyError, TypeError) as error:
                                self.state['director_session'] = None
                                if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                    self.event('selection.promoted_from_saved', {'reason': str(error), 'task_id': self.state['selection']['task_id']})
                                elif self.promote_saved_selection(allow_stopped=True, finish_status='failed', finish_reason=str(error)):
                                    self.event('selection.promoted_from_saved', {'reason': str(error), 'task_id': self.state['selection']['task_id'], 'status': 'failed'})
                                else:
                                    self.finish('failed', str(error))
                    active = (
                        any(e['status'] in ('running', 'pending', 'evaluating') for e in self.state['tasks'].values())
                        or any(isinstance(j, dict) and j.get('status') == 'running'
                               for j in (self.state.get('async_research_jobs') or {}).values())
                    )
                    director = self.state.get('director')
                    if self.state['status'] == 'running' and (not director or director.get('status') not in ('running', 'pending')):
                        waiting_for_closeout = (
                            self.state['phase'] == 'research' and
                            self.config.get('research_stop_policy') == 'fixed-deadline' and
                            time.time() < self.research_deadline() and
                            any(d.get('based_on_revision') == self.state['revision'] and
                                (d.get('action') == 'wait' or d.get('action') in ('finish','checkpoint') and d.get('idle_rationale'))
                                for d in self.state['decisions'].values()))
                        if self.state['phase'] == 'closeout' and any(e['status'] == 'evaluating' for e in self.state['tasks'].values()):
                            pass
                        elif self.state['revision'] != self.state['last_director_revision']:
                            self.start_director()
                        elif not active and not waiting_for_closeout:
                            if self.state['phase'] == 'closeout' and self.promote_saved_selection():
                                self.event('selection.promoted_from_saved', {'reason': 'closeout_idle', 'task_id': self.state['selection']['task_id']})
                            else:
                                self.finish('failed', 'Director left no active work or final candidate')
                elif self.state['tasks'] and all(e['status'] in TERMINAL for e in self.state['tasks'].values()):
                    if not self.choose_best():
                        self.finish('failed', 'No completed candidate under preregistered selection rule')
                if self.state['status'] == 'running' and (self.state['phase']=='research' or self.config['condition'] in ('S','I')):
                    self.start_pending()
                if self.state['status'] == 'running':
                    self.poll_async_research()
                    self.plugins.dispatch_hook('on_tick', self)
                self.publish_live()
                time.sleep(.05)
        except Exception as error:
            self.event('controller.failed', {'error_type': type(error).__name__, 'reason': str(error),
                'traceback': traceback.format_exc()})
            self.finish('failed', type(error).__name__ + ': ' + str(error))
        finally:
            self.plugins.dispatch_hook('on_shutdown', self)
            for tid, entry in self.state['tasks'].items():
                if entry['status'] == 'evaluating':
                    operation = entry['evaluation']
                    stop_owned(operation, self.processes.get(operation['owner']))
                    self.collect_evaluation(tid, entry)
                if entry['status'] == 'pending' and 'transport_retry_at' in entry:
                    expired = self.state['status'] == 'budget_exhausted'
                    self.finish_return(tid, entry, failure(tid, self.state.get('reason') or 'Controller closed the run',
                                                         'budget_exhausted' if expired else 'stopped'))
            director = self.state.get('director')
            if director and director.get('status') == 'pending':
                director.pop('transport_retry_at', None)
                director.update(status='stopped', reason=self.state.get('reason') or 'Controller closed the run',
                                ended_epoch=time.time())
            for jid, proc in list(self.async_research_processes.items()):
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.async_research_processes.pop(jid, None)
            for entry in [*self.state['tasks'].values(), self.state.get('director')]:
                if entry and entry.get('status') == 'running':
                    stop_owned(entry, self.processes.get(entry.get('owner')))
                    if entry.get('owner') in self.state['tasks']:
                        self.collect_return(entry['owner'], entry, 'original_deadline' if self.state['status'] == 'budget_exhausted' else 'Controller closed the run')
                    else:
                        entry.update(status='stopped', reason=self.state.get('reason') or 'Controller closed the run', ended_epoch=time.time())
            for process in self.processes.values():
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            try:
                self.evaluate_final_once()
            finally:
                self.close_gpu_jobs('GPU_SHUTDOWN.json')
                self.budget.close()
                self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.status:
        print(json.dumps(read_json(root / 'STATE.json'), ensure_ascii=False))
        return 0
    if args.stop:
        if not (root / 'CONFIG.json').exists():
            raise ValueError('No task-owned run exists here')
        write_json(root / 'STOP', {'requested_epoch': time.time()})
        state = read_json(root / 'STATE.json')
        for entry in [*state['tasks'].values(), state.get('director')]:
            if entry and entry.get('status') == 'running':
                stop_owned(entry)
            elif entry and entry.get('status') == 'evaluating' and entry.get('evaluation'):
                stop_owned(entry['evaluation'])
        return 0
    config = read_json(args.config) if args.config else None
    with locked(root):
        controller = Controller(root, config, args.resume)
        def stop(*_):
            controller.stop_requested = True
        previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            controller.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return 0 if controller.state['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
