"""Validate MID artifacts and stage offline Kaggle delivery bundles."""

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from rsi_ml.io import load, save


EXCLUDED_BUNDLE_NAMES = {
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
    'MID.json', 'MID_FEEDBACK.json',
}


KAGGLE_SLUG_RE = re.compile(r'[^a-z0-9-]+')


_DEFAULT_MAX_KERNEL_SOURCE_BYTES = 950_000


def _slugify(value, max_len=36):
    cleaned = KAGGLE_SLUG_RE.sub('-', str(value or '').lower()).strip('-')
    return (cleaned[:max_len].strip('-') or 'item')


def _unique_slug(value, max_len=40):
    """Build a bounded collision-free slug preserving full candidate identity via SHA-256 suffix."""
    text = str(value or '')
    cleaned = KAGGLE_SLUG_RE.sub('-', text.lower()).strip('-')
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]
    head_len = max(1, max_len - len(digest) - 1)
    head = (cleaned[:head_len].strip('-') or 'item')
    return f'{head}-{digest}'


def _resolve_owned(workspace, rel_or_abs, run_dir=None):
    if not rel_or_abs:
        return None
    ws = Path(workspace).resolve()
    allowed_roots = [ws]
    if run_dir is not None:
        run_root = Path(run_dir).resolve()
        for sub in ('candidates', 'evaluations', 'inputs'):
            candidate_root = (run_root / sub).resolve()
            if candidate_root not in allowed_roots:
                allowed_roots.append(candidate_root)
    p = Path(rel_or_abs)
    resolved = (ws / p).resolve() if not p.is_absolute() else p.resolve()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f'Path must remain inside workspace: {rel_or_abs}')
    return resolved


def _is_external_symlink(entry, root_resolved):
    if not entry.is_symlink():
        return False
    try:
        return not entry.resolve(strict=False).is_relative_to(root_resolved)
    except OSError:
        return True


def _compute_bundle_fingerprint(bundle_dir):
    root = Path(bundle_dir).resolve()
    h = hashlib.sha256()
    for p in sorted(root.rglob('*')):
        rel_parts = p.relative_to(root).parts
        if any(part in EXCLUDED_BUNDLE_NAMES for part in rel_parts):
            continue
        if _is_external_symlink(p, root) or not p.is_file():
            continue
        h.update(p.relative_to(root).as_posix().encode('utf-8'))
        h.update(b'\0')
        with p.open('rb') as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b'\0')
    return h.hexdigest()


def _compute_file_fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _has_custom_payload(bundle_dir, k_src, code_name):
    root = Path(bundle_dir).resolve()
    k_resolved = Path(k_src).resolve()
    skip_files = {(k_resolved / 'kernel-metadata.json').resolve(), (k_resolved / code_name).resolve()}
    for p in sorted(root.rglob('*')):
        rel_parts = p.relative_to(root).parts
        if any(part in EXCLUDED_BUNDLE_NAMES for part in rel_parts):
            continue
        if _is_external_symlink(p, root) or not p.is_file():
            continue
        if p.resolve() in skip_files:
            continue
        return True
    return False


def _run_local_check(item, settings, run_dir, ledger=None, delivery_validator=None, deadline_epoch=None):
    ws = Path(item['workspace']).resolve()
    req = item['request']
    is_kernels_only = bool(item.get('is_kernels_only'))
    raw_sub = req.get('submission_csv')
    sub_csv = _resolve_owned(ws, raw_sub, run_dir=run_dir) if raw_sub else None
    if not is_kernels_only and sub_csv is None:
        raise ValueError('submission_csv is required')
    bundle_dir = _resolve_owned(ws, req.get('bundle_dir'), run_dir=run_dir) if req.get('bundle_dir') else None
    if is_kernels_only and (not bundle_dir or not bundle_dir.is_dir()):
        raise ValueError('Kernels-only MID submission requires an existing bundle_dir')
    replay_argv = list(req.get('replay_argv') or [])
    if replay_argv:
        cwd = bundle_dir if (bundle_dir and bundle_dir.is_dir()) else ws
        timeout = 600
        if deadline_epoch:
            timeout = max(5, min(timeout, deadline_epoch - time.time()))
        env = dict(os.environ)
        env.setdefault('RSI_MID_PARITY', '1')
        proc = subprocess.run(replay_argv, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError('Local MID replay failed: ' + (proc.stderr or proc.stdout)[-300:])
    if sub_csv is not None and (not sub_csv.is_file() or sub_csv.stat().st_size == 0):
        raise ValueError('Missing or empty submission_csv after local precheck')
    dv_cfg = (settings or {}).get('delivery_validation')
    is_type_c_dv = (
        isinstance(dv_cfg, dict)
        and any('validate-type-c' in str(part) or 'type_c_validator' in str(part) for part in (dv_cfg.get('command') or []))
    )
    dv_target = bundle_dir if (is_kernels_only and bundle_dir is not None and (sub_csv is None or is_type_c_dv)) else (sub_csv if sub_csv is not None else bundle_dir)
    if delivery_validator is not None:
        dv_cfg = delivery_validator(dv_target, req, item)
    if isinstance(dv_cfg, dict) and dv_cfg.get('command'):
        from rsi_ml.candidate_evaluation import evaluate
        ev_dir = Path(run_dir) / 'mid-staging' / _unique_slug(item['key'], 48) / 'delivery-check'
        raw_dev = req.get('development_candidate')
        if not raw_dev:
            for cand_ev in (req.get('development_evidence') or []):
                if isinstance(cand_ev, str):
                    try:
                        p = _resolve_owned(ws, cand_ev, run_dir=run_dir)
                        if p and p.is_file():
                            raw_dev = str(p)
                            break
                    except ValueError:
                        continue
        if not raw_dev and sub_csv is not None:
            state_path = Path(run_dir) / 'STATE.json'
            if state_path.is_file():
                try:
                    st_data = json.loads(state_path.read_text(encoding='utf-8'))
                    cand_key = str(item.get('candidate') or '')
                    for rec in reversed(st_data.get('candidates') or []):
                        if not isinstance(rec, dict):
                            continue
                        rec_id = str(rec.get('id') or '')
                        c_obj = (rec.get('return') or {}).get('candidate')
                        if not isinstance(c_obj, dict):
                            continue
                        c_deliv = c_obj.get('delivery_path')
                        if rec_id == cand_key or _slugify(rec_id) == cand_key or (c_deliv and Path(c_deliv).resolve() == sub_csv.resolve()):
                            c_path = c_obj.get('path')
                            if isinstance(c_path, str) and c_path:
                                try:
                                    p = _resolve_owned(ws, c_path, run_dir=run_dir)
                                    if p and p.is_file() and p.resolve() != sub_csv.resolve():
                                        raw_dev = str(p)
                                        break
                                except ValueError:
                                    pass
                except (OSError, ValueError, TypeError):
                    pass
        if not raw_dev and sub_csv is not None:
            cands_root = (Path(run_dir) / 'candidates').resolve()
            cand_dir = sub_csv.parent.resolve()
            if cand_dir != cands_root and cand_dir.is_relative_to(cands_root):
                siblings = [p for p in sorted(cand_dir.iterdir()) if p.is_file() and p.resolve() != sub_csv.resolve() and p.suffix.lower() in ('.csv', '.parquet', '.json', '.npz')]
                if len(siblings) == 1:
                    raw_dev = str(siblings[0])
        dev_cand = _resolve_owned(ws, raw_dev, run_dir=run_dir) if raw_dev else None
        ev_req = {
            'scope': 'delivery',
            'workspace': str(ws),
            'candidate': str(dv_target),
            'development_candidate': str(dev_cand) if dev_cand else str(dv_target),
            'evaluation': dv_cfg,
            'evidence': str(ev_dir),
            'deadline_epoch': deadline_epoch or (time.time() + 120),
        }
        if (settings or {}).get('allow_readonly_symlinks'):
            ev_req['allow_readonly_symlinks'] = True
        if (settings or {}).get('forbidden_symlink_roots'):
            ev_req['forbidden_symlink_roots'] = list(settings['forbidden_symlink_roots'])
        receipt = evaluate(ev_req)
        if receipt.get('valid') is not True:
            raise ValueError('MID candidate failed delivery validation')
        item['delivery_check'] = {'valid': True, 'receipt': str(ev_dir / 'RECEIPT.json')}

    fp = _compute_bundle_fingerprint(bundle_dir) if is_kernels_only else _compute_file_fingerprint(sub_csv)
    if item.get('staged_fingerprint') and fp != item['staged_fingerprint']:
        raise ValueError('MID artifact fingerprint changed after staging; use a new candidate key')
    item['bundle_fingerprint'] = fp
    dedup_enabled = bool((settings or {}).get('dedup_by_content', is_kernels_only))
    if dedup_enabled and isinstance(ledger, dict):
        for other_key, other in (ledger.get('items') or {}).items():
            if other_key == item.get('key'):
                continue
            if other.get('bundle_fingerprint') == fp and other.get('phase') not in ('failed', 'rejected_quota', 'deduped_existing', 'dedup_wait'):
                if other.get('phase') == 'stalled_timeout' and not other.get('submission_ref'): continue
                item['deduped_from'] = other_key
                item['quota_consumed'] = False
                if other.get('phase') == 'scored':
                    if other.get('public_score') is not None:
                        item['public_score'] = other['public_score']
                    return 'deduped_existing'
                if other.get('phase') == 'stalled_timeout':
                    item.update(submission_ref=other['submission_ref'], error=other.get('error') or f"Deduped source stalled_timeout (submission_ref={other['submission_ref']})")
                    return 'stalled_timeout'
                return 'dedup_wait'

    if is_kernels_only:
        item['bundle_dir'] = str(bundle_dir)
        item['submission_csv'] = str(sub_csv) if sub_csv is not None else ''
        k_src = _find_kernel_dir(bundle_dir)
        orig_meta = load(k_src / 'kernel-metadata.json')
        code_name = orig_meta.get('code_file')
        if not code_name or not (k_src / code_name).is_file():
            raise ValueError('kernel-metadata.json code_file is missing inside bundle_dir')
        if _has_custom_payload(bundle_dir, k_src, code_name):
            return 'dataset_push'
        return 'kernel_push'
    item['submission_csv'] = str(sub_csv)
    return 'submit_pending'


def _find_kernel_dir(bundle_dir):
    root = Path(bundle_dir)
    if (root / 'kernel-metadata.json').is_file():
        return root
    sub = root / 'notebook'
    if (sub / 'kernel-metadata.json').is_file():
        return sub
    raise ValueError('bundle_dir lacks kernel-metadata.json (root or notebook/)')


def _inject_setup_after_future(source: str, setup: str) -> str:
    tree = ast.parse(source)
    insert_after = 0
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str) and insert_after == 0):
            insert_after = getattr(node, 'end_lineno', node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == '__future__':
            insert_after = getattr(node, 'end_lineno', node.lineno)
        else:
            break
    lines = source.splitlines(keepends=True)
    merged = (
        ''.join(lines[:insert_after]) + '\n' + setup + '\n' + ''.join(lines[insert_after:])
        if insert_after > 0
        else setup + '\n' + source
    )
    ast.parse(merged)
    return merged


def validate_companion_archive(upload_dir):
    """Reject payload directories filtered by Kaggle SDK 2.2.4's default ZIP rules."""
    upload = Path(upload_dir)
    for entry in upload.rglob("*"):
        if entry.name not in {".git", ".cache", ".huggingface"} or not entry.is_dir():
            continue
        relative = entry.relative_to(upload)
        # The SDK filters the upload root and, separately, the archive rooted
        # at each immediate subdirectory. Only .git has a nested ignore rule.
        if entry.name == ".git" or len(relative.parts) <= 2:
            raise ValueError(f"companion directory omitted by Kaggle upload: {relative}")


def _companion_mount_source(dataset_slug):
    return f"""def _rsi_mount_companion():
    import os
    from pathlib import Path

    configured = os.environ.get('RSI_MID_ASSET_ROOT')
    if configured:
        root = Path(configured).resolve(strict=True)
    else:
        mounts = [p for p in Path('/kaggle/input').rglob({dataset_slug!r}) if p.is_dir()]
        if len(mounts) != 1:
            raise RuntimeError('Expected exactly one mounted RSI companion dataset')
        root = mounts[0].resolve(strict=True)
    if not root.is_dir():
        raise RuntimeError('RSI companion mount is not a directory')
    os.environ['RSI_MID_ASSET_ROOT'] = str(root)
    for item in root.iterdir():
        if item.name in ('dataset-metadata.json', '_rsi_layout_manifest.json'):
            continue
        destination = Path.cwd() / item.name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != item.resolve():
                raise RuntimeError('RSI companion asset conflicts with working directory: ' + item.name)
        else:
            destination.symlink_to(item, target_is_directory=item.is_dir())

_rsi_mount_companion()
"""


def _stage_dataset_and_kernel(item, settings, run_dir, owner):
    comp = (settings or {}).get('competition') or ''
    prefix = _slugify((settings or {}).get('prefix') or comp[:12] or 'rsi', 16)
    run_id = item.setdefault('run_item_id', f"{Path(run_dir).resolve().name}:{int(float(item.get('created_epoch') or time.time()) * 1e6)}:{item['key']}")
    tag = _unique_slug(run_id, 22)
    staging = Path(run_dir) / 'mid-staging' / _unique_slug(item['key'], 48)
    upload = staging / 'upload'
    kernel = staging / 'kernel'
    if upload.exists():
        shutil.rmtree(upload)
    if kernel.exists():
        shutil.rmtree(kernel)
    upload.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)

    bundle_dir = Path(item['bundle_dir'])
    k_src = _find_kernel_dir(bundle_dir)
    orig_meta = load(k_src / 'kernel-metadata.json')
    code_name = orig_meta.get('code_file')
    if not code_name or not (k_src / code_name).is_file():
        raise ValueError('kernel-metadata.json code_file is missing inside bundle_dir')

    dataset_slug = f'{prefix}-{tag}-mid-assets'[:50].strip('-')
    kernel_slug = f'{prefix}-{tag}-mid-infer'[:50].strip('-')
    dataset_ref = f'{owner}/{dataset_slug}'
    kernel_ref = f'{owner}/{kernel_slug}'

    # Copy bundle payload except kernel metadata, workspace internals, and external read-only symlinks (recursively).
    bundle_root = bundle_dir.resolve()
    k_resolved = k_src.resolve()
    max_companion_bytes = (settings or {}).get('max_companion_bytes')
    copied_bytes = 0

    def copy_payload(src, dest):
        nonlocal copied_bytes
        if max_companion_bytes is not None:
            copied_bytes += Path(src).stat().st_size
            if copied_bytes > max_companion_bytes:
                raise ValueError('companion payload exceeds byte limit')
        return shutil.copy2(src, dest)

    def _copytree_ignore(folder, names):
        base = Path(folder)
        ignored = set(EXCLUDED_BUNDLE_NAMES) & set(names)
        for n in names:
            if n in ignored:
                continue
            if _is_external_symlink(base / n, bundle_root):
                ignored.add(n)
        return ignored

    for child in sorted(bundle_root.iterdir()):
        if child.name in EXCLUDED_BUNDLE_NAMES or _is_external_symlink(child, bundle_root):
            continue
        if k_resolved == bundle_root and child.name in ('kernel-metadata.json', code_name):
            continue
        if child.resolve() == k_resolved:
            for sub in sorted(child.iterdir()):
                if sub.name in ('kernel-metadata.json', code_name) or sub.name in EXCLUDED_BUNDLE_NAMES:
                    continue
                if _is_external_symlink(sub, bundle_root):
                    continue
                dest = upload / sub.name
                if sub.is_dir():
                    shutil.copytree(sub, dest, ignore=_copytree_ignore, copy_function=copy_payload)
                else:
                    copy_payload(sub, dest)
            continue
        dest = upload / child.name
        if child.is_dir():
            shutil.copytree(child, dest, ignore=_copytree_ignore, copy_function=copy_payload)
        else:
            copy_payload(child, dest)

    for slot, original in (settings or {}).get('verified_originals', {}).items():
        if Path(slot).name != slot or slot in ('.', '..') or (upload / slot).exists():
            raise ValueError('verified original collides with a companion payload path')
        shutil.copytree(original, upload / slot, copy_function=copy_payload)

    has_payload = any(upload.iterdir())
    code_src = k_src / code_name
    code_dst = (kernel / code_name).resolve()
    if not code_dst.is_relative_to(kernel.resolve()):
        raise ValueError('kernel-metadata.json code_file escapes kernel directory')
    code_dst.parent.mkdir(parents=True, exist_ok=True)
    ds_sources = [s for s in (orig_meta.get('dataset_sources') or []) if s and s != dataset_ref]

    if has_payload:
        save(upload / 'dataset-metadata.json', {
            'id': dataset_ref,
            'title': dataset_slug,
            'licenses': [{'name': 'other'}],
            'description': 'Private frozen MID inference assets from RSI run.',
        })
        if (settings or {}).get('companion_staged_smoke'):
            validate_companion_archive(upload)
            setup = _companion_mount_source(dataset_slug)
            (staging / 'mount_assets.py').write_text(setup, encoding='utf-8')
        else:
            # A frozen launcher can still call this shared module with its original MID contract.
            setup = (
                "from pathlib import Path\n"
                "import os\n"
                f"_mid_mounts = [p for p in Path('/kaggle/input').rglob({dataset_slug!r}) if p.is_dir()]\n"
                "if _mid_mounts:\n"
                "    os.environ.setdefault('RSI_MID_ASSET_ROOT', str(_mid_mounts[0]))\n"
                "    for _item in _mid_mounts[0].iterdir():\n"
                "        _dst = Path.cwd() / _item.name\n"
                "        if not _dst.exists():\n"
                "            try: os.symlink(_item, _dst)\n"
                "            except OSError: pass\n"
            )
        if code_src.suffix == '.ipynb':
            nb = json.loads(code_src.read_text())
            nb.setdefault('cells', []).insert(0, {
                'id': 'rsi-mid-assets', 'cell_type': 'code', 'execution_count': None,
                'metadata': {}, 'outputs': [], 'source': setup,
            })
            save(code_dst, nb)
        else:
            code_dst.write_text(_inject_setup_after_future(code_src.read_text(), setup))
        ds_sources.append(dataset_ref)
    else:
        shutil.copy2(code_src, code_dst)

    meta = {
        'id': kernel_ref,
        'title': kernel_slug,
        'code_file': code_name,
        'language': orig_meta.get('language', 'python'),
        'kernel_type': orig_meta.get('kernel_type', 'script' if code_src.suffix == '.py' else 'notebook'),
        'is_private': True,
        'enable_gpu': bool(orig_meta.get('enable_gpu', False)),
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ds_sources,
        'model_sources': list(orig_meta.get('model_sources') or []),
        'competition_sources': [comp],
        'kernel_sources': list(orig_meta.get('kernel_sources') or []),
    }
    if meta['enable_gpu'] and orig_meta.get('machine_shape'):
        meta['machine_shape'] = orig_meta['machine_shape']
    if orig_meta.get('docker_image'):
        meta['docker_image'] = orig_meta['docker_image']
    save(kernel / 'kernel-metadata.json', meta)
    item['staged_fingerprint'] = item.get('bundle_fingerprint')
    return (upload if has_payload else None), kernel, (dataset_ref if has_payload else None), kernel_ref


def _check_kernel_source_size(kernel_dir, settings):
    """Fail fast before Kaggle SaveKernel when script/notebook body exceeds 1MB cap."""
    limit = int((settings or {}).get('max_kernel_source_bytes', _DEFAULT_MAX_KERNEL_SOURCE_BYTES) or 0)
    if limit <= 0 or not kernel_dir:
        return
    kdir = Path(str(kernel_dir))
    meta_path = kdir / 'kernel-metadata.json'
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    except Exception:
        return
    code_file = str(meta.get('code_file') or '').strip()
    if not code_file:
        return
    code_path = kdir / code_file
    if not code_path.is_file():
        return
    size = code_path.stat().st_size
    if size > limit:
        raise RuntimeError(
            f'Kernel source {code_file} is {size} bytes (> {limit} bytes Kaggle 1MB SaveKernel limit); '
            'move large weights/helpers/data into companion dataset payload'
        )
