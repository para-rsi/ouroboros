"""Bounded host-side operations through the unmodified official 3LC plugin."""
import asyncio
import contextlib
import errno
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from rsi_ml.io import load, save

ROOT = Path(__file__).resolve().parents[2]
SETUP = Path(os.environ.get('RSI_3LC_SETUP', str(ROOT / 'var/3lc-setup')))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise ValueError('Use a1..64 character request/data ID with letters, digits, - or _')
    return value


def owned_url(value, binding, kind):
    path = Path(value).resolve()
    root = (Path(binding['project_root']) / binding['project_name'] / kind).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('3LC object does not belong to this study')
    return str(path)


def table_url(binding, data_id, split):
    identifier(data_id)
    return str(Path(binding['project_root']) / binding['project_name'] / 'datasets' /
               ('exdark_' + split) / 'tables' / data_id)


def _link_or_symlink(src, dst):
    try:
        os.link(src, dst)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        os.symlink(os.path.realpath(src), dst)


CANONICAL_CLASS_NAMES = (
    'Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat',
    'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table',
)


def _is_real_number(val):
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _normalize_edits_payload(raw_payload, valid_stems):
    aux_classes = {}
    row_weights = {}
    raw_edits = []
    if isinstance(raw_payload, list):
        raw_edits = raw_payload
    elif isinstance(raw_payload, dict):
        allowed_top = {'edits', 'row_weights', 'auxiliary_classes'}
        unknown_top = set(raw_payload) - allowed_top
        if unknown_top:
            raise ValueError(f'Unsupported keys in edits_file object: {sorted(unknown_top)}')
        raw_aux = raw_payload.get('auxiliary_classes') or {}
        if not isinstance(raw_aux, dict):
            raise ValueError('auxiliary_classes must map integer IDs ("12", "13", ...) to class names')
        parsed_aux = {}
        seen_names = {c.lower() for c in CANONICAL_CLASS_NAMES}
        for k, v in raw_aux.items():
            try:
                cid = int(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Auxiliary class ID must be an integer >= 12, got {k!r}') from exc
            if not (12 <= cid < 32):
                raise ValueError(f'Auxiliary class ID must lie in 12..31, got {cid}')
            if not isinstance(v, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,48}', v):
                raise ValueError(f'Auxiliary class name must match [A-Za-z0-9_-]{{1,48}}, got {v!r}')
            if v.lower() in seen_names:
                raise ValueError(f'Duplicate or canonical-colliding auxiliary class name: {v!r}')
            seen_names.add(v.lower())
            parsed_aux[cid] = v
        expected_ids = list(range(12, 12 + len(parsed_aux)))
        if sorted(parsed_aux) != expected_ids:
            raise ValueError(f'Auxiliary class IDs must be contiguous starting at 12 (expected {expected_ids})')
        aux_classes = parsed_aux

        raw_weights = raw_payload.get('row_weights') or {}
        if not isinstance(raw_weights, dict):
            raise ValueError('row_weights must map training image_id stems to non-negative weights')
        for stem, w in raw_weights.items():
            if stem not in valid_stems:
                raise ValueError(f'row_weights target {stem!r} is not a known training image; validation stays fixed')
            if not _is_real_number(w) or not (0.0 <= float(w) <= 20.0):
                raise ValueError(f'row_weights[{stem!r}] must be a finite number in [0.0, 20.0], got {w!r}')
            row_weights[stem] = float(w)

        raw_edits = raw_payload.get('edits') or []
        if not isinstance(raw_edits, list):
            raise ValueError('edits field in edits_file must be a list')
    else:
        raise ValueError('Edits must be a list of edits or a dict with edits/row_weights/auxiliary_classes')

    max_cls = 12 + len(aux_classes)
    base_txt_edits = {}
    aux_box_edits = {}
    audit_edits = []

    for edit in raw_edits:
        if not isinstance(edit, dict):
            raise ValueError('Each edit entry must be a JSON object')
        stem = edit.get('image_id')
        if edit.get('split', 'train') != 'train' or stem not in valid_stems:
            raise ValueError('Only known training-image labels can be edited; validation stays fixed')
        has_boxes = 'boxes' in edit and edit['boxes'] is not None
        has_weight = 'weight' in edit and edit['weight'] is not None
        if not has_boxes and not has_weight:
            raise ValueError(f'Edit for {stem!r} must specify boxes and/or weight')
        rec = {'split': 'train', 'image_id': stem}
        if has_weight:
            w = edit['weight']
            if not _is_real_number(w) or not (0.0 <= float(w) <= 20.0):
                raise ValueError(f'weight for {stem!r} must be a finite number in [0.0, 20.0], got {w!r}')
            row_weights[stem] = float(w)
            rec['weight'] = float(w)
        if has_boxes:
            boxes = edit['boxes']
            if not isinstance(boxes, list):
                raise ValueError('boxes must be a list; [] removes all boxes for that image')
            clean_boxes = []
            has_aux = False
            for box in boxes:
                if (not isinstance(box, list) or len(box) != 5
                        or not all(_is_real_number(x) for x in box)
                        or int(box[0]) != box[0] or not (0 <= int(box[0]) < max_cls)
                        or not all(0 <= float(x) <= 1 for x in box[1:])
                        or float(box[3]) <= 0 or float(box[4]) <= 0):
                    raise ValueError(
                        f'YOLO boxes require class 0..{max_cls - 1} and normalized finite cx,cy,w,h (cx,cy in [0,1], w,h in (0,1])'
                    )
                c_int = int(box[0])
                if c_int >= 12:
                    has_aux = True
                clean_boxes.append([c_int, float(box[1]), float(box[2]), float(box[3]), float(box[4])])
            base_txt_edits[stem] = [b for b in clean_boxes if b[0] < 12]
            if has_aux:
                aux_box_edits[stem] = clean_boxes
            elif stem in aux_box_edits:
                del aux_box_edits[stem]
            rec['boxes'] = clean_boxes
        audit_edits.append(rec)

    return {
        'base_txt_edits': base_txt_edits,
        'aux_classes': {str(k): v for k, v in sorted(aux_classes.items())},
        'row_weights': row_weights,
        'aux_box_edits': aux_box_edits,
        'audit_edits': audit_edits,
        'has_table_revision': bool(aux_classes or row_weights or aux_box_edits),
    }


def prepare_candidate(workspace, request, binding, folder):
    workspace, folder = Path(workspace).resolve(), Path(folder)
    original = workspace / 'data/starter_kit'
    if not original.is_dir() and (workspace / 'data/dataset.yaml').is_file():
        original = workspace / 'data'
    valid = {p.stem for p in (original / 'images/train').iterdir() if p.is_file()}
    parsed = {
        'base_txt_edits': {},
        'aux_classes': {},
        'row_weights': {},
        'aux_box_edits': {},
        'audit_edits': [],
        'has_table_revision': False,
    }
    if request.get('edits_file'):
        path = (workspace / request['edits_file']).resolve()
        if not path.is_relative_to(workspace / 'artifacts'):
            raise ValueError('Edits must be a JSON file in this workspace artifacts')
        parsed = _normalize_edits_payload(load(path), valid)
    target = folder / 'starter_kit'
    target.mkdir(parents=True, exist_ok=False)
    # Images are immutable; labels must have new inodes before any edit.
    shutil.copytree(original / 'images', target / 'images', copy_function=_link_or_symlink)
    shutil.copytree(original / 'labels', target / 'labels', copy_function=shutil.copy2)
    for stem, boxes in parsed['base_txt_edits'].items():
        text = ''.join(' '.join(str(x) for x in box) + '\n' for box in boxes)
        (target / 'labels/train' / (stem + '.txt')).write_text(text)
    path = target / 'dataset.yaml'
    config, count = re.subn(r'(?m)^path:.*$', 'path: ' + json.dumps(str(target.resolve())),
                            (original / 'dataset.yaml').read_text())
    if count != 1:
        raise ValueError('Official starter YAML must have one path field')
    path.write_text(config)
    save(folder / 'DATA_EDITS.json', {
        'edits': parsed['audit_edits'],
        'auxiliary_classes': parsed['aux_classes'],
        'row_weights': parsed['row_weights'],
        'aux_box_edits': parsed['aux_box_edits'],
        'has_table_revision': parsed['has_table_revision'],
        'validation_labels_unchanged': True,
    })
    return str(path)


def training_parameters(request, binding, allocation, folder, import_result=None):
    data_id = identifier(request.get('data_id', 'original'))
    params = dict(request.get('parameters') or {})
    extra = str(params.get('extra_args', ''))
    if re.search(r'(?:^|[\s,{])(?:device|project|name|save_dir|data|resume)\s*[:=]', extra):
        raise ValueError('Host controls device/project/name/data/resume; extra_args may only tune training')
    if re.search(r'(?:^|[\s,{])(?:erasing|copy_paste)\s*[:=]', extra):
        raise ValueError(
            "extra_args 'erasing' and 'copy_paste' are silent no-ops in Ultralytics 8.4.66 bbox-only detection; "
            "choose an active detection lever"
        )
    rev = (import_result or {}).get('table_revision') or {}
    if rev:
        params.setdefault('use_latest', True)
        if rev.get('non_unit_weight_rows', 0) > 0:
            params.setdefault('sampling_weights', True)
        if rev.get('zero_weight_rows', 0) > 0:
            params.setdefault('exclude_zero_weight_training', True)
    device = '' if allocation.get('uuid') else str(allocation['index'])
    params.update(project_name=binding['project_name'], run_name=identifier(request['id']),
                  train_table_url=table_url(binding, data_id, 'train'),
                  val_table_url=table_url(binding, data_id, 'val'),
                  # Ultralytics overwrites CUDA_VISIBLE_DEVICES from this value unless blank.
                  device=device, save_root=str(folder / 'training'))
    params.setdefault('workers', 4)
    return params


def completed_receipt(workspace, request_id, operation):
    path = Path(workspace) / 'control/support-receipts/threelc' / (identifier(request_id) + '.json')
    receipt = load(path)
    if receipt.get('status') != 'completed' or receipt['request'].get('operation') != operation:
        raise ValueError('Referenced own3LC operation did not complete successfully')
    return receipt['result']


def plugin_job_id(binding, request):
    return 'rsi-' + binding['project_name'] + '-' + request['operation'] + '-' + request['id']


def _parse_final_val_metrics(plugin_job):
    lines = (plugin_job or {}).get('log') or []
    for line in reversed(lines):
        if isinstance(line, str) and line.startswith('final validation (best.pt)'):
            metrics = {}
            for key, raw_val in re.findall(r'([A-Za-z0-9_/()-]+)=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)', line):
                metrics[key] = float(raw_val)
            if metrics:
                return metrics
    return {}


def _parse_epoch_peak_metrics(plugin_job, final_val_metrics=None):
    history = (((plugin_job or {}).get('progress') or {}).get('history')) or []
    m50_rows = [r for r in history if isinstance(r, dict) and _is_real_number(r.get('m50'))]
    if not m50_rows:
        return {}
    best_m50 = max(m50_rows, key=lambda r: float(r['m50']))
    out = {
        'peak_mAP50': float(best_m50['m50']),
        'peak_mAP50_epoch': int(best_m50.get('e', 0) or 0),
    }
    m95_rows = [r for r in history if isinstance(r, dict) and _is_real_number(r.get('m95'))]
    if m95_rows:
        best_m95 = max(m95_rows, key=lambda r: float(r['m95']))
        out['peak_mAP50_95'] = float(best_m95['m95'])
        out['peak_mAP50_95_epoch'] = int(best_m95.get('e', 0) or 0)
    best_pt_m50 = (final_val_metrics or {}).get('metrics/mAP50(B)')
    if _is_real_number(best_pt_m50):
        out['best_pt_mAP50'] = float(best_pt_m50)
        out['best_pt_mAP50_gap'] = round(float(best_m50['m50']) - float(best_pt_m50), 6)
    return out


def _apply_table_revision_subprocess(spec_path):
    spec = load(spec_path)
    import numpy as np
    from PIL import Image
    import tlc
    from tlc.data_types import BoundingBoxes2D
    from tlc._core.objects.tables.from_table.edited_table import EditedTable

    t_train = tlc.Table.from_url(tlc.Url(spec['train_url'])).latest()
    t_val = tlc.Table.from_url(tlc.Url(spec['val_url'])).latest()
    aux_classes = spec.get('auxiliary_classes') or {}
    row_weights = spec.get('row_weights') or {}
    aux_box_edits = spec.get('aux_box_edits') or {}

    if aux_classes:
        label_path = 'bbs.instances_additional_data.label'
        vm = dict(t_train.get_value_map(label_path) or {})
        for cid_str, name in sorted(aux_classes.items(), key=lambda kv: int(kv[0])):
            vm[float(int(cid_str))] = {'internal_name': str(name)}
        t_train = t_train.set_value_map(label_path, vm)
        t_train.write_to_url()
        t_val = t_val.set_value_map(label_path, vm)
        t_val.write_to_url()

    if row_weights or aux_box_edits:
        stem_to_idx = {
            Path(str(t_train.table_rows[i]['image'])).stem: i
            for i in range(t_train.row_count)
        }
        edits_dict = {}
        if row_weights:
            by_weight = {}
            for stem, w in sorted(row_weights.items()):
                if stem not in stem_to_idx:
                    raise ValueError(f'Unknown training image stem in row_weights: {stem!r}')
                by_weight.setdefault(float(w), []).append(stem_to_idx[stem])
            runs_and_values = []
            for w_val, indices in sorted(by_weight.items(), key=lambda kv: kv[0]):
                runs_and_values.extend([sorted(indices), w_val])
            edits_dict['weight'] = {'runs_and_values': runs_and_values}

        if aux_box_edits:
            bbs_rv = []
            for stem, boxes in sorted(aux_box_edits.items()):
                if stem not in stem_to_idx:
                    raise ValueError(f'Unknown training image stem in aux_box_edits: {stem!r}')
                idx = stem_to_idx[stem]
                row = t_train.table_rows[idx]
                bbs_cur = row.get('bbs') or {}
                w_img = int(round(float(bbs_cur.get('x_max', 0.0)) - float(bbs_cur.get('x_min', 0.0))))
                h_img = int(round(float(bbs_cur.get('y_max', 0.0)) - float(bbs_cur.get('y_min', 0.0))))
                if w_img <= 1 or h_img <= 1:
                    with Image.open(str(row['image'])) as im:
                        w_img, h_img = im.size
                if boxes:
                    cxywh = np.array([[b[1], b[2], b[3], b[4]] for b in boxes], dtype=np.float32)
                    labels = [int(b[0]) for b in boxes]
                    bb2d = BoundingBoxes2D(
                        bounding_boxes=cxywh,
                        bounding_box_format='cxywh',
                        normalized=True,
                        image_width=w_img,
                        image_height=h_img,
                        labels=labels,
                    )
                else:
                    bb2d = BoundingBoxes2D.create_empty(image_width=w_img, image_height=h_img)
                bbs_rv.extend([[idx], bb2d.to_row()])
            edits_dict['bbs'] = {'runs_and_values': bbs_rv}

        edited_url = t_train.url.create_sibling('edited_rows').create_unique()
        t_train = EditedTable(url=edited_url, input_table_url=t_train, edits=edits_dict)
        t_train.ensure_fully_defined()
        t_train.write_to_url()

    non_unit = sum(1 for v in row_weights.values() if float(v) not in (0.0, 1.0))
    zero_w = sum(1 for v in row_weights.values() if float(v) == 0.0)
    summary = {
        'train_latest_url': str(t_train.url),
        'val_latest_url': str(t_val.url),
        'train_rows': int(t_train.row_count),
        'val_rows': int(t_val.row_count),
        'weighted_rows': len(row_weights),
        'non_unit_weight_rows': non_unit,
        'zero_weight_rows': zero_w,
        'auxiliary_classes': aux_classes,
        'aux_box_rows': len(aux_box_edits),
    }
    save(Path(spec['output_path']), summary)


def _apply_post_import_revision(folder, binding, data_id, home, key_file, worker_python):
    edits_meta_path = Path(folder) / 'DATA_EDITS.json'
    if not edits_meta_path.is_file():
        return None
    edits_meta = load(edits_meta_path)
    if not edits_meta.get('has_table_revision'):
        return None
    spec_path = Path(folder) / 'TABLE_REVISION_SPEC.json'
    out_path = Path(folder) / 'TABLE_REVISION_RESULT.json'
    save(spec_path, {
        'train_url': table_url(binding, data_id, 'train'),
        'val_url': table_url(binding, data_id, 'val'),
        'auxiliary_classes': edits_meta.get('auxiliary_classes') or {},
        'row_weights': edits_meta.get('row_weights') or {},
        'aux_box_edits': edits_meta.get('aux_box_edits') or {},
        'output_path': str(out_path),
    })
    env = dict(os.environ)
    env.update({
        'HOME': str(home),
        'TLC_PROJECT_ROOT_URL': str(binding['project_root']),
        'TLC_API_KEY': str(key_file),
        'PYTHONPATH': str(ROOT / 'src'),
        'OMP_NUM_THREADS': '4',
        'YOLO_OFFLINE': 'true',
    })
    proc = subprocess.run(
        [str(worker_python), '-m', 'rsi_ml.threelc_job', '--apply-revision', str(spec_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0 or not out_path.is_file():
        detail = (proc.stderr or proc.stdout or '').strip()[-800:]
        raise RuntimeError(f'3LC post-import table revision failed (rc={proc.returncode}): {detail}')
    return load(out_path)


def _resolve_api_key_file(fallback_candidates):
    override = os.environ.get('RSI_3LC_API_KEY_FILE', '').strip()
    if override and Path(override).is_file():
        return override
    key_file = next((p for p in fallback_candidates() if Path(p).is_file()), None)
    if key_file is None:
        raise RuntimeError('3LC approved credential store is not available on the host')
    return key_file


def _ensure_checkpoint(home):
    checkpoint = Path(home) / '.3lc-kaggle-plugin/checkpoints/yolo11n.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        tmp = checkpoint.with_name(f'.yolo11n.pt.tmp.{os.getpid()}')
        shutil.copy2(load(SETUP / 'PUBLIC_CHECKPOINT.json')['path'], tmp)
        os.replace(tmp, checkpoint)
    amp_src = SETUP / 'checkpoints/yolo26n.pt'
    if amp_src.is_file():
        for rel in ('yolo26n.pt', 'weights/yolo26n.pt'):
            dst = Path(home) / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f'.yolo26n.pt.tmp.{os.getpid()}')
                shutil.copy2(amp_src, tmp)
                os.replace(tmp, dst)


def _systemd_user_prefix():
    return 'XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus'


def _stop_remote_unit(ssh_host, remote_unit):
    if not ssh_host or not remote_unit:
        return
    subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', ssh_host,
         f'{_systemd_user_prefix()} systemctl --user stop {shlex.quote(remote_unit)}'],
        check=False, capture_output=True, text=True, timeout=15,
    )


def _finalize_outcome(op, job, binding, folder, workspace, request_id, outcome):
    if job.get('status') != 'completed':
        raise RuntimeError('Official plugin job did not complete')
    result = job['result']
    outcome.update(result, plugin_job=job)
    if op == 'train':
        checks = result.get('provenance') or []
        if len(checks) != 4 or not all(c['ok'] for c in checks) or not result.get('weights_exists'):
            raise ValueError('Training lacks verified official provenance or usable weights')
        owned_url(result['run_url'], binding, 'runs')
        metrics = _parse_final_val_metrics(job)
        if metrics:
            outcome['final_val_metrics'] = metrics
        peaks = _parse_epoch_peak_metrics(job, metrics)
        if peaks:
            outcome['epoch_peak_metrics'] = peaks
    if op == 'predict':
        path = Path(result['csv_path']).resolve()
        if not path.is_relative_to(folder):
            raise ValueError('Official prediction output is outside its own job folder')
        output = workspace / 'artifacts/3lc' / request_id / 'submission.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, output)
        outcome['workspace_csv'] = str(output.relative_to(workspace))


async def _run_remote_worker(spec_path):
    from tlc_compute.plugins.worker_spec import build_venv_registration
    from tlc_compute.plugins.supervisor import WorkerSupervisor

    remote = load(spec_path)
    for key, value in remote['process_env'].items():
        os.environ[key] = str(value)
    folder = Path(remote['folder']).resolve()
    home = Path(remote['home']).resolve()
    op = remote['op']
    job_id = remote['job_id']
    params = remote['params']

    _, spec = build_venv_registration(SETUP / 'official-kaggle-plugin/src/tlc_plugin_kaggle')
    spec.cwd = str(home)
    spec.state_root = str(home / '.sdk-state')
    spec.env = dict(remote['spec_env'])
    supervisor = WorkerSupervisor('/tmp/rsi3lc-' + str(os.getpid()), startup_timeout=90)
    try:
        code, _, body = await supervisor.forward(
            spec, 'POST', '/validate/' + op,
            headers={'Content-Type': 'application/json'},
            content=json.dumps(params).encode(), timeout=120,
        )
        if code != 200:
            raise ValueError(f'Official plugin returned HTTP{code}: ' + body.decode(errors='replace')[:600])
        async for event in supervisor.dispatch(spec, job_id, {'kind': op, **params}):
            with (folder / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            if event.get('event') == 'error':
                raise RuntimeError(str(event.get('message', 'Official plugin job failed')))
        code, _, body = await supervisor.forward(
            spec, 'GET', '/jobs/' + job_id,
            headers={'Content-Type': 'application/json'}, content=b'', timeout=120,
        )
        if code != 200:
            raise ValueError(f'Official plugin returned HTTP{code}: ' + body.decode(errors='replace')[:600])
        job = json.loads(body)
        tmp = folder / f'.REMOTE_RESULT.json.tmp.{os.getpid()}'
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2) + '\n')
        os.replace(tmp, folder / 'REMOTE_RESULT.json')
    finally:
        await supervisor.shutdown()


async def execute(workspace, request, binding, folder, deadline, unit):
    from _tlc_auth_state import _get_api_key_file_candidates
    from tlc_compute.plugins.worker_spec import build_venv_registration
    from tlc_compute.plugins.supervisor import WorkerSupervisor
    workspace, folder = Path(workspace).resolve(), Path(folder).resolve()
    op = request['operation']
    if op not in ('import', 'train', 'predict'):
        raise ValueError('3LC operation must be import, train or predict; no research-time platform writes')
    identifier(request['id'])
    home = Path(binding['home'])
    _ensure_checkpoint(home)
    key_file = _resolve_api_key_file(_get_api_key_file_candidates)
    worker_python = str(SETUP / 'kaggle-worker/.venv/bin/python')
    os.environ['TLC_COMPUTE_PLUGIN_VENV_KAGGLE_EXDARK'] = worker_python
    os.environ['TLC_PROJECT_ROOT_URL'] = binding['project_root']
    _, spec = build_venv_registration(SETUP / 'official-kaggle-plugin/src/tlc_plugin_kaggle')
    spec.cwd = str(home)
    spec.state_root = str(home / '.sdk-state')
    spec.env = {'HOME': str(home), 'TLC_PROJECT_ROOT_URL': binding['project_root'],
                'TLC_API_KEY': key_file, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                'MKL_NUM_THREADS': '4', 'KAGGLE_CONFIG_DIR': str(Path.home() / '.kaggle'),
                'YOLO_OFFLINE': 'true'}
    supervisor = WorkerSupervisor('/tmp/rsi3lc-' + str(os.getpid()), startup_timeout=90)
    sys.path.insert(0, str(ROOT / 'control/kaggle19-baseline-20261024'))
    import gpu_sched
    gpu_host = binding.get('gpu_host', 'gpu16')
    slice_cid = re.sub(r'[^a-z0-9-]+', '-', workspace.name.lower()).strip('-')[:60] or '3lc'
    allocation, tasks = None, []
    ssh_host, remote_unit, remote_spec_path = None, None, folder / 'REMOTE_SPEC.json'
    cancel_queue_path = folder / '.CANCEL_QUEUE'
    outcome = {'operation': op, 'id': request['id'], 'gpu_host': gpu_host if op != 'import' else 'gpu16',
               'started_epoch': time.time()}
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    sigterm_triggered = False

    def _on_sigterm():
        nonlocal sigterm_triggered
        if sigterm_triggered:
            return
        sigterm_triggered = True
        with contextlib.suppress(OSError):
            cancel_queue_path.write_text('stopped\n')
        for t in tasks:
            t.cancel()
        if main_task and not main_task.done():
            main_task.cancel()

    with contextlib.suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)

    async def rpc(method, path, data=None):
        code, _, body = await supervisor.forward(spec, method, path,
            headers={'Content-Type': 'application/json'}, content=json.dumps(data).encode() if data is not None else b'', timeout=120)
        if code != 200:
            raise ValueError(f'Official plugin returned HTTP{code}: ' + body.decode(errors='replace')[:600])
        return json.loads(body)

    async def dispatch(params):
        job_id = plugin_job_id(binding, request)
        outcome['plugin_job_id'] = job_id
        async for event in supervisor.dispatch(spec, job_id, {'kind': op, **params}):
            with (folder / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            if event.get('event') == 'error':
                raise RuntimeError(str(event.get('message', 'Official plugin job failed')))
        job = await rpc('GET', '/jobs/' + job_id)
        _finalize_outcome(op, job, binding, folder, workspace, request['id'], outcome)

    async def run_remote(params):
        job_id = plugin_job_id(binding, request)
        outcome['plugin_job_id'] = job_id
        remote_spec_env = dict(spec.env)
        os.environ['TLC_API_KEY'] = key_file
        import _tlc_auth_state as _auth_state
        await asyncio.to_thread(_auth_state.ensure_key_activated)
        _auth_state._emit_inherited_env()
        inherited_tok = os.environ.get('TLC_AUTH_INHERITED_HANDLE')
        if inherited_tok:
            remote_spec_env['TLC_AUTH_INHERITED_HANDLE'] = inherited_tok
            remote_spec_env['TLC_SENTRY_ENVIRONMENT'] = 'local'
        remote_spec = {
            'op': op,
            'job_id': job_id,
            'folder': str(folder),
            'home': str(home),
            'params': params,
            'process_env': {
                'HOME': str(home),
                'TLC_PROJECT_ROOT_URL': binding['project_root'],
                'TLC_COMPUTE_PLUGIN_VENV_KAGGLE_EXDARK': worker_python,
                'RSI_3LC_SETUP': str(SETUP),
                'RSI_3LC_API_KEY_FILE': key_file,
                'CUDA_VISIBLE_DEVICES': allocation['uuid'],
                'OMP_NUM_THREADS': '4',
                'OPENBLAS_NUM_THREADS': '4',
                'MKL_NUM_THREADS': '4',
                'YOLO_OFFLINE': 'true',
                'TLC_SENTRY_ENVIRONMENT': 'local',
            },
            'spec_env': remote_spec_env,
        }
        remote_spec_path.write_text(json.dumps(remote_spec, ensure_ascii=False, indent=2) + '\n')
        os.chmod(remote_spec_path, 0o600)
        remote_slice = f'rsi-g52-{slice_cid}.slice'
        remaining_sec = max(5, int(deadline - time.time()))
        remote_cmd = ' '.join([
            _systemd_user_prefix(),
            'systemd-run', '--user', '--wait', '--quiet',
            f'--slice={shlex.quote(remote_slice)}',
            f'--unit={shlex.quote(remote_unit)}',
            f'--property=RuntimeMaxSec={remaining_sec}',
            '--property=MemoryMax=48G',
            '--property=CPUQuota=800%',
            '--property=TimeoutStopSec=15',
            '--property=KillMode=control-group',
            f'--property=WorkingDirectory={shlex.quote(str(home))}',
            f'--property=StandardOutput=append:{shlex.quote(str(folder / "remote-stdout.log"))}',
            f'--property=StandardError=append:{shlex.quote(str(folder / "remote-stderr.log"))}',
            f'--setenv=PYTHONPATH={shlex.quote(str(ROOT / "src"))}',
            f'--setenv=RSI_3LC_SETUP={shlex.quote(str(SETUP))}',
            f'--setenv=RSI_3LC_API_KEY_FILE={shlex.quote(str(key_file))}',
            shlex.quote(str(SETUP / '.venv/bin/python')),
            '-m', 'rsi_ml.threelc_job',
            '--remote-exec', shlex.quote(str(remote_spec_path)),
        ])
        proc = await asyncio.create_subprocess_exec(
            'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', ssh_host, remote_cmd
        )
        try:
            rc = await proc.wait()
        except asyncio.CancelledError:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            raise
        result_file = folder / 'REMOTE_RESULT.json'
        if rc != 0 or not result_file.is_file():
            raise RuntimeError(f'Remote 3LC worker on {gpu_host} exited with code {rc}')
        job = load(result_file)
        _finalize_outcome(op, job, binding, folder, workspace, request['id'], outcome)

    async def watch(watch_host, watch_unit):
        poll_interval = 5 if watch_host != 'gpu16' else 2
        transient_errors = 0
        while time.time() < deadline:
            if allocation:
                try:
                    cards = await asyncio.to_thread(gpu_sched._nvidia, watch_host)
                    transient_errors = 0
                except (OSError, subprocess.SubprocessError, ValueError):
                    transient_errors += 1
                    if transient_errors > 5:
                        raise
                    await asyncio.sleep(min(poll_interval, max(0, deadline - time.time())))
                    continue
                own = [(c, p) for c in cards for p in c.get('processes', []) if watch_unit in p.get('cgroup', '')]
                if any(c['uuid'] != allocation['uuid'] for c, _ in own):
                    raise RuntimeError('3LC worker used a GPU outside its pool allocation')
                used = sum(p['mib'] for _, p in own)
                with (folder / 'gpu-resources.jsonl').open('a') as stream:
                    stream.write(json.dumps({'epoch': time.time(), 'own_mib': used, 'gpu_index': allocation['index'], 'host': watch_host}) + '\n')
                if used > allocation['mib']:
                    raise RuntimeError('3LC worker exceeded its registered GPU memory allocation')
            await asyncio.sleep(min(poll_interval, max(0, deadline - time.time())))
        raise TimeoutError('Original operation deadline reached')

    try:
        if op != 'import':
            mib = int(request.get('mib', 12288))
            if not 0 < mib <= binding['gpu_mib']:
                raise ValueError('3LC GPU request exceeds the study limit')
            allocation = await asyncio.to_thread(
                gpu_sched.wait_alloc,
                '3lc-' + os.urandom(6).hex(),
                mib,
                deadline,
                host=gpu_host,
                cid=slice_cid,
                resource_owner=slice_cid,
                cancel_path=str(cancel_queue_path),
            )
            if allocation['status'] != 'reserved':
                if allocation.get('status') == 'stopped_while_queued' or sigterm_triggered:
                    raise asyncio.CancelledError('Stopped while queued')
                raise TimeoutError('No GPU available before the original deadline')
            if gpu_host == 'gpu16':
                gpu_sched._mark_started(allocation['job_id'], unit=unit, cid=slice_cid, evidence=str(folder))
                watch_unit = unit
            else:
                ssh_host = (allocation.get('remote_deployment') or {}).get('host')
                if not ssh_host:
                    raise RuntimeError(f'Missing remote deployment host for {gpu_host}')
                remote_unit = f"rsi-g52-{slice_cid}-{allocation['job_id']}.service"
                gpu_sched._mark_started(allocation['job_id'], unit=remote_unit, cid=slice_cid, evidence=str(folder))
                save(folder / 'REMOTE_UNIT.json', {'ssh_host': ssh_host, 'unit': remote_unit, 'host': gpu_host})
                watch_unit = remote_unit
            save(folder / 'ALLOCATION.json', {'job_id': allocation['job_id'], 'host': gpu_host, 'unit': watch_unit})
            spec.env['CUDA_VISIBLE_DEVICES'] = allocation['uuid']
            outcome['allocation'] = allocation
        else:
            spec.env['CUDA_VISIBLE_DEVICES'] = ''
            watch_unit = unit
        if op == 'import':
            params = {'project_name': binding['project_name'], 'table_name': request['id'],
                      'dataset_yaml': prepare_candidate(workspace, request, binding, folder)}
        elif op == 'train':
            imp = completed_receipt(workspace, request.get('data_id', 'original'), 'import')
            params = training_parameters(request, binding, allocation, folder, import_result=imp)
        else:
            trained = completed_receipt(workspace, request['train_id'], 'train')
            owned_url(trained['run_url'], binding, 'runs')
            # The plugin prunes its job cache after50records. Restore only the exact
            # completed own native record from the durable host receipt when needed.
            native = trained['plugin_job']
            native_path = home / '.3lc-kaggle-plugin/jobs' / (native['id'] + '.json')
            if not native_path.exists():
                save(native_path, native)
            completed_receipt(workspace, request.get('data_id', 'original'), 'import')
            params = {'train_job_id': native['id'], 'test_table_url': table_url(binding, request.get('data_id', 'original'), 'test'),
                      'device': '' if allocation.get('uuid') else str(allocation['index']),
                      'conf': float(request.get('conf', .25)),
                      'run_name': request['id'], 'save_root': str(folder / 'predictions')}
            if not 0 < params['conf'] < 1:
                raise ValueError('Prediction confidence must lie in(0,1)')
        outcome['parameters'] = params
        if op != 'import' and gpu_host != 'gpu16':
            tasks = [asyncio.create_task(run_remote(params)), asyncio.create_task(watch(gpu_host, watch_unit))]
        else:
            await rpc('POST', '/validate/' + op, params)
            tasks = [asyncio.create_task(dispatch(params)), asyncio.create_task(watch('gpu16', watch_unit))]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        if not tasks[0].done():
            raise TimeoutError('3LC operation did not finish')
        if op == 'import':
            rev_summary = await asyncio.to_thread(
                _apply_post_import_revision, folder, binding, request['id'], home, key_file, worker_python
            )
            if rev_summary is not None:
                outcome['table_revision'] = rev_summary
        outcome['status'] = 'completed'
    except (Exception, asyncio.CancelledError) as error:
        if sigterm_triggered or isinstance(error, asyncio.CancelledError):
            outcome.update(status='stopped', error_type='SIGTERM', error='Stopped by signal')
        else:
            outcome.update(status='failed', error_type=type(error).__name__, error=str(error)[:1200])
            raise
    finally:
        with contextlib.suppress(NotImplementedError):
            loop.remove_signal_handler(signal.SIGTERM)
        for task in tasks:
            task.cancel()
        if gpu_host != 'gpu16' and remote_unit and outcome.get('status') != 'completed':
            _stop_remote_unit(ssh_host, remote_unit)
        if allocation and allocation.get('status') == 'reserved':
            ended_kind = gpu_host if gpu_host != 'gpu16' else 'local'
            gpu_sched.release(allocation['job_id'], ended={'kind': ended_kind, 'rc': 0 if outcome.get('status') == 'completed' else 1})
        with contextlib.suppress(OSError):
            if remote_spec_path.exists():
                remote_spec_path.unlink()
        with contextlib.suppress(OSError):
            if cancel_queue_path.exists():
                cancel_queue_path.unlink()
        outcome['ended_epoch'] = time.time()
        save(folder / 'RESULT.json', outcome)
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(task, timeout=5)
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
            await asyncio.wait_for(supervisor.shutdown(), timeout=10)
    return outcome


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--remote-exec')
    parser.add_argument('--apply-revision')
    for flag in ('workspace', 'request', 'binding', 'folder', 'unit'):
        parser.add_argument('--' + flag)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.remote_exec:
        asyncio.run(_run_remote_worker(args.remote_exec))
        return
    if args.apply_revision:
        _apply_table_revision_subprocess(args.apply_revision)
        return
    for flag in ('workspace', 'request', 'binding', 'folder', 'unit', 'deadline'):
        if getattr(args, flag) is None:
            parser.error(f'--{flag} is required unless --remote-exec or --apply-revision is provided')
    asyncio.run(execute(args.workspace, load(args.request), load(args.binding), args.folder, args.deadline, args.unit))


if __name__ == '__main__':
    main()
