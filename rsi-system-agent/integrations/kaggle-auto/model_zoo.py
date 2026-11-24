"""Cross-round Multi-Family Model Zoo (Map-Elites) persistence and indexing.

Preserves the best Host-verified candidate + clean resumable workspace for EVERY
distinct modeling family across runs — not only the single global T0 champion —
so greenfield/deanchor paradigms can warm-resume across rounds and heterogeneous
families can be systematically ensembled or distilled.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

SKIP_WORKSPACE_DIRS = {
    '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.git',
    'control', 'uv-cache', 'tmp', 'vllm-cache', 'torchinductor-cache',
    'triton-cache', 'flashinfer', 'venvs', 'public-assets',
}
SKIP_BULK_EXTENSIONS = {
    '.parquet', '.npz', '.npy', '.nc', '.tif', '.tiff', '.h5', '.hdf5',
    '.zip', '.tar', '.gz', '.tgz', '.zst', '.bin', '.whl',
}
MAX_WORKSPACE_FILE_BYTES = 5 * 1024 * 1024       # 5 MB per workspace file (verified delivery lives in candidate/)
MAX_WORKSPACE_TOTAL_BYTES = 64 * 1024 * 1024     # 64 MB cap per archived family workspace


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _safe_family(name: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '-', str(name or 'default').strip()).strip('.-')
    return cleaned[:64] or 'default'


def is_better(new_val: float, old_val: float | None, mode: str) -> bool:
    if old_val is None:
        return True
    return (new_val < old_val) if mode == 'min' else (new_val > old_val)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _extract_eval_score(cand: dict, metric_name: str | None = None) -> tuple[bool, float | None, bool]:
    ret = cand.get('return') if isinstance(cand.get('return'), dict) else {}
    ev = cand.get('evaluation') or ret.get('evaluation') or {}
    if not isinstance(ev, dict):
        return False, None, False
    cfg = ev.get('config') if isinstance(ev.get('config'), dict) else {}
    res = ev.get('results') if isinstance(ev.get('results'), dict) else ev
    valid = bool(ev.get('valid', res.get('valid', False)))
    val = ev.get('value')
    if val is None and isinstance(res, dict):
        keys = ([metric_name] if metric_name else []) + [
            cfg.get('metric'),
            'oof_mcrmse', 'dev_resolution_rate', 'heldout_rnnse', 'score', 'value',
            'mean_mae', 'accuracy', 'macro_f1', 'roc_auc',
        ]
        for k in keys:
            if k and k in res and res[k] is not None:
                val = res[k]
                break
    delivery = ev.get('delivery')
    if delivery is None and cfg.get('receipt') and Path(cfg['receipt']).is_file():
        try:
            rcpt = _read_json(Path(cfg['receipt']))
            delivery = rcpt.get('delivery')
            if val is None and rcpt.get('value') is not None:
                val = rcpt.get('value')
            if not valid and rcpt.get('valid'):
                valid = True
        except Exception:
            delivery = None
    if isinstance(delivery, dict):
        deliv_ok = bool(delivery.get('valid'))
    else:
        deliv_ok = True
    try:
        fval = float(val) if val is not None else None
    except (TypeError, ValueError):
        fval = None
    return valid and fval is not None, fval, deliv_ok


def _copy_clean_workspace(src: Path, dst: Path) -> None:
    """Copy a workspace's code/configs cleanly into the zoo (0 symlinks, no multi-GB scratch dumps)."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    src_resolved = src.resolve()
    total_bytes = 0
    for root_s, dirs, files in os.walk(src_resolved, followlinks=False):
        root_p = Path(root_s)
        rel_root = root_p.relative_to(src_resolved)
        kept_dirs = []
        for d in sorted(dirs):
            if d in SKIP_WORKSPACE_DIRS or d.endswith('.egg-info'):
                continue
            dp = root_p / d
            if dp.is_symlink():
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        target_dir = dst / rel_root
        created_dir = False
        for f in sorted(files):
            if f.endswith(('.pyc', '.pyo')):
                continue
            fp = root_p / f
            if fp.is_symlink():
                continue
            if fp.suffix.lower() in SKIP_BULK_EXTENSIONS:
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz > MAX_WORKSPACE_FILE_BYTES or total_bytes + sz > MAX_WORKSPACE_TOTAL_BYTES:
                continue
            if not created_dir:
                target_dir.mkdir(parents=True, exist_ok=True)
                created_dir = True
            shutil.copy2(fp, target_dir / f)
            total_bytes += sz


def rebuild_zoo_index(zoo_dir: Path, mode: str = 'min', metric: str = 'score') -> dict[str, Any]:
    zoo_dir = Path(zoo_dir)
    zoo_dir.mkdir(parents=True, exist_ok=True)
    families: list[dict[str, Any]] = []
    for meta_p in sorted(zoo_dir.glob('*/METADATA.json')):
        try:
            meta = _read_json(meta_p)
            if isinstance(meta, dict) and meta.get('family') and meta.get('value') is not None:
                families.append(meta)
        except Exception:
            continue
    families.sort(key=lambda r: float(r['value']), reverse=(mode == 'max'))
    best_val = float(families[0]['value']) if families else None
    index = {
        'schema_version': 1,
        'updated_epoch': time.time(),
        'metric': metric,
        'mode': mode,
        'family_count': len(families),
        'best_value': best_val,
        'families': families,
    }
    _write_json(zoo_dir / 'INDEX.json', index)

    lines = [
        f'# Multi-Family Model Zoo (`metric={metric}`, `mode={mode}`)',
        '',
        'Each row retains the best Host-verified candidate AND a clean resumable workspace for that modeling family.',
        'Director may hot-resume any family by setting `startpoint` to its `workspace_dir`, or ensemble/distill across all families.',
        '',
        '| Family | Best Value | Δ vs Zoo Best | Deanchor | Candidate ID | Source Run | Resumable Workspace |',
        '| --- | ---: | ---: | :---: | --- | --- | --- |',
    ]
    for r in families:
        val = float(r['value'])
        delta = val - best_val if best_val is not None else 0.0
        lines.append(
            f"| `{r['family']}` | `{val:.6f}` | `{delta:+.6f}` | `{bool(r.get('deanchored'))}` "
            f"| `{r.get('candidate_id', '')}` | `{r.get('source_run', '')}` | `{r.get('workspace_rel', '')}` |"
        )
    if not families:
        lines.append('| *(empty)* | — | — | — | — | — | — |')
    (zoo_dir / 'INDEX.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return index


def export_run_to_zoo(
    run_dir: Path | str,
    zoo_dir: Path | str,
    *,
    metric_mode: str | None = None,
    metric_name: str | None = None,
    require_delivery: bool = True,
    include_baseline: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    zoo_dir = Path(zoo_dir).resolve()
    zoo_dir.mkdir(parents=True, exist_ok=True)
    state_p = run_dir / 'STATE.json'
    if not state_p.is_file():
        raise FileNotFoundError(f'STATE.json missing in {run_dir}')
    state = _read_json(state_p)
    tasks = state.get('tasks') or {}
    cands = state.get('candidates') or []
    cand_list = list(cands.values()) if isinstance(cands, dict) else list(cands)

    # Infer metric & mode from first evaluated candidate or RESULT.json if omitted
    if metric_mode is None or metric_name is None:
        sel_ev = (state.get('selection') or {}).get('evaluation') or {}
        cfg = sel_ev.get('config') if isinstance(sel_ev, dict) else {}
        if isinstance(cfg, dict):
            metric_mode = metric_mode or cfg.get('mode')
            metric_name = metric_name or cfg.get('metric')
        for c in cand_list:
            if not isinstance(c, dict):
                continue
            ev_obj = c.get('evaluation') or (c.get('return') or {}).get('evaluation') or {}
            ev_cfg = ev_obj.get('config') if isinstance(ev_obj, dict) else None
            if isinstance(ev_cfg, dict):
                metric_mode = metric_mode or ev_cfg.get('mode')
                metric_name = metric_name or ev_cfg.get('metric')
                if metric_mode and metric_name:
                    break
    mode = metric_mode or 'min'
    metric = metric_name or 'score'

    best_by_family: dict[str, tuple[float, dict]] = {}
    for c in cand_list:
        if not isinstance(c, dict):
            continue
        if not include_baseline and c.get('source') == 'host_qualified_startpoint':
            continue
        ok, val, deliv_ok = _extract_eval_score(c, metric)
        if not ok or val is None:
            continue
        if require_delivery and not deliv_ok:
            continue
        tid = c.get('task_id') or ''
        t_entry = tasks.get(tid) if isinstance(tasks, dict) else None
        raw_fam = c.get('family') or (t_entry.get('family') if isinstance(t_entry, dict) else None) or tid or 'default'
        fam = _safe_family(raw_fam)
        if fam == 'baseline' and not include_baseline:
            continue
        prev = best_by_family.get(fam)
        if prev is None or is_better(val, prev[0], mode):
            best_by_family[fam] = (val, c)

    updated: list[str] = []
    skipped: list[str] = []
    source_run_name = run_dir.parent.name if run_dir.name == 'run' else run_dir.name

    for fam, (val, c) in sorted(best_by_family.items()):
        fam_dir = zoo_dir / fam
        meta_p = fam_dir / 'METADATA.json'
        old_val = None
        if meta_p.is_file():
            try:
                old_val = float(_read_json(meta_p)['value'])
            except Exception:
                old_val = None
        if not is_better(val, old_val, mode):
            skipped.append(fam)
            continue

        cand_info = (c.get('return') or {}).get('candidate') if isinstance(c.get('return'), dict) else {}
        if not isinstance(cand_info, dict):
            cand_info = {}
        tid = c.get('task_id') or ''
        t_entry = tasks.get(tid) if isinstance(tasks, dict) else {}
        ws_src = Path(t_entry['workspace']) if isinstance(t_entry, dict) and t_entry.get('workspace') else None

        stage = zoo_dir / f'.{fam}.staging-{os.getpid()}'
        if stage.exists():
            shutil.rmtree(stage)
        (stage / 'candidate').mkdir(parents=True, exist_ok=True)
        cand_rel = None
        deliv_rel = None
        for field, out_key in (('path', 'cand'), ('delivery_path', 'deliv')):
            src_s = cand_info.get(field)
            if src_s and Path(src_s).is_file():
                src_p = Path(src_s)
                dst_p = stage / 'candidate' / src_p.name
                _link_or_copy(src_p, dst_p)
                if out_key == 'cand':
                    cand_rel = f'{fam}/candidate/{src_p.name}'
                else:
                    deliv_rel = f'{fam}/candidate/{src_p.name}'
        ws_rel = None
        if ws_src and ws_src.is_dir():
            _copy_clean_workspace(ws_src, stage / 'workspace')
            ws_rel = f'{fam}/workspace'
        else:
            (stage / 'workspace').mkdir(parents=True, exist_ok=True)
            ws_rel = f'{fam}/workspace'

        ret = c.get('return') if isinstance(c.get('return'), dict) else {}
        meta = {
            'schema_version': 1,
            'family': fam,
            'candidate_id': c.get('id') or tid,
            'task_id': tid,
            'metric': metric,
            'mode': mode,
            'value': val,
            'previous_value': old_val,
            'deanchored': bool(c.get('deanchored') or (t_entry.get('deanchor') if isinstance(t_entry, dict) else False)),
            'source_run': source_run_name,
            'source_run_dir': str(run_dir),
            'updated_epoch': time.time(),
            'candidate_rel': cand_rel,
            'delivery_rel': deliv_rel,
            'workspace_rel': ws_rel,
            'summary': str(ret.get('conclusion') or ret.get('summary') or ret.get('notes') or '')[:400],
        }
        _write_json(stage / 'METADATA.json', meta)
        if fam_dir.exists():
            shutil.rmtree(fam_dir)
        stage.replace(fam_dir)
        updated.append(fam)

    index = rebuild_zoo_index(zoo_dir, mode=mode, metric=metric)
    return {
        'status': 'ok',
        'zoo_dir': str(zoo_dir),
        'updated_families': updated,
        'skipped_families': skipped,
        'total_families': index['family_count'],
        'best_value': index['best_value'],
        'index_json': str(zoo_dir / 'INDEX.json'),
        'index_md': str(zoo_dir / 'INDEX.md'),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Multi-Family Model Zoo exporter')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export', help='Export verified families from a run directory into a competition zoo')
    ex.add_argument('--run-dir', required=True)
    ex.add_argument('--zoo-dir', required=True)
    ex.add_argument('--mode', choices=['min', 'max'], default=None)
    ex.add_argument('--metric', default=None)
    ex.add_argument('--include-baseline', action='store_true')
    args = ap.parse_args(argv)
    res = export_run_to_zoo(
        args.run_dir, args.zoo_dir,
        metric_mode=args.mode, metric_name=args.metric,
        include_baseline=args.include_baseline,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
