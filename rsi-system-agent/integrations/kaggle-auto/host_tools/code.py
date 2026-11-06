#!/usr/bin/env python3
"""Read a public Kaggle notebook/script by ref and optional version.

Runs with the project Python (Kaggle SDK). The web-session reader is separate
because Playwright and the Kaggle SDK live in different environments.

The default output is a cell structure with short previews. ``--cell N`` returns
that cell's full source; ``--full`` returns every cell. A score badge is never
treated as execution evidence.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path


from rsi_agent.host_tools.sources import current_kernel_version, host_kaggle_api  # noqa: E402

CACHE = Path(os.environ.get('RSI_PUBLIC_CODE_CACHE', str(Path.home()/'.cache/rsi/public-code')))
PREVIEW = 300


def _safe(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '__', name)


def _metadata(folder):
    path = folder / 'kernel-metadata.json'
    if not path.is_file():
        return {}
    try:
        meta = json.loads(path.read_text())
    except ValueError:
        return {}
    return {
        'code_file': meta.get('code_file'),
        'language': meta.get('language'),
        'kernel_type': meta.get('kernel_type'),
        'dataset_sources': meta.get('dataset_sources') or [],
        'kernel_sources': meta.get('kernel_sources') or [],
        'model_sources': meta.get('model_sources') or [],
        'competition_sources': meta.get('competition_sources') or [],
        'enable_internet': meta.get('enable_internet'),
        'enable_gpu': meta.get('enable_gpu'),
        'machine_shape': meta.get('machine_shape'),
        'is_private': meta.get('is_private'),
    }


def _notebook_cells(path):
    try:
        notebook = json.loads(path.read_text())
    except ValueError:
        text = path.read_text(errors='replace')
        return [{'index': 0, 'cell_type': 'code', 'source': text,
                 'language': path.suffix.lstrip('.')}]
    cells = []
    for index, cell in enumerate(notebook.get('cells') or []):
        source = cell.get('source') or ''
        if isinstance(source, list):
            source = ''.join(source)
        cells.append({'index': index, 'cell_type': cell.get('cell_type', 'code'),
                      'source': source})
    return cells


def read_code(ref, version=None, cell=None, full=False):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', ref):
        raise ValueError('ref must be owner/kernel-slug')
    api = host_kaggle_api()
    requested = str(version) if version not in (None, '') else None
    resolved = requested or current_kernel_version(api, ref)
    cache_key = _safe(ref) + ('/v' + str(resolved) if resolved else '/unresolved-' + str(time.time_ns()))
    folder = CACHE / cache_key
    source_json = folder / 'SOURCE.json'
    if not source_json.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        target = f'{ref}/{resolved}' if resolved else ref
        api.kernels_pull(target, str(folder), metadata=True, quiet=True)
        sources = sorted([p for p in folder.iterdir() if p.suffix in ('.ipynb', '.py', '.R')])
        if not sources or not all(p.stat().st_size for p in sources):
            raise ValueError('No readable notebook or script returned')
        source_json.write_text(json.dumps({
            'ref': ref, 'requested_version': requested, 'resolved_version': resolved,
            'pulled_target': target, 'sources': [p.name for p in sources],
            'retrieved_epoch': __import__('time').time(),
        }, indent=1) + '\n')
    sources = sorted([p for p in folder.iterdir() if p.suffix in ('.ipynb', '.py', '.R')])
    cells = []
    for path in sources:
        if path.suffix == '.ipynb':
            file_cells = _notebook_cells(path)
        else:
            file_cells = [{'index': 0, 'cell_type': 'code',
                           'source': path.read_text(errors='replace')}]
        for item in file_cells:
            item['file'] = path.name
            cells.append(item)
    total = sum(len(item['source']) for item in cells)
    result = {
        'status': 'ok', 'ref': ref,
        'requested_version': requested, 'resolved_version': resolved,
        'version_binding': 'explicit_version' if requested else 'unverified_current_version',
        'score_role': 'not_attached',
        'execution_status': 'not_run',
        'source_files': [p.name for p in sources],
        'metadata': _metadata(folder),
        'total_chars': total,
        'cell_count': len(cells),
        'interpretation': {
            'score': 'No score is attached to this read. code_list scores are badges; '
                     'an explicit version binds code to a request, not to an execution.',
            'assets': 'dataset_sources/model_sources/kernel_sources are dependencies only. An asset with a '
                      'historical score in its name is not evidence that this notebook or '
                      'version produced that score.',
            'execution': 'not_run; reading source is not a reproduction.',
        },
    }
    if cell is not None:
        index = int(cell)
        if index < 0 or index >= len(cells):
            raise IndexError('cell index out of range: %d (cells=%d)' % (index, len(cells)))
        selected = cells[index]
        result['cell'] = {'index': selected['index'], 'file': selected['file'],
                          'cell_type': selected['cell_type'], 'chars': len(selected['source']),
                          'source': selected['source']}
        return result
    if full:
        result['source'] = '\n\n'.join(
            '# ==== %s cell %d (%s) ====\n%s' % (c['file'], c['index'], c['cell_type'], c['source'])
            for c in cells)
        result['truncated'] = len(result['source']) > 500000
        if result['truncated']:
            result['source'] = result['source'][:500000]
        return result
    result['cells'] = [{'index': c['index'], 'file': c['file'], 'cell_type': c['cell_type'],
                        'chars': len(c['source']), 'preview': c['source'][:PREVIEW]}
                       for c in cells]
    result['note'] = ('Structure only. Call again with cell=N for one complete cell, '
                      'or full=true for the whole source.')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('ref')
    parser.add_argument('--version')
    parser.add_argument('--cell', type=int)
    parser.add_argument('--full', action='store_true')
    a = parser.parse_args()
    import contextlib
    import io
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            out = read_code(a.ref, a.version, a.cell, a.full)
    except Exception as error:
        out = {'status': 'error', 'ref': a.ref, 'error_type': type(error).__name__,
               'error': str(error)[:500]}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out.get('status') == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
