"""Tier-2 static bundle contract validator for Kaggle Type C (kernels-only) submissions."""
from __future__ import annotations

import argparse
import ast
import json
import re
import zipfile
from pathlib import Path

from rsi_ml.io import save

EXCLUDED_NAMES = {
    '.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.agent-home', '.agents', '.claude', '.codex', '.engine',
    'artifacts', 'control', 'RETURN.json', 'TASK.json', '.mcp.json',
    'MID.json', 'MID_FEEDBACK.json', 'SAVE.json',
    'CANDIDATE_CHECKPOINT.json', 'CANDIDATE_CHECKPOINT.receipt.json',
}
ZERO_BYTE_ALLOWED_NAMES = {'__init__.py', '.gitkeep'}
TEXT_SCAN_EXTS = {'.py', '.ipynb', '.json', '.sh', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.txt', '.csv', '.tsv', '.md'}
COMPANION_TEXT_EXTS = {'.csv', '.tsv', '.md'}
MAX_TEXT_SCAN_BYTES = 32 * 1024 * 1024
MAX_COMPANION_TEXT_SCAN_BYTES = 8 * 1024 * 1024
IPYTHON_HELP_RE = re.compile(r'^[A-Za-z_][\w.]*\?\??$')


def _text_scan_limit(rel_name: str) -> int | None:
    ext = Path(rel_name).suffix.lower()
    if ext not in TEXT_SCAN_EXTS:
        return None
    return MAX_COMPANION_TEXT_SCAN_BYTES if ext in COMPANION_TEXT_EXTS else MAX_TEXT_SCAN_BYTES


def _strip_ipython_cell(source: str) -> tuple[str | None, str]:
    """Prepare a Jupyter code cell for ast.parse.

    For ``%%writefile <target>``, validates the body when target ends with ``.py``
    and skips AST parsing for non-Python files or shell/other cell magics.
    Line magics (``%...``, ``!...``) and bare help queries (``obj?``) are replaced
    with ``pass`` preserving indent.
    """
    lines = source.splitlines()
    first_nonempty = next((ln.strip() for ln in lines if ln.strip()), '')
    if first_nonempty.startswith('%%'):
        parts = first_nonempty.split()
        magic = parts[0]
        if magic == '%%writefile':
            target = next((p for p in parts[1:] if not p.startswith('-')), '')
            idx = next(i for i, ln in enumerate(lines) if ln.strip() == first_nonempty)
            body = '\n'.join(lines[idx + 1:])
            if target.endswith('.py'):
                return body, 'writefile_py'
            return None, 'writefile_other'
        return None, 'cell_magic'
    cleaned = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith(('%', '!')) or IPYTHON_HELP_RE.match(stripped):
            cleaned.append(ln[:len(ln) - len(stripped)] + 'pass')
        else:
            cleaned.append(ln)
    return '\n'.join(cleaned), 'python'


def _check_python_syntax(code_name: str, raw_bytes: bytes) -> None:
    text = raw_bytes.decode('utf-8')
    if code_name.endswith('.py'):
        ast.parse(text, filename=code_name)
        return
    if code_name.endswith('.ipynb'):
        nb = json.loads(text)
        cells = nb.get('cells')
        if not isinstance(cells, list):
            raise ValueError('Notebook missing cells list')
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict) or cell.get('cell_type') != 'code':
                continue
            src = cell.get('source', '')
            if isinstance(src, list):
                src = ''.join(src)
            py_src, _ = _strip_ipython_cell(str(src))
            if py_src is not None and py_src.strip():
                ast.parse(py_src, filename=f'{code_name}:cell[{idx}]')
        return
    raise ValueError(f'Unsupported code_file extension: {code_name}')


def _validate_metadata(meta: dict) -> str:
    if not isinstance(meta, dict):
        raise ValueError('kernel-metadata.json must be a JSON object')
    code_file = meta.get('code_file')
    if not isinstance(code_file, str) or not code_file.strip():
        raise ValueError('kernel-metadata.json missing code_file')
    if bool(meta.get('enable_internet', False)):
        raise ValueError('Type C offline bundle must set enable_internet=false')
    for field in ('dataset_sources', 'model_sources', 'kernel_sources', 'competition_sources'):
        val = meta.get(field)
        if val is not None and (not isinstance(val, list) or not all(isinstance(x, str) for x in val)):
            raise ValueError(f'kernel-metadata.json field {field} must be a list of strings')
    return code_file.strip()


def _scan_forbidden(rel_name: str, data: bytes, compiled: list[tuple[str, re.Pattern]]) -> None:
    limit = _text_scan_limit(rel_name)
    if not compiled or limit is None or len(data) > limit:
        return
    if b'\x00' in data[:8192]:
        return
    text = data.decode('utf-8', errors='replace')
    for raw, pat in compiled:
        if pat.search(text):
            raise ValueError(f'Forbidden pattern {raw!r} matched in {rel_name}')


def _collect_entries(candidate: Path) -> tuple[dict[str, tuple[int, bytes | None]], str, dict[str, Path]]:
    """Return map of posix_rel -> (size, bytes_if_text_under_cap), kernel prefix, and file paths."""
    entries: dict[str, tuple[int, bytes | None]] = {}
    file_paths: dict[str, Path] = {}
    if candidate.is_dir():
        root = candidate.resolve()
        for p in sorted(candidate.rglob('*')):
            rel_parts = p.relative_to(candidate).parts
            if any(part in EXCLUDED_NAMES for part in rel_parts):
                continue
            if p.is_symlink():
                if not p.exists():
                    raise ValueError(f'Broken symlink inside bundle: {p.relative_to(candidate).as_posix()}')
                if not p.resolve(strict=False).is_relative_to(root):
                    continue
            if not p.is_file():
                continue
            rel = p.relative_to(candidate).as_posix()
            sz = p.stat().st_size
            limit = _text_scan_limit(rel)
            data = p.read_bytes() if (limit is not None and sz <= limit) else None
            entries[rel] = (sz, data)
            file_paths[rel] = p
    elif candidate.is_file() and candidate.suffix.lower() == '.zip':
        with zipfile.ZipFile(candidate, 'r') as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = info.filename.lstrip('./')
                rel_parts = Path(rel).parts
                if any(part in EXCLUDED_NAMES for part in rel_parts):
                    continue
                sz = info.file_size
                limit = _text_scan_limit(rel)
                data = zf.read(info.filename) if (limit is not None and sz <= limit) else None
                entries[rel] = (sz, data)
    else:
        raise ValueError(f'Bundle candidate must be a directory or .zip archive: {candidate}')

    if 'kernel-metadata.json' in entries:
        prefix = ''
    elif 'notebook/kernel-metadata.json' in entries:
        prefix = 'notebook/'
    else:
        raise ValueError('Bundle lacks kernel-metadata.json (root or notebook/)')
    return entries, prefix, file_paths


def _load_baseline_metadata(baseline_ref: str | Path) -> dict:
    p = Path(baseline_ref)
    if p.is_dir():
        if (p / 'kernel-metadata.json').is_file():
            p = p / 'kernel-metadata.json'
        elif (p / 'notebook' / 'kernel-metadata.json').is_file():
            p = p / 'notebook' / 'kernel-metadata.json'
    if not p.is_file():
        raise ValueError(f'Baseline kernel-metadata.json not found: {baseline_ref}')
    data = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Baseline kernel-metadata.json must be a JSON object: {p}')
    return data


def _check_required_sources(meta: dict, baseline_meta: dict, *, require_gpu: bool = False) -> None:
    for field in ('kernel_sources', 'dataset_sources', 'model_sources'):
        expected = [str(x).strip() for x in (baseline_meta.get(field) or []) if str(x).strip()]
        if not expected:
            continue
        actual = {str(x).strip() for x in (meta.get(field) or []) if str(x).strip()}
        missing = [src for src in expected if src not in actual]
        if missing:
            preview = ', '.join(missing[:5])
            suffix = f' (+{len(missing) - 5} more)' if len(missing) > 5 else ''
            raise ValueError(
                f'Type C delivery dropped required SOTA {field} from startpoint: {preview}{suffix}'
            )
    if (require_gpu or bool(baseline_meta.get('enable_gpu', False))) and not bool(meta.get('enable_gpu', False)):
        raise ValueError('Type C delivery must keep enable_gpu=true matching SOTA startpoint')


def validate_type_c_bundle(
    candidate: str | Path,
    *,
    forbid_patterns: list[str] | None = None,
    require_sources_from: str | Path | None = None,
    require_gpu: bool = False,
) -> dict:
    path = Path(candidate)
    compiled = [(p, re.compile(p, re.I)) for p in (forbid_patterns or []) if p]
    try:
        entries, prefix, file_paths = _collect_entries(path)
        meta_rel = f'{prefix}kernel-metadata.json'
        _, meta_bytes = entries[meta_rel]
        meta = json.loads((meta_bytes or b'').decode('utf-8'))
        code_file = _validate_metadata(meta)
        if require_sources_from:
            baseline_meta = _load_baseline_metadata(require_sources_from)
            _check_required_sources(meta, baseline_meta, require_gpu=require_gpu)
        elif require_gpu and not bool(meta.get('enable_gpu', False)):
            raise ValueError('Type C delivery must set enable_gpu=true')
        code_rel = f'{prefix}{code_file}'
        if code_rel not in entries:
            raise ValueError(f'Declared code_file missing inside bundle: {code_rel}')
        code_sz, code_bytes = entries[code_rel]
        if code_sz <= 0:
            raise ValueError(f'Empty or unreadable code_file: {code_rel}')
        if code_bytes is None:
            if code_rel in file_paths:
                code_bytes = file_paths[code_rel].read_bytes()
            elif path.is_file() and path.suffix.lower() == '.zip':
                with zipfile.ZipFile(path, 'r') as zf:
                    code_bytes = zf.read(code_rel)
            else:
                raise ValueError(f'Empty or unreadable code_file: {code_rel}')
        _check_python_syntax(code_file, code_bytes)
        if compiled:
            text = code_bytes.decode('utf-8', errors='replace')
            for raw, pat in compiled:
                if pat.search(text):
                    raise ValueError(f'Forbidden pattern {raw!r} matched in {code_rel}')

        custom_files = 0
        for rel, (sz, data) in entries.items():
            if sz <= 0 and Path(rel).name not in ZERO_BYTE_ALLOWED_NAMES:
                raise ValueError(f'Empty file inside bundle: {rel}')
            if data is not None and rel != code_rel:
                _scan_forbidden(rel, data, compiled)
            if rel not in (meta_rel, code_rel):
                custom_files += 1
        return {
            'valid': True,
            'delivery_valid': 1,
            'code_file': code_rel,
            'kernel_type': str(meta.get('kernel_type') or ('notebook' if code_file.endswith('.ipynb') else 'script')),
            'custom_files': custom_files,
            'dataset_sources': len(meta.get('dataset_sources') or []),
            'model_sources': len(meta.get('model_sources') or []),
            'kernel_sources': len(meta.get('kernel_sources') or []),
            'error': None,
        }
    except Exception as exc:
        return {
            'valid': False,
            'delivery_valid': 0,
            'error': f'{type(exc).__name__}: {exc}',
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--forbid-pattern', action='append', default=[])
    ap.add_argument('--require-sources-from', type=Path, default=None)
    ap.add_argument('--require-gpu', action='store_true')
    args = ap.parse_args(argv)
    res = validate_type_c_bundle(
        args.candidate,
        forbid_patterns=args.forbid_pattern,
        require_sources_from=args.require_sources_from,
        require_gpu=args.require_gpu,
    )
    save(args.output, res)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
