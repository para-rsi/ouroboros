"""Competition-level modular local Git codebase & per-family branch archival.

Maintains a clean local-only Git repository (never adds remotes or pushes) per
competition so verified source code/config changes accumulate cleanly on
`exp/<family>` branches rather than scattering across ephemeral UUID directories.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

CODE_EXTENSIONS = {
    '.py', '.yaml', '.yml', '.json', '.md', '.sh', '.toml', '.txt', '.cfg', '.ini', '.sql',
}
SKIP_DIRS = {
    '.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
    'artifacts', 'control', 'venv', '.venv', 'candidates', 'node_modules',
}
SKIP_FILENAMES = {
    'RETURN.json', 'CANDIDATE_CHECKPOINT.json', 'GPU_REQUEST.json', 'GPU_RESPONSE.json',
    'GPU_CONTROL_REQUEST.json', 'GPU_CONTROL_RESPONSE.json', 'PUBLIC_ASSET_REQUEST.json',
    'PUBLIC_ASSET_RESPONSE.json', 'PUBLIC_SOURCE_REQUEST.json', 'PUBLIC_SOURCE_RESPONSE.json',
    'RESOURCE_REQUEST.json', 'RESOURCE_RESPONSE.json', 'MID_FEEDBACK.json',
}
MAX_CODE_FILE_BYTES = 512 * 1024  # 512 KB cap ensures datasets/weights never enter Git

DEFAULT_GITIGNORE = """# Never commit data, weights, caches, archives, or virtualenvs
*.csv
*.parquet
*.npz
*.npy
*.tif
*.tiff
*.nc
*.h5
*.hdf5
*.pt
*.pth
*.ckpt
*.safetensors
*.bin
*.onnx
*.engine
*.trt
*.zip
*.tar
*.tar.gz
*.tgz
*.whl
artifacts/
control/
venv/
.venv/
__pycache__/
*.pyc
"""


def _safe_branch_suffix(family: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '-', str(family or 'default').strip()).strip('.-')
    return cleaned[:64] or 'default'


def _git(repo_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ['git', '-C', str(repo_dir), '-c', 'user.name=RSI Auto Archive', '-c', 'user.email=rsi-local@localhost', *args]
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def init_competition_repo(repo_dir: Path | str, seed_dir: Path | str | None = None) -> dict[str, Any]:
    repo_dir = Path(repo_dir).resolve()
    repo_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / '.git').exists():
        _git(repo_dir, 'init', '-b', 'main')
        (repo_dir / '.gitignore').write_text(DEFAULT_GITIGNORE, encoding='utf-8')
        if seed_dir and Path(seed_dir).is_dir():
            _sync_code_files(Path(seed_dir), repo_dir)
        _git(repo_dir, 'add', '-A')
        _git(repo_dir, 'commit', '-m', 'chore: initialize local competition codebase')
    head = _git(repo_dir, 'rev-parse', 'HEAD').stdout.strip()
    return {'status': 'ready', 'repo_dir': str(repo_dir), 'main_commit': head}


def _sync_code_files(src: Path, dst: Path) -> int:
    src_resolved = src.resolve()
    # Remove tracked old code files inside dst (keeping .git and .gitignore)
    for child in list(dst.iterdir()):
        if child.name in ('.git', '.gitignore'):
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    copied = 0
    for root_s, dirs, files in os.walk(src_resolved, followlinks=False):
        root_p = Path(root_s)
        rel_root = root_p.relative_to(src_resolved)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith('.egg-info') and not (root_p / d).is_symlink()]
        for f in files:
            if f in SKIP_FILENAMES:
                continue
            fp = root_p / f
            if fp.is_symlink() or fp.suffix.lower() not in CODE_EXTENSIONS:
                continue
            try:
                if fp.stat().st_size > MAX_CODE_FILE_BYTES:
                    continue
            except OSError:
                continue
            target = dst / rel_root / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, target)
            copied += 1
    return copied


def commit_verified_family(
    repo_dir: Path | str,
    *,
    family: str,
    workspace_dir: Path | str,
    candidate_id: str,
    score: float,
    metric: str = 'score',
    summary: str = '',
) -> dict[str, Any]:
    repo_dir = Path(repo_dir).resolve()
    ws = Path(workspace_dir).resolve()
    if not ws.is_dir():
        return {'status': 'skipped', 'reason': f'workspace missing: {ws}'}
    init_competition_repo(repo_dir)
    branch = f'exp/{_safe_branch_suffix(family)}'
    branch_exists = _git(repo_dir, 'rev-parse', '--verify', f'refs/heads/{branch}', check=False).returncode == 0
    with tempfile.TemporaryDirectory(prefix='rsi-comp-wt-') as td:
        wt = Path(td) / 'wt'
        if branch_exists:
            _git(repo_dir, 'worktree', 'add', str(wt), branch)
        else:
            _git(repo_dir, 'worktree', 'add', '-b', branch, str(wt), 'main')
        try:
            copied = _sync_code_files(ws, wt)
            _git(wt, 'add', '-A')
            diff_check = _git(wt, 'diff', '--cached', '--name-only', check=False)
            changed = [ln for ln in diff_check.stdout.splitlines() if ln.strip()]
            if not changed:
                head = _git(wt, 'rev-parse', 'HEAD').stdout.strip()
                return {'status': 'unchanged', 'branch': branch, 'commit': head, 'copied_files': copied, 'changed_files': 0}
            msg = f'exp({family}): {candidate_id} {metric}={score:.6f}'
            if summary:
                msg += '\n\n' + summary.strip()[:300]
            _git(wt, 'commit', '-m', msg)
            head = _git(wt, 'rev-parse', 'HEAD').stdout.strip()
            return {'status': 'committed', 'branch': branch, 'commit': head, 'copied_files': copied, 'changed_files': len(changed)}
        finally:
            _git(repo_dir, 'worktree', 'remove', '--force', str(wt), check=False)


def export_run_to_repo(run_dir: Path | str, repo_dir: Path | str, *, zoo_dir: Path | str | None = None) -> dict[str, Any]:
    """Commit every verified family from a run (via zoo INDEX.json or direct STATE.json) onto exp/<family>."""
    from rsi_agent.model_zoo import _extract_eval_score, _read_json, _safe_family, is_better
    run_dir = Path(run_dir).resolve()
    repo_dir = Path(repo_dir).resolve()
    init_competition_repo(repo_dir)
    commits: list[dict[str, Any]] = []
    if zoo_dir and (Path(zoo_dir) / 'INDEX.json').is_file():
        idx = _read_json(Path(zoo_dir) / 'INDEX.json')
        metric = idx.get('metric', 'score')
        for fam in idx.get('families', []):
            ws_rel = fam.get('workspace_rel')
            if not ws_rel:
                continue
            ws_p = Path(zoo_dir) / ws_rel
            res = commit_verified_family(
                repo_dir,
                family=fam['family'],
                workspace_dir=ws_p,
                candidate_id=fam.get('candidate_id', ''),
                score=float(fam['value']),
                metric=metric,
                summary=fam.get('summary', ''),
            )
            commits.append({'family': fam['family'], **res})
        return {'status': 'ok', 'repo_dir': str(repo_dir), 'commits': commits}

    state = _read_json(run_dir / 'STATE.json')
    tasks = state.get('tasks') or {}
    cands = state.get('candidates') or []
    cand_list = list(cands.values()) if isinstance(cands, dict) else list(cands)
    sel_cfg = ((state.get('selection') or {}).get('evaluation') or {}).get('config') or {}
    mode = sel_cfg.get('mode', 'min')
    metric = sel_cfg.get('metric', 'score')
    best_by_fam: dict[str, tuple[float, dict]] = {}
    for c in cand_list:
        if not isinstance(c, dict) or c.get('source') == 'host_qualified_startpoint':
            continue
        ok, val, deliv_ok = _extract_eval_score(c, metric)
        if not ok or val is None or not deliv_ok:
            continue
        tid = c.get('task_id') or ''
        t_entry = tasks.get(tid) if isinstance(tasks, dict) else {}
        fam = _safe_family(c.get('family') or (t_entry.get('family') if isinstance(t_entry, dict) else None) or tid)
        if fam not in best_by_fam or is_better(val, best_by_fam[fam][0], mode):
            best_by_fam[fam] = (val, c)
    for fam, (val, c) in sorted(best_by_fam.items()):
        tid = c.get('task_id') or ''
        t_entry = tasks.get(tid) if isinstance(tasks, dict) else {}
        ws = t_entry.get('workspace') if isinstance(t_entry, dict) else None
        if not ws or not Path(ws).is_dir():
            continue
        ret = c.get('return') if isinstance(c.get('return'), dict) else {}
        res = commit_verified_family(
            repo_dir, family=fam, workspace_dir=ws,
            candidate_id=c.get('id') or tid, score=val, metric=metric,
            summary=str(ret.get('summary') or '')[:300],
        )
        commits.append({'family': fam, **res})
    return {'status': 'ok', 'repo_dir': str(repo_dir), 'commits': commits}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Competition modular Git repo helper')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export-run')
    ex.add_argument('--run-dir', required=True)
    ex.add_argument('--repo-dir', required=True)
    ex.add_argument('--zoo-dir', default=None)
    args = ap.parse_args(argv)
    print(json.dumps(export_run_to_repo(args.run_dir, args.repo_dir, zoo_dir=args.zoo_dir), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
