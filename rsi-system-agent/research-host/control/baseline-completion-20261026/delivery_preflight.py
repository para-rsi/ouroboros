"""Launch-time delivery preflight.

Catches the failure classes that used to surface only after 8-12h of research:
unknown competition alias, missing sample submission, uncreatable output parent,
and a TASK contract that never spells out the FINAL keys the runner reads.
"""
from pathlib import Path
import json


def check(spec, workspace):
    from delivery_formats import known_task, normalize_task

    workspace = Path(workspace)
    issues, warnings = [], []
    publication = spec.get('publication')
    task = spec.get('delivery_task') or spec.get('task') or ''

    if publication not in ('notebook', '3lc'):
        if not known_task(task):
            issues.append('no delivery validator for task %r (normalized %r)'
                          % (task, normalize_task(task)))
        data = workspace / 'data'
        if normalize_task(task) not in ('filament','mi') and (not data.is_dir() or not any(data.rglob('sample_submission*'))):
            issues.append('data/sample_submission* is missing; delivery format cannot be checked')
        if not spec.get('output_filename'):
            issues.append('output_filename is empty')
        for parent in (workspace / 'host-delivery', workspace / 'artifacts' / 'host-delivery'):
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                issues.append('cannot create output parent %s: %s' % (parent, type(error).__name__))

    if publication == 'notebook':
        env_path = workspace / 'control/SCORING_ENV.json'
        try:
            env = json.loads(env_path.read_text())
        except Exception:
            env = {}
        if env.get('status') not in ('defined', 'observed'):
            issues.append('notebook SCORING_ENV.json missing or unset')
        else:
            runtime = env.get('observed_runtime') or {}
            cap = int(runtime.get('vram_mib_per_gpu') or 0) * max(1, int(runtime.get('gpu_count') or 0))
            smoke_path = workspace / 'control/SMOKE.json'
            try:
                smoke = json.loads(smoke_path.read_text())
            except Exception:
                smoke = {}
            if env.get('require_smoke') and smoke.get('status') != 'passed':
                warnings.append('SMOKE.json is not passed; delivery will require it')
            elif env.get('require_smoke') and cap and int(smoke.get('peak_gpu_mib') or 0) > cap:
                issues.append('smoke peak exceeds scoring VRAM')
            meta_path = workspace / 'platform-kernel/kernel-metadata.json'
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text())
                except Exception:
                    meta = {}
                want = env.get('kernel_metadata_value')
                if want and meta.get('machine_shape') != want:
                    issues.append('kernel machine_shape %r != scoring env %r'
                                  % (meta.get('machine_shape'), want))
                if 'internet' in env and bool(meta.get('enable_internet')) != bool(env.get('internet')):
                    issues.append('kernel enable_internet differs from scoring env')

    task_md = workspace / 'control/TASK.md'
    if task_md.is_file() and publication not in ('notebook', '3lc'):
        text = task_md.read_text(errors='replace')
        for key in ('candidate', 'replay_argv', 'development_evidence', 'source_references'):
            if key not in text:
                warnings.append('TASK.md does not spell out FINAL.%s' % key)
    return issues, warnings
