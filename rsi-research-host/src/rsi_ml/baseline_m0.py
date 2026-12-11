"""Prepare and verify the approved fixed-P, empty-M research view.

This does not convert old experiments. New runs get a fresh native context;
the existing P body is copied unchanged and no prior private history is mounted.
"""
import argparse
from pathlib import Path
import shutil
import uuid

from rsi_ml.io import load, save

ROOT = Path(__file__).resolve().parents[2]
MODE = 'fixed-p-empty-m-v1'
MODE_COV = 'fixed-p-empty-m-cov-v1'
MODE_COV2 = 'fixed-p-empty-m-cov2-v1'
MODE_P005 = 'fixed-p-empty-m-p005-v1'
MODE_P0051 = 'fixed-p-empty-m-p0051-v1'
MODE_P006 = 'fixed-p-empty-m-p006-v1'
MODE_P0071 = 'fixed-p-empty-m-p0071-v1'
PACKAGE = ROOT / 'control/baseline-completion-20261026/packages/p002-m000-research/skills/rsi-loop'
PACKAGES = {
    MODE: PACKAGE,
    MODE_COV: ROOT / 'control/baseline-completion-20261026/packages/p003-coverage-research/skills/rsi-loop',
    MODE_COV2: ROOT / 'control/baseline-completion-20261026/packages/p004-cov-patch/skills/rsi-loop',
    MODE_P005: ROOT / 'control/baseline-completion-20261026/packages/p005-validation-gate/skills/rsi-loop',
    MODE_P0051: ROOT / 'control/baseline-completion-20261026/packages/p0051-validation-gate/skills/rsi-loop',
    MODE_P006: ROOT / 'control/baseline-completion-20261026/packages/p006-public-baseline/skills/rsi-loop',
    MODE_P0071: ROOT / 'control/baseline-completion-20261026/packages/p0071-autonomy-evidence-m0/skills/rsi-loop',
}
PACKAGE_VERSIONS = {
    MODE: '0.3.0-research-m000',
    MODE_COV: '0.3.1-research-m000-cov',
    MODE_COV2: '0.3.0-research-m000',
    MODE_P005: '0.4.0-research-m000-p005',
    MODE_P0051: '0.4.1-research-m000-p0051',
    MODE_P006: '0.5.0-research-m000-p006',
    MODE_P0071: '0.6.1-m0-p007.1',
}
P_LABELS = {MODE_P0071: 'p007.1'}
P_ORIGINS = {
    MODE_P0071: 'human-authored full P7.1 candidate (0.6.1), frozen for the M0 view',
}


def p_label(mode):
    return P_LABELS.get(mode, 'p002')


def p_origin(mode):
    return P_ORIGINS.get(mode, 'generic human-authored initial research guide')
REGISTRY = ROOT / 'control/baseline-completion-20261026/M0_WORKSPACES.json'
LAUNCH_HOLD = ROOT / 'control/baseline-completion-20261026/LAUNCH_HOLD.json'


def required_for(workspace):
    """A registered M0 task cannot opt out by copying an old binding file."""
    workspace = Path(workspace).resolve()
    if REGISTRY.exists():
        if any(Path(row['workspace']).resolve() == workspace for row in load(REGISTRY)['workspaces']):
            return True
    path = workspace / 'control/SKILL_BINDING.json'
    return path.exists() and load(path).get('baseline_mode') in PACKAGES


def check_launch(workspace):
    workspace = Path(workspace).resolve()
    if REGISTRY.exists() and any(Path(row['workspace']).resolve() == workspace for row in load(REGISTRY)['workspaces']):
        hold = load(LAUNCH_HOLD)
        if not hold.get('new_launches_allowed') and workspace.name not in hold.get('admitted_workspaces', []):
            raise ValueError('M0 research launch is held: ' + hold['reason'])


def validate(workspace, *, session_id=None, readonly_extra=()):
    workspace = Path(workspace).resolve()
    binding = load(workspace / 'control/SKILL_BINDING.json')
    if (binding.get('baseline_mode') not in PACKAGES
            or binding.get('P') != p_label(binding.get('baseline_mode'))
            or binding.get('M') != 'm000-empty' or binding.get('active_memory_entries') != 0
            or binding.get('U') != 'disabled' or binding.get('updates_enabled') is not False):
        raise ValueError('M0 baseline binding differs from the approved condition')
    package = PACKAGES.get(binding.get('baseline_mode'), PACKAGE)
    expected = {str(p.relative_to(package)): p.read_bytes() for p in package.rglob('*') if p.is_file()}
    target = workspace / '.agents/skills/rsi-loop'
    files = list((workspace / '.agents').rglob('*'))
    if any(p.is_symlink() for p in files):
        raise ValueError('Use the frozen M0 copy, not linked skill or memory directories')
    actual = {str(p.relative_to(workspace / '.agents')): p.read_bytes() for p in files if p.is_file()}
    allowed = {'skills/rsi-loop/' + name: content for name, content in expected.items()}
    if actual != allowed:
        raise ValueError('M0 package changed or contains additional skill/memory files')
    if not ((target / 'references/INDEX.md').is_file() or (target / 'memory/INDEX.md').is_file()):
        raise ValueError('Missing empty memory index')
    if (workspace / 'history').is_symlink():
        raise ValueError('Private prior history must not be mounted into the M0 first round')
    native_id = binding['native_session_id']
    if session_id is not None and session_id != native_id:
        raise ValueError('Use the registered fresh M0 native session')
    logs = list((workspace / '.agent-home').rglob('*.jsonl'))
    if any(p.stem != native_id for p in logs):
        raise ValueError('Another native conversation is present in the M0 workspace')
    if not logs and (workspace / 'history').exists() and any((workspace / 'history').iterdir()):
        raise ValueError('A fresh M0 first round cannot start with prior history files')
    permitted_external = {(workspace / 'data').resolve(), (workspace / 'artifacts/deps').resolve()}
    for item in readonly_extra:
        source = Path(item['source'] if isinstance(item, dict) else item).resolve()
        if not source.is_relative_to(workspace) and source not in permitted_external:
            raise ValueError('Unreleased external mount in the M0 research context: ' + str(source))
    return {'P': binding['P'], 'M': binding['M'], 'active_memory_entries': 0,
            'U': 'disabled', 'native_session_id': native_id, 'package_files': sorted(expected)}


def install(workspace, mode=MODE):
    workspace = Path(workspace).resolve()
    package = PACKAGES.get(mode, PACKAGE)
    if (workspace / 'control/SKILL_BINDING.json').exists():
        return validate(workspace)
    agent_files = list((workspace / '.agents').rglob('*'))
    if any(p.is_file() or p.is_symlink() for p in agent_files):
        raise ValueError('Preserve the existing skill/memory package; prepare a new workspace')
    if (workspace / '.agent-home').is_symlink() or list((workspace / '.agent-home').rglob('*.jsonl')):
        raise ValueError('A fresh native context is required for the M0 baseline')
    if (workspace / 'history').is_symlink() or ((workspace / 'history').exists() and any((workspace / 'history').iterdir())):
        raise ValueError('Do not reuse a workspace containing private prior history')
    shutil.copytree(package, workspace / '.agents/skills/rsi-loop')
    binding = {'baseline_mode': mode, 'package_version': PACKAGE_VERSIONS.get(mode, '0.3.0-research-m000'),
               'P': p_label(mode), 'P_origin': p_origin(mode), 'M': 'm000-empty',
               'active_memory_entries': 0, 'U': 'disabled', 'updates_enabled': False,
               'native_session_id': str(uuid.uuid4()), 'private_prior_history_allowed': False}
    save(workspace / 'control/SKILL_BINDING.json', binding)
    save(workspace / 'control/BASELINE_INPUTS.json', {
        'baseline_mode': mode, 'p_label': p_label(mode), 'private_history_mounts': [],
        'allowed_origins': ['official_task_data', 'public_reference', 'runtime_interface', 'current_run_artifact'],
        'excluded': ['prior_memory_entries', 'prior_private_retrospectives', 'prior_private_models_or_code', 'prior_native_sessions'],
        'note': 'Old scores and task artifacts stay with the host; they are not injected into this first-round context.'})
    return validate(workspace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['install', 'check'])
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    import json
    print(json.dumps(install(args.workspace) if args.action == 'install' else validate(args.workspace)))


if __name__ == '__main__':
    main()
