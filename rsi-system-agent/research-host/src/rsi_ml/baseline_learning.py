"""Prepare and verify a learning round with non-empty M and an enabled U.

Unlike the M0 baseline view, a learning round starts from a named frozen
baseline, may read that baseline's own records, and binds the P/M/U versions
that the learning stage produced. It still gets a fresh native context and a
new workspace; it never mutates the baseline workspace.
"""
import argparse
import shutil
import uuid
from pathlib import Path

from rsi_ml.io import load, save

MODE = 'learning-pm-v1'
SKILL_REL = Path('skills/rsi-loop')
HISTORY_FILES = ('PROGRESS.md', 'EXPERIMENTS.jsonl', 'EXPERIMENTS.md', 'FINAL.json')
SOURCE_CANDIDATES = ('SOURCES.md', 'artifacts/notes/SOURCES.md')
LEGACY_AGENT_LINE = '独立M空，U关闭。仅官方数据/公开资料/本轮T与H；不得带入私有旧研究。'


def _fresh(workspace):
    if (workspace / 'control/SKILL_BINDING.json').exists():
        raise ValueError('A learning round needs a new workspace, not an existing binding')
    agent_files = [p for p in (workspace / '.agents').rglob('*') if p.is_file() or p.is_symlink()]
    if agent_files:
        raise ValueError('Preserve the existing skill/memory package; prepare a new workspace')
    if (workspace / '.agent-home').is_symlink() or list((workspace / '.agent-home').rglob('*.jsonl')):
        raise ValueError('A fresh native context is required for the learning round')
    if (workspace / 'history').is_symlink():
        raise ValueError('Do not mount a prior history directory through a symlink')
    if (workspace / 'history').exists() and any((workspace / 'history').iterdir()):
        raise ValueError('The learning round builds its own approved history view')


def _baseline_record(baseline_workspace, baseline_job):
    record = {'workspace': None, 'job': None, 'candidate': None, 'submission': None}
    copied = []
    if baseline_workspace:
        source = Path(baseline_workspace).resolve()
        record['workspace'] = str(source)
        for name in HISTORY_FILES:
            if (source / name).is_file():
                copied.append(name)
        for name in SOURCE_CANDIDATES:
            if (source / name).is_file():
                copied.append(name)
                break
        final = load(source / 'FINAL.json') if (source / 'FINAL.json').is_file() else {}
        record['candidate'] = final.get('candidate')
    if baseline_job:
        job = Path(baseline_job).resolve()
        record['job'] = str(job)
        result = load(job / 'RESULT.json') if (job / 'RESULT.json').is_file() else {}
        record['submission'] = result.get('submission')
        frozen = load(job / 'FROZEN_FINAL.json') if (job / 'FROZEN_FINAL.json').is_file() else {}
        record['candidate'] = record['candidate'] or frozen.get('candidate')
    record['copied_files'] = copied
    return record


def _rewrite_instructions(workspace, binding):
    """Make the task instructions agree with the learning binding."""
    line = ('学习轮：P=%s，M=%s（%s条），U=%s；仅官方数据/公开资料、本轮T/H和history/中指定基线；'
            '不得带入未绑定的私有旧研究。' % (binding['P'], binding['M'],
                                              binding['active_memory_entries'], binding['U']))
    agents = workspace / 'AGENTS.md'
    if agents.is_file():
        text = agents.read_text()
        if LEGACY_AGENT_LINE in text:
            text = text.replace(LEGACY_AGENT_LINE, line)
        else:
            text = text.replace('独立M空，U关闭', '学习轮：M/U 见下方绑定')
            if '## 学习轮绑定' not in text:
                text = text.rstrip() + '\n\n## 学习轮绑定\n- ' + line + '\n'
        agents.write_text(text)
    task = workspace / 'control/TASK.md'
    if task.is_file():
        text = task.read_text()
        if '## 学习轮输入' not in text:
            text = text.rstrip() + ('\n\n## 学习轮输入\n'
                                    '- 绑定 P=%s、M=%s（%s条）、U=%s。\n'
                                    '- 允许读取 history/BASELINE.json 与 history/baseline/ 中的指定基线记录与成绩；'
                                    '其他私有历史不得带入。\n'
                                    % (binding['P'], binding['M'], binding['active_memory_entries'], binding['U']))
            task.write_text(text)


def _clear_fresh_m0(workspace):
    binding_path = workspace / 'control/SKILL_BINDING.json'
    binding = load(binding_path)
    if not str(binding.get('baseline_mode', '')).startswith('fixed-p-empty-m-'):
        raise ValueError('Only a prepared, never-run M0 view can be replaced in place')
    if list((workspace / '.agent-home').rglob('*.jsonl')):
        raise ValueError('This workspace already has a native session; prepare a new one')
    if (workspace / 'history').exists() and any((workspace / 'history').iterdir()):
        raise ValueError('This workspace already has history; prepare a new one')
    shutil.rmtree(workspace / '.agents', ignore_errors=True)
    binding_path.unlink()
    (workspace / 'control/BASELINE_INPUTS.json').unlink(missing_ok=True)


def install(workspace, *, p_package, m_package, u_file=None, baseline_workspace=None,
            baseline_job=None, m_id=None, u_id=None, replace_fresh_m0=False):
    workspace = Path(workspace).resolve()
    p_package = Path(p_package).resolve()
    m_package = Path(m_package).resolve()
    u_file = Path(u_file).resolve() if u_file else None
    if not (p_package / SKILL_REL).is_dir():
        raise ValueError('P package has no skills/rsi-loop directory: %s' % p_package)
    if not (m_package / 'INDEX.md').is_file():
        raise ValueError('M package has no INDEX.md: %s' % m_package)
    if not baseline_workspace and not baseline_job:
        raise ValueError('A learning round must name its baseline workspace or job')
    if baseline_workspace and not Path(baseline_workspace).is_dir():
        raise ValueError('Baseline workspace does not exist: %s' % baseline_workspace)
    if baseline_job and not Path(baseline_job).is_dir():
        raise ValueError('Baseline job does not exist: %s' % baseline_job)
    if (workspace / 'control/SKILL_BINDING.json').exists():
        if not replace_fresh_m0:
            raise ValueError('A learning round needs a new workspace, not an existing binding')
        _clear_fresh_m0(workspace)
    _fresh(workspace)
    shutil.copytree(p_package / SKILL_REL, workspace / '.agents' / SKILL_REL)
    memory = workspace / '.agents' / SKILL_REL / 'memory'
    if memory.exists():
        shutil.rmtree(memory)
    shutil.copytree(m_package, memory)
    if u_file:
        shutil.copy2(u_file, workspace / '.agents' / SKILL_REL / 'references/learning.md')
    entries = [p for p in memory.rglob('*') if p.is_file() and p.name != 'INDEX.md']
    history = workspace / 'history'
    baseline = _baseline_record(baseline_workspace, baseline_job)
    if baseline_workspace:
        target = history / 'baseline'
        target.mkdir(parents=True, exist_ok=True)
        source = Path(baseline_workspace).resolve()
        for name in baseline['copied_files']:
            shutil.copy2(source / name, target / Path(name).name)
    save(history / 'BASELINE.json', baseline)
    binding = {
        'baseline_mode': MODE,
        'package_version': 'learning-pm-v1',
        'P': p_package.name,
        'P_origin': str(p_package),
        'M': m_id or m_package.name,
        'M_origin': str(m_package),
        'active_memory_entries': len(entries),
        'empty_memory_view': not entries,
        'U': u_id or ('enabled' if u_file else 'frozen'),
        'U_origin': str(u_file) if u_file else None,
        'updates_enabled': True,
        'private_prior_history_allowed': True,
        'baseline': baseline,
        'native_session_id': str(uuid.uuid4()),
        'p_package': str(p_package),
        'm_package': str(m_package),
        'u_file': str(u_file) if u_file else None,
    }
    save(workspace / 'control/SKILL_BINDING.json', binding)
    _rewrite_instructions(workspace, binding)
    job_path = workspace / 'control/JOB.json'
    if job_path.is_file():
        job = load(job_path)
        job.update({'baseline_mode': MODE, 'P': binding['P'], 'M': binding['M'], 'U': binding['U'],
                    'active_memory_entries': len(entries), 'updates_enabled': True})
        save(job_path, job)
    save(workspace / 'control/BASELINE_INPUTS.json', {
        'baseline_mode': MODE,
        'p_label': binding['P'],
        'm_label': binding['M'],
        'history_mounts': ['history/BASELINE.json', 'history/baseline'],
        'allowed_origins': ['official_task_data', 'public_reference', 'runtime_interface',
                            'current_run_artifact', 'named_baseline_history'],
        'excluded': ['other_private_histories', 'unapproved_memory_views'],
        'note': 'Only the named baseline records copied into history/ are approved prior evidence.',
    })
    return validate(workspace)


def validate(workspace):
    workspace = Path(workspace).resolve()
    binding = load(workspace / 'control/SKILL_BINDING.json')
    if binding.get('baseline_mode') != MODE:
        raise ValueError('Learning binding mode differs from the approved condition')
    if binding.get('U') in (None, '', 'disabled') or binding.get('updates_enabled') is not True:
        raise ValueError('A learning round must bind a U version and enable updates')
    if not binding.get('M'):
        raise ValueError('A learning round must bind an explicit M identity')
    baseline = binding.get('baseline') or {}
    if not (baseline.get('workspace') or baseline.get('job')):
        raise ValueError('A learning round must name and retain its baseline identity')
    if not (workspace / 'history/BASELINE.json').is_file():
        raise ValueError('A learning round must retain history/BASELINE.json')
    p_package = Path(binding['p_package'])
    m_package = Path(binding['m_package'])
    u_file = Path(binding['u_file']) if binding.get('u_file') else None
    expected = {}
    memory_prefix = str(SKILL_REL / 'memory') + '/'
    for path in (p_package / SKILL_REL).rglob('*'):
        if path.is_file():
            relative = str(path.relative_to(p_package))
            if relative.startswith(memory_prefix):
                continue
            expected[relative] = path
    for path in m_package.rglob('*'):
        if path.is_file():
            expected[str(SKILL_REL / 'memory' / path.relative_to(m_package))] = path
    if u_file:
        expected[str(SKILL_REL / 'references/learning.md')] = u_file
    agent_root = workspace / '.agents'
    files = [p for p in agent_root.rglob('*') if p.is_file() or p.is_symlink()]
    if any(p.is_symlink() for p in files):
        raise ValueError('Use the frozen learning copy, not linked skill or memory directories')
    actual = {str(p.relative_to(agent_root)): p.read_bytes() for p in files if p.is_file()}
    wanted = {name: path.read_bytes() for name, path in expected.items()}
    if actual != wanted:
        raise ValueError('Learning package changed or contains additional skill/memory files')
    entries = [p for p in (agent_root / SKILL_REL / 'memory').rglob('*')
               if p.is_file() and p.name != 'INDEX.md']
    if int(binding.get('active_memory_entries') or 0) != len(entries):
        raise ValueError('Learning binding memory count differs from the bound M view')
    if bool(binding.get('empty_memory_view')) != (len(entries) == 0):
        raise ValueError('Learning binding empty-memory flag differs from the bound M view')
    if (workspace / 'history').is_symlink() or any(p.is_symlink() for p in (workspace / 'history').rglob('*')):
        raise ValueError('History must be a plain copy, not a symlink')
    agents = workspace / 'AGENTS.md'
    if agents.is_file() and LEGACY_AGENT_LINE in agents.read_text():
        raise ValueError('Learning instructions still describe the M0 empty-M condition')
    return {'P': binding['P'], 'M': binding['M'], 'active_memory_entries': len(entries),
            'U': binding['U'], 'updates_enabled': True, 'native_session_id': binding['native_session_id'],
            'baseline': binding.get('baseline'), 'package_files': sorted(expected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['install', 'check'])
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--p-package', type=Path)
    parser.add_argument('--m-package', type=Path)
    parser.add_argument('--u-file', type=Path)
    parser.add_argument('--baseline-workspace', type=Path)
    parser.add_argument('--baseline-job', type=Path)
    parser.add_argument('--m-id')
    parser.add_argument('--u-id')
    parser.add_argument('--replace-fresh-m0', action='store_true',
                        help='Replace a prepared M0 view that has never run')
    args = parser.parse_args()
    if args.action == 'install':
        if not args.p_package or not args.m_package:
            parser.error('install requires --p-package and --m-package')
        result = install(args.workspace, p_package=args.p_package, m_package=args.m_package,
                         u_file=args.u_file, baseline_workspace=args.baseline_workspace,
                         baseline_job=args.baseline_job, m_id=args.m_id, u_id=args.u_id,
                         replace_fresh_m0=args.replace_fresh_m0)
    else:
        result = validate(args.workspace)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
