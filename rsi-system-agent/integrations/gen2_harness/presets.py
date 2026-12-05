"""Frozen runtime mounts and opt-in Pi resources."""
from dataclasses import dataclass
from pathlib import Path

RUNTIMES = Path('/mnt/zt/disk4/runtimes')
PI_ROOT = RUNTIMES / 'pi-1.8.0'
NODE_ROOT = RUNTIMES / 'node-v24.21.0'
ATOMIC_ROOT = RUNTIMES / 'rsi-skills-1.0.0/skills/atomic'
COMPETITION_ROOT = Path('/mnt/disk1/zengzhitao/rsi-lab/memory/competition/skills')
PI_COMMAND = ('/node/bin/node', '/pi-runtime/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js')
ATOMIC_SKILLS = (
    'rsi-validation-design', 'rsi-error-analysis', 'rsi-experiment-review',
    'rsi-artifact-check', 'rsi-input-snapshot', 'rsi-submission-contract-audit',
)
EXCLUDED_SKILLS = (
    'rsi-iterative-optimize', 'rsi-reproduce-baseline', 'rsi-solve-tabular-task', 'rsi-improve-solution',
)
COMPETITION_SKILLS = (
    'comp-combinatorial-search', 'comp-nlp-signal-agent', 'comp-retrieval-codecomp',
    'comp-tabular-metrics', 'comp-timeseries-control', 'comp-vision-geometry',
)
EXTENSION_GROUPS = {
    'custom-compaction': ('custom-compaction.ts', 'trigger-compact.ts'),
    'subagent': ('subagent/index.ts',),
    'truncated-tool': ('truncated-tool.ts',),
    'structured-output': ('structured-output.ts',),
    'protected-paths': ('protected-paths.ts', 'permission-gate.ts'),
}
EXTENSION_TOOLS = {
    '/pi-runtime/curated-extensions/subagent/index.ts': 'subagent',
    '/pi-runtime/curated-extensions/truncated-tool.ts': 'rg',
    '/pi-runtime/curated-extensions/structured-output.ts': 'structured_output',
}


@dataclass(frozen=True)
class PiPreset:
    tabular: bool = False
    competition_skills: tuple[str, ...] = ()
    extension_groups: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.tabular) is not bool:
            raise ValueError('Pi tabular selection must be boolean')
        for field, allowed in (('competition_skills', COMPETITION_SKILLS), ('extension_groups', EXTENSION_GROUPS)):
            selected = getattr(self, field)
            if isinstance(selected, str) or any(name not in allowed for name in selected) or len(set(selected)) != len(selected):
                raise ValueError(f'Pi {field} must contain distinct allowlisted names')
            object.__setattr__(self, field, tuple(selected))

    def resources(self):
        atomic = ATOMIC_SKILLS + (('rsi-tabular-modeling',) if self.tabular else ())
        mounts = {'node': NODE_ROOT, 'pi-runtime': PI_ROOT,
                  **{name: ATOMIC_ROOT / name for name in atomic},
                  **{name: COMPETITION_ROOT / name for name in self.competition_skills}}
        skills = tuple(f'/{name}/SKILL.md' for name in (*atomic, *self.competition_skills))
        extensions = tuple(f'/pi-runtime/curated-extensions/{entry}' for group in self.extension_groups
                           for entry in EXTENSION_GROUPS[group])
        return mounts, skills, extensions

    def excluded_roots(self):
        return (ATOMIC_ROOT / 'rsi-reproduce-baseline', ATOMIC_ROOT.parent / 'composite',
                *((ATOMIC_ROOT / 'rsi-tabular-modeling',) if not self.tabular else ()),
                *(COMPETITION_ROOT / name for name in COMPETITION_SKILLS if name not in self.competition_skills))
