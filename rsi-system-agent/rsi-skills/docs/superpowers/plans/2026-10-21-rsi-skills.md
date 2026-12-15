# RSI Skills Implementation Plan

> **For agentic workers:** Execute this plan task by task in the current session. Use independent behavioral skill testing as required by writing-skills; keep repository edits with the primary agent.

**Goal:** Publish a lightweight atomic/composite RSI skill library with whole-library installation.

**Architecture:** Markdown skills remain independent of the installer and the RSI runtime. A standard-library CLI validates sources, emits discovery metadata, and copies a complete version into an explicit runtime directory.

**Tech Stack:** Python 3.10+ standard library, POSIX shell wrapper, Markdown, GitHub Actions.

## Global Constraints

- Install all skills, load selected bodies progressively, allow multiple active skills.
- No network, credentials, runtime configuration edits, per-skill package manager, or runtime dependency in the installer.
- Five atomic skills, two composites, one entry skill; composites reference atomic skills only.
- Explicit target required; protect unrelated files and locally modified managed skills.
- System remains authoritative for scoring, budgets, hidden data and candidate selection.
- Record observed verification only; no invented performance or training statistics.

## Task 1: Installer contract and failing tests

**Files:** `tests/test_skills.py`, `scripts/skills.py`, `install.sh`.

**Interfaces:** `python3 scripts/skills.py [--source ROOT] check|list|install|uninstall`; `list --json`; `install --target PATH [--update]`; `uninstall --target PATH`.

- [x] Write subprocess tests using real temporary source and destination trees. Exercise full-library copying and flattened discovery, repeat installation, source updates, removed skills, collision rejection before writes, local modification protection, uninstall isolation, invalid skill references and symlink/path protection.
- [x] Run `python3 -m unittest discover -s tests -v`; confirm the tests fail because the CLI is missing.
- [x] Implement catalog validation and installation records. Use namespaced names and hashes for every skill file. Preflight every conflict before touching installed directories.
- [x] Implement install/update/uninstall with staging and rollback on ordinary filesystem exceptions; keep unrelated target files intact.
- [x] Run tests and CLI help, shell syntax and a temporary-directory install from a path containing spaces.

## Task 2: Skills and independent exercise

**Files:** `skills/entry/*/SKILL.md`, `skills/atomic/*/SKILL.md`, `skills/composite/*/SKILL.md`, `docs/validation.md`.

**Interfaces:** Standard single-line YAML `name` and `description`; installed references resolve by skill name. `list --json` and `.rsi-skills.json` expose each skill's kind, description, path and content hash.

- [x] Collect independent baseline action plans before authoring skills; preserve the distinction between already-correct model behavior and a demonstrated skill effect.
- [x] Write self-contained atomic methods, two one-level composites and a concise entry router. Distinguish generated claims from independent scores and missing evidence from zero cost.
- [x] Run `python3 scripts/skills.py check` and the standard skill-creator validator for every skill.
- [x] Ask an independent evaluator to use installed skills for the same offline scenarios. Inspect actual skill loading, composition and decision outputs; correct demonstrated gaps.
- [x] Record scenarios, observed outcomes and limitations in `docs/validation.md` without claiming model-training gains.

## Task 3: Documentation, CI and publication

**Files:** `README.md`, `CONTRIBUTING.md`, `LICENSE`, `docs/integration.md`, `.github/workflows/check.yml`, `.gitignore`.

- [x] Document exact install/update/uninstall commands, catalog shape, ownership rules and progressive loading. State that runtime discovery needs integration and that this repository does not modify rsi-system.
- [x] Add standard-library tests and source checks on Python 3.10 and 3.13 in CI. Smoke-install and uninstall the whole repository.
- [x] Review tracked files for secrets, machine-specific paths, placeholders and accidental generated artifacts; run the complete local verification again.
- [x] Initialize Git, commit, create private `aprilvkuo/rsi-skills`, and push `main` using the user's authorization.
- [x] Verify local HEAD equals the remote branch and read README and skill files from the remote. Report CI status only when observed.
