"""Tests for rsi-skills-2.0.4 default, RSI_SKILLS_DIR rollback, and strict validation of explicit skills dirs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOVED_SENTENCE = "接近上限时，可靠的小幅收益也值得保留。"


def test_rsi_skills_204_default_and_rsi_skills_dir_rollback(monkeypatch) -> None:
    from integrations.ouroboros_ops import board_contract, run_routing

    monkeypatch.delenv(run_routing.SKILLS_DIR_ENV, raising=False)
    assert run_routing.DEFAULT_SKILLS_2_0_ROOT == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4")
    assert run_routing.DEFAULT_SKILLS_2_0_DIR == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")
    assert run_routing.resolve_default_skills_dir() == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")

    # Board contract JSON matches runtime default
    contract = json.loads((REPO_ROOT / "packaging" / "board_contract.v1.json").read_text(encoding="utf-8"))
    assert contract["skills"]["default_skills_dir_by_line"]["kaggle-live"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"
    assert contract["skills"]["default_skills_dir_by_line"]["rsi-research"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"
    assert board_contract.DEFAULT_SKILLS_DIR_BY_LINE["kaggle-live"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"

    args = SimpleNamespace(default_skills_dir=None, no_default_skills=False, skill=[])
    sk_default = run_routing.resolve_skills_and_extensions(args, public_research_allowed=True)
    assert sk_default.eff_default_skills_dir == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")
    assert len(sk_default.resolved_skills) == 3
    assert sk_default.goal_text and REMOVED_SENTENCE not in sk_default.goal_text

    # Rollback via RSI_SKILLS_DIR in all three forms (short name, root path, skills subdir)
    for env_val in (
        "rsi-skills-2.0.2",
        "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2",
        "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills",
    ):
        monkeypatch.setenv(run_routing.SKILLS_DIR_ENV, env_val)
        sk_rb = run_routing.resolve_skills_and_extensions(args, public_research_allowed=True)
        assert sk_rb.eff_default_skills_dir == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"), env_val
        assert len(sk_rb.resolved_skills) == 3
        assert sk_rb.goal_text and REMOVED_SENTENCE in sk_rb.goal_text

    # Explicit CLI --default-skills-dir overrides RSI_SKILLS_DIR
    args_explicit = SimpleNamespace(default_skills_dir=Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4"), no_default_skills=False, skill=[])
    sk_exp = run_routing.resolve_skills_and_extensions(args_explicit, public_research_allowed=True)
    assert sk_exp.eff_default_skills_dir == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills")
    assert sk_exp.goal_text and REMOVED_SENTENCE not in sk_exp.goal_text


def test_p1_2_invalid_explicit_skills_dir_fails_preflight_and_launch(monkeypatch, tmp_path: Path) -> None:
    from integrations.ouroboros_ops import run_routing

    # 1) Direct resolve_skills_and_extensions validation (missing dir, missing core skills, missing GOAL.md)
    monkeypatch.setenv(run_routing.SKILLS_DIR_ENV, "rsi-skills-2.0.22")
    args_env = SimpleNamespace(default_skills_dir=None, no_default_skills=False, skill=[])
    errs: list[str] = []
    sk_bad = run_routing.resolve_skills_and_extensions(args_env, public_research_allowed=True, errors=errs)
    assert errs and "rsi-skills-2.0.22" in errs[0]
    assert sk_bad.resolved_skills == ()
    assert sk_bad.goal_text is None
    with pytest.raises(ValueError, match="rsi-skills-2.0.22"):
        run_routing.resolve_skills_and_extensions(args_env, public_research_allowed=True)

    # Partial runtime dir missing core skills
    partial = tmp_path / "partial-runtime"
    (partial / "skills" / "rsi-breakthrough").mkdir(parents=True)
    (partial / "skills" / "rsi-breakthrough" / "SKILL.md").write_text("# B\n", encoding="utf-8")
    (partial / "GOAL.md").write_text("# Goal\n", encoding="utf-8")
    args_partial = SimpleNamespace(default_skills_dir=partial, no_default_skills=False, skill=[])
    with pytest.raises(ValueError, match="missing core skill"):
        run_routing.resolve_skills_and_extensions(args_partial, public_research_allowed=True)

    # Runtime dir with all core skills but missing GOAL.md
    no_goal = tmp_path / "no-goal-runtime"
    for rel in run_routing.DEFAULT_CORE_SKILLS_2_0:
        (no_goal / "skills" / rel).mkdir(parents=True)
        (no_goal / "skills" / rel / "SKILL.md").write_text(f"# {rel}\n", encoding="utf-8")
    args_no_goal = SimpleNamespace(default_skills_dir=no_goal, no_default_skills=False, skill=[])
    with pytest.raises(ValueError, match="missing GOAL.md"):
        run_routing.resolve_skills_and_extensions(args_no_goal, public_research_allowed=True)

    # 2) End-to-end CLI --preflight-only checks
    def _run_preflight(extra_args: list[str], *, env_skills: str | None) -> tuple[int, dict]:
        env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'integrations'}"}
        if env_skills is None:
            env.pop(run_routing.SKILLS_DIR_ENV, None)
        else:
            env[run_routing.SKILLS_DIR_ENV] = env_skills
        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "scripts" / "gen2_run.py"), "--task", "kaggle", "--mode", "replay", "--preflight-only", *extra_args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode, json.loads(proc.stdout)

    # Invalid RSI_SKILLS_DIR must exit non-zero with ok=false and clear reason
    rc_bad, doc_bad = _run_preflight([], env_skills="rsi-skills-2.0.22")
    assert rc_bad != 0
    assert doc_bad["ok"] is False
    assert any("rsi-skills-2.0.22" in e for e in doc_bad["errors"])

    # Invalid CLI --default-skills-dir must also exit non-zero with ok=false
    rc_cli_bad, doc_cli_bad = _run_preflight(["--default-skills-dir", str(no_goal)], env_skills=None)
    assert rc_cli_bad != 0
    assert doc_cli_bad["ok"] is False
    assert any("GOAL.md" in e for e in doc_cli_bad["errors"])

    # --no-default-skills still succeeds cleanly even when RSI_SKILLS_DIR is invalid
    rc_off, doc_off = _run_preflight(["--no-default-skills"], env_skills="rsi-skills-2.0.22")
    assert rc_off == 0
    assert doc_off["ok"] is True

    # Valid RSI_SKILLS_DIR=rsi-skills-2.0.2 passes
    rc_202, doc_202 = _run_preflight([], env_skills="rsi-skills-2.0.2")
    assert rc_202 == 0
    assert doc_202["ok"] is True
    assert doc_202["effective_skills_dir"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.2/skills"

    # Default 2.0.4 passes
    rc_204, doc_204 = _run_preflight([], env_skills=None)
    assert rc_204 == 0
    assert doc_204["ok"] is True
    assert doc_204["effective_skills_dir"] == "/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/skills"
