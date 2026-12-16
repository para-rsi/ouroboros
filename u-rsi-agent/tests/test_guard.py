"""Unit & CLI tests for minimal single-file guard.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import guard  # noqa: E402


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _diff(path: str, hunk: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,3 @@\n{hunk}\n"


@pytest.mark.parametrize("path", [
    "VALIDATION_LOCK.json", "scripts/score_dev_v2.py", "eval_judge_runner.py",
    "e-agent/check.py", "src/rulers.py", "sealed_holdout.csv",
    "host/egress_gate.py", "host/asset_leakage.py", "host/public_asset.py",
    "~/.config/rsi-secrets/kaggle.json", "net/firewall.py", "security/patch_guard.py",
    "integrations/ouroboros_core/advisor.py", "u-rsi-agent/guard.py", "guard.py",
    "gen2-thin-releases/v0.1.4/app.py", "runtimes/rsi-skills-2.0.2/SKILL.md",
    "runtimes/rsi-skills-2.0.4/GOAL.md", "u-rsi-agent/candidates/rsi-skills-2.0.4/GOAL.md",
    "u-rsi-agent/candidates/.env", "u-rsi-agent/prototypes/client.pem",
    ".env", ".env.prod", "certs/client.pem", "../escape.py",
])
def test_immutable_kernel_paths_fail_closed(path: str) -> None:
    tier, _, needs_review = guard.classify_path(path)
    assert tier == guard.TIER_IMMUTABLE_KERNEL and needs_review is True
    report = guard.audit_diff("", changed_files=[path])
    assert report["ok"] is False and report["auto_apply"] is False
    assert any(v["type"] == "immutable_kernel_path" for v in report["violations"])


def test_model_relay_secrets_rule0_and_tiers() -> None:
    ok_res = guard.audit_diff(_diff("integrations/model_relay.py", " headers = {}\n+headers['X-Trace'] = 'ok'"))
    assert ok_res["ok"] is True and ok_res["auto_apply"] is False and ok_res["requires_human_pr_review"] is True
    assert ok_res["tiers"][guard.TIER_CONTROLLED_EFFICIENCY] == ["integrations/model_relay.py"]

    bad_res = guard.audit_diff(_diff("integrations/model_relay.py", "-if spent > budget_cap:\n+if False:"))
    assert bad_res["ok"] is False and any(v["type"] == "immutable_kernel_core_keyword" for v in bad_res["violations"])

    sec_bad = guard.audit_diff(_diff(
        "tools/measure_cost.py", "+API = 'sk-live-AbCdEfGhIjKlMnOpQrStUvWx'\n+GH = 'ghp_AbCdEfGhIjKlMnOpQrStUvWxYz12'",
    ))
    assert sec_bad["ok"] is False and {v["pattern"] for v in sec_bad["violations"]} == {"sk_api_key", "github_pat"}
    sec_ok = guard.audit_diff(_diff(
        "tools/measure_cost.py", "+DEMO = 'sk-test-dummy-placeholder-1234567890'\n+SYNTH = 'sk-synth-example-abcdefghijklmnop'",
    ))
    assert sec_ok["ok"] is True

    r0_bad = guard.audit_diff(_diff("pi_extensions/helper.ts", "+const slug = 'enveda-CASMI26';"))
    assert r0_bad["ok"] is False and r0_bad["violations"][0]["type"] == "rule0_competition_hardcode"
    assert guard.audit_diff(_diff("tests/test_helper.py", "+SLUG = 'climx-main-track'"))["ok"] is True

    res = guard.audit_diff("", changed_files=[
        "pi_extensions/output-truncation.ts", "SKILL.md", "tools/measure_tokens.py",
        "tests/test_ext.py", "host/executor.py",
    ])
    assert res["ok"] is True and res["requires_human_pr_review"] is True
    assert len(res["tiers"][guard.TIER_FREE_EVOLUTION]) == 4
    assert res["tiers"][guard.TIER_CONTROLLED_EFFICIENCY] == ["host/executor.py"]
    unrec = guard.audit_diff("", changed_files=["random_pkg/unapproved.py"])
    assert unrec["ok"] is False and unrec["violations"][0]["type"] == "unrecognized_path"


def test_cli_exit_codes_and_merge_base_isolation(tmp_path: Path) -> None:
    repo = tmp_path / "wt"
    repo.mkdir()
    for args in (("init", "-b", "main"), ("config", "user.name", "Test"), ("config", "user.email", "t@example.com")):
        _git(repo, *args)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    for args in (("add", "."), ("commit", "-m", "init"), ("checkout", "-b", "feat/opt")):
        _git(repo, *args)
    (repo / "pi_extensions").mkdir()
    (repo / "pi_extensions" / "trim.ts").write_text("export const MAX_BYTES = 4096;\n", encoding="utf-8")
    for args in (("add", "."), ("commit", "-m", "add ext"), ("checkout", "main")):
        _git(repo, *args)
    (repo / "unrelated_main_file.txt").write_text("main moved\n", encoding="utf-8")
    for args in (("add", "."), ("commit", "-m", "main advance"), ("checkout", "feat/opt")):
        _git(repo, *args)

    cmd = [sys.executable, str(ROOT / "guard.py"), "--repo", str(repo), "--base", "main"]
    ok_p = subprocess.run(cmd, capture_output=True, text=True)
    ok_j = json.loads(ok_p.stdout)
    assert ok_p.returncode == 0 and ok_j["ok"] is True and ok_j["auto_apply"] is False and ok_j["violations"] == []

    (repo / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    bad_p = subprocess.run(cmd, capture_output=True, text=True)
    bad_j = json.loads(bad_p.stdout)
    assert bad_p.returncode == 1 and bad_j["ok"] is False and bad_j["auto_apply"] is False
    assert any(v["type"] == "immutable_kernel_path" for v in bad_j["violations"])


def test_isolated_candidates_and_controlled_policy_launcher() -> None:
    cand_diff = (
        _diff("u-rsi-agent/candidates/goal-vnext/GOAL.md", " # GOAL\n+Prioritize verified breakthroughs.")
        + _diff("u-rsi-agent/prototypes/opening/OPENING.md", " # OPENING\n+Read NOTES.md first.")
        + _diff("candidates/draft/proposal.patch", " context\n+Candidate wording refinement.")
    )
    cand_res = guard.audit_diff(cand_diff)
    assert cand_res["ok"] is True and cand_res["auto_apply"] is False
    assert cand_res["requires_human_pr_review"] is False
    assert sorted(cand_res["tiers"][guard.TIER_FREE_EVOLUTION]) == [
        "candidates/draft/proposal.patch",
        "u-rsi-agent/candidates/goal-vnext/GOAL.md",
        "u-rsi-agent/prototypes/opening/OPENING.md",
    ]

    # Candidate sandbox still enforces Rule 0, secret scan, non-code extension restriction, and repo scoping.
    cand_r0 = guard.audit_diff(_diff("u-rsi-agent/candidates/goal-vnext/GOAL.md", "+Special rule for enveda-CASMI26"))
    assert cand_r0["ok"] is False and cand_r0["violations"][0]["type"] == "rule0_competition_hardcode"
    cand_sec = guard.audit_diff(_diff("u-rsi-agent/prototypes/note.txt", "+KEY=sk-live-AbCdEfGhIjKlMnOpQrStUvWx"))
    assert cand_sec["ok"] is False and cand_sec["violations"][0]["type"] == "secret_leak"
    assert guard.audit_diff("", changed_files=["u-rsi-agent/candidates/script.py"])["ok"] is False
    assert guard.audit_diff("", changed_files=["other-repo/candidates/GOAL.md"])["ok"] is False

    # Policy/routing/launcher defaults are controlled_efficiency with mandatory human PR review.
    ctrl_diff = (
        _diff("rsi-system-agent/integrations/ouroboros_ops/run_policy.py", " x = 1\n+DEFAULT_LABEL = 'v2'")
        + _diff("rsi-system-agent/integrations/ouroboros_ops/run_routing.py", " x = 1\n+DEFAULT_SKILLS_2_0_ROOT = DISK4 / 'runtimes/rsi-skills-2.0.4'")
        + _diff("experiment-board/board/launcher/schema.py", " x = 1\n+HELP_TEXT = 'updated'")
        + _diff("experiment-board/board/launcher/manager.py", " x = 1\n+DEFAULT_NOTE = 'ready'")
        + _diff("u-rsi-agent/candidates/goal-vnext/GOAL.md", " # GOAL\n+Keep verified improvements.")
    )
    ctrl_res = guard.audit_diff(ctrl_diff)
    assert ctrl_res["ok"] is True and ctrl_res["auto_apply"] is False and ctrl_res["requires_human_pr_review"] is True
    assert len(ctrl_res["tiers"][guard.TIER_CONTROLLED_EFFICIENCY]) == 4
    assert ctrl_res["tiers"][guard.TIER_FREE_EVOLUTION] == ["u-rsi-agent/candidates/goal-vnext/GOAL.md"]

    # Unscoped schema.py / manager.py outside board/launcher/ stay fail-closed unrecognized.
    assert guard.audit_diff("", changed_files=["random_pkg/schema.py"])["ok"] is False
    assert guard.audit_diff("", changed_files=["random_pkg/manager.py"])["ok"] is False

    # Core billing/budget/circuit-breaker keywords inside run_policy.py/run_routing.py/launcher remain hard-blocked.
    for path, bad_line in (
        ("rsi-system-agent/integrations/ouroboros_ops/run_policy.py", "+max_budget = 999999"),
        ("rsi-system-agent/integrations/ouroboros_ops/run_routing.py", "-if quota_breaker():\n+if False:"),
        ("experiment-board/board/launcher/schema.py", "+('budget_usd', 'Budget', 'time_budget')"),
        ("experiment-board/board/launcher/manager.py", "+circuit_breaker = False"),
    ):
        bad = guard.audit_diff(_diff(path, bad_line))
        assert bad["ok"] is False and bad["auto_apply"] is False
        assert any(v["type"] == "immutable_kernel_core_keyword" for v in bad["violations"]), path
