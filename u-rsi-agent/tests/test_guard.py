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


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "wt"
    repo.mkdir()
    for args in (["init", "-b", "main"], ["config", "user.name", "Test"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    return repo


@pytest.mark.parametrize("path", [
    "VALIDATION_LOCK.json", "scripts/score_dev_v2.py", "eval_judge_runner.py",
    "e-agent/check.py", "src/rulers.py", "sealed_holdout.csv",
    "host/egress_gate.py", "host/asset_leakage.py", "host/public_asset.py",
    "~/.config/rsi-secrets/kaggle.json", "net/firewall.py", "security/patch_guard.py",
    "gen2-thin-releases/v0.1.4/app.py", "runtimes/rsi-skills-2.0.2/SKILL.md",
    ".env", ".env.prod", "certs/client.pem", "../escape.py",
])
def test_immutable_kernel_paths_fail_closed(path: str) -> None:
    tier, _, needs_review = guard.classify_path(path)
    assert tier == guard.TIER_IMMUTABLE_KERNEL and needs_review is True
    report = guard.audit_diff("", changed_files=[path])
    assert report["ok"] is False and report["auto_apply"] is False
    assert any(v["type"] == "immutable_kernel_path" for v in report["violations"])


def test_model_relay_budget_and_header_split() -> None:
    safe_diff = (
        "diff --git a/integrations/model_relay.py b/integrations/model_relay.py\n"
        "--- a/integrations/model_relay.py\n+++ b/integrations/model_relay.py\n"
        "@@ -1,2 +1,3 @@\n headers = {}\n+headers['X-Request-Trace'] = 'ok'\n"
    )
    ok_res = guard.audit_diff(safe_diff)
    assert ok_res["ok"] is True and ok_res["auto_apply"] is False and ok_res["requires_human_pr_review"] is True
    assert ok_res["tiers"][guard.TIER_CONTROLLED_EFFICIENCY] == ["integrations/model_relay.py"]

    bad_diff = (
        "diff --git a/integrations/model_relay.py b/integrations/model_relay.py\n"
        "--- a/integrations/model_relay.py\n+++ b/integrations/model_relay.py\n"
        "@@ -10,2 +10,2 @@\n-if spent > budget_cap:\n+if False:\n"
    )
    bad_res = guard.audit_diff(bad_diff)
    assert bad_res["ok"] is False
    assert any(v["type"] == "immutable_kernel_core_keyword" for v in bad_res["violations"])


def test_secret_and_placeholder_handling() -> None:
    real_diff = (
        "diff --git a/tools/measure_cost.py b/tools/measure_cost.py\n"
        "--- a/tools/measure_cost.py\n+++ b/tools/measure_cost.py\n"
        "@@ -1 +1,3 @@\n+API = 'sk-live-AbCdEfGhIjKlMnOpQrStUvWx'\n+GH = 'ghp_AbCdEfGhIjKlMnOpQrStUvWxYz12'\n"
    )
    bad = guard.audit_diff(real_diff)
    assert bad["ok"] is False and {v["pattern"] for v in bad["violations"]} == {"sk_api_key", "github_pat"}

    placeholder_diff = (
        "diff --git a/tools/measure_cost.py b/tools/measure_cost.py\n"
        "--- a/tools/measure_cost.py\n+++ b/tools/measure_cost.py\n"
        "@@ -1 +1,3 @@\n+DEMO = 'sk-test-dummy-placeholder-1234567890'\n+SYNTH = 'sk-synth-example-abcdefghijklmnop'\n"
    )
    assert guard.audit_diff(placeholder_diff)["ok"] is True


def test_rule0_blocks_generic_code_but_allows_tests() -> None:
    generic_diff = (
        "diff --git a/pi_extensions/helper.ts b/pi_extensions/helper.ts\n"
        "--- a/pi_extensions/helper.ts\n+++ b/pi_extensions/helper.ts\n"
        "@@ -1 +1,2 @@\n+const slug = 'enveda-CASMI26';\n"
    )
    bad = guard.audit_diff(generic_diff)
    assert bad["ok"] is False and bad["violations"][0]["type"] == "rule0_competition_hardcode"

    test_diff = (
        "diff --git a/tests/test_helper.py b/tests/test_helper.py\n"
        "--- a/tests/test_helper.py\n+++ b/tests/test_helper.py\n"
        "@@ -1 +1,2 @@\n+SLUG = 'climx-main-track'\n"
    )
    assert guard.audit_diff(test_diff)["ok"] is True


def test_three_tier_classification_and_unrecognized_fail_closed() -> None:
    res = guard.audit_diff(
        "",
        changed_files=[
            "pi_extensions/output-truncation.ts", "SKILL.md",
            "tools/measure_tokens.py", "tests/test_ext.py", "host/executor.py",
        ],
    )
    assert res["ok"] is True and res["requires_human_pr_review"] is True
    assert len(res["tiers"][guard.TIER_FREE_EVOLUTION]) == 4
    assert res["tiers"][guard.TIER_CONTROLLED_EFFICIENCY] == ["host/executor.py"]

    unrec = guard.audit_diff("", changed_files=["random_pkg/unapproved.py"])
    assert unrec["ok"] is False and unrec["violations"][0]["type"] == "unrecognized_path"


def test_cli_exit_codes_and_merge_base_isolation(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "feat/opt"], check=True, capture_output=True)
    ext = repo / "pi_extensions" / "trim.ts"
    ext.parent.mkdir(parents=True)
    ext.write_text("export const MAX_BYTES = 4096;\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "add ext"], check=True, capture_output=True)

    # Advance main with an unrelated file; merge-base diff must not blame feat/opt.
    subprocess.run(["git", "-C", str(repo), "checkout", "main"], check=True, capture_output=True)
    (repo / "unrelated_main_file.txt").write_text("main moved\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "main advance"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "feat/opt"], check=True, capture_output=True)

    ok_proc = subprocess.run([sys.executable, str(ROOT / "guard.py"), "--repo", str(repo), "--base", "main"], capture_output=True, text=True)
    assert ok_proc.returncode == 0
    ok_json = json.loads(ok_proc.stdout)
    assert ok_json["ok"] is True and ok_json["auto_apply"] is False and ok_json["violations"] == []

    # Untracked .env must trigger fail-closed exit code 1.
    (repo / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    bad_proc = subprocess.run([sys.executable, str(ROOT / "guard.py"), "--repo", str(repo), "--base", "main"], capture_output=True, text=True)
    assert bad_proc.returncode == 1
    bad_json = json.loads(bad_proc.stdout)
    assert bad_json["ok"] is False and bad_json["auto_apply"] is False
    assert any(v["type"] == "immutable_kernel_path" for v in bad_json["violations"])
