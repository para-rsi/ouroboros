"""Comprehensive tests for E Agent cold-start `bootstrap` mode and `seal-lock-draft` helper (Item #220)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from e_agent.cli import main as cli_main
from e_agent.contracts import (
    BOOTSTRAP_PROPOSAL_SCHEMA,
    SMOKE_VERIFICATION_SCHEMA,
    VALIDATION_LOCK_DRAFT_SCHEMA,
    VALIDATION_LOCK_DRAFT_STATUS,
    ContractError,
    build_validation_lock_draft,
    sha256_file,
    strict_load_json,
    validate_bootstrap_proposal,
    validate_smoke_verification,
    validate_validation_lock_draft,
)
from e_agent.guard import (
    IsolationViolationError,
    ProtectedLockTamperError,
    Rule0ViolationError,
)
from e_agent.runner import (
    BUDGET_ENFORCED_MODE,
    AgentExecutionError,
    BudgetExceededError,
    run_e_agent_session,
)


def _write_stub_agent(path: Path, body: str) -> str:
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    return f"{sys.executable} {path}"


GOOD_BOOTSTRAP_STUB_SCRIPT = """
import json
import os
import subprocess
import sys
from pathlib import Path

from e_agent.contracts import BOOTSTRAP_PROPOSAL_SCHEMA, SMOKE_VERIFICATION_SCHEMA

out_dir = Path(os.environ["E_AGENT_OUT_DIR"])
e_run_id = os.environ["E_AGENT_RUN_ID"]
lane = os.environ["E_AGENT_LANE"]
task = os.environ["E_AGENT_TASK"]
ruler_id = os.environ["E_AGENT_RULER_ID"]

cand_dir = out_dir / "candidate"
cand_dir.mkdir(parents=True, exist_ok=True)
(cand_dir / "score_dev.py").write_text(
    "def score(y_true, y_pred):\\n    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)\\n",
    encoding="utf-8",
)
(cand_dir / "helpers").mkdir(exist_ok=True)
(cand_dir / "helpers" / "metric.py").write_text("METRIC_NAME = 'accuracy'\\n", encoding="utf-8")
# Simulate Python bytecode cache inside candidate/ (must be ignored by seal-lock-draft & host verifier)
(cand_dir / "__pycache__").mkdir(exist_ok=True)
(cand_dir / "__pycache__" / "score_dev.cpython-313.pyc").write_bytes(b"fake-pyc-bytes")

report_path = out_dir / "BOOTSTRAP_REPORT.md"
report_path.write_text(
    "# Cold-Start Bootstrap Report\\n- Read spec read-only.\\n- Ran positive/negative smoke checks.\\n",
    encoding="utf-8",
)

smoke_path = out_dir / "SMOKE_VERIFICATION.json"
smoke_doc = {
    "schema_version": SMOKE_VERIFICATION_SCHEMA,
    "e_run_id": e_run_id,
    "ruler_id": ruler_id,
    "passed": True,
    "command": ["python3", str(cand_dir / "score_dev.py"), "--smoke"],
    "exit_code": 0,
    "positive_control": {"passed": True, "score": 0.95},
    "negative_control": {"fail_closed_or_lower": True, "score": 0.20, "note": "shuffled predictions lower"},
    "determinism_checked": True,
    "evidence_summary": "Positive control scored 0.95; negative shuffled control dropped to 0.20; repeated runs identical.",
}
smoke_path.write_text(json.dumps(smoke_doc, indent=2), encoding="utf-8")

lock_draft_path = out_dir / "VALIDATION_LOCK_DRAFT.json"
subprocess.run(
    [
        sys.executable,
        "-m",
        "e_agent.cli",
        "seal-lock-draft",
        "--candidate-dir",
        str(cand_dir),
        "--out",
        str(lock_draft_path),
    ],
    check=True,
)

proposal = {
    "schema_version": BOOTSTRAP_PROPOSAL_SCHEMA,
    "e_run_id": e_run_id,
    "lane": lane,
    "task": task,
    "ruler_id": ruler_id,
    "candidate_dir": str(cand_dir),
    "report_path": str(report_path),
    "smoke_verification_path": str(smoke_path),
    "validation_lock_draft_path": str(lock_draft_path),
    "requires_human_signoff": True,
    "auto_activate": False,
    "protected_locks_untouched": True,
    "summary": "Cold-start accuracy ruler with positive/negative smoke verification.",
    "direction": "maximize",
    "metric_name": "accuracy",
    "external_anchor_count_n": 0,
}
(out_dir / "BOOTSTRAP_PROPOSAL.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")
"""


def test_bootstrap_full_pipeline_cli_and_lock_draft_sha256_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Full happy-path bootstrap via CLI: spec paths, seal-lock-draft, real SHA256 verification, receipt, and help parity."""
    spec_dir = tmp_path / "new_comp_spec"
    spec_dir.mkdir()
    (spec_dir / "PROTOCOL.md").write_text("# Metric: accuracy (maximize)\n", encoding="utf-8")
    extra_ro = tmp_path / "platform_contract.md"
    extra_ro.write_text("# Platform contract\n", encoding="utf-8")

    lock_file = tmp_path / "EXISTING_LOCK.json"
    lock_file.write_text('{"locked": true}\n', encoding="utf-8")
    lock_sha_before = sha256_file(lock_file)

    stub_cmd = _write_stub_agent(tmp_path / "stub_bootstrap_ok.py", GOOD_BOOTSTRAP_STUB_SCRIPT)
    out_dir = tmp_path / "isolated_runs" / "boot-demo"

    rc = cli_main(
        [
            "bootstrap",
            "--lane",
            "kaggle",
            "--task",
            "synth_new_comp",
            "--spec-path",
            str(spec_dir),
            "--read-only-path",
            str(extra_ro),
            "--protect-lock",
            str(lock_file),
            "--workspace-root",
            str(tmp_path / "isolated_runs"),
            "--ruler-id",
            "synth_new_comp-v1.0",
            "--out-dir",
            str(out_dir),
            "--timeout-sec",
            "30",
            "--agent-cmd",
            stub_cmd,
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "bootstrap"
    assert payload["lane"] == "kaggle"
    assert payload["task"] == "synth_new_comp"
    assert payload["ruler_id"] == "synth_new_comp-v1.0"
    assert payload["candidate_files_count"] == 2
    assert payload["protected_locks_untouched"] is True
    assert payload["requires_human_signoff"] is True
    assert payload["auto_activate"] is False
    assert payload["budget_enforced_mode"] == BUDGET_ENFORCED_MODE

    prompt_text = (out_dir / "E_PROMPT.md").read_text(encoding="utf-8")
    assert str(spec_dir.resolve()) in prompt_text
    assert str(extra_ro.resolve()) in prompt_text
    assert "seal-lock-draft" in prompt_text
    assert "synth_new_comp-v1.0" in prompt_text

    draft = strict_load_json(out_dir / "VALIDATION_LOCK_DRAFT.json")
    assert draft["schema_version"] == VALIDATION_LOCK_DRAFT_SCHEMA
    assert draft["status"] == VALIDATION_LOCK_DRAFT_STATUS
    assert draft["requires_human_signoff"] is True
    assert draft["auto_activate"] is False
    file_map = {row["path"]: row["sha256"] for row in draft["files"]}
    assert set(file_map.keys()) == {"helpers/metric.py", "score_dev.py"}
    assert file_map["score_dev.py"] == sha256_file(out_dir / "candidate" / "score_dev.py")
    assert file_map["helpers/metric.py"] == sha256_file(out_dir / "candidate" / "helpers" / "metric.py")

    # Dict format for `files` is also accepted by validate_validation_lock_draft.
    draft_dict_fmt = dict(draft)
    draft_dict_fmt["files"] = {row["path"]: row["sha256"] for row in draft["files"]}
    validate_validation_lock_draft(draft_dict_fmt, candidate_dir=out_dir / "candidate")

    receipt = strict_load_json(out_dir / "E_RUN_RECEIPT.json")
    assert receipt["status"] == "proposed"
    assert receipt["mode"] == "bootstrap"
    assert receipt["ruler_id"] == "synth_new_comp-v1.0"
    assert receipt["lock_draft_sha256_verified"] is True
    assert receipt["candidate_files_count"] == 2
    assert receipt["requires_human_signoff"] is True
    assert receipt["auto_activate"] is False
    assert sha256_file(lock_file) == lock_sha_before

    # Verify CLI entrypoint parity includes bootstrap and seal-lock-draft.
    pkg_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res_pkg = subprocess.run([sys.executable, "-m", "e_agent", "--help"], capture_output=True, text=True, env=env)
    res_cli = subprocess.run([sys.executable, "-m", "e_agent.cli", "--help"], capture_output=True, text=True, env=env)
    assert res_pkg.returncode == 0 and res_cli.returncode == 0
    assert res_pkg.stdout == res_cli.stdout
    assert "bootstrap" in res_cli.stdout and "seal-lock-draft" in res_cli.stdout


def test_lock_draft_tamper_missing_extra_and_symlink_escape_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Host mechanical SHA256 verifier rejects tampered hash, missing candidate file, extra draft file, and symlinks."""
    # Case 1: Candidate file modified AFTER seal-lock-draft -> hash mismatch fail-closed.
    tamper_after_seal = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + '\n(cand_dir / "score_dev.py").write_text("def score(a, b): return 0.0\\n", encoding="utf-8")\n'
    )
    cmd_tamper = _write_stub_agent(tmp_path / "stub_hash_tamper.py", tamper_after_seal)
    with pytest.raises(ContractError, match="sha256_mismatch"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="tamper_hash",
            out_dir=tmp_path / "out_hash_tamper",
            agent_cmd=cmd_tamper,
        )

    # Case 2: Extra unhashed file added to candidate/ after seal-lock-draft -> missing_in_draft fail-closed.
    unhashed_file_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + '\n(cand_dir / "unlisted.py").write_text("x = 1\\n", encoding="utf-8")\n'
    )
    cmd_unlisted = _write_stub_agent(tmp_path / "stub_unlisted.py", unhashed_file_script)
    with pytest.raises(ContractError, match="missing_in_draft"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="unlisted_cand",
            out_dir=tmp_path / "out_unlisted",
            agent_cmd=cmd_unlisted,
        )

    # Case 3: Extra nonexistent file claimed in VALIDATION_LOCK_DRAFT.json -> extra_in_draft fail-closed.
    extra_claim_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + """
draft = json.loads(lock_draft_path.read_text(encoding="utf-8"))
draft["files"].append({"path": "ghost.py", "sha256": "a" * 64})
lock_draft_path.write_text(json.dumps(draft, indent=2), encoding="utf-8")
"""
    )
    cmd_extra = _write_stub_agent(tmp_path / "stub_extra_claim.py", extra_claim_script)
    with pytest.raises(ContractError, match="extra_in_draft"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="extra_claim",
            out_dir=tmp_path / "out_extra_claim",
            agent_cmd=cmd_extra,
        )

    # Case 4: Symlink escape inside candidate/ -> fail-closed!
    outside_secret = tmp_path / "outside_target.txt"
    outside_secret.write_text("outside\n", encoding="utf-8")
    symlink_cand_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + f'\n(cand_dir / "escape.py").symlink_to(Path({str(outside_secret)!r}))\n'
    )
    cmd_symlink = _write_stub_agent(tmp_path / "stub_symlink_escape.py", symlink_cand_script)
    with pytest.raises(ContractError, match="Symlink"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="symlink_escape",
            out_dir=tmp_path / "out_symlink_escape",
            agent_cmd=cmd_symlink,
        )

    # Case 5: Symlink directory inside candidate/ -> fail-closed!
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "f.py").write_text("x = 1\n", encoding="utf-8")
    cand_dir_unit = tmp_path / "cand_symlink_dir"
    cand_dir_unit.mkdir()
    (cand_dir_unit / "a.py").write_text("a = 1\n", encoding="utf-8")
    (cand_dir_unit / "linked_dir").symlink_to(outside_dir)
    with pytest.raises(ContractError, match="Symlink directory"):
        build_validation_lock_draft(
            e_run_id="run-1",
            lane="kaggle",
            task="t1",
            ruler_id="t1-v1",
            candidate_dir=cand_dir_unit,
        )

    # Case 6: seal-lock-draft refuses writing VALIDATION_LOCK_DRAFT.json inside candidate_dir.
    clean_cand = tmp_path / "clean_cand"
    clean_cand.mkdir()
    (clean_cand / "score.py").write_text("print(1)\n", encoding="utf-8")
    rc_inside = cli_main(
        [
            "seal-lock-draft",
            "--e-run-id",
            "run-inside",
            "--lane",
            "kaggle",
            "--task",
            "t1",
            "--ruler-id",
            "t1-v1",
            "--candidate-dir",
            str(clean_cand),
            "--out",
            str(clean_cand / "VALIDATION_LOCK_DRAFT.json"),
        ]
    )
    assert rc_inside == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "IsolationViolationError"


def test_smoke_verification_and_report_strict_fail_closed(tmp_path: Path) -> None:
    """Reject missing/failed smoke verification, failed negative control, empty report, or report aliasing JSON."""
    # Missing SMOKE_VERIFICATION.json
    no_smoke_script = GOOD_BOOTSTRAP_STUB_SCRIPT + "\nsmoke_path.unlink()\n"
    with pytest.raises(ContractError, match="smoke_verification_path does not exist"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="no_smoke",
            out_dir=tmp_path / "out_no_smoke",
            agent_cmd=_write_stub_agent(tmp_path / "stub_no_smoke.py", no_smoke_script),
        )

    # passed=False
    bad_passed_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace('"passed": True,', '"passed": False,', 1)
    with pytest.raises(ContractError, match="passed=true"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="bad_passed",
            out_dir=tmp_path / "out_bad_passed",
            agent_cmd=_write_stub_agent(tmp_path / "stub_bad_passed.py", bad_passed_script),
        )

    # negative_control.fail_closed_or_lower=False
    bad_neg_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        '"fail_closed_or_lower": True', '"fail_closed_or_lower": False'
    )
    with pytest.raises(ContractError, match="negative_control.fail_closed_or_lower"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="bad_neg",
            out_dir=tmp_path / "out_bad_neg",
            agent_cmd=_write_stub_agent(tmp_path / "stub_bad_neg.py", bad_neg_script),
        )

    # Direct contract check: exit_code != 0, positive_control.passed=False, NaN score
    base_smoke = {
        "schema_version": SMOKE_VERIFICATION_SCHEMA,
        "e_run_id": "run-1",
        "ruler_id": "r-v1",
        "passed": True,
        "command": "python3 score.py",
        "exit_code": 0,
        "positive_control": {"passed": True, "score": 0.9},
        "negative_control": {"fail_closed_or_lower": True},
        "determinism_checked": True,
        "evidence_summary": "ok",
    }
    validate_smoke_verification(base_smoke)
    with pytest.raises(ContractError, match="exit_code"):
        validate_smoke_verification({**base_smoke, "exit_code": 1})
    with pytest.raises(ContractError, match="positive_control.passed"):
        validate_smoke_verification({**base_smoke, "positive_control": {"passed": False, "score": 0.9}})
    with pytest.raises(ContractError, match="finite"):
        validate_smoke_verification({**base_smoke, "positive_control": {"passed": True, "score": float("nan")}})

    # Empty BOOTSTRAP_REPORT.md
    empty_report_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        '"# Cold-Start Bootstrap Report\\n- Read spec read-only.\\n- Ran positive/negative smoke checks.\\n"',
        '"   \\n\\t "',
    )
    with pytest.raises(ContractError, match="report_path is empty"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="empty_report",
            out_dir=tmp_path / "out_empty_report",
            agent_cmd=_write_stub_agent(tmp_path / "stub_empty_report.py", empty_report_script),
        )

    # report_path aliasing SMOKE_VERIFICATION.json or BOOTSTRAP_PROPOSAL.json
    for alias_expr in ("str(smoke_path)", 'str(out_dir / "BOOTSTRAP_PROPOSAL.json")'):
        alias_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace('"report_path": str(report_path)', f'"report_path": {alias_expr}')
        slug = "alias_smoke" if "smoke_path" in alias_expr else "alias_prop"
        with pytest.raises(ContractError, match="independent file|Host-reserved"):
            run_e_agent_session(
                mode="bootstrap",
                lane="kaggle",
                task=slug,
                out_dir=tmp_path / f"out_{slug}",
                agent_cmd=_write_stub_agent(tmp_path / f"stub_{slug}.py", alias_script),
            )

    # Proposal auto_activate=True rejected
    bad_auto_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace('"auto_activate": False', '"auto_activate": True')
    with pytest.raises(ContractError, match="auto_activate=false"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="bad_auto",
            out_dir=tmp_path / "out_bad_auto",
            agent_cmd=_write_stub_agent(tmp_path / "stub_bad_auto.py", bad_auto_script),
        )

    # validate_bootstrap_proposal rejects path escaping out_dir
    outside_report = tmp_path / "outside_report.md"
    outside_report.write_text("# escaped\n", encoding="utf-8")
    escape_script = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        '"report_path": str(report_path)', f'"report_path": {str(outside_report)!r}'
    )
    with pytest.raises(ContractError, match="escapes isolated output directory"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="escape_report",
            out_dir=tmp_path / "out_escape_report",
            agent_cmd=_write_stub_agent(tmp_path / "stub_escape_report.py", escape_script),
        )


def test_bootstrap_rule0_and_spec_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Rule 0 blocks research/research_dev in bootstrap and seal-lock-draft; spec_path overlap/missing fail closed."""
    stub_cmd = _write_stub_agent(tmp_path / "stub_ok.py", GOOD_BOOTSTRAP_STUB_SCRIPT)
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    (spec_dir / "README.md").write_text("spec\n", encoding="utf-8")

    for bad_lane in ("research", "research_dev"):
        out_res = tmp_path / f"out_{bad_lane}"
        rc = cli_main(
            [
                "bootstrap",
                "--lane",
                bad_lane,
                "--task",
                "toy_new",
                "--spec-path",
                str(spec_dir),
                "--out-dir",
                str(out_res),
                "--agent-cmd",
                stub_cmd,
            ]
        )
        assert rc == 1
        assert json.loads(capsys.readouterr().out)["error_type"] == "Rule0ViolationError"
        assert not out_res.exists()

    # seal-lock-draft also enforces Rule 0
    cand = tmp_path / "cand_r0"
    cand.mkdir()
    (cand / "r.py").write_text("x = 1\n", encoding="utf-8")
    rc_seal_r0 = cli_main(
        [
            "seal-lock-draft",
            "--e-run-id",
            "run-r0",
            "--lane",
            "research",
            "--task",
            "toy",
            "--candidate-dir",
            str(cand),
            "--out",
            str(tmp_path / "draft_r0.json"),
        ]
    )
    assert rc_seal_r0 == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "Rule0ViolationError"

    # Nonexistent --spec-path fails closed before creating out_dir
    with pytest.raises(FileNotFoundError, match="Spec path does not exist"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="missing_spec",
            spec_paths=[tmp_path / "does_not_exist"],
            out_dir=tmp_path / "out_never",
            agent_cmd=stub_cmd,
        )
    assert not (tmp_path / "out_never").exists()

    # --out-dir inside --spec-path fails closed with IsolationViolationError
    with pytest.raises(IsolationViolationError, match="overlaps"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="overlap_spec",
            spec_paths=[spec_dir],
            out_dir=spec_dir / "sub_out",
            agent_cmd=stub_cmd,
        )


def test_bootstrap_lock_tamper_budget_timeout_recovery_and_secret_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All host guardrails work identically in bootstrap mode: lock tamper, budget cap, timeout recovery, secret redaction."""
    lock_file = tmp_path / "FORMAL_LOCK.json"
    lock_file.write_text('{"v": 1}\n', encoding="utf-8")

    # 1) Protected lock tampered -> BOOTSTRAP_PROPOSAL.INVALIDATED.json + TAMPER_VIOLATION.json
    tamper_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + f'\nPath({str(lock_file)!r}).write_text(\'{{"v": "hacked"}}\\n\', encoding="utf-8")\n'
    )
    out_tamper = tmp_path / "out_boot_tamper"
    with pytest.raises(ProtectedLockTamperError):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="boot_tamper",
            out_dir=out_tamper,
            protect_locks=[lock_file],
            agent_cmd=_write_stub_agent(tmp_path / "stub_boot_tamper.py", tamper_script),
        )
    assert not (out_tamper / "BOOTSTRAP_PROPOSAL.json").exists()
    assert (out_tamper / "BOOTSTRAP_PROPOSAL.INVALIDATED.json").is_file()
    assert (out_tamper / "TAMPER_VIOLATION.json").is_file()
    assert strict_load_json(out_tamper / "E_RUN_RECEIPT.json")["status"] == "tampered"

    # Restore lock file
    lock_file.write_text('{"v": 1}\n', encoding="utf-8")

    # 2) Budget exceeded -> BOOTSTRAP_PROPOSAL.INVALIDATED.json + BudgetExceededError
    over_budget_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + '\n(out_dir / "AGENT_COST_RECEIPT.json").write_text(json.dumps({"total_cost_usd": 25.0}), encoding="utf-8")\n'
    )
    out_budget = tmp_path / "out_boot_budget"
    with pytest.raises(BudgetExceededError):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="boot_budget",
            out_dir=out_budget,
            max_budget_usd=5.0,
            agent_cmd=_write_stub_agent(tmp_path / "stub_boot_budget.py", over_budget_script),
        )
    assert not (out_budget / "BOOTSTRAP_PROPOSAL.json").exists()
    assert (out_budget / "BOOTSTRAP_PROPOSAL.INVALIDATED.json").is_file()
    assert strict_load_json(out_budget / "E_RUN_RECEIPT.json")["status"] == "budget_exceeded"

    # 3) Timeout AFTER all valid bootstrap deliverables -> clean recovery
    timeout_ok_script = GOOD_BOOTSTRAP_STUB_SCRIPT + "\nimport time; time.sleep(5)\n"
    out_to_ok = tmp_path / "out_boot_timeout_ok"
    res_to = run_e_agent_session(
        mode="bootstrap",
        lane="kaggle",
        task="boot_timeout_ok",
        out_dir=out_to_ok,
        protect_locks=[lock_file],
        timeout_sec=1,
        agent_cmd=_write_stub_agent(tmp_path / "stub_boot_to_ok.py", timeout_ok_script),
    )
    assert res_to.timed_out_after_deliverables is True
    assert res_to.protected_locks_untouched is True
    rec_to = strict_load_json(out_to_ok / "E_RUN_RECEIPT.json")
    assert rec_to["status"] == "proposed"
    assert rec_to["timed_out_after_deliverables"] is True
    assert rec_to["lock_draft_sha256_verified"] is True

    # 4) Timeout with tampered hash -> fail closed (NOT recovered)
    timeout_bad_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + '\n(cand_dir / "score_dev.py").write_text("tampered\\n", encoding="utf-8")\n'
        + "import time; time.sleep(5)\n"
    )
    out_to_bad = tmp_path / "out_boot_timeout_bad"
    with pytest.raises(AgentExecutionError, match="timed out"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="boot_timeout_bad",
            out_dir=out_to_bad,
            timeout_sec=1,
            agent_cmd=_write_stub_agent(tmp_path / "stub_boot_to_bad.py", timeout_bad_script),
        )
    rec_to_bad = strict_load_json(out_to_bad / "E_RUN_RECEIPT.json")
    assert rec_to_bad["status"] == "timeout"
    assert rec_to_bad["timed_out_after_deliverables"] is False
    assert "sha256_mismatch" in rec_to_bad["timeout_recovery_error"]

    # 5) Secret redaction across CLI output & E_RUN_RECEIPT.json in bootstrap mode
    secret_val = "sk-bootstrap-secret-987654"
    env_file = tmp_path / "boot_secret.env"
    env_file.write_text(
        f'OPENAI_API_KEY="{secret_val}"\nHTTP_PROXY="http://buser:bpass999@127.0.0.1:17890"\n',
        encoding="utf-8",
    )
    echo_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + """
import sys
sys.stderr.write(f"debug proxy={os.environ['HTTP_PROXY']} key={os.environ['OPENAI_API_KEY']}\\n")
sys.stderr.flush()
"""
    )
    out_redact = tmp_path / "out_boot_redact"
    rc_redact = cli_main(
        [
            "bootstrap",
            "--lane",
            "kaggle",
            "--task",
            "boot_redact",
            "--out-dir",
            str(out_redact),
            "--env-file",
            str(env_file),
            "--agent-cmd",
            _write_stub_agent(tmp_path / "stub_boot_redact.py", echo_script),
        ]
    )
    assert rc_redact == 0
    cli_out = capsys.readouterr().out
    rec_text = (out_redact / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    assert "[REDACTED]" in json.loads(rec_text)["stderr_tail_excerpt"]
    for blob in (cli_out, rec_text):
        for forbidden in (secret_val, "bpass999", "buser:bpass999"):
            assert forbidden not in blob


# ---------------------------------------------------------------------------
# Item #220 Codex Cross-Review P1 Regression Tests (P1-1 .. P1-6)
# ---------------------------------------------------------------------------


def test_p1_1_host_reserved_paths_rejected(tmp_path: Path) -> None:
    """P1-1: Reject smoke_verification_path, validation_lock_draft_path, and report_path targeting Host-reserved files."""
    # Case A: validation_lock_draft_path targets E_RUN_RECEIPT.json (which Host writes right after validation)
    draft_to_receipt = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        'lock_draft_path = out_dir / "VALIDATION_LOCK_DRAFT.json"',
        'lock_draft_path = out_dir / "E_RUN_RECEIPT.json"',
    ).replace(
        '"-m",\n        "e_agent.cli",\n        "seal-lock-draft",\n        "--candidate-dir",\n        str(cand_dir),\n        "--out",\n        str(lock_draft_path),',
        '"-c",\n        "import json, os, sys; from e_agent.contracts import build_validation_lock_draft; '
        "d = build_validation_lock_draft(e_run_id=os.environ['E_AGENT_RUN_ID'], lane=os.environ['E_AGENT_LANE'], "
        "task=os.environ['E_AGENT_TASK'], ruler_id=os.environ['E_AGENT_RULER_ID'], candidate_dir=sys.argv[1]); "
        'open(sys.argv[2], \'w\').write(json.dumps(d))",\n        str(cand_dir),\n        str(lock_draft_path),',
    )
    with pytest.raises(ContractError, match="Host-reserved"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_1_draft_receipt",
            out_dir=tmp_path / "out_p1_1_draft",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_1_draft.py", draft_to_receipt),
        )

    # Case B: smoke_verification_path targets LOCK_SNAPSHOT_PRE.json
    smoke_to_pre = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        'smoke_path = out_dir / "SMOKE_VERIFICATION.json"',
        'smoke_path = out_dir / "LOCK_SNAPSHOT_PRE.json"',
    )
    with pytest.raises(ContractError, match="Host-reserved"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_1_smoke_pre",
            out_dir=tmp_path / "out_p1_1_smoke",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_1_smoke.py", smoke_to_pre),
        )

    # Case C: report_path targets E_PROMPT.md or agent_stdout.log
    for reserved_name in ("E_PROMPT.md", "agent_stdout.log"):
        report_to_reserved = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
            '"report_path": str(report_path)',
            f'"report_path": str(out_dir / {reserved_name!r})',
        )
        slug = reserved_name.replace(".", "_")
        with pytest.raises(ContractError, match="Host-reserved"):
            run_e_agent_session(
                mode="bootstrap",
                lane="kaggle",
                task=f"p1_1_{slug}",
                out_dir=tmp_path / f"out_p1_1_{slug}",
                agent_cmd=_write_stub_agent(tmp_path / f"stub_p1_1_{slug}.py", report_to_reserved),
            )


def test_p1_2_unreadable_subdir_and_pycache_symlink_fail_closed(tmp_path: Path) -> None:
    """P1-2: Unreadable subdirectory inside candidate/ and symlinks inside __pycache__ both fail closed."""
    # Subcase A: symlink hidden inside candidate/__pycache__/
    outside_target = tmp_path / "outside_cache_target.txt"
    outside_target.write_text("secret\n", encoding="utf-8")
    pycache_symlink_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + f'\n(cand_dir / "__pycache__" / "hidden_link.pyc").symlink_to(Path({str(outside_target)!r}))\n'
    )
    with pytest.raises(ContractError, match="Symlink file is forbidden inside __pycache__"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_2_pycache_link",
            out_dir=tmp_path / "out_p1_2_pycache",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_2_pycache.py", pycache_symlink_script),
        )

    # Subcase B: unreadable subdirectory inside candidate/ triggers os.walk(onerror=...) fail-closed
    if os.geteuid() != 0:
        cand_unreadable = tmp_path / "cand_unreadable"
        cand_unreadable.mkdir()
        (cand_unreadable / "score_dev.py").write_text("print(1)\n", encoding="utf-8")
        locked_sub = cand_unreadable / "secret_sub"
        locked_sub.mkdir()
        (locked_sub / "hidden.py").write_text("x = 1\n", encoding="utf-8")
        locked_sub.chmod(0o000)
        try:
            with pytest.raises(ContractError, match="Failed to traverse candidate_dir"):
                build_validation_lock_draft(
                    e_run_id="run-p1-2",
                    lane="kaggle",
                    task="p1_2_unreadable",
                    ruler_id="p1_2-v1",
                    candidate_dir=cand_unreadable,
                )
        finally:
            locked_sub.chmod(0o755)


def test_p1_3_primary_proposal_symlink_fail_closed(tmp_path: Path) -> None:
    """P1-3: Primary proposal file (BOOTSTRAP_PROPOSAL.json / VNEXT_PROPOSAL.json) as symlink fails closed & is never followed."""
    outside_proposal = tmp_path / "external_proposal.json"
    outside_proposal.write_text('{"secret_external": "do-not-read"}\n', encoding="utf-8")

    # Case A: BOOTSTRAP_PROPOSAL.json replaced with symlink to outside file -> fail-closed
    symlink_prop_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + f"""
prop_file = out_dir / "BOOTSTRAP_PROPOSAL.json"
prop_file.unlink()
prop_file.symlink_to(Path({str(outside_proposal)!r}))
"""
    )
    with pytest.raises(ContractError, match="Proposal file must not be a symlink"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_3_symlink_prop",
            out_dir=tmp_path / "out_p1_3_symlink",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_3_symlink.py", symlink_prop_script),
        )

    # Case B: Protected lock tamper + symlinked BOOTSTRAP_PROPOSAL.json -> external file never read or deleted!
    lock_file = tmp_path / "LOCK_P1_3.json"
    lock_file.write_text('{"v": 1}\n', encoding="utf-8")
    tamper_symlink_script = (
        symlink_prop_script
        + f'\nPath({str(lock_file)!r}).write_text(\'{{"v": "tampered"}}\\n\', encoding="utf-8")\n'
    )
    out_tamper = tmp_path / "out_p1_3_tamper"
    with pytest.raises(ProtectedLockTamperError):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_3_tamper_symlink",
            out_dir=out_tamper,
            protect_locks=[lock_file],
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_3_tamper.py", tamper_symlink_script),
        )
    assert outside_proposal.is_file()
    inv = strict_load_json(out_tamper / "BOOTSTRAP_PROPOSAL.INVALIDATED.json")
    assert inv.get("original_proposal_symlink_rejected") is True
    assert "do-not-read" not in json.dumps(inv)


def test_p1_4_seal_lock_draft_restricts_filename_to_validation_lock_draft(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-4: seal-lock-draft refuses writing any filename other than VALIDATION_LOCK_DRAFT.json (blocks overwriting formal lock)."""
    cand = tmp_path / "cand_p1_4"
    cand.mkdir()
    (cand / "score_dev.py").write_text("print(1)\n", encoding="utf-8")

    formal_lock = tmp_path / "VALIDATION_LOCK.json"
    formal_lock.write_text('{"formal": true}\n', encoding="utf-8")
    formal_sha_before = sha256_file(formal_lock)

    # Direct attempt to overwrite VALIDATION_LOCK.json -> fail-closed
    rc_formal = cli_main(
        [
            "seal-lock-draft",
            "--e-run-id",
            "run-p1-4",
            "--lane",
            "kaggle",
            "--task",
            "p1_4",
            "--ruler-id",
            "p1_4-v1",
            "--candidate-dir",
            str(cand),
            "--out",
            str(formal_lock),
        ]
    )
    assert rc_formal == 1
    err_formal = json.loads(capsys.readouterr().out)
    assert err_formal["error_type"] == "ContractError"
    assert "VALIDATION_LOCK_DRAFT.json" in err_formal["error"]
    assert sha256_file(formal_lock) == formal_sha_before

    # Symlink named VALIDATION_LOCK_DRAFT.json pointing at formal lock -> fail-closed
    symlink_draft = tmp_path / "VALIDATION_LOCK_DRAFT.json"
    symlink_draft.symlink_to(formal_lock)
    rc_sym = cli_main(
        [
            "seal-lock-draft",
            "--e-run-id",
            "run-p1-4",
            "--lane",
            "kaggle",
            "--task",
            "p1_4",
            "--ruler-id",
            "p1_4-v1",
            "--candidate-dir",
            str(cand),
            "--out",
            str(symlink_draft),
        ]
    )
    assert rc_sym == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "IsolationViolationError"
    assert sha256_file(formal_lock) == formal_sha_before


def test_p1_5_stdout_and_stderr_logs_redacted_before_disk_write(tmp_path: Path) -> None:
    """P1-5: Both agent_stdout.log and agent_stderr.log are redacted before persisting to disk (0 secret residue)."""
    secret_key = "sk-p1-5-log-secret-xyz789"
    proxy_pass = "p15proxypass"
    env_file = tmp_path / "p1_5.env"
    env_file.write_text(
        f'OPENAI_API_KEY="{secret_key}"\nHTTP_PROXY="http://p15user:{proxy_pass}@127.0.0.1:17890"\n',
        encoding="utf-8",
    )
    loud_script = (
        GOOD_BOOTSTRAP_STUB_SCRIPT
        + """
import sys
sys.stdout.write(f"stdout leak key={os.environ['OPENAI_API_KEY']} proxy={os.environ['HTTP_PROXY']}\\n")
sys.stdout.flush()
sys.stderr.write(f"stderr leak key={os.environ['OPENAI_API_KEY']} proxy={os.environ['HTTP_PROXY']}\\n")
sys.stderr.flush()
"""
    )
    out_dir = tmp_path / "out_p1_5"
    run_e_agent_session(
        mode="bootstrap",
        lane="kaggle",
        task="p1_5_logs",
        out_dir=out_dir,
        env_file=env_file,
        agent_cmd=_write_stub_agent(tmp_path / "stub_p1_5.py", loud_script),
    )
    stdout_log = (out_dir / "agent_stdout.log").read_text(encoding="utf-8")
    stderr_log = (out_dir / "agent_stderr.log").read_text(encoding="utf-8")
    receipt_log = (out_dir / "E_RUN_RECEIPT.json").read_text(encoding="utf-8")
    for text_blob in (stdout_log, stderr_log):
        assert "[REDACTED]" in text_blob
        assert "http://[REDACTED]@127.0.0.1:17890" in text_blob
    for text_blob in (stdout_log, stderr_log, receipt_log):
        for secret in (secret_key, proxy_pass, f"p15user:{proxy_pass}"):
            assert secret not in text_blob


def test_p1_6_raw_json_disguised_as_bootstrap_report_rejected(tmp_path: Path) -> None:
    """P1-6: Copying raw JSON object or array into BOOTSTRAP_REPORT.md fails closed."""
    json_obj_report = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        '"# Cold-Start Bootstrap Report\\n- Read spec read-only.\\n- Ran positive/negative smoke checks.\\n"',
        'json.dumps({"passed": True, "score": 0.95})',
    )
    with pytest.raises(ContractError, match="not raw JSON"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_6_json_obj",
            out_dir=tmp_path / "out_p1_6_obj",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_6_obj.py", json_obj_report),
        )

    json_arr_report = GOOD_BOOTSTRAP_STUB_SCRIPT.replace(
        '"# Cold-Start Bootstrap Report\\n- Read spec read-only.\\n- Ran positive/negative smoke checks.\\n"',
        'json.dumps(["smoke", "ok"])',
    )
    with pytest.raises(ContractError, match="not raw JSON"):
        run_e_agent_session(
            mode="bootstrap",
            lane="kaggle",
            task="p1_6_json_arr",
            out_dir=tmp_path / "out_p1_6_arr",
            agent_cmd=_write_stub_agent(tmp_path / "stub_p1_6_arr.py", json_arr_report),
        )

