"""High-density unit & end-to-end tests for E Agent bootstrap and seal-lock-draft workflows."""
from __future__ import annotations

import json, os, shlex, stat, subprocess, sys
from pathlib import Path
from typing import Any
import pytest

from e_agent.cli import main as cli_main
from e_agent.contracts import (
    BOOTSTRAP_PROPOSAL_SCHEMA, ContractError, SMOKE_VERIFICATION_SCHEMA,
    VALIDATION_LOCK_DRAFT_SCHEMA, VALIDATION_LOCK_DRAFT_STATUS, atomic_write_json,
    build_validation_lock_draft, scan_candidate_files, sha256_file, strict_load_json,
    validate_bootstrap_proposal, validate_smoke_verification, validate_validation_lock_draft,
)
from e_agent.guard import IsolationViolationError, Rule0ViolationError
from e_agent.runner import run_e_agent_session

BOOT_STUB = """#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
from e_agent.contracts import atomic_write_json, SMOKE_VERIFICATION_SCHEMA, BOOTSTRAP_PROPOSAL_SCHEMA
out, cdir = Path(os.environ["E_AGENT_OUT_DIR"]), Path(os.environ["E_AGENT_OUT_DIR"]) / "candidate"
cdir.mkdir(parents=True, exist_ok=True)
(cdir / "eval_ruler.py").write_text("def score(): return 0.85\\n", encoding="utf-8")
(cdir / "data_split.json").write_text('{"folds": 5}\\n', encoding="utf-8")
drf, smk, rep = out / "VALIDATION_LOCK_DRAFT.json", out / "SMOKE_VERIFICATION.json", out / "BOOTSTRAP_REPORT.md"
subprocess.run([sys.executable, "-m", "e_agent.cli", "seal-lock-draft", "--candidate-dir", str(cdir), "--out", str(drf)], check=True)
atomic_write_json(smk, {
    "schema_version": SMOKE_VERIFICATION_SCHEMA, "e_run_id": os.environ["E_AGENT_RUN_ID"], "ruler_id": os.environ["E_AGENT_RULER_ID"],
    "command": ["python3", "eval_ruler.py"], "exit_code": 0, "passed": True, "determinism_checked": True,
    "positive_control": {"passed": True, "score": 0.85}, "negative_control": {"fail_closed_or_lower": True, "score": 0.12},
    "evidence_summary": "positive > negative and deterministic",
})
rep.write_text("# Bootstrap Report\\nAll checks passed.\\n", encoding="utf-8")
prop = {
    "schema_version": BOOTSTRAP_PROPOSAL_SCHEMA, "e_run_id": os.environ["E_AGENT_RUN_ID"], "lane": os.environ["E_AGENT_LANE"],
    "task": os.environ["E_AGENT_TASK"], "ruler_id": os.environ["E_AGENT_RULER_ID"], "candidate_dir": str(cdir),
    "report_path": str(rep), "smoke_verification_path": str(smk), "validation_lock_draft_path": str(drf),
    "requires_human_signoff": True, "auto_activate": False, "protected_locks_untouched": True,
}
pp = Path(os.environ["E_AGENT_PROPOSAL_PATH"])
if os.environ.get("BOOT_SYMLINK_PROP"):
    atomic_write_json(out / "real_prop.json", prop)
    pp.symlink_to(out / "real_prop.json")
else:
    atomic_write_json(pp, prop)
"""

def _boot_stub(path: Path) -> str:
    path.write_text(BOOT_STUB, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"

def _mk_cand(tmp_path: Path) -> Path:
    cdir = tmp_path / "candidate"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "eval.py").write_text("print(1)\n", encoding="utf-8")
    (cdir / "cfg.json").write_text('{"k": 1}\n', encoding="utf-8")
    return cdir

def _mk_smoke(run_id: str = "r1", rid: str = "demo-v1", **ov: Any) -> dict[str, Any]:
    doc = {
        "schema_version": SMOKE_VERIFICATION_SCHEMA, "e_run_id": run_id, "ruler_id": rid,
        "command": "python3 eval.py", "exit_code": 0, "passed": True, "determinism_checked": True,
        "positive_control": {"passed": True, "score": 0.9},
        "negative_control": {"fail_closed_or_lower": True, "score": 0.1},
        "evidence_summary": "ok",
    }
    return {**doc, **ov}


def test_bootstrap_full_cli_pipeline_and_symlink_prop_reject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    spec, ro, lock = tmp_path / "SPEC.md", tmp_path / "data", tmp_path / "LOCK.json"
    spec.write_text("# Task spec\n", encoding="utf-8")
    ro.mkdir()
    (ro / "train.csv").write_text("id,y\n1,0\n", encoding="utf-8")
    lock.write_text('{"v": 0}\n', encoding="utf-8")
    sha0, cmd, out = sha256_file(lock), _boot_stub(tmp_path / "boot.py"), tmp_path / "ws" / "boot1"

    rc = cli_main(["bootstrap", "--lane", "kaggle", "--task", "new_comp", "--spec-path", str(spec), "--read-only-path", str(ro),
                   "--protect-lock", str(lock), "--out-dir", str(out), "--workspace-root", str(tmp_path / "ws"),
                   "--ruler-id", "new_comp-v1.0", "--agent-cmd", cmd])
    res = json.loads(capsys.readouterr().out)
    assert rc == 0 and res["ruler_id"] == "new_comp-v1.0" and res["candidate_files_count"] == 2
    assert "prediction_file" not in res and res["auto_activate"] is False and sha256_file(lock) == sha0
    assert strict_load_json(out / "E_RUN_RECEIPT.json")["lock_draft_sha256_verified"] is True

    with pytest.raises(FileNotFoundError, match="Spec path does not exist"):
        run_e_agent_session(mode="bootstrap", lane="kaggle", task="t", out_dir=tmp_path / "ws" / "b_miss", spec_paths=[tmp_path / "no.md"], agent_cmd=cmd)
    monkeypatch.setenv("BOOT_SYMLINK_PROP", "1")
    with pytest.raises(ContractError, match="Proposal file must not be a symlink"):
        run_e_agent_session(mode="bootstrap", lane="kaggle", task="t", out_dir=tmp_path / "ws" / "b_sym", spec_paths=[spec], agent_cmd=cmd)


def test_seal_lock_draft_cli_guards_and_env_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    cdir = _mk_cand(tmp_path)
    out_ok = tmp_path / "VALIDATION_LOCK_DRAFT.json"

    # Env fallback + happy path
    for k, v in (("E_AGENT_RUN_ID", "r-env"), ("E_AGENT_LANE", "kaggle"), ("E_AGENT_TASK", "t1")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("E_AGENT_RULER_ID", raising=False)
    assert cli_main(["seal-lock-draft", "--candidate-dir", str(cdir), "--out", str(out_ok)]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["ruler_id"] == "t1-v1" and j["status"] == VALIDATION_LOCK_DRAFT_STATUS and j["files_count"] == 2

    # Wrong filename, inside candidate_dir, symlink --out, Rule 0 research lane
    for bad_out, extra, expect in (
        (tmp_path / "WRONG.json", [], "VALIDATION_LOCK_DRAFT.json"),
        (cdir / "VALIDATION_LOCK_DRAFT.json", [], "IsolationViolationError"),
        (tmp_path / "sym" / "VALIDATION_LOCK_DRAFT.json", [], "symlink"),
        (tmp_path / "r0" / "VALIDATION_LOCK_DRAFT.json", ["--lane", "research"], "Rule0ViolationError"),
    ):
        if bad_out.parent.name == "sym":
            bad_out.parent.mkdir(exist_ok=True)
            bad_out.symlink_to(out_ok)
        assert cli_main(["seal-lock-draft", "--candidate-dir", str(cdir), "--out", str(bad_out), *extra]) == 1
        assert expect in capsys.readouterr().out


def test_scan_candidate_files_and_lock_draft_fail_closed(tmp_path: Path) -> None:
    cdir = _mk_cand(tmp_path)
    draft = build_validation_lock_draft(e_run_id="r1", lane="kaggle", task="t1", ruler_id="t1-v1", candidate_dir=cdir)
    assert validate_validation_lock_draft(draft, candidate_dir=cdir)["schema_version"] == VALIDATION_LOCK_DRAFT_SCHEMA
    # Dict-form files also supported
    dict_draft = {**draft, "files": {f["path"]: f["sha256"] for f in draft["files"]}}
    assert validate_validation_lock_draft(dict_draft, candidate_dir=cdir)["ruler_id"] == "t1-v1"

    # Tamper hash, extra in draft, missing in draft
    bad_hash = {**draft, "files": [{**draft["files"][0], "sha256": "0" * 64}, *draft["files"][1:]]}
    with pytest.raises(ContractError, match="sha256_mismatch"):
        validate_validation_lock_draft(bad_hash, candidate_dir=cdir)
    with pytest.raises(ContractError, match="missing_in_draft"):
        validate_validation_lock_draft({**draft, "files": draft["files"][:1]}, candidate_dir=cdir)
    with pytest.raises(ContractError, match="extra_in_draft"):
        validate_validation_lock_draft({**draft, "files": [*draft["files"], {"path": "ghost.py", "sha256": "a" * 64}]}, candidate_dir=cdir)

    # Empty dir, symlink file, symlink inside __pycache__, unreadable subdir
    empty_d = tmp_path / "empty_cand"
    empty_d.mkdir()
    with pytest.raises(ContractError, match="no non-empty"):
        scan_candidate_files(empty_d)

    sym_f = cdir / "leak.py"
    sym_f.symlink_to(cdir / "eval.py")
    with pytest.raises(ContractError, match="Symlink file"):
        scan_candidate_files(cdir)
    sym_f.unlink()

    pyc = cdir / "__pycache__"
    pyc.mkdir()
    (pyc / "bad.pyc").symlink_to(cdir / "eval.py")
    with pytest.raises(ContractError, match="Symlink file is forbidden inside __pycache__"):
        scan_candidate_files(cdir)
    (pyc / "bad.pyc").unlink()

    if os.geteuid() != 0:
        unreadable = cdir / "locked_sub"
        unreadable.mkdir()
        unreadable.chmod(0o000)
        try:
            with pytest.raises(ContractError, match="Failed to traverse candidate_dir"):
                scan_candidate_files(cdir)
        finally:
            unreadable.chmod(0o755)


@pytest.mark.parametrize("ov,match", [
    ({"passed": False}, "passed=true"),
    ({"exit_code": 1}, "exit_code"),
    ({"positive_control": {"passed": False, "score": 0.5}}, "positive_control.passed"),
    ({"negative_control": {"fail_closed_or_lower": False, "score": 0.9}}, "negative_control.fail_closed_or_lower"),
])
def test_smoke_and_bootstrap_proposal_fail_closed(tmp_path: Path, ov: dict[str, Any], match: str) -> None:
    with pytest.raises(ContractError, match=match):
        validate_smoke_verification(_mk_smoke(**ov), expected_run_id="r1", expected_ruler_id="demo-v1")

    if ov.get("passed") is False:
        base = tmp_path / "run_bp"
        cdir, drf, smk, rep = _mk_cand(base), base / "VALIDATION_LOCK_DRAFT.json", base / "SMOKE_VERIFICATION.json", base / "BOOTSTRAP_REPORT.md"
        atomic_write_json(drf, build_validation_lock_draft(e_run_id="r1", lane="kaggle", task="demo", ruler_id="demo-v1", candidate_dir=cdir))
        atomic_write_json(smk, _mk_smoke())
        rep.write_text("# Report\nHuman readable.\n", encoding="utf-8")
        prop = {
            "schema_version": BOOTSTRAP_PROPOSAL_SCHEMA, "e_run_id": "r1", "lane": "kaggle", "task": "demo", "ruler_id": "demo-v1",
            "candidate_dir": str(cdir), "report_path": str(rep), "smoke_verification_path": str(smk),
            "validation_lock_draft_path": str(drf), "requires_human_signoff": True, "auto_activate": False, "protected_locks_untouched": True,
        }
        assert validate_bootstrap_proposal(prop, base_dir=base, expected_run_id="r1", expected_lane="kaggle", expected_task="demo", expected_ruler_id="demo-v1")["ruler_id"] == "demo-v1"
        for bad_prop, m in (({**prop, "report_path": str(tmp_path / "outside.md")}, "escapes isolated output directory"),
                            ({**prop, "report_path": str(smk)}, "independent file"),
                            ({**prop, "smoke_verification_path": str(base / "missing.json")}, "smoke_verification_path does not exist")):
            with pytest.raises(ContractError, match=m):
                validate_bootstrap_proposal(bad_prop, base_dir=base)
        for text, m in (('{"raw": "json"}\n', "not raw JSON"), ("   \n", "report_path is empty")):
            rep.write_text(text, encoding="utf-8")
            with pytest.raises(ContractError, match=m):
                validate_bootstrap_proposal(prop, base_dir=base)
