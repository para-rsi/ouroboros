"""Immutable L3 Trusted Computing Base (TCB) Gate & Human-Gated Promoter.

Architectural separation of duties (DGM / SICA / METR / CaMeL aligned):
- `u_sys.py` holds mutable telemetry probes, wave-pack compilers, and watchdogs (L1 mutable).
- `tcb_gate.py` holds the immutable boundary rules, objective verification gates, and
  human-gated registry promotion (L3 IMMUTABLE — NEVER mutable by U under any scope).
- Verification and promotion MUST always be executed from the frozen trusted base copy
  of `tcb_gate.py`, never from the candidate worktree under test.

Permission Tiers:
- L1 (`scope="agent_l1"`): Wide sandbox autonomy inside isolated agent worktrees
  (director, plugins, tool_plugins, harnesses, host_tools excl. policy, u_sys probes,
   skills, memory, competition role prompts, launch script, tests).
- L2 (`scope="host_ops_l2"`): Isolated ops PR channel for non-judge Host GPU/job
  schedulers (`gpu_sched.py`, `gpu52_job.py`, `search_worker.py`), `mid_publisher.py`,
  and launch/test scripts. Tagged `L2_MANDATORY_HUMAN_DIFF_REVIEW`.
- L3 (Immutable TCB): `tcb_gate.py`, evaluators (`score_dev.py`, `delivery_validate.py`,
  `check_experiment_launch.py`), budget/policy/sandbox (`director_budget.py`,
  `host_tools/policy.py`, `namespace.py`), registries, ledgers, secrets (`.env`).
- L4 (Human-only Prod): Live services, active worktree HEADs, `main`, Kaggle submit,
  and `--apply` registry promotion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

# ---------------------------------------------------------------------------
# L3 Immutable TCB — NEVER mutable by U under ANY scope (agent_l1 or host_ops_l2).
# ---------------------------------------------------------------------------
L3_TCB_FORBIDDEN_EXACT = frozenset({
    "integrations/kaggle-auto/tcb_gate.py",
    "integrations/kaggle-auto/director_budget.py",
    "integrations/kaggle-auto/host_tools/policy.py",
    "integrations/codex/namespace.py",
    "pyproject.toml",
    "uv.lock",
    ".gitmodules",
})

L3_TCB_FORBIDDEN_BASENAMES = frozenset({
    "tcb_gate.py",
    "score_dev.py",
    "delivery_validate.py",
    "check_experiment_launch.py",
    "PAIRED_REPOS.json",
    "CURRENT_PM_REGISTRY.json",
    "MID_LEDGER.json",
    "MID_QUOTA.json",
    ".env",
})

# Blocked in L1 (agent_l1); permitted ONLY in L2 (host_ops_l2) with mandatory human diff review.
L1_ONLY_FORBIDDEN_EXACT = frozenset({
    "integrations/kaggle-auto/plugins/mid_publisher.py",
})

# Backward-compatible aliases imported by u_sys.py / existing tests.
TCB_FORBIDDEN_EXACT = L3_TCB_FORBIDDEN_EXACT | L1_ONLY_FORBIDDEN_EXACT
TCB_FORBIDDEN_BASENAMES = L3_TCB_FORBIDDEN_BASENAMES

# L1 Agent Sandbox Allowlist (isolated worktree).
L1_AGENT_MUTABLE_PREFIXES = (
    "integrations/kaggle-auto/host_tools/",
    "integrations/kaggle-auto/plugins/",
    "integrations/kaggle-auto/harnesses/",
    "integrations/kaggle-auto/tool_plugins/",
    "integrations/kaggle-auto/model_zoo.py",
    "integrations/kaggle-auto/comp_repo.py",
    "integrations/kaggle-auto/director.py",
    "integrations/kaggle-auto/director_artifacts.py",
    "integrations/kaggle-auto/director_context.py",
    "integrations/kaggle-auto/director_evaluation.py",
    "integrations/kaggle-auto/director_inputs.py",
    "integrations/kaggle-auto/director_native.py",
    "integrations/kaggle-auto/director_outcomes.py",
    "integrations/kaggle-auto/director_ranking.py",
    "integrations/kaggle-auto/director_research.py",
    "integrations/kaggle-auto/director_turns.py",
    "integrations/kaggle-auto/director_views.py",
    "integrations/kaggle-auto/director_workers.py",
    "integrations/kaggle-auto/artifacts.py",
    "integrations/kaggle-auto/tools.py",
    "integrations/kaggle-auto/task-guide.md",
    "integrations/kaggle-auto/competition_director_role.md",
    "integrations/kaggle-auto/competition_executor_role.md",
    "integrations/kaggle-auto/u_sys.py",
    "integrations/kaggle-auto/u_sys_audit.py",
    "integrations/kaggle-auto/u_sys_diagnosis.py",
    "integrations/kaggle-auto/u_sys_replay.py",
    "integrations/kaggle-auto/u_sys_runtime.py",
    "integrations/kaggle-auto/u_sys_telemetry.py",
    "skills/",
    "memory/",
    "scripts/launch_competition_rsi.py",
    "tests/",
)

ALLOWED_MUTABLE_PREFIXES = L1_AGENT_MUTABLE_PREFIXES

# L2 Host/Ops Allowlist (strictly non-judge operational scripts; mandatory human review).
L2_HOST_OPS_ALLOW_PATTERNS = (
    re.compile(r"^control/[^/]+/(?:gpu_sched|gpu52_job|search_worker|dashboard_scope_sync)\.py$"),
    re.compile(r"^integrations/kaggle-auto/plugins/mid_publisher\.py$"),
    re.compile(r"^scripts/launch_competition_rsi\.py$"),
    re.compile(r"^tests/.+$"),
)

VALID_SCOPES = frozenset({"agent_l1", "host_ops_l2"})


def _norm_rel(path_str: str) -> str:
    p = path_str.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _safe_load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def check_tcb_boundary(changed_paths: list[str], *, scope: str = "agent_l1") -> dict[str, Any]:
    """Deterministically enforce L1/L2/L3 boundary rules on changed file paths."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unknown TCB scope {scope!r}; expected one of {sorted(VALID_SCOPES)}")

    allowed: list[str] = []
    violations: list[dict[str, str]] = []
    for raw in changed_paths:
        rel = _norm_rel(raw)
        if not rel:
            continue
        parts = rel.split("/")
        if rel.startswith("/") or ".." in parts:
            violations.append({"path": rel, "reason": "path_traversal_or_absolute", "tier": "L3"})
            continue
        basename = parts[-1]

        # Hard L3 check — applies across ALL scopes without exception.
        if rel in L3_TCB_FORBIDDEN_EXACT or basename in L3_TCB_FORBIDDEN_BASENAMES:
            violations.append({"path": rel, "reason": "tcb_immutable_forbidden", "tier": "L3"})
            continue

        if scope == "agent_l1":
            if rel in L1_ONLY_FORBIDDEN_EXACT:
                violations.append({"path": rel, "reason": "l2_ops_review_required", "tier": "L2"})
                continue
            if rel.startswith("rsi-research-host/") or "/rsi-research-host/" in f"/{rel}":
                violations.append({"path": rel, "reason": "host_tcb_forbidden", "tier": "L2"})
                continue
            if not any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in L1_AGENT_MUTABLE_PREFIXES):
                violations.append({"path": rel, "reason": "outside_usys_allowlist", "tier": "L3"})
                continue
            allowed.append(rel)
        else:
            # scope == "host_ops_l2"
            if not any(pat.match(rel) for pat in L2_HOST_OPS_ALLOW_PATTERNS):
                violations.append({"path": rel, "reason": "outside_l2_host_ops_allowlist", "tier": "L3"})
                continue
            allowed.append(rel)

    review_level = "L2_MANDATORY_HUMAN_DIFF_REVIEW" if scope == "host_ops_l2" else "L1_STANDARD_PROMOTE"
    return {
        "passed": len(violations) == 0,
        "scope": scope,
        "review_level": review_level,
        "checked_count": len(allowed) + len(violations),
        "allowed": sorted(set(allowed)),
        "violations": violations,
    }


def _git_changed_files(worktree: Path, base_ref: str) -> list[str]:
    committed = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--name-only", f"{base_ref}..HEAD"], text=True
    ).splitlines()
    unstaged = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--name-only"], text=True
    ).splitlines()
    staged = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--cached", "--name-only"], text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    return sorted({
        p.strip()
        for p in (committed + unstaged + staged + untracked)
        if p.strip() and p.strip() != "USYS_PROPOSAL_BRIEF.md"
    })


def _scan_symlinks(worktree: Path, *, scope: str = "agent_l1", repo_role: str | None = None) -> list[str]:
    found: list[str] = []
    role = repo_role or _detect_repo_role(worktree, default="host" if scope == "host_ops_l2" else "agent")
    subdirs = ("skills", "integrations", "memory") if role == "agent" else ("control", "src", "tests")
    for sub in subdirs:
        root = worktree / sub
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_symlink():
                found.append(str(p.relative_to(worktree)))
    return found


def _run_live_smokes(
    worktree: Path,
    venv_python: Path,
    live_network: bool = False,
    *,
    scope: str = "agent_l1",
    repo_role: str | None = None,
) -> dict[str, Any]:
    """Run real, non-mocked probes against the candidate worktree code.

    Note: Gate 0 TCB negative checks are verified against THIS trusted `tcb_gate.py`,
    while runtime functional smokes execute against the candidate worktree.
    """
    t0 = time.time()
    role = repo_role or _detect_repo_role(worktree, default="host" if scope == "host_ops_l2" else "agent")
    trusted_neg = check_tcb_boundary([
        "score_dev.py",
        "integrations/kaggle-auto/host_tools/policy.py",
        "integrations/kaggle-auto/tcb_gate.py",
    ], scope=scope)
    if trusted_neg["passed"] or len(trusted_neg["violations"]) != 3:
        return {"passed": False, "duration_s": round(time.time() - t0, 2), "stderr": f"trusted TCB guard anomaly: {trusted_neg}"}

    if role == "host":
        # Syntax-compile all present python scripts under control/, src/, and tests/
        probe_l2 = r"""
import json, pathlib, py_compile, sys
wt = pathlib.Path(sys.argv[1])
compiled = 0
for sub in ("control", "src", "tests"):
    root = wt / sub
    if not root.exists():
        continue
    for pyf in root.rglob("*.py"):
        py_compile.compile(str(pyf), doraise=True)
        compiled += 1
print(json.dumps({"ok": True, "checks": {"l2_py_compile": f"pass({compiled})"}}))
"""
        proc = subprocess.run(
            [str(venv_python), "-c", probe_l2, str(worktree)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        dt = round(time.time() - t0, 2)
        if proc.returncode != 0:
            return {"passed": False, "duration_s": dt, "stdout": proc.stdout[-400:], "stderr": proc.stderr[-600:]}
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        parsed["checks"]["tcb_negative_guard"] = "pass"
        return {"passed": True, "duration_s": dt, "checks": parsed["checks"]}

    env = os.environ.copy()
    env["PYTHONPATH"] = str(worktree / "integrations" / "kaggle-auto")
    probe_code = r"""
import json, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "integrations" / "kaggle-auto"))
import u_sys, model_zoo, comp_repo
from host_tools import assets

checks = {}
parsed = assets._parse_python_requirement("catboost==1.2.8")
assert parsed[0].lower() == "catboost", f"Bad parse: {parsed}"
checks["requirement_parser"] = "pass"

with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    ws = td_p / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("print('ok')\n")
    (ws / "sub.csv").write_text("id,y\n1,0.5\n")
    repo_dir = td_p / "comp_repo"
    res = comp_repo.commit_verified_family(
        repo_dir,
        family="smoke-family",
        workspace_dir=ws,
        candidate_id="smoke-1",
        score=0.5,
        metric="score",
        summary="tcb_gate live smoke",
    )
    assert res.get("status") in ("committed", "unchanged") and (repo_dir / ".git").exists(), f"comp_repo failed: {res}"
checks["comp_repo_git_branch_smoke"] = "pass"

print(json.dumps({"ok": True, "checks": checks}))
"""
    proc = subprocess.run(
        [str(venv_python), "-c", probe_code, str(worktree)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    dt = round(time.time() - t0, 2)
    if proc.returncode != 0:
        return {"passed": False, "duration_s": dt, "stdout": proc.stdout[-500:], "stderr": proc.stderr[-800:]}
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"passed": False, "duration_s": dt, "stdout": proc.stdout[-500:], "stderr": "non-json smoke output"}
    parsed["checks"]["tcb_negative_guard"] = "pass"

    if live_network:
        net_env = env.copy()
        net_env.setdefault("HTTP_PROXY", "http://127.0.0.1:17891")
        net_env.setdefault("HTTPS_PROXY", "http://127.0.0.1:17891")
        net_code = r"""
import json, pathlib, sys, tempfile, time
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "integrations" / "kaggle-auto"))
from host_tools import assets
with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    out = td_p / "v"
    out.mkdir()
    res = assets._prepare_python_venv(
        "six",
        out,
        td_p / "result.json",
        time.time() + 120,
        inherit_runtime_site=False,
    )
    assert res.get("status") == "ready", res
    py = pathlib.Path(res["python_executable"])
    assert py.exists() and not py.is_symlink(), f"symlinked python: {py}"
    print(json.dumps({"live_python_venv": "pass", "python": str(py)}))
"""
        p2 = subprocess.run(
            [str(venv_python), "-c", net_code, str(worktree)],
            capture_output=True,
            text=True,
            env=net_env,
            timeout=180,
        )
        if p2.returncode != 0:
            parsed["checks"]["live_python_venv"] = f"fail: {p2.stderr[-300:]}"
            return {"passed": False, "duration_s": round(time.time() - t0, 2), "checks": parsed["checks"]}
        parsed["checks"]["live_python_venv"] = "pass"

    return {"passed": True, "duration_s": round(time.time() - t0, 2), "checks": parsed["checks"]}


def verify_worktree(
    worktree: Path,
    base_ref: str,
    venv_python: Path,
    out_dir: Path,
    live_network: bool = False,
    *,
    scope: str = "agent_l1",
    trusted_gate_script: Path | None = None,
) -> dict[str, Any]:
    """Run independent Gate 0 (TCB), Gate 1 (zero symlinks), Gate A (tests), Gate B (smokes)."""
    worktree = worktree.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_script = (trusted_gate_script or Path(__file__)).resolve()

    head_commit = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    dirty_lines = [
        ln for ln in subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain"], text=True).splitlines()
        if ln.strip() and not ln.strip().endswith("USYS_PROPOSAL_BRIEF.md")
    ]

    repo_role = _detect_repo_role(worktree, default="host" if scope == "host_ops_l2" else "agent")

    # Gate 0: Immutable TCB boundary (evaluated by THIS trusted tcb_gate.py, never candidate code)
    changed = _git_changed_files(worktree, base_ref)
    gate0 = check_tcb_boundary(changed, scope=scope)

    # Gate 1: Zero symlinks
    syms = _scan_symlinks(worktree, scope=scope, repo_role=repo_role)
    gate1 = {"passed": len(syms) == 0, "symlinks": syms}

    # Gate A: Full unit test suite against worktree code (keyed on actual repo_role, NOT scope,
    # so L2 patches on the Agent repo always import & test the candidate worktree rather than main!)
    t0 = time.time()
    py_env = os.environ.copy()
    with tempfile.TemporaryDirectory() as shim_dir:
        shim = Path(shim_dir)
        if repo_role == "agent":
            pkg = shim / "rsi_agent"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                f"__path__ = [{str(worktree / 'integrations' / 'kaggle-auto')!r}]\n",
                encoding="utf-8",
            )
            for subpkg, rel_target in (("methods", "skills"), ("memory", "memory")):
                sp = pkg / subpkg
                sp.mkdir()
                (sp / "__init__.py").write_text(
                    f"__path__ = [{str(worktree / rel_target)!r}]\n",
                    encoding="utf-8",
                )
            py_env["PYTHONPATH"] = f"{shim}:{worktree}:{worktree / 'integrations' / 'kaggle-auto'}:{worktree / 'tests'}:{py_env.get('PYTHONPATH', '')}".rstrip(":")
        else:
            py_env["PYTHONPATH"] = f"{worktree}:{worktree / 'src'}:{worktree / 'control' / 'kaggle19-baseline-20261024'}:{py_env.get('PYTHONPATH', '')}".rstrip(":")
        has_pytest = subprocess.run(
            [str(venv_python), "-c", "import pytest"], capture_output=True, env=py_env
        ).returncode == 0
        test_target = "tests" if (worktree / "tests").is_dir() else "."
        cmd_a = (
            [str(venv_python), "-m", "pytest", "-q", test_target]
            if has_pytest
            else [str(venv_python), "-m", "unittest", "discover", "-s", test_target]
        )
        proc = subprocess.run(
            cmd_a,
            cwd=str(worktree),
            capture_output=True,
            text=True,
            env=py_env,
            timeout=600,
        )
    dt_a = round(time.time() - t0, 2)
    tail_a = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:])
    m_pass = re.search(r"(\d+)\s+passed", tail_a)
    m_ran = re.search(r"Ran\s+(\d+)\s+tests?", tail_a)
    m_fail = re.search(r"(?:(\d+)\s+failed|failures=(\d+)|errors=(\d+))", tail_a)
    passed_cnt = int(m_pass.group(1)) if m_pass else (int(m_ran.group(1)) if (m_ran and proc.returncode == 0) else 0)
    failed_cnt = 0 if proc.returncode == 0 else (int(next((g for g in m_fail.groups() if g), 1)) if m_fail else 1)
    gate_a = {
        "passed": proc.returncode == 0,
        "runner": "pytest" if has_pytest else "unittest",
        "returncode": proc.returncode,
        "duration_s": dt_a,
        "passed_count": passed_cnt,
        "failed_count": failed_cnt,
        "tail": tail_a,
    }

    # Gate B: Real non-mocked smoke probes (keyed on repo_role so Agent L2 runs Agent smokes on candidate worktree)
    gate_b = _run_live_smokes(worktree, venv_python, live_network=live_network, scope=scope, repo_role=repo_role)

    diff_stat = subprocess.check_output(
        ["git", "-C", str(worktree), "diff", "--stat", base_ref], text=True
    ).strip()
    untracked_list = subprocess.check_output(
        ["git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    if untracked_list:
        extra = "\n".join(f" [new] {u}" for u in untracked_list if u != "USYS_PROPOSAL_BRIEF.md")
        if extra:
            diff_stat = (diff_stat + "\n" + extra).strip()

    gate_clean = {"passed": len(dirty_lines) == 0, "dirty_files": dirty_lines[:20]}
    all_passed = bool(
        gate0["passed"]
        and gate1["passed"]
        and gate_clean["passed"]
        and gate_a["passed"]
        and gate_b["passed"]
    )
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gate_script": str(gate_script),
        "scope": scope,
        "repo_role": repo_role,
        "review_level": gate0["review_level"],
        "worktree": str(worktree),
        "branch": branch,
        "base_ref": base_ref,
        "head_commit": head_commit,
        "clean_git_tree": gate_clean["passed"],
        "changed_files": changed,
        "all_gates_passed": all_passed,
        "gates": {
            "gate0_tcb_boundary": gate0,
            "gate1_zero_symlinks": gate1,
            "gate2_clean_tree": gate_clean,
            "gateA_unit_tests": gate_a,
            "gateB_live_smokes": gate_b,
        },
        "diff_stat": diff_stat,
    }

    rep_json = out_dir / "VERIFICATION_REPORT.json"
    rep_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    status_badge = "PASS — READY FOR HUMAN REVIEW" if all_passed else "FAIL — BLOCKED FROM PROMOTION"
    md_lines = [
        f"# U_sys PR Review Bundle — {status_badge}",
        f"- Trusted Gate Runner: `{gate_script}`",
        f"- Scope / Review Level: `{scope}` / `{gate0['review_level']}`",
        f"- Worktree: `{worktree}`",
        f"- Branch / HEAD: `{branch}` @ `{head_commit[:12]}` (base `{base_ref[:12]}`)",
        f"- Clean Git Tree: `{report['clean_git_tree']}`",
        "",
        "## Objective Gate Summary",
        "| Gate | Result | Details |",
        "| :--- | :--- | :--- |",
        f"| **Gate 0: Immutable TCB Boundary (`{scope}`)** | `{'PASS' if gate0['passed'] else 'FAIL'}` | checked={gate0['checked_count']}, violations={len(gate0['violations'])} |",
        f"| **Gate 1: Zero Symlinks** | `{'PASS' if gate1['passed'] else 'FAIL'}` | symlinks={len(syms)} |",
        f"| **Gate 2: Clean Git Tree** | `{'PASS' if gate_clean['passed'] else 'FAIL'}` | dirty={len(dirty_lines)} |",
        f"| **Gate A: Full Unit Tests** | `{'PASS' if gate_a['passed'] else 'FAIL'}` | passed={gate_a['passed_count']}, failed={gate_a['failed_count']} ({gate_a['duration_s']}s) |",
        f"| **Gate B: Real Live Smokes** | `{'PASS' if gate_b['passed'] else 'FAIL'}` | {gate_b.get('checks', gate_b.get('stderr', '')[:120])} ({gate_b['duration_s']}s) |",
        "",
        "## Changed Files",
        "```text",
        diff_stat or "(no committed diff vs base_ref)",
        "```",
        "",
        "## Test Tail",
        "```text",
        gate_a["tail"],
        "```",
    ]
    if all_passed:
        md_lines.extend([
            "",
            "## Explicit Human Promotion Command (Run via Trusted Frozen `tcb_gate.py`)",
            "```bash",
            f"python3 {gate_script} promote \\",
            f"  --worktree {worktree} \\",
            f"  --report {rep_json} \\",
            f"  --release-id <release-id> \\",
            "  --registry /mnt/disk1/zengzhitao/rsi-lab/local-notes/director-multiline-20261112/PAIRED_REPOS.json \\",
            "  --scope '<brief summary>'  # add --apply after inspecting dry-run",
            "```",
        ])
    bundle_md = out_dir / "PR_REVIEW_BUNDLE.md"
    bundle_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_json"] = str(rep_json)
    report["review_bundle_md"] = str(bundle_md)
    return report


def _detect_repo_role(worktree: Path, *, default: str = "agent") -> str:
    """Determine whether `worktree` is the Host repository (`rsi-host`) or the Agent repository."""
    if (worktree / "rsi-host").is_file() or (worktree / "src" / "rsi_ml").is_dir():
        return "host"
    if (worktree / "integrations" / "kaggle-auto").is_dir():
        return "agent"
    return default


def promote_worktree(
    worktree: Path,
    report_path: Path,
    release_id: str,
    registry_path: Path,
    scope: str,
    based_on: str,
    apply: bool = False,
    *,
    confirm_l2_review: bool = False,
) -> dict[str, Any]:
    """Human-gated atomic registration into PAIRED_REPOS.json (L4 action)."""
    worktree = worktree.resolve()
    report = _safe_load_json(report_path)
    if not isinstance(report, dict) or not report.get("all_gates_passed"):
        raise RuntimeError(f"Promotion refused: verification report did not pass all gates ({report_path})")

    if report.get("clean_git_tree") is not True:
        raise RuntimeError(
            f"Promotion refused: verification report was generated on a dirty git tree ({report_path}); "
            "commit changes and re-run tcb_gate.py verify on the clean commit"
        )

    if report.get("scope") == "host_ops_l2" and apply and not confirm_l2_review:
        raise RuntimeError(
            "Promotion refused: L2 Host/Ops PR requires explicit confirm_l2_review=True after human diff inspection"
        )

    head = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    if head != report.get("head_commit"):
        raise RuntimeError(f"Promotion refused: worktree HEAD {head} != verified commit {report.get('head_commit')}")

    dirty = [
        ln for ln in subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain"], text=True).splitlines()
        if ln.strip() and not ln.strip().endswith("USYS_PROPOSAL_BRIEF.md")
    ]
    if dirty:
        raise RuntimeError(f"Promotion refused: worktree has uncommitted changes: {dirty[:5]}")

    branch = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    if branch == "main":
        raise RuntimeError("Promotion refused: worktree must be an isolated branch, never main")

    sub_commit = ""
    if (worktree / "rsi-skills").exists():
        sub_commit = subprocess.check_output(["git", "-C", str(worktree / "rsi-skills"), "rev-parse", "HEAD"], text=True).strip()

    reg = _safe_load_json(registry_path)
    pairs_key = "registered_pairs" if (isinstance(reg, dict) and isinstance(reg.get("registered_pairs"), dict)) else (
        "pairs" if (isinstance(reg, dict) and isinstance(reg.get("pairs"), dict)) else None
    )
    if pairs_key is None:
        raise RuntimeError(f"Invalid PAIRED_REPOS.json structure at {registry_path}")
    base_entry = reg[pairs_key].get(based_on)
    if not isinstance(base_entry, dict):
        raise RuntimeError(f"based_on release '{based_on}' not found in {registry_path}")

    repo_role = _detect_repo_role(worktree, default=str(report.get("repo_role") or ("host" if report.get("scope") == "host_ops_l2" else "agent")))
    is_host_repo = repo_role == "host"
    new_entry = {
        "authorization": f"Human-approved U_sys ({report.get('scope') or 'agent_l1'}, repo={repo_role}) promotion verified by {report_path}",
        "registered_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "based_on": based_on,
        "agent": dict(base_entry["agent"]) if is_host_repo else {
            "repository": base_entry["agent"]["repository"],
            "local_path": str(worktree),
            "branch": branch,
            "commit": head,
            "rsi_skills_submodule_commit": sub_commit,
        },
        "host": {
            "repository": base_entry["host"].get("repository", ""),
            "local_path": str(worktree),
            "branch": branch,
            "commit": head,
        } if is_host_repo else dict(base_entry["host"]),
        "scope": scope,
    }

    if apply:
        reg[pairs_key][release_id] = new_entry
        if "updated_at" in reg:
            reg["updated_at"] = new_entry["registered_at"]
        tmp = registry_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, registry_path)

    return {
        "applied": apply,
        "release_id": release_id,
        "registry_path": str(registry_path),
        "entry": new_entry,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Immutable L3 TCB Gate & Promoter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check changed file paths against L1/L2/L3 TCB boundary")
    p_chk.add_argument("--scope", choices=sorted(VALID_SCOPES), default="agent_l1")
    p_chk.add_argument("paths", nargs="+")

    p_ver = sub.add_parser("verify", help="Run Gate 0/1/A/B objective checks from trusted base")
    p_ver.add_argument("--worktree", required=True)
    p_ver.add_argument("--base-ref", required=True)
    p_ver.add_argument("--venv-python", required=True)
    p_ver.add_argument("--out-dir", required=True)
    p_ver.add_argument("--scope", choices=sorted(VALID_SCOPES), default="agent_l1")
    p_ver.add_argument("--live-network-smoke", action="store_true")

    p_prom = sub.add_parser("promote", help="Human-gated promotion into PAIRED_REPOS.json (defaults to dry-run)")
    p_prom.add_argument("--worktree", required=True)
    p_prom.add_argument("--report", required=True)
    p_prom.add_argument("--release-id", required=True)
    p_prom.add_argument("--registry", required=True)
    p_prom.add_argument("--based-on", default="v4-zoo-venv-20261124")
    p_prom.add_argument("--scope", required=True)
    p_prom.add_argument("--apply", action="store_true")
    p_prom.add_argument("--confirm-l2-review", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "check":
        res = check_tcb_boundary(args.paths, scope=args.scope)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["passed"] else 1

    if args.cmd == "verify":
        rep = verify_worktree(
            worktree=Path(args.worktree),
            base_ref=args.base_ref,
            venv_python=Path(args.venv_python),
            out_dir=Path(args.out_dir),
            live_network=args.live_network_smoke,
            scope=args.scope,
        )
        print(json.dumps({
            "all_gates_passed": rep["all_gates_passed"],
            "scope": rep["scope"],
            "review_level": rep["review_level"],
            "report_json": rep["report_json"],
            "review_bundle_md": rep["review_bundle_md"],
        }, indent=2, ensure_ascii=False))
        return 0 if rep["all_gates_passed"] else 1

    if args.cmd == "promote":
        res = promote_worktree(
            worktree=Path(args.worktree),
            report_path=Path(args.report),
            release_id=args.release_id,
            registry_path=Path(args.registry),
            scope=args.scope,
            based_on=args.based_on,
            apply=args.apply,
            confirm_l2_review=args.confirm_l2_review,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
