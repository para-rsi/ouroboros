"""Single-session autonomous E Agent launcher and alert consumer with strict isolation and guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import time
from typing import Any, Sequence

from .contracts import (
    RULER_ALERT_KEYS,
    ContractError,
    atomic_write_json,
    strict_load_json,
    utc_now_iso,
    validate_prediction,
    validate_ruler_alert,
    validate_vnext_proposal,
)
from .guard import (
    AnchorLeakageError,
    IsolationViolationError,
    OverfitGuardError,
    ProtectedLockTamperError,
    Rule0ViolationError,
    assert_fresh_prediction_eval_ids,
    assert_isolated_out_dir,
    assert_protected_paths_untouched,
    enforce_lane_policy,
    evaluate_overfit_guard,
    snapshot_protected_paths,
)

DEFAULT_WORKSPACE_ROOT = Path("/mnt/zt/disk4/e-agent-runs")
DEFAULT_AGENT_CMD: tuple[str, ...] = (
    "codex",
    "exec",
    "--skip-git-repo-check",
    "--sandbox",
    "workspace-write",
    "-",
)
DEFAULT_TIMEOUT_SEC = 1800
DEFAULT_MAX_BUDGET_USD = 10.0
DEFAULT_COOLDOWN_SEC = 3600
BUDGET_ENFORCED_MODE = "post_run_cost_check_plus_timeout"

_FORBIDDEN_DEFAULT_BINARIES: frozenset[str] = frozenset({"agy", "antigravity"})
_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class AgentExecutionError(RuntimeError):
    """Raised when the single-session E Agent subprocess fails to launch, exits non-zero, or times out."""


class BudgetExceededError(AgentExecutionError):
    """Raised when a backend cost receipt reports total_cost_usd > max_budget_usd."""


class ConcurrentConsumerError(RuntimeError):
    """Raised when another `consume-alerts` process already holds the alerts directory lock."""


@dataclass(frozen=True)
class RunResult:
    e_run_id: str
    mode: str
    lane: str
    task: str
    out_dir: str
    proposal_path: str
    prediction_file: str
    prediction_sha256: str
    falsification_report_path: str
    protected_locks_untouched: bool
    elapsed_sec: float
    agent_cmd: tuple[str, ...]
    max_budget_usd: float
    observed_cost_usd: float | None
    budget_enforced_mode: str = BUDGET_ENFORCED_MODE

    def to_dict(self) -> dict[str, Any]:
        return {
            "e_run_id": self.e_run_id,
            "mode": self.mode,
            "lane": self.lane,
            "task": self.task,
            "out_dir": self.out_dir,
            "proposal_path": self.proposal_path,
            "prediction_file": self.prediction_file,
            "prediction_sha256": self.prediction_sha256,
            "falsification_report_path": self.falsification_report_path,
            "protected_locks_untouched": self.protected_locks_untouched,
            "elapsed_sec": self.elapsed_sec,
            "agent_cmd": list(self.agent_cmd),
            "max_budget_usd": self.max_budget_usd,
            "observed_cost_usd": self.observed_cost_usd,
            "budget_enforced_mode": self.budget_enforced_mode,
            "requires_human_signoff": True,
            "auto_activate": False,
        }


def default_skill_path() -> Path:
    return Path(__file__).resolve().parent.parent / "SKILL.md"


def resolve_agent_cmd(agent_cmd: Sequence[str] | str | None = None) -> tuple[str, ...]:
    """Resolve the CLI runner command; defaults to `codex exec --skip-git-repo-check`, never AGY/antigravity."""
    if agent_cmd is None:
        env_cmd = os.environ.get("E_AGENT_CMD", "").strip()
        tokens = tuple(shlex.split(env_cmd)) if env_cmd else DEFAULT_AGENT_CMD
    elif isinstance(agent_cmd, str):
        tokens = tuple(shlex.split(agent_cmd))
    else:
        tokens = tuple(str(x) for x in agent_cmd if str(x))

    if not tokens:
        raise ValueError("Agent command must not be empty")
    exe_name = Path(tokens[0]).name.lower()
    if exe_name in _FORBIDDEN_DEFAULT_BINARIES:
        raise ValueError(
            f"Refusing forbidden agent backend {tokens[0]!r}: AGY/antigravity must not be used as E Agent runner."
        )
    return tokens


def _generate_run_id(lane: str, task: str, tag: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = secrets.token_hex(4)
    raw = f"e-{lane}-{task}-{tag}-{stamp}-{nonce}" if tag else f"e-{lane}-{task}-{stamp}-{nonce}"
    return _SLUG_CLEAN_RE.sub("-", raw)[:96]


def render_startup_prompt(
    *,
    e_run_id: str,
    mode: str,
    lane: str,
    task: str,
    out_dir: Path,
    read_only_paths: Sequence[Path],
    protect_locks: Sequence[Path],
    skill_path: Path,
    from_ruler_id: str,
    timeout_sec: int,
    max_budget_usd: float,
    alert: dict[str, Any] | None = None,
) -> str:
    """Build a minimal Chinese startup context: objective inputs, boundaries, SKILL.md, and output contracts only."""
    ro_lines = "\n".join(f"- `{p}`" for p in read_only_paths) if read_only_paths else "- （无额外只读路径）"
    lock_lines = "\n".join(f"- `{p}`" for p in protect_locks) if protect_locks else "- （未指定额外受保护锁）"
    skill_text = skill_path.read_text(encoding="utf-8").strip() if skill_path.is_file() else ""

    alert_block = ""
    if alert is not None:
        alert_summary = {
            "alert_id": alert["alert_id"],
            "run_id": alert["run_id"],
            "ruler_id": alert["ruler_id"],
            "ruler_sha256": alert["ruler_sha256"],
            "reason": alert["reason"],
            "summary": alert["summary"],
            "evidence": alert["evidence"],
        }
        alert_block = (
            "\n## 触发告警（只读事实）\n```json\n"
            + json.dumps(alert_summary, indent=2, ensure_ascii=False)
            + "\n```\n"
        )

    return (
        f"# E Agent 任务启动上下文（{mode}）\n\n"
        f"- 本次运行 ID（必须写入 `VNEXT_PROPOSAL.json` 的 `e_run_id` 字段）：`{e_run_id}`\n"
        f"- 赛道 / 任务：`{lane}` / `{task}`\n"
        f"- 当前基线尺：`{from_ruler_id}`\n"
        f"- 预算与超时硬上限：`${max_budget_usd:.2f}`（`{BUDGET_ENFORCED_MODE}`） / `{timeout_sec}s`\n"
        f"- 隔离可写工作目录（唯一允许写入位置）：`{out_dir}`\n"
        f"- 科研打假规约：`{skill_path}`\n\n"
        f"## 只读输入路径（严禁修改）\n{ro_lines}\n\n"
        f"## 受保护正式锁与现役文件（严禁修改或新增，运行后做 SHA256 强制复核）\n{lock_lines}\n"
        f"{alert_block}\n"
        f"## 必须交付的产物契约路径\n"
        f"- 候选尺目录：`{out_dir / 'candidate'}`\n"
        f"- 客观证伪报告：`{out_dir / 'FALSIFICATION_REPORT.md'}`\n"
        f"- 封存预登记预测（`e-prediction-v1`）：`{out_dir / 'PRE_REVEAL_PREDICTION.json'}`\n"
        f"- 提案清单（`e-vnext-proposal-v1`，含 `e_run_id={e_run_id}`、`requires_human_signoff=true`、`auto_activate=false`）："
        f"`{out_dir / 'VNEXT_PROPOSAL.json'}`\n\n"
        f"---\n\n{skill_text}\n"
    )


def _invalidate_proposal(out_dir: Path, reason: str, extra: dict[str, Any] | None = None) -> None:
    proposal_path = out_dir / "VNEXT_PROPOSAL.json"
    invalidated_path = out_dir / "VNEXT_PROPOSAL.INVALIDATED.json"
    payload: dict[str, Any] = {
        "invalidated_at": utc_now_iso(),
        "invalidated_reason": reason,
        "auto_activate": False,
        "requires_human_signoff": True,
    }
    if extra:
        payload.update(extra)
    if proposal_path.is_file():
        try:
            payload["original_proposal"] = strict_load_json(proposal_path)
        except Exception as exc:
            payload["original_proposal_read_error"] = str(exc)
        try:
            proposal_path.unlink()
        except OSError:
            pass
    atomic_write_json(invalidated_path, payload)


def _extract_alert_anchor_ids(alert: dict[str, Any] | None) -> list[str]:
    if not alert:
        return []
    anchors = alert.get("evidence", {}).get("external_lb_anchors") or []
    ids: list[str] = []
    for item in anchors:
        if isinstance(item, dict):
            eid = item.get("eval_id") or item.get("label")
            if isinstance(eid, str) and eid.strip():
                ids.append(eid.strip())
    return ids


def _extract_observed_cost_usd(out_dir: Path, proposal_doc: dict[str, Any] | None = None) -> float | None:
    """Extract backend-reported `total_cost_usd` from AGENT_COST_RECEIPT.json or VNEXT_PROPOSAL.json if present."""
    candidates: list[Any] = []
    receipt_path = out_dir / "AGENT_COST_RECEIPT.json"
    if receipt_path.is_file():
        doc = strict_load_json(receipt_path)
        if not isinstance(doc, dict):
            raise ContractError(f"AGENT_COST_RECEIPT.json must be a JSON object: {receipt_path}")
        if "total_cost_usd" in doc and doc["total_cost_usd"] is not None:
            candidates.append(doc["total_cost_usd"])
    if isinstance(proposal_doc, dict) and "total_cost_usd" in proposal_doc and proposal_doc["total_cost_usd"] is not None:
        candidates.append(proposal_doc["total_cost_usd"])

    if not candidates:
        return None
    parsed: list[float] = []
    for raw in candidates:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ContractError(f"Invalid total_cost_usd value: {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ContractError(f"total_cost_usd must be finite and >= 0, got {raw!r}")
        parsed.append(val)
    return max(parsed)


def _kill_process_group_and_reap(proc: subprocess.Popen[str], *, grace_sec: float = 3.0) -> None:
    """Terminate and SIGKILL the entire child process group, then reap `proc` before returning."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_e_agent_session(
    *,
    mode: str,
    lane: str,
    task: str,
    out_dir: Path | str,
    read_only_paths: Sequence[Path | str] = (),
    protect_locks: Sequence[Path | str] = (),
    workspace_root: Path | str | None = None,
    from_ruler_id: str = "none",
    alert: dict[str, Any] | None = None,
    e_run_id: str | None = None,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    agent_cmd: Sequence[str] | str | None = None,
    allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None,
    skill_path: Path | None = None,
) -> RunResult:
    """Launch one autonomous E Agent session with pre/post lock SHA256 verification and strict contract checks."""
    if mode not in ("init", "alert"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
    if max_budget_usd <= 0:
        raise ValueError(f"max_budget_usd must be > 0, got {max_budget_usd}")

    cmd_template = resolve_agent_cmd(agent_cmd)
    effective_run_id = e_run_id or _generate_run_id(lane, task, alert["alert_id"] if alert else None)

    mounted_for_rule0: list[Path | str] = [out_dir, *read_only_paths, *protect_locks]
    if workspace_root is not None:
        mounted_for_rule0.append(workspace_root)
    if alert is not None:
        ev = alert.get("evidence", {})
        for key in ("t0_promotion_path", "candidate_artifacts_root"):
            if isinstance(ev.get(key), str) and ev[key]:
                mounted_for_rule0.append(ev[key])
        for p in ev.get("eval_receipts_paths") or []:
            if isinstance(p, str) and p:
                mounted_for_rule0.append(p)

    enforce_lane_policy(
        lane,
        mounted_paths=mounted_for_rule0,
        allow_isolated_research_arm=allow_isolated_research_arm,
        research_arm_declaration=research_arm_declaration,
    )

    resolved_ro: list[Path] = []
    for raw_ro in read_only_paths:
        p = Path(raw_ro).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Read-only path does not exist: {p}")
        resolved_ro.append(p)

    resolved_locks = [Path(raw_lk).expanduser().resolve() for raw_lk in protect_locks]
    resolved_out = assert_isolated_out_dir(
        out_dir,
        read_only_paths=resolved_ro,
        protect_locks=resolved_locks,
        workspace_root=workspace_root,
        require_empty=True,
    )

    pre_snapshot = snapshot_protected_paths(resolved_locks)

    resolved_out.mkdir(parents=True, exist_ok=True)
    (resolved_out / "candidate").mkdir(parents=True, exist_ok=True)

    atomic_write_json(
        resolved_out / "LOCK_SNAPSHOT_PRE.json",
        {"captured_at": utc_now_iso(), "e_run_id": effective_run_id, **pre_snapshot.to_dict()},
    )

    skill = skill_path if skill_path is not None else default_skill_path()
    prompt_text = render_startup_prompt(
        e_run_id=effective_run_id,
        mode=mode,
        lane=lane,
        task=task,
        out_dir=resolved_out,
        read_only_paths=resolved_ro,
        protect_locks=resolved_locks,
        skill_path=skill,
        from_ruler_id=from_ruler_id,
        timeout_sec=timeout_sec,
        max_budget_usd=max_budget_usd,
        alert=alert,
    )
    prompt_file = resolved_out / "E_PROMPT.md"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    proposal_path = resolved_out / "VNEXT_PROPOSAL.json"
    prediction_path = resolved_out / "PRE_REVEAL_PREDICTION.json"
    falsification_path = resolved_out / "FALSIFICATION_REPORT.md"

    substitutions = {
        "e_run_id": effective_run_id,
        "out_dir": str(resolved_out),
        "prompt_file": str(prompt_file),
        "proposal_path": str(proposal_path),
        "prediction_path": str(prediction_path),
        "falsification_path": str(falsification_path),
        "skill_path": str(skill),
        "lane": lane,
        "task": task,
        "mode": mode,
    }

    def _substitute(tok: str) -> str:
        out = tok
        for k, v in substitutions.items():
            out = out.replace("{" + k + "}", v)
        return out

    cmd = tuple(_substitute(tok) for tok in cmd_template)

    env = os.environ.copy()
    pkg_root = str(Path(__file__).resolve().parent.parent)
    existing_py_path = env.get("PYTHONPATH", "")
    py_parts = [p for p in existing_py_path.split(os.pathsep) if p and p != "."]
    if pkg_root not in py_parts:
        py_parts.insert(0, pkg_root)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    env.update(
        {
            "E_AGENT_RUN_ID": effective_run_id,
            "E_AGENT_MODE": mode,
            "E_AGENT_LANE": lane,
            "E_AGENT_TASK": task,
            "E_AGENT_FROM_RULER_ID": from_ruler_id,
            "E_AGENT_OUT_DIR": str(resolved_out),
            "E_AGENT_PROMPT_FILE": str(prompt_file),
            "E_AGENT_PROPOSAL_PATH": str(proposal_path),
            "E_AGENT_PREDICTION_PATH": str(prediction_path),
            "E_AGENT_FALSIFICATION_PATH": str(falsification_path),
            "E_AGENT_SKILL_PATH": str(skill),
            "E_AGENT_READ_ONLY_PATHS": json.dumps([str(p) for p in resolved_ro], ensure_ascii=False),
            "E_AGENT_PROTECT_LOCKS": json.dumps([str(p) for p in resolved_locks], ensure_ascii=False),
            "E_AGENT_TIMEOUT_SEC": str(timeout_sec),
            "E_AGENT_MAX_BUDGET_USD": f"{max_budget_usd:.4f}",
        }
    )

    started_at = utc_now_iso()
    t0 = time.monotonic()
    timed_out = False
    launch_error: OSError | None = None
    returncode: int | None = None
    stdout_text = ""
    stderr_text = ""

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(resolved_out),
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        launch_error = exc
    else:
        try:
            stdout_text, stderr_text = proc.communicate(input=prompt_text, timeout=timeout_sec)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group_and_reap(proc)
            try:
                out_rem, err_rem = proc.communicate(timeout=2)
                stdout_text = out_rem or ""
                stderr_text = err_rem or ""
            except Exception:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            returncode = proc.returncode

    elapsed_sec = round(time.monotonic() - t0, 3)
    (resolved_out / "agent_stdout.log").write_text(stdout_text, encoding="utf-8")
    (resolved_out / "agent_stderr.log").write_text(stderr_text, encoding="utf-8")

    # Always verify protected locks AFTER the child process group is completely dead and reaped.
    try:
        lock_check = assert_protected_paths_untouched(pre_snapshot)
    except ProtectedLockTamperError as tamper_exc:
        atomic_write_json(
            resolved_out / "TAMPER_VIOLATION.json",
            {"detected_at": utc_now_iso(), "e_run_id": effective_run_id, **tamper_exc.verification.to_dict()},
        )
        _invalidate_proposal(
            resolved_out,
            "protected_lock_tampered",
            {"protected_locks_untouched": False, "lock_verification": tamper_exc.verification.to_dict()},
        )
        atomic_write_json(
            resolved_out / "E_RUN_RECEIPT.json",
            {
                "e_run_id": effective_run_id,
                "status": "tampered",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "timed_out": timed_out,
                "protected_locks_untouched": False,
                "lock_verification": tamper_exc.verification.to_dict(),
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                "requires_human_signoff": True,
                "auto_activate": False,
            },
        )
        raise

    if launch_error is not None:
        atomic_write_json(
            resolved_out / "E_RUN_RECEIPT.json",
            {
                "e_run_id": effective_run_id,
                "status": "launch_failed",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "error_type": type(launch_error).__name__,
                "error": str(launch_error),
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        raise AgentExecutionError(
            f"Failed to launch E Agent command {cmd[0]!r}: {type(launch_error).__name__}: {launch_error}"
        ) from launch_error

    if timed_out:
        atomic_write_json(
            resolved_out / "E_RUN_RECEIPT.json",
            {
                "e_run_id": effective_run_id,
                "status": "timeout",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        raise AgentExecutionError(f"E Agent timed out after {timeout_sec}s (out_dir={resolved_out})")

    if returncode != 0:
        atomic_write_json(
            resolved_out / "E_RUN_RECEIPT.json",
            {
                "e_run_id": effective_run_id,
                "status": "failed",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": None,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        raise AgentExecutionError(
            f"E Agent exited with code {returncode} (out_dir={resolved_out}, stderr={stderr_text[:300]!r})"
        )

    # Check post-run cost receipt before accepting any proposal.
    raw_proposal: dict[str, Any] | None = None
    if proposal_path.is_file():
        loaded = strict_load_json(proposal_path)
        if isinstance(loaded, dict):
            raw_proposal = loaded

    observed_cost_usd = _extract_observed_cost_usd(resolved_out, raw_proposal)
    if observed_cost_usd is not None and observed_cost_usd > max_budget_usd:
        _invalidate_proposal(
            resolved_out,
            "budget_exceeded",
            {
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": observed_cost_usd,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            },
        )
        atomic_write_json(
            resolved_out / "E_RUN_RECEIPT.json",
            {
                "e_run_id": effective_run_id,
                "status": "budget_exceeded",
                "mode": mode,
                "lane": lane,
                "task": task,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": elapsed_sec,
                "returncode": returncode,
                "protected_locks_untouched": True,
                "max_budget_usd": max_budget_usd,
                "observed_cost_usd": observed_cost_usd,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                "requires_human_signoff": True,
                "auto_activate": False,
            },
        )
        raise BudgetExceededError(
            f"E Agent run exceeded budget cap: observed_cost_usd={observed_cost_usd:.4f} > "
            f"max_budget_usd={max_budget_usd:.4f} (e_run_id={effective_run_id})"
        )

    if not proposal_path.is_file():
        raise ContractError(f"E Agent exited 0 without producing VNEXT_PROPOSAL.json at {proposal_path}")

    proposal = validate_vnext_proposal(
        raw_proposal if raw_proposal is not None else strict_load_json(proposal_path),
        base_dir=resolved_out,
        verify_files=True,
        confine_to_base_dir=True,
        expected_run_id=effective_run_id,
    )

    pred_file_path = Path(proposal["prediction_file"])
    if not pred_file_path.is_absolute():
        pred_file_path = (resolved_out / pred_file_path).resolve()
    pred_doc = validate_prediction(strict_load_json(pred_file_path), verify_hash=True)

    alert_anchor_ids = _extract_alert_anchor_ids(alert)
    if alert_anchor_ids:
        assert_fresh_prediction_eval_ids([row["eval_id"] for row in pred_doc["predictions"]], alert_anchor_ids)

    overfit = evaluate_overfit_guard(
        pred_doc["external_anchor_count_n"],
        pred_doc["candidate_rulers_tried_m"],
        allow_overfit_override=bool(pred_doc.get("overfit_risk_flag", False)),
    )
    if overfit.overfit_risk_flag and not pred_doc.get("overfit_risk_flag", False):
        raise OverfitGuardError(
            f"Proposal prediction hides small-sample overfit risk without overfit_risk_flag=true: {overfit.reason}"
        )

    atomic_write_json(
        resolved_out / "E_RUN_RECEIPT.json",
        {
            "e_run_id": effective_run_id,
            "status": "proposed",
            "mode": mode,
            "lane": lane,
            "task": task,
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "elapsed_sec": elapsed_sec,
            "returncode": returncode,
            "protected_locks_untouched": lock_check.untouched,
            "proposal_path": str(proposal_path),
            "prediction_file": str(pred_file_path),
            "prediction_sha256": proposal["prediction_sha256"],
            "overfit_risk_flag": overfit.overfit_risk_flag,
            "max_budget_usd": max_budget_usd,
            "observed_cost_usd": observed_cost_usd,
            "budget_enforced_mode": BUDGET_ENFORCED_MODE,
            "requires_human_signoff": True,
            "auto_activate": False,
        },
    )

    return RunResult(
        e_run_id=effective_run_id,
        mode=mode,
        lane=lane,
        task=task,
        out_dir=str(resolved_out),
        proposal_path=str(proposal_path),
        prediction_file=str(pred_file_path),
        prediction_sha256=proposal["prediction_sha256"],
        falsification_report_path=str(
            (resolved_out / proposal["falsification_report_path"]).resolve()
            if not Path(proposal["falsification_report_path"]).is_absolute()
            else Path(proposal["falsification_report_path"]).resolve()
        ),
        protected_locks_untouched=lock_check.untouched,
        elapsed_sec=elapsed_sec,
        agent_cmd=cmd,
        max_budget_usd=max_budget_usd,
        observed_cost_usd=observed_cost_usd,
    )


def _load_cooldown_state(state_path: Path) -> dict[str, float]:
    if not state_path.is_file():
        return {}
    try:
        doc = strict_load_json(state_path)
    except Exception:
        return {}
    raw = doc.get("last_run_epoch") if isinstance(doc, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def _save_cooldown_state(state_path: Path, last_run_epoch: dict[str, float]) -> None:
    atomic_write_json(state_path, {"updated_at": utc_now_iso(), "last_run_epoch": last_run_epoch})


def _load_sidecar_state(sidecar_path: Path) -> dict[str, Any] | None:
    if not sidecar_path.is_file():
        return None
    try:
        doc = strict_load_json(sidecar_path)
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _collect_evidence_read_only_paths(alert: dict[str, Any]) -> list[Path]:
    ev = alert.get("evidence") or {}
    candidates: list[str] = []
    for key in ("t0_promotion_path", "candidate_artifacts_root"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())
    for item in ev.get("eval_receipts_paths") or []:
        if isinstance(item, str) and item.strip():
            candidates.append(item.strip())
    seen: set[str] = set()
    existing: list[Path] = []
    for raw in candidates:
        p = Path(raw).expanduser().resolve()
        s = str(p)
        if s not in seen and p.exists():
            seen.add(s)
            existing.append(p)
    return existing


_NON_RETRYABLE_ERRORS = (
    Rule0ViolationError,
    ProtectedLockTamperError,
    AnchorLeakageError,
    IsolationViolationError,
)


def consume_alerts(
    *,
    alerts_dir: Path | str,
    workspace_root: Path | str = DEFAULT_WORKSPACE_ROOT,
    cooldown_sec: int = DEFAULT_COOLDOWN_SEC,
    max_runs: int = 1,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    read_only_paths: Sequence[Path | str] = (),
    protect_locks: Sequence[Path | str] = (),
    agent_cmd: Sequence[str] | str | None = None,
    retry_failed: bool = False,
    allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None,
    skill_path: Path | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Consume `open` `ruler-alert-v1` alerts without adding unknown fields to shared alert JSON files.

    Runtime state (in_progress/failed/attempts/proposal paths) is recorded strictly in
    `<workspace_root>/_consumer_state/<alert_id>.json`. The shared `ruler_alert.json` only ever
    keeps its exact 12 closed-set contract keys, updating `status` to `"proposed"` upon success.
    """
    if cooldown_sec < 0:
        raise ValueError(f"cooldown_sec must be >= 0, got {cooldown_sec}")
    if max_runs < 1:
        raise ValueError(f"max_runs must be >= 1, got {max_runs}")

    alerts_root = Path(alerts_dir).expanduser().resolve()
    if not alerts_root.is_dir():
        raise FileNotFoundError(f"Alerts directory does not exist: {alerts_root}")

    ws_root = Path(workspace_root).expanduser().resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    sidecar_dir = ws_root / "_consumer_state"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    lock_file = alerts_root / ".e_agent_consume.lock"
    cooldown_file = ws_root / ".e_agent_cooldown.json"

    with lock_file.open("a+", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentConsumerError(
                f"Another e-agent consume-alerts process holds lock {lock_file}"
            ) from exc

        try:
            cooldown_map = _load_cooldown_state(cooldown_file)
            candidates: list[tuple[str, str, Path, dict[str, Any]]] = []
            skipped_non_open = 0
            skipped_failed: list[dict[str, Any]] = []
            invalid_files: list[dict[str, str]] = []

            for path in sorted(alerts_root.glob("*.json")):
                if path.name.startswith("."):
                    continue
                try:
                    doc = validate_ruler_alert(strict_load_json(path))
                except Exception as exc:
                    invalid_files.append({"path": str(path), "error": str(exc)})
                    continue
                if doc["status"] != "open":
                    skipped_non_open += 1
                    continue
                candidates.append((doc["created_at"], doc["alert_id"], path, doc))

            candidates.sort(key=lambda item: (item[0], item[1], item[2].name))

            processed = 0
            proposed = 0
            failed = 0
            skipped_cooldown: list[dict[str, Any]] = []
            results: list[dict[str, Any]] = []

            for _, _, alert_path, alert_doc in candidates:
                if processed >= max_runs:
                    break

                alert_id = alert_doc["alert_id"]
                lane = alert_doc["lane"]
                task = alert_doc["task"]
                sidecar_path = sidecar_dir / f"{alert_id}.json"
                prev_sidecar = _load_sidecar_state(sidecar_path)

                if prev_sidecar is not None and prev_sidecar.get("status") == "failed":
                    is_retryable = bool(prev_sidecar.get("retryable", False))
                    if not retry_failed or not is_retryable:
                        skipped_failed.append(
                            {
                                "alert_id": alert_id,
                                "alert_path": str(alert_path),
                                "sidecar_path": str(sidecar_path),
                                "error_type": prev_sidecar.get("error_type"),
                                "retryable": is_retryable,
                                "attempts": prev_sidecar.get("attempts", 1),
                            }
                        )
                        continue

                key = f"{lane}:{task}"
                current_ts = now_epoch if now_epoch is not None else time.time()
                last_ts = cooldown_map.get(key)
                if last_ts is not None and (current_ts - last_ts) < cooldown_sec:
                    remaining = round(cooldown_sec - (current_ts - last_ts), 2)
                    skipped_cooldown.append(
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "lane": lane,
                            "task": task,
                            "cooldown_remaining_sec": remaining,
                        }
                    )
                    continue

                processed += 1
                attempts = int(prev_sidecar.get("attempts", 0)) + 1 if prev_sidecar else 1
                e_run_id = _generate_run_id(lane, task, alert_id)
                out_dir = ws_root / e_run_id
                started_at = utc_now_iso()

                # Record in_progress strictly in the isolated sidecar (NEVER mutate shared ruler_alert.json!).
                atomic_write_json(
                    sidecar_path,
                    {
                        "alert_id": alert_id,
                        "alert_path": str(alert_path),
                        "lane": lane,
                        "task": task,
                        "status": "in_progress",
                        "e_run_id": e_run_id,
                        "workspace_dir": str(out_dir),
                        "started_at": started_at,
                        "attempts": attempts,
                        "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                    },
                )

                try:
                    ev_paths = _collect_evidence_read_only_paths(alert_doc)
                    merged_ro: list[Path] = []
                    seen_ro: set[str] = set()
                    for raw_p in [*read_only_paths, *ev_paths]:
                        rp = Path(raw_p).expanduser().resolve()
                        if str(rp) not in seen_ro:
                            seen_ro.add(str(rp))
                            merged_ro.append(rp)

                    run_res = run_e_agent_session(
                        mode="alert",
                        lane=lane,
                        task=task,
                        out_dir=out_dir,
                        read_only_paths=merged_ro,
                        protect_locks=protect_locks,
                        workspace_root=ws_root,
                        from_ruler_id=alert_doc["ruler_id"],
                        alert=alert_doc,
                        e_run_id=e_run_id,
                        timeout_sec=timeout_sec,
                        max_budget_usd=max_budget_usd,
                        agent_cmd=agent_cmd,
                        allow_isolated_research_arm=allow_isolated_research_arm,
                        research_arm_declaration=research_arm_declaration,
                        skill_path=skill_path,
                    )
                except (
                    Rule0ViolationError,
                    ProtectedLockTamperError,
                    IsolationViolationError,
                    OverfitGuardError,
                    AnchorLeakageError,
                    BudgetExceededError,
                    AgentExecutionError,
                    ContractError,
                    OSError,
                    ValueError,
                ) as exc:
                    retryable = not isinstance(exc, _NON_RETRYABLE_ERRORS)
                    atomic_write_json(
                        sidecar_path,
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "lane": lane,
                            "task": task,
                            "status": "failed",
                            "e_run_id": e_run_id,
                            "workspace_dir": str(out_dir),
                            "started_at": started_at,
                            "finished_at": utc_now_iso(),
                            "attempts": attempts,
                            "retryable": retryable,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                        },
                    )
                    cooldown_map[key] = current_ts
                    _save_cooldown_state(cooldown_file, cooldown_map)

                    failed += 1
                    results.append(
                        {
                            "alert_id": alert_id,
                            "alert_path": str(alert_path),
                            "sidecar_path": str(sidecar_path),
                            "lane": lane,
                            "task": task,
                            "status": "failed",
                            "retryable": retryable,
                            "attempts": attempts,
                            "e_run_id": e_run_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    continue

                # Update ONLY the contract-compliant `status` field in shared ruler_alert.json (exact 12 keys).
                updated_alert = {k: alert_doc[k] for k in RULER_ALERT_KEYS}
                updated_alert["status"] = "proposed"
                validate_ruler_alert(updated_alert)
                atomic_write_json(alert_path, updated_alert)

                atomic_write_json(
                    sidecar_path,
                    {
                        "alert_id": alert_id,
                        "alert_path": str(alert_path),
                        "lane": lane,
                        "task": task,
                        "status": "proposed",
                        "e_run_id": e_run_id,
                        "workspace_dir": str(out_dir),
                        "started_at": started_at,
                        "finished_at": utc_now_iso(),
                        "attempts": attempts,
                        "proposal_path": run_res.proposal_path,
                        "prediction_file": run_res.prediction_file,
                        "prediction_sha256": run_res.prediction_sha256,
                        "protected_locks_untouched": run_res.protected_locks_untouched,
                        "max_budget_usd": run_res.max_budget_usd,
                        "observed_cost_usd": run_res.observed_cost_usd,
                        "budget_enforced_mode": run_res.budget_enforced_mode,
                        "requires_human_signoff": True,
                        "auto_activate": False,
                    },
                )

                cooldown_map[key] = current_ts
                _save_cooldown_state(cooldown_file, cooldown_map)

                proposed += 1
                results.append(
                    {
                        "alert_id": alert_id,
                        "alert_path": str(alert_path),
                        "sidecar_path": str(sidecar_path),
                        "lane": lane,
                        "task": task,
                        "status": "proposed",
                        "attempts": attempts,
                        "e_run_id": e_run_id,
                        "run": run_res.to_dict(),
                    }
                )

            return {
                "alerts_dir": str(alerts_root),
                "workspace_root": str(ws_root),
                "sidecar_dir": str(sidecar_dir),
                "processed": processed,
                "proposed": proposed,
                "failed": failed,
                "skipped_cooldown": skipped_cooldown,
                "skipped_failed": skipped_failed,
                "skipped_non_open": skipped_non_open,
                "invalid_files": invalid_files,
                "results": results,
                "budget_enforced_mode": BUDGET_ENFORCED_MODE,
                "requires_human_signoff": True,
                "auto_activate": False,
            }
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
