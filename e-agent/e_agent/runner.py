"""Single-session autonomous E Agent launcher and alert consumer with strict isolation and guardrails."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl, json, math, os, re, secrets, shlex, signal, subprocess, time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence
from . import contracts as C, guard as G

DEFAULT_WORKSPACE_ROOT = Path("/mnt/zt/disk4/e-agent-runs")
DEFAULT_AGENT_CMD: tuple[str, ...] = ("codex", "exec", "--skip-git-repo-check", "--sandbox", "workspace-write", "--output-last-message", "{last_message_path}", "-")
DEFAULT_TIMEOUT_SEC, DEFAULT_MAX_BUDGET_USD, DEFAULT_COOLDOWN_SEC = 1800, 10.0, 3600
BUDGET_ENFORCED_MODE, STDERR_TAIL_EXCERPT_MAX_CHARS = "post_run_cost_check_plus_timeout", 1200
COST_TRACKING_RECEIPT_USD, COST_TRACKING_SUBSCRIPTION_UNMETERED, COST_TRACKING_UNREPORTED = "receipt_usd", "subscription_unmetered", "unreported"
_FORBIDDEN_BINS = frozenset({"agy", "antigravity"})
_CODEX_PROXY_KEYS = frozenset("HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy".split())
_URL_CREDS_RE, _ANSI_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)@"), re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TOK_RES = ((re.compile(r"(?im)^\s*tokens\s+used\s*\r?\n\s*([0-9][0-9,]*)\s*$"), 1, 0), (re.compile(r"(?im)^\s*(tokens\s+used\s*[:=]\s*([0-9][0-9,]*).*)$"), 2, 1))
_NON_RETRYABLE = (G.Rule0ViolationError, G.ProtectedLockTamperError, G.AnchorLeakageError, G.IsolationViolationError)
_BOOT_ONLY = frozenset("ruler_id candidate_dir report_path smoke_verification_path validation_lock_draft_path candidate_files_count".split())
_VNEXT_ONLY = frozenset("prediction_file prediction_sha256 falsification_report_path".split())
_RUN_ERRORS = (*_NON_RETRYABLE, G.OverfitGuardError, C.ContractError, OSError, ValueError)
_ARTS = (
    ("prompt_file", "E_AGENT_PROMPT_FILE", "E_PROMPT.md"), ("prediction_path", "E_AGENT_PREDICTION_PATH", "PRE_REVEAL_PREDICTION.json"),
    ("falsification_path", "E_AGENT_FALSIFICATION_PATH", "FALSIFICATION_REPORT.md"), ("report_path", "E_AGENT_BOOTSTRAP_REPORT_PATH", "BOOTSTRAP_REPORT.md"),
    ("smoke_verification_path", "E_AGENT_SMOKE_VERIFICATION_PATH", "SMOKE_VERIFICATION.json"), ("validation_lock_draft_path", "E_AGENT_VALIDATION_LOCK_DRAFT_PATH", "VALIDATION_LOCK_DRAFT.json"),
    ("last_message_path", "E_AGENT_LAST_MESSAGE_PATH", "agent_last_message.txt"),
)
_SIDE_KEYS = "proposal_path prediction_file prediction_sha256 protected_locks_untouched timed_out_after_deliverables max_budget_usd observed_cost_usd cost_tracking_mode observed_tokens last_message_path env_file_loaded env_file_keys_count budget_enforced_mode requires_human_signoff auto_activate".split()

class AgentExecutionError(RuntimeError):
    """E Agent subprocess failed to launch, exited non-zero, or timed out."""
class BudgetExceededError(AgentExecutionError):
    """Backend cost receipt reported total_cost_usd > max_budget_usd."""
class ConcurrentConsumerError(RuntimeError):
    """Another consume-alerts process already holds the alerts lock."""
class RunResult(SimpleNamespace):
    def to_dict(self) -> dict[str, Any]:
        drop = _VNEXT_ONLY if self.mode == "bootstrap" else _BOOT_ONLY
        return {**{k: v for k, v in vars(self).items() if k not in drop}, "agent_cmd": list(self.agent_cmd), "requires_human_signoff": True, "auto_activate": False}
def default_skill_path() -> Path:
    return Path(__file__).resolve().parent.parent / "SKILL.md"
def _is_codex(cmd: Sequence[str]) -> bool:
    return bool(cmd) and Path(cmd[0]).name.lower() == "codex"
def _cost_mode(cost: float | None, cmd: Sequence[str]) -> str:
    if cost is not None:
        return COST_TRACKING_RECEIPT_USD
    return COST_TRACKING_SUBSCRIPTION_UNMETERED if _is_codex(cmd) else COST_TRACKING_UNREPORTED
def resolve_agent_cmd(agent_cmd: Sequence[str] | str | None = None) -> tuple[str, ...]:
    raw = (os.environ.get("E_AGENT_CMD", "").strip() or DEFAULT_AGENT_CMD) if agent_cmd is None else agent_cmd
    toks = tuple(shlex.split(raw)) if isinstance(raw, str) else tuple(str(x) for x in raw if str(x))
    if not toks or Path(toks[0]).name.lower() in _FORBIDDEN_BINS:
        raise ValueError(f"Invalid or forbidden agent backend {toks[:1]!r}: AGY/antigravity forbidden.")
    return toks
def parse_env_file(path: Path) -> dict[str, str]:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Environment file does not exist: {target}")
    parsed: dict[str, str] = {}
    for ln, raw in enumerate(target.read_text("utf-8").splitlines(), 1):
        s = re.sub(r"^export[ \t]+", "", raw.strip())
        if not s or s.startswith("#"):
            continue
        k, sep, v = (p.strip() for p in s.partition("="))
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"Invalid env entry at {target}:{ln}: {k!r}")
        q = len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"')
        parsed[k] = (v[1:-1].replace('\\"', '"').replace("\\\\", "\\") if v[0] == '"' else v[1:-1]) if q else re.split(r"\s+#", v, maxsplit=1)[0].strip()
    return parsed
def _resolve_env_plan(cmd: Sequence[str], env_file: Path | str | None) -> tuple[Path | None, dict[str, str], bool]:
    dp = Path("~/.codex/.env").expanduser()
    p = Path(env_file).expanduser().resolve() if env_file is not None else (dp.resolve() if _is_codex(cmd) and dp.is_file() else None)
    return (p, parse_env_file(p), env_file is not None) if p is not None else (None, {}, False)
def _collect_secrets(parsed: dict[str, str]) -> tuple[str, ...]:
    found = {v for k, v in parsed.items() if len(v) >= 3 and any(m in k.upper() for m in ("KEY", "TOKEN", "SECRET", "PASS"))}
    for m in (m for v in parsed.values() for m in _URL_CREDS_RE.finditer(v)):
        found.update(x for x in (m.group(2), m.group(2).split(":", 1)[1] if ":" in m.group(2) else "") if len(x) >= 3)
    return tuple(sorted(found, key=len, reverse=True))
def _redact(obj: Any, secs: Sequence[str]) -> Any:
    if isinstance(obj, str):
        out = _URL_CREDS_RE.sub(r"\1[REDACTED]@", obj)
        for s in secs:
            out = out.replace(s, "[REDACTED]")
        return out
    return [_redact(x, secs) for x in obj] if isinstance(obj, list) else ({k: _redact(v, secs) for k, v in obj.items()} if isinstance(obj, dict) else obj)
def _load_usage(s: str) -> dict[str, Any] | None:
    try:
        u = json.loads(s).get("usage")
        return u if isinstance(u, dict) and type(u.get("input_tokens")) is int and type(u.get("output_tokens")) is int else None
    except Exception:
        return None
def _extract_tokens(stderr_text: str, stdout_text: str) -> dict[str, Any] | None:
    for src, raw in (("stderr", stderr_text), ("stdout", stdout_text)):
        clean = _ANSI_RE.sub("", raw or "")
        for rx, ng, rg in _TOK_RES:
            if ms := list(rx.finditer(clean)):
                return {"total_tokens": int(ms[-1].group(ng).replace(",", "")), "source": src, "raw": ms[-1].group(rg).strip() if rg else f"tokens used: {ms[-1].group(1)}"}
        if usages := [u for ln in clean.splitlines() if "usage" in ln and (s := ln.strip()).startswith("{") and (u := _load_usage(s))]:
            tin, tout = sum(u["input_tokens"] for u in usages), sum(u["output_tokens"] for u in usages)
            tc = sum(u["cached_input_tokens"] for u in usages if type(u.get("cached_input_tokens")) is int)
            return {"total_tokens": tin + tout, "input_tokens": tin, "cached_input_tokens": tc, "output_tokens": tout, "source": src}
    return None
def _gen_run_id(lane: str, task: str, tag: str | None = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", "-".join(p for p in ("e", lane, task, tag, ts, secrets.token_hex(4)) if p))[:96]
def render_startup_prompt(
    *, e_run_id: str, mode: str, lane: str, task: str, out_dir: Path, read_only_paths: Sequence[Path],
    protect_locks: Sequence[Path], skill_path: Path, from_ruler_id: str, timeout_sec: int, max_budget_usd: float,
    alert: dict[str, Any] | None = None, spec_paths: Sequence[Path] = (),
    ruler_id: str | None = None, explicit_ruler_id: bool = False,
) -> str:
    fmt = lambda ps: "\n".join(f"- `{p}`" for p in ps) if ps else "- （无）"
    skill = skill_path.read_text("utf-8").strip() if skill_path.is_file() else ""
    hdr = f"`e_run_id`: `{e_run_id}` | `{lane}`/`{task}` | `${max_budget_usd:.2f}`/`{timeout_sec}s` | `{out_dir}`"
    if mode == "bootstrap":
        rid, cand, drf = ruler_id or f"{task}-v1", out_dir / "candidate", out_dir / "VALIDATION_LOCK_DRAFT.json"
        cmd = f'python3 -m e_agent.cli seal-lock-draft --e-run-id "{e_run_id}" --lane "{lane}" --task "{task}" --ruler-id "{rid}" --candidate-dir "{cand}" --out "{drf}"'
        return f"# E Agent bootstrap\n- {hdr} | `ruler_id`: `{rid}`\n## 规格\n{fmt(spec_paths)}\n## 只读\n{fmt(read_only_paths)}\n## 锁\n{fmt(protect_locks)}\n```bash\n{cmd}\n```\n---\n\n{skill}\n"
    ak = ("alert_id", "run_id", "ruler_id", "ruler_sha256", "reason", "summary", "evidence")
    ablk = f"\n## 告警\n```json\n{json.dumps({k: alert[k] for k in ak}, indent=2, ensure_ascii=False)}\n```\n" if alert else ""
    return f"# E Agent {mode}\n- {hdr} | 基线 `{from_ruler_id}`\n## 只读\n{fmt(read_only_paths)}\n## 锁\n{fmt(protect_locks)}{ablk}\n---\n\n{skill}\n"
def _invalidate_proposal(out_dir: Path, reason: str, extra: dict[str, Any] | None = None, *, prop_name: str = "VNEXT_PROPOSAL.json") -> None:
    pp = out_dir / prop_name
    payload: dict[str, Any] = {"invalidated_at": C.utc_now_iso(), "invalidated_reason": reason, "auto_activate": False, "requires_human_signoff": True, **(extra or {})}
    if pp.is_symlink():
        payload["original_proposal_symlink_rejected"] = True
    elif pp.is_file() and pp.resolve().is_relative_to(out_dir.resolve()):
        try:
            payload["original_proposal"] = C.strict_load_json(pp)
        except Exception as exc:
            payload["original_proposal_read_error"] = str(exc)
    pp.unlink(missing_ok=True)
    C.atomic_write_json(out_dir / f"{prop_name.removesuffix('.json')}.INVALIDATED.json", payload)
def validate_max_budget_usd(max_budget_usd: Any) -> float:
    ok = not isinstance(max_budget_usd, bool) and isinstance(max_budget_usd, (int, float))
    if not (ok and math.isfinite(float(max_budget_usd)) and float(max_budget_usd) > 0.0):
        raise ValueError(f"max_budget_usd must be finite and > 0, got {max_budget_usd!r}")
    return float(max_budget_usd)
def _extract_cost(out_dir: Path, prop: dict[str, Any] | None = None, *, best_effort: bool = False) -> float | None:
    try:
        cands = [prop["total_cost_usd"]] if isinstance(prop, dict) and prop.get("total_cost_usd") is not None else []
        if (rp := out_dir / "AGENT_COST_RECEIPT.json").is_file():
            doc = C.strict_load_json(rp)
            C._chk(isinstance(doc, dict), f"AGENT_COST_RECEIPT.json must be object: {rp}")
            if doc.get("total_cost_usd") is not None:
                cands.append(doc["total_cost_usd"])
        for raw in cands:
            ok = not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(float(raw))
            C._chk(ok and float(raw) >= 0.0, f"Invalid total_cost_usd: {raw!r}")
        return max(float(x) for x in cands) if cands else None
    except Exception:
        if best_effort:
            return None
        raise
def _kill_pg(proc: subprocess.Popen[str], grace: float = 1.5, dgrace: float = 0.2) -> None:
    def _sig(s: int) -> bool:
        try:
            return os.killpg(proc.pid, s) is None
        except OSError as exc:
            return isinstance(exc, PermissionError)
    if proc.poll() is not None and not _sig(0):
        return
    _sig(signal.SIGTERM)
    dl = time.monotonic() + (dgrace if proc.poll() is not None else grace)
    while time.monotonic() < dl and (proc.poll() is None or _sig(0)):
        time.sleep(0.02)
        dl = min(dl, time.monotonic() + dgrace) if proc.poll() is not None else dl
    _sig(signal.SIGKILL)
    proc.wait() if proc.poll() is None else None
    end = time.monotonic() + 5.0
    while _sig(signal.SIGKILL) and time.monotonic() < end:
        time.sleep(0.02)
def _dedup_paths(paths: Sequence[Path | str], *, require_exists: bool = False, only_existing: bool = False, label: str = "Path") -> list[Path]:
    res = list(dict.fromkeys(Path(r).expanduser().resolve() for r in paths))
    if require_exists and (miss := next((p for p in res if not p.exists()), None)):
        raise FileNotFoundError(f"{label} does not exist: {miss}")
    return [p for p in res if p.exists()] if only_existing else res
def _alert_ev_paths(alert: dict[str, Any] | None) -> list[str]:
    ev = (alert or {}).get("evidence") or {}
    return [x.strip() for x in (ev.get("t0_promotion_path"), ev.get("candidate_artifacts_root"), *(ev.get("eval_receipts_paths") or [])) if isinstance(x, str) and x.strip()]
def _load_dict(path: Path) -> dict[str, Any] | None:
    try:
        return doc if path.is_file() and isinstance(doc := C.strict_load_json(path), dict) else None
    except Exception:
        return None
def run_e_agent_session(
    *, mode: str, lane: str, task: str, out_dir: Path | str, read_only_paths: Sequence[Path | str] = (),
    spec_paths: Sequence[Path | str] = (), protect_locks: Sequence[Path | str] = (),
    workspace_root: Path | str | None = None, from_ruler_id: str = "none", ruler_id: str | None = None,
    alert: dict[str, Any] | None = None, e_run_id: str | None = None, timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD, agent_cmd: Sequence[str] | str | None = None,
    env_file: Path | str | None = None, allow_isolated_research_arm: bool = False,
    research_arm_declaration: str | None = None, skill_path: Path | None = None,
) -> RunResult:
    if mode not in ("init", "alert", "bootstrap") or timeout_sec <= 0:
        raise ValueError(f"Invalid mode={mode!r} or timeout_sec={timeout_sec}")
    is_boot, max_budget_usd = mode == "bootstrap", validate_max_budget_usd(max_budget_usd)
    C.validate_safe_id(task, "task") if is_boot else None
    exp_rid = ruler_id.strip() if ruler_id is not None else None
    if ruler_id is not None and not exp_rid:
        raise ValueError("ruler_id must be non-empty when provided")
    sug_rid, cmd_tpl = exp_rid or f"{task}-v1", resolve_agent_cmd(agent_cmd)
    run_id = e_run_id or _gen_run_id(lane, task, alert["alert_id"] if alert else ("bootstrap" if is_boot else None))
    mnt = [out_dir, *spec_paths, *read_only_paths, *protect_locks, *filter(None, (workspace_root, env_file)), *_alert_ev_paths(alert)]
    G.enforce_lane_policy(lane, mounted_paths=mnt, allow_isolated_research_arm=allow_isolated_research_arm, research_arm_declaration=research_arm_declaration)
    res_env, parsed_env, explicit_env = _resolve_env_plan(cmd_tpl, env_file)
    res_specs, res_ro = _dedup_paths(spec_paths, require_exists=True, label="Spec path"), _dedup_paths(read_only_paths, require_exists=True, label="Read-only path")
    all_ro, res_locks = _dedup_paths((*res_specs, *res_ro)), [Path(p).expanduser().resolve() for p in protect_locks]
    res_out = G.assert_isolated_out_dir(out_dir, read_only_paths=all_ro, protect_locks=res_locks, workspace_root=workspace_root, require_empty=True)
    pre_snap = G.snapshot_protected_paths(res_locks)
    (res_out / "candidate").mkdir(parents=True, exist_ok=True)
    C.atomic_write_json(res_out / "LOCK_SNAPSHOT_PRE.json", {"captured_at": C.utc_now_iso(), "e_run_id": run_id, **pre_snap.to_dict()})
    skill, ro_p = skill_path or default_skill_path(), ([p for p in res_ro if str(p) not in {str(s) for s in res_specs}] if is_boot else all_ro)
    prompt_text = render_startup_prompt(e_run_id=run_id, mode=mode, lane=lane, task=task, out_dir=res_out, read_only_paths=ro_p, protect_locks=res_locks, skill_path=skill, from_ruler_id=from_ruler_id, timeout_sec=timeout_sec, max_budget_usd=max_budget_usd, alert=alert, spec_paths=res_specs, ruler_id=sug_rid, explicit_ruler_id=exp_rid is not None)
    prop_name = "BOOTSTRAP_PROPOSAL.json" if is_boot else "VNEXT_PROPOSAL.json"
    prop_path, paths = res_out / prop_name, {k: res_out / fn for k, _, fn in _ARTS}
    paths["prompt_file"].write_text(prompt_text, encoding="utf-8")
    subs = {**{k: str(v) for k, v in paths.items()}, "proposal_path": str(prop_path), "e_run_id": run_id, "out_dir": str(res_out), "skill_path": str(skill), "lane": lane, "task": task, "mode": mode, "ruler_id": sug_rid}
    cmd = tuple(re.sub(r"\{(" + "|".join(subs) + r")\}", lambda m: subs[m.group(1)], t) for t in cmd_tpl)
    env, env_loaded = os.environ.copy(), (str(res_env) if res_env else None)
    applied = {k: v for k, v in (parsed_env.items() if res_env else ()) if explicit_env or k in _CODEX_PROXY_KEYS or k not in env}
    env_cnt, sec_vals, pkg_root = len(applied), _collect_secrets(parsed_env), str(Path(__file__).resolve().parent.parent)
    py_p = os.pathsep.join([pkg_root, *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p not in (".", pkg_root)]])
    env.update({**applied, **{ek: str(paths[k]) for k, ek, _ in _ARTS}, "PYTHONPATH": py_p, "E_AGENT_RUN_ID": run_id, "E_AGENT_MODE": mode, "E_AGENT_LANE": lane, "E_AGENT_TASK": task, "E_AGENT_FROM_RULER_ID": from_ruler_id, "E_AGENT_RULER_ID": sug_rid, "E_AGENT_OUT_DIR": str(res_out), "E_AGENT_PROPOSAL_PATH": str(prop_path), "E_AGENT_SKILL_PATH": str(skill), "E_AGENT_SPEC_PATHS": json.dumps([str(p) for p in res_specs]), "E_AGENT_READ_ONLY_PATHS": json.dumps([str(p) for p in all_ro]), "E_AGENT_PROTECT_LOCKS": json.dumps([str(p) for p in res_locks]), "E_AGENT_TIMEOUT_SEC": str(timeout_sec), "E_AGENT_MAX_BUDGET_USD": f"{max_budget_usd:.4f}"})
    started_at, t0, timed_out, launch_err, rc, out_txt, err_txt = C.utc_now_iso(), time.monotonic(), False, None, None, "", ""
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(res_out), env=env, start_new_session=True)
    except OSError as exc:
        launch_err = exc
    else:
        try:
            out_txt, err_txt = proc.communicate(input=prompt_text, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_pg(proc)
            try:
                out_txt, err_txt = (s or "" for s in proc.communicate(timeout=2))
            except Exception:
                pass
        finally:
            _kill_pg(proc, grace=1.5 if timed_out else 0.15)
            rc = proc.returncode
    elapsed, red_out, red_err = round(time.monotonic() - t0, 3), _redact(out_txt, sec_vals), _redact(err_txt, sec_vals)
    (res_out / "agent_stdout.log").write_text(red_out, encoding="utf-8")
    (res_out / "agent_stderr.log").write_text(red_err, encoding="utf-8")
    lm_str = str(paths["last_message_path"]) if paths["last_message_path"].is_file() else None
    tail, obs_toks = _ANSI_RE.sub("", red_err).strip()[-STDERR_TAIL_EXCERPT_MAX_CHARS:], _redact(_extract_tokens(red_err, red_out), sec_vals)
    base_rec = {"e_run_id": run_id, "mode": mode, "lane": lane, "task": task, "started_at": started_at, "elapsed_sec": elapsed, "max_budget_usd": max_budget_usd, "env_file_loaded": env_loaded, "env_file_keys_count": env_cnt, "budget_enforced_mode": BUDGET_ENFORCED_MODE}
    def _rec(status: str, *, inc_rc: bool = True, to_v: bool | None = None, to_d: bool = False, lok: bool = True, cost: float | None = None, cm: str | None = None, logs: bool = True, sign: bool = False, **kw: Any) -> None:
        doc = {**base_rec, "status": status, "finished_at": C.utc_now_iso(), "timed_out": timed_out if to_v is None else to_v, "timed_out_after_deliverables": to_d, "protected_locks_untouched": lok, "observed_cost_usd": cost, "cost_tracking_mode": cm or _cost_mode(cost, cmd), "observed_tokens": obs_toks if logs else None, "last_message_path": lm_str if logs else None, "stderr_tail_excerpt": tail if logs else "", **({"returncode": rc} if inc_rc else {}), **({"requires_human_signoff": True, "auto_activate": False} if sign else {}), **kw}
        C.atomic_write_json(res_out / "E_RUN_RECEIPT.json", _redact(doc, sec_vals))
    try:
        lock_check = G.assert_protected_paths_untouched(pre_snap)
    except G.ProtectedLockTamperError as exc:
        C.atomic_write_json(res_out / "TAMPER_VIOLATION.json", {"detected_at": C.utc_now_iso(), "e_run_id": run_id, **exc.verification.to_dict()})
        _invalidate_proposal(res_out, "protected_lock_tampered", {"protected_locks_untouched": False, "lock_verification": exc.verification.to_dict()}, prop_name=prop_name)
        _rec("tampered", lok=False, sign=True, lock_verification=exc.verification.to_dict())
        raise
    if launch_err is not None:
        msg = _redact(str(launch_err), sec_vals)
        _rec("launch_failed", inc_rc=False, to_v=False, logs=False, error_type=type(launch_err).__name__, error=msg)
        raise AgentExecutionError(f"Failed to launch {cmd[0]!r}: {type(launch_err).__name__}: {msg}") from launch_err
    def _validate() -> dict[str, Any]:
        C._chk(not prop_path.is_symlink(), f"Proposal file must not be a symlink: {prop_path}")
        loaded = None
        if prop_path.exists():
            C._chk(prop_path.resolve().is_relative_to(res_out) and prop_path.resolve().is_file(), f"Proposal path invalid: {prop_path}")
            loaded = C.strict_load_json(prop_path)
        cost = _extract_cost(res_out, loaded if isinstance(loaded, dict) else None)
        if cost is not None and cost > max_budget_usd:
            _invalidate_proposal(res_out, "budget_exceeded", {"protected_locks_untouched": True, "max_budget_usd": max_budget_usd, "observed_cost_usd": cost, "cost_tracking_mode": COST_TRACKING_RECEIPT_USD, "budget_enforced_mode": BUDGET_ENFORCED_MODE}, prop_name=prop_name)
            _rec("budget_exceeded", cost=cost, cm=COST_TRACKING_RECEIPT_USD, sign=True)
            raise BudgetExceededError(f"E Agent run exceeded budget cap: {cost:.4f} > {max_budget_usd:.4f}")
        C._chk(prop_path.is_file(), f"Missing {prop_name} at {prop_path}")
        rp = lambda s: C._res_under(s, res_out, "", confine=False)[1]
        if is_boot:
            vp = C.validate_bootstrap_proposal(loaded, base_dir=res_out, verify_files=True, confine_to_base_dir=True, expected_run_id=run_id, expected_lane=lane, expected_task=task, expected_ruler_id=exp_rid, proposal_file_path=prop_path)
            cdir = rp(vp["candidate_dir"])
            return {"cost": cost, "extra": {"ruler_id": vp["ruler_id"], "candidate_dir": str(cdir), "report_path": str(rp(vp["report_path"])), "smoke_verification_path": str(rp(vp["smoke_verification_path"])), "validation_lock_draft_path": str(rp(vp["validation_lock_draft_path"])), "candidate_files_count": len(C.scan_candidate_files(cdir))}}
        vp = C.validate_vnext_proposal(loaded, base_dir=res_out, verify_files=True, confine_to_base_dir=True, expected_run_id=run_id)
        cdir, pf, rf = rp(vp["candidate_dir"]), rp(vp["prediction_file"]), rp(vp["falsification_report_path"])
        has_f = any((Path(dp) / fn).is_file() and not (Path(dp) / fn).is_symlink() and (Path(dp) / fn).stat().st_size > 0 for dp, _, fns in os.walk(cdir, followlinks=False) for fn in fns)
        C._chk(has_f, f"Proposal candidate_dir empty: {cdir}")
        reserved = {(res_out / n).resolve() for n in C.HOST_RESERVED_FILENAMES}
        C._chk(rf not in (pf, prop_path.resolve()), f"falsification_report_path must be an independent file: {rf}")
        C._chk(pf not in reserved and rf not in reserved, "Proposal paths must not target Host-reserved path")
        C._chk(rf.is_file() and bool(rf.read_text("utf-8").strip()), f"falsification_report_path is empty: {rf}")
        vpred = C.validate_prediction(C.strict_load_json(pf), verify_hash=True)
        ancs = (alert or {}).get("evidence", {}).get("external_lb_anchors") or []
        if a_ids := [str(a.get("eval_id") or a.get("label")).strip() for a in ancs if isinstance(a, dict) and isinstance(a.get("eval_id") or a.get("label"), str) and str(a.get("eval_id") or a.get("label")).strip()]:
            G.assert_fresh_prediction_eval_ids([r["eval_id"] for r in vpred["predictions"]], a_ids)
        ov = G.evaluate_overfit_guard(vpred["external_anchor_count_n"], vpred["candidate_rulers_tried_m"], allow_overfit_override=bool(vpred.get("overfit_risk_flag", False)))
        if ov.overfit_risk_flag and not vpred.get("overfit_risk_flag", False):
            raise G.OverfitGuardError(f"Proposal hides overfit risk: {ov.reason}")
        return {"cost": cost, "overfit": ov.overfit_risk_flag, "extra": {"prediction_file": str(pf), "prediction_sha256": vp["prediction_sha256"], "falsification_report_path": str(rf)}}
    to_deliv = False
    if timed_out:
        try:
            val, to_deliv = _validate(), True
        except (*_RUN_ERRORS, UnicodeDecodeError) as exc:
            msg = _redact(str(exc), sec_vals)
            _rec("timeout", to_v=True, cost=_extract_cost(res_out, best_effort=True), timeout_recovery_error=f"{type(exc).__name__}: {msg}")
            raise AgentExecutionError(f"E Agent timed out after {timeout_sec}s ({msg})") from exc
    elif rc != 0:
        _rec("failed", to_v=False, cost=_extract_cost(res_out, best_effort=True))
        raise AgentExecutionError(f"E Agent exited with code {rc} (stderr={red_err[:300]!r})")
    else:
        val = _validate()
    cost, cmode, ex = val["cost"], _cost_mode(val["cost"], cmd), val["extra"]
    rec_ex = {**ex, "lock_draft_sha256_verified": True} if is_boot else {"prediction_file": ex["prediction_file"], "prediction_sha256": ex["prediction_sha256"], "overfit_risk_flag": val["overfit"]}
    _rec("proposed", to_d=to_deliv, lok=lock_check.untouched, cost=cost, cm=cmode, sign=True, proposal_path=str(prop_path), **rec_ex)
    return RunResult(**{k: v for k, v in base_rec.items() if k != "started_at"}, out_dir=str(res_out), proposal_path=str(prop_path), protected_locks_untouched=lock_check.untouched, agent_cmd=cmd, observed_cost_usd=cost, cost_tracking_mode=cmode, observed_tokens=obs_toks, last_message_path=lm_str, timed_out_after_deliverables=to_deliv, **({"prediction_file": None, "prediction_sha256": None, "falsification_report_path": None} | ex))
def consume_alerts(
    *, alerts_dir: Path | str, workspace_root: Path | str = DEFAULT_WORKSPACE_ROOT, cooldown_sec: int = DEFAULT_COOLDOWN_SEC,
    max_runs: int = 1, timeout_sec: int = DEFAULT_TIMEOUT_SEC, max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    read_only_paths: Sequence[Path | str] = (), protect_locks: Sequence[Path | str] = (),
    agent_cmd: Sequence[str] | str | None = None, env_file: Path | str | None = None, retry_failed: bool = False,
    allow_isolated_research_arm: bool = False, research_arm_declaration: str | None = None,
    skill_path: Path | None = None, now_epoch: float | None = None,
) -> dict[str, Any]:
    if cooldown_sec < 0 or max_runs < 1:
        raise ValueError(f"Invalid cooldown_sec={cooldown_sec} or max_runs={max_runs}")
    max_budget_usd = validate_max_budget_usd(max_budget_usd)
    _, c_env, _ = _resolve_env_plan(resolve_agent_cmd(agent_cmd), env_file)
    sec_vals, alerts_root = _collect_secrets(c_env), Path(alerts_dir).expanduser().resolve()
    if not alerts_root.is_dir():
        raise FileNotFoundError(f"Alerts directory does not exist: {alerts_root}")
    ws_root, sidecar_dir = Path(workspace_root).expanduser().resolve(), Path(workspace_root).expanduser().resolve() / "_consumer_state"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    lock_file, cd_file = alerts_root / ".e_agent_consume.lock", ws_root / ".e_agent_cooldown.json"
    with lock_file.open("a+", encoding="utf-8") as lfh:
        try:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentConsumerError(f"Another consume-alerts holds lock {lock_file}") from exc
        try:
            raw_cd = (_load_dict(cd_file) or {}).get("last_run_epoch")
            cd_map = {str(k): float(v) for k, v in raw_cd.items() if isinstance(v, (int, float))} if isinstance(raw_cd, dict) else {}
            cands, skipped_non_open, skipped_failed, invalid_files = [], 0, [], []
            for p in (p for p in sorted(alerts_root.glob("*.json")) if not p.name.startswith(".")):
                try:
                    doc = C.validate_ruler_alert(C.strict_load_json(p))
                except Exception as exc:
                    invalid_files.append({"path": str(p), "error": str(exc)})
                    continue
                skipped_non_open += doc["status"] != "open"
                cands.append((doc["created_at"], doc["alert_id"], p, doc)) if doc["status"] == "open" else None
            processed = proposed = failed = 0
            skipped_cd, results = [], []
            for _, _, apath, adoc in sorted(cands, key=lambda x: (x[0], x[1], x[2].name)):
                if processed >= max_runs:
                    break
                aid, lane, task = adoc["alert_id"], adoc["lane"], adoc["task"]
                spath, prev = sidecar_dir / f"{aid}.json", _load_dict(sidecar_dir / f"{aid}.json")
                meta = {"alert_id": aid, "alert_path": str(apath), "lane": lane, "task": task}
                if prev and prev.get("status") == "failed" and (not retry_failed or not bool(prev.get("retryable", False))):
                    skipped_failed.append({"alert_id": aid, "alert_path": str(apath), "sidecar_path": str(spath), "error_type": prev.get("error_type"), "retryable": bool(prev.get("retryable", False)), "attempts": prev.get("attempts", 1)})
                    continue
                key, now_ts = f"{lane}:{task}", (now_epoch if now_epoch is not None else time.time())
                if (last_ts := cd_map.get(key)) is not None and (now_ts - last_ts) < cooldown_sec:
                    skipped_cd.append({**meta, "cooldown_remaining_sec": round(cooldown_sec - (now_ts - last_ts), 2)})
                    continue
                processed, attempts, run_id, started_at = processed + 1, (int(prev.get("attempts", 0)) + 1 if prev else 1), _gen_run_id(lane, task, aid), C.utc_now_iso()
                out_dir = ws_root / run_id
                def _wside(st: str, *, redact: bool = True, **kw: Any) -> None:
                    d = {**meta, "status": st, "e_run_id": run_id, "workspace_dir": str(out_dir), "started_at": started_at, "attempts": attempts, "budget_enforced_mode": BUDGET_ENFORCED_MODE, **kw}
                    C.atomic_write_json(spath, _redact(d, sec_vals) if redact else d)
                _wside("in_progress", redact=False)
                try:
                    merged_ro = _dedup_paths([*read_only_paths, *_dedup_paths(_alert_ev_paths(adoc), only_existing=True)])
                    res = run_e_agent_session(mode="alert", lane=lane, task=task, out_dir=out_dir, read_only_paths=merged_ro, protect_locks=protect_locks, workspace_root=ws_root, from_ruler_id=adoc["ruler_id"], alert=adoc, e_run_id=run_id, timeout_sec=timeout_sec, max_budget_usd=max_budget_usd, agent_cmd=agent_cmd, env_file=env_file, allow_isolated_research_arm=allow_isolated_research_arm, research_arm_declaration=research_arm_declaration, skill_path=skill_path)
                except (*_RUN_ERRORS, AgentExecutionError) as exc:
                    retryable, rerr = not isinstance(exc, _NON_RETRYABLE), _redact(str(exc), sec_vals)
                    _wside("failed", finished_at=C.utc_now_iso(), retryable=retryable, error_type=type(exc).__name__, error=rerr)
                    failed += 1
                    results.append(_redact({**meta, "sidecar_path": str(spath), "status": "failed", "retryable": retryable, "attempts": attempts, "e_run_id": run_id, "error_type": type(exc).__name__, "error": rerr}, sec_vals))
                else:
                    C.atomic_write_json(apath, C.validate_ruler_alert({**{k: adoc[k] for k in C.RULER_ALERT_KEYS}, "status": "proposed"}))
                    rd = res.to_dict()
                    _wside("proposed", finished_at=C.utc_now_iso(), **{k: rd[k] for k in _SIDE_KEYS})
                    proposed += 1
                    results.append(_redact({**meta, "sidecar_path": str(spath), "status": "proposed", "attempts": attempts, "e_run_id": run_id, "run": rd}, sec_vals))
                cd_map[key] = now_ts
                C.atomic_write_json(cd_file, {"updated_at": C.utc_now_iso(), "last_run_epoch": cd_map})
            return _redact({"alerts_dir": str(alerts_root), "workspace_root": str(ws_root), "sidecar_dir": str(sidecar_dir), "processed": processed, "proposed": proposed, "failed": failed, "skipped_cooldown": skipped_cd, "skipped_failed": skipped_failed, "skipped_non_open": skipped_non_open, "invalid_files": invalid_files, "results": results, "budget_enforced_mode": BUDGET_ENFORCED_MODE, "requires_human_signoff": True, "auto_activate": False}, sec_vals)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
