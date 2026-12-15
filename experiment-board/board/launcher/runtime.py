"""Runtime systemd reconciliation, launch execution, live note injection, stop, and CLI template rendering."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from board.launcher.hooks import _systemd_quote, verify_published_tree_next_candidate
from board.tree_handoff import resolve_u_local_dir_state, u_local_part_revoked
from board.launcher.host import _host_profile_payload
from board.launcher.memory import materialize_merged_bundle_via_t
from board.launcher.schema import (
    _ACTIVE_PHASES,
    _ALLOWED_START_KEYS,
    _DEFAULT_NO_PROXY,
    _DEFAULT_PROXY_URL,
    _KAGGLE_MAIN_ACCOUNT,
    _SAFE_PLAN_ID_RE,
    _SAFE_RUN_ID_RE,
    _SAFE_UNIT_RE,
    _TERMINAL_PHASES,
    _redact_secrets,
    _stop_semantics_for_line,
)
from board.launcher.store import (
    _atomic_write_json,
    _flock_path,
    _read_json_safe,
    _resolve_snapshot_script_under_run,
    _safe_resolve_under,
    _telemetry_freshness,
)


class LauncherRuntimeMixin:
    """Manages systemd unit batch reconciliation, start_run, get_jobs, send_note, stop_run, and template rendering."""

    def _check_kaggle_resume_ruler(self, python_path: str, run_dir: str) -> tuple[bool, str | None]:
        repo = self.kaggle_repo_dir
        cmd = [python_path, "-B", str(repo / "scripts/gen2_run.py"), "--check-resume-ruler", run_dir,
               "--state-root", str(self.gen2_state_dir)]
        env = {**os.environ, "PYTHONPATH": f"{repo}:{repo / 'integrations'}"}
        try:
            proc = self._runner(cmd, cwd=str(repo), env=env, timeout=20.0)
            result = json.loads(proc.stdout or "null")
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return False, "resume_ruler_check_unavailable"
        if proc.returncode == 0 and isinstance(result, dict) and result.get("ok") is True:
            use_snapshot = result.get("use_frozen_snapshot")
            if isinstance(use_snapshot, bool):
                return use_snapshot, None
        detail = str(result.get("error") or "")[:250] if isinstance(result, dict) else ""
        return False, f"resume_ruler_check_failed:{detail}" if detail else "resume_ruler_check_unavailable"

    def _prepare_kaggle_snapshot_resume(self, python_path: str, resume_target: dict) -> str | None:
        if resume_target.get("snapshot_script"):
            use_snapshot, error = self._check_kaggle_resume_ruler(python_path, str(resume_target["run_dir"]))
            if error:
                return error
            if not use_snapshot:
                resume_target.pop("snapshot_dir", None)
                resume_target.pop("snapshot_script")
        return None

    def _query_systemd_units_batch(self, unit_names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """Query multiple systemd --user units in a single `systemctl --user show` invocation."""
        clean_units: List[str] = []
        seen: set[str] = set()
        for u in unit_names:
            s = str(u or "").strip()
            if s and _SAFE_UNIT_RE.match(s) and s not in seen:
                seen.add(s)
                clean_units.append(s)
        if not clean_units:
            return {}

        default_entry = lambda: {
            "active_state": "unknown",
            "sub_state": "unknown",
            "main_pid": 0,
            "kill_signal": "",
            "result": "",
            "exec_main_status": None,
            "exec_main_code": None,
        }
        out: Dict[str, Dict[str, Any]] = {u: default_entry() for u in clean_units}
        try:
            proc = self._runner(
                [
                    "systemctl",
                    "--user",
                    "show",
                    *clean_units,
                    "-p",
                    "Id,ActiveState,SubState,MainPID,KillSignal,Result,ExecMainStatus,ExecMainCode",
                ],
                timeout=5.0,
            )
            if proc.returncode != 0:
                return out
            blocks = re.split(r"\n\s*\n", (proc.stdout or "").strip())
            for idx, blk in enumerate(blocks):
                if not blk.strip():
                    continue
                kv: Dict[str, str] = {}
                for line in blk.splitlines():
                    if "=" in line:
                        k, _, v = line.partition("=")
                        kv[k.strip()] = v.strip()
                uid = kv.get("Id") or (clean_units[idx] if idx < len(clean_units) else "")
                if uid not in out and idx < len(clean_units):
                    uid = clean_units[idx]
                if uid not in out:
                    continue
                try:
                    mpid = int(kv.get("MainPID") or "0")
                except ValueError:
                    mpid = 0
                ems: Optional[int] = None
                if kv.get("ExecMainStatus", "").lstrip("-").isdigit():
                    ems = int(kv["ExecMainStatus"])
                out[uid] = {
                    "active_state": kv.get("ActiveState", "unknown"),
                    "sub_state": kv.get("SubState", "unknown"),
                    "main_pid": mpid,
                    "kill_signal": kv.get("KillSignal", ""),
                    "result": kv.get("Result", ""),
                    "exec_main_status": ems,
                    "exec_main_code": kv.get("ExecMainCode", ""),
                }
        except Exception:
            pass
        return out

    def _find_managed_start_job(
        self,
        run_id: str,
        *,
        run_dir: Optional[Path] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find the latest exact board-managed start job bound to (run_id, run_dir)."""
        with self._lock:
            jobs_snap = list(self._jobs)
        for j in jobs_snap:
            if j.get("action") != "start":
                continue
            if str(j.get("run_id") or "") != run_id:
                continue
            uname = str(j.get("unit_name") or "").strip()
            jdir = str(j.get("run_dir") or "").strip()
            if not uname or not _SAFE_UNIT_RE.match(uname) or not jdir:
                continue
            if run_dir is not None:
                try:
                    if Path(jdir).resolve() != run_dir.resolve():
                        continue
                except OSError:
                    continue
            return dict(j)
        return None

    def _reconcile_jobs_locked(self, sd_states: Dict[str, Dict[str, Any]]) -> bool:
        """Reconcile pending_start/start_unknown/launched jobs against authoritative systemd states."""
        changed = False
        now = self._clock()
        for j in self._jobs:
            if j.get("action") != "start":
                continue
            uname = str(j.get("unit_name") or "").strip()
            if not uname or uname not in sd_states:
                continue
            sd = sd_states[uname]
            st = str(j.get("status") or "")
            act = str(sd.get("active_state") or "unknown")
            res = str(sd.get("result") or "")
            ems = sd.get("exec_main_status")
            if st in ("pending_start", "start_unknown"):
                if act in ("active", "activating", "reloading"):
                    j["status"] = "launched"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "failed" or (res and res != "success"):
                    j["status"] = "failed"
                    j["error"] = j.get("error") or f"systemd_unit_{act}:{res}"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "inactive":
                    if ems == 0 and res in ("", "success"):
                        j["status"] = "exited"
                    else:
                        j["status"] = "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
            elif st == "launched":
                if act == "failed" or (res and res != "success"):
                    j["status"] = "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
                elif act == "inactive":
                    j["status"] = "exited" if (ems in (None, 0) and res in ("", "success")) else "failed"
                    j["reconciled_at"] = round(now, 3)
                    changed = True
        return changed

    def _classify_run_line(
        self,
        run_id: str,
        *,
        gen2_run: Optional[Dict[str, Any]] = None,
        judge_doc: Optional[Dict[str, Any]] = None,
        managed_job: Optional[Dict[str, Any]] = None,
    ) -> str:
        from board.gen2 import classify_gen2_line

        explicit_line: Optional[str] = None
        if managed_job and managed_job.get("line") in ("kaggle", "darvin"):
            explicit_line = str(managed_job["line"])
        elif isinstance(gen2_run, dict) and str(gen2_run.get("line") or "").lower() in ("kaggle", "darvin", "research"):
            explicit_line = str(gen2_run["line"]).lower()
        task_val = None
        if isinstance(judge_doc, dict) and judge_doc.get("task"):
            task_val = str(judge_doc["task"])
        elif isinstance(gen2_run, dict) and gen2_run.get("task"):
            task_val = str(gen2_run["task"])
        comp_val = str(gen2_run.get("competition") or "") if isinstance(gen2_run, dict) else None
        raw_dir = Path(str(gen2_run["run_dir"])) if isinstance(gen2_run, dict) and gen2_run.get("run_dir") else None
        return classify_gen2_line(
            run_id,
            task=task_val,
            competition=comp_val,
            run_dir=raw_dir,
            explicit_line=explicit_line,
        )

    def _assess_run_state(
        self,
        run_id: str,
        *,
        gen2_run: Optional[Dict[str, Any]] = None,
        managed_job: Optional[Dict[str, Any]] = None,
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Single authoritative liveness, telemetry freshness & capability evaluator for console, note, stop, and resume."""
        if not run_id or not _SAFE_RUN_ID_RE.match(run_id):
            return None

        priv_dir = _safe_resolve_under(self.gen2_state_dir / run_id, [self.gen2_state_dir], expect="dir")
        run_doc = _read_json_safe(priv_dir / "RUN.json") if priv_dir is not None else None
        judge_doc = _read_json_safe(priv_dir / "JUDGE.json") if priv_dir is not None else None

        # Pre-lookup managed start job so freshly-launched runs without RUN.json yet are still stoppable
        cand_managed = managed_job if managed_job is not None else self._find_managed_start_job(run_id)

        # Determine canonical run_dir strictly within per-line output roots
        raw_dir: Optional[Path] = None
        if isinstance(gen2_run, dict) and gen2_run.get("run_dir"):
            raw_dir = Path(str(gen2_run["run_dir"]))
        elif run_doc and run_doc.get("run_path"):
            raw_dir = Path(str(run_doc["run_path"]))
        elif cand_managed and cand_managed.get("run_dir"):
            raw_dir = Path(str(cand_managed["run_dir"]))

        if raw_dir is None:
            return None

        line = self._classify_run_line(run_id, gen2_run=gen2_run, judge_doc=judge_doc, managed_job=cand_managed)
        allowed_roots = [self.kaggle_output_root] if line == "kaggle" else [self.darvin_output_root]
        run_dir = _safe_resolve_under(raw_dir, allowed_roots, expect="any", allow_missing_leaf=True)
        if run_dir is None:
            return None

        # Enforce exact (run_id, run_dir) match for managed job binding
        managed_job = self._find_managed_start_job(run_id, run_dir=run_dir)

        uname = str(managed_job.get("unit_name") or "").strip() if managed_job else ""
        sd: Optional[Dict[str, Any]] = None
        if uname:
            if sd_states is not None and uname in sd_states:
                sd = sd_states[uname]
            else:
                sd = self._query_systemd_units_batch([uname]).get(uname)

        sd_active = bool(sd and sd.get("active_state") in ("active", "activating", "reloading"))

        run_doc_phase = str(run_doc.get("phase") or "").strip().lower() if isinstance(run_doc, dict) else ""
        gen2_phase = str(gen2_run.get("phase") or "").strip().lower() if isinstance(gen2_run, dict) else ""
        if run_doc_phase == "sealed" or gen2_phase == "sealed":
            phase = "sealed"
        elif gen2_phase in _TERMINAL_PHASES:
            phase = gen2_phase
        elif run_doc_phase and run_doc_phase != "starting":
            phase = run_doc_phase
        else:
            phase = gen2_phase or run_doc_phase or ("starting" if sd_active else "unknown")
        writer_exited_at = run_doc.get("writer_exited_at") if isinstance(run_doc, dict) else None
        box_stopped = run_doc.get("box_stopped") if isinstance(run_doc, dict) else None
        writer_explicitly_exited = (writer_exited_at is not None) or (
            box_stopped is True and phase in ("fault", "exited", "expired", "stopped")
        )

        # Authoritative liveness: NEVER kill/invalidate active status based on 300s heartbeat age!
        if phase == "sealed":
            is_running = False
            eff_status = "completed"
        elif uname and sd is not None and sd.get("active_state") != "unknown":
            # Board-managed unit: authoritative state from systemd --user
            is_running = sd_active
            if sd_active:
                eff_status = "running"
            elif sd.get("active_state") == "failed":
                eff_status = "crashed"
            else:
                eff_status = "exited"
        else:
            # External run: trust explicit writer_exited_at / phase, never heartbeat timeout!
            raw_eff = str((gen2_run or {}).get("effective_status") or "").lower()
            if writer_explicitly_exited or phase in _TERMINAL_PHASES or raw_eff in ("completed", "crashed", "exited"):
                is_running = False
                eff_status = "crashed" if phase in ("fault", "expired") else (raw_eff or "exited")
            elif phase in _ACTIVE_PHASES or raw_eff == "running":
                is_running = True
                eff_status = "running"
            else:
                is_running = False
                eff_status = raw_eff or "unknown"

        if not is_running and phase in _ACTIVE_PHASES:
            if eff_status == "completed":
                phase = "sealed"
            elif eff_status in ("crashed", "exited"):
                phase = "exited"

        # Independent telemetry freshness (only warn on stale heartbeat while actively running)
        now_ts = self._clock()
        updated_at = (gen2_run or {}).get("updated_at") or (managed_job.get("created_at") if managed_job else None)
        hb_age, freshness, telemetry_note = _telemetry_freshness(updated_at, now_ts)
        if not is_running:
            freshness = "ended"
            telemetry_note = None

        inbox_resolved = _safe_resolve_under(run_dir / "inbox", allowed_roots, expect="dir")
        has_inbox = inbox_resolved is not None

        can_note = bool(is_running and has_inbox)
        is_managed = bool(uname)
        can_stop = bool(is_running and is_managed and sd_active)
        if can_stop:
            stop_disabled_reason = None
        elif not is_running:
            stop_disabled_reason = "运行未处于活动状态"
        elif not is_managed:
            stop_disabled_reason = "非面板托管运行，为防误杀暂不支持前端停机"
        else:
            stop_disabled_reason = "托管 systemd unit 当前非活动状态"

        stop_sem = _stop_semantics_for_line(line)

        # Read-only #357 context reset capability & live generation status (never faked!)
        manifest_doc = _read_json_safe(run_dir / "RUN_MANIFEST.json") if run_dir.is_dir() else None
        ctx_doc = _read_json_safe(priv_dir / "CONTEXT.json") if priv_dir is not None else None
        manifest_can_reset = bool(isinstance(manifest_doc, dict) and manifest_doc.get("can_context_reset") is True)
        ctx_can_reset = bool(isinstance(ctx_doc, dict) and ctx_doc.get("can_context_reset") is True)
        has_reset_cap = manifest_can_reset or ctx_can_reset
        can_context_reset = bool(is_running and is_managed and sd_active and has_reset_cap)
        if can_context_reset:
            context_reset_disabled_reason = None
        elif not is_running:
            context_reset_disabled_reason = "运行未处于活动状态"
        elif not is_managed or not sd_active:
            context_reset_disabled_reason = "仅支持本面板托管且活动中的运行执行清空对话"
        else:
            context_reset_disabled_reason = "该轮由旧版运行器启动（无 can_context_reset 能力位），不支持手动清空对话"

        context_status: Optional[Dict[str, Any]] = None
        if isinstance(ctx_doc, dict):
            hist_list = (
                ctx_doc.get("events")
                if isinstance(ctx_doc.get("events"), list)
                else (ctx_doc.get("history") if isinstance(ctx_doc.get("history"), list) else [])
            )
            context_status = {
                "generation": int(ctx_doc.get("generation") or 0),
                "state": str(ctx_doc.get("state") or "idle"),
                "request_id": str(ctx_doc["request_id"]) if ctx_doc.get("request_id") else None,
                "ready": bool(ctx_doc.get("ready", False)),
                "stop": bool(ctx_doc.get("stop", False)),
                "blocked_reason": str(ctx_doc["blocked_reason"]) if ctx_doc.get("blocked_reason") else None,
                "token_warning": ctx_doc.get("token_warning"),
                "can_context_reset": can_context_reset,
                "session_id": str(ctx_doc["session_id"]) if ctx_doc.get("session_id") else None,
                "reasons": [str(x) for x in (ctx_doc.get("reasons") or ()) if str(x)],
                "tokens": int(ctx_doc["tokens"]) if isinstance(ctx_doc.get("tokens"), int) and not isinstance(ctx_doc.get("tokens"), bool) else None,
                "requested_at": ctx_doc.get("requested_at"),
                "history_count": len(hist_list),
                "history": [
                    {
                        "generation": h.get("generation"),
                        "request_id": h.get("request_id"),
                        "state": h.get("state"),
                        "reason": (
                            h.get("reason")
                            or h.get("blocked_reason")
                            or (",".join(str(x) for x in h["reasons"]) if isinstance(h.get("reasons"), list) and h["reasons"] else None)
                        ),
                        "requested_at": h.get("requested_at") or h.get("time") or h.get("ts"),
                        "completed_at": h.get("completed_at"),
                    }
                    for h in hist_list[-8:]
                    if isinstance(h, dict)
                ],
            }

        # Resume eligibility: strictly not running, not sealed, writer explicitly exited, policy intact
        can_resume = False
        resume_kind: Optional[str] = None
        if (not is_running) and (phase != "sealed") and writer_explicitly_exited and priv_dir is not None and run_dir.is_dir():
            if line == "kaggle":
                lp = _read_json_safe(priv_dir / "LAUNCH_POLICY.json")
                if lp is not None and judge_doc is not None:
                    can_resume = True
                    resume_kind = "inplace_resume"
            elif line == "darvin" and _read_json_safe(priv_dir / "LAUNCH_POLICY.json") is not None and judge_doc is not None:
                d_slug = str((judge_doc.get("darvin") or {}).get("slug") or "").lower()
                can_resume = True
                resume_kind = "new_continuation" if d_slug == "ppt322" or "ppt322" in run_id.lower() else "inplace_resume"

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "private_dir": str(priv_dir) if priv_dir is not None else None,
            "line": line,
            "competition": (
                (gen2_run or {}).get("competition")
                or ((judge_doc or {}).get("kaggle") or {}).get("competition")
                or (managed_job.get("target_name") if managed_job else "")
            ),
            "phase": phase,
            "effective_status": eff_status,
            "is_running": is_running,
            "worker": (gen2_run or {}).get("worker") or (run_doc.get("host") if run_doc else None),
            "gpu_indices": (gen2_run or {}).get("gpu_indices"),
            "remaining_sec": (gen2_run or {}).get("remaining_sec") if is_running else None,
            "updated_at": updated_at,
            "heartbeat_age_sec": hb_age,
            "telemetry_freshness": freshness,
            "telemetry_note": telemetry_note,
            "dev_score": (
                ((gen2_run or {}).get("dev_champion") or {}).get("dev_score")
                if isinstance((gen2_run or {}).get("dev_champion"), dict)
                else None
            ),
            "managed": is_managed,
            "unit_name": uname or None,
            "systemd": sd,
            "stop_mode": stop_sem["stop_mode"],
            "stop_signal": stop_sem["stop_signal"],
            "stop_mode_label": stop_sem["stop_mode_label"],
            "stop_mode_detail": stop_sem["stop_mode_detail"],
            "can_note": can_note,
            "can_stop": can_stop,
            "stop_disabled_reason": stop_disabled_reason,
            "can_context_reset": can_context_reset,
            "context_reset_disabled_reason": context_reset_disabled_reason,
            "context_status": context_status,
            "can_resume": can_resume,
            "resume_kind": resume_kind,
            "writer_exited_at": writer_exited_at,
        }


    def start_run(
        self,
        payload: Dict[str, Any],
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        unknown_top = [k for k in payload.keys() if k not in _ALLOWED_START_KEYS]
        if unknown_top:
            return None, f"unknown_field:{unknown_top[0]}", 400

        plan_id_raw = payload.get("plan_id")
        if not isinstance(plan_id_raw, str) or not plan_id_raw.strip():
            return None, "missing_plan_id", 400
        plan_id = plan_id_raw.strip()
        if not _SAFE_PLAN_ID_RE.match(plan_id):
            return None, "invalid_plan_id", 400

        allow_warnings_raw = payload.get("allow_warnings", False)
        if not isinstance(allow_warnings_raw, bool):
            return None, "invalid_boolean:allow_warnings", 400
        allow_warnings = allow_warnings_raw

        allow_main_ack_raw = payload.get("allow_main_account_explicit_ack", False)
        if not isinstance(allow_main_ack_raw, bool):
            return None, "invalid_boolean:allow_main_account_explicit_ack", 400
        allow_main_ack_req = allow_main_ack_raw

        main_confirm_text_raw = payload.get("main_account_confirm_text")
        if main_confirm_text_raw is not None and not isinstance(main_confirm_text_raw, str):
            return None, "invalid_string:main_account_confirm_text", 400

        expected_hash_raw = payload.get("plan_hash")
        expected_hash = expected_hash_raw.strip() if isinstance(expected_hash_raw, str) else ""

        # Atomic check + consume plan + reserve ledger row under both locks!
        now = self._clock()
        with self._lock, _flock_path(self.plans_path), _flock_path(self.jobs_path):
            self._load_plans_locked()
            self._load_jobs_locked()

            rec = self._plans.get(plan_id)
            if rec is None:
                return None, "unknown_plan_id", 409
            if rec.get("consumed"):
                return None, "plan_already_consumed", 409
            if now > float(rec.get("expires_at") or 0.0):
                return None, "plan_expired", 409
            if expected_hash and expected_hash != rec.get("plan_hash"):
                return {"preflight": rec.get("public_plan")}, "plan_hash_mismatch", 409
            if not rec.get("can_start"):
                return {"preflight": rec.get("public_plan")}, "preflight_failed", 400

            ex = rec["exec"]
            # Double fail-closed main account (`zhitaoz`) explicit ack + mandatory confirm text verification on start!
            resolved_sub_accounts = [
                str(a).strip().lower()
                for a in (
                    ex.get("submission_accounts")
                    or ((rec.get("public_plan") or {}).get("launch_profile_preview") or {}).get("submission", {}).get("accounts")
                    or ()
                )
                if str(a).strip()
            ]
            plan_includes_main = bool(ex.get("includes_main_account")) or (_KAGGLE_MAIN_ACCOUNT in resolved_sub_accounts)
            if plan_includes_main:
                if not allow_main_ack_req or not ex.get("allow_main_account_explicit_ack"):
                    return {"preflight": rec.get("public_plan")}, "main_account_requires_explicit_ack", 400
                if main_confirm_text_raw is None or not main_confirm_text_raw.strip():
                    return {"preflight": rec.get("public_plan")}, "main_account_confirm_text_required", 400
                confirmed_acct = main_confirm_text_raw.strip().lower()
                if confirmed_acct != _KAGGLE_MAIN_ACCOUNT or (resolved_sub_accounts and confirmed_acct not in resolved_sub_accounts):
                    return {"preflight": rec.get("public_plan")}, "main_account_confirm_text_mismatch", 400

            if int(rec.get("warn_count") or 0) > 0 and not allow_warnings:
                return {"preflight": rec.get("public_plan")}, "warnings_require_confirmation", 409

            # Re-verify input file fingerprints (no drift since preflight)
            drift = self._verify_fingerprints(ex.get("input_fingerprints") or ())
            if drift is not None:
                return {"preflight": rec.get("public_plan")}, f"plan_inputs_drifted:{drift}", 409

            # S2: Re-verify published TREE_NEXT.md source eligibility at start_run time (TOCTOU guard)
            tsc = ex.get("tree_source_check")
            if isinstance(tsc, dict) and tsc.get("path"):
                recheck = verify_published_tree_next_candidate(
                    fp=Path(str(tsc["path"])), output_root=Path(str(tsc.get("output_root") or self.kaggle_output_root)),
                    gen2_state_dir=self.gen2_state_dir, competition=str(tsc.get("competition") or ex.get("target_slug") or ""),
                    line=str(tsc.get("line") or ex.get("line") or "kaggle"), expected_ruler=tsc.get("expected_ruler"),
                )
                if recheck is None:
                    return {"preflight": rec.get("public_plan")}, "tree_source_no_longer_eligible", 409

            # Item #431 v2 §5 / P0-3: Re-verify every selected U-Local source under LOCK_SH at start_run time
            for psrc in (ex.get("prior_sources") or ()):
                if not isinstance(psrc, dict) or not psrc.get("u_local_dir"):
                    continue
                u_st = resolve_u_local_dir_state(Path(str(psrc["u_local_dir"])))
                if not u_st["ok"] or any(
                    u_local_part_revoked(u_st["publish_state"], str(pt))
                    for pt in (psrc.get("parts") or ())
                ):
                    return {"preflight": rec.get("public_plan")}, "memory_source_no_longer_eligible", 409

            # Re-validate frozen snapshot_script containment under run_dir/allowed_roots (P1-6)
            if ex.get("snapshot_dir") or ex.get("snapshot_script"):
                allowed_snap_roots = [self.kaggle_output_root] if str(ex["line"]) == "kaggle" else [self.darvin_output_root]
                snap_raw = ex.get("snapshot_dir") or str(Path(str(ex["snapshot_script"])).parent.parent)
                snap_res = _resolve_snapshot_script_under_run(snap_raw, run_dir=Path(str(ex["run_dir"])), allowed_roots=allowed_snap_roots)
                argv_check = ex.get("argv_real") or ()
                if (
                    snap_res is None
                    or (ex.get("snapshot_script") and str(snap_res[1]) != str(ex["snapshot_script"]))
                    or str(snap_res[0]) != str(ex.get("workdir") or "")
                    or (len(argv_check) >= 3 and str(Path(str(argv_check[2])).resolve()) != str(snap_res[1]))
                ):
                    return {"preflight": rec.get("public_plan")}, "forbidden_snapshot_script", 409
                if ex["line"] == "kaggle":
                    use_snapshot, ruler_error = self._check_kaggle_resume_ruler(str(ex["python_path"]), str(ex["run_dir"]))
                    if ruler_error or not use_snapshot:
                        return {"preflight": rec.get("public_plan")}, ruler_error or "resume_ruler_requires_current_host", 409

            run_id = str(ex["run_id"])
            run_dir = Path(str(ex["run_dir"]))
            meta_dir = Path(str(ex["meta_dir"]))
            attempt_id = str(ex["attempt_id"])
            unit_name = str(ex["unit_name"])
            line = str(ex["line"])
            start_mode = str(ex["start_mode"])

            # Verify fresh run_dir is still empty/non-existent, or resume target still eligible
            if start_mode != "resume":
                if run_dir.exists() and any(run_dir.iterdir()):
                    return None, "run_dir_already_exists", 409
            else:
                resume_rid = str(ex.get("resume_run_id") or "")
                assessed = self._assess_run_state(resume_rid)
                if assessed is None or not assessed["can_resume"]:
                    return None, "resume_target_no_longer_eligible", 409

            # Verify no concurrent active/pending ledger reservation for same run_dir, unit_name, or resume run_id
            # AND atomic TREE.md anti-dual-write reservation check under the global start lock!
            req_tree_norm = str(Path(str(ex["tree_path"])).resolve()) if ex.get("tree_path") else None
            req_tree_wb = start_mode == "resume" and bool(ex.get("tree_writeback_reserved"))
            req_target_id = str(ex.get("target_id") or "")
            req_target_slug = str(ex.get("target_slug") or "").lower()
            active_unit_names = [
                str(j.get("unit_name") or "")
                for j in self._jobs
                if j.get("action") == "start" and j.get("status") == "launched" and j.get("unit_name")
            ]
            sd_live = self._query_systemd_units_batch(active_unit_names) if (req_tree_wb and active_unit_names) else {}
            contested_holders: List[str] = []

            for existing in self._jobs:
                if existing.get("action") != "start":
                    continue
                if existing.get("status") not in ("pending_start", "start_unknown", "launched"):
                    continue
                same_dir = str(existing.get("run_dir") or "") == str(run_dir)
                same_unit = str(existing.get("unit_name") or "") == unit_name
                same_resume = start_mode == "resume" and str(existing.get("run_id") or "") == run_id
                if same_dir or same_unit or same_resume:
                    return None, "concurrent_launch_in_progress", 409

                if req_tree_wb and str(existing.get("run_id") or "") != run_id:
                    ex_tree_raw = existing.get("tree_path")
                    ex_tree_norm = str(Path(str(ex_tree_raw)).resolve()) if ex_tree_raw else None
                    same_tree = bool(req_tree_norm and ex_tree_norm and ex_tree_norm == req_tree_norm)
                    same_target = bool(req_target_id and str(existing.get("target_id") or "") == req_target_id)
                    if not (same_tree or same_target):
                        continue
                    # Determine whether this existing job still holds active/pending/uncertain writeback
                    if existing.get("status") == "launched":
                        u_name = str(existing.get("unit_name") or "")
                        sd_info = sd_live.get(u_name) if u_name else None
                        if isinstance(sd_info, dict) and sd_info.get("active_state") not in ("active", "activating", "reloading", None, ""):
                            continue
                    holds_wb = (
                        bool(existing["tree_writeback_reserved"])
                        if "tree_writeback_reserved" in existing
                        else (not bool(existing.get("tree_writeback_auto_downgraded")))
                    )
                    if holds_wb:
                        contested_holders.append(str(existing.get("run_id") or existing.get("job_id") or "active"))

            if req_tree_wb and gen2_runs:
                for r in gen2_runs:
                    if not isinstance(r, dict) or str(r.get("effective_status") or "").lower() != "running":
                        continue
                    rid_other = str(r.get("run_id") or "").strip()
                    if not rid_other or rid_other == run_id or rid_other in contested_holders:
                        continue
                    lp_other = _read_json_safe(self.gen2_state_dir / rid_other / "LAUNCH_POLICY.json")
                    if isinstance(lp_other, dict):
                        sp_o = lp_other.get("startpoint") if isinstance(lp_other.get("startpoint"), dict) else {}
                        tp_o = sp_o.get("tree_path")
                        same_tree_o = bool(req_tree_norm and tp_o and str(Path(str(tp_o)).resolve()) == req_tree_norm)
                        same_comp_o = bool(req_target_slug and str(r.get("competition") or "").lower() == req_target_slug)
                        if (same_tree_o or same_comp_o) and bool(sp_o.get("tree_writeback_enabled", True)):
                            contested_holders.append(rid_other)

            if contested_holders:
                return (
                    {"preflight": rec.get("public_plan"), "conflicting_run_ids": contested_holders},
                    "tree_writeback_contested",
                    409,
                )

            # Atomically consume plan AND insert pending_start ledger row BEFORE calling systemd-run
            rec["consumed"] = True
            rec["consumed_at"] = round(now, 3)
            self._save_plans_locked()

            job_id = f"ljob-{uuid.uuid4().hex[:10]}"
            stdout_log = meta_dir / "stdout.log"
            stderr_log = meta_dir / "stderr.log"
            manifest_path = meta_dir / "launch_manifest.json"
            profile_path = Path(str(ex.get("profile_path") or (meta_dir / "launch_profile.json")))
            post_run_cfg = ex.get("post_run") if isinstance(ex.get("post_run"), dict) else {}
            hook_needed = bool(post_run_cfg.get("auto_u_local") or post_run_cfg.get("notify_on_complete"))
            post_run_hook_path = (meta_dir / "post_run_hook.py") if hook_needed else None
            pub_plan = rec["public_plan"]

            job: Dict[str, Any] = {
                "job_id": job_id,
                "attempt_id": attempt_id,
                "plan_id": plan_id,
                "action": "start",
                "status": "pending_start",
                "unit_name": unit_name,
                "stop_mode": ex["stop_mode"],
                "stop_signal": ex["stop_signal"],
                "line": line,
                "target_id": ex["target_id"],
                "target_name": ex["target_name"],
                "runner_kind": ex["runner_kind"],
                "mode": ex["mode"],
                "purity_tag": ex.get("purity_tag"),
                "includes_main_account": bool(ex.get("includes_main_account")),
                "submission_accounts": resolved_sub_accounts,
                "tree_path": ex.get("tree_path"),
                "tree_writeback_reserved": bool(ex.get("tree_writeback_reserved")),
                "tree_writeback_auto_downgraded": bool(ex.get("tree_writeback_auto_downgraded")),
                "post_run": dict(post_run_cfg),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "meta_dir": str(meta_dir),
                "manifest_path": str(manifest_path),
                "launch_profile_path": str(profile_path),
                "post_run_hook_path": str(post_run_hook_path) if post_run_hook_path else None,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "plan_hash": rec["plan_hash"],
                "command_preview": pub_plan["command_preview"],
                "diff_from_default": pub_plan["diff_from_default"],
                "created_at": round(now, 3),
                "notes": [],
                "stop_events": [],
            }
            self._jobs.insert(0, job)
            self._save_jobs_locked()

        # Outside lock: atomically write launch_profile.json (0600), u_local_launch.json (0600),
        # stable per-run .u-local.gen.lock (0600), post_run_hook.py (0700), manifest & invoke systemd-run
        workdir = str(ex["workdir"])
        argv_real = list(ex["argv_real"])
        kill_signal = str(ex["stop_signal"])
        launch_ctx_path = meta_dir / "u_local_launch.json"

        try:
            from board.tree_handoff import (
                build_u_local_launch_context,
                ensure_gen_lock_file,
                render_post_run_hook_script,
                update_u_local_launch_status,
            )

            meta_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(ex.get("merged_bundle"), dict):
                _mat, mat_err = materialize_merged_bundle_via_t(
                    ex["merged_bundle"],
                    meta_dir / "merged_memory",
                    trajectory_ops_dir=self.trajectory_ops_dir,
                )
                if mat_err:
                    raise OSError(mat_err)
            if isinstance(ex.get("launch_profile"), dict):
                profile_to_write = (
                    ex["launch_profile"]
                    if ex.get("wire_profile_frozen")
                    else _host_profile_payload(ex["launch_profile"])
                )
                _atomic_write_json(profile_path, profile_to_write, mode=0o600)

            # Build single canonical CFG shared by BOTH u_local_launch.json (0600) and post_run_hook.py (0700).
            # Pre-create stable per-run `<run_dir>.meta/.u-local.gen.lock` (0600) without chmod'ing run_dir.
            ensure_gen_lock_file(run_dir.parent / f"{run_dir.name}.meta")
            shared_u_local_cfg = self._build_post_run_cfg(
                run_id=run_id,
                run_dir=run_dir,
                meta_dir=meta_dir,
                attempt_id=attempt_id,
                unit_name=unit_name,
                line=line,
                target_id=str(ex["target_id"]),
                target_name=str(ex["target_name"]),
                post_run=post_run_cfg,
                tree_path=ex.get("tree_path"),
                tree_writeback_reserved=bool(ex.get("tree_writeback_reserved")),
                python_path=str(ex.get("python_path") or ""),
                target_slug=str(ex.get("target_slug") or ""),
                prior_u_local_dirs=list(ex.get("prior_u_local_dirs") or ()),
                prior_sources=ex.get("prior_sources"),
                explicit_prior_mode=(
                    bool(ex["explicit_prior_mode"])
                    if "explicit_prior_mode" in ex
                    else bool(ex.get("explicit_memory_mode"))
                ),
                frozen_memory_manifest_path=ex.get("frozen_memory_manifest_path"),
            )
            launch_ctx_doc = build_u_local_launch_context(shared_u_local_cfg, launch_status="pending_start")
            _atomic_write_json(launch_ctx_path, launch_ctx_doc, mode=0o600)
            shared_u_local_cfg["launch_cfg_digest"] = launch_ctx_doc["launch_cfg_digest"]

            if post_run_hook_path is not None:
                hook_src = render_post_run_hook_script(shared_u_local_cfg)
                tmp_h = post_run_hook_path.with_suffix(".py.tmp")
                hfd = os.open(str(tmp_h), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
                with os.fdopen(hfd, "w", encoding="utf-8") as hfh:
                    hfh.write(hook_src)
                    hfh.flush()
                    os.fsync(hfh.fileno())
                os.replace(tmp_h, post_run_hook_path)
            manifest = {
                "schema": "rsi-board-launch-manifest-v3",
                "job_id": job_id,
                "attempt_id": attempt_id,
                "plan_id": plan_id,
                "unit_name": unit_name,
                "stop_mode": ex["stop_mode"],
                "stop_signal": kill_signal,
                "line": line,
                "target_id": ex["target_id"],
                "target_name": ex["target_name"],
                "runner_kind": ex["runner_kind"],
                "mode": ex["mode"],
                "purity_tag": ex.get("purity_tag"),
                "includes_main_account": bool(ex.get("includes_main_account")),
                "tree_path": ex.get("tree_path"),
                "tree_writeback_reserved": bool(ex.get("tree_writeback_reserved")),
                "tree_writeback_auto_downgraded": bool(ex.get("tree_writeback_auto_downgraded")),
                "post_run": dict(post_run_cfg),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "meta_dir": str(meta_dir),
                "launch_profile_path": str(profile_path),
                "post_run_hook_path": str(post_run_hook_path) if post_run_hook_path else None,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "plan_hash": rec["plan_hash"],
                "allow_warnings": allow_warnings,
                "resolved_params": pub_plan["resolved_params"],
                "diff_from_default": pub_plan["diff_from_default"],
                "command_preview": pub_plan["command_preview"],
                "checks": pub_plan["checks"],
                "created_at": round(now, 3),
            }
            _atomic_write_json(manifest_path, manifest, mode=0o644)
        except OSError as exc:
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "failed"
                        row["error"] = f"meta_dir_write_failed:{str(exc)[:160]}"
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"meta_dir_write_failed:{str(exc)[:160]}", 500

        systemd_cmd: List[str] = [
            "systemd-run",
            "--user",
            f"--unit={unit_name}",
            f"--description=RSI Board {line} {ex['target_name']} ({run_id})",
            f"--property=WorkingDirectory={workdir}",
            f"--property=KillSignal={kill_signal}",
            "--property=KillMode=mixed",
            "--property=TimeoutStopSec=360",
            f"--property=StandardOutput=append:{stdout_log}",
            f"--property=StandardError=append:{stderr_log}",
            "--setenv=PYTHONUNBUFFERED=1",
            f"--setenv=http_proxy={_DEFAULT_PROXY_URL}",
            f"--setenv=https_proxy={_DEFAULT_PROXY_URL}",
            f"--setenv=NO_PROXY={_DEFAULT_NO_PROXY}",
            f"--setenv=no_proxy={_DEFAULT_NO_PROXY}",
        ]
        if post_run_hook_path is not None:
            hook_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else "python3"
            # Leading '-' ensures ExecStopPost never alters main unit exit status or blocks cleanup; quote paths safely
            systemd_cmd.append(
                f"--property=ExecStopPost=-{self._systemd_quote(hook_py)} -B {self._systemd_quote(str(post_run_hook_path))}"
            )
        if line == "kaggle":
            systemd_cmd.append("--setenv=PYTHONPATH=.:integrations")
            snap_dir_str = ex.get("snapshot_dir")
            if not snap_dir_str and len(argv_real) >= 3 and "_host_snapshot" in Path(str(argv_real[2])).parts:
                sp_cand = Path(str(argv_real[2])).resolve()
                if sp_cand.parent.name == "scripts":
                    snap_dir_str = str(sp_cand.parent.parent)
            if snap_dir_str:
                systemd_cmd.append("--setenv=GEN2_FROZEN_SNAPSHOT_ACTIVE=1")
                meta_file = Path(snap_dir_str) / "SNAPSHOT_META.json"
                if meta_file.is_file():
                    try:
                        meta_compact = json.dumps(json.loads(meta_file.read_text(encoding="utf-8")), separators=(",", ":"))
                        systemd_cmd.append(f"--setenv=GEN2_FROZEN_SNAPSHOT_META={meta_compact}")
                    except (OSError, ValueError):
                        pass
        systemd_cmd.append("--")
        systemd_cmd.extend(argv_real)

        try:
            proc = self._runner(systemd_cmd, cwd=workdir, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            update_u_local_launch_status(launch_ctx_path, "start_unknown")
            sd = self._query_systemd_units_batch([unit_name]).get(unit_name)
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "start_unknown"
                        row["error"] = f"systemd_run_uncertain:{str(exc)[:180]}"
                        row["systemd"] = sd
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"systemd_run_uncertain:{str(exc)[:180]}", 500

        if proc.returncode != 0:
            update_u_local_launch_status(launch_ctx_path, "failed")
            err_msg = (proc.stderr or proc.stdout or f"systemd-run rc={proc.returncode}").strip()[:280]
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                for row in self._jobs:
                    if row.get("job_id") == job_id:
                        row["status"] = "failed"
                        row["error"] = err_msg
                        job = dict(row)
                        break
                self._save_jobs_locked()
            return job, f"systemd_run_failed:{err_msg}", 500

        # Authoritative post-start verification via `systemctl --user show`
        sd = self._query_systemd_units_batch([unit_name]).get(unit_name) or {}
        act = str(sd.get("active_state") or "unknown")
        res = str(sd.get("result") or "")
        ems = sd.get("exec_main_status")

        final_status = "launched"
        final_err: Optional[str] = None
        http_code = 200
        if act in ("active", "activating", "reloading"):
            final_status = "launched"
        elif act == "failed" or (res and res != "success"):
            final_status = "failed"
            final_err = f"unit_exited_immediately:{act}/{res}/rc={ems}"
            http_code = 500
        elif act == "inactive":
            if ems in (None, 0) and res in ("", "success"):
                final_status = "exited"
            else:
                final_status = "failed"
                final_err = f"unit_exited_immediately:inactive/rc={ems}"
                http_code = 500
        else:
            final_status = "start_unknown"
            final_err = f"systemd_show_uncertain:{act}"
            http_code = 500

        update_u_local_launch_status(launch_ctx_path, final_status)

        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            for row in self._jobs:
                if row.get("job_id") == job_id:
                    row["status"] = final_status
                    row["systemd"] = sd
                    if final_err:
                        row["error"] = final_err
                    job = dict(row)
                    break
            self._save_jobs_locked()

        if final_err:
            return job, final_err, http_code
        return job, None, 200

    # ── Public API: GET /api/launcher/jobs ───────────────────────────────────

    def get_jobs(self, *, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            jobs_snap = [dict(j) for j in self._jobs[:50]]

        # Batch query ALL managed systemd units in ONE subprocess call (eliminates N+1)
        unit_names = [
            str(j.get("unit_name") or "")
            for j in jobs_snap
            if j.get("action") == "start" and j.get("unit_name")
        ]
        sd_states = self._query_systemd_units_batch(unit_names)

        # Reconcile pending_start / start_unknown / launched jobs atomically
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            if self._reconcile_jobs_locked(sd_states):
                self._save_jobs_locked()
            jobs_copy = [dict(j) for j in self._jobs[:50]]

        for j in jobs_copy:
            uname = str(j.get("unit_name") or "")
            if uname and uname in sd_states:
                j["systemd"] = sd_states[uname]

        live_runs: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            rid = str(r.get("run_id") or "")
            if not rid or rid in seen_ids:
                continue
            assessed = self._assess_run_state(rid, gen2_run=r, sd_states=sd_states)
            if assessed is None or assessed["line"] not in ("kaggle", "darvin"):
                continue
            seen_ids.add(rid)
            live_runs.append(assessed)

        # Also surface freshly launched board-managed jobs not yet in gen2_runs
        for j in jobs_copy:
            if j.get("action") != "start":
                continue
            rid = str(j.get("run_id") or "")
            if not rid or rid in seen_ids:
                continue
            sd = j.get("systemd") or {}
            if sd.get("active_state") in ("active", "activating", "reloading"):
                assessed = self._assess_run_state(rid, managed_job=j, sd_states=sd_states)
                if assessed is not None:
                    seen_ids.add(rid)
                    live_runs.insert(0, assessed)

        return {
            "generated_at": round(self._clock(), 3),
            "jobs": jobs_copy,
            "runs": live_runs[:40],
        }

    # ── Public API: POST /api/launcher/note ──────────────────────────────────

    def send_note(
        self,
        *,
        run_id: str,
        text: str,
        sender: str = "owner",
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        rid = str(run_id or "").strip()
        body = str(text or "").strip()
        # Server always forces sender="owner" regardless of client input
        fixed_sender = "owner"
        if not rid or not _SAFE_RUN_ID_RE.match(rid):
            return None, "invalid_run_id", 400
        if not body:
            return None, "empty_note_text", 400
        if len(body) > 4000:
            return None, "note_too_long", 400

        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        assessed = self._assess_run_state(rid, gen2_run=gen2_by_id.get(rid))
        if assessed is None:
            return None, "run_not_found", 404
        if not assessed["is_running"] or assessed["phase"] == "sealed":
            return None, "run_not_active", 400
        if not assessed["can_note"]:
            return None, "inbox_not_supported_for_run", 400

        run_dir = Path(assessed["run_dir"])
        if not str(run_dir).startswith("/"):
            return None, "invalid_run_dir", 400

        kaggle_py = self.kaggle_repo_dir / ".venv/bin/python"
        kaggle_script = self.kaggle_repo_dir / "scripts/gen2_run.py"
        if not kaggle_py.is_file() or not kaggle_script.is_file():
            return None, "note_helper_unavailable", 500

        # Write note text to a private 0600 temp file and pass via --note-file (zero CLI option injection!)
        tmp_dir = Path(tempfile.mkdtemp(prefix="rsi-board-note-"))
        os.chmod(tmp_dir, 0o700)
        note_file = tmp_dir / "note.txt"
        try:
            fd = os.open(str(note_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)

            env = dict(os.environ)
            env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
            cmd = [
                str(kaggle_py),
                "-B",
                str(kaggle_script),
                "--state-root",
                str(self.gen2_state_dir),
                "--note",
                str(run_dir),
                "--note-file",
                str(note_file),
                "--sender",
                fixed_sender,
            ]
            proc = self._runner(cmd, cwd=str(self.kaggle_repo_dir), env=env, timeout=15.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if proc.returncode != 0:
            return None, f"note_failed:rc={proc.returncode}", 500

        raw_receipt: Dict[str, Any] = {}
        try:
            parsed = json.loads(proc.stdout) if (proc.stdout or "").strip() else {}
            if isinstance(parsed, dict):
                raw_receipt = parsed
        except ValueError:
            raw_receipt = {}

        now = self._clock()
        note_id = raw_receipt.get("note_id") or raw_receipt.get("id")
        seq = raw_receipt.get("seq")
        ts = raw_receipt.get("ts") or raw_receipt.get("timestamp") or round(now, 3)

        # Return ONLY safe metadata — never passthrough raw stdout or arbitrary file contents!
        safe_receipt = {
            "ok": True,
            "run_id": rid,
            "note_id": str(note_id) if note_id is not None else None,
            "seq": int(seq) if isinstance(seq, int) and not isinstance(seq, bool) else None,
            "timestamp": ts,
            "chars": len(body),
        }

        audit_row = {
            "job_id": f"lnote-{uuid.uuid4().hex[:8]}",
            "action": "note",
            "status": "sent",
            "run_id": rid,
            "line": assessed["line"],
            "sender": fixed_sender,
            "note_id": safe_receipt["note_id"],
            "seq": safe_receipt["seq"],
            "chars": len(body),
            "created_at": round(now, 3),
        }
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            self._jobs.insert(0, audit_row)
            self._save_jobs_locked()
        return {**safe_receipt, "receipt": safe_receipt, "audit": audit_row}, None, 200

    # ── Public API: GET / POST /api/launcher/context-reset (Item #357) ───────

    def _resolve_line_runner_for_run(self, assessed: Dict[str, Any]) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
        line = str(assessed.get("line") or "kaggle")
        if line == "kaggle":
            py_p = self.kaggle_repo_dir / ".venv/bin/python"
            sc_p = self.kaggle_repo_dir / "scripts/gen2_run.py"
            return py_p, sc_p, self.kaggle_repo_dir
        darvin_repo = self.darvin_repo_dir if (self.darvin_repo_dir / "darvin_service_runner.py").is_file() else (self.darvin_workspace_root / "darvin-rsi")
        py_p = darvin_repo / ".venv/bin/python"
        sc_p = darvin_repo / "darvin_service_runner.py"
        return py_p, sc_p, darvin_repo

    def context_reset(
        self,
        *,
        run_id: str,
        action: str,
        request_id: Optional[str] = None,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """Request, cancel, or query in-round safe session reset via per-line Host CLI (K/CONTRACT.md)."""
        rid = str(run_id or "").strip()
        act = str(action or "").strip().lower()
        if not rid or not _SAFE_RUN_ID_RE.match(rid):
            return None, "invalid_run_id", 400
        if act not in ("request", "cancel", "status"):
            return None, "invalid_context_reset_action", 400

        req_id = str(request_id or "").strip() or None
        if req_id is not None and not _SAFE_RUN_ID_RE.match(req_id):
            return None, "invalid_request_id", 400

        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        assessed = self._assess_run_state(rid, gen2_run=gen2_by_id.get(rid))
        if assessed is None:
            return None, "run_not_found", 404

        if act == "status":
            if not assessed["is_running"] or not assessed.get("can_context_reset"):
                cs = assessed.get("context_status") or {}
                return {
                    "ok": True,
                    "run_id": rid,
                    "action": "status",
                    "can_context_reset": bool(assessed.get("can_context_reset")),
                    "disabled_reason": assessed.get("context_reset_disabled_reason"),
                    "generation": cs.get("generation", 0),
                    "state": cs.get("state", "idle"),
                    "request_id": cs.get("request_id"),
                    "ready": bool(cs.get("ready", False)),
                    "stop": bool(cs.get("stop", False)),
                    "blocked_reason": cs.get("blocked_reason"),
                    "session_id": cs.get("session_id"),
                    "reasons": list(cs.get("reasons") or ()),
                    "tokens": cs.get("tokens"),
                    "requested_at": cs.get("requested_at"),
                    "history": list(cs.get("history") or ()),
                }, None, 200
        else:
            if not assessed["is_running"] or assessed["phase"] == "sealed":
                return None, "run_not_active", 409
            if not assessed.get("managed"):
                return None, "external_run_context_reset_unsupported", 409
            if not assessed.get("can_context_reset"):
                return None, "context_reset_not_supported_for_run", 409
            if act == "request" and req_id is None:
                req_id = f"ctxreq-{uuid.uuid4().hex[:12]}"
            if act == "cancel" and req_id is None:
                req_id = (assessed.get("context_status") or {}).get("request_id")
                if not req_id:
                    return None, "missing_pending_request_id", 400

        run_dir = Path(assessed["run_dir"])
        if not str(run_dir).startswith("/"):
            return None, "invalid_run_dir", 400

        py_bin, script_p, workdir = self._resolve_line_runner_for_run(assessed)
        if py_bin is None or script_p is None or workdir is None or not py_bin.is_file() or not script_p.is_file():
            return None, "context_reset_helper_unavailable", 500

        cmd = [
            str(py_bin),
            "-B",
            str(script_p),
            "--context-reset",
            act,
            "--run-dir",
            str(run_dir),
            "--state-root",
            str(self.gen2_state_dir),
        ]
        if req_id is not None:
            cmd.extend(["--request-id", req_id])

        env = dict(os.environ)
        if assessed["line"] == "kaggle":
            env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
        elif assessed["line"] == "darvin":
            env["PYTHONPATH"] = str(workdir)
        proc = self._runner(cmd, cwd=str(workdir), env=env, timeout=15.0)

        raw_doc: Dict[str, Any] = {}
        stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if stdout_lines:
            try:
                parsed = json.loads(stdout_lines[-1])
                if isinstance(parsed, dict):
                    raw_doc = parsed
            except ValueError:
                raw_doc = {}

        if proc.returncode != 0 or raw_doc.get("ok") is False:
            err_msg = str(raw_doc.get("error") or raw_doc.get("blocked_reason") or f"context_reset_{act}_failed:rc={proc.returncode}")
            status_code = 409 if act == "cancel" and "switching" in err_msg.lower() else 500
            return None, err_msg, status_code

        now = self._clock()
        ctx_after = _read_json_safe(self.gen2_state_dir / rid / "CONTEXT.json")
        hist_after: List[Any] = []
        if isinstance(ctx_after, dict):
            raw_hist = (
                ctx_after.get("events")
                if isinstance(ctx_after.get("events"), list)
                else (ctx_after.get("history") if isinstance(ctx_after.get("history"), list) else [])
            )
            hist_after = [
                {
                    "generation": h.get("generation"),
                    "request_id": h.get("request_id"),
                    "state": h.get("state"),
                    "reason": (
                        h.get("reason")
                        or h.get("blocked_reason")
                        or (",".join(str(x) for x in h["reasons"]) if isinstance(h.get("reasons"), list) and h["reasons"] else None)
                    ),
                    "requested_at": h.get("requested_at") or h.get("time") or h.get("ts"),
                    "completed_at": h.get("completed_at"),
                }
                for h in raw_hist[-8:]
                if isinstance(h, dict)
            ]
        if not hist_after:
            hist_after = list((assessed.get("context_status") or {}).get("history") or ())
        resp = {
            "ok": True,
            "run_id": rid,
            "action": act,
            "can_context_reset": bool(raw_doc.get("can_context_reset", assessed.get("can_context_reset"))),
            "generation": int(raw_doc.get("generation") or 0),
            "state": str(raw_doc.get("state") or "idle"),
            "request_id": str(raw_doc["request_id"]) if raw_doc.get("request_id") else req_id,
            "ready": bool(raw_doc.get("ready", False)),
            "stop": bool(raw_doc.get("stop", False)),
            "blocked_reason": str(raw_doc["blocked_reason"]) if raw_doc.get("blocked_reason") else None,
            "token_warning": raw_doc.get("token_warning"),
            "session_id": str(raw_doc["session_id"]) if raw_doc.get("session_id") else None,
            "reasons": [str(x) for x in (raw_doc.get("reasons") or ()) if str(x)],
            "tokens": int(raw_doc["tokens"]) if isinstance(raw_doc.get("tokens"), int) and not isinstance(raw_doc.get("tokens"), bool) else None,
            "requested_at": raw_doc.get("requested_at"),
            "history_count": int(raw_doc["history_count"]) if isinstance(raw_doc.get("history_count"), int) else len(hist_after),
            "history": hist_after,
        }

        if act in ("request", "cancel"):
            audit_row = {
                "job_id": f"lctx-{uuid.uuid4().hex[:8]}",
                "action": f"context_reset_{act}",
                "status": resp["state"],
                "run_id": rid,
                "line": assessed["line"],
                "request_id": resp["request_id"],
                "generation": resp["generation"],
                "detail": (
                    f"清空对话请求已排队 (gen {resp['generation']}, id={resp['request_id']})"
                    if act == "request"
                    else f"已撤回清空对话请求 (gen {resp['generation']}, id={resp['request_id']})"
                ),
                "created_at": round(now, 3),
            }
            with self._lock, _flock_path(self.jobs_path):
                self._load_jobs_locked()
                self._jobs.insert(0, audit_row)
                self._save_jobs_locked()
            resp["audit"] = audit_row

        return resp, None, 200

    # ── Public API: POST /api/launcher/stop ──────────────────────────────────

    def stop_run(
        self,
        *,
        run_id: str,
        confirm: bool,
        reason: str = "owner_board_stop",
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if confirm is not True:
            return None, "confirm_required", 400
        rid = str(run_id or "").strip()
        if not rid or not _SAFE_RUN_ID_RE.match(rid):
            return None, "invalid_run_id", 400

        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}
        assessed = self._assess_run_state(rid, gen2_run=gen2_by_id.get(rid))
        if assessed is None:
            return None, "run_not_found", 404

        # Strictly refuse stopping any external (non-board-managed) run to prevent collateral kills!
        if not assessed["managed"]:
            return None, "external_run_stop_unsupported", 409

        if not assessed["is_running"] or assessed["phase"] == "sealed" or not assessed["can_stop"]:
            return None, "managed_unit_not_active", 409

        uname = str(assessed["unit_name"] or "").strip()
        if not uname or not _SAFE_UNIT_RE.match(uname):
            return None, "external_run_stop_unsupported", 409

        # Double-verify exact ledger binding + exact unit active state immediately before stopping
        managed_job = self._find_managed_start_job(rid, run_dir=Path(assessed["run_dir"]))
        if managed_job is None or str(managed_job.get("unit_name") or "") != uname:
            return None, "external_run_stop_unsupported", 409

        sd = self._query_systemd_units_batch([uname]).get(uname) or {}
        if sd.get("active_state") not in ("active", "activating", "reloading"):
            return None, "managed_unit_not_active", 409

        proc = self._runner(["systemctl", "--user", "stop", "--no-block", uname], timeout=10.0)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:160]
            return None, f"systemctl_stop_failed:{err}", 500

        stop_sem = _stop_semantics_for_line(assessed["line"])
        method = f"systemctl_stop_{stop_sem['stop_signal'].lower()}"
        detail = f"已向托管单元 {uname} 发送 {stop_sem['stop_signal']}（{stop_sem['stop_mode_label']}）"

        now = self._clock()
        clean_reason = re.sub(r"[\r\n]+", " ", str(reason or "owner_board_stop")).strip()[:160]
        audit_row = {
            "job_id": f"lstop-{uuid.uuid4().hex[:8]}",
            "action": "stop",
            "status": "stop_requested",
            "run_id": rid,
            "run_dir": assessed["run_dir"],
            "line": assessed["line"],
            "unit_name": uname,
            "stop_mode": stop_sem["stop_mode"],
            "stop_signal": stop_sem["stop_signal"],
            "method": method,
            "reason": clean_reason,
            "detail": detail,
            "created_at": round(now, 3),
        }
        with self._lock, _flock_path(self.jobs_path):
            self._load_jobs_locked()
            self._jobs.insert(0, audit_row)
            self._save_jobs_locked()
        return {
            "ok": True,
            "run_id": rid,
            "unit_name": uname,
            "stop_mode": stop_sem["stop_mode"],
            "stop_mode_label": stop_sem["stop_mode_label"],
            "method": method,
            "detail": detail,
            "audit": audit_row,
        }, None, 200

    # ── Bot CLI Helper: Render Named Template to gen2-profile/v1 ─────────────

    def render_template_profile(
        self,
        name_or_id: str,
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Resolve a saved named template into a sanitized gen2-profile/v1 preview (NEVER auto-acks zhitaoz!)."""
        needle = str(name_or_id or "").strip()
        if not needle:
            return None, "missing_template_name"
        templates = self.get_templates().get("templates", [])
        tpl = next(
            (t for t in templates if t.get("name") == needle or t.get("id") == needle),
            None,
        )
        if tpl is None:
            return None, f"template_not_found:{needle}"

        values = dict(tpl.get("values") or {})
        overrides = dict(tpl.get("overrides") or {})
        # Always force allow_main_account_explicit_ack=False ONLY for Kaggle targets; strip it for Darvin/PPT/Word!
        overrides.pop("allow_main_account_explicit_ack", None)
        if tpl.get("line") == "kaggle":
            values["allow_main_account_explicit_ack"] = False
        else:
            values.pop("allow_main_account_explicit_ack", None)
        payload = {
            "line": tpl["line"],
            "target_id": tpl["target_id"],
            "mode": tpl.get("mode") or "manual",
            "values": values,
            "overrides": overrides,
        }
        plan_record, err, _code = self._resolve_plan(
            payload,
            machines=machines,
            cockpit_available=cockpit_available,
            gen2_runs=gen2_runs,
        )
        if err or plan_record is None:
            return None, err or "render_failed"
        ex = plan_record["exec"]
        pub = plan_record["public_plan"]
        raw_profile = (
            ex["launch_profile"]
            if ex.get("wire_profile_frozen")
            else _host_profile_payload(ex["launch_profile"])
        )
        profile_doc = json.loads(json.dumps(raw_profile))
        # Guarantee CLI never emits allow_main_account_explicit_ack=True by default
        if isinstance(profile_doc.get("submission"), dict):
            profile_doc["submission"]["allow_main_account_explicit_ack"] = False
        includes_main = bool(ex.get("includes_main_account") or tpl.get("includes_main_account"))
        return {
            "template": tpl,
            "includes_main_account": includes_main,
            "requires_owner_main_account_ack": includes_main,
            "preflight_mode": pub.get("preflight_mode"),
            "runner_kind": ex.get("runner_kind"),
            "purity_tag": ex.get("purity_tag"),
            "profile": profile_doc,
            "command_preview": pub.get("command_preview"),
            "mounted_readonly_files": pub.get("mounted_readonly_files"),
            "resolved_policy": pub.get("resolved_policy"),
            "preflight_summary": pub["summary"],
            "warnings": pub["warnings"],
            "errors": pub["errors"],
        }, None
