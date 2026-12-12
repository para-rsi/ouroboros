"""Invoke the same Host profile contract for preflight and live commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from board.launcher.schema import _build_darvin_judge_extra_argv, _redact_secrets
from board.launcher.store import _atomic_write_json


def _host_pf_error(err: str) -> Dict[str, Any]:
    return {
        "ok": False, "errors": [err], "warnings": [],
        "purity_tag": None, "resolved_policy": None, "mounted_readonly_files": [], "opening_md_preview": None,
    }


def _host_profile_payload(profile: Dict[str, Any]) -> Dict[str, Any]:
    if profile.get("line") != "darvin":
        return profile
    # Darvin uses network_research and rejects unknown root keys. Keep enabled
    # batch controls so a runner that cannot honor them rejects the plan.
    payload = dict(profile)
    payload.pop("network", None)
    if not (payload.get("batch_llm") or {}).get("enabled"):
        payload.pop("batch_llm", None)
    return payload


class LauncherHostMixin:
    def _build_runner_extra_argv(
        self,
        *,
        target: Dict[str, Any],
        startpoint: Dict[str, Any],
        resume_target: Optional[Dict[str, Any]],
        resolved: Dict[str, Any],
    ) -> List[str]:
        """Runner-specific CLI flags passed alongside `--profile <path>` (shared between preflight & live launch)."""
        extra: List[str] = []
        if target["line"] == "darvin" and target.get("pack"):
            extra.extend(("--pack", str(target["pack"])))
        rk = str(target.get("runner_kind") or "")
        bid = str(resolved.get("dev_brief_id") or "")
        if target["line"] == "kaggle" and bid.startswith("handoff:"):
            h = next(b["handoff"] for b in target["briefs"] if b["id"] == bid)
            extra.extend(["--solver-handoff", bid.removeprefix("handoff:"), "--no-tree-writeback",
                          "--default-skills-dir", h["skills_dir"], "--skill", h["skill"]])
        if not resolved.get("default_skills", True):
            extra.append("--no-default-skills")
        if rk == "darvin_ppt322_gen2":
            if startpoint.get("baseline_manifest"):
                extra.extend(["--baseline-manifest", str(startpoint["baseline_manifest"])])
            office_receipt = (target.get("image_receipts") or {}).get("office")
            if office_receipt and office_receipt.get("image_id"):
                extra.extend(["--expected-image-id", str(office_receipt["image_id"])])
            if resolved.get("start_mode") == "resume" and resume_target is not None:
                extra.extend(["--resume-from-run-id", str(resume_target["run_id"]), "--resume-from-run-dir", str(resume_target["run_dir"]), "--resume-from-private-dir", str(resume_target["private_dir"])])
                if resume_target.get("session_id"):
                    extra.extend(["--resume-session-id", str(resume_target["session_id"])])
        elif rk == "darvin_word_delivery_gen2":
            office_receipt = (target.get("image_receipts") or {}).get("office")
            if office_receipt and office_receipt.get("image_id"):
                extra.extend(["--expected-image-id", str(office_receipt["image_id"])])
            if startpoint.get("expected_sha256"):
                extra.extend(["--expected-candidate-sha256", str(startpoint["expected_sha256"])])
            if startpoint.get("receipt_path"):
                extra.extend(["--startpoint-receipt-path", str(startpoint["receipt_path"])])
        if rk in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"} and "judge_preset" in resolved:
            extra.extend(_build_darvin_judge_extra_argv(resolved.get("judge_preset"), secrets_dir=self.secrets_dir, phanthy_api_key_file=getattr(self, "phanthy_api_key_file", None)))
        return extra

    def _run_host_preflight(
        self,
        *,
        target: Dict[str, Any],
        script_path: Path,
        launch_profile: Dict[str, Any],
        default_skills: bool = True,
        extra_argv: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Invoke authoritative Host `--profile <tmp> --preflight-only` and parse sanitized JSON (fail-closed on rc!=0/ok!=True)."""
        py_path = Path(target["python_path"])
        line = target["line"]
        if not py_path.is_file() or not script_path.is_file():
            return _host_pf_error(f"host_preflight_unavailable: missing {py_path if not py_path.is_file() else script_path}")
        tmp_dir = Path(tempfile.mkdtemp(prefix="rsi-board-pf-"))
        os.chmod(tmp_dir, 0o700)
        tmp_profile = tmp_dir / "profile.json"
        try:
            _atomic_write_json(tmp_profile, _host_profile_payload(launch_profile), mode=0o600)
            cmd = [str(py_path), "-B", str(script_path), "--profile", str(tmp_profile), "--preflight-only"]
            if extra_argv:
                cmd.extend(str(a) for a in extra_argv)
            elif not default_skills:
                cmd.append("--no-default-skills")
            env = dict(os.environ)
            if line == "kaggle":
                env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
            proc = self._runner(cmd, cwd=str(target["workdir"]), env=env, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return _host_pf_error(f"host_preflight_exec_error: {str(exc)[:200]}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        stdout_txt = (proc.stdout or "").strip()
        stderr_txt = (proc.stderr or "").strip()
        parsed: Optional[Dict[str, Any]] = None
        if stdout_txt:
            try:
                doc = json.loads(stdout_txt)
                if isinstance(doc, dict):
                    parsed = doc
            except ValueError:
                idx = stdout_txt.find("{")
                if idx != -1:
                    try:
                        doc = json.loads(stdout_txt[idx:])
                        if isinstance(doc, dict):
                            parsed = doc
                    except ValueError:
                        parsed = None
        if parsed is None:
            detail = (stderr_txt or stdout_txt or f"rc={proc.returncode}")[:240]
            return _host_pf_error(f"host_preflight_invalid_json (rc={proc.returncode}): {detail}")
        redacted = _redact_secrets(parsed)
        raw_errors = redacted.get("errors")
        errors_list = [str(e) for e in raw_errors] if isinstance(raw_errors, list) else ([str(raw_errors)] if raw_errors else [])
        raw_warnings = redacted.get("warnings")
        warnings_list = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []
        ok_flag = (redacted.get("ok") is True) and (proc.returncode == 0) and (len(errors_list) == 0)
        if not ok_flag:
            if proc.returncode != 0 and (not errors_list or redacted.get("ok") is True):
                detail = (stderr_txt or stdout_txt or f"rc={proc.returncode}")[:240]
                errors_list.append(f"host_preflight_nonzero_exit (rc={proc.returncode}): {detail}")
            elif not errors_list:
                errors_list.append("host_preflight_failed: host preflight did not return ok=true")
        redacted["ok"] = ok_flag
        redacted["errors"] = errors_list
        redacted["warnings"] = warnings_list
        return redacted
