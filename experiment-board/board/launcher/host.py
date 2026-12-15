"""Invoke the same Host profile contract for preflight and live commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from board.io_utils import read_regular_json_dict as _read_json_safe
from board.launcher.memory import materialize_merged_bundle_via_t
from board.launcher.schema import _build_darvin_judge_extra_argv, _redact_secrets
from board.launcher.store import _atomic_write_json


def _host_pf_error(err: str) -> Dict[str, Any]:
    return {
        "ok": False, "errors": [err], "warnings": [],
        "purity_tag": None, "resolved_policy": None, "mounted_readonly_files": [], "opening_md_preview": None,
    }


def _parse_semver(raw: str) -> Optional[tuple[int, ...]]:
    s = str(raw or "").strip().lstrip("vV")
    if not s:
        return None
    parts = s.split(".")
    nums: List[int] = []
    for p in parts:
        head = p.split("-", 1)[0].split("+", 1)[0]
        if not head.isdigit():
            return None
        nums.append(int(head))
    return tuple(nums) if nums else None


def _load_runner_board_contract(script_path: Optional[Path], workdir: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Read structured `packaging/board_contract.v1.json` (v1.1.0+) next to runner root without touching .py source."""
    roots: List[Path] = []
    if workdir is not None:
        roots.append(Path(workdir))
    if script_path is not None:
        sp = Path(script_path)
        roots.append(sp.parent.parent)
        roots.append(sp.parent)
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        cand = root / "packaging" / "board_contract.v1.json"
        doc = _read_json_safe(cand)
        if (
            isinstance(doc, dict)
            and doc.get("schema") == "rsi-board-contract/v1"
            and isinstance(doc.get("capabilities"), dict)
        ):
            return doc
    return None


def _probe_legacy_runner_capabilities(
    script_path: Optional[Path],
    *,
    workdir: Optional[Path] = None,
    line: str = "kaggle",
    is_frozen_snapshot: bool = False,
) -> Dict[str, Any]:
    """Isolated compatibility probe strictly for legacy frozen snapshots or pre-contract runners.

    Never called on the new v1.1.0 contract / Darvin >=0.1.5 lockfile path.
    """
    def _read_txt(p: Optional[Path]) -> str:
        if p is None:
            return ""
        try:
            if p.is_file() and not p.is_symlink():
                return p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""
        return ""

    script_txt = _read_txt(Path(script_path) if script_path is not None else None)
    profile_txt = ""
    if line == "kaggle":
        cands: List[Path] = []
        if workdir is not None:
            cands.append(Path(workdir) / "integrations" / "gen2_thin" / "profile.py")
        if script_path is not None:
            cands.append(Path(script_path).resolve().parent.parent / "integrations" / "gen2_thin" / "profile.py")
        for cand in cands:
            txt = _read_txt(cand)
            if txt:
                profile_txt = txt
                break

    supports_profile = (not script_txt) or ("--profile" in script_txt) or not ("add_argument" in script_txt or "argparse" in script_txt)
    supports_reset = "--context-reset" in script_txt
    if line == "kaggle":
        supports_mem_v2 = bool(
            (profile_txt and ('"memory_bindings"' in profile_txt or '"context"' in profile_txt) and '"save_assets"' in profile_txt)
            or ("memory_bindings" in script_txt or "# SUPPORTS_MEMORY_V2" in script_txt)
        )
        if profile_txt:
            supports_borrow = ("gpu_borrow_mode" in profile_txt) and ("gpu_borrow_allow_idle_serving" in profile_txt)
            supports_borrow_conc = "gpu_borrow_max_concurrent_jobs" in profile_txt
            supports_pool = "pool_routing" in profile_txt
        else:
            supports_borrow = (not script_txt) or ("--gpu-borrow-mode" in script_txt or "gpu_borrow_mode" in script_txt) or not ("add_argument" in script_txt or "argparse" in script_txt)
            supports_borrow_conc = (not script_txt) or ("--gpu-borrow-max-concurrent-jobs" in script_txt or "gpu_borrow_max_concurrent_jobs" in script_txt) or not ("add_argument" in script_txt or "argparse" in script_txt)
            supports_pool = ("--judge-route-mode" in script_txt) or ("pool_routing" in script_txt)
    else:
        supports_mem_v2 = ("memory_bindings" in script_txt) or ("normalize_context" in script_txt) or ("# SUPPORTS_MEMORY_V2" in script_txt)
        supports_borrow = False
        supports_borrow_conc = False
        supports_pool = ("--judge-route-mode" in script_txt) or ("pool_routing" in script_txt)

    return {
        "source": "legacy_snapshot_compat" if is_frozen_snapshot else "legacy_uncontracted_compat",
        "contract_version": None,
        "supports_host_profile": bool(supports_profile),
        "supports_memory_v2": bool(supports_mem_v2),
        "supports_context_reset": bool(supports_reset),
        "supports_pool_routing": bool(supports_pool),
        "supports_dynamic_gpu_borrow": bool(supports_borrow),
        "supports_dynamic_gpu_borrow_concurrency": bool(supports_borrow_conc),
    }


def resolve_runner_capabilities(
    script_path: Optional[Path],
    *,
    workdir: Optional[Path] = None,
    line: str = "kaggle",
    lock_file: Optional[Path] = None,
    is_frozen_snapshot: bool = False,
) -> Dict[str, Any]:
    """Single canonical runner capability resolver.

    New path reads ONLY structured JSON contracts (`packaging/board_contract.v1.json` v1.1.0+
    or Darvin `gen2_thin.lock.json` >= 0.1.5) and NEVER inspects Python source literals.
    Legacy frozen snapshots and pre-contract runners are isolated into `_probe_legacy_runner_capabilities`.
    """
    if not is_frozen_snapshot:
        contract_doc = _load_runner_board_contract(script_path, workdir)
        if contract_doc is not None:
            ccaps = contract_doc.get("capabilities") or {}
            mem_v2 = int(ccaps.get("purity_memory_v2") or 0) >= 1
            pool_v2 = int(ccaps.get("quota_routing_v2") or 0) >= 1
            return {
                "source": "board_contract_json",
                "contract_version": str(contract_doc.get("contract_version") or ""),
                "supports_host_profile": True,
                "supports_memory_v2": mem_v2,
                "supports_context_reset": mem_v2,
                "supports_pool_routing": pool_v2,
                "supports_dynamic_gpu_borrow": (line == "kaggle"),
                "supports_dynamic_gpu_borrow_concurrency": (line == "kaggle"),
            }
        if line == "darvin" and lock_file is not None:
            ldoc = _read_json_safe(Path(lock_file))
            if isinstance(ldoc, dict):
                ver = _parse_semver(str(ldoc.get("version") or ""))
                lcaps = ldoc.get("capabilities") if isinstance(ldoc.get("capabilities"), dict) else None
                if ver is not None and ver >= (0, 1, 5):
                    mem_v2 = bool(int(lcaps.get("purity_memory_v2", 1)) >= 1) if lcaps is not None else True
                    pool_v2 = bool(int(lcaps.get("quota_routing_v2", 1)) >= 1) if lcaps is not None else True
                    return {
                        "source": "darvin_lock_json",
                        "contract_version": str(ldoc.get("contract_version") or ""),
                        "supports_host_profile": True,
                        "supports_memory_v2": mem_v2,
                        "supports_context_reset": mem_v2,
                        "supports_pool_routing": pool_v2,
                        "supports_dynamic_gpu_borrow": False,
                        "supports_dynamic_gpu_borrow_concurrency": False,
                    }

    return _probe_legacy_runner_capabilities(
        script_path,
        workdir=workdir,
        line=line,
        is_frozen_snapshot=is_frozen_snapshot,
    )


def _script_supports_pool_routing(script_path: Optional[Path]) -> bool:
    """Compatibility helper delegating to unified `resolve_runner_capabilities`."""
    if script_path is None:
        return False
    return bool(resolve_runner_capabilities(script_path)["supports_pool_routing"])


def _host_profile_payload(profile: Dict[str, Any], *, supports_pool_routing: bool = True) -> Dict[str, Any]:
    payload = dict(profile)
    if not supports_pool_routing:
        payload.pop("pool_routing", None)
        mr = payload.get("model_routing")
        if isinstance(mr, dict) and mr.get("subagent_upstream") == "pool_routing":
            mr = dict(mr)
            mr["subagent_upstream"] = "gateway"
            payload["model_routing"] = mr
    if payload.get("line") != "darvin":
        return payload
    # Darvin uses network_research and rejects unknown root keys. Keep enabled
    # batch controls so a runner that cannot honor them rejects the plan.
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
        supports_pool_routing: Optional[bool] = None,
    ) -> List[str]:
        """Runner-specific CLI flags passed alongside `--profile <path>` (shared between preflight & live launch)."""
        extra: List[str] = []
        if target["line"] == "darvin" and target.get("pack"):
            extra.extend(("--pack", str(target["pack"])))
        rk = str(target.get("runner_kind") or "")
        bid = str(resolved.get("dev_brief_id") or "")
        explicit_mem = bool(resolved.get("memory_sources")) or str(resolved.get("memory_delivery_mode") or "manual") != "manual"
        if target["line"] == "kaggle" and bid.startswith("handoff:") and not explicit_mem:
            h = next(b["handoff"] for b in target["briefs"] if b["id"] == bid)
            extra.extend(["--solver-handoff", bid.removeprefix("handoff:"), "--skill", h["skill"]])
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
        if supports_pool_routing is None:
            t_caps = target.get("capabilities")
            if isinstance(t_caps, dict) and "supports_pool_routing" in t_caps:
                eff_pool_routing = bool(t_caps["supports_pool_routing"])
            else:
                eff_pool_routing = bool(
                    resolve_runner_capabilities(
                        Path(target["script_path"]) if target.get("script_path") else None,
                        workdir=Path(target["workdir"]) if target.get("workdir") else None,
                        line=str(target.get("line") or "darvin"),
                        lock_file=Path(target["lock_file"]) if target.get("lock_file") else None,
                    )["supports_pool_routing"]
                )
        else:
            eff_pool_routing = bool(supports_pool_routing)
        if target["line"] == "darvin" and eff_pool_routing:
            jrm = str(resolved.get("judge_route_mode") or "").strip()
            if jrm:
                extra.extend(["--judge-route-mode", jrm])
            srm = str(resolved.get("subagent_route_mode") or "").strip()
            if resolved.get("subagent_enabled") and srm:
                extra.extend(["--subagent-route-mode", srm])
            prc = resolved.get("personal_reserve_credits")
            if prc is not None:
                extra.extend(["--personal-reserve-credits", str(int(prc))])
        return extra

    def _run_host_preflight(
        self,
        *,
        target: Dict[str, Any],
        script_path: Path,
        launch_profile: Dict[str, Any],
        default_skills: bool = True,
        extra_argv: Sequence[str] = (),
        merged_bundle: Optional[Dict[str, Any]] = None,
        wire_profile: Optional[Dict[str, Any]] = None,
        supports_pool_routing: Optional[bool] = None,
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
            if wire_profile is not None:
                pf_payload = dict(wire_profile)
            else:
                eff_pool = (
                    bool(supports_pool_routing)
                    if supports_pool_routing is not None
                    else bool(
                        resolve_runner_capabilities(
                            script_path,
                            workdir=Path(target["workdir"]) if target.get("workdir") else None,
                            line=line,
                            lock_file=Path(target["lock_file"]) if target.get("lock_file") else None,
                        )["supports_pool_routing"]
                    )
                )
                pf_payload = _host_profile_payload(launch_profile, supports_pool_routing=eff_pool)
            if isinstance(merged_bundle, dict):
                mat, mat_err = materialize_merged_bundle_via_t(
                    merged_bundle,
                    tmp_dir / "merged_memory",
                    trajectory_ops_dir=getattr(self, "trajectory_ops_dir", None),
                )
                if mat_err or not mat or not mat.get("tree_path"):
                    return _host_pf_error(f"host_preflight_materialize_merged_tree_failed: {mat_err or 'unknown'}")
                pf_payload = dict(pf_payload)
                pf_payload["memory_tree_path"] = str(mat["tree_path"])
                sp_blk = dict(pf_payload.get("startpoint") or {})
                sp_blk["tree_enabled"] = True
                sp_blk["tree_path"] = str(mat["tree_path"])
                pf_payload["startpoint"] = sp_blk
            _atomic_write_json(tmp_profile, pf_payload, mode=0o600)
            cmd = [str(py_path), "-B", str(script_path), "--profile", str(tmp_profile), "--preflight-only"]
            if extra_argv:
                cmd.extend(str(a) for a in extra_argv)
            elif not default_skills:
                cmd.append("--no-default-skills")
            env = dict(os.environ)
            if line == "kaggle":
                env["PYTHONPATH"] = f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"
            elif line == "darvin":
                env["PYTHONPATH"] = str(target["workdir"])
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
