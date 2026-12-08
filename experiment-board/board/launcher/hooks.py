"""Systemd quoting and Scheme A post-run hook script generator (U-Local + completion alerts)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Dict, Optional

from board.tree_handoff import (
    discover_latest_published_tree_next,
    populate_resume_original_tree_path,
    resolve_effective_kaggle_tree_path,
)


def _systemd_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class LauncherHooksMixin:
    """Post-run hook generation (Scheme A U-Local staging/publish lock + completion event alerts)."""

    _systemd_quote = staticmethod(_systemd_quote)

    def _build_post_run_hook_script(
        self,
        *,
        run_id: str,
        run_dir: Path,
        meta_dir: Path,
        attempt_id: str,
        unit_name: str,
        line: str,
        target_id: str,
        target_name: str,
        post_run: Dict[str, Any],
        tree_path: Optional[str],
        tree_writeback_reserved: bool = False,
        python_path: str,
        target_slug: str = "",
    ) -> str:
        """Generate a fault-tolerant systemd ExecStopPost hook running Item #114 Scheme A `trajectory-ops u-local`."""
        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        slug_tok = target_slug or (target_id.split(":", 1)[-1] if ":" in target_id else target_id)
        cfg = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "meta_dir": str(meta_dir),
            "attempt_id": attempt_id,
            "unit_name": unit_name,
            "line": line,
            "target_id": target_id,
            "target_slug": slug_tok,
            "target_name": target_name,
            "competition_tokens": self._competition_tokens(slug_tok),
            "output_root": str(output_root),
            "state_root": str(self.gen2_state_dir),
            "alerts_path": str(self.alerts_path) if self.alerts_path is not None else "",
            "trajectory_ops_dir": str(self.trajectory_ops_dir),
            "python_path": python_path,
            "tree_path": tree_path,
            "tree_writeback_reserved": bool(tree_writeback_reserved),
            "auto_u_local": bool(post_run.get("auto_u_local", False)),
            "update_tree_if_uncontested": bool(post_run.get("update_tree_if_uncontested", False)) and bool(tree_writeback_reserved),
            "notify_on_complete": bool(post_run.get("notify_on_complete", True)),
        }
        cfg_json = json.dumps(cfg, ensure_ascii=False, indent=2)
        return f'''#!/usr/bin/env python3
"""Controlled systemd ExecStopPost hook: Item #114 Scheme A `trajectory-ops u-local` + completion alert.

Never alters main process exit status, never blocks cleanup, and NEVER triggers any online submission.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

CFG = json.loads({cfg_json!r})


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{{os.getpid()}}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{{os.getpid()}}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _append_alert(alerts_path: Path, event: dict) -> None:
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = alerts_path.parent / f".{{alerts_path.name}}.lock"
    lfd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            fd = os.open(str(alerts_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\\n")
                fh.flush()
        finally:
            fcntl.flock(lfd, fcntl.LOCK_UN)
    finally:
        os.close(lfd)


def _find_latest_prior_u_local(output_root: Path, current_run_dir: Path, current_run_id: str, tokens: list) -> Path | None:
    if not output_root.is_dir():
        return None
    cur_res = current_run_dir.resolve()
    toks = [str(t).lower() for t in (tokens or []) if str(t).strip()]
    candidates = []
    for rep in output_root.glob("*/u-local/U_REPORT.json"):
        try:
            if rep.is_symlink() or rep.parent.is_symlink() or rep.parent.parent.is_symlink():
                continue
            cand_dir = rep.parent.resolve()
            cand_run = rep.parent.parent.resolve()
            if cand_run == cur_res or cand_run.name == current_run_id:
                continue
            doc = json.loads(rep.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                continue
            if doc.get("lane") != "live" or doc.get("status") not in ("ok", "degraded"):
                continue
            if toks:
                hay = f"{{cand_run.name}} {{doc.get('run_id', '')}} {{doc.get('task', '')}}".lower()
                if not any(tok in hay for tok in toks):
                    continue
            candidates.append((rep.stat().st_mtime, cand_dir))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _pick_py311_interpreter(preferred: str) -> str:
    for cand in (preferred, "/home/zengzhitao/miniconda3/bin/python3", shutil.which("python3") or ""):
        if cand and Path(cand).is_file():
            return cand
    return sys.executable


def main() -> int:
    try:
        svc_result = os.environ.get("SERVICE_RESULT", "")
        exit_code = os.environ.get("EXIT_CODE", "")
        exit_status = os.environ.get("EXIT_STATUS", "")
        run_dir = Path(CFG["run_dir"])
        meta_dir = Path(CFG["meta_dir"])
        priv_run_json = Path(CFG["state_root"]) / CFG["run_id"] / "RUN.json"
        phase = "unknown"
        writer_exited_at = None
        if priv_run_json.is_file():
            try:
                rdoc = json.loads(priv_run_json.read_text(encoding="utf-8"))
                phase = str(rdoc.get("phase") or "unknown")
                writer_exited_at = rdoc.get("writer_exited_at")
            except Exception:
                pass

        # Strict positive classification: completed requires ExecMainStatus == 0 AND existing non-symlink RUN.json with phase == "sealed" AND writer_exited_at!
        exit_ok = (svc_result == "success" and exit_status in ("", "0") and exit_code in ("", "exited"))
        run_json_valid = bool(priv_run_json.is_file() and not priv_run_json.is_symlink())
        verified_sealed = bool(run_json_valid and phase == "sealed" and bool(writer_exited_at))
        if exit_ok and verified_sealed:
            status = "completed"
        elif exit_code == "killed" or exit_status in ("15", "SIGTERM", "143"):
            status = "stopped"
        else:
            status = "failed"

        u_local_info = {{
            "attempted": False, "engine": "trajectory_ops_scheme_a", "status": "skipped",
            "u_local_dir": None, "dev_brief_next_path": None, "published_brief_path": None,
            "prior_u_local_dir": None, "tree_next_path": None, "tree_apply_status": "skipped",
        }}
        if status == "completed" and CFG.get("auto_u_local") and run_dir.is_dir():
            tops_dir = Path(CFG["trajectory_ops_dir"])
            py_bin = _pick_py311_interpreter(str(CFG.get("python_path") or ""))
            if (tops_dir / "trajectory_ops" / "cli.py").is_file() and Path(py_bin).is_file():
                u_local_info["attempted"] = True
                # Exclusive per-invocation staging dir in sibling meta_dir (never overlaps run_dir or concurrent invocations!)
                stage_out = meta_dir / f"u-local-stage-{{os.getpid()}}-{{uuid.uuid4().hex[:8]}}"
                pub_dir = run_dir / "u-local"
                pub_brief = run_dir / "DEV_BRIEF_NEXT.md"
                pub_lock_file = run_dir / ".u-local.publish.lock"

                def _clear_published_briefs() -> None:
                    for stale in (pub_dir / "DEV_BRIEF_NEXT.md", pub_dir / "TREE_NEXT.md", pub_brief):
                        if stale.exists() or stale.is_symlink():
                            try:
                                stale.unlink()
                            except OSError:
                                pass

                output_root = Path(CFG["output_root"])
                prior_dir = _find_latest_prior_u_local(
                    output_root, run_dir, str(CFG["run_id"]), list(CFG.get("competition_tokens") or ()),
                )
                cmd = [
                    str(py_bin), "-B", "-m", "trajectory_ops.cli", "u-local",
                    "--run-id", str(CFG["run_id"]), "--output-dir", str(stage_out),
                    "--state-root", str(CFG["state_root"]), "--lane", "live",
                    "--tech-memory-mode", "deterministic",
                ]
                if prior_dir is not None:
                    cmd.extend(["--prior-u-local-dir", str(prior_dir), "--allowed-prior-root", str(output_root.resolve())])
                    u_local_info["prior_u_local_dir"] = str(prior_dir)

                env = dict(os.environ)
                existing_pp = env.get("PYTHONPATH") or ""
                env["PYTHONPATH"] = f"{{tops_dir}}:{{existing_pp}}" if existing_pp else str(tops_dir)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(tops_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180,
                        check=False,
                        shell=False,
                    )
                    report_file = stage_out / "U_REPORT.json"
                    stage_brief = stage_out / "DEV_BRIEF_NEXT.md"
                    report_doc = None
                    if report_file.is_file() and not report_file.is_symlink():
                        try:
                            report_doc = json.loads(report_file.read_text(encoding="utf-8"))
                        except Exception:
                            report_doc = None
                    brief_nonempty = bool(
                        stage_brief.is_file()
                        and not stage_brief.is_symlink()
                        and stage_brief.stat().st_size > 0
                    )
                    report_matches_run = bool(
                        isinstance(report_doc, dict)
                        and report_doc.get("status") in ("ok", "degraded")
                        and (not report_doc.get("run_id") or str(report_doc.get("run_id")) == str(CFG["run_id"]))
                    )
                    # Hold exclusive publish/read lock around atomic publish OR failure cleanup
                    lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                    try:
                        fcntl.flock(lfd, fcntl.LOCK_EX)
                        if proc.returncode == 0 and report_matches_run and brief_nonempty:
                            judge_meta = {{}}
                            jp = Path(CFG["state_root"]) / CFG["run_id"] / "JUDGE.json"
                            try:
                                raw_jm = json.loads(jp.read_text(encoding="utf-8")) if (jp.is_file() and not jp.is_symlink()) else {{}}
                                judge_meta = raw_jm if isinstance(raw_jm, dict) else {{}}
                            except Exception:
                                pass
                            k_meta = judge_meta.get("kaggle") if isinstance(judge_meta.get("kaggle"), dict) else {{}}
                            d_meta = judge_meta.get("darvin") if isinstance(judge_meta.get("darvin"), dict) else {{}}
                            st_tn = stage_out / "TREE_NEXT.md"
                            pub_meta = {{
                                "schema": "u-local-publish-meta-v1", "run_id": CFG["run_id"], "line": CFG["line"],
                                "target_id": CFG["target_id"], "target_slug": CFG["target_slug"], "competition": CFG["target_slug"],
                                "sealed": bool(phase == "sealed" or status == "completed"), "phase": phase,
                                "metric": k_meta.get("metric") or d_meta.get("metric"), "competition_type": k_meta.get("type"),
                                "round_id": k_meta.get("round_id"), "fixed_split": k_meta.get("fixed_split"),
                                "tree_next_present": bool(st_tn.is_file() and not st_tn.is_symlink() and st_tn.stat().st_size > 0),
                                "published_at": round(time.time(), 3),
                            }}
                            _atomic_write(stage_out / "PUBLISH_META.json", pub_meta)
                            tmp_pub = run_dir / f".u-local.tmp.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            old_pub = run_dir / f".u-local.old.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            if tmp_pub.exists():
                                shutil.rmtree(tmp_pub, ignore_errors=True)
                            shutil.copytree(stage_out, tmp_pub, symlinks=False)
                            if pub_dir.exists():
                                os.replace(pub_dir, old_pub)
                            try:
                                os.replace(tmp_pub, pub_dir)
                            except Exception:
                                if old_pub.exists() and not pub_dir.exists():
                                    os.replace(old_pub, pub_dir)
                                raise
                            finally:
                                if old_pub.exists():
                                    shutil.rmtree(old_pub, ignore_errors=True)
                            _atomic_copy_file(pub_dir / "DEV_BRIEF_NEXT.md", pub_brief)

                            u_local_info["status"] = str(report_doc.get("status"))
                            u_local_info["u_local_dir"] = str(pub_dir)
                            u_local_info["dev_brief_next_path"] = str(pub_dir / "DEV_BRIEF_NEXT.md")
                            u_local_info["published_brief_path"] = str(pub_brief)
                            tree_next = pub_dir / "TREE_NEXT.md"
                            if tree_next.is_file() and not tree_next.is_symlink() and tree_next.stat().st_size > 0:
                                u_local_info["tree_next_path"] = str(tree_next)

                            if CFG.get("update_tree_if_uncontested") and CFG.get("tree_writeback_reserved"):
                                handoff = {{
                                    "schema": "scheme-a-tree-next-handoff-v1", "run_id": CFG["run_id"], "line": CFG["line"],
                                    "target_id": CFG["target_id"], "target_slug": CFG["target_slug"],
                                    "sealed": bool(phase == "sealed" or status == "completed"),
                                    "metric": pub_meta.get("metric"), "competition_type": pub_meta.get("competition_type"),
                                    "round_id": pub_meta.get("round_id"), "legacy_tree_path": CFG.get("tree_path"),
                                    "tree_next_path": str(tree_next) if u_local_info.get("tree_next_path") else None,
                                    "t0_promotion_path": str(pub_dir / "T0_PROMOTION.json") if (pub_dir / "T0_PROMOTION.json").is_file() else None,
                                    "u_report_path": str(pub_dir / "U_REPORT.json"),
                                    "note": "Scheme A preserves legacy TREE.md read-only and stages verified TREE_NEXT.md for next warm start.",
                                    "recorded_at": round(time.time(), 3),
                                }}
                                _atomic_write(meta_dir / "tree_next_handoff.json", handoff)
                                u_local_info["tree_apply_status"] = "tree_next_staged_readonly"
                        else:
                            # Failure branch: NEVER leave or expose any stale/old brief!
                            _clear_published_briefs()
                            blocked_reason = report_doc.get("blocked_reason") if isinstance(report_doc, dict) else None
                            u_local_info["status"] = f"blocked:{{blocked_reason}}" if blocked_reason else f"rc={{proc.returncode}}"
                    finally:
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                        os.close(lfd)
                except Exception as exc:
                    try:
                        lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_EX)
                            _clear_published_briefs()
                        finally:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                            os.close(lfd)
                    except OSError:
                        pass
                    u_local_info["status"] = f"error:{{type(exc).__name__}}"
                finally:
                    shutil.rmtree(stage_out, ignore_errors=True)

        if CFG.get("notify_on_complete"):
            event = {{
                "event_id": f"evt-{{uuid.uuid4().hex[:10]}}",
                "run_id": CFG["run_id"],
                "line": CFG["line"],
                "target_id": CFG["target_id"],
                "target_name": CFG["target_name"],
                "attempt_id": CFG["attempt_id"],
                "unit_name": CFG["unit_name"],
                "status": status,
                "phase": phase,
                "service_result": svc_result,
                "exit_code": exit_code,
                "exit_status": exit_status,
                "u_local": u_local_info,
                "created_at": round(time.time(), 3),
                "read": False,
            }}
            _atomic_write(meta_dir / "completion_event.json", event)
            if CFG.get("alerts_path"):
                _append_alert(Path(CFG["alerts_path"]), event)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

