"""Watch one run across Pi sessions and seal from Host-owned receipts."""

import base64
from contextlib import suppress
from hashlib import sha256
import inspect
import json
from math import isfinite
from pathlib import Path
import re
import shlex
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from . import __version__
from ._host import mask_sensitive_paths, read_object, write_object

from .env_freeze import freeze_in_container, write_reproduce_shell
from .executor import pi_extensions_sha256
from .context import Context
from .inbox import _read_notes_unlocked
from .progress import (
    ProgressTracker, delivery_passed, delivery_with_platform_result, is_clean_greenfield_seed, sanitize_line,
)
from .service import is_platform_job_terminal
from .trajectory import assemble_trajectory

DEFAULT_TUNNEL_REBUILD_LIMIT = 5
DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0)
_NATIVE_FINISHED_CHUNK_BYTES = 2 * 1024**2
_DEFAULT_REMOTE_SOCKETS = ("host.sock", "model.sock")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")


class _LoopAbort(Exception):
    """Internal control-flow signal when research deadline or owner stop interrupts container start."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class _CreateTunnelLost(Exception):
    """Internal signal that docker create failed due to an unhealthy remote socket tunnel."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class _TunnelRecoveryStopped(RuntimeError):
    """Raised when a confirmed tunnel/socket fault cannot be recovered (limit/unavailable/rebuild failed)."""

    def __init__(self, detail: str, *, reason: str = "control_tunnel_lost"):
        super().__init__(detail)
        self.detail = detail
        self.reason = reason


def _subprocess_op_label(cmd: object) -> str:
    if isinstance(cmd, (list, tuple)) and cmd:
        tokens = [str(item) for item in cmd]
        for idx, tok in enumerate(tokens):
            if Path(tok).name == "docker":
                if idx + 1 < len(tokens) and _SAFE_TOKEN_RE.fullmatch(tokens[idx + 1]):
                    return f"docker {tokens[idx + 1]}"
                return "docker"
        head = Path(tokens[0]).name
        if _SAFE_TOKEN_RE.fullmatch(head):
            return head
    return "subprocess"


def _format_error_detail(error: BaseException, *, max_len: int = 500, private_roots=()) -> str:
    prefix = type(error).__name__
    if isinstance(error, subprocess.TimeoutExpired):
        op = _subprocess_op_label(getattr(error, "cmd", None))
        timeout_val = getattr(error, "timeout", None)
        if isinstance(timeout_val, (int, float)):
            return f"{prefix}: {op} timed out after {timeout_val:g}s"
        return f"{prefix}: {op} timed out"
    if isinstance(error, subprocess.CalledProcessError):
        op = _subprocess_op_label(getattr(error, "cmd", None))
        rc = getattr(error, "returncode", "?")
        base = f"{prefix}: {op} failed with exit code {rc}"
        err_out = getattr(error, "stderr", None) or getattr(error, "output", None)
        if isinstance(err_out, (bytes, bytearray)):
            err_out = err_out.decode("utf-8", errors="replace")
        if isinstance(err_out, str) and err_out.strip():
            cleaned = mask_sensitive_paths(_CTRL_RE.sub(" ", _ANSI_RE.sub(" ", err_out)), private_roots=private_roots)
            msg = sanitize_line(cleaned, max_len=max(64, max_len - len(base) - 2))
            if msg:
                combined = f"{base}: {msg}"
                return combined if len(combined) <= max_len else combined[: max_len - 3].rstrip() + "..."
        return base
    raw = mask_sensitive_paths(_CTRL_RE.sub(" ", _ANSI_RE.sub(" ", str(error))), private_roots=private_roots)
    msg = sanitize_line(raw, max_len=max_len)
    if not msg:
        return prefix
    combined = f"{prefix}: {msg}"
    if len(combined) > max_len:
        return combined[: max_len - 3].rstrip() + "..."
    return combined


def _candidate_artifact_sha256(host, row) -> str | None:
    pred_sha = row.get("prediction_sha")
    if isinstance(pred_sha, dict) and pred_sha.get("test_pred"):
        return str(pred_sha["test_pred"])
    test_pred_rel = row.get("test_pred")
    if test_pred_rel and getattr(host, "private", None):
        pred_file = Path(host.private) / "host" / str(test_pred_rel)
        if pred_file.is_file():
            h = sha256()
            with pred_file.open("rb") as fh:
                while chunk := fh.read(65536):
                    h.update(chunk)
            return h.hexdigest()
    ident = row.get("identity")
    if isinstance(ident, dict):
        entry_sha = ident.get("entry_sha256")
        entry_name = str(ident.get("entry") or "").lower()
        task_type = getattr(host, "task_type", None)
        if entry_sha and (task_type in ("direct_zip", "csv") or entry_name.endswith((".zip", ".csv"))):
            return str(entry_sha)
        if ident.get("sha256"):
            return str(ident["sha256"])
        if entry_sha:
            return str(entry_sha)
    return None


def select(host, t0, task, *, top_k=1, veto_candidate_ids=None, t0_verified_lb=None):
    rows = [row for row in host.evals.rows() if row["state"] == "scored" and delivery_passed(row.get("delivery"))]
    public = host.public_scores()
    max_slots = max(1, int(top_k))
    t0_raw = t0.get("dev_score") if isinstance(t0, dict) else None
    anchor = t0.get("evaluation_anchor") if isinstance(t0, dict) else None
    if isinstance(anchor, dict) and not t0.get("inherited_delivery"):
        t0_raw = anchor.get("t0_dev_score")
    t0_dev_score = float(t0_raw) if (type(t0_raw) in (int, float) and isfinite(t0_raw)) else None
    t0_lb_raw = t0_verified_lb
    if t0_lb_raw is None and isinstance(t0, dict):
        t0_lb_raw = t0.get("verified_lb")
        if t0_lb_raw is None:
            t0_lb_raw = t0.get("t0_verified_lb")
    t0_lb_score = float(t0_lb_raw) if (type(t0_lb_raw) in (int, float) and isfinite(t0_lb_raw)) else None
    explicit_vetos = {str(cid) for cid in (veto_candidate_ids or ()) if cid is not None}

    def dev_rank(row):
        return host.direction * float(row["dev_score"])

    if t0_dev_score is not None:
        eligible = [
            row for row in rows
            if type(row.get("dev_score")) in (int, float)
            and isfinite(row["dev_score"])
            and host.direction * float(row["dev_score"]) > host.direction * t0_dev_score
        ]
    else:
        eligible = [
            row for row in rows
            if type(row.get("dev_score")) in (int, float) and isfinite(row["dev_score"])
        ]

    non_vetoed = []
    vetoed = []
    vetoed_candidates = []
    for row in eligible:
        cid = row["id"]
        lb = public.get(cid, {}).get("public_lb_verified")
        lb_score = (
            float(lb["score"])
            if (isinstance(lb, dict) and type(lb.get("score")) in (int, float) and isfinite(lb["score"]))
            else None
        )
        veto_reason = None
        if cid in explicit_vetos:
            veto_reason = "explicit_veto"
        elif t0_lb_score is not None and lb_score is not None and host.direction * lb_score < host.direction * t0_lb_score:
            veto_reason = "below_t0_verified_lb"
        if veto_reason is not None:
            vetoed.append(row)
            vetoed_candidates.append({
                "candidate_id": cid,
                "reason": veto_reason,
                "dev_score": row.get("dev_score"),
                "public_lb_score": lb_score,
                "t0_verified_lb": t0_lb_score,
            })
        else:
            non_vetoed.append(row)

    deduplicated = []
    artifact_sha256s = {}
    if non_vetoed:
        ordered = sorted(non_vetoed, key=dev_rank, reverse=True)
        chosen = []
        seen_shas: dict[str, str] = {}
        for row in ordered:
            cid = row["id"]
            sha = _candidate_artifact_sha256(host, row)
            if sha and sha in seen_shas:
                deduplicated.append({
                    "candidate_id": cid,
                    "duplicate_of": seen_shas[sha],
                    "artifact_sha256": sha,
                    "dev_score": row.get("dev_score"),
                })
                continue
            if sha:
                seen_shas[sha] = cid
            if len(chosen) < max_slots:
                chosen.append((row, sha))
                if sha:
                    artifact_sha256s[cid] = sha
        if (
            len(chosen) < max_slots
            and (t0_dev_score is not None or t0_lb_score is not None)
            and isinstance(t0, dict)
            and not is_clean_greenfield_seed(t0)
            and t0.get("id")
            and t0.get("identity")
        ):
            t0_sha = _candidate_artifact_sha256(host, t0)
            if not (t0_sha and t0_sha in seen_shas):
                chosen.append((t0, t0_sha))
                if t0_sha:
                    seen_shas[t0_sha] = t0["id"]
                    artifact_sha256s[t0["id"]] = t0_sha
        if len(chosen) < max_slots and vetoed:
            for row in sorted(vetoed, key=dev_rank, reverse=True):
                cid = row["id"]
                sha = _candidate_artifact_sha256(host, row)
                if sha and sha in seen_shas:
                    deduplicated.append({
                        "candidate_id": cid,
                        "duplicate_of": seen_shas[sha],
                        "artifact_sha256": sha,
                        "dev_score": row.get("dev_score"),
                    })
                    continue
                if sha:
                    seen_shas[sha] = cid
                if len(chosen) < max_slots:
                    chosen.append((row, sha))
                    if sha:
                        artifact_sha256s[cid] = sha
        selected = chosen[0][0]
        reason = "best_delivery_checked_development"
        refs = [row["id"] for row, _ in chosen]
        seats = {row["id"]: row["identity"] for row, _ in chosen}
        beats_t0 = t0_dev_score is not None or not isinstance(anchor, dict)
    else:
        selected = t0
        if vetoed:
            reason = "t0_fallback_candidates_vetoed"
        elif rows and t0_dev_score is not None:
            reason = "t0_fallback_no_candidate_beat_t0"
        else:
            reason = "t0_fallback_no_candidate_passed_delivery"
        cid = selected["id"]
        refs = [cid]
        seats = {cid: selected["identity"]}
        sha = _candidate_artifact_sha256(host, selected)
        if sha:
            artifact_sha256s[cid] = sha
        beats_t0 = False

    cid = selected["id"]
    receipt = {
        "refs": refs,
        "seats": seats,
        "artifact_sha256s": artifact_sha256s,
        "deduplicated_candidates": deduplicated,
        "vetoed_candidates": vetoed_candidates,
        "reason": reason,
        "dev_score": selected.get("dev_score"),
        "t0_dev_score": t0_dev_score,
        "t0_verified_lb": t0_lb_score,
        "beats_t0": beats_t0,
        "is_t0_fallback": selected is t0,
        "proxy_score": selected.get("proxy_score"),
        "delivery": delivery_with_platform_result(selected.get("delivery"), public.get(cid)),
        "public_lb": public.get(cid),
        "official_delivery": "prior_t0_acceptance" if selected is t0 and task == "traffic" else "pending",
        "sealed_at": time.time(),
        "task": task,
    }
    write_object(host.private / "host/FINAL_SELECTION_RECEIPT.json", receipt)
    run_dir = getattr(host, "run", None)
    if run_dir is not None and Path(run_dir).is_dir():
        with suppress(OSError):
            write_object(Path(run_dir) / "FINAL_SELECTION_RECEIPT.json", receipt)
    return receipt


class Runner:
    _stop_requested = False
    _stop_signal = None

    def __init__(self, host, docker, task, pi, sockets, tunnel_up, args, mounts, *, ledger=None, gpu_contract=None, stop_event=None, extra_env=None, rebuild_sockets=None):
        self.host, self.docker, self.task, self.pi = host, docker, task, pi
        self.sockets, self.tunnel_up, self.args, self.mounts = sockets, tunnel_up, args, mounts
        self.rebuild_sockets = rebuild_sockets if rebuild_sockets is not None else getattr(tunnel_up, "rebuild", None)
        self.ledger, self.gpu_contract = ledger, gpu_contract
        self.stop_event = stop_event
        self.extra_env = dict(extra_env) if extra_env else None
        self.path = host.private / "RUN.json"
        self.state = read_object(self.path, "thin run state")
        self._tunnel_rebuilds = int(self.state.get("tunnel_rebuilds", 0) or 0)
        limit_override = getattr(args, "tunnel_rebuild_limit", None)
        self._tunnel_rebuild_limit = (
            max(0, int(limit_override))
            if limit_override is not None
            else DEFAULT_TUNNEL_REBUILD_LIMIT
        )
        delays_override = getattr(args, "tunnel_rebuild_retry_delays", None)
        self._tunnel_rebuild_retry_delays = (
            tuple(max(0.0, float(d)) for d in delays_override)
            if delays_override is not None
            else DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS
        )
        self.name = None
        self.lease = None
        self.proc = None
        self.scratch = Path(self.state["scratch"]) if self.state.get("scratch") else None
        self.idle = None
        self.log_offset = 0
        self.started_at = getattr(host, "started_at", time.time())
        self.last_gpu_stats = None
        self._last_restore_mtime = 0.0
        self._stop_requested = False
        self._stop_signal = None
        self.state["gen2_thin_version"] = __version__
        self.state["early_finish"] = getattr(host, "early_finish", self.state.get("early_finish", "allow"))
        if not self.state.get("pi_extensions_sha256"):
            self.state["pi_extensions_sha256"] = pi_extensions_sha256(
                getattr(pi, "extensions", ()),
                staged_dir=Path(host.run) / "public-extensions",
            )
        self.context = None
        if getattr(pi, "context", None) is not None:
            if not host.external_tools_allowed:
                raise ValueError("context reset requires live Host")
            self.context = host.context = Context(self, pi.context)
        self.progress = ProgressTracker(host.run, host.private, started_at=self.started_at, direction=host.direction)
        self.host.active_workload_check = lambda: self.docker.active_jobs(self.host.container)
        if getattr(host, "gpu_runner", None) is not None and hasattr(host.gpu_runner, "configure_runtime"):
            host.gpu_runner.configure_runtime(
                image=getattr(docker, "image", None),
                image_profile=getattr(docker, "image_profile", None),
                public_mounts=mounts,
                assets=getattr(host, "assets", None),
                limits=getattr(args, "limits", None),
                ledger=ledger,
                deadline=getattr(host, "deadline", None),
            )

    def _update_reproduce_shell(self, *, best_candidate=None):
        with suppress(OSError, ValueError, RuntimeError):
            uid, gid = self.docker.worker_user()
            snap = getattr(self.host, "host_snapshot", None) or {}
            write_reproduce_shell(
                self.host.run,
                run_id=self.host.run.name,
                host=self.state.get("host", "gpu16"),
                image=self.docker.image,
                python_env=self.docker.resolve_python_env(),
                work_dir=self.host.run / "work",
                trajectory_dir=self.host.run / "trajectory",
                uid=uid,
                gid=gid,
                image_profile=self.docker.image_profile,
                public_mounts=self.mounts,
                assets=(
                    {**{target: Path(row["path"]) for target, row in self.host.assets.mounts().items()},
                     **({"/assets": visible} if (visible := getattr(self.host.assets, "visible", None)) else {})}
                    if hasattr(self.host, "assets") else {}
                ),
                snapshot_sha=snap.get("host_git_sha"),
                snapshot_path=snap.get("snapshot_path"),
                best_candidate=best_candidate,
                cuda_source=(
                    self.docker.resolve_cuda_source()
                    if hasattr(self.docker, "resolve_cuda_source")
                    else self.docker.cuda_source
                ),
            )

    def _check_extra_restore_receipt(self):
        receipt_path = self.host.run / "work/.gen2/extra-restore.json"
        if not receipt_path.is_file():
            return
        with suppress(OSError, ValueError):
            mtime = receipt_path.stat().st_mtime
            if mtime <= self._last_restore_mtime:
                return
            self._last_restore_mtime = mtime
            doc = read_object(receipt_path, "extra requirements restore receipt")
            if doc.get("ok") is True:
                if hasattr(self.host, "_append_live_log"):
                    self.host._append_live_log("ENV_RESTORE", "restored /work/.gen2/extra-requirements.txt into /scratch/venv")
            else:
                if hasattr(self.host, "record_tool_error"):
                    self.host.record_tool_error(
                        "env_restore",
                        "extra_requirements_restore_failed",
                        f"exit={doc.get('exit_code')} log={doc.get('log')}",
                    )

    def _poll_progress(self, *, force_summary=False):
        with suppress(OSError, ValueError, RuntimeError):
            self.progress.poll(
                self.host.status(),
                eval_rows=self.host.evals.rows(),
                gpu_stats=self.last_gpu_stats,
                force_summary=force_summary,
            )

    def _archive_trajectory(self, reason):
        self._poll_progress(force_summary=True)
        with suppress(OSError, ValueError, RuntimeError):
            assemble_trajectory(
                self.host.run,
                self.host.private,
                research_stop=reason,
                task=self.task,
                started_at=self.started_at,
            )

    def _sync_host_finish_state(self):
        if getattr(self.host, "finish_anchor", None) is not None:
            self.state["finish_anchor"] = self.host.finish_anchor
        denied = getattr(self.host, "finish_denied_count", 0)
        if isinstance(denied, int) and denied > 0:
            self.state["finish_denied_count"] = denied
        first_at = getattr(self.host, "first_finish_denied_at", None)
        if first_at is not None:
            self.state["first_finish_denied_at"] = first_at
        pw_used = getattr(self.host, "platform_waits_used", 0)
        if isinstance(pw_used, int) and pw_used > 0:
            self.state["platform_waits_used"] = pw_used

    def persist(self, **fields):
        lock = getattr(self.host, "lock", None)
        if lock is not None:
            with lock:
                self._sync_host_finish_state()
                self.state.update(fields)
                write_object(self.path, self.state)
        else:
            self._sync_host_finish_state()
            self.state.update(fields)
            write_object(self.path, self.state)

    def stop(self, reason, *, before_remove=None):
        container = self.host.container or self.name
        if not container:
            return True
        if self.host.container:
            with suppress(Exception):
                freeze_in_container(self.docker, self.host.container)
        stop_state = self.docker.stop(container)
        stopped = stop_state in {"not_running", "removed"}
        if self.lease:
            stopped = self.ledger.release_container(self.lease, self.docker.inspect, reason=reason)
        if not stopped:
            self.host.last_error = "docker_stop_unverified"
            self.persist(box_stopped=False, last_error=self.host.last_error)
            return False
        if self.lease:
            self.host.lease = self.lease = None
            self.persist(lease=None)
        if self.proc:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        if before_remove is not None:
            with suppress(Exception):
                before_remove()
        removed = stop_state == "removed"
        if not removed:
            try:
                rm_res = self.docker.remove(container)
            except (OSError, RuntimeError, subprocess.SubprocessError):
                rm_res = False
            if rm_res is False:
                removed = False
            elif rm_res is True:
                removed = True
            else:
                inspect_fn = getattr(self.docker, "inspect", None)
                removed = (inspect_fn(container) == "removed") if callable(inspect_fn) else True
        if not removed:
            self.host.last_error = "docker_remove_unverified"
            self.persist(
                box_stopped=False,
                container_id=self.host.container or self.state.get("container_id"),
                container_name=self.name or self.state.get("container_name"),
                last_error=self.host.last_error,
            )
            return False
        self.host.container = self.host.lease = self.name = self.lease = self.proc = None
        self.host.mounted_assets = set()
        self.last_gpu_stats = None
        self.persist(box_stopped=True, container_id=None, container_name=None, lease=None)
        return True

    def recover(self):
        """Inspect a previous writer's container before reuse of its scratch or GPU."""
        if self.state.get("box_stopped") is False:
            self.host.container = self.state.get("container_id")
            self.name = self.state.get("container_name")
            self.host.lease = self.lease = self.state.get("lease")
            if self.name and self.ledger and not self.lease:
                self.lease = self.ledger.for_container(self.state["host"], self.host.run.name, self.name)
                self.host.lease = self.lease
            if not self.stop("recovered_previous_writer"):
                raise RuntimeError("previous container state is unknown")

    def _find_session_file(self) -> str | None:
        if getattr(self, "context", None) is not None:
            return self.context.current_file()
        sessions_dir = self.host.run / "work/.pi/sessions"
        if not sessions_dir.is_dir():
            return None
        files = [p for p in sessions_dir.rglob("*.jsonl") if p.is_file() and not p.is_symlink()]
        if not files:
            return None
        sid = str(self.state.get("session_id") or "")
        if sid:
            matching = [p for p in files if sid in p.name]
            if matching:
                chosen = max(matching, key=lambda p: p.stat().st_mtime)
                return "/work/.pi/sessions/" + chosen.relative_to(sessions_dir).as_posix()
        chosen = max(files, key=lambda p: p.stat().st_mtime)
        return "/work/.pi/sessions/" + chosen.relative_to(sessions_dir).as_posix()

    def _last_turn_tool_calls(self) -> int:
        log_path = self.host.private / "pi.log"
        if not log_path.is_file():
            return 0
        count = 0
        with log_path.open("rb") as stream:
            stream.seek(self.log_offset)
            for raw in stream.read().splitlines():
                try:
                    event = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "tool_execution_start":
                    count += 1
                elif (event.get("type") == "message_end"
                      and isinstance(event.get("message"), dict)
                      and event["message"].get("role") == "assistant"
                      and event["message"].get("stopReason") == "toolUse"):
                    count += 1
        return count

    def _continuation_prompt(self, remaining_sec: float) -> str:
        mins = max(1, int(round(remaining_sec / 60.0)))
        status = self.host.status()
        champ = status.get("dev_champion")
        best = (
            f"{champ['dev_score']:.6g}"
            if isinstance(champ, dict) and isinstance(champ.get("dev_score"), (int, float))
            else "无"
        )
        scored = int((status.get("eval_queue") or {}).get("scored", 0))
        if getattr(self.host, "early_finish", "allow") == "deny":
            return (
                f"进度更新：距研究截止还剩 {mins} 分钟（当前最佳 dev：{best}；已评分 eval：{scored}）。"
                f"本场 `early_finish=deny`（剩余 {mins} 分钟），请从 `/work/NOTES.md` 与 `/work/FALSIFIED.md` 继续迭代。"
            )
        return (
            f"进度更新：距研究截止还剩 {mins} 分钟（当前最佳 dev：{best}；已评分 eval：{scored}）。"
            "请从 `/work/NOTES.md` 与 `/work/FALSIFIED.md` 继续迭代，或执行 `rsi finish --reason '...'` 提前结束。"
        )

    def _is_cpu_dynamic_borrow(self) -> bool:
        return (
            getattr(self.args, "gpu_borrow_mode", None) == "cpu_dynamic_borrow"
            or getattr(self.host, "gpu_borrow_mode", None) == "cpu_dynamic_borrow"
        )

    def _private_roots(self) -> tuple:
        priv = getattr(self.host, "private", None)
        return (priv,) if priv else ()

    def _remaining_budget(self) -> float:
        return max(0.0, float(self.host.deadline) - time.time())

    def _check_stop_or_deadline(self) -> str | None:
        if self._is_stop_requested():
            return "owner_stop_requested"
        if time.time() >= self.host.deadline:
            return "research_deadline"
        return None

    def _expected_remote_sockets(self) -> tuple[str, ...]:
        names = getattr(self.tunnel_up, "socket_names", None)
        if names is not None:
            return tuple(str(name) for name in names if name)
        return _DEFAULT_REMOTE_SOCKETS

    def _remote_sockets_healthy(self, *, timeout: float | None = None) -> tuple[bool, str]:
        if not self.tunnel_up():
            return False, "tunnel_process_down"
        if not getattr(self.docker, "ssh", None):
            return True, "local"
        if not self.sockets:
            return False, "missing_socket_dir"
        probe_timeout = 8.0 if timeout is None else min(8.0, max(0.0, float(timeout)))
        if timeout is not None and probe_timeout <= 0.0:
            return False, "deadline_exceeded"
        sock_dir = Path(self.sockets)
        checks = [f"test -d {shlex.quote(str(sock_dir))}"]
        for name in self._expected_remote_sockets():
            checks.append(f"test -S {shlex.quote(str(sock_dir / name))}")
        probe = " && ".join(checks)
        try:
            res = self.docker.read(("sh", "-c", probe), timeout=max(0.1, probe_timeout))
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"remote_probe_error:{type(exc).__name__}"
        if res.returncode == 255:
            return False, "ssh_transport_error:rc=255"
        if res.returncode != 0:
            return False, f"remote_sockets_missing:{sock_dir}"
        return True, "ok"

    def _invoke_rebuild_sockets(self, timeout: float | None):
        if timeout is not None:
            try:
                params = inspect.signature(self.rebuild_sockets).parameters
                accepts_timeout = "timeout" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_timeout = False
            if accepts_timeout:
                return self.rebuild_sockets(timeout=timeout)
        return self.rebuild_sockets()

    def _sleep_interruptible(self, seconds: float) -> bool:
        if self._check_stop_or_deadline():
            return False
        effective = min(float(seconds), self._remaining_budget())
        if effective <= 0:
            return not self._check_stop_or_deadline()
        if self.stop_event is not None:
            self.stop_event.wait(effective)
            return not self._check_stop_or_deadline()
        end = time.time() + effective
        while time.time() < end:
            if self._check_stop_or_deadline():
                return False
            time.sleep(min(0.2, max(0.0, end - time.time())))
        return not self._check_stop_or_deadline()

    def _rebuild_remote_sockets(self, *, trigger: str, detail: str) -> Path:
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        if self.rebuild_sockets is None:
            raise _TunnelRecoveryStopped(
                f"remote control sockets unhealthy ({detail}) and tunnel rebuild is unavailable"
            )
        if self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
            raise _TunnelRecoveryStopped(
                f"tunnel rebuild limit ({self._tunnel_rebuild_limit}) reached ({detail})"
            )
        old_sockets = str(self.sockets) if self.sockets is not None else "none"
        last_err_detail = f"tunnel rebuild limit ({self._tunnel_rebuild_limit}) reached ({detail})"
        retry_delays = getattr(self, "_tunnel_rebuild_retry_delays", DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS)
        local_attempt = 0
        while self._tunnel_rebuilds < self._tunnel_rebuild_limit:
            stop_reason = self._check_stop_or_deadline()
            if stop_reason:
                raise _LoopAbort(stop_reason)
            local_attempt += 1
            attempt = self._tunnel_rebuilds + 1
            self._tunnel_rebuilds = attempt
            self.persist(tunnel_rebuilds=attempt)
            rem = self._remaining_budget()
            if rem <= 0.0:
                raise _LoopAbort("research_deadline")
            attempt_err: str | None = None
            new_sockets = None
            try:
                new_sockets = self._invoke_rebuild_sockets(timeout=rem)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
                stop_reason = self._check_stop_or_deadline()
                if stop_reason:
                    raise _LoopAbort(stop_reason) from None
                attempt_err = _format_error_detail(err, private_roots=self._private_roots())
            else:
                if new_sockets:
                    self.sockets = Path(new_sockets)
                stop_reason = self._check_stop_or_deadline()
                if stop_reason:
                    raise _LoopAbort(stop_reason)
                if not new_sockets:
                    attempt_err = "tunnel rebuild returned an empty socket directory"
                elif not self.tunnel_up():
                    attempt_err = "rebuilt control tunnel is not alive"
            if attempt_err is None:
                if hasattr(self.host, "_append_live_log"):
                    self.host._append_live_log(
                        "TUNNEL_REBUILD",
                        f"trigger={trigger} reason={detail} attempt={attempt}/{self._tunnel_rebuild_limit} "
                        f"old={old_sockets} new={self.sockets}",
                    )
                return self.sockets
            last_err_detail = attempt_err
            if self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
                break
            if hasattr(self.host, "_append_live_log"):
                self.host._append_live_log(
                    "WARN",
                    f"TUNNEL_REBUILD_RETRY trigger={trigger} attempt={attempt}/{self._tunnel_rebuild_limit} "
                    f"err={attempt_err}",
                )
            delay = float(retry_delays[min(local_attempt - 1, len(retry_delays) - 1)]) if retry_delays else 0.0
            delay = min(delay, self._remaining_budget())
            if not self._sleep_interruptible(delay):
                stop_reason = self._check_stop_or_deadline() or "research_deadline"
                raise _LoopAbort(stop_reason)
        raise _TunnelRecoveryStopped(last_err_detail)

    def _ensure_remote_sockets(self, *, trigger: str = "pre_start") -> None:
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        if not getattr(self.docker, "ssh", None):
            return
        healthy, detail = self._remote_sockets_healthy(timeout=self._remaining_budget())
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        if healthy:
            return
        self._rebuild_remote_sockets(trigger=trigger, detail=detail)

    def start(self, request, resume, log, *, session_file=None, prompt=None):
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        self._ensure_remote_sockets(trigger="pre_start")
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        self.name = "gen2-" + uuid4().hex[:22]
        self.persist(container_name=self.name, box_stopped=False)
        if self._is_cpu_dynamic_borrow():
            request = "cpu"
            self.lease = None
            self.host.lease = None
        if request != "cpu":
            req_indices = getattr(self.args, "gpu_indices", None) if request == "initial" else None
            req_count = getattr(self.args, "gpus", 1) if request in ("initial", "auto") else 1
            self.lease = self.ledger.claim(self.state["host"], self.host.run.name, self.args.owner_pid,
                                           self.host.deadline, self.gpu_contract, self.docker.gpu_inventory,
                                           index=self.args.gpu_index if (request == "initial" and not req_indices) else None,
                                           indices=req_indices,
                                           count=req_count if not request.startswith("GPU-") else 1,
                                           gpu_uuid=request if request.startswith("GPU-") else None,
                                           container_name=self.name)
            self.host.lease = self.lease
            self.persist(lease=self.lease)
        approved = self.host.assets.mounts()
        assets = self.host.assets.shared_mount(self.docker) if getattr(self.host.assets, "visible", None) else {}
        for target, row in approved.items():
            path = Path(row["path"])
            real = self.docker.read(("realpath", "-e", str(path)))
            if real.returncode or real.stdout.strip() != str(path):
                raise ValueError("approved asset path changed on the worker")
            assets[target] = path
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        seconds = int(self.host.deadline - time.time())
        if seconds <= 0:
            raise _LoopAbort("research_deadline")
        if self.context is not None:
            # A platform wake or crash must never reopen a superseded session.
            self.context.recover()
            session_file = self.context.current_file()
            resume = bool(session_file)
            if not resume and self.state["context_generation"]:
                prompt = self.context.handoff()
        command = ["/usr/bin/timeout", "--kill-after=5s", f"{seconds}s",
                   *self.pi.argv(self.state["session_id"], resume=resume, session_file=session_file, prompt=prompt)]
        create_kwargs = dict(
            work=self.host.run / "work",
            scratch=self.scratch,
            sockets=self.sockets,
            public=self.mounts,
            assets=assets,
            limits=self.args.limits,
            lease=self.lease,
        )
        if self.extra_env:
            create_kwargs["extra_env"] = self.extra_env
        try:
            self.host.container = self.docker.create(self.name, command, **create_kwargs)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            stop_reason = self._check_stop_or_deadline()
            if stop_reason:
                raise _LoopAbort(stop_reason) from None
            if getattr(self.docker, "ssh", None):
                rem = self._remaining_budget()
                healthy, detail = self._remote_sockets_healthy(timeout=rem if rem > 0 else 0.1)
                stop_reason = self._check_stop_or_deadline()
                if stop_reason:
                    raise _LoopAbort(stop_reason) from None
                if not healthy:
                    raise _CreateTunnelLost(detail) from None
            raise
        if self.lease:
            self.ledger.bind_container(self.lease, self.host.container)
        self.persist(container_id=self.host.container, lease=self.lease)
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            raise _LoopAbort(stop_reason)
        self.idle = None
        with suppress(OSError):
            log.flush()
        log_pos = log.tell()
        if log_pos > 0:
            log_path = self.host.private / "pi.log"
            with suppress(OSError):
                with log_path.open("rb") as probe:
                    probe.seek(log_pos - 1)
                    if probe.read(1) != b"\n":
                        log.write(b"\n")
                        log.flush()
                        log_pos = log.tell()
        self.log_offset = log_pos
        self.proc = self.docker.attach(self.host.container, log)
        self.host.mounted_assets = set(assets)

    def _safe_heartbeat(self):
        try:
            self.host.heartbeat()
        except sqlite3.OperationalError as exc:
            if hasattr(self.host, "_append_live_log"):
                self.host._append_live_log("WARN", f"transient sqlite heartbeat error: {exc}")

    def _safe_budget_terminal(self):
        if not self.host.budget:
            return None
        try:
            return self.host.budget.status()["terminal"]
        except sqlite3.OperationalError as exc:
            if hasattr(self.host, "_append_live_log"):
                self.host._append_live_log("WARN", f"transient sqlite budget status error: {exc}")
            return None

    def pause(self, help_action) -> bool:
        rid, until = help_action
        effective_until = min(float(until), float(self.host.deadline))
        self.host.phase = "waiting_for_help"
        self.persist(blocking_help={"id": rid, "expires": float(until)})
        replied = False
        while time.time() < effective_until and not self._is_stop_requested():
            if (self.host.help / f"{rid}.reply.json").is_file():
                replied = True
                break
            if not self.tunnel_up():
                self.host.phase = "research"
                return False
            self._safe_heartbeat()
            sleep_for = min(1.0, max(0.0, effective_until - time.time()))
            if sleep_for > 0:
                time.sleep(sleep_for)
        if replied or time.time() >= float(until):
            self.persist(blocking_help=None)
            self.host.phase = "research"
            return True
        self.host.phase = "research"
        return False

    def _wait_quota_pause(self, pause_until: float) -> bool:
        effective_until = min(float(pause_until), float(self.host.deadline))
        self.host.phase = "waiting_for_quota"
        self.persist(quota_pause_until=float(pause_until))
        while time.time() < effective_until and not self._is_stop_requested():
            if not self.tunnel_up():
                self.host.phase = "research"
                return False
            self._safe_heartbeat()
            sleep_for = min(5.0, max(0.0, effective_until - time.time()))
            if sleep_for > 0:
                time.sleep(sleep_for)
        if time.time() >= float(pause_until):
            self.persist(quota_pause_until=None)
            self.host.phase = "research"
            return True
        self.host.phase = "research"
        return False

    def _wait_pi_turn_flush_before_platform_wait(self) -> None:
        grace = float(getattr(self, "_platform_wait_stop_grace_sec", 2.0))
        if grace <= 0 or self.proc is None:
            return
        deadline = min(time.time() + grace, float(self.host.deadline))
        while time.time() < deadline and not self._is_stop_requested():
            if self.proc.poll() is not None:
                return
            step = min(0.1, max(0.0, deadline - time.time()))
            if step <= 0:
                break
            if self.stop_event is not None:
                if self.stop_event.wait(step):
                    return
            else:
                time.sleep(step)

    def _lock_platform_wait_session_file(self, wait_spec: dict) -> dict:
        locked_spec = dict(wait_spec)
        if not locked_spec.get("session_file"):
            locked_spec["session_file"] = self._find_session_file()
        self.host.active_platform_wait = dict(locked_spec)
        self.persist(platform_wait=dict(locked_spec))
        return locked_spec

    def _platform_wait_settled(self, wait_spec: dict) -> tuple[bool, str | None]:
        targets = wait_spec.get("targets") or ()
        if not targets:
            return True, "no_targets"
        sub = getattr(self.host, "submit", None)
        sub_status = sub.status() if sub is not None and hasattr(sub, "status") else {}
        jobs = sub_status.get("jobs", []) if isinstance(sub_status, dict) else []
        terminal_phases: list[str] = []
        for target in targets:
            t_jid = str(target.get("job_id") or "")
            t_pjid = str(target.get("platform_job_id") or "")
            t_ref = str(target.get("ref") or "")
            matched = None
            for row in jobs:
                if not isinstance(row, dict):
                    continue
                if t_jid and str(row.get("id") or "") == t_jid:
                    matched = row
                    break
                if t_pjid and str(row.get("platform_job_id") or "") == t_pjid:
                    matched = row
                    break
                if t_ref and row.get("ref") is not None and str(row.get("ref")) == t_ref:
                    matched = row
                    break
            if matched is not None and is_platform_job_terminal(matched):
                phase = str(matched.get("stage") or matched.get("phase") or "terminal")
                terminal_phases.append(phase)
        mode = str(wait_spec.get("mode") or "any").lower()
        if mode == "all":
            if len(terminal_phases) >= len(targets):
                return True, ",".join(terminal_phases)
            return False, None
        if terminal_phases:
            return True, terminal_phases[0]
        return False, None

    @staticmethod
    def _platform_wait_wakeup_prompt(wake_reason: str) -> str:
        if wake_reason == "platform_settled":
            return "平台等待结束，状态：目标提交已达终态，详见 inbox 与 rsi status。"
        return "平台等待结束，状态：等待超时（目标提交仍在途），详见 inbox 与 rsi status。"

    def _read_delivered_note_ids(self) -> set[str] | None:
        if not self.scratch:
            return None
        delivered_path = Path(self.scratch) / "pi" / "delivered-notes.json"
        if not getattr(self.docker, "ssh", None):
            if not delivered_path.is_file():
                return set()
            try:
                doc = json.loads(delivered_path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                return set()
            ids = doc.get("delivered_ids") if isinstance(doc, dict) else None
            return {str(x) for x in ids if isinstance(x, str)} if isinstance(ids, list) else set()
        quoted = shlex.quote(str(delivered_path))
        try:
            res = self.docker.read(("sh", "-c", f"if [ -f {quoted} ]; then cat {quoted}; else printf '__MISSING__'; fi"))
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0:
            return None
        raw = (res.stdout or "").strip()
        if not raw or raw == "__MISSING__":
            return set()
        try:
            doc = json.loads(raw)
        except ValueError:
            return set()
        ids = doc.get("delivered_ids") if isinstance(doc, dict) else None
        return {str(x) for x in ids if isinstance(x, str)} if isinstance(ids, list) else set()

    def _write_delivered_note_ids(self, ids: set[str]) -> bool:
        if not self.scratch:
            return False
        pi_dir = Path(self.scratch) / "pi"
        delivered_path = pi_dir / "delivered-notes.json"
        payload = json.dumps(
            {"delivered_ids": sorted(ids), "updated_at": round(time.time(), 3)},
            indent=2,
            ensure_ascii=False,
        ) + "\n"
        if not getattr(self.docker, "ssh", None):
            try:
                pi_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=pi_dir, prefix=".delivered-notes-", delete=False
                ) as fh:
                    tmp = Path(fh.name)
                    try:
                        fh.write(payload)
                        fh.flush()
                        fh.close()
                        tmp.chmod(0o644)
                        tmp.replace(delivered_path)
                    finally:
                        tmp.unlink(missing_ok=True)
                return True
            except OSError:
                return False
        b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
        tmp_remote = pi_dir / f".delivered-notes.{uuid4().hex[:8]}.tmp"
        cmd = (
            f"mkdir -p {shlex.quote(str(pi_dir))} && "
            f"printf '%s' {shlex.quote(b64)} | base64 -d > {shlex.quote(str(tmp_remote))} && "
            f"chmod 644 {shlex.quote(str(tmp_remote))} && "
            f"mv {shlex.quote(str(tmp_remote))} {shlex.quote(str(delivered_path))}"
        )
        try:
            res = self.docker.read(("sh", "-c", cmd))
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def _build_platform_wait_wakeup_prompt(self, wake_reason: str) -> str:
        """Build one positional wakeup prompt and pre-mark pending inbox notes delivered to avoid Pi session_start collision."""
        base = (
            "平台等待结束，状态：目标提交已达终态。"
            if wake_reason == "platform_settled"
            else "平台等待结束，状态：等待超时（目标提交仍在途）。"
        )
        notes_jsonl = Path(self.host.run) / "inbox" / "notes.jsonl"
        notes = _read_notes_unlocked(notes_jsonl)
        if not notes:
            return self._platform_wait_wakeup_prompt(wake_reason)
        delivered = self._read_delivered_note_ids()
        if delivered is None:
            return self._platform_wait_wakeup_prompt(wake_reason)
        undelivered = [
            row for row in notes
            if isinstance(row.get("note_id"), str) and row["note_id"] and row["note_id"] not in delivered
        ]
        if not undelivered:
            return self._platform_wait_wakeup_prompt(wake_reason)
        merged = set(delivered) | {str(row["note_id"]) for row in undelivered}
        if not self._write_delivered_note_ids(merged):
            return self._platform_wait_wakeup_prompt(wake_reason)
        lines = [base, "等待期间新增 inbox 客观回执："]
        for row in undelivered:
            nid = str(row["note_id"])
            sender = sanitize_line(str(row.get("sender") or "owner"), max_len=32)
            text = sanitize_line(str(row.get("text") or ""), max_len=240)
            lines.append(f"- [{nid} ({sender})] {text}")
        lines.append("详见 `rsi inbox` 与 `rsi status`。")
        return "\n".join(lines)

    def _wait_platform_pause(self, wait_spec: dict) -> tuple[bool, str]:
        spec = dict(wait_spec)
        effective_until = min(float(spec["until"]), float(self.host.deadline))
        self.host.phase = "waiting_for_platform"
        self.host.active_platform_wait = dict(spec)
        self.persist(platform_wait=dict(spec))
        self._safe_heartbeat()
        self._poll_progress(force_summary=True)
        poll_interval = max(0.01, float(getattr(self, "_platform_wait_poll_interval", 5.0)))
        wake_reason: str | None = None
        while not self._is_stop_requested():
            settled, _detail = self._platform_wait_settled(spec)
            if settled:
                wake_reason = "platform_settled"
                break
            now = time.time()
            if now >= effective_until:
                if now >= float(self.host.deadline):
                    self.host.active_platform_wait = None
                    self.persist(platform_wait=None)
                    self.host.phase = "research"
                    self._safe_heartbeat()
                    self._poll_progress(force_summary=True)
                    return False, "research_deadline"
                wake_reason = "timeout"
                break
            if not self.tunnel_up():
                self.host.phase = "research"
                return False, "control_tunnel_lost"
            self._safe_heartbeat()
            self._poll_progress()
            sleep_for = min(poll_interval, max(0.0, effective_until - time.time()))
            if sleep_for > 0:
                if self.stop_event is not None:
                    if self.stop_event.wait(sleep_for):
                        break
                else:
                    time.sleep(sleep_for)
        if self._is_stop_requested():
            self.host.active_platform_wait = None
            self.persist(platform_wait=None)
            self.host.phase = "research"
            self._safe_heartbeat()
            self._poll_progress(force_summary=True)
            return False, "owner_stop_requested"
        final_reason = wake_reason or "timeout"
        self.host.active_platform_wait = None
        self.persist(platform_wait=None)
        self.host.phase = "research"
        self._safe_heartbeat()
        self._poll_progress(force_summary=True)
        if hasattr(self.host, "_append_live_log"):
            self.host._append_live_log(
                "PLATFORM_WAIT_DONE",
                f"wait_id={spec.get('wait_id')} reason={final_reason} session={spec.get('session_file')}",
            )
        return True, final_reason

    @staticmethod
    def _check_native_message_end(raw: bytes) -> bool | None:
        if b"message_end" not in raw:
            return None
        try:
            event = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        if not isinstance(event, dict) or event.get("type") != "message_end":
            return None
        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            return None
        return message.get("stopReason") in {"stop", "end_turn"}

    def native_finished(self, rc):
        if rc:
            return False
        # Pi 1.8.0 JSON mode can exit 0 after an assistant stream error, and a
        # trailing agent_end line can exceed 2 MiB; scan backwards in chunks to
        # self.log_offset and fast-skip lines without "message_end".
        log_path = self.host.private / "pi.log"
        if not log_path.is_file():
            return False
        floor = max(0, int(getattr(self, "log_offset", 0) or 0))
        chunk_size = _NATIVE_FINISHED_CHUNK_BYTES
        with log_path.open("rb") as stream:
            stream.seek(0, 2)
            pos = stream.tell()
            if pos <= floor:
                return False
            at_line_start = True
            if floor > 0:
                stream.seek(floor - 1)
                at_line_start = stream.read(1) == b"\n"
            pending_parts: list[bytes] = []
            while pos > floor:
                read_start = max(floor, pos - chunk_size)
                stream.seek(read_start)
                data = stream.read(pos - read_start)
                pos = read_start
                if not data:
                    break
                parts = data.split(b"\n")
                if len(parts) == 1:
                    pending_parts.append(parts[0])
                    continue
                if pending_parts:
                    pending_parts.append(parts[-1])
                    completed = b"".join(reversed(pending_parts))
                    pending_parts.clear()
                else:
                    completed = parts[-1]
                verdict = self._check_native_message_end(completed)
                if verdict is not None:
                    return verdict
                for raw in reversed(parts[1:-1]):
                    verdict = self._check_native_message_end(raw)
                    if verdict is not None:
                        return verdict
                if parts[0]:
                    pending_parts.append(parts[0])
            if pending_parts and at_line_start:
                verdict = self._check_native_message_end(b"".join(reversed(pending_parts)))
                if verdict is not None:
                    return verdict
        return False

    def watch(self):
        heartbeat = 0
        while time.time() < self.host.deadline:
            if self._stop_requested:
                return "owner_stop_requested", {}
            now = time.time()
            if not self.tunnel_up():
                return "control_tunnel_lost", {"detail": "tunnel_process_down"}
            terminal = self._safe_budget_terminal()
            if terminal:
                return terminal, {}
            quota = self.host.subscription.quota() if self.host.subscription else {}
            if quota.get("low") and quota["policy"] == "pause":
                return "subscription_pause", {"quota": quota["pause_until"]}
            actions = self.host.action()
            if actions:
                return "reattach", actions
            rc = self.proc.poll()
            if rc is not None:
                if rc == 255 and getattr(self.docker, "ssh", None):
                    if not self.tunnel_up():
                        return "control_tunnel_lost", {"detail": "remote_attach_ssh_255", "trigger": "attach_ssh_255"}
                    rem = self._remaining_budget()
                    if rem <= 0:
                        return ("owner_stop_requested" if self._is_stop_requested() else "research_deadline"), {}
                    healthy, detail = self._remote_sockets_healthy(timeout=min(10.0, rem))
                    if self._is_stop_requested():
                        return "owner_stop_requested", {}
                    if time.time() >= self.host.deadline:
                        return "research_deadline", {}
                    if not healthy:
                        return "control_tunnel_lost", {"detail": detail, "trigger": "attach_ssh_255"}
                return ("native_finished" if self.native_finished(rc) else "native_crashed"), {}
            if now >= heartbeat:
                if getattr(self.docker, "ssh", None):
                    rem = self._remaining_budget()
                    if rem <= 0:
                        return ("owner_stop_requested" if self._is_stop_requested() else "research_deadline"), {}
                    healthy, detail = self._remote_sockets_healthy(timeout=rem)
                    if self._is_stop_requested():
                        return "owner_stop_requested", {}
                    if time.time() >= self.host.deadline:
                        return "research_deadline", {}
                    if not healthy:
                        return "control_tunnel_lost", {"detail": detail}
                self._check_extra_restore_receipt()
                if self.lease and self.host.activity != "cpu":
                    try:
                        if hasattr(self.docker, "lease_gpu_stats"):
                            stats = self.docker.lease_gpu_stats(self.lease)
                        else:
                            stats = self.docker.gpu_stats(self.lease["gpu_uuid"], gpu_index=self.lease.get("gpu_index"))
                        self.last_gpu_stats = stats
                        busy = stats["util_pct"] > 0 if stats is not None else self.docker.gpu_busy(self.lease["gpu_uuid"])
                        self.idle = None if busy else self.idle or now
                        if self.idle and now - self.idle >= 120:
                            self.host.degrade("leased_gpu_idle")
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                        self.host.degrade("gpu_telemetry_unavailable")
                else:
                    self.idle = None
                    self.last_gpu_stats = None
                self._safe_heartbeat()
                self._poll_progress()
                heartbeat = now + 5
            if self._is_stop_requested():
                return "owner_stop_requested", {}
            time.sleep(.5)
        self._poll_progress()
        return ("owner_stop_requested" if self._is_stop_requested() else "research_deadline"), {}

    def _is_stop_requested(self) -> bool:
        if self._stop_requested:
            return True
        ev = getattr(self, "stop_event", None)
        if ev is not None and ev.is_set():
            self._stop_requested = True
            return True
        return False

    def run(self, t0):
        prev_sigterm = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread():
            def _handle_sigterm(signum, _frame):
                self._stop_requested = True
                self._stop_signal = signum
                ev = getattr(self, "stop_event", None)
                if ev is not None:
                    ev.set()

            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
            installed_sigterm = True
        try:
            return self._run_body(t0)
        finally:
            if installed_sigterm:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, prev_sigterm)

    def _handle_tunnel_lost(self, detail: str, *, trigger: str) -> tuple[bool, str, str | None]:
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            return False, stop_reason, None
        if self.rebuild_sockets is None:
            return False, "control_tunnel_lost", None
        try:
            self._rebuild_remote_sockets(trigger=trigger, detail=detail)
        except _LoopAbort as abort:
            return False, abort.reason, None
        except _TunnelRecoveryStopped as tunnel_err:
            err_detail = tunnel_err.detail
            self.host.last_error = err_detail
            with suppress(OSError, ValueError):
                self.persist(research_stop_detail=err_detail, last_error=err_detail)
            if hasattr(self.host, "_append_live_log"):
                self.host._append_live_log("ERROR", f"{tunnel_err.reason}: {err_detail}")
            return False, tunnel_err.reason, err_detail
        stop_reason = self._check_stop_or_deadline()
        if stop_reason:
            return False, stop_reason, None
        return True, "control_tunnel_lost", None

    def _run_body(self, t0):
        self.recover()
        if not self.scratch:
            self.scratch = self.docker.stage_scratch(self.host.run.name)
            self.persist(scratch=str(self.scratch))
        request = (
            "cpu"
            if self._is_cpu_dynamic_borrow()
            else self.state.get("gpu_request", "initial" if self.args.gpu else "cpu")
        )
        resume = bool(self._find_session_file())
        crashes = self.state.get("crashes", 0)
        consecutive_empty_exits = int(self.state.get("consecutive_empty_exits", 0))
        resumes = int(self.state.get("session_resumes", 0))
        next_prompt = None
        forced_session_file = None
        reason = "owner_stop_requested" if self._is_stop_requested() else "research_deadline"
        stop_detail = None
        self.host.phase = "research"
        self._update_reproduce_shell()
        try:
            if self._is_stop_requested():
                reason = "owner_stop_requested"
            with (self.host.private / "pi.log").open("ab") as log:
                while time.time() < self.host.deadline and not self._is_stop_requested():
                    if not self.tunnel_up():
                        recovered, reason, stop_detail = self._handle_tunnel_lost(
                            "tunnel_process_down", trigger="pre_start"
                        )
                        if not recovered:
                            break
                    stop_check = self._check_stop_or_deadline()
                    if stop_check:
                        reason = stop_check
                        break
                    # Preserve Host-queued help/gpu/platform_wait actions across tunnel drops before starting any new box.
                    queued_actions = self.host.action()
                    if queued_actions:
                        if queued_actions.get("help"):
                            rid, until = queued_actions["help"]
                            self.persist(blocking_help={"id": rid, "expires": float(until)})
                        if queued_actions.get("platform_wait"):
                            self._lock_platform_wait_session_file(dict(queued_actions["platform_wait"]))
                        if "gpu" in queued_actions:
                            request = "cpu" if self._is_cpu_dynamic_borrow() else queued_actions.get("gpu", request)
                            self.persist(gpu_request=request)
                    if pending := self.state.get("blocking_help"):
                        rid, until = pending["id"], float(pending["expires"])
                        if (self.host.help / f"{rid}.reply.json").is_file() or time.time() >= until:
                            self.persist(blocking_help=None)
                        else:
                            resolved = self.pause((rid, until))
                            if not resolved:
                                stop_check = self._check_stop_or_deadline()
                                if stop_check:
                                    reason = stop_check
                                    break
                                continue
                    if pending_pw := self.state.get("platform_wait"):
                        pw_spec = dict(pending_pw)
                        done, pw_reason = self._wait_platform_pause(pw_spec)
                        if done:
                            forced_session_file = pw_spec.get("session_file")
                            next_prompt = self._build_platform_wait_wakeup_prompt(pw_reason)
                            resume = bool(forced_session_file or self._find_session_file())
                        else:
                            if pw_reason in ("owner_stop_requested", "research_deadline"):
                                reason = pw_reason
                                break
                            stop_check = self._check_stop_or_deadline()
                            if stop_check:
                                reason = stop_check
                                break
                            continue
                    quota_until = self.state.get("quota_pause_until")
                    if quota_until is None and self.host.subscription:
                        quota_now = self.host.subscription.quota()
                        if quota_now.get("low") and quota_now.get("policy") == "pause":
                            quota_until = float(quota_now["pause_until"])
                    if quota_until is not None:
                        quota_until_f = float(quota_until)
                        if time.time() >= quota_until_f:
                            self.persist(quota_pause_until=None)
                        else:
                            done = self._wait_quota_pause(quota_until_f)
                            if not done:
                                stop_check = self._check_stop_or_deadline()
                                if stop_check:
                                    reason = stop_check
                                    break
                                continue
                    stop_check = self._check_stop_or_deadline()
                    if stop_check:
                        reason = stop_check
                        break
                    session_file = forced_session_file if forced_session_file else (self._find_session_file() if resume else None)
                    try:
                        self.start(request, resume, log, session_file=session_file, prompt=next_prompt)
                    except _CreateTunnelLost as create_tunnel_err:
                        reason = "control_tunnel_lost"
                        actions = {"detail": create_tunnel_err.detail, "trigger": "docker_create"}
                    except _LoopAbort as abort:
                        reason = abort.reason
                        break
                    except _TunnelRecoveryStopped as tunnel_err:
                        reason = tunnel_err.reason
                        stop_detail = tunnel_err.detail
                        self.host.last_error = stop_detail
                        with suppress(OSError, ValueError):
                            self.persist(research_stop_detail=stop_detail, last_error=stop_detail)
                        if hasattr(self.host, "_append_live_log"):
                            self.host._append_live_log("ERROR", f"{reason}: {stop_detail}")
                        break
                    else:
                        next_prompt = None
                        forced_session_file = None
                        reason, actions = self.watch()
                    if self._is_stop_requested():
                        reason = "owner_stop_requested"
                    if reason == "reattach":
                        if actions.get("help"):
                            rid, until = actions["help"]
                            self.persist(blocking_help={"id": rid, "expires": float(until)})
                        if "gpu" in actions:
                            request = "cpu" if self._is_cpu_dynamic_borrow() else actions.get("gpu", request)
                            self.persist(gpu_request=request)
                        if actions.get("platform_wait"):
                            self._wait_pi_turn_flush_before_platform_wait()
                            actions["platform_wait"] = self._lock_platform_wait_session_file(dict(actions["platform_wait"]))
                    elif reason == "subscription_pause" and actions.get("quota") is not None:
                        self.persist(quota_pause_until=float(actions["quota"]))
                    if not self.stop(reason):
                        recovery_detail: str | None = None
                        recovery_trigger: str | None = None
                        if not self._is_stop_requested():
                            if reason == "control_tunnel_lost":
                                recovery_detail = str(actions.get("detail") or "tunnel_process_down")
                                recovery_trigger = str(actions.get("trigger") or "control_tunnel_lost")
                            elif (
                                reason in ("native_crashed", "reattach", "subscription_pause")
                                and getattr(self.docker, "ssh", None)
                                and self.rebuild_sockets is not None
                            ):
                                if not self.tunnel_up():
                                    reason = "control_tunnel_lost"
                                    recovery_detail = "tunnel_process_down"
                                    recovery_trigger = "stop_unverified"
                                else:
                                    stop_check = self._check_stop_or_deadline()
                                    if stop_check:
                                        reason = stop_check
                                        break
                                    healthy, probe_detail = self._remote_sockets_healthy(timeout=self._remaining_budget())
                                    stop_check = self._check_stop_or_deadline()
                                    if stop_check:
                                        reason = stop_check
                                        break
                                    if not healthy:
                                        reason = "control_tunnel_lost"
                                        recovery_detail = probe_detail
                                        recovery_trigger = "stop_unverified"
                        if recovery_detail is not None and recovery_trigger is not None:
                            detail = recovery_detail
                            trigger = recovery_trigger
                            stopped_after_recovery = False
                            while not self._is_stop_requested():
                                recovered, reason, stop_detail = self._handle_tunnel_lost(detail, trigger=trigger)
                                if not recovered:
                                    break
                                if self.stop(reason):
                                    stopped_after_recovery = True
                                    break
                                stop_check = self._check_stop_or_deadline()
                                if stop_check:
                                    reason = stop_check
                                    break
                                if not self.tunnel_up():
                                    detail = "tunnel_process_down"
                                else:
                                    healthy, probe_detail = self._remote_sockets_healthy(timeout=self._remaining_budget())
                                    stop_check = self._check_stop_or_deadline()
                                    if stop_check:
                                        reason = stop_check
                                        break
                                    if healthy:
                                        break
                                    detail = probe_detail
                                trigger = "stop_unverified"
                            if not stopped_after_recovery:
                                break
                            if self.host.last_error in ("docker_stop_unverified", "docker_remove_unverified"):
                                self.host.last_error = None
                                with suppress(OSError, ValueError):
                                    self.persist(last_error=None)
                            if self._is_stop_requested():
                                reason = "owner_stop_requested"
                                break
                            resume = bool(forced_session_file or self._find_session_file()) or (next_prompt is not None)
                            continue
                        break
                    if reason == "owner_stop_requested" or self._is_stop_requested():
                        reason = "owner_stop_requested"
                        break
                    if reason == "reattach":
                        if actions.get("help"):
                            resolved = self.pause(actions["help"])
                            if not resolved:
                                request = "cpu" if self._is_cpu_dynamic_borrow() else actions.get("gpu", request)
                                self.persist(gpu_request=request)
                                stop_check = self._check_stop_or_deadline()
                                if stop_check:
                                    reason = stop_check
                                    break
                                continue
                        if actions.get("platform_wait"):
                            pw_spec = dict(actions["platform_wait"])
                            done, pw_reason = self._wait_platform_pause(pw_spec)
                            if done:
                                forced_session_file = pw_spec.get("session_file")
                                next_prompt = self._build_platform_wait_wakeup_prompt(pw_reason)
                            else:
                                request = "cpu" if self._is_cpu_dynamic_borrow() else actions.get("gpu", request)
                                self.persist(gpu_request=request)
                                if pw_reason in ("owner_stop_requested", "research_deadline"):
                                    reason = pw_reason
                                    break
                                stop_check = self._check_stop_or_deadline()
                                if stop_check:
                                    reason = stop_check
                                    break
                                continue
                        if self._is_stop_requested():
                            reason = "owner_stop_requested"
                            break
                        request = "cpu" if self._is_cpu_dynamic_borrow() else actions.get("gpu", request)
                        self.persist(gpu_request=request)
                    elif reason == "subscription_pause":
                        done = self._wait_quota_pause(float(actions["quota"]))
                        if not done:
                            stop_check = self._check_stop_or_deadline()
                            if stop_check:
                                reason = stop_check
                                break
                            continue
                    elif reason == "native_finished":
                        self._poll_progress()
                        if getattr(self.host, "finish_requested", False):
                            reason = "agent_finished"
                            break
                        remaining_sec = self.host.deadline - time.time()
                        budget_terminal = self.host.budget.status()["terminal"] if self.host.budget else None
                        tunnel_unrecoverable = (
                            not self.tunnel_up()
                            and (self.rebuild_sockets is None or self._tunnel_rebuilds >= self._tunnel_rebuild_limit)
                        )
                        if budget_terminal or tunnel_unrecoverable or remaining_sec <= 120:
                            if budget_terminal:
                                reason = budget_terminal
                            elif tunnel_unrecoverable:
                                reason = "control_tunnel_lost"
                            break
                        tool_calls = self._last_turn_tool_calls()
                        if tool_calls == 0:
                            consecutive_empty_exits += 1
                        else:
                            consecutive_empty_exits = 0
                        self.persist(consecutive_empty_exits=consecutive_empty_exits)
                        if consecutive_empty_exits >= 3:
                            reason = "repeated_idle_exit"
                            if getattr(self.host, "finish_denied_count", 0) > 0:
                                self.persist(denied_then_idle_exit=True)
                            if hasattr(self.host, "degrade"):
                                self.host.degrade("repeated_idle_exit")
                            break
                        resumes += 1
                        self.persist(session_resumes=resumes)
                        next_prompt = self._continuation_prompt(remaining_sec)
                        resumed_target = self._find_session_file() or self.state.get("session_id")
                        if hasattr(self.host, "_append_live_log"):
                            self.host._append_live_log(
                                "SESSION_RESUME",
                                f"count={resumes} remaining={max(1, int(round(remaining_sec / 60.0)))}m "
                                f"empty_exits={consecutive_empty_exits} last_turn_tools={tool_calls} "
                                f"session={resumed_target}",
                            )
                    elif reason == "native_crashed":
                        if crashes < self.args.crash_limit:
                            crashes += 1
                            self.persist(crashes=crashes)
                        elif getattr(self.docker, "ssh", None):
                            stop_check = self._check_stop_or_deadline()
                            if stop_check:
                                reason = stop_check
                                break
                            healthy, detail = self._remote_sockets_healthy(timeout=self._remaining_budget())
                            stop_check = self._check_stop_or_deadline()
                            if stop_check:
                                reason = stop_check
                                break
                            if healthy:
                                break
                            recovered, reason, stop_detail = self._handle_tunnel_lost(
                                detail, trigger="native_crashed"
                            )
                            if not recovered:
                                break
                        else:
                            break
                    elif reason == "control_tunnel_lost":
                        detail = str(actions.get("detail") or "tunnel_process_down")
                        trigger = str(actions.get("trigger") or "control_tunnel_lost")
                        recovered, reason, stop_detail = self._handle_tunnel_lost(detail, trigger=trigger)
                        if not recovered:
                            break
                    else:
                        break
                    resume = bool(forced_session_file or self._find_session_file()) or (next_prompt is not None)
                if self._stop_requested:
                    reason = "owner_stop_requested"
                elif time.time() >= self.host.deadline and reason in (
                    "reattach",
                    "subscription_pause",
                    "native_crashed",
                    "control_tunnel_lost",
                ):
                    reason = "research_deadline"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            reason = "box_start_or_watch_" + type(error).__name__
            stop_detail = _format_error_detail(error, private_roots=self._private_roots())
            self.host.last_error = stop_detail
            with suppress(OSError, ValueError):
                self.persist(research_stop_detail=stop_detail, last_error=stop_detail)
            if hasattr(self.host, "_append_live_log"):
                self.host._append_live_log("ERROR", f"{reason}: {stop_detail}")
        finally:
            if self.host.container or self.name:
                self.stop(reason, before_remove=lambda: self._archive_trajectory(reason))
            else:
                self._archive_trajectory(reason)
        if self.name:
            if getattr(self.host, "gpu_runner", None) is not None and hasattr(self.host.gpu_runner, "close"):
                with suppress(Exception):
                    self.host.gpu_runner.close()
            if getattr(self.host, "dr", None) is not None and hasattr(self.host.dr, "close"):
                with suppress(Exception):
                    self.host.dr.close()
            cleanup_error = self.host.last_error
            self.host.phase = "fault"
            with suppress(OSError, ValueError):
                self.persist(
                    phase="fault",
                    research_stop=reason,
                    research_stop_detail=stop_detail,
                    cleanup_error=cleanup_error,
                    last_error=cleanup_error,
                )
            self.host.heartbeat()
            self._archive_trajectory(reason)
            raise RuntimeError("container stop is unverified")
        if reason in ("research_deadline", "native_finished", "agent_finished", "repeated_idle_exit", "owner_stop_requested"):
            # Stop accepting new evaluations and let already admitted in-flight evaluations finish
            # cleanly inside the seal_buffer window (up to submission_end - 30s) without holding GPU.
            if hasattr(self.host.evals, "stop_intake"):
                self.host.evals.stop_intake()
            drain_until = getattr(self.host.evals, "drain_deadline", None)
            if drain_until is None:
                if self.host.submission_end is not None:
                    drain_until = max(self.host.deadline, float(self.host.submission_end) - 30.0)
                else:
                    drain_until = self.host.deadline
            if reason == "owner_stop_requested":
                drain_until = min(drain_until, time.time() + 120.0)
            while time.time() < drain_until and self.host.evals.events:
                self.host.heartbeat()
                self._poll_progress()
                time.sleep(.5)
        self.host.evals.close()
        if getattr(self.host, "gpu_runner", None) is not None and hasattr(self.host.gpu_runner, "close"):
            with suppress(Exception):
                self.host.gpu_runner.close()
        if getattr(self.host, "dr", None) is not None and hasattr(self.host.dr, "close"):
            with suppress(Exception):
                self.host.dr.close()
        self.host.last_error = (
            None
            if reason in ("native_finished", "agent_finished", "research_deadline", "repeated_idle_exit", "owner_stop_requested")
            else (stop_detail or reason)
        )
        final_slots = getattr(self.args, "final_slots", 2 if self.task == "kaggle" else 1)
        result = select(self.host, t0, self.task, top_k=final_slots)
        self.host.phase = "sealed"
        self.persist(
            phase="sealed",
            writer_exited_at=None,
            research_stop=reason,
            research_stop_detail=stop_detail,
            last_error=self.host.last_error,
        )
        self.host.heartbeat()
        self._archive_trajectory(reason)
        self._update_reproduce_shell(best_candidate=self.host.status().get("dev_champion"))
        return result
