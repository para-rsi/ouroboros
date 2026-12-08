"""Watch one persistent Pi session and seal from Host-owned receipts."""

from contextlib import suppress
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import shlex
import signal
import sqlite3
import subprocess
import threading
import time
from uuid import uuid4

from . import __version__
from ._host import read_object, write_object

from .env_freeze import freeze_in_container, write_reproduce_shell
from .executor import pi_extensions_sha256
from .progress import ProgressTracker, delivery_passed, sanitize_line
from .trajectory import assemble_trajectory

DEFAULT_TUNNEL_REBUILD_LIMIT = 3
_DEFAULT_REMOTE_SOCKETS = ("host.sock", "model.sock")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _format_error_detail(error: BaseException, *, max_len: int = 500) -> str:
    raw = _CTRL_RE.sub(" ", _ANSI_RE.sub(" ", str(error)))
    msg = sanitize_line(raw, max_len=max_len)
    prefix = type(error).__name__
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


def select(host, t0, task, *, top_k=1):
    rows = [row for row in host.evals.rows() if row["state"] == "scored" and delivery_passed(row.get("delivery"))]
    public = host.public_scores()
    max_slots = max(1, int(top_k))
    t0_raw = t0.get("dev_score") if isinstance(t0, dict) else None
    t0_dev_score = float(t0_raw) if (type(t0_raw) in (int, float) and isfinite(t0_raw)) else None

    def ranked(row):
        lb = public.get(row["id"], {}).get("public_lb_verified")
        return (bool(lb), host.direction * lb["score"] if lb else 0, host.direction * row["dev_score"])

    if t0_dev_score is not None:
        eligible = [
            row for row in rows
            if type(row.get("dev_score")) in (int, float)
            and isfinite(row["dev_score"])
            and host.direction * float(row["dev_score"]) > host.direction * t0_dev_score
        ]
    else:
        eligible = rows

    deduplicated = []
    artifact_sha256s = {}
    if eligible:
        ordered = sorted(eligible, key=ranked, reverse=True)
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
        if len(chosen) < max_slots and t0_dev_score is not None and isinstance(t0, dict) and t0.get("id") and t0.get("identity"):
            t0_sha = _candidate_artifact_sha256(host, t0)
            if not (t0_sha and t0_sha in seen_shas):
                chosen.append((t0, t0_sha))
                if t0_sha:
                    artifact_sha256s[t0["id"]] = t0_sha
        selected = chosen[0][0]
        reason = "highest_verified_public_lb" if ranked(selected)[0] else "best_delivery_checked_development"
        refs = [row["id"] for row, _ in chosen]
        seats = {row["id"]: row["identity"] for row, _ in chosen}
        beats_t0 = True
    else:
        selected = t0
        reason = (
            "t0_fallback_no_candidate_beat_t0"
            if (rows and t0_dev_score is not None)
            else "t0_fallback_no_candidate_passed_delivery"
        )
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
        "reason": reason,
        "dev_score": selected.get("dev_score"),
        "t0_dev_score": t0_dev_score,
        "beats_t0": beats_t0,
        "is_t0_fallback": selected is t0,
        "proxy_score": selected.get("proxy_score"),
        "delivery": selected.get("delivery"),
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
                assets={t: Path(r["path"]) for t, r in self.host.assets.mounts().items()} if hasattr(self.host, "assets") else {},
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
            else "none"
        )
        scored = int((status.get("eval_queue") or {}).get("scored", 0))
        if getattr(self.host, "early_finish", "allow") == "deny":
            return (
                f"Status update: {mins}m remaining before the research deadline "
                f"(best dev: {best}; scored evals: {scored}). "
                f"early_finish=deny is active for this run (remaining {mins} min). "
                "Continue from /work/NOTES.md and /work/FALSIFIED.md."
            )
        return (
            f"Status update: {mins}m remaining before the research deadline "
            f"(best dev: {best}; scored evals: {scored}). "
            "Continue from /work/NOTES.md and /work/FALSIFIED.md, "
            "or run `rsi finish --reason '...'` to stop early."
        )

    def _is_cpu_dynamic_borrow(self) -> bool:
        return (
            getattr(self.args, "gpu_borrow_mode", None) == "cpu_dynamic_borrow"
            or getattr(self.host, "gpu_borrow_mode", None) == "cpu_dynamic_borrow"
        )

    def _expected_remote_sockets(self) -> tuple[str, ...]:
        names = getattr(self.tunnel_up, "socket_names", None)
        if names is not None:
            return tuple(str(name) for name in names if name)
        return _DEFAULT_REMOTE_SOCKETS

    def _remote_sockets_healthy(self) -> tuple[bool, str]:
        if not self.tunnel_up():
            return False, "tunnel_process_down"
        if not getattr(self.docker, "ssh", None):
            return True, "local"
        if not self.sockets:
            return False, "missing_socket_dir"
        sock_dir = Path(self.sockets)
        checks = [f"test -d {shlex.quote(str(sock_dir))}"]
        for name in self._expected_remote_sockets():
            checks.append(f"test -S {shlex.quote(str(sock_dir / name))}")
        probe = " && ".join(checks)
        try:
            res = self.docker.read(("sh", "-c", probe), timeout=8)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"remote_probe_error:{type(exc).__name__}"
        if res.returncode != 0:
            return False, f"remote_sockets_missing:{sock_dir}"
        return True, "ok"

    def _rebuild_remote_sockets(self, *, trigger: str, detail: str) -> Path:
        if self.rebuild_sockets is None:
            raise RuntimeError(f"remote control sockets unhealthy ({detail}) and tunnel rebuild is unavailable")
        if self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
            raise RuntimeError(
                f"remote control sockets unhealthy ({detail}); "
                f"tunnel rebuild limit ({self._tunnel_rebuild_limit}) reached"
            )
        old_sockets = str(self.sockets) if self.sockets is not None else "none"
        attempt = self._tunnel_rebuilds + 1
        self._tunnel_rebuilds = attempt
        self.persist(tunnel_rebuilds=attempt)
        new_sockets = self.rebuild_sockets()
        if not new_sockets:
            raise RuntimeError("tunnel rebuild returned an empty socket directory")
        self.sockets = Path(new_sockets)
        if not self.tunnel_up():
            raise RuntimeError("rebuilt control tunnel is not alive")
        if hasattr(self.host, "_append_live_log"):
            self.host._append_live_log(
                "TUNNEL_REBUILD",
                f"trigger={trigger} reason={detail} attempt={attempt}/{self._tunnel_rebuild_limit} "
                f"old={old_sockets} new={self.sockets}",
            )
        return self.sockets

    def _ensure_remote_sockets(self, *, trigger: str = "pre_start") -> None:
        if not getattr(self.docker, "ssh", None):
            return
        healthy, detail = self._remote_sockets_healthy()
        if healthy:
            return
        self._rebuild_remote_sockets(trigger=trigger, detail=detail)

    def start(self, request, resume, log, *, session_file=None, prompt=None):
        self._ensure_remote_sockets(trigger="pre_start")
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
        assets = {}
        for target, row in approved.items():
            path = Path(row["path"])
            real = self.docker.read(("realpath", "-e", str(path)))
            if real.returncode or real.stdout.strip() != str(path):
                raise ValueError("approved asset path changed on the worker")
            assets[target] = path
        seconds = max(1, int(self.host.deadline - time.time()))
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
        self.host.container = self.docker.create(self.name, command, **create_kwargs)
        if self.lease:
            self.ledger.bind_container(self.lease, self.host.container)
        self.persist(container_id=self.host.container, lease=self.lease)
        self.idle = None
        self.log_offset = log.tell()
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

    def pause(self, help_action):
        rid, until = help_action
        self.host.phase = "waiting_for_help"
        self.persist(blocking_help={"id": rid, "expires": until})
        while time.time() < until and self.tunnel_up() and not self._stop_requested:
            if (self.host.help / f"{rid}.reply.json").is_file():
                break
            self._safe_heartbeat()
            time.sleep(1)
        self.persist(blocking_help=None)
        self.host.phase = "research"

    def native_finished(self, rc):
        if rc:
            return False
        # Pi 1.8.0 JSON mode can exit 0 after an assistant stream error.
        with (self.host.private / "pi.log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(self.log_offset, stream.tell() - 2 * 1024**2))
            for raw in reversed(stream.read().splitlines()):
                try:
                    event = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if event.get("type") == "message_end" and event["message"].get("role") == "assistant":
                    return event["message"].get("stopReason") in {"stop", "end_turn"}
        return False

    def watch(self):
        heartbeat = 0
        while time.time() < self.host.deadline:
            if self._stop_requested:
                return "owner_stop_requested", {}
            now = time.time()
            if not self.tunnel_up():
                return "control_tunnel_lost", {}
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
                return ("native_finished" if self.native_finished(rc) else "native_crashed"), {}
            if now >= heartbeat:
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
        reason = "owner_stop_requested" if self._is_stop_requested() else "research_deadline"
        stop_detail = None
        self.host.phase = "research"
        self._update_reproduce_shell()
        try:
            if not self._is_stop_requested() and (pending := self.state.get("blocking_help")):
                self.pause((pending["id"], pending["expires"]))
            if self._is_stop_requested():
                reason = "owner_stop_requested"
            with (self.host.private / "pi.log").open("ab") as log:
                while time.time() < self.host.deadline and not self._is_stop_requested():
                    if not self.tunnel_up():
                        if self.rebuild_sockets is None or self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
                            if self.rebuild_sockets is not None and self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
                                stop_detail = f"tunnel rebuild limit ({self._tunnel_rebuild_limit}) reached"
                                if hasattr(self.host, "_append_live_log"):
                                    self.host._append_live_log("ERROR", f"control_tunnel_lost: {stop_detail}")
                            reason = "control_tunnel_lost"
                            break
                        try:
                            self._rebuild_remote_sockets(trigger="pre_start", detail="tunnel_process_down")
                        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as rebuild_err:
                            reason = "control_tunnel_lost"
                            stop_detail = _format_error_detail(rebuild_err)
                            self.host.last_error = stop_detail
                            with suppress(OSError, ValueError):
                                self.persist(research_stop_detail=stop_detail, last_error=stop_detail)
                            if hasattr(self.host, "_append_live_log"):
                                self.host._append_live_log("ERROR", f"control_tunnel_lost rebuild failed: {stop_detail}")
                            break
                    session_file = self._find_session_file() if resume else None
                    self.start(request, resume, log, session_file=session_file, prompt=next_prompt)
                    next_prompt = None
                    reason, actions = self.watch()
                    if self._is_stop_requested():
                        reason = "owner_stop_requested"
                    if not self.stop(reason):
                        break
                    if reason == "owner_stop_requested" or self._is_stop_requested():
                        reason = "owner_stop_requested"
                        break
                    if reason == "reattach":
                        if actions.get("help"):
                            self.pause(actions["help"])
                        if self._is_stop_requested():
                            reason = "owner_stop_requested"
                            break
                        request = "cpu" if self._is_cpu_dynamic_borrow() else actions.get("gpu", request)
                        self.persist(gpu_request=request)
                    elif reason == "subscription_pause":
                        self.host.phase = "waiting_for_quota"
                        while time.time() < min(self.host.deadline, actions["quota"]) and self.tunnel_up() and not self._stop_requested:
                            self._safe_heartbeat()
                            time.sleep(min(5, max(0, min(self.host.deadline, actions["quota"]) - time.time())))
                        self.host.phase = "research"
                        if self._stop_requested:
                            reason = "owner_stop_requested"
                            break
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
                    elif reason == "native_crashed" and crashes < self.args.crash_limit:
                        crashes += 1
                        self.persist(crashes=crashes)
                    elif reason == "control_tunnel_lost":
                        if (
                            self.rebuild_sockets is None
                            or time.time() >= self.host.deadline
                            or self._tunnel_rebuilds >= self._tunnel_rebuild_limit
                        ):
                            if self.rebuild_sockets is not None and self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
                                stop_detail = f"tunnel rebuild limit ({self._tunnel_rebuild_limit}) reached"
                                if hasattr(self.host, "_append_live_log"):
                                    self.host._append_live_log("ERROR", f"control_tunnel_lost: {stop_detail}")
                            break
                        try:
                            self._rebuild_remote_sockets(trigger="control_tunnel_lost", detail="tunnel_process_down")
                        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as rebuild_err:
                            stop_detail = _format_error_detail(rebuild_err)
                            self.host.last_error = stop_detail
                            with suppress(OSError, ValueError):
                                self.persist(research_stop_detail=stop_detail, last_error=stop_detail)
                            if hasattr(self.host, "_append_live_log"):
                                self.host._append_live_log("ERROR", f"control_tunnel_lost rebuild failed: {stop_detail}")
                            break
                        if time.time() >= self.host.deadline:
                            reason = "research_deadline"
                            break
                    else:
                        break
                    resume = bool(self._find_session_file()) or (next_prompt is not None)
                if self._stop_requested:
                    reason = "owner_stop_requested"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            reason = "box_start_or_watch_" + type(error).__name__
            stop_detail = _format_error_detail(error)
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
            self.host.phase = "fault"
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
