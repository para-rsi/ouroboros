"""Run the Pi container inside the thin box, recover from crashes, and seal selection."""
from contextlib import suppress
from math import isfinite
from pathlib import Path
import json, os, re, signal, subprocess, threading, time
from uuid import uuid4
from . import __version__
from ._contracts import artifact_hash
from ._gpu import current_host
from ._host import mask_sensitive_paths, read_object, write_object
from .box import _normalize_mounts
from .context import Context
from .env_freeze import write_reproduce_shell
from .executor import pi_extensions_sha256
from .progress import ProgressTracker, delivery_passed, delivery_with_platform_result, is_clean_greenfield_seed
from .service import is_platform_job_terminal
from .trajectory import assemble_trajectory

DEFAULT_TUNNEL_REBUILD_LIMIT, DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS = 5, (1.0, 2.0, 4.0)
_CLEAN_RE = re.compile(r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x1f\x7f]+)")
class _LoopAbort(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason, self.detail = reason, detail or reason
_CreateTunnelLost = type("_CreateTunnelLost", (_LoopAbort,), {})
_TunnelRecoveryStopped = type("_TunnelRecoveryStopped", (_LoopAbort,), {})
_format_error_detail = lambda error, *, max_len=240, private_roots=(): mask_sensitive_paths(_CLEAN_RE.sub(" ", str(error or "")).strip(), private_roots=private_roots)[:max_len]
def _cand_sha(host, row: dict) -> str | None:
    if not isinstance(row, dict):
        return None
    d = row.get("delivery") if isinstance(row.get("delivery"), dict) else {}
    if hit := next((str(v) for v in (row.get("artifact_sha256"), row.get("artifact_sha"), row.get("sha256"), d.get("artifact_sha256"), d.get("bundle_sha256"), d.get("zip_sha256")) if v), None):
        return hit
    if art := (row.get("artifact") or d.get("artifact")):
        p = Path(art) if Path(art).is_absolute() or not getattr(host, "run", None) else Path(host.run) / art
        with suppress(OSError, ValueError):
            return artifact_hash(p) if p.exists() else None
    return None
def select(host, t0, task, *, top_k=1, veto_candidate_ids=None, t0_verified_lb=None):
    rows, public, max_slots = [r for r in host.evals.rows() if r.get("state") == "scored" and delivery_passed(r.get("delivery"))], host.public_scores(), max(1, int(top_k))
    anchor, fnum = (t0.get("evaluation_anchor") if isinstance(t0, dict) else None), (lambda v: float(v) if type(v) in (int, float) and isfinite(v) else None)
    t0_dev = fnum(anchor.get("t0_dev_score") if isinstance(anchor, dict) and not t0.get("inherited_delivery") else (t0.get("dev_score") if isinstance(t0, dict) else None))
    t0_lb, vetos = fnum(t0_verified_lb if t0_verified_lb is not None else (t0.get("verified_lb") or t0.get("t0_verified_lb") if isinstance(t0, dict) else None)), {str(c) for c in (veto_candidate_ids or ()) if c is not None}
    elig = [r for r in rows if fnum(r.get("dev_score")) is not None and (t0_dev is None or host.direction * float(r["dev_score"]) > host.direction * t0_dev)]
    non_v, vetoed, v_info, dedup, shas = [], [], [], [], {}
    for r in elig:
        cid, lb_s = r["id"], fnum((public.get(r["id"], {}).get("public_lb_verified") or {}).get("score"))
        vr = "explicit_veto" if cid in vetos else ("below_t0_verified_lb" if t0_lb is not None and lb_s is not None and host.direction * lb_s < host.direction * t0_lb else None)
        (vetoed.append(r) or v_info.append({"candidate_id": cid, "reason": vr, "dev_score": r.get("dev_score"), "public_lb_score": lb_s, "t0_verified_lb": t0_lb})) if vr else non_v.append(r)
    if non_v:
        chosen, seen = [], {}
        def _pick(pool):
            for r in sorted(pool, key=lambda x: host.direction * float(x["dev_score"]), reverse=True):
                cid, sha = r["id"], _cand_sha(host, r)
                if sha and sha in seen:
                    dedup.append({"candidate_id": cid, "duplicate_of": seen[sha], "artifact_sha256": sha, "dev_score": r.get("dev_score")})
                    continue
                if sha:
                    seen[sha] = cid
                if len(chosen) < max_slots:
                    chosen.append((r, sha))
                    if sha:
                        shas[cid] = sha
        _pick(non_v)
        if len(chosen) < max_slots and (t0_dev is not None or t0_lb is not None) and isinstance(t0, dict) and not is_clean_greenfield_seed(t0) and t0.get("id") and t0.get("identity") and not ((t0_sha := _cand_sha(host, t0)) and t0_sha in seen):
            chosen.append((t0, t0_sha))
            if t0_sha:
                seen[t0_sha] = shas[t0["id"]] = t0_sha
        if len(chosen) < max_slots and vetoed:
            _pick(vetoed)
        sel, reason, refs, seats, beats_t0 = chosen[0][0], "best_delivery_checked_development", [r["id"] for r, _ in chosen], {r["id"]: r["identity"] for r, _ in chosen}, (t0_dev is not None or not isinstance(anchor, dict))
    else:
        sel, beats_t0, refs, seats = t0, False, [t0["id"]], {t0["id"]: t0["identity"]}
        reason = "t0_fallback_candidates_vetoed" if vetoed else ("t0_fallback_no_candidate_beat_t0" if rows and t0_dev is not None else "t0_fallback_no_candidate_passed_delivery")
        if sha := _cand_sha(host, sel):
            shas[sel["id"]] = sha
    cid = sel["id"]
    receipt = {"refs": refs, "seats": seats, "artifact_sha256s": shas, "deduplicated_candidates": dedup, "vetoed_candidates": v_info, "reason": reason, "dev_score": sel.get("dev_score"), "t0_dev_score": t0_dev, "t0_verified_lb": t0_lb, "beats_t0": beats_t0, "is_t0_fallback": sel is t0, "proxy_score": sel.get("proxy_score"), "delivery": delivery_with_platform_result(sel.get("delivery"), public.get(cid)), "public_lb": public.get(cid), "official_delivery": "pending", "sealed_at": time.time(), "task": task}
    (host.private / "host").mkdir(parents=True, exist_ok=True)
    write_object(host.private / "host/FINAL_SELECTION_RECEIPT.json", receipt)
    if getattr(host, "run", None) and Path(host.run).is_dir():
        with suppress(OSError):
            write_object(Path(host.run) / "FINAL_SELECTION_RECEIPT.json", receipt)
    return receipt
class Runner:
    _stop_requested, _stop_signal = False, None
    def __init__(self, host, docker, task, pi, sockets, tunnel_up, args, mounts, *, ledger=None, gpu_contract=None, stop_event=None, extra_env=None, rebuild_sockets=None):
        self.host, self.docker, self.task, self.pi, self.sockets, self.tunnel_up, self.args, self.mounts = host, docker, task, pi, sockets, tunnel_up, args, mounts
        self.rebuild_sockets, self.ledger, self.gpu_contract, self.stop_event, self.extra_env = (rebuild_sockets if rebuild_sockets is not None else getattr(tunnel_up, "rebuild", None)), ledger, gpu_contract, stop_event, (dict(extra_env) if extra_env else None)
        self.path, self.state = host.private / "RUN.json", read_object(host.private / "RUN.json", "thin run state")
        self._tunnel_rebuilds = int(self.state.get("tunnel_rebuilds", 0) or 0)
        lo, do = getattr(args, "tunnel_rebuild_limit", None), getattr(args, "tunnel_rebuild_retry_delays", None)
        self._tunnel_rebuild_limit, self._tunnel_rebuild_retry_delays = (max(0, int(lo)) if lo is not None else DEFAULT_TUNNEL_REBUILD_LIMIT), (tuple(max(0.0, float(d)) for d in do) if do is not None else DEFAULT_TUNNEL_REBUILD_RETRY_DELAYS)
        self.name = self.container_name = self.lease = self.proc = self.idle = self.last_gpu_stats = self.context = None
        self.scratch, self.log_offset, self.started_at, self._stop_requested, self._stop_signal = (Path(self.state["scratch"]) if self.state.get("scratch") else None), 0, getattr(host, "started_at", time.time()), False, None
        self.state.update({"gen2_thin_version": __version__, "early_finish": getattr(host, "early_finish", self.state.get("early_finish", "allow"))})
        self.state.setdefault("pi_extensions_sha256", pi_extensions_sha256(getattr(pi, "extensions", ()), staged_dir=Path(host.run) / "public-extensions"))
        if getattr(pi, "context", None) is not None:
            if not host.external_tools_allowed:
                raise ValueError("context reset requires live Host")
            self.context = host.context = Context(self, pi.context)
        self.progress, self.host.active_workload_check = ProgressTracker(host.run, host.private, started_at=self.started_at, direction=host.direction), (lambda: self.docker.active_jobs(self.host.container))
        if getattr(host, "gpu_runner", None) is not None and hasattr(host.gpu_runner, "configure_runtime"):
            host.gpu_runner.configure_runtime(image=getattr(docker, "image", None), image_profile=getattr(docker, "image_profile", None), public_mounts=mounts, assets=getattr(host, "assets", None), limits=getattr(args, "limits", None), ledger=ledger, deadline=getattr(host, "deadline", None))
    _is_cpu_dynamic_borrow = lambda self: str(getattr(self.host, "gpu_borrow_mode", "dedicated") or "dedicated") == "cpu_dynamic_borrow"
    _is_stop_requested = lambda self: bool(self._stop_requested or (getattr(self, "stop_event", None) is not None and self.stop_event.is_set()))
    _check_stop_or_deadline = lambda self: "owner_stop_requested" if self._is_stop_requested() else ("research_deadline" if time.time() >= self.host.deadline else None)
    def _safe_budget_terminal(self) -> str | None:
        with suppress(Exception):
            return self.host.budget.terminal() if getattr(self.host, "budget", None) else None
    def persist(self, **updates):
        self.host.box_stopped = bool(updates.setdefault("box_stopped", bool(self.host.box_stopped)))
        self.state.update(updates), write_object(self.path, self.state)
    def _find_session_file(self) -> str | None:
        if self.context:
            return self.context.current_file()
        files = (self.host.run / "work/.pi/sessions").rglob("*.jsonl")
        hit = max((p for p in files if self.state["session_id"] in p.name and not p.is_symlink()), key=lambda p: p.stat().st_mtime, default=None)
        return "/" + hit.relative_to(self.host.run).as_posix() if hit else None
    def recover(self):
        cid, lease = self.state.get("container_id") or self.state.get("container"), self.state.get("lease") or self.state.get("gpu_lease")
        cname = self.state.get("container_name") or cid
        if self.state.get("box_stopped") is False or cid or cname or lease:
            self.host.container, self.name, self.container_name = cid or cname, cid or cname, cname
            self.host.lease = self.lease = lease or (self.ledger.for_container(self.state.get("host") or current_host(), self.host.run.name, cname) if (cname and self.ledger and hasattr(self.ledger, "for_container")) else None)
            if not self.stop("recovered_previous_writer"):
                raise RuntimeError("previous container state is unknown")
    def _rebuild_remote_sockets(self, *, trigger: str, detail: str):
        if self._tunnel_rebuilds >= self._tunnel_rebuild_limit:
            raise _TunnelRecoveryStopped("control_tunnel_lost", f"tunnel_rebuild_limit_exceeded ({self._tunnel_rebuilds}/{self._tunnel_rebuild_limit}): {detail}")
        for delay in (0.0, *self._tunnel_rebuild_retry_delays):
            if sr := self._check_stop_or_deadline():
                raise _LoopAbort(sr)
            delay > 0 and time.sleep(min(delay, max(0.05, self.host.deadline - time.time())))
            try:
                self.rebuild_sockets()
                if self.tunnel_up():
                    self._tunnel_rebuilds += 1
                    self.persist(tunnel_rebuilds=self._tunnel_rebuilds)
                    return
            except Exception as exc:
                detail = _format_error_detail(exc, private_roots=(self.host.private,))
        raise _TunnelRecoveryStopped("control_tunnel_lost", f"tunnel_rebuild_failed ({trigger}): {detail}")
    def start(self, request, resume, log, *, session_file=None, prompt=None):
        self.container_name = cname = "gen2-" + uuid4().hex[:20]
        if request != "cpu" and self.ledger is not None and not self._is_cpu_dynamic_borrow():
            hname, req_i = self.state.get("host") or getattr(self.args, "worker", None) or current_host(), getattr(self.args, "gpu_indices", None) if request == "initial" else None
            self.lease = self.host.lease = (self.ledger.claim(hname, self.host.run.name, int(getattr(self.args, "owner_pid", os.getpid()) or os.getpid()), self.host.deadline, self.gpu_contract, self.docker.gpu_inventory, container_name=cname, index=getattr(self.args, "gpu_index", None) if (request == "initial" and not req_i) else None, indices=req_i, count=1 if str(request).startswith("GPU-") else (getattr(self.args, "gpus", 1) if request in ("initial", "auto") else 1), gpu_uuid=request if str(request).startswith("GPU-") else None) if hasattr(self.ledger, "claim") else self.ledger.acquire(request, contract=self.gpu_contract))
            self.persist(container_name=cname, gpu_lease=self.lease, lease=self.lease, box_stopped=False)
        mounts = _normalize_mounts(self.mounts) + _normalize_mounts(self.host.assets.mounts() if hasattr(self.host.assets, "mounts") else ())
        self.host.mounted_assets = {m[1] for m in mounts}
        (work_dir := Path(self.host.run) / "work").mkdir(parents=True, exist_ok=True)
        if self.context:
            self.context.recover()
            session_file = self.context.current_file()
            resume = bool(session_file)
            if not resume and self.state["context_generation"]:
                prompt = self.context.handoff()
        seconds = int(self.host.deadline - time.time())
        if seconds <= 0:
            raise _LoopAbort("research_deadline")
        command = ["/usr/bin/timeout", "--kill-after=5s", f"{seconds}s", *self.pi.argv(self.state["session_id"], resume=resume, session_file=session_file, prompt=prompt)]
        try:
            self.name = self.docker.create(cname, command=command, work=work_dir, mounts=mounts, sockets=self.sockets, scratch=self.scratch, lease=self.lease, extra_env=dict(self.extra_env or {}), limits=getattr(self.args, "limits", None))
        except Exception as exc:
            if not self.tunnel_up():
                raise _CreateTunnelLost("control_tunnel_lost", _format_error_detail(exc, private_roots=(self.host.private,))) from exc
            raise
        if self.lease and self.ledger is not None and hasattr(self.ledger, "bind_container"):
            with suppress(ValueError):
                self.ledger.bind_container(self.lease, self.name)
        self.host.container = self.name
        self.persist(container=self.name, container_id=self.name, container_name=cname, gpu_lease=self.lease, lease=self.lease, box_stopped=False)
        self.log_offset, self.proc = log.tell(), self.docker.attach(self.name, log)
    def stop(self, reason: str, *, before_remove=None) -> bool:
        target = self.host.container or self.name or self.container_name
        if not target and not self.lease:
            return True
        with suppress(Exception):
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate(), self.proc.wait(timeout=5)
            before_remove and before_remove()
        rm_ok = True
        if target:
            with suppress(Exception):
                self.docker.stop(target)
            try:
                rm_ok = self.docker.remove(target) is not False
            except Exception:
                rm_ok = False
        if rm_ok and self.lease and self.ledger is not None:
            try:
                insp = getattr(self.docker, "inspect", None)
                rm_ok = bool(self.ledger.release_container(self.lease, insp if callable(insp) else None, reason=reason) if hasattr(self.ledger, "release_container") else self.ledger.release(self.lease))
            except Exception:
                rm_ok = False
        if not rm_ok:
            self.host.last_error = "docker_remove_unverified"
            self.persist(box_stopped=False, container=self.name or target, container_id=self.host.container or self.name, container_name=self.container_name or self.name, gpu_lease=self.lease, lease=self.lease, last_stop_reason=reason, last_error=self.host.last_error, cleanup_error=self.host.last_error)
            return False
        self.name = self.container_name = self.lease = self.proc = self.host.container = self.host.lease = None
        self.persist(container=None, container_id=None, container_name=None, gpu_lease=None, lease=None, box_stopped=True, last_stop_reason=reason)
        return True
    def watch(self):
        poll = float(getattr(getattr(self, "args", None), "poll_interval", 0.25) or 0.25)
        while True:
            if sr := self._check_stop_or_deadline():
                return sr, {}
            if not self.tunnel_up():
                return "control_tunnel_lost", {"detail": "tunnel_process_down", "trigger": "watch"}
            if getattr(self.host, "finish_requested", False):
                return "agent_finish", {}
            if acts := self.host.action():
                return "reattach", acts
            if getattr(self.host, "subscription", None) and (q := self.host.subscription.quota()).get("low") and q.get("policy") == "pause":
                return "subscription_pause", {"quota": q.get("pause_until")}
            if self._safe_budget_terminal():
                return "budget_exhausted", {}
            for lbl, fn in (("budget status", lambda: getattr(self.host, "budget", None) and self.host.budget.status().get("exhausted")), ("heartbeat", self.host.heartbeat)):
                try:
                    if fn() and lbl == "budget status":
                        return "budget_exhausted", {}
                except Exception as exc:
                    with suppress(Exception):
                        self.host._append_live_log("WARN", f"transient {lbl} error: {exc}")
            if self.proc is not None and (rc := self.proc.poll()) is not None:
                return ("native_finished", {}) if (getattr(self, "native_finished", None) and self.native_finished(rc)) else ("pi_exit", {"rc": rc})
            time.sleep(min(poll, max(0.05, self.host.deadline - time.time())))
    def _wait_until(self, until: float, check_fn) -> None:
        while time.time() < until and not self._check_stop_or_deadline() and not check_fn():
            time.sleep(min(1.0, max(0.05, until - time.time())))
    def run(self, t0):
        prev, installed = None, False
        if threading.current_thread() is threading.main_thread():
            def _sig(signum, _frame):
                self._stop_requested, self._stop_signal = True, signum
                self.stop_event is not None and self.stop_event.set()
            prev, installed = signal.signal(signal.SIGTERM, _sig), True
        try:
            return self._run_body(t0)
        finally:
            if installed:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, prev)
    def _run_body(self, t0):
        self.recover()
        if not self.scratch:
            self.scratch = self.docker.stage_scratch(self.host.run.name)
            self.persist(scratch=str(self.scratch))
        request = "cpu" if self._is_cpu_dynamic_borrow() else self.state.get("gpu_request", "initial" if getattr(self.args, "gpu", False) else "cpu")
        resume, crashes, next_prompt, reason = bool(self._find_session_file()), int(self.state.get("crashes", 0) or 0), None, ("owner_stop_requested" if self._is_stop_requested() else "research_deadline")
        self.host.phase = "research"
        self.persist(phase="research")
        with suppress(Exception):
            write_reproduce_shell(self.host.run, self.host.private)
        stopped_ok = True
        try:
            with (self.host.private / "pi.log").open("ab") as log:
                while time.time() < self.host.deadline and not self._is_stop_requested():
                    try:
                        if not self.tunnel_up():
                            if self.rebuild_sockets is None:
                                reason = "control_tunnel_lost"
                                break
                            self._rebuild_remote_sockets(trigger="pre_start", detail="tunnel_process_down")
                        self.start(request, resume, log, session_file=(self._find_session_file() if resume else None), prompt=next_prompt)
                        next_prompt, (reason, actions) = None, self.watch()
                    except _CreateTunnelLost as err:
                        reason, actions = "control_tunnel_lost", {"detail": err.detail, "trigger": "docker_create"}
                    except _LoopAbort as err:
                        reason = err.reason
                        if isinstance(err, _TunnelRecoveryStopped):
                            self.host.last_error = err.detail
                            self.persist(research_stop_detail=err.detail, last_error=err.detail)
                        break
                    if not self.stop(reason):
                        stopped_ok = False
                        raise RuntimeError("container stop is unverified")
                    if reason in ("owner_stop_requested", "research_deadline", "agent_finish", "budget_exhausted") or (reason == "control_tunnel_lost" and self.rebuild_sockets is None):
                        break
                    if reason == "control_tunnel_lost":
                        try:
                            self._rebuild_remote_sockets(trigger=actions.get("trigger", "watch"), detail=actions.get("detail", ""))
                        except _LoopAbort as err:
                            reason = err.reason
                            break
                    elif reason == "reattach":
                        if "gpu" in actions and not self._is_cpu_dynamic_borrow():
                            request = actions["gpu"]
                            self.persist(gpu_request=request)
                        if hp := actions.get("help"):
                            self._wait_until(float(hp[1]), lambda: (self.host.help / f"{hp[0]}.reply.json").is_file())
                        if pw := actions.get("platform_wait"):
                            self._wait_until(float(pw["until"]), lambda: all(is_platform_job_terminal(j) for j in (self.host.submit.status().get("jobs") or [])))
                            next_prompt = "Platform wait settled; inspect `rsi status` and continue."
                    elif reason == "subscription_pause" and actions.get("quota"):
                        self._wait_until(float(actions["quota"]), lambda: False)
                    elif reason == "pi_exit":
                        rc = int(actions.get("rc", 0) or 0)
                        with (self.host.private / "pi.log").open("rb") as events:
                            events.seek(self.log_offset)
                            for line in events:
                                with suppress(ValueError):
                                    event = json.loads(line)
                                    if isinstance(event, dict) and event.get("type") == "message_end" and (msg := event.get("message") or {}).get("role") == "assistant":
                                        rc = int(actions.get("rc") or msg.get("stopReason") == "error")
                        if rc == 0 and self.host.finish_requested:
                            reason = "agent_finish"
                            break
                        if rc != 0:
                            crashes += 1
                            self.persist(crashes=crashes)
                            if crashes >= int(getattr(self.args, "crash_limit", 5) or 5):
                                reason = "crash_limit"
                                break
                    resume = bool(self._find_session_file())
        finally:
            if not self.stop(reason):
                stopped_ok = False
            self.host.phase = "closing" if stopped_ok else "fault_cleanup_unverified"
            self.persist(phase=self.host.phase, research_stop=reason, research_stop_reason=reason, box_stopped=bool(stopped_ok and self.host.box_stopped))
            with suppress(Exception):
                self.progress.poll(force_summary=True), assemble_trajectory(self.host.run, self.host.private, reason=reason)
        if not stopped_ok:
            raise RuntimeError("container stop is unverified")
        if hasattr(self.host.evals, "close"):
            self.host.evals.close(wait_until=self.host.evals.drain_deadline, on_tick=self.host.heartbeat)
        receipt = select(self.host, t0, self.task, top_k=getattr(self.args, "final_slots", 2 if self.task == "kaggle" else 1))
        self.host.phase, self.host.last_error = "sealed", (None if reason in ("agent_finish", "agent_finished", "native_finished", "research_deadline", "owner_stop_requested") else reason)
        self.persist(phase="sealed", research_stop=reason, research_stop_reason=reason, selection_reason=receipt.get("reason"), writer_exited_at=None, last_error=self.host.last_error)
        with suppress(Exception):
            self.host.heartbeat()
        return receipt
