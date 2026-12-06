"""Watch one persistent Pi session and seal from Host-owned receipts."""

from contextlib import suppress
import json
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from integrations.gen2_ops._host import read_object, write_object

from .progress import ProgressTracker
from .trajectory import assemble_trajectory



def select(host, t0, task):
    rows = [row for row in host.evals.rows() if row["state"] == "scored" and row.get("delivery")]
    public = host.public_scores()

    def ranked(row):
        lb = public.get(row["id"], {}).get("public_lb_verified")
        return (bool(lb), host.direction * lb["score"] if lb else 0, host.direction * row["dev_score"])

    if rows:
        selected = max(rows, key=ranked)
        reason = "highest_verified_public_lb" if ranked(selected)[0] else "best_delivery_checked_development"
    else:
        selected, reason = t0, "t0_fallback_no_candidate_passed_delivery"
    cid = selected["id"]
    receipt = {"refs": [cid], "seats": {cid: selected["identity"]}, "reason": reason,
               "dev_score": selected.get("dev_score"), "proxy_score": selected.get("proxy_score"),
               "delivery": selected.get("delivery"), "public_lb": public.get(cid),
               "official_delivery": "prior_t0_acceptance" if selected is t0 and task == "traffic" else "pending",
               "sealed_at": time.time(), "task": task}
    write_object(host.private / "host/FINAL_SELECTION_RECEIPT.json", receipt)
    return receipt


class Runner:
    def __init__(self, host, docker, task, pi, sockets, tunnel_up, args, mounts, *, ledger=None, gpu_contract=None):
        self.host, self.docker, self.task, self.pi = host, docker, task, pi
        self.sockets, self.tunnel_up, self.args, self.mounts = sockets, tunnel_up, args, mounts
        self.ledger, self.gpu_contract = ledger, gpu_contract
        self.path = host.private / "RUN.json"
        self.state = read_object(self.path, "thin run state")
        self.name = None
        self.lease = None
        self.proc = None
        self.scratch = Path(self.state["scratch"]) if self.state.get("scratch") else None
        self.idle = None
        self.log_offset = 0
        self.started_at = time.time()
        self.last_gpu_stats = None
        self.progress = ProgressTracker(host.run, host.private, started_at=self.started_at, direction=host.direction)
        self.host.active_workload_check = lambda: self.docker.active_jobs(self.host.container)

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

    def persist(self, **fields):
        self.state.update(fields)
        write_object(self.path, self.state)

    def stop(self, reason, *, before_remove=None):
        container = self.host.container or self.name
        if not container:
            return True
        stopped = self.docker.stop(container) in {"not_running", "removed"}
        if self.lease:
            stopped = self.ledger.release_container(self.lease, self.docker.inspect, reason=reason)
        if not stopped:
            self.host.last_error = "docker_stop_unverified"
            self.persist(box_stopped=False, last_error=self.host.last_error)
            return False
        if self.proc:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
        if before_remove is not None:
            with suppress(Exception):
                before_remove()
        with suppress(OSError, RuntimeError):
            self.docker.remove(container)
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

    def start(self, request, resume, log):
        self.name = "gen2-" + uuid4().hex[:22]
        self.persist(container_name=self.name, box_stopped=False)
        if request != "cpu":
            self.lease = self.ledger.claim(self.state["host"], self.host.run.name, self.args.owner_pid,
                                           self.host.deadline, self.gpu_contract, self.docker.gpu_inventory,
                                           index=self.args.gpu_index if request == "initial" else None,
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
                   *self.pi.argv(self.state["session_id"], resume=resume)]
        self.host.container = self.docker.create(self.name, command, work=self.host.run / "work",
                                                 scratch=self.scratch, sockets=self.sockets, public=self.mounts,
                                                 assets=assets, limits=self.args.limits, lease=self.lease)
        if self.lease:
            self.ledger.bind_container(self.lease, self.host.container)
        self.persist(container_id=self.host.container, lease=self.lease)
        self.idle = None
        self.log_offset = log.tell()
        self.proc = self.docker.attach(self.host.container, log)
        self.host.mounted_assets = set(assets)

    def pause(self, help_action):
        rid, until = help_action
        self.host.phase = "waiting_for_help"
        self.persist(blocking_help={"id": rid, "expires": until})
        while time.time() < until and self.tunnel_up():
            if (self.host.help / f"{rid}.reply.json").is_file():
                break
            self.host.heartbeat()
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
            now = time.time()
            if not self.tunnel_up():
                return "control_tunnel_lost", {}
            terminal = self.host.budget.status()["terminal"] if self.host.budget else None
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
                if self.lease and self.host.activity != "cpu":
                    try:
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
                self.host.heartbeat()
                self._poll_progress()
                heartbeat = now + 5
            time.sleep(.5)
        self._poll_progress()
        return "research_deadline", {}

    def run(self, t0):
        self.recover()
        if not self.scratch:
            self.scratch = self.docker.stage_scratch(self.host.run.name)
            self.persist(scratch=str(self.scratch))
        request = self.state.get("gpu_request", "initial" if self.args.gpu else "cpu")
        resume = bool(list((self.host.run / "work/.pi/sessions").glob("**/*.jsonl")))
        crashes = self.state.get("crashes", 0)
        reason = "research_deadline"
        self.host.phase = "research"
        try:
            if pending := self.state.get("blocking_help"):
                self.pause((pending["id"], pending["expires"]))
            with (self.host.private / "pi.log").open("ab") as log:
                while time.time() < self.host.deadline and self.tunnel_up():
                    self.start(request, resume, log)
                    reason, actions = self.watch()
                    if not self.stop(reason):
                        break
                    if reason == "reattach":
                        if actions.get("help"):
                            self.pause(actions["help"])
                        request = actions.get("gpu", request)
                        self.persist(gpu_request=request)
                    elif reason == "subscription_pause":
                        self.host.phase = "waiting_for_quota"
                        while time.time() < min(self.host.deadline, actions["quota"]) and self.tunnel_up():
                            self.host.heartbeat()
                            time.sleep(min(5, max(0, min(self.host.deadline, actions["quota"]) - time.time())))
                        self.host.phase = "research"
                    elif reason == "native_crashed" and crashes < self.args.crash_limit:
                        crashes += 1
                        self.persist(crashes=crashes)
                    else:
                        break
                    resume = bool(list((self.host.run / "work/.pi/sessions").glob("**/*.jsonl")))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            reason = "box_start_or_watch_" + type(error).__name__
        finally:
            if self.host.container or self.name:
                self.stop(reason, before_remove=lambda: self._archive_trajectory(reason))
            else:
                self._archive_trajectory(reason)
        if self.name:
            self.host.phase = "fault"
            self.host.heartbeat()
            self._archive_trajectory(reason)
            raise RuntimeError("container stop is unverified")
        if reason == "native_finished":
            # Let already admitted jobs finish without holding the container or GPU.
            while time.time() < self.host.deadline and self.host.evals.events:
                self.host.heartbeat()
                self._poll_progress()
                time.sleep(.5)
        self.host.evals.close()
        self.host.last_error = None if reason in ("native_finished", "research_deadline") else reason
        result = select(self.host, t0, self.task)
        self.host.phase = "sealed"
        self.persist(phase="sealed", writer_exited_at=None, research_stop=reason)
        self.host.heartbeat()
        self._archive_trajectory(reason)
        return result
