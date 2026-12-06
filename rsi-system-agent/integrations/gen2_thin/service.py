"""Research-only Host RPC. Worker-side callers receive no scoring or platform authority."""

from collections import Counter
import json
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from threading import Lock
import time
from uuid import uuid4

from integrations.gen2_ops._host import identifier, read_object, write_object
from integrations.gen2_ops.help_bridge import redact_text

from .board import publish_board
from .boundary import notes_health


class Host:
    def __init__(self, run, private, evals, submit, assets, deadline, direction, *, live=False,
                 search=None, budget=None, submission_end=None, clock=time.time):
        self.run, self.private, self.evals, self.submit, self.assets = run, private, evals, submit, assets
        self.deadline, self.submission_end, self.direction = deadline, submission_end, direction
        self.live, self.search, self.budget, self.clock = live, search, budget, clock
        self.phase = "starting"
        self.activity = self.subscription = None
        self.lease = self.container = self.last_error = None
        self.actions = {}
        self.mounted_assets = set()
        self.active_workload_check = None
        self.lock = Lock()
        self.help = private / "help"
        self.help.mkdir(mode=0o700, exist_ok=True)
        self.errors = Counter()
        self.diagnostics = set()
        self.status_path = private / "BOARD_SUMMARY.json"

    def public_scores(self):
        return self.submit.bridge.public_results() if self.submit.bridge else {}

    def help_status(self, now):
        rows = []
        for file in self.help.glob("help-*.json"):
            if file.name.endswith(".reply.json"):
                continue
            request = read_object(file, "help request")
            answered = (self.help / (request["id"] + ".reply.json")).is_file()
            phase = "answered" if answered else "expired" if request["expires"] <= now else "open"
            if phase == "open" or request["blocking"]:
                rows.append({"id": request["id"], "phase": phase, "blocking": request["blocking"],
                             "expires": request["expires"]})
        return rows

    def status(self):
        now = self.clock()
        rows = self.evals.rows()
        scores = self.public_scores()
        candidates = [row for row in rows if row["dev_score"] is not None]
        champion = max(candidates, key=lambda row: self.direction * row["dev_score"], default=None)
        if champion:
            champion = {key: champion[key] for key in ("id", "dev_score", "proxy_score", "state", "delivery")}
        lb = [{"candidate_id": cid, **row["public_lb_verified"]} for cid, row in scores.items()
              if row["public_lb_verified"]]
        return {"run_id": self.run.name, "phase": self.phase, "heartbeat": now,
                "research_end": self.deadline, "submission_end": self.submission_end,
                "remaining_sec": max(0, round(self.deadline - now)),
                "budget": self.budget.status() if self.budget else None,
                "subscription_quota": self.subscription.quota() if self.subscription else None,
                "gpu_lease": self.lease.copy() if self.lease else None, "container_id": self.container,
                "eval_queue": dict(Counter(row["state"] for row in rows)), "submissions": self.submit.status(),
                "dev_champion": champion, "public_lb_verified": max(lb, default=None,
                                                             key=lambda row: self.direction * row["score"]),
                "public_lb_pending": {cid: row["public_lb_pending"] for cid, row in scores.items()
                                      if row["public_lb_pending"]},
                "help": self.help_status(now), "notes": notes_health(self.run / "work", now),
                "last_error": self.last_error,
                "diagnostics": sorted(self.diagnostics)}

    def degrade(self, name):
        if name in self.diagnostics:
            return
        self.diagnostics.add(name)
        with (self.private / "LEDGER.jsonl").open("a") as file:
            file.write(json.dumps({"event": "degradation", "reason": name, "time": self.clock()}) + "\n")

    def heartbeat(self):
        status = self.status()
        notes, count = status["notes"], status["eval_queue"].get("scored", 0)
        if count >= 3 and (not notes["exists"] or notes["age_sec"] > 900):
            self.degrade("notes_stale")
        for error, occurrences in self.errors.copy().items():
            if occurrences >= 3:
                self.degrade("repeated_tool_error:" + error)
        publish_board(self.status_path, status)
        publish_board(self.run / "BOARD_SUMMARY.json", status)

    def action(self):
        with self.lock:
            actions, self.actions = self.actions, {}
            return actions

    def dispatch(self, op, data):
        if op == "status":
            return self.status()
        if op == "eval.submit":
            return self.evals.submit(data)
        if op == "eval.cancel":
            return self.evals.cancel(data.get("id"))
        if op == "eval.status":
            row = self.evals.status(data.get("id"))
            # Return judge receipts, but no internal filesystem paths or scorer stderr.
            public = {k: row[k] for k in ("id", "state", "stage", "dev_score", "proxy_score", "delivery", "error")
                      if k in row}
            return {**public, **self.public_scores().get(row["id"], dict(public_lb_pending=[], public_lb_verified=None))}
        if op == "submit":
            return self.submit.request(data.get("candidate"), data.get("kind"))
        if op == "gpu":
            if stage := data.get("stage"):
                if stage not in ("cpu", "gpu"):
                    raise ValueError("invalid resource stage")
                self.activity = stage
            desired = data.get("switch")
            if desired:
                if desired not in ("cpu", "auto") and not identifier(desired).startswith("GPU-"):
                    raise ValueError("switch expects a GPU UUID, auto or cpu")
                with self.lock:
                    self.actions["gpu"] = desired
            return {"lease": self.lease, "requested": desired}
        if op == "help":
            reason = redact_text(data.get("reason") or "", max_len=2000)
            limit = data.get("timeout_sec")
            if not reason or type(limit) is not int or not 1 <= limit <= 3600:
                raise ValueError("help requires a reason and a time limit between 1 and 3600 seconds")
            rid = "help-" + uuid4().hex[:20]
            blocking = data.get("blocking") is True
            until = min(self.deadline, self.clock() + limit)
            write_object(self.help / f"{rid}.json",
                         {"id": rid, "reason": reason, "blocking": blocking, "expires": until})
            if blocking:
                with self.lock:
                    self.actions["help"] = (rid, until)
            return {"request_id": rid, "state": "blocking" if blocking else "open", "expires": until}
        if op == "asset.search":
            return self.assets.search(data.get("query", ""))
        if op == "asset.request":
            if not self.live:
                raise PermissionError("asset mounts are disabled for replay")
            apply_mode = data.get("apply", "next")
            if apply_mode not in ("next", "now"):
                raise ValueError("asset apply mode must be 'next' or 'now'")
            reattach = bool(data.get("reattach", False))
            result = self.assets.request(data.get("asset_id"))
            with self.lock:
                if result["path"] in self.mounted_assets:
                    result["state"] = "mounted"
                    result["apply"] = apply_mode
                elif apply_mode == "next":
                    result["state"] = "queued_for_next_start"
                    result["apply"] = "next"
                else:
                    active_jobs = self.active_workload_check() if self.active_workload_check else []
                    if active_jobs and not reattach:
                        result["state"] = "deferred_active_jobs"
                        result["apply"] = "next"
                        result["active_jobs"] = active_jobs
                        result["warning"] = (
                            "active background/tmux jobs detected; re-run with --apply now --reattach "
                            "after checkpointing, or wait for next container start"
                        )
                    else:
                        result["state"] = "reattach_pending"
                        result["apply"] = "now"
                        self.actions["asset"] = True
            return result
        if op == "search" and self.live and self.search:
            return self.search(data.get("provider"), data.get("query"))
        raise ValueError("tool is unavailable in this run")


class HostRequest(StreamRequestHandler):
    timeout = 45

    def handle(self):
        op = "protocol"
        try:
            line = self.rfile.readline(32769)
            if len(line) > 32768:
                raise ValueError("oversized host request")
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("operation"), str) or not isinstance(row.get("data"), dict):
                raise ValueError("invalid host request")
            op = row["operation"]
            result = self.server.host.dispatch(op, row["data"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            name = f"{op[:80]}:{type(error).__name__}"
            self.server.host.errors[name] += 1
            result = {"error": str(error) if isinstance(error, ValueError) and not isinstance(error, UnicodeError)
                      else type(error).__name__}
        try:
            self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")
        except OSError:
            pass


class HostSocket(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, host):
        self.host = host
        super().__init__(str(path), HostRequest)
        Path(path).chmod(0o600)
