"""Durable asynchronous evaluations with fixed stage limits."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import json
from math import isfinite
import os
from pathlib import Path
import signal
import subprocess
from threading import Event, Lock
import time

from gen2_harness.contracts import stored_path
from integrations.gen2_ops._host import identifier, read_object, write_object

from .artifacts import Artifacts

ACTIVE = {"queued", "running"}


class EvalQueue:
    def __init__(self, host, work, ruler, deadline, stages, *, concurrency=2, queue_limit=32):
        if not stages or not all(type(limit) in (int, float) and isfinite(limit) and limit > 0
                                 for _, limit, _ in stages) or not 1 <= concurrency <= queue_limit:
            raise ValueError("invalid evaluation stage policy")
        self.host, self.work, self.artifacts = host, work, Artifacts(host)
        self.ruler, self.deadline, self.stages, self.limit = ruler, deadline, stages, queue_limit
        self.latest_start = deadline - sum(limit for _, limit, _ in stages)
        self.jobs = host / "eval"
        self.jobs.mkdir(mode=0o700, exist_ok=True)
        self.lock = Lock()
        self.events = {}
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="gen2-eval")
        for row in self.rows():
            if row["state"] in ACTIVE:
                self._start(row)

    def _path(self, cid):
        return self.jobs / f"{identifier(cid)}.json"

    def rows(self):
        return [read_object(path, "eval receipt") for path in self.jobs.glob("*.json")]

    def status(self, cid):
        return read_object(self._path(cid), "eval receipt")

    def submit(self, request):
        remaining = self.latest_start - time.time()
        if remaining <= 0 or self.closed:
            raise ValueError("latest eval start has passed")
        with self.lock:
            if len(self.events) >= self.limit:
                raise ValueError("eval queue is full")
        frozen = self.artifacts.capture(self.work, request, self.ruler, time.monotonic() + remaining)
        path = self._path(frozen["id"])
        with self.lock:
            if path.exists():
                return {"eval_id": frozen["id"], "state": self.status(frozen["id"])["state"], "deduplicated": True}
            if self.closed or time.time() >= self.latest_start:
                raise ValueError("latest eval start has passed")
            if len(self.events) >= self.limit:
                raise ValueError("eval queue is full")
            row = {**frozen, "state": "queued", "queued_at": time.time(), "metric": self.ruler[0],
                   "fold": self.ruler[1], "seed": self.ruler[2], "note": str(request.get("note") or "")[:2000],
                   "dev_score": None, "proxy_score": None, "delivery": None}
            write_object(path, row)
            self._start(row)
        return {"eval_id": frozen["id"], "state": "queued", "deduplicated": False}

    def _start(self, row):
        event = Event()
        self.events[row["id"]] = event
        self.pool.submit(self._evaluate, row, event)

    def cancel(self, cid):
        with self.lock:
            row = self.status(cid)
            if event := self.events.get(cid):
                event.set()
                return {"eval_id": cid, "state": row["state"], "cancel_requested": True}
            return {"eval_id": cid, "state": row["state"], "cancel_requested": False}

    def _evaluate(self, row, event):
        path = self._path(row["id"])
        try:
            if event.is_set():
                row["state"] = "cancelled"
            elif time.time() >= self.latest_start:
                row.update(state="timeout", error="latest_start_passed")
            else:
                row.update(state="running", started_at=time.time(), dev_score=None, proxy_score=None, delivery=None)
                artifact = stored_path(self.host, row["id"], row["identity"])
                for stage, limit, command in self.stages:
                    if event.is_set():
                        raise InterruptedError
                    row.update(stage=stage)
                    write_object(path, row)
                    result = self._run_stage(command(row, artifact), event, limit, self.host / f"{row['id']}-{stage}.log")
                    if stage == "score":
                        for key in ("dev_score", "proxy_score"):
                            value = result.get(key)
                            if (value is None and key == "proxy_score"):
                                continue
                            if type(value) not in (int, float) or not isfinite(value):
                                raise ValueError("invalid judge score")
                            row[key] = value
                    else:
                        row["delivery"] = result
                row["state"] = "scored"
        except InterruptedError:
            row.update(state="cancelled", error="cancelled")
        except TimeoutError:
            row.update(state="timeout", error="stage_timeout")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            row.update(state="error", error=f"{row.get('stage', 'eval')}_failed")
        finally:
            row["finished_at"] = time.time()
            with self.lock:
                self.events.pop(row["id"], None)
                write_object(path, row)

    def _run_stage(self, command, event, limit, log):
        deadline = time.monotonic() + min(limit, self.deadline - time.time())
        receipt = log.with_suffix(".receipt")
        receipt.unlink(missing_ok=True)
        with log.open("wb") as errors, receipt.open("wb") as output:
            command = ["/usr/bin/timeout", "--kill-after=3s", f"{limit}s", *command]
            with subprocess.Popen(command, stdout=output, stderr=errors, stdin=subprocess.DEVNULL,
                                  start_new_session=True) as proc:
                while proc.poll() is None:
                    if event.wait(.15) or time.monotonic() >= deadline:
                        # Timeout leads its own process group, including the scorer's namespace children.
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        if event.is_set():
                            raise InterruptedError
                        raise TimeoutError
                if proc.returncode in (124, 137):
                    raise TimeoutError
                if proc.returncode:
                    raise ValueError("judge stage rejected the candidate")
        return read_object(receipt, "judge stage receipt")

    def close(self):
        with self.lock:
            self.closed = True
            for event in self.events.values():
                event.set()
        self.pool.shutdown()
