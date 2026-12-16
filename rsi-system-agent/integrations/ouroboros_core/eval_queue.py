"""Host-side asynchronous candidate evaluation queue with sanitized slice/residual telemetry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from hashlib import sha256
import json, os, signal, subprocess, time
from math import isfinite
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4
from ._contracts import stored_path
from ._host import identifier, read_json_safe, read_object, redact_text, write_object
from .artifacts import Artifacts

ACTIVE, SCORE_SCHEMA_ERROR_EXIT_CODE, DELIVERY_DIAGNOSTIC_PREFIX = frozenset({"queued", "running"}), 42, "GEN2_DELIVERY_DIAGNOSTIC:"
SENSITIVE_RESIDUAL_KEYS = frozenset({"id", "row_id", "sample_id", "text", "prompt", "raw", "target", "label", "y_true", "ground_truth"})
ALLOWED_SLICE_METRICS = frozenset({"score", "loss", "rmse", "mae", "auc", "f1", "accuracy", "logloss", "count", "mean_err", "p95_err"})
ALLOWED_SLICE_LABELS = frozenset({"slice", "group", "bucket", "segment", "stratum", "fold", "class"})
class ScoreSchemaError(ValueError):
    pass
_cnum = lambda v: round(float(v), 6) if type(v) in (int, float) and isfinite(v) else None
def sanitize_error_slices(raw_slices, *, allowed_metrics=None) -> list[dict]:
    am = set(allowed_metrics) if allowed_metrics else ALLOWED_SLICE_METRICS
    return [c for item in (raw_slices[:16] if isinstance(raw_slices, list) else ()) if isinstance(item, dict) and (c := {kl: (redact_text(str(v or "").strip(), max_len=64) if (kl in ALLOWED_SLICE_LABELS or kl == "name") else _cnum(v)) for k, v in item.items() if (kl := str(k).strip().lower()) not in SENSITIVE_RESIDUAL_KEYS and ((kl in ALLOWED_SLICE_LABELS or kl == "name") or (kl in am and _cnum(v) is not None))})]
def sanitize_breakdown(raw_breakdown, *, allowed_metrics=None, allowed_salts=None) -> dict:
    out = {}
    for k, v in (list(raw_breakdown.items())[:32] if isinstance(raw_breakdown, dict) else ()):
        if str(k).strip().lower() not in SENSITIVE_RESIDUAL_KEYS:
            if (n := _cnum(v)) is not None:
                out[str(k)] = n
            elif isinstance(v, dict) and (sub := {sk: sv for sk, sv in ((sk, _cnum(sv)) for sk, sv in list(v.items())[:16]) if sv is not None}):
                out[str(k)] = sub
    return out
def summarize_residuals(per_sample_errors, *, expose_val_residuals: bool = False, top_k: int = 10) -> dict:
    if not (nums := sorted(float(v) for v in (per_sample_errors or ()) if type(v) in (int, float) and isfinite(v))):
        return {}
    n, q = len(nums), lambda p: round(nums[min(len(nums) - 1, max(0, int(round(p * (len(nums) - 1)))))], 6)
    return {"count": n, "mean": round(sum(nums) / n, 6), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": round(nums[-1], 6), **({"top_errors": [round(v, 6) for v in nums[-max(1, int(top_k)):][::-1]]} if expose_val_residuals else {})}
def build_eval_telemetry(result: dict, *, eval_wall_sec: float = 0.0, vram_peak=(None, None), telemetry_config=None) -> dict:
    out = {"eval_wall_sec": round(max(0.0, float(eval_wall_sec)), 3), **({"vram_peak_mib": list(vram_peak)} if vram_peak != (None, None) else {})}
    if isinstance(result, dict):
        for k, v in (("error_slices", sanitize_error_slices(result.get("error_slices"))), ("breakdown", sanitize_breakdown(result.get("breakdown"))), ("residual_summary", summarize_residuals(result["residuals"]) if isinstance(result.get("residuals"), list) else {})):
            if v:
                out[k] = v
    return out
sanitize_public_telemetry = lambda telem, *, telemetry_config=None: build_eval_telemetry(telem or {}, eval_wall_sec=float((telem or {}).get("eval_wall_sec") or 0.0), telemetry_config=telemetry_config)
def parse_public_delivery_diagnostic(raw: object, *, max_len: int = 240) -> dict | str | None:
    for line in str(raw or "").splitlines():
        if DELIVERY_DIAGNOSTIC_PREFIX in line:
            part = line.split(DELIVERY_DIAGNOSTIC_PREFIX, 1)[1].strip()
            try:
                if isinstance(obj := json.loads(part), dict):
                    return {k: (redact_text(str(v), max_len=max_len) if isinstance(v, str) else v) for k, v in obj.items() if k not in SENSITIVE_RESIDUAL_KEYS}
            except ValueError:
                return redact_text(part, max_len=max_len) or None
    return None
class EvalQueue:
    def __init__(self, host, work, ruler, deadline, stages=(), *, concurrency=2, queue_limit=32, telemetry_config=None, submission_end=None, eval_intake_margin=30.0, companion_stage_seconds=0):
        self.host, self.work, self.ruler, self.deadline, self.stages = Path(host), Path(work), ruler, float(deadline), tuple(stages or ())
        self.queue_limit, self.telemetry_config, self.submission_end, self.intake_margin, self.companion_stage_seconds = int(queue_limit), telemetry_config, submission_end, max(0.0, float(eval_intake_margin or 0.0)), int(companion_stage_seconds or 0)
        self.drain_deadline = max(self.deadline, float(submission_end) - 30.0) if submission_end is not None else self.deadline
        self.dir, self.artifacts, self._lock, self._intake_closed, self._futures, self.events = self.host / "eval", Artifacts(self.host), Lock(), False, {}, {}
        self.dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(concurrency)), thread_name_prefix="gen2-eval")
    intake_status = lambda self, now=None: {"eval_intake_open": (cur := time.time() if now is None else float(now)) < (cl := self.deadline - self.intake_margin) and not self._intake_closed, "eval_intake_closes_at": cl, "eval_intake_closes_in_sec": max(0.0, round(cl - cur, 1))}
    stop_intake = lambda self: setattr(self, "_intake_closed", True)
    _row_path = lambda self, cid: self.dir / f"{identifier(str(cid), 'eval_id')}.json"
    rows = lambda self: [r for p in sorted(self.dir.glob("*.json")) if isinstance(r := read_json_safe(p), dict)]
    def status(self, cid: str) -> dict:
        if not (p := self._row_path(cid)).is_file():
            raise ValueError(f"unknown eval id: {cid}")
        row, now = read_object(p, "eval row"), time.time()
        if row.get("state") == "queued" and row.get("queued_at"):
            row["queue_wait_sec"] = round(max(0.0, now - float(row["queued_at"])), 2)
        elif row.get("state") == "running" and row.get("started_at"):
            row["elapsed_sec"] = round(max(0.0, now - float(row["started_at"])), 2)
        return row
    def submit(self, request: dict) -> dict:
        now = time.time()
        if not self.intake_status(now)["eval_intake_open"]:
            raise PermissionError("eval intake window is closed")
        if not (artifact := str(request.get("artifact") or "").strip()):
            raise ValueError("artifact path is required")
        frozen, req_cap = None, {**request, **({"entry": Path(artifact).name} if not request.get("entry") and (self.work / artifact).is_file() else {})}
        if (self.stages or (self.work / artifact).exists()) and req_cap.get("entry"):
            frozen = self.artifacts.capture(self.work, req_cap, self.ruler if isinstance(self.ruler, (list, tuple, str, int, float)) else "callable", now + 600.0)
        cid = frozen["id"] if frozen is not None else ("eval-" + uuid4().hex[:10])
        rp = self._row_path(cid)
        with self._lock:
            if frozen is not None and rp.is_file():
                ex = read_object(rp, "eval row")
                return {"ok": True, "id": cid, "eval_id": cid, "state": ex.get("state"), "deduplicated": True, "queued_at": ex.get("queued_at", now)}
            if sum(1 for r in self.rows() if r.get("state") in ACTIVE) >= self.queue_limit:
                raise RuntimeError("eval queue full")
            r_meta = {"metric": self.ruler[0], "fold": self.ruler[1], "seed": self.ruler[2]} if isinstance(self.ruler, (list, tuple)) and len(self.ruler) >= 3 else {}
            row = {**(frozen or {"identity": sha256(f"{cid}:{artifact}".encode()).hexdigest()[:16], "oof": None, "test_pred": None}), "id": cid, "artifact": artifact, "label": redact_text(str(request.get("label") or ""), max_len=120), "note": str(request.get("note") or "")[:2000], **r_meta, "state": "queued", "queued_at": now, "started_at": None, "finished_at": None, "queue_wait_sec": 0.0, "elapsed_sec": None, "dev_score": None, "proxy_score": None, "delivery": None, "telemetry": {}, "error": None}
            write_object(rp, row)
            ev = self.events[cid] = Event()
            self._futures[cid] = self._pool.submit(self._run, cid, request, ev)
        return {"ok": True, "id": cid, "eval_id": cid, "state": "queued", "deduplicated": False, "queued_at": now}
    def _run_stage(self, cmd, event: Event, limit: float, log: Path, *, stage: str) -> dict:
        if isinstance(cmd, dict):
            return cmd
        dl, receipt = time.monotonic() + min(float(limit), max(1.0, self.drain_deadline - time.time())), log.with_suffix(".receipt")
        receipt.unlink(missing_ok=True)
        with log.open("wb") as ef, receipt.open("wb") as of, subprocess.Popen(list(cmd), stdout=of, stderr=ef, stdin=subprocess.DEVNULL, start_new_session=True) as proc:
            while proc.poll() is None:
                if event.wait(0.1) or time.monotonic() >= dl:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise InterruptedError() if event.is_set() else TimeoutError("stage_timeout")
            if proc.returncode in (124, 137):
                raise TimeoutError("stage_timeout")
            if stage == "score" and proc.returncode == SCORE_SCHEMA_ERROR_EXIT_CODE:
                raise ScoreSchemaError("score_schema_error")
            if proc.returncode != 0:
                raise RuntimeError(f"{stage}_failed (rc={proc.returncode})")
        if not (raw := receipt.read_text(encoding="utf-8", errors="replace").strip()) or not isinstance(res := json.loads(raw.splitlines()[-1]), dict):
            raise RuntimeError(f"{stage}_invalid_receipt")
        return res
    def _run(self, cid: str, request: dict, event: Event) -> None:
        with self._lock:
            row = read_object(self._row_path(cid), "eval row")
            if row.get("state") == "cancelled" or event.is_set():
                return self.events.pop(cid, None) and None
            t0 = time.time()
            row.update({"state": "running", "started_at": t0, "queue_wait_sec": round(max(0.0, t0 - float(row.get("queued_at") or t0)), 2)})
            write_object(self._row_path(cid), row)
        cur_stage = "eval"
        try:
            if self.stages:
                art, dev_sc, proxy_sc, delivery_res, telem = (stored_path(self.host, row["id"], row["identity"]) if isinstance(row.get("identity"), dict) else (self.work / row["artifact"])), None, None, None, {}
                for stage, limit, cmd_fn in self.stages:
                    cur_stage = stage
                    if event.is_set():
                        raise InterruptedError()
                    lim = float(limit) + (self.companion_stage_seconds if stage == "delivery" and row.get("artifact_bytes", 0) >= 100 * 1024**2 else 0)
                    with self._lock:
                        row["stage"] = stage
                        write_object(self._row_path(cid), row)
                    st0 = time.monotonic()
                    res, wall = self._run_stage(cmd_fn(row, art), event, lim, self.host / f"{cid}-{stage}.log", stage=stage), time.monotonic() - st0
                    if stage == "score":
                        if type(sc := res.get("dev_score")) not in (int, float) or not isfinite(sc):
                            raise ScoreSchemaError(f"non-finite dev_score: {sc!r}")
                        dev_sc, proxy_sc, telem = float(sc), _cnum(res.get("proxy_score")), build_eval_telemetry(res, eval_wall_sec=wall, telemetry_config=self.telemetry_config)
                    else:
                        delivery_res, telem["probe_wall_sec"] = res, round(max(0.0, wall), 4)
                t1 = time.time()
                upd = {"state": "scored", "finished_at": t1, "elapsed_sec": round(max(0.0, t1 - t0), 2), "dev_score": dev_sc, "proxy_score": proxy_sc, "delivery": delivery_res, "telemetry": telem, "artifact_sha256": row["identity"].get("sha256") if isinstance(row.get("identity"), dict) else None, "error": None}
            else:
                res = self.ruler(request, cid) if callable(self.ruler) else self.ruler.evaluate(request)
                t1, sc = time.time(), res.get("dev_score")
                if sc is not None and (type(sc) not in (int, float) or not isfinite(sc)):
                    raise ScoreSchemaError(f"non-finite dev_score: {sc!r}")
                upd = {"state": "scored" if sc is not None else "failed", "finished_at": t1, "elapsed_sec": round(max(0.0, t1 - t0), 2), "dev_score": float(sc) if sc is not None else None, "proxy_score": _cnum(res.get("proxy_score")), "delivery": res.get("delivery"), "telemetry": build_eval_telemetry(res, eval_wall_sec=t1 - t0, telemetry_config=self.telemetry_config), "artifact_sha256": res.get("artifact_sha256") or (row["identity"].get("sha256") if isinstance(row.get("identity"), dict) else None), "error": res.get("error")}
        except InterruptedError:
            upd = {"state": "cancelled", "finished_at": time.time(), "error": "cancelled"}
        except TimeoutError:
            upd = {"state": "timeout", "finished_at": time.time(), "elapsed_sec": round(max(0.0, time.time() - t0), 2), "error": "stage_timeout"}
        except Exception as exc:
            err_msg = redact_text(str(exc), max_len=400)
            if cur_stage == "delivery" and (lp := self.host / f"{cid}-delivery.log").is_file() and (diag := parse_public_delivery_diagnostic(lp.read_text(encoding="utf-8", errors="replace"))):
                err_msg = f"delivery_failed: {diag}"
            upd = {"state": "failed", "finished_at": time.time(), "elapsed_sec": round(max(0.0, time.time() - t0), 2), "error": err_msg}
        finally:
            with self._lock:
                self.events.pop(cid, None)
                if (row := read_object(self._row_path(cid), "eval row")).get("state") != "cancelled":
                    row.update(upd)
                    write_object(self._row_path(cid), row)
    def cancel(self, cid: str) -> dict:
        with self._lock:
            row = read_object(self._row_path(cid), "eval row")
            if row.get("state") not in ACTIVE:
                return {"ok": False, "id": cid, "state": row.get("state")}
            if ev := self.events.get(cid):
                ev.set()
            row.update({"state": "cancelled", "finished_at": time.time()})
            write_object(self._row_path(cid), row)
            if fut := self._futures.get(cid):
                fut.cancel()
        return {"ok": True, "id": cid, "state": "cancelled"}
    def close(self, *, wait_until: float | None = None, on_tick=None) -> None:
        self.stop_intake()
        if wait_until is not None:
            while time.time() < wait_until and any(r.get("state") in ACTIVE for r in self.rows()):
                on_tick and on_tick()
                time.sleep(0.2)
        self._pool.shutdown(wait=False)
