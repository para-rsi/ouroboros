"""Live-only asynchronous Deep Research wrapper (Mac 18795 / web-research CLI)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from threading import Lock, Thread
import time
from uuid import uuid4

from integrations.gen2_ops._host import identifier, locked, read_object, write_object

from .progress import sanitize_line

DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
PROVIDER_MAP = {
    "auto": "gemini_dr",
    "gemini": "gemini_dr",
    "chatgpt": "chatgpt_dr",
    "gemini_dr": "gemini_dr",
    "chatgpt_dr": "chatgpt_dr",
    "chatgpt_pro": "chatgpt_pro",
}


class DeepResearchError(ValueError):
    def __init__(self, error_code: str, message: str, *, http_status: int = 400):
        super().__init__(message)
        self.error_code = error_code
        self.http_status = http_status
        self.message = message


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    return (slug[:40] or "topic")


def ensure_dr_dir(run_dir: Path) -> Path:
    dr_dir = Path(run_dir) / "dr"
    dr_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    return dr_dir


class DeepResearchManager:
    """Host-side async manager for `rsi dr`, enforcing replay off + run/daily/concurrency quotas."""

    def __init__(
        self,
        run_dir: Path,
        private_dir: Path,
        *,
        live: bool = False,
        web_research_bin: str | Path = DEFAULT_WEB_RESEARCH_BIN,
        max_per_run: int = 2,
        max_per_day: int = 4,
        max_concurrent: int = 1,
        daily_ledger_path: Path | None = None,
        clock=time.time,
        on_error=None,
    ):
        self.run_dir = Path(run_dir)
        self.private_dir = Path(private_dir)
        self.live = bool(live)
        self.web_research_bin = Path(web_research_bin)
        self.max_per_run = int(max_per_run)
        self.max_per_day = int(max_per_day)
        self.max_concurrent = int(max_concurrent)
        self.daily_ledger_path = Path(daily_ledger_path) if daily_ledger_path else (self.private_dir.parent / "_dr-daily-ledger.json")
        self.clock = clock
        self.on_error = on_error
        self.dr_dir = ensure_dr_dir(self.run_dir)
        self.jobs_dir = self.private_dir / "dr-jobs"
        self.jobs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = Lock()
        self._threads: dict[str, Thread] = {}

    def _job_private_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{identifier(job_id)}.json"

    def _job_public_dir(self, job_id: str) -> Path:
        return self.dr_dir / identifier(job_id)

    def _write_job(self, record: dict) -> None:
        job_id = record["job_id"]
        write_object(self._job_private_path(job_id), record)
        pub_dir = self._job_public_dir(job_id)
        pub_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        pub_status = pub_dir / "status.json"
        pub_status.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pub_status.chmod(0o644)

    def _all_jobs(self) -> list[dict]:
        rows = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                rows.append(read_object(path, "dr job"))
            except (OSError, ValueError):
                continue
        rows.sort(key=lambda r: float(r.get("created_at_epoch") or 0))
        return rows

    def _read_daily_count(self, day: str) -> int:
        if not self.daily_ledger_path.is_file():
            return 0
        try:
            doc = read_object(self.daily_ledger_path, "dr daily ledger")
        except (OSError, ValueError):
            return 0
        days = doc.get("days") if isinstance(doc.get("days"), dict) else {}
        entries = days.get(day)
        return len(entries) if isinstance(entries, list) else 0

    def _reserve_daily_slot(self, day: str, job_id: str) -> int:
        self.daily_ledger_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with locked(self.daily_ledger_path.with_suffix(".lock")):
            doc = {"days": {}}
            if self.daily_ledger_path.is_file():
                try:
                    loaded = read_object(self.daily_ledger_path, "dr daily ledger")
                    if isinstance(loaded.get("days"), dict):
                        doc = loaded
                except (OSError, ValueError):
                    doc = {"days": {}}
            entries = list(doc["days"].get(day) or [])
            if len(entries) >= self.max_per_day:
                raise DeepResearchError(
                    "dr_daily_quota_exceeded",
                    f"daily deep research quota reached ({len(entries)}/{self.max_per_day} for {day})",
                    http_status=429,
                )
            entries.append({"job_id": job_id, "run_id": self.run_dir.name, "ts_utc": _utc_iso(self.clock())})
            doc["days"][day] = entries
            write_object(self.daily_ledger_path, doc)
            return len(entries)

    def _record_error(self, code: str, message: str, *, http_status: int | None = None) -> None:
        if self.on_error is not None:
            self.on_error("dr", code, message, http_status=http_status)

    def submit(self, topic: str, *, provider: str = "auto") -> dict:
        if not self.live:
            raise DeepResearchError(
                "dr_disabled_in_replay",
                "mode=replay, deep research disabled",
                http_status=403,
            )
        clean_topic = str(topic or "").strip()
        if not clean_topic or len(clean_topic) > 4000:
            raise DeepResearchError("dr_invalid_topic", "deep research topic must be 1..4000 characters", http_status=400)
        raw_provider = str(provider or "auto").strip().lower()
        if raw_provider not in PROVIDER_MAP:
            raise DeepResearchError(
                "dr_invalid_provider",
                f"unsupported deep research provider: {provider} (expected auto|gemini|chatgpt)",
                http_status=400,
            )
        mapped_provider = PROVIDER_MAP[raw_provider]

        with self.lock:
            jobs = self._all_jobs()
            active = [j for j in jobs if j.get("status") in {"queued", "running"}]
            if len(active) >= self.max_concurrent:
                raise DeepResearchError(
                    "dr_concurrency_limit",
                    f"max concurrent deep research jobs reached ({len(active)}/{self.max_concurrent})",
                    http_status=429,
                )
            if len(jobs) >= self.max_per_run:
                raise DeepResearchError(
                    "dr_run_quota_exceeded",
                    f"per-run deep research quota reached ({len(jobs)}/{self.max_per_run})",
                    http_status=429,
                )
            now = float(self.clock())
            day = _utc_day(now)
            job_id = "dr-" + uuid4().hex[:12]
            self._reserve_daily_slot(day, job_id)
            pub_dir = self._job_public_dir(job_id)
            pub_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
            record = {
                "job_id": job_id,
                "status": "running",
                "topic": sanitize_line(clean_topic, max_len=240),
                "provider_requested": raw_provider,
                "provider": mapped_provider,
                "created_at_utc": _utc_iso(now),
                "created_at_epoch": round(now, 3),
                "finished_at_utc": None,
                "exit_code": None,
                "error": None,
                "stderr_snippet": None,
                "report_path": None,
                "output_dir": f"/inputs/gen2/dr/{job_id}",
                "host_output_dir": str(pub_dir),
            }
            self._write_job(record)

            thread = Thread(
                target=self._run_worker,
                args=(job_id, clean_topic, mapped_provider, pub_dir),
                name=f"gen2-dr-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()

        return {
            "ok": True,
            "job_id": job_id,
            "status": "running",
            "provider": mapped_provider,
            "output_dir": f"/inputs/gen2/dr/{job_id}",
        }

    def _run_worker(self, job_id: str, topic: str, mapped_provider: str, pub_dir: Path) -> None:
        slug = f"{job_id}-{_slugify(topic)}"
        cmd = [
            str(self.web_research_bin),
            "run",
            "--provider",
            mapped_provider,
            "--prompt",
            topic,
            "--slug",
            slug,
            "--remote-dir",
            str(pub_dir),
            "--wait",
            "--json",
        ]
        exit_code = None
        stdout_text = ""
        stderr_text = ""
        parsed = None
        error_msg = None
        status = "failed"
        report_container_path = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout_text, stderr_text = proc.communicate()
            exit_code = proc.returncode
            if stdout_text.strip():
                (pub_dir / "stdout.json").write_text(stdout_text, encoding="utf-8")
                (pub_dir / "stdout.json").chmod(0o644)
                try:
                    parsed = json.loads(stdout_text)
                except ValueError:
                    parsed = None
            if stderr_text.strip():
                (pub_dir / "stderr.log").write_text(sanitize_line(stderr_text, max_len=4000) + "\n", encoding="utf-8")
                (pub_dir / "stderr.log").chmod(0o644)
            if exit_code == 0 and (not isinstance(parsed, dict) or parsed.get("status", "done") == "done"):
                status = "done"
                # Locate report markdown inside pub_dir or from parsed gpu16_path
                md_files = sorted(pub_dir.glob("*.md"))
                if md_files:
                    report_container_path = f"/inputs/gen2/dr/{job_id}/{md_files[0].name}"
                elif isinstance(parsed, dict) and parsed.get("gpu16_path"):
                    gp = str(parsed["gpu16_path"])
                    if ":" in gp:
                        gp = gp.split(":", 1)[1]
                    src_file = Path(gp)
                    if src_file.is_file():
                        dest_file = pub_dir / src_file.name
                        if dest_file.resolve() != src_file.resolve():
                            dest_file.write_bytes(src_file.read_bytes())
                            dest_file.chmod(0o644)
                        report_container_path = f"/inputs/gen2/dr/{job_id}/{dest_file.name}"
                elif isinstance(parsed, dict) and parsed.get("report_markdown"):
                    rep = pub_dir / "report.md"
                    rep.write_text(str(parsed["report_markdown"]), encoding="utf-8")
                    rep.chmod(0o644)
                    report_container_path = f"/inputs/gen2/dr/{job_id}/report.md"
            else:
                if isinstance(parsed, dict) and parsed.get("error"):
                    error_msg = sanitize_line(str(parsed["error"]), max_len=300)
                elif stderr_text.strip():
                    error_msg = sanitize_line(stderr_text.strip().splitlines()[-1], max_len=300)
                else:
                    error_msg = f"web-research exited with code {exit_code}"
        except OSError as exc:
            exit_code = -1
            error_msg = sanitize_line(f"failed to launch web-research: {exc}", max_len=300)
            stderr_text = str(exc)

        stderr_snippet = sanitize_line(stderr_text, max_len=400) if stderr_text.strip() else None
        now = float(self.clock())
        with self.lock:
            try:
                record = read_object(self._job_private_path(job_id), "dr job")
            except (OSError, ValueError):
                record = {"job_id": job_id}
            record.update(
                status=status,
                finished_at_utc=_utc_iso(now),
                exit_code=exit_code,
                error=error_msg,
                stderr_snippet=stderr_snippet,
                report_path=report_container_path,
                remote_job_id=parsed.get("job_id") if isinstance(parsed, dict) else None,
            )
            self._write_job(record)
        if status != "done":
            self._record_error(
                "dr_job_failed",
                f"job={job_id} exit={exit_code} {error_msg or 'failed'}",
                http_status=502,
            )

    def wait_all(self, timeout: float = 10.0) -> None:
        for thread in list(self._threads.values()):
            thread.join(timeout=timeout)

    def status(self, job_id: str) -> dict:
        if not self.live:
            raise DeepResearchError(
                "dr_disabled_in_replay",
                "mode=replay, deep research disabled",
                http_status=403,
            )
        path = self._job_private_path(job_id)
        if not path.is_file():
            raise DeepResearchError("dr_job_not_found", f"unknown deep research job_id: {job_id}", http_status=404)
        record = read_object(path, "dr job")
        public = {k: v for k, v in record.items() if k != "host_output_dir"}
        if record.get("status") == "failed":
            return {
                "ok": False,
                "error_code": "dr_job_failed",
                "http_status": 502,
                "message": record.get("error") or "deep research job failed",
                **public,
            }
        return {"ok": True, **public}

    def list_jobs(self) -> dict:
        if not self.live:
            raise DeepResearchError(
                "dr_disabled_in_replay",
                "mode=replay, deep research disabled",
                http_status=403,
            )
        jobs = self._all_jobs()
        day = _utc_day(self.clock())
        active = sum(1 for j in jobs if j.get("status") in {"queued", "running"})
        public_jobs = [{k: v for k, v in j.items() if k != "host_output_dir"} for j in jobs]
        return {
            "ok": True,
            "jobs": public_jobs,
            "quota": {
                "run_used": len(jobs),
                "run_limit": self.max_per_run,
                "day_used": self._read_daily_count(day),
                "day_limit": self.max_per_day,
                "active": active,
                "max_concurrent": self.max_concurrent,
            },
        }
