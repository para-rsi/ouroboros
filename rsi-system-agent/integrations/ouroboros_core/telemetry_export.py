"""Export ModelRelay JSONL usage rows into Pi-compatible session telemetry files."""
from contextlib import suppress
from hashlib import sha256
import json, os, time
from pathlib import Path
from ._host import locked, utc_iso

DEFAULT_TELEMETRY_PI_SESSIONS_DIR = Path("/mnt/zt/disk4/.telemetry/pi-sessions")
TELEMETRY_DIR_ENV, DEFAULT_CWD_FALLBACK = "GEN2_TELEMETRY_PI_SESSIONS_DIR", "/workspace"
_POOL_PROVIDERS = {"subscription": "openai-codex", "personal": "phanthy_local_api", "rsi_api": "phanrouter"}
def default_telemetry_dir() -> Path:
    for key in (TELEMETRY_DIR_ENV, "GEN2_TELEMETRY_DIR"):
        if s := (os.environ.get(key) or "").strip():
            return Path(s).expanduser()
    return DEFAULT_TELEMETRY_PI_SESSIONS_DIR
safe_run_id = lambda run_id: "".join(c if c.isalnum() or c in "._-" else "_" for c in str(run_id or "run")).strip("._")[:100] or "run"
normalize_model = lambda model: str(model or "unknown").strip().split("/", 1)[-1]
def resolve_provider(row: dict) -> str:
    if p := row.get("provider"):
        return str(p)
    if pool := str(row.get("pool") or row.get("upstream_pool") or "").strip().lower():
        return _POOL_PROVIDERS.get(pool, pool)
    m = str(row.get("model") or "").lower()
    return "anthropic" if "claude" in m else ("google" if "gemini" in m else "openai")
def extract_pi_usage(row: dict) -> dict:
    u = row.get("usage") if isinstance(row.get("usage"), dict) else row
    raw_in, out, cache = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0), int(u.get("cached_input_tokens") or u.get("cached_tokens") or 0)
    writes = int(u.get("cache_write_input_tokens") or u.get("cache_creation_input_tokens") or u.get("cache_write_tokens") or 0)
    uncached = max(0, raw_in - cache - writes)
    return {"input": uncached, "output": out, "cacheRead": cache, "cacheWrite": writes, "reasoning": 0, "totalTokens": uncached + out + cache + writes, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": round(float(row.get("cost_usd") or 0.0), 6), "totalFromProvider": False}}
deterministic_entry_id = lambda run_id, idx, row: sha256(f"{run_id}:{idx}:{row.get('ts')}:{row.get('request_id')}:{row.get('model')}".encode("utf-8")).hexdigest()[:16]
build_session_header = lambda run_id, *, cwd=DEFAULT_CWD_FALLBACK, ts=None: {"type": "session", "version": 3, "id": safe_run_id(run_id), "timestamp": utc_iso(ts), "cwd": cwd}
def relay_row_to_pi_record(run_id: str, idx: int, row: dict) -> dict:
    ts = float(row.get("ts") or time.time())
    return {"type": "message", "id": deterministic_entry_id(run_id, idx, row), "parentId": None, "timestamp": utc_iso(ts), "message": {"role": "assistant", "content": [], "provider": resolve_provider(row), "model": normalize_model(row.get("model")), "usage": extract_pi_usage(row), "stopReason": "error" if row.get("error") else "stop", "timestamp": int(ts * 1000)}}
def iter_relay_jsonl_rows(paths):
    for raw in ([paths] if isinstance(paths, (str, Path)) else list(paths or ())):
        if (p := Path(raw)).is_file():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                with suppress(ValueError):
                    if line.strip() and isinstance(obj := json.loads(line), dict):
                        yield obj
class PiTelemetryExporter:
    def __init__(self, run_id: str, *, out_dir: Path | None = None, export_dir: Path | None = None, run_dir: Path | None = None, cwd: str = DEFAULT_CWD_FALLBACK):
        dest = export_dir if export_dir is not None else out_dir
        self.run_id, self.out_dir, self.run_dir, self.cwd = safe_run_id(run_id), Path(dest) if dest is not None else default_telemetry_dir(), (Path(run_dir) if run_dir else None), cwd
        self.session_path, self.lock_path, self._seen, self._count = self.out_dir / f"{self.run_id}.jsonl", self.out_dir / f".{self.run_id}.lock", set(), 0
    def append_row(self, row: dict) -> bool:
        with locked(self.lock_path):
            self.out_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            if not self.session_path.is_file():
                self.session_path.write_text(json.dumps(build_session_header(self.run_id, cwd=self.cwd)) + "\n", encoding="utf-8"), self.session_path.chmod(0o600)
            elif not self._seen:
                ids = [str(o["id"]) for o in iter_relay_jsonl_rows(self.session_path) if o.get("type") == "message" and o.get("id")]
                self._seen.update(ids)
                self._count = len(ids)
            if (rec := relay_row_to_pi_record(self.run_id, self._count, row))["id"] in self._seen:
                return False
            with self.session_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self._seen.add(rec["id"])
            self._count += 1
            return True
    record = append_row
    sync_from_jsonl = lambda self, relay_jsonl: sum(1 for row in iter_relay_jsonl_rows(relay_jsonl) if self.append_row(row))
def sync_relay_rows_to_pi_session(run_id: str, relay_source, *, out_dir: Path | None = None, export_dir: Path | None = None, run_dir: Path | None = None, cwd: str = DEFAULT_CWD_FALLBACK, dry_run: bool = False) -> dict:
    exp = PiTelemetryExporter(run_id, out_dir=out_dir, export_dir=export_dir, run_dir=run_dir, cwd=str(run_dir) if run_dir is not None else cwd)
    rows, existed = (list(iter_relay_jsonl_rows(relay_source)) if isinstance(relay_source, (str, Path)) else list(relay_source)), exp.session_path.is_file()
    existing_ids = {str(o["id"]) for o in iter_relay_jsonl_rows(exp.session_path) if o.get("type") == "message" and o.get("id")} if existed else set()
    base = {"ok": True, "run_id": exp.run_id, "path": str(exp.session_path), "target": str(exp.session_path), "existing": len(existing_ids)}
    if not rows:
        return {**base, "added": 0, "written": 0, "total": len(existing_ids), "total_records": len(existing_ids), "action": "skip_empty"}
    if dry_run:
        added = sum(1 for i, r in enumerate(rows) if deterministic_entry_id(exp.run_id, len(existing_ids) + i, r) not in existing_ids)
        return {**base, "added": added, "written": added, "total": len(existing_ids) + added, "total_records": len(existing_ids) + added, "action": "would_create" if not existed else ("would_append" if added else "unchanged")}
    added = sum(1 for r in rows if exp.append_row(r))
    return {**base, "added": added, "written": added, "total": exp._count, "total_records": exp._count, "action": "created" if (not existed and added) else ("appended" if added else "unchanged")}
