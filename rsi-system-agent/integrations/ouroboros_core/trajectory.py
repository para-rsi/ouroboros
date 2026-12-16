"""Assemble redacted trajectory bundles from run sessions, relay logs, and diffs."""
from contextlib import suppress
import difflib, json, shutil
from pathlib import Path
from ._host import atomic_text, redact_text, utc_iso, write_object

TEXT_DIFF_SUFFIXES = frozenset({".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"})
MAX_DIFF_FILE_BYTES, MAX_DIFF_OUTPUT_BYTES = 256 * 1024, 512 * 1024
SAFE_RELAY_FIELDS = ("ts", "route", "model", "status", "input_tokens", "output_tokens", "cached_tokens", "cost_usd", "latency_ms", "error")
def _collect_sessions(run_dir: Path, out_dir: Path, private_roots=()) -> list[str]:
    sdir, copied = Path(run_dir) / "work/.pi/sessions", []
    for p in (sorted(sdir.rglob("*.jsonl")) if sdir.is_dir() else ()):
        rel = p.relative_to(sdir)
        atomic_text(Path(out_dir) / "sessions" / rel, redact_text(p.read_text(encoding="utf-8", errors="replace"), private_roots=private_roots), mode=0o644), copied.append(rel.as_posix())
    return copied
def _collect_relay(private_dir: Path, out_dir: Path) -> int:
    if not (src := Path(private_dir) / "model_audit.jsonl").is_file() and not (src := Path(private_dir) / "MODEL_RELAY.jsonl").is_file():
        return 0
    rows = []
    for ln in src.read_text(encoding="utf-8", errors="replace").splitlines():
        with suppress(ValueError):
            if isinstance(obj := json.loads(ln), dict):
                rows.append({k: obj[k] for k in SAFE_RELAY_FIELDS if k in obj})
    atomic_text(Path(out_dir) / "relay.jsonl", "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), mode=0o644)
    return len(rows)
_text_tree = lambda root: {p.relative_to(Path(root)).as_posix(): p.read_text(encoding="utf-8", errors="replace") for p in sorted(Path(root).rglob("*")) if p.is_file() and not p.is_symlink() and p.suffix.lower() in TEXT_DIFF_SUFFIXES and p.stat().st_size <= MAX_DIFF_FILE_BYTES} if Path(root).is_dir() else {}
def _gen_diffs(before: Path, after: Path, private_roots=()) -> str:
    a, b, chunks, total = _text_tree(before), _text_tree(after), [], 0
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            diff = redact_text("".join(difflib.unified_diff((a.get(k) or "").splitlines(keepends=True), (b.get(k) or "").splitlines(keepends=True), fromfile=f"a/{k}", tofile=f"b/{k}")), private_roots=private_roots)
            if total + len(diff) > MAX_DIFF_OUTPUT_BYTES:
                chunks.append("\n# diff truncated\n")
                break
            chunks.append(diff)
            total += len(diff)
    return "".join(chunks)
def assemble_trajectory(run_dir: Path, private_dir: Path, *, out_dir: Path | None = None, reason: str = "completed", seed_dir: Path | None = None) -> dict:
    rd, pd = Path(run_dir), Path(private_dir)
    (dest := Path(out_dir) if out_dir is not None else (rd / "trajectory")).mkdir(parents=True, exist_ok=True)
    sessions, relay_rows = _collect_sessions(rd, dest, private_roots=(pd,)), _collect_relay(pd, dest)
    if seed_dir and Path(seed_dir).is_dir() and (rd / "work").is_dir() and (dt := _gen_diffs(Path(seed_dir), rd / "work", private_roots=(pd,))):
        atomic_text(dest / "work.diff", dt, mode=0o644)
    [shutil.copy2(rd / n, dest / n) for n in ("BOARD_SUMMARY.json", "FINAL_SELECTION_RECEIPT.json", "RUN_MANIFEST.json") if (rd / n).is_file()]
    manifest = {"schema_version": "gen2_trajectory_v1", "run_id": rd.name, "reason": reason, "assembled_at": utc_iso(), "sessions": sessions, "relay_rows": relay_rows}
    write_object(dest / "TRAJECTORY_MANIFEST.json", manifest, mode=0o644)
    return manifest
archive_trajectory, _collect_pi_sessions = assemble_trajectory, _collect_sessions
