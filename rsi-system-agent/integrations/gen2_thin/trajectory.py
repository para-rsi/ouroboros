"""Guaranteed durable post-run trajectory archive assembled before container cleanup."""

from __future__ import annotations

from contextlib import suppress
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import time

from ._host import read_object, write_object

from .progress import SECRET_RE, _delivery_label, sanitize_line

TEXT_DIFF_SUFFIXES = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".md", ".txt", ".c", ".cu", ".h"}
MAX_DIFF_FILE_BYTES = 256 * 1024
MAX_DIFF_OUTPUT_BYTES = 128 * 1024
SAFE_RELAY_FIELDS = (
    "timestamp",
    "request_started_at",
    "method",
    "path",
    "status",
    "elapsed_ms",
    "request_bytes",
    "response_bytes",
    "attempts",
    "error",
    "upstream_mode",
    "requested_model",
    "upstream_model",
    "upstream_response_id",
    "stream_complete",
    "usage",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _redact_multiline(text: str) -> str:
    return SECRET_RE.sub("[REDACTED]", text)


def _copy_sanitized_jsonl(source: Path, dest: Path) -> int:
    if not source.is_file():
        dest.write_text("", encoding="utf-8")
        return 0
    count = 0
    with source.open("r", encoding="utf-8", errors="replace") as src, dest.open("w", encoding="utf-8") as dst:
        for line in src:
            cleaned = _redact_multiline(line)
            dst.write(cleaned)
            if cleaned.strip():
                count += 1
    return count


def _collect_pi_sessions(work_dir: Path, dest: Path, context=None) -> int:
    sessions_root = work_dir / ".pi/sessions"
    files = sorted(sessions_root.rglob("*.jsonl")) if sessions_root.is_dir() else []
    count = 0
    index = []
    with dest.open("w", encoding="utf-8") as dst:
        if context:
            for gen in context["generations"]:
                sid = gen["session_id"]
                matches = [p for p in files if not p.is_symlink() and
                           (p.stem == sid or p.stem.endswith("_" + sid))]
                row = dict(generation=gen["generation"], session_id=sid,
                           start_line=count + 1, line_count=0, missing=len(matches) != 1)
                index.append(row)
                if row["missing"]:
                    continue
                with matches[0].open(encoding="utf-8", errors="replace") as src:
                    for line in src:
                        dst.write(_redact_multiline(line).rstrip("\n") + "\n")
                        row["line_count"] += 1
                        count += 1
                row["missing"] = not row["line_count"]
            write_object(dest.with_name("session-index.json"),
                         dict(run_id=context["run_id"], generations=index))
            return count
        for session_file in files:
            if session_file.is_symlink() or not session_file.is_file():
                continue
            with session_file.open("r", encoding="utf-8", errors="replace") as src:
                for line in src:
                    dst.write(_redact_multiline(line))
                    if line.strip():
                        count += 1
    return count


def _collect_relay_summary(source: Path, dest: Path) -> dict:
    totals = {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "errors": 0,
        "by_model": {},
    }
    if not source.is_file():
        dest.write_text("", encoding="utf-8")
        return totals
    with source.open("r", encoding="utf-8", errors="replace") as src, dest.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            safe = {k: row.get(k) for k in SAFE_RELAY_FIELDS if k in row}
            model_key = str(safe.get("upstream_model") or safe.get("requested_model") or "unknown")
            bucket = totals["by_model"].setdefault(
                model_key,
                {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "errors": 0},
            )
            if safe.get("error"):
                safe["error"] = sanitize_line(str(safe["error"]), max_len=120)
                totals["errors"] += 1
                bucket["errors"] += 1
            totals["requests"] += 1
            bucket["requests"] += 1
            usage = safe.get("usage")
            if isinstance(usage, dict):
                in_t = int(usage.get("input_tokens") or 0)
                out_t = int(usage.get("output_tokens") or 0)
                cached_t = int(usage.get("cached_input_tokens") or 0)
                totals["input_tokens"] += in_t
                totals["output_tokens"] += out_t
                totals["cached_input_tokens"] += cached_t
                bucket["input_tokens"] += in_t
                bucket["output_tokens"] += out_t
                bucket["cached_input_tokens"] += cached_t
            dst.write(json.dumps(safe, ensure_ascii=False) + "\n")
    return totals


def _collect_eval_ledger(private_dir: Path, dest: Path) -> list[dict]:
    eval_dir = private_dir / "host/eval"
    rows = []
    if eval_dir.is_dir():
        for path in eval_dir.glob("*.json"):
            with suppress(OSError, ValueError):
                rows.append(read_object(path, "eval receipt"))
    rows.sort(key=lambda r: float(r.get("queued_at") or 0))
    safe_keys = ("id", "state", "stage", "metric", "fold", "seed", "dev_score", "proxy_score",
                 "delivery", "telemetry", "error", "note", "queued_at", "started_at", "finished_at", "identity")
    sanitized = []
    with dest.open("w", encoding="utf-8") as dst:
        for row in rows:
            clean = {k: row.get(k) for k in safe_keys if k in row}
            if clean.get("note"):
                clean["note"] = sanitize_line(str(clean["note"]), max_len=300)
            sanitized.append(clean)
            dst.write(json.dumps(clean, ensure_ascii=False) + "\n")
    return sanitized


def _read_text_tree(root: Path) -> dict[str, list[str]]:
    if not root.exists():
        return {}
    if root.is_file():
        if root.suffix.lower() not in TEXT_DIFF_SUFFIXES or root.stat().st_size > MAX_DIFF_FILE_BYTES:
            return {}
        return {root.name: root.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)}
    result = {}
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.is_symlink():
            continue
        if file.suffix.lower() not in TEXT_DIFF_SUFFIXES:
            continue
        try:
            if file.stat().st_size > MAX_DIFF_FILE_BYTES:
                continue
            rel = file.relative_to(root).as_posix()
            result[rel] = file.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        except OSError:
            continue
    return result


def _generate_candidate_diffs(private_dir: Path, eval_rows: list[dict], t0_id: str | None, diffs_dir: Path) -> dict[str, str]:
    diffs_dir.mkdir(parents=True, exist_ok=True)
    promoted = private_dir / "host/promoted"
    base_tree = _read_text_tree(promoted / t0_id) if t0_id and (promoted / t0_id).exists() else {}
    summaries = {}
    for row in eval_rows:
        cid = str(row.get("id") or "")
        if not cid or cid == t0_id:
            continue
        cand_root = promoted / cid
        if not cand_root.exists():
            continue
        cand_tree = _read_text_tree(cand_root)
        all_files = sorted(set(base_tree) | set(cand_tree))
        chunks = []
        changed_files = 0
        total_bytes = 0
        truncated = False
        for rel in all_files:
            before = base_tree.get(rel, [])
            after = cand_tree.get(rel, [])
            if before == after:
                continue
            changed_files += 1
            diff_lines = list(difflib.unified_diff(
                before, after, fromfile=f"t0/{rel}", tofile=f"{cid[:14]}/{rel}", n=3
            ))
            text = _redact_multiline("".join(diff_lines))
            encoded_len = len(text.encode("utf-8"))
            if total_bytes + encoded_len > MAX_DIFF_OUTPUT_BYTES:
                truncated = True
                remaining = max(0, MAX_DIFF_OUTPUT_BYTES - total_bytes)
                if remaining > 0:
                    chunks.append(text[:remaining] + "\n... [diff truncated]\n")
                break
            chunks.append(text)
            total_bytes += encoded_len
        diff_file = diffs_dir / f"{cid}.diff"
        body = "".join(chunks) if chunks else "# No text changes relative to T0.\n"
        diff_file.write_text(body, encoding="utf-8")
        summaries[cid] = f"{changed_files} file(s)" + (" (truncated)" if truncated else "")
    return summaries


def _read_degradations(private_dir: Path) -> list[dict]:
    ledger = private_dir / "LEDGER.jsonl"
    if not ledger.is_file():
        return []
    out = []
    for line in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        with suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict):
                out.append(row)
    return out


def _fmt_ts(ts) -> str:
    if not isinstance(ts, (int, float)):
        return "-"
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def assemble_trajectory(
    run_dir: Path,
    private_dir: Path,
    *,
    research_stop: str | None = None,
    task: str | None = None,
    started_at: float | None = None,
) -> dict:
    """Assemble durable <run_dir>/trajectory/ archive regardless of exit reason."""
    run_dir = Path(run_dir)
    private_dir = Path(private_dir)
    traj_dir = run_dir / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)

    run_state = {}
    if (private_dir / "RUN.json").is_file():
        with suppress(OSError, ValueError):
            run_state = read_object(private_dir / "RUN.json", "run state")

    board = {}
    for candidate in (run_dir / "BOARD_SUMMARY.json", private_dir / "BOARD_SUMMARY.json"):
        if candidate.is_file():
            with suppress(OSError, ValueError):
                board = read_object(candidate, "board summary")
                break

    seal = None
    seal_src = private_dir / "host/FINAL_SELECTION_RECEIPT.json"
    if seal_src.is_file():
        with suppress(OSError, ValueError):
            seal = read_object(seal_src, "final selection receipt")
        shutil.copy2(seal_src, traj_dir / "FINAL_SELECTION_RECEIPT.json")

    if board:
        write_object(traj_dir / "BOARD_SUMMARY.json", board)

    context_path = private_dir / "CONTEXT.json"
    context = read_object(context_path, "context") if context_path.is_file() else None
    session_lines = _collect_pi_sessions(run_dir / "work", traj_dir / "pi-session.jsonl", context)
    pi_event_lines = _copy_sanitized_jsonl(private_dir / "pi.log", traj_dir / "pi-events.jsonl")

    live_log_src = run_dir / "LIVE_PROGRESS.log"
    live_log_dst = traj_dir / "LIVE_PROGRESS.log"
    if live_log_src.is_file():
        live_log_dst.write_text(_redact_multiline(live_log_src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    else:
        live_log_dst.write_text("", encoding="utf-8")

    eval_rows = _collect_eval_ledger(private_dir, traj_dir / "eval-ledger.jsonl")
    relay_totals = _collect_relay_summary(private_dir / "model-relay.jsonl", traj_dir / "model-relay-summary.jsonl")

    # Archive owner steering inbox (INBOX.md + notes.jsonl)
    inbox_dir = run_dir / "inbox"
    for fname in ("INBOX.md", "notes.jsonl"):
        src = inbox_dir / fname
        if src.is_file() and not src.is_symlink():
            (traj_dir / fname).write_text(_redact_multiline(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")

    # Archive completed Deep Research artifacts under trajectory/dr/
    dr_dir = run_dir / "dr"
    if dr_dir.is_dir():
        dr_dest = traj_dir / "dr"
        for job_dir in sorted(dr_dir.iterdir()):
            if not job_dir.is_dir() or job_dir.is_symlink():
                continue
            target_job = dr_dest / job_dir.name
            target_job.mkdir(parents=True, exist_ok=True)
            for item in sorted(job_dir.iterdir()):
                if item.is_symlink():
                    continue
                if item.is_file():
                    if item.suffix.lower() in {".md", ".txt", ".json", ".log"}:
                        (target_job / item.name).write_text(
                            _redact_multiline(item.read_text(encoding="utf-8", errors="replace")),
                            encoding="utf-8",
                        )
                    else:
                        shutil.copy2(item, target_job / item.name)
                elif item.is_dir():
                    sub_dest = target_job / item.name
                    sub_dest.mkdir(parents=True, exist_ok=True)
                    for sub_item in sorted(item.iterdir()):
                        if sub_item.is_file() and not sub_item.is_symlink():
                            if sub_item.suffix.lower() in {".md", ".txt", ".json", ".log"}:
                                (sub_dest / sub_item.name).write_text(
                                    _redact_multiline(sub_item.read_text(encoding="utf-8", errors="replace")),
                                    encoding="utf-8",
                                )
                            else:
                                shutil.copy2(sub_item, sub_dest / sub_item.name)

    # Archive COST_SUMMARY.json if present
    cost_src = run_dir / "COST_SUMMARY.json"
    if cost_src.is_file() and not cost_src.is_symlink():
        shutil.copy2(cost_src, traj_dir / "COST_SUMMARY.json")

    notes_src = run_dir / "work/NOTES.md"
    notes_dst = traj_dir / "NOTES.md"
    if notes_src.is_file() and not notes_src.is_symlink():
        notes_text = _redact_multiline(notes_src.read_text(encoding="utf-8", errors="replace"))
        notes_dst.write_text(notes_text, encoding="utf-8")
    else:
        notes_text = ""
        notes_dst.write_text("# NOTES.md\n\n(No /work/NOTES.md written during this run.)\n", encoding="utf-8")

    t0_id = (run_state.get("t0") or {}).get("id")
    diff_summaries = _generate_candidate_diffs(private_dir, eval_rows, t0_id, traj_dir / "candidate_diffs")
    degradations = _read_degradations(private_dir)

    # Render TRAJECTORY.md
    now = time.time()
    stop_reason = research_stop or run_state.get("research_stop") or board.get("last_error") or "unknown"
    budget = board.get("budget") or {}
    spent = float(budget.get("spent") or 0.0)
    reserved = float(budget.get("reserved") or 0.0)
    elapsed_sec = round(max(0.0, now - started_at), 1) if started_at else None

    md = [
        f"# Trajectory Archive: `{run_state.get('run_id') or run_dir.name}`",
        "",
        "## Run Contract",
        f"- **Task**: `{task or (seal or {}).get('task') or 'unknown'}`",
        f"- **Host**: `{run_state.get('host', 'unknown')}`",
        f"- **Image ID**: `{run_state.get('image_id', 'unknown')}`",
        f"- **Session ID**: `{run_state.get('session_id', 'unknown')}`",
        f"- **Stop Reason**: `{stop_reason}`",
        f"- **Final Phase**: `{board.get('phase') or run_state.get('phase') or 'unknown'}`",
        f"- **Direction**: `{'maximize (+1)' if run_state.get('direction', 1) >= 0 else 'minimize (-1)'}`",
        f"- **Research Deadline**: {_fmt_ts(run_state.get('research_end'))}",
        f"- **Archived At**: {_fmt_ts(now)}",
    ]
    if elapsed_sec is not None:
        md.append(f"- **Observed Elapsed**: `{elapsed_sec}s`")
    md.extend([
        "",
        "## Totals (Tokens, Cost & Telemetry)",
        f"- **Model Requests**: `{relay_totals['requests']}` (errors: `{relay_totals['errors']}`)",
        f"- **Tokens**: input=`{relay_totals['input_tokens']}`, cached=`{relay_totals['cached_input_tokens']}`, output=`{relay_totals['output_tokens']}`",
        f"- **Cost USD**: spent=`${spent:.6f}`, reserved=`${reserved:.6f}`",
        f"- **Pi Records**: session_lines=`{session_lines}`, pi_event_lines=`{pi_event_lines}`",
    ])
    if relay_totals.get("by_model"):
        for m_name, m_stats in sorted(relay_totals["by_model"].items()):
            md.append(
                f"  - `{m_name}`: req=`{m_stats['requests']}` (err=`{m_stats['errors']}`), "
                f"in=`{m_stats['input_tokens']}`, cached=`{m_stats['cached_input_tokens']}`, out=`{m_stats['output_tokens']}`"
            )
    md.extend([
        "",
        "## Evaluated Candidates",
    ])
    if eval_rows:
        md.append("| Candidate | State | Dev Score | Proxy Score | Delivery | Slices | Diff vs T0 | Note |")
        md.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in eval_rows:
            cid = str(row.get("id") or "")
            dev = f"{row['dev_score']:.6g}" if isinstance(row.get("dev_score"), (int, float)) else "-"
            proxy = f"{row['proxy_score']:.6g}" if isinstance(row.get("proxy_score"), (int, float)) else "-"
            deliv = _delivery_label(row)
            diff_label = diff_summaries.get(cid, "-")
            note = sanitize_line(str(row.get("note") or ""), max_len=60).replace("|", "/")
            slice_cell = "-"
            telem = row.get("telemetry") if isinstance(row.get("telemetry"), dict) else {}
            es = telem.get("error_slices") if isinstance(telem.get("error_slices"), dict) else {}
            by_reg = es.get("by_regime") if isinstance(es.get("by_regime"), dict) else {}
            if by_reg:
                bits = [
                    f"{k}:{float(v['S_state']):.4f}"
                    for k, v in sorted(by_reg.items())
                    if isinstance(v, dict) and isinstance(v.get("S_state"), (int, float))
                ]
                if bits:
                    slice_cell = " ".join(bits)
            md.append(f"| `{cid[:14]}` | `{row.get('state', '-')}` | `{dev}` | `{proxy}` | `{deliv}` | `{slice_cell}` | `{diff_label}` | {note} |")
    else:
        md.append("_No evaluated candidates recorded._")

    md.extend(["", "## Final Sealed Choice"])
    if seal:
        md.append(f"- **Selected Refs**: `{seal.get('refs')}`")
        md.append(f"- **Reason**: `{seal.get('reason')}`")
        md.append(f"- **Dev Score**: `{seal.get('dev_score')}`")
        md.append(f"- **Official Delivery**: `{seal.get('official_delivery')}`")
        md.append(f"- **Sealed At**: {_fmt_ts(seal.get('sealed_at'))}")
    else:
        md.append("_Run ended before final selection receipt was written._")

    md.extend(["", "## Errors & Degradations"])
    diagnostics = board.get("diagnostics") or []
    last_error = board.get("last_error") or run_state.get("last_error")
    if last_error or diagnostics or degradations:
        if last_error:
            md.append(f"- **Last Error**: `{last_error}`")
        for diag in diagnostics:
            md.append(f"- **Diagnostic**: `{diag}`")
        for item in degradations:
            md.append(f"- **Ledger Event**: `{item.get('event')}` reason=`{item.get('reason')}` at {_fmt_ts(item.get('time'))}")
    else:
        md.append("_None._")

    md.extend(["", "## Timeline Excerpt (LIVE_PROGRESS.log)"])
    progress_lines = [ln for ln in live_log_dst.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if progress_lines:
        sample = progress_lines if len(progress_lines) <= 40 else [*progress_lines[:15], f"... ({len(progress_lines) - 35} lines omitted) ...", *progress_lines[-20:]]
        md.append("```text")
        md.extend(sample)
        md.append("```")
    else:
        md.append("_No live progress lines recorded._")

    md.extend(["", "## Agent Notes (`NOTES.md`)"])
    if notes_text.strip():
        excerpt_lines = notes_text.splitlines()[:80]
        md.append("```markdown")
        md.extend(excerpt_lines)
        if len(notes_text.splitlines()) > 80:
            md.append("... (truncated; see trajectory/NOTES.md for full text)")
        md.append("```")
    else:
        md.append("_No NOTES.md content._")

    (traj_dir / "TRAJECTORY.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Build manifest.json over every archived file in trajectory/ (excluding manifest.json itself)
    files_meta = []
    for file in sorted(traj_dir.rglob("*")):
        if not file.is_file() or file.name == "manifest.json":
            continue
        st = file.stat()
        files_meta.append({
            "path": file.relative_to(traj_dir).as_posix(),
            "sha256": _sha256_file(file),
            "size_bytes": st.st_size,
            "mtime": round(st.st_mtime, 3),
        })
    manifest = {
        "schema": "gen2-trajectory-manifest-v1",
        "run_id": run_state.get("run_id") or run_dir.name,
        "assembled_at": round(now, 3),
        "research_stop": stop_reason,
        "file_count": len(files_meta),
        "files": files_meta,
    }
    write_object(traj_dir / "manifest.json", manifest)
    return {"trajectory_dir": str(traj_dir), "manifest": str(traj_dir / "manifest.json"), "file_count": len(files_meta)}
