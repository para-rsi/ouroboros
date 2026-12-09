"""Mid-run owner steering inbox (read-only mount into box, Host-side ack state)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

from ._host import locked, read_object, write_object

from .progress import sanitize_line


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_log_stamp(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _read_notes_unlocked(notes_jsonl: Path) -> list[dict]:
    if not notes_jsonl.is_file():
        return []
    rows = []
    for raw in notes_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("note_id"):
            rows.append(obj)
    return rows


def _render_inbox_md(notes: list[dict]) -> str:
    lines = [
        "# Owner Live Steering Inbox",
        "",
        "Read-only owner notes delivered during this run.",
        "Run `rsi inbox` to list unread notes and `rsi inbox --ack <note_id>` (or `--ack-all`) to acknowledge.",
        "",
    ]
    if not notes:
        lines.append("_No owner notes yet._")
        return "\n".join(lines) + "\n"
    for row in notes:
        nid = row.get("note_id", "note-?")
        ts = row.get("ts_utc", "")
        sender = row.get("sender", "owner")
        text = str(row.get("text") or "").strip()
        lines.append(f"## {nid} ({ts}) — {sender}")
        lines.append("")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".inbox-", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(text)
            fh.flush()
            fh.close()
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def ensure_inbox_dir(run_dir: Path) -> Path:
    inbox_dir = Path(run_dir) / "inbox"
    inbox_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    inbox_md = inbox_dir / "INBOX.md"
    if not inbox_md.exists():
        _atomic_write_text(inbox_md, _render_inbox_md([]))
    return inbox_dir


def append_note(
    run_dir: Path,
    text: str,
    *,
    sender: str = "owner",
    now: float | None = None,
    kind: str | None = None,
    dedup_key: str | None = None,
) -> dict:
    """Atomically append a monotonic note to <run_dir>/inbox/ and log to LIVE_PROGRESS.log."""
    body = str(text or "").strip()
    if not body:
        raise ValueError("owner note text must be non-empty")
    clean_sender = sanitize_line(str(sender or "owner").strip() or "owner", max_len=64)
    clean_kind = sanitize_line(str(kind).strip(), max_len=64) if kind else None
    clean_dedup = sanitize_line(str(dedup_key).strip(), max_len=160) if dedup_key else None
    run_dir = Path(run_dir)
    inbox_dir = ensure_inbox_dir(run_dir)
    notes_jsonl = inbox_dir / "notes.jsonl"
    inbox_md = inbox_dir / "INBOX.md"
    lock_path = inbox_dir / ".notes.lock"
    ts = time.time() if now is None else float(now)

    with locked(lock_path):
        existing = _read_notes_unlocked(notes_jsonl)
        if clean_dedup:
            for row in existing:
                if row.get("dedup_key") == clean_dedup:
                    return dict(row)
        next_num = len(existing) + 1
        seen_ids = {str(r.get("note_id")) for r in existing}
        while f"note-{next_num:04d}" in seen_ids:
            next_num += 1
        entry = {
            "note_id": f"note-{next_num:04d}",
            "ts_utc": _utc_iso(ts),
            "sender": clean_sender,
            "text": body,
        }
        if clean_kind:
            entry["kind"] = clean_kind
        if clean_dedup:
            entry["dedup_key"] = clean_dedup
        updated = [*existing, entry]
        serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in updated)
        _atomic_write_text(notes_jsonl, serialized)
        _atomic_write_text(inbox_md, _render_inbox_md(updated))

    # Append a concise single-line event to LIVE_PROGRESS.log
    log_path = run_dir / "LIVE_PROGRESS.log"
    excerpt = sanitize_line(body, max_len=200)
    tag = "PLATFORM_NOTICE" if (clean_sender == "platform" or clean_kind == "platform_result") else "OWNER_NOTE"
    log_line = f"[{_utc_log_stamp(ts)}] [{tag}] {entry['note_id']} ({clean_sender}): {excerpt}\n"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(log_line)
        fh.flush()
    return entry


class InboxStore:
    """Host-side reader and ack tracker for <run_dir>/inbox/ (box sees inbox read-only)."""

    def __init__(self, run_dir: Path, private_dir: Path, *, clock=time.time):
        self.run_dir = Path(run_dir)
        self.private_dir = Path(private_dir)
        self.inbox_dir = self.run_dir / "inbox"
        self.notes_jsonl = self.inbox_dir / "notes.jsonl"
        self.ack_path = self.private_dir / "INBOX_ACK.json"
        self.clock = clock

    def _acked_ids(self) -> set[str]:
        if not self.ack_path.is_file():
            return set()
        try:
            doc = read_object(self.ack_path, "inbox ack state")
        except (OSError, ValueError):
            return set()
        ids = doc.get("acked_ids")
        return {str(x) for x in ids} if isinstance(ids, list) else set()

    def _notes(self) -> list[dict]:
        return _read_notes_unlocked(self.notes_jsonl)

    def unread_count(self) -> int:
        acked = self._acked_ids()
        return sum(1 for row in self._notes() if str(row.get("note_id")) not in acked)

    def list_notes(self, *, include_all: bool = False) -> dict:
        acked = self._acked_ids()
        all_rows = self._notes()
        annotated = [{**row, "read": str(row.get("note_id")) in acked} for row in all_rows]
        unread = [row for row in annotated if not row["read"]]
        items = annotated if include_all else unread
        return {
            "ok": True,
            "notes": items,
            "unread_count": len(unread),
            "total_count": len(annotated),
            "inbox_path": "/inputs/gen2/inbox/INBOX.md",
        }

    def ack(self, *, note_id: str | None = None, ack_all: bool = False) -> dict:
        if not ack_all and not note_id:
            raise ValueError("ack requires note_id or ack_all=True")
        with locked(self.ack_path.with_suffix(".lock")):
            notes = self._notes()
            valid_ids = [str(r["note_id"]) for r in notes]
            acked = self._acked_ids()
            newly_acked = []
            if ack_all:
                for nid in valid_ids:
                    if nid not in acked:
                        acked.add(nid)
                        newly_acked.append(nid)
            else:
                target = str(note_id).strip()
                if target not in valid_ids:
                    raise ValueError(f"unknown note_id: {target}")
                if target not in acked:
                    acked.add(target)
                    newly_acked.append(target)
            write_object(
                self.ack_path,
                {
                    "acked_ids": sorted(acked),
                    "updated_at": round(float(self.clock()), 3),
                },
            )
            unread_left = sum(1 for nid in valid_ids if nid not in acked)
        return {
            "ok": True,
            "acked": newly_acked,
            "unread_count": unread_left,
            "total_count": len(valid_ids),
        }
