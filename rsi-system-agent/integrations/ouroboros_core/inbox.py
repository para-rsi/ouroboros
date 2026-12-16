"""Owner-to-agent inbox notes mirrored read-only to container."""
import json, time
from pathlib import Path
from ._host import atomic_text, locked, read_json_safe, redact_text, utc_iso, write_object

def ensure_inbox_dir(run_dir: Path) -> Path:
    (pub := Path(run_dir) / "inbox").mkdir(parents=True, exist_ok=True)
    return pub
_read_notes = lambda path: list(doc.get("notes", [])) if isinstance(doc := read_json_safe(path, {}), dict) else []
_render_md = lambda notes: "# Owner Inbox\n\n_No unread notes._\n" if not (unread := [n for n in notes if not n.get("acked")]) else "# Owner Inbox\n\n" + "\n".join(f"## {n.get('note_id', n.get('id', 'note-?'))} ({n.get('ts_utc', '')}) — {n.get('sender') or 'owner'}\n\n{str(n.get('text') or '').strip()}\n" for n in unread)
def append_note(run_dir: Path, text: str, *, sender: str = "owner", now: float | None = None, kind: str | None = None, dedup_key: str | None = None) -> dict:
    pub = ensure_inbox_dir(run_dir)
    if not (clean := redact_text(str(text or "").strip(), max_len=4000)):
        raise ValueError("inbox note text cannot be empty")
    ts = time.time() if now is None else float(now)
    with locked(pub / ".inbox.lock"):
        notes = _read_notes(np := pub / "notes.json")
        if dedup_key and (hit := next((r for r in notes if r.get("dedup_key") == dedup_key), None)) is not None:
            return hit
        seen, num = {str(r.get("note_id") or r.get("id")) for r in notes}, len(notes) + 1
        while f"note-{num:04d}" in seen:
            num += 1
        nid, iso = f"note-{num:04d}", utc_iso(ts)
        note = {"id": nid, "note_id": nid, "sender": sender, "kind": kind, "dedup_key": dedup_key, "text": clean, "body": clean, "ts_utc": iso, "created_at": iso, "ts": round(ts, 3), "acked": False, "acked_at": None}
        notes.append(note)
        write_object(np, {"notes": notes}, mode=0o644)
        atomic_text(pub / "notes.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in notes), mode=0o644)
        atomic_text(pub / "INBOX.md", _render_md(notes), mode=0o644)
        with (Path(run_dir) / "LIVE_PROGRESS.log").open("a", encoding="utf-8") as lf:
            lf.write(f"[{iso}] [OWNER_NOTE] {nid} ({sender}): {clean[:160]}\n")
    return note
class InboxStore:
    def __init__(self, run_dir: Path, private_dir: Path, *, clock=time.time):
        self.run_dir, self.private_dir, self.clock, self.pub = Path(run_dir), Path(private_dir), clock, ensure_inbox_dir(run_dir)
        self.notes_path, self.md_path, self.lock_path = self.pub / "notes.json", self.pub / "INBOX.md", self.pub / ".inbox.lock"
    append = lambda self, text, *, source="owner", title=None: append_note(self.run_dir, text, sender=source, now=self.clock(), kind=title)
    def unread_count(self) -> int:
        with locked(self.lock_path):
            return sum(1 for n in _read_notes(self.notes_path) if not n.get("acked"))
    def list_notes(self, *, include_all: bool = False) -> dict:
        with locked(self.lock_path):
            notes = _read_notes(self.notes_path)
        return {"ok": True, "notes": notes if include_all else [n for n in notes if not n.get("acked")], "unread_count": sum(1 for n in notes if not n.get("acked")), "total": len(notes)}
    def ack(self, *, note_id: str | None = None, ack_all: bool = False) -> dict:
        now, acked = utc_iso(self.clock()), []
        with locked(self.lock_path):
            notes = _read_notes(self.notes_path)
            for n in notes:
                if not n.get("acked") and (ack_all or (note_id and (n.get("note_id") or n.get("id")) == note_id)):
                    n["acked"], n["acked_at"] = True, now
                    acked.append(n.get("note_id") or n.get("id"))
            write_object(self.notes_path, {"notes": notes}, mode=0o644)
            atomic_text(self.md_path, _render_md(notes), mode=0o644)
            unread = sum(1 for n in notes if not n.get("acked"))
        return {"ok": True, "acked": acked, "unread_count": unread}
