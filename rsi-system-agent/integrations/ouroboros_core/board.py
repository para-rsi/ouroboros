"""Publish run summary and late scores for the experiment board."""
import json, tempfile
from pathlib import Path
from ._host import identifier, locked, read_object, write_object

_BOARD_KEYS = ("run_id", "phase", "heartbeat", "lifecycle_state", "effective_status", "box_stopped", "holds_gpu_lease", "direction", "remaining_sec", "budget", "cost_summary", "eval_queue", "dev_champion", "public_lb_verified", "public_lb_pending", "submissions", "final_selection_status", "early_finish", "diagnostics", "last_error", "unread_notes_count", "tool_errors", "reconciled_at")
def board_summary(source) -> dict:
    if isinstance(source, dict):
        return {k: source[k] for k in _BOARD_KEYS if k in source}
    row = read_object(Path(source), "Gen2 board summary")
    if row.get("schema") != "gen2-thin-board-v1":
        raise ValueError("unsupported Gen2 board summary")
    return row
def publish_board(path: Path, status: dict) -> None:
    s = board_summary(status) if isinstance(status, dict) else {}
    eq = s.get("eval_queue") if isinstance(s.get("eval_queue"), dict) else {}
    msg = f"{s.get('phase', 'unknown')} | {eq.get('scored', 0)} scored" + (f" | {s['last_error']}" if s.get("last_error") else "")
    write_object(Path(path), {"schema": "gen2-thin-board-v1", "summary": msg, **s}, mode=0o644)
def write_late_scores(tree, *args):
    if len(args) == 1 and isinstance(args[0], dict):
        write_object(Path(tree), dict(args[0]), mode=0o644)
        return len(args[0])
    if len(args) != 3:
        raise TypeError("write_late_scores expects (path, scores) or (tree, run_id, results, metric)")
    run_id, results, metric = args
    if (p := Path(tree)).name == "TREE_NEXT.md":
        return 0
    rid, updated = identifier(run_id), 0
    with locked(p.with_name(p.name + ".gen2.lock")):
        text = p.read_text(encoding="utf-8") if p.exists() else "# TREE\n"
        for cid, vals in sorted((results or {}).items()):
            if not (ver := (vals or {}).get("public_lb_verified") if isinstance(vals, dict) else None):
                continue
            cand = identifier(cid)
            marker = "<!-- gen2-result " + json.dumps([rid, cand, str(ver["ref"])], ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e") + " -->"
            if marker not in text:
                text += f"\n{marker}\n- Gen 2 run `{rid}`, candidate `{cand}`: verified {metric} {float(ver['score']):.10g}.\n"
                updated += 1
        if updated:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=p.parent, delete=False) as fh:
                fh.write(text)
            Path(fh.name).replace(p)
    return updated
