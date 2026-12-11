"""Read the slim Board receipt and publish verified late scores to an operator TREE."""

import json
from pathlib import Path
import tempfile

from ._host import identifier, locked, read_object

from .boundary import atomic_line


def board_summary(path):
    row = read_object(Path(path), "Gen2 board summary")
    if row.get("schema") != "gen2-thin-board-v1":
        raise ValueError("unsupported Gen2 board summary")
    return row


def publish_board(path, state):
    message = f"{state['phase']} | {state['eval_queue'].get('scored', 0)} scored"
    if state.get("last_error"):
        message += " | " + state["last_error"]
    atomic_line(path, {"schema": "gen2-thin-board-v1", "summary": message, **state})


def write_late_scores(tree, run_id, results, metric):
    tree = Path(tree)
    if tree.name == "TREE_NEXT.md":
        return 0
    run_id = identifier(run_id)
    updated = 0
    with locked(tree.with_name(tree.name + ".gen2.lock")):
        text = tree.read_text(encoding="utf-8") if tree.exists() else "# TREE\n"
        for cid, values in sorted(results.items()):
            verified = values.get("public_lb_verified")
            if not verified:
                continue
            candidate = identifier(cid)
            key = json.dumps([run_id, candidate, str(verified["ref"])], ensure_ascii=True, separators=(",", ":"))
            marker = "<!-- gen2-result " + key.replace("<", "\\u003c").replace(">", "\\u003e") + " -->"
            if marker in text:
                continue
            score = float(verified["score"])
            text += f"\n{marker}\n- Gen 2 run `{run_id}`, candidate `{candidate}`: verified {metric} {score:.10g}.\n"
            updated += 1
        if updated:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=tree.parent, delete=False) as stream:
                stream.write(text)
            Path(stream.name).replace(tree)
    return updated
