"""Run-ID scoped cleanup after the writer has exited and references are known."""

import argparse
from pathlib import Path
import shutil

from integrations.gen2_ops._host import identifier, locked, read_object

from .boundary import STATE, private_directory, writer


def clean(run_id, state_base, *, top_k=3, referenced=(), scratch=False):
    private = private_directory(Path(state_base) / identifier(run_id))
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top-k must be nonnegative")
    with writer(private):
        state = read_object(private / "RUN.json", "run state")
        if state["run_id"] != run_id or not state.get("writer_exited_at") or state.get("box_stopped") is not True:
            raise ValueError("retention requires an exited writer and verified container stop")
        host = private / "host"
        seal = read_object(host / "FINAL_SELECTION_RECEIPT.json", "seal")
        evals = [read_object(path, "eval") for path in (host / "eval").glob("*.json")]
        if any(row["state"] in ("queued", "running") for row in evals):
            raise ValueError("retention refuses active evaluations")
        ordered = sorted((row for row in evals if row.get("dev_score") is not None),
                         key=lambda row: state["direction"] * row["dev_score"], reverse=True)
        receipts = [read_object(path, "platform reference") for root in
                    (private / "submit-intents", private / "kaggle-outbox/items") for path in root.glob("*.json")]
        keep = {state["t0"]["id"], *seal["refs"], *map(identifier, referenced),
                *[row["id"] for row in ordered[:top_k]], *[row["candidate_id"] for row in receipts]}
        refs = private / "BASELINE_REFERENCES.json"
        if refs.is_file():
            keep.update(read_object(refs, "baseline references")["candidate_ids"])
        promoted = host / "promoted"
        for path in private.parent.glob("*/RUN.json"):
            record = read_object(path, "run baseline record")
            if source := record.get("baseline_source"):
                source = Path(source)
                if source != promoted and source.is_relative_to(promoted):
                    keep.add(source.relative_to(promoted).parts[0])
        with locked(host / "storage.lock"):
            removed = []
            for row in evals:
                cid = identifier(row["id"])
                if cid in keep:
                    continue
                for area in ("promoted", "evidence"):
                    folder = host / area / cid
                    if folder.is_dir():
                        shutil.rmtree(folder)
                (host / "eval" / f"{cid}.json").unlink()
                removed.append(cid)
            for blob in (host / "blobs").iterdir():
                if blob.is_file() and blob.stat().st_nlink == 1:
                    blob.unlink()
        if scratch and state["host"] == "gpu16" and state.get("scratch"):
            target = Path(state["scratch"]).resolve()
            if target.parent != Path("/mnt/zt/local") or not target.name.startswith(f"gen2-{run_id}."):
                raise ValueError("scratch path is outside this run")
            if target.exists():
                shutil.rmtree(target)
        return {"run_id": run_id, "preserved": sorted(keep), "removed": removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--state-root", type=Path, default=STATE)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--referenced", action="append", default=[])
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    if args.top_k < 0:
        parser.error("top-k must be nonnegative")
    print(clean(args.run_id, args.state_root, top_k=args.top_k, referenced=args.referenced, scratch=args.scratch))


if __name__ == "__main__":
    main()
