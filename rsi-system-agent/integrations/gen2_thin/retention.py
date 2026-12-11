"""Run-ID scoped cleanup after the writer has exited and references are known."""

import argparse
from pathlib import Path
import shutil

from ._control_plane import control_plane_host, gpu16_only, reject_gpu16_nfs_on_standby
from ._host import identifier, locked, read_object

from .boundary import STATE, private_directory, writer


def is_protected_trajectory(path, run_path=None):
    """Return True if path is or overlaps a saved <run_dir>/trajectory/ archive."""
    reject_gpu16_nfs_on_standby(path, label="trajectory_path")
    if run_path:
        reject_gpu16_nfs_on_standby(run_path, label="trajectory_run_path")
    resolved = Path(path).resolve()
    if "trajectory" in resolved.parts:
        return True
    if run_path:
        traj = (Path(run_path) / "trajectory").resolve()
        if resolved == traj or resolved.is_relative_to(traj) or traj.is_relative_to(resolved):
            return True
    return False


def assert_not_trajectory(path, run_path=None):
    if is_protected_trajectory(path, run_path=run_path):
        raise ValueError("retention refuses to delete protected trajectory archive")


def clean(run_id, state_base, *, top_k=3, referenced=(), scratch=False):
    gpu16_only()
    active_host = control_plane_host()
    reject_gpu16_nfs_on_standby(state_base, label="retention_state_base")
    private = private_directory(Path(state_base) / identifier(run_id))
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top-k must be nonnegative")
    with writer(private):
        state = read_object(private / "RUN.json", "run state")
        if state["run_id"] != run_id or not state.get("writer_exited_at") or state.get("box_stopped") is not True:
            raise ValueError("retention requires an exited writer and verified container stop")
        if state.get("run_path"):
            reject_gpu16_nfs_on_standby(state["run_path"], label="retention_run_path")
        if scratch and state.get("scratch"):
            reject_gpu16_nfs_on_standby(state["scratch"], label="retention_scratch")
        run_path = Path(state["run_path"]) if state.get("run_path") else None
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
                        assert_not_trajectory(folder, run_path=run_path)
                        shutil.rmtree(folder)
                (host / "eval" / f"{cid}.json").unlink()
                removed.append(cid)
            for blob in (host / "blobs").iterdir():
                if blob.is_file() and blob.stat().st_nlink == 1:
                    blob.unlink()
        if scratch and state.get("host") == active_host and state.get("scratch"):
            target = Path(state["scratch"]).resolve()
            assert_not_trajectory(target, run_path=run_path)
            if target.parent != Path("/mnt/zt/local") or not target.name.startswith(f"gen2-{run_id}."):
                raise ValueError("scratch path is outside this run")
            if target.exists():
                shutil.rmtree(target)
        traj_dir = (run_path / "trajectory") if run_path else None
        return {
            "run_id": run_id,
            "preserved": sorted(keep),
            "removed": removed,
            "trajectory_preserved": str(traj_dir) if traj_dir and traj_dir.is_dir() else None,
        }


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
