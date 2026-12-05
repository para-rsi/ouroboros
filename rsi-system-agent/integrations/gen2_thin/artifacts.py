"""Freeze workspace bytes in private storage, then deduplicate them with hardlinks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from gen2_harness.contracts import artifact_hash, artifact_items, copy_live_artifact, digest, local_path
from integrations.gen2_ops._host import locked


def relative(value):
    if not isinstance(value, str) or not value:
        raise ValueError("expected a relative artifact path")
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("expected a relative artifact path")
    return path


class Artifacts:
    def __init__(self, host):
        self.host = host
        self.blobs = host / "blobs"
        self.promoted = host / "promoted"
        self.evidence = host / "evidence"
        for path in (self.blobs, self.promoted, self.evidence):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)

    def intern(self, path, *, deadline):
        for file in artifact_items(path, deadline=deadline):
            if not file.is_file():
                file.chmod(file.stat().st_mode | 0o700)
                continue
            mode = file.stat().st_mode & 0o555
            file.chmod(mode)
            blob = self.blobs / f"{digest(file, deadline=deadline)}-{mode:o}"
            try:
                os.link(file, blob)
            except FileExistsError:
                file.unlink()
                os.link(blob, file)

    def capture(self, work, request, ruler, deadline):
        artifact = relative(request.get("artifact"))
        entry = relative(request.get("entry")).as_posix()
        with tempfile.TemporaryDirectory(prefix="capture-", dir=self.host) as folder:
            staging = Path(folder)
            staged = staging / "artifact"
            copy_live_artifact(work, artifact, staged, deadline)
            is_dir = staged.is_dir()
            if not is_dir and entry != artifact.name:
                raise ValueError("entry must match the artifact filename")
            entry_file = local_path(staged, entry) if is_dir else staged
            if not entry_file.is_file():
                raise ValueError("candidate entry must be a regular file")
            evidence = staging / "evidence"
            evidence.mkdir()
            predictions = {}
            for name in ("oof", "test_pred"):
                if request.get(name) is not None:
                    file = evidence / f"{name}.csv"
                    copy_live_artifact(work, relative(request[name]), file, deadline)
                    if not file.is_file():
                        raise ValueError("predictions must be a regular file")
                    predictions[name] = digest(file, deadline=deadline)
            # Serialize publication with GC and other captures. Workspace reads happen before this lock.
            with locked(self.host / "storage.lock"):
                self.intern(staged, deadline=deadline)
                self.intern(evidence, deadline=deadline)
                identity = dict(kind="directory" if is_dir else "file",
                                sha256=artifact_hash(staged, deadline=deadline),
                                entry=entry, entry_sha256=digest(entry_file, deadline=deadline))
                key = [identity["sha256"], entry, predictions.get("oof"), predictions.get("test_pred"), *ruler]
                candidate_id = "e-" + sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
                destination = self.promoted / candidate_id
                if not destination.exists():
                    if is_dir:
                        staged.replace(destination)
                    else:
                        temporary = staging / "single"
                        temporary.mkdir()
                        staged.replace(temporary / entry)
                        temporary.replace(destination)
                evidence_destination = self.evidence / candidate_id
                if not evidence_destination.exists():
                    evidence.replace(evidence_destination)
            return {"id": candidate_id, "identity": identity, "prediction_sha": predictions,
                    "oof": f"evidence/{candidate_id}/oof.csv" if "oof" in predictions else None,
                    "test_pred": f"evidence/{candidate_id}/test_pred.csv" if "test_pred" in predictions else None}
