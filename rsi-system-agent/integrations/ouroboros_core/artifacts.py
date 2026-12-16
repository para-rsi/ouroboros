"""Content-addressed artifact store inside the run private directory."""
from hashlib import sha256
import json, tempfile
from pathlib import Path
from ._contracts import artifact_hash, artifact_items, copy_artifact, digest, local_path
from ._host import locked

def relative(root_or_rel, path=None):
    if path is None:
        p = Path(str(root_or_rel or ""))
        if not str(root_or_rel) or p.is_absolute() or ".." in p.parts:
            raise ValueError("expected a relative path")
        return p
    return Path(path).resolve().relative_to(Path(root_or_rel).resolve()).as_posix()
class Artifacts:
    def __init__(self, root: Path):
        self.root = self.host = Path(root)
        self.store, self.promoted, self.evidence = self.root / "artifacts", self.root / "promoted", self.root / "evidence"
        for d in (self.store, self.promoted, self.evidence):
            d.mkdir(parents=True, mode=0o700, exist_ok=True)
    def capture(self, work: Path, request: dict, ruler, deadline: float | None = None) -> dict:
        art_rel = relative(request.get("artifact"))
        src = local_path(Path(work), art_rel.as_posix())
        raw_entry = request.get("entry") or (art_rel.name if src.is_file() else None)
        entry = relative(raw_entry).as_posix()
        with tempfile.TemporaryDirectory(prefix="capture-", dir=self.host) as folder:
            staging, staged = Path(folder), Path(folder) / "artifact"
            copy_artifact(src, staged)
            for item in artifact_items(staged, deadline=deadline):
                item.chmod((item.stat().st_mode | 0o700) if item.is_dir() else (item.stat().st_mode & 0o555))
            is_dir = staged.is_dir()
            if not is_dir and entry != art_rel.name:
                raise ValueError("entry must match the artifact filename")
            entry_file = local_path(staged, entry) if is_dir else staged
            if not entry_file.is_file():
                raise ValueError("candidate entry must be a regular file")
            ev_dir, preds = staging / "evidence", {}
            ev_dir.mkdir()
            for name, aliases in (("oof", ("oof", "oof_predictions")), ("test_pred", ("test_pred", "test_predictions", "test"))):
                val = next((request.get(k) for k in aliases if request.get(k) is not None), None)
                if val is not None:
                    ef = ev_dir / f"{name}.csv"
                    copy_artifact(local_path(Path(work), relative(val).as_posix()), ef)
                    preds[name] = digest(ef)
            art_bytes = sum(c.stat().st_size for c in artifact_items(staged))
            identity = {"kind": "directory" if is_dir else "file", "sha256": artifact_hash(staged), "entry": entry, "entry_sha256": digest(entry_file)}
            key = [identity["sha256"], entry, preds.get("oof"), preds.get("test_pred"), *(ruler if isinstance(ruler, (list, tuple)) else [ruler])]
            cid = "e-" + sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
            with locked(self.host / "storage.lock"):
                dst, ev_dst = self.promoted / cid, self.evidence / cid
                if not dst.exists():
                    if is_dir:
                        staged.replace(dst)
                    else:
                        single = staging / "single"
                        single.mkdir()
                        staged.replace(single / entry)
                        single.replace(dst)
                if not ev_dst.exists():
                    ev_dir.replace(ev_dst)
            return {"id": cid, "identity": identity, "artifact_bytes": art_bytes, "prediction_sha": preds, "oof": f"evidence/{cid}/oof.csv" if "oof" in preds else None, "test_pred": f"evidence/{cid}/test_pred.csv" if "test_pred" in preds else None}
