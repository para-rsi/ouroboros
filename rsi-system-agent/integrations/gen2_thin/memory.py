"""Read-only merged memory verification shared by the live launchers."""
import fcntl
import hashlib
import json
from pathlib import Path

from ._contracts import digest
from ._host import read_object


def _require(condition, reason):
    if not condition:
        raise ValueError("memory: " + reason)


def _u_local_root_for_tree(src: Path) -> Path:
    if src.parent.parent.name == "generations" and src.parent.parent.parent.name == "u-local":
        return src.parent.parent.parent
    return src.parent


def verify_merged_memory(tree_path, sources, trees, *, task):
    """Check a frozen merge; return only the volumes safe to stage."""
    tree = Path(tree_path)
    files = {}
    manifest = tree.with_name("MEMORY_MERGE_MANIFEST.json")
    _require(tree.resolve(strict=True) == tree and not manifest.is_symlink(), "invalid merged tree path")
    doc = read_object(manifest, "memory merge manifest")
    expected = doc.pop("manifest_digest_sha256")
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    _require(hashlib.sha256(encoded).hexdigest() == expected and doc["schema"] == "memory-merge-manifest-v1"
             and doc["lane"] == "live" and doc["task"] == task
             and doc["mode"] in ("merged_single_file", "merged_chunked"), "invalid merge manifest")
    _require(tree.name == doc["tree_file"] == "TREE.md" and digest(tree) == doc["tree_sha256"]
             and tree.stat().st_size == doc["tree_bytes"] <= doc["max_tree_bytes"], "merged tree drift")
    ids = [s["source_id"] for s in doc["sources"]]
    _require(ids == [s["source_id"] for s in sources], "merge source order mismatch")
    _require(set(trees) == {s["source_id"] for s in sources if "tree" in s["parts"]}, "tree set mismatch")
    expected_ruler = doc["expected_ruler_id"] or next(iter(trees.values()), (None, None))[1]
    _require(expected_ruler, "missing ruler")
    for row in doc["sources"]:
        key = row["source_id"]
        if key in trees:
            src, ruler = trees[key]
            src = Path(src)
            u_root = _u_local_root_for_tree(src)
            lock_p = u_root.parent / f".{u_root.name}.publish.lock"
            fh = lock_p.open("rb") if (lock_p.is_file() and not lock_p.is_symlink()) else None
            try:
                if fh is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                rev = u_root / "PUBLISH_STATE.json"
                if rev.exists() or rev.is_symlink():
                    _require(not rev.is_symlink(), "invalid source publication")
                    flags = read_object(rev, "source publication")
                    _require(not flags.get("revoked") and not flags.get("tree_revoked"), "withdrawn tree")
                _require(src.resolve(strict=True) == src and row["tree_path"] == str(src) and digest(src) == row["tree_sha256"]
                         and ruler and ruler == row["semantic_ruler_id"] == expected_ruler,
                         "source drift or ruler mismatch")
            finally:
                if fh is not None:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        fh.close()
        else:
            _require(not row.get("tree_path"), "unselected tree")
    _require(doc["mode"] != "merged_chunked" or doc["volumes"], "no volumes")
    for v in doc["volumes"]:
        rel = Path(v["path"])
        source = tree.parent / rel
        _require(rel.parent == Path("volumes") and rel.suffix == ".md" and source.resolve(strict=True) == source
                 and source.stat().st_size == v["bytes"] and digest(source) == v["sha256"], "volume drift")
        files[str(rel)] = source
    return dict(conflict_count=len(doc.get("conflicts", [])), volumes=files)
