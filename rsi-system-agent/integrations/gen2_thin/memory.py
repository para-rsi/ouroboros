"""Read-only merged memory verification shared by the live launchers."""
import hashlib
import json
from pathlib import Path

from ._contracts import digest
from ._host import read_object


def _require(condition, reason):
    if not condition:
        raise ValueError("memory: " + reason)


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
            rev = src.with_name("PUBLISH_STATE.json")
            if rev.exists():
                flags = read_object(rev, "source publication")
                _require(not flags.get("revoked") and not flags.get("tree_revoked"), "withdrawn tree")
            _require(src.resolve(strict=True) == src and row["tree_path"] == str(src) and digest(src) == row["tree_sha256"]
                     and ruler and ruler == row["semantic_ruler_id"] == expected_ruler,
                     "source drift or ruler mismatch")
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
