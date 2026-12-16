"""Verify frozen merged U-Local memory manifest hashes, publication locks, and volumes."""
import fcntl, hashlib, json
from pathlib import Path
from ._contracts import digest
from ._host import read_object

def _req(ok, msg: str) -> None:
    if not ok:
        raise ValueError(msg)
_u_local_root_for_tree = lambda src: p.parent.parent if (p := Path(src)).parent.name in ("tree", "u-local") else p.parent
def verify_merged_memory(tree_path, sources, trees, *, task) -> dict:
    tree, files, manifest = Path(tree_path), {}, Path(tree_path).with_name("MEMORY_MERGE_MANIFEST.json")
    _req(tree.resolve(strict=True) == tree and not manifest.is_symlink(), "invalid merged tree path")
    doc = read_object(manifest, "memory merge manifest")
    expected, enc = doc.pop("manifest_digest_sha256"), json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    _req(hashlib.sha256(enc).hexdigest() == expected and doc["schema"] == "memory-merge-manifest-v1" and doc["lane"] == "live" and doc["task"] == task and doc["mode"] in ("merged_single_file", "merged_chunked"), "invalid merge manifest")
    _req(tree.name == doc["tree_file"] == "TREE.md" and digest(tree) == doc["tree_sha256"] and tree.stat().st_size == doc["tree_bytes"] <= doc["max_tree_bytes"], "merged tree drift")
    _req([s["source_id"] for s in doc["sources"]] == [s["source_id"] for s in sources] and set(trees) == {s["source_id"] for s in sources if "tree" in s["parts"]}, "merge source mismatch")
    exp_ruler = doc["expected_ruler_id"] or next(iter(trees.values()), (None, None))[1]
    _req(exp_ruler, "missing ruler")
    for row in doc["sources"]:
        if (key := row["source_id"]) in trees:
            src, ruler = Path(trees[key][0]), trees[key][1]
            u_root = _u_local_root_for_tree(src)
            lp = u_root.parent / f".{u_root.name}.publish.lock"
            fh = lp.open("rb") if (lp.is_file() and not lp.is_symlink()) else None
            try:
                fh is not None and fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                if (rev := u_root / "PUBLISH_STATE.json").exists() or rev.is_symlink():
                    _req(not rev.is_symlink() and not (fl := read_object(rev, "source publication")).get("revoked") and not fl.get("tree_revoked"), "withdrawn tree")
                _req(src.resolve(strict=True) == src and row["tree_path"] == str(src) and digest(src) == row["tree_sha256"] and ruler and ruler == row["semantic_ruler_id"] == exp_ruler, "source drift or ruler mismatch")
            finally:
                if fh is not None:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        fh.close()
        else:
            _req(not row.get("tree_path"), "unselected tree")
    _req(doc["mode"] != "merged_chunked" or doc["volumes"], "no volumes")
    for v in doc["volumes"]:
        rel, source = Path(v["path"]), tree.parent / Path(v["path"])
        _req(rel.parent == Path("volumes") and rel.suffix == ".md" and source.resolve(strict=True) == source and source.stat().st_size == v["bytes"] and digest(source) == v["sha256"], "volume drift")
        files[str(rel)] = source
    return {"conflict_count": len(doc.get("conflicts", [])), "volumes": files}
