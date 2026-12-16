#!/usr/bin/env python3
"""Portable stdlib reader shipped with each skill library installation."""
import argparse, hashlib, json, re, shlex, shutil, tempfile
from datetime import datetime, timezone
from pathlib import Path
MANIFEST, RUNTIME, KINDS = ".rsi-skills.json", ".rsi-runtime.py", {"entry", "atomic", "composite"}
NAME, REF, SHA256 = re.compile(r"rsi-[a-z0-9]+(?:-[a-z0-9]+)*\Z"), re.compile(r"`(rsi-[a-z0-9]+(?:-[a-z0-9]+)*)`"), re.compile(r"[0-9a-f]{64}\Z")
def req(ok, msg="Invalid"):
    if not ok:
        raise ValueError(msg)
sha256_bytes = lambda b: hashlib.sha256(b).hexdigest()
def tree_hash(folder):
    req(not folder.is_symlink() and folder.is_dir())
    ps = sorted(folder.rglob("*"))
    req(all(not p.is_symlink() and (p.is_dir() or p.is_file()) for p in ps))
    return sha256_bytes(json.dumps([[p.relative_to(folder).as_posix(), sha256_bytes(p.read_bytes())] for p in ps if p.is_file()], ensure_ascii=False).encode())
def fingerprint(cat):
    sk = [{k: s[k] for k in ("name", "kind", "sha256")} for s in sorted(cat["skills"], key=lambda s: s["name"])]
    return sha256_bytes(json.dumps({**{k: cat.get(k) for k in ("schema_version", "library", "library_version", "source_commit", "source_dirty", "runtime")}, "skills": sk}, sort_keys=True).encode())
def validate_manifest(root, data, *, require_runtime=True, check_paths=False):
    req(isinstance(data, dict) and data.get("schema_version") == 1 and data.get("library") == "rsi-skills" and not (root / MANIFEST).is_symlink())
    if require_runtime or "runtime" in data:
        rt, h = data.get("runtime"), root / RUNTIME
        req(isinstance(rt, dict) and rt.get("file") == RUNTIME and not h.is_symlink() and h.is_file() and sha256_bytes(h.read_bytes()) == rt.get("sha256"))
    entries, seen = data.get("skills"), set()
    req(isinstance(entries, list) and bool(entries))
    for e in entries:
        n, dg = (e.get("name", ""), e.get("sha256", "")) if isinstance(e, dict) else ("", "")
        req(isinstance(e, dict) and isinstance(n, str) and NAME.fullmatch(n) and n not in seen and e.get("kind") in KINDS and tree_hash(root / n) == dg and (not check_paths or (e.get("path") == str(root / n) and SHA256.fullmatch(dg))))
        seen.add(n)
def stage_files(src_map, rt_src, data, target, dest):
    for n, src in src_map:
        shutil.copytree(src, dest / n)
    rt_src is not None and shutil.copyfile(rt_src, dest / RUNTIME)
    (dest / MANIFEST).write_text(json.dumps({**data, "skills": [{**s, "path": str(target / s["name"])} for s in data["skills"]]}, indent=2, ensure_ascii=False) + "\n", "utf-8")
class Snapshot:
    def __init__(self, root):
        req(not (p := Path(root).expanduser()).is_symlink())
        self.root = p.resolve()
        self.catalog = json.loads((self.root / MANIFEST).read_text("utf-8"))
        self.validate()
        self.identity = fingerprint(self.catalog)
    def validate(self):
        return validate_manifest(self.root, self.catalog, require_runtime=True)
    def entries(self):
        self.validate()
        return [{**e, "path": str(self.root / e["name"] / "SKILL.md")} for e in self.catalog["skills"]]
    def read(self, name, *, resource="SKILL.md", events=None, scope=None):
        self.validate()
        e, rel = next((s for s in self.catalog["skills"] if s["name"] == name), None), Path(resource)
        req(e is not None and not rel.is_absolute() and ".." not in rel.parts and (path := self.root / name / rel).is_file() and not path.is_symlink())
        if events is not None:
            (ep := Path(events)).parent.mkdir(parents=True, exist_ok=True)
            with ep.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "skill.loaded" if resource == "SKILL.md" else "skill.resource_loaded", "skill": name, "sha256": e["sha256"], "resource": rel.as_posix(), "resource_sha256": sha256_bytes(path.read_bytes()), "snapshot": self.identity, "source_commit": self.catalog["source_commit"], "scope": scope, "source_dirty": self.catalog["source_dirty"], "at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
        return path.read_text("utf-8")
    def resolve(self, names):
        self.validate()
        by_n, sel = {s["name"]: s for s in self.catalog["skills"]}, []
        for n in names:
            req(n in by_n)
            refs = sorted(set(REF.findall((self.root / n / "SKILL.md").read_text("utf-8"))) - {n}) if by_n[n]["kind"] == "composite" else []
            req(all(r in by_n and by_n[r]["kind"] == "atomic" for r in refs))
            sel.extend(x for x in [n, *refs] if x not in sel)
        return sel
    def render(self, names, *, events=None, scope=None):
        sel = self.resolve(names)
        return "\n\n".join(["RSI methods for this step.", *[f"Skill {n}; resource directory: {self.root / n}\n{self.read(n, events=events, scope=scope)}" for n in sel]]) + "\n\n" if sel else ""
    def discover(self, *, events, scope, relative_to=None):
        rows, root, ev = [{k: e[k] for k in ("name", "description", "path")} for e in self.entries()], self.root, Path(events).resolve()
        if relative_to is not None:
            base = Path(relative_to).resolve()
            root, ev, rows = root.relative_to(base), ev.relative_to(base), [{**e, "path": str(Path(e["path"]).relative_to(base))} for e in rows]
        return f"RSI skill catalog ({scope}).\n{json.dumps(rows, ensure_ascii=False)}\nRead a selected skill: {shlex.join(['python3', str(root / RUNTIME), 'read', 'SKILL_NAME', '--events', str(ev), '--scope', scope])}\n\n"
    def stage(self, workspace):
        self.validate()
        ws, tgt = (w := Path(workspace).resolve()), w / ".rsi-skills"
        req(not tgt.is_symlink())
        if tgt.exists():
            req((res := Snapshot(tgt)).identity == self.identity)
            return res
        ws.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".rsi-skill-stage-", dir=ws) as tmp:
            (fresh := Path(tmp) / "skills").mkdir()
            stage_files([(e["name"], self.root / e["name"]) for e in self.catalog["skills"]], self.root / RUNTIME, self.catalog, tgt, fresh)
            Snapshot(fresh)
            fresh.rename(tgt)
        return Snapshot(tgt)
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    r = sub.add_parser("read")
    [r.add_argument(a, **kw) for a, kw in (("name", {}), ("--resource", {"default": "SKILL.md"}), ("--events", {"type": Path}), ("--scope", {}))]
    a, s = (ns := p.parse_args()), Snapshot(ns.root)
    print(json.dumps(s.entries(), indent=2, ensure_ascii=False) if a.command == "list" else s.read(a.name, resource=a.resource, events=a.events, scope=a.scope))
if __name__ == "__main__":
    main()
