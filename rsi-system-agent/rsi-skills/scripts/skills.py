#!/usr/bin/env python3
"""Validate, discover and copy an entire RSI skill library using stdlib."""
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import KINDS, MANIFEST, NAME, REF, RUNTIME, req, sha256_bytes, stage_files, tree_hash, validate_manifest
def frontmatter(path):
    ls = path.read_text("utf-8").splitlines()
    req(ls and ls[0] == "---" and "---" in ls[1:])
    end, f = ls[1:].index("---") + 1, {}
    for line in ls[1:end]:
        req((m := re.fullmatch(r"(name|description):\s+(.+)", line)) and m[1] not in f)
        v = m[2].strip()
        v = json.loads(v) if v.startswith('"') else (v[1:-1].replace("''", "'") if v.startswith("'") and v.endswith("'") else (v if not v.startswith("'") and ": " not in v and " #" not in v and v[0] not in "[{>|&*!" else None))
        req(isinstance(v, str) and bool(v))
        f[m[1]] = v
    req(set(f) == {"name", "description"} and (body := "\n".join(ls[end + 1:])).strip())
    return f, body
def catalog(source):
    root, skills, refs, commit, dirty = source / "skills", {}, {}, None, None
    req(not root.is_symlink() and root.is_dir())
    for kdir in sorted(root.iterdir()):
        req(kdir.name in KINDS and not kdir.is_symlink() and kdir.is_dir())
        for fld in sorted(kdir.iterdir()):
            dg, (f, body) = tree_hash(fld), frontmatter(fld / "SKILL.md")
            req(NAME.fullmatch(n := f["name"]) and len(n) <= 64 and n == fld.name and n not in skills and len(f["description"]) <= 500)
            refs[n], skills[n] = set(REF.findall(body)) - {n}, {**f, "kind": kdir.name, "path": str(fld), "sha256": dg}
    req(bool(skills))
    for n, rs in refs.items():
        k = skills[n]["kind"]
        req(rs <= skills.keys() and not (k == "atomic" and rs) and (k != "composite" or (rs and all(skills[r]["kind"] == "atomic" for r in rs))))
    try:
        git = lambda *a: subprocess.check_output(["git", "-C", str(source), *a], stderr=subprocess.DEVNULL, text=True).strip()
        if Path(git("rev-parse", "--show-toplevel")).resolve() == source:
            commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        pass
    data = {"schema_version": 1, "library": "rsi-skills", "library_version": "0.3.0", "source_commit": commit, "source_dirty": dirty, "skills": [skills[n] for n in sorted(skills)]}
    if (h := source / "scripts/runtime.py").exists() or h.is_symlink():
        req(not h.is_symlink() and h.is_file())
        data["runtime"] = {"file": RUNTIME, "sha256": sha256_bytes(h.read_bytes())}
    return data
def read_installed(target):
    req(not (p := target / MANIFEST).is_symlink())
    if not p.exists():
        return None
    validate_manifest(target, data := json.loads(p.read_text("utf-8")), require_runtime=False, check_paths=True)
    return data
_names = lambda rec: [s["name"] for s in rec["skills"]] + ([RUNTIME] if "runtime" in rec else []) + [MANIFEST]
def _dest(raw, src):
    req(not (tp := Path(raw).expanduser()).is_symlink() and (not (tgt := tp.resolve()).exists() or tgt.is_dir()) and tgt != src and not tgt.is_relative_to(src) and not src.is_relative_to(tgt))
    return tgt
def transact(target, old, new=None):
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rsi-stage-", dir=target) as tmp:
        fresh, bak, mo, mn = Path(tmp) / "new", Path(tmp) / "old", [], []
        fresh.mkdir(), bak.mkdir()
        if new:
            rt = Path(new["skills"][0]["path"]).parents[2] / "scripts/runtime.py" if "runtime" in new else None
            stage_files([(s["name"], s["path"]) for s in new["skills"]], rt, new, target, fresh)
            validate_manifest(fresh, json.loads((fresh / MANIFEST).read_text("utf-8")), require_runtime=False)
        try:
            for lst, sd, dd, rec in ((mo, target, bak, old), (mn, fresh, target, new)):
                for n in (_names(rec) if rec else []):
                    os.replace(sd / n, dd / n)
                    lst.append(n)
        except OSError:
            for lst, sd, dd in ((reversed(mn), target, fresh), (reversed(mo), bak, target)):
                for n in lst:
                    os.replace(sd / n, dd / n)
            raise
def run_install(src, target, *, update=False, expect_commit=None):
    tgt, data = _dest(target, src), catalog(src)
    old = read_installed(tgt)
    req(not expect_commit or (data["source_commit"] == expect_commit and data["source_dirty"] is False))
    req(all(not ((tgt / n).exists() or (tgt / n).is_symlink()) or n in (set(_names(old)) if old else set()) for n in _names(data)[:-1]))
    if old == {**data, "skills": [{**s, "path": str(tgt / s["name"])} for s in data["skills"]]}:
        return "Already installed; no changes"
    req(not old or update, "Library changed; pass --update")
    transact(tgt, old, data)
    return f"Installed {len(data['skills'])} skills into {tgt}"
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    sub = p.add_subparsers(dest="command", required=True)
    for name, flags in (("check", ()), ("list", (("--json", {"action": "store_true"}),)), ("install", (("--target", {"required": True}), ("--update", {"action": "store_true"}), ("--expect-commit", {}))), ("uninstall", (("--target", {"required": True}),))):
        sp = sub.add_parser(name)
        [sp.add_argument(fl, **kw) for fl, kw in flags]
    a = p.parse_args()
    try:
        src = a.source.expanduser().resolve()
        if a.command == "uninstall":
            (old := read_installed(tgt := _dest(a.target, src))) and transact(tgt, old)
            return print("Removed managed RSI skills" if old else "No managed RSI skills installed") or 0
        if a.command == "install":
            return print(run_install(src, a.target, update=a.update, expect_commit=a.expect_commit)) or 0
        data = catalog(src)
        return print(f"Validated {len(data['skills'])} skills" if a.command == "check" else json.dumps(data, indent=2, ensure_ascii=False) if a.json else "\n".join(f"{s['name']} [{s['kind']}] — {s['description']}" for s in data["skills"])) or 0
    except (OSError, ValueError, KeyError, TypeError) as err:
        return print(f"error: {err}", file=sys.stderr) or 1
if __name__ == "__main__":
    sys.exit(main())
