"""Turn-0 environment and asset readiness probe inside the thin box."""
import importlib, importlib.util, json, os, subprocess, sys, zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

_ALIASES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "PIL": "Pillow", "yaml": "PyYAML"}
_mod_name = lambda n: isinstance(n, str) and bool(n) and all(p.isidentifier() for p in n.split("."))
def _relative(value) -> PurePosixPath:
    if not isinstance(value, str) or any(c in value for c in ",\n\r") or (p := PurePosixPath(value)).is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError("expected a relative Turn-0 path")
    return p
def runtime_aliases(spec=None, public=None) -> dict:
    if spec is None and public is None:
        return dict(_ALIASES)
    if not isinstance(spec, dict) or not isinstance(public, dict) or not isinstance(routes := spec.get("kaggle_inputs", {}), dict):
        raise ValueError("turn0 spec/public/kaggle_inputs must be mappings")
    out = {}
    for name, raw in routes.items():
        src = _relative(raw)
        if (root := public.get("/inputs/" + src.parts[0])) is None:
            raise ValueError(f"Turn-0 alias source mount unavailable: {src.parts[0]}")
        rp = Path(root).resolve()
        path = rp.joinpath(*src.parts[1:]).resolve(strict=True)
        if not path.is_relative_to(rp):
            raise ValueError(f"Turn-0 alias escapes its input mount: {name}")
        out["/kaggle/input/" + _relative(name).as_posix()] = path
    return out
def probe_plan(type_c=None, mounts=None, *, modules=(), assets=(), wheels=()) -> dict:
    if not (isinstance(type_c, dict) and mounts is not None):
        return {"modules": list(modules), "assets": [str(a) for a in assets], "wheels": [str(w) for w in wheels]}
    spec, exp = type_c.get("turn0"), (type_c.get("runtime") or {}).get("python")
    if not isinstance(spec, dict) or not isinstance(exp, str) or not all(p.isdecimal() for p in exp.split(".")) or exp.count(".") not in (1, 2):
        raise ValueError("Type C Turn-0 requires valid declaration and runtime.python")
    imports, files, whls = spec.get("imports"), spec.get("files"), spec.get("wheels", [])
    if not isinstance(imports, list) or not imports or not all(_mod_name(m) for m in imports) or not isinstance(files, list) or not files or not isinstance(whls, list):
        raise ValueError("Turn-0 imports, files, and wheels must be valid lists")
    for w in whls:
        if not isinstance(w, dict) or set(w) != {"path", "module", "distribution", "version"} or not all(isinstance(v, str) and v for v in w.values()) or not w["path"].endswith(".whl") or not _mod_name(w["module"]):
            raise ValueError("Turn-0 wheel spec invalid")
    targets = tuple(map(PurePosixPath, mounts))
    for val in [*files, *(w["path"] for w in whls)]:
        if not isinstance(val, str) or not (p := PurePosixPath(val)).is_absolute() or ".." in p.parts or not any(p.is_relative_to(t) for t in targets):
            raise ValueError(f"Turn-0 asset outside read-only mounts: {val}")
    return {"python": exp, "imports": imports, "files": files, "wheels": whls}
def _read_ro(name: str) -> int:
    if not (p := Path(name)).is_file() or not (os.statvfs(p).f_flag & os.ST_RDONLY):
        raise ValueError(f"asset is not a read-only file: {p}")
    with p.open("rb") as f:
        if not f.read(1):
            raise ValueError(f"asset is empty: {p}")
    return p.stat().st_size
def _probe_wheel(w: dict) -> dict:
    sz = _read_ro(w["path"])
    with TemporaryDirectory(prefix="turn0-wheel-") as tgt:
        subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--no-index", "--no-deps", "--target", tgt, w["path"]], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=25)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (tgt, os.environ.get("PYTHONPATH"))))}
        prog = "import importlib,importlib.metadata,json,sys; m=importlib.import_module(sys.argv[1]); print(json.dumps({'version': importlib.metadata.version(sys.argv[2]), 'origin': m.__file__}))"
        res = json.loads(subprocess.run([sys.executable, "-B", "-c", prog, w["module"], w["distribution"]], env=env, check=True, capture_output=True, text=True, timeout=18).stdout)
        if res["version"] != w["version"] or not Path(res["origin"]).is_relative_to(tgt):
            raise ValueError(f"wheel import differs: {w['path']}")
    return {"version": res["version"], "bytes": sz}
def probe(plan=None, *, modules=(), assets=(), wheels=()) -> dict:
    if isinstance(plan, dict) and "python" in plan:
        exp, py = tuple(int(x) for x in plan["python"].split(".")), ".".join(map(str, sys.version_info[:3]))
        out = {"python": py, "interpreter": sys.executable, "imports": {}, "files": {}, "wheels": {}, "errors": ([] if sys.version_info[:len(exp)] == exp else [f"Python {py} differs from {plan['python']}"])}
        for k, items, fn, lf in (("imports", plan.get("imports", ()), lambda m: {"origin": getattr(mod := importlib.import_module(m), "__file__", None), "version": getattr(mod, "__version__", None)}, str), ("files", plan.get("files", ()), _read_ro, str), ("wheels", plan.get("wheels", ()), _probe_wheel, lambda w: w["path"])):
            for it in items:
                try:
                    out[k][lf(it)] = fn(it)
                except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
                    out["errors"].append(f"{lf(it)}: {(type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc))[:200]}")
        out["ok"] = not out["errors"]
        return out
    mods = {m: importlib.util.find_spec(m) is not None for m in modules}
    a_res = [{"ok": Path(a).exists(), "path": str(a), "kind": "dir" if Path(a).is_dir() else "file"} for a in assets]
    w_res = [{"ok": Path(w).is_file() and zipfile.ZipFile(w).testzip() is None, "path": str(w)} for w in wheels]
    return {"ok": all(mods.values()) and all(a["ok"] for a in a_res) and all(w["ok"] for w in w_res), "modules": mods, "assets": a_res, "wheels": w_res}

if __name__ == "__main__":
    print(json.dumps(probe(json.loads(sys.argv[1]))))
