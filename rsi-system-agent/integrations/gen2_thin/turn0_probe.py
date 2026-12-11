"""The same short import and asset probe for research and borrowed containers."""

import importlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory


def _relative(value):
    if not isinstance(value, str) or "," in value or "\n" in value or "\r" in value:
        raise ValueError("expected a relative Turn-0 path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("expected a relative Turn-0 path")
    return path


def runtime_aliases(spec, public):
    """Alias only files owned by an already-validated task input mount."""
    aliases = {}
    routes = spec.get("kaggle_inputs", {})
    if not isinstance(routes, dict):
        raise ValueError("turn0.kaggle_inputs must be a mapping")
    for name, source in routes.items():
        target = "/kaggle/input/" + _relative(name).as_posix()
        source = _relative(source)
        root = public.get("/inputs/" + source.parts[0])
        if root is None:
            raise ValueError(f"Turn-0 alias source mount unavailable: {source.parts[0]}")
        path = root.joinpath(*source.parts[1:]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Turn-0 alias escapes its input mount: {name}")
        aliases[target] = path
    return aliases


def _module_name(name):
    return isinstance(name, str) and all(part.isidentifier() for part in name.split("."))


def probe_plan(type_c, mounts):
    spec = type_c.get("turn0")
    if not isinstance(spec, dict):
        raise ValueError("Type C Turn-0 requires an environment declaration")
    expected = type_c.get("runtime", {}).get("python")
    if not isinstance(expected, str) or not all(part.isdecimal() for part in expected.split(".")) or expected.count(".") not in (1, 2):
        raise ValueError("Turn-0 needs runtime.python as a version")
    imports = spec.get("imports")
    if not isinstance(imports, list) or not imports or not all(_module_name(module) for module in imports):
        raise ValueError("Turn-0 imports must name Python modules")
    files = spec.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Turn-0 files must name read-only assets")
    wheels = spec.get("wheels", [])
    if not isinstance(wheels, list):
        raise ValueError("Turn-0 wheels must be a list")
    for wheel in wheels:
        if (not isinstance(wheel, dict) or set(wheel) != {"path", "module", "distribution", "version"}
                or not all(isinstance(value, str) and value for value in wheel.values())
                or not wheel["path"].endswith(".whl") or not _module_name(wheel["module"])):
            raise ValueError("Turn-0 wheel needs a wheel path, module, distribution and version")
    targets = tuple(map(PurePosixPath, mounts))
    for value in [*files, *(wheel["path"] for wheel in wheels)]:
        if not isinstance(value, str):
            raise ValueError("Turn-0 asset must be a mounted file path")
        path = PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or not any(path.is_relative_to(root) for root in targets):
            raise ValueError(f"Turn-0 asset is outside the read-only task mounts: {value}")
    return {"python": expected, "imports": imports, "files": files, "wheels": wheels}


def _read_asset(name):
    path = Path(name)
    if not path.is_file() or not (os.statvfs(path).f_flag & os.ST_RDONLY):
        raise ValueError(f"asset is not a read-only file: {path}")
    with path.open("rb") as stream:
        if not stream.read(1):
            raise ValueError(f"asset is empty: {path}")
    return path.stat().st_size


def _import_module(module):
    loaded = importlib.import_module(module)
    return {"origin": getattr(loaded, "__file__", None), "version": getattr(loaded, "__version__", None)}


def _probe_wheel(wheel):
    size = _read_asset(wheel["path"])
    with TemporaryDirectory(prefix="turn0-wheel-") as target:
        subprocess.run(
            [sys.executable, "-B", "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--no-index", "--no-deps", "--target", target, wheel["path"]],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=25,
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (target, os.environ.get("PYTHONPATH"))))}
        program = (
            "import importlib,importlib.metadata,json,sys; m=importlib.import_module(sys.argv[1]); "
            "print(json.dumps({'version': importlib.metadata.version(sys.argv[2]), 'origin': m.__file__}))"
        )
        check = subprocess.run([sys.executable, "-B", "-c", program, wheel["module"], wheel["distribution"]],
                               env=env, check=True, capture_output=True, text=True, timeout=18)
        result = json.loads(check.stdout)
        if result["version"] != wheel["version"] or not Path(result["origin"]).is_relative_to(target):
            raise ValueError(f"wheel import differs from the declared distribution: {wheel['path']}")
    return {"version": result["version"], "bytes": size}


def probe(plan):
    expected = tuple(int(part) for part in plan["python"].split("."))
    python = ".".join(map(str, sys.version_info[:3]))
    output = {"python": python, "interpreter": sys.executable, "imports": {}, "files": {}, "wheels": {}, "errors": []}
    if sys.version_info[:len(expected)] != expected:
        output["errors"].append(f"Python {python} differs from {plan['python']}")
    for name, keys, check, key in (
        ("imports", plan["imports"], _import_module, str),
        ("files", plan["files"], _read_asset, str),
        ("wheels", plan["wheels"], _probe_wheel, lambda wheel: wheel["path"]),
    ):
        for spec in keys:
            label = key(spec)
            try:
                output[name][label] = check(spec)
            except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
                detail = str(exc) if not isinstance(exc, subprocess.SubprocessError) else type(exc).__name__
                output["errors"].append(f"{label}: {detail[:200]}")
    output["ok"] = not output["errors"]
    return output


if __name__ == "__main__":
    print(json.dumps(probe(json.loads(sys.argv[1]))))
