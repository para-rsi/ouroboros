"""Shared dependency for RSI frameworks."""
import hashlib, json, runpy
from pathlib import Path
from .scripts.runtime import Snapshot, fingerprint
from .scripts.skills import catalog as _catalog, run_install
__version__, __all__, _HERE = "0.3.0", ["Snapshot", "catalog", "fingerprint", "install", "load_config", "open_snapshot"], Path(__file__).resolve().parent
catalog = lambda source=None: _catalog(Path(source).resolve() if source else _HERE)
def install(target, *, expected_commit=None, source=None):
    run_install(Path(source).resolve() if source is not None else _HERE, target, expect_commit=expected_commit)
    return open_snapshot(target)
def open_snapshot(target):
    t = Path(target).resolve()
    rt, h = json.loads((t / ".rsi-skills.json").read_text("utf-8")).get("runtime", {}), t / ".rsi-runtime.py"
    if rt.get("file") != h.name or h.is_symlink() or not h.is_file() or hashlib.sha256(h.read_bytes()).hexdigest() != rt.get("sha256"):
        raise ValueError("Frozen skill runtime changed")
    return runpy.run_path(str(h))["Snapshot"](t)
def load_config(value):
    base = Path.cwd()
    if isinstance(value, (str, Path)):
        base, value = (p := Path(value).expanduser().resolve()).parent, json.loads(p.read_text("utf-8"))
    if not isinstance(value, dict) or set(value) != {"library_path", "selection"} or value.get("selection") != "auto" or not isinstance(lp := value.get("library_path"), str) or not lp.strip():
        raise ValueError("Skills config requires library_path and selection=auto")
    return {"library_path": str((base / Path(lp).expanduser()).resolve()), "selection": "auto"}
