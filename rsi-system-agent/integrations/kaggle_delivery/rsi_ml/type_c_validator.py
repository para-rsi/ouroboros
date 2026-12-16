"""Offline validator for Kaggle Type C code-competition delivery bundles."""
import ast, json, re, sys
from pathlib import Path
from rsi_ml.io import save
EXCLUDED_NAMES = {".git", "__pycache__", ".ipynb_checkpoints", ".DS_Store", ".pytest_cache"}
ZERO_BYTE_ALLOWED_NAMES = {"__init__.py", ".gitkeep", ".keep", "py.typed"}
TEXT_SCAN_EXTS = COMPANION_TEXT_EXTS = {".py", ".ipynb", ".sh", ".json", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".ini"}
IPYTHON_HELP_RE = re.compile(r"^\s*([!%]|[A-Za-z_][\w.]*\?\??\s*$)")
_FORBIDDEN_RE = [("internet_url", re.compile(r"https?://(?!127\.0\.0\.1|localhost)", re.I)), ("pip_install", re.compile(r"\bpip\s+install\b", re.I)), ("network_tool", re.compile(r"\b(curl|wget|git\s+clone|huggingface-cli)\b", re.I)), ("host_path", re.compile(r"(/mnt/zt/|/mnt/disk\d+/|/home/[A-Za-z0-9_.-]+/)")), ("kaggle_secret", re.compile(r"KAGGLE_API_TOKEN|kaggle\.json|rsi-secrets"))]
def _check_python_syntax(path):
    txt = path.read_text("utf-8", errors="replace")
    if path.suffix == ".ipynb":
        [ast.parse("\n".join("" if IPYTHON_HELP_RE.match(ln) else ln for ln in "".join(c.get("source") or []).splitlines()), filename=f"{path.name}:cell{i}") for i, c in enumerate(json.loads(txt).get("cells") or []) if c.get("cell_type") == "code"]
    else:
        ast.parse(txt, filename=str(path))
def validate_type_c_bundle(bundle_dir, *, report_path=None, required_sources=None, baseline_dir=None, allow_internet=False, **kwargs):
    root, errs, files = Path(bundle_dir).resolve(), [], []
    if not root.is_dir():
        errs.append(f"bundle_dir missing: {root}")
    else:
        if not (mp := root / "kernel-metadata.json").is_file():
            errs.append("kernel-metadata.json missing")
        else:
            try:
                if not isinstance(meta := json.loads(mp.read_text("utf-8")), dict):
                    errs.append("kernel-metadata.json must be an object")
                else:
                    errs.extend([*(f"metadata missing {k}" for k in ("id", "title", "code_file", "language", "kernel_type") if not str(meta.get(k) or "").strip()), *(["is_private must be true"] if meta.get("is_private") is not True else []), *(["enable_internet must be false for offline Type C"] if not allow_internet and meta.get("enable_internet") is True else []), *([f"code_file missing: {cf}"] if (cf := str(meta.get("code_file") or "").strip()) and not (root / cf).is_file() else []), *(f"missing required source: {s}" for s in (required_sources or []) if s not in (set(meta.get("competition_sources") or []) | set(meta.get("dataset_sources") or []) | set(meta.get("model_sources") or [])))])
            except Exception as exc:
                errs.append(f"invalid kernel-metadata.json: {exc}")
        for p in sorted(root.rglob("*")):
            if any(part in EXCLUDED_NAMES for part in p.relative_to(root).parts):
                continue
            if p.is_symlink():
                errs.append(f"symlink not allowed: {p.name}")
            elif p.is_file():
                files.append(rel := p.relative_to(root).as_posix())
                p.stat().st_size == 0 and p.name not in ZERO_BYTE_ALLOWED_NAMES and errs.append(f"empty file: {rel}")
                if p.suffix in (".py", ".ipynb"):
                    try:
                        _check_python_syntax(p)
                    except Exception as exc:
                        errs.append(f"syntax error in {rel}: {exc}")
                if not allow_internet and p.suffix.lower() in TEXT_SCAN_EXTS and p.stat().st_size <= 2 * 1024 * 1024:
                    txt = p.read_text("utf-8", errors="replace")
                    errs.extend(f"{p.name}: forbidden {tag}" for tag, rx in _FORBIDDEN_RE if rx.search(txt))
    res = {"ok": not errs, "passed": not errs, "bundle_dir": str(root), "errors": errs, "warnings": [], "file_count": len(files)}
    report_path and save(report_path, res)
    return res
def main(argv=None):
    if not (args := list(sys.argv[1:] if argv is None else argv)):
        return 2
    res = validate_type_c_bundle(args[0], report_path=args[1] if len(args) > 1 else None)
    return print(json.dumps(res, ensure_ascii=False, indent=2)) or (0 if res["ok"] else 1)
if __name__ == "__main__":
    sys.exit(main())
