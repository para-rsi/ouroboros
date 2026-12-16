#!/usr/bin/env python3
"""Build and verify an immutable, pure-plumbing ouroboros_core + gen2_thin compat wheel and MANIFEST.json."""
from __future__ import annotations
import argparse, base64, csv, hashlib, io, json, os, subprocess, sys, zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUROBOROS_CORE_SRC = GEN2_THIN_SRC = REPO_ROOT / "integrations" / "ouroboros_core"
GEN2_THIN_SHIM_SRC = REPO_ROOT / "integrations" / "gen2_thin"
CORE_PACKAGE_NAME, PACKAGE_NAME, DIST_NAME, EXCLUDED_MODULES, FIXED_ZIP_TIME = "ouroboros_core", "gen2_thin", "gen2-thin", frozenset({"platform.py"}), (2026, 12, 7, 0, 0, 0)
FORBIDDEN_IMPORTS = ("integrations", "gen2_ops", "ouroboros_ops", "gen2_harness", "ouroboros_harness", "kaggle", "kagglesdk", "kaggle_delivery", "rsi_agent", "rsi_ml", "rsi_skills", "scripts")
_PROBE_TAIL = "import ouroboros_core, gen2_thin\nfrom gen2_thin._gpu import SITES, GpuContract, GpuLedger\nfrom gen2_thin._host import redact_text, identifier\nfrom gen2_thin.service import EARLY_FINISH_MODES\nfrom gen2_thin._errors import SubmitCircuitBreakerError, SubscriptionAuthError, SearchTransportError\nfrom gen2_thin.telemetry_export import extract_pi_usage\nassert sys.modules['gen2_thin._gpu'] is sys.modules['ouroboros_core._gpu']\nassert 'gpu224' in SITES and SITES['gpu224'].vram_tier == '24g' and EARLY_FINISH_MODES == ('allow', 'deny')\nassert redact_text('Bearer sk-1234567890abcdef12345') == 'Bearer [REDACTED]' and identifier('smoke-01') == 'smoke-01'\nassert extract_pi_usage({'input_tokens': 100, 'cached_input_tokens': 40, 'output_tokens': 20})['input'] == 60\nprint(json.dumps({'ok': not leaks, 'version': ouroboros_core.__version__, 'loaded_count': len(loaded), 'leaks': leaks}))\n"
def _read_key(path: Path, key: str) -> str | None:
    for raw in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        lhs, sep, rhs = raw.strip().partition("=")
        if sep and lhs.strip() == key and (val := rhs.strip().strip("\"'")):
            return val
    return None
def _resolve_sources(src_dir: Path, shim_dir: Path | None) -> tuple[Path, Path | None]:
    if src_dir.name == PACKAGE_NAME and (sib := src_dir.parent / CORE_PACKAGE_NAME).is_dir():
        return sib, src_dir
    return (src_dir, sib) if (shim_dir is None and src_dir.name == CORE_PACKAGE_NAME and (sib := src_dir.parent / PACKAGE_NAME).is_dir()) else (src_dir, shim_dir)
def collect_pure_files(src_dir: Path = OUROBOROS_CORE_SRC, *, shim_dir: Path | None = None) -> list[tuple[str, Path]]:
    core_dir, compat_dir = _resolve_sources(Path(src_dir), shim_dir)
    pkg, out = (CORE_PACKAGE_NAME if core_dir.name == CORE_PACKAGE_NAME else PACKAGE_NAME), []
    for path in sorted(core_dir.rglob("*")):
        rel = path.relative_to(core_dir)
        if not path.is_file() or "__pycache__" in path.parts or rel.suffix not in {".py", ".ts", ".mjs"} or (len(rel.parts) == 1 and rel.name in EXCLUDED_MODULES):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink forbidden inside pure {pkg} package: {path}")
        out.append((f"{pkg}/{rel.as_posix()}", path))
    if (entry := core_dir.parents[1] / "docker/gen2-dev/entrypoint").is_file():
        out.append((f"{pkg}/gen2-entrypoint", entry))
    if compat_dir is not None and (shim_init := compat_dir / "__init__.py").is_file():
        if shim_init.is_symlink():
            raise ValueError(f"Symlink forbidden inside compat {PACKAGE_NAME} shim: {shim_init}")
        out.append((f"{PACKAGE_NAME}/__init__.py", shim_init))
        out.extend((f"{PACKAGE_NAME}/{arc[len(CORE_PACKAGE_NAME) + 1:]}", src) for arc, src in list(out) if arc == f"{CORE_PACKAGE_NAME}/cli.py" or arc.startswith(f"{CORE_PACKAGE_NAME}/pi_extensions/"))
    if not out:
        raise RuntimeError(f"No package files found in {core_dir}")
    return out
def verify_wheel_purity(wheel_path: Path, expected_modules: list[str]) -> dict:
    head = f"import importlib, json, sys\nsys.path.insert(0, {str(wheel_path)!r})\nloaded = [m for m in {expected_modules!r} if importlib.import_module(m)]\nbad = {list(FORBIDDEN_IMPORTS)!r}\nleaks = sorted(n for n in sys.modules if any(n == b or n.startswith(b + '.') for b in bad))\n"
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", head + _PROBE_TAIL], capture_output=True, text=True, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated purity check failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if not report.get("ok") or report.get("leaks"):
        raise RuntimeError(f"Purity check detected forbidden imports: {report}")
    return report
def _zip_add(zf: zipfile.ZipFile, name: str, data: bytes, rows: list | None) -> None:
    zi = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
    zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, (0o100755 if name.endswith(("/cli.py", "/gen2-entrypoint")) else 0o100644) << 16
    zf.writestr(zi, data)
    if rows is not None:
        rows.append((name, f"sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')}", str(len(data))))
def build_release(output_dir: Path, *, src_dir: Path = OUROBOROS_CORE_SRC, repo_root: Path = REPO_ROOT, version: str | None = None, readonly: bool = False) -> dict:
    core_dir, compat_dir = _resolve_sources(Path(src_dir), None)
    ver, py_ver = version or _read_key(core_dir / "__init__.py", "__version__"), None if version else _read_key(repo_root / "packaging/gen2_thin/pyproject.toml", "version")
    if not ver or (py_ver and py_ver != ver):
        raise ValueError(f"Invalid or mismatched version: __init__.py={ver!r}, pyproject.toml={py_ver!r}")
    dist_info, wheel_name, output_dir = f"{PACKAGE_NAME}-{ver}.dist-info", f"{PACKAGE_NAME}-{ver}-py3-none-any.whl", Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    wheel_path, manifest_files, rows, modules = output_dir / wheel_name, [], [], []
    meta = (("METADATA", f"Metadata-Version: 2.1\nName: {DIST_NAME}\nVersion: {ver}\nRequires-Python: >=3.11\n"), ("WHEEL", "Wheel-Version: 1.0\nGenerator: build_ouroboros_core_wheel.py\nRoot-Is-Purelib: true\nTag: py3-none-any\n"), ("entry_points.txt", "[console_scripts]\ngen2-thin-cli = gen2_thin.cli:main\nouroboros-core-cli = ouroboros_core.cli:main\n"))
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, src in collect_pure_files(core_dir, shim_dir=compat_dir):
            _zip_add(zf, arc, data := src.read_bytes(), rows)
            manifest_files.append({"path": arc, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            if arc.endswith(".py"):
                modules.append(stem[:-9] if (stem := arc[:-3].replace("/", ".")).endswith(".__init__") else stem)
        for rel, txt in meta:
            _zip_add(zf, f"{dist_info}/{rel}", txt.encode("utf-8"), rows)
        csv.writer(buf := io.StringIO(), lineterminator="\n").writerows([*rows, (f"{dist_info}/RECORD", "", "")])
        _zip_add(zf, f"{dist_info}/RECORD", buf.getvalue().encode("utf-8"), None)
    try:
        commit = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    purity, wb = verify_wheel_purity(wheel_path, sorted(modules)), wheel_path.read_bytes()
    manifest = {"schema_version": 1, "package": PACKAGE_NAME, "core_package": CORE_PACKAGE_NAME, "distribution": DIST_NAME, "version": ver, "source_repo": str(repo_root.resolve()), "source_commit": commit, "wheel_filename": wheel_name, "wheel_bytes": len(wb), "wheel_sha256": hashlib.sha256(wb).hexdigest(), "excluded_modules": sorted(EXCLUDED_MODULES), "purity_check": purity, "files": manifest_files}
    (mpath := output_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    readonly and [os.chmod(p, mode) for p, mode in ((wheel_path, 0o444), (mpath, 0o444), (output_dir, 0o555))]
    return manifest
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, required=True)
    ap.add_argument("--version", default=None)
    ap.add_argument("--readonly", action="store_true")
    m = build_release(**vars(ap.parse_args(argv)))
    print(json.dumps({**{k: m[k] for k in ("version", "source_commit", "wheel_filename", "wheel_sha256", "purity_check")}, "file_count": len(m["files"])}, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
