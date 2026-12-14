#!/usr/bin/env python3
"""Build and verify an immutable, pure-plumbing gen2_thin wheel and release MANIFEST.json."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
GEN2_THIN_SRC = REPO_ROOT / "integrations" / "gen2_thin"
PACKAGE_NAME = "gen2_thin"
DIST_NAME = "gen2-thin"
EXCLUDED_MODULES = frozenset({"platform.py"})
FORBIDDEN_IMPORTS = (
    "integrations",
    "gen2_ops",
    "gen2_harness",
    "kaggle",
    "kagglesdk",
    "kaggle_delivery",
    "rsi_agent",
    "rsi_ml",
    "rsi_skills",
    "scripts",
)
FIXED_ZIP_TIME = (2026, 12, 7, 0, 0, 0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def _read_version(src_dir: Path) -> str:
    init_py = src_dir / "__init__.py"
    for line in init_py.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("__version__"):
            _, _, rhs = line.partition("=")
            ver = rhs.strip().strip("\"'")
            if ver:
                return ver
    raise ValueError(f"Could not determine __version__ from {init_py}")


def _read_pyproject_version(repo_root: Path) -> str | None:
    pyproject = repo_root / "packaging" / "gen2_thin" / "pyproject.toml"
    if not pyproject.is_file():
        return None
    for line in pyproject.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("version"):
            _, sep, rhs = stripped.partition("=")
            if sep:
                ver = rhs.strip().strip("\"'")
                if ver:
                    return ver
    return None


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def collect_pure_files(src_dir: Path = GEN2_THIN_SRC) -> list[tuple[str, Path]]:
    """Collect all pure-plumbing source and Pi extension assets, excluding business modules."""
    collected: list[tuple[str, Path]] = []
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        rel = path.relative_to(src_dir)
        if len(rel.parts) == 1 and rel.name in EXCLUDED_MODULES:
            continue
        if rel.suffix not in {".py", ".ts", ".mjs"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink forbidden inside pure gen2_thin package: {path}")
        collected.append((f"{PACKAGE_NAME}/{rel.as_posix()}", path))
    if not collected:
        raise RuntimeError(f"No package files found in {src_dir}")
    return collected


def verify_wheel_purity(wheel_path: Path, expected_modules: list[str]) -> dict:
    """Import every packaged module under `python3 -I` with ONLY the wheel on sys.path."""
    probe = f"""
import importlib, json, sys
sys.path.insert(0, {str(wheel_path)!r})
modules = {expected_modules!r}
loaded = []
for mod in modules:
    importlib.import_module(mod)
    loaded.append(mod)
forbidden = {list(FORBIDDEN_IMPORTS)!r}
leaks = sorted(
    name for name in sys.modules
    if any(name == bad or name.startswith(bad + ".") for bad in forbidden)
)
import gen2_thin
from gen2_thin._gpu import SITES, GpuContract, GpuLedger
from gen2_thin._host import redact_text, identifier
from gen2_thin._errors import SubmitCircuitBreakerError, SubscriptionAuthError, SearchTransportError
from gen2_thin.service import EARLY_FINISH_MODES
from gen2_thin.telemetry_export import extract_pi_usage
assert "gpu224" in SITES and SITES["gpu224"].vram_tier == "24g"
assert EARLY_FINISH_MODES == ("allow", "deny")
assert redact_text("Bearer sk-1234567890abcdef12345") == "Bearer [REDACTED]"
assert identifier("smoke-01") == "smoke-01"
assert extract_pi_usage({{"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20}})["input"] == 60
print(json.dumps({{"ok": not leaks, "version": gen2_thin.__version__, "loaded_count": len(loaded), "leaks": leaks}}))
"""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated purity check failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    if not report.get("ok") or report.get("leaks"):
        raise RuntimeError(f"Purity check detected forbidden imports: {report}")
    return report


def build_release(
    output_dir: Path,
    *,
    src_dir: Path = GEN2_THIN_SRC,
    repo_root: Path = REPO_ROOT,
    version: str | None = None,
    readonly: bool = False,
) -> dict:
    """Build deterministic PEP 427 wheel + MANIFEST.json and verify offline import purity."""
    ver = version or _read_version(src_dir)
    if version is None:
        pyproject_ver = _read_pyproject_version(repo_root)
        if pyproject_ver is not None and pyproject_ver != ver:
            raise ValueError(
                f"Version mismatch between {src_dir / '__init__.py'} ({ver}) "
                f"and packaging/gen2_thin/pyproject.toml ({pyproject_ver})"
            )
    dist_info = f"{PACKAGE_NAME}-{ver}.dist-info"
    wheel_name = f"{PACKAGE_NAME}-{ver}-py3-none-any.whl"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = output_dir / wheel_name

    files = collect_pure_files(src_dir)
    manifest_files: list[dict] = []
    record_rows: list[tuple[str, str, str]] = []
    module_names: list[str] = []

    metadata_text = "\n".join([
        "Metadata-Version: 2.1",
        f"Name: {DIST_NAME}",
        f"Version: {ver}",
        "Summary: Pure-plumbing Gen 2 Docker, frozen Pi 1.8.0 executor, SQLite WAL budget, ModelRelay, telemetry export, and U-Local base",
        "Requires-Python: >=3.11",
        "",
    ]).encode("utf-8")

    wheel_meta_text = "\n".join([
        "Wheel-Version: 1.0",
        "Generator: build_gen2_thin_wheel.py",
        "Root-Is-Purelib: true",
        "Tag: py3-none-any",
        "",
    ]).encode("utf-8")

    entry_points_text = "[console_scripts]\ngen2-thin-cli = gen2_thin.cli:main\n".encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, src_path in files:
            data = src_path.read_bytes()
            zinfo = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o100644 << 16
            zf.writestr(zinfo, data)
            record_rows.append((arcname, _record_hash(data), str(len(data))))
            manifest_files.append({
                "path": arcname,
                "bytes": len(data),
                "sha256": _sha256_bytes(data),
            })
            if arcname.endswith(".py"):
                stem = arcname[:-3].replace("/", ".")
                if stem.endswith(".__init__"):
                    stem = stem[: -len(".__init__")]
                module_names.append(stem)

        for rel_name, payload in (
            (f"{dist_info}/METADATA", metadata_text),
            (f"{dist_info}/WHEEL", wheel_meta_text),
            (f"{dist_info}/entry_points.txt", entry_points_text),
        ):
            zinfo = zipfile.ZipInfo(rel_name, date_time=FIXED_ZIP_TIME)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o100644 << 16
            zf.writestr(zinfo, payload)
            record_rows.append((rel_name, _record_hash(payload), str(len(payload))))

        record_arcname = f"{dist_info}/RECORD"
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        for row in record_rows:
            writer.writerow(row)
        writer.writerow((record_arcname, "", ""))
        record_bytes = buf.getvalue().encode("utf-8")
        zinfo = zipfile.ZipInfo(record_arcname, date_time=FIXED_ZIP_TIME)
        zinfo.compress_type = zipfile.ZIP_DEFLATED
        zinfo.external_attr = 0o100644 << 16
        zf.writestr(zinfo, record_bytes)

    purity = verify_wheel_purity(wheel_path, sorted(module_names))
    wheel_bytes = wheel_path.read_bytes()
    manifest = {
        "schema_version": 1,
        "package": PACKAGE_NAME,
        "distribution": DIST_NAME,
        "version": ver,
        "source_repo": str(repo_root.resolve()),
        "source_commit": _git_head(repo_root),
        "wheel_filename": wheel_name,
        "wheel_bytes": len(wheel_bytes),
        "wheel_sha256": _sha256_bytes(wheel_bytes),
        "excluded_modules": sorted(EXCLUDED_MODULES),
        "purity_check": purity,
        "files": manifest_files,
    }
    manifest_path = output_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if readonly:
        os.chmod(wheel_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(manifest_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(output_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write wheel and MANIFEST.json")
    parser.add_argument("--version", default=None, help="Override version string")
    parser.add_argument("--readonly", action="store_true", help="Lock output files (0444) and directory (0555)")
    args = parser.parse_args(argv)
    manifest = build_release(args.output_dir, version=args.version, readonly=args.readonly)
    print(json.dumps({
        "version": manifest["version"],
        "source_commit": manifest["source_commit"],
        "wheel_filename": manifest["wheel_filename"],
        "wheel_sha256": manifest["wheel_sha256"],
        "file_count": len(manifest["files"]),
        "purity_check": manifest["purity_check"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
