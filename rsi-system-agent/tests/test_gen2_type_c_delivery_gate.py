"""Portable regression tests for Type C delivery gate, strict allowlisted diagnostics, and breaker safety."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "integrations") not in sys.path:
    sys.path.insert(0, str(REPO / "integrations"))

from integrations.gen2_ops.kaggle_account import KaggleProcess, _stage
from integrations.gen2_ops.kaggle_bridge import KaggleBridge, PlatformRejected
from integrations.gen2_ops.kaggle_task import DirectZipSchema, KaggleTask, TaskBinding
from integrations.gen2_thin.eval_queue import (
    DELIVERY_DIAGNOSTIC_PREFIX,
    EvalQueue,
    _read_sanitized_delivery_error,
    parse_public_delivery_diagnostic,
)
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.service import Host
import scripts.gen2_run as gen2_run


def _install_portable_rsi_ml(tmp_path: Path, monkeypatch, *, stage_hook=None) -> Path:
    """Create a portable synthetic rsi_ml package in tmp_path (zero host-specific paths)."""
    host_root = tmp_path / "synthetic-research-host"
    pkg = host_root / "src" / "rsi_ml"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "type_c_validator.py").write_text(
        """
import ast, json, re
from pathlib import Path

TEXT_EXTS = {'.py', '.ipynb', '.json', '.sh', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.txt', '.csv', '.tsv', '.md'}

def validate_type_c_bundle(candidate, *, forbid_patterns=None, require_sources_from=None, require_gpu=False):
    root = Path(candidate)
    meta_path = root / 'kernel-metadata.json'
    if not meta_path.is_file():
        return {'valid': False, 'error': 'ValueError: Bundle lacks kernel-metadata.json (root or notebook/)'}
    try:
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'valid': False, 'error': f'JSONDecodeError: {exc}'}
    if not isinstance(meta, dict):
        return {'valid': False, 'error': 'ValueError: kernel-metadata.json must be a JSON object'}
    if bool(meta.get('enable_internet', False)):
        return {'valid': False, 'error': 'ValueError: Type C offline bundle must set enable_internet=false'}
    if require_sources_from:
        bmeta = json.loads((Path(require_sources_from) / 'kernel-metadata.json').read_text(encoding='utf-8'))
        for field in ('kernel_sources', 'dataset_sources', 'model_sources'):
            expected = [x for x in (bmeta.get(field) or []) if x]
            actual = set(meta.get(field) or [])
            missing = [x for x in expected if x not in actual]
            if missing:
                return {'valid': False, 'error': f'ValueError: Type C delivery dropped required SOTA {field} from startpoint: {", ".join(missing)}'}
        if (require_gpu or bool(bmeta.get('enable_gpu', False))) and not bool(meta.get('enable_gpu', False)):
            return {'valid': False, 'error': 'ValueError: Type C delivery must keep enable_gpu=true matching SOTA startpoint'}
    elif require_gpu and not bool(meta.get('enable_gpu', False)):
        return {'valid': False, 'error': 'ValueError: Type C delivery must set enable_gpu=true'}
    code_file = meta.get('code_file')
    if not isinstance(code_file, str) or not code_file.strip():
        return {'valid': False, 'error': 'ValueError: kernel-metadata.json missing code_file'}
    code_path = root / code_file
    if not code_path.is_file():
        return {'valid': False, 'error': f'ValueError: Declared code_file missing inside bundle: {code_file}'}
    src = code_path.read_text(encoding='utf-8')
    if code_file.endswith('.py'):
        try:
            ast.parse(src)
        except SyntaxError as exc:
            return {'valid': False, 'error': f'SyntaxError: {exc}'}
    compiled = [re.compile(p, re.I) for p in (forbid_patterns or []) if p]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        data = p.read_bytes()
        if b'\\x00' in data[:8192]:
            continue
        txt = data.decode('utf-8', errors='replace')
        for pat in compiled:
            if pat.search(txt):
                return {'valid': False, 'error': f'ValueError: Forbidden pattern {pat.pattern!r} matched in {p.name}'}
    return {'valid': True, 'error': None}
""",
        encoding="utf-8",
    )
    (pkg / "mid_delivery.py").write_text(
        """
import json, shutil
from pathlib import Path

STAGE_CALLS = []
STAGE_HOOK = None

def _stage_dataset_and_kernel(item, settings, run_dir, owner):
    STAGE_CALLS.append(item['key'])
    if callable(STAGE_HOOK):
        return STAGE_HOOK(item, settings, run_dir, owner)
    bundle = Path(item['bundle_dir'])
    staging = Path(run_dir) / 'mid-staging' / item['key']
    upload = staging / 'upload'
    kernel = staging / 'kernel'
    upload.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)
    orig_meta = json.loads((bundle / 'kernel-metadata.json').read_text(encoding='utf-8'))
    code_name = orig_meta['code_file']
    for child in sorted(bundle.iterdir()):
        if child.name in ('kernel-metadata.json', code_name):
            continue
        dst = upload / child.name
        if child.is_dir():
            shutil.copytree(child, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(child, dst)
    has_payload = any(upload.iterdir())
    ds_ref = f'{owner}/gen2-{item["key"]}-mid-assets'
    k_ref = f'{owner}/gen2-{item["key"]}-mid-infer'
    code_dst = kernel / code_name
    code_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle / code_name, code_dst)
    ds_sources = list(orig_meta.get('dataset_sources') or [])
    if has_payload:
        ds_sources.append(ds_ref)
    meta = {
        **orig_meta,
        'id': k_ref,
        'is_private': bool(orig_meta.get('is_private', True)),
        'dataset_sources': ds_sources,
    }
    (kernel / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return (upload if has_payload else None), kernel, (ds_ref if has_payload else None), k_ref

def _check_kernel_source_size(kernel_dir, settings):
    limit = int((settings or {}).get('max_kernel_source_bytes', 950_000) or 0)
    if limit <= 0:
        return
    meta = json.loads((Path(kernel_dir) / 'kernel-metadata.json').read_text(encoding='utf-8'))
    code_path = Path(kernel_dir) / meta['code_file']
    if code_path.stat().st_size > limit:
        raise RuntimeError(f'Kernel source too large: {code_path.stat().st_size} > {limit}')
""",
        encoding="utf-8",
    )
    for mod in list(sys.modules):
        if mod == "rsi_ml" or mod.startswith("rsi_ml."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.syspath_prepend(str(host_root / "src"))
    import importlib

    pkg_mod = importlib.import_module("rsi_ml")
    val_mod = importlib.import_module("rsi_ml.type_c_validator")
    md_mod = importlib.import_module("rsi_ml.mid_delivery")
    # Register synthetic modules via monkeypatch so teardown removes them cleanly for subsequent test files.
    sys.modules.pop("rsi_ml", None)
    sys.modules.pop("rsi_ml.type_c_validator", None)
    sys.modules.pop("rsi_ml.mid_delivery", None)
    monkeypatch.setitem(sys.modules, "rsi_ml", pkg_mod)
    monkeypatch.setitem(sys.modules, "rsi_ml.type_c_validator", val_mod)
    monkeypatch.setitem(sys.modules, "rsi_ml.mid_delivery", md_mod)
    if stage_hook is not None:
        md_mod.STAGE_HOOK = stage_hook
    return host_root


def _write_bundle(
    root: Path,
    *,
    code_name: str = "infer.py",
    code_body: str = "print('ok')\n",
    dataset_sources: list[str] | None = None,
    kernel_sources: list[str] | None = None,
    model_sources: list[str] | None = None,
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = False,
    extra_files: dict[str, str | bytes] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    code_path = root / code_name
    code_path.parent.mkdir(parents=True, exist_ok=True)
    code_path.write_text(code_body, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        fpath = root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fpath.write_bytes(content)
        else:
            fpath.write_text(content, encoding="utf-8")
    meta = {
        "id": "approved-test/demo-kernel",
        "title": "Demo Kernel",
        "code_file": code_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": enable_internet,
        "dataset_sources": list(dataset_sources or []),
        "kernel_sources": list(kernel_sources or []),
        "model_sources": list(model_sources or []),
        "competition_sources": ["demo-comp"],
    }
    (root / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root


def _base_payload(tmp_path: Path, source: Path, baseline: Path | None, settings: dict) -> dict:
    return {
        "id": "e-test-cand-01",
        "artifact_path": str(source),
        "artifact_sha": "a" * 64,
        "account": "approved-test",
        "competition": "demo-comp",
        "outbox": str(tmp_path / "outbox"),
        "baseline": str(baseline) if baseline is not None else None,
        "settings": settings,
    }


def test_stage_relaxed_baseline_vs_strict_never_leaks_t0_sources(tmp_path, monkeypatch):
    _install_portable_rsi_ml(tmp_path, monkeypatch)
    baseline = _write_bundle(
        tmp_path / "baseline",
        dataset_sources=["pub/old-ds", "pub/keep-ds"],
        kernel_sources=["internal-owner/frozen-secret-t0-kernel"],
        enable_gpu=True,
    )
    candidate = _write_bundle(
        tmp_path / "candidate",
        dataset_sources=["pub/keep-ds", "pub/new-whitelisted-ds"],
        kernel_sources=[],
        enable_gpu=True,
    )
    settings = {
        "require_gpu": False,  # Implicit GPU floor from GPU T0 still enforced!
        "max_kernel_source_bytes": 950_000,
        "forbid_patterns": [r"NIST23"],
        "approved_sources": {
            "dataset_sources": ["pub/old-ds", "pub/keep-ds", "pub/new-whitelisted-ds"],
            "kernel_sources": ["internal-owner/frozen-secret-t0-kernel"],
            "model_sources": [],
        },
    }

    res = _stage(_base_payload(tmp_path, candidate, baseline, settings))
    assert "rejection" not in res
    assert res["sources"]["dataset_sources"] == ["pub/keep-ds", "pub/new-whitelisted-ds"]
    assert res["sources"]["kernel_sources"] == []

    # Severe 3: GPU T0 enforces implicit enable_gpu=true even when contract omits require_gpu.
    cpu_cand = _write_bundle(
        tmp_path / "cpu_cand",
        dataset_sources=["pub/keep-ds"],
        kernel_sources=[],
        enable_gpu=False,
    )
    cpu_res = _stage(_base_payload(tmp_path / "cpu", cpu_cand, baseline, settings))
    assert cpu_res == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_gpu_required"}

    # Severe 1: Strict mode rejects dropped baseline sources WITHOUT echoing frozen T0 internal source names.
    strict_res = _stage(
        _base_payload(tmp_path / "strict", candidate, baseline, {**settings, "require_baseline_sources": True})
    )
    assert strict_res == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_missing_baseline_sources"}
    assert "frozen-secret-t0-kernel" not in json.dumps(strict_res)


def test_stage_companion_csv_forbid_patterns_zero_leak_and_source_guards(tmp_path, monkeypatch):
    _install_portable_rsi_ml(tmp_path, monkeypatch)
    import rsi_ml.mid_delivery as md

    baseline = _write_bundle(tmp_path / "baseline", dataset_sources=["pub/ok"], enable_gpu=True)
    settings = {
        "require_gpu": True,
        "max_kernel_source_bytes": 500,
        "forbid_patterns": [r"/home/alice/my secret dir", r"\bzhitaoz\b", r"NIST23"],
        "approved_sources": {"dataset_sources": ["pub/ok"], "kernel_sources": [], "model_sources": []},
    }

    # Severe 4 + Severe 1: Companion CSV containing forbidden pattern is blocked with rule index only (never pattern text/path).
    cand_csv_forbid = _write_bundle(
        tmp_path / "c_csv_forbid",
        dataset_sources=["pub/ok"],
        extra_files={"lookup.csv": "id,src\n1,/home/alice/my secret dir/truth.csv\n"},
    )
    res_csv = _stage(_base_payload(tmp_path / "csv", cand_csv_forbid, baseline, settings))
    assert res_csv == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_forbidden_pattern: rule#1"}
    assert "my secret dir" not in json.dumps(res_csv)
    assert "lookup.csv" not in json.dumps(res_csv)

    # Binary companion file containing NUL bytes is skipped cleanly.
    cand_bin = _write_bundle(
        tmp_path / "c_bin",
        dataset_sources=["pub/ok"],
        extra_files={"weights.csv": b"\x00\x01NIST23\x00binary_blob"},
    )
    res_bin = _stage(_base_payload(tmp_path / "bin", cand_bin, baseline, settings))
    assert "rejection" not in res_bin

    # Minor 2: Pre-staging source allowlist blocks unapproved source BEFORE _stage_dataset_and_kernel runs.
    md.STAGE_CALLS.clear()
    cand_unapproved = _write_bundle(
        tmp_path / "c_unapproved",
        dataset_sources=["pub/ok", "evil/private-leak", "/home/alice/my secret dir/truth"],
    )
    res_unapproved = _stage(_base_payload(tmp_path / "unapp", cand_unapproved, baseline, settings))
    assert md.STAGE_CALLS == []
    assert res_unapproved["rejection"] == "type_c_bundle_rejected"
    assert res_unapproved["public_detail"] == "type_c_unapproved_source: dataset_sources=[[invalid-slug], evil/private-leak]"
    assert "my secret dir" not in res_unapproved["public_detail"]

    # Minor 2: approved_sources=None is handled safely as empty allowlist (never AttributeError).
    cand_none_allow = _write_bundle(tmp_path / "c_none_allow", dataset_sources=["pub/ok"])
    res_none_allow = _stage(_base_payload(tmp_path / "none_allow", cand_none_allow, baseline, {**settings, "approved_sources": None}))
    assert res_none_allow == {
        "rejection": "type_c_bundle_rejected",
        "public_detail": "type_c_unapproved_source: dataset_sources=[pub/ok]",
    }

    # Minor 2: Companion dataset_ref exemption applies strictly to dataset_sources, NEVER model_sources/kernel_sources.
    def _inject_companion_into_model_sources(item, s, run_dir, owner):
        staging = Path(run_dir) / "mid-staging" / item["key"]
        upload, kernel = staging / "upload", staging / "kernel"
        upload.mkdir(parents=True, exist_ok=True)
        kernel.mkdir(parents=True, exist_ok=True)
        (upload / "helper.txt").write_text("hi\n", encoding="utf-8")
        (kernel / "infer.py").write_text("print('ok')\n", encoding="utf-8")
        ds_ref = f"{owner}/gen2-{item['key']}-mid-assets"
        k_ref = f"{owner}/gen2-{item['key']}-mid-infer"
        (kernel / "kernel-metadata.json").write_text(
            json.dumps({
                "id": k_ref,
                "code_file": "infer.py",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": ["pub/ok", ds_ref],
                "model_sources": [ds_ref],
                "kernel_sources": [],
            }),
            encoding="utf-8",
        )
        return upload, kernel, ds_ref, k_ref

    md.STAGE_HOOK = _inject_companion_into_model_sources
    cand_ok = _write_bundle(tmp_path / "c_model_abuse", dataset_sources=["pub/ok"], extra_files={"helper.txt": "hi\n"})
    res_model_abuse = _stage(_base_payload(tmp_path / "model_abuse", cand_ok, baseline, settings))
    md.STAGE_HOOK = None
    assert res_model_abuse["rejection"] == "type_c_bundle_rejected"
    assert res_model_abuse["public_detail"] == "type_c_unapproved_source: model_sources=[approved-test/gen2-e-test-cand-01-mid-assets]"

    # Size limit returns pure numbers only (`bytes > limit`).
    cand_big = _write_bundle(tmp_path / "c_big", dataset_sources=["pub/ok"], code_body="x = '" + ("a" * 800) + "'\n")
    res_big = _stage(_base_payload(tmp_path / "big", cand_big, baseline, settings))
    assert res_big["rejection"] == "type_c_bundle_rejected"
    assert res_big["public_detail"].startswith("type_c_source_too_large: ")
    assert res_big["public_detail"].endswith(" > 500")
    assert parse_public_delivery_diagnostic(res_big["public_detail"]) == res_big["public_detail"]

    # Minor 3: Staging error (e.g., nested code_file failure) maps cleanly to type_c_bundle_rejected instead of crashing.
    def _boom_stage(*_a, **_kw):
        raise OSError("failed writing nested code_file /home/alice/my secret dir/x.py")

    md.STAGE_HOOK = _boom_stage
    res_boom = _stage(_base_payload(tmp_path / "boom", cand_ok, baseline, settings))
    md.STAGE_HOOK = None
    assert res_boom == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_bundle_rejected"}
    assert "my secret dir" not in json.dumps(res_boom)


def test_stage_cleans_outbox_on_staged_companion_forbid_pattern(tmp_path, monkeypatch):
    _install_portable_rsi_ml(tmp_path, monkeypatch)
    import rsi_ml.mid_delivery as md

    original = md._stage_dataset_and_kernel

    def stage(*args):
        upload, kernel, dataset_ref, kernel_ref = original(*args)
        (upload / "staged-only.txt").write_text("forbidden fixture marker\n")
        return upload, kernel, dataset_ref, kernel_ref

    monkeypatch.setattr(md, "_stage_dataset_and_kernel", stage)
    source = _write_bundle(tmp_path / "candidate", extra_files={"asset.txt": "source fixture"})
    payload = _base_payload(tmp_path, source, None, {"forbid_patterns": ["forbidden fixture marker"]})
    assert _stage(payload) == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_forbidden_pattern: rule#1"}
    assert not (Path(payload["outbox"]) / payload["id"]).exists()


@pytest.mark.parametrize("asset_path", ["/assets/foo", "file:///assets/foo"])
def test_stage_rejects_container_asset_paths(tmp_path, monkeypatch, asset_path):
    _install_portable_rsi_ml(tmp_path, monkeypatch)
    source = _write_bundle(tmp_path / "candidate", code_body=f"asset = {asset_path!r}\n")
    result = _stage(_base_payload(tmp_path, source, None, {}))
    assert result == {"rejection": "type_c_bundle_rejected", "public_detail": "type_c_local_asset_path"}


def test_smoke_and_direct_zip_zero_leak_and_malformed_csv(tmp_path, monkeypatch):
    host_root = _install_portable_rsi_ml(tmp_path, monkeypatch)
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")

    secret_leak = "GROUND_TRUTH=99.123 account=zhitaoz raw_key=abc987XYZ /home/alice/my secret dir/truth.csv"

    # 1. _invoke keeps PlatformRejected str(error) strictly as stable short code; rejects non-allowlisted public_detail.
    fake_runner = lambda *a, **kw: subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps({
            "rejection": "type_c_bundle_rejected",
            "public_detail": f"unapproved: {secret_leak}",
        }),
    )
    kp = KaggleProcess(sys.executable, host_root, tmp_path / "accounts.json", outbox=tmp_path / "outbox", runner=fake_runner)
    with pytest.raises(PlatformRejected) as exc_info:
        kp._invoke("stage", {"id": "e-1"}, authenticated=False)
    assert str(exc_info.value) == "type_c_bundle_rejected"
    assert exc_info.value.public_detail is None

    # 2. stage() NEVER forwards smoke stderr tail line; returns strictly structured rc=1 / timeout / schema_invalid.
    root = tmp_path / "task"
    root.mkdir()
    (root / "smoke.py").write_text("print('smoke')\n", encoding="utf-8")
    (root / "sample.csv").write_text("id,y\n1,0\n", encoding="utf-8")
    staged_kernel = tmp_path / "staged_k"
    staged_kernel.mkdir()
    lock = SimpleNamespace(files=[("smoke.py", "h1"), ("sample.csv", "h2")], verify=lambda: None)
    task = SimpleNamespace(type_c={"smoke_entrypoint": "smoke.py", "smoke_sample": "sample.csv", "smoke_timeout_seconds": 15})
    binding = SimpleNamespace(task=task, lock=lock, root=root, t0=root / "t0", schema=SimpleNamespace(check=lambda *a, **kw: None))

    kp2 = KaggleProcess(sys.executable, host_root, tmp_path / "accounts.json", outbox=tmp_path / "outbox")
    monkeypatch.setattr(kp2, "_invoke", lambda *a, **kw: {"kernel_dir": str(staged_kernel), "dataset_dir": None})

    class FailingSmokeSandbox:
        def __init__(self, _cfg):
            pass

        def run(self, _argv, *, timeout):
            return subprocess.CompletedProcess(args=[], returncode=2, stdout=b"", stderr=(secret_leak + "\n").encode())

    monkeypatch.setattr("integrations.gen2_ops.kaggle_account.Sandbox", FailingSmokeSandbox)
    with pytest.raises(PlatformRejected) as smoke_exc:
        kp2.stage({"id": "e-2", "filename": "submission.csv"}, binding)
    assert str(smoke_exc.value) == "type_c_staged_smoke_failed"
    assert smoke_exc.value.public_detail == "type_c_staged_smoke_failed: rc=2"
    assert "GROUND_TRUTH" not in (smoke_exc.value.public_detail or "")
    assert "zhitaoz" not in (smoke_exc.value.public_detail or "")
    assert "abc987XYZ" not in (smoke_exc.value.public_detail or "")
    assert "my secret dir" not in (smoke_exc.value.public_detail or "")

    # 3. Minor 3: Malformed CSV raising csv.Error maps cleanly to PlatformRejected(schema_invalid).
    class OkSmokeSandbox:
        def __init__(self, _cfg):
            pass

        def run(self, _argv, *, timeout):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")

    def _raise_csv_err(*_a, **_kw):
        raise csv.Error(f"bad csv near {secret_leak}")

    binding_bad_csv = SimpleNamespace(task=task, lock=lock, root=root, t0=root / "t0", schema=SimpleNamespace(check=_raise_csv_err))
    monkeypatch.setattr("integrations.gen2_ops.kaggle_account.Sandbox", OkSmokeSandbox)
    with pytest.raises(PlatformRejected) as csv_exc:
        kp2.stage({"id": "e-3", "filename": "submission.csv"}, binding_bad_csv)
    assert str(csv_exc.value) == "type_c_staged_smoke_failed"
    assert csv_exc.value.public_detail == "type_c_staged_smoke_failed: schema_invalid"

    # 4. Severe 1: Direct ZIP private validator failure NEVER leaks private validator error text.
    dz_root = tmp_path / "dz"
    dz_root.mkdir()
    dz_val = dz_root / "validate_delivery.py"
    dz_val.write_text(
        "import json, sys\n"
        "out = sys.argv[sys.argv.index('--output') + 1]\n"
        f"open(out, 'w').write(json.dumps({{'valid': False, 'error': {secret_leak!r}}}))\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    import zipfile

    cand_zip = tmp_path / "cand.zip"
    with zipfile.ZipFile(cand_zip, "w") as zf:
        zf.writestr("a.txt", "1")
    schema = DirectZipSchema(
        path=dz_root / "split.json",
        document={},
        delivery_entrypoint="validate_delivery.py",
        scorer_python=Path(sys.executable),
        delivery_python=Path(sys.executable),
    )
    dz_binding = TaskBinding(
        task=SimpleNamespace(submission_filename="submission.zip"),
        root=dz_root,
        env_root=dz_root,
        lock=SimpleNamespace(files=[]),
        schema=schema,
        t0=cand_zip,
    )
    with pytest.raises(PlatformRejected) as dz_exc:
        dz_binding.validate_direct_zip_delivery(cand_zip)
    assert str(dz_exc.value) == "direct_zip_delivery_rejected"
    assert dz_exc.value.public_detail == "direct_zip_delivery_rejected"
    assert "GROUND_TRUTH" not in str(dz_exc.value)


def test_severe2_invalidated_local_diagnostic_never_trips_circuit_breaker(tmp_path):
    """Severe 2: Local delivery rejections (even with 'invalidated' in slug/detail) never trip platform.py breaker."""
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    sq = Submissions(host, evals=SimpleNamespace(), research_end=time.time() + 3600, submission_end=time.time() + 7200)

    local_exc = PlatformRejected(
        "type_c_bundle_rejected",
        public_detail="type_c_unapproved_source: dataset_sources=[bad/invalidated-banned-ds]",
    )
    assert str(local_exc) == "type_c_bundle_rejected"
    assert sq.inspect_platform_response(local_exc) is None
    assert sq.circuit_breaker()["open"] is False

    # Even a dict whose failure is a local delivery rejection code and detail mentions 'invalidated' must not trip breaker.
    assert sq.inspect_platform_response({
        "phase": "failed",
        "failure": "type_c_bundle_rejected",
        "detail": "type_c_unapproved_source: dataset_sources=[bad/invalidated-ds]",
    }) is None
    assert sq.circuit_breaker()["open"] is False

    # Real platform revocation MUST still trip the circuit breaker.
    tripped = sq.inspect_platform_response({"blocked_reason": "submissions_disabled (HTTP 403)", "ref": "sub-99"})
    assert tripped is not None and tripped["open"] is True
    assert sq.circuit_breaker()["open"] is True


def test_gen2_run_cli_and_eval_queue_strict_allowlist_symlink_and_tail_read(tmp_path):
    """Layers 2 & 3 + Minor 1: Controlled DELIVERY_DIAGNOSTIC prefix, symlink rejection, bounded 16 KiB tail read."""
    # 1. gen2_run.py --judge-job delivery emits controlled DELIVERY_DIAGNOSTIC for allowlisted PlatformRejected,
    #    and hides arbitrary ValueError text behind delivery_rejected.
    probe_ok = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/integrations']; "
        "import scripts.gen2_run as gr; "
        "from integrations.gen2_ops.kaggle_bridge import PlatformRejected; "
        "gr.judge_job = lambda *_a: (_ for _ in ()).throw("
        "PlatformRejected('type_c_bundle_rejected', public_detail='type_c_unapproved_source: dataset_sources=[bad/ds]')); "
        "sys.argv = ['gen2_run.py', '--judge-job', sys.argv[2], 'e-cand-1', 'delivery']; "
        "gr.main()"
    )
    res_ok = subprocess.run([sys.executable, "-c", probe_ok, str(REPO), str(tmp_path)], capture_output=True, text=True, timeout=30)
    assert res_ok.returncode == 1
    assert f"{DELIVERY_DIAGNOSTIC_PREFIX}type_c_unapproved_source: dataset_sources=[bad/ds]\n" in res_ok.stderr
    assert "Gen2 failed: type_c_bundle_rejected\n" in res_ok.stderr

    probe_raw_valerr = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/integrations']; "
        "import scripts.gen2_run as gr; "
        "gr.judge_job = lambda *_a: (_ for _ in ()).throw("
        "ValueError('GROUND_TRUTH=42 account=zhitaoz /home/alice/my secret dir/truth.csv')); "
        "sys.argv = ['gen2_run.py', '--judge-job', sys.argv[2], 'e-cand-1', 'delivery']; "
        "gr.main()"
    )
    res_raw = subprocess.run([sys.executable, "-c", probe_raw_valerr, str(REPO), str(tmp_path)], capture_output=True, text=True, timeout=30)
    assert res_raw.returncode == 1
    assert f"{DELIVERY_DIAGNOSTIC_PREFIX}delivery_rejected\n" in res_raw.stderr
    assert "GROUND_TRUTH" not in res_raw.stderr
    assert "zhitaoz" not in res_raw.stderr
    assert "my secret dir" not in res_raw.stderr

    # 2. Minor 1: Symlink rejection, out-of-root rejection, and bounded 16 KiB tail read.
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    outside = tmp_path / "outside.log"
    outside.write_text(f"{DELIVERY_DIAGNOSTIC_PREFIX}type_c_not_private\n", encoding="utf-8")
    sym = host / "e-sym-delivery.log"
    os.symlink(outside, sym)
    assert _read_sanitized_delivery_error(sym, allowed_root=host) == "delivery_rejected"
    assert _read_sanitized_delivery_error(outside, allowed_root=host) == "delivery_rejected"

    big_log = host / "e-big-delivery.log"
    big_log.write_text(("X" * 40000) + f"\n{DELIVERY_DIAGNOSTIC_PREFIX}type_c_source_too_large: 955636 > 950000\n", encoding="utf-8")
    assert _read_sanitized_delivery_error(big_log, allowed_root=host) == "type_c_source_too_large: 955636 > 950000"

    head_only_log = host / "e-head-delivery.log"
    head_only_log.write_text(f"{DELIVERY_DIAGNOSTIC_PREFIX}type_c_not_private\n" + ("Y" * 40000) + "\n", encoding="utf-8")
    assert _read_sanitized_delivery_error(head_only_log, allowed_root=host) == "delivery_rejected"

    poison_log = host / "e-poison-delivery.log"
    poison_log.write_text(f"{DELIVERY_DIAGNOSTIC_PREFIX}type_c_bundle_rejected: GROUND_TRUTH=99 /home/alice/my secret dir\n", encoding="utf-8")
    assert _read_sanitized_delivery_error(poison_log, allowed_root=host) == "delivery_rejected"

    # 3. End-to-end EvalQueue + Host._public_eval_row defense-in-depth.
    work = tmp_path / "work"
    work.mkdir()
    (work / "cand.py").write_text("print('ok')\n", encoding="utf-8")
    score_ok = [sys.executable, "-c", 'import json; print(json.dumps({"dev_score": 0.52, "proxy_score": 0.50}))']
    delivery_fail = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "sys.stderr.write('DELIVERY_DIAGNOSTIC: type_c_unapproved_source: dataset_sources=[evil/ds]\\n'); "
            "sys.exit(1)"
        ),
    ]
    queue = EvalQueue(
        host,
        work,
        ("mrr25", "fixed", 0),
        time.time() + 120,
        [("score", 30, lambda _r, _a: score_ok), ("delivery", 30, lambda _r, _a: delivery_fail)],
        concurrency=1,
    )
    try:
        eid = queue.submit({"artifact": "cand.py", "entry": "cand.py", "note": "test"})["eval_id"]
        deadline = time.time() + 15
        while time.time() < deadline:
            row = queue.status(eid)
            if row["state"] not in ("queued", "running"):
                break
            time.sleep(0.05)
    finally:
        queue.close()

    assert row["state"] == "error"
    assert row["delivery_error"] == "type_c_unapproved_source: dataset_sources=[evil/ds]"
    assert row["error"] == "delivery_failed: type_c_unapproved_source: dataset_sources=[evil/ds]"

    svc = SimpleNamespace(_top_worst_slices=Host._top_worst_slices, public_scores=lambda: {})
    public = Host._public_eval_row(svc, row)
    assert public["delivery_error"] == "type_c_unapproved_source: dataset_sources=[evil/ds]"

    # Tampered row with unallowlisted delivery_error is sanitized to delivery_rejected at Host boundary too.
    tampered = {**row, "delivery_error": "GROUND_TRUTH=123 /home/alice/secret", "error": "delivery_failed: GROUND_TRUTH=123"}
    public_tampered = Host._public_eval_row(svc, tampered)
    assert public_tampered["delivery_error"] == "delivery_rejected"
    assert public_tampered["error"] == "delivery_failed: delivery_rejected"
    assert "GROUND_TRUTH" not in json.dumps(public_tampered)


def test_severe5_legacy_resume_locks_strict_baseline_sources(tmp_path):
    """Severe 5: Fresh runs default to False & freeze it; legacy resumes lacking the field stay strict True."""
    # Fresh run without explicit contract key -> False
    assert gen2_run._resolve_type_c_require_baseline_sources({}, frozen_policy=None) is False
    # Fresh run with explicit True -> True
    assert gen2_run._resolve_type_c_require_baseline_sources({"require_baseline_sources": True}, frozen_policy=None) is True
    # Frozen new run with False -> False
    assert gen2_run._resolve_type_c_require_baseline_sources({}, frozen_policy={"type_c_require_baseline_sources": False}) is False
    # Historical legacy run lacking type_c_require_baseline_sources -> conservative strict True
    assert gen2_run._resolve_type_c_require_baseline_sources({}, frozen_policy={"line": "kaggle-live"}) is True

    # Resume policy drift checks: legacy run resumes cleanly at True, rejects silent relaxation to False.
    legacy_lp = {"line": "kaggle-live", "worker": "gpu16", "mode": "live", "startpoint": {"mode": "warm"}}
    gen2_run._compare_resume_launch_policy(legacy_lp, {**legacy_lp, "type_c_require_baseline_sources": True})
    with pytest.raises(ValueError, match="type_c_require_baseline_sources"):
        gen2_run._compare_resume_launch_policy(legacy_lp, {**legacy_lp, "type_c_require_baseline_sources": False})

    # KaggleBridge._stage_tracked propagates conservative True when LAUNCH_POLICY.json lacks the key.
    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)
    (priv / "LAUNCH_POLICY.json").write_text(json.dumps(legacy_lp), encoding="utf-8")
    seen_payloads = []
    fake_platform = SimpleNamespace(
        stage=lambda payload, _binding: (seen_payloads.append(dict(payload)), {"kernel_dir": str(tmp_path), "kernel_ref": "a/b"})[1]
    )
    bridge = object.__new__(KaggleBridge)
    bridge.run = priv
    bridge.platform = fake_platform
    bridge.binding = SimpleNamespace()
    bridge.clock = time.time
    bridge.active_op_deadline = None
    bridge._write_payload = lambda row, _op: dict(row)
    bridge._stage_tracked({"id": "e-legacy"})
    assert seen_payloads[-1]["require_baseline_sources"] is True

    # New run with frozen False propagates False.
    (priv / "LAUNCH_POLICY.json").write_text(json.dumps({**legacy_lp, "type_c_require_baseline_sources": False}), encoding="utf-8")
    bridge._stage_tracked({"id": "e-new"})
    assert seen_payloads[-1]["require_baseline_sources"] is False
