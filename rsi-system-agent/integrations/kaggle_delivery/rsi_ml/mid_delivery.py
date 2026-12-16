"""Type C delivery staging: companion dataset + private Kaggle kernel bundling."""
import ast, hashlib, json, re, shutil, time
from pathlib import Path
from rsi_ml.io import load, save
EXCLUDED_BUNDLE_NAMES = {".git", "__pycache__", ".ipynb_checkpoints", ".DS_Store", ".pytest_cache"}
_slugify = lambda raw, max_len=48: (re.sub(r"[^a-z0-9-]+", "-", str(raw or "").strip().lower()).strip("-") or "item")[:max_len].strip("-") or "item"
_unique_slug = lambda raw, max_len=48: f"{_slugify(raw, max_len=max(1, max_len - 7))}-{hashlib.sha1(str(raw).encode()).hexdigest()[:6]}"[:max_len].strip("-")
_is_external_symlink = lambda path, root: path.is_symlink() and not path.resolve().is_relative_to(Path(root).resolve())
def _iter_bundle_files(root):
    r = Path(root).resolve()
    return [p for p in sorted(r.rglob("*")) if p.is_file() and not _is_external_symlink(p, r) and not any(x in EXCLUDED_BUNDLE_NAMES for x in p.relative_to(r).parts)]
def _compute_file_fingerprint(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()
_compute_bundle_fingerprint = lambda root: hashlib.sha256(json.dumps([[p.relative_to(Path(root).resolve()).as_posix(), _compute_file_fingerprint(p)] for p in _iter_bundle_files(root)], ensure_ascii=False).encode()).hexdigest()
def _find_kernel_dir(bundle_dir):
    for c in (Path(bundle_dir), Path(bundle_dir) / "notebook"):
        if (c / "kernel-metadata.json").is_file():
            return c
    raise ValueError("bundle_dir lacks kernel-metadata.json")
_has_custom_payload = lambda bdir, k_src=None, code_name=None: any(not (p.parent.resolve() == (Path(k_src) if k_src else _find_kernel_dir(bdir)).resolve() and p.name in ({"kernel-metadata.json", code_name} if code_name else {"kernel-metadata.json"})) for p in _iter_bundle_files(bdir))
def _run_local_check(item, settings, run_dir):
    dv = (settings or {}).get("delivery_validation") if isinstance(settings, dict) else None
    if isinstance(dv, dict) and dv.get("command"):
        from rsi_ml.candidate_evaluation import evaluate
        if not isinstance(rec := evaluate({"item": item, "settings": settings, "run_dir": str(run_dir), "delivery_validation": dv}), dict) or rec.get("valid") is not True:
            raise ValueError(f"failed delivery validation: {rec}")
        item["delivery_check"] = rec
    return "kernel_push" if item.get("is_kernels_only") else "submit_pending"
def _inject_setup_after_future(source, setup):
    after = 0
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and after == 0) or (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            after = getattr(node, "end_lineno", node.lineno)
        else:
            break
    ls = source.splitlines(keepends=True)
    return "".join(ls[:after]) + "\n" + setup + "\n" + "".join(ls[after:]) if after > 0 else setup + "\n" + source
def validate_companion_archive(upload_dir):
    if not (p := Path(upload_dir)).is_dir() or any(f.is_symlink() for f in p.rglob("*")):
        raise ValueError(f"invalid companion dir or symlink found: {p}")
_companion_mount_source = lambda dslug: f"from pathlib import Path\nimport os\n_ms = [p for p in Path('/kaggle/input').rglob({dslug!r}) if p.is_dir()]\nif _ms:\n    os.environ.setdefault('RSI_MID_ASSET_ROOT', str(_ms[0]))\n    for _it in _ms[0].iterdir():\n        _d = Path.cwd() / _it.name\n        if not _d.exists():\n            try:\n                os.symlink(_it, _d)\n            except OSError:\n                pass\n"
def _check_kernel_source_size(kernel_dir, settings=None):
    mb = int(((settings or {}).get("max_kernel_source_bytes")) or 1048576) if isinstance(settings, dict) else int(settings or 1048576)
    cf = Path(kernel_dir) / str((load(Path(kernel_dir) / "kernel-metadata.json", default={}) or {}).get("code_file") or "")
    sz = cf.stat().st_size if cf.is_file() else sum(p.stat().st_size for p in _iter_bundle_files(kernel_dir))
    if sz > mb:
        raise ValueError(f"kernel_source_too_large: {sz} > {mb}")
    return sz
def _stage_dataset_and_kernel(item, settings, run_dir, owner):
    cfg = settings or {}
    comp, prefix = cfg.get("competition") or "", _slugify(cfg.get("prefix") or (cfg.get("competition") or "")[:12] or "rsi", 16)
    rid = item.setdefault("run_item_id", f"{Path(run_dir).resolve().name}:{int(float(item.get('created_epoch') or time.time()) * 1e6)}:{item['key']}")
    tag, staging = _unique_slug(rid, 22), Path(run_dir) / "mid-staging" / _unique_slug(item["key"], 48)
    upload, kernel = staging / "upload", staging / "kernel"
    for d in (upload, kernel):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    bdir = Path(item.get("bundle_dir") or (item.get("request") or {})["bundle_dir"])
    k_src = _find_kernel_dir(bdir)
    orig = load(k_src / "kernel-metadata.json") or {}
    if not (code_name := orig.get("code_file")) or not (k_src / code_name).is_file():
        raise ValueError("kernel-metadata.json code_file is missing")
    dslug, kslug = f"{prefix}-{tag}-mid-assets"[:50].strip("-"), f"{prefix}-{tag}-mid-infer"[:50].strip("-")
    dref, kref, broot, kr, max_cb, copied = f"{owner}/{dslug}", f"{owner}/{kslug}", bdir.resolve(), k_src.resolve(), cfg.get("max_companion_bytes"), 0
    def copy_fn(src, dst):
        nonlocal copied
        if max_cb is not None and (copied := copied + Path(src).stat().st_size) > max_cb:
            raise ValueError("companion payload exceeds byte limit")
        return shutil.copy2(src, dst)
    ign = lambda folder, names: {n for n in names if n in EXCLUDED_BUNDLE_NAMES or _is_external_symlink(Path(folder) / n, broot)}
    for ch in sorted(broot.iterdir()):
        if ch.name in EXCLUDED_BUNDLE_NAMES or _is_external_symlink(ch, broot) or (kr == broot and ch.name in ("kernel-metadata.json", code_name)):
            continue
        for s in ([s for s in sorted(ch.iterdir()) if s.name not in ("kernel-metadata.json", code_name, *EXCLUDED_BUNDLE_NAMES) and not _is_external_symlink(s, broot)] if ch.resolve() == kr else [ch]):
            shutil.copytree(s, upload / s.name, ignore=ign, copy_function=copy_fn) if s.is_dir() else copy_fn(s, upload / s.name)
    for slot, orig_p in (cfg.get("verified_originals") or {}).items():
        if Path(slot).name != slot or slot in (".", "..") or (upload / slot).exists():
            raise ValueError("verified original collides with companion payload path")
        shutil.copytree(orig_p, upload / slot, copy_function=copy_fn)
    has_payload, code_src, code_dst = any(upload.iterdir()), k_src / code_name, (kernel / code_name).resolve()
    if not code_dst.is_relative_to(kernel.resolve()):
        raise ValueError("kernel-metadata.json code_file escapes kernel directory")
    code_dst.parent.mkdir(parents=True, exist_ok=True)
    ds_sources = [s for s in (orig.get("dataset_sources") or []) if s and s != dref]
    if has_payload:
        save(upload / "dataset-metadata.json", {"id": dref, "title": dslug, "licenses": [{"name": "other"}], "description": "Private frozen MID inference assets."})
        setup = _companion_mount_source(dslug)
        if cfg.get("companion_staged_smoke"):
            validate_companion_archive(upload), (staging / "mount_assets.py").write_text(setup, "utf-8")
        if code_src.suffix == ".ipynb":
            nb = json.loads(code_src.read_text("utf-8"))
            nb.setdefault("cells", []).insert(0, {"id": "rsi-mid-assets", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": setup})
            save(code_dst, nb)
        else:
            code_dst.write_text(_inject_setup_after_future(code_src.read_text("utf-8"), setup), "utf-8")
        ds_sources.append(dref)
    else:
        shutil.copy2(code_src, code_dst)
    save(kernel / "kernel-metadata.json", {"id": kref, "title": kslug, "code_file": code_name, "language": orig.get("language", "python"), "kernel_type": orig.get("kernel_type", "script" if code_src.suffix == ".py" else "notebook"), "is_private": True, "enable_gpu": bool(orig.get("enable_gpu", False)), "enable_tpu": False, "enable_internet": False, "dataset_sources": ds_sources, "model_sources": list(orig.get("model_sources") or []), "competition_sources": [comp], "kernel_sources": list(orig.get("kernel_sources") or []), **({"machine_shape": orig["machine_shape"]} if orig.get("enable_gpu") and orig.get("machine_shape") else {}), **({"docker_image": orig["docker_image"]} if orig.get("docker_image") else {})})
    item["staged_fingerprint"] = item.get("bundle_fingerprint")
    return (upload if has_payload else None), kernel, (dref if has_payload else None), kref
