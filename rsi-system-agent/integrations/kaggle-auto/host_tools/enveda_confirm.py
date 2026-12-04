"""Advisory-only stability & on-demand confirmation engine for Enveda CASMI26.

Locks R5 OFF (59270647, Kaggle Public LB 0.509) on isolated ruler-v2-20261204 as the sole baseline
anchor, rejects bare cached prediction CSVs and unsupported entry types, verifies zero-overlap
proof + Stage 7 isolated extlib overlay + full candidate bundle (notebook + MID external assets)
SHA-256 provenance, recomputes official RDKit 2026.03.3 MRR@25 (stereo stripped before tautomer
canonicalization) strictly on the trusted host, and enforces atomic flock-guarded confirm ledger
(hard cap <= 2 distinct candidates/batch) plus per-host/card GPU lease locks.

Runtime environment:
  Pure-CPU official scoring requires RDKit 2026.03.3, NumPy, pandas, and PyArrow (e.g.
  `/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv-enveda/bin/python`
  or `/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv/bin/python` with RDKit
  2026.03.3 installed, running with `CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Iterator

DEFAULT_DATA_ROOT = Path("/mnt/disk3/zengzhitao/enveda-clean-push-20261203/local-fullstack-runner/ruler-v2-20261204")
DEFAULT_OFFICIAL_METRIC_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/resources/enveda")
DEFAULT_SHARED_INPUT_ROOT = Path("/mnt/disk3/zengzhitao/shared-resources/enveda-clean-29")
DEFAULT_ENVEDA_VENV_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv-enveda")
DEFAULT_MUSIC_SITE_PACKAGES = Path("/mnt/disk1/zengzhitao/music/.venv/lib/python3.12/site-packages")
DEFAULT_GPU_LOCK_DIR = Path("/mnt/disk3/zengzhitao/rsi-gpu-leases")
DEFAULT_LEDGER_NAME = "enveda_confirm_ledger.json"
DEFAULT_LEDGER_PATH = DEFAULT_DATA_ROOT / DEFAULT_LEDGER_NAME

ANCHOR_REF, ANCHOR_NAME, ANCHOR_PUBLIC_LB = "59270647", "R5 OFF", 0.509
ANCHOR_NOTEBOOK_SHA256 = "86a92b8cd424c064987a6901b847d2c7983ae6e13ea433bcea9baa23586c403e"
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 10000, 20261204
GPU_IDLE_MAX_MIB, GPU_IDLE_MAX_UTIL_PCT = 500, 5
MAX_CONFIRM_PER_BATCH = 2
FORBIDDEN_CACHE_SUFFIXES = frozenset({".csv", ".parquet", ".npz", ".npy", ".tsv", ".feather", ".json"})

TIER_SPECS: dict[str, dict[str, Any]] = {
    "dev": {
        "tier": "pilot60", "n_molecules": 60,
        "gt_rel": Path("eval-v2/pilot60/ground_truth.parquet"),
        "gt_sha256": "77b6f61e354a087b21d2bd4635fc162c0770ba6d49bcd128252d279ade7bd8a6",
        "anchor_run_rel": Path("runs/pilot60-r5-off"),
        "anchor_sub_sha256": "7d56e6aa665ea20cf85f1f16c43c569343091a72c83be6e545fb681bb4b03048",
    },
    "confirm": {
        "tier": "full240", "n_molecules": 240,
        "gt_rel": Path("eval-v2/ground_truth.parquet"),
        "gt_sha256": "80a1abadc0619f17e3211a1a4f4fbeed1a91cacca52e226f202578803c3bee2a",
        "anchor_run_rel": Path("runs/full240-r5-off"),
        "anchor_sub_sha256": "f9ed3ef37744401d8fdb786280c9a84c0c625634b72c94714701212fa7b6618e",
    },
}

RDKIT_ENV_HINT = (
    "Requires pure-CPU Python env with RDKit 2026.03.3, NumPy, pandas, and PyArrow\n"
    "(e.g. /mnt/disk1/zengzhitao/rsi-lab/unified-rsi-ml-mvp-20261015/.venv-enveda/bin/python\n"
    " or unified-rsi-ml-mvp-20261015/.venv/bin/python with RDKit 2026.03.3 and CUDA_VISIBLE_DEVICES='')."
)

# Ground-truth-free isolated container notebook runner (zero ground_truth.parquet access).
_ISOLATED_CONTAINER_RUNNER_SRC = """#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path

os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
os.environ["MPLBACKEND"] = "Agg"
WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(WORK_DIR)

nb_path = Path(os.environ["EXAM_NOTEBOOK_PATH"])
arm = os.environ.get("EXAM_ARM_NAME", "candidate")
tier = os.environ.get("EXAM_TIER", "unknown")
nb_bytes = nb_path.read_bytes()
nb_sha = hashlib.sha256(nb_bytes).hexdigest()
nb = json.loads(nb_bytes.decode("utf-8"))
c0 = "".join(nb["cells"][0].get("source", [])) if nb.get("cells") else ""
has_mid_c0 = "_mid_mounts" in c0

def is_plot_only(src: str, idx: int) -> bool:
    fl = next((l.strip() for l in src.splitlines() if l.strip()), "")
    if "Figure " in fl or "Figures " in fl or fl.startswith("# What each layer did"):
        return True
    return idx in ((5, 7, 9, 40, 41, 43, 45, 47, 49) if has_mid_c0 else (4, 6, 8, 39, 40, 42, 44, 46, 48))

scope = {"__name__": "__main__"}
timings, fatal = [], False
t_start = time.time()
for idx, cell in enumerate(nb.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    fl = next((l.strip() for l in src.splitlines() if l.strip()), "")[:90]
    if "_run_analog_consensus" in src and (WORK_DIR / "submission.csv").is_file():
        shutil.copy2(WORK_DIR / "submission.csv", WORK_DIR / "submission_before_c53.csv")
    t0 = time.time()
    try:
        exec(compile(src, f"{arm}_cell_{idx:02d}.py", "exec"), scope)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        timings.append({"cell": idx, "first_line": fl, "seconds": round(time.time() - t0, 2), "status": "error", "error": err})
        if not is_plot_only(src, idx):
            fatal = True
            break
        continue
    timings.append({"cell": idx, "first_line": fl, "seconds": round(time.time() - t0, 2), "status": "ok"})

total_s = round(time.time() - t_start, 2)
sub = WORK_DIR / "submission.csv"
sub_sha = hashlib.sha256(sub.read_bytes()).hexdigest() if sub.is_file() else ""
(WORK_DIR / "local_cell_timings.json").write_text(json.dumps({
    "arm": arm, "tier": tier, "total_seconds": total_s,
    "notebook": os.environ.get("EXAM_HOST_NOTEBOOK_PATH", str(nb_path)),
    "notebook_sha256": nb_sha, "n_cells_total": len(nb.get("cells", [])), "cells": timings,
}, indent=2))
(WORK_DIR / "local_eval_summary.json").write_text(json.dumps({
    "arm": arm, "tier": tier,
    "notebook": os.environ.get("EXAM_HOST_NOTEBOOK_PATH", str(nb_path)),
    "notebook_sha256": nb_sha, "total_seconds": total_s,
    "cell_errors": [c for c in timings if c["status"] != "ok"],
    "submission_csv_sha256": sub_sha,
    "layer_scores": ([{"file": "/kaggle/working/submission.csv", "sha256": sub_sha}] if sub_sha else []),
}, indent=2))
if fatal or not sub_sha:
    sys.exit(1)
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_directory(root: Path) -> str:
    h = hashlib.sha256()
    base = Path(root).resolve()
    files = sorted(p for p in base.rglob("*") if p.is_file())
    for fp in files:
        rel = fp.relative_to(base).as_posix()
        h.update(f"{rel}:{sha256_file(fp)}\n".encode("utf-8"))
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


@contextmanager
def _ledger_lock(ledger_path: Path) -> Iterator[None]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(ledger_path.parent / f"{ledger_path.name}.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _validate_max_per_batch(max_per_batch: int) -> int:
    if not isinstance(max_per_batch, int) or isinstance(max_per_batch, bool) or not (1 <= max_per_batch <= MAX_CONFIRM_PER_BATCH):
        raise ValueError(f"max_per_batch must be between 1 and {MAX_CONFIRM_PER_BATCH} (hard confirm cap), got {max_per_batch!r}")
    return max_per_batch


def _extract_declared_mid_sources(meta: dict[str, Any], nb_entry: Path, shared_input_root: Path | None) -> list[str]:
    shared_names = {d.name for d in shared_input_root.iterdir() if d.is_dir()} if (shared_input_root and shared_input_root.is_dir()) else set()
    declared: list[str] = []
    for ds in meta.get("dataset_sources") or []:
        if not isinstance(ds, str) or "/" not in ds:
            continue
        slug = ds.rsplit("/", 1)[-1].strip()
        if slug.endswith("-mid-assets") or (shared_names and slug not in shared_names):
            declared.append(ds.strip())
    if not declared:
        try:
            nb = json.loads(nb_entry.read_text(encoding="utf-8"))
            txt = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", [])[:2] if c.get("cell_type") == "code")
            for m in re.findall(r"([a-z0-9][a-z0-9_-]*-mid-assets)", txt):
                if m not in declared:
                    declared.append(m)
        except Exception:
            pass
    return declared


def resolve_candidate_bundle(
    path: Path,
    *,
    upload_dir: Path | None = None,
    mid_slug: str = "",
    shared_input_root: Path | None = DEFAULT_SHARED_INPUT_ROOT,
) -> dict[str, Any]:
    raw_p = Path(path)
    if not raw_p.exists():
        raise FileNotFoundError(f"Candidate bundle not found: {raw_p}")
    p = raw_p.resolve()
    staging_root: Path | None = None
    if p.is_file():
        suf = p.suffix.lower()
        if suf in FORBIDDEN_CACHE_SUFFIXES:
            raise ValueError(f"Refusing bare cached prediction/artifact file ({suf}); pass executable .ipynb bundle or verified run_dir: {p}")
        if suf != ".ipynb":
            raise ValueError(f"Unsupported candidate bundle format {suf!r}; Enveda ruler-v2 executes .ipynb notebooks only (got {p})")
        entry, bdir = p, p.parent
    else:
        if (p / "kernel").is_dir() and not (p / "kernel-metadata.json").is_file():
            staging_root, bdir = p, (p / "kernel").resolve()
        else:
            bdir = p
        entry = None
        mp = bdir / "kernel-metadata.json"
        if mp.is_file():
            cf = json.loads(mp.read_text(encoding="utf-8")).get("code_file", "")
            if cf:
                cand = (bdir / cf).resolve()
                if not cand.is_file():
                    raise FileNotFoundError(f"kernel-metadata.json code_file not found: {cand}")
                if cand.suffix.lower() in FORBIDDEN_CACHE_SUFFIXES:
                    raise ValueError(f"Refusing bare cached prediction/artifact file ({cand.suffix.lower()}): {cand}")
                if cand.suffix.lower() != ".ipynb":
                    raise ValueError(f"Unsupported bundle metadata code_file {cand.suffix.lower()!r}; expected .ipynb: {cand}")
                entry = cand
        if entry is None:
            cands = sorted(q.resolve() for q in bdir.iterdir() if q.is_file() and q.suffix.lower() == ".ipynb")
            if not cands:
                raise ValueError(f"No executable .ipynb found in bundle directory (bare .py is unsupported by ruler-v2): {bdir}")
            if len(cands) > 1:
                raise ValueError(f"Ambiguous multiple .ipynb files in {bdir} without kernel-metadata.json: {[c.name for c in cands]}")
            entry = cands[0]

    mf = bdir / "kernel-metadata.json"
    meta = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
    declared_mid = _extract_declared_mid_sources(meta, entry, shared_input_root)

    # Resolve MID upload directory and dataset-metadata.json identity (P0-3).
    resolved_upload: Path | None = None
    if upload_dir is not None:
        up_p = Path(upload_dir)
        if not up_p.is_dir():
            raise FileNotFoundError(f"Explicit upload_dir does not exist or is not a directory: {up_p}")
        resolved_upload = up_p.resolve()
    else:
        for cand_up in [d for d in (staging_root / "upload" if staging_root else None, bdir / "upload", bdir.parent / "upload") if d is not None]:
            if cand_up.is_dir() and ((cand_up / "dataset-metadata.json").is_file() or declared_mid):
                resolved_upload = cand_up.resolve()
                break

    upload_meta_id = ""
    upload_meta_slug = ""
    if resolved_upload is not None and (resolved_upload / "dataset-metadata.json").is_file():
        um = json.loads((resolved_upload / "dataset-metadata.json").read_text(encoding="utf-8"))
        upload_meta_id = str(um.get("id") or "").strip()
        upload_meta_slug = upload_meta_id.rsplit("/", 1)[-1].strip() if upload_meta_id else ""

    declared_slugs = [d.rsplit("/", 1)[-1] for d in declared_mid]
    resolved_mid_slug = mid_slug.strip()

    if declared_mid:
        if len(declared_slugs) > 1:
            raise ValueError(f"Multiple private MID asset datasets declared in metadata: {declared_mid}")
        expected_ref, expected_slug = declared_mid[0], declared_slugs[0]
        if resolved_upload is None:
            raise ValueError(f"Candidate requires MID external assets ({expected_ref}), but no upload directory was found or provided")
        if upload_meta_id:
            if "/" in expected_ref and upload_meta_id != expected_ref:
                raise ValueError(f"MID asset identity mismatch: kernel-metadata expects {expected_ref!r}, upload/dataset-metadata has {upload_meta_id!r}")
            if upload_meta_slug != expected_slug:
                raise ValueError(f"MID asset slug mismatch: expected {expected_slug!r}, upload/dataset-metadata has {upload_meta_slug!r}")
        if resolved_mid_slug and resolved_mid_slug != expected_slug:
            raise ValueError(f"Explicit --mid-slug {resolved_mid_slug!r} mismatches kernel metadata {expected_slug!r}")
        resolved_mid_slug = expected_slug
    elif resolved_upload is not None:
        if upload_meta_slug:
            if resolved_mid_slug and resolved_mid_slug != upload_meta_slug:
                raise ValueError(f"Explicit --mid-slug {resolved_mid_slug!r} mismatches upload/dataset-metadata {upload_meta_slug!r}")
            resolved_mid_slug = upload_meta_slug
        elif not resolved_mid_slug:
            raise ValueError(f"upload_dir {resolved_upload} has no dataset-metadata.json; pass explicit --mid-slug")
    elif resolved_mid_slug:
        raise ValueError(f"Explicit --mid-slug {resolved_mid_slug!r} provided without an upload directory")

    h, entry_sha = hashlib.sha256(), sha256_file(entry)
    h.update(f"entry:{entry.name}:{entry_sha}\n".encode("utf-8"))
    for ex in sorted(
        q for q in bdir.iterdir()
        if q.is_file() and q != entry and q.suffix.lower() in (".py", ".zip", ".json")
        and q.name not in ("BASELINES_MANIFEST.json", "run_receipt.json")
    ):
        h.update(f"{ex.name}:{sha256_file(ex)}\n".encode("utf-8"))
    assets_sha = ""
    if resolved_upload is not None:
        assets_sha = _hash_directory(resolved_upload)
        h.update(f"mid_slug:{resolved_mid_slug}\nassets:{assets_sha}\n".encode("utf-8"))

    return {
        "entry": entry, "bundle_dir": bdir, "entry_sha256": entry_sha, "bundle_sha256": h.hexdigest(),
        "metadata": meta, "upload_dir": resolved_upload, "mid_slug": resolved_mid_slug, "assets_sha256": assets_sha,
    }


def verify_ruler_integrity(
    data_root: Path, mode: str, *, anchor_run_dir: Path | None = None, verify_anchor_sha: bool = True,
) -> dict[str, Any]:
    if mode not in TIER_SPECS:
        raise ValueError(f"Unknown mode {mode!r}; expected 'dev' or 'confirm'")
    root, spec = Path(data_root).resolve(), TIER_SPECS[mode]

    proof_path = root / "eval-v2" / "zero_overlap_proof_v2.json"
    if not proof_path.is_file():
        raise FileNotFoundError(f"Missing zero-overlap proof: {proof_path}")
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if proof.get("PROOF_PASSED") is not True:
        raise ValueError(f"Ruler zero-overlap proof failed (PROOF_PASSED != true): {proof_path}")
    if int(proof.get("nist_rows_count", -1)) != 0:
        raise ValueError(f"Ruler proof violates Zero-NIST invariant: nist_rows_count={proof.get('nist_rows_count')}")
    for k in ("canon_ik14_overlap_with_raw_train", "canon_ik14_overlap_with_massspecgym",
              "internal_tautomer_twins", "peak_overlap_raw_train_0da_tol1e4"):
        if int(proof.get(k, 0)) != 0:
            raise ValueError(f"Ruler proof overlap failure: {k}={proof.get(k)}")

    ov_path = root / "extlib-excluded-overlay" / "overlay_verification.json"
    if not ov_path.is_file():
        raise FileNotFoundError(f"Missing Stage 7 overlay verification: {ov_path}")
    overlay = json.loads(ov_path.read_text(encoding="utf-8"))
    ver = overlay.get("verification") if isinstance(overlay.get("verification"), dict) else {}
    if ver.get("OVERLAY_CLEAN_PASSED") is not True:
        raise ValueError(f"Stage 7 overlay verification failed (OVERLAY_CLEAN_PASSED != true): {ov_path}")
    for hk, hv in ver.items():
        if hk.endswith("_hits") and int(hv) != 0:
            raise ValueError(f"Stage 7 overlay has non-zero leak hit: {hk}={hv}")
    if ver.get("gnps_index_aligned") is not True:
        raise ValueError("Stage 7 overlay GNPS index alignment check missing or failed (gnps_index_aligned != true)")

    for t_mode in ("confirm", "dev"):
        gtp = root / TIER_SPECS[t_mode]["gt_rel"]
        if not gtp.is_file():
            raise FileNotFoundError(f"Missing ruler ground_truth.parquet: {gtp}")
        if verify_anchor_sha and sha256_file(gtp) != TIER_SPECS[t_mode]["gt_sha256"]:
            raise ValueError(f"Ground-truth SHA-256 mismatch for {TIER_SPECS[t_mode]['tier']}: {gtp}")
    if verify_anchor_sha:
        ov_root = root / "extlib-excluded-overlay"
        for sec, sub in (("massbank", "casmi-2026-spectral-library-massbankharmonized"), ("gnps", "casmi26-extlib-gnps-full")):
            for fname, finfo in ((overlay.get(sec) or {}).get("files") or {}).items():
                fp = ov_root / sub / fname
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing Stage 7 overlay file: {fp}")
                if isinstance(finfo, dict) and "dst_bytes" in finfo and fp.stat().st_size != int(finfo["dst_bytes"]):
                    raise ValueError(f"Stage 7 overlay size mismatch on {fp}: expected {finfo['dst_bytes']}, got {fp.stat().st_size}")

    gt_path = (root / spec["gt_rel"]).resolve()
    anc_dir = (Path(anchor_run_dir) if anchor_run_dir is not None else (root / spec["anchor_run_rel"])).resolve()
    anc_sub = anc_dir / "submission.csv"
    if not anc_dir.is_dir() or not anc_sub.is_file():
        raise FileNotFoundError(f"Missing baseline anchor ({ANCHOR_NAME} {ANCHOR_REF}) submission: {anc_sub}")
    anc_sub_sha = sha256_file(anc_sub)
    if verify_anchor_sha and anc_sub_sha != spec["anchor_sub_sha256"]:
        raise ValueError(f"Anchor {ANCHOR_NAME} ({ANCHOR_REF}) submission SHA-256 mismatch on {spec['tier']}: {anc_sub_sha}")

    return {
        "data_root": root, "tier": spec["tier"], "expected_molecules": spec["n_molecules"],
        "gt_path": gt_path, "gt_sha256": sha256_file(gt_path),
        "proof_path": proof_path, "proof_sha256": sha256_file(proof_path),
        "overlay_verification_path": ov_path, "overlay_verification_sha256": sha256_file(ov_path),
        "overlay_gnps_rows_after": int((overlay.get("gnps") or {}).get("rows_after") or 0),
        "anchor_run_dir": anc_dir, "anchor_submission_csv": anc_sub, "anchor_submission_sha256": anc_sub_sha,
    }


def _extract_diagnostics(run_dir: Path) -> dict[str, Any]:
    diag: dict[str, Any] = {}
    if (c53_p := run_dir / "analog_consensus_audit.json").is_file():
        c53 = json.loads(c53_p.read_text(encoding="utf-8"))
        diag["c53"] = {
            "status": c53.get("status"), "protected_upstream": c53.get("protected_upstream"),
            "protected_duplicate": c53.get("protected_duplicate"), "protected_direct": c53.get("protected_direct"),
            "neighbours": c53.get("neighbours"), "eligible": c53.get("eligible"),
            "changed_count": c53.get("changed"), "head_changed_count": c53.get("changed_head"),
            **{k: c53[k] for k in ("edit_supported", "edit_changed", "edit_head_changes") if k in c53},
        }
    if (ext_p := run_dir / "apex_extlib_audit.json").is_file():
        ext = json.loads(ext_p.read_text(encoding="utf-8"))
        mols, tot = int(ext.get("molecules") or 0), int(ext.get("hits") or 0) + int(ext.get("tier2_hits") or 0)
        diag["stage7"] = {
            "molecules": mols, "hits": int(ext.get("hits") or 0), "tier2_hits": int(ext.get("tier2_hits") or 0),
            "promoted": int(ext.get("promoted") or 0), "tier2_moved": int(ext.get("tier2_moved") or 0),
            "hit_rate": round(tot / mols, 4) if mols > 0 else 0.0,
        }
    if (tp := run_dir / "local_cell_timings.json").is_file():
        diag["runtime_seconds"] = json.loads(tp.read_text(encoding="utf-8")).get("total_seconds")
    return diag


def _is_nonfatal_plot_error(err: dict[str, Any]) -> bool:
    first, msg = str(err.get("first_line") or ""), str(err.get("error") or "")
    return ("Figure " in first or "Figures " in first) and ("IPython" in msg or "matplotlib" in msg)


def _verify_execution_artifacts(
    rdir: Path, *, expected_entry_sha256: str, sub_sha: str, diag: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    timings_p, evalsum_p = rdir / "local_cell_timings.json", rdir / "local_eval_summary.json"
    if not timings_p.is_file() or not evalsum_p.is_file():
        raise ValueError(f"Missing execution artifacts (local_cell_timings.json / local_eval_summary.json) in {rdir}")
    timings, evsum = json.loads(timings_p.read_text(encoding="utf-8")), json.loads(evalsum_p.read_text(encoding="utf-8"))
    if str(timings.get("notebook_sha256") or "") != expected_entry_sha256:
        raise ValueError(f"local_cell_timings.json notebook_sha256 mismatch: {timings.get('notebook_sha256')} != {expected_entry_sha256}")
    if str(evsum.get("notebook_sha256") or "") != expected_entry_sha256:
        raise ValueError(f"local_eval_summary.json notebook_sha256 mismatch: {evsum.get('notebook_sha256')} != {expected_entry_sha256}")
    cell_errs = list(evsum.get("cell_errors") or []) + [
        c for c in (timings.get("cells") or []) if isinstance(c, dict) and c.get("status") != "ok"
    ]
    fatal_errs = [e for e in cell_errs if not _is_nonfatal_plot_error(e)]
    if fatal_errs:
        raise ValueError(f"Run has fatal cell execution errors: {fatal_errs[0]}")
    c53_status = str((diag.get("c53") or {}).get("status") or "").lower()
    if c53_status == "failed":
        raise ValueError(f"Run analog_consensus_audit.json reported status='failed' (likely missing MID assets): {rdir}")
    layer_shas = {Path(str(ls.get("file", ""))).name: ls.get("sha256") for ls in (evsum.get("layer_scores") or []) if isinstance(ls, dict)}
    rec_sub_sha = evsum.get("submission_csv_sha256") or layer_shas.get("submission.csv")
    if rec_sub_sha != sub_sha:
        raise ValueError(f"submission.csv SHA-256 mismatch vs local_eval_summary.json: summary={rec_sub_sha} != disk={sub_sha}")
    return timings, evsum


def _verify_trusted_launch_log(
    rdir: Path, *, ruler: dict[str, Any], bundle: dict[str, Any], timings: dict[str, Any], launch_log_path: Path | None = None,
) -> Path:
    eval_dir_str = str(ruler["gt_path"].parent.resolve())
    work_dir_str = str(rdir.resolve())
    nb_str = str(bundle["entry"].resolve())
    nb_sha = bundle["entry_sha256"]
    tot_s = str(timings.get("total_seconds"))
    expected_gnps_after = int(ruler.get("overlay_gnps_rows_after") or 0)
    cand_logs = [Path(launch_log_path).resolve()] if launch_log_path is not None else sorted((ruler["data_root"] / "logs").glob("*.log"))
    for lp in cand_logs:
        if not lp.is_file():
            continue
        txt = lp.read_text(encoding="utf-8", errors="replace")
        if (
            f"EvalDir  : {eval_dir_str}" not in txt
            or f"WorkDir  : {work_dir_str}" not in txt
            or f"Notebook : {nb_str}" not in txt
            or f"sha256={nb_sha}" not in txt
            or f"total_seconds={tot_s}s." not in txt
        ):
            continue
        if bundle.get("upload_dir") and bundle.get("mid_slug"):
            expected_up = f"Upload   : {bundle['upload_dir']} -> /kaggle/input/{bundle['mid_slug']}"
            if expected_up not in txt:
                continue
        if expected_gnps_after > 0:
            m_excl = re.search(r"excluded_rows=(\d+)", txt)
            m_load = re.search(r"\[apex-extlib\] Loaded (\d+) reference spectra from Source A\.", txt)
            if not m_load:
                continue
            loaded_n = int(m_load.group(1))
            excl_n = int(m_excl.group(1)) if m_excl else 0
            if loaded_n != (expected_gnps_after - excl_n):
                continue
        return lp
    raise ValueError(
        f"Missing matching trusted ruler-v2 launch log proving tier/overlay/upload/output provenance for {rdir} "
        f"(checked {len(cand_logs)} log(s) under {ruler['data_root'] / 'logs'})"
    )


def verify_run_dir(
    run_dir: Path,
    *,
    ruler: dict[str, Any],
    expected_bundle_path: Path | None = None,
    shared_input_root: Path | None = DEFAULT_SHARED_INPUT_ROOT,
    launch_log_path: Path | None = None,
) -> dict[str, Any]:
    rdir_raw = Path(run_dir)
    if rdir_raw.is_file():
        if rdir_raw.suffix.lower() in FORBIDDEN_CACHE_SUFFIXES:
            raise ValueError(f"Refusing bare cached prediction file ({rdir_raw.suffix.lower()}): {rdir_raw}; pass verified --run-dir or --execute <bundle>")
        raise ValueError(f"--run-dir must be a directory with execution receipt & submission.csv, got file: {rdir_raw}")
    if not rdir_raw.is_dir():
        raise FileNotFoundError(f"Run directory not found: {rdir_raw}")
    rdir = rdir_raw.resolve()
    sub_csv = rdir / "submission.csv"
    if not sub_csv.is_file():
        raise FileNotFoundError(f"Missing final submission.csv in run directory: {sub_csv}")
    sub_sha, diag = sha256_file(sub_csv), _extract_diagnostics(rdir)
    receipt_p, timings_p, evalsum_p = rdir / "run_receipt.json", rdir / "local_cell_timings.json", rdir / "local_eval_summary.json"
    launch_log_used = ""

    if receipt_p.is_file():
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        if int(rec.get("exec_exit_code", -1)) != 0:
            raise ValueError(f"Run receipt reports non-zero exec_exit_code={rec.get('exec_exit_code')}: {receipt_p}")
        if rec.get("overlay_verified") is not True or rec.get("overlay_verification_sha256") != ruler["overlay_verification_sha256"]:
            raise ValueError(f"Run receipt Stage 7 overlay verification missing or mismatched: {receipt_p}")
        if rec.get("tier") != ruler["tier"]:
            raise ValueError(f"Run receipt tier mismatch: receipt={rec.get('tier')!r}, active={ruler['tier']!r}")
        if rec.get("submission_csv_sha256") != sub_sha:
            raise ValueError("submission.csv SHA-256 mismatch vs run_receipt.json (possible tampering or stale CSV)")
        bpath = Path(str(rec.get("bundle_path") or rec.get("entry_path") or ""))
        if not bpath.exists():
            raise FileNotFoundError(f"Bundle referenced by run_receipt.json does not exist: {bpath}")
        rec_up = Path(rec["upload_dir"]) if rec.get("upload_dir") else None
        bundle = resolve_candidate_bundle(
            bpath, upload_dir=rec_up, mid_slug=str(rec.get("mid_slug") or ""), shared_input_root=shared_input_root,
        )
        if rec.get("bundle_sha256") != bundle["bundle_sha256"]:
            raise ValueError(f"Candidate bundle SHA-256 drift vs run_receipt.json: {rec.get('bundle_sha256')} != {bundle['bundle_sha256']}")
        if rec.get("entry_sha256") and rec.get("entry_sha256") != bundle["entry_sha256"]:
            raise ValueError("Candidate entry_sha256 drift vs run_receipt.json")
        # P0-2: Receipt branch ALSO enforces runner summary & fatal-cell checks!
        _verify_execution_artifacts(rdir, expected_entry_sha256=bundle["entry_sha256"], sub_sha=sub_sha, diag=diag)
        provenance_kind = "run_receipt"
    elif timings_p.is_file() and evalsum_p.is_file():
        timings = json.loads(timings_p.read_text(encoding="utf-8"))
        evsum = json.loads(evalsum_p.read_text(encoding="utf-8"))
        nb_str = str(timings.get("notebook") or evsum.get("notebook") or "")
        nb_rec_sha = str(timings.get("notebook_sha256") or evsum.get("notebook_sha256") or "")
        if not nb_str or not nb_rec_sha or not Path(nb_str).is_file():
            raise ValueError(f"Missing or incomplete notebook provenance in {timings_p}")
        bundle = resolve_candidate_bundle(Path(nb_str), shared_input_root=shared_input_root)
        if bundle["entry_sha256"] != nb_rec_sha:
            raise ValueError(f"Notebook SHA-256 mismatch vs run provenance: {nb_rec_sha} vs {bundle['entry_sha256']}")
        if Path(str(evsum.get("ground_truth") or "")).resolve() != ruler["gt_path"].resolve():
            raise ValueError(f"Run ground_truth mismatch: {evsum.get('ground_truth')} != {ruler['gt_path']}")
        _verify_execution_artifacts(rdir, expected_entry_sha256=bundle["entry_sha256"], sub_sha=sub_sha, diag=diag)
        if "stage7" not in diag:
            raise ValueError(f"Missing apex_extlib_audit.json in legacy run dir (cannot verify Stage 7 isolation): {rdir}")
        matched_log = _verify_trusted_launch_log(rdir, ruler=ruler, bundle=bundle, timings=timings, launch_log_path=launch_log_path)
        launch_log_used = str(matched_log)
        provenance_kind = "ruler_v2_runner_artifacts"
    else:
        raise ValueError(f"Refusing unverified run directory (missing run_receipt.json and runner timings/summary): {rdir}")

    if "stage7" in diag and diag["stage7"]["molecules"] > 0 and diag["stage7"]["hit_rate"] > 0.25:
        raise ValueError(f"Stage 7 hit rate {diag['stage7']['hit_rate']:.1%} exceeds isolated overlay ceiling (25%); refusing unisolated run")
    if expected_bundle_path is not None:
        exp_b = resolve_candidate_bundle(expected_bundle_path, shared_input_root=shared_input_root)
        if exp_b["bundle_sha256"] != bundle["bundle_sha256"]:
            raise ValueError(f"Expected bundle SHA-256 {exp_b['bundle_sha256']} != run bundle {bundle['bundle_sha256']}")

    return {
        "run_dir": rdir, "submission_csv": sub_csv, "submission_csv_sha256": sub_sha,
        "bundle_path": bundle["entry"], "entry_sha256": bundle["entry_sha256"], "bundle_sha256": bundle["bundle_sha256"],
        "upload_dir": str(bundle["upload_dir"]) if bundle["upload_dir"] else "", "mid_slug": bundle["mid_slug"],
        "assets_sha256": bundle["assets_sha256"], "provenance_kind": provenance_kind,
        "launch_log": launch_log_used, "overlay_verified": True, "diagnostics": diag,
    }


def _default_unique_output_dir(data_root: Path, tier: str, bundle: dict[str, Any]) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (Path(data_root).resolve() / "runs" / f"{tier}-{bundle['entry'].stem}-{bundle['bundle_sha256'][:10]}-{ts}-{os.getpid()}")


def build_execute_spec(
    candidate_path: Path, *, mode: str, output_dir: Path | None = None, data_root: Path = DEFAULT_DATA_ROOT,
    shared_input_root: Path = DEFAULT_SHARED_INPUT_ROOT, gpu_host: str = "gpu52", gpu_idx: int | None = None,
    upload_dir: Path | None = None, mid_slug: str = "", gpu_lock_dir: Path = DEFAULT_GPU_LOCK_DIR,
    enveda_venv_dir: Path = DEFAULT_ENVEDA_VENV_DIR, music_site_packages: Path = DEFAULT_MUSIC_SITE_PACKAGES,
    verify_anchor_sha: bool = True,
) -> dict[str, Any]:
    """Build isolated ruler-v2 Docker command: zero /mnt/disk3 mount, zero GT in container, per-card flock lease."""
    if gpu_host not in ("gpu52", "gpu16"):
        raise ValueError(f"Unsupported gpu_host {gpu_host!r}; expected 'gpu52' or 'gpu16'")
    if gpu_idx is None or not isinstance(gpu_idx, int) or isinstance(gpu_idx, bool) or gpu_idx < 0:
        raise ValueError("Explicit non-negative --gpu-idx is required for --execute (never silently grabs GPU 0)")
    root, shared = Path(data_root).resolve(), Path(shared_input_root).resolve()
    bundle = resolve_candidate_bundle(candidate_path, upload_dir=upload_dir, mid_slug=mid_slug, shared_input_root=shared)
    ruler = verify_ruler_integrity(root, mode, verify_anchor_sha=verify_anchor_sha)
    tier = ruler["tier"]
    out_dir = Path(output_dir).resolve() if output_dir is not None else _default_unique_output_dir(root, tier, bundle)
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise ValueError(f"Refusing invalid or non-directory output_dir: {out_dir}")
    if out_dir.is_dir() and any(out_dir.iterdir()):
        raise ValueError(f"Refusing to reuse existing non-empty output directory: {out_dir}")

    eval_dir = ruler["gt_path"].parent.resolve()
    overlay_extlib = (root / "extlib-excluded-overlay").resolve()
    base_runner = root.parent.resolve()
    venv_dir = Path(enveda_venv_dir).resolve()
    music_sp = Path(music_site_packages).resolve()
    lock_dir = Path(gpu_lock_dir).resolve()
    gpu_lock_file = lock_dir / f"{gpu_host}_gpu{gpu_idx}.lock"
    runner_dir = out_dir.parent / f".{out_dir.name}.runner"
    container_nb = f"/opt/enveda-candidate/{bundle['entry'].name}"
    container_runner = "/opt/enveda-runner/exec_candidate.py"

    # P0-1 & P0-4: Strict read-only allowlist mounts — ZERO whole-disk /mnt/disk{1,2,3}, ZERO ground_truth.parquet!
    skip_shared = {"eval-zero-overlap", "enveda-CASMI26-molecule-id-mass-spectra",
                   "casmi-2026-spectral-library-massbankharmonized", "casmi26-extlib-gnps-full"}
    mounts: list[tuple[str, str]] = [
        (str(out_dir), "/kaggle/working"),
        (str(shared / "enveda-CASMI26-molecule-id-mass-spectra" / "train.parquet"), "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet:ro"),
        (str(eval_dir / "test.parquet"), "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet:ro"),
        (str(eval_dir / "sample_submission.csv"), "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv:ro"),
        (str(overlay_extlib / "casmi-2026-spectral-library-massbankharmonized"), "/kaggle/input/casmi-2026-spectral-library-massbankharmonized:ro"),
        (str(overlay_extlib / "casmi26-extlib-gnps-full"), "/kaggle/input/casmi26-extlib-gnps-full:ro"),
        (str(bundle["entry"]), f"{container_nb}:ro"),
        (str(runner_dir / "exec_candidate.py"), f"{container_runner}:ro"),
        (str(venv_dir), f"{venv_dir}:ro"),
        (str(music_sp), f"{music_sp}:ro"),
        (str(base_runner / "cpython-3.12.13"), "/home/zengzhitao/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu:ro"),
        (str(base_runner / "cpython-3.12.13"), "/home/zengzhitao/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu:ro"),
        (str(base_runner / "py312-extra"), "/opt/enveda-runtime/py312-extra:ro"),
        (str(base_runner / "x11-libs"), "/opt/enveda-runtime/x11-libs:ro"),
    ]
    if shared.is_dir():
        mounts.extend((str(d.resolve()), f"/kaggle/input/{d.name}:ro") for d in sorted(shared.iterdir()) if d.is_dir() and d.name not in skip_shared)
    if bundle["upload_dir"] is not None and bundle["mid_slug"]:
        mounts.append((str(bundle["upload_dir"]), f"/kaggle/input/{bundle['mid_slug']}:ro"))

    mount_flags = " ".join(f"-v {shlex.quote(src + ':' + dst)}" for src, dst in mounts)
    docker_img = "python:3.11.13-slim-bookworm" if gpu_host == "gpu52" else "python:3.12-slim-bookworm"
    cname = f"enveda-confirm-{tier}-{bundle['bundle_sha256'][:8]}-g{gpu_idx}-{os.getpid()}"
    runner_eof = "ENVEDA_RUNNER_EOF"
    inner_script = "\n".join([
        "set -euo pipefail",
        f"mkdir -p {shlex.quote(str(lock_dir))} {shlex.quote(str(out_dir))} {shlex.quote(str(runner_dir))}",
        f"trap 'rm -rf {shlex.quote(str(runner_dir))}' EXIT",
        f"exec 9>{shlex.quote(str(gpu_lock_file))}",
        "if ! flock -n 9; then",
        f"  echo \"ABORT: {gpu_host} #{gpu_idx} GPU lease lock held ({gpu_lock_file})\" >&2; exit 99; fi",
        f"USED_MB=$(nvidia-smi --id={gpu_idx} --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')",
        f"UTIL_PCT=$(nvidia-smi --id={gpu_idx} --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')",
        f"if [ \"$USED_MB\" -ge {GPU_IDLE_MAX_MIB} ] || [ \"$UTIL_PCT\" -gt {GPU_IDLE_MAX_UTIL_PCT} ]; then",
        f"  echo \"ABORT: {gpu_host} #{gpu_idx} occupied (${{USED_MB}} MiB, ${{UTIL_PCT}}% util) vs (<{GPU_IDLE_MAX_MIB} MiB & <={GPU_IDLE_MAX_UTIL_PCT}%)\" >&2; exit 99; fi",
        f"cat <<'{runner_eof}' > {shlex.quote(str(runner_dir / 'exec_candidate.py'))}",
        _ISOLATED_CONTAINER_RUNNER_SRC.rstrip("\n"),
        runner_eof,
        f"docker run --rm --name {shlex.quote(cname)} --gpus {shlex.quote(f'device={gpu_idx}')} --ipc=host "
        f"-u $(id -u):$(id -g) -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro {mount_flags} "
        f"-e HOME=/tmp -e USER=zengzhitao -e LOGNAME=zengzhitao -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor "
        f"-e KAGGLE_IS_COMPETITION_RERUN=1 -e OMP_NUM_THREADS=8 -e EXAM_TIER={shlex.quote(tier)} "
        f"-e EXAM_NOTEBOOK_PATH={shlex.quote(container_nb)} "
        f"-e EXAM_HOST_NOTEBOOK_PATH={shlex.quote(str(bundle['entry']))} "
        f"-e EXAM_ARM_NAME={shlex.quote(tier + '_' + bundle['entry'].stem)} "
        f"-e PYTHONPATH={shlex.quote('/opt/enveda-runtime/py312-extra:' + str(music_sp))} "
        f"-e LD_LIBRARY_PATH=/opt/enveda-runtime/x11-libs "
        f"-e PATH={shlex.quote(str(venv_dir / 'bin') + ':/usr/local/bin:/usr/bin:/bin')} "
        f"{docker_img} {shlex.quote(str(venv_dir / 'bin' / 'python'))} -u {shlex.quote(container_runner)}",
    ])
    cmd = (
        ["ssh", "-o", "ConnectTimeout=10", "zengzhitao@172.28.4.52", f"bash -lc {shlex.quote(inner_script)}"]
        if gpu_host == "gpu52" else ["bash", "-lc", inner_script]
    )
    return {
        "cmd": cmd, "inner_script": inner_script, "mounts": mounts, "tier": tier, "mode": mode, "output_dir": out_dir,
        "bundle": bundle, "ruler": ruler, "gpu_host": gpu_host, "gpu_idx": gpu_idx,
        "gpu_lease_lock_path": str(gpu_lock_file),
        "gpu_idle_guard": {"max_mib_exclusive": GPU_IDLE_MAX_MIB, "max_util_pct": GPU_IDLE_MAX_UTIL_PCT},
    }


def _read_ledger_unlocked(ledger_path: Path) -> dict[str, Any]:
    return json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {"schema_version": "1.0", "anchor_ref": ANCHOR_REF, "entries": []}


def _active_batch_shas(entries: list[dict[str, Any]], batch_id: str) -> set[str]:
    return {
        e["bundle_sha256"] for e in entries
        if e.get("batch_id") == batch_id and e.get("status", "confirmed") in ("confirmed", "reserved")
    }


def _check_confirm_quota_unlocked(ledger_path: Path, batch_id: str, bundle_sha256: str, max_per_batch: int) -> None:
    _validate_max_per_batch(max_per_batch)
    b_shas = _active_batch_shas(_read_ledger_unlocked(ledger_path).get("entries", []), batch_id)
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")


def _reserve_confirm_slot_unlocked(
    ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str, tier: str, output_dir: Path, max_per_batch: int,
) -> str:
    _validate_max_per_batch(max_per_batch)
    ledger = _read_ledger_unlocked(ledger_path)
    entries: list[dict[str, Any]] = ledger.setdefault("entries", [])
    b_shas = _active_batch_shas(entries, batch_id)
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")
    res_id = f"res-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{os.getpid()}"
    entries.append({
        "reservation_id": res_id, "status": "reserved", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch_id": batch_id, "candidate_id": candidate_id, "bundle_sha256": bundle_sha256,
        "entry_sha256": entry_sha256, "tier": tier, "output_dir": str(output_dir),
    })
    ledger["total_confirmations"] = sum(1 for e in entries if e.get("status", "confirmed") == "confirmed")
    _atomic_write_json(ledger_path, ledger)
    return res_id


def _release_confirm_reservation_unlocked(ledger_path: Path, res_id: str, reason: str) -> None:
    ledger = _read_ledger_unlocked(ledger_path)
    for e in ledger.get("entries", []):
        if e.get("reservation_id") == res_id and e.get("status") == "reserved":
            e["status"] = "failed_no_score"
            e["failure_reason"] = reason[:240]
            break
    ledger["total_confirmations"] = sum(1 for e in ledger.get("entries", []) if e.get("status", "confirmed") == "confirmed")
    _atomic_write_json(ledger_path, ledger)


def _record_confirm_ledger_unlocked(
    ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str,
    tier: str, judgment: dict[str, Any], *, max_per_batch: int = MAX_CONFIRM_PER_BATCH, warn_total: int = 10,
    reservation_id: str = "",
) -> dict[str, Any]:
    _validate_max_per_batch(max_per_batch)
    ledger = _read_ledger_unlocked(ledger_path)
    entries: list[dict[str, Any]] = ledger.setdefault("entries", [])
    b_shas = _active_batch_shas(entries, batch_id)
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")
    record = {
        "status": "confirmed", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "batch_id": batch_id,
        "candidate_id": candidate_id, "bundle_sha256": bundle_sha256, "entry_sha256": entry_sha256, "tier": tier,
        "verdict": judgment["verdict"], "delta_mrr": judgment["delta_mrr"],
        "prob_cand_lt_base": judgment["prob_cand_lt_base"], "rank1_wlt": judgment["rank1_wlt"], "mrr_wlt": judgment["mrr_wlt"],
    }
    promoted = False
    for idx, e in enumerate(entries):
        if e.get("status") != "reserved":
            continue
        if (reservation_id and e.get("reservation_id") == reservation_id) or (
            not reservation_id and e.get("batch_id") == batch_id and e.get("bundle_sha256") == bundle_sha256
        ):
            entries[idx] = {**record, "reservation_id": e.get("reservation_id", reservation_id)}
            promoted = True
            break
    if not promoted:
        entries.append(record)
    confirmed_cnt = sum(1 for e in entries if e.get("status", "confirmed") == "confirmed")
    ledger["total_confirmations"] = confirmed_cnt
    _atomic_write_json(ledger_path, ledger)
    return {
        "total_confirmations": confirmed_cnt,
        "batch_distinct_count": len(_active_batch_shas(entries, batch_id)),
        "max_per_batch": max_per_batch,
        "overuse_warning": confirmed_cnt >= warn_total,
    }


def record_confirm_ledger(
    ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str,
    tier: str, judgment: dict[str, Any], *, max_per_batch: int = MAX_CONFIRM_PER_BATCH, warn_total: int = 10,
) -> dict[str, Any]:
    _validate_max_per_batch(max_per_batch)
    with _ledger_lock(Path(ledger_path)):
        return _record_confirm_ledger_unlocked(
            Path(ledger_path), batch_id, candidate_id, bundle_sha256, entry_sha256,
            tier, judgment, max_per_batch=max_per_batch, warn_total=warn_total,
        )


def execute_candidate_bundle(
    candidate_path: Path, *, mode: str, output_dir: Path | None = None, data_root: Path = DEFAULT_DATA_ROOT,
    shared_input_root: Path = DEFAULT_SHARED_INPUT_ROOT, gpu_host: str = "gpu52", gpu_idx: int | None = None,
    upload_dir: Path | None = None, mid_slug: str = "", gpu_lock_dir: Path = DEFAULT_GPU_LOCK_DIR,
    batch_id: str = "default", candidate_id: str = "", ledger_path: Path | None = None,
    max_per_batch: int = MAX_CONFIRM_PER_BATCH, verify_anchor_sha: bool = True, dry_run: bool = False,
) -> dict[str, Any]:
    """Execute a real .ipynb candidate under isolated overlay + per-card GPU lease + confirm slot reservation."""
    _validate_max_per_batch(max_per_batch)
    spec = build_execute_spec(
        candidate_path, mode=mode, output_dir=output_dir, data_root=data_root, shared_input_root=shared_input_root,
        gpu_host=gpu_host, gpu_idx=gpu_idx, upload_dir=upload_dir, mid_slug=mid_slug, gpu_lock_dir=gpu_lock_dir,
        verify_anchor_sha=verify_anchor_sha,
    )
    if dry_run:
        return {"dry_run": True, "spec": spec, "receipt": None, "reservation_id": ""}

    resolved_ledger = Path(ledger_path) if ledger_path is not None else (spec["ruler"]["data_root"] / DEFAULT_LEDGER_NAME)
    cid = candidate_id or spec["bundle"]["entry"].stem
    res_id = ""
    if mode == "confirm":
        with _ledger_lock(resolved_ledger):
            res_id = _reserve_confirm_slot_unlocked(
                resolved_ledger, batch_id, cid, spec["bundle"]["bundle_sha256"],
                spec["bundle"]["entry_sha256"], spec["tier"], spec["output_dir"], max_per_batch,
            )

    try:
        proc = subprocess.run(spec["cmd"], check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated ruler-v2 execution failed (exit={proc.returncode}): {proc.stderr[-500:]}")
        out_dir = spec["output_dir"]
        sub_csv = out_dir / "submission.csv"
        if not sub_csv.is_file():
            raise FileNotFoundError(f"Runner exited 0 but did not produce submission.csv: {sub_csv}")
        sub_sha = sha256_file(sub_csv)
        diag = _extract_diagnostics(out_dir)
        # P0-2: Verify runner summary, notebook SHA, submission SHA, and zero fatal cell errors before writing receipt!
        _verify_execution_artifacts(out_dir, expected_entry_sha256=spec["bundle"]["entry_sha256"], sub_sha=sub_sha, diag=diag)
    except Exception as exc:
        if res_id:
            with _ledger_lock(resolved_ledger):
                _release_confirm_reservation_unlocked(resolved_ledger, res_id, str(exc))
        raise

    receipt = {
        "schema_version": "1.1", "generated_utc": datetime.now(timezone.utc).isoformat(), "tier": spec["tier"], "mode": mode,
        "bundle_path": str(spec["bundle"]["entry"]), "entry_sha256": spec["bundle"]["entry_sha256"],
        "bundle_sha256": spec["bundle"]["bundle_sha256"],
        "upload_dir": str(spec["bundle"]["upload_dir"]) if spec["bundle"]["upload_dir"] else "",
        "mid_slug": spec["bundle"]["mid_slug"], "assets_sha256": spec["bundle"]["assets_sha256"],
        "overlay_verified": True, "overlay_verification_sha256": spec["ruler"]["overlay_verification_sha256"],
        "gpu_host": gpu_host, "gpu_idx": gpu_idx, "gpu_lease_lock_path": spec["gpu_lease_lock_path"],
        "gpu_idle_guard": spec["gpu_idle_guard"], "submission_csv_sha256": sub_sha, "exec_exit_code": 0,
    }
    _atomic_write_json(out_dir / "run_receipt.json", receipt)
    return {"dry_run": False, "spec": spec, "receipt": receipt, "reservation_id": res_id}


def _load_scoring_deps(official_metric_dir: Path = DEFAULT_OFFICIAL_METRIC_DIR):
    try:
        import numpy as np
        import pandas as pd
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"Missing CPU scientific dependencies ({exc}). {RDKIT_ENV_HINT}") from exc
    om_dir = str(Path(official_metric_dir).resolve())
    if om_dir not in sys.path:
        sys.path.insert(0, om_dir)
    try:
        import rdkit
        import official_metric as om
        om.install_dependencies()
    except Exception as exc:
        raise RuntimeError(f"Failed to load official_metric / RDKit 2026.03.3 ({exc}). {RDKIT_ENV_HINT}") from exc
    expected_rdkit = str(getattr(om, "EXPECTED_RDKIT_VERSION", "2026.03.3"))
    actual_rdkit = str(getattr(rdkit, "__version__", ""))
    if actual_rdkit != expected_rdkit:
        raise RuntimeError(f"RDKit version mismatch: expected {expected_rdkit}, got {actual_rdkit!r}. {RDKIT_ENV_HINT}")
    return np, pd, om, actual_rdkit


def score_submission_official(
    sub_path: Path, gt_df: Any, *, om: Any, np_mod: Any, pd_mod: Any, ik_cache: dict[str, str], hc_cache: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], float]:
    sub = pd_mod.read_csv(sub_path, dtype=str, keep_default_na=False)
    gt_ids, sub_ids = set(gt_df["molecule_id"].astype(str).tolist()), sub["molecule_id"].astype(str).tolist()
    if len(sub_ids) != len(set(sub_ids)):
        raise ValueError(f"Duplicate molecule_id entries in {sub_path}")
    if set(sub_ids) != gt_ids:
        raise ValueError(f"Molecule ID mismatch in {sub_path}: missing={sorted(gt_ids - set(sub_ids))[:5]}, extra={sorted(set(sub_ids) - gt_ids)[:5]}")

    sol_om = gt_df[["molecule_id", "normalized_smiles"]].rename(columns={"normalized_smiles": "smiles"}).copy()
    om_score = float(om.score(sol_om, sub[["molecule_id", "smiles"]].copy(), "molecule_id", max_rank=25))

    def _hc(smi: str) -> Any:
        s = smi.strip()
        if not s:
            return None
        if s not in hc_cache:
            hc_cache[s] = om.heavy_atom_composition(s)
        return hc_cache[s]

    def _ik(smi: str) -> str:
        s = smi.strip()
        if not s:
            return ""
        if s not in ik_cache:
            ik_cache[s] = om.canonicalize_smiles_to_ik14(s) or ""
        return ik_cache[s]

    sub_map = dict(zip(sub["molecule_id"].astype(str), sub["smiles"].astype(str)))
    per_mol: dict[str, dict[str, Any]] = {}
    for r in gt_df.itertuples(index=False):
        mid, true_smi = str(r.molecule_id), str(r.normalized_smiles)
        true_hc, true_ik = _hc(true_smi), _ik(true_smi)
        cands = [x.strip() for x in sub_map.get(mid, "").split(";") if x.strip()][:25]
        rank = 0
        for pos, cs in enumerate(cands, start=1):
            if _hc(cs) == true_hc and _ik(cs) == true_ik:
                rank = pos
                break
        per_mol[mid] = {
            "molecule_id": mid, "source_group": str(r.source_group), "is_np": bool(r.is_np), "fold": int(r.fold),
            "rank": rank, "rr": 1.0 / rank if rank > 0 else 0.0,
            "h1": int(rank == 1), "h5": int(0 < rank <= 5), "h25": int(0 < rank <= 25),
            "top1_ik14": _ik(cands[0]) if cands else "",
        }
    calc_mrr = float(np_mod.mean([v["rr"] for v in per_mol.values()]))
    if abs(calc_mrr - om_score) >= 1e-12:
        raise RuntimeError(f"Per-molecule MRR {calc_mrr} != official_metric.score {om_score} on {sub_path}")
    return per_mol, om_score


def summarize_per_mol(per_mol: dict[str, dict[str, Any]], mids: list[str]) -> dict[str, Any]:
    n = len(mids)
    if n == 0:
        return {"n": 0, "mrr_at_25": 0.0, "hit_at_1": 0.0, "hit_at_5": 0.0, "hit_at_25": 0.0, "h1": 0, "h5": 0, "h25": 0}
    rows = [per_mol[m] for m in mids]
    h1, h5, h25 = sum(r["h1"] for r in rows), sum(r["h5"] for r in rows), sum(r["h25"] for r in rows)
    return {"n": n, "mrr_at_25": round(sum(r["rr"] for r in rows) / n, 6), "hit_at_1": round(h1 / n, 4),
            "hit_at_5": round(h5 / n, 4), "hit_at_25": round(h25 / n, 4), "h1": h1, "h5": h5, "h25": h25}


def _bootstrap_paired_diffs(diffs: list[float], *, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple[list[float], float, float]:
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0], 0.0, 0.0
    try:
        import numpy as np
        boot = np.random.default_rng(seed).choice(np.asarray(diffs, dtype=np.float64), size=(n_boot, n), replace=True).mean(axis=1)
        return ([round(float(np.percentile(boot, 2.5)), 6), round(float(np.percentile(boot, 97.5)), 6)],
                round(float(np.mean(boot < 0.0)), 4), round(float(np.mean(boot > 0.0)), 4))
    except ImportError:
        import random
        rng_py = random.Random(seed)
        means = sorted(sum(rng_py.choices(diffs, k=n)) / n for _ in range(n_boot))
        return ([round(means[max(0, int(0.025 * (n_boot - 1)))], 6), round(means[min(n_boot - 1, int(0.975 * (n_boot - 1)))], 6)],
                round(sum(1 for x in means if x < 0.0) / n_boot, 4), round(sum(1 for x in means if x > 0.0) / n_boot, 4))


def compute_paired_analysis(
    pm_cand: dict[str, dict[str, Any]], pm_base: dict[str, dict[str, Any]], *, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    mids = sorted(pm_base.keys())
    if set(pm_cand.keys()) != set(mids):
        raise ValueError("Candidate and baseline per-molecule keys do not match")

    def _pair_slice(slice_mids: list[str], *, with_boot: bool = False) -> dict[str, Any]:
        r1_w = r1_l = r1_t = m_w = m_l = m_t = 0
        diffs, changed = [], []
        for m in slice_mids:
            c, b = pm_cand[m], pm_base[m]
            d = c["rr"] - b["rr"]
            diffs.append(d)
            r1_w, r1_l, r1_t = r1_w + int(c["h1"] > b["h1"]), r1_l + int(c["h1"] < b["h1"]), r1_t + int(c["h1"] == b["h1"])
            m_w, m_l, m_t = m_w + int(d > 1e-12), m_l + int(d < -1e-12), m_t + int(abs(d) <= 1e-12)
            if with_boot and (abs(d) > 1e-12 or c["rank"] != b["rank"]):
                changed.append({"molecule_id": m, "source_group": c["source_group"], "is_np": c["is_np"], "fold": c["fold"],
                                "base_rank": b["rank"], "cand_rank": c["rank"], "delta_rr": round(d, 6), "head_changed": c["top1_ik14"] != b["top1_ik14"]})
        cand_s, base_s = summarize_per_mol(pm_cand, slice_mids), summarize_per_mol(pm_base, slice_mids)
        out: dict[str, Any] = {
            "n": len(slice_mids), "base": base_s, "cand": cand_s,
            "delta_mrr": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
            "delta_hit_at_1": round(cand_s["hit_at_1"] - base_s["hit_at_1"], 4),
            "delta_hit_at_5": round(cand_s["hit_at_5"] - base_s["hit_at_5"], 4),
            "delta_hit_at_25": round(cand_s["hit_at_25"] - base_s["hit_at_25"], 4),
            "rank1_win": r1_w, "rank1_loss": r1_l, "rank1_tie": r1_t, "rank1_net": r1_w - r1_l,
            "mrr_win": m_w, "mrr_loss": m_l, "mrr_tie": m_t, "mrr_net": m_w - m_l,
        }
        if with_boot:
            ci, p_lt, p_gt = _bootstrap_paired_diffs(diffs, n_boot=n_boot, seed=seed)
            out.update({"boot_95ci": ci, "prob_cand_lt_base": p_lt, "prob_cand_gt_base": p_gt,
                        "rank_changed_molecules_count": len(changed), "rank_changed_molecules": changed[:40]})
        return out

    overall = _pair_slice(mids, with_boot=True)
    by_source = {g: _pair_slice([m for m in mids if pm_base[m]["source_group"] == g]) for g in sorted({pm_base[m]["source_group"] for m in mids})}
    by_np = {"np": _pair_slice([m for m in mids if pm_base[m]["is_np"]]), "non_np": _pair_slice([m for m in mids if not pm_base[m]["is_np"]])}
    by_fold = {str(f): _pair_slice([m for m in mids if pm_base[m]["fold"] == f]) for f in sorted({pm_base[m]["fold"] for m in mids})}
    f_deltas = {k: v["delta_mrr"] for k, v in by_fold.items()}
    pos_f, neg_f = sum(1 for d in f_deltas.values() if d > 1e-9), sum(1 for d in f_deltas.values() if d < -1e-9)
    tie_f = len(f_deltas) - pos_f - neg_f
    worst_f = min(f_deltas, key=lambda k: f_deltas[k]) if f_deltas else "0"
    best_f = max(f_deltas, key=lambda k: f_deltas[k]) if f_deltas else "0"
    return {
        "overall": overall, "by_source_group": by_source, "by_np": by_np, "by_fold": by_fold,
        "fold_stability": {
            "n_folds": len(f_deltas), "positive_folds": pos_f, "negative_folds": neg_f, "tied_folds": tie_f,
            "positive_rate": round(pos_f / len(f_deltas), 4) if f_deltas else 0.0,
            "direction_consistency": round(max(pos_f, neg_f, tie_f) / len(f_deltas), 4) if f_deltas else 0.0,
            "worst_fold": worst_f, "worst_fold_delta": f_deltas.get(worst_f, 0.0),
            "best_fold": best_f, "best_fold_delta": f_deltas.get(best_f, 0.0),
        },
    }


def judge_advisory(paired: dict[str, Any]) -> dict[str, Any]:
    ov, fs, warns = paired["overall"], paired["fold_stability"], []
    if ov["delta_mrr"] < -0.002 and ov["prob_cand_lt_base"] >= 0.90:
        warns.append(f"significant_mrr_regression (delta={ov['delta_mrr']:+.6f}, P(cand<base)={ov['prob_cand_lt_base']:.2%})")
    if ov["rank1_net"] < 0 and ov["rank1_loss"] >= 2:
        warns.append(f"destructive_rank1_swaps (W/L/T={ov['rank1_win']}/{ov['rank1_loss']}/{ov['rank1_tie']}, net={ov['rank1_net']})")
    if fs["worst_fold_delta"] < -0.015:
        warns.append(f"worst_fold_regression (fold={fs['worst_fold']}, delta={fs['worst_fold_delta']:+.6f} < -0.015)")
    major_min_n = max(10, int(math.ceil(0.15 * max(1, ov["n"]))))
    for grp, gs in paired["by_source_group"].items():
        if gs["n"] >= major_min_n and gs["delta_mrr"] < -0.010:
            warns.append(f"major_source_group_regression ({grp}: delta={gs['delta_mrr']:+.6f}, n={gs['n']})")
    return {
        "verdict": "WARN" if warns else "PASS", "advisory_only": True,
        "reasons": warns or ["no_significant_regression_vs_r5_off_anchor"],
        "delta_mrr": ov["delta_mrr"], "boot_95ci": ov["boot_95ci"],
        "prob_cand_lt_base": ov["prob_cand_lt_base"], "prob_cand_gt_base": ov["prob_cand_gt_base"],
        "rank1_wlt": [ov["rank1_win"], ov["rank1_loss"], ov["rank1_tie"]],
        "mrr_wlt": [ov["mrr_win"], ov["mrr_loss"], ov["mrr_tie"]], "worst_fold_delta": fs["worst_fold_delta"],
    }


def format_plain_report(rep: dict[str, Any]) -> str:
    j, ov, fs = rep["judgment"], rep["paired"]["overall"], rep["paired"]["fold_stability"]
    c, b = ov["cand"], ov["base"]
    lines = [
        f"【Enveda CASMI26 稳定性确认（纯辅助，不自动提交）】结论: {j['verdict']}",
        f"- 候选: {rep['candidate_id']} | entry_sha={rep['candidate_entry_sha256'][:12]} | bundle_sha={rep['candidate_bundle_sha256'][:12]} | 锚点: {ANCHOR_NAME} ({ANCHOR_REF}, LB {ANCHOR_PUBLIC_LB})",
        f"- 模式: {rep['mode']} ({rep['tier']}, n={ov['n']}) | 证明: zero_overlap=PASS & stage7_overlay=CLEAN",
        f"- Overall MRR@25: {c['mrr_at_25']:.6f} vs {b['mrr_at_25']:.6f} (Δ={ov['delta_mrr']:+.6f}, 95%CI={ov['boot_95ci']}, P(cand<base)={ov['prob_cand_lt_base']:.2%})",
        f"- Hit@1/5/25: {c['hit_at_1']:.4f}/{c['hit_at_5']:.4f}/{c['hit_at_25']:.4f} | Rank-1 W/L/T={ov['rank1_win']}/{ov['rank1_loss']}/{ov['rank1_tie']} | MRR W/L/T={ov['mrr_win']}/{ov['mrr_loss']}/{ov['mrr_tie']}",
        f"- 5-Fold 稳定度: 正={fs['positive_folds']} 负={fs['negative_folds']} 平={fs['tied_folds']} | 最差折={fs['worst_fold']}({fs['worst_fold_delta']:+.6f})",
        f"- 判定原因: {'; '.join(j['reasons'])}",
    ]
    if c53 := (rep.get("diagnostics") or {}).get("c53"):
        lines.append(f"- c53 诊断: status={c53.get('status')} | protected_upstream={c53.get('protected_upstream')} | changed={c53.get('changed_count')} | head_changed={c53.get('head_changed_count')}")
    if lg := rep.get("ledger"):
        lines.append(
            f"- 确认集台账: 累计 {lg['total_confirmations']} 次 | 本批 {lg['batch_distinct_count']}/{lg['max_per_batch']}"
            + (" [警戒：确认集已使用>=10次，谨防过拟合！]" if lg["overuse_warning"] else "")
        )
    return "\n".join(lines)


def run_confirmation(
    run_dir: Path, *, mode: str = "dev", batch_id: str = "default", candidate_id: str = "",
    data_root: Path = DEFAULT_DATA_ROOT, anchor_run_dir: Path | None = None, ledger_path: Path | None = None,
    expected_bundle_path: Path | None = None, official_metric_dir: Path = DEFAULT_OFFICIAL_METRIC_DIR,
    shared_input_root: Path | None = DEFAULT_SHARED_INPUT_ROOT, launch_log_path: Path | None = None,
    max_per_batch: int = MAX_CONFIRM_PER_BATCH, bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    verify_anchor_sha: bool = True, reservation_id: str = "",
) -> dict[str, Any]:
    if mode not in ("dev", "confirm"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'dev' or 'confirm'")
    _validate_max_per_batch(max_per_batch)
    data_root_p = Path(data_root).resolve()
    resolved_ledger = Path(ledger_path).resolve() if ledger_path is not None else (data_root_p / DEFAULT_LEDGER_NAME)
    ruler = verify_ruler_integrity(data_root_p, mode, anchor_run_dir=anchor_run_dir, verify_anchor_sha=verify_anchor_sha)
    prov = verify_run_dir(
        run_dir, ruler=ruler, expected_bundle_path=expected_bundle_path,
        shared_input_root=shared_input_root, launch_log_path=launch_log_path,
    )
    cid = candidate_id or Path(run_dir).name

    def _score_and_judge() -> tuple[dict[str, Any], dict[str, Any], str]:
        np_mod, pd_mod, om, rdkit_ver = _load_scoring_deps(official_metric_dir)
        gt_df = pd_mod.read_parquet(ruler["gt_path"])
        s7 = prov["diagnostics"].get("stage7")
        if s7 and int(s7.get("molecules", 0)) != len(gt_df):
            raise ValueError(f"Stage 7 audit molecule count mismatch: {s7.get('molecules')} vs gt={len(gt_df)}")
        ik_cache, hc_cache = {}, {}
        pm_base, _ = score_submission_official(ruler["anchor_submission_csv"], gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache=ik_cache, hc_cache=hc_cache)
        pm_cand = pm_base if prov["submission_csv_sha256"] == ruler["anchor_submission_sha256"] else score_submission_official(
            prov["submission_csv"], gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache=ik_cache, hc_cache=hc_cache
        )[0]
        paired = compute_paired_analysis(pm_cand, pm_base, n_boot=bootstrap_samples, seed=BOOTSTRAP_SEED)
        return paired, judge_advisory(paired), rdkit_ver

    if mode == "confirm":
        with _ledger_lock(resolved_ledger):
            _check_confirm_quota_unlocked(resolved_ledger, batch_id, prov["bundle_sha256"], max_per_batch)
            paired, judgment, rdkit_ver = _score_and_judge()
            ledger_info = _record_confirm_ledger_unlocked(
                resolved_ledger, batch_id, cid, prov["bundle_sha256"], prov["entry_sha256"],
                ruler["tier"], judgment, max_per_batch=max_per_batch, reservation_id=reservation_id,
            )
    else:
        paired, judgment, rdkit_ver = _score_and_judge()
        ledger_info = None

    mrr_at_25 = float(paired["overall"]["cand"]["mrr_at_25"])
    if not math.isfinite(mrr_at_25):
        raise ValueError(f"Non-finite candidate mrr_at_25: {mrr_at_25!r}")

    rep = {
        "schema_version": "1.1", "valid": True, "ok": True, "metric": "mrr_at_25", "mrr_at_25": mrr_at_25,
        "advisory_only": True, "mode": mode, "tier": ruler["tier"], "rdkit_version": rdkit_ver,
        "candidate_id": cid, "run_dir": str(prov["run_dir"]), "candidate_bundle_path": str(prov["bundle_path"]),
        "candidate_entry_sha256": prov["entry_sha256"], "candidate_bundle_sha256": prov["bundle_sha256"],
        "candidate_upload_dir": prov["upload_dir"], "candidate_mid_slug": prov["mid_slug"],
        "candidate_assets_sha256": prov["assets_sha256"], "submission_csv_sha256": prov["submission_csv_sha256"],
        "provenance_kind": prov["provenance_kind"], "launch_log": prov["launch_log"],
        "overlay_verified": prov["overlay_verified"], "anchor_ref": ANCHOR_REF, "anchor_name": ANCHOR_NAME,
        "anchor_public_lb": ANCHOR_PUBLIC_LB, "anchor_submission_sha256": ruler["anchor_submission_sha256"],
        "ruler_integrity": {k: str(ruler[k]) if isinstance(ruler[k], Path) else ruler[k]
                            for k in ("gt_path", "gt_sha256", "proof_sha256", "overlay_verification_sha256")},
        "diagnostics": prov["diagnostics"], "paired": paired, "judgment": judgment, "ledger": ledger_info,
    }
    rep["plain_summary"] = format_plain_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Advisory-only Enveda CASMI26 stability & on-demand confirmation tool (ruler-v2).",
        epilog=RDKIT_ENV_HINT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--run-dir", type=Path, help="Completed full-stack ruler-v2 run directory with receipt/timings")
    src_grp.add_argument("--execute", type=Path, help="Real candidate .ipynb bundle/staging dir to execute under isolated ruler-v2")
    ap.add_argument("--mode", choices=("dev", "confirm"), default="dev")
    ap.add_argument("--batch-id", default="default")
    ap.add_argument("--candidate-id", default="")
    ap.add_argument("--bundle", type=Path, default=None, help="Optional expected candidate bundle to cross-check against --run-dir")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--anchor-run-dir", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None, help="Confirm ledger JSON path (default: <data-root>/enveda_confirm_ledger.json)")
    ap.add_argument("--max-per-batch", type=int, default=MAX_CONFIRM_PER_BATCH, help="Hard-capped at <= 2 distinct candidates per batch")
    ap.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    ap.add_argument("--gpu-host", choices=("gpu52", "gpu16"), default="gpu52")
    ap.add_argument("--gpu-idx", type=int, default=None, help="Required with --execute: explicit GPU index protected by per-card flock lease")
    ap.add_argument("--gpu-lock-dir", type=Path, default=DEFAULT_GPU_LOCK_DIR)
    ap.add_argument("--execute-out-dir", type=Path, default=None, help="Optional unique output directory (must not already be non-empty)")
    ap.add_argument("--upload-dir", type=Path, default=None)
    ap.add_argument("--mid-slug", default="")
    ap.add_argument("--dry-run", action="store_true", help="With --execute, only print constructed isolated runner command without running")
    ap.add_argument("--output-json", type=Path, default=None)
    a = ap.parse_args(argv)
    resolved_ledger = a.ledger if a.ledger is not None else (a.data_root / DEFAULT_LEDGER_NAME)

    res_id = ""
    try:
        _validate_max_per_batch(a.max_per_batch)
        if a.execute is not None:
            exec_res = execute_candidate_bundle(
                a.execute, mode=a.mode, output_dir=a.execute_out_dir, data_root=a.data_root,
                gpu_host=a.gpu_host, gpu_idx=a.gpu_idx, upload_dir=a.upload_dir, mid_slug=a.mid_slug,
                gpu_lock_dir=a.gpu_lock_dir, batch_id=a.batch_id, candidate_id=a.candidate_id,
                ledger_path=resolved_ledger, max_per_batch=a.max_per_batch, dry_run=a.dry_run,
            )
            if a.dry_run:
                print(json.dumps({
                    "dry_run": True,
                    "output_dir": str(exec_res["spec"]["output_dir"]),
                    "gpu_lease_lock_path": exec_res["spec"]["gpu_lease_lock_path"],
                    "cmd": exec_res["spec"]["cmd"],
                    "mounts": exec_res["spec"]["mounts"],
                }, indent=2))
                return 0
            target_run_dir, exp_bundle, res_id = exec_res["spec"]["output_dir"], a.execute, exec_res["reservation_id"]
        else:
            target_run_dir, exp_bundle = a.run_dir, a.bundle

        rep = run_confirmation(
            target_run_dir, mode=a.mode, batch_id=a.batch_id, candidate_id=a.candidate_id, data_root=a.data_root,
            anchor_run_dir=a.anchor_run_dir, ledger_path=resolved_ledger, expected_bundle_path=exp_bundle,
            max_per_batch=a.max_per_batch, bootstrap_samples=a.bootstrap_samples, reservation_id=res_id,
        )
    except Exception as exc:
        if a.output_json and not (a.output_json.exists() and a.output_json.stat().st_size > 0):
            _atomic_write_json(
                a.output_json,
                {
                    "schema_version": "1.1",
                    "valid": False,
                    "ok": False,
                    "metric": "mrr_at_25",
                    "mrr_at_25": None,
                    "error": f"{type(exc).__name__}: {exc}"[-2000:],
                },
            )
        raise
    if a.output_json:
        _atomic_write_json(a.output_json, rep)
    print(rep["plain_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
