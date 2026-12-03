"""Unit tests for advisory-only Enveda CASMI26 stability & confirmation module."""
from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1] / "integrations" / "kaggle-auto"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from host_tools import enveda_confirm as ec  # noqa: E402

try:
    import numpy as _np  # noqa: F401
    import pandas as _pd  # noqa: F401
    import pyarrow as _pa  # noqa: F401
    import rdkit as _rdkit  # noqa: F401
    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False


def _make_nb(cells: list[str]) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "source": [c]} for c in cells],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


def _make_mock_ruler(
    root: Path, *, proof_ok: bool = True, overlay_ok: bool = True, nist_rows: int = 0,
    overlay_hits: int = 0, gnps_aligned: bool | None = True, gnps_rows_after: int = 196367,
) -> dict[str, Path]:
    eval_dir = root / "eval-v2"
    pilot_dir = eval_dir / "pilot60"
    ov_dir = root / "extlib-excluded-overlay"
    off_pilot = root / "runs" / "pilot60-r5-off"
    off_full = root / "runs" / "full240-r5-off"
    logs_dir = root / "logs"
    for d in (
        pilot_dir,
        ov_dir / "casmi-2026-spectral-library-massbankharmonized",
        ov_dir / "casmi26-extlib-gnps-full",
        off_pilot,
        off_full,
        logs_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)
    (eval_dir / "ground_truth.parquet").write_bytes(b"MOCK_GT_FULL")
    (eval_dir / "test.parquet").write_bytes(b"MOCK_TEST_FULL")
    (eval_dir / "sample_submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    (pilot_dir / "ground_truth.parquet").write_bytes(b"MOCK_GT_PILOT")
    (pilot_dir / "test.parquet").write_bytes(b"MOCK_TEST_PILOT")
    (pilot_dir / "sample_submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    (eval_dir / "zero_overlap_proof_v2.json").write_text(
        json.dumps({
            "PROOF_PASSED": proof_ok,
            "nist_rows_count": nist_rows,
            "canon_ik14_overlap_with_raw_train": 0,
            "canon_ik14_overlap_with_massspecgym": 0,
            "internal_tautomer_twins": 0,
            "peak_overlap_raw_train_0da_tol1e4": 0,
        }),
        encoding="utf-8",
    )
    ver: dict[str, object] = {
        "massbank_spectra_eval_ik14_hits": overlay_hits,
        "gnps_eval_ik14_hits": 0,
        "OVERLAY_CLEAN_PASSED": overlay_ok,
    }
    if gnps_aligned is not None:
        ver["gnps_index_aligned"] = gnps_aligned
    (ov_dir / "overlay_verification.json").write_text(
        json.dumps({"gnps": {"rows_after": gnps_rows_after}, "verification": ver}),
        encoding="utf-8",
    )
    (off_pilot / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    (off_full / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
    return {"root": root, "off_pilot": off_pilot, "off_full": off_full, "logs": logs_dir}


def _write_exec_artifacts(
    rdir: Path, nb_path: Path, nb_sha: str, sub_sha: str, *, gt_path: Path | None = None,
    cell_errors: list[dict] | None = None, total_seconds: float = 12.0,
) -> None:
    cells = [{"cell": 0, "first_line": "x = 1", "seconds": 0.1, "status": "ok"}]
    for err in (cell_errors or []):
        cells.append({"cell": err.get("cell", 1), "first_line": err.get("first_line", ""), "seconds": 0.1, "status": "error", "error": err.get("error", "")})
    (rdir / "local_cell_timings.json").write_text(
        json.dumps({"notebook": str(nb_path.resolve()), "notebook_sha256": nb_sha, "total_seconds": total_seconds, "cells": cells}),
        encoding="utf-8",
    )
    ev: dict[str, object] = {
        "notebook": str(nb_path.resolve()),
        "notebook_sha256": nb_sha,
        "cell_errors": list(cell_errors or []),
        "submission_csv_sha256": sub_sha,
        "layer_scores": [{"file": "/kaggle/working/submission.csv", "sha256": sub_sha}],
    }
    if gt_path is not None:
        ev["ground_truth"] = str(gt_path.resolve())
    (rdir / "local_eval_summary.json").write_text(json.dumps(ev), encoding="utf-8")


def _make_staging(root: Path, name: str, *, nb_code: str = "x = 1", mid_slug: str = "", asset_bytes: bytes = b"v1") -> dict[str, Path]:
    st = root / name
    kdir = st / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = kdir / "0-515-casmi26-dual-neural-physical-isomer.ipynb"
    nb.write_text(_make_nb([nb_code]), encoding="utf-8")
    ds_sources = ["samartalwar/casmi-2026-spectral-library-massbankharmonized"]
    up_dir = st / "upload"
    if mid_slug:
        ds_sources.append(f"tester/{mid_slug}")
        (up_dir / "analog_assets").mkdir(parents=True, exist_ok=True)
        (up_dir / "dataset-metadata.json").write_text(json.dumps({"id": f"tester/{mid_slug}", "title": mid_slug}), encoding="utf-8")
        (up_dir / "analog_assets" / "weights.bin").write_bytes(asset_bytes)
    (kdir / "kernel-metadata.json").write_text(
        json.dumps({"code_file": nb.name, "enable_internet": False, "dataset_sources": ds_sources}),
        encoding="utf-8",
    )
    return {"staging": st, "kernel": kdir, "nb": nb, "upload": up_dir}


def _make_pm(n: int = 20, *, base_ranks: list[int] | None = None, cand_ranks: list[int] | None = None):
    groups = ["massbank_highres", "gnps_natural_and_bio", "gnps_multiplex_synth"]
    b_ranks = base_ranks or [1] * n
    c_ranks = cand_ranks or list(b_ranks)
    pm_base, pm_cand = {}, {}
    for i in range(n):
        mid = f"v2_{i:04d}"
        grp = groups[0] if i < (n // 2) else groups[1 + (i % 2)]
        is_np = (i % 3 == 0)
        fold = i % 5
        br, cr = b_ranks[i], c_ranks[i]
        pm_base[mid] = {
            "molecule_id": mid, "source_group": grp, "is_np": is_np, "fold": fold,
            "rank": br, "rr": 1.0 / br if br > 0 else 0.0,
            "h1": int(br == 1), "h5": int(0 < br <= 5), "h25": int(0 < br <= 25),
            "top1_ik14": f"IK_BASE_{i}",
        }
        pm_cand[mid] = {
            "molecule_id": mid, "source_group": grp, "is_np": is_np, "fold": fold,
            "rank": cr, "rr": 1.0 / cr if cr > 0 else 0.0,
            "h1": int(cr == 1), "h5": int(0 < cr <= 5), "h25": int(0 < cr <= 25),
            "top1_ik14": f"IK_BASE_{i}" if cr == br else f"IK_CAND_{i}",
        }
    return pm_cand, pm_base


class TestEnvedaConfirm(unittest.TestCase):
    def test_zero_network_kaggle_and_submit_ast_audit(self):
        src_path = Path(ec.__file__)
        src_text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        forbidden = {
            "kaggle", "kagglesdk", "requests", "urllib", "http", "socket",
            "httpx", "aiohttp", "ftplib", "smtplib", "ssl", "xmlrpc",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), f"Forbidden network/Kaggle imports found: {imported & forbidden}")
        for bad_tok in ("kaggle competitions submit", "kaggle kernels push", "api.kaggle.com"):
            self.assertNotIn(bad_tok, src_text)

    def test_rejects_bare_csv_bare_py_and_hashes_mid_assets_into_bundle_sha(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            shared = p / "shared"
            (shared / "casmi-2026-spectral-library-massbankharmonized").mkdir(parents=True)
            ruler_info = _make_mock_ruler(p / "ruler")
            ruler = ec.verify_ruler_integrity(ruler_info["root"], "dev", verify_anchor_sha=False)

            for ext in (".csv", ".parquet", ".npz", ".npy", ".json"):
                f = p / f"submission{ext}"
                f.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Refusing bare cached prediction"):
                    ec.resolve_candidate_bundle(f, shared_input_root=shared)
                with self.assertRaisesRegex(ValueError, "Refusing bare cached prediction"):
                    ec.verify_run_dir(f, ruler=ruler, shared_input_root=shared)

            # P0-1: bare .py and kernel-metadata pointing to .py MUST fail closed
            bare_py = p / "train.py"
            bare_py.write_text("print('hi')\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "executes .ipynb notebooks only"):
                ec.resolve_candidate_bundle(bare_py, shared_input_root=shared)
            py_dir = p / "py_bundle"
            py_dir.mkdir()
            (py_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
            (py_dir / "kernel-metadata.json").write_text(json.dumps({"code_file": "main.py"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected .ipynb"):
                ec.resolve_candidate_bundle(py_dir, shared_input_root=shared)

            # P0-3: Auto-resolve MID assets, reject missing/mismatched upload, and fold assets into bundle_sha256
            st1 = _make_staging(p, "st1", nb_code="x = 1", mid_slug="w3-cand-a-mid-assets", asset_bytes=b"model_v1")
            st2 = _make_staging(p, "st2", nb_code="x = 1", mid_slug="w3-cand-a-mid-assets", asset_bytes=b"model_v2_changed")
            b1 = ec.resolve_candidate_bundle(st1["staging"], shared_input_root=shared)
            b2 = ec.resolve_candidate_bundle(st2["nb"], shared_input_root=shared)
            self.assertEqual(b1["mid_slug"], "w3-cand-a-mid-assets")
            self.assertEqual(b1["upload_dir"], st1["upload"].resolve())
            self.assertEqual(b1["entry_sha256"], b2["entry_sha256"])
            self.assertNotEqual(b1["assets_sha256"], b2["assets_sha256"])
            self.assertNotEqual(b1["bundle_sha256"], b2["bundle_sha256"])

            # Missing upload dir when kernel-metadata declares MID assets -> fail closed
            st_miss = _make_staging(p, "st_miss", mid_slug="w3-missing-mid-assets")
            for fp in list(st_miss["upload"].rglob("*"))[::-1]:
                fp.unlink() if fp.is_file() else fp.rmdir()
            st_miss["upload"].rmdir()
            with self.assertRaisesRegex(ValueError, "requires MID external assets"):
                ec.resolve_candidate_bundle(st_miss["nb"], shared_input_root=shared)

            # Mismatched upload/dataset-metadata vs kernel-metadata -> fail closed
            st_other = _make_staging(p, "st_other", mid_slug="w3-cand-b-mid-assets")
            with self.assertRaisesRegex(ValueError, "MID asset identity mismatch"):
                ec.resolve_candidate_bundle(st1["nb"], upload_dir=st_other["upload"], shared_input_root=shared)

    def test_ruler_integrity_fail_closed_including_p1_quick_3_missing_gnps_aligned(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _make_mock_ruler(p / "bad_proof", proof_ok=False)
            with self.assertRaisesRegex(ValueError, "PROOF_PASSED"):
                ec.verify_ruler_integrity(p / "bad_proof", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_nist", nist_rows=1)
            with self.assertRaisesRegex(ValueError, "Zero-NIST"):
                ec.verify_ruler_integrity(p / "bad_nist", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_overlay", overlay_ok=False)
            with self.assertRaisesRegex(ValueError, "OVERLAY_CLEAN_PASSED"):
                ec.verify_ruler_integrity(p / "bad_overlay", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "bad_hits", overlay_hits=3)
            with self.assertRaisesRegex(ValueError, "non-zero leak hit"):
                ec.verify_ruler_integrity(p / "bad_hits", "confirm", verify_anchor_sha=False)

            # P1-quick-3: missing gnps_index_aligned MUST fail closed
            _make_mock_ruler(p / "missing_gnps_aligned", gnps_aligned=None)
            with self.assertRaisesRegex(ValueError, "gnps_index_aligned != true"):
                ec.verify_ruler_integrity(p / "missing_gnps_aligned", "confirm", verify_anchor_sha=False)

            _make_mock_ruler(p / "sha_mismatch")
            with self.assertRaisesRegex(ValueError, "Ground-truth SHA-256 mismatch"):
                ec.verify_ruler_integrity(p / "sha_mismatch", "confirm", verify_anchor_sha=True)

    def test_run_dir_provenance_receipt_fatal_cell_c53_fail_and_legacy_launch_log(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            shared = p / "shared"
            (shared / "casmi-2026-spectral-library-massbankharmonized").mkdir(parents=True)
            ruler_info = _make_mock_ruler(p / "ruler")
            ruler = ec.verify_ruler_integrity(ruler_info["root"], "confirm", verify_anchor_sha=False)

            st = _make_staging(p, "st_ok", nb_code="x = 1", mid_slug="w3-ok-mid-assets")
            bundle = ec.resolve_candidate_bundle(st["nb"], shared_input_root=shared)

            rdir = p / "run_ok"
            rdir.mkdir()
            sub = rdir / "submission.csv"
            sub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
            sub_sha = ec.sha256_file(sub)
            _write_exec_artifacts(rdir, st["nb"], bundle["entry_sha256"], sub_sha)
            receipt = {
                "schema_version": "1.1", "tier": "full240", "bundle_path": str(st["nb"]),
                "entry_sha256": bundle["entry_sha256"], "bundle_sha256": bundle["bundle_sha256"],
                "upload_dir": str(bundle["upload_dir"]), "mid_slug": bundle["mid_slug"],
                "overlay_verified": True, "overlay_verification_sha256": ruler["overlay_verification_sha256"],
                "submission_csv_sha256": sub_sha, "exec_exit_code": 0,
            }
            (rdir / "run_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            (rdir / "analog_consensus_audit.json").write_text(
                json.dumps({"status": "applied", "protected_upstream": 18, "changed": 25, "changed_head": 4}), encoding="utf-8",
            )
            (rdir / "apex_extlib_audit.json").write_text(
                json.dumps({"molecules": 240, "hits": 10, "tier2_hits": 5}), encoding="utf-8",
            )
            prov = ec.verify_run_dir(rdir, ruler=ruler, expected_bundle_path=st["nb"], shared_input_root=shared)
            self.assertEqual(prov["provenance_kind"], "run_receipt")
            self.assertEqual(prov["diagnostics"]["c53"]["changed_count"], 25)

            # P0-2: Receipt branch MUST reject fatal cell error in local_eval_summary.json
            _write_exec_artifacts(
                rdir, st["nb"], bundle["entry_sha256"], sub_sha,
                cell_errors=[{"cell": 12, "first_line": "run_stage()", "error": "RuntimeError: c12 failed"}],
            )
            with self.assertRaisesRegex(ValueError, "fatal cell execution errors"):
                ec.verify_run_dir(rdir, ruler=ruler, shared_input_root=shared)
            _write_exec_artifacts(rdir, st["nb"], bundle["entry_sha256"], sub_sha)

            # P0-2/P0-3: c53 status='failed' MUST fail closed
            (rdir / "analog_consensus_audit.json").write_text(json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "status='failed'"):
                ec.verify_run_dir(rdir, ruler=ruler, shared_input_root=shared)
            (rdir / "analog_consensus_audit.json").write_text(json.dumps({"status": "applied", "changed": 1}), encoding="utf-8")

            # P0-4: Legacy run dir REQUIRES matching trusted launch log with clean overlay Source A count
            leg_dir = p / "legacy_run"
            leg_dir.mkdir()
            lsub = leg_dir / "submission.csv"
            lsub.write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
            lsha = ec.sha256_file(lsub)
            _write_exec_artifacts(leg_dir, st["nb"], bundle["entry_sha256"], lsha, gt_path=ruler["gt_path"], total_seconds=99.5)
            (leg_dir / "apex_extlib_audit.json").write_text(json.dumps({"molecules": 240, "hits": 10, "tier2_hits": 5}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing matching trusted ruler-v2 launch log"):
                ec.verify_run_dir(leg_dir, ruler=ruler, shared_input_root=shared)

            # Unisolated Source A count (198464 instead of 196250) in log -> rejected!
            bad_log = ruler_info["logs"] / "full240_bad.log"
            bad_log.write_text(
                f"  EvalDir  : {ruler['gt_path'].parent.resolve()}\n"
                f"  Notebook : {st['nb'].resolve()}\n"
                f"  Upload   : {bundle['upload_dir']} -> /kaggle/input/{bundle['mid_slug']}\n"
                f"  WorkDir  : {leg_dir.resolve()}\n"
                f"sha256={bundle['entry_sha256']}\n"
                "[apex-extlib] compliance (rule 750330): excluded_rows=117 matched_rows_from_excluded=0\n"
                "[apex-extlib] Loaded 198464 reference spectra from Source A.\n"
                "DONE [full240_bad] total_seconds=99.5s.\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Missing matching trusted ruler-v2 launch log"):
                ec.verify_run_dir(leg_dir, ruler=ruler, shared_input_root=shared)

            # Matching clean overlay count (196367 - 117 = 196250) -> passes!
            good_log = ruler_info["logs"] / "full240_good.log"
            good_log.write_text(bad_log.read_text(encoding="utf-8").replace("198464", "196250"), encoding="utf-8")
            prov_leg = ec.verify_run_dir(leg_dir, ruler=ruler, shared_input_root=shared)
            self.assertEqual(prov_leg["provenance_kind"], "ruler_v2_runner_artifacts")
            self.assertEqual(Path(prov_leg["launch_log"]).name, "full240_good.log")

    def test_execute_spec_p0_1_p0_2_p0_4_p0_6_p1_quick_1_and_mocked_runner(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _make_mock_ruler(p / "ruler")
            shared = p / "shared"
            for d in (
                "enveda-CASMI26-molecule-id-mass-spectra",
                "casmi-2026-spectral-library-massbankharmonized",
                "casmi26-extlib-gnps-full",
                "eval-zero-overlap",
                "casmi26-v2-pool",
            ):
                (shared / d).mkdir(parents=True, exist_ok=True)
            (shared / "enveda-CASMI26-molecule-id-mass-spectra" / "train.parquet").write_bytes(b"TRAIN")
            st1 = _make_staging(p, "st_a", nb_code="a = 1", mid_slug="w3-a-mid-assets", asset_bytes=b"A")
            st2 = _make_staging(p, "st_b", nb_code="a = 2", mid_slug="w3-b-mid-assets", asset_bytes=b"B")

            # P0-6: omitting gpu_idx MUST fail closed (never silently grab GPU 0)
            with self.assertRaisesRegex(ValueError, "Explicit non-negative --gpu-idx is required"):
                ec.build_execute_spec(st1["nb"], mode="confirm", data_root=p / "ruler", shared_input_root=shared, verify_anchor_sha=False)

            # P0-1: relative path resolves cleanly to absolute paths + uv python mounts + consistent PYTHONPATH + bash -n
            old_cwd = os.getcwd()
            try:
                os.chdir(p)
                rel_nb = Path("st_a/kernel/0-515-casmi26-dual-neural-physical-isomer.ipynb")
                spec1 = ec.build_execute_spec(
                    rel_nb, mode="confirm", data_root=p / "ruler", shared_input_root=shared,
                    gpu_host="gpu52", gpu_idx=2, gpu_lock_dir=p / "gpu_locks", verify_anchor_sha=False,
                )
                spec2 = ec.build_execute_spec(
                    st2["nb"], mode="confirm", data_root=p / "ruler", shared_input_root=shared,
                    gpu_host="gpu52", gpu_idx=2, gpu_lock_dir=p / "gpu_locks", verify_anchor_sha=False,
                )
            finally:
                os.chdir(old_cwd)

            # P0-2: Same-named notebooks get distinct unique default output_dir
            self.assertNotEqual(spec1["output_dir"], spec2["output_dir"])
            self.assertTrue(spec1["bundle"]["entry"].is_absolute())

            # P0-1: uv python mounts + PYTHONPATH aligned with launch_ruler_v2.sh + valid bash syntax
            mount_srcs = [s for s, _ in spec1["mounts"]]
            mount_dsts = [d for _, d in spec1["mounts"]]
            self.assertIn("/home/zengzhitao/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu:ro", mount_dsts)
            self.assertIn("/home/zengzhitao/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu:ro", mount_dsts)
            self.assertIn("py312-extra", spec1["inner_script"])
            self.assertIn("music/.venv/lib/python3.12/site-packages", spec1["inner_script"])
            bn = subprocess.run(["bash", "-n"], input=spec1["inner_script"], text=True, capture_output=True)
            self.assertEqual(bn.returncode, 0, bn.stderr)

            # P0-4: ZERO whole-disk /mnt/disk3 mount, ZERO ground_truth.parquet, ZERO EVAL_GROUND_TRUTH_PATH
            self.assertFalse(any(s == "/mnt/disk3" or d.startswith("/mnt/disk3") for s, d in spec1["mounts"]))
            self.assertNotIn("-v /mnt/disk3:/mnt/disk3", spec1["inner_script"])
            self.assertNotIn("ground_truth.parquet", spec1["inner_script"])
            self.assertNotIn("EVAL_GROUND_TRUTH_PATH", spec1["inner_script"])
            self.assertNotIn("EXAM_GT_PATH", spec1["inner_script"])
            self.assertFalse(any("eval-zero-overlap" in d for d in mount_dsts))
            self.assertTrue(any("extlib-excluded-overlay/casmi-2026-spectral-library-massbankharmonized" in s for s in mount_srcs))
            self.assertTrue(any("extlib-excluded-overlay/casmi26-extlib-gnps-full" in s for s in mount_srcs))
            self.assertIn("/kaggle/input/w3-a-mid-assets:ro", mount_dsts)

            # P0-6 + P1-quick-1: per-card flock lease + strict -ge 500 MiB & -gt 5% util
            self.assertIn("flock -n 9", spec1["inner_script"])
            self.assertIn("-ge 500", spec1["inner_script"])
            self.assertNotIn("-gt 500", spec1["inner_script"])
            self.assertIn("-gt 5", spec1["inner_script"])
            self.assertTrue(spec1["gpu_lease_lock_path"].endswith("gpu52_gpu2.lock"))

            # Real CPU-only flock contention proof on a temp lock file -> exit 99
            lock_f = p / "gpu_locks" / "test_gpu2.lock"
            lock_f.parent.mkdir(parents=True, exist_ok=True)
            with lock_f.open("w") as held:
                import fcntl
                fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                rc = subprocess.run(
                    ["bash", "-lc", f"exec 9>{lock_f}; if ! flock -n 9; then exit 99; fi"],
                    check=False,
                ).returncode
                self.assertEqual(rc, 99)

            # P0-2: Refuses reusing existing non-empty output_dir
            non_empty = p / "existing_run"
            non_empty.mkdir()
            (non_empty / "submission.csv").write_text("old\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Refusing to reuse existing non-empty output directory"):
                ec.build_execute_spec(
                    st1["nb"], mode="dev", output_dir=non_empty, data_root=p / "ruler",
                    shared_input_root=shared, gpu_host="gpu16", gpu_idx=0, verify_anchor_sha=False,
                )

            # P0-2: Runner exits 0 with fatal cell error -> MUST fail closed and NEVER write run_receipt.json
            fatal_out = p / "fatal_out"
            def _fake_fatal_exit0(cmd, **kw):
                fatal_out.mkdir(parents=True, exist_ok=True)
                (fatal_out / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                _write_exec_artifacts(
                    fatal_out, st1["nb"], spec1["bundle"]["entry_sha256"], ec.sha256_file(fatal_out / "submission.csv"),
                    cell_errors=[{"cell": 12, "first_line": "stage()", "error": "AssertionError: boom"}],
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.object(ec.subprocess, "run", side_effect=_fake_fatal_exit0):
                with self.assertRaisesRegex(ValueError, "fatal cell execution errors"):
                    ec.execute_candidate_bundle(
                        st1["nb"], mode="dev", output_dir=fatal_out, data_root=p / "ruler",
                        shared_input_root=shared, gpu_host="gpu16", gpu_idx=0, gpu_lock_dir=p / "gpu_locks", verify_anchor_sha=False,
                    )
            self.assertFalse((fatal_out / "run_receipt.json").exists())

            # Mocked clean execution emits verified run_receipt.json
            ok_out = p / "ok_out"
            def _fake_ok(cmd, **kw):
                ok_out.mkdir(parents=True, exist_ok=True)
                (ok_out / "submission.csv").write_text("molecule_id,smiles\nm_0,CCO\n", encoding="utf-8")
                _write_exec_artifacts(ok_out, st1["nb"], spec1["bundle"]["entry_sha256"], ec.sha256_file(ok_out / "submission.csv"))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with patch.object(ec.subprocess, "run", side_effect=_fake_ok):
                res = ec.execute_candidate_bundle(
                    st1["nb"], mode="dev", output_dir=ok_out, data_root=p / "ruler",
                    shared_input_root=shared, gpu_host="gpu16", gpu_idx=0, gpu_lock_dir=p / "gpu_locks", verify_anchor_sha=False,
                )
            self.assertEqual(res["receipt"]["exec_exit_code"], 0)
            ruler = ec.verify_ruler_integrity(p / "ruler", "dev", verify_anchor_sha=False)
            prov = ec.verify_run_dir(ok_out, ruler=ruler, expected_bundle_path=st1["nb"], shared_input_root=shared)
            self.assertEqual(prov["provenance_kind"], "run_receipt")

    def test_p0_5_hard_cap_2_and_execute_confirm_atomic_slot_reservation_race(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ledger = p / "enveda_ledger.json"
            dummy = {"verdict": "PASS", "delta_mrr": 0.0, "prob_cand_lt_base": 0.0, "rank1_wlt": [0, 0, 240], "mrr_wlt": [0, 0, 240]}

            # Hard cap <= 2 in API & CLI
            for bad_cap in (0, -1, 3, 5):
                with self.assertRaisesRegex(ValueError, "max_per_batch must be between 1 and 2"):
                    ec.record_confirm_ledger(ledger, "b1", "c1", "sha-1", "e-1", "full240", dummy, max_per_batch=bad_cap)
                with self.assertRaisesRegex(ValueError, "max_per_batch must be between 1 and 2"):
                    ec.run_confirmation(p, mode="confirm", max_per_batch=bad_cap)
                with self.assertRaisesRegex(ValueError, "max_per_batch must be between 1 and 2"):
                    ec.main(["--run-dir", str(p), "--mode", "confirm", "--max-per-batch", str(bad_cap)])

            # Standard quota + overuse warning at 10
            ec.record_confirm_ledger(ledger, "b1", "c1", "sha-1", "e-1", "full240", dummy, max_per_batch=2)
            ec.record_confirm_ledger(ledger, "b1", "c2", "sha-2", "e-2", "full240", dummy, max_per_batch=2)
            with self.assertRaisesRegex(RuntimeError, "Holdout confirm quota exceeded"):
                ec.record_confirm_ledger(ledger, "b1", "c3", "sha-3", "e-3", "full240", dummy, max_per_batch=2)
            last = None
            for i in range(8):
                last = ec.record_confirm_ledger(ledger, f"bx-{i}", f"cx-{i}", f"sx-{i}", f"ex-{i}", "full240", dummy, max_per_batch=2, warn_total=10)
            self.assertTrue(last["overuse_warning"])

            # P0-5: Multi-process concurrent execute_candidate_bundle(mode="confirm") race on last slot of batch!
            race_ledger = p / "exec_race_ledger.json"
            ec.record_confirm_ledger(race_ledger, "batch-exec", "c1", "sha-existing", "e-1", "full240", dummy, max_per_batch=2)
            _make_mock_ruler(p / "ruler")
            shared = p / "shared"
            (shared / "enveda-CASMI26-molecule-id-mass-spectra").mkdir(parents=True)
            (shared / "casmi-2026-spectral-library-massbankharmonized").mkdir(parents=True)
            st2 = _make_staging(p, "race_c2", nb_code="v = 2", mid_slug="w3-r2-mid-assets", asset_bytes=b"2")
            st3 = _make_staging(p, "race_c3", nb_code="v = 3", mid_slug="w3-r3-mid-assets", asset_bytes=b"3")

            worker_code = """
import json, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from host_tools import enveda_confirm as ec
root_p, shared_p, ledger_p, nb_p, out_p = map(Path, sys.argv[2:7])
cid = sys.argv[7]
b = ec.resolve_candidate_bundle(nb_p, shared_input_root=shared_p)
def _slow_run(cmd, **kw):
    time.sleep(0.20)
    out_p.mkdir(parents=True, exist_ok=True)
    sub = out_p / "submission.csv"
    sub.write_text("molecule_id,smiles\\nm_0,CCO\\n", encoding="utf-8")
    ssha = ec.sha256_file(sub)
    (out_p / "local_cell_timings.json").write_text(json.dumps({"notebook": str(nb_p), "notebook_sha256": b["entry_sha256"], "total_seconds": 1.0, "cells": []}))
    (out_p / "local_eval_summary.json").write_text(json.dumps({"notebook": str(nb_p), "notebook_sha256": b["entry_sha256"], "cell_errors": [], "submission_csv_sha256": ssha, "layer_scores": [{"file": "/kaggle/working/submission.csv", "sha256": ssha}]}))
    return subprocess.CompletedProcess(cmd, 0, "", "")
with patch.object(ec.subprocess, "run", side_effect=_slow_run):
    try:
        res = ec.execute_candidate_bundle(
            nb_p, mode="confirm", output_dir=out_p, data_root=root_p, shared_input_root=shared_p,
            gpu_host="gpu16", gpu_idx=0, gpu_lock_dir=root_p / "locks", batch_id="batch-exec",
            candidate_id=cid, ledger_path=ledger_p, max_per_batch=2, verify_anchor_sha=False,
        )
        print("OK:" + res["reservation_id"])
    except RuntimeError as exc:
        print("REJECTED:" + str(exc))
"""
            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(p / "ruler"), str(shared), str(race_ledger), str(st2["nb"]), str(p / "out_c2"), "c2"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(p / "ruler"), str(shared), str(race_ledger), str(st3["nb"]), str(p / "out_c3"), "c3"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            out1, err1 = p1.communicate(timeout=15)
            out2, err2 = p2.communicate(timeout=15)
            self.assertEqual(p1.returncode, 0, err1)
            self.assertEqual(p2.returncode, 0, err2)
            outs = sorted([out1.strip(), out2.strip()])
            self.assertEqual(sum(o.startswith("OK:res-") for o in outs), 1, f"Expected exactly 1 OK, got {outs}")
            self.assertEqual(sum("Holdout confirm quota exceeded" in o for o in outs), 1, f"Expected exactly 1 REJECTED, got {outs}")

            # Pre-score execution failure releases reservation so failed run does not burn confirm quota
            fail_ledger = p / "fail_rel_ledger.json"
            with patch.object(ec.subprocess, "run", return_value=subprocess.CompletedProcess(["bash"], 99, "", "busy")):
                with self.assertRaisesRegex(RuntimeError, "exit=99"):
                    ec.execute_candidate_bundle(
                        st2["nb"], mode="confirm", output_dir=p / "out_fail_rel", data_root=p / "ruler", shared_input_root=shared,
                        gpu_host="gpu16", gpu_idx=0, gpu_lock_dir=p / "locks", batch_id="b-rel", ledger_path=fail_ledger, verify_anchor_sha=False,
                    )
            saved_rel = json.loads(fail_ledger.read_text(encoding="utf-8"))
            self.assertEqual(saved_rel["entries"][0]["status"], "failed_no_score")
            self.assertEqual(saved_rel["total_confirmations"], 0)

    def test_paired_bootstrap_stratified_stats_and_advisory_verdict(self):
        pm_c, pm_b = _make_pm(60)
        paired_same = ec.compute_paired_analysis(pm_c, pm_b, n_boot=1000)
        self.assertEqual(ec.judge_advisory(paired_same)["verdict"], "PASS")

        b_ranks = [1] * 60
        c_ranks = list(b_ranks)
        for idx in (0, 5, 10, 15):
            c_ranks[idx] = 2
        pm_bad, pm_ref = _make_pm(60, base_ranks=b_ranks, cand_ranks=c_ranks)
        paired_bad = ec.compute_paired_analysis(pm_bad, pm_ref, n_boot=2000)
        j_bad = ec.judge_advisory(paired_bad)
        self.assertEqual(j_bad["verdict"], "WARN")
        self.assertTrue(any("significant_mrr_regression" in r for r in j_bad["reasons"]))
        self.assertTrue(any("destructive_rank1_swaps" in r for r in j_bad["reasons"]))
        self.assertTrue(any("worst_fold_regression" in r for r in j_bad["reasons"]))
        self.assertTrue(any("major_source_group_regression" in r for r in j_bad["reasons"]))

    def test_mode_all_rejected_cli_default_ledger_help_and_p1_quick_2_rdkit_version_check(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rdir = p / "r"
            rdir.mkdir()
            with self.assertRaisesRegex(ValueError, "expected 'dev' or 'confirm'"):
                ec.run_confirmation(rdir, mode="all")
            with self.assertRaises(SystemExit) as cm, patch("sys.stderr", new_callable=io.StringIO):
                ec.main(["--run-dir", str(rdir), "--mode", "all"])
            self.assertEqual(cm.exception.code, 2)

            custom_root = p / "custom_ruler"
            explicit_ledger = p / "explicit_ledger.json"
            captured: list[dict] = []
            with patch.object(ec, "run_confirmation", side_effect=lambda *a, **kw: (captured.append(kw), {"plain_summary": "ok"})[1]), \
                 patch("sys.stdout", new_callable=io.StringIO):
                ec.main(["--run-dir", str(rdir), "--data-root", str(custom_root)])
                ec.main(["--run-dir", str(rdir), "--data-root", str(custom_root), "--ledger", str(explicit_ledger)])
            self.assertEqual(captured[0]["ledger_path"], custom_root / ec.DEFAULT_LEDGER_NAME)
            self.assertEqual(captured[1]["ledger_path"], explicit_ledger)

            buf = io.StringIO()
            with self.assertRaises(SystemExit) as cm, patch("sys.stdout", buf):
                ec.main(["--help"])
            self.assertEqual(cm.exception.code, 0)
            help_txt = " ".join(buf.getvalue().split())
            for dep in ("RDKit 2026.03.3", "NumPy", "pandas", "PyArrow", ".venv-enveda"):
                self.assertIn(dep, help_txt)

        # P1-quick-2: RDKit version mismatch MUST raise RuntimeError
        if _HAS_RDKIT and ec.DEFAULT_OFFICIAL_METRIC_DIR.is_dir():
            with patch.object(_rdkit, "__version__", "2024.09.1"):
                with self.assertRaisesRegex(RuntimeError, "RDKit version mismatch"):
                    ec._load_scoring_deps(ec.DEFAULT_OFFICIAL_METRIC_DIR)

    @unittest.skipUnless(_HAS_RDKIT and ec.DEFAULT_OFFICIAL_METRIC_DIR.is_dir(), "requires RDKit 2026.03.3 and official_metric.py")
    def test_real_rdkit_official_metric_stereo_tautomer_and_ruler_integrity(self):
        np_mod, pd_mod, om, rdkit_ver = ec._load_scoring_deps(ec.DEFAULT_OFFICIAL_METRIC_DIR)
        self.assertEqual(rdkit_ver, om.EXPECTED_RDKIT_VERSION)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            gt_df = pd_mod.DataFrame({
                "molecule_id": ["m_1", "m_2"],
                "normalized_smiles": ["C=C(C)C1CCC2CCC(=O)C=C2C1", "c1ccccc1"],
                "source_group": ["massbank_highres", "gnps_natural_and_bio"],
                "is_np": [True, False],
                "fold": [0, 1],
            })
            sub_ok = p / "sub_ok.csv"
            sub_ok.write_text("molecule_id,smiles\nm_1,C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1\nm_2,CCO;c1ccccc1\n", encoding="utf-8")
            pm, score = ec.score_submission_official(sub_ok, gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache={}, hc_cache={})
            self.assertAlmostEqual(score, 0.75, places=12)
            self.assertEqual((pm["m_1"]["rank"], pm["m_2"]["rank"]), (1, 2))

            sub_bad = p / "sub_bad.csv"
            sub_bad.write_text("molecule_id,smiles\nm_1,CCO\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Molecule ID mismatch"):
                ec.score_submission_official(sub_bad, gt_df, om=om, np_mod=np_mod, pd_mod=pd_mod, ik_cache={}, hc_cache={})

        if ec.DEFAULT_DATA_ROOT.is_dir():
            r_dev = ec.verify_ruler_integrity(ec.DEFAULT_DATA_ROOT, "dev", verify_anchor_sha=True)
            r_cf = ec.verify_ruler_integrity(ec.DEFAULT_DATA_ROOT, "confirm", verify_anchor_sha=True)
            self.assertEqual((r_dev["tier"], r_cf["tier"]), ("pilot60", "full240"))


if __name__ == "__main__":
    unittest.main()
