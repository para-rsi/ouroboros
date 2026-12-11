import json
import tempfile
import unittest
import zipfile
import os
from pathlib import Path
import subprocess
import sys

from rsi_ml.type_c_validator import validate_type_c_bundle


def _make_nb(cells):
    return {
        "cells": [
            {"cell_type": ctype, "metadata": {}, "source": src}
            for ctype, src in cells
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


class TypeCValidatorTests(unittest.TestCase):
    def test_valid_ipynb_with_ipython_magics_and_writefile_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            bdir.mkdir()
            nb = _make_nb([
                ("markdown", ["# NTL 0.724"]),
                ("code", ["%%writefile helper.py\n", "def f(x):\n", "    return x + 1\n"]),
                ("code", ["%%writefile config.txt\n", "not valid python :: $$\n"]),
                ("code", ["%time\n", "!ls -la\n", "import json\n", "x = 1 + 2\n"]),
            ])
            (bdir / "solve.ipynb").write_text(json.dumps(nb))
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/slug",
                "title": "slug",
                "code_file": "solve.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": ["jamesliebel/glm53-iq3xxs-segs-a-mirror"],
                "model_sources": ["qwen-lm/qwen-3/Transformers/8b/1"],
                "kernel_sources": ["estopadilla/ntl-glm-prefix-ab"],
            }))
            res = validate_type_c_bundle(bdir)
            self.assertTrue(res["valid"], res)
            self.assertEqual(res["delivery_valid"], 1)
            self.assertEqual(res["kernel_sources"], 1)

    def test_valid_zip_archive_bundle_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "bundle.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("notebook/kernel-metadata.json", json.dumps({
                    "id": "owner/s", "code_file": "run.py", "enable_internet": False
                }))
                zf.writestr("notebook/run.py", "print('ok')\n")
                zf.writestr("weights.bin", b"abc")
            res = validate_type_c_bundle(zpath)
            self.assertTrue(res["valid"], res)
            self.assertEqual(res["delivery_valid"], 1)
            self.assertEqual(res["custom_files"], 1)

    def test_rejects_enable_internet_true(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            bdir.mkdir()
            (bdir / "run.py").write_text("x = 1\n")
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "run.py", "enable_internet": True
            }))
            res = validate_type_c_bundle(bdir)
            self.assertFalse(res["valid"])
            self.assertEqual(res["delivery_valid"], 0)
            self.assertIn("enable_internet", res["error"])

    def test_rejects_python_syntax_error_and_forbidden_pattern(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bad_syntax"
            bdir.mkdir()
            (bdir / "run.py").write_text("def broken(:\n  pass\n")
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "run.py", "enable_internet": False
            }))
            res = validate_type_c_bundle(bdir)
            self.assertEqual(res["delivery_valid"], 0)
            self.assertIn("SyntaxError", res["error"])

            bdir2 = Path(tmp) / "bad_nist"
            bdir2.mkdir()
            (bdir2 / "run.py").write_text("WEIGHT = 'hengck23/embedding_model_state_dict.pt'\n")
            (bdir2 / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "run.py", "enable_internet": False
            }))
            res2 = validate_type_c_bundle(
                bdir2, forbid_patterns=[r"hengck23/embedding_model_state_dict", r"nist[_ ]?23"]
            )
            self.assertEqual(res2["delivery_valid"], 0)
            self.assertIn("forbidden", res2["error"].lower())

    def test_rejects_zero_byte_custom_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "empty_asset"
            bdir.mkdir()
            (bdir / "run.py").write_text("x = 1\n")
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "run.py", "enable_internet": False
            }))
            (bdir / "model.pt").write_bytes(b"")
            res = validate_type_c_bundle(bdir)
            self.assertEqual(res["delivery_valid"], 0)
            self.assertIn("empty", res["error"].lower())

    def test_require_sources_from_enforces_sota_upstream_inheritance_and_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "sota_startpoint"
            base.mkdir()
            (base / "sota.ipynb").write_text(json.dumps(_make_nb([("code", ["x = 1\n"])])))
            (base / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/sota", "code_file": "sota.ipynb", "enable_gpu": True, "enable_internet": False,
                "dataset_sources": ["ds/a", "ds/b"], "model_sources": ["m/1"], "kernel_sources": ["k/v80"],
            }))

            # Full SOTA-inheriting candidate passes
            good = Path(tmp) / "good"
            good.mkdir()
            (good / "sota_plus.ipynb").write_text(json.dumps(_make_nb([("code", ["x = 2\n"])])))
            (good / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/good", "code_file": "sota_plus.ipynb", "enable_gpu": True, "enable_internet": False,
                "dataset_sources": ["ds/a", "ds/b", "ds/extra"], "model_sources": ["m/1"], "kernel_sources": ["k/v80"],
            }))
            res_ok = validate_type_c_bundle(good, require_sources_from=base)
            self.assertEqual(res_ok["delivery_valid"], 1, res_ok)

            # Stripped CPU proxy dropping kernel_sources fails with clear reason
            proxy = Path(tmp) / "proxy"
            proxy.mkdir()
            (proxy / "inference.ipynb").write_text(json.dumps(_make_nb([("code", ["x = 1\n"])])))
            (proxy / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/proxy", "code_file": "inference.ipynb", "enable_gpu": False, "enable_internet": False,
                "dataset_sources": ["ds/a"], "model_sources": [], "kernel_sources": [],
            }))
            res_bad = validate_type_c_bundle(proxy, require_sources_from=base)
            self.assertEqual(res_bad["delivery_valid"], 0)
            self.assertIn("kernel_sources", res_bad["error"])
            self.assertIn("k/v80", res_bad["error"])

            # Candidate keeping sources but silently disabling GPU fails
            cpu_only = Path(tmp) / "cpu_only"
            cpu_only.mkdir()
            (cpu_only / "sota.ipynb").write_text(json.dumps(_make_nb([("code", ["x = 1\n"])])))
            (cpu_only / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/cpu", "code_file": "sota.ipynb", "enable_gpu": False, "enable_internet": False,
                "dataset_sources": ["ds/a", "ds/b"], "model_sources": ["m/1"], "kernel_sources": ["k/v80"],
            }))
            res_nogpu = validate_type_c_bundle(cpu_only, require_sources_from=base)
            self.assertEqual(res_nogpu["delivery_valid"], 0)
            self.assertIn("enable_gpu", res_nogpu["error"])


class FakeTypeCKaggleAPI:
    def __init__(self, output_filename="submission.parquet", score=0.731):
        self.output_filename = output_filename
        self.score = score
        self.dataset_created = []
        self.pushed_kernels = []
        self.submitted = []

    def get_config_value(self, key):
        return "testowner"

    def dataset_create_new(self, folder, **kwargs):
        self.dataset_created.append(folder)
        return {"error": None}

    def dataset_status(self, ref):
        return "ready"

    def kernels_push(self, folder, **kwargs):
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        self.pushed_kernels.append(meta)
        return {"versionNumber": 1, "error": None}

    def kernels_list(self, mine=True, search=None, page_size=20):
        return [
            {"ref": meta["id"], "isPrivate": bool(meta.get("is_private")), "currentVersionNumber": 1}
            for meta in self.pushed_kernels
            if not search or search in meta["id"]
        ]

    def kernels_status(self, ref):
        return {"status": "COMPLETE"}

    def kernels_output(self, ref, path, file_pattern=None, **kwargs):
        out = Path(path) / self.output_filename
        out.write_bytes(b"PAR1fake")

    def competition_submissions(self, comp, page_size=50):
        subs = []
        for idx, sub in enumerate(self.submitted, 1):
            subs.append({
                "ref": str(90000 + idx),
                "description": sub["message"],
                "status": "COMPLETE",
                "publicScore": str(self.score),
            })
        return subs

    def competition_submit_code(self, file_name, message, competition, kernel, kernel_version, quiet=True):
        self.submitted.append({
            "file_name": file_name,
            "message": message,
            "competition": competition,
            "kernel": kernel,
            "kernel_version": kernel_version,
        })
        return {"ref": str(90000 + len(self.submitted))}

    def competitions_list(self, search=None):
        return [{"ref": search, "maxDailySubmissions": 5, "isKernelsSubmissionsOnly": True, "submissionsDisabled": False}]


class MidPublisherTypeCTests(unittest.TestCase):
    def test_type_c_parquet_preserves_kernel_sources_and_skips_empty_dataset(self):
        from rsi_ml import mid_publisher
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            ws = run_dir / "inputs" / "startpoint"
            ws.mkdir(parents=True)
            (ws / "solve.py").write_text("print('hi')\n")
            (ws / "kernel-metadata.json").write_text(json.dumps({
                "id": "orig/ntl-0724",
                "code_file": "solve.py",
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": ["jamesliebel/glm53-iq3xxs-segs-a-mirror"],
                "model_sources": ["qwen-lm/qwen-3/Transformers/8b/1"],
                "kernel_sources": ["estopadilla/ntl-glm-prefix-ab", "lucasboesen/name-that-llm-glm4-9b-trunc25"],
            }))
            dir_req = run_dir / "control" / "mid-director-requests"
            dir_req.mkdir(parents=True)
            (dir_req / "t0-baseline.json").write_text(json.dumps({
                "task_id": "t0-baseline",
                "workspace": str(ws),
                "candidate": "t0-baseline",
                "submission_csv": "",
                "bundle_dir": str(ws),
            }))
            api = FakeTypeCKaggleAPI(output_filename="submission.parquet", score=0.724)
            settings = {
                "enabled": True,
                "competition": "name-that-llm",
                "mode": "fixed",
                "daily_limit": 5,
                "used_today": 0,
                "reserve_final": 1,
                "is_kernels_only": True,
                "submission_filename": "submission.parquet",
                "kaggle_owner": "testowner",
            }
            fb = None
            for _ in range(8):
                fb = mid_publisher.step_once(run_dir, settings, {"t0-baseline": str(ws)}, api=api)
                if fb["items"] and fb["items"][0]["phase"] in ("scored", "failed"):
                    break
            self.assertEqual(fb["items"][0]["phase"], "scored", fb)
            self.assertAlmostEqual(fb["items"][0]["public_score"], 0.724)
            self.assertEqual(len(api.dataset_created), 0)
            self.assertEqual(len(api.pushed_kernels), 1)
            self.assertEqual(
                api.pushed_kernels[0]["kernel_sources"],
                ["estopadilla/ntl-glm-prefix-ab", "lucasboesen/name-that-llm-glm4-9b-trunc25"],
            )
            self.assertEqual(api.submitted[0]["file_name"], "submission.parquet")

    def test_content_hash_dedup_blocks_duplicate_bundle_across_candidate_ids(self):
        from rsi_ml import mid_publisher
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            ws = run_dir / "tasks" / "t1" / "workspace"
            ws.mkdir(parents=True)
            (ws / "solve.py").write_text("print('same')\n")
            (ws / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "solve.py", "enable_internet": False
            }))
            dir_req = run_dir / "control" / "mid-director-requests"
            dir_req.mkdir(parents=True)
            (dir_req / "c1.json").write_text(json.dumps({
                "task_id": "t1", "workspace": str(ws), "candidate": "c1",
                "submission_csv": "", "bundle_dir": str(ws),
            }))
            api = FakeTypeCKaggleAPI(output_filename="submission.csv", score=0.515)
            settings = {
                "enabled": True,
                "competition": "enveda", "mode": "fixed", "daily_limit": 5,
                "used_today": 0, "reserve_final": 1, "is_kernels_only": True,
                "kaggle_owner": "testowner",
            }
            fb = None
            for _ in range(8):
                fb = mid_publisher.step_once(run_dir, settings, {"t1": str(ws)}, api=api)
                if fb["items"] and fb["items"][0]["phase"] in ("scored", "failed"):
                    break
            self.assertEqual(fb["items"][0]["phase"], "scored", fb)
            self.assertEqual(len(api.submitted), 1)
            (dir_req / "c2.json").write_text(json.dumps({
                "task_id": "t1", "workspace": str(ws), "candidate": "c2",
                "submission_csv": "", "bundle_dir": str(ws),
            }))
            fb = mid_publisher.step_once(run_dir, settings, {"t1": str(ws)}, api=api)
            c2 = next(x for x in fb["items"] if x["candidate"] == "c2")
            self.assertEqual(c2["phase"], "deduped_existing", c2)
            self.assertAlmostEqual(c2["public_score"], 0.515)
            self.assertEqual(len(api.submitted), 1)
            self.assertEqual(fb["used_mid"], 1)

    def test_candidate_evaluation_skips_external_ro_symlink_and_blocks_forbidden_symlink(self):
        import os, sys
        from rsi_ml.candidate_evaluation import evaluate as eval_candidate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ro_data = root / "ro_models"
            ro_data.mkdir()
            (ro_data / "big.bin").write_bytes(b"X" * 1024)
            truth = root / "host-private-truth"
            truth.mkdir()
            (truth / "ans.csv").write_text("id,y\n1,1\n")

            ws = root / "ws"
            ws.mkdir()
            dev_pred = ws / "dev.csv"
            dev_pred.write_text("id,y\n1,1\n")
            bdir = ws / "bundle"
            bdir.mkdir()
            (bdir / "run.py").write_text("print('ok')\n")
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "run.py", "enable_internet": False
            }))
            os.symlink(ro_data, bdir / "models")

            scorer = root / "score.py"
            scorer.write_text(
                "import json, sys; from pathlib import Path\n"
                "Path(sys.argv[4]).write_text(json.dumps({'valid': True, 'dev_score': 0.5}))\n"
            )
            rsi_host = Path(__file__).resolve().parents[1] / "rsi-host"
            ev = eval_candidate({
                "candidate": str(dev_pred),
                "delivery_candidate": str(bdir),
                "workspace": str(ws),
                "evidence": str(root / "ev1"),
                "deadline_epoch": 9999999999.0,
                "allow_readonly_symlinks": True,
                "forbidden_symlink_roots": [str(truth)],
                "evaluation": {"metric": "dev_score", "mode": "max", "command": [
                    sys.executable, str(scorer), "--candidate", "{candidate}", "--output", "{output}"
                ]},
                "delivery_validation": {"metric": "delivery_valid", "mode": "max", "command": [
                    sys.executable, "-B", str(rsi_host), "validate-type-c", "--candidate", "{candidate}", "--output", "{output}"
                ]},
            })
            self.assertTrue(ev["delivery"]["valid"], ev["delivery"])
            with zipfile.ZipFile(ev["delivery"]["candidate"]) as zf:
                self.assertNotIn("models/big.bin", zf.namelist())

            os.symlink(truth / "ans.csv", bdir / "leak.csv")
            ev2 = eval_candidate({
                "candidate": str(dev_pred),
                "delivery_candidate": str(bdir),
                "workspace": str(ws),
                "evidence": str(root / "ev2"),
                "deadline_epoch": 9999999999.0,
                "allow_readonly_symlinks": True,
                "forbidden_symlink_roots": [str(truth)],
                "evaluation": {"metric": "dev_score", "mode": "max", "command": [
                    sys.executable, str(scorer), "--candidate", "{candidate}", "--output", "{output}"
                ]},
                "delivery_validation": {"metric": "delivery_valid", "mode": "max", "command": [
                    sys.executable, "-B", str(rsi_host), "validate-type-c", "--candidate", "{candidate}", "--output", "{output}"
                ]},
            })
            self.assertFalse(ev2["delivery"]["valid"])
            self.assertIn("forbidden", ev2["delivery"]["reason"].lower())

            # M1: broken symlink inside delivery dir must fail
            (bdir / "leak.csv").unlink()
            os.symlink(root / "does_not_exist.bin", bdir / "broken.bin")
            ev3 = eval_candidate({
                "candidate": str(dev_pred),
                "delivery_candidate": str(bdir),
                "workspace": str(ws),
                "evidence": str(root / "ev3"),
                "deadline_epoch": 9999999999.0,
                "allow_readonly_symlinks": True,
                "forbidden_symlink_roots": [str(truth)],
                "evaluation": {"metric": "dev_score", "mode": "max", "command": [
                    sys.executable, str(scorer), "--candidate", "{candidate}", "--output", "{output}"
                ]},
                "delivery_validation": {"metric": "delivery_valid", "mode": "max", "command": [
                    sys.executable, "-B", str(rsi_host), "validate-type-c", "--candidate", "{candidate}", "--output", "{output}"
                ]},
            })
            self.assertFalse(ev3["delivery"]["valid"])
            self.assertIn("broken", ev3["delivery"]["reason"].lower())

    def test_review_regressions_i1_i2_i3_i4_c4(self):
        import os
        from rsi_ml import mid_publisher
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # I4: trailing ? in comment, zero-byte __init__.py, >4MB notebook, and .agent-home excluded (C4)
            bdir = root / "bundle_i4"
            (bdir / "pkg").mkdir(parents=True)
            (bdir / "pkg" / "__init__.py").write_bytes(b"")
            (bdir / ".agent-home").mkdir()
            (bdir / ".agent-home" / "transcript.txt").write_text("nist23 hengck23/embedding_model_state_dict")
            (bdir / ".agent-home" / "empty.log").write_bytes(b"")
            nb = _make_nb([
                ("code", ["if True:  # worth trying?\n", "    x = 1\n", "len?\n"]),
                ("markdown", ["A" * (5 * 1024 * 1024)]),
            ])
            (bdir / "big.ipynb").write_text(json.dumps(nb))
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "big.ipynb", "enable_internet": False
            }))
            res = validate_type_c_bundle(bdir, forbid_patterns=[r"nist23"])
            self.assertTrue(res["valid"], res)

            # I1 (no MID_FEEDBACK.json in inputs/startpoint), I2 (in-flight dedup_wait backfill), I3 (max 1 in-flight), C4 (artifacts + nested symlink skipped)
            run_dir = root / "run"
            sp = run_dir / "inputs" / "startpoint"
            (sp / "artifacts" / "cache").mkdir(parents=True)
            (sp / "artifacts" / "cache" / "junk.bin").write_bytes(b"junk")
            ext_models = root / "ext_models"
            ext_models.mkdir()
            (ext_models / "huge.bin").write_bytes(b"huge")
            (sp / "sub").mkdir()
            os.symlink(ext_models, sp / "sub" / "models")
            (sp / "solve.py").write_text("print('sota')\n")
            (sp / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/sota", "code_file": "solve.py", "enable_internet": False
            }))
            ws2 = run_dir / "tasks" / "t2" / "workspace"
            ws2.mkdir(parents=True)
            (ws2 / "solve.py").write_text("print('different')\n")
            (ws2 / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/t2", "code_file": "solve.py", "enable_internet": False
            }))
            dir_req = run_dir / "control" / "mid-director-requests"
            dir_req.mkdir(parents=True)
            (dir_req / "t0-baseline.json").write_text(json.dumps({
                "task_id": "t0-baseline", "workspace": str(sp), "candidate": "t0-baseline",
                "submission_csv": "", "bundle_dir": str(sp),
            }))
            (dir_req / "t2-cand.json").write_text(json.dumps({
                "task_id": "t2", "workspace": str(ws2), "candidate": "t2-cand",
                "candidate_record_id": "t2:1", "submission_csv": "", "bundle_dir": str(ws2),
            }))
            # Also queue a duplicate of t0-baseline while t0-baseline is still in-flight!
            ws_dup = run_dir / "tasks" / "t3" / "workspace"
            ws_dup.mkdir(parents=True)
            (ws_dup / "solve.py").write_text("print('sota')\n")
            (ws_dup / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/sota", "code_file": "solve.py", "enable_internet": False
            }))
            (dir_req / "t3-dup.json").write_text(json.dumps({
                "task_id": "t3", "workspace": str(ws_dup), "candidate": "t3-dup",
                "submission_csv": "", "bundle_dir": str(ws_dup),
            }))

            api = FakeTypeCKaggleAPI(output_filename="submission.csv", score=0.520)
            settings = {
                "enabled": True, "competition": "enveda", "mode": "fixed",
                "daily_limit": 5, "used_today": 0, "reserve_final": 1, "max_mid": 3,
                "is_kernels_only": True, "kaggle_owner": "testowner",
            }
            # Step 1: only 1 item may leave 'queued' (I3: max_in_flight=1)
            fb1 = mid_publisher.step_once(run_dir, settings, {"t0-baseline": str(sp), "t2": str(ws2), "t3": str(ws_dup)}, api=api)
            active_now = [x for x in fb1["items"] if x["phase"] not in ("queued", "scored", "failed", "rejected_quota", "deduped_existing", "dedup_wait")]
            self.assertEqual(len(active_now), 1, fb1)
            # I1: inputs/startpoint must NEVER be polluted with MID_FEEDBACK.json
            self.assertFalse((sp / "MID_FEEDBACK.json").exists())

            # Advance until all reach terminal
            fb = fb1
            for _ in range(15):
                fb = mid_publisher.step_once(run_dir, settings, {"t0-baseline": str(sp), "t2": str(ws2), "t3": str(ws_dup)}, api=api)
                if all(x["phase"] in ("scored", "deduped_existing", "failed") for x in fb["items"]):
                    break
            by_cand = {x["candidate"]: x for x in fb["items"]}
            self.assertEqual(by_cand["t0-baseline"]["phase"], "scored", fb)
            self.assertEqual(by_cand["t2-cand"]["phase"], "scored", fb)
            self.assertEqual(by_cand["t2-cand"]["candidate_record_id"], "t2:1")
            # I2: duplicate of t0-baseline got deduped with backfilled public_score!
            self.assertEqual(by_cand["t3-dup"]["phase"], "deduped_existing", by_cand["t3-dup"])
            self.assertAlmostEqual(by_cand["t3-dup"]["public_score"], 0.520)
            self.assertEqual(len(api.submitted), 2)
            # C4: artifacts/ & nested external symlink were NOT uploaded as dataset!
            self.assertEqual(len(api.dataset_created), 0)
            self.assertFalse((sp / "MID_FEEDBACK.json").exists())

    def test_companion_csv_forbid_patterns_and_future_import_and_nested_code_file(self):
        from rsi_ml.mid_delivery import _stage_dataset_and_kernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Companion CSV triggers forbid_patterns; binary file with NUL bytes is skipped.
            bdir = root / "bundle_csv"
            bdir.mkdir()
            (bdir / "infer.py").write_text("print('clean')\n", encoding="utf-8")
            (bdir / "meta.csv").write_text("id,src\n1,NIST23_library\n", encoding="utf-8")
            (bdir / "weights.csv").write_bytes(b"\x00\x01NIST23\x00binary")
            (bdir / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "infer.py", "enable_internet": False,
            }))
            bad = validate_type_c_bundle(bdir, forbid_patterns=[r"NIST23"])
            self.assertFalse(bad["valid"])
            self.assertIn("meta.csv", bad["error"])
            (bdir / "meta.csv").write_text("id,src\n1,MASSBANK\n", encoding="utf-8")
            good = validate_type_c_bundle(bdir, forbid_patterns=[r"NIST23"])
            self.assertTrue(good["valid"], good)

            # 2. Script with docstring + from __future__ import annotations + nested code_file stages cleanly.
            bdir2 = root / "bundle_future"
            (bdir2 / "sub").mkdir(parents=True)
            (bdir2 / "sub" / "infer.py").write_text(
                '"""Module doc."""\nfrom __future__ import annotations\n\nx: int | None = 1\nprint(x)\n',
                encoding="utf-8",
            )
            (bdir2 / "helper.txt").write_text("asset\n", encoding="utf-8")
            (bdir2 / "kernel-metadata.json").write_text(json.dumps({
                "id": "o/s", "code_file": "sub/infer.py", "enable_internet": False,
            }))
            upload, kernel, ds_ref, k_ref = _stage_dataset_and_kernel(
                {"key": "k1", "bundle_dir": str(bdir2)},
                {"competition": "demo", "prefix": "gen2"},
                root / "run_stage",
                "owner",
            )
            self.assertIsNotNone(upload)
            staged_code = (kernel / "sub" / "infer.py").read_text(encoding="utf-8")
            self.assertLess(staged_code.index("from __future__ import annotations"), staged_code.index("_mid_mounts"))
            compile(staged_code, str(kernel / "sub" / "infer.py"), "exec")

    def test_gen2_companion_rejects_directories_omitted_from_kaggle_zip(self):
        from rsi_ml.mid_delivery import _stage_dataset_and_kernel

        for asset_dir, rejected in ((".cache", True), ("models/.cache", True),
                                    ("models/.huggingface", True), ("models/nested/.cache", False),
                                    ("models", False)):
            with self.subTest(asset_dir=asset_dir), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                bundle = root / "candidate"
                asset = bundle / asset_dir / ".weights"
                asset.parent.mkdir(parents=True)
                asset.write_bytes(b"weights")
                (bundle / "infer.py").write_text("print('ok')\n")
                (bundle / "kernel-metadata.json").write_text(json.dumps({
                    "id": "owner/infer", "code_file": "infer.py", "enable_internet": False,
                }))
                item = {"key": "test", "bundle_dir": str(bundle)}
                settings = {"competition": "test", "companion_staged_smoke": True}
                if rejected:
                    with self.assertRaisesRegex(ValueError, "companion directory omitted by Kaggle upload"):
                        _stage_dataset_and_kernel(item, settings, root / "stage", "owner")
                else:
                    upload, *_ = _stage_dataset_and_kernel(item, settings, root / "stage", "owner")
                    self.assertTrue((upload / asset.relative_to(bundle)).is_file())

    def test_gen2_companion_mount_uses_the_same_source_for_smoke_and_kernel(self):
        from rsi_ml.mid_delivery import _stage_dataset_and_kernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            (bundle / "models").mkdir(parents=True)
            (bundle / "models/payload.bin").write_bytes(b"weights")
            (bundle / "infer.py").write_text(
                "from __future__ import annotations\n"
                "from pathlib import Path\nimport os\n"
                "asset = Path(os.environ['RSI_MID_ASSET_ROOT']) / 'models/payload.bin'\n"
                "assert Path('models/payload.bin').samefile(asset)\n"
                "assert asset.read_bytes() == b'weights'\n",
                encoding="utf-8",
            )
            (bundle / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/source", "code_file": "infer.py", "enable_internet": False,
            }))
            upload, kernel, _, _ = _stage_dataset_and_kernel(
                {"key": "candidate", "bundle_dir": str(bundle)},
                {"competition": "demo", "companion_staged_smoke": True}, root / "stage", "owner",
            )
            setup = (upload.parent / "mount_assets.py").read_text()
            self.assertIn(setup, (kernel / "infer.py").read_text())
            work = root / "work"
            work.mkdir()
            env = {**os.environ, "RSI_MID_ASSET_ROOT": str(upload)}
            subprocess.run([sys.executable, "-I", "-B", str(kernel / "infer.py")], cwd=work, env=env, check=True)
            self.assertTrue((work / "models").is_symlink())

    def test_gen2_companion_quota_counts_bundle_payload_and_verified_original(self):
        from rsi_ml.mid_delivery import _stage_dataset_and_kernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, original = root / "bundle", root / "original"
            bundle.mkdir()
            original.mkdir()
            (bundle / "infer.py").write_text("print('ok')\n")
            (bundle / "artifact.bin").write_bytes(b"derived")
            (bundle / "kernel-metadata.json").write_text(json.dumps({
                "id": "owner/infer", "code_file": "infer.py", "enable_internet": False,
            }))
            (original / "NOTICE").write_bytes(b"credit")
            settings = {
                "competition": "demo", "companion_staged_smoke": True,
                "verified_originals": {"asset-slot": str(original)}, "max_companion_bytes": 13,
            }
            item = {"key": "candidate", "bundle_dir": str(bundle)}
            upload, *_ = _stage_dataset_and_kernel(item, settings, root / "stage", "owner")
            self.assertEqual((upload / "asset-slot/NOTICE").read_bytes(), b"credit")
            with self.assertRaisesRegex(ValueError, "companion payload exceeds byte limit"):
                _stage_dataset_and_kernel(item, {**settings, "max_companion_bytes": 12}, root / "stage", "owner")


if __name__ == "__main__":
    unittest.main()
