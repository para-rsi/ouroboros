import json
import tempfile
import unittest
import zipfile
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
