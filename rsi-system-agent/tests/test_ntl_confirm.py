"""Unit tests for advisory-only Name That LLM stability & confirmation module."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1] / "integrations" / "kaggle-auto"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from host_tools import ntl_confirm as nc  # noqa: E402

try:
    import numpy as _np  # noqa: F401
    import pandas as _pd  # noqa: F401
    import sklearn as _sk  # noqa: F401
    _HAS_ML = True
except ImportError:
    _HAS_ML = False


def _make_nb(cells: list[str]) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "source": [c]} for c in cells],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


def _mock_metrics(full: float, sp: list[float], k1: list[float], mx: list[float], *,
                  uniq: float = 12.5, f_sp: dict[str, float] | None = None, risks: list[str] | None = None) -> dict:
    seeds = [str(s) for s in nc.SEED_POOL[:len(sp)]]
    return {
        "full_k18": full,
        "full_by_fold": {"4": full},
        "mean_uniq_pred_per_prompt_k18": uniq,
        "sparse_k1_4_by_seed": dict(zip(seeds, sp)),
        "singleton_k1_by_seed": dict(zip(seeds, k1)),
        "mixed_753053_by_seed": dict(zip(seeds, mx)),
        "sparse_by_fold_mean": f_sp or {"4": sum(sp) / len(sp)},
        "static_risks": list(risks or []),
        "source_counts": {"dataset_sources": 0, "kernel_sources": 0, "model_sources": 0},
        "params": {},
    }


def _make_synthetic_ml_bundle_and_ds(td: Path, *, legacy_mix: bool = False, sibling_w: float = 0.55,
                                     bad_legacy_features: bool = False):
    """Build a small self-contained 18-class 5-fold synthetic dataset and executable .py bundle."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(123)
    labels = [
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
        "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
        "gpt-6-astra", "kimi-k3", "qwen3.8-max",
    ]
    l2i = {l: i for i, l in enumerate(labels)}
    rows = []
    fold_arr = []
    idx_counter = 0
    # 2 prompts per fold -> 10 prompts total, 18 rows per prompt -> 180 rows
    for f in range(5):
        for p_i in range(2):
            pid = f"p{f:02d}{p_i}"
            for c_i, lab in enumerate(labels):
                rows.append({"id": f"id_{idx_counter}", "prompt_id": pid, "model": lab, "text": f"sample text {lab} {p_i} {c_i}"})
                fold_arr.append(f)
                idx_counter += 1
    train = pd.DataFrame(rows)
    ids = train["id"].tolist()
    y = train["model"].map(l2i).to_numpy(np.int64)
    fold_arr_np = np.asarray(fold_arr, dtype=np.int64)

    # Reader log-probs with mild signal toward true class
    readers = {}
    for rn in ("q14v5", "q8v5", "ll8v5"):
        logits = rng.normal(0.0, 0.7, size=(len(ids), 18))
        logits[np.arange(len(ids)), y] += 1.6
        logits -= logits.max(1, keepdims=True)
        readers[rn] = logits - np.log(np.exp(logits).sum(1, keepdims=True))

    pb_dir = td / "pb"
    pb_dir.mkdir(exist_ok=True)
    # 2 simple features per side + 1 diff feature
    f_vals = rng.normal(0.0, 1.0, size=(len(ids), 2))
    g_vals = rng.normal(0.0, 1.0, size=(len(ids), 2))
    f_vals[y == l2i["glm-5.3-flash"], 0] += 1.5
    g_vals[y == l2i["glm-5.3"], 0] += 1.5
    pb_f = pd.DataFrame(f_vals, index=ids, columns=["lp_mean", "ent_mean"])
    pb_g = pd.DataFrame(g_vals, index=ids, columns=["lp_mean", "ent_mean"])
    pd.DataFrame({"p0": rng.normal(size=len(ids))}, index=ids).to_parquet(pb_dir / "paired_token_features.parquet")

    ds = {
        "train": train,
        "labels": labels,
        "l2i": l2i,
        "y": y,
        "ids": ids,
        "texts": train["text"].tolist(),
        "fold_arr": fold_arr_np,
        "readers": readers,
        "pb_dir": pb_dir,
        "pb_flash": pb_f,
        "pb_glm53": pb_g,
    }

    bdir = td / f"bundle_{legacy_mix}_{sibling_w}_{bad_legacy_features}"
    bdir.mkdir(exist_ok=True)
    legacy_line = "\n    legacy = member_logp(model, feats, sel_ids)[:, [model['classes'].index(c) for c in labels]]\n    ll = np.logaddexp(np.log(0.75) + ll, np.log(0.25) + legacy)\n" if legacy_mix else ""
    (bdir / "v1_stage.py").write_text(
        """import numpy as np
import pandas as pd
from scipy.special import log_softmax

def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())

def build_54_matrix(feats, ids, features_54, diff_features):
    blocks = [feats[t].add_prefix(f"{t}:") for t in ("flash", "glm53")]
    F = pd.concat(blocks, axis=1).reindex(ids)
    for c in diff_features:
        F[f"d:{c}"] = F[f"flash:{c}"] - F[f"glm53:{c}"]
    return F[features_54].to_numpy(np.float64)

def member_logp(model, feats, ids):
    X = build_54_matrix(feats, ids, model["features"], model["diff_features"])
    z = ((X - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"]).T + np.asarray(model["intercept"])
    return log_softmax(z, 1)

def fit_and_predict_pb115(pb115_dir, train_csv, feats_te, sel_ids, flash_npz, glm53_npz, labels):
    import v1_token_features
    _ = v1_token_features.extract_paired_score_features(flash_npz, glm53_npz)
    n = len(sel_ids)
    # Deterministic signal that differentiates siblings inside claude-/gpt-/gemini-
    vals = feats_te["flash"]["lp_mean"].to_numpy(np.float64)
    z = np.zeros((n, len(labels)), dtype=np.float64)
    for j in range(len(labels)):
        z[:, j] = ((j % 5) - 2.0) * 0.4 * vals
    ll18 = log_softmax(z, 1)
    return ll18, ll18 * 0.5

def compute_hybrid_delta(zl, ll_18, labels, W, h_ref, hybrid_alpha=0.20, marg_w=1.2, marg_href=0.90, ll_m3_override=None):
    assert np.isfinite(h_ref) and 0.0 < h_ref < 5.0, f"unexpected h_ref={h_ref}"
    d = (1.0 - hybrid_alpha) * W * ll_18 + hybrid_alpha * marg_w * (ll_m3_override if ll_m3_override is not None else ll_18)
    return d, {"tp18": 1.0, "w18": W, "tp3": 1.0, "w3": marg_w, "hybrid_alpha": hybrid_alpha}

def _dummy_main(model, feats, sel_ids, labels, ll):
""" + (legacy_line or "    pass\n"),
        encoding="utf-8",
    )
    (bdir / "pngy_residual.py").write_text(
        """import numpy as np
class Residual:
    def __init__(self, labels):
        self.labels = labels
    def fit(self, texts, y):
        return self
    def predict_log_probability(self, zl, texts):
        return zl.copy()
""",
        encoding="utf-8",
    )
    feats_list = ["flash:missing_col"] if bad_legacy_features else ["flash:lp_mean", "flash:ent_mean", "glm53:lp_mean", "glm53:ent_mean", "d:lp_mean"]
    ll_model = {
        "format": "ntl-v1-ll-model-1",
        "features": feats_list,
        "diff_features": ["lp_mean"],
        # Poisoned embedded weights/entropy_ref to prove they are NEVER used!
        "mean": [float("nan")] * len(feats_list),
        "scale": [0.0] * len(feats_list),
        "coef": [[9999.0] * len(feats_list) for _ in range(18)],
        "intercept": [9999.0] * 18,
        "classes": labels,
        "C": 0.1,
        "W": 1.5,
        "entropy_ref": 99999.0,
        "train_rows": 2699,
    }
    (bdir / "ll_model.json").write_text(json.dumps(ll_model), encoding="utf-8")
    (bdir / "run_bundle.py").write_text(
        f"""cmd = ["--hybrid-alpha", "0.50", "--max-cover", "0.40", "--sinkhorn", "0.30", "--sinkhorn_target_mix", "0.35"]
def stage3(adjusted, refined_lp, delta, labels, group, top, family, win, other):
    for prefix in ('claude-', 'gpt-', 'gemini-'):
        within = delta[:, group]
        adjusted[:, group] += {sibling_w} * np.clip(within - within.mean(axis=1, keepdims=True), -3.0, 3.0)
    keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.8)
""",
        encoding="utf-8",
    )
    return nc.resolve_candidate_bundle(bdir / "run_bundle.py"), ds


class TestNtlConfirm(unittest.TestCase):
    def test_zero_submit_and_zero_network_imports(self):
        src_path = Path(nc.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"kaggle", "kagglesdk", "requests", "urllib", "http", "socket", "subprocess"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set(), f"Forbidden network/submit imports found: {imported & forbidden}")

    def test_frozen_kaushik_fold_table_integrity(self):
        self.assertEqual(len(nc.KAUSHIK_L24_FOLD_PROMPTS), 5)
        self.assertEqual([len(f) for f in nc.KAUSHIK_L24_FOLD_PROMPTS], [30, 30, 30, 30, 30])
        self.assertEqual(len(nc.KAUSHIK_L24_PROMPT_FOLDS), 150)
        self.assertEqual(set(nc.KAUSHIK_L24_PROMPT_FOLDS.values()), {0, 1, 2, 3, 4})

    def test_rejects_cached_prediction_files_and_hashes_bundles(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for ext in (".csv", ".parquet", ".npz", ".npy", ".json"):
                f = p / f"pred{ext}"
                f.write_text("id,model\n1,gpt-5.5\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Refusing cached prediction"):
                    nc.resolve_candidate_bundle(f)

            bdir = p / "cand_bundle"
            bdir.mkdir()
            nb = bdir / "solution.ipynb"
            nb.write_text(_make_nb(["print('hello')"]), encoding="utf-8")
            (bdir / "kernel-metadata.json").write_text(
                json.dumps({"code_file": "solution.ipynb", "enable_internet": False}), encoding="utf-8"
            )
            info = nc.resolve_candidate_bundle(bdir)
            self.assertEqual(info["entry"], nb)
            self.assertEqual(len(info["entry_sha256"]), 64)
            self.assertEqual(len(info["bundle_sha256"]), 64)
            self.assertEqual(info["entry_sha256"], nc.sha256_file(nb))

    def test_inspect_bundle_source_quotes_stage3_siblings_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1. Double-quoted CLI flags, Stage 3 sibling odds 0.0, ramp, risks
            nb = p / "cand.ipynb"
            nb.write_text(_make_nb([
                'MODELS = [{"name": "q14v5", "w": 4.0}, {"name": "q8v5", "w": 1.5}, {"name": "ll8v5", "w": 0.5}]',
                'cmd = ["--hybrid-alpha", "0.50", "--max-cover=0.40", "--sinkhorn", "0.30", "--sinkhorn_target_mix", "0.35"]',
                '%%writefile v1_stage.py\npriority = mass * closeness\norder = np.argsort(-priority)\nramp = np.clip((fraction - 0.30) / 0.10, 0.0, 1.0)\ndelta += 0.12 * ramp[:, None] * evidence_delta\n',
                '%%writefile sibling_gate.py\ndef exclusion_readout(*a): pass\n',
                'cfg = \'{"format": "ntl-v1-ll-model-1", "W": 1.5, "entropy_ref": 1.0}\'',
                'adjusted[:, group] += 0.0 * np.clip(within - within.mean(axis=1, keepdims=True), -2.5, 2.5)\nkeep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.6)\n',
            ]), encoding="utf-8")
            (p / "kernel-metadata.json").write_text(json.dumps({"enable_internet": True}), encoding="utf-8")
            bundle = nc.resolve_candidate_bundle(p)
            wd = p / "wd"
            wd.mkdir()
            info = nc.inspect_bundle_source(bundle, wd)
            self.assertEqual(info["reader_weights"], {"q14v5": 4.0, "q8v5": 1.5, "ll8v5": 0.5})
            self.assertEqual(info["hybrid_alpha"], 0.50)
            self.assertEqual(info["max_cover"], 0.40)
            self.assertEqual(info["ramp_scale"], 0.12)
            self.assertEqual(info["sibling_odds_weight"], 0.0)
            self.assertEqual(info["sibling_odds_clip"], 2.5)
            self.assertEqual(info["sibling_margin_thr"], 0.6)
            self.assertTrue(info["has_closeness"])
            self.assertTrue(info["has_ramp"])
            self.assertTrue(info["has_exclusion"])
            self.assertIn("internet_enabled_in_metadata", info["static_risks"])
            self.assertIn("transductive_mutual_exclusion_graph", info["static_risks"])

            # 2. Unparseable recognized flag MUST fail closed (never silently fall back to 0.20)
            nb_bad_flag = p / "bad_flag.ipynb"
            nb_bad_flag.write_text(_make_nb(['cmd = ["--hybrid-alpha", get_dynamic_alpha()]']), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot statically parse value for recognized CLI flag '--hybrid-alpha'"):
                nc.inspect_bundle_source(nc.resolve_candidate_bundle(nb_bad_flag), wd)

            # 3. Custom modified v1_token_features.py MUST fail closed (never silently overwritten)
            nb_bad_tf = p / "bad_tf.ipynb"
            nb_bad_tf.write_text(_make_nb(['%%writefile v1_token_features.py\ndef extract_paired_score_features(a, b): return "custom"\n']), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported custom modification to v1_token_features.py"):
                nc.inspect_bundle_source(nc.resolve_candidate_bundle(nb_bad_tf), wd)

            # 4. Unsupported Stage-2 priority formula MUST fail closed
            nb_bad_prio = p / "bad_prio.ipynb"
            nb_bad_prio.write_text(_make_nb(['%%writefile v1_stage.py\npriority = mass + 2 * entropy\norder = np.argsort(-priority)\n']), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported custom Stage-2 priority formula"):
                nc.inspect_bundle_source(nc.resolve_candidate_bundle(nb_bad_prio), wd)

            # 5. Unsupported Stage-3 sibling odds expression MUST fail closed
            nb_bad_s3 = p / "bad_s3.ipynb"
            nb_bad_s3.write_text(_make_nb(['adjusted[:, group] += custom_fn(within)\n']), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported Stage-3 sibling odds expression"):
                nc.inspect_bundle_source(nc.resolve_candidate_bundle(nb_bad_s3), wd)

            # 6. Plain .py entry auto-loads sibling .py modules and sibling ll_model.json
            py_dir = p / "py_bundle"
            py_dir.mkdir()
            (py_dir / "v1_stage.py").write_text("order = np.argsort(-mass)\n", encoding="utf-8")
            (py_dir / "pngy_residual.py").write_text("class Residual: pass\n", encoding="utf-8")
            (py_dir / "ll_model.json").write_text(json.dumps({"format": "ntl-v1-ll-model-1", "W": 1.5, "entropy_ref": 0.6}), encoding="utf-8")
            (py_dir / "main_run.py").write_text('cmd = ["--hybrid-alpha", "0.45"]\n', encoding="utf-8")
            wd2 = p / "wd2"
            wd2.mkdir()
            info_py = nc.inspect_bundle_source(nc.resolve_candidate_bundle(py_dir / "main_run.py"), wd2)
            self.assertIn("v1_stage.py", info_py["mods"])
            self.assertIn("pngy_residual.py", info_py["mods"])
            self.assertTrue((wd2 / "v1_stage.py").is_file())
            self.assertTrue((wd2 / "pngy_residual.py").is_file())
            self.assertEqual(info_py["hybrid_alpha"], 0.45)
            self.assertIsNotNone(info_py["ll_model"])

    def test_mode_all_rejected_in_api_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            nb = p / "cand.ipynb"
            nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 'dev' or 'confirm'"):
                nc.run_confirmation(nb, mode="all", anchor_path=nb, verify_anchor_sha=False)
            with self.assertRaises(SystemExit) as cm:
                with patch("sys.stderr", new_callable=io.StringIO):
                    nc.main(["--candidate", str(nb), "--mode", "all"])
            self.assertEqual(cm.exception.code, 2)

    def test_cli_default_ledger_follows_data_root_and_help_documents_ml_env(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            nb = p / "cand.ipynb"
            nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            custom_root = p / "custom_data"
            explicit_ledger = p / "explicit_ledger.json"

            captured: list[dict] = []

            def _fake_run(*args, **kwargs):
                captured.append(kwargs)
                return {"plain_summary": "ok"}

            with patch.object(nc, "run_confirmation", side_effect=_fake_run), patch("sys.stdout", new_callable=io.StringIO):
                nc.main(["--candidate", str(nb), "--data-root", str(custom_root)])
                nc.main(["--candidate", str(nb), "--data-root", str(custom_root), "--ledger", str(explicit_ledger)])

            self.assertEqual(captured[0]["ledger_path"], custom_root / nc.DEFAULT_LEDGER_PATH.name)
            self.assertEqual(captured[1]["ledger_path"], explicit_ledger)

            # P1-quick-3: docstring & CLI --help document CPU ML env dependencies
            self.assertIn("LightGBM", nc.__doc__ or "")
            buf = io.StringIO()
            with self.assertRaises(SystemExit) as cm, patch("sys.stdout", buf):
                nc.main(["--help"])
            self.assertEqual(cm.exception.code, 0)
            help_txt = " ".join(buf.getvalue().split())
            for dep in ("NumPy", "pandas", "SciPy", "scikit-learn", "PyArrow", "LightGBM"):
                self.assertIn(dep, help_txt)

    def test_seed_expansion_triggers_on_large_delta_or_sign_disagreement(self):
        anc = _mock_metrics(0.690, [0.690, 0.691, 0.689], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                            f_sp={"0": 0.690, "1": 0.690})
        c_small = _mock_metrics(0.692, [0.692, 0.693, 0.691], [0.688, 0.688, 0.688], [0.692, 0.692, 0.692],
                                f_sp={"0": 0.692, "1": 0.692})
        exp, reasons = nc.should_expand_seeds(c_small, anc)
        self.assertFalse(exp)
        self.assertEqual(reasons, [])

        c_big = _mock_metrics(0.790, [0.692, 0.693, 0.691], [0.688, 0.688, 0.688], [0.692, 0.692, 0.692],
                              f_sp={"0": 0.692, "1": 0.692})
        exp, reasons = nc.should_expand_seeds(c_big, anc)
        self.assertTrue(exp)
        self.assertTrue(any("full_k18" in r for r in reasons))

        c_flip = _mock_metrics(0.691, [0.692, 0.689, 0.690], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                               f_sp={"0": 0.691, "1": 0.691})
        exp, reasons = nc.should_expand_seeds(c_flip, anc)
        self.assertTrue(exp)
        self.assertTrue(any("seed_sign_disagreement" in r for r in reasons))

        c_fold = _mock_metrics(0.691, [0.691, 0.692, 0.690], [0.687, 0.687, 0.687], [0.690, 0.690, 0.690],
                               f_sp={"0": 0.692, "1": 0.688})
        exp, reasons = nc.should_expand_seeds(c_fold, anc)
        self.assertTrue(exp)
        self.assertIn("fold_sign_disagreement", reasons)

    def test_advisory_judgment_pass_and_bijection_or_regression_warn(self):
        anc = _mock_metrics(0.691, [0.692, 0.691, 0.693], [0.687, 0.688, 0.686], [0.691, 0.690, 0.692])
        j_ok = nc.judge_advisory(
            _mock_metrics(0.694, [0.694, 0.693, 0.695], [0.689, 0.689, 0.688], [0.693, 0.692, 0.694]), anc
        )
        self.assertEqual(j_ok["verdict"], "PASS")
        self.assertTrue(j_ok["advisory_only"])

        j_bij = nc.judge_advisory(
            _mock_metrics(0.794, [0.700, 0.698, 0.699], [0.688, 0.687, 0.688], [0.705, 0.703, 0.704], uniq=16.1), anc
        )
        self.assertEqual(j_bij["verdict"], "WARN")
        self.assertTrue(any("bijection_inflation_collapse" in r for r in j_bij["reasons"]))
        self.assertTrue(any("bijection_overdispersion" in r for r in j_bij["reasons"]))

        j_reg = nc.judge_advisory(
            _mock_metrics(0.691, [0.684, 0.685, 0.684], [0.686, 0.687, 0.686], [0.690, 0.689, 0.690]), anc
        )
        self.assertEqual(j_reg["verdict"], "WARN")
        self.assertTrue(any("sparse_k1_4_regression" in r for r in j_reg["reasons"]))

    def test_confirm_ledger_quota_overuse_and_multiprocess_lock(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "ledger.json"
            dummy = {"verdict": "PASS", "deltas_vs_anchor": {}, "regime_stats": {}, "full_minus_sparse_gap": 0.0}
            r1 = nc.record_confirm_ledger(ledger, "batch-1", "c1", "sha-1", "e-1", "fold_4", dummy, max_per_batch=2)
            self.assertEqual((r1["total_confirmations"], r1["batch_distinct_count"]), (1, 1))
            r2 = nc.record_confirm_ledger(ledger, "batch-1", "c2", "sha-2", "e-2", "fold_4", dummy, max_per_batch=2)
            self.assertEqual((r2["total_confirmations"], r2["batch_distinct_count"]), (2, 2))
            r2b = nc.record_confirm_ledger(ledger, "batch-1", "c2", "sha-2", "e-2", "fold_4", dummy, max_per_batch=2)
            self.assertEqual(r2b["batch_distinct_count"], 2)
            with self.assertRaisesRegex(RuntimeError, "Holdout confirm quota exceeded"):
                nc.record_confirm_ledger(ledger, "batch-1", "c3", "sha-3", "e-3", "fold_4", dummy, max_per_batch=2)
            last = r2b
            for i in range(7):
                last = nc.record_confirm_ledger(
                    ledger, f"batch-extra-{i}", f"cx-{i}", f"sha-x-{i}", f"e-x-{i}", "fold_4", dummy, max_per_batch=2, warn_total=10
                )
            self.assertEqual(last["total_confirmations"], 10)
            self.assertTrue(last["overuse_warning"])

            # P0-5: Multi-process concurrent race on a fresh batch with 1 existing SHA ->
            # two concurrent processes racing for 2nd/3rd distinct SHA: exactly 1 succeeds, 1 rejected, zero lost writes!
            race_ledger = Path(td) / "race_ledger.json"
            nc.record_confirm_ledger(race_ledger, "batch-race", "c1", "sha-r1", "e-r1", "fold_4", dummy, max_per_batch=2)
            worker_code = """
import json, sys, time
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from host_tools import ntl_confirm as nc
ledger_p, cand_p, anc_p, mode_tag = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
def _slow_fit(bundle, ds, eval_folds, td_p):
    time.sleep(0.15)
    def _ev(seeds, prev=None):
        n = len(seeds)
        ss = [str(s) for s in seeds]
        return {
            "full_k18": 0.69, "full_by_fold": {"4": 0.69}, "mean_uniq_pred_per_prompt_k18": 13.0,
            "sparse_k1_4_by_seed": dict(zip(ss, [0.69]*n)), "singleton_k1_by_seed": dict(zip(ss, [0.69]*n)),
            "mixed_753053_by_seed": dict(zip(ss, [0.69]*n)), "sparse_by_fold_mean": {"4": 0.69},
            "static_risks": [], "source_counts": {}, "params": {},
        }
    return _ev
with patch.object(nc, "load_verified_dataset", return_value={}), patch.object(nc, "_fit_bundle_evaluator", side_effect=_slow_fit):
    try:
        rep = nc.run_confirmation(cand_p, mode="confirm", batch_id="batch-race", candidate_id=mode_tag,
                                  anchor_path=anc_p, ledger_path=ledger_p, max_per_batch=2, verify_anchor_sha=False)
        print("OK:" + str(rep["ledger"]["batch_distinct_count"]))
    except RuntimeError as e:
        print("REJECTED:" + str(e))
"""
            anc_nb = Path(td) / "anc.ipynb"
            c2_nb = Path(td) / "c2.ipynb"
            c3_nb = Path(td) / "c3.ipynb"
            anc_nb.write_text(_make_nb(["a = 0"]), encoding="utf-8")
            c2_nb.write_text(_make_nb(["a = 2"]), encoding="utf-8")
            c3_nb.write_text(_make_nb(["a = 3"]), encoding="utf-8")
            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(race_ledger), str(c2_nb), str(anc_nb), "c2"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(AGENT_DIR), str(race_ledger), str(c3_nb), str(anc_nb), "c3"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            out1, err1 = p1.communicate(timeout=15)
            out2, err2 = p2.communicate(timeout=15)
            self.assertEqual(p1.returncode, 0, err1)
            self.assertEqual(p2.returncode, 0, err2)
            outs = sorted([out1.strip(), out2.strip()])
            self.assertEqual(sum(o.startswith("OK:2") for o in outs), 1, f"Expected exactly 1 OK:2, got {outs}")
            self.assertEqual(sum("Holdout confirm quota exceeded" in o for o in outs), 1, f"Expected exactly 1 REJECTED, got {outs}")
            saved = json.loads(race_ledger.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_confirmations"], 2)
            self.assertEqual(len({e["bundle_sha256"] for e in saved["entries"]}), 2)

    def test_run_confirmation_orchestration_and_dev_vs_confirm_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            anc_nb = p / "anc.ipynb"
            cand_nb = p / "cand.ipynb"
            anc_nb.write_text(_make_nb(["x = 1"]), encoding="utf-8")
            cand_nb.write_text(_make_nb(["x = 2"]), encoding="utf-8")
            ledger = p / "confirm_ledger.json"

            calls = []

            def _fake_fit(bundle, ds, eval_folds, td_p):
                is_cand = bundle["entry"] == cand_nb

                def _ev(seeds, prev=None):
                    calls.append((is_cand, eval_folds, len(seeds)))
                    n = len(seeds)
                    if is_cand:
                        return _mock_metrics(0.790, [0.699] * n, [0.688] * n, [0.701] * n, uniq=16.0)
                    return _mock_metrics(0.691, [0.692] * n, [0.688] * n, [0.691] * n, uniq=12.4)

                return _ev

            with patch.object(nc, "load_verified_dataset", return_value={}), \
                 patch.object(nc, "_fit_bundle_evaluator", side_effect=_fake_fit):
                rep_dev = nc.run_confirmation(
                    cand_nb, mode="dev", batch_id="b1", anchor_path=anc_nb,
                    ledger_path=ledger, init_seeds=3, expand_seeds=7, verify_anchor_sha=False,
                )
                self.assertEqual(rep_dev["eval_folds"], [0, 1, 2, 3])
                self.assertTrue(rep_dev["expanded_seeds"])
                self.assertEqual(len(rep_dev["seeds_used"]), 7)
                self.assertEqual(rep_dev["judgment"]["verdict"], "WARN")
                self.assertIsNone(rep_dev["ledger"])
                self.assertFalse(ledger.exists())
                self.assertIn("isolation_provenance", rep_dev)

                rep_cf = nc.run_confirmation(
                    cand_nb, mode="confirm", batch_id="b1", anchor_path=anc_nb,
                    ledger_path=ledger, init_seeds=3, expand_seeds=7, verify_anchor_sha=False,
                )
                self.assertEqual(rep_cf["eval_folds"], [4])
                self.assertTrue(ledger.is_file())
                self.assertEqual(rep_cf["ledger"]["total_confirmations"], 1)
                self.assertIn("WARN", rep_cf["plain_summary"])

                with self.assertRaisesRegex(ValueError, "Anchor 0.729 SHA-256 mismatch"):
                    nc.run_confirmation(cand_nb, mode="dev", anchor_path=anc_nb, verify_anchor_sha=True)

    @unittest.skipUnless(_HAS_ML, "requires CPU ML environment (numpy/pandas/sklearn)")
    def test_ml_confirm_mixed_fold4_only_legacy_refit_stage3_weight_and_7seed_fold_mean(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1. P0-1 + P0-2 + P1-quick-2: confirm Mixed strictly Fold 4 only, legacy refit ignores poisoned weights,
            #    fold-local entropy_ref ignores poisoned 99999.0, and 3->7 seed expansion preserves all 7 seeds in sparse_by_fold_mean
            bundle_leg, ds = _make_synthetic_ml_bundle_and_ds(p, legacy_mix=True, sibling_w=0.55)
            wd1 = p / "wd_leg"
            wd1.mkdir()
            ev_cf = nc._fit_bundle_evaluator(bundle_leg, ds, (nc.CONFIRM_FOLD,), wd1)
            r3 = ev_cf(nc.SEED_POOL[:3])
            r7 = ev_cf(nc.SEED_POOL[:7], r3)
            self.assertEqual(r7["params"]["entropy_ref_mode"], "fold_train_s1_oof_entropy")
            self.assertTrue(r7["params"]["legacy_head_mode"].startswith("fold_refit_54d_lr_zero_leakage"))
            # P1-quick-2: sparse_by_fold_mean across 7 seeds MUST equal exact mean of all 7 seeds (not just last 4!)
            all7_vals = [r7["sparse_by_fold_by_seed"]["4"][str(sd)] for sd in nc.SEED_POOL[:7]]
            self.assertEqual(len(all7_vals), 7)
            self.assertAlmostEqual(r7["sparse_by_fold_mean"]["4"], round(sum(all7_vals) / 7.0, 6), places=6)
            # Verify r3's first 3 seeds were preserved into r7
            for sd in nc.SEED_POOL[:3]:
                self.assertEqual(r7["sparse_by_fold_by_seed"]["4"][str(sd)], r3["sparse_by_fold_by_seed"]["4"][str(sd)])

            # Also verify confirm Mixed batch NEVER contains Folds 0..3 rows:
            # In our 5-fold 180-row synthetic dataset, Fold 4 has exactly 36 rows (2 prompts * 18).
            # Every confirm batch passed to Residual.predict_log_probability MUST have texts strictly from Fold 4 (p04*).
            seen_batch_texts: list[list[str]] = []
            (bundle_leg["bundle_dir"] / "pngy_residual.py").write_text(
                """import json
from pathlib import Path
class Residual:
    def __init__(self, labels):
        self.labels = labels
    def fit(self, texts, y):
        return self
    def predict_log_probability(self, zl, texts):
        log_p = Path(__file__).parent / "_seen_batches.jsonl"
        with log_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(list(texts)) + "\\n")
        return zl.copy()
""",
                encoding="utf-8",
            )
            wd_iso = p / "wd_iso"
            nc._fit_bundle_evaluator(bundle_leg, ds, (nc.CONFIRM_FOLD,), wd_iso)(nc.SEED_POOL[:1])
            f4_texts = set(ds["train"].loc[ds["fold_arr"] == nc.CONFIRM_FOLD, "text"].tolist())
            batch_lines = (wd_iso / "_seen_batches.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(batch_lines), 3)
            for ln in batch_lines:
                b_txts = json.loads(ln)
                seen_batch_texts.append(b_txts)
                self.assertTrue(set(b_txts).issubset(f4_texts), "Non-Fold-4 row leaked into confirm batch!")
            # Last two batches are Mixed (b0, b1): their union must be strictly Fold 4's 36 rows
            self.assertEqual(len(seen_batch_texts[-1]) + len(seen_batch_texts[-2]), len(f4_texts))

            ev_dev = nc._fit_bundle_evaluator(bundle_leg, ds, nc.DEV_FOLDS, p / "wd_dev")
            r3_dev = ev_dev(nc.SEED_POOL[:3])
            r7_dev = ev_dev(nc.SEED_POOL[:7], r3_dev)
            for f in nc.DEV_FOLDS:
                vals_f = [r7_dev["sparse_by_fold_by_seed"][str(f)][str(sd)] for sd in nc.SEED_POOL[:7]]
                self.assertAlmostEqual(r7_dev["sparse_by_fold_mean"][str(f)], round(sum(vals_f) / 7.0, 6), places=6)

            # 2. P0-2 fail-closed: legacy head with missing/unbuildable feature MUST raise ValueError("leaked_embedded_head")
            bundle_bad_leg, _ = _make_synthetic_ml_bundle_and_ds(p, legacy_mix=True, bad_legacy_features=True)
            with self.assertRaisesRegex(ValueError, "leaked_embedded_head"):
                nc._fit_bundle_evaluator(bundle_bad_leg, ds, (nc.CONFIRM_FOLD,), p / "wd_bad_leg")

            # 3. P0-3: changing Stage-3 sibling odds weight 0.55 -> 0.0 is extracted and actually changes Stage-3 predictions
            # Create a close within-family tie in `ds_tie` where sibling odds flips claude-fable-5 (0) -> claude-sonnet-5 (4)
            ds_tie = dict(ds)
            ds_tie["readers"] = {k: v.copy() for k, v in ds["readers"].items()}
            ds_tie["pb_flash"] = ds["pb_flash"].copy()
            # In synthetic stub, j=4 (claude-sonnet-5) has max positive weight ((4%5)-2)=+2.0 on lp_mean
            ds_tie["pb_flash"]["lp_mean"] = _np.where(ds["y"] == 4, 5.0, -5.0)
            for rn in ("q14v5", "q8v5", "ll8v5"):
                z = _np.full((len(ds["ids"]), 18), -5.0, dtype=_np.float64)
                z[:, 0] = -0.70  # claude-fable-5
                z[:, 4] = -0.82  # claude-sonnet-5 (margin 0.12 < 0.8)
                z[:, 9] = -1.20  # glm-5.3
                z -= _np.log(_np.exp(z).sum(1, keepdims=True))
                ds_tie["readers"][rn] = z
            b_w55, _ = _make_synthetic_ml_bundle_and_ds(p, legacy_mix=False, sibling_w=0.55)
            b_w00, _ = _make_synthetic_ml_bundle_and_ds(p, legacy_mix=False, sibling_w=0.0)
            for b in (b_w55, b_w00):
                ep = b["entry"]
                ep.write_text(ep.read_text(encoding="utf-8").replace('"0.40"', '"1.00"'), encoding="utf-8")
            res_55 = nc._fit_bundle_evaluator(b_w55, ds_tie, nc.DEV_FOLDS, p / "wd_55")(nc.SEED_POOL[:1])
            res_00 = nc._fit_bundle_evaluator(b_w00, ds_tie, nc.DEV_FOLDS, p / "wd_00")(nc.SEED_POOL[:1])
            self.assertEqual(res_55["params"]["sibling_odds_weight"], 0.55)
            self.assertEqual(res_00["params"]["sibling_odds_weight"], 0.0)
            self.assertGreater(res_55["full_k18"], res_00["full_k18"])

    @unittest.skipUnless(_HAS_ML and nc.DEFAULT_DATA_ROOT.is_dir(), "requires CPU ML env and frozen NTL open data")
    def test_real_dataset_label_free_fold_split_matches_unsupervised_kl(self):
        import numpy as np

        ds = nc.load_verified_dataset(nc.DEFAULT_DATA_ROOT)
        kl_map = nc.recover_folds_unsupervised_kl(nc.DEFAULT_DATA_ROOT)
        self.assertEqual(kl_map, nc.KAUSHIK_L24_PROMPT_FOLDS)
        # Verify fold assignment is 100% invariant to label permutation (never reads `y`)
        rng = np.random.default_rng(7)
        train_orig = ds["train"]
        train_shuf = train_orig.copy()
        train_shuf["model"] = rng.permutation(train_orig["model"].to_numpy())
        orig_read_csv = _pd.read_csv

        def _patched_read_csv(path, *a, **kw):
            if str(path).endswith("official/train.csv"):
                return train_shuf.copy()
            return orig_read_csv(path, *a, **kw)

        with patch.object(_pd, "read_csv", side_effect=_patched_read_csv):
            ds_shuf = nc.load_verified_dataset(nc.DEFAULT_DATA_ROOT)
        self.assertTrue(np.array_equal(ds["fold_arr"], ds_shuf["fold_arr"]))
        for rn in ("q14v5", "q8v5", "ll8v5"):
            self.assertTrue(np.array_equal(ds["readers"][rn], ds_shuf["readers"][rn]))


if __name__ == "__main__":
    unittest.main()
