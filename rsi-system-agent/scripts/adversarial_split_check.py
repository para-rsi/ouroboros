#!/usr/bin/env python3
"""Read-only pre-launch adversarial train/test split check.

Detects severe train/test distribution shifts (e.g. time-window leakage where a
tree classifier separates train vs test with ROC-AUC >= 0.90) using strictly
cross-competition generic feature encodings (numeric, low-cardinality
categorical, and generic datetime year/month/day/hour parts). Never encodes
competition-specific column names or domain heuristics.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

TABULAR_SUFFIXES = (".csv", ".tsv", ".parquet", ".pq", ".csv.gz", ".tsv.gz")
PARQUET_SUFFIXES = (".parquet", ".pq")
CSV_SUFFIXES = (".csv", ".tsv", ".csv.gz", ".tsv.gz")
DEFAULT_MAX_ROWS = 50_000
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_WARN_THRESHOLD = 0.75
DEFAULT_BLOCK_THRESHOLD = 0.90
DEFAULT_MAX_CARDINALITY = 256


class _CheckTimeout(TimeoutError):
    """Raised when the adversarial split check exceeds its CPU/wall timeout."""


def _suffix_kind(path: Path) -> str | None:
    low = path.name.lower()
    if low.endswith(".parquet") or low.endswith(".pq"):
        return "parquet"
    if low.endswith(".csv") or low.endswith(".csv.gz"):
        return "csv"
    if low.endswith(".tsv") or low.endswith(".tsv.gz"):
        return "tsv"
    return None


def _resolve_tabular_source(path: Path) -> tuple[str | None, list[Path], str | None]:
    """Return (kind, files, skip_reason) for a file or directory."""
    if not path.exists():
        return None, [], f"path_not_found:{path}"
    if path.is_file():
        kind = _suffix_kind(path)
        if kind is None:
            return None, [], f"unsupported_file_extension:{path.suffix or path.name}"
        return kind, [path], None
    if path.is_dir():
        direct_files = sorted(p for p in path.iterdir() if p.is_file())
        pq_files = [p for p in direct_files if _suffix_kind(p) == "parquet"]
        if pq_files:
            return "parquet", pq_files, None
        csv_files = [p for p in direct_files if _suffix_kind(p) in {"csv", "tsv"}]
        if len(csv_files) == 1:
            return _suffix_kind(csv_files[0]), csv_files, None
        return None, [], "non_tabular_or_ambiguous_directory"
    return None, [], "unsupported_path_type"


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise _CheckTimeout("adversarial split check exceeded timeout")


def _sample_parquet(files: list[Path], max_rows: int, seed: int, deadline: float):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    total_rows = 0
    file_metas = []
    for f in files:
        _check_deadline(deadline)
        pf = pq.ParquetFile(f)
        n = pf.metadata.num_rows if pf.metadata is not None else 0
        total_rows += n
        file_metas.append((pf, n))

    if total_rows == 0:
        return pd.DataFrame()
    if total_rows <= max_rows:
        frames = []
        for pf, _ in file_metas:
            _check_deadline(deadline)
            frames.append(pf.read().to_pandas())
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    # Proportional per-batch subsample to stay memory- and time-bounded on huge tables.
    ratio = min(1.0, (max_rows * 1.15) / float(total_rows))
    sampled: list[pd.DataFrame] = []
    for pf, _ in file_metas:
        for batch in pf.iter_batches(batch_size=50_000):
            _check_deadline(deadline)
            bdf = batch.to_pandas()
            if len(bdf) == 0:
                continue
            keep = max(1, int(round(len(bdf) * ratio)))
            if keep < len(bdf):
                idx = rng.choice(len(bdf), size=keep, replace=False)
                bdf = bdf.iloc[idx]
            sampled.append(bdf)
    out = pd.concat(sampled, ignore_index=True) if sampled else pd.DataFrame()
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return out


def _sample_csv(path: Path, sep: str, max_rows: int, seed: int, deadline: float):
    import numpy as np
    import pandas as pd

    _check_deadline(deadline)
    size_bytes = path.stat().st_size
    is_gz = path.name.lower().endswith(".gz")
    small_limit = 16 * 1024 * 1024 if is_gz else 64 * 1024 * 1024
    if size_bytes <= small_limit:
        df = pd.read_csv(path, sep=sep, low_memory=False)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        return df

    # Bounded chunked reservoir-like sampling for large CSVs without loading full file.
    rng = np.random.default_rng(seed)
    reservoir: pd.DataFrame | None = None
    seen = 0
    for chunk in pd.read_csv(path, sep=sep, chunksize=50_000, low_memory=False):
        _check_deadline(deadline)
        n = len(chunk)
        if n == 0:
            continue
        if reservoir is None:
            if n <= max_rows:
                reservoir = chunk.reset_index(drop=True)
            else:
                reservoir = chunk.sample(n=max_rows, random_state=seed).reset_index(drop=True)
            seen = n
            continue
        seen += n
        if len(reservoir) < max_rows:
            need = max_rows - len(reservoir)
            take = chunk.iloc[:need]
            reservoir = pd.concat([reservoir, take], ignore_index=True)
            rem = chunk.iloc[need:]
        else:
            rem = chunk
        if len(rem) > 0:
            keep_prob = min(1.0, max_rows / float(seen))
            mask = rng.random(len(rem)) < keep_prob
            n_rep = int(mask.sum())
            if n_rep > 0:
                n_rep = min(n_rep, len(reservoir))
                drop_idx = set(rng.choice(len(reservoir), size=n_rep, replace=False).tolist())
                keep_idx = [i for i in range(len(reservoir)) if i not in drop_idx]
                new_rows = rem.loc[mask].iloc[:n_rep].reset_index(drop=True)
                reservoir = pd.concat([reservoir.iloc[keep_idx], new_rows], ignore_index=True)
    return reservoir if reservoir is not None else pd.DataFrame()


def _load_sampled_table(path: Path, max_rows: int, seed: int, deadline: float):
    kind, files, skip_reason = _resolve_tabular_source(path)
    if kind is None:
        return None, skip_reason
    if kind == "parquet":
        return _sample_parquet(files, max_rows=max_rows, seed=seed, deadline=deadline), None
    sep = "\t" if kind == "tsv" else ","
    return _sample_csv(files[0], sep=sep, max_rows=max_rows, seed=seed, deadline=deadline), None


def _is_nested_series(series) -> bool:
    import numpy as np
    import pandas as pd

    dtype = series.dtype
    pyarrow_dtype = getattr(dtype, "pyarrow_dtype", None)
    if pyarrow_dtype is not None:
        try:
            import pyarrow.types as pat  # type: ignore

            if pat.is_nested(pyarrow_dtype):
                return True
        except Exception:
            pass
    if pd.api.types.is_object_dtype(dtype):
        non_null = series.dropna()
        for val in non_null.iloc[:64]:
            if isinstance(val, (list, dict, set, tuple, np.ndarray)):
                return True
    return False


def _looks_like_datetime_series(series) -> bool:
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype)):
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    sample = non_null.iloc[:200].astype(str).str.strip()
    has_sep = sample.str.contains(r"[-/:T]", regex=True).mean()
    if has_sep < 0.8:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed", utc=True)
    return float(parsed.notna().mean()) >= 0.8


def _encode_generic_features(
    combined,
    shared_cols: list[str],
    max_cardinality: int,
    deadline: float,
):
    import numpy as np
    import pandas as pd

    encoded: dict[str, np.ndarray] = {}
    feature_to_source: dict[str, str] = {}
    skipped_constant: list[str] = []
    skipped_high_card: list[str] = []
    skipped_nested: list[str] = []

    for col in shared_cols:
        _check_deadline(deadline)
        s = combined[col]
        if _is_nested_series(s):
            skipped_nested.append(col)
            continue
        try:
            n_all = int(s.nunique(dropna=False))
        except TypeError:
            skipped_nested.append(col)
            continue
        if n_all <= 1:
            skipped_constant.append(col)
            continue

        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, copy=False)
            encoded[col] = arr
            feature_to_source[col] = col
            continue

        if _looks_like_datetime_series(s):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt = pd.to_datetime(s, errors="coerce", format="mixed", utc=True)
            parts = {
                f"{col}__year": dt.dt.year,
                f"{col}__month": dt.dt.month,
                f"{col}__day": dt.dt.day,
                f"{col}__hour": dt.dt.hour,
            }
            for fname, pser in parts.items():
                if pser.nunique(dropna=False) > 1:
                    encoded[fname] = pser.to_numpy(dtype=np.float32, copy=False)
                    feature_to_source[fname] = col
            continue

        try:
            nunique = int(s.nunique(dropna=True))
        except TypeError:
            skipped_nested.append(col)
            continue
        if nunique <= max_cardinality:
            codes = pd.Categorical(s).codes.astype(np.float32)
            codes[codes < 0] = np.nan
            if np.unique(codes[~np.isnan(codes)]).size > 1 or np.isnan(codes).any():
                encoded[col] = codes
                feature_to_source[col] = col
        else:
            skipped_high_card.append(col)

    X = pd.DataFrame(encoded)
    return X, feature_to_source, skipped_constant, skipped_high_card, skipped_nested


def _single_feature_auc(col_values, y) -> float | None:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    mask = ~np.isnan(col_values)
    if int(mask.sum()) < 6:
        return None
    y_m = y[mask]
    if np.unique(y_m).size < 2:
        return None
    try:
        raw = float(roc_auc_score(y_m, col_values[mask]))
        return round(max(raw, 1.0 - raw), 6)
    except Exception:
        return None


def _fit_and_score(X, y, feature_to_source: dict[str, str], seed: int, deadline: float):
    import numpy as np
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    use_lgb = False
    try:
        import lightgbm as lgb  # type: ignore

        use_lgb = True
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    feat_names = list(X.columns)
    lgb_importances = np.zeros(len(feat_names), dtype=np.float64)
    last_model = None
    last_val_idx = None

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        _check_deadline(deadline)
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        if use_lgb:
            model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=31,
                subsample_for_bin=50_000,
                random_state=seed + fold_idx,
                n_jobs=min(4, os.cpu_count() or 1),
                verbose=-1,
            )
            model.fit(X_tr, y_tr)
            oof[va_idx] = model.predict_proba(X_va)[:, 1]
            lgb_importances += np.asarray(model.feature_importances_, dtype=np.float64)
        else:
            model = HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=seed + fold_idx,
            )
            model.fit(X_tr, y_tr)
            oof[va_idx] = model.predict_proba(X_va)[:, 1]
        last_model = model
        last_val_idx = va_idx

    auc = float(roc_auc_score(y, oof))

    # Main ROC-AUC is already computed; attribution uses only remaining budget and never discards AUC.
    if use_lgb:
        imp_vec = lgb_importances / 3.0
        backend = "lightgbm"
    else:
        backend = "sklearn_hist_gbdt"
        imp_vec = np.zeros(len(feat_names), dtype=np.float64)
        if last_model is not None and last_val_idx is not None and (deadline - time.monotonic()) > 2.0:
            rng = np.random.default_rng(seed)
            va_sub = last_val_idx
            if len(va_sub) > 2000:
                va_sub = rng.choice(va_sub, size=2000, replace=False)
            y_sub = y[va_sub]
            if np.unique(y_sub).size == 2:
                try:
                    pi = permutation_importance(
                        last_model,
                        X.iloc[va_sub],
                        y_sub,
                        n_repeats=2,
                        random_state=seed,
                        scoring="roc_auc",
                    )
                    imp_vec = np.maximum(0.0, np.asarray(pi.importances_mean, dtype=np.float64))
                except (Exception, _CheckTimeout):
                    pass

    single_aucs: dict[str, float | None] = {fname: None for fname in feat_names}
    try:
        for fname in feat_names:
            _check_deadline(deadline)
            single_aucs[fname] = _single_feature_auc(X[fname].to_numpy(dtype=np.float64, copy=False), y)
    except _CheckTimeout:
        pass

    ranked = sorted(
        range(len(feat_names)),
        key=lambda i: (
            float(imp_vec[i]),
            float((single_aucs[feat_names[i]] or 0.5) - 0.5),
            feat_names[i],
        ),
        reverse=True,
    )
    top_features = []
    top_columns: list[str] = []
    for idx in ranked[:10]:
        fname = feat_names[idx]
        src_col = feature_to_source[fname]
        top_features.append(
            {
                "feature": fname,
                "column": src_col,
                "importance": round(float(imp_vec[idx]), 6),
                "single_feature_auc": single_aucs[fname],
            }
        )
        if src_col not in top_columns:
            top_columns.append(src_col)
    return auc, backend, top_features, top_columns


def run_adversarial_split_check(
    train_path: str | Path,
    test_path: str | Path,
    *,
    target_cols: list[str] | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    warn_threshold: float = DEFAULT_WARN_THRESHOLD,
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
    ack_reason: str = "",
    max_cardinality: int = DEFAULT_MAX_CARDINALITY,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run read-only adversarial train/test shift check and optionally persist JSON."""
    t0 = time.monotonic()
    deadline = t0 + max(1.0, float(timeout_seconds))
    train_p = Path(train_path)
    test_p = Path(test_path)
    excluded_targets = {
        tok.strip()
        for raw in (target_cols or [])
        for tok in str(raw).split(",")
        if tok.strip()
    }
    ack_clean = str(ack_reason or "").strip() or None

    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "error",
        "auc": None,
        "warn_threshold": float(warn_threshold),
        "block_threshold": float(block_threshold),
        "backend": "none",
        "train_path": str(train_p),
        "test_path": str(test_p),
        "n_train_rows": 0,
        "n_test_rows": 0,
        "n_shared_columns": 0,
        "n_encoded_features": 0,
        "excluded_target_columns": sorted(excluded_targets),
        "skipped_constant_columns": [],
        "skipped_high_cardinality_columns": [],
        "skipped_nested_columns": [],
        "top_features": [],
        "top_columns": [],
        "ack_reason": ack_clean,
        "elapsed_seconds": 0.0,
        "reason": None,
    }

    prev_handler = None
    armed_alarm = False
    if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread():
        def _on_alarm(_signum, _frame):
            raise _CheckTimeout("adversarial split check exceeded timeout")

        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(1.0, float(timeout_seconds)))
        armed_alarm = True

    try:
        if not train_p.exists():
            result["status"] = "error"
            result["reason"] = f"path_not_found:{train_p}"
            return result
        if not test_p.exists():
            result["status"] = "error"
            result["reason"] = f"path_not_found:{test_p}"
            return result

        train_kind, _, train_skip = _resolve_tabular_source(train_p)
        test_kind, _, test_skip = _resolve_tabular_source(test_p)
        if train_kind is None or test_kind is None:
            result["status"] = "skipped_unsupported_modality"
            result["reason"] = train_skip or test_skip or "unsupported_modality"
            return result

        try:
            import numpy as np
            import pandas as pd
        except ImportError as exc:
            result["status"] = "error"
            result["reason"] = f"missing_dependency:{exc}"
            return result

        train_df, tr_err = _load_sampled_table(train_p, max_rows=max_rows, seed=seed, deadline=deadline)
        test_df, te_err = _load_sampled_table(test_p, max_rows=max_rows, seed=seed + 1, deadline=deadline)
        if train_df is None or test_df is None:
            result["status"] = "skipped_unsupported_modality"
            result["reason"] = tr_err or te_err
            return result

        result["n_train_rows"] = int(len(train_df))
        result["n_test_rows"] = int(len(test_df))
        if len(train_df) < 3 or len(test_df) < 3:
            result["status"] = "skipped_insufficient_rows"
            result["reason"] = f"need >=3 rows per split (got train={len(train_df)}, test={len(test_df)})"
            return result

        test_col_set = set(test_df.columns)
        shared_cols = [
            str(c) for c in train_df.columns if c in test_col_set and str(c) not in excluded_targets
        ]
        result["n_shared_columns"] = len(shared_cols)
        if not shared_cols:
            result["status"] = "skipped_no_shared_features"
            result["reason"] = "no shared columns between train and test after excluding target columns"
            return result

        combined = pd.concat(
            [train_df[shared_cols].reset_index(drop=True), test_df[shared_cols].reset_index(drop=True)],
            ignore_index=True,
        )
        X, feat_map, skipped_const, skipped_hc, skipped_nested = _encode_generic_features(
            combined, shared_cols, max_cardinality=max_cardinality, deadline=deadline
        )
        result["skipped_constant_columns"] = skipped_const
        result["skipped_high_cardinality_columns"] = skipped_hc
        result["skipped_nested_columns"] = skipped_nested
        result["n_encoded_features"] = int(X.shape[1])
        if X.shape[1] == 0:
            result["status"] = "skipped_no_shared_features"
            result["reason"] = "no usable non-constant generic features remained after encoding"
            return result

        y = np.concatenate(
            [np.zeros(len(train_df), dtype=np.int32), np.ones(len(test_df), dtype=np.int32)]
        )
        auc, backend, top_features, top_columns = _fit_and_score(
            X, y, feat_map, seed=seed, deadline=deadline
        )
        result["auc"] = round(float(auc), 6)
        result["backend"] = backend
        result["top_features"] = top_features
        result["top_columns"] = top_columns

        if auc >= block_threshold:
            if ack_clean:
                result["status"] = "acknowledged"
                result["reason"] = f"auc={auc:.4f} >= block_threshold={block_threshold:.2f}, acknowledged by human"
            else:
                result["status"] = "blocked"
                result["reason"] = f"auc={auc:.4f} >= block_threshold={block_threshold:.2f}"
        elif auc >= warn_threshold:
            result["status"] = "warning"
            result["reason"] = f"auc={auc:.4f} >= warn_threshold={warn_threshold:.2f}"
        else:
            result["status"] = "ok"
        return result
    except _CheckTimeout as exc:
        result["status"] = "timeout"
        result["reason"] = str(exc)
        return result
    except Exception as exc:
        result["status"] = "error"
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        if armed_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
        result["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only pre-launch adversarial train/test distribution shift check.")
    ap.add_argument("--train", required=True, type=Path, help="Train table (CSV/TSV/Parquet) or directory")
    ap.add_argument("--test", required=True, type=Path, help="Test table (CSV/TSV/Parquet) or directory")
    ap.add_argument("--target-col", action="append", default=[], help="Target column(s) to exclude (repeatable or comma-separated)")
    ap.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help=f"Row sampling cap per split (default {DEFAULT_MAX_ROWS})")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help=f"CPU/wall timeout seconds (default {DEFAULT_TIMEOUT_SECONDS})")
    ap.add_argument("--warn-threshold", type=float, default=DEFAULT_WARN_THRESHOLD, help=f"ROC-AUC warning threshold (default {DEFAULT_WARN_THRESHOLD})")
    ap.add_argument("--block-threshold", type=float, default=DEFAULT_BLOCK_THRESHOLD, help=f"ROC-AUC block threshold (default {DEFAULT_BLOCK_THRESHOLD})")
    ap.add_argument("--ack-adversarial-shift", default="", help="Human acknowledgement reason to allow >=block-threshold split")
    ap.add_argument("--max-cardinality", type=int, default=DEFAULT_MAX_CARDINALITY, help=f"Max unique categories for low-card encoding (default {DEFAULT_MAX_CARDINALITY})")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("ADVERSARIAL_CHECK.json"), help="Output JSON path (default ADVERSARIAL_CHECK.json)")
    args = ap.parse_args(argv)

    res = run_adversarial_split_check(
        args.train,
        args.test,
        target_cols=args.target_col,
        max_rows=args.max_rows,
        timeout_seconds=args.timeout,
        warn_threshold=args.warn_threshold,
        block_threshold=args.block_threshold,
        ack_reason=args.ack_adversarial_shift,
        max_cardinality=args.max_cardinality,
        seed=args.seed,
        output_path=args.output,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res["status"] == "error":
        print(f"ERROR: adversarial split check failed: {res.get('reason')}", file=sys.stderr)
        return 1
    if res["status"] == "blocked":
        top_cols = ", ".join(res.get("top_columns") or []) or "(none)"
        print(
            f"BLOCKED: adversarial train/test ROC-AUC={res['auc']} >= {res['block_threshold']} "
            f"(top columns: {top_cols}). Inspect split and pass --ack-adversarial-shift '<reason>' to proceed.",
            file=sys.stderr,
        )
        return 2
    if res["status"] == "warning":
        top_cols = ", ".join(res.get("top_columns") or []) or "(none)"
        print(
            f"WARNING: adversarial train/test ROC-AUC={res['auc']} >= {res['warn_threshold']} "
            f"(top columns: {top_cols}).",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
