#!/usr/bin/env python3
"""Read-only pre-launch adversarial train/test split check."""
from __future__ import annotations
import argparse, json, os, signal, threading, time, warnings
from pathlib import Path
PARQUET_SUFFIXES = (".parquet", ".pq")
DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_SECONDS, DEFAULT_WARN_THRESHOLD, DEFAULT_BLOCK_THRESHOLD, DEFAULT_MAX_CARDINALITY = 50_000, 60.0, 0.75, 0.90, 256
_CheckTimeout = type("_CheckTimeout", (TimeoutError,), {})
def _suffix_kind(p):
    lo = p.name.lower()
    return "parquet" if lo.endswith(PARQUET_SUFFIXES) else ("csv" if lo.endswith((".csv", ".csv.gz")) else ("tsv" if lo.endswith((".tsv", ".tsv.gz")) else None))
def _check_deadline(dl):
    if time.monotonic() > dl:
        raise _CheckTimeout("adversarial split check exceeded timeout")
def _resolve_tabular_source(path):
    if not path.exists():
        return None, [], f"path_not_found:{path}"
    if path.is_file():
        return (k, [path], None) if (k := _suffix_kind(path)) else (None, [], f"unsupported_file_extension:{path.suffix or path.name}")
    if path.is_dir():
        fs = sorted(p for p in path.iterdir() if p.is_file())
        if (pqs := [p for p in fs if _suffix_kind(p) == "parquet"]):
            return "parquet", pqs, None
        csvs = [p for p in fs if _suffix_kind(p) in {"csv", "tsv"}]
        return (_suffix_kind(csvs[0]), csvs, None) if len(csvs) == 1 else (None, [], "non_tabular_or_ambiguous_directory")
    return None, [], "unsupported_path_type"
def _sample_split(kind, files, max_rows, seed, dl):
    import numpy as np, pandas as pd
    _check_deadline(dl)
    if kind != "parquet":
        sep, p = ("\t" if kind == "tsv" else ","), files[0]
        df = pd.read_csv(p, sep=sep, low_memory=False) if p.stat().st_size <= 33554432 else pd.concat([ch.sample(n=min(len(ch), max_rows), random_state=seed) for ch in pd.read_csv(p, sep=sep, chunksize=50_000, low_memory=False) if not _check_deadline(dl)], ignore_index=True)
        return df.sample(n=max_rows, random_state=seed).reset_index(drop=True) if len(df) > max_rows else df
    import pyarrow.parquet as pq
    pfs, parts = [pq.ParquetFile(f) for f in files], []
    total = sum(pf.metadata.num_rows if pf.metadata else 0 for pf in pfs)
    if not total:
        return pd.DataFrame()
    ratio = min(1.0, max_rows * 1.15 / float(total))
    for pf in pfs:
        for b in pf.iter_batches(batch_size=50_000):
            _check_deadline(dl)
            bdf = b.to_pandas()
            if len(bdf):
                parts.append(bdf.sample(frac=ratio, random_state=seed) if ratio < 1.0 and len(bdf) > 1 else bdf)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.sample(n=max_rows, random_state=seed).reset_index(drop=True) if len(out) > max_rows else out
def _encode_generic_features(comb, cols, max_card, dl):
    import numpy as np, pandas as pd
    enc, fmap, sk_c, sk_hc, sk_n = {}, {}, [], [], []
    for c in cols:
        _check_deadline(dl)
        s = comb[c]
        if pd.api.types.is_object_dtype(s.dtype) and any(isinstance(v, (list, dict, set, tuple, np.ndarray)) for v in s.dropna().iloc[:64]):
            sk_n.append(c)
            continue
        try:
            if int(s.nunique(dropna=False)) <= 1:
                sk_c.append(c)
                continue
        except TypeError:
            sk_n.append(c)
            continue
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            enc[c], fmap[c] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, copy=False), c
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nn = s.dropna().iloc[:200].astype(str).str.strip()
            dt = pd.to_datetime(s, errors="coerce", format="mixed", utc=True) if (pd.api.types.is_datetime64_any_dtype(s) or (bool(len(nn)) and nn.str.contains(r"[-/:T]", regex=True).mean() >= 0.8 and float(pd.to_datetime(nn, errors="coerce", format="mixed", utc=True).notna().mean()) >= 0.8)) else None
        if dt is not None:
            for k, ps in ((f"{c}__year", dt.dt.year), (f"{c}__month", dt.dt.month), (f"{c}__day", dt.dt.day), (f"{c}__hour", dt.dt.hour)):
                if ps.nunique(dropna=False) > 1:
                    enc[k], fmap[k] = ps.to_numpy(dtype=np.float32, copy=False), c
        elif int(s.nunique(dropna=True)) <= max_card:
            codes = pd.Categorical(s).codes.astype(np.float32)
            codes[codes < 0] = np.nan
            if np.unique(codes[~np.isnan(codes)]).size > 1 or np.isnan(codes).any():
                enc[c], fmap[c] = codes, c
        else:
            sk_hc.append(c)
    return pd.DataFrame(enc), fmap, sk_c, sk_hc, sk_n
def _fit_and_score(X, y, fmap, seed, dl):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    try:
        import lightgbm as lgb
        use_lgb = True
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        use_lgb = False
    fnames, oof, imp = list(X.columns), np.zeros(len(y), dtype=np.float64), np.zeros(X.shape[1], dtype=np.float64)
    for fi, (tr, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y)):
        _check_deadline(dl)
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, subsample_for_bin=50_000, random_state=seed + fi, n_jobs=min(4, os.cpu_count() or 1), verbose=-1) if use_lgb else HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed + fi)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        if use_lgb:
            imp += np.asarray(m.feature_importances_, dtype=np.float64) / 3.0
    def _sauc(vals):
        msk = ~np.isnan(vals)
        return round(max(r := float(roc_auc_score(y[msk], vals[msk])), 1.0 - r), 6) if int(msk.sum()) >= 6 and np.unique(y[msk]).size >= 2 else None
    auc, saucs = float(roc_auc_score(y, oof)), {f: _sauc(X[f].to_numpy(dtype=np.float64, copy=False)) for f in fnames}
    ranked = sorted(range(len(fnames)), key=lambda i: (float(imp[i]), float((saucs[fnames[i]] or 0.5) - 0.5), fnames[i]), reverse=True)
    top_f = [{"feature": fnames[i], "column": fmap[fnames[i]], "importance": round(float(imp[i]), 6), "single_feature_auc": saucs[fnames[i]]} for i in ranked[:10]]
    return auc, ("lightgbm" if use_lgb else "sklearn_hist_gbdt"), top_f, list(dict.fromkeys(x["column"] for x in top_f))
def run_adversarial_split_check(train_path, test_path, *, target_cols=None, max_rows=DEFAULT_MAX_ROWS, timeout_seconds=DEFAULT_TIMEOUT_SECONDS, warn_threshold=DEFAULT_WARN_THRESHOLD, block_threshold=DEFAULT_BLOCK_THRESHOLD, ack_reason="", max_cardinality=DEFAULT_MAX_CARDINALITY, seed=42, output_path=None):
    t0, tp, ep = time.monotonic(), Path(train_path), Path(test_path)
    dl, excl, ack = t0 + max(1.0, float(timeout_seconds)), {t.strip() for raw in (target_cols or []) for t in str(raw).split(",") if t.strip()}, str(ack_reason or "").strip() or None
    res = {"schema_version": 1, "status": "error", "auc": None, "warn_threshold": float(warn_threshold), "block_threshold": float(block_threshold), "backend": "none", "train_path": str(tp), "test_path": str(ep), "n_train_rows": 0, "n_test_rows": 0, "n_shared_columns": 0, "n_encoded_features": 0, "excluded_target_columns": sorted(excl), "skipped_constant_columns": [], "skipped_high_cardinality_columns": [], "skipped_nested_columns": [], "top_features": [], "top_columns": [], "ack_reason": ack, "elapsed_seconds": 0.0, "reason": None}
    prev_h, armed = (signal.getsignal(signal.SIGALRM), True) if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread() else (None, False)
    if armed:
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_CheckTimeout("adversarial split check exceeded timeout")))
        signal.setitimer(signal.ITIMER_REAL, max(1.0, float(timeout_seconds)))
    try:
        if (miss := next((p for p in (tp, ep) if not p.exists()), None)) is not None:
            return res.update(status="error", reason=f"path_not_found:{miss}") or res
        (tk, tf, ts), (ek, ef, es) = _resolve_tabular_source(tp), _resolve_tabular_source(ep)
        if not tk or not ek:
            return res.update(status="skipped_unsupported_modality", reason=ts or es or "unsupported_modality") or res
        import numpy as np, pandas as pd
        tr, te = _sample_split(tk, tf, max_rows, seed, dl), _sample_split(ek, ef, max_rows, seed + 1, dl)
        res.update(n_train_rows=len(tr), n_test_rows=len(te))
        if len(tr) < 3 or len(te) < 3:
            return res.update(status="skipped_insufficient_rows", reason="need >=3 rows per split") or res
        if not (shared := [str(c) for c in tr.columns if c in set(te.columns) and str(c) not in excl]):
            return res.update(status="skipped_no_shared_features", reason="no shared columns") or res
        X, fmap, sk_c, sk_hc, sk_n = _encode_generic_features(pd.concat([tr[shared].reset_index(drop=True), te[shared].reset_index(drop=True)], ignore_index=True), shared, max_cardinality, dl)
        res.update(n_shared_columns=len(shared), skipped_constant_columns=sk_c, skipped_high_cardinality_columns=sk_hc, skipped_nested_columns=sk_n, n_encoded_features=int(X.shape[1]))
        if X.shape[1] == 0:
            return res.update(status="skipped_no_shared_features", reason="no usable generic features") or res
        auc, bk, top_f, top_c = _fit_and_score(X, np.concatenate([np.zeros(len(tr), dtype=np.int32), np.ones(len(te), dtype=np.int32)]), fmap, seed, dl)
        res.update(auc=round(float(auc), 6), backend=bk, top_features=top_f, top_columns=top_c, **(dict(status="acknowledged" if ack else "blocked", reason=f"auc={auc:.4f} >= {block_threshold:.2f}") if auc >= block_threshold else (dict(status="warning", reason=f"auc={auc:.4f} >= {warn_threshold:.2f}") if auc >= warn_threshold else dict(status="ok"))))
        return res
    except _CheckTimeout as e:
        return res.update(status="timeout", reason=str(e)) or res
    except Exception as e:
        return res.update(status="error", reason=f"{type(e).__name__}: {e}") or res
    finally:
        armed and (signal.setitimer(signal.ITIMER_REAL, 0.0), signal.signal(signal.SIGALRM, prev_h))
        res["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True), Path(output_path).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    [ap.add_argument(f, required=True, type=Path) for f in ("--train", "--test")]
    ap.add_argument("--target-col", action="append", default=[])
    [ap.add_argument(f, type=t, default=d) for f, t, d in (("--max-rows", int, DEFAULT_MAX_ROWS), ("--timeout", float, DEFAULT_TIMEOUT_SECONDS), ("--warn-threshold", float, DEFAULT_WARN_THRESHOLD), ("--block-threshold", float, DEFAULT_BLOCK_THRESHOLD), ("--ack-adversarial-shift", str, ""), ("--max-cardinality", int, DEFAULT_MAX_CARDINALITY), ("--seed", int, 42), ("--output", Path, Path("ADVERSARIAL_CHECK.json")))]
    a = ap.parse_args(argv)
    res = run_adversarial_split_check(a.train, a.test, target_cols=a.target_col, max_rows=a.max_rows, timeout_seconds=a.timeout, warn_threshold=a.warn_threshold, block_threshold=a.block_threshold, ack_reason=a.ack_adversarial_shift, max_cardinality=a.max_cardinality, seed=a.seed, output_path=a.output)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 1 if res["status"] == "error" else (2 if res["status"] == "blocked" else 0)
if __name__ == "__main__":
    raise SystemExit(main())
