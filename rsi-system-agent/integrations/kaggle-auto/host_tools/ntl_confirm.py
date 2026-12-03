"""Advisory-only stability & on-demand confirmation engine for Name That LLM.

Locks 0.729 (59005070) as baseline anchor, executes real candidate bundle code (never cached
prediction CSV/OOF files) on Kaushik 5-fold honest OOF + Lumibee PB-115 + official train.csv,
scores Full (k=18) / Sparse (k=1..4) / Mixed (#753053) with 3->7/10 seed expansion & ledger guard.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib, json, re, sys, tempfile, warnings
from pathlib import Path
from typing import Any

DEFAULT_DATA_ROOT = Path("/mnt/disk3/zengzhitao/shared-resources/ntl-open-data")
DEFAULT_ANCHOR_PATH = DEFAULT_DATA_ROOT / "baselines" / "59005070-0729" / "ntl-medal-v1-clean-0730-ramp.ipynb"
DEFAULT_LEDGER_PATH = DEFAULT_DATA_ROOT / "confirm_ledger.json"
ANCHOR_REF, ANCHOR_PUBLIC_LB = "59005070", 0.729
ANCHOR_SHA256 = "c32e809e5f3cee62248c921b8e9db6fd72c9a5f85bdee67b85fed619ffd57496"
CONFIRM_FOLD, DEV_FOLDS = 4, (0, 1, 2, 3)
SEED_POOL = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
FORBIDDEN_CACHE_SUFFIXES = frozenset({".csv", ".parquet", ".npz", ".npy", ".tsv", ".feather", ".json"})
SPACED_OK = frozenset({"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"})
SPARSE_PLAN, MIXED_K_CYCLE = (1, 1, 2, 2, 3, 4, 2, 3), (1, 1, 2, 2, 3, 4, 6, 8, 10, 12)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_candidate_bundle(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate bundle not found: {p}")
    if p.is_file():
        suf = p.suffix.lower()
        if suf in FORBIDDEN_CACHE_SUFFIXES:
            raise ValueError(f"Refusing cached prediction/artifact file ({suf}); pass real executable bundle: {p}")
        if suf not in (".ipynb", ".py"):
            raise ValueError(f"Unsupported candidate bundle format {suf!r}; expected .ipynb, .py, or dir")
        entry, bdir = p, p.parent
    else:
        bdir, entry = p, None
        mp = bdir / "kernel-metadata.json"
        if mp.is_file():
            cf = json.loads(mp.read_text(encoding="utf-8")).get("code_file", "")
            if cf and (bdir / cf).is_file():
                entry = bdir / cf
        if entry is None:
            cands = sorted(q for q in bdir.iterdir() if q.is_file() and q.suffix.lower() in (".ipynb", ".py"))
            if not cands:
                raise ValueError(f"No executable .ipynb/.py found in bundle directory: {bdir}")
            entry = cands[0]
    mf = bdir / "kernel-metadata.json"
    meta = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
    h, entry_sha = hashlib.sha256(), sha256_file(entry)
    h.update(f"entry:{entry.name}:{entry_sha}\n".encode("utf-8"))
    for ex in sorted(q for q in bdir.iterdir() if q.is_file() and q != entry and q.suffix.lower() in (".py", ".zip", ".json") and q.name != "BASELINES_MANIFEST.json"):
        h.update(f"{ex.name}:{sha256_file(ex)}\n".encode("utf-8"))
    return {"entry": entry, "bundle_dir": bdir, "entry_sha256": entry_sha, "bundle_sha256": h.hexdigest(), "metadata": meta}


def inspect_bundle_source(bundle: dict[str, Any], workdir: Path) -> dict[str, Any]:
    entry: Path = bundle["entry"]
    cells = (["".join(c.get("source", [])) for c in json.loads(entry.read_text(encoding="utf-8")).get("cells", []) if c.get("cell_type") == "code"]
             if entry.suffix.lower() == ".ipynb" else [entry.read_text(encoding="utf-8")])
    code, mods = "\n\n".join(cells), {}
    for src in cells:
        lines = src.splitlines()
        first = next((ln.strip() for ln in lines if ln.strip()), "")
        if first.startswith("%%writefile"):
            fn, body = Path(first.split()[-1]).name, "\n".join(lines[1:])
            (workdir / fn).write_text(body, encoding="utf-8")
            mods[fn] = body
    if entry.suffix.lower() == ".py" and not mods:
        (workdir / entry.name).write_text(code, encoding="utf-8")
        mods[entry.name] = code
    flt = lambda pat, d: float(m[0]) if (m := re.findall(pat, code)) else d
    weights = {rn: float(m.group(1)) if (m := re.search(rf'"name"\s*:\s*"{rn}"[^}}]*?"w"\s*:\s*([0-9.]+)', code)) else df
               for rn, df in (("q14v5", 3.0), ("q8v5", 2.0), ("ll8v5", 1.0))}
    ll_model = next((json.JSONDecoder().raw_decode(code[idx:])[0] for mk in ('{"format": "ntl-v1-ll-model-1"', '{"format":"ntl-v1-ll-model-1"') if (idx := code.find(mk)) >= 0), None)
    v1_src, meta = mods.get("v1_stage.py", ""), bundle.get("metadata") or {}
    has_excl = "sibling_gate.py" in mods and "def exclusion_readout" in mods["sibling_gate.py"]
    risks = [r for ok, r in (
        (meta.get("enable_internet") is True, "internet_enabled_in_metadata"),
        (has_excl, "transductive_mutual_exclusion_graph"),
        ("sibling_logits.npz" in code or "sem_runtime" in code, "external_runtime_payload_dependency"),
    ) if ok]
    return {
        "mods": mods, "reader_weights": weights, "ll_model": ll_model, "static_risks": risks, "has_exclusion": has_excl,
        "hybrid_alpha": flt(r"'--hybrid-alpha',\s*'([0-9.]+)'", 0.20), "max_cover": flt(r"'--max-cover',\s*'([0-9.]+)'", 0.30),
        "sinkhorn": flt(r"'--sinkhorn',\s*'([0-9.]+)'", 0.30), "sinkhorn_mix": flt(r"'--sinkhorn_target_mix',\s*'([0-9.]+)'", 0.35),
        "has_closeness": "priority = mass * closeness" in v1_src, "has_ramp": "ramp = np.clip((fraction - 0.30)" in v1_src,
        "has_legacy_mix": "np.log(0.75) + ll, np.log(0.25) + legacy" in v1_src, "has_v1_palign": "Aligned typographic filter probabilities" in code,
        "joint_typo": "any(c in _t for c in ('’', '‘', '“', '”'))" in code,
        "source_counts": {k: len(meta.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources")},
    }


def load_verified_dataset(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    import numpy as np, pandas as pd
    train = pd.read_csv(data_root / "official" / "train.csv", dtype={"id": str})
    labels = sorted(train["model"].unique().tolist())
    if len(labels) != 18 or train["prompt_id"].nunique() != 150:
        raise ValueError(f"Unexpected train geometry: classes={len(labels)}, prompts={train['prompt_id'].nunique()}")
    l2i = {l: i for i, l in enumerate(labels)}
    y, ids, pgroups = train["model"].map(l2i).to_numpy(np.int64), train["id"].tolist(), train.groupby("prompt_id").indices
    readers, fmaps, oof_dir, pb_dir = {}, {}, data_root / "kaushik-honest-oof-l24", data_root / "lumibee-prefixb-full-115"
    for rn in ("q14v5", "q8v5", "ll8v5"):
        z = np.load(oof_dir / f"oof_dump_{rn}.npz", allow_pickle=True)
        if z["ids"].astype(str).tolist() != ids or z["labels"].astype(str).tolist() != labels:
            raise ValueError(f"ID/label mismatch in {rn} OOF dump")
        lp = z["lp"].astype(np.float64)
        if lp.shape != (5, len(ids), 18) or not np.isfinite(lp).all():
            raise ValueError(f"Corrupt/non-finite {rn} OOF tensor: {lp.shape}")
        ll = lp[:, np.arange(len(y)), y]
        fmaps[rn] = {p: int(ll[:, ix].mean(1).argmin()) for p, ix in pgroups.items()}
        readers[rn] = lp[train["prompt_id"].map(fmaps[rn]).to_numpy(np.int64), np.arange(len(y))]
    if not (fmaps["q14v5"] == fmaps["q8v5"] == fmaps["ll8v5"]):
        raise ValueError("Cross-reader 5-fold recovery disagreement in Kaushik OOF dumps")
    if json.loads((pb_dir / "spec.json").read_text(encoding="utf-8")).get("format") != "ntl-prefixb-115-v1":
        raise ValueError("Unexpected PB-115 spec format")
    pb_f = pd.read_csv(pb_dir / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    pb_g = pd.read_csv(pb_dir / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    pb_p = pd.read_parquet(pb_dir / "paired_token_features.parquet").loc[ids]
    if not (len(pb_f) == len(pb_g) == len(pb_p) == len(ids)):
        raise ValueError("PB-115 row count mismatch against official train.csv")
    return {"train": train, "labels": labels, "l2i": l2i, "y": y, "ids": ids, "texts": train["text"].fillna("").astype(str).tolist(),
            "fold_arr": train["prompt_id"].map(fmaps["q14v5"]).to_numpy(np.int64), "readers": readers, "pb_dir": pb_dir, "pb_flash": pb_f, "pb_glm53": pb_g}


def _fit_bundle_evaluator(bundle: dict[str, Any], ds: dict[str, Any], eval_folds: tuple[int, ...], td_p: Path):
    import numpy as np
    from scipy.special import log_softmax
    from sklearn.metrics import balanced_accuracy_score

    warnings.filterwarnings("ignore")
    train, labels, l2i, y, ids, texts, fold_arr = ds["train"], ds["labels"], ds["l2i"], ds["y"], ds["ids"], ds["texts"], ds["fold_arr"]
    info = inspect_bundle_source(bundle, td_p)
    if "v1_stage.py" not in info["mods"] or "pngy_residual.py" not in info["mods"] or info["ll_model"] is None:
        raise ValueError(f"Bundle {bundle['entry'].name} missing executable v1_stage.py / pngy_residual.py / ll_model")
    (td_p / "v1_token_features.py").write_text(
        f"import pandas as pd\n_DF = pd.read_parquet({str(ds['pb_dir'] / 'paired_token_features.parquet')!r})\n"
        f"def extract_paired_score_features(a, b): return _DF\n", encoding="utf-8",
    )
    sys.path.insert(0, str(td_p))
    for m in ("v1_stage", "v1_token_features", "pngy_residual", "sibling_gate"):
        sys.modules.pop(m, None)
    try:
        import pngy_residual, v1_stage
        sg = __import__("sibling_gate") if info["has_exclusion"] else None
        w = info["reader_weights"]
        lp_s1 = log_softmax(sum(w[k] * ds["readers"][k] for k in ("q14v5", "q8v5", "ll8v5")) / (sum(w.values()) or 1.0), axis=1)
        # Zero-leakage training splits (Fold 4 labels NEVER enter dev or background models)
        split_jobs = ([( (4,), (0, 1, 2, 3) ), ( (0, 1), (2, 3) ), ( (2, 3), (0, 1) )] if eval_folds == (CONFIRM_FOLD,)
                      else [((f,), tuple(k for k in (range(5) if len(eval_folds) == 5 else DEV_FOLDS) if k != f)) for f in eval_folds])
        ll18_all, llm3_all, res_models = np.zeros((len(ids), 18), np.float64), np.zeros((len(ids), 18), np.float64), {}
        for ev_fs, tr_fs in split_jobs:
            tr_idx, ev_idx = np.flatnonzero(np.isin(fold_arr, tr_fs)), np.flatnonzero(np.isin(fold_arr, ev_fs))
            tr_csv = td_p / f"tr_{'_'.join(map(str, ev_fs))}.csv"
            train.iloc[tr_idx].to_csv(tr_csv, index=False)
            ev_ids = [ids[i] for i in ev_idx]
            fte = {"flash": ds["pb_flash"].loc[ev_ids], "glm53": ds["pb_glm53"].loc[ev_ids]}
            ll18, llm3 = v1_stage.fit_and_predict_pb115(str(ds["pb_dir"]), str(tr_csv), fte, ev_ids, None, None, labels)
            if info["has_legacy_mix"]:
                leg = v1_stage.member_logp(info["ll_model"], fte, ev_ids)[:, [info["ll_model"]["classes"].index(c) for c in labels]]
                ll18 = np.logaddexp(np.log(0.75) + ll18, np.log(0.25) + leg)
            ll18_all[ev_idx], llm3_all[ev_idx] = ll18, llm3
            rm = pngy_residual.Residual(labels).fit(train.iloc[tr_idx]["text"].fillna("").astype(str), train.iloc[tr_idx]["model"])
            for f in ev_fs:
                res_models[f] = rm
        lex_cache: dict[int | None, Any] = {}
        if sg is not None:
            for rf in (*eval_folds, None):
                ref_m = (fold_arr != CONFIRM_FOLD) if (rf is None or rf == CONFIRM_FOLD) else ((fold_arr != rf) & (fold_arr != CONFIRM_FOLD))
                _, lex_cache[rf] = sg.lex_repr([texts[i] for i in np.flatnonzero(ref_m)], texts)
    finally:
        if str(td_p) in sys.path:
            sys.path.remove(str(td_p))

    glm_idx, fam_arr = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")], np.asarray([l.split("-")[0] for l in labels])
    spaced_no = np.array([l not in SPACED_OK for l in labels])
    no_curly = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    no_gem = np.array([l.startswith("gemini-") for l in labels])

    def _run_batch(g_idx: np.ndarray, ref_fold: int | None) -> np.ndarray:
        tr_m = (fold_arr != CONFIRM_FOLD) if (ref_fold is None or ref_fold == CONFIRM_FOLD) else ((fold_arr != ref_fold) & (fold_arr != CONFIRM_FOLD))
        P, Q = np.exp(lp_s1[g_idx]), np.exp(lp_s1[g_idx])
        marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
        prior = np.bincount(y[tr_m], minlength=18).astype(np.float64) + 1.0; prior /= prior.sum()
        tgt = np.clip((1.0 - info["sinkhorn_mix"]) * marg + info["sinkhorn_mix"] * prior, 1e-6, None); tgt /= tgt.sum()
        for _ in range(100):
            Q *= (len(Q) * tgt[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
            Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
        zl = log_softmax((1.0 - info["sinkhorn"]) * np.log(P + 1e-12) + info["sinkhorn"] * np.log(Q + 1e-12), axis=1)
        prob = np.exp(zl); mass = prob[:, glm_idx].sum(1)
        if info["has_closeness"]:
            bg, ng = prob[:, glm_idx].max(1), np.ones(18, bool); ng[glm_idx] = False
            rv = np.maximum(prob[:, glm_idx].min(1), prob[:, ng].max(1))
            order = np.argsort(-(mass * np.minimum(bg, rv) / np.maximum(bg, rv)), kind="stable")
        else:
            order = np.argsort(-mass, kind="stable")
        sel = np.sort(order[: max(1, min(len(g_idx), int(len(g_idx) * info["max_cover"])))])
        sel_g = g_idx[sel]
        delta, cal = v1_stage.compute_hybrid_delta(zl, ll18_all[sel_g], labels, info["ll_model"]["W"], info["ll_model"]["entropy_ref"],
                                                   hybrid_alpha=info["hybrid_alpha"], ll_m3_override=llm3_all[sel_g])
        if info["has_ramp"]:
            pos = np.empty(len(g_idx), int); pos[order] = np.arange(len(g_idx))
            ramp = np.clip((pos[sel] / len(g_idx) - 0.30) / 0.10, 0.0, 1.0)
            if np.any(ramp):
                delta = delta + 0.10 * ramp[:, None] * (cal["w3"] * llm3_all[sel_g] - cal["w18"] * ll18_all[sel_g])
        zl_post = zl.copy(); zl_post[sel] = zl[sel] + delta
        b_texts = [texts[i] for i in g_idx]
        if ref_fold is not None:
            refined_lp = res_models[ref_fold].predict_log_probability(zl, b_texts)
        else:
            refined_lp = np.empty_like(zl)
            for f_u in np.unique(fold_arr[g_idx]):
                m_f = np.flatnonzero(fold_arr[g_idx] == f_u)
                refined_lp[m_f] = res_models[int(f_u)].predict_log_probability(zl[m_f], [b_texts[j] for j in m_f])
        ref_p, cur_p = np.asarray(labels)[refined_lp.argmax(1)], np.asarray(labels)[zl_post.argmax(1)]
        v1_m = np.isin(cur_p, ["glm-5.3", "glm-5.3-flash"]) | (np.isin(zl.argmax(1), glm_idx) & (~np.isin(zl_post.argmax(1), glm_idx)))
        adj, dpost = refined_lp.copy(), zl_post - zl
        for pref in ("claude-", "gpt-", "gemini-"):
            grp = np.flatnonzero([l.startswith(pref) for l in labels]); wth = dpost[:, grp]
            adj[:, grp] += 0.55 * np.clip(wth - wth.mean(1, keepdims=True), -3.0, 3.0)
        top = np.sort(refined_lp, axis=1)
        keep = (fam_arr[refined_lp.argmax(1)] == fam_arr[adj.argmax(1)]) & ((top[:, -1] - top[:, -2]) < 0.8)
        ref_p[keep] = np.asarray(labels)[adj.argmax(1)[keep]]
        cur_p = np.where(v1_m, cur_p, ref_p)
        Pf = np.exp(refined_lp - refined_lp.max(1, keepdims=True)); Pf /= Pf.sum(1, keepdims=True)
        if info["has_v1_palign"]:
            pp = np.exp(zl_post - zl_post.max(1, keepdims=True)); pp /= pp.sum(1, keepdims=True); Pf[sel] = pp[sel]
        for i_, t_ in enumerate(b_texts):
            hs, he = " — " in t_, "—" in t_
            hc = any(c in t_ for c in ("’", "‘", "“", "”")) if info["joint_typo"] else ("’" in t_)
            if (hs and cur_p[i_] not in SPACED_OK) or (hc and (cur_p[i_].startswith("claude-") or cur_p[i_].startswith("glm-"))) or (he and cur_p[i_].startswith("gemini-")):
                mk = Pf[i_].copy()
                if hs: mk[spaced_no] = 0.0
                if hc: mk[no_curly] = 0.0
                if he: mk[no_gem] = 0.0
                if mk.sum() > 0:
                    Pf[i_] = mk / mk.sum(); cur_p[i_] = labels[Pf[i_].argmax()]
        if sg is not None and len(g_idx) >= 2:
            _, first, counts = np.unique([t.strip() for t in b_texts], return_index=True, return_counts=True)
            uk = first[counts == 1]
            if len(uk) >= 2:
                q_sub = [m[g_idx[uk]] for m in lex_cache[ref_fold]]
                G = sg.evidence_graph(sg.link_matrix(q_sub, sg.LINK_PARAMS))
                if G.nnz:
                    lp_c = np.log(np.maximum(Pf, 1e-15))
                    bi = np.asarray([l2i[p] for p in cur_p])
                    sc = sg.parent_unary(lp_c, lp_c, bi, bi, labels, b_texts, v1_m)
                    cur_p = cur_p.copy(); cur_p[uk] = np.asarray(labels)[sg.competition(sc[uk], G, sg.COLLISION_CONFIG[0], sg.COLLISION_CONFIG[1])]
        return np.array([l2i[p] for p in cur_p], dtype=np.int64)

    ev_all = np.flatnonzero(np.isin(fold_arr, eval_folds))
    full_p, full_fb, uniqs = np.full(len(ids), -1, np.int64), {}, []
    for f in eval_folds:
        ev = np.flatnonzero(fold_arr == f); pr = _run_batch(ev, f); full_p[ev] = pr
        full_fb[str(f)] = round(float(balanced_accuracy_score(y[ev], pr)), 6)
        uniqs.extend(train.iloc[ev].assign(pred=pr).groupby("prompt_id")["pred"].nunique().tolist())
    full_ba, mean_uniq = round(float(balanced_accuracy_score(y[ev_all], full_p[ev_all])), 6), round(float(np.mean(uniqs)), 4)

    def _eval_seeds(seeds: tuple[int, ...], prev: dict[str, Any] | None = None) -> dict[str, Any]:
        sp_s = dict(prev["sparse_k1_4_by_seed"]) if prev else {}
        k1_s = dict(prev["singleton_k1_by_seed"]) if prev else {}
        mx_s = dict(prev["mixed_753053_by_seed"]) if prev else {}
        f_acc = {f: [] for f in eval_folds}
        for sd in seeds:
            if str(sd) in sp_s:
                continue
            rng = np.random.default_rng(sd)
            sp_p, k1_p, mx_p = np.full(len(ids), -1, np.int64), np.full(len(ids), -1, np.int64), np.full(len(ids), -1, np.int64)
            for f in eval_folds:
                ev = np.flatnonzero(fold_arr == f)
                sp_bs, k1_bs = [[] for _ in SPARSE_PLAN], [[] for _ in range(18)]
                for ix in train.iloc[ev].groupby("prompt_id").indices.values():
                    perm, cur = rng.permutation(ev[ix]), 0
                    for bi, ksz in enumerate(SPARSE_PLAN):
                        sp_bs[bi].extend(perm[cur:cur + ksz].tolist()); cur += ksz
                    for bi, gi in enumerate(perm):
                        k1_bs[bi].append(int(gi))
                for b in sp_bs:
                    if b: ba = np.array(b, np.int64); sp_p[ba] = _run_batch(ba, f)
                for b in k1_bs:
                    if b: ba = np.array(b, np.int64); k1_p[ba] = _run_batch(ba, f)
                f_acc[f].append(float(balanced_accuracy_score(y[ev], sp_p[ev])))
            sp_s[str(sd)] = round(float(balanced_accuracy_score(y[ev_all], sp_p[ev_all])), 6)
            k1_s[str(sd)] = round(float(balanced_accuracy_score(y[ev_all], k1_p[ev_all])), 6)
            bg = np.flatnonzero(~np.isin(fold_arr, eval_folds))
            pool = np.concatenate([ev_all, bg]) if (len(eval_folds) == 1 and len(bg)) else ev_all
            plist = sorted(train.iloc[pool]["prompt_id"].unique().tolist())
            ks = rng.permutation([MIXED_K_CYCLE[i % len(MIXED_K_CYCLE)] for i in range(len(plist))])
            pidx, b0, b1 = train.iloc[pool].groupby("prompt_id").indices, [], []
            for pid, k0 in zip(plist, ks):
                perm = rng.permutation(pool[pidx[pid]]); b0.extend(perm[:k0].tolist()); b1.extend(perm[k0:].tolist())
            for b in (b0, b1):
                ba = np.array(b, np.int64); pr_b = _run_batch(ba, None)
                mev = np.isin(fold_arr[ba], eval_folds); mx_p[ba[mev]] = pr_b[mev]
            mx_s[str(sd)] = round(float(balanced_accuracy_score(y[ev_all], mx_p[ev_all])), 6)
        sfm = {str(f): round(float(np.mean(f_acc[f])), 6) if f_acc[f] else (prev["sparse_by_fold_mean"][str(f)] if prev else 0.0) for f in eval_folds}
        return {"full_k18": full_ba, "full_by_fold": full_fb, "mean_uniq_pred_per_prompt_k18": mean_uniq,
                "sparse_k1_4_by_seed": sp_s, "singleton_k1_by_seed": k1_s, "mixed_753053_by_seed": mx_s,
                "sparse_by_fold_mean": sfm, "static_risks": info["static_risks"], "source_counts": info["source_counts"],
                "params": {k: info[k] for k in ("reader_weights", "hybrid_alpha", "max_cover", "sinkhorn", "sinkhorn_mix",
                                                "has_closeness", "has_ramp", "has_legacy_mix", "has_v1_palign", "joint_typo", "has_exclusion")}}
    return _eval_seeds


def _stats(vals: list[float]) -> dict[str, float]:
    m = sum(vals) / len(vals)
    return {"mean": round(m, 6), "std": round((sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5, 6), "min": round(min(vals), 6), "max": round(max(vals), 6)}


def should_expand_seeds(cand: dict[str, Any], anchor: dict[str, Any], threshold: float = 0.005) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for k in ("sparse_k1_4_by_seed", "mixed_753053_by_seed"):
        ds = [cand[k][s] - anchor[k][s] for s in cand[k]]
        if abs(sum(ds) / len(ds)) >= threshold:
            reasons.append(f"{k}:|delta|={abs(sum(ds)/len(ds)):.4f}>={threshold}")
        if any(d > 1e-9 for d in ds) and any(d < -1e-9 for d in ds):
            reasons.append(f"{k}:seed_sign_disagreement")
    if abs(cand["full_k18"] - anchor["full_k18"]) >= threshold:
        reasons.append(f"full_k18:|delta|={abs(cand['full_k18']-anchor['full_k18']):.4f}>={threshold}")
    fds = [cand["sparse_by_fold_mean"][f] - anchor["sparse_by_fold_mean"][f] for f in cand["sparse_by_fold_mean"]]
    if len(fds) > 1 and any(d > 1e-9 for d in fds) and any(d < -1e-9 for d in fds):
        reasons.append("fold_sign_disagreement")
    return bool(reasons), reasons


def judge_advisory(cand: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    sp_c, sp_a = list(cand["sparse_k1_4_by_seed"].values()), list(anchor["sparse_k1_4_by_seed"].values())
    k1_c, k1_a = list(cand["singleton_k1_by_seed"].values()), list(anchor["singleton_k1_by_seed"].values())
    mx_c, mx_a = list(cand["mixed_753053_by_seed"].values()), list(anchor["mixed_753053_by_seed"].values())
    sp_d, mx_d = [c - a for c, a in zip(sp_c, sp_a)], [c - a for c, a in zip(mx_c, mx_a)]
    d_full, d_sp, d_k1, d_mx = round(cand["full_k18"] - anchor["full_k18"], 6), round(sum(sp_d) / len(sp_d), 6), round((sum(k1_c) - sum(k1_a)) / len(k1_c), 6), round(sum(mx_d) / len(mx_d), 6)
    infl_c, infl_a = round(cand["full_k18"] - sum(sp_c) / len(sp_c), 6), round(anchor["full_k18"] - sum(sp_a) / len(sp_a), 6)
    ex_infl = round(infl_c - infl_a, 6)
    pos, neg = sum(1 for d in sp_d if d > 1e-9), sum(1 for d in sp_d if d < -1e-9)
    warns = [msg for cond, msg in (
        (d_sp < -0.003, f"sparse_k1_4_regression ({d_sp:+.4f} < -0.003 vs 0.729)"),
        (d_mx < -0.003, f"mixed_753053_regression ({d_mx:+.4f} < -0.003 vs 0.729)"),
        (d_k1 < -0.003, f"singleton_k1_regression ({d_k1:+.4f} < -0.003 vs 0.729)"),
        (infl_c > 0.025 or ex_infl > 0.020, f"bijection_inflation_collapse (Full-Sparse={infl_c:+.4f}, excess={ex_infl:+.4f})"),
        (cand["mean_uniq_pred_per_prompt_k18"] > 14.5, f"bijection_overdispersion (uniq_pred/prompt={cand['mean_uniq_pred_per_prompt_k18']:.2f} > 14.5)"),
        (min(sp_d) < -0.005 or min(mx_d) < -0.005, f"worst_seed_drop (min_sp={min(sp_d):+.4f}, min_mx={min(mx_d):+.4f})"),
        ("internet_enabled_in_metadata" in cand.get("static_risks", []), "internet_enabled_in_metadata"),
    ) if cond]
    return {
        "verdict": "WARN" if warns else "PASS", "advisory_only": True, "reasons": warns or ["all_regimes_stable_against_0729_anchor"],
        "deltas_vs_anchor": {"full_k18": d_full, "sparse_k1_4": d_sp, "singleton_k1": d_k1, "mixed_753053": d_mx},
        "regime_stats": {"full_k18": cand["full_k18"], "sparse_k1_4": _stats(sp_c), "singleton_k1": _stats(k1_c), "mixed_753053": _stats(mx_c)},
        "full_minus_sparse_gap": infl_c, "anchor_full_minus_sparse_gap": infl_a, "excess_bijection_inflation": ex_infl,
        "worst_slice_ba": round(min(cand["full_k18"], min(sp_c), min(k1_c), min(mx_c)), 6),
        "seed_direction_consistency": round(max(pos, neg, len(sp_d) - pos - neg) / len(sp_d), 4),
    }


def record_confirm_ledger(ledger_path: Path, batch_id: str, candidate_id: str, bundle_sha256: str, entry_sha256: str,
                          split_tag: str, summary: dict[str, Any], *, max_per_batch: int = 2, warn_total: int = 10) -> dict[str, Any]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {"schema_version": "1.0", "anchor_ref": ANCHOR_REF, "entries": []}
    entries: list[dict[str, Any]] = ledger.setdefault("entries", [])
    b_shas = {e["bundle_sha256"] for e in entries if e.get("batch_id") == batch_id}
    if bundle_sha256 not in b_shas and len(b_shas) >= max_per_batch:
        raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")
    entries.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "batch_id": batch_id, "candidate_id": candidate_id,
                    "bundle_sha256": bundle_sha256, "entry_sha256": entry_sha256, "split": split_tag, "verdict": summary["verdict"],
                    "deltas_vs_anchor": summary["deltas_vs_anchor"], "regime_stats": summary["regime_stats"], "full_minus_sparse_gap": summary["full_minus_sparse_gap"]})
    ledger["total_confirmations"] = len(entries)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"total_confirmations": len(entries), "batch_distinct_count": len(b_shas | {bundle_sha256}), "max_per_batch": max_per_batch, "overuse_warning": len(entries) >= warn_total}


def format_plain_report(rep: dict[str, Any]) -> str:
    j, st, dl = rep["judgment"], rep["judgment"]["regime_stats"], rep["judgment"]["deltas_vs_anchor"]
    lines = [
        f"【Name That LLM 稳定性确认（纯辅助，不自动提交）】结论: {j['verdict']}",
        f"- 候选: {rep['candidate_id']} | entry_sha256={rep['candidate_entry_sha256'][:12]} | 基准锚点: 0.729 ({ANCHOR_REF})",
        f"- 模式: {rep['mode']} (folds={rep['eval_folds']}) | 种子数: {len(rep['seeds_used'])} (扩跑={rep['expanded_seeds']})",
        f"- Full(k=18): {st['full_k18']:.4f} (Δ={dl['full_k18']:+.4f}) | Sparse(k=1..4): {st['sparse_k1_4']['mean']:.4f}±{st['sparse_k1_4']['std']:.4f} (Δ={dl['sparse_k1_4']:+.4f})",
        f"- Singleton(k=1): {st['singleton_k1']['mean']:.4f}±{st['singleton_k1']['std']:.4f} (Δ={dl['singleton_k1']:+.4f}) | Mixed(#753053): {st['mixed_753053']['mean']:.4f}±{st['mixed_753053']['std']:.4f} (Δ={dl['mixed_753053']:+.4f})",
        f"- 满题虚高差(Full-Sparse): {j['full_minus_sparse_gap']:+.4f} (超额={j['excess_bijection_inflation']:+.4f}) | 种子方向一致率: {j['seed_direction_consistency']:.0%}",
        f"- 判定原因: {'; '.join(j['reasons'])}",
    ]
    if rep.get("ledger"):
        lg = rep["ledger"]
        lines.append(f"- 确认集台账: 累计 {lg['total_confirmations']} 次 | 本批 {lg['batch_distinct_count']}/{lg['max_per_batch']}"
                     + (" [警戒：确认集已使用>=10次，谨防过拟合！]" if lg["overuse_warning"] else ""))
    return "\n".join(lines)


def run_confirmation(
    candidate_path: Path, *, mode: str = "dev", batch_id: str = "default", candidate_id: str = "",
    anchor_path: Path = DEFAULT_ANCHOR_PATH, data_root: Path = DEFAULT_DATA_ROOT, ledger_path: Path = DEFAULT_LEDGER_PATH,
    init_seeds: int = 3, expand_seeds: int = 7, max_per_batch: int = 2, verify_anchor_sha: bool = True,
) -> dict[str, Any]:
    if mode not in ("dev", "confirm", "all"):
        raise ValueError(f"Unknown mode {mode!r}; expected dev, confirm, or all")
    cand_b, anc_b = resolve_candidate_bundle(candidate_path), resolve_candidate_bundle(anchor_path)
    if verify_anchor_sha and anc_b["entry_sha256"] != ANCHOR_SHA256:
        raise ValueError(f"Anchor 0.729 SHA-256 mismatch: expected {ANCHOR_SHA256}, got {anc_b['entry_sha256']}")
    if mode == "confirm" and ledger_path.is_file():
        b_shas = {e["bundle_sha256"] for e in json.loads(ledger_path.read_text(encoding="utf-8")).get("entries", []) if e.get("batch_id") == batch_id}
        if cand_b["bundle_sha256"] not in b_shas and len(b_shas) >= max_per_batch:
            raise RuntimeError(f"Holdout confirm quota exceeded for batch '{batch_id}': {len(b_shas)}/{max_per_batch}")
    eval_folds = (CONFIRM_FOLD,) if mode == "confirm" else (DEV_FOLDS if mode == "dev" else (0, 1, 2, 3, 4))
    ds, seeds_init = load_verified_dataset(data_root), SEED_POOL[: max(1, min(init_seeds, len(SEED_POOL)))]
    same = cand_b["bundle_sha256"] == anc_b["bundle_sha256"]
    with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_c:
        eval_a = _fit_bundle_evaluator(anc_b, ds, eval_folds, Path(td_a))
        eval_c = eval_a if same else _fit_bundle_evaluator(cand_b, ds, eval_folds, Path(td_c))
        anc_res = eval_a(seeds_init); cand_res = anc_res if same else eval_c(seeds_init)
        expand, exp_reasons = should_expand_seeds(cand_res, anc_res)
        seeds_used = SEED_POOL[: min(expand_seeds, len(SEED_POOL))] if (expand and expand_seeds > len(seeds_init)) else seeds_init
        if len(seeds_used) > len(seeds_init):
            anc_res = eval_a(seeds_used, anc_res); cand_res = anc_res if same else eval_c(seeds_used, cand_res)
    judgment, cid = judge_advisory(cand_res, anc_res), candidate_id or cand_b["entry"].stem
    ledger_info = record_confirm_ledger(ledger_path, batch_id, cid, cand_b["bundle_sha256"], cand_b["entry_sha256"],
                                        f"fold_{CONFIRM_FOLD}", judgment, max_per_batch=max_per_batch) if mode == "confirm" else None
    rep = {"schema_version": "1.0", "advisory_only": True, "mode": mode, "eval_folds": list(eval_folds),
           "candidate_id": cid, "candidate_path": str(cand_b["entry"]), "candidate_entry_sha256": cand_b["entry_sha256"],
           "candidate_bundle_sha256": cand_b["bundle_sha256"], "anchor_ref": ANCHOR_REF, "anchor_public_lb": ANCHOR_PUBLIC_LB,
           "anchor_entry_sha256": anc_b["entry_sha256"], "seeds_used": list(seeds_used), "expanded_seeds": expand,
           "expansion_reasons": exp_reasons, "candidate_metrics": cand_res, "anchor_metrics": anc_res, "judgment": judgment, "ledger": ledger_info}
    rep["plain_summary"] = format_plain_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Advisory-only Name That LLM stability & holdout confirmation tool.")
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--mode", choices=("dev", "confirm", "all"), default="dev")
    ap.add_argument("--batch-id", default="default")
    ap.add_argument("--candidate-id", default="")
    ap.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR_PATH)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--init-seeds", type=int, default=3)
    ap.add_argument("--expand-seeds", type=int, default=7)
    ap.add_argument("--max-per-batch", type=int, default=2)
    ap.add_argument("--output-json", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = run_confirmation(a.candidate, mode=a.mode, batch_id=a.batch_id, candidate_id=a.candidate_id, anchor_path=a.anchor,
                           data_root=a.data_root, ledger_path=a.ledger, init_seeds=a.init_seeds, expand_seeds=a.expand_seeds, max_per_batch=a.max_per_batch)
    if a.output_json:
        a.output_json.parent.mkdir(parents=True, exist_ok=True)
        a.output_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(rep["plain_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
