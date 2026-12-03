"""Late Kaggle public LB writeback and primary-account promotion TCB guard."""
from __future__ import annotations
import json, math, os, re, time
from pathlib import Path
from typing import Any, Dict, List, Optional

class MainAccountPromotionError(ValueError):
    """Fail-closed guard blocking unsafe promotion to the primary Kaggle account."""

def _num(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return None if isinstance(val, bool) or not math.isfinite(f) else f
    except (TypeError, ValueError):
        return None
def _verdict(score: float, base: Optional[float], direction: str = "max") -> str:
    if base is None: return "scored"
    diff = (base - score) if (direction or "max").strip().lower() == "min" else (score - base)
    return "gain" if diff > 1e-12 else ("discredited" if diff < -1e-12 else "tied")
def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
def _match_rows(rows: List[Dict[str, Any]], rec: Dict[str, Any], by_comp: bool) -> List[Dict[str, Any]]:
    hits = [r for r in rows if isinstance(r, dict) and rec["ref"] and str(r.get("submission_ref") or "").strip() == rec["ref"]]
    if hits or not rec["kern"]: return hits
    tk = rec["kern"].lower()
    return [r for r in rows if isinstance(r, dict) and (rk := str(r.get("kernel") or r.get("kernel_ref") or r.get("kernel_slug") or "").strip().lower()) and (rk == tk or rk.split("/")[-1] == tk.split("/")[-1]) and (not rec["kver"] or str(r.get("kernel_version") or "").strip() == rec["kver"]) and (not by_comp or not rec["comp"] or str(r.get("competition") or "").strip().lower() == rec["comp"].lower()) and (by_comp or not rec["acct"] or not (ow := str(r.get("kaggle_owner") or r.get("account") or r.get("account_name") or "").strip().lower()) or ow == rec["acct"])]

def sync_late_public_scores(receipts: List[Dict[str, Any]], *, mid_ledger_path: Optional[Path] = None, harvest_jobs_path: Optional[Path] = None, tree_path: Optional[Path] = None, baseline_score: Optional[float] = None, direction: str = "max") -> Dict[str, Any]:
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    norm = [{"ref": str(r.get("submission_ref") or "").strip(), "score": sc, "base": base, "verdict": _verdict(sc, base, str(r.get("direction") or direction or "max")), "comp": str(r.get("competition") or "").strip(), "acct": str(r.get("account") or r.get("kaggle_owner") or "").strip().lower(), "kern": str(r.get("kernel") or r.get("kernel_ref") or r.get("kernel_slug") or "").strip(), "kver": "" if r.get("kernel_version") in (None, "") else str(r["kernel_version"]).strip(), "cand": str(r.get("candidate_id") or "").strip(), "scored_at": sa, "date": str(r.get("date") or sa[:10])} for r in receipts if (sc := _num(r.get("public_score"))) is not None for base in [_num(r["baseline_score"]) if r.get("baseline_score") is not None else _num(baseline_score)] for sa in [str(r.get("scored_at") or "").strip() or now_iso]]
    counts: Dict[str, Any] = {"mid_ledger_updated": 0, "harvest_jobs_updated": 0, "tree_updated": 0}
    for kind, path, key_name, by_comp in (("mid_ledger_updated", mid_ledger_path, "items", False), ("harvest_jobs_updated", harvest_jobs_path, "jobs", True)):
        if path is None or not Path(path).is_file(): continue
        p, changed, data = Path(path), False, json.loads(Path(path).read_text(encoding="utf-8"))
        raw = data.get(key_name) if isinstance(data, dict) else None
        rows = list(raw.values()) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for rec in norm:
            for row in _match_rows(rows, rec, by_comp):
                rec["cand"] = rec["cand"] or str(row.get("candidate_id") or row.get("candidate_record_id") or row.get("candidate") or "").strip()
                keep_ts = row.get("scored_at") if (_num(row.get("public_score")) == rec["score"] and row.get("status") == "scored" and row.get("scored_at")) else rec["scored_at"]
                upd = {"phase": "scored", "public_score": rec["score"], "submission_status": "complete", **({"verdict": rec["verdict"], "discredited": rec["verdict"] == "discredited"} if by_comp else {"status": "scored", "scored_at": keep_ts}), **({"submission_ref": rec["ref"]} if rec["ref"] else {})}
                if any(row.get(k) != v for k, v in upd.items()):
                    row.update(upd)
                    changed, counts[kind] = True, counts[kind] + 1
        if changed: _atomic_write(p, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    if tree_path is not None and norm:
        tp, changed, hdr, lines = Path(tree_path), False, "## Late Public LB Writebacks", (Path(tree_path).read_text(encoding="utf-8").splitlines() if Path(tree_path).is_file() else [])
        for rec in norm:
            key = f"ref `{rec['ref']}`" if rec["ref"] else f"{rec['kern']}@v{rec['kver']}"
            kv = f"{rec['kern']}@v{rec['kver']}" if (rec["kern"] and rec["kver"]) else (rec["kern"] or "n/a")
            bstr, dstr = (f"{rec['base']:.6g}", f"{rec['score'] - rec['base']:+.6g}") if rec["base"] is not None else ("n/a", "n/a")
            tag = "[DISCREDITED] regressed" if rec["verdict"] == "discredited" else ("[CONFIRMED_GAIN] improved" if rec["verdict"] == "gain" else f"[{rec['verdict'].upper()}]")
            entry = f"- {rec['date']} | {rec['cand'] or 'unknown'} | {kv} | {key} | public={rec['score']:.6g} | baseline={bstr} | delta={dstr} | {tag}"
            idx = next((i for i, ln in enumerate(lines) if key in ln), None)
            if idx is None:
                lines.extend((["", hdr] if (lines and lines[-1].strip()) else [hdr]) if hdr not in lines else [])
                lines.append(entry)
                changed, counts["tree_updated"] = True, counts["tree_updated"] + 1
            elif lines[idx] != entry:
                lines[idx], changed, counts["tree_updated"] = entry, True, counts["tree_updated"] + 1
        if changed: _atomic_write(tp, "\n".join(lines).rstrip() + "\n")
    return {**counts, "discredited_refs": [r["ref"] for r in norm if r["verdict"] == "discredited" and r["ref"]], "gain_refs": [r["ref"] for r in norm if r["verdict"] == "gain" and r["ref"]]}

def validate_main_account_promotion(candidate: Dict[str, Any], *, target_account: str = "zhitaoz", primary_account: str = "zhitaoz", baseline_score: Optional[float] = None, direction: str = "max", scored_record: Optional[Dict[str, Any]] = None, tree_path: Optional[Path] = None, calibration_mode: bool = False) -> Dict[str, Any]:
    tgt, pri = str(target_account or "").strip().lower(), str(primary_account or "zhitaoz").strip().lower()
    if tgt and pri and tgt != pri and calibration_mode: return {"allowed": True, "mode": "pool_calibration", "target_account": tgt}
    markers = " ".join(str(candidate.get(k) or "") for k in ("tier", "status", "calibration_status", "verdict", "tags", "note", "label")).lower()
    if "pending_verify" in markers or "calibrate_first" in markers: raise MainAccountPromotionError("blocked_unverified: pending_verify / CALIBRATE_FIRST cannot promote to primary account")
    if "[discredited]" in markers or candidate.get("discredited") is True or str(candidate.get("verdict") or "").strip().lower() == "discredited": raise MainAccountPromotionError("blocked_discredited: candidate is marked [DISCREDITED]")
    if tree_path is not None and Path(tree_path).is_file():
        ids = [x for x in (str(candidate.get(k) or "").strip() for k in ("submission_ref", "candidate_id", "artifact_fingerprint")) if x] + ([f"{candidate['kernel']}@v{candidate['kernel_version']}"] if candidate.get("kernel") and candidate.get("kernel_version") not in (None, "") else [])
        if ids and any("[discredited]" in ln.lower() and any(re.search(rf"(?<![A-Za-z0-9_:-]){re.escape(tok)}(?![A-Za-z0-9_:-])", ln) for tok in ids) for ln in Path(tree_path).read_text(encoding="utf-8").splitlines()): raise MainAccountPromotionError("blocked_discredited_in_tree: marked [DISCREDITED] in TREE.md")
    rec = scored_record if isinstance(scored_record, dict) else (candidate.get("scored_record") if isinstance(candidate.get("scored_record"), dict) else None)
    pub = _num(rec.get("public_score")) if (rec and rec.get("public_score") is not None) else _num(candidate.get("public_score"))
    base = _num(baseline_score if baseline_score is not None else candidate.get("primary_public", candidate.get("baseline_score")))
    rdir = str(direction or candidate.get("direction") or "max").strip().lower()
    if pub is None: raise MainAccountPromotionError("blocked_missing_public_score: numeric Kaggle public_score required")
    if base is None or _verdict(pub, base, rdir) != "gain": raise MainAccountPromotionError(f"blocked_not_beating_baseline: {pub:.6g} vs {base} ({rdir})")
    for k in ("kernel_version", "artifact_fingerprint", "submission_ref"):
        rv = (rec or {}).get(k) if (rec or {}).get(k) not in (None, "") else candidate.get(f"scored_{k}")
        if rv not in (None, "") and str(candidate.get(k) if candidate.get(k) is not None else "").strip() != str(rv).strip(): raise MainAccountPromotionError(f"blocked_identity_mismatch: {k} mismatch")
    if bool(candidate.get("code_changed")) and (bool(candidate.get("sources_changed")) or any(candidate.get(sk) is not None and (bs := candidate.get(f"baseline_{sk}") if f"baseline_{sk}" in candidate else ((rec or {}).get(sk) if rec else None)) is not None and sorted(map(str, candidate[sk])) != sorted(map(str, bs)) for sk in ("dataset_sources", "model_sources", "kernel_sources"))):
        raise MainAccountPromotionError("blocked_mixed_source_and_code_change: split mirror-repro and algorithm arms")
    return {"allowed": True, "mode": "primary_promotion", "target_account": tgt or pri, "public_score": pub, "baseline_score": base}
