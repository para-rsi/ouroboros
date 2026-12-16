"""Authorized Harvest submission manager, late LB writeback, and main-account TCB promotion guard."""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request
import uuid
import zipfile

from board.config import (
    BUILTIN_KAGGLE_DELIVERY_SRC, BoardConfig, atomic_write_json_secure, finite_float,
    parse_iso_epoch, read_json_dict_tolerant, read_regular_json_dict, with_flock,
)

TERMINAL_JOB_PHASES = frozenset({"scored", "failed", "rejected_quota"})
ACTIVE_JOB_PHASES = frozenset({"queued", "dataset_push", "dataset_wait", "kernel_push", "kernel_wait", "submit_pending", "score_wait"})
_INNER_SUB_NAMES = ("submission.csv", "submission.parquet", "submission.json", "submission.tsv")
_TRANSIENT_ERRS = ("sslerror", "ssleof", "unexpected_eof_while_reading", "proxyerror", "connectionerror", "remotedisconnected", "readtimeout", "connecttimeout", "timeout", "chunkedencodingerror", "temporary failure in name resolution", "502", "503", "504", "connection reset by peer")
_MONOTONIC_KEYS = ("dataset_push_attempted", "dataset_created", "kernel_push_attempted", "submit_attempted", "quota_consumed")
_BAD_STATUS = ("pending", "error", "fail", "cancel", "running", "queued", "wait", "stalled", "timeout", "unknown")
_EXCL_PARTS, _NON_QUOTA_PHASES = frozenset({".git", "__pycache__", ".ipynb_checkpoints", ".DS_Store"}), frozenset({"rejected_quota", "deduped_existing", "dedup_wait"})
_SAFE_BRIDGE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PUBLIC_FIELDS = ("job_id", "bridge_item_id", "competition", "run_id", "run_name", "candidate_id", "tier", "mode", "artifact_path", "artifact_fingerprint", "submission_filename", "kaggle_owner", "phase", "dataset", "kernel", "kernel_version", "submission_ref", "public_score", "submission_status", "error", "last_transient_error", "created_epoch", "updated_epoch")
_BOOL_FIELDS = ("is_kernels_only", "submit_attempted", "kernel_push_attempted", "dataset_push_attempted", "quota_consumed", "quota_uncertain", "unknown_outcome")


class MainAccountPromotionError(ValueError):
    """Fail-closed guard blocking unsafe promotion to the primary Kaggle account."""


def _verdict(score: float, base: Optional[float], direction: str = "max") -> str:
    if base is None:
        return "scored"
    diff = (base - score) if (direction or "max").strip().lower() == "min" else (score - base)
    return "gain" if diff > 1e-12 else ("discredited" if diff < -1e-12 else "tied")


def _is_terminal_scored(rec: Dict[str, Any]) -> bool:
    if finite_float(rec.get("public_score")) is None or str(rec.get("error") or "").strip():
        return False
    sts = [str(rec.get(k) or "").strip().lower() for k in ("status", "submission_status", "phase") if rec.get(k) not in (None, "")]
    return bool(sts) and all(not any(b in s for b in _BAD_STATUS) for s in sts) and any("complete" in s or "scored" in s for s in sts)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp := path.with_name(f".{path.name}.tmp.{os.getpid()}")).write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _hash_stream(h: Any, fh: Any) -> None:
    with fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)


def _pool_accounts(rdirs: Any = None, art: Optional[Path] = None) -> List[Dict[str, Any]]:
    cands = [Path(e).expanduser()] if (e := os.environ.get("RSI_KAGGLE_ACCOUNT_POOL", "").strip()) else []
    dirs = [Path(rd) for rd in (rdirs or []) if rd] + ([p for p in art.resolve().parents if (p / "CONFIG.json").is_file()] if art else [])
    cands.extend(Path(ap).expanduser() for cd in dirs if (ap := ((read_json_dict_tolerant(cd / "CONFIG.json") or {}).get("mid_submissions") or {}).get("account_pool_file")))
    out, seen = [], set()
    for p in cands:
        with contextlib.suppress(OSError):
            if (rp := p.resolve()) not in seen and rp.is_file():
                seen.add(rp)
                out.extend(a for a in ((read_json_dict_tolerant(rp) or {}).get("accounts") or []) if isinstance(a, dict))
    return out


def _resolve_owner(acct: Any, art: Optional[Path] = None, rdirs: Any = None) -> str:
    low = str(acct or "").strip().lower()
    return next((ow for a in _pool_accounts(rdirs, art) if (ow := str(a.get("owner") or "").strip().lower()) and low in (str(a.get("name") or "").strip().lower(), ow)), low)


def _read_kernel_meta(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[bytes], Optional[str]]:
    with contextlib.suppress(Exception):
        if path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                bh = hashlib.sha256()
                for n in sorted(zf.namelist()):
                    if not n.endswith("/") and not any(x in _EXCL_PARTS for x in Path(n).parts):
                        bh.update(n.encode() + b"\0")
                        _hash_stream(bh, zf.open(n))
                        bh.update(b"\0")
                m = next((n for n in zf.namelist() if n.endswith("kernel-metadata.json")), None)
                meta = json.loads(zf.read(m)) if m else None
                cf = str(Path(m).parent / str((meta or {}).get("code_file") or "")).lstrip("./") if m else ""
                return meta, (zf.read(cf) if cf and cf in zf.namelist() else None), bh.hexdigest()
        if path.is_dir():
            kdir = path if (path / "kernel-metadata.json").is_file() else (path / "notebook")
            if (meta := read_json_dict_tolerant(kdir / "kernel-metadata.json")) is not None:
                cf = kdir / str(meta.get("code_file") or "")
                return meta, (cf.read_bytes() if cf.is_file() else None), None
    return None, None, None


def _bundle_fp_and_diff(art: Path) -> Dict[str, Any]:
    h, ar = hashlib.sha256(), art.resolve()
    if art.is_file():
        _hash_stream(h, art.open("rb"))
    elif art.is_dir():
        for p in sorted(ar.rglob("*")):
            if p.is_file() and not any(x in _EXCL_PARTS for x in p.relative_to(ar).parts) and p.resolve().is_relative_to(ar):
                h.update(p.relative_to(ar).as_posix().encode() + b"\0")
                _hash_stream(h, p.open("rb"))
                h.update(b"\0")
    cm, cc, bfp = _read_kernel_meta(art)
    out: Dict[str, Any] = {"artifact_fingerprint": h.hexdigest(), **({"bundle_fingerprint": bfp} if bfp else {})}
    if cm and (par := next((p for p in ar.parents if (p / "CONFIG.json").is_file()), None)):
        sp = ((read_json_dict_tolerant(par / "CONFIG.json") or {}).get("task") or {}).get("startpoint")
        if (bm := _read_kernel_meta(Path(sp) if sp else (par / "selected" / "startpoint.zip")))[0]:
            out["code_changed"], out["sources_changed"] = (cc != bm[1]), any(sorted(map(str, cm.get(k) or [])) != sorted(map(str, bm[0].get(k) or [])) for k in ("dataset_sources", "model_sources", "kernel_sources"))
    return out


def validate_main_account_promotion(candidate: Dict[str, Any], *, target_account: str = "zhitaoz", primary_account: str = "zhitaoz", baseline_score: Optional[float] = None, direction: Optional[str] = None, scored_record: Optional[Dict[str, Any]] = None, tree_path: Optional[Path | str] = None, calibration_mode: bool = False) -> Dict[str, Any]:
    tgt, pri = str(target_account or "").strip().lower(), str(primary_account or "zhitaoz").strip().lower()
    if tgt and pri and tgt != pri and calibration_mode:
        return {"allowed": True, "mode": "pool_calibration", "target_account": tgt}
    mk = " ".join(str(candidate.get(k) or "") for k in ("tier", "status", "calibration_status", "verdict", "tags", "note", "label")).lower()
    if any(k in mk for k in ("pending_verify", "calibrate_first", "[discredited]")) or candidate.get("discredited") is True or str(candidate.get("verdict") or "").strip().lower() == "discredited":
        raise MainAccountPromotionError("blocked_unverified: pending_verify / CALIBRATE_FIRST" if ("pending_verify" in mk or "calibrate_first" in mk) else "blocked_discredited: candidate is marked [DISCREDITED]")
    if tree_path is not None and Path(tree_path).is_file():
        ids = [x for x in (str(candidate.get(k) or "").strip() for k in ("submission_ref", "candidate_id", "artifact_fingerprint")) if x] + ([f"{candidate['kernel']}@v{candidate['kernel_version']}"] if candidate.get("kernel") and candidate.get("kernel_version") not in (None, "") else [])
        dl = 0
        for ln in Path(tree_path).read_text(encoding="utf-8").splitlines():
            if hm := re.match(r"^\s*(#+)\s", ln):
                dl = len(hm.group(1)) if "[discredited]" in ln.lower() else (0 if dl and len(hm.group(1)) <= dl else dl)
            if (dl or "[discredited]" in ln.lower()) and any(re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(t)}(?![A-Za-z0-9_.-]|:[A-Za-z0-9])", ln) for t in ids):
                raise MainAccountPromotionError("blocked_discredited_in_tree: marked [DISCREDITED] in TREE.md")
    rec = scored_record if isinstance(scored_record, dict) else (candidate.get("scored_record") if isinstance(candidate.get("scored_record"), dict) else None)
    pub, base = finite_float((rec or candidate).get("public_score")), finite_float(baseline_score if baseline_score is not None else candidate.get("primary_public", candidate.get("baseline_score")))
    rdir = str(direction or candidate.get("direction") or (rec or {}).get("direction") or "max").strip().lower()
    for bad, msg in ((rec is not None and not _is_terminal_scored(rec), "blocked_unscored_receipt: scored_record not completed"), (pub is None, "blocked_missing_public_score: numeric Kaggle public_score required"), (pub is not None and (base is None or _verdict(pub, base, rdir) != "gain"), f"blocked_not_beating_baseline: {pub} vs {base} ({rdir})"), (rec is not None and rec.get("source") != "type_a_local" and not str(rec.get("artifact_fingerprint") or "").strip(), "blocked_identity_mismatch: candidate identity mismatch against scored record")):
        if bad:
            raise MainAccountPromotionError(msg)
    for k in ("kernel_version", "artifact_fingerprint", "submission_ref"):
        if (rv := (rec or {}).get(k) if (rec or {}).get(k) not in (None, "") else candidate.get(f"scored_{k}")) not in (None, ""):
            alw = {str(candidate.get(k) if candidate.get(k) is not None else "").strip()} | ({str(candidate["bundle_fingerprint"]).strip()} if k == "artifact_fingerprint" and candidate.get("bundle_fingerprint") else set())
            if str(rv).strip() not in alw:
                raise MainAccountPromotionError("blocked_identity_mismatch: candidate identity mismatch against scored record")
    src_diff = any(candidate.get(sk) is not None and (bs := candidate.get(f"baseline_{sk}") if f"baseline_{sk}" in candidate else ((rec or {}).get(sk) if rec else None)) is not None and sorted(map(str, candidate[sk])) != sorted(map(str, bs)) for sk in ("dataset_sources", "model_sources", "kernel_sources"))
    if bool(candidate.get("code_changed")) and (bool(candidate.get("sources_changed")) or src_diff):
        raise MainAccountPromotionError("blocked_mixed_source_and_code_change: split mirror-repro and algorithm arms")
    return {"allowed": True, "mode": "primary_promotion", "target_account": tgt or pri, "public_score": pub, "baseline_score": base}


def _match_rows(rows: List[Any], rec: Dict[str, Any], dc: str, pmap: Dict[str, str]) -> List[Dict[str, Any]]:
    def _ok(r: Dict[str, Any], fb: bool) -> bool:
        rc, rs = str(r.get("competition") or dc or "").strip().lower(), str(r.get("kaggle_owner") or r.get("account") or r.get("account_name") or "").strip().lower()
        rv, rk = str(r.get("kernel_version") or "").strip(), str(r.get("kernel") or r.get("kernel_ref") or r.get("kernel_slug") or "").strip().lower()
        if (rec["comp"] and rc and rc != rec["comp"].lower()) or (rec["acct"] and rs and pmap.get(rs, rs) != pmap.get(rec["acct"], rec["acct"])) or (rec["kver"] and rv and rv != rec["kver"]) or (rec["kern"] and rk and rk != rec["kern"].lower()):
            return False
        return (rk == rec["kern"].lower() and bool(rv) and rv == rec["kver"]) if fb else True

    if hits := [r for r in rows if isinstance(r, dict) and rec["ref"] and str(r.get("submission_ref") or "").strip() == rec["ref"] and _ok(r, False)]:
        return hits
    fb = [r for r in rows if isinstance(r, dict) and not str(r.get("submission_ref") or "").strip() and _ok(r, True)] if (rec["kern"] and "/" in rec["kern"] and rec["kver"]) else []
    return fb if len(fb) == 1 else []


def sync_late_public_scores(receipts: List[Dict[str, Any]], *, mid_ledger_path: Optional[Path | str] = None, harvest_jobs_path: Optional[Path | str] = None, tree_path: Optional[Path | str] = None, baseline_score: Optional[float] = None, direction: Optional[str] = None) -> Dict[str, Any]:
    now_iso, counts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), {"mid_ledger_updated": 0, "harvest_jobs_updated": 0, "tree_updated": 0}
    has_store = any(p is not None and Path(p).is_file() for p in (mid_ledger_path, harvest_jobs_path))
    pmap = {str(a["name"]).strip().lower(): str(a["owner"]).strip().lower() for a in _pool_accounts([Path(mid_ledger_path).parent.parent] if mid_ledger_path else []) if a.get("name") and a.get("owner")}
    norm = []
    for r in receipts:
        if isinstance(r, dict) and _is_terminal_scored(r) and (sc := finite_float(r.get("public_score"))) is not None:
            base, rt = (finite_float(r["baseline_score"]) if r.get("baseline_score") is not None else finite_float(baseline_score)), str(r.get("scored_at") or r.get("date") or "").strip()
            ts = parse_iso_epoch(rt)
            norm.append({"ref": str(r.get("submission_ref") or "").strip(), "score": sc, "base": base, "verdict": _verdict(sc, base, str(r.get("direction") or direction or "max")), "comp": str(r.get("competition") or "").strip(), "acct": str(r.get("account") or r.get("kaggle_owner") or "").strip().lower(), "kern": str(r.get("kernel") or r.get("kernel_ref") or r.get("kernel_slug") or "").strip(), "kver": "" if r.get("kernel_version") in (None, "") else str(r["kernel_version"]).strip(), "cand": str(r.get("candidate_id") or "").strip(), "ts": ts, "has_ts": ts is not None, "scored_at": f"{rt[:10]}T00:00:00Z" if len(rt) == 10 and ts is not None else (rt if ts is not None else now_iso), "date": rt[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", rt) else "", "raw_st": str(r.get("submission_status") or r.get("status") or "").strip(), "matched": False, "stale": False})

    def _patch_json(kind: str, p: Path, kname: str, is_h: bool) -> None:
        data = json.loads(p.read_text(encoding="utf-8"))
        raw = data.get(kname) if isinstance(data, dict) else None
        rows = list(raw.values()) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        dc, changed, hit = str((data.get("competition") if isinstance(data, dict) else "") or ""), False, False
        for rec in norm:
            for row in _match_rows(rows, rec, dc, pmap):
                rts = parse_iso_epoch(row.get("scored_at"))
                if row.get("phase") == "scored" and rts is not None and ((rec["ts"] is not None and rec["ts"] < rts) or (not rec["has_ts"] and finite_float(row.get("public_score")) != rec["score"])):
                    rec["stale"] = True
                    continue
                hit = rec["matched"] = True
                rec["cand"] = rec["cand"] or str(row.get("candidate_id") or row.get("candidate_record_id") or row.get("candidate") or "").strip()
                stv = rec["raw_st"] if "complete" in rec["raw_st"].lower() else (row.get("submission_status") if "complete" in str(row.get("submission_status") or "").lower() else "complete")
                sat = row["scored_at"] if (row.get("phase") == "scored" and row.get("scored_at") and finite_float(row.get("public_score")) == rec["score"] and (rec["ts"] is None or rts is None or rec["ts"] <= rts)) else rec["scored_at"]
                upd = {"phase": "scored", "public_score": rec["score"], "submission_status": stv, "scored_at": sat, "error": None, **({"verdict": rec["verdict"], "discredited": rec["verdict"] == "discredited"} if is_h else {"status": "scored"}), **({"submission_ref": rec["ref"]} if rec["ref"] and not str(row.get("submission_ref") or "").strip() else {})}
                if any(row.get(k) != v for k, v in upd.items()):
                    row.update(upd)
                    changed, counts[kind] = True, counts[kind] + 1
                    if is_h and row.get("outbox_dir") and row.get("bridge_item_id") and (bp := Path(str(row["outbox_dir"])) / "items" / f"{row['bridge_item_id']}.json").is_file():
                        def _ub(bp=bp, rec=rec, stv=stv, sat=sat):
                            if (b := read_json_dict_tolerant(bp)) and b.get("phase") != "scored":
                                _atomic_write_text(bp, json.dumps({**b, "phase": "scored", "public_score": rec["score"], "submission_status": stv, "scored_at": parse_iso_epoch(sat) or time.time(), **({"ref": rec["ref"]} if rec["ref"] and not b.get("ref") else {})}, ensure_ascii=False, indent=2) + "\n")
                        with_flock(bp.with_suffix(".lock"), _ub)
        if changed:
            _atomic_write_text(p, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        if not is_h and p.parent.name == "control" and isinstance(data, dict) and (changed or hit):
            used = sum(1 for it in rows if isinstance(it, dict) and it.get("phase") not in _NON_QUOTA_PHASES and not (it.get("phase") == "failed" and not it.get("quota_consumed")))
            mx, fbp = int(data.get("max_mid") or 0), p.parent.parent / "live" / "MID_FEEDBACK.json"
            fbk = ("task_id", "candidate", "candidate_record_id", "phase", "is_kernels_only", "dataset", "kernel", "kernel_version", "submission_ref", "public_score", "submission_status", "account_name", "account_failovers", "kaggle_owner", "bundle_fingerprint", "deduped_from", "error", "quota_consumed", "updated_epoch")
            body = {"schema_version": 1, "competition": data.get("competition"), "max_mid": mx, "used_mid": used, "remaining_mid": max(0, mx - used), "quota": data.get("quota"), "items": [{k: it.get(k) for k in fbk if it.get(k) is not None or k in ("task_id", "candidate", "phase")} for it in rows if isinstance(it, dict)]}
            if changed or not isinstance(cf := read_json_dict_tolerant(fbp), dict) or {k: v for k, v in cf.items() if k != "updated_epoch"} != body:
                _atomic_write_text(fbp, json.dumps({**body, "updated_epoch": time.time()}, ensure_ascii=False, indent=2) + "\n")

    for kind, path, kn, ih in (("mid_ledger_updated", mid_ledger_path, "items", False), ("harvest_jobs_updated", harvest_jobs_path, "jobs", True)):
        if path is not None and (p := Path(path)).is_file():
            with_flock(p.with_name(f".{p.name}.lock" if ih else "MID_LEDGER.lock"), lambda k=kind, p=p, n=kn, b=ih: _patch_json(k, p, n, b))
    if tree_path is not None and norm:
        tp = Path(tree_path)
        def _patch_tree() -> None:
            hdr, lines = "## Late Public LB Writebacks", (tp.read_text(encoding="utf-8").splitlines() if tp.is_file() else [])
            changed, hidx = False, next((i for i, ln in enumerate(lines) if ln.strip() == hdr), None)
            s0, s1 = (hidx + 1, next((i for i in range(hidx + 1, len(lines)) if lines[i].startswith("## ")), len(lines))) if hidx is not None else (len(lines), len(lines))
            for rec in norm:
                if not rec["ref"] or rec["stale"] or (has_store and not rec["matched"]) or (not has_store and not (rec["cand"] or rec["kern"])):
                    continue
                key = f"ref `{rec['ref']}`"
                idx = next((i for i in range(s0, s1) if key in lines[i]), None)
                pdt = m.group(1) if (idx is not None and (m := re.match(r"^- (\d{4}-\d{2}-\d{2}) \|", lines[idx]))) else ""
                if not has_store and pdt and rec["date"] and rec["date"] < pdt:
                    continue
                kv = f"{rec['kern']}@v{rec['kver']}" if (rec["kern"] and rec["kver"]) else (rec["kern"] or "n/a")
                bs, ds = (f"{rec['base']:.6g}", f"{rec['score'] - rec['base']:+.6g}") if rec["base"] is not None else ("n/a", "n/a")
                tag = "[DISCREDITED] regressed" if rec["verdict"] == "discredited" else ("[CONFIRMED_GAIN] improved" if rec["verdict"] == "gain" else f"[{rec['verdict'].upper()}]")
                ent = f"- {pdt or rec['date'] or now_iso[:10]} | {rec['cand'] or 'unknown'} | {kv} | {key} | public={rec['score']:.6g} | baseline={bs} | delta={ds} | {tag}"
                if idx is not None:
                    if lines[idx] != ent:
                        lines[idx], counts["tree_updated"], changed = ent, counts["tree_updated"] + 1, True
                else:
                    if hidx is None:
                        lines.extend(["", hdr] if (lines and lines[-1].strip()) else [hdr])
                        hidx, s0, s1 = len(lines) - 1, len(lines), len(lines)
                    lines.insert(s1 - 1 if (s1 < len(lines) and s1 > s0 and not lines[s1 - 1].strip()) else s1, ent)
                    s1, counts["tree_updated"], changed = s1 + 1, counts["tree_updated"] + 1, True
            if changed:
                _atomic_write_text(tp, "\n".join(lines).rstrip() + "\n")
        with_flock(tp.with_name(f".{tp.name}.lock"), _patch_tree)
    acc = [r for r in norm if not r["stale"] and (r["matched"] or not has_store)]
    return {**counts, "discredited_refs": [r["ref"] for r in acc if r["verdict"] == "discredited" and r["ref"]], "gain_refs": [r["ref"] for r in acc if r["verdict"] == "gain" and r["ref"]]}


def reconcile_lb_refresh(slug: str, direction: str, lb_res: Dict[str, Any], store: Any) -> None:
    with store._lock:
        rdirs = [d.run_dir for d in store._discovered_by_id.values()]
    recs = [{**s, "competition": slug, "direction": direction} for s in (lb_res.get("recent_submissions") or []) if isinstance(s, dict)]
    mids = [mp for rd in rdirs if (mp := Path(rd) / "control" / "MID_LEDGER.json").is_file() and str((read_json_dict_tolerant(mp) or {}).get("competition") or "").strip().lower() in ("", slug.lower())]
    paccs, rjobs = _pool_accounts([mp.parent.parent for mp in mids]), (list(store._harvest._jobs.values()) if hasattr(store._harvest, "_jobs") else store._harvest.list_jobs(limit=None))
    accts = {str(it.get("kaggle_owner") or it.get("account_name") or "").strip().lower() for mp in mids for it in ((read_json_dict_tolerant(mp) or {}).get("items") or {}).values() if isinstance(it, dict) and str(it.get("phase") or "") != "scored"} | {str(j.get("kaggle_owner") or "").strip().lower() for j in rjobs if j.get("competition") == slug and str(j.get("phase") or "") != "scored"}
    pri = store.config.kaggle_owner.lower()
    for a in sorted(x for x in accts if x and x != pri):
        got = []
        with contextlib.suppress(Exception):
            if store._late_receipts_fetcher:
                got = store._late_receipts_fetcher(slug, a)
            elif (acc := next((x for x in paccs if a in (str(x.get("name") or "").strip().lower(), str(x.get("owner") or "").strip().lower())), None)) and acc.get("token_file") and Path(acc["token_file"]).is_file():
                tok = Path(acc["token_file"]).read_text(encoding="utf-8").strip()
                hdls = [urllib.request.ProxyHandler({"http": store.config.kaggle_proxy_url, "https": store.config.kaggle_proxy_url})] if store.config.kaggle_proxy_url else []
                rows = json.loads(urllib.request.build_opener(*hdls).open(urllib.request.Request(f"https://www.kaggle.com/api/v1/competitions/submissions/list/{slug}?pageSize=50", headers={"Authorization": f"Bearer {tok}"}), timeout=15).read().decode("utf-8"))
                got = [{"submission_ref": str(x.get("ref") or "").strip() or None, "account": str(x.get("submittedBy") or acc.get("owner") or a).strip().lower(), "status": str(x.get("status") or "").strip().lower(), "public_score": finite_float(x.get("publicScore")), "scored_at": str(x.get("date") or "").strip() or None, "date": str(x.get("date") or "")[:10], "kernel": str(x.get("kernel") or x.get("kernelSlug") or "").strip() or None, "kernel_version": x.get("kernelVersion") or x.get("kernel_version")} for x in rows if isinstance(x, dict)]
        recs.extend({**s, "competition": slug, "direction": direction, "account": s.get("account") or a} for s in (got or []) if isinstance(s, dict))
    mpub = finite_float(lb_res.get("my_public"))
    cands = (finite_float(lb_res.get("frozen_baseline")), finite_float(lb_res.get("_prev_my_public")), next((finite_float((j.get("promotion_meta") or {}).get("primary_public")) for j in rjobs if j.get("competition") == slug and str(j.get("phase") or "") != "scored" and finite_float((j.get("promotion_meta") or {}).get("primary_public")) is not None), None), finite_float((getattr(store._benchmarks, "_portfolio_map", {}).get(slug) or {}).get("best_score")), next((finite_float(((read_json_dict_tolerant(mp.parent.parent / "CONFIG.json") or {}).get("mid_submissions") or {}).get("t0_public_score")) for mp in mids), None))
    fbase = next((v for v in cands if v is not None), None if (mpub is not None and any(str(r.get("account") or "").strip().lower() in ("", pri) and finite_float(r.get("public_score")) == mpub for r in recs)) else mpub)
    tdir = Path(getattr(store.config, "competition_memory_dir", "/mnt/disk1/zengzhitao/rsi-lab/memory/competitions")) / slug
    for mp in (mids or [None]):
        store._harvest.reconcile_late_scores(recs, mid_ledger_path=mp, tree_path=(tdir / "TREE.md") if tdir.is_dir() else None, baseline_score=fbase, direction=direction)


def bridge_item_id_for_job(job_id: str) -> str:
    return _SAFE_BRIDGE_RE.sub("-", str(job_id or "").strip()).strip(".-")[:96] or "hv-item"


def read_bridge_item(outbox_dir: Any, bridge_item_id: Any) -> Optional[Dict[str, Any]]:
    rdir, rid = str(outbox_dir or "").strip(), str(bridge_item_id or "").strip()
    return doc if (rdir and rid and isinstance(doc := read_regular_json_dict(Path(rdir) / "items" / f"{bridge_item_id_for_job(rid)}.json"), dict) and doc.get("id")) else None


def _iso_utc(val: Any) -> Optional[str]:
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        with contextlib.suppress(OSError, OverflowError, ValueError):
            return datetime.fromtimestamp(float(val), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def project_bridge_item(row: Dict[str, Any], *, is_kernels_only: bool = False, initial_phase: str = "submit_pending") -> Dict[str, Any]:
    bph = str(row.get("phase") or "queued")
    ds_att, ds_ok = bool(row.get("create_dataset_attempted") or int(row.get("create_dataset_attempts") or 0) > 0), bool(row.get("dataset_confirmed"))
    kr_att, kr_ver, sub_att = bool(row.get("push_kernel_attempted") or int(row.get("push_kernel_attempts") or 0) > 0), row.get("kernel_version"), bool(row.get("submit_attempted"))
    ref, pre_fail, rel = (str(row["ref"]) if row.get("ref") not in (None, "") else None), bool(row.get("failed_pre_create")), bool(row.get("upload_binding_released"))
    ph = (initial_phase if initial_phase in ACTIVE_JOB_PHASES else ("kernel_push" if is_kernels_only else "submit_pending")) if bph == "queued" else (("dataset_wait" if ds_ok else "dataset_push") if bph == "dataset_wait" else (("kernel_wait" if kr_ver else "kernel_push") if bph == "kernel_wait" else ("submit_pending" if bph == "submit" else (("rejected_quota" if row.get("failure") == "rejected_quota" else "failed") if bph == "failed" else (("submit_pending" if (sub_att and not ref) else "failed") if bph == "stalled_timeout" else bph)))))
    q_unc = sub_att and not ref and not pre_fail and not rel
    unk = row.get("blocked_reason") == "legacy_stage_manual_review_required" or q_unc or (ph == "dataset_push" and ds_att and not ds_ok) or (ph == "kernel_push" and kr_att and not kr_ver)
    fail, fdet = str(row.get("failure") or "").strip(), str(row.get("failure_detail") or "").strip()
    err = (f"{fail}: {fdet}" if (fail and fdet and fail not in fdet) else (fdet or fail or None)) if ph in ("failed", "rejected_quota") else None
    trans = next((row.get(k) for k in ("last_poll_error_detail", "last_poll_error", "last_push_error", "last_create_dataset_error", "blocked_reason") if row.get(k)), None)
    return {"phase": ph, "dataset": row.get("dataset_ref"), "dataset_id": row.get("dataset_id"), "dataset_created": ds_ok, "dataset_push_attempted": ds_att, "kernel": row.get("kernel_ref"), "kernel_dir": row.get("kernel_dir"), "kernel_version": kr_ver, "kernel_id": row.get("kernel_id"), "kernel_push_attempted": kr_att, "submission_ref": ref, "submit_message": row.get("message"), "submit_attempted": sub_att, "pre_create_failed": pre_fail, "public_score": row.get("public_score"), "scored_at": _iso_utc(row.get("scored_at")), "submission_status": row.get("submission_status") or ("complete" if ph == "scored" else ("PENDING" if ph == "score_wait" else None)), "quota_consumed": bool(ref), "quota_uncertain": q_unc, "unknown_outcome": unk, "error": err, "last_transient_error": str(trans)[:240] if (trans and ph in ACTIVE_JOB_PHASES) else None}


def _safe_extract_zip(zip_path: Path, dest_dir: Path, members: Optional[List[str]] = None) -> None:
    (dest := dest_dir.resolve()).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in (members if members is not None else zf.namelist()):
            if (info := zf.getinfo(member)).is_dir():
                continue
            if (norm := Path(member)).is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe zip member path: {member}")
            (out := (dest / norm).resolve()).relative_to(dest)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def stage_harvest_artifact(artifact_path: Path, *, is_kernels_only: bool, staging_dir: Path, preferred_sub_name: Optional[str] = None) -> Dict[str, Any]:
    if not (src := artifact_path.resolve()).exists():
        raise FileNotFoundError(f"Artifact does not exist: {src}")
    sb = lambda n: "" if (b := Path(str(n or "").replace("\\", "/").strip()).name) in ("", ".", "..") else b
    det_name = next((sb(ms.get("submission_filename")) or None for par in src.parents if (par / "CONFIG.json").is_file() and isinstance(ms := (read_json_dict_tolerant(par / "CONFIG.json") or {}).get("mid_submissions"), dict)), None)
    exp_name, sub_name = (e := sb(preferred_sub_name or "") or det_name), (e or "submission.csv")
    staging_dir.mkdir(parents=True, exist_ok=True)
    if is_kernels_only:
        shutil.rmtree(bdir := staging_dir / "bundle", ignore_errors=True)
        if src.is_dir():
            shutil.copytree(src, bdir)
        elif src.suffix.lower() == ".zip":
            _safe_extract_zip(src, bdir)
            if not (bdir / "kernel-metadata.json").is_file() and not (bdir / "notebook" / "kernel-metadata.json").is_file() and len(kids := [p for p in bdir.iterdir() if p.name != "__MACOSX"]) == 1 and kids[0].is_dir() and ((kids[0] / "kernel-metadata.json").is_file() or (kids[0] / "notebook" / "kernel-metadata.json").is_file()):
                bdir = kids[0]
        else:
            raise ValueError(f"Type C harvest artifact must be a bundle directory or .zip, got: {src.name}")
        kdir = bdir if (bdir / "kernel-metadata.json").is_file() else (bdir / "notebook")
        if not (mp := kdir / "kernel-metadata.json").is_file():
            raise ValueError("Type C bundle lacks kernel-metadata.json")
        if not (cname := str(json.loads(mp.read_text(encoding="utf-8")).get("code_file") or "").strip()) or not (kdir / cname).is_file():
            raise ValueError(f"Type C bundle code_file missing: {cname or '(empty)'}")
        has_pay = any(p.is_file() and p.resolve() not in {mp.resolve(), (kdir / cname).resolve()} for p in bdir.rglob("*"))
        return {"mode": "type_c_kernel", "bundle_dir": str(bdir), "submission_csv": "", "submission_filename": sub_name, "initial_phase": "dataset_push" if has_pay else "kernel_push"}
    direct = lambda p: {"mode": "direct_file", "submission_csv": str(p), "bundle_dir": "", "submission_filename": p.name, "initial_phase": "submit_pending"}
    if src.is_dir():
        if hit := next((c for cn in (sub_name, *_INNER_SUB_NAMES) if (c := src / cn).is_file() and c.stat().st_size > 0), None):
            return direct(hit)
        raise ValueError(f"No submission file found inside directory: {src.name}")
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        if picked := next((m for w in [sub_name.lower(), *(x.lower() for x in _INNER_SUB_NAMES)] for m in names if Path(m).name.lower() == w), None):
            shutil.rmtree(eroot := staging_dir / "extracted", ignore_errors=True)
            _safe_extract_zip(src, eroot, members=[picked])
            if not (ef := (eroot / picked).resolve()).is_file() or ef.stat().st_size == 0:
                raise ValueError(f"Extracted submission file is empty: {picked}")
            return direct(ef)
        tname = sub_name if sub_name.lower().endswith(".zip") else ("submission.zip" if src.name.lower() == "delivery-submission.zip" else None)
    else:
        if src.stat().st_size <= 0:
            raise ValueError(f"Submission file is empty: {src.name}")
        tname = exp_name if (exp_name and Path(exp_name).suffix.lower() == src.suffix.lower()) else (f"submission{src.suffix.lower()}" if src.name.lower().startswith("delivery-submission.") and src.suffix else None)
    if tname and tname != src.name:
        (dst := (staging_dir / tname).resolve()).relative_to(staging_dir.resolve())
        shutil.copy2(src, dst)
        return direct(dst)
    return direct(src)


def _default_worker_runner(*, kaggle_python: str, worker_script: Path, payload: Dict[str, Any], proxy_url: Optional[str], timeout_seconds: float = 300.0) -> Dict[str, Any]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **({k: proxy_url for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")} if proxy_url else {})}
    env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1,172.28.4.16")
    env.setdefault("no_proxy", env["NO_PROXY"])
    proc = subprocess.run([kaggle_python, str(worker_script)], input=json.dumps(payload, ensure_ascii=False), capture_output=True, text=True, env=env, timeout=timeout_seconds)
    if out := (proc.stdout or "").strip():
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(out)
    return {"ok": False, "error": f"Worker error (rc={proc.returncode}): {(proc.stderr or out or f'exit={proc.returncode}')[-400:].strip()}"}


class HarvestSubmitManager:
    def __init__(self, *, jobs_path: Optional[Path], staging_root: Path, kaggle_python: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python", host_src_path: str = "", kaggle_owner: str = "zhitaoz", proxy_url: Optional[str] = None, poll_interval_seconds: float = 20.0, worker_runner: Optional[Callable[..., Dict[str, Any]]] = None, on_job_scored: Optional[Callable[[str], None]] = None, clock: Callable[[], float] = time.time, start_background: bool = True, account_state_dir: Optional[Path] = None) -> None:
        self._jobs_path, self._staging_root, self._outbox_dir = jobs_path, staging_root, staging_root / "kaggle-outbox"
        self._account_state_dir = Path(account_state_dir) if account_state_dir else (Path(BoardConfig.from_env().gen2_state_dir or (Path.home() / ".local/state/gen2-host")) / "_kaggle-accounts")
        self._kaggle_python, self._host_src_path, self._kaggle_owner, self._proxy_url = kaggle_python, (host_src_path or "").strip() or BUILTIN_KAGGLE_DELIVERY_SRC, kaggle_owner, proxy_url
        self._poll_interval, self._worker_runner, self._worker_script = max(1.0, float(poll_interval_seconds)), worker_runner or _default_worker_runner, Path(__file__).resolve().parent / "harvest_worker.py"
        self._on_job_scored, self._clock = on_job_scored, clock
        self._lock, self._wake, self._stop, self._jobs = threading.RLock(), threading.Event(), threading.Event(), {}
        self._load_jobs()
        self._thread = threading.Thread(target=self._loop, name="harvest-submit-poller", daemon=True) if start_background else None
        if self._thread is not None:
            self._thread.start()

    @property
    def outbox_dir(self) -> Path:
        return self._outbox_dir

    @property
    def account_state_dir(self) -> Path:
        return self._account_state_dir

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def is_enabled(self) -> bool:
        return True

    def _sync_job_from_bridge(self, job: Dict[str, Any]) -> bool:
        if str(job.get("phase") or "") == "scored" or not (brow := read_bridge_item(job.get("outbox_dir") or self._outbox_dir, job.get("bridge_item_id"))):
            return False
        proj = project_bridge_item(brow, is_kernels_only=bool(job.get("is_kernels_only")), initial_phase=str(job.get("initial_phase") or job.get("phase") or "submit_pending"))
        changed = any(job.get(k) != v for k, v in proj.items())
        job.update(proj)
        return changed

    def _load_jobs(self) -> None:
        if self._jobs_path is not None and self._jobs_path.is_file():
            raw = (read_json_dict_tolerant(self._jobs_path) or {}).get("jobs")
            self._jobs = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}
            if any(self._sync_job_from_bridge(j) for j in self._jobs.values() if str(j.get("phase") or "") in ACTIVE_JOB_PHASES):
                self._save_jobs_locked()

    def _save_jobs_locked(self) -> None:
        if self._jobs_path is not None:
            with contextlib.suppress(OSError):
                atomic_write_json_secure(self._jobs_path, {"schema_version": 1, "updated_epoch": self._clock(), "jobs": self._jobs})

    @staticmethod
    def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
        src = {**job, **project_bridge_item(brow, is_kernels_only=bool(job.get("is_kernels_only")), initial_phase=str(job.get("initial_phase") or job.get("phase") or "submit_pending"))} if (str(job.get("phase") or "") != "scored" and job.get("bridge_item_id") and (brow := read_bridge_item(job.get("outbox_dir"), job.get("bridge_item_id")))) else job
        return {**{k: src.get(k) for k in _PUBLIC_FIELDS}, **{k: bool(src.get(k)) for k in _BOOL_FIELDS}, "is_active": str(src.get("phase") or "") in ACTIVE_JOB_PHASES}

    def list_jobs(self, limit: Optional[int] = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = sorted(self._jobs.values(), key=lambda j: (0 if j.get("phase") in ACTIVE_JOB_PHASES else 1, -float(j.get("updated_epoch") or j.get("created_epoch") or 0.0)))
            return [self._public_job_view(j) for j in (rows if limit is None else rows[:limit])]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._public_job_view(j) if (j := self._jobs.get(job_id)) is not None else None

    def enqueue_from_harvest(self, *, competition: str, run_id: str, candidate_id: Optional[str], harvest_queue: Dict[str, List[Dict[str, Any]]], benchmarks: Dict[str, Dict[str, Any]], retry: bool = False, target_account: Optional[str] = None, calibration_mode: bool = False, tree_path: Optional[Path] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        comp, rid, cid = (competition or "").strip(), (run_id or "").strip(), (candidate_id or "").strip()
        if not comp or not rid:
            return None, "missing_target", 400
        matched, tier = next(((e, t) for t in ("confirmed", "pending_verify") for e in (harvest_queue.get(t) or []) if e.get("competition") == comp and e.get("run_id") == rid and (not cid or not e.get("candidate_id") or str(e["candidate_id"]) == cid)), (None, ""))
        if matched is None:
            return None, "harvest_candidate_not_found", 404
        bm = benchmarks.get(comp) or {}
        sq = bm.get("submission_quota") if isinstance(bm.get("submission_quota"), dict) else {}
        if bm.get("ended") or sq.get("submissions_disabled") is True or (isinstance(sq.get("remaining_today"), int) and sq["remaining_today"] <= 0):
            return None, ("competition_ended" if bm.get("ended") else ("submissions_disabled" if sq.get("submissions_disabled") is True else "daily_quota_exhausted")), 409
        if not (raw_p := str(matched.get("artifact_path") or "").strip()) or not (art_p := Path(raw_p).resolve()).exists():
            return None, ("missing_artifact_path" if not raw_p else "artifact_not_found"), (400 if not raw_p else 404)
        is_ko, binfo = bool(matched.get("is_kernels_only") or bm.get("kernels_only")), _bundle_fp_and_diff(art_p)
        fp, eff_ow = binfo["artifact_fingerprint"], _resolve_owner((target_account or self._kaggle_owner).strip() or self._kaggle_owner, art_p) or self._kaggle_owner
        promo = {**binfo, **matched, "tier": tier, "artifact_fingerprint": fp, "primary_public": bm.get("primary_public") if bm.get("primary_public") is not None else matched.get("primary_public"), "direction": str(bm.get("direction") or matched.get("direction") or "max"), "tree_path": str(tree_path) if tree_path else None, **({"scored_artifact_fingerprint": matched["artifact_fingerprint"]} if matched.get("artifact_fingerprint") and not isinstance(matched.get("scored_record"), dict) else {})}
        try:
            validate_main_account_promotion(promo, target_account=eff_ow, primary_account=self._kaggle_owner, baseline_score=promo["primary_public"], direction=promo["direction"], scored_record=matched.get("scored_record") if isinstance(matched.get("scored_record"), dict) else None, tree_path=tree_path, calibration_mode=calibration_mode)
        except MainAccountPromotionError as exc:
            return None, str(exc), 403
        now = self._clock()
        with self._lock:
            for ex in (j for j in self._jobs.values() if j.get("competition") == comp):
                self._sync_job_from_bridge(ex)
                ph = str(ex.get("phase") or "")
                if ex.get("artifact_fingerprint") == fp and _resolve_owner(str(ex.get("kaggle_owner") or self._kaggle_owner), art_p) == eff_ow.lower():
                    if ph in ACTIVE_JOB_PHASES or ph == "scored":
                        return self._public_job_view(ex), ("already_in_flight" if ph in ACTIVE_JOB_PHASES else "already_submitted"), 409
                    if ph in ("failed", "rejected_quota") and not retry and (bool(ex.get("quota_consumed") or ex.get("quota_uncertain") or ex.get("unknown_outcome")) or (bool(ex.get("submit_attempted")) and not bool(ex.get("pre_create_failed")))):
                        return self._public_job_view(ex), "previous_attempt_failed_use_retry", 409
                if is_ko and ph in ACTIVE_JOB_PHASES:
                    return self._public_job_view(ex), "competition_type_c_busy", 409
            job_id, sdir = f"hv-{int(now)}-{uuid.uuid4().hex[:6]}", self._staging_root / f"hv-{int(now)}-{uuid.uuid4().hex[:6]}"
            sdir = self._staging_root / job_id
            try:
                staged = stage_harvest_artifact(art_p, is_kernels_only=is_ko, staging_dir=sdir)
            except Exception as exc:
                shutil.rmtree(sdir, ignore_errors=True)
                return None, f"staging_failed: {exc}"[:300], 400
            job = {"job_id": job_id, "bridge_item_id": bridge_item_id_for_job(job_id), "outbox_dir": str(self._outbox_dir), "account_state_dir": str(self._account_state_dir), "run_item_id": job_id, "key": f"{comp}::{matched.get('candidate_id') or rid}::{fp[:10]}", "competition": comp, "run_id": rid, "run_name": matched.get("run_name"), "candidate_id": matched.get("candidate_id") or rid, "tier": tier, "mode": staged["mode"], "is_kernels_only": is_ko, "artifact_path": str(art_p), "artifact_fingerprint": fp, "submission_csv": staged["submission_csv"], "bundle_dir": staged["bundle_dir"], "submission_filename": staged["submission_filename"], "staging_run_dir": str(sdir / "run"), "kaggle_owner": eff_ow, "calibration_mode": bool(calibration_mode), "promotion_meta": promo, "retry": bool(retry), "initial_phase": staged["initial_phase"], "phase": staged["initial_phase"], **{k: None for k in ("dataset", "kernel", "kernel_version", "submission_ref", "public_score", "submission_status", "error", "last_transient_error")}, **{k: False for k in ("submit_attempted", "kernel_push_attempted", "dataset_push_attempted", "quota_consumed", "quota_uncertain", "unknown_outcome")}, "created_epoch": now, "updated_epoch": now}
            self._jobs[job_id] = job
            self._save_jobs_locked()
        self._wake.set()
        return self._public_job_view(job), None, 202

    def release_pending_upload(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            if (job := self._jobs.get(job_id)) is None:
                raise ValueError("unknown_harvest_job")
            self._sync_job_from_bridge(job)
            wp = self._build_worker_payload(job_id, job, readonly=True, operation="release_pending_upload")
        res = self._worker_runner(kaggle_python=self._kaggle_python, worker_script=self._worker_script, payload=wp, proxy_url=self._proxy_url)
        with self._lock:
            if (cur := self._jobs.get(job_id)) is not None and self._sync_job_from_bridge(cur):
                cur["updated_epoch"] = self._clock()
                self._save_jobs_locked()
        if not res.get("ok"):
            raise ValueError(str(res.get("error") or "release_pending_upload_failed"))
        return dict(res.get("released") or {})

    def reconcile_late_scores(self, receipts: List[Dict[str, Any]], *, mid_ledger_path: Optional[Path] = None, tree_path: Optional[Path] = None, baseline_score: Optional[float] = None, direction: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            res = sync_late_public_scores(receipts, mid_ledger_path=mid_ledger_path, harvest_jobs_path=self._jobs_path, tree_path=tree_path, baseline_score=baseline_score, direction=direction)
            if res["harvest_jobs_updated"]:
                self._load_jobs()
            return res

    def _build_worker_payload(self, job_id: str, job: Dict[str, Any], *, readonly: bool, operation: str = "step") -> Dict[str, Any]:
        item = {"key": job.get("key") or job_id, "task_id": f"harvest-{job_id[-6:]}", "candidate": str(job.get("candidate_id") or job_id), "phase": str(job.get("phase") or "submit_pending"), "initial_phase": str(job.get("initial_phase") or job.get("phase") or "submit_pending"), "kaggle_owner": job.get("kaggle_owner") or self._kaggle_owner, "bundle_fingerprint": job.get("artifact_fingerprint"), **{k: job.get(k) for k in ("artifact_fingerprint", "created_epoch", "dataset", "dataset_id", "kernel", "kernel_dir", "kernel_version", "kernel_id", "submission_ref", "submit_message")}, **{k: bool(job.get(k)) for k in ("is_kernels_only", "retry", "dataset_created", "dataset_push_attempted", "kernel_push_attempted", "submit_attempted", "quota_consumed", "quota_uncertain", "unknown_outcome", "pre_create_failed")}, "submission_csv": job.get("submission_csv") or "", "bundle_dir": job.get("bundle_dir") or "", **({"run_item_id": job["run_item_id"]} if job.get("run_item_id") else {})}
        return {"operation": operation, "job_id": job_id, "bridge_item_id": str(job.get("bridge_item_id") or bridge_item_id_for_job(job_id)), "outbox_dir": str(job.get("outbox_dir") or self._outbox_dir), "account_state_dir": str(job.get("account_state_dir") or self._account_state_dir), "host_src": self._host_src_path, "staging_run_dir": job.get("staging_run_dir") or str(self._staging_root / job_id / "run"), "readonly": bool(readonly), "promotion_meta": job.get("promotion_meta"), "item": item, "settings": {"competition": str(job["competition"]), "prefix": "hv", "kaggle_owner": job.get("kaggle_owner") or self._kaggle_owner, "calibration_mode": bool(job.get("calibration_mode")), "submission_filename": job.get("submission_filename") or "submission.csv", "direction": (job.get("promotion_meta") or {}).get("direction") or "max", "kernel_timeout_seconds": 3600, "max_score_wait_seconds": 0, "reserve_final": 0}}

    def step_active_jobs_once(self, *, readonly: bool = False) -> int:
        return self._step_active_jobs(readonly=readonly)[0]

    def _step_active_jobs(self, *, readonly: bool = False) -> Tuple[int, bool]:
        with self._lock:
            active = [jid for jid, j in self._jobs.items() if str(j.get("phase") or "") in ACTIVE_JOB_PHASES]
        stepped, changed = 0, False
        for jid in active:
            if self._stop.is_set():
                break
            changed, stepped = self._step_single_job(jid, readonly=readonly) or changed, stepped + 1
        return stepped, changed

    def _step_single_job(self, job_id: str, *, readonly: bool = False) -> bool:
        with self._lock:
            if (job := self._jobs.get(job_id)) is None or str(job.get("phase") or "") not in ACTIVE_JOB_PHASES:
                return False
            if self._sync_job_from_bridge(job):
                self._save_jobs_locked()
            if (prev := str(job.get("phase") or "")) not in ACTIVE_JOB_PHASES:
                return False
            comp, wp = str(job["competition"]), self._build_worker_payload(job_id, job, readonly=readonly)
        try:
            res = self._worker_runner(kaggle_python=self._kaggle_python, worker_script=self._worker_script, payload=wp, proxy_url=self._proxy_url)
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
        now = self._clock()
        with self._lock:
            if (cur := self._jobs.get(job_id)) is None or str(cur.get("phase") or "") != prev or prev in TERMINAL_JOB_PHASES:
                return False
            outbox, iid = cur.get("outbox_dir") or self._outbox_dir, cur.get("bridge_item_id") or bridge_item_id_for_job(job_id)
            ret_id = str(res.get("bridge_item_id") or iid) if res.get("ok") else iid
            brow = read_bridge_item(outbox, ret_id)
            if ret_id != iid:
                ow = (res.get("item") or {}).get("kaggle_owner")
                if not brow or brow["id"] != ret_id or brow.get("action") != "manual" or brow.get("competition") != cur["competition"] or not ow or brow.get("owner") != ow or brow.get("account") != ow or not res.get("artifact_sha") or brow.get("artifact_sha") != res["artifact_sha"]:
                    return False
                cur["bridge_item_id"] = ret_id
            if brow is not None:
                cur.setdefault("bridge_item_id", str(brow["id"]))
                cur.setdefault("outbox_dir", str(self._outbox_dir))
                self._sync_job_from_bridge(cur)
                if res.get("ok"):
                    cur["worker_net_retries"] = 0
            elif res.get("ok") and isinstance(upd := res.get("item"), dict):
                pre_fail = bool(upd.get("pre_create_failed")) and not upd.get("submission_ref")
                cur.update({k: v for k, v in upd.items() if not (k in _MONOTONIC_KEYS and cur.get(k) is True and v is not True and not (k == "submit_attempted" and pre_fail))})
                cur["worker_net_retries"] = 0
                if upd.get("last_transient_error") is None:
                    cur["last_transient_error"] = None
            if not res.get("ok") and str(cur.get("phase") or "") == prev:
                emsg = str(res.get("error") or "unknown_worker_error")[:400]
                leg_unk = (prev == "submit_pending" and bool(cur.get("submit_attempted")) and not cur.get("submission_ref") and not cur.get("pre_create_failed")) or (prev == "kernel_push" and bool(cur.get("kernel_push_attempted")) and not cur.get("kernel_version")) or (prev == "dataset_push" and bool(cur.get("dataset_push_attempted")) and not cur.get("dataset_created")) or (prev in ("dataset_push", "kernel_push", "submit_pending") and bool(cur.get("unknown_outcome")))
                if res.get("manual_review_required"):
                    cur.update({"unknown_outcome": True, "last_transient_error": emsg})
                elif leg_unk:
                    cur.update({"unknown_outcome": True, "last_transient_error": cur.get("last_transient_error") or emsg[:240], "worker_net_retries": int(cur.get("worker_net_retries") or 0) + 1, **({"quota_uncertain": True} if prev == "submit_pending" else {})})
                elif any(t in emsg.lower() for t in _TRANSIENT_ERRS):
                    cur["worker_net_retries"] = int(cur.get("worker_net_retries") or 0) + 1
                    cur.update({"last_transient_error": emsg[:240]} if (prev in ("dataset_wait", "kernel_wait", "score_wait") or cur["worker_net_retries"] <= 3) else {"phase": "failed", "error": emsg})
                else:
                    cur.update({"phase": "failed", "error": emsg})
            nph = str(cur.get("phase") or "")
            transitioned, just_scored, is_term = nph != prev, (prev != "scored" and nph == "scored"), nph in TERMINAL_JOB_PHASES
            cur["updated_epoch"] = now
            self._save_jobs_locked()
        if is_term and job_id and not any(c in job_id for c in ("/", "\\", "..")):
            with contextlib.suppress(OSError):
                if (tgt := ((root := self._staging_root.resolve()) / job_id).resolve()) != root and tgt.parent == root and tgt.is_dir():
                    shutil.rmtree(tgt, ignore_errors=True)
        if just_scored and self._on_job_scored is not None:
            with contextlib.suppress(Exception):
                self._on_job_scored(comp)
        return transitioned

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                has_active = any(str(j.get("phase") or "") in ACTIVE_JOB_PHASES for j in self._jobs.values())
            _, tr = self._step_active_jobs() if has_active else (0, False)
            self._wake.wait(timeout=(self._poll_interval if tr else max(self._poll_interval, 60.0)) if has_active else 60.0)
            self._wake.clear()
