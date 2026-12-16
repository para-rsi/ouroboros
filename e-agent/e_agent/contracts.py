"""Strict JSON contracts for E Agent: alerts, predictions, proposals, smoke, lock drafts, and reveal checks."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib, hmac, json, math, os, re, tempfile
from pathlib import Path
from typing import Any, Iterable

RULER_ALERT_SCHEMA, PREDICTION_SCHEMA = "ruler-alert-v1", "e-prediction-v1"
VNEXT_PROPOSAL_SCHEMA, REVEAL_VERIFICATION_SCHEMA = "e-vnext-proposal-v1", "e-reveal-verification-v1"
BOOTSTRAP_PROPOSAL_SCHEMA, SMOKE_VERIFICATION_SCHEMA = "e-bootstrap-proposal-v1", "e-smoke-verification-v1"
VALIDATION_LOCK_DRAFT_SCHEMA, VALIDATION_LOCK_DRAFT_STATUS = "e-validation-lock-draft-v1", "draft_pending_human_signoff"
HOST_RESERVED_FILENAMES = frozenset("E_RUN_RECEIPT.json LOCK_SNAPSHOT_PRE.json LOCK_SNAPSHOT_POST.json E_PROMPT.md agent_stdout.log agent_stderr.log agent_last_message.txt BOOTSTRAP_PROPOSAL.json VNEXT_PROPOSAL.json".split())
RULER_ALERT_KEYS = frozenset("schema_version alert_id created_at lane task run_id ruler_id ruler_sha256 reason status summary evidence".split())
RULER_ALERT_EVIDENCE_KEYS = frozenset("t0_promotion_path eval_receipts_paths external_lb_anchors candidate_artifacts_root".split())
VALID_ALERT_REASONS = frozenset("local_vs_lb_divergence trajectory_receipt_divergence zero_score_anomaly distribution_collapse".split())
VALID_ALERT_STATUSES, VALID_DIRECTIONS = frozenset("open proposed resolved dismissed".split()), frozenset({"maximize", "minimize"})
VALID_VERDICTS = frozenset({"pass_for_human_signoff", "blocked_overfit_risk_requires_human_override", "fail_mismatch", "inconclusive"})
_SAFE_ID_RE, _SHA256_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"), re.compile(r"^[0-9a-f]{64}$")

class ContractError(ValueError):
    """JSON contract violation."""
def _chk(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractError(msg)
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
def strict_load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text("utf-8"), parse_constant=lambda t: (_ for _ in ()).throw(ContractError(f"Bad JSON constant: {t!r}")))
    except Exception as exc:
        raise (exc if isinstance(exc, ContractError) else ContractError(f"Failed to read JSON from {path}: {exc}")) from exc
def atomic_write_json(path: Path, data: Any, *, exclusive: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"Refusing to overwrite write-once artifact: {target}")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        (os.link(tmp, target), os.unlink(tmp)) if exclusive else os.replace(tmp, target)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
def validate_iso8601(val: Any, field: str) -> str:
    _chk(isinstance(val, str) and bool(val.strip()), f"Field {field!r} must be ISO-8601")
    try:
        datetime.fromisoformat(val[:-1] + "+00:00" if val.endswith("Z") else val)
    except ValueError as exc:
        raise ContractError(f"Invalid ISO-8601 {field!r}: {val!r}") from exc
    return val
def validate_safe_id(val: Any, field: str) -> str:
    _chk(isinstance(val, str) and ".." not in val and bool(_SAFE_ID_RE.fullmatch(val)), f"Unsafe id {field!r}: {val!r}")
    return val
def validate_sha256_hex(val: Any, field: str) -> str:
    _chk(isinstance(val, str) and bool(_SHA256_RE.fullmatch(val)), f"Invalid SHA256 {field!r}: {val!r}")
    return val
def _req(doc: dict[str, Any], key: str, kind: str = "str", extra: Any = None, lbl: str = "") -> Any:
    v, mv, exp = doc.get(key), (extra if type(extra) is int else None), (extra if isinstance(extra, str) else None)
    ok = {"str": lambda x: isinstance(x, str) and bool(x.strip()), "bool": lambda x: isinstance(x, bool), "int": lambda x: type(x) is int and (mv is None or x >= mv), "num": lambda x: not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)), "safe_id": lambda x: bool(validate_safe_id(x, key)), "iso": lambda x: bool(validate_iso8601(x, key)), "sha": lambda x: bool(validate_sha256_hex(x, key))}[kind](v)
    _chk(ok, f"Field {key!r} must be valid {kind} (finite/bounds), got {v!r}")
    _chk(exp is None or v == exp, f"{lbl} {key} mismatch: expected={exp!r}, got={v!r}")
    return float(v) if kind == "num" else v
def _req_many(doc: dict[str, Any], specs: Iterable[tuple[Any, ...]], lbl: str = "") -> list[Any]:
    return [_req(doc, s[0], s[1], s[2] if len(s) > 2 else None, lbl) for s in specs]
def _hdr(doc: Any, schema: str, lbl: str, *, signoff: bool = False, locks: bool = False) -> dict[str, Any]:
    _chk(isinstance(doc, dict) and doc.get("schema_version") == schema, f"Invalid {lbl} schema_version")
    _chk(not signoff or (doc.get("requires_human_signoff") is True and doc.get("auto_activate") is False), f"{lbl} MUST set requires_human_signoff=true and auto_activate=false")
    _chk(not locks or doc.get("protected_locks_untouched") is True, f"{lbl} MUST set protected_locks_untouched=true")
    return doc
def _res_under(raw: str, base: Path | None, lbl: str, *, confine: bool, no_sym: bool = False) -> tuple[Path, Path]:
    p = Path(raw).expanduser()
    rt = (base / p) if (not p.is_absolute() and base is not None) else p
    _chk(not (no_sym and rt.is_symlink()), f"{lbl} must not be a symlink: {rt}")
    res = rt.resolve()
    _chk(not (confine and base is not None and not res.is_relative_to(base)), f"{lbl} escapes isolated output directory: {res}")
    return rt, res
def validate_ruler_alert(doc: Any) -> dict[str, Any]:
    _hdr(doc, RULER_ALERT_SCHEMA, "Alert")
    _chk(set(doc) == RULER_ALERT_KEYS, f"Alert keys mismatch: {sorted(set(doc) ^ RULER_ALERT_KEYS)}")
    _req_many(doc, (("alert_id", "safe_id"), ("created_at", "iso"), ("task", "safe_id"), ("lane", "str"), ("run_id", "str"), ("ruler_id", "str"), ("summary", "str")))
    if doc["ruler_sha256"] is not None:
        validate_sha256_hex(doc["ruler_sha256"], "ruler_sha256")
    _chk(_req(doc, "reason") in VALID_ALERT_REASONS and _req(doc, "status") in VALID_ALERT_STATUSES, "Invalid reason/status")
    ev = doc["evidence"]
    _chk(isinstance(ev, dict) and set(ev) == RULER_ALERT_EVIDENCE_KEYS, "Invalid alert evidence keys")
    _chk(all(ev[k] is None or (isinstance(ev[k], str) and bool(ev[k].strip())) for k in ("t0_promotion_path", "candidate_artifacts_root")), "Invalid evidence path")
    _chk(isinstance(ev["eval_receipts_paths"], list) and all(isinstance(p, str) and p.strip() for p in ev["eval_receipts_paths"]) and isinstance(ev["external_lb_anchors"], list), "Invalid evidence lists")
    for a in ev["external_lb_anchors"]:
        _chk(isinstance(a, dict), "Anchor must be object")
        _req_many(a, (("eval_id", "str"), ("dev_score", "num"), ("external_score", "num")))
    return doc
def compute_prediction_sha256(doc: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes({k: v for k, v in doc.items() if k != "prediction_sha256"}))
def build_sealed_prediction(
    *, prediction_id: str, task: str, lane: str, from_ruler_id: str, candidate_ruler_id: str,
    external_anchor_count_n: int, candidate_rulers_tried_m: int, predictions: list[dict[str, Any]],
    known_design_eval_ids: Iterable[str] = (), direction: str = "maximize",
    overfit_risk_reason: str | None = None, sealed_at: str | None = None,
) -> dict[str, Any]:
    _chk(direction in VALID_DIRECTIONS, f"Unsupported direction: {direction!r}")
    seen = sorted({str(x).strip() for x in known_design_eval_ids if str(x).strip()})
    _chk(len(seen) == external_anchor_count_n, f"N ({external_anchor_count_n}) != known_design_eval_ids ({len(seen)})")
    overfit = external_anchor_count_n < 15 and candidate_rulers_tried_m > 3
    reason = overfit_risk_reason or (f"Overfit risk: N={external_anchor_count_n}<15, M={candidate_rulers_tried_m}>3." if overfit else None)
    doc = {"schema_version": PREDICTION_SCHEMA, "prediction_id": prediction_id, "task": task, "lane": lane, "from_ruler_id": from_ruler_id, "candidate_ruler_id": candidate_ruler_id, "direction": direction, "external_anchor_count_n": external_anchor_count_n, "candidate_rulers_tried_m": candidate_rulers_tried_m, "known_design_eval_ids": seen, "overfit_risk_flag": overfit, "predictions": predictions, "sealed_at": sealed_at or utc_now_iso(), **({"overfit_risk_reason": reason} if reason else {})}
    doc["prediction_sha256"] = compute_prediction_sha256(doc)
    return validate_prediction(doc, verify_hash=True)
def validate_prediction(doc: Any, *, verify_hash: bool = True) -> dict[str, Any]:
    _hdr(doc, PREDICTION_SCHEMA, "prediction")
    _req_many(doc, (("prediction_id", "safe_id"), ("task", "safe_id"), ("lane", "str"), ("from_ruler_id", "str"), ("candidate_ruler_id", "str"), ("sealed_at", "iso")))
    n_anc, m_tri, exp_hash = _req_many(doc, (("external_anchor_count_n", "int", 0), ("candidate_rulers_tried_m", "int", 1), ("prediction_sha256", "sha")))
    direction, kraw = doc.get("direction", "maximize"), doc.get("known_design_eval_ids")
    _chk(direction in VALID_DIRECTIONS, f"Unsupported direction: {direction!r}")
    _chk(isinstance(kraw, list) and all(isinstance(x, str) and x.strip() for x in kraw), "Invalid known_design_eval_ids")
    known = {x.strip() for x in kraw}
    _chk(len(known) == len(kraw) == n_anc, "known_design_eval_ids count mismatch")
    _chk("overfit_risk_flag" in doc and _req(doc, "overfit_risk_flag", "bool") == (n_anc < 15 and m_tri > 3), "overfit_risk_flag contradicts deterministic rule")
    preds = parse_predictions_input(doc.get("predictions"))
    seen = [r["eval_id"] for r in preds]
    _chk(len(set(seen)) == len(seen) and not (set(seen) & known), "Duplicate or leaked prediction eval_ids")
    uniq = sorted({r["predicted_rank"] for r in preds})
    _chk(uniq == list(range(1, len(uniq) + 1)), f"predicted_rank must be contiguous 1..K, got {uniq}")
    mult = 1.0 if direction == "maximize" else -1.0
    _chk(not any((a["predicted_rank"] - b["predicted_rank"]) * (a["ruler_score"] - b["ruler_score"]) * mult > 1e-12 for i, a in enumerate(preds) for b in preds[i + 1:]), f"predicted_rank contradicts ruler_score under {direction!r}")
    _chk(not verify_hash or hmac.compare_digest(compute_prediction_sha256(doc), exp_hash), "PRE_REVEAL_PREDICTION.json SHA256 mismatch")
    return doc
def validate_vnext_proposal(
    doc: Any, *, base_dir: Path | None = None, verify_files: bool = True,
    confine_to_base_dir: bool = False, expected_run_id: str | None = None,
) -> dict[str, Any]:
    _hdr(doc, VNEXT_PROPOSAL_SCHEMA, "VNEXT_PROPOSAL.json", signoff=True, locks=True)
    phash = _req_many(doc, (("candidate_dir", "str"), ("prediction_file", "str"), ("falsification_report_path", "str"), ("prediction_sha256", "sha")))[3]
    _chk(expected_run_id is None or doc.get("e_run_id") == expected_run_id, f"VNEXT_PROPOSAL.json e_run_id mismatch: expected={expected_run_id!r}")
    if verify_files:
        base = base_dir.resolve() if base_dir is not None else None
        cand, rep, pred = (_res_under(doc[k], base, f"Proposal {k}", confine=confine_to_base_dir)[1] for k in ("candidate_dir", "falsification_report_path", "prediction_file"))
        _chk(cand.is_dir() and rep.is_file() and pred.is_file(), "Proposal referenced paths missing")
        _chk(hmac.compare_digest(validate_prediction(strict_load_json(pred), verify_hash=True)["prediction_sha256"], phash), "Proposal prediction_sha256 mismatch")
    return doc
def parse_predictions_input(raw: Any) -> list[dict[str, Any]]:
    rows = raw["predictions"] if isinstance(raw, dict) and "predictions" in raw else raw
    _chk(isinstance(rows, list) and bool(rows), "Predictions input must be non-empty list")
    out = []
    for r in rows:
        _chk(isinstance(r, dict), "Row must be object")
        eid, sc, rk, cp = _req_many(r, (("eval_id", "str"), ("ruler_score", "num"), ("predicted_rank", "int", 1), ("predicted_collapse_pass", "bool")))
        out.append({"eval_id": eid, "ruler_score": sc, "predicted_rank": rk, "predicted_collapse_pass": cp})
    return out
def parse_known_anchors_input(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        raw = next((raw[k] for k in ("design_seen_eval_ids", "known_design_eval_ids", "eval_ids", "external_lb_anchors", "anchors") if k in raw), raw)
    _chk(isinstance(raw, list), "Known anchors must be a list")
    vals = [x if isinstance(x, str) else (x.get("eval_id") or x.get("label") if isinstance(x, dict) else None) for x in raw]
    _chk(all(isinstance(v, str) and bool(v.strip()) for v in vals), "Invalid anchor entry")
    return [v.strip() for v in vals]
def parse_reveals_payload(raw: Any, *, collapse_threshold: float | None = None, direction: str = "maximize") -> list[dict[str, Any]]:
    _chk(direction in VALID_DIRECTIONS, f"Invalid direction: {direction!r}")
    rows = raw["reveals"] if isinstance(raw, dict) and "reveals" in raw else raw
    _chk(isinstance(rows, list), "Reveals input must be a list")
    seen, out = set(), []
    for r in rows:
        _chk(isinstance(r, dict), "Reveal row must be object")
        eid, sc = _req_many(r, (("eval_id", "str"), ("external_score", "num")))
        _chk(eid not in seen, f"Duplicate eval_id: {eid!r}")
        seen.add(eid)
        cp = _req(r, "collapse_passed", "bool") if r.get("collapse_passed") is not None else (((sc >= collapse_threshold) if direction == "maximize" else (sc <= collapse_threshold)) if collapse_threshold is not None else None)
        out.append({"eval_id": eid, "external_score": sc, "collapse_passed": cp})
    return out
def evaluate_reveal(
    prediction_doc: dict[str, Any], reveals: list[dict[str, Any]], *, extra_known_design_eval_ids: Iterable[str] = (),
    direction: str | None = None, expected_sha256: str | None = None, human_override_overfit: bool = False,
    min_kendall: float = 0.6, min_concordance: float = 0.75, min_collapse_hit_rate: float = 0.8,
) -> dict[str, Any]:
    pred = validate_prediction(prediction_doc, verify_hash=True)
    eff_dir = direction if direction is not None else pred.get("direction", "maximize")
    _chk(eff_dir in VALID_DIRECTIONS, f"Invalid direction: {eff_dir!r}")
    exp_ok = expected_sha256 is not None
    if exp_ok:
        _chk(hmac.compare_digest(pred["prediction_sha256"], validate_sha256_hex(expected_sha256, "expected_sha256")), "Sealed prediction SHA256 does not match --expected-sha256")
    known = set(pred.get("known_design_eval_ids") or []) | {str(x).strip() for x in extra_known_design_eval_ids if str(x).strip()}
    pm, rm = {r["eval_id"]: r for r in pred["predictions"]}, {r["eval_id"]: r for r in reveals}
    _chk(not (known & (set(pm) | set(rm))), "Predicted or reveal eval_ids overlap known anchors")
    matched, missing = [r["eval_id"] for r in pred["predictions"] if r["eval_id"] in rm], [r["eval_id"] for r in pred["predictions"] if r["eval_id"] not in rm]
    extra, mult, n = [r["eval_id"] for r in reveals if r["eval_id"] not in pm], (1.0 if eff_dir == "maximize" else -1.0), len(matched)
    xs, ys = [-float(pm[e]["predicted_rank"]) for e in matched], [float(rm[e]["external_score"]) * mult for e in matched]
    sgn = lambda v: 1 if v > 1e-12 else (-1 if v < -1e-12 else 0)
    c = Counter((sgn(xs[i] - xs[j]), sgn(ys[i] - ys[j])) for i in range(n) for j in range(i + 1, n))
    tot, conc, disc = sum(c.values()), c[(1, 1)] + c[(-1, -1)], c[(1, -1)] + c[(-1, 1)]
    tp, ta, tb = c[(0, 1)] + c[(0, -1)], c[(1, 0)] + c[(-1, 0)], c[(0, 0)]
    crate, denom = (round(conc / tot, 6) if tot else None), (math.sqrt((tot - tp - tb) * (tot - ta - tb)) if tot else 0.0)
    tau, acts = (round((conc - disc) / denom, 6) if denom > 0.0 else None), [float(rm[e]["external_score"]) for e in matched]
    rmap = {v: i + 1 for i, v in enumerate(sorted(set(acts), reverse=(eff_dir == "maximize")))}
    per_eval = [{"eval_id": e, "ruler_score": pm[e]["ruler_score"], "predicted_rank": pm[e]["predicted_rank"], "predicted_collapse_pass": pm[e]["predicted_collapse_pass"], "actual_external_score": rm[e]["external_score"], "actual_rank": rmap[sc], "actual_collapse_passed": (cp := rm[e]["collapse_passed"]), "collapse_hit": (bool(pm[e]["predicted_collapse_pass"]) == bool(cp)) if cp is not None else None} for e, sc in zip(matched, acts)]
    hits = [r["collapse_hit"] for r in per_eval if r["collapse_hit"] is not None]
    c_chk, c_hits, c_skip, c_rate = len(hits), sum(hits), not hits, (round(sum(hits) / len(hits), 6) if hits else None)
    overfit = pred["external_anchor_count_n"] < 15 and pred["candidate_rulers_tried_m"] > 3
    rules = ((n == 0, "inconclusive", "No matched reveals."), (c_rate is not None and c_rate < min_collapse_hit_rate, "fail_mismatch", f"Collapse hit rate {c_rate} < {min_collapse_hit_rate}."), (n < 2 or tau is None or crate is None, "inconclusive", "Insufficient non-tied reveals."), (tau is not None and crate is not None and (tau < min_kendall or crate < min_concordance), "fail_mismatch", f"Ranking below threshold: tau={tau}, conc={crate}."), (bool(missing), "inconclusive", f"Partial reveal ({n}/{len(pm)})."), (c_skip, "inconclusive", "Collapse check skipped."), (overfit and not human_override_overfit, "blocked_overfit_risk_requires_human_override", "Overfit risk requires --human-override-overfit."))
    verdict, msg = next(((v, m) for cond, v, m in rules if cond), ("pass_for_human_signoff", f"Verified {n} reveals."))
    reasons = ([f"Overfit risk flagged (N={pred['external_anchor_count_n']}, M={pred['candidate_rulers_tried_m']})."] if overfit else []) + [msg]
    ck = ("prediction_id", "prediction_sha256", "task", "lane", "from_ruler_id", "candidate_ruler_id", "external_anchor_count_n", "candidate_rulers_tried_m")
    return {"schema_version": REVEAL_VERIFICATION_SCHEMA, "verified_at": utc_now_iso(), "expected_sha256_verified": exp_ok, **{k: pred[k] for k in ck}, "direction": eff_dir, "ranking_signal": "predicted_rank", "overfit_risk_flag": overfit, "human_override_overfit": bool(human_override_overfit), "predicted_count": len(pm), "matched_count": n, "missing_eval_ids": missing, "extra_reveal_eval_ids": extra, "pairwise": {"total_pairs": tot, "concordant": conc, "discordant": disc, "tied_pred": tp, "tied_actual": ta, "tied_both": tb, "concordance_rate": crate}, "kendall_tau": tau, "collapse": {"checked": c_chk, "hits": c_hits, "hit_rate": c_rate, "skipped": c_skip}, "collapse_check_skipped": c_skip, "per_eval_comparison": per_eval, "verdict": verdict, "reasons": reasons, "requires_human_signoff": True, "auto_activate": False, "thresholds": {"min_kendall": min_kendall, "min_concordance": min_concordance, "min_collapse_hit_rate": min_collapse_hit_rate}}
def scan_candidate_files(candidate_dir: Path | str) -> list[dict[str, Any]]:
    raw = Path(candidate_dir).expanduser()
    _chk(not raw.is_symlink() and raw.resolve().is_dir(), f"Invalid candidate_dir: {raw}")
    cand, entries = raw.resolve(), []
    for dp, dns, fns in os.walk(cand, topdown=True, followlinks=False, onerror=lambda e: (_ for _ in ()).throw(ContractError(f"Failed to traverse candidate_dir: {e}"))):
        cur, in_c = Path(dp), "__pycache__" in Path(dp).relative_to(cand).parts
        where = "__pycache__" if in_c else "candidate_dir"
        for d in sorted(dns):
            _chk(not (cur / d).is_symlink(), f"Symlink directory is forbidden inside {where}: {cur / d}")
        for f in sorted(fns):
            fp = cur / f
            _chk(not fp.is_symlink(), f"Symlink file is forbidden inside {where}: {fp}")
            if not in_c and not f.endswith(".pyc"):
                _chk(fp.is_file() and fp.resolve().is_relative_to(cand), f"Invalid candidate file: {fp}")
                entries.append({"path": fp.relative_to(cand).as_posix(), "sha256": sha256_file(fp), "size_bytes": fp.stat().st_size})
    entries.sort(key=lambda r: r["path"])
    _chk(any(r["size_bytes"] > 0 for r in entries), f"Candidate directory has no non-empty deliverable file: {cand}")
    return entries
def _norm_draft_files(raw: Any) -> dict[str, str]:
    def _rel(p: Any) -> str:
        _chk(isinstance(p, str) and p == p.strip() and bool(p) and not p.startswith("/") and "\\" not in p, f"Invalid path: {p!r}")
        _chk(not any(x in ("", ".", "..", "__pycache__") for x in p.split("/")) and not p.endswith(".pyc"), f"Forbidden path: {p!r}")
        return p
    if isinstance(raw, list) and raw:
        out: dict[str, str] = {}
        for item in raw:
            _chk(isinstance(item, dict), "Draft entry must be object")
            rp = _rel(item.get("path"))
            _chk(rp not in out, f"Duplicate draft path: {rp!r}")
            out[rp] = validate_sha256_hex(item.get("sha256"), f"files[{rp}]")
        return out
    if isinstance(raw, dict) and raw:
        return {_rel(rk): validate_sha256_hex(rv if isinstance(rv, str) else (rv.get("sha256") if isinstance(rv, dict) else None), f"files[{rk}]") for rk, rv in raw.items()}
    raise ContractError("VALIDATION_LOCK_DRAFT.json 'files' must be a non-empty list or object")
def validate_smoke_verification(doc: Any, *, expected_run_id: str | None = None, expected_ruler_id: str | None = None) -> dict[str, Any]:
    _hdr(doc, SMOKE_VERIFICATION_SCHEMA, "SMOKE_VERIFICATION.json")
    _req_many(doc, (("e_run_id", "str", expected_run_id), ("ruler_id", "str", expected_ruler_id), ("determinism_checked", "bool"), ("evidence_summary", "str")), "SMOKE_VERIFICATION.json")
    cmd, pos, neg = doc.get("command"), doc.get("positive_control"), doc.get("negative_control")
    _chk(doc.get("passed") is True and _req(doc, "exit_code", "int") == 0, "SMOKE_VERIFICATION.json requires passed=true and exit_code=0")
    _chk((isinstance(cmd, str) and bool(cmd.strip())) or (isinstance(cmd, list) and bool(cmd) and all(isinstance(t, str) and t.strip() for t in cmd)), "Invalid command")
    _chk(isinstance(pos, dict) and pos.get("passed") is True and "score" in pos, "positive_control.passed MUST be true with score")
    _chk(isinstance(neg, dict) and neg.get("fail_closed_or_lower") is True, "negative_control.fail_closed_or_lower MUST be true")
    for grp in (pos, neg):
        _req(grp, "score", "num") if grp.get("score") is not None else None
    return doc
def build_validation_lock_draft(*, e_run_id: str, lane: str, task: str, ruler_id: str, candidate_dir: Path | str, created_at: str | None = None) -> dict[str, Any]:
    cand = Path(candidate_dir).expanduser()
    doc = {"schema_version": VALIDATION_LOCK_DRAFT_SCHEMA, "e_run_id": e_run_id, "lane": lane, "task": task, "ruler_id": ruler_id, "status": VALIDATION_LOCK_DRAFT_STATUS, "requires_human_signoff": True, "auto_activate": False, "created_at": created_at or utc_now_iso(), "files": scan_candidate_files(cand)}
    return validate_validation_lock_draft(doc, candidate_dir=cand, expected_run_id=e_run_id, expected_lane=lane, expected_task=task, expected_ruler_id=ruler_id)
def validate_validation_lock_draft(
    doc: Any, *, candidate_dir: Path | str | None = None, expected_run_id: str | None = None,
    expected_lane: str | None = None, expected_task: str | None = None, expected_ruler_id: str | None = None,
) -> dict[str, Any]:
    _hdr(doc, VALIDATION_LOCK_DRAFT_SCHEMA, "VALIDATION_LOCK_DRAFT.json", signoff=True)
    _req_many(doc, (("e_run_id", "str", expected_run_id), ("lane", "str", expected_lane), ("task", "safe_id", expected_task), ("ruler_id", "str", expected_ruler_id)), "VALIDATION_LOCK_DRAFT.json")
    _chk(doc.get("status") == VALIDATION_LOCK_DRAFT_STATUS, f"status MUST be {VALIDATION_LOCK_DRAFT_STATUS!r}")
    declared = _norm_draft_files(doc.get("files"))
    if candidate_dir is not None:
        actual = {r["path"]: r["sha256"] for r in scan_candidate_files(candidate_dir)}
        checks = (("missing_in_draft", sorted(set(actual) - set(declared))), ("extra_in_draft", sorted(set(declared) - set(actual))), ("sha256_mismatch", [p for p in sorted(set(actual) & set(declared)) if not hmac.compare_digest(actual[p], declared[p])]))
        diffs = [(k, v) for k, v in checks if v]
        _chk(not diffs, "VALIDATION_LOCK_DRAFT.json mismatch (" + "; ".join(f"{k}={v}" for k, v in diffs) + ")")
    return doc
def validate_bootstrap_proposal(
    doc: Any, *, base_dir: Path | None = None, verify_files: bool = True, confine_to_base_dir: bool = True,
    expected_run_id: str | None = None, expected_lane: str | None = None, expected_task: str | None = None,
    expected_ruler_id: str | None = None, proposal_file_path: Path | None = None,
) -> dict[str, Any]:
    _hdr(doc, BOOTSTRAP_PROPOSAL_SCHEMA, "BOOTSTRAP_PROPOSAL.json", signoff=True, locks=True)
    run_id, lane, task, rid = _req_many(doc, (("e_run_id", "str", expected_run_id), ("lane", "str", expected_lane), ("task", "safe_id", expected_task), ("ruler_id", "str", expected_ruler_id)), "BOOTSTRAP_PROPOSAL.json")
    _req_many(doc, ((k, "str") for k in ("candidate_dir", "report_path", "smoke_verification_path", "validation_lock_draft_path")))
    _req_many(doc, (s for s in (("summary", "str"), ("metric_name", "str"), ("external_anchor_count_n", "int", 0)) if doc.get(s[0]) is not None))
    _chk(doc.get("direction") is None or doc["direction"] in VALID_DIRECTIONS, "Unsupported direction")
    if verify_files:
        base = base_dir.resolve() if base_dir is not None else None
        raw_cand, cand = _res_under(doc["candidate_dir"], base, "candidate_dir", confine=confine_to_base_dir, no_sym=True)
        smk, drf, rep = (_res_under(doc[k], base, k, confine=confine_to_base_dir, no_sym=True)[1] for k in ("smoke_verification_path", "validation_lock_draft_path", "report_path"))
        _chk(cand.is_dir(), f"candidate_dir does not exist: {cand}")
        reserved = ({Path(proposal_file_path).resolve()} if proposal_file_path else set()) | ({(base / n).resolve() for n in HOST_RESERVED_FILENAMES} if base else set())
        for lbl, fp in (("smoke_verification_path", smk), ("validation_lock_draft_path", drf), ("report_path", rep)):
            _chk(fp.is_file(), f"Bootstrap proposal {lbl} does not exist: {fp}")
            _chk(fp not in reserved, f"Bootstrap proposal {lbl} must not target Host-reserved path: {fp}")
        extras = {(base / n).resolve() for n in ("SMOKE_VERIFICATION.json", "VALIDATION_LOCK_DRAFT.json", "AGENT_COST_RECEIPT.json")} if base else set()
        _chk(rep not in ({smk, drf} | reserved | extras) and smk != drf, f"report_path must be an independent file: {rep}")
        rtext = rep.read_text("utf-8").strip()
        _chk(bool(rtext), f"Bootstrap proposal report_path is empty: {rep}")
        try:
            parsed = json.loads(rtext)
        except Exception:
            parsed = None
        _chk(not isinstance(parsed, (dict, list)), f"report_path must be human-readable, not raw JSON: {rep}")
        validate_smoke_verification(strict_load_json(smk), expected_run_id=run_id, expected_ruler_id=rid)
        validate_validation_lock_draft(strict_load_json(drf), candidate_dir=raw_cand, expected_run_id=run_id, expected_lane=lane, expected_task=task, expected_ruler_id=rid)
    return doc
