"""Dual-key semantic ruler backtracker with fail-closed static audit & same-ruler pair gate."""
from __future__ import annotations
import ast, copy, hashlib, json, re
from pathlib import Path
from typing import Any
from .common import DEFAULT_STATE_ROOT, canonical_json_bytes, infer_lane, is_finite_number, is_regular_file, read_json_object, read_regular_json, sha256_file
from .receipts import inspect_research_receipts, resolve_resumed_from_chain

RULER_SCHEMA_VERSION, _HEX1 = "v1", re.compile(r"^[0-9a-f]$")
PINNED_AUDITED_DARVIN_SCRIPTS_V1 = frozenset({
    "c7618e3ecbedd1b6501a8d5559d3f67b33175b1b1c9ca7394a3ef236f8c137b6",
    "2e898a94ee57579cd4296293f23c6c2e5472f0dc295004f201d9a4d535abe896",
})
OPERATIONAL_EXCLUDED_FIELDS_V1 = (("darvin", "darvin", "public_receipts_dir", PINNED_AUDITED_DARVIN_SCRIPTS_V1, "SHA256-pinned audited host script never reads public_receipts_dir."),)

def canonical_judge_digest(judge_doc: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(judge_doc, sort_keys=True).encode("utf-8")).hexdigest()

def recompute_eval_id(identity: dict[str, Any], prediction_sha: dict[str, Any] | None, ruler_seq: Any) -> str:
    preds = prediction_sha if isinstance(prediction_sha, dict) else {}
    return "e-" + hashlib.sha256(json.dumps([identity["sha256"], identity["entry"], preds.get("oof"), preds.get("test_pred"), *ruler_seq], separators=(",", ":")).encode()).hexdigest()

def audit_judge_script_excludes_field(judge_script_path: Path, field_name: str, *, pinned_sha256s: frozenset[str] | None = None) -> dict[str, Any]:
    if not is_regular_file(script := Path(judge_script_path)):
        return {"script_path": str(script), "field_name": field_name, "exists": False, "sha_pinned_ok": False, "verified_unread": False, "reason": "judge_script_missing_or_symlink", "hits": []}
    sha, src = sha256_file(script), script.read_text(encoding="utf-8")
    pin_ok = pinned_sha256s is None or sha in pinned_sha256s
    hits = [{"kind": k, "lineno": getattr(n, "lineno", None)} for n in ast.walk(ast.parse(src, filename=str(script))) for k in (["ast_string"] if isinstance(n, ast.Constant) and isinstance(n.value, str) and field_name in n.value else ["ast_name"] if isinstance(n, ast.Name) and field_name in n.id else ["ast_attr"] if isinstance(n, ast.Attribute) and field_name in n.attr else [f"dynamic_{n.func.id}"] if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec") else [])] + [{"kind": "source_line", "lineno": i} for i, ln in enumerate(src.splitlines(), 1) if field_name in ln]
    return {"script_path": str(script), "script_sha256": sha, "field_name": field_name, "exists": True, "sha_pinned_ok": pin_ok, "verified_unread": bool(pin_ok and not hits), "reason": "script_sha256_not_in_audited_pin_allowlist" if not pin_ok else ("field_or_dynamic_eval_detected_in_script" if hits else None), "hits": hits}

def resolve_kaggle_authoritative_ruler_tuple(judge_doc: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    if not isinstance(kcfg := judge_doc.get("kaggle"), dict) or not isinstance(metric := kcfg.get("metric"), str) or not metric:
        return None
    fsplit = read_regular_json(Path(kcfg["validation_root"]) / kcfg["fixed_split"]) if isinstance(kcfg.get("fixed_split"), str) and kcfg["fixed_split"] and isinstance(kcfg.get("validation_root"), str) and kcfg["validation_root"] else None
    return next(((metric, src["fold"], src["seed"]) for src in (kcfg.get("direct_zip") if kcfg.get("type") == "direct_zip" else None, fsplit, kcfg) if isinstance(src, dict) and src.get("fold") is not None and src.get("seed") is not None), None)

def compute_semantic_ruler(judge_doc: dict[str, Any], *, verify_judge_script_ast: bool = True, extra_audited_script_shas: frozenset[str] = frozenset()) -> dict[str, Any]:
    task, proj, applied, rejected = str(judge_doc.get("task") or "unknown"), copy.deepcopy(judge_doc), [], []
    if task == "kaggle" and isinstance(proj.get("kaggle"), dict) and proj["kaggle"].get("enable_platform") is None:
        proj["kaggle"].pop("enable_platform", None)
    for t_exp, sec_k, fld, pinned, rat in OPERATIONAL_EXCLUDED_FIELDS_V1:
        if task != t_exp or not isinstance(sec := proj.get(sec_k), dict) or fld not in sec:
            continue
        pl = f"{sec_k}.{fld}"
        if not verify_judge_script_ast:
            rejected.append({"path": pl, "reason": "static_audit_disabled_fail_closed_kept_in_hash", "static_audit": None})
            continue
        aud = audit_judge_script_excludes_field(Path(js), fld, pinned_sha256s=pinned | extra_audited_script_shas) if isinstance(js := sec.get("judge_script"), str) and js else None
        if aud and aud["verified_unread"]:
            sec.pop(fld, None)
            applied.append({"path": pl, "rationale": rat, "static_audit": aud})
        else:
            rejected.append({"path": pl, "reason": (aud or {}).get("reason") or "static_audit_failed_kept_fail_closed", "static_audit": aud})
    kt = resolve_kaggle_authoritative_ruler_tuple(judge_doc) if task == "kaggle" else None
    env = {"schema_version": RULER_SCHEMA_VERSION, "task": task, "semantic_judge": proj, **({"kaggle_authoritative_tuple": list(kt) if kt is not None else None} if task == "kaggle" else {})}
    return {"ruler_schema_version": RULER_SCHEMA_VERSION, "ruler_id": f"ruler-{RULER_SCHEMA_VERSION}-{hashlib.sha256(canonical_json_bytes(env)).hexdigest()}", "task": task, "kaggle_authoritative_tuple": kt, "excluded_operational_fields": applied, "rejected_exclusions": rejected}

def backtrack_run_eval_rulers(run_id: str, *, state_root: Path = DEFAULT_STATE_ROOT, extra_prior_run_ids: list[str] | None = None, verify_judge_script_ast: bool = True, extra_audited_script_shas: frozenset[str] = frozenset()) -> dict[str, Any]:
    sr, sdir = Path(state_root), Path(state_root) / run_id
    jdoc, rdoc = read_json_object(sdir / "JUDGE.json"), read_regular_json(sdir / "RUN.json") or {}
    task, lane = str(jdoc.get("task") or "unknown"), infer_lane(run_id, jdoc, rdoc)
    rauth = inspect_research_receipts(run_id, state_root=sr) if task == "rsi_research" else None
    al2, asp, apri = (bool(rauth.get("allow_l2")), bool(rauth.get("allow_seat_pair")), bool(rauth.get("allow_primary_rsi_analysis"))) if rauth else (True, True, True)
    ordered = list(dict.fromkeys([run_id, *reversed(resolve_resumed_from_chain(run_id, state_root=sr)), *(extra_prior_run_ids or ())]))
    anc = [(c, jd, canonical_judge_digest(jd)) for c in ordered if isinstance(jd := read_regular_json(sr / c / "JUDGE.json"), dict)]
    cur_dig, cur_sem = canonical_judge_digest(jdoc), compute_semantic_ruler(jdoc, verify_judge_script_ast=verify_judge_script_ast, extra_audited_script_shas=extra_audited_script_shas)
    sem_map, exp_kt = {s: compute_semantic_ruler(jd, verify_judge_script_ast=verify_judge_script_ast, extra_audited_script_shas=extra_audited_script_shas) for s, jd, _ in anc}, (cur_sem.get("kaggle_authoritative_tuple") if task == "kaggle" else None)
    rows_out, cnt = [], dict.fromkeys(("verified_count", "scored_eligible_count", "unscored_filtered_count", "wrong_ruler_count", "inherited_from_prior_count", "diagnostic_only_count", "invalid_legacy_fields_count"), 0)
    for ef in (sorted((sdir / "host/eval").glob("*.json")) if (sdir / "host/eval").is_dir() else []):
        row = read_json_object(ef)
        eid, ident, psha, state, ds = str(row.get("id") or ef.stem), row.get("identity"), row.get("prediction_sha"), str(row.get("state") or ""), row.get("dev_score")
        deliv, sfin, mseg, mdig, msem, ev_ver, mm_rsn = isinstance(row.get("delivery"), dict) and row["delivery"].get("delivery_ready") is True, is_finite_number(ds), None, None, None, False, None
        if isinstance(ident, dict) and isinstance(ident.get("sha256"), str) and isinstance(ident.get("entry"), str):
            if task in ("darvin", "rsi_research"):
                if hit := next(((s, d) for s, _, d in anc if recompute_eval_id(ident, psha, d) == eid), None):
                    mseg, mdig, msem, ev_ver = hit[0], hit[1], sem_map[hit[0]], True
            elif task == "kaggle":
                rt = (row.get("metric"), row.get("fold"), row.get("seed"))
                if exp_kt is None:
                    mm_rsn = "missing_authoritative_kaggle_judge_tuple"
                elif rt != exp_kt:
                    mm_rsn, cnt["wrong_ruler_count"] = f"kaggle_tuple_mismatch:{rt}!={exp_kt}", cnt["wrong_ruler_count"] + 1
                elif recompute_eval_id(ident, psha, exp_kt) == eid:
                    mseg, mdig, msem, ev_ver = run_id, cur_dig, cur_sem, True
        raw_l = {k: row.get(k) for k in ("metric", "fold", "seed")}
        all_h = all(isinstance(v, str) and bool(_HEX1.fullmatch(v)) for v in raw_l.values())
        mpfx = bool(all_h and isinstance(mdig or cur_dig, str) and "".join(raw_l.values()) == (mdig or cur_dig)[:3])
        bad_l, inh, elig = all_h or (task in ("darvin", "rsi_research") and mpfx), bool(ev_ver and mseg and mseg != run_id), bool(ev_ver and state == "scored" and sfin and deliv and asp)
        for k, inc in (("invalid_legacy_fields_count", bad_l), ("verified_count", ev_ver), ("inherited_from_prior_count", inh), ("unscored_filtered_count", state != "scored"), ("scored_eligible_count" if elig else "diagnostic_only_count", True)):
            cnt[k] += int(inc)
        cls = "verified_joinable" if elig else ("wrong_ruler_rejected" if mm_rsn else f"unscored_{state or 'unknown'}" if state != "scored" else "blocked_by_receipt_policy" if not asp else "diagnostic_only")
        rows_out.append({"run_id": run_id, "lane": lane, "task": task, "eval_id": eid, "state": state, "dev_score": ds, "score_finite": sfin, "delivery_passed": deliv, "artifact_sha": ident.get("sha256") if isinstance(ident, dict) else None, "identity": ident, "eval_id_verified": ev_ver, "ruler_mismatch_reason": mm_rsn, "provenance_run_id": mseg, "inherited_from_prior": inh, "source_judge_digest": mdig, "ruler_schema_version": msem["ruler_schema_version"] if msem else None, "ruler_id": msem["ruler_id"] if msem else None, "ruler_key_source": "semantic_ruler_id" if msem else None, "legacy_eval_fields_status": "invalid_legacy" if bad_l else "valid", "legacy_fields_blocked_from_join": bad_l, "matches_digest_prefix": mpfx if bad_l else False, "legacy_eval_fields_raw": raw_l, "allow_l2": al2, "allow_seat_pair": asp, "allow_primary_rsi_analysis": apri, "classification": cls, "join_allowed": elig})
    return {"run_id": run_id, "lane": lane, "task": task, "current_source_judge_digest": cur_dig, "current_ruler_id": cur_sem["ruler_id"], "current_ruler_schema_version": RULER_SCHEMA_VERSION, "kaggle_authoritative_tuple": exp_kt, "excluded_operational_fields": cur_sem["excluded_operational_fields"], "rejected_exclusions": cur_sem["rejected_exclusions"], "research_authorization": rauth, "ancestor_segments_checked": [s for s, _, _ in anc], "summary": {"total_eval_rows": len(rows_out), **cnt, "coverage_ratio": (cnt["verified_count"] / len(rows_out)) if rows_out else 1.0}, "rows": rows_out}

def can_join_eval_rows(row_a: dict[str, Any], row_b: dict[str, Any], *, require_allow_l2: bool = False, require_primary_rsi: bool = False) -> tuple[bool, str]:
    sa, sb = row_a.get("artifact_sha") or (row_a.get("identity") or {}).get("sha256"), row_b.get("artifact_sha") or (row_b.get("identity") or {}).get("sha256")
    checks = ((row_a.get("state") == "scored" and row_b.get("state") == "scored", "unscored_row_rejected"), (is_finite_number(row_a.get("dev_score")) and is_finite_number(row_b.get("dev_score")), "non_finite_dev_score"), (bool(row_a.get("delivery_passed")) and bool(row_b.get("delivery_passed")), "delivery_not_passed"), (bool(row_a.get("allow_seat_pair")) and bool(row_b.get("allow_seat_pair")), "blocked_by_allow_seat_pair_policy"), (not require_allow_l2 or (bool(row_a.get("allow_l2")) and bool(row_b.get("allow_l2"))), "blocked_by_allow_l2_policy"), (not require_primary_rsi or (bool(row_a.get("allow_primary_rsi_analysis")) and bool(row_b.get("allow_primary_rsi_analysis"))), "blocked_by_allow_primary_rsi_policy"), (bool(row_a.get("join_allowed")) and bool(row_b.get("join_allowed")), "unverified_or_diagnostic_only_row"), (bool(row_a.get("eval_id_verified")) and bool(row_b.get("eval_id_verified")), "missing_eval_id_verification"), (row_a.get("eval_id") != row_b.get("eval_id"), "same_eval_id_self_pair_rejected"), (bool(sa) and bool(sb) and sa != sb, "identical_or_missing_artifact_sha"), (bool(row_a.get("source_judge_digest")) and bool(row_b.get("source_judge_digest")), "missing_source_judge_digest"), (row_a.get("lane") == row_b.get("lane"), "cross_lane_forbidden"), (row_a.get("ruler_schema_version") == RULER_SCHEMA_VERSION and row_b.get("ruler_schema_version") == RULER_SCHEMA_VERSION, "ruler_schema_version_mismatch"), (row_a.get("ruler_key_source") == "semantic_ruler_id" and row_b.get("ruler_key_source") == "semantic_ruler_id", "non_semantic_ruler_key_source_rejected"), (bool(row_a.get("ruler_id")) and row_a.get("ruler_id") == row_b.get("ruler_id"), "different_semantic_ruler_id"))
    return next(((False, err) for ok, err in checks if not ok), (True, "same_semantic_ruler_verified"))

def build_same_ruler_pairs(rows: list[dict[str, Any]], *, require_allow_l2: bool = False, require_primary_rsi: bool = False) -> dict[str, Any]:
    pairs, rej = [], {}
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            ok, rsn = can_join_eval_rows(a, b, require_allow_l2=require_allow_l2, require_primary_rsi=require_primary_rsi)
            if ok:
                pairs.append({"eval_id_a": a["eval_id"], "run_id_a": a["run_id"], "eval_id_b": b["eval_id"], "run_id_b": b["run_id"], "ruler_id": a["ruler_id"], "ruler_key_source_a": a.get("ruler_key_source"), "ruler_key_source_b": b.get("ruler_key_source"), "used_legacy_eval_fields": a.get("ruler_key_source") != "semantic_ruler_id" or b.get("ruler_key_source") != "semantic_ruler_id"})
            else:
                rej[rsn] = rej.get(rsn, 0) + 1
    return {"pair_count": len(pairs), "bug_field_join_count": sum(1 for p in pairs if p["used_legacy_eval_fields"]), "self_pair_rejected_count": rej.get("same_eval_id_self_pair_rejected", 0), "unscored_rejected_count": rej.get("unscored_row_rejected", 0), "rejected_reasons": rej, "pairs": pairs}
