"""Three-repo authoritative receipt adapters (Kaggle, Darvin, Research) with disk SHA recomputation."""
from __future__ import annotations
import hashlib, json, os, stat
from pathlib import Path
from typing import Any
from . import common as _c

MAX_ARTIFACT_BYTES, MAX_ARTIFACT_FILES = 8 * 1024**3, 16_384

def _cmp_rh(run_path: Path, host_dir: Path, fn: str) -> dict[str, Any]:
    rb, hb = ((run_path / fn).read_bytes() if _c.is_regular_file(run_path / fn) else None), ((host_dir / fn).read_bytes() if _c.is_regular_file(host_dir / fn) else None)
    return {"byte_equal": rb is not None and hb is not None and rb == hb, "doc": json.loads((hb or rb).decode("utf-8")) if (hb or rb) is not None else None}

def _safe_rel(val: Any) -> str | None:
    return val if isinstance(val, str) and val and not Path(val).is_absolute() and ".." not in Path(val).parts else None

def recompute_host_artifact_hash(path: Path) -> str:
    if (p := Path(path)).is_symlink():
        raise ValueError("symbolic link is outside the artifact contract")
    items, size, pending = [], 0, [p]
    while pending:
        info = (item := pending.pop()).lstat()
        is_dir = stat.S_ISDIR(info.st_mode)
        if not is_dir and not stat.S_ISREG(info.st_mode):
            raise ValueError("artifact must contain only regular files and directories")
        size += 0 if is_dir else info.st_size
        items.append(item)
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds total byte limit")
        if is_dir:
            with os.scandir(item) as entries:
                for ch in entries:
                    pending.append(Path(ch.path))
                    if len(items) + len(pending) > MAX_ARTIFACT_FILES:
                        raise ValueError("artifact exceeds file count limit")
    items.sort()
    if not any(i.is_file() for i in items):
        raise ValueError("empty artifact")
    inv = [(i.relative_to(p).as_posix(), "directory" if i.is_dir() else "file", i.stat().st_mode & 0o777, _c.sha256_file(i) if i.is_file() else None) for i in items]
    return hashlib.sha256(("directory" if p.is_dir() else "file").encode() + b"\0" + json.dumps(inv, separators=(",", ":")).encode()).hexdigest()

def verify_promoted_identity_on_disk(host_dir: Path, candidate_id: str, identity: dict[str, Any]) -> dict[str, Any]:
    try:
        _c.validate_single_segment(candidate_id, "candidate_id")
    except ValueError as exc:
        return {"verified": False, "error": str(exc)}
    kind, entry, exp_b, exp_e = identity.get("kind"), _safe_rel(identity.get("entry")), identity.get("sha256"), identity.get("entry_sha256")
    if kind not in ("file", "directory") or not entry or not isinstance(exp_b, str) or not isinstance(exp_e, str):
        return {"verified": False, "error": "malformed_identity_object"}
    base = host_dir / "promoted" / candidate_id
    stored = base / entry if kind == "file" else base
    try:
        _c.assert_confined_to(stored, host_dir, allow_missing_leaf=False)
        _c.assert_confined_to(ef := (stored / entry) if kind == "directory" else stored, host_dir, allow_missing_leaf=False)
        if not _c.is_regular_file(ef) or ("directory" if stored.is_dir() else "file") != kind:
            return {"verified": False, "error": "entry_not_regular_file" if not _c.is_regular_file(ef) else "kind_mismatch"}
        ab, ae = recompute_host_artifact_hash(stored), _c.sha256_file(ef)
    except Exception as exc:
        return {"verified": False, "error": str(exc)}
    ok = ab == exp_b and ae == exp_e
    return {"verified": ok, "kind": kind, "actual_bundle_sha256": ab, "expected_bundle_sha256": exp_b, "actual_entry_sha256": ae, "expected_entry_sha256": exp_e, "error": None if ok else "disk_bytes_hash_mismatch"}

def _verify_promoted_artifact_sha(host_dir: Path, candidate_id: str, expected_sha: str) -> dict[str, Any]:
    try:
        _c.validate_single_segment(candidate_id, "candidate_id")
    except ValueError as exc:
        return {"verified": False, "error": str(exc), "checked_paths": []}
    if not isinstance(expected_sha, str) or not expected_sha:
        return {"verified": False, "error": "missing_expected_sha", "checked_paths": []}
    checked = []
    if _c.is_regular_file(ep := host_dir / "eval" / f"{candidate_id}.json"):
        try:
            row = _c.read_json_object(ep)
            ident = row.get("identity") or {}
            entry, kind = _safe_rel(ident.get("entry")), ident.get("kind")
            for mk, p, fn in [("evidence_test_pred", host_dir / tp, _c.sha256_file) for tp in (_safe_rel(row.get("test_pred")),) if tp] + ([("promoted_entry_bytes", host_dir / "promoted" / candidate_id / entry, _c.sha256_file)] if entry else []) + ([("recomputed_bundle_hash", (host_dir / "promoted" / candidate_id / entry) if (kind == "file" and entry) else (host_dir / "promoted" / candidate_id), recompute_host_artifact_hash)] if kind in ("file", "directory") else []):
                if (_c.is_regular_file(p) if fn is _c.sha256_file else (p.exists() and not p.is_symlink())):
                    _c.assert_confined_to(p, host_dir, allow_missing_leaf=False)
                    checked.append(str(p))
                    if fn(p) == expected_sha:
                        return {"verified": True, "matched_path": str(p), "match_kind": mk}
        except Exception as exc:
            return {"verified": False, "error": str(exc), "checked_paths": checked}
    return {"verified": False, "error": "no_recomputed_disk_match", "checked_paths": checked}

def inspect_kaggle_receipts(run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT) -> dict[str, Any]:
    sdir = Path(state_root) / _c.validate_single_segment(run_id, "run_id")
    run_path, host_dir = Path(_c.read_json_object(sdir / "RUN.json")["run_path"]), sdir / "host"
    sc, cc, dc = (_cmp_rh(run_path, host_dir, fn) for fn in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"))
    sdoc, cdoc, ddoc = sc["doc"], cc["doc"], dc["doc"]
    n_seal, n_close = bool(ddoc and sdoc and ddoc.get("seal") == sdoc), bool(ddoc and cdoc and ddoc.get("closeout") == cdoc)
    seats_checked = [{"candidate_id": str(ref), **(verify_promoted_identity_on_disk(host_dir, str(ref), ident) if isinstance(ident, dict) else {"verified": False, "error": "malformed_seat_identity"})} for ref, ident in ((sdoc.get("seats") or {}).items() if isinstance(sdoc, dict) and isinstance(sdoc.get("seats"), dict) else ())]
    subs_checked: list[dict[str, Any]] = []
    if isinstance(cdoc, dict) and "submissions" in cdoc:
        if not isinstance(subs_raw := cdoc.get("submissions"), list):
            subs_checked.append({"artifact_verified": False, "error": "submissions_not_a_list"})
        else:
            for idx, sub in enumerate(subs_raw):
                if not isinstance(sub, dict) or not all(isinstance(sub.get(k), str) and sub.get(k) for k in ("candidate_id", "artifact_sha", "id")):
                    subs_checked.append({"index": idx, **({"submission_id": sub.get("id"), "candidate_id": sub.get("candidate_id"), "artifact_sha": sub.get("artifact_sha")} if isinstance(sub, dict) else {}), "artifact_verified": False, "error": "submission_entry_not_dict" if not isinstance(sub, dict) else "missing_required_submission_fields"})
                else:
                    ver = _verify_promoted_artifact_sha(host_dir, sub["candidate_id"], sub["artifact_sha"])
                    subs_checked.append({"index": idx, "submission_id": sub["id"], "candidate_id": sub["candidate_id"], "action": sub.get("action"), "phase": sub.get("phase"), "public_score": sub.get("public_score"), "artifact_sha": sub["artifact_sha"], "artifact_verified": ver["verified"], "match_kind": ver.get("match_kind"), "error": ver.get("error")})
    wid, wlb = (cdoc.get("winner_id") if isinstance(cdoc, dict) else None), ((cdoc.get("winner_public_lb") or {}).get("public_lb_verified") if isinstance(cdoc, dict) else None)
    w_ver: bool | None = (_verify_promoted_artifact_sha(host_dir, wid, wlb["artifact_sha"])["verified"] if (isinstance(wid, str) and wid and isinstance(wlb.get("artifact_sha"), str) and wlb["artifact_sha"]) else False) if isinstance(wlb, dict) else (bool({s["candidate_id"]: s["verified"] for s in seats_checked}.get(wid, False)) if isinstance(wid, str) and wid and isinstance(sdoc, dict) and not sdoc.get("is_t0_fallback") else None)
    tr_p = run_path / "trajectory/FINAL_SELECTION_RECEIPT.json"
    tr_info: dict[str, Any] = {"exists": tr_p.is_file(), "authority": "diagnostic_only", "divergences": []}
    if _c.is_regular_file(tr_p) and isinstance(sdoc, dict):
        try:
            td = _c.read_json_object(tr_p)
            tr_info["divergences"] = [{"field": f, "trajectory_value": td.get(f), "authoritative_seal_value": sdoc.get(f)} for f in ("refs", "seats", "dev_score", "artifact_sha256s", "reason") if td.get(f) != sdoc.get(f)]
        except Exception as exc:
            tr_info["parse_error"] = str(exc)
    auth = bool(sc["byte_equal"] and cc["byte_equal"] and dc["byte_equal"] and n_seal and n_close and all(s["verified"] for s in seats_checked) and all(s["artifact_verified"] for s in subs_checked) and w_ver is not False)
    return {"repo_kind": "kaggle", "run_id": run_id, "authoritative_ok": auth, "root_host_byte_equal": {"SEAL.json": sc["byte_equal"], "FINAL_CLOSEOUT.json": cc["byte_equal"], "DELIVERY.json": dc["byte_equal"]}, "delivery_nested_binding": {"seal_matches": n_seal, "closeout_matches": n_close}, "seats_checked": seats_checked, "seats_verified_count": sum(1 for s in seats_checked if s["verified"]), "seats_total_count": len(seats_checked), "seal_reason": sdoc.get("reason") if auth else None, "seal_dev_score": sdoc.get("dev_score") if auth else None, "is_t0_fallback": (sdoc.get("is_t0_fallback") is True) if auth else None, "final_action": cdoc.get("final_action") if auth else None, "winner_id": wid, "winner_dev_score": cdoc.get("winner_dev_score") if isinstance(cdoc, dict) else None, "winner_public_lb_score": wlb.get("score") if isinstance(wlb, dict) else None, "winner_sha_verified": w_ver, "submissions_checked": subs_checked, "submissions_verified_count": sum(1 for s in subs_checked if s["artifact_verified"]), "submissions_total_count": len(subs_checked), "trajectory_receipt": tr_info}

def _extract_session_event_refs(run_id: str, run_path: Path) -> tuple[str | None, dict[tuple[str, str], bytes], list[dict[str, str]]]:
    from .session_reader import DEFAULT_CHUNK_SIZE, iter_parent_session_chunks
    psid, digs, refs = None, {}, []
    for chunk, _ in iter_parent_session_chunks(run_path, expected_run_id=run_id, chunk_size=DEFAULT_CHUNK_SIZE):
        for it in chunk:
            rec = it.record
            if rec.get("type") == "session" and isinstance(rec.get("id"), str):
                psid = rec["id"]
            elif isinstance(ev_id := rec.get("id"), str) and ev_id:
                sid = it.session_id or "unknown"
                psid, digs[(sid, ev_id)] = psid or (sid if sid != "unknown" else None), _c.canonical_json_bytes(rec)
                refs.append({"segment": run_id, "session_id": sid, "event_id": ev_id})
    return psid, digs, refs

def resolve_resumed_from_chain(terminal_run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT) -> list[str]:
    sr, chain, seen, cur, exp_lane = Path(state_root), [], set(), _c.validate_single_segment(terminal_run_id, "terminal_run_id"), None
    while cur and cur not in seen:
        try:
            _c.validate_single_segment(cur, "segment_run_id")
            if not _c.is_regular_file(rj := sr / cur / "RUN.json"):
                chain.extend([cur] if cur == terminal_run_id else [])
                break
            _c.assert_confined_to(rj, sr, allow_missing_leaf=False)
            rdoc, jdoc = _c.read_json_object(rj), _c.read_regular_json(sr / cur / "JUDGE.json") or {}
            sl = _c.infer_lane(cur, jdoc, rdoc)
            if exp_lane is not None and sl != exp_lane:
                break
            exp_lane = sl
            seen.add(cur)
            chain.append(cur)
            man = _c.read_regular_json(Path(rdoc["run_path"]) / "RUN_MANIFEST.json") or {}
            nxt = (man.get("resumed_from") or {}).get("prior_run_id") if isinstance(man.get("resumed_from"), dict) else None
            if not isinstance(nxt, str) or not nxt:
                break
            cur = _c.validate_single_segment(nxt, "prior_run_id")
        except Exception:
            break
    chain.reverse()
    return chain

def inspect_darvin_receipts(terminal_run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT, segment_run_ids: list[str] | None = None, online_receipt_path: Path | None = None) -> dict[str, Any]:
    sr = Path(state_root)
    ts = sr / _c.validate_single_segment(terminal_run_id, "terminal_run_id")
    chain = list(dict.fromkeys([*(segment_run_ids or resolve_resumed_from_chain(terminal_run_id, state_root=sr)), terminal_run_id]))
    trun, tjudge = _c.read_json_object(ts / "RUN.json"), _c.read_regular_json(ts / "JUDGE.json") or {}
    dcfg, trp, thost = _c.extract_darvin_judge_config(tjudge), Path(trun["run_path"]), ts / "host"
    rcmp = _cmp_rh(trp, thost, "RESULT.json")
    rdoc, sdoc = rcmp["doc"], (rcmp["doc"].get("seal") if isinstance(rcmp["doc"], dict) else None)
    wexit, bstop = trun.get("writer_exited_at") is not None, trun.get("box_stopped") is True
    tsid, tevs, trefs = _extract_session_event_refs(terminal_run_id, trp)
    prior_refs, side_refs, conf_refs, dedup = [], [], [], dict(tevs)
    for seg in chain:
        if seg == terminal_run_id or not _c.is_regular_file(sr / seg / "RUN.json"):
            continue
        _, evm, refs = _extract_session_event_refs(seg, Path(_c.read_json_object(sr / seg / "RUN.json")["run_path"]))
        for ref in refs:
            prior_refs.append(ref)
            if (key := (ref["session_id"], ref["event_id"])) in dedup:
                if dedup[key] != evm[key]:
                    conf_refs.append({"segment": seg, "session_id": ref["session_id"], "event_id": ref["event_id"], "status": "isolated_conflict"})
            else:
                dedup[key] = evm[key]
                side_refs.append(ref)
    loc_ok, on_ver, on_cid, on_sha = bool(rdoc is not None and rcmp["byte_equal"] and isinstance(sdoc, dict) and wexit and bstop), False, None, None
    on_det: dict[str, Any] = {"receipt_file_provided": online_receipt_path is not None, "online_submitted_in_result": bool(rdoc.get("online_submitted")) if isinstance(rdoc, dict) else False}
    if online_receipt_path is not None:
        rp = Path(online_receipt_path)
        if not _c.is_regular_file(rp) or not _c.confined_in_any(rp, (ts,), allow_missing_leaf=False) or not loc_ok or not isinstance(sdoc, dict):
            on_det["error"] = "online_receipt_file_missing_or_symlink" if not _c.is_regular_file(rp) else ("online_receipt_outside_protected_state_dir" if not _c.confined_in_any(rp, (ts,), allow_missing_leaf=False) else "terminal_local_authority_not_verified")
        else:
            try:
                rec = _c.read_json_object(rp)
                cid, asha, osc = rec.get("candidate_id"), rec.get("artifact_sha256") or rec.get("artifact_sha"), rec.get("online_score")
                sn_ok, cp_ok = dcfg.get("subnet_id") is not None and rec.get("subnet_id") == dcfg.get("subnet_id"), dcfg.get("competition") is not None and rec.get("competition") == dcfg.get("competition")
                in_r, sc_ok = isinstance(cid, str) and cid in (sdoc.get("refs") if isinstance(sdoc.get("refs"), list) else []), _c.is_finite_number(osc)
                ver = _verify_promoted_artifact_sha(thost, cid, asha) if isinstance(cid, str) and isinstance(asha, str) else {"verified": False, "error": "missing_cid_or_sha"}
                on_ver = bool(sn_ok and cp_ok and in_r and sc_ok and ver["verified"])
                if on_ver and isinstance(cid, str) and isinstance(asha, str):
                    on_cid, on_sha = cid, asha
                on_det.update(receipt_path=str(rp), candidate_id=cid, artifact_sha=asha, in_seal_refs=in_r, subnet_matched=sn_ok, competition_matched=cp_ok, score_finite=sc_ok, artifact_verified=ver["verified"], match_kind=ver.get("match_kind"), online_score=osc if (sc_ok and on_ver) else None)
            except Exception as exc:
                on_det["error"] = f"online_receipt_parse_error:{exc}"
    return {"repo_kind": "darvin", "terminal_run_id": terminal_run_id, "chain_segments": chain, "local_selection_authority": "RESULT.seal" if rdoc is not None else "unsealed_no_result", "local_authority_ok": loc_ok, "root_host_result_byte_equal": rcmp["byte_equal"], "writer_exited": wexit, "box_stopped": bstop, "seal_refs": sdoc.get("refs") if isinstance(sdoc, dict) else [], "seal_dev_score": sdoc.get("dev_score") if isinstance(sdoc, dict) else None, "online_score_verified": on_ver, "online_verified_candidate_id": on_cid, "online_verified_artifact_sha": on_sha, "online_check": on_det, "session_chain_summary": {"terminal_session_id": tsid, "terminal_event_count": len(trefs), "prior_segment_ref_count": len(prior_refs), "side_branch_count": len(side_refs), "side_branch_refs": side_refs, "content_conflict_count": len(conf_refs), "content_conflict_refs": conf_refs}}

def inspect_research_receipts(run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT) -> dict[str, Any]:
    sdir = Path(state_root) / _c.validate_single_segment(run_id, "run_id")
    run_path, host_dir = Path(_c.read_json_object(sdir / "RUN.json")["run_path"]), sdir / "host"
    sc, rc = _cmp_rh(run_path, host_dir, "SEAL.json"), _cmp_rh(run_path, host_dir, "RESULT.json")
    eq_map = {"SEAL.json": sc["byte_equal"], "RESULT.json": rc["byte_equal"]}
    _unb = lambda scope: {"repo_kind": "rsi_research", "run_id": run_id, "status": "unbound", "usage_scope": scope, "allow_l2": False, "allow_seat_pair": False, "allow_primary_rsi_analysis": False, "allow_examiner_diagnostic": False, "root_host_byte_equal": eq_map}
    if not (sc["byte_equal"] and rc["byte_equal"]):
        return _unb("forbidden_missing_or_mismatched_host_receipts")
    sdoc, rdoc = sc["doc"] or {}, rc["doc"] or {}
    if not isinstance(og := sdoc.get("official_grade") or rdoc.get("official_grade"), dict):
        return _unb("forbidden_missing_official_grade")
    gver, vsub, exp_sha, sub_raw = og.get("grader_verified") is True, og.get("valid_submission") is True, og.get("submission_sha256"), og.get("submission_path")
    actual_sha, bver, pconf, berr = None, False, False, None
    if isinstance(sub_raw, str) and sub_raw and isinstance(exp_sha, str) and exp_sha:
        sp = Path(sub_raw)
        if not _c.is_regular_file(sp) or not _c.confined_in_any(sp, (host_dir, run_path / "work"), allow_missing_leaf=False):
            berr = "submission_file_missing_or_symlink" if not _c.is_regular_file(sp) else "submission_path_escapes_allowed_roots"
        else:
            pconf, actual_sha = True, _c.sha256_file(sp)
            bver, berr = actual_sha == exp_sha, (None if actual_sha == exp_sha else "submission_sha256_mismatch")
    else:
        berr = "missing_submission_path_or_sha256"
    srefs = sdoc.get("refs") if isinstance(sdoc.get("refs"), list) else []
    spref, s_sha, s_ver = (srefs[0] if srefs else None), None, False
    if isinstance(spref, str):
        am, seat = sdoc.get("artifact_sha256s") or {}, (sdoc.get("seats") or {}).get(spref)
        s_sha = am.get(spref) if isinstance(am, dict) and isinstance(am.get(spref), str) else (seat.get("entry_sha256") if isinstance(seat, dict) and isinstance(seat.get("entry_sha256"), str) else None)
        s_ver = _verify_promoted_artifact_sha(host_dir, spref, s_sha)["verified"] if isinstance(s_sha, str) else False
    matches = bool(s_ver and isinstance(exp_sha, str) and isinstance(s_sha, str) and exp_sha == s_sha)
    st, flags, scope = ("unbound", (False, False, False, False), "forbidden_unbound") if (not bver or not gver) else ("invalid_submission_rejected", (False, False, False, True), "examiner_diagnostic_only_invalid_submission") if not vsub else ("grade_only", (False, False, False, True), "examiner_restricted_diagnostic_and_sensitivity_only") if not matches else ("verified_matched", (True, True, True, True), "verified_official_grade_bound_to_seal")
    return {"repo_kind": "rsi_research", "run_id": run_id, "status": st, "usage_scope": scope, "allow_l2": flags[0], "allow_seat_pair": flags[1], "allow_primary_rsi_analysis": flags[2], "allow_examiner_diagnostic": flags[3], "root_host_byte_equal": eq_map, "grader_verified": gver, "valid_submission": vsub, "graded_source": str(og.get("graded_source") or ""), "submission_sha256": exp_sha, "actual_disk_sha256": actual_sha, "submission_path_confined": pconf, "submission_bytes_verified": bver, "byte_check_error": berr, "seal_primary_ref": spref, "seal_artifact_sha256": s_sha, "seal_disk_verified": s_ver, "matches_seal_artifact": matches, "raw_score": og.get("raw_score"), "normalized_score": og.get("normalized_score")}

def inspect_run_receipts(run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT, darvin_online_receipt_path: Path | None = None) -> dict[str, Any]:
    task = str(_c.read_json_object(Path(state_root) / _c.validate_single_segment(run_id, "run_id") / "JUDGE.json").get("task") or "")
    if task == "kaggle":
        return inspect_kaggle_receipts(run_id, state_root=state_root)
    if task == "darvin":
        return inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=darvin_online_receipt_path)
    if task == "rsi_research":
        return inspect_research_receipts(run_id, state_root=state_root)
    raise ValueError(f"Unsupported task in JUDGE.json for {run_id}: {task!r}")
