"""Module 2a: Three-repo authoritative receipt adapters (P0-4 / P1-6, hardened post-Codex review).

Fixes implemented:
- Must-Fix #8 (Kaggle & Darvin anti-forgery):
  * Recomputes real disk single-file & directory bundle SHA256 using frozen `T/_contracts.py:40-108`
    algorithm (`recompute_host_artifact_hash`), with strict confinement inside `host_dir` (zero symlinks).
  * Kaggle: NEVER skips malformed/incomplete submission records; verifies SEAL seats AND winner SHA AND
    every submission against real disk bytes; any failure forces `authoritative_ok = False`.
  * Darvin: removed caller-supplied `online_receipt` dict backdoor; requires a real regular file on disk
    (`online_receipt_path`) whose artifact SHA matches real disk-recomputed `RESULT.seal` bytes AND whose
    subnet_id/competition matches `JUDGE.json["darvin"]`.
- Must-Fix #9 (Research authorization gate):
  * Grants `allow_l2`, `allow_seat_pair`, `allow_primary_rsi_analysis` ONLY when ALL 4 hold:
    (1) host/root SEAL & RESULT exist and are byte-equal;
    (2) submission_path is confined within legal run/host roots and real disk SHA == submission_sha256;
    (3) grader_verified is True AND valid_submission is True (valid_submission=False ALWAYS denied!);
    (4) submission_sha256 matches real disk-recomputed SEAL artifact SHA.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any

from .common import (
    DEFAULT_STATE_ROOT,
    assert_confined_to,
    canonical_json_bytes,
    extract_darvin_judge_config,
    infer_lane,
    read_json_object,
    sha256_file,
    validate_single_segment,
)

MAX_ARTIFACT_BYTES = 8 * 1024**3
MAX_ARTIFACT_FILES = 16_384


def _read_bytes_if_regular(path: Path) -> bytes | None:
    if not path.is_file() or path.is_symlink():
        return None
    return path.read_bytes()


def _compare_root_host_file(run_path: Path, host_dir: Path, filename: str) -> dict[str, Any]:
    root_p = run_path / filename
    host_p = host_dir / filename
    root_b = _read_bytes_if_regular(root_p)
    host_b = _read_bytes_if_regular(host_p)
    return {
        "filename": filename,
        "root_exists": root_b is not None,
        "host_exists": host_b is not None,
        "byte_equal": root_b is not None and host_b is not None and root_b == host_b,
        "root_doc": json.loads(root_b.decode("utf-8")) if root_b is not None else None,
        "host_doc": json.loads(host_b.decode("utf-8")) if host_b is not None else None,
    }


def _artifact_items_confined(path: Path) -> list[Path]:
    """Read-only replica of frozen `T/_contracts.py:40-64` rejecting symlinks & non-regular files."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("symbolic link is outside the artifact contract")
    items: list[Path] = []
    size = 0
    pending = [path]
    while pending:
        item = pending.pop()
        info = item.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if not directory and not stat.S_ISREG(info.st_mode):
            raise ValueError("artifact must contain only regular files and directories")
        size += 0 if directory else info.st_size
        items.append(item)
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds total byte limit")
        if directory:
            with os.scandir(item) as entries:
                for child in entries:
                    pending.append(Path(child.path))
                    if len(items) + len(pending) > MAX_ARTIFACT_FILES:
                        raise ValueError("artifact exceeds file count limit")
    return sorted(items)


def recompute_host_artifact_hash(path: Path) -> str:
    """Exact read-only replica of frozen `T/_contracts.py:81-96` single-file/directory bundle SHA256."""
    path = Path(path)
    items = _artifact_items_confined(path)
    if not any(item.is_file() for item in items):
        raise ValueError("empty artifact")
    kind = "directory" if path.is_dir() else "file"
    inventory = [
        (
            item.relative_to(path).as_posix(),
            "directory" if item.is_dir() else "file",
            item.stat().st_mode & 0o777,
            sha256_file(item) if item.is_file() else None,
        )
        for item in items
    ]
    return hashlib.sha256(
        kind.encode("utf-8") + b"\0" + json.dumps(inventory, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_promoted_identity_on_disk(
    host_dir: Path,
    candidate_id: str,
    identity: dict[str, Any],
) -> dict[str, Any]:
    """Recompute real disk artifact_hash + entry_sha256 inside confined `host_dir/promoted/<candidate_id>`."""
    try:
        validate_single_segment(candidate_id, "candidate_id")
    except ValueError as exc:
        return {"verified": False, "error": str(exc)}

    kind = identity.get("kind")
    entry = identity.get("entry")
    expected_bundle_sha = identity.get("sha256")
    expected_entry_sha = identity.get("entry_sha256")
    if (
        kind not in ("file", "directory")
        or not isinstance(entry, str)
        or not entry
        or Path(entry).is_absolute()
        or ".." in Path(entry).parts
        or not isinstance(expected_bundle_sha, str)
        or not isinstance(expected_entry_sha, str)
    ):
        return {"verified": False, "error": "malformed_identity_object"}

    base_promoted = host_dir / "promoted" / candidate_id
    stored = base_promoted / entry if kind == "file" else base_promoted
    try:
        assert_confined_to(stored, host_dir, allow_missing_leaf=False)
        entry_file = (stored / entry) if kind == "directory" else stored
        assert_confined_to(entry_file, host_dir, allow_missing_leaf=False)
        if not entry_file.is_file() or entry_file.is_symlink():
            return {"verified": False, "error": "entry_not_regular_file"}
        actual_kind = "directory" if stored.is_dir() else "file"
        if actual_kind != kind:
            return {"verified": False, "error": f"kind_mismatch:{actual_kind}!={kind}"}
        actual_bundle_sha = recompute_host_artifact_hash(stored)
        actual_entry_sha = sha256_file(entry_file)
    except Exception as exc:
        return {"verified": False, "error": str(exc)}

    ok = actual_bundle_sha == expected_bundle_sha and actual_entry_sha == expected_entry_sha
    return {
        "verified": ok,
        "kind": kind,
        "actual_bundle_sha256": actual_bundle_sha,
        "expected_bundle_sha256": expected_bundle_sha,
        "actual_entry_sha256": actual_entry_sha,
        "expected_entry_sha256": expected_entry_sha,
        "error": None if ok else "disk_bytes_hash_mismatch",
    }


def _verify_promoted_artifact_sha(host_dir: Path, candidate_id: str, expected_sha: str) -> dict[str, Any]:
    """Verify `expected_sha` strictly by recomputing real bytes on disk inside confined `host_dir`."""
    try:
        validate_single_segment(candidate_id, "candidate_id")
    except ValueError as exc:
        return {"verified": False, "error": str(exc), "checked_paths": []}
    if not isinstance(expected_sha, str) or not expected_sha:
        return {"verified": False, "error": "missing_expected_sha", "checked_paths": []}

    eval_path = host_dir / "eval" / f"{candidate_id}.json"
    checked_paths: list[str] = []
    if eval_path.is_file() and not eval_path.is_symlink():
        try:
            row = read_json_object(eval_path)
            ident = row.get("identity") or {}
            # 1) Check evidence test_pred.csv real disk bytes
            test_pred = row.get("test_pred")
            if isinstance(test_pred, str) and test_pred and not Path(test_pred).is_absolute() and ".." not in Path(test_pred).parts:
                tp_file = host_dir / test_pred
                if tp_file.is_file() and not tp_file.is_symlink():
                    assert_confined_to(tp_file, host_dir, allow_missing_leaf=False)
                    checked_paths.append(str(tp_file))
                    if sha256_file(tp_file) == expected_sha:
                        return {"verified": True, "matched_path": str(tp_file), "match_kind": "evidence_test_pred"}

            # 2) Check promoted entry file real disk bytes
            entry = ident.get("entry")
            kind = ident.get("kind")
            if isinstance(entry, str) and entry and not Path(entry).is_absolute() and ".." not in Path(entry).parts:
                cand_file = host_dir / "promoted" / candidate_id / entry
                if cand_file.is_file() and not cand_file.is_symlink():
                    assert_confined_to(cand_file, host_dir, allow_missing_leaf=False)
                    checked_paths.append(str(cand_file))
                    if sha256_file(cand_file) == expected_sha:
                        return {"verified": True, "matched_path": str(cand_file), "match_kind": "promoted_entry_bytes"}

            # 3) Recompute real disk bundle hash (NEVER trust identity["sha256"] without recomputing!)
            if kind in ("file", "directory"):
                stored = (
                    host_dir / "promoted" / candidate_id / entry
                    if kind == "file" and isinstance(entry, str) and entry
                    else host_dir / "promoted" / candidate_id
                )
                if stored.exists() and not stored.is_symlink():
                    assert_confined_to(stored, host_dir, allow_missing_leaf=False)
                    checked_paths.append(str(stored))
                    actual_bundle_sha = recompute_host_artifact_hash(stored)
                    if actual_bundle_sha == expected_sha:
                        return {
                            "verified": True,
                            "matched_path": str(stored),
                            "match_kind": "recomputed_bundle_hash",
                        }
        except Exception as exc:
            return {"verified": False, "error": str(exc), "checked_paths": checked_paths}

    return {"verified": False, "error": "no_recomputed_disk_match", "checked_paths": checked_paths}


def inspect_kaggle_receipts(
    run_id: str,
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
) -> dict[str, Any]:
    """Validate Kaggle authoritative receipts: byte-equal SEAL/CLOSEOUT/DELIVERY, real disk seat/submission/winner SHA."""
    validate_single_segment(run_id, "run_id")
    state_dir = Path(state_root) / run_id
    run_doc = read_json_object(state_dir / "RUN.json")
    run_path = Path(run_doc["run_path"])
    host_dir = state_dir / "host"

    seal_cmp = _compare_root_host_file(run_path, host_dir, "SEAL.json")
    closeout_cmp = _compare_root_host_file(run_path, host_dir, "FINAL_CLOSEOUT.json")
    delivery_cmp = _compare_root_host_file(run_path, host_dir, "DELIVERY.json")

    seal_doc = seal_cmp["host_doc"] or seal_cmp["root_doc"]
    closeout_doc = closeout_cmp["host_doc"] or closeout_cmp["root_doc"]
    delivery_doc = delivery_cmp["host_doc"] or delivery_cmp["root_doc"]

    nested_seal_ok = bool(delivery_doc and seal_doc and delivery_doc.get("seal") == seal_doc)
    nested_closeout_ok = bool(delivery_doc and closeout_doc and delivery_doc.get("closeout") == closeout_doc)

    # Recompute real disk bundle & entry hashes for every SEAL seat
    seats_checked: list[dict[str, Any]] = []
    if isinstance(seal_doc, dict) and isinstance(seal_doc.get("seats"), dict):
        for ref_cid, seat_ident in seal_doc["seats"].items():
            if not isinstance(seat_ident, dict):
                seats_checked.append({"candidate_id": ref_cid, "verified": False, "error": "malformed_seat_identity"})
                continue
            ver = verify_promoted_identity_on_disk(host_dir, str(ref_cid), seat_ident)
            seats_checked.append({"candidate_id": str(ref_cid), **ver})

    # Verify EVERY submission record in FINAL_CLOSEOUT (NEVER silently skip malformed entries!)
    submissions_checked: list[dict[str, Any]] = []
    if isinstance(closeout_doc, dict) and "submissions" in closeout_doc:
        subs_raw = closeout_doc.get("submissions")
        if not isinstance(subs_raw, list):
            submissions_checked.append({"artifact_verified": False, "error": "submissions_not_a_list"})
        else:
            for idx, sub in enumerate(subs_raw):
                if not isinstance(sub, dict):
                    submissions_checked.append(
                        {"index": idx, "artifact_verified": False, "error": "submission_entry_not_dict"}
                    )
                    continue
                cid = sub.get("candidate_id")
                asha = sub.get("artifact_sha")
                sub_id = sub.get("id")
                if not isinstance(cid, str) or not cid or not isinstance(asha, str) or not asha or not isinstance(sub_id, str) or not sub_id:
                    submissions_checked.append(
                        {
                            "index": idx,
                            "submission_id": sub_id,
                            "candidate_id": cid,
                            "artifact_sha": asha,
                            "artifact_verified": False,
                            "error": "missing_required_submission_fields",
                        }
                    )
                    continue
                ver = _verify_promoted_artifact_sha(host_dir, cid, asha)
                submissions_checked.append(
                    {
                        "index": idx,
                        "submission_id": sub_id,
                        "candidate_id": cid,
                        "action": sub.get("action"),
                        "phase": sub.get("phase"),
                        "public_score": sub.get("public_score"),
                        "artifact_sha": asha,
                        "artifact_verified": ver["verified"],
                        "match_kind": ver.get("match_kind"),
                        "error": ver.get("error"),
                    }
                )

    # Verify winner_public_lb artifact SHA (explicit failure MUST set authoritative_ok = False!)
    winner_id = closeout_doc.get("winner_id") if isinstance(closeout_doc, dict) else None
    winner_lb = (
        (closeout_doc.get("winner_public_lb") or {}).get("public_lb_verified")
        if isinstance(closeout_doc, dict)
        else None
    )
    winner_sha_verified: bool | None = None
    if isinstance(winner_lb, dict):
        w_sha = winner_lb.get("artifact_sha")
        if isinstance(winner_id, str) and winner_id and isinstance(w_sha, str) and w_sha:
            winner_sha_verified = _verify_promoted_artifact_sha(host_dir, winner_id, w_sha)["verified"]
        else:
            winner_sha_verified = False
    elif isinstance(winner_id, str) and winner_id and isinstance(seal_doc, dict):
        # Even without public LB, winner_id must exist as a verified SEAL seat when not T0 fallback
        if not seal_doc.get("is_t0_fallback"):
            seat_map = {s["candidate_id"]: s["verified"] for s in seats_checked}
            winner_sha_verified = bool(seat_map.get(winner_id, False))

    # Trajectory receipt is strictly diagnostic_only
    traj_receipt_path = run_path / "trajectory/FINAL_SELECTION_RECEIPT.json"
    traj_info: dict[str, Any] = {
        "exists": traj_receipt_path.is_file(),
        "authority": "diagnostic_only",
        "divergences": [],
    }
    if traj_receipt_path.is_file() and not traj_receipt_path.is_symlink() and isinstance(seal_doc, dict):
        try:
            traj_doc = read_json_object(traj_receipt_path)
            for field in ("refs", "seats", "dev_score", "artifact_sha256s", "reason"):
                if traj_doc.get(field) != seal_doc.get(field):
                    traj_info["divergences"].append(
                        {
                            "field": field,
                            "trajectory_value": traj_doc.get(field),
                            "authoritative_seal_value": seal_doc.get(field),
                        }
                    )
        except Exception as exc:
            traj_info["parse_error"] = str(exc)

    all_three_byte_equal = bool(
        seal_cmp["byte_equal"] and closeout_cmp["byte_equal"] and delivery_cmp["byte_equal"]
    )
    all_seats_verified = all(s["verified"] for s in seats_checked)
    all_subs_verified = all(s["artifact_verified"] for s in submissions_checked)
    winner_ok = winner_sha_verified is not False
    authoritative_ok = bool(
        all_three_byte_equal
        and nested_seal_ok
        and nested_closeout_ok
        and all_seats_verified
        and all_subs_verified
        and winner_ok
    )

    return {
        "repo_kind": "kaggle",
        "run_id": run_id,
        "authoritative_ok": authoritative_ok,
        "root_host_byte_equal": {
            "SEAL.json": seal_cmp["byte_equal"],
            "FINAL_CLOSEOUT.json": closeout_cmp["byte_equal"],
            "DELIVERY.json": delivery_cmp["byte_equal"],
        },
        "delivery_nested_binding": {
            "seal_matches": nested_seal_ok,
            "closeout_matches": nested_closeout_ok,
        },
        "seats_checked": seats_checked,
        "seats_verified_count": sum(1 for s in seats_checked if s["verified"]),
        "seats_total_count": len(seats_checked),
        "seal_reason": seal_doc.get("reason") if authoritative_ok else None,
        "seal_dev_score": seal_doc.get("dev_score") if authoritative_ok else None,
        "is_t0_fallback": seal_doc.get("is_t0_fallback") is True if authoritative_ok else None,
        "final_action": closeout_doc.get("final_action") if authoritative_ok else None,
        "winner_id": winner_id,
        "winner_dev_score": closeout_doc.get("winner_dev_score") if isinstance(closeout_doc, dict) else None,
        "winner_public_lb_score": winner_lb.get("score") if isinstance(winner_lb, dict) else None,
        "winner_sha_verified": winner_sha_verified,
        "submissions_checked": submissions_checked,
        "submissions_verified_count": sum(1 for s in submissions_checked if s["artifact_verified"]),
        "submissions_total_count": len(submissions_checked),
        "trajectory_receipt": traj_info,
    }


def _find_session_files_for_run(run_path: Path) -> list[Path]:
    traj = run_path / "trajectory/pi-session.jsonl"
    if traj.is_file() and not traj.is_symlink():
        return [traj]
    ws = run_path / "work/.pi/sessions"
    if ws.is_dir() and not ws.is_symlink():
        return [p for p in sorted(ws.rglob("*.jsonl")) if p.is_file() and not p.is_symlink()]
    return []


def _extract_session_event_refs(
    run_id: str,
    run_path: Path,
) -> tuple[str | None, dict[tuple[str, str], bytes], list[dict[str, str]]]:
    primary_session_id: str | None = None
    event_digests: dict[tuple[str, str], bytes] = {}
    refs: list[dict[str, str]] = []
    for sf in _find_session_files_for_run(run_path):
        file_session_id: str | None = None
        try:
            with sf.open("rb") as fh:
                for raw in fh:
                    if not raw.strip():
                        continue
                    try:
                        rec = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    if rec.get("type") == "session" and isinstance(rec.get("id"), str):
                        file_session_id = rec["id"]
                        primary_session_id = file_session_id
                        continue
                    ev_id = rec.get("id")
                    if isinstance(ev_id, str) and ev_id:
                        sid = file_session_id or "unknown"
                        event_digests[(sid, ev_id)] = canonical_json_bytes(rec)
                        refs.append(
                            {
                                "segment": run_id,
                                "session_id": sid,
                                "event_id": ev_id,
                            }
                        )
        except OSError:
            continue
    return primary_session_id, event_digests, refs


def resolve_resumed_from_chain(
    terminal_run_id: str,
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
) -> list[str]:
    """Walk RUN_MANIFEST.json `resumed_from.prior_run_id` backward with single-segment & same-lane checks (Must-Fix #8)."""
    validate_single_segment(terminal_run_id, "terminal_run_id")
    state_root = Path(state_root)
    chain: list[str] = []
    seen: set[str] = set()
    cur: str | None = terminal_run_id
    expected_lane: str | None = None

    while cur and cur not in seen:
        try:
            validate_single_segment(cur, "segment_run_id")
        except ValueError:
            break
        cur_state = state_root / cur
        rj = cur_state / "RUN.json"
        if not rj.is_file() or rj.is_symlink():
            if cur == terminal_run_id:
                chain.append(cur)
            break
        try:
            assert_confined_to(rj, state_root, allow_missing_leaf=False)
            run_doc = read_json_object(rj)
            jj = cur_state / "JUDGE.json"
            judge_doc = read_json_object(jj) if (jj.is_file() and not jj.is_symlink()) else {}
            seg_lane = infer_lane(cur, judge_doc, run_doc)
            if expected_lane is None:
                expected_lane = seg_lane
            elif seg_lane != expected_lane:
                # Never cross lanes along resumed_from!
                break
            seen.add(cur)
            chain.append(cur)
            rp = Path(run_doc["run_path"])
            mp = rp / "RUN_MANIFEST.json"
            if not mp.is_file() or mp.is_symlink():
                break
            manifest = read_json_object(mp)
        except Exception:
            break
        resumed = manifest.get("resumed_from")
        if isinstance(resumed, dict) and isinstance(resumed.get("prior_run_id"), str) and resumed["prior_run_id"]:
            nxt = resumed["prior_run_id"]
            try:
                validate_single_segment(nxt, "prior_run_id")
            except ValueError:
                break
            cur = nxt
        else:
            break

    chain.reverse()
    return chain


def inspect_darvin_receipts(
    terminal_run_id: str,
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    segment_run_ids: list[str] | None = None,
    online_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Validate Darvin logical terminal RESULT.seal, lightweight prior-segment refs (P1-6), and protected online receipt file."""
    validate_single_segment(terminal_run_id, "terminal_run_id")
    state_root = Path(state_root)
    chain = list(segment_run_ids) if segment_run_ids else resolve_resumed_from_chain(terminal_run_id, state_root=state_root)
    if terminal_run_id not in chain:
        chain.append(terminal_run_id)

    term_state = state_root / terminal_run_id
    term_run = read_json_object(term_state / "RUN.json")
    term_judge = read_json_object(term_state / "JUDGE.json") if (term_state / "JUDGE.json").is_file() else {}
    darvin_cfg = extract_darvin_judge_config(term_judge)
    term_run_path = Path(term_run["run_path"])
    term_host = term_state / "host"

    result_cmp = _compare_root_host_file(term_run_path, term_host, "RESULT.json")
    result_doc = result_cmp["host_doc"] or result_cmp["root_doc"]
    has_terminal_result = result_doc is not None
    seal_doc = result_doc.get("seal") if isinstance(result_doc, dict) else None
    writer_exited = term_run.get("writer_exited_at") is not None
    box_stopped = term_run.get("box_stopped") is True

    # Lightweight prior-segment session reference merge (P1-6) with (session_id, event_id) composite key
    term_sid, term_events, term_refs = _extract_session_event_refs(terminal_run_id, term_run_path)
    prior_segment_refs: list[dict[str, str]] = []
    side_branch_refs: list[dict[str, str]] = []
    content_conflict_refs: list[dict[str, Any]] = []
    dedup_seen: dict[tuple[str, str], bytes] = dict(term_events)

    for seg_id in chain:
        if seg_id == terminal_run_id:
            continue
        seg_rj = state_root / seg_id / "RUN.json"
        if not seg_rj.is_file() or seg_rj.is_symlink():
            continue
        seg_run = read_json_object(seg_rj)
        seg_path = Path(seg_run["run_path"])
        _sid, ev_map, refs = _extract_session_event_refs(seg_id, seg_path)
        for ref in refs:
            eid = ref["event_id"]
            key = (ref["session_id"], eid)
            ev_bytes = ev_map[key]
            prior_segment_refs.append(ref)
            if key in dedup_seen:
                if dedup_seen[key] != ev_bytes:
                    content_conflict_refs.append(
                        {"segment": seg_id, "session_id": ref["session_id"], "event_id": eid, "status": "isolated_conflict"}
                    )
            else:
                dedup_seen[key] = ev_bytes
                side_branch_refs.append(ref)

    local_authority_ok = bool(
        has_terminal_result and result_cmp["byte_equal"] and isinstance(seal_doc, dict) and writer_exited and box_stopped
    )

    # Must-Fix #7 & #8: Protected online receipt FILE confined inside protected state_dir,
    # bound to RESULT.seal real disk bytes + subnet/competition + explicit verified candidate_id!
    online_verified = False
    online_verified_candidate_id: str | None = None
    online_verified_artifact_sha: str | None = None
    online_check_detail: dict[str, Any] = {
        "receipt_file_provided": online_receipt_path is not None,
        "online_submitted_in_result": bool(result_doc.get("online_submitted")) if isinstance(result_doc, dict) else False,
    }
    if online_receipt_path is not None:
        rp = Path(online_receipt_path)
        confined_ok = False
        try:
            assert_confined_to(rp, term_state, allow_missing_leaf=False)
            confined_ok = True
        except Exception:
            confined_ok = False

        if not rp.is_file() or rp.is_symlink():
            online_check_detail["error"] = "online_receipt_file_missing_or_symlink"
        elif not confined_ok:
            online_check_detail["error"] = "online_receipt_outside_protected_state_dir"
        elif not local_authority_ok or not isinstance(seal_doc, dict):
            online_check_detail["error"] = "terminal_local_authority_not_verified"
        else:
            try:
                rec_doc = read_json_object(rp)
                cid = rec_doc.get("candidate_id")
                asha = rec_doc.get("artifact_sha256") or rec_doc.get("artifact_sha")
                oscore = rec_doc.get("online_score")
                rec_subnet = rec_doc.get("subnet_id")
                rec_comp = rec_doc.get("competition")
                seal_refs = seal_doc.get("refs") if isinstance(seal_doc.get("refs"), list) else []
                expected_subnet = darvin_cfg.get("subnet_id")
                expected_comp = darvin_cfg.get("competition")

                subnet_ok = expected_subnet is not None and rec_subnet == expected_subnet
                comp_ok = expected_comp is not None and rec_comp == expected_comp
                in_seal_refs = isinstance(cid, str) and cid in seal_refs
                score_ok = isinstance(oscore, (int, float)) and not isinstance(oscore, bool) and math.isfinite(oscore)

                ver = (
                    _verify_promoted_artifact_sha(term_host, cid, asha)
                    if isinstance(cid, str) and isinstance(asha, str)
                    else {"verified": False, "error": "missing_cid_or_sha"}
                )
                online_verified = bool(subnet_ok and comp_ok and in_seal_refs and score_ok and ver["verified"])
                if online_verified and isinstance(cid, str) and isinstance(asha, str):
                    online_verified_candidate_id = cid
                    online_verified_artifact_sha = asha
                online_check_detail.update(
                    {
                        "receipt_path": str(rp),
                        "candidate_id": cid,
                        "artifact_sha": asha,
                        "in_seal_refs": in_seal_refs,
                        "subnet_matched": subnet_ok,
                        "competition_matched": comp_ok,
                        "score_finite": score_ok,
                        "artifact_verified": ver["verified"],
                        "match_kind": ver.get("match_kind"),
                        "online_score": oscore if (score_ok and online_verified) else None,
                    }
                )
            except Exception as exc:
                online_check_detail["error"] = f"online_receipt_parse_error:{exc}"

    return {
        "repo_kind": "darvin",
        "terminal_run_id": terminal_run_id,
        "chain_segments": chain,
        "local_selection_authority": "RESULT.seal" if has_terminal_result else "unsealed_no_result",
        "local_authority_ok": local_authority_ok,
        "root_host_result_byte_equal": result_cmp["byte_equal"],
        "writer_exited": writer_exited,
        "box_stopped": box_stopped,
        "seal_refs": seal_doc.get("refs") if isinstance(seal_doc, dict) else [],
        "seal_dev_score": seal_doc.get("dev_score") if isinstance(seal_doc, dict) else None,
        "online_score_verified": online_verified,
        "online_verified_candidate_id": online_verified_candidate_id,
        "online_verified_artifact_sha": online_verified_artifact_sha,
        "online_check": online_check_detail,
        "session_chain_summary": {
            "terminal_session_id": term_sid,
            "terminal_event_count": len(term_refs),
            "prior_segment_ref_count": len(prior_segment_refs),
            "side_branch_count": len(side_branch_refs),
            "side_branch_refs": side_branch_refs,
            "content_conflict_count": len(content_conflict_refs),
            "content_conflict_refs": content_conflict_refs,
        },
    }


def _is_confined_to_any(target: Path, allowed_roots: tuple[Path, ...]) -> bool:
    for root in allowed_roots:
        try:
            assert_confined_to(target, root, allow_missing_leaf=False)
            return True
        except Exception:
            continue
    return False


def inspect_research_receipts(
    run_id: str,
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
) -> dict[str, Any]:
    """Validate Research SEAL/RESULT & official_grade with strict Must-Fix #9 authorization gate.

    Grants allow_l2=True, allow_seat_pair=True, allow_primary_rsi_analysis=True ONLY when ALL 4 hold:
      1. Protected host SEAL.json & RESULT.json exist AND match root byte-for-byte;
      2. submission_path is confined inside state_dir/host or run_path/work AND disk SHA == submission_sha256;
      3. grader_verified is True AND valid_submission is True;
      4. submission_sha256 matches real disk-recomputed SEAL artifact SHA.
    """
    validate_single_segment(run_id, "run_id")
    state_dir = Path(state_root) / run_id
    run_doc = read_json_object(state_dir / "RUN.json")
    run_path = Path(run_doc["run_path"])
    host_dir = state_dir / "host"

    seal_cmp = _compare_root_host_file(run_path, host_dir, "SEAL.json")
    result_cmp = _compare_root_host_file(run_path, host_dir, "RESULT.json")
    host_receipts_byte_equal = bool(seal_cmp["byte_equal"] and result_cmp["byte_equal"])
    seal_doc = seal_cmp["host_doc"] or {}
    result_doc = result_cmp["host_doc"] or {}

    # Must-Fix #9: Require protected host receipts (root-only receipt is NEVER authoritative!)
    if not host_receipts_byte_equal:
        return {
            "repo_kind": "rsi_research",
            "run_id": run_id,
            "status": "unbound",
            "usage_scope": "forbidden_missing_or_mismatched_host_receipts",
            "allow_l2": False,
            "allow_seat_pair": False,
            "allow_primary_rsi_analysis": False,
            "allow_examiner_diagnostic": False,
            "root_host_byte_equal": {
                "SEAL.json": seal_cmp["byte_equal"],
                "RESULT.json": result_cmp["byte_equal"],
            },
        }

    official_grade = seal_doc.get("official_grade") or result_doc.get("official_grade")
    if not isinstance(official_grade, dict):
        return {
            "repo_kind": "rsi_research",
            "run_id": run_id,
            "status": "unbound",
            "usage_scope": "forbidden_missing_official_grade",
            "allow_l2": False,
            "allow_seat_pair": False,
            "allow_primary_rsi_analysis": False,
            "allow_examiner_diagnostic": False,
            "root_host_byte_equal": {
                "SEAL.json": seal_cmp["byte_equal"],
                "RESULT.json": result_cmp["byte_equal"],
            },
        }

    grader_verified = official_grade.get("grader_verified") is True
    valid_submission = official_grade.get("valid_submission") is True
    graded_source = str(official_grade.get("graded_source") or "")
    expected_sha = official_grade.get("submission_sha256")
    sub_path_raw = official_grade.get("submission_path")

    # Path confinement + real disk byte SHA verification
    allowed_sub_roots = (host_dir, run_path / "work")
    actual_sha: str | None = None
    bytes_verified = False
    path_confined = False
    byte_check_error: str | None = None
    if isinstance(sub_path_raw, str) and sub_path_raw and isinstance(expected_sha, str) and expected_sha:
        sp = Path(sub_path_raw)
        if not sp.is_file() or sp.is_symlink():
            byte_check_error = "submission_file_missing_or_symlink"
        elif not _is_confined_to_any(sp, allowed_sub_roots):
            byte_check_error = "submission_path_escapes_allowed_roots"
        else:
            path_confined = True
            actual_sha = sha256_file(sp)
            bytes_verified = actual_sha == expected_sha
            if not bytes_verified:
                byte_check_error = "submission_sha256_mismatch"
    else:
        byte_check_error = "missing_submission_path_or_sha256"

    # Recompute SEAL primary seat artifact SHA on disk
    seal_refs = seal_doc.get("refs") if isinstance(seal_doc.get("refs"), list) else []
    seal_primary_ref = seal_refs[0] if seal_refs else None
    seal_artifact_sha: str | None = None
    seal_disk_verified = False
    if isinstance(seal_primary_ref, str):
        asha_map = seal_doc.get("artifact_sha256s") or {}
        if isinstance(asha_map, dict) and isinstance(asha_map.get(seal_primary_ref), str):
            seal_artifact_sha = asha_map[seal_primary_ref]
        else:
            seat = (seal_doc.get("seats") or {}).get(seal_primary_ref)
            if isinstance(seat, dict) and isinstance(seat.get("entry_sha256"), str):
                seal_artifact_sha = seat["entry_sha256"]
        if isinstance(seal_artifact_sha, str):
            seal_disk_verified = _verify_promoted_artifact_sha(host_dir, seal_primary_ref, seal_artifact_sha)["verified"]

    matches_seal_artifact = bool(
        seal_disk_verified
        and isinstance(expected_sha, str)
        and isinstance(seal_artifact_sha, str)
        and expected_sha == seal_artifact_sha
    )

    # Strict Must-Fix #9 authorization matrix:
    if not bytes_verified or not grader_verified:
        status = "unbound"
        allow_l2 = False
        allow_seat_pair = False
        allow_primary_rsi_analysis = False
        allow_examiner_diagnostic = False
        usage_scope = "forbidden_unbound"
    elif not valid_submission:
        # Production runner can set grader_verified=True + submission_sha256 even on invalid_submission!
        status = "invalid_submission_rejected"
        allow_l2 = False
        allow_seat_pair = False
        allow_primary_rsi_analysis = False
        allow_examiner_diagnostic = True
        usage_scope = "examiner_diagnostic_only_invalid_submission"
    elif not matches_seal_artifact:
        status = "grade_only"
        allow_l2 = False
        allow_seat_pair = False
        allow_primary_rsi_analysis = False
        allow_examiner_diagnostic = True
        usage_scope = "examiner_restricted_diagnostic_and_sensitivity_only"
    else:
        status = "verified_matched"
        allow_l2 = True
        allow_seat_pair = True
        allow_primary_rsi_analysis = True
        allow_examiner_diagnostic = True
        usage_scope = "verified_official_grade_bound_to_seal"

    return {
        "repo_kind": "rsi_research",
        "run_id": run_id,
        "status": status,
        "usage_scope": usage_scope,
        "allow_l2": allow_l2,
        "allow_seat_pair": allow_seat_pair,
        "allow_primary_rsi_analysis": allow_primary_rsi_analysis,
        "allow_examiner_diagnostic": allow_examiner_diagnostic,
        "root_host_byte_equal": {
            "SEAL.json": seal_cmp["byte_equal"],
            "RESULT.json": result_cmp["byte_equal"],
        },
        "grader_verified": grader_verified,
        "valid_submission": valid_submission,
        "graded_source": graded_source,
        "submission_sha256": expected_sha,
        "actual_disk_sha256": actual_sha,
        "path_confined": path_confined,
        "bytes_verified": bytes_verified,
        "byte_check_error": byte_check_error,
        "seal_primary_ref": seal_primary_ref,
        "seal_artifact_sha256": seal_artifact_sha,
        "seal_disk_verified": seal_disk_verified,
        "matches_seal_artifact": matches_seal_artifact,
        "raw_score": official_grade.get("raw_score"),
        "normalized_score": official_grade.get("normalized_score"),
    }


def inspect_run_receipts(run_id: str, *, state_root: Path = DEFAULT_STATE_ROOT) -> dict[str, Any]:
    validate_single_segment(run_id, "run_id")
    judge_path = Path(state_root) / run_id / "JUDGE.json"
    assert_confined_to(judge_path, Path(state_root), allow_missing_leaf=False)
    judge_doc = read_json_object(judge_path)
    task = judge_doc.get("task")
    if task == "kaggle":
        return inspect_kaggle_receipts(run_id, state_root=state_root)
    if task == "darvin":
        return inspect_darvin_receipts(run_id, state_root=state_root)
    if task == "rsi_research":
        return inspect_research_receipts(run_id, state_root=state_root)
    raise ValueError(f"Unsupported task kind in JUDGE.json for {run_id}: {task!r}")
