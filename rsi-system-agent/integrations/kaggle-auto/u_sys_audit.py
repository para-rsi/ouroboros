"""Audit P/M adoption and calibrate local development scores against MID feedback."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from .u_sys_runtime import _safe_load_json
    from .u_sys_telemetry import _infer_competition_and_run_name, inspect_single_run
else:
    from u_sys_runtime import _safe_load_json
    from u_sys_telemetry import _infer_competition_and_run_name, inspect_single_run


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def audit_p_adoption(run_root: Path, update_record_path: Path) -> dict[str, Any]:
    """Deterministically verify U -> P -> Next-Round Decision traceability:
    1. rule_adopted: Did the run freeze and load the candidate P (SHA-256 match)?
    2. decision_changed: Did Director change decision timing / post-feedback dispatches?
    3. score_benefited: Did verified Public LB improve or hold relative to T0 floor?
    """
    run_root = Path(run_root).resolve()
    run_dir = run_root if (run_root / "STATE.json").is_file() or (run_root / "CONFIG.json").is_file() else (run_root / "run")
    record = _safe_load_json(Path(update_record_path))
    if not isinstance(record, dict):
        raise ValueError(f"Malformed UPDATE_RECORD.json: {update_record_path}")

    cand_meta = record.get("candidate") or {}
    parent_meta = record.get("parent") or {}
    entrypoint = str(cand_meta.get("entrypoint") or "SKILL.md")
    frozen_p = run_dir / "inputs" / "p_path" / entrypoint
    loaded_sha = _sha256_file(frozen_p)
    cand_sha = str(cand_meta.get("sha256") or "")
    parent_sha = str(parent_meta.get("sha256") or "")

    if loaded_sha is None:
        matched_version = "missing"
    elif cand_sha and loaded_sha == cand_sha:
        matched_version = "candidate"
    elif parent_sha and loaded_sha == parent_sha:
        matched_version = "parent"
    else:
        matched_version = "other"

    loaded_text = frozen_p.read_text(encoding="utf-8", errors="replace") if frozen_p.is_file() else ""
    clause_list: list[str] = []
    if isinstance(record.get("new_clause"), str) and record["new_clause"].strip():
        clause_list.append(record["new_clause"].strip())
    for c in (record.get("added_clauses") or []):
        if isinstance(c, str) and c.strip():
            clause_list.append(c.strip())
    clauses_matched = sum(1 for c in clause_list if c in loaded_text or c[:32] in loaded_text)
    new_clause_present = bool(
        (clause_list and clauses_matched == len(clause_list))
        or (matched_version == "candidate" and bool(cand_sha))
    )

    cfg = _safe_load_json(run_dir / "CONFIG.json") or _safe_load_json(run_root / "run-meta" / "CONFIG.json") or {}
    state = _safe_load_json(run_dir / "STATE.json") or {}
    ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}

    inputs_cfg = cfg.get("inputs") or {}
    rule_adopted = {
        "matched_version": matched_version,
        "adopted_candidate": matched_version == "candidate",
        "loaded_sha256": loaded_sha,
        "expected_candidate_sha256": cand_sha,
        "expected_parent_sha256": parent_sha,
        "frozen_p_file": str(frozen_p),
        "config_p_path": inputs_cfg.get("p_path"),
        "config_p_version": inputs_cfg.get("p_version"),
        "new_clause_present": new_clause_present,
    }

    # Parse events.jsonl for MID timing and post-feedback decision impact
    events_path = run_dir / "events.jsonl"
    events: list[dict[str, Any]] = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    events.append(obj)
            except json.JSONDecodeError:
                continue

    run_start_epoch = cfg.get("started_epoch") or (events[0].get("epoch") if events else None)
    quota_unlock_epoch = None
    first_mid_submit_epoch = None
    first_mid_submit_decision_id = None
    mid_submit_count = 0
    first_mid_feedback_epoch = None
    first_mid_public_score = None
    finish_epoch = None
    deferred_after_unlock = 0

    for ev in events:
        etype = ev.get("type")
        ep = ev.get("epoch")
        if etype == "mid.quota_resolved" and int(ev.get("max_mid") or 0) >= 1 and quota_unlock_epoch is None:
            quota_unlock_epoch = ep
        elif etype == "decision":
            dec = ev.get("decision") or {}
            if dec.get("mid_submit") is not None:
                mid_submit_count += 1
                if first_mid_submit_epoch is None:
                    first_mid_submit_epoch = ep
                    first_mid_submit_decision_id = dec.get("id")
            if dec.get("action") == "finish":
                finish_epoch = ep
        elif etype == "mid.feedback":
            for upd in (ev.get("updates") or []):
                if upd.get("phase") == "scored" and upd.get("public_score") is not None:
                    if first_mid_feedback_epoch is None:
                        first_mid_feedback_epoch = ep
                        first_mid_public_score = float(upd["public_score"])

    if quota_unlock_epoch is None:
        q_info = ledger.get("quota") or {}
        if int(q_info.get("max_mid") or 0) >= 1:
            quota_unlock_epoch = q_info.get("checked_epoch") or run_start_epoch
        elif first_mid_submit_epoch is not None:
            quota_unlock_epoch = run_start_epoch
    if finish_epoch is None and events:
        finish_epoch = events[-1].get("epoch")

    for ev in events:
        if ev.get("type") != "decision":
            continue
        ep = ev.get("epoch")
        dec = ev.get("decision") or {}
        if quota_unlock_epoch is not None and ep is not None and ep >= quota_unlock_epoch:
            if first_mid_submit_epoch is None or ep < first_mid_submit_epoch:
                if dec.get("mid_submit") is None and dec.get("action") != "finish":
                    deferred_after_unlock += 1

    post_feedback_dispatches = 0
    decisions_citing_mid_after_feedback = 0
    if first_mid_feedback_epoch is not None:
        for ev in events:
            ep = ev.get("epoch")
            if ep is None or ep <= first_mid_feedback_epoch:
                continue
            if ev.get("type") == "dispatch":
                post_feedback_dispatches += 1
            elif ev.get("type") == "decision":
                dec = ev.get("decision") or {}
                refs_txt = " ".join(str(x) for x in (dec.get("evidence_refs") or []))
                reason_txt = str(dec.get("reason") or "")
                hay = (refs_txt + " " + reason_txt).lower()
                if any(tok in hay for tok in ("mid_feedback", "mid_submissions", "mid_ledger", "mid ", "公榜", "public_score")):
                    decisions_citing_mid_after_feedback += 1

    delay_s = (
        round(float(first_mid_submit_epoch) - float(quota_unlock_epoch), 1)
        if first_mid_submit_epoch is not None and quota_unlock_epoch is not None
        else None
    )
    actionable_s = (
        round(float(finish_epoch) - float(first_mid_feedback_epoch), 1)
        if finish_epoch is not None and first_mid_feedback_epoch is not None
        else None
    )

    decision_changed = {
        "quota_unlock_epoch": quota_unlock_epoch,
        "first_mid_submit_epoch": first_mid_submit_epoch,
        "first_mid_submit_decision_id": first_mid_submit_decision_id,
        "mid_submit_count": mid_submit_count,
        "deferred_decisions_after_unlock": deferred_after_unlock,
        "delay_unlock_to_first_mid_seconds": delay_s,
        "first_mid_feedback_epoch": first_mid_feedback_epoch,
        "first_mid_public_score": first_mid_public_score,
        "finish_epoch": finish_epoch,
        "actionable_window_after_first_feedback_seconds": actionable_s,
        "dispatches_after_first_feedback": post_feedback_dispatches,
        "decisions_citing_mid_after_feedback": decisions_citing_mid_after_feedback,
        "causal_attribution_note": (
            "Temporal ordering alone does not prove causation; inspect post-feedback decision reasons/evidence_refs "
            "and real next-round LB receipts to verify causal cross-round benefit."
        ),
    }

    # Layer 3: Score outcome vs T0 floor
    mode = ((cfg.get("selection") or {}).get("mode")
            or (cfg.get("evaluation") or {}).get("mode")
            or (cfg.get("task") or {}).get("metrics", {}).get("direction", "max"))
    sign = 1.0 if mode == "max" else -1.0
    t0_score = (cfg.get("mid_submissions") or {}).get("t0_public_score")
    mid_scores: list[float] = []
    for item in (ledger.get("items") or {}).values():
        if isinstance(item, dict) and item.get("phase") == "scored" and item.get("public_score") is not None:
            sc = float(item["public_score"])
            if item.get("task_id") == "t0-baseline":
                t0_score = sc
            else:
                mid_scores.append(sc)
    if not mid_scores:
        for k, v in (state.get("mid_public_scores") or {}).items():
            if isinstance(v, (int, float)) and not str(k).startswith("t0-baseline"):
                mid_scores.append(float(v))
    best_mid = max(mid_scores, key=lambda x: sign * x) if mid_scores else None
    delta_vs_t0 = round(sign * (best_mid - float(t0_score)), 6) if (best_mid is not None and t0_score is not None) else None
    sel = state.get("selection") or {}

    score_benefited = {
        "reference_scope": "uncontrolled_single_run_reference",
        "mode": mode,
        "t0_public_score": float(t0_score) if t0_score is not None else None,
        "best_mid_public_score": best_mid,
        "delta_best_mid_vs_t0": delta_vs_t0,
        "beat_t0_on_mid": bool(delta_vs_t0 is not None and delta_vs_t0 > 0),
        "final_selection_task_id": sel.get("task_id"),
        "final_selection_path": sel.get("path"),
        "note": (
            "Uncontrolled single-run reference only (shared daily Kaggle quota precludes clean "
            "concurrent A/B); evaluate rule adoption via rule_adopted and decision_changed."
        ),
    }

    # Layer 4 (Generalized u2 + prior-art / deep_research ROI): works beyond u1 MID timing!
    run_summary_for_u2 = inspect_single_run(run_root if (run_root / "run").is_dir() else run_dir.parent)
    prior_findings_files = sorted(
        p.name for p in (run_dir / "inputs" / "m_path").glob("PRIOR_FINDINGS*.md")
    ) if (run_dir / "inputs" / "m_path").is_dir() else []
    if (run_dir / "inputs").is_dir():
        for p in sorted((run_dir / "inputs").glob("PRIOR_FINDINGS*.md")):
            if p.name not in prior_findings_files:
                prior_findings_files.append(p.name)
    prior_cited_decisions = 0
    for ev in events:
        if ev.get("type") == "decision":
            dec = ev.get("decision") or {}
            hay = (" ".join(str(x) for x in (dec.get("evidence_refs") or [])) + " " + str(dec.get("reason") or "")).lower()
            if any(tok in hay for tok in ("prior_findings", "prior-art", "prior_art", "deep_research", "paper_search")):
                prior_cited_decisions += 1
    cand_dev_vals: list[float] = []
    for rec in (state.get("candidates") or []):
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        he = ret_c.get("host_evaluation")
        v = None
        if isinstance(he, str) and Path(he).is_file():
            rd = _safe_load_json(Path(he))
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                v = float(rd["value"])
        if v is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            v = float(ret_c["evaluation"]["value"])
        if v is not None:
            cand_dev_vals.append(v)
    improving_cands = 0
    if cand_dev_vals:
        best_so_far = cand_dev_vals[0]
        for v in cand_dev_vals[1:]:
            if sign * v > sign * best_so_far:
                improving_cands += 1
                best_so_far = v
    total_res_calls = int(run_summary_for_u2.get("total_paper_search_count") or 0) + int(run_summary_for_u2.get("total_deep_research_count") or 0)
    rollback_hits: list[str] = []
    if (run_summary_for_u2.get("frontier_request_share") or 0.0) >= 0.85 and not run_summary_for_u2.get("tiers_collapsed"):
        rollback_hits.append(f"frontier_request_share={run_summary_for_u2['frontier_request_share']:.1%}>=85%")
    if run_summary_for_u2.get("total_dispatches", 0) >= 4 and run_summary_for_u2.get("valid_candidate_rate", 1.0) < 0.35:
        rollback_hits.append(f"valid_candidate_rate={run_summary_for_u2['valid_candidate_rate']:.1%}<35%")
    if run_summary_for_u2.get("output_length_rate", 0.0) >= 0.20:
        rollback_hits.append(f"output_length_rate={run_summary_for_u2['output_length_rate']:.1%}>=20%")

    u2_clause_metrics = {
        "frontier_request_share": run_summary_for_u2.get("frontier_request_share"),
        "tiers_collapsed": run_summary_for_u2.get("tiers_collapsed"),
        "gpu_job_median_seconds": run_summary_for_u2.get("gpu_job_median_seconds"),
        "valid_candidate_rate": run_summary_for_u2.get("valid_candidate_rate"),
        "noop_rate": run_summary_for_u2.get("noop_rate"),
        "merge_task_share": run_summary_for_u2.get("merge_task_share"),
        "refuted_unscored_count": len(run_summary_for_u2.get("refuted_unscored_candidates") or []),
        "rollback_triggers_hit": rollback_hits,
    }
    research_roi = {
        "prior_findings_files": prior_findings_files,
        "prior_findings_cited_decisions": prior_cited_decisions,
        "total_paper_search_count": run_summary_for_u2.get("total_paper_search_count", 0),
        "repeated_paper_search_count": run_summary_for_u2.get("repeated_paper_search_count", 0),
        "total_deep_research_count": run_summary_for_u2.get("total_deep_research_count", 0),
        "repeated_deep_research_count": run_summary_for_u2.get("repeated_deep_research_count", 0),
        "candidates_improving_dev": improving_cands,
        "research_calls_per_improving_candidate": round(total_res_calls / improving_cands, 2) if improving_cands else None,
    }

    return {
        "schema_version": 2,
        "audit_scope": "mechanism_verification_only",
        "update_id": record.get("update_id"),
        "update_target": record.get("update_target"),
        "run_dir": str(run_dir),
        "rule_adopted": rule_adopted,
        "decision_changed": decision_changed,
        "score_benefited": score_benefited,
        "u2_clause_metrics": u2_clause_metrics,
        "research_roi": research_roi,
    }


def _candidate_sha_dev_map(run_dir: Path, state: dict[str, Any]) -> dict[str, tuple[float, str]]:
    """Map candidate delivery SHA256 (full lowercase and 16-char prefix) -> (dev_score, candidate_id)."""
    import hashlib

    def _sha256_file(path_s: str | None) -> str | None:
        if not path_s:
            return None
        try:
            p = Path(path_s)
            if not p.is_file():
                return None
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest().lower()
        except OSError:
            return None

    out: dict[str, tuple[float, str]] = {}
    for rec in (state.get("candidates") or []):
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        val = None
        he = ret_c.get("host_evaluation")
        if isinstance(he, str) and Path(he).is_file():
            rd = _safe_load_json(Path(he))
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                val = float(rd["value"])
        if val is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            val = float(ret_c["evaluation"]["value"])
        if val is None:
            continue
        cid = str(rec.get("id") or rec.get("task_id") or "")
        shas: set[str] = set()
        if isinstance(rec.get("delivery_identity"), dict) and rec["delivery_identity"].get("sha256"):
            shas.add(str(rec["delivery_identity"]["sha256"]).strip().lower())
        cand_obj = ret_c.get("candidate") if isinstance(ret_c.get("candidate"), dict) else {}
        for pkey in ("delivery_path", "path"):
            s = _sha256_file(cand_obj.get(pkey))
            if s:
                shas.add(s)
        dv = ret_c.get("delivery_validation")
        if isinstance(dv, dict) and dv.get("candidate"):
            s = _sha256_file(str(dv.get("candidate")))
            if s:
                shas.add(s)
        if rec.get("candidate_sha256"):
            shas.add(str(rec["candidate_sha256"]).strip().lower())
        for s in shas:
            if not s:
                continue
            out.setdefault(s, (val, cid))
            if len(s) >= 16:
                out.setdefault(s[:16], (val, cid))
    return out


def _candidate_dev_map(run_dir: Path, state: dict[str, Any]) -> dict[str, float]:
    """Map candidate_record_id / candidate_name / task_id -> verified local dev score."""
    out: dict[str, float] = {}
    for rec in (state.get("candidates") or []):
        if not isinstance(rec, dict):
            continue
        ret_c = rec.get("return") if isinstance(rec.get("return"), dict) else {}
        val = None
        he = ret_c.get("host_evaluation")
        if isinstance(he, str) and Path(he).is_file():
            rd = _safe_load_json(Path(he))
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                val = float(rd["value"])
        if val is None and isinstance(ret_c.get("evaluation"), dict) and isinstance(ret_c["evaluation"].get("value"), (int, float)):
            val = float(ret_c["evaluation"]["value"])
        if val is None:
            continue
        cid = str(rec.get("id") or "")
        tid = str(rec.get("task_id") or "")
        if cid:
            out[cid] = val
            out[cid.replace(":", "-")] = val
        if tid and tid not in out:
            out[tid] = val
    # Also scan run/evaluations/*/RECEIPT.json directly
    ev_dir = run_dir / "evaluations"
    if ev_dir.is_dir():
        for rec_p in sorted(ev_dir.glob("*/RECEIPT.json")):
            rd = _safe_load_json(rec_p)
            if isinstance(rd, dict) and rd.get("valid") is not False and isinstance(rd.get("value"), (int, float)):
                out.setdefault(rec_p.parent.name, float(rd["value"]))
    return out


def extract_cv_lb_calibration(run_roots: list[Path]) -> dict[str, Any]:
    """Build cross-run CV <-> Real Kaggle MID LB calibration pairs & detect direction reversals.

    Only complete (local_dev, real_lb) observations update the paired comparison state
    (preventing phantom reversals when an intermediate MID record lacks a local dev score).
    LB-only scored records are tracked separately in `lb_only_records`.
    """
    pairs: list[dict[str, Any]] = []
    lb_only_records: list[dict[str, Any]] = []
    reversals: list[dict[str, Any]] = []
    per_run_eval_gate: list[dict[str, Any]] = []
    for rr in run_roots:
        run_root = Path(rr).resolve()
        run_dir = run_root / "run"
        cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}
        state = _safe_load_json(run_dir / "STATE.json") or {}
        ledger = _safe_load_json(run_dir / "control" / "MID_LEDGER.json") or {}
        mode = str(
            (cfg.get("selection") or {}).get("mode")
            or (cfg.get("evaluation") or {}).get("mode")
            or "max"
        )
        sign = 1.0 if mode == "max" else -1.0
        comp, platform, run_name = _infer_competition_and_run_name(run_root, cfg, ledger.get("competition"))
        is_darvin = platform == "darvin" or comp.startswith("darvin-")
        mid_enabled = bool((cfg.get("mid_submissions") or {}).get("enabled"))
        t0_lb = (cfg.get("mid_submissions") or {}).get("t0_public_score")
        eval_cmd = (cfg.get("evaluation") or {}).get("command") or []
        scorer_path = next((str(x) for x in eval_cmd if isinstance(x, str) and x.endswith(".py")), None)
        has_disc = (run_dir / "inputs" / "DISCUSSIONS_BRIEF.md").is_file()
        dev_map = _candidate_dev_map(run_dir, state)
        sha_dev_map = _candidate_sha_dev_map(run_dir, state)
        items = list((ledger.get("items") or {}).values()) if isinstance(ledger.get("items"), dict) else []
        scored_items = [
            it for it in items
            if isinstance(it, dict) and it.get("phase") == "scored" and isinstance(it.get("public_score"), (int, float))
        ]
        scored_items.sort(key=lambda x: float(x.get("created_epoch") or 0.0))
        prev_pair_dev: float | None = None
        prev_pair_lb: float | None = None
        run_pairs: list[dict[str, Any]] = []
        run_reversals = 0
        for it in scored_items:
            cid_rec = str(it.get("candidate_record_id") or "")
            cand_name = str(it.get("candidate") or "")
            tid = str(it.get("task_id") or "")
            fp_hex = str(it.get("bundle_fingerprint") or "").strip().lower()
            has_explicit_version = bool(
                (cid_rec and ":" in cid_rec)
                or (cand_name and ":" in cand_name)
                or (cand_name and tid and cand_name != tid)
            )
            local_dev = None
            matched_cid_via_sha = ""
            for key_cand in (
                cid_rec,
                cid_rec.replace(":", "-") if cid_rec else "",
                cand_name,
                cand_name.replace(":", "-") if cand_name else "",
            ):
                if key_cand and key_cand in dev_map:
                    local_dev = dev_map[key_cand]
                    break
            if local_dev is None and not has_explicit_version and tid:
                local_dev = dev_map.get(tid)
            # Fallback: bind aliased/unbound MID receipt to registered candidate via exact SHA256 fingerprint
            if local_dev is None and fp_hex:
                sha_hit = sha_dev_map.get(fp_hex) or (sha_dev_map.get(fp_hex[:16]) if len(fp_hex) >= 16 else None)
                if sha_hit is not None:
                    local_dev, matched_cid_via_sha = sha_hit
            real_lb = float(it["public_score"])
            if tid == "t0-baseline" and t0_lb is None:
                t0_lb = real_lb
            delta_t0_lb = round(sign * (real_lb - float(t0_lb)), 6) if isinstance(t0_lb, (int, float)) else None
            has_complete_pair = local_dev is not None
            delta_dev_prev = (
                round(sign * (local_dev - prev_pair_dev), 6)
                if (has_complete_pair and prev_pair_dev is not None)
                else None
            )
            delta_lb_prev = (
                round(sign * (real_lb - prev_pair_lb), 6)
                if (has_complete_pair and prev_pair_lb is not None)
                else None
            )
            rev = bool(
                has_complete_pair
                and delta_dev_prev is not None
                and delta_lb_prev is not None
                and abs(delta_dev_prev) > 1e-9
                and abs(delta_lb_prev) > 1e-9
                and (delta_dev_prev * delta_lb_prev < 0)
            )
            entry = {
                "run_name": run_name,
                "run_root": str(run_root),
                "competition": comp,
                "platform": platform,
                "mode": mode,
                "task_id": tid,
                "candidate_id": cid_rec or matched_cid_via_sha or cand_name,
                "bundle_fingerprint": fp_hex or None,
                "local_dev": local_dev,
                "real_lb": real_lb,
                "t0_lb": float(t0_lb) if isinstance(t0_lb, (int, float)) else None,
                "delta_lb_vs_t0": delta_t0_lb,
                "delta_dev_vs_prev": delta_dev_prev,
                "delta_lb_vs_prev": delta_lb_prev,
                "direction_reversal": rev,
                "account_name": it.get("account_name"),
                "kaggle_owner": it.get("kaggle_owner"),
                "submission_ref": it.get("submission_ref"),
                "artifact_path": it.get("submission_csv") or it.get("bundle_dir") or it.get("workspace"),
            }
            if has_complete_pair:
                pairs.append(entry)
                run_pairs.append(entry)
                if rev:
                    reversals.append(entry)
                    run_reversals += 1
                prev_pair_dev = local_dev
                prev_pair_lb = real_lb
            else:
                lb_only_records.append(entry)
        # Per-run default Eval Calibration Gate verdict (Track D)
        t0_dev = dev_map.get("t0-baseline")
        if t0_dev is None:
            for rec in (state.get("candidates") or []):
                if isinstance(rec, dict):
                    cid0 = str(rec.get("id") or "")
                    tid0 = str(rec.get("task_id") or "")
                    if cid0.startswith("baseline") or tid0.startswith("baseline") or tid0 == "t0-baseline":
                        t0_dev = dev_map.get(cid0) or dev_map.get(tid0)
                        if t0_dev is not None:
                            break
        max_abs_gap = max((abs(float(p["local_dev"]) - float(p["real_lb"])) for p in run_pairs), default=None)
        max_rel_gap = max(
            (abs(float(p["local_dev"]) - float(p["real_lb"])) / max(abs(float(p["real_lb"])), 1e-9) for p in run_pairs),
            default=None,
        )
        t0_dev_gain_lb_drop = (
            isinstance(t0_dev, (int, float))
            and any(
                sign * (float(p["local_dev"]) - float(t0_dev)) > 1e-6
                and isinstance(p.get("delta_lb_vs_t0"), (int, float))
                and float(p["delta_lb_vs_t0"]) < -1e-6
                for p in run_pairs
            )
        )
        if run_reversals > 0 or t0_dev_gain_lb_drop:
            verdict = "UPGRADE_EVAL"
            verdict_reason = (
                f"{run_reversals} direction reversal(s)"
                if run_reversals > 0
                else f"local dev beat T0 ({t0_dev:.6g}) while real LB regressed vs T0 LB"
            )
        elif not run_pairs:
            if is_darvin and not mid_enabled:
                verdict = "DARVIN_OFFLINE_EVAL"
                verdict_reason = "Darvin offline-eval run; audit via local dev scores, repeat-eval stability, and external online feedback receipts"
            else:
                verdict = "CALIBRATE_FIRST"
                if isinstance(t0_dev, (int, float)) and isinstance(t0_lb, (int, float)):
                    t0_gap = abs(float(t0_dev) - float(t0_lb))
                    t0_rel = t0_gap / max(abs(float(t0_lb)), 1e-9)
                    verdict_reason = (
                        f"no scored CV<->LB pairs in run (T0 dev={t0_dev:.4f} vs T0 LB={t0_lb:.4f}, "
                        f"shift={t0_rel:.1%}); audit DISCUSSIONS_BRIEF & calibrate"
                    )
                else:
                    verdict_reason = "no scored CV<->LB pairs in this run; audit against DISCUSSIONS_BRIEF & obtain MID LB"
        elif max_rel_gap is not None and max_rel_gap > 0.02 and (max_abs_gap or 0.0) > 0.01:
            verdict = "UPGRADE_EVAL"
            lb_reg_note = (
                "; best MID LB regressed vs T0"
                if any(isinstance(p.get("delta_lb_vs_t0"), (int, float)) and float(p["delta_lb_vs_t0"]) < -1e-6 for p in run_pairs)
                else ""
            )
            verdict_reason = f"large CV<->LB drift (abs={max_abs_gap:.4f}, rel={max_rel_gap:.1%}{lb_reg_note})"
        else:
            verdict = "KEEP"
            verdict_reason = f"{len(run_pairs)} aligned CV<->LB pair(s), max_abs_gap={max_abs_gap:.6f}"
        per_run_eval_gate.append({
            "run_name": run_name,
            "competition": comp,
            "platform": platform,
            "mode": mode,
            "scorer_path": scorer_path,
            "has_discussions_brief": has_disc,
            "t0_dev": float(t0_dev) if isinstance(t0_dev, (int, float)) else None,
            "t0_lb": float(t0_lb) if isinstance(t0_lb, (int, float)) else None,
            "scored_pairs": len(run_pairs),
            "reversals": run_reversals,
            "max_abs_gap": round(max_abs_gap, 6) if max_abs_gap is not None else None,
            "max_rel_gap": round(max_rel_gap, 4) if max_rel_gap is not None else None,
            "verdict": verdict,
            "reason": verdict_reason,
        })
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_scored_pairs": len(pairs),
        "lb_only_count": len(lb_only_records),
        "reversal_count": len(reversals),
        "pairs": pairs,
        "lb_only_records": lb_only_records,
        "reversals": reversals,
        "per_run_eval_gate": per_run_eval_gate,
    }


def render_cv_lb_calibration_md(cal: dict[str, Any]) -> str:
    lines = [
        "# Cross-Competition Local CV <-> Real Kaggle LB Calibration",
        f"- Generated (UTC): `{cal['generated_utc']}`",
        f"- Complete CV↔LB pairs: `{cal['total_scored_pairs']}` | LB-only records: `{cal.get('lb_only_count', 0)}` | Direction reversals: `{cal['reversal_count']}`",
        "",
        "## Track D — Per-Run Eval Calibration Gate (Default U Audit)",
        "",
        "| Run | Competition | Verdict | Pairs | Reversals | Max Gap (abs / rel) | Discussions? | Reason |",
        "| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for g in cal.get("per_run_eval_gate") or []:
        gap_s = (
            f"{g['max_abs_gap']:.4f} / {g['max_rel_gap']:.1%}"
            if isinstance(g.get("max_abs_gap"), (int, float)) and isinstance(g.get("max_rel_gap"), (int, float))
            else "-"
        )
        lines.append(
            f"| `{g['run_name']}` | `{g['competition']}` | **{g['verdict']}** | {g['scored_pairs']} | "
            f"{g['reversals']} | {gap_s} | {'yes' if g.get('has_discussions_brief') else 'no'} | {g['reason']} |"
        )
    lines += [
        "",
        "## Observed CV <-> Real Kaggle LB Pairs",
        "",
        "| Run | Competition | Mode | Candidate | Local Dev | Real LB | Delta vs T0 LB | Reversal? | Account / Ref |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    all_rows = list(cal.get("pairs") or []) + list(cal.get("lb_only_records") or [])
    if not all_rows:
        lines.append("| _(none)_ | - | - | - | - | - | - | - | - |")
    for p in all_rows:
        dev_s = f"{p['local_dev']:.6f}" if isinstance(p["local_dev"], (int, float)) else "-"
        lb_s = f"{p['real_lb']:.6f}"
        dt0 = f"{p['delta_lb_vs_t0']:+.6f}" if isinstance(p["delta_lb_vs_t0"], (int, float)) else "-"
        rev_s = "YES" if p["direction_reversal"] else ("n/a" if p["local_dev"] is None else "no")
        acc_s = f"{p.get('account_name') or '-'} ({p.get('submission_ref') or '-'})"
        lines.append(
            f"| `{p['run_name']}` | `{p['competition']}` | `{p['mode']}` | `{p['candidate_id']}` | "
            f"{dev_s} | {lb_s} | {dt0} | {rev_s} | {acc_s} |"
        )
    return "\n".join(lines) + "\n"


def extract_account_sync_todo(
    cal: dict[str, Any],
    primary_owner: str = "zhitaoz",
    run_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Identify pool-account scored leaders and stranded unsubmitted local winners needing review."""
    darvin_run_roots = {
        str(Path(rs["run_root"]).resolve())
        for rs in (run_summaries or [])
        if rs.get("run_root")
        and (rs.get("platform") == "darvin" or str(rs.get("competition") or "").lower().startswith("darvin-"))
    }
    kaggle_run_names = {
        str(rs.get("run_name") or "")
        for rs in (run_summaries or [])
        if rs.get("platform") != "darvin" and not str(rs.get("competition") or "").lower().startswith("darvin-")
    }
    darvin_only_run_names = {
        str(rs.get("run_name") or "")
        for rs in (run_summaries or [])
        if rs.get("platform") == "darvin" or str(rs.get("competition") or "").lower().startswith("darvin-")
    } - kaggle_run_names

    by_run: dict[str, list[dict[str, Any]]] = {}
    for p in list(cal.get("pairs") or []) + list(cal.get("lb_only_records") or []):
        rec_platform = str(p.get("platform") or "").lower()
        rec_comp = str(p.get("competition") or "").lower()
        if rec_platform == "darvin" or rec_comp.startswith("darvin-"):
            continue
        rec_root_raw = p.get("run_root")
        if rec_root_raw:
            try:
                rec_root_norm = str(Path(rec_root_raw).resolve())
            except OSError:
                rec_root_norm = str(rec_root_raw)
            if rec_root_norm in darvin_run_roots:
                continue
            group_key = rec_root_norm
        else:
            if not rec_platform and str(p.get("run_name") or "") in darvin_only_run_names:
                continue
            group_key = f"{p.get('run_name') or ''}::{p.get('competition') or ''}"
        by_run.setdefault(group_key, []).append(p)
    todos: list[dict[str, Any]] = []
    for _gkey, plist in sorted(by_run.items(), key=lambda kv: (str(kv[1][0].get("run_name") or ""), kv[0])):
        rname = str(plist[0].get("run_name") or "")
        mode = plist[0]["mode"]
        sign = 1.0 if mode == "max" else -1.0
        best = max(plist, key=lambda x: sign * float(x["real_lb"]))
        owner = str(best.get("kaggle_owner") or "")
        beat_t0 = best.get("delta_lb_vs_t0") is None or float(best["delta_lb_vs_t0"]) > 0
        if owner and owner.lower() != primary_owner.lower() and beat_t0:
            item = {
                "run_name": rname,
                "competition": best["competition"],
                "mode": mode,
                "candidate_id": best["candidate_id"],
                "pool_account": best.get("account_name"),
                "kaggle_owner": owner,
                "real_lb": best["real_lb"],
                "t0_lb": best.get("t0_lb"),
                "delta_lb_vs_t0": best.get("delta_lb_vs_t0"),
                "submission_ref": best.get("submission_ref"),
                "artifact_path": best.get("artifact_path"),
                "action": f"Verify compliance & sync to primary `{primary_owner}` if above current primary LB",
            }
            if best.get("run_root"):
                item["run_root"] = best["run_root"]
            todos.append(item)

    stranded: list[dict[str, Any]] = []
    darvin_only = bool(run_summaries) and all(
        rs.get("platform") == "darvin" or str(rs.get("competition") or "").lower().startswith("darvin-")
        for rs in (run_summaries or [])
    )
    for rs in sorted(run_summaries or [], key=lambda x: str(x.get("run_name") or "")):
        if rs.get("platform") == "darvin" or str(rs.get("competition") or "").lower().startswith("darvin-"):
            continue
        cand_id = str(rs.get("best_dev_candidate") or "").strip()
        best_dev = rs.get("best_dev_score")
        if not cand_id or cand_id == "t0-baseline" or not isinstance(best_dev, (int, float)):
            continue
        scored_set = set(rs.get("scored_mid_candidates") or [])
        cand_variants = {cand_id, cand_id.replace(":", "-"), cand_id.replace("-", ":")}
        if scored_set & cand_variants:
            continue
        # SHA256 dedup: if this exact artifact fingerprint was already submitted & scored (under any alias), it is NOT stranded.
        scored_fps = {str(x).lower() for x in (rs.get("scored_mid_fingerprints") or []) if x}
        best_sha = str(rs.get("best_dev_artifact_sha256") or "").strip().lower()
        if best_sha and (best_sha in scored_fps or (len(best_sha) >= 16 and best_sha[:16] in scored_fps)):
            continue
        mode = str(rs.get("mode") or "max")
        sign = 1.0 if mode == "max" else -1.0
        t0_dev = rs.get("t0_dev_score")
        t0_lb = rs.get("t0_public_score")
        best_mid_lb = rs.get("best_mid_public_score")
        if isinstance(t0_dev, (int, float)):
            beat_local = sign * (float(best_dev) - float(t0_dev)) > 1e-12
            delta_dev = sign * (float(best_dev) - float(t0_dev))
        elif isinstance(t0_lb, (int, float)) and isinstance(best_mid_lb, (int, float)) and sign * (float(best_mid_lb) - float(t0_lb)) <= 1e-12:
            # Live MID LB already demonstrated this run's lineage is below/equal to historical T0 LB;
            # never fabricate a stranded winner from local dev spread when t0_dev is missing.
            beat_local = False
            delta_dev = None
        else:
            # No local T0 dev receipt and no contradicting MID LB: flag only when multiple verified candidates exist and best_dev beats the floor.
            lo = rs.get("non_t0_dev_score_min")
            hi = rs.get("non_t0_dev_score_max")
            beat_local = (
                int(rs.get("non_t0_dev_score_count") or 0) >= 2
                and isinstance(lo, (int, float))
                and isinstance(hi, (int, float))
                and (float(hi) - float(lo)) > 1e-12
            )
            delta_dev = (float(hi) - float(lo)) if beat_local else None
        if beat_local:
            stranded.append({
                "run_name": rs["run_name"],
                "competition": rs["competition"],
                "mode": mode,
                "status": rs.get("status"),
                "candidate_id": cand_id,
                "best_dev_score": float(best_dev),
                "t0_dev_score": float(t0_dev) if isinstance(t0_dev, (int, float)) else None,
                "delta_dev": float(delta_dev) if isinstance(delta_dev, (int, float)) else None,
                "t0_lb": rs.get("t0_public_score"),
                "artifact_path": rs.get("best_dev_artifact_path"),
                "action": f"Unsubmitted verified local winner; inspect provenance & submit to `{primary_owner}` or pool for live LB",
            })

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": "darvin" if darvin_only else "kaggle",
        "primary_owner": None if darvin_only else primary_owner,
        "count": len(todos),
        "items": todos,
        "stranded_count": len(stranded),
        "stranded_local_winners": stranded,
    }


def render_account_sync_todo_md(sync: dict[str, Any]) -> str:
    if sync.get("platform") == "darvin" and not sync.get("items") and not sync.get("stranded_local_winners"):
        return "\n".join([
            "# Account Sync Checklist",
            f"- Generated (UTC): `{sync['generated_utc']}`",
            "- Platform: `darvin` (Kaggle primary-account sync not applicable).",
            "",
        ])
    lines = [
        f"# Primary Account Sync Checklist (Target: `{sync['primary_owner']}`)",
        f"- Generated (UTC): `{sync['generated_utc']}`",
        f"- Pool-account leaders needing primary review: `{sync['count']}`",
        f"- Stranded unsubmitted local winners needing verification: `{sync.get('stranded_count', 0)}`",
        "",
        "| Run | Competition | Best Pool Candidate | Pool Account (Ref) | Real LB | T0 LB | Delta vs T0 | Artifact Path |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    if not sync["items"]:
        lines.append("| _(none)_ | - | - | - | - | - | - | - |")
    for it in sync["items"]:
        t0_s = f"{it['t0_lb']:.6f}" if isinstance(it["t0_lb"], (int, float)) else "-"
        dt0 = f"{it['delta_lb_vs_t0']:+.6f}" if isinstance(it["delta_lb_vs_t0"], (int, float)) else "-"
        lines.append(
            f"| `{it['run_name']}` | `{it['competition']}` | `{it['candidate_id']}` | "
            f"`{it['pool_account']}` ({it['submission_ref']}) | {it['real_lb']:.6f} | {t0_s} | {dt0} | `{it['artifact_path']}` |"
        )
    stranded = sync.get("stranded_local_winners") or []
    if stranded:
        lines.extend([
            "",
            "## Stranded Unsubmitted Local Winners (Verify & Submit)",
            "| Run | Competition | Status | Best Local Candidate | Best Dev | T0 Dev | T0 LB | Artifact Path |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
        ])
        for st in stranded:
            t0d = f"{st['t0_dev_score']:.6f}" if isinstance(st.get("t0_dev_score"), (int, float)) else "-"
            t0l = f"{st['t0_lb']:.6f}" if isinstance(st.get("t0_lb"), (int, float)) else "-"
            lines.append(
                f"| `{st['run_name']}` | `{st['competition']}` | `{st['status']}` | `{st['candidate_id']}` | "
                f"{st['best_dev_score']:.6f} | {t0d} | {t0l} | `{st.get('artifact_path') or '-'}` |"
            )
    return "\n".join(lines) + "\n"
