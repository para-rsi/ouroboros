"""Structured external U-Local engine (v2 shared candidate, certification, projection, and publish)."""
from __future__ import annotations
from collections import namedtuple
import math, os, re, secrets, shutil, time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from . import agent_tree as _at, common as _c, note_bundle as _nb, post_run_ledger as _prl, receipts as _rc, redactor as _red, rulers as _rul, session_reader as _sr
if TYPE_CHECKING:
    from .note_synthesizer import SynthesizerBackend

D = dict[str, Any]
U_LOCAL_SCHEMA_VERSION, U_LOCAL_CONTRACT_VERSION, U_LOCAL_PUBLISH_RESERVE_SEC = "stage-b-u-local-v1", "v2", 10.0
T0_PROMOTION_SCHEMA_VERSION, REUSABLE_ASSETS_SCHEMA_VERSION = "stage-b-t0-promotion-v1", "stage-b-reusable-assets-v1"
WHITELISTED_PROJECTABLE_FILES = frozenset({"T0_PROMOTION.json", "CERTS.jsonl", "TREE_NEXT.md", "DEV_BRIEF_NEXT.md", "SEAL_RECEIPT.json", "REUSABLE_ASSETS_MANIFEST.json", "GENERATION_LEDGER.json", "HISTORICAL_PRE_FLIP_TREE.md", "U_REPORT.json"})
G5_FORBIDDEN_STRATEGY_PATTERNS = list(_nb.SCHEME_A_G5_STRATEGY_PATTERNS)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_./-])([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:%|ms|s|MB|GB|KB|x)?)(?![A-Za-z0-9_])")
_PROT_RES = ("/heldout", "/test_hidden", "/private_eval", "/secret_eval")
ResearchArmGate = namedtuple("ResearchArmGate", ("arm", "preregistration_path", "expected_preregistration_sha256", "u_local_enabled", "allow_live_export", "is_fixture_preregistration", "forbidden_prefixes", "forbidden_markers"), defaults=(False, False, ("/mnt/zt/disk4/live", *_PROT_RES), ("heldout", "test_hidden", "private_eval", "secret_eval")))
StructuredClaimProposal = namedtuple("StructuredClaimProposal", ("claim_id", "ev_ref", "field_path", "claimed_value", "claim_kind", "formula_spec", "entity_id", "compare_entity_id", "ruler_id", "unit", "falsified_hypothesis_code"), defaults=("direct", None, None, None, None, None))

def is_v2_save_assets_authorized(lc: D, *, lane: str, task: str) -> bool:
    return bool(lc.get("save_assets") is True and lc.get("auto_u_local") is True and lane == "live" and task not in _prl.UNSUPPORTED_MEMORY_TASKS)

def _fmt_num(v: Any) -> str:
    return "none" if (isinstance(v, bool) or v is None) else (str(v) if isinstance(v, int) else (f"{float(v):.6f}" if _c.is_finite_number(v) else str(v)))

def _promo_sig(t0: D) -> D:
    return {"action": str(t0.get("action") or "unknown"), "promoted_candidate_id": (t0.get("promoted_candidate") or {}).get("candidate_id"), "local_vs_lb_divergence": bool(t0.get("local_vs_lb_divergence"))}

def _locked_ps(udir: Path) -> D:
    with _prl.readonly_shared_lock(_c.publish_lock_path(udir)):
        return _prl.read_publish_state(udir)

def _extract_judge_target_slug(jdoc: D) -> str:
    t = str(jdoc.get("task") or "")
    s = (jdoc.get("kaggle") if t == "kaggle" else _c.extract_darvin_judge_config(jdoc) if t == "darvin" else jdoc.get("research")) or {}
    return str(s.get("competition") or s.get("slug") or s.get("target_slug") or s.get("benchmark") or "").strip().lower() if isinstance(s, dict) else ""

def _kaggle_siblings(sroot: Path, run_id: str, lane: str, comp: str) -> list[Path]:
    return [sib for sib in sorted(sroot.iterdir(), key=lambda p: p.name) if sib.is_dir() and not sib.is_symlink() and sib.name != run_id and (j2 := _c.read_regular_json(sib / "JUDGE.json")) and (r2 := _c.read_regular_json(sib / "RUN.json")) and str(j2.get("task") or "") == "kaggle" and _c.infer_lane(sib.name, j2, r2) == lane and _extract_judge_target_slug(j2) == comp] if (comp and sroot.is_dir()) else []

def _is_valid_verified_gen(target_dir: Path, *, run_id: str, lane: str) -> bool:
    g = _prl.resolve_u_local_generation(target_dir, allow_legacy_flat=True)
    return bool(g["ok"] and g["payload_dir"] and (rep := _c.read_regular_json(Path(g["payload_dir"]) / "U_REPORT.json")) and rep.get("run_id") == run_id and rep.get("lane") == lane and rep.get("status") == "ok" and rep.get("body_status") != "host_only_fallback" and _c.is_regular_file(Path(g["payload_dir"]) / "TREE_NEXT.md"))

def validate_research_arm_gate(gate: ResearchArmGate | None, *, output_dir: Path, mounted_paths: Iterable[Path] = (), state_dir: Path | None = None, judge_doc: D | None = None, run_doc: D | None = None, proposals_path: Path | None = None, allow_fixture_override: bool = False) -> D:
    if isinstance(rcfg := (judge_doc or {}).get("research"), dict) and rcfg and str(rcfg.get("tier") or "") != "dev":
        return {"ok": False, "blocked_reason": "research_tier_not_dev"}
    arm_doc, src = None, "host_research_arm_json"
    for ap in ((Path(state_dir) / "host/RESEARCH_ARM.json", Path(state_dir) / "RESEARCH_ARM.json") if state_dir else ()):
        if ap.exists() or ap.is_symlink():
            if not _c.is_regular_file(ap) or (arm_doc := _c.read_regular_json(ap)) is None:
                return {"ok": False, "blocked_reason": "research_arm_symlink_rejected" if not _c.is_regular_file(ap) else "research_arm_invalid_json"}
            break
    if arm_doc is None:
        if gate is None or not (allow_fixture_override or gate.is_fixture_preregistration):
            return {"ok": False, "blocked_reason": "missing_host_locked_research_arm_binding"}
        if not _c.is_regular_file(pp := Path(gate.preregistration_path)) or _c.sha256_file(pp) != gate.expected_preregistration_sha256:
            return {"ok": False, "blocked_reason": "research_preregistration_sha_mismatch"}
        arm_doc, src = {"arm": gate.arm, "u_local_enabled": gate.u_local_enabled, "allow_live_export": gate.allow_live_export}, "fixture_preregistration"
    arm, chk = str(arm_doc.get("arm") or arm_doc.get("arm_type") or ""), [Path(output_dir), *(Path(p) for p in mounted_paths), *([Path(proposals_path)] if proposals_path else [])]
    err = next((r for b, r in ((arm in ("control", "clean_baseline") or arm_doc.get("u_local_enabled") is False, "research_control_arm_u_local_forbidden"), (arm not in ("treatment", "u_local_treatment"), "research_arm_invalid_or_unregistered"), (arm_doc.get("allow_live_export") is True, "research_live_export_forbidden"), (any(seg in str(cp).replace("\\", "/").lower() for cp in chk for seg in _PROT_RES), "research_heldout_mount_forbidden"), (any(_c.paths_overlap(cp, _c.DEFAULT_LIVE_LAKE_ROOT) for cp in chk), "research_cross_lane_live_lake_forbidden")) if b), None)
    return {"ok": False, "blocked_reason": err} if err else {"ok": True, "arm": arm, "source": src}

def verify_brief_g5(brief_text: str, allowed_verified_numbers: Iterable[int | float | str], *, allowed_identifiers: Iterable[str] = (), expected_field_bindings: dict[str, str] | None = None) -> D:
    shits = [{"rule": n, "match": m.group(0)} for n, p in G5_FORBIDDEN_STRATEGY_PATTERNS if (m := p.search(brief_text))]
    av = list(allowed_verified_numbers)
    a_flts = [float(x) for x in av if isinstance(x, float) and math.isfinite(x)]
    a_ints = {x for x in av if isinstance(x, int) and not isinstance(x, bool)} | {int(x) for x in a_flts if x.is_integer()}
    a_ex = {s for x in a_ints for s in (str(x), f"+{x}" if x > 0 else str(x))} | {s for x in a_flts for s in (f"{x:.6f}", f"{x:+.6f}", str(x))} | {x.strip() for x in av if isinstance(x, str) and x.strip()}
    masked = brief_text
    for ident in sorted({str(i) for i in allowed_identifiers if isinstance(i, str) and len(i) >= 2}, key=len, reverse=True):
        masked = masked.replace(ident, " _ID_ ")
    masked = re.sub(r"`[^`]*`", lambda m: " _C_ " if any(c.isalpha() for c in m.group(0)) and not _NUM_RE.fullmatch(m.group(0).strip("`")) else m.group(0), re.sub(r"https?://\S+|\b(?:T0|P0|G[1-6]|L[0-2]|v[0-9]+(?:\.[0-9]+)*)\b|\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b|\b[0-9a-fA-F]{8,64}\b", " _X_ ", masked))
    extracted = [m.group(1) for m in _NUM_RE.finditer(masked)]
    unver = [t for t in extracted if t not in a_ex and not ((t.lstrip("+-").isdigit() and int(t) in a_ints) or (t.rstrip("%").lstrip("+-").replace(".", "", 1).isdigit() and any(abs(float(t.rstrip("%")) - f) <= 1e-4 for f in a_flts)))]
    kv = {m.group(1): m.group(2) for ln in brief_text.splitlines() if (m := re.match(r"^\s*-\s+([A-Za-z0-9_]+)\s*:\s*`([^`]*)`\s*$", ln))} if expected_field_bindings else {}
    bm = [k for k, v in (expected_field_bindings or {}).items() if kv.get(k) != v]
    return {"ok": not shits and not unver and not bm, "strategy_hit_count": len(shits), "strategy_hits": shits, "unverified_number_count": len(unver), "unverified_numbers": unver, "binding_mismatch_count": len(bm), "binding_mismatches": bm, "checked_number_count": len(extracted)}

def _extract_direction_and_metric(jdoc: D, rdoc: D) -> tuple[int, str, float]:
    t = str(jdoc.get("task") or "unknown")
    cfg = (jdoc.get("kaggle") if t == "kaggle" and isinstance(jdoc.get("kaggle"), dict) else _c.extract_darvin_judge_config(jdoc) if t == "darvin" else jdoc.get("research") if t == "rsi_research" and isinstance(jdoc.get("research"), dict) else {})
    metric, raw_d = str(cfg.get("metric") or jdoc.get("metric") or rdoc.get("metric") or "unknown"), str(cfg.get("direction") or jdoc.get("direction") or "").strip().lower()
    d = -1 if (raw_d in ("min", "minimize", "lower", "lower_is_better", "asc") or cfg.get("higher_is_better") is False) else (1 if (raw_d in ("max", "maximize", "higher", "higher_is_better", "desc") or cfg.get("higher_is_better") is True) else (-1 if any(k in metric.lower() for k in ("loss", "rmse", "mae", "mse", "error", "brier", "rmsle", "crps", "mape", "pinball", "nll")) else 1))
    return d, metric, abs(next((float(v) for v in (cfg.get("min_effect"), jdoc.get("min_effect"), cfg.get("epsilon_dev"), jdoc.get("epsilon_dev")) if _c.is_finite_number(v)), 0.0))

def discover_protected_darvin_online_receipt(run_id: str, *, state_root: Path = _c.DEFAULT_STATE_ROOT) -> Path | None:
    sdir = Path(state_root) / _c.validate_single_segment(run_id, "run_id")
    cands = list(dict.fromkeys([p for p in (sdir / "host/online_receipt.json", sdir / "online_receipt.json") if _c.is_regular_file(p)] + [fp for sub in (sdir / "host/online_receipts", sdir / "host/public_receipts") if sub.is_dir() and not sub.is_symlink() for fp in sorted((f for f in sub.iterdir() if f.suffix == ".json" and _c.is_regular_file(f)), key=lambda p: (-p.stat().st_mtime, p.name))]))
    for c in cands:
        try:
            if _rc.inspect_darvin_receipts(run_id, state_root=state_root, online_receipt_path=c).get("online_score_verified") is True:
                return c
        except Exception:
            pass
    return cands[0] if cands else None

def compute_external_receipt_fingerprint(state_dir_or_run_id: Path | str, run_doc: D | None = None, judge_doc: D | None = None, *, state_root: Path | None = None, lane: str | None = None, darvin_online_receipt_path: Path | None = None) -> D:
    sdir = (Path(state_root) if state_root is not None else _c.DEFAULT_STATE_ROOT) / _c.validate_single_segment(state_dir_or_run_id, "run_id") if isinstance(state_dir_or_run_id, str) and run_doc is None and judge_doc is None else Path(state_dir_or_run_id)
    rdoc, jdoc = run_doc or _c.read_regular_json(sdir / "RUN.json") or {}, judge_doc or _c.read_regular_json(sdir / "JUDGE.json") or {}
    hdir, task = sdir / "host", str(jdoc.get("task") or "")
    probes = [(f"host/{fn}", hdir / fn) for fn in ("FINAL_CLOSEOUT.json", "DELIVERY.json", "SEAL.json", "RESULT.json", "online_receipt.json", "EXTERNAL_RECEIPTS.json")] + ([(f"explicit/{Path(darvin_online_receipt_path).name}", Path(darvin_online_receipt_path))] if darvin_online_receipt_path else [])
    for lbl, rd in [("host/online_receipts", hdir / "online_receipts"), ("host/public_receipts", hdir / "public_receipts")] + ([("darvin_public_receipts", Path(pd))] if task == "darvin" and isinstance(pd := _c.extract_darvin_judge_config(jdoc).get("public_receipts_dir"), str) and pd.strip() else []):
        if rd.is_dir() and not rd.is_symlink():
            probes.extend((f"{lbl}/{ch.name}", ch) for ch in sorted(rd.iterdir(), key=lambda p: p.name) if ch.suffix == ".json")
    if task == "kaggle":
        probes.extend((f"sibling/{sib.name}/host/{fn}", sib / "host" / fn) for sib in _kaggle_siblings(Path(state_root) if state_root else sdir.parent, sdir.name, lane or _c.infer_lane(sdir.name, jdoc, rdoc), _extract_judge_target_slug(jdoc)) for fn in ("FINAL_CLOSEOUT.json", "DELIVERY.json", "SEAL.json", "EXTERNAL_RECEIPTS.json"))
    items, max_mt = [], 0.0
    for lbl, fp in probes:
        if _c.is_regular_file(fp):
            try:
                items.append((lbl, _c.sha256_file(fp)))
                max_mt = max(max_mt, float(fp.stat().st_mtime))
            except OSError:
                pass
    items.sort()
    return {"digest": _c.sha256_bytes(_c.canonical_json_bytes({"items": items})), "file_count": len(items), "max_mtime": max_mt, "files": [k for k, _ in items]}

def compute_prior_sources_binding(*, run_path: Path, explicit_prior_mode: bool, prior_u_local_dirs: Iterable[Path] = (), prior_sources: list[D] | None = None, frozen_tree_path: Path | None = None, frozen_memory_manifest_path: Path | None = None, selected_prior_tree_mode: str | None = None, selected_prior_tree_text: str | None = None) -> tuple[D, str]:
    ft_p, fm_p, pt_p, pdirs = (Path(frozen_tree_path) if frozen_tree_path else None), (Path(frozen_memory_manifest_path) if frozen_memory_manifest_path else None), Path(run_path) / "public-config/TREE.md", [Path(p) for p in prior_u_local_dirs]
    sigs = [{"path": _c.norm_abs_path_str(p), "revoked": bool((ps := _locked_ps(p)).get("revoked") or ps.get("tree_revoked") or ps.get("invalid_state_file")), "generation_id": (g := _prl.resolve_u_local_generation(p, allow_legacy_flat=True)).get("generation_id"), "tree_sha256": _c.sha256_file(tp) if (g["ok"] and g["payload_dir"] and _c.is_regular_file(tp := Path(g["payload_dir"]) / "TREE_NEXT.md")) else None} for p in pdirs]
    binding = {"schema": "u-local-prior-sources-binding-v1", "explicit_prior_mode": bool(explicit_prior_mode), "prior_u_local_dirs": [_c.norm_abs_path_str(p) for p in pdirs], "prior_dir_sigs": sigs, "prior_sources": [{"source_id": str(s.get("source_id") or ""), "parts": list(s.get("parts") or []), "u_local_dir": _c.norm_abs_path_str(s["u_local_dir"]) if s.get("u_local_dir") else None} for s in (prior_sources or []) if isinstance(s, dict)] if prior_sources is not None else None, "frozen_tree_path": _c.norm_abs_path_str(ft_p) if ft_p else None, "frozen_tree_sha256": _c.sha256_file(ft_p) if ft_p and _c.is_regular_file(ft_p) else None, "frozen_memory_manifest_path": _c.norm_abs_path_str(fm_p) if fm_p else None, "frozen_memory_manifest_sha256": _c.sha256_file(fm_p) if fm_p and _c.is_regular_file(fm_p) else None, "public_config_tree_sha256": _c.sha256_file(pt_p) if (not explicit_prior_mode and _c.is_regular_file(pt_p)) else None, "selected_prior_tree_mode": selected_prior_tree_mode, "selected_prior_tree_sha256": _c.sha256_bytes(selected_prior_tree_text.encode("utf-8")) if isinstance(selected_prior_tree_text, str) else None}
    return binding, _c.sha256_bytes(_c.canonical_json_bytes(binding))

def compute_expected_v2_prior_sources_digest(*, run_id: str, run_path: Path, state_root: Path, lane: str, task: str, launch_context: D, expected_ruler_id: str | None, allowed_prior_roots: Iterable[Path] | None, fallback_root: Path) -> tuple[D, str]:
    ctx = _at.agent_redaction_context(_red.ChainRedactionContext(lane=lane, lane_salt=f"scheme-a-notes-{lane}-v1", chain_root=f"notes-{run_id}"))
    pdirs = [Path(p) for p in (launch_context.get("prior_u_local_dirs") or ())]
    ft, fm = (Path(launch_context["frozen_tree_path"]) if launch_context.get("frozen_tree_path") else None), (Path(launch_context["frozen_memory_manifest_path"]) if launch_context.get("frozen_memory_manifest_path") else None)
    ptree, pmode = _at.load_prior_tree(run_path=run_path, task=task, state_root=state_root, prior_dirs=pdirs, allowed_prior_roots=tuple(Path(r) for r in allowed_prior_roots) if allowed_prior_roots else (fallback_root,), context=ctx, explicit_prior_mode=bool(launch_context.get("explicit_prior_mode")), frozen_tree_path=ft, expected_ruler_id=expected_ruler_id)
    return compute_prior_sources_binding(run_path=run_path, explicit_prior_mode=bool(launch_context.get("explicit_prior_mode")), prior_u_local_dirs=pdirs, prior_sources=launch_context.get("prior_sources"), frozen_tree_path=ft, frozen_memory_manifest_path=fm, selected_prior_tree_mode=pmode, selected_prior_tree_text=ptree)

def _decide_promotion(task: str, run_id: str, lane: str, sroot: Path, jdoc: D, receipt: D, eval_by_id: dict[str, D], scored_sorted: list[D], t0_row: D | None, cur_ruler: str, direction: int, eff_thresh: float, ext_noise: float | None, a_nums: list[Any]):
    t0_id, t0_dev = (str(t0_row["eval_id"]), float(t0_row["dev_score"])) if t0_row else (None, None)
    if task == "rsi_research":
        if (rst := receipt.get("status")) != "verified_matched":
            ex = {"status": rst, "usage_scope": receipt.get("usage_scope"), "t0_promotion_forbidden": True, "l2_export_forbidden": True, "raw_score": receipt.get("raw_score"), "submission_sha256": receipt.get("submission_sha256")} if receipt.get("allow_examiner_diagnostic") is True else None
            return ("blocked_grade_only" if rst in ("grade_only", "invalid_submission_rejected") else "blocked_unverified"), f"research_receipt_{rst}", None, ex, None, None, False
        if isinstance(sref := receipt.get("seal_primary_ref"), str) and (er := eval_by_id.get(sref)) and er.get("eval_id_verified") and er.get("delivery_passed") and er.get("ruler_id") == cur_ruler and _c.is_finite_number(receipt.get("raw_score")):
            ident = er.get("identity") or {}
            return "promote", "research_verified_official_grade_matched_seal_same_ruler", {"candidate_id": sref, "dev_score": er.get("dev_score"), "official_raw_score": float(receipt["raw_score"]), "official_normalized_score": float(receipt["normalized_score"]) if _c.is_finite_number(receipt.get("normalized_score")) else None, "artifact_sha": ident.get("sha256"), "entry_sha256": ident.get("entry_sha256"), "ruler_id": cur_ruler}, None, None, None, False
        return "keep_t0", "no_eligible_candidate_above_threshold", None, None, None, None, False
    if task == "kaggle":
        t0_shas = {str(x) for x in (((t0_row or {}).get("identity") or {}).get("sha256"), ((t0_row or {}).get("identity") or {}).get("entry_sha256")) if isinstance(x, str) and x}
        _m = lambda rec: next((float(s["public_score"]) for s in (rec.get("submissions_checked") or []) if isinstance(s, dict) and s.get("artifact_verified") is True and _c.is_finite_number(s.get("public_score")) and str(s.get("artifact_sha") or "") in t0_shas), None)
        prior_lb = _m(receipt) if t0_shas else None
        if prior_lb is None and t0_shas:
            for sib in reversed(_kaggle_siblings(sroot, run_id, lane, _extract_judge_target_slug(jdoc))):
                try:
                    if (prior_lb := _m(_rc.inspect_kaggle_receipts(sib.name, state_root=sroot))) is not None:
                        break
                except Exception:
                    pass
        a_nums.extend([prior_lb] if prior_lb is not None else [])
        if not receipt.get("authoritative_ok"):
            return "blocked_unverified", "kaggle_authoritative_receipt_failed", None, None, prior_lb, "receipt_unverified", False
        if not (isinstance(wid := receipt.get("winner_id"), str) and wid in eval_by_id and wid in {s["candidate_id"] for s in (receipt.get("seats_checked") or []) if s.get("verified")}):
            return "pending_calibration", "kaggle_closeout_winner_unverified_or_absent", None, None, prior_lb, "winner_unverified_or_absent", False
        wrow, wident = eval_by_id[wid], eval_by_id[wid].get("identity") or {}
        wdev = float(wrow["dev_score"]) if wrow.get("score_finite") else None
        wlb = float(receipt["winner_public_lb_score"]) if (receipt.get("winner_sha_verified") is True and _c.is_finite_number(receipt.get("winner_public_lb_score"))) else next((float(r["public_score"]) for r in (receipt.get("submissions_checked") or []) if isinstance(r, dict) and r.get("candidate_id") == wid and r.get("artifact_verified") is True and _c.is_finite_number(r.get("public_score"))), None)
        base_p = {"candidate_id": wid, "dev_score": wdev, "delta_vs_t0": (wdev - t0_dev) if (wdev is not None and t0_dev is not None) else None, "artifact_sha": wident.get("sha256"), "entry_sha256": wident.get("entry_sha256"), "ruler_id": wrow.get("ruler_id")}
        if wlb is None or receipt.get("winner_sha_verified") is not True:
            return "pending_calibration", "kaggle_winner_missing_verified_public_lb", {**base_p, "public_lb_score": None, "public_lb_verified": False, "public_lb_comparison_status": "winner_missing_verified_lb"}, None, prior_lb, "winner_missing_verified_lb", False
        dlb = (wlb - prior_lb) if prior_lb is not None else None
        a_nums.extend([dlb] if dlb is not None else [])
        gain = (dlb * direction) if dlb is not None else None
        div, act, rsn, cmp_s = (False, "promote", "kaggle_first_verified_public_lb_anchor_no_prior_t0_lb", "first_verified_lb_anchor") if gain is None else (False, "pending_calibration", "kaggle_verified_public_lb_within_external_noise_band_inconclusive", "inconclusive") if (ext_noise is not None and abs(gain) <= ext_noise) else (True, "pending_calibration", "kaggle_verified_public_lb_regressed_vs_prior_t0", "regressed_vs_prior_t0") if gain < 0.0 else (False, "promote", "kaggle_authoritative_closeout_winner_non_regressing_public_lb", "non_regressing_vs_prior_t0")
        return act, rsn, {**base_p, "public_lb_score": wlb, "public_lb_verified": True, "delta_public_lb_vs_t0": dlb, "public_lb_comparison_status": cmp_s, "local_vs_lb_divergence": div}, None, prior_lb, cmp_s, div
    if not receipt.get("local_authority_ok"):
        return "blocked_unverified", "darvin_local_result_seal_not_verified", None, None, None, None, False
    srefs, elig = list(receipt.get("seal_refs") or []), [r for r in scored_sorted if r["eval_id"] != t0_id]
    if pool := ([r for r in elig if r["eval_id"] in srefs] or elig):
        best = pool[0]
        bscore, delta = float(best["dev_score"]), (float(best["dev_score"]) - t0_dev) if t0_dev is not None else float(best["dev_score"])
        if t0_dev is None or delta * direction > eff_thresh:
            ident, on_ok = best.get("identity") or {}, bool(receipt.get("online_score_verified") is True and receipt.get("online_verified_candidate_id") == best["eval_id"])
            return ("promote" if on_ok else "pending_calibration"), ("darvin_verified_online_and_local_seal_beats_t0" if on_ok else "darvin_local_seal_beats_t0_online_receipt_unverified"), {"candidate_id": best["eval_id"], "dev_score": bscore, "delta_vs_t0": delta if t0_dev is not None else None, "online_score_verified": on_ok, "online_score": (receipt.get("online_check") or {}).get("online_score") if on_ok else None, "artifact_sha": ident.get("sha256"), "entry_sha256": ident.get("entry_sha256"), "ruler_id": best.get("ruler_id")}, None, None, None, False
    return "keep_t0", "no_eligible_candidate_above_threshold", None, None, None, None, False

def run_u_local(run_id: str, *, output_dir: Path, state_root: Path = _c.DEFAULT_STATE_ROOT, expected_lane: str | None = None, proposals: list[Any] | None = None, proposals_path: Path | None = None, raw_draft_markdown: str | None = None, research_arm_gate: ResearchArmGate | None = None, research_mounted_paths: Iterable[Path] = (), allow_fixture_preregistration: bool = False, darvin_online_receipt_path: Path | None = None, epsilon_dev: float | None = None, extra_audited_script_shas: frozenset[str] = frozenset(), tech_memory_mode: str = "deterministic", prior_u_local_dir: Path | None = None, prior_u_local_dirs: Iterable[Path] = (), allowed_prior_roots: Iterable[Path] | None = None, synthesizer_backend: SynthesizerBackend | None = None, llm_endpoint: str | None = None, llm_model: str | None = None, llm_command_hook: list[str] | None = None, llm_timeout_sec: float = 180.0, llm_max_response_bytes: int = 512 * 1024, agent_timeout_sec: float = _at.AGENT_TIMEOUT_SEC, agent_deadline_monotonic: float | None = None, deny_list_path: Path | None = None, deny_list: _red.LaneDenyList | None = None, save_assets: bool | None = None, explicit_prior_mode: bool = False, frozen_tree_path: Path | None = None, frozen_memory_manifest_path: Path | None = None, attempt_id: str | None = None, launch_cfg_digest: str | None = None, prior_sources: list[D] | None = None, reproject_from_dir: Path | None = None) -> D:
    _c.validate_single_segment(run_id, "run_id")
    if attempt_id is not None:
        _c.validate_single_segment(attempt_id, "attempt_id")
    if expected_lane is not None:
        _c.validate_lane(expected_lane)
    if tech_memory_mode not in _nb.VALID_TECH_MEMORY_MODES:
        raise ValueError(f"Unsupported tech_memory_mode: {tech_memory_mode!r}")
    sroot, odir, sdir = Path(state_root), Path(output_dir), Path(state_root) / run_id
    all_prior = list(dict.fromkeys(([Path(prior_u_local_dir)] if prior_u_local_dir else []) + [Path(p) for p in prior_u_local_dirs]))
    eff_roots = tuple(Path(r) for r in allowed_prior_roots) if allowed_prior_roots is not None else (odir.parent,)
    rdoc, jdoc = _c.read_json_object(sdir / "RUN.json"), _c.read_json_object(sdir / "JUDGE.json")
    rpath, task, lane = Path(rdoc["run_path"]), str(jdoc.get("task") or "unknown"), _c.validate_lane(_c.infer_lane(run_id, jdoc, rdoc))
    _blk = lambda r, **kw: {"schema": U_LOCAL_SCHEMA_VERSION, "status": "blocked", "run_id": run_id, "lane": lane, "task": task, "blocked_reason": r, **kw, "artifacts_written": []}
    od_r, rp_r = Path(_c.norm_abs_path_str(odir.resolve())), Path(_c.norm_abs_path_str(rpath.resolve()))
    ov_err = next((m for b, m in ((expected_lane is not None and lane != expected_lane, "expected_lane_mismatch"), (od_r == rp_r or rp_r.is_relative_to(od_r) or any(_c.paths_overlap(odir, rpath / sub) for sub in ("work", "trajectory", "public-config")), "output_dir_overlaps_source_run_path"), *(((_c.paths_overlap(odir, tgt), f"output_dir_overlaps_{lbl}") for lbl, tgt in [("state_dir", sdir), ("opposite_lane_lake", _c.DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else _c.DEFAULT_LIVE_LAKE_ROOT), *(("prior_u_local_dir", p) for p in all_prior)]))) if b), None)
    if ov_err:
        return _blk(ov_err)
    if not (se := _c.verify_run_sealed_exit(sdir, rdoc, jdoc))[0]:
        return _blk(f"unsealed_run_rejected:{se[1]}")
    arm_res = validate_research_arm_gate(research_arm_gate, output_dir=odir, mounted_paths=[*research_mounted_paths, *all_prior, *([Path(deny_list_path)] if deny_list_path else [])], state_dir=sdir, judge_doc=jdoc, run_doc=rdoc, proposals_path=proposals_path, allow_fixture_override=allow_fixture_preregistration) if (lane == "research_dev" or task == "rsi_research") else None
    if arm_res is not None and not arm_res["ok"]:
        return _blk(arm_res["blocked_reason"], research_arm_gate=arm_res)
    if task not in ("kaggle", "darvin", "rsi_research"):
        return _blk(f"unsupported_task:{task}")
    eff_dor = (darvin_online_receipt_path or discover_protected_darvin_online_receipt(run_id, state_root=sroot)) if task == "darvin" else None
    receipt = _rc.inspect_kaggle_receipts(run_id, state_root=sroot) if task == "kaggle" else (_rc.inspect_darvin_receipts(run_id, state_root=sroot, online_receipt_path=eff_dor) if task == "darvin" else _rc.inspect_research_receipts(run_id, state_root=sroot))
    ra = _rul.backtrack_run_eval_rulers(run_id, state_root=sroot, extra_audited_script_shas=extra_audited_script_shas)
    cur_ruler, (direction, metric, min_eff) = str(ra["current_ruler_id"]), _extract_direction_and_metric(jdoc, rdoc)
    ext_noise = next((float(v) for v in (jdoc.get("external_noise_band"), jdoc.get("public_lb_noise_band"), (jdoc.get("kaggle") or {}).get("external_noise_band"), (jdoc.get("kaggle") or {}).get("public_lb_noise_band"), _c.extract_darvin_judge_config(jdoc).get("external_noise_band"), (jdoc.get("research") or {}).get("external_noise_band")) if _c.is_finite_number(v, positive=True)), None)
    eff_thresh, eval_rows = (abs(float(epsilon_dev)) if _c.is_finite_number(epsilon_dev) else min_eff), list(ra.get("rows") or [])
    eval_by_id = {str(r["eval_id"]): r for r in eval_rows if isinstance(r, dict) and r.get("eval_id")}
    t0_row = next((r for r in eval_rows if r.get("eval_id_verified") and r.get("ruler_id") == cur_ruler and r.get("score_finite")), None)
    t0_id, t0_dev = (str(t0_row["eval_id"]), float(t0_row["dev_score"])) if t0_row else (None, None)
    scored_sorted = sorted((r for r in eval_rows if r.get("eval_id_verified") and r.get("delivery_passed") and r.get("score_finite") and r.get("ruler_id") == cur_ruler), key=lambda r: float(r["dev_score"]) * direction, reverse=True)
    host_certs = [{"cert_id": "hc-" + _nb._short_hash(f"{run_id}|{r['eval_id']}|dev_score"), "ev_ref": f"ev:eval/{r['eval_id']}", "entity_id": str(r["eval_id"]), "claim_kind": "metric_value", "field_path": "dev_score", "verified_value": float(r["dev_score"]), "ruler_id": cur_ruler, "source": "host_verified"} for r in scored_sorted]
    falsified_certs = [{"cert_id": "fc-" + _nb._short_hash(f"{run_id}|{r['eval_id']}|below_t0"), "ev_ref": f"ev:eval/{r['eval_id']}", "entity_id": str(r["eval_id"]), "claim_kind": "falsified_fact", "field_path": "dev_score", "verified_value": float(r["dev_score"]), "ruler_id": cur_ruler, "falsified_hypothesis_code": "dev_score_below_t0_same_ruler", "source": "host_verified"} for r in scored_sorted if t0_dev is not None and str(r["eval_id"]) != t0_id and (float(r["dev_score"]) - t0_dev) * direction < -eff_thresh]
    host_certs.extend(falsified_certs)
    host_uh = [{"hypothesis_id": _nb._normalize_unverified_hypothesis_id(f"Candidate {r['eval_id']} execution under current ruler", "Valid runnable submission", f"ev:eval/{r['eval_id']}"), "hypothesis": f"Candidate {r['eval_id']} execution under current ruler", "applicable_conditions": "Valid runnable submission", "unverified_reason": str(r.get("classification") or "eval_unscored_or_failed"), "status": "pending_test", "evidence_ref": f"ev:eval/{r['eval_id']}", "provenance_run_id": run_id, "carried_forward": False} for r in eval_rows if r.get("eval_id_verified") and r.get("eval_id") and (r.get("state") != "scored" or not r.get("score_finite"))]
    a_nums: list[Any] = [len(eval_rows), len(scored_sorted), 0, 1, *([t0_dev] if t0_dev is not None else []), *(v for rk, r in enumerate(scored_sorted, 1) for v in (float(r["dev_score"]), rk, *([float(r["dev_score"]) - t0_dev] if t0_dev is not None else []))), *(float(sv) for sv in (receipt.get("winner_public_lb_score"), (receipt.get("online_check") or {}).get("online_score"), *(receipt.get(k) for k in ("raw_score", "normalized_score") if task == "rsi_research" and receipt.get("status") == "verified_matched")) if _c.is_finite_number(sv))]
    a_ids: list[str] = [run_id, cur_ruler, task, lane, metric, *([t0_id] if t0_id else []), *(str(r["eval_id"]) for r in eval_rows if r.get("eval_id_verified") and r.get("eval_id")), *(c["cert_id"] for c in host_certs), *(c["ev_ref"] for c in host_certs)]
    def _eval_prop(idx: int, prop: D):
        evr, ck = str(prop.get("ev_ref") or ""), str(prop.get("claim_kind") or "")
        if _nb._SAFE_EV_REF_RE.match(evr) and evr.startswith("ev:eval/") and (row := eval_by_id.get(evr[8:])) and row.get("eval_id_verified") and row.get("ruler_id") == cur_ruler and row.get("score_finite"):
            pv, act = (prop.get("claimed_value") if "claimed_value" in prop else prop.get("proposed_value")), (float(row["dev_score"]) if ck == "metric_value" else ((float(row["dev_score"]) - float(t0_dev)) if ck == "delta_vs_t0" and t0_dev is not None else None))
            if _c.is_finite_number(pv) and act is not None and abs(float(pv) - act) <= 1e-6:
                cid = f"pc-{_nb._short_hash(f'{run_id}|{idx}|{evr}|{ck}')}"
                a_nums.append(act)
                a_ids.append(cid)
                return {"cert_id": cid, "ev_ref": evr, "entity_id": evr[8:], "claim_kind": ck, "field_path": "dev_score", "verified_value": act, "ruler_id": cur_ruler, "source": "pi_verified"}, None
        return None, {"proposal_index": idx, "reason_code": "proposal_rejected"}
    ctx, agent_mode, tech_doc, deg_reasons = _red.ChainRedactionContext(lane=lane, lane_salt=f"scheme-a-notes-{lane}-v1", chain_root=f"notes-{run_id}", deny_list_path=deny_list_path, deny_list=deny_list), tech_memory_mode == "agent", None, []
    tm_b: D = {"enabled": False, "mode_requested": tech_memory_mode, "mode_effective": tech_memory_mode, "fallback_used": False, "fallback_reason_code": None, "tech_memory_doc": None, "redacted_inputs": None, "context": ctx, "accepted_metric_certs": []}
    if agent_mode:
        try:
            actx = _at.agent_redaction_context(ctx)
            tm_b.update(enabled=True, context=actx, redacted_inputs=_nb.prepare_redacted_note_inputs(run_id=run_id, lane=lane, task=task, run_path=rpath, current_ruler_id=cur_ruler, eval_rows_by_id=eval_by_id, falsified_certs=falsified_certs, context=actx, prior_u_local_dirs=(), allowed_prior_roots=eff_roots, host_unverified_hypotheses=host_uh, t0_id=t0_id, t0_dev_score=t0_dev, direction=direction, load_prior_tech_memory=False))
        except Exception:
            tm_b.update(mode_effective="fallback_host_only", fallback_used=True, fallback_reason_code="tech_memory_pipeline_exception_fallback_host_only")
            deg_reasons.append("tech_memory_pipeline_exception_fallback_host_only")
    elif tech_memory_mode != "off":
        from .note_synthesizer import collect_tech_memory_allowed_identifiers, synthesize_tech_memory
        tm_b = synthesize_tech_memory(run_id=run_id, lane=lane, task=task, run_path=rpath, current_ruler_id=cur_ruler, eval_rows_by_id=eval_by_id, falsified_certs=falsified_certs, proposal_verifier=_eval_prop, g5_number_checker=lambda t, ids: verify_brief_g5(t, a_nums, allowed_identifiers=[*a_ids, *list(ids)])["unverified_numbers"], mode=tech_memory_mode, backend=synthesizer_backend, llm_endpoint=llm_endpoint, llm_model=llm_model, llm_command_hook=llm_command_hook, llm_timeout_sec=llm_timeout_sec, llm_max_response_bytes=llm_max_response_bytes, prior_u_local_dirs=all_prior, allowed_prior_roots=eff_roots, agent_context=ctx, host_unverified_hypotheses=host_uh, t0_id=t0_id, t0_dev_score=t0_dev, direction=direction)
        if tech_doc := tm_b.get("tech_memory_doc"):
            a_ids.extend(collect_tech_memory_allowed_identifiers(tech_doc))
        if tm_b.get("fallback_used") and tm_b.get("fallback_reason_code"):
            deg_reasons.append(str(tm_b["fallback_reason_code"]))
    all_certs = [*host_certs, *(c for i, p in enumerate((x._asdict() if isinstance(x, StructuredClaimProposal) else dict(x) for x in (proposals or ()) if isinstance(x, (StructuredClaimProposal, dict))), 1) if (c := _eval_prop(i, p)[0])), *(tm_b.get("accepted_metric_certs") or [])]
    action, reason, prom, ex_diag, prior_lb, lb_cmp, div = _decide_promotion(task, run_id, lane, sroot, jdoc, receipt, eval_by_id, scored_sorted, t0_row, cur_ruler, direction, eff_thresh, ext_noise, a_nums)
    try:
        gen_ledger = _sr.extract_per_generation_facts(rpath, context=tm_b["context"], eval_rows_by_id=eval_by_id, certs=all_certs, expected_run_id=run_id)
    except Exception:
        gen_ledger = {"schema": "generation-ledger-v1", "contains_raw_conversation": False, "source_kind": "none", "generation_count": 0, "total_lines_read": 0, "incomplete": True, "generations": []}
    p_acts = [a for cond, a in ((task == "kaggle" and action == "pending_calibration", "kaggle_public_lb_calibration_pending"), (div, "kaggle_local_vs_lb_divergence_public_lb_regressed"), (lb_cmp == "inconclusive", "kaggle_public_lb_delta_within_noise_band_inconclusive"), (task == "darvin" and not (prom and prom.get("online_score_verified")), "online_receipt_unverified_offline_local_only"), (task == "kaggle" and bool((receipt.get("trajectory_receipt") or {}).get("divergences")), "trajectory_receipt_diverged_from_authoritative_seal"), (gen_ledger.get("incomplete"), "parent_session_generations_incomplete")) if cond]
    gens = gen_ledger.get("generations") or []
    a_nums.extend([int(gen_ledger.get("generation_count") or 0), int(gen_ledger.get("total_lines_read") or 0), *(v for g in gens for v in (int(g.get("generation") or 0), int(g.get("actual_records") or 0)))])
    a_ids.extend(str(g.get("session_id") or "") for g in gens)
    bindings = {"run_id": run_id, "lane": lane, "task": task, "semantic_ruler_id": cur_ruler, "promotion_action": action, "t0_id": t0_id or "none", "t0_dev_score": _fmt_num(t0_dev), "promoted_candidate_id": (prom or {}).get("candidate_id") or "none"}
    blines = [f"# DEV_BRIEF_NEXT ({run_id})", "", "## 上轮宿主机权威结算单", *(f"- {k}: `{v}`" for k, v in bindings.items()), f"- metric: `{metric}`", f"- promotion_reason: `{reason}`"] + [f"- {lbl}: `{_fmt_num(prom[k])}`" for k, lbl in (("dev_score", "promoted_dev_score"), ("public_lb_score", "verified_public_lb_score"), ("online_score", "verified_online_score")) if prom and _c.is_finite_number(prom.get(k)) and (k == "dev_score" or prom.get("public_lb_verified" if k == "public_lb_score" else "online_score_verified"))] + (["", "## Pending Actions", *(f"- `{a}`" for a in p_acts)] if p_acts else []) + (["", "## 多代轨迹覆盖摘要", f"- generation_count: `{gen_ledger['generation_count']}`", f"- total_lines_read: `{gen_ledger.get('total_lines_read', 0)}`", f"- incomplete: `{str(bool(gen_ledger.get('incomplete'))).lower()}`", *(f"- gen `{g.get('generation')}`: session=`{g.get('session_id')}`, records=`{g.get('actual_records')}`" for g in gens)] if int(gen_ledger.get("generation_count") or 0) > 0 else [])
    if agent_mode and task != "darvin":
        blines.extend(["", "## 技术记忆索引", "- 客观技术改动、累计已证伪死路与待测假设统一汇总于容器内只读挂载 `/inputs/gen2/TREE.md`（不在此重复渲染）。"])
    elif tech_doc is not None:
        from .note_synthesizer import render_tech_memory_markdown_sections
        blines.extend(render_tech_memory_markdown_sections(tech_doc, uncalibrated_or_diverged=div))
    brief_text, tree_text = "\n".join(blines) + "\n", ("\n" if agent_mode else "\n".join(blines) + "\n")
    g5_chk = verify_brief_g5(brief_text, a_nums, allowed_identifiers=a_ids, expected_field_bindings=bindings)
    if not (g2_scan := _nb.scan_scheme_a_outputs_dual(brief_text=brief_text, tree_text=tree_text, tech_memory_doc=tech_doc, context=tm_b["context"]))["ok"]:
        return _blk("g2_dual_scan_failed", g2_dual_scan_verification=g2_scan)
    ext_fp = compute_external_receipt_fingerprint(sdir, rdoc, jdoc, state_root=sroot, lane=lane, darvin_online_receipt_path=eff_dor)
    t0_doc = {"schema": T0_PROMOTION_SCHEMA_VERSION, "run_id": run_id, "lane": lane, "task": task, "metric": metric, "direction": direction, "allow_live_export": lane == "live", "semantic_ruler_id": cur_ruler, "prior_t0": {"id": t0_id or "none", "dev_score": t0_dev, "public_lb_score": prior_lb}, "action": action, "reason": reason, "promoted_candidate": prom, "examiner_diagnostic": ex_diag, "public_lb_comparison_status": lb_cmp, "local_vs_lb_divergence": div, "pending_actions": p_acts}
    seal_rcpt = _at.project_seal_receipt(receipt, t0_doc, winner_public_lb=(prom or {}).get("public_lb_score") if (prom or {}).get("public_lb_verified") else None)
    save_en = bool(save_assets is True and lane == "live" and task not in _prl.UNSUPPORTED_MEMORY_TASKS)
    prom_assets = [{"candidate_id": str(r["eval_id"]), "artifact_sha": (r.get("identity") or {}).get("sha256"), "entry_sha256": (r.get("identity") or {}).get("entry_sha256"), "dev_score": r.get("dev_score")} for r in (scored_sorted if save_en else ())]
    assets_man = {"schema": REUSABLE_ASSETS_SCHEMA_VERSION, "manifest_role": "candidate_index_only", "run_id": run_id, "lane": lane, "task": task, "semantic_ruler_id": cur_ruler, "allow_live_export": lane == "live", "save_assets_enabled": save_en, "selectable_for_next_run": save_en, "disabled_reason": None if save_en else "save_assets_disabled", "unselected_candidate_count": max(0, len(scored_sorted) - len(prom_assets)), "assets": prom_assets}
    stg = _c.ensure_private_dir(odir.parent / f".{odir.name}.staging.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        arts = ["T0_PROMOTION.json", "CERTS.jsonl", "DEV_BRIEF_NEXT.md", "SEAL_RECEIPT.json", "REUSABLE_ASSETS_MANIFEST.json", "GENERATION_LEDGER.json", "U_REPORT.json"]
        for fn, obj in (("T0_PROMOTION.json", t0_doc), ("SEAL_RECEIPT.json", seal_rcpt), ("REUSABLE_ASSETS_MANIFEST.json", assets_man), ("GENERATION_LEDGER.json", gen_ledger), *(("TECH_MEMORY.json", tech_doc) for _ in ([1] if tech_doc is not None else []))):
            _c.atomic_write_json(stg / fn, obj, mode=0o600, confined_root=stg)
        arts.extend(["TECH_MEMORY.json"] if tech_doc is not None else [])
        _c.atomic_write_jsonl(stg / "CERTS.jsonl", all_certs, mode=0o600, confined_root=stg)
        _c.atomic_write_text(stg / "DEV_BRIEF_NEXT.md", brief_text, mode=0o600, confined_root=stg)
        if (bsum := _nb.stage_readonly_notes_bundle(stg / "readonly_notes_bundle", redacted_inputs=tm_b["redacted_inputs"], context=tm_b["context"], confined_root=stg) if tm_b.get("redacted_inputs") is not None else None) is not None:
            arts.append("readonly_notes_bundle")
        ptree, pmode = _at.load_prior_tree(run_path=rpath, task=task, state_root=sroot, prior_dirs=all_prior, allowed_prior_roots=eff_roots, context=tm_b["context"], explicit_prior_mode=explicit_prior_mode, frozen_tree_path=frozen_tree_path, expected_ruler_id=cur_ruler)
        pbinding, pdig = compute_prior_sources_binding(run_path=rpath, explicit_prior_mode=explicit_prior_mode, prior_u_local_dirs=all_prior, prior_sources=prior_sources, frozen_tree_path=frozen_tree_path, frozen_memory_manifest_path=frozen_memory_manifest_path, selected_prior_tree_mode=pmode, selected_prior_tree_text=ptree)
        nsig, now_iso, preserve = _promo_sig(t0_doc), _c.utc_now(), False
        urep: D = {"schema": U_LOCAL_SCHEMA_VERSION, "u_local_contract_version": U_LOCAL_CONTRACT_VERSION, "status": "degraded" if deg_reasons else "ok", "run_id": run_id, "lane": lane, "task": task, "semantic_ruler_id": cur_ruler, "t0_promotion_action": action, "attempt_id": attempt_id, "launch_cfg_digest": launch_cfg_digest, "target_slug": _extract_judge_target_slug(jdoc), "generated_at_utc": now_iso, "save_assets_enabled": save_en, "selectable_for_next_run": save_en, "total_certs": len(all_certs), "claims_summary": {"total_certs": len(all_certs)}, "external_receipt_fingerprint": ext_fp, "settlement_receipt_digest": ext_fp["digest"], "body_receipt_digest": ext_fp["digest"], "body_generated_at_utc": now_iso, "body_promotion_signature": nsig, "settlement_promotion_signature": nsig, "settlement_reprojected": False, "body_status": "current", "needs_body_refinement": False, "reprojection_kind": None, "historical_pre_flip_tree_preserved": False, "prior_sources_binding": pbinding, "prior_sources_digest": pdig, "generation_coverage": gen_ledger, "t0_promotion": t0_doc, "pending_actions": p_acts, "degraded_reasons": deg_reasons, "degraded_reason": "; ".join(deg_reasons) if deg_reasons else None, "g5_verification": {"ok": g5_chk["ok"], "strategy_hit_count": g5_chk["strategy_hit_count"], "unverified_number_count": g5_chk["unverified_number_count"]}, "g2_dual_scan_verification": g2_scan, "readonly_notes_bundle_summary": bsum, "tech_memory_summary": {"mode_requested": tech_memory_mode, "mode_effective": tm_b["mode_effective"], "enabled": tm_b["enabled"], "fallback_used": tm_b["fallback_used"], "fallback_reason_code": tm_b["fallback_reason_code"], "prior_tree_source": pmode}, "artifacts_written": arts, **({"research_arm_gate": arm_res} if arm_res is not None else {})}
        if agent_mode:
            settlement, reproj_done, src_d = _at.render_host_settlement(t0_doc, seal_rcpt), False, (reproject_from_dir if reproject_from_dir is not None else odir)
            if src_d.is_dir() and (og := _prl.resolve_u_local_generation(src_d, allow_legacy_flat=True))["ok"] and og["payload_dir"] and (orep := _c.read_regular_json(Path(og["payload_dir"]) / "U_REPORT.json")) and _c.is_regular_file(Path(og["payload_dir"]) / "TREE_NEXT.md") and (reproject_from_dir is not None or orep.get("settlement_receipt_digest") != ext_fp["digest"]):
                opl = Path(og["payload_dir"])
                otree, osig = (opl / "TREE_NEXT.md").read_text(encoding="utf-8"), orep.get("body_promotion_signature") or _promo_sig(orep.get("t0_promotion") or {})
                obdig, obts, flipped = orep.get("body_receipt_digest") or orep.get("settlement_receipt_digest"), orep.get("body_generated_at_utc") or orep.get("generated_at_utc"), orep.get("body_status") == "stale_needs_refinement"
                if not flipped and osig == nsig and (respl := _at.resplice_verified_tree_settlement(otree, new_settlement=settlement, body_generated_at_utc=obts, body_receipt_digest=obdig)) and (vr := _at.verify_agent_tree(respl, settlement=settlement, context=tm_b["context"]))[0] is None:
                    _c.atomic_write_text(stg / "TREE_NEXT.md", respl, mode=0o600, confined_root=stg)
                    arts.append("TREE_NEXT.md")
                    urep.update(agent_tree_verification=vr[1], body_promotion_signature=osig, body_receipt_digest=obdig or ext_fp["digest"], body_generated_at_utc=obts, settlement_reprojected=True, reprojection_kind="host_settlement_resplice_zero_model")
                    reproj_done = True
                elif flipped or osig != nsig:
                    ftree = _at.render_conclusion_flip_tree(new_settlement=settlement, prev_action=str(osig.get("action") or "unknown"), new_action=action, body_receipt_digest=obdig, settlement_receipt_digest=ext_fp["digest"])
                    if (fv := _at.verify_agent_tree(ftree, settlement=settlement, context=tm_b["context"]))[0] is None and fv[1] is not None:
                        htxt = (opl / "HISTORICAL_PRE_FLIP_TREE.md").read_text(encoding="utf-8") if (flipped and _c.is_regular_file(opl / "HISTORICAL_PRE_FLIP_TREE.md")) else otree
                        if _nb.scan_scheme_a_outputs_dual(brief_text="", tree_text=htxt, tech_memory_doc=None, context=tm_b["context"]).get("ok"):
                            _c.atomic_write_text(stg / "HISTORICAL_PRE_FLIP_TREE.md", htxt, mode=0o600, confined_root=stg)
                            arts.append("HISTORICAL_PRE_FLIP_TREE.md")
                            urep["historical_pre_flip_tree_preserved"] = True
                        _c.atomic_write_text(stg / "TREE_NEXT.md", ftree, mode=0o600, confined_root=stg)
                        arts.append("TREE_NEXT.md")
                        fv[1]["body_stale_after_flip"] = True
                        urep.update(agent_tree_verification=fv[1], body_promotion_signature=osig, body_receipt_digest=obdig or ext_fp["digest"], body_generated_at_utc=obts, settlement_reprojected=True, body_status="stale_needs_refinement", needs_body_refinement=True, reprojection_kind="conclusion_flip_host_settlement_only")
                        reproj_done = True
            if not reproj_done:
                try:
                    gtree, rsn, aver, atts = (None, str(tm_b.get("fallback_reason_code") or "agent_input_prepare_failed"), None, []) if tm_b.get("fallback_used") else _at.run_agent_tree_with_repair(stg, prior_tree=ptree, settlement=settlement, context=tm_b["context"], timeout_sec=agent_timeout_sec, deadline_monotonic=agent_deadline_monotonic)
                except _at.AgentTreeError as exc:
                    gtree, rsn, aver, atts = None, exc.code, {"ok": False, "size_bytes": exc.size_bytes, "hard_limit_bytes": _at.AGENT_TREE_MAX_BYTES}, []
                urep.update(agent_tree_verification=aver, agent_attempts_summary=atts)
                if rsn is None and gtree is not None:
                    _c.atomic_write_text(stg / "TREE_NEXT.md", gtree, mode=0o600, confined_root=stg)
                    arts.append("TREE_NEXT.md")
                else:
                    urep.update(body_status="host_only_fallback", status="degraded", degraded_reason=rsn)
                    deg_reasons.append(f"agent_tree_fallback:{rsn}")
                    urep["tech_memory_summary"].update(enabled=False, fallback_used=True, fallback_reason_code=rsn)
                    if _is_valid_verified_gen(odir, run_id=run_id, lane=lane):
                        preserve, urep["preserved_existing_generation"] = True, True
                        urep["tech_memory_summary"]["preserved_existing_verified_tree"] = True
                    else:
                        _c.atomic_write_text(stg / "TREE_NEXT.md", f"# 技术经验树（宿主机摘要）\n\n{settlement}\n", mode=0o600, confined_root=stg)
                        arts.append("TREE_NEXT.md")
        else:
            _c.atomic_write_text(stg / "TREE_NEXT.md", tree_text, mode=0o600, confined_root=stg)
            arts.append("TREE_NEXT.md")
        urep["artifacts_written"] = sorted(set(arts))
        cman = {f: {"sha256": _c.sha256_file(stg / f), "bytes": (stg / f).stat().st_size} for f in urep["artifacts_written"] if f not in ("U_REPORT.json", "readonly_notes_bundle") and _c.is_regular_file(stg / f)}
        gid = f"gen-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(4)}"
        urep.update(certified_artifacts=cman, certified_artifacts_manifest=cman, artifact_manifest_digest=_c.sha256_bytes(_c.canonical_json_bytes(cman)), generation_id=gid)
        _c.atomic_write_json(stg / "U_REPORT.json", urep, mode=0o600, confined_root=stg)
        if not (sscan := _nb.scan_staging_artifacts_dual(stg, context=tm_b["context"]))["ok"]:
            return _blk("g2_staging_dual_scan_failed", g2_staging_scan=sscan)
        if not preserve:
            urep["published_dir"] = str(_prl.commit_u_local_generation(stg, odir, run_id=run_id, lane=lane, generation_id=gid, u_report=urep))
        return urep
    finally:
        shutil.rmtree(stg, ignore_errors=True)

def verify_u_local_candidate_certification(candidate_dir: Path, *, run_id: str | None = None, expected_run_id: str | None = None, state_root: Path | None = None, expected_lane: str, expected_task: str | None = None, expected_mode: str | None = None, launch_context: D | None = None, exit_fact: D | None = None, expected_ruler_id: str | None = None, expected_target_slug: str | None = None, expected_receipt_digest: str | None = None, expected_external_receipt_digest: str | None = None, expected_prior_sources_digest: str | None = None, expected_attempt_id: str | None = None, expected_launch_cfg_digest: str | None = None, expected_judge_digest: str | None = None, expected_save_assets: bool | None = None, expected_generation_id: str | None = None, require_v2: bool = True, require_exit_fact: bool = False, check_tree_revoked: bool = True, check_pending_cancelled: bool = False, require_tree: bool = True) -> D:
    exp_rid, exp_rec = run_id or expected_run_id or (launch_context or {}).get("run_id"), expected_external_receipt_digest or expected_receipt_digest
    exp_aid, exp_lcd = expected_attempt_id or ((launch_context or {}).get("attempt_id") if isinstance(launch_context, dict) else None), expected_launch_cfg_digest or ((launch_context or {}).get("launch_cfg_digest") if isinstance(launch_context, dict) else None)
    cdir, errs = Path(candidate_dir), []
    if launch_context is not None:
        lok, lerr, ldig = _c.validate_launch_context(launch_context, expected_run_id=exp_rid, expected_lane=expected_lane, expected_task=expected_task, require_authorized_status=True)
        if not lok:
            errs.append(f"invalid_launch_context:{lerr}")
        elif exp_lcd is None:
            exp_lcd = ldig
    if require_exit_fact or exit_fact is not None:
        if not isinstance(exit_fact, dict):
            errs.append("missing_exit_fact")
        elif not (ef := _c.validate_exit_fact(exit_fact, expected_run_id=exp_rid, expected_attempt_id=exp_aid, expected_launch_cfg_digest=exp_lcd, allowed_protocols=frozenset({"shared_v2"}) if require_v2 else None))[0]:
            errs.append(f"invalid_exit_fact:{ef[1]}")
    if (pblk := _prl.publish_state_block_reason(_prl.read_publish_state(cdir), check_tree_revoked=check_tree_revoked, check_pending_cancelled=check_pending_cancelled)) is not None:
        errs.append(f"publish_state_blocked:{pblk}")
    gen = _prl.resolve_u_local_generation(cdir, allow_legacy_flat=True)
    if not gen["ok"] or gen["payload_dir"] is None or (rep := _c.read_regular_json((pl := Path(gen["payload_dir"])) / "U_REPORT.json")) is None:
        e = [*errs, f"candidate_generation_invalid:{gen.get('error_code')}" if not gen["ok"] or gen["payload_dir"] is None else "missing_or_invalid_u_report"]
        return {"ok": False, "errors": e, "reasons": e, "payload_dir": str(gen["payload_dir"]) if gen["payload_dir"] else None, "generation_id": gen.get("generation_id"), "prior_sources_digest": None, "u_report": None}
    errs.extend(msg for bad, msg in ((exp_rid is not None and rep.get("run_id") != exp_rid, "run_id_mismatch"), (rep.get("lane") != expected_lane, "lane_mismatch"), (expected_task is not None and rep.get("task") != expected_task, "task_mismatch"), (require_v2 and rep.get("u_local_contract_version") != U_LOCAL_CONTRACT_VERSION, "not_v2_contract"), (expected_mode is not None and (rep.get("tech_memory_summary") or {}).get("mode_requested") not in (None, expected_mode), "mode_mismatch"), (expected_ruler_id is not None and rep.get("semantic_ruler_id") != expected_ruler_id, "semantic_ruler_id_mismatch"), (expected_target_slug is not None and rep.get("target_slug") not in (None, "", expected_target_slug), "target_slug_mismatch"), (exp_aid is not None and rep.get("attempt_id") != exp_aid, "attempt_id_mismatch"), (exp_lcd is not None and rep.get("launch_cfg_digest") != exp_lcd, "launch_cfg_digest_mismatch"), (exp_rec is not None and rep.get("settlement_receipt_digest") != exp_rec, "settlement_receipt_digest_mismatch"), (expected_prior_sources_digest is not None and rep.get("prior_sources_digest") != expected_prior_sources_digest, "prior_sources_digest_mismatch"), (expected_generation_id is not None and gen.get("generation_id") != expected_generation_id and rep.get("generation_id") != expected_generation_id, "expected_generation_id_mismatch"), (expected_save_assets is not None and bool(rep.get("save_assets_enabled")) != bool(expected_save_assets), "save_assets_mismatch"), (rep.get("status") != "ok", f"candidate_status_not_ok:{rep.get('status')}"), (rep.get("body_status") == "host_only_fallback", "candidate_body_is_host_only_fallback")) if bad)
    def _chk_map(base: Path, fmap: D, pfx: str, wl: frozenset[str] | None = None) -> None:
        for rel, meta in fmap.items():
            fp = base / rel
            if (wl is not None and rel not in wl) or not isinstance(meta, dict):
                errs.append(f"non_whitelisted_or_invalid_artifact:{rel}")
            elif not _c.is_regular_file(fp):
                errs.append(f"{pfx}_missing:{rel}")
            else:
                errs.extend(m for b, m in ((fp.stat().st_size != meta.get("bytes"), f"{pfx}_bytes_mismatch:{rel}"), (_c.sha256_file(fp) != meta.get("sha256"), f"{pfx}_sha256_mismatch:{rel}")) if b)
    cman = rep.get("certified_artifacts") or rep.get("certified_artifacts_manifest")
    if not isinstance(cman, dict) or not cman:
        errs.append("missing_certified_artifacts_manifest")
    else:
        errs.extend(f"missing_required_artifact:{r}" for r in ("T0_PROMOTION.json", "DEV_BRIEF_NEXT.md", "SEAL_RECEIPT.json", *(["TREE_NEXT.md"] if require_tree else [])) if r not in cman)
        _chk_map(pl, cman, "certified_artifact", WHITELISTED_PROJECTABLE_FILES)
        if _c.is_regular_file(pl / "CERTS.jsonl") and (pl / "CERTS.jsonl").stat().st_size == 0 and int((rep.get("claims_summary") or {}).get("total_certs", rep.get("total_certs") or 0)) > 0:
            errs.append("unexpected_empty_certs_jsonl")
    if isinstance(bs := rep.get("readonly_notes_bundle_summary"), dict) and bs.get("manifest_sha256"):
        bdir, mp = pl / "readonly_notes_bundle", pl / "readonly_notes_bundle/BUNDLE_MANIFEST.json"
        if not _c.is_regular_file(mp) or _c.sha256_file(mp) != str(bs["manifest_sha256"]) or not isinstance((md := _c.read_regular_json(mp) or {}).get("files"), dict):
            errs.append("bundle_manifest_verification_failed")
        else:
            _chk_map(bdir, md["files"], "bundle_member")
            exp_r = {"BUNDLE_MANIFEST.json", *md["files"].keys()}
            if any(any((Path(rs) / d).is_symlink() for d in ds) or any((Path(rs) / f).is_symlink() or str((Path(rs) / f).relative_to(bdir)) not in exp_r for f in fs) for rs, ds, fs in os.walk(bdir, followlinks=False)):
                errs.append("bundle_unexpected_or_symlink_entry")
    return {"ok": not errs, "errors": errs, "reasons": errs, "payload_dir": str(pl), "generation_id": gen.get("generation_id") or rep.get("generation_id"), "prior_sources_digest": rep.get("prior_sources_digest"), "u_report": rep}

def _project_u_local_dir(src_dir: Path, target_dir: Path, *, run_id: str, lane: str, mode: str, allow_files: Iterable[str], include_bundle: bool, publish_meta: D | None = None, revoke_assets: bool = False) -> D:
    sdir, tdir = Path(src_dir), Path(target_dir)
    gen = _prl.resolve_u_local_generation(sdir, allow_legacy_flat=True)
    pl = Path(gen["payload_dir"]) if gen["ok"] and gen["payload_dir"] else sdir
    _c._prepare_dir(tdir.parent, chmod_parent=False)
    stg = _c.ensure_private_dir(tdir.parent / f".{tdir.name}.{mode}.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        copied = []
        for fn in sorted(set(allow_files) & WHITELISTED_PROJECTABLE_FILES):
            if _c.is_regular_file(sp := pl / fn):
                shutil.copy2(sp, dp := stg / fn)
                os.chmod(dp, 0o600)
                copied.append(fn)
        if include_bundle and (pl / "readonly_notes_bundle").is_dir() and not (pl / "readonly_notes_bundle").is_symlink():
            shutil.copytree(pl / "readonly_notes_bundle", stg / "readonly_notes_bundle", symlinks=False)
            copied.append("readonly_notes_bundle")
        urep = _c.read_regular_json(stg / "U_REPORT.json") or {"run_id": run_id, "lane": lane, "status": "ok" if include_bundle else "degraded"}
        fresh_gid = f"{mode[:3]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(4)}"
        gid = fresh_gid if (revoke_assets or mode != "certified") else (gen.get("generation_id") or urep.get("generation_id") or fresh_gid)
        if revoke_assets and _c.is_regular_file(stg / "REUSABLE_ASSETS_MANIFEST.json") and isinstance(am := _c.read_regular_json(stg / "REUSABLE_ASSETS_MANIFEST.json"), dict):
            am.update(save_assets_enabled=False, selectable_for_next_run=False, disabled_reason="assets_revoked", assets=[])
            _c.atomic_write_json(stg / "REUSABLE_ASSETS_MANIFEST.json", am, mode=0o600, confined_root=stg)
            urep.update(save_assets_enabled=False, selectable_for_next_run=False, assets_projected_disabled=True, source_generation_id=gen.get("generation_id") or urep.get("generation_id"), source_artifact_manifest_digest=urep.get("artifact_manifest_digest"), generation_id=gid)
            if isinstance(cman := urep.get("certified_artifacts") or urep.get("certified_artifacts_manifest"), dict):
                cman["REUSABLE_ASSETS_MANIFEST.json"] = {"sha256": _c.sha256_file(stg / "REUSABLE_ASSETS_MANIFEST.json"), "bytes": (stg / "REUSABLE_ASSETS_MANIFEST.json").stat().st_size}
                urep.update(certified_artifacts=cman, certified_artifacts_manifest=cman, artifact_manifest_digest=_c.sha256_bytes(_c.canonical_json_bytes(cman)))
            _c.atomic_write_json(stg / "U_REPORT.json", urep, mode=0o600, confined_root=stg)
        if publish_meta is not None:
            _c.atomic_write_json(stg / "PUBLISH_META.json", publish_meta, mode=0o600, confined_root=stg)
        return {"ok": True, "mode": mode, "copied_files": copied, "generation_id": gid, "payload_dir": str(_prl.commit_u_local_generation(stg, tdir, run_id=run_id, lane=lane, generation_id=gid, u_report=urep))}
    finally:
        shutil.rmtree(stg, ignore_errors=True)

def _load_v2_ctx(lc: D, ef: D | None, sroot: Path, run_dir: Path | None = None, *, expected_run_id: str | None = None, expected_lane: str | None = None):
    lok, lerr, ldig = _c.validate_launch_context(lc, expected_run_id=expected_run_id, expected_lane=expected_lane, expected_run_dir=run_dir, require_authorized_status=True)
    if not lok or ldig is None:
        return None, f"invalid_launch_context:{lerr}"
    rid, aid, sdir = str(lc["run_id"]), str(lc["attempt_id"]), sroot / str(lc["run_id"])
    rdoc, jdoc = _c.read_json_object(sdir / "RUN.json"), _c.read_json_object(sdir / "JUDGE.json")
    rpath, task, lane = Path(rdoc["run_path"]), str(jdoc.get("task") or "unknown"), _c.validate_lane(_c.infer_lane(rid, jdoc, rdoc))
    if expected_lane is not None and lane != expected_lane:
        return None, "expected_lane_mismatch"
    if ef is None or not (ev := _c.validate_exit_fact(ef, expected_run_id=rid, expected_attempt_id=aid, expected_launch_cfg_digest=ldig, expected_run_dir=run_dir or rpath, expected_writer_exited_at=rdoc.get("writer_exited_at"), allowed_protocols=frozenset({"shared_v2"})))[0]:
        return None, "missing_exit_fact" if ef is None else f"invalid_exit_fact:{ev[1]}"
    if not (se := _c.verify_run_sealed_exit(sdir, rdoc, jdoc))[0]:
        return None, f"unsealed_run_rejected:{se[1]}"
    return {"rid": rid, "aid": aid, "lc_dig": ldig, "sdir": sdir, "rdoc": rdoc, "jdoc": jdoc, "rpath": rpath, "task": task, "lane": lane}, None

def _v2_cert_kw(ctx: D, sroot: Path, lc: D, allowed_prior_roots: Iterable[Path] | None, fb_root: Path, dor: Path | None = None) -> D:
    ext_fp = compute_external_receipt_fingerprint(ctx["sdir"], ctx["rdoc"], ctx["jdoc"], state_root=sroot, lane=ctx["lane"], darvin_online_receipt_path=dor)
    cur_ruler = str(_rul.backtrack_run_eval_rulers(ctx["rid"], state_root=sroot)["current_ruler_id"])
    _, exp_pdig = compute_expected_v2_prior_sources_digest(run_id=ctx["rid"], run_path=ctx["rpath"], state_root=sroot, lane=ctx["lane"], task=ctx["task"], launch_context=lc, expected_ruler_id=cur_ruler, allowed_prior_roots=allowed_prior_roots, fallback_root=fb_root)
    return dict(run_id=ctx["rid"], expected_lane=ctx["lane"], expected_task=ctx["task"], expected_ruler_id=cur_ruler, expected_target_slug=_extract_judge_target_slug(ctx["jdoc"]), expected_external_receipt_digest=ext_fp["digest"], expected_prior_sources_digest=exp_pdig, expected_attempt_id=ctx["aid"], expected_launch_cfg_digest=ctx["lc_dig"])

def publish_candidate_to_run_dir(candidate_dir: Path, *, run_dir: Path, handoff_dir: Path, state_root: Path = _c.DEFAULT_STATE_ROOT, launch_context: D, exit_fact: D, allowed_prior_roots: Iterable[Path] | None = None, expected_generation_id: str | None = None, deny_list_path: Path | None = None, deny_list: _red.LaneDenyList | None = None) -> D:
    cdir, rdir, hdir, sroot = Path(candidate_dir), Path(run_dir), Path(handoff_dir), Path(state_root)
    ctx, err = _load_v2_ctx(launch_context, exit_fact, sroot, rdir)
    if err or ctx is None:
        return {"ok": False, "status": "blocked", "error_code": err, "publish_authorized": False, "publish_pending": False}
    rid, aid, lc_dig, task, lane, tdir = ctx["rid"], ctx["aid"], ctx["lc_dig"], ctx["task"], ctx["lane"], rdir / "u-local"
    ps_src, ps_dst = _locked_ps(cdir), _locked_ps(tdir)
    for ps in (ps_src, ps_dst):
        if (blk := _prl.publish_state_block_reason(ps, check_tree_revoked=True, check_pending_cancelled=True)) is not None:
            return {"ok": False, "status": "revoked" if blk in ("revoked", "tree_revoked") else "blocked", "error_code": "publication_revoked" if blk in ("revoked", "tree_revoked") else blk, "publish_authorized": False, "revoked": blk != "publish_pending_cancelled", "publish_pending": False}
    cert = verify_u_local_candidate_certification(cdir, **_v2_cert_kw(ctx, sroot, launch_context, allowed_prior_roots, tdir.parent), expected_generation_id=expected_generation_id)
    arev = bool(ps_src.get("assets_revoked") or ps_dst.get("assets_revoked"))
    eff_sa, pub_auth = bool(is_v2_save_assets_authorized(launch_context, lane=lane, task=task) and not arev), bool(cert["ok"] and launch_context.get("auto_u_local") is True)
    pmeta = {"schema": "u-local-publish-meta-v2", "run_id": rid, "lane": lane, "task": task, "attempt_id": aid, "launch_cfg_digest": lc_dig, "publish_authorized": pub_auth, "save_assets": eff_sa, "save_assets_authorized": eff_sa, "assets_revoked_inherited": arev, "sealed": True, "published_at_utc": _c.utc_now(), "certification_ok": bool(cert["ok"])}
    if not cert["ok"]:
        is_deg = (cert.get("u_report") or {}).get("status") == "degraded" or (cert.get("u_report") or {}).get("body_status") == "host_only_fallback"
        if not is_deg and any(e in cert["errors"] for e in ("expected_generation_id_mismatch", "prior_sources_digest_mismatch", "launch_cfg_digest_mismatch", "attempt_id_mismatch", "semantic_ruler_id_mismatch")):
            return {"ok": False, "status": "needs_regeneration", "error_code": "generation_id_mismatch" if "expected_generation_id_mismatch" in cert["errors"] else "candidate_certification_failed", "errors": cert["errors"], "needs_regeneration": True, "publish_authorized": False, "save_assets": eff_sa, "preserved_existing_generation": False, "revoked": False, "publish_pending": False}
        if _is_valid_verified_gen(tdir, run_id=rid, lane=lane):
            return {"ok": True, "status": "degraded", "error_code": "candidate_certification_failed", "errors": cert["errors"], "needs_regeneration": True, "publish_authorized": False, "save_assets": eff_sa, "preserved_existing_generation": True, "revoked": False, "publish_pending": False}
        proj = _project_u_local_dir(cdir, tdir, run_id=rid, lane=lane, mode="degraded_host_only", allow_files=WHITELISTED_PROJECTABLE_FILES - {"TREE_NEXT.md", "HISTORICAL_PRE_FLIP_TREE.md"}, include_bundle=False, publish_meta=pmeta, revoke_assets=arev)
        pl = Path(proj["payload_dir"])
        return {"ok": True, "status": "degraded", "generation_id": proj["generation_id"], "u_local_dir": str(tdir), "dev_brief_next_path": str(pl / "DEV_BRIEF_NEXT.md") if _c.is_regular_file(pl / "DEV_BRIEF_NEXT.md") else None, "published_brief_path": None, "tree_next_path": None, "handoff_path": None, "publish_authorized": False, "save_assets": eff_sa, "tree_apply_status": "skipped", "assets_status": "revoked" if arev else "skipped", "preserved_existing_generation": False, "revoked": False, "publish_pending": False, "errors": cert["errors"]}
    proj = _project_u_local_dir(cdir, tdir, run_id=rid, lane=lane, mode="certified", allow_files=WHITELISTED_PROJECTABLE_FILES, include_bundle=True, publish_meta=pmeta, revoke_assets=arev)
    pl = Path(proj["payload_dir"])
    _c.ensure_private_dir(hdir)
    pb, tn, hp = (str(pl / "DEV_BRIEF_NEXT.md") if _c.is_regular_file(pl / "DEV_BRIEF_NEXT.md") else None), (str(pl / "TREE_NEXT.md") if _c.is_regular_file(pl / "TREE_NEXT.md") else None), None
    if pub_auth and tn is not None:
        _c.atomic_write_json(hp_p := hdir / "tree_next_handoff.json", {"schema": "scheme-a-tree-next-handoff-v1", "run_id": rid, "attempt_id": aid, "generation_id": proj["generation_id"], "u_local_dir": str(tdir), "tree_next_path": tn, "publish_authorized": True, "recorded_at_utc": _c.utc_now()}, mode=0o600, confined_root=hdir)
        hp = str(hp_p)
    if cdir != tdir and cdir.name == "u-local-candidate" and cdir.exists():
        shutil.rmtree(cdir, ignore_errors=True)
    return {"ok": True, "status": "ok", "generation_id": proj["generation_id"], "u_local_dir": str(tdir), "dev_brief_next_path": pb, "published_brief_path": pb, "tree_next_path": tn, "handoff_path": hp, "publish_authorized": pub_auth, "save_assets": eff_sa, "tree_apply_status": "applied" if tn else "skipped", "assets_status": "revoked" if arev else ("saved" if eff_sa else "disabled_by_policy"), "preserved_existing_generation": False, "revoked": False, "publish_pending": False, "publish_meta": pmeta}

def ensure_shared_u_local_candidate(*, run_id: str, candidate_dir: Path, gen_lock_path: Path | None = None, state_root: Path = _c.DEFAULT_STATE_ROOT, launch_context: D, exit_fact: D | None = None, expected_lane: str | None = None, blocking_timeout_sec: float | None = 15.0, total_budget_sec: float | None = None, non_blocking: bool = False, allowed_prior_roots: Iterable[Path] | None = None, tech_memory_mode: str = "agent", synthesizer_backend: SynthesizerBackend | None = None, llm_endpoint: str | None = None, llm_model: str | None = None, llm_command_hook: list[str] | None = None, llm_timeout_sec: float = 180.0, agent_timeout_sec: float = _at.AGENT_TIMEOUT_SEC, darvin_online_receipt_path: Path | None = None, deny_list_path: Path | None = None, deny_list: _red.LaneDenyList | None = None, publish_run_dir: Path | None = None, publish_handoff_dir: Path | None = None, reproject_from_dir: Path | None = None) -> D:
    sroot, cdir = Path(state_root), Path(candidate_dir)
    _fail = lambda st, rsn, busy=False, rev=False, pend=False, pst=None, perr=None: {"status": st, "blocked_reason": rsn, "lock_busy": busy, "revoked": rev, "publish_pending": pend, "candidate_dir": str(cdir), **({"publish_result": {"ok": False, "status": pst or ("revoked" if rev else st), "error_code": perr or rsn, "publish_authorized": False, "revoked": rev, "publish_pending": pend, "preserved_existing_generation": False}} if publish_run_dir is not None else {})}
    _ok_r = lambda st, ur, gid, reused, reproj, **kw: {"status": st, "reused_candidate": reused, "reprojected": reproj, "reprojected_from_existing_generation": reproj, "lock_busy": False, "candidate_dir": str(cdir), "generation_id": gid, "artifact_manifest_digest": ur.get("artifact_manifest_digest"), "prior_sources_digest": ur.get("prior_sources_digest"), "external_receipt_digest": ur.get("settlement_receipt_digest"), "u_report": ur, **kw}
    _c.validate_single_segment(run_id, "run_id")
    if launch_context.get("auto_u_local") is not True:
        return _fail("blocked", "auto_u_local_disabled")
    pub_u = (Path(publish_run_dir) / "u-local") if publish_run_dir is not None else None
    ps_pub = _locked_ps(pub_u) if pub_u is not None else {}
    if pub_u is not None and (blk := _prl.publish_state_block_reason(ps_pub, check_tree_revoked=True, check_pending_cancelled=True)) is not None:
        return _fail("blocked", "publication_revoked" if blk in ("revoked", "tree_revoked") else blk, rev=(blk != "publish_pending_cancelled"))
    lock_p, dl = (Path(gen_lock_path) if gen_lock_path else (cdir.parent / f".{cdir.name}.gen.lock")), ((time.monotonic() + float(total_budget_sec)) if total_budget_sec is not None else None)
    eff_wait = 0.0 if non_blocking else (float(blocking_timeout_sec) if blocking_timeout_sec is not None else 15.0)
    if dl is not None and not non_blocking:
        eff_wait = min(eff_wait, max(0.0, dl - time.monotonic() - U_LOCAL_PUBLISH_RESERVE_SEC))
    with _c.bounded_file_lock(lock_p, timeout_sec=eff_wait) as acq:
        if not acq:
            return _fail("skipped_in_progress", "gen_lock_busy", busy=True, pend=True, pst="busy_timeout", perr="gen_lock_busy_timeout")
        ctx, err = _load_v2_ctx(launch_context, exit_fact, sroot, expected_run_id=run_id, expected_lane=expected_lane)
        if err or ctx is None:
            return _fail("blocked", err or "invalid_v2_context")
        rid, aid, lc_dig, task, lane = ctx["rid"], ctx["aid"], ctx["lc_dig"], ctx["task"], ctx["lane"]
        ckw = _v2_cert_kw(ctx, sroot, launch_context, allowed_prior_roots, cdir.parent, darvin_online_receipt_path)
        if pub_u is not None and (ex_pub := verify_u_local_candidate_certification(pub_u, **ckw))["ok"]:
            pl, ur = Path(ex_pub["payload_dir"]), ex_pub["u_report"]
            return _ok_r("ok", ur, ex_pub.get("generation_id"), True, False, publish_result={"ok": True, "status": "already_published", "generation_id": ex_pub.get("generation_id"), "u_local_dir": str(pub_u), "dev_brief_next_path": str(pl / "DEV_BRIEF_NEXT.md"), "published_brief_path": str(pl / "DEV_BRIEF_NEXT.md"), "tree_next_path": str(pl / "TREE_NEXT.md") if _c.is_regular_file(pl / "TREE_NEXT.md") else None, "publish_authorized": True, "save_assets": bool(ur.get("save_assets_enabled") and not ps_pub.get("assets_revoked")), "reused_existing_publication": True, "preserved_existing_generation": False, "revoked": False, "publish_pending": False})
        if (ex := verify_u_local_candidate_certification(cdir, **ckw))["ok"]:
            res = _ok_r("ok", ex["u_report"], ex.get("generation_id"), True, False)
        else:
            rep = run_u_local(rid, output_dir=cdir, state_root=sroot, expected_lane=lane, darvin_online_receipt_path=darvin_online_receipt_path, tech_memory_mode=str(launch_context.get("tech_memory_mode") or tech_memory_mode), prior_u_local_dirs=[Path(p) for p in launch_context["prior_u_local_dirs"]], allowed_prior_roots=allowed_prior_roots, synthesizer_backend=synthesizer_backend, llm_endpoint=llm_endpoint, llm_model=llm_model, llm_command_hook=llm_command_hook, llm_timeout_sec=llm_timeout_sec, agent_timeout_sec=agent_timeout_sec, agent_deadline_monotonic=(dl - U_LOCAL_PUBLISH_RESERVE_SEC) if dl else None, deny_list_path=deny_list_path, deny_list=deny_list, save_assets=bool(is_v2_save_assets_authorized(launch_context, lane=lane, task=task) and not ps_pub.get("assets_revoked")), explicit_prior_mode=bool(launch_context["explicit_prior_mode"]), frozen_tree_path=Path(launch_context["frozen_tree_path"]) if launch_context.get("frozen_tree_path") else None, frozen_memory_manifest_path=Path(launch_context["frozen_memory_manifest_path"]) if launch_context.get("frozen_memory_manifest_path") else None, attempt_id=aid, launch_cfg_digest=lc_dig, prior_sources=launch_context.get("prior_sources"), reproject_from_dir=reproject_from_dir if reproject_from_dir is not None else (pub_u if (pub_u is not None and pub_u.is_dir()) else None))
            res = _ok_r(str(rep.get("status") or "blocked"), rep, rep.get("generation_id"), False, bool(rep.get("settlement_reprojected")), **({"blocked_reason": rep["blocked_reason"]} if rep.get("blocked_reason") else {}))
        if publish_run_dir is not None and res.get("status") in ("ok", "degraded"):
            res["publish_result"] = publish_candidate_to_run_dir(cdir, run_dir=Path(publish_run_dir), handoff_dir=Path(publish_handoff_dir) if publish_handoff_dir else cdir.parent, state_root=sroot, launch_context=launch_context, exit_fact=exit_fact, allowed_prior_roots=allowed_prior_roots, expected_generation_id=res.get("generation_id"))
        return res
