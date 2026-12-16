"""Post-run publish state, per-attempt receipts, revocation ledger, generations & asset queries."""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import fcntl, os, secrets, shutil
from pathlib import Path
from typing import Any, Iterator
from . import common as _c

PUBLISH_STATE_SCHEMA, REVOCATION_EVENT_SCHEMA = "post-run-publish-state-v1", "post-run-revocation-event-v1"
ATTEMPT_RECEIPT_SCHEMA, U_LOCAL_CURRENT_SCHEMA = "post-run-attempt-receipt-v1", "u-local-current-v1"
CURRENT_POINTER_FILENAME, GENERATIONS_DIRNAME = "CURRENT.json", "generations"
VALID_REVOKE_TARGETS, UNSUPPORTED_MEMORY_TASKS = frozenset({"all", "tree", "assets", "pending"}), frozenset({"rsi_research", "traffic"})
_REV_FILES = frozenset({"PUBLISH_STATE.json", "REVOCATION_LEDGER.jsonl"})

@contextmanager
def readonly_shared_lock(lock_path: Path) -> Iterator[None]:
    if not _c.is_regular_file(lp := Path(lock_path)):
        yield
        return
    with lp.open("rb") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try: yield
        finally: fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

def _def_state(*, invalid: bool = False) -> dict[str, Any]:
    return {"schema": PUBLISH_STATE_SCHEMA, "exists": invalid, "revoked": invalid, "tree_revoked": invalid, "assets_revoked": invalid, "pending_cancelled": False, "revocation_count": 0, "last_revocation": None, **({"invalid_state_file": True} if invalid else {})}
def has_any_revocation(state: dict[str, Any]) -> bool:
    return bool(state.get("revoked") or state.get("tree_revoked") or state.get("assets_revoked") or state.get("invalid_state_file"))
def publish_state_block_reason(state: dict[str, Any], *, check_tree_revoked: bool = True, check_pending_cancelled: bool = False) -> str | None:
    return next((e for c, e in ((state.get("invalid_state_file"), "invalid_publish_state_file"), (check_pending_cancelled and state.get("pending_cancelled"), "publish_pending_cancelled"), (state.get("revoked"), "revoked"), (check_tree_revoked and state.get("tree_revoked"), "tree_revoked")) if c), None)

def read_publish_state(u_local_dir: Path) -> dict[str, Any]:
    if not _c.is_regular_dir(udir := Path(u_local_dir)) or not (sp := udir / "PUBLISH_STATE.json").exists(): return _def_state()
    if (doc := _c.read_regular_json(sp)) is None or doc.get("schema") != PUBLISH_STATE_SCHEMA: return _def_state(invalid=True)
    tr, ar = bool(doc.get("tree_revoked", False)), bool(doc.get("assets_revoked", False))
    rev = bool(doc.get("revoked", False)) or (tr and ar)
    return {"schema": PUBLISH_STATE_SCHEMA, "exists": True, "revoked": rev, "tree_revoked": tr or rev, "assets_revoked": ar or rev, "pending_cancelled": bool(doc.get("pending_cancelled", False)), "revocation_count": int(doc.get("revocation_count") or 0), "last_revocation": doc.get("last_revocation"), "updated_at_utc": doc.get("updated_at_utc")}

def revoke_post_run_publication(u_local_dir: Path, *, target: str = "all", reason: str, attempt_id: str | None = None, actor: str = "operator", confined_root: Path | None = None) -> dict[str, Any]:
    if target not in VALID_REVOKE_TARGETS or not isinstance(reason, str) or not reason.strip(): raise ValueError(f"Invalid revoke target {target!r} or empty reason")
    if attempt_id is not None: _c.validate_single_segment(attempt_id, "attempt_id")
    if not _c.is_regular_dir(udir := Path(u_local_dir)): raise ValueError(f"u_local_dir must be an existing non-symlink directory: {udir}")
    if confined_root is not None: _c.assert_confined_to(udir, confined_root, allow_missing_leaf=False)
    with _c.file_lock(_c.publish_lock_path(udir), confined_root=confined_root, chmod_parent=False):
        prior, now = read_publish_state(udir), _c.utc_now()
        tr, ar, pc = bool(prior.get("tree_revoked")) or target in ("all", "tree"), bool(prior.get("assets_revoked")) or target in ("all", "assets"), bool(prior.get("pending_cancelled")) or target in ("all", "pending")
        rev = bool(prior.get("revoked")) or target == "all" or (tr and ar)
        ev = {"schema": REVOCATION_EVENT_SCHEMA, "event_id": f"rev-{secrets.token_hex(6)}", "timestamp_utc": now, "target": target, "reason": reason.strip(), "attempt_id": attempt_id, "actor": str(actor or "operator").strip() or "operator", "prior_tree_revoked": bool(prior.get("tree_revoked")), "prior_assets_revoked": bool(prior.get("assets_revoked")), "prior_pending_cancelled": bool(prior.get("pending_cancelled"))}
        _c.append_private_jsonl(udir / "REVOCATION_LEDGER.jsonl", ev, confined_root=udir)
        _c.atomic_write_json(udir / "PUBLISH_STATE.json", {"schema": PUBLISH_STATE_SCHEMA, "updated_at_utc": now, "revoked": rev, "tree_revoked": tr, "assets_revoked": ar, "pending_cancelled": pc, "revocation_count": int(prior.get("revocation_count") or 0) + 1, "last_revocation": ev}, mode=0o600, confined_root=udir)
    return {"ok": True, "u_local_dir": str(udir), "event": ev, "publish_state": read_publish_state(udir)}

def resolve_u_local_root_for_artifact(artifact_path: Path) -> Path:
    p = Path(artifact_path).parent
    return p.parent.parent if p.parent.name == GENERATIONS_DIRNAME else p

def resolve_u_local_generation(u_local_dir: Path, *, allow_legacy_flat: bool = True) -> dict[str, Any]:
    _r = lambda ok, lay, pd=None, gid=None, cur=None, err=None: {"ok": ok, "layout": lay, "root_dir": udir, "payload_dir": pd, "generation_id": gid, "current": cur, "error_code": err}
    if not _c.is_regular_dir(udir := Path(u_local_dir)): return _r(False, "missing", err="u_local_dir_missing_or_symlink")
    if (cp := udir / CURRENT_POINTER_FILENAME).exists() or cp.is_symlink():
        if (doc := _c.read_regular_json(cp)) is None or doc.get("schema") != U_LOCAL_CURRENT_SCHEMA:
            return _r(False, "generations_v1", err="invalid_current_pointer" if doc is None else "invalid_current_pointer_schema")
        try: gid = _c.validate_single_segment(str(doc.get("generation_id") or ""), "generation_id")
        except ValueError: return _r(False, "generations_v1", err="invalid_current_generation_id")
        groot, gdir = udir / GENERATIONS_DIRNAME, udir / GENERATIONS_DIRNAME / gid
        if err := next((e for b, e in ((doc.get("generation_rel") != f"{GENERATIONS_DIRNAME}/{gid}", "invalid_current_generation_rel"), (not _c.is_regular_dir(groot), "missing_generations_dir"), (not _c.is_regular_dir(gdir), "missing_current_generation_dir")) if b), None):
            return _r(False, "generations_v1", gid=gid, cur=doc, err=err)
        try: _c.assert_confined_to(gdir, groot, allow_missing_leaf=False)
        except Exception: return _r(False, "generations_v1", gid=gid, cur=doc, err="current_generation_dir_escaped")
        return _r(True, "generations_v1", gdir, gid, doc) if _c.is_regular_file(gdir / "U_REPORT.json") else _r(False, "generations_v1", gid=gid, cur=doc, err="missing_current_u_report")
    if not allow_legacy_flat: return _r(False, "empty", err="missing_current_pointer")
    if (uf := udir / "U_REPORT.json").is_symlink(): return _r(False, "legacy_flat", err="invalid_legacy_u_report_symlink")
    if uf.is_file():
        udoc = _c.read_regular_json(uf) or {}
        return _r(True, "legacy_flat", udir, udoc["generation_id"].strip() if isinstance(udoc.get("generation_id"), str) and udoc["generation_id"].strip() else None)
    return _r(True, "legacy_flat", udir) if any(_c.is_regular_file(udir / n) for n in ("DEV_BRIEF_NEXT.md", "TREE_NEXT.md", "REUSABLE_ASSETS_MANIFEST.json")) else _r(False, "empty", err="no_published_generation")

def commit_u_local_generation(staging_dir: Path, target_u_local_dir: Path, *, run_id: str, lane: str, generation_id: str, u_report: dict[str, Any], confined_root: Path | None = None, already_locked: bool = False, chmod_parent: bool = False, check_revocation: bool = True) -> Path:
    gid, staging, target = _c.validate_single_segment(generation_id, "generation_id"), Path(staging_dir), Path(target_u_local_dir)
    if confined_root is not None:
        _c.assert_confined_to(staging, confined_root, allow_missing_leaf=False)
        _c.assert_confined_to(target, confined_root, allow_missing_leaf=True)
    if any((staging / b).exists() or (staging / b).is_symlink() for b in _REV_FILES): raise ValueError("Immutable generation staging must not contain writable state files")
    _c._prepare_dir(target.parent, confined_root=confined_root, chmod_parent=chmod_parent)
    _c.chmod_tree_private(staging)
    with (nullcontext() if already_locked else _c.file_lock(_c.publish_lock_path(target), confined_root=confined_root, chmod_parent=chmod_parent)):
        if target.exists():
            if not _c.is_regular_dir(target): raise ValueError(f"Refusing non-directory or symlink u_local_dir: {target}")
            if (cp := target / CURRENT_POINTER_FILENAME).exists() or cp.is_symlink():
                cdoc = _c.read_json_object(cp) if _c.is_regular_file(cp) else {}
                if cdoc.get("schema") != U_LOCAL_CURRENT_SCHEMA or cdoc.get("run_id") != run_id or cdoc.get("lane") != lane: raise ValueError(f"Existing CURRENT.json identity mismatch on {target}")
            elif {c.name for c in target.iterdir()} - _REV_FILES - {GENERATIONS_DIRNAME}:
                udoc = _c.read_json_object(target / "U_REPORT.json") if _c.is_regular_file(target / "U_REPORT.json") else {}
                if udoc.get("run_id") != run_id or udoc.get("lane") != lane: raise ValueError(f"Existing legacy U_REPORT.json identity mismatch on {target}")
        if check_revocation and (blk := publish_state_block_reason(read_publish_state(target), check_tree_revoked=True, check_pending_cancelled=True)): raise PermissionError(f"u_local_publish_blocked:{blk}")
        for d in (target, target / GENERATIONS_DIRNAME):
            if d.is_symlink() or (d.exists() and not d.is_dir()): raise ValueError(f"Invalid generation parent dir: {d}")
            if not d.exists():
                d.mkdir(mode=0o700, parents=False, exist_ok=False)
                os.chmod(d, 0o700)
        if (gdir := target / GENERATIONS_DIRNAME / gid).is_symlink(): raise ValueError(f"Refusing symlink generation dir: {gdir}")
        if gdir.exists():
            eu = _c.read_json_object(gdir / "U_REPORT.json") if gdir.is_dir() and _c.is_regular_file(gdir / "U_REPORT.json") else {}
            if eu.get("run_id") != run_id or eu.get("lane") != lane or eu.get("generation_id") != gid or (u_report.get("artifact_manifest_digest") and eu.get("artifact_manifest_digest") != u_report.get("artifact_manifest_digest")): raise ValueError(f"Immutable generation collision mismatch for {gid!r}: {gdir}")
            shutil.rmtree(staging, ignore_errors=True)
        else: os.rename(staging, gdir)
        _c.atomic_write_json(target / CURRENT_POINTER_FILENAME, {"schema": U_LOCAL_CURRENT_SCHEMA, "generation_id": gid, "generation_rel": f"{GENERATIONS_DIRNAME}/{gid}", "run_id": run_id, "lane": lane, "attempt_id": u_report.get("attempt_id"), "artifact_manifest_digest": u_report.get("artifact_manifest_digest"), "status": u_report.get("status"), "updated_at_utc": _c.utc_now()}, mode=0o600, confined_root=target)
        return gdir

def inspect_u_local_publication(u_local_dir: Path, *, check_tree_auth: bool = False) -> dict[str, Any]:
    if not _c.is_regular_dir(udir := Path(u_local_dir)):
        return {"ok": False, "layout": "missing", "root_dir": str(udir), "payload_dir": None, "generation_id": None, "error_code": "u_local_dir_missing_or_symlink", "publish_state": _def_state(), "parts": {k: {"available": False, "path": None, "reason": "u_local_dir_missing_or_symlink"} for k in ("brief", "tree", "materials", "assets")}}
    with readonly_shared_lock(_c.publish_lock_path(udir)):
        ps, gen = read_publish_state(udir), resolve_u_local_generation(udir, allow_legacy_flat=True)
        grev = bool(ps.get("revoked") or ps.get("invalid_state_file"))
        if not gen["ok"] or gen["payload_dir"] is None:
            err = str(gen.get("error_code") or "no_published_generation")
            return {"ok": False, "layout": gen.get("layout"), "root_dir": str(udir), "payload_dir": None, "generation_id": gen.get("generation_id"), "error_code": err, "publish_state": ps, "parts": {k: {"available": False, "path": None, "reason": "revoked" if grev else err} for k in ("brief", "tree", "materials", "assets")}}
        pdir = Path(gen["payload_dir"])
        bp, tp, mp, ap = pdir / "DEV_BRIEF_NEXT.md", pdir / "TREE_NEXT.md", pdir / "readonly_notes_bundle", pdir / "REUSABLE_ASSETS_MANIFEST.json"
        b_ok, t_ex, t_auth = (not grev) and _c.is_regular_file(bp) and bp.stat().st_size > 0, _c.is_regular_file(tp) and tp.stat().st_size > 0, (not check_tree_auth or ((_c.read_regular_json(pdir / "PUBLISH_META.json") or {}).get("publish_authorized") is True))
        t_ok, m_ok, a_ok = (not grev and not ps.get("tree_revoked")) and t_ex and t_auth, (not grev) and _c.is_regular_dir(mp) and any(mp.iterdir()) and not any(c.is_symlink() for c in mp.rglob("*")), (not grev and not ps.get("assets_revoked")) and _c.is_regular_file(ap)
        return {"ok": not grev, "layout": gen["layout"], "root_dir": str(udir), "payload_dir": str(pdir), "generation_id": gen["generation_id"], "error_code": "revoked" if grev else None, "publish_state": ps, "parts": {"brief": {"available": b_ok, "path": str(bp) if b_ok else None, "reason": None if b_ok else ("revoked" if grev else "missing_brief")}, "tree": {"available": t_ok, "path": str(tp) if t_ok else None, "reason": None if t_ok else ("revoked" if grev else "tree_revoked" if ps.get("tree_revoked") else "missing_tree" if not t_ex else "tree_not_publish_authorized")}, "materials": {"available": m_ok, "path": str(mp) if m_ok else None, "reason": None if m_ok else ("revoked" if grev else "missing_materials")}, "assets": {"available": a_ok, "path": str(ap) if a_ok else None, "reason": None if a_ok else ("revoked" if grev else "assets_revoked" if ps.get("assets_revoked") else "missing_assets")}}}

def record_attempt_post_run_receipt(receipt_root: Path, *, run_id: str, attempt_id: str, auto_u_local: dict[str, Any], tree_writeback: dict[str, Any], save_assets: dict[str, Any], notify: dict[str, Any], executor: str = "board_hook", confined_root: Path | None = None) -> Path:
    _c.validate_single_segment(run_id, "run_id")
    _c.validate_single_segment(attempt_id, "attempt_id")
    if confined_root is not None: _c.assert_confined_to(Path(receipt_root), confined_root, allow_missing_leaf=True)
    rdir = _c.ensure_private_dir(Path(receipt_root) / "POST_RUN_RECEIPTS", confined_root=confined_root)
    _c.atomic_write_json(out := rdir / f"{attempt_id}.json", {"schema": ATTEMPT_RECEIPT_SCHEMA, "recorded_at_utc": _c.utc_now(), "run_id": run_id, "attempt_id": attempt_id, "executor": str(executor or "board_hook"), "items": {"auto_u_local": dict(auto_u_local), "tree_writeback": dict(tree_writeback), "save_assets": dict(save_assets), "notify": dict(notify)}}, mode=0o600, confined_root=rdir)
    return out

def list_selectable_reusable_assets(u_local_dir: Path, *, expected_lane: str = "live", expected_ruler_id: str | None = None) -> dict[str, Any]:
    _no = lambda r, ps: {"selectable": False, "reason": r, "assets": [], "publish_state": ps}
    if not _c.is_regular_dir(udir := Path(u_local_dir)): return _no("u_local_dir_missing_or_symlink", _def_state())
    with readonly_shared_lock(_c.publish_lock_path(udir)):
        ps, gen = read_publish_state(udir), resolve_u_local_generation(udir, allow_legacy_flat=True)
        if ps.get("assets_revoked") or ps.get("revoked"): return _no("assets_revoked", ps)
        if not gen["ok"] or gen["payload_dir"] is None: return _no(str(gen.get("error_code") or "no_published_generation"), ps)
        pdir = Path(gen["payload_dir"])
        if not _c.is_regular_file(mp := pdir / "REUSABLE_ASSETS_MANIFEST.json") or (man := _c.read_regular_json(mp)) is None:
            return _no("missing_reusable_assets_manifest" if not _c.is_regular_file(mp) else "invalid_reusable_assets_manifest", ps)
        up, ud, mr = pdir / "U_REPORT.json", _c.read_regular_json(pdir / "U_REPORT.json") if _c.is_regular_file(pdir / "U_REPORT.json") else None, man.get("semantic_ruler_id")
        if rsn := next((r for b, r in ((str(man.get("lane") or "") != expected_lane or str(man.get("lane") or "") != "live" or str(man.get("task") or "") in UNSUPPORTED_MEMORY_TASKS, "unsupported_lane_or_task"), (man.get("allow_live_export") is not True, "live_export_disallowed"), (man.get("save_assets_enabled") is not True or man.get("selectable_for_next_run") is not True, str(man.get("disabled_reason") or "save_assets_disabled")), (up.is_symlink() or (up.is_file() and ud is None), "invalid_u_report"), (isinstance(ud, dict) and (ud.get("save_assets_enabled") is not True or ud.get("selectable_for_next_run") is not True), "report_assets_not_authorized"), (expected_ruler_id is not None and (not isinstance(mr, str) or not mr.strip()), "ruler_missing"), (expected_ruler_id is not None and isinstance(mr, str) and mr.strip() != expected_ruler_id, "ruler_mismatch"), (not isinstance(man.get("assets"), list), "invalid_assets_list")) if b), None):
            return _no(rsn, ps)
        t0p = _c.read_regular_json(pdir / "T0_PROMOTION.json")
        p_act = str(t0p.get("action") or "unknown") if isinstance(t0p, dict) else ("unreadable" if (pdir / "T0_PROMOTION.json").is_file() else "unknown")
        pc = t0p.get("promoted_candidate") if isinstance(t0p, dict) else None
        pcid = pc["candidate_id"] if (p_act == "promote" and isinstance(pc, dict) and isinstance(pc.get("candidate_id"), str)) else None
        proj = [{**r, "is_promoted_t0": (isp := bool(p_act == "promote" and pcid and str(r.get("candidate_id") or "") == pcid)), "promotion_verified": isp, "promotion_action": p_act, "selection_role": "promoted_t0" if isp else "verified_candidate_only", "manifest_role": "candidate_index_only"} for r in man["assets"] if isinstance(r, dict) and str(r.get("candidate_id") or "")]
        return {"selectable": True, "reason": "ok", "run_id": man.get("run_id"), "generation_id": gen.get("generation_id"), "layout": gen.get("layout"), "semantic_ruler_id": mr, "manifest_role": "candidate_index_only", "save_assets_enabled": True, "assets": proj, "publish_state": ps}
