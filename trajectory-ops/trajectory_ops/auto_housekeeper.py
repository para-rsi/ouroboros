"""Auto-housekeeper: active protection, rescue, v2 U-Local orchestration, ruler alerts, and 7-day cleanup."""
from __future__ import annotations
from datetime import datetime
import hashlib, os, re, shutil, subprocess, time
from pathlib import Path
from typing import Any, Callable
from . import common as _c, post_run_ledger as _prl, redactor as _red, schemas as _sch, sidecar as _sc

D = dict[str, Any]
HARD_MIN_CLEANUP_AGE_DAYS = 7.0
HOUSEKEEPER_STATUS_SCHEMA_VERSION, CLEANUP_AUDIT_SCHEMA_VERSION = "stage-b-housekeeper-status-v1", "stage-b-cleanup-audit-v1"
DEFAULT_WORKER_HOSTS, DEFAULT_CLEANUP_LOCK_ROOT = ("gpu16", "gpu52", "gpu03", "gpu81", "gpu224"), Path("/tmp/trajectory_ops_cleanup_locks")
FORBIDDEN_CLEANUP_PREFIXES = ("/mnt/zt/disk4", "/mnt/disk0", "/mnt/disk1", "/mnt/disk2", "/mnt/disk3", "/etc", "/usr", "/var", "/home", "/root", "/bin", "/sbin", "/lib")
STRONG_CLEANUP_EXIT_PROOFS = frozenset({"sealed_closeout", "sealed_host_exit", "sealed_ready_for_rescue", "superseded_and_container_absent", "superseded_and_stopped", "container_exited_sealed"})
_RUN_ID_RE = re.compile(r"\b(gen2-[A-Za-z0-9._-]{3,80}|rsi-research-[A-Za-z0-9._-]{3,80})\b")

def validate_cleanup_min_age_days(min_age_days: float) -> float:
    if not _c.is_finite_number(min_age_days) or float(min_age_days) < HARD_MIN_CLEANUP_AGE_DAYS:
        raise ValueError(f"cleanup_min_age_days={min_age_days!r} violates hard minimum of {HARD_MIN_CLEANUP_AGE_DAYS} days")
    return float(min_age_days)

def nonblocking_file_lock(lock_path: Path, *, confined_root: Path | None = None):
    _c.validate_no_symlink_ancestors(Path(lock_path))
    return _c.bounded_file_lock(lock_path, timeout_sec=0.0, confined_root=confined_root, chmod_parent=True)

def list_local_process_cmdlines() -> list[str]:
    out = []
    for ent in (Path("/proc").iterdir() if Path("/proc").is_dir() else ()):
        if ent.name.isdigit():
            try:
                if raw := (ent / "cmdline").read_bytes():
                    out.append(raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip())
            except OSError:
                pass
    return out

def _path_in_mounts(mounts: list[str], p: str, excl: str = "") -> bool:
    return bool(p) and any((ns == p or ns.startswith(p + "/")) and not (excl and (ns == excl or ns.startswith(excl + "/"))) for ns in mounts)

def discover_active_protected_run_ids(*, state_root: Path = _c.DEFAULT_STATE_ROOT, transport: _sc.WorkerTransport | None = None, worker_hosts: tuple[str, ...] = DEFAULT_WORKER_HOSTS, lane_filter: str | None = None, extra_protected_run_ids: set[str] | frozenset[str] = frozenset(), process_inspector: Callable[[], list[str]] | None = None) -> D:
    prot, reasons, runs_meta = set(extra_protected_run_ids), {r: ["extra_protected"] for r in extra_protected_run_ids}, {}
    def _add(rid: str, rsn: str) -> None:
        prot.add(rid)
        if rsn not in reasons.setdefault(rid, []):
            reasons[rid].append(rsn)
    for sdir in (sorted(Path(state_root).iterdir(), key=lambda p: p.name) if Path(state_root).is_dir() else ()):
        if not _c.is_regular_dir(sdir):
            continue
        if (rdoc := _c.read_regular_json(sdir / "RUN.json")) is None:
            _add(sdir.name, "unreadable_state_json")
            continue
        jdoc = _c.read_regular_json(sdir / "JUDGE.json") or {}
        if lane_filter and _c.infer_lane(sdir.name, jdoc, rdoc) != lane_filter:
            continue
        runs_meta[sdir.name] = rdoc
        if not (se := _c.verify_run_sealed_exit(sdir, rdoc, jdoc))[0]:
            _add(sdir.name, "missing_writer_exited_at_unsealed" if se[1] == "missing_valid_writer_exited_at" else f"unsealed:{se[1]}")
    for cmd in (process_inspector or list_local_process_cmdlines)():
        for m in _RUN_ID_RE.finditer(cmd):
            _add(m.group(1), "active_host_process")
        for rid, rd in runs_meta.items():
            if any(x and x in cmd for x in (str(rd.get("run_path") or ""), str(rd.get("scratch") or ""), rid)):
                _add(rid, "active_host_process")
    probed, unreach = [], []
    for host in (worker_hosts if transport is not None else ()):
        probed.append(host)
        ctrs, mounts = transport.list_running_containers(host), transport.list_container_mount_sources(host)
        if ctrs is None or mounts is None:
            unreach.append(host)
            for rid, rd in runs_meta.items():
                if str(rd.get("host") or "") == host:
                    _add(rid, f"unreachable_worker_host:{host}")
            continue
        all_m = [_c.norm_abs_path_str(src) for mset in mounts.values() for src in mset]
        for c in ctrs:
            for m in _RUN_ID_RE.finditer(str(c)):
                _add(m.group(1), f"active_worker_container:{host}")
        for rid, rd in runs_meta.items():
            if str(rd.get("host") or "") == host and _sc._ctr_match(ctrs, [x for x in (rd.get("container_id"), rd.get("container_name")) if isinstance(x, str) and x]):
                _add(rid, "active_worker_container")
            nr, nsc = (_c.norm_abs_path_str(rd["run_path"]) if rd.get("run_path") else ""), (_c.norm_abs_path_str(rd["scratch"]) if rd.get("scratch") else "")
            if _path_in_mounts(all_m, nsc) or _path_in_mounts(all_m, nr, _c.norm_abs_path_str(Path(nr) / "u-local") if nr else ""):
                _add(rid, "active_worker_container_mount")
    return {"protected_run_ids": prot, "protection_reasons": {k: reasons[k] for k in sorted(reasons)}, "probed_worker_hosts": probed, "unreachable_worker_hosts": unreach}

def resolve_run_explicit_memory_policy(run_id: str, *, state_root: Path, u_local_root: Path) -> D:
    sdir = Path(state_root) / _c.validate_single_segment(run_id, "run_id")
    rdoc = _c.read_regular_json(sdir / "RUN.json") or {}
    rp = Path(rdoc["run_path"]) if isinstance(rdoc.get("run_path"), str) and rdoc["run_path"] else None
    allowed = [Path(u_local_root), *([rp.parent] if rp else [])]
    for fp in (sdir / "LAUNCH_POLICY.json", sdir / "host/LAUNCH_POLICY.json", *([rp / "RUN_MANIFEST.json", rp / "public-config/MEMORY_POLICY.json"] if rp else [])):
        if not isinstance(doc := _c.read_regular_json(fp), dict):
            continue
        mem, pr = (doc.get("memory") if isinstance(doc.get("memory"), dict) else doc), (doc.get("post_run") if isinstance(doc.get("post_run"), dict) else {})
        has_exp = bool(mem.get("explicit_prior_mode") or any(k in mem for k in ("prior_u_local_dirs", "sources", "frozen_tree_path", "prior_run_ids")))
        ea = doc.get("auto_u_local") if isinstance(doc.get("auto_u_local"), bool) else (pr.get("auto_u_local") if isinstance(pr.get("auto_u_local"), bool) else None)
        es = doc.get("save_assets") if isinstance(doc.get("save_assets"), bool) else (pr.get("save_assets") if isinstance(pr.get("save_assets"), bool) else None)
        if not has_exp and ea is None and es is None:
            continue
        pdirs = list(dict.fromkeys([*(Path(x.strip()) for x in (mem.get("prior_u_local_dirs") or []) if isinstance(x, str) and x.strip()), *(Path(s["u_local_dir"].strip()) for s in (mem.get("sources") or []) if isinstance(s, dict) and isinstance(s.get("u_local_dir"), str) and s["u_local_dir"].strip()), *(Path(u_local_root) / p.strip() for p in (mem.get("prior_run_ids") or []) if isinstance(p, str) and p.strip())]))
        return {"explicit_memory": has_exp, "prior_u_local_dirs": pdirs, "allowed_prior_roots": tuple(dict.fromkeys([*allowed, *(p.parent for p in pdirs)])), "frozen_tree_path": Path(mem["frozen_tree_path"]) if isinstance(mem.get("frozen_tree_path"), str) and mem["frozen_tree_path"].strip() else None, "explicit_auto_u_local": ea, "explicit_save_assets": es}
    return {"explicit_memory": False, "prior_u_local_dirs": [], "allowed_prior_roots": tuple(dict.fromkeys(allowed)), "frozen_tree_path": None, "explicit_auto_u_local": None, "explicit_save_assets": None}

def validate_cleanup_scratch_path(scratch_path: str, *, allowed_scratch_roots: tuple[Path, ...] = _sc.DEFAULT_ALLOWED_SCRATCH_ROOTS, check_local_fs: bool = False) -> tuple[bool, str | None]:
    if not isinstance(scratch_path, str) or not scratch_path.strip() or any(c in scratch_path for c in ("*", "?", "[", "]", "\x00", "\n", "\r")):
        return False, "path_empty" if not (isinstance(scratch_path, str) and scratch_path.strip()) else "path_contains_forbidden_chars"
    p, ns = Path(scratch_path), os.path.normpath(scratch_path)
    np = Path(ns)
    mroot = next((Path(os.path.normpath(str(r))) for r in allowed_scratch_roots if np.parent == Path(os.path.normpath(str(r)))), None)
    if err := next((e for b, e in ((not p.is_absolute(), "path_not_absolute"), (".." in p.parts, "path_contains_parent_traversal"), (ns == "/" or not ns.rstrip("/"), "path_forbidden_root"), ("runtime" in np.parts, "path_forbidden_runtime_segment"), (any(ns == f.rstrip("/") or ns.startswith(f.rstrip("/") + "/") for f in FORBIDDEN_CLEANUP_PREFIXES), "path_forbidden_prefix"), (mroot is None, "path_outside_whitelist_direct_child"), (not np.name.startswith("gen2-"), "path_basename_must_start_with_gen2")) if b), None):
        return False, err
    try:
        _c.validate_single_segment(np.name, "scratch_dir_name")
    except ValueError:
        return False, "path_invalid_single_segment"
    if check_local_fs:
        try:
            _c.validate_no_symlink_ancestors(np)
        except ValueError:
            return False, "path_or_ancestor_is_symlink"
        if np.exists():
            rp, rr = np.resolve(), mroot.resolve()
            rs = str(rp)
            if err2 := next((e for b, e in ((rs == "/" or "runtime" in rp.parts, "realpath_forbidden_runtime_segment"), (any(rs == f.rstrip("/") or rs.startswith(f.rstrip("/") + "/") for f in FORBIDDEN_CLEANUP_PREFIXES), "realpath_forbidden_prefix"), (rp.parent != rr or not rp.name.startswith("gen2-"), "realpath_escapes_whitelist"), (not rp.is_dir(), "path_not_directory")) if b), None):
                return False, err2
    return True, None

def _verify_l0_archive(rec: _sc.RunDiscoveryRecord, lake_root: Path, transport: _sc.WorkerTransport, now_ts: float, min_sec: float) -> tuple[list[str], dict[str, dict[str, str]]]:
    try:
        scan = transport.inspect_scratch_jobs(rec.host or "", rec.scratch or "")
    except Exception:
        return ["gate2_source_scratch_scan_failed"], {}
    if scan.error or not scan.exists:
        return ([f"gate2_source_scan_error:{scan.error}"] if scan.error else []), {}
    rsns = [m for bad, m in ((bool(scan.extra_top_level_entries), "gate2_source_scratch_has_unarchived_top_level_entries"), (bool(scan.extra_subagents_entries or scan.non_regular_job_entries), "gate2_source_scratch_has_non_regular_or_extra_entries")) if bad]
    if not scan.has_subagents_dir or not scan.jobs:
        return sorted(set([*rsns, "gate2_source_scratch_subagents_empty"])), {}
    base, job_shas = Path(lake_root) / "l0/subagents" / rec.lane / rec.run_id, {}
    for jid, jspec in sorted(scan.jobs.items()):
        jdir = base / jid
        if not _c.is_regular_file(rp := jdir / _sc.RESERVED_ARCHIVE_FILENAME) or not isinstance(doc := _c.read_regular_json(rp), dict):
            rsns.append(f"gate2_missing_or_invalid_archived_receipt:{jid}")
            continue
        if doc.get("run_id") != rec.run_id or doc.get("lane") != rec.lane or doc.get("job_id") != jid or (rec.host and doc.get("source_host") != rec.host) or (rec.scratch and doc.get("source_scratch") and _c.norm_abs_path_str(doc["source_scratch"]) != _c.norm_abs_path_str(rec.scratch)):
            rsns.append("gate2_archived_receipt_identity_or_source_binding_mismatch")
        raw_ts = str(doc.get("archived_at_utc") or "").strip()
        try:
            dt = datetime.fromisoformat(raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts)
            ats = dt.timestamp() if dt.tzinfo is not None else None
        except ValueError:
            ats = None
        if ats is None or now_ts - ats < min_sec:
            rsns.append("gate1_missing_or_naive_archived_at_utc" if ats is None else "gate1_archive_age_below_min_days")
        raw_f = doc.get("files")
        fmap = {k: v for k, v in raw_f.items() if isinstance(v, dict)} if isinstance(raw_f, dict) else {f["name"]: f for f in (raw_f or []) if isinstance(f, dict) and isinstance(f.get("name"), str)}
        sfiles = {n: s for n, s in jspec.files.items() if n in _sc.ALLOWED_SUBAGENT_FILES}
        if set(fmap) != set(sfiles):
            rsns.append(f"gate2_archived_fileset_mismatch:{jid}")
            continue
        bad_f = [fn for fn, sp in sfiles.items() if not _c.is_regular_file(fp := jdir / fn) or _c.sha256_file(fp) != sp.sha256 or fmap[fn].get("sha256") != sp.sha256 or fp.stat().st_size != sp.size]
        rsns.extend(f"gate2_shared_disk_sha_or_size_mismatch:{jid}/{fn}" for fn in bad_f)
        job_shas[jid] = {fn: sp.sha256 for fn, sp in sfiles.items() if fn not in bad_f}
    return sorted(set(rsns)), job_shas

def evaluate_and_run_7day_cleanup(*, discovered_runs: list[_sc.RunDiscoveryRecord], lane: str, lake_root: Path, transport: _sc.WorkerTransport, protected_run_ids: set[str] | frozenset[str], allowed_scratch_roots: tuple[Path, ...] = _sc.DEFAULT_ALLOWED_SCRATCH_ROOTS, min_age_days: float = HARD_MIN_CLEANUP_AGE_DAYS, execute_cleanup: bool = False, dry_run: bool = False, now_epoch: float | None = None, audit_log_path: Path | None = None, audit_confined_root: Path | None = None, cleanup_lock_root: Path | None = None, host_scratch_in_use_checker: Callable[[str, str, str], bool | None] | None = None, scratch_deleter: Callable[[str, str, tuple[Path, ...]], tuple[str, int, str | None]] | None = None) -> D:
    _c.validate_lane(lane)
    vdays, now_ts = validate_cleanup_min_age_days(min_age_days), float(now_epoch) if now_epoch is not None else time.time()
    min_sec, eff_exec = vdays * 86400.0, bool(execute_cleanup and not dry_run)
    eff_audit = Path(audit_log_path) if audit_log_path else (None if dry_run else Path(lake_root) / "CLEANUP_AUDIT.jsonl")
    eff_aroot, lroot = (Path(audit_confined_root) if audit_confined_root else (eff_audit.parent if eff_audit else None)), (Path(cleanup_lock_root) if cleanup_lock_root else DEFAULT_CLEANUP_LOCK_ROOT)
    cands, elig, deleted, absent, skipped, freed, audit_recs = [], 0, 0, 0, 0, 0, []
    def _log(ev: str, rid: str, **kw: Any) -> None:
        if eff_audit:
            rec_a = {"schema": CLEANUP_AUDIT_SCHEMA_VERSION, "event": ev, "run_id": rid, "lane": lane, "ts": _c.utc_now(), **kw}
            _c.append_private_jsonl(eff_audit, rec_a, confined_root=eff_aroot)
            audit_recs.append(rec_a)
    for rec in discovered_runs:
        if rec.lane != lane:
            continue
        blks = [m for bad, m in ((rec.run_id in protected_run_ids or rec.status == "skipped_active", "gate3_protected_or_active_run"), (rec.status != "verified_exited" or rec.exit_proof not in STRONG_CLEANUP_EXIT_PROOFS, f"gate3_weak_or_missing_exit_proof:{rec.exit_proof or rec.status}"), (rec.box_stopped is not True, "gate3_box_not_stopped"), (rec.exit_proof in ("superseded_and_stopped", "superseded_and_container_absent") and not (rec.container_name or rec.container_id), "gate3_superseded_missing_container_identity"), (rec.exit_proof == "sealed_ready_for_rescue" and ((rec.exit_proof_details or {}).get("marker_schema") != _sc.SEALED_READY_MARKER_SCHEMA or not (rec.container_name or rec.container_id)), "gate3_sealed_ready_marker_incomplete"), (not _c.is_finite_number(rec.writer_exited_at, positive=True), "gate1_missing_writer_exited_at"), (_c.is_finite_number(rec.writer_exited_at, positive=True) and now_ts - float(rec.writer_exited_at) < min_sec, "gate1_writer_exit_age_below_7d"), (not rec.host, "gate4_missing_host")) if bad]
        sstr, jshas = rec.scratch or "", {}
        if not sstr:
            blks.append("gate5_missing_scratch_path")
        elif not (vp := validate_cleanup_scratch_path(sstr, allowed_scratch_roots=allowed_scratch_roots, check_local_fs=isinstance(transport, _sc.LocalAndSshTransport) and transport._is_local(rec.host or "")))[0]:
            blks.append(f"gate5_path_rejected:{vp[1]}")
        if rec.host and sstr and not any(b.startswith("gate5_") for b in blks):
            if cids := [x for x in (rec.container_id, rec.container_name) if x]:
                rset = transport.list_running_containers(rec.host)
                if rset is None or _sc._ctr_match(rset, cids):
                    blks.append("gate4_container_check_indeterminate" if rset is None else "gate4_live_container_still_running")
            iu = host_scratch_in_use_checker(rec.host, sstr, rec.run_id) if host_scratch_in_use_checker else (None if (ms := transport.list_container_mount_sources(rec.host)) is None else _path_in_mounts([_c.norm_abs_path_str(s) for mset in ms.values() for s in mset], _c.norm_abs_path_str(sstr)))
            if iu is None or iu:
                blks.append("gate4_occupancy_check_indeterminate" if iu is None else "gate4_scratch_in_use")
            aerrs, jshas = _verify_l0_archive(rec, lake_root, transport, now_ts, min_sec)
            blks.extend(aerrs)
        act, fb, derr = "skipped", 0, None
        if not blks:
            elig += 1
            if eff_exec:
                key = hashlib.sha256(f"{rec.host}:{os.path.normpath(sstr)}".encode()).hexdigest()[:24]
                with nonblocking_file_lock(lroot / f"cleanup_{key}.lock", confined_root=lroot) as got:
                    if not got:
                        blks.append("gate6_cleanup_lock_busy")
                    else:
                        _log("delete_intent", rec.run_id, action_taken="delete_intent")
                        if scratch_deleter is not None:
                            act, fb, derr = scratch_deleter(rec.host or "", sstr, allowed_scratch_roots)
                        elif not (sp := Path(sstr)).exists():
                            act, fb = "already_absent", 0
                        else:
                            fb = sum(f.stat().st_size for f in sp.rglob("*") if _c.is_regular_file(f))
                            shutil.rmtree(sp)
                            act = "deleted"
                        deleted, absent, freed = deleted + int(act == "deleted"), absent + int(act == "already_absent"), freed + (fb if act == "deleted" else 0)
                        _log("delete_outcome", rec.run_id, action_taken=act, freed_bytes=fb, archived_job_shas=jshas, error=derr)
            else:
                act = "dry_run_eligible"
                _log("dry_run_eval", rec.run_id, action_taken=act, eligible_for_cleanup=True)
        else:
            _log("cleanup_skipped", rec.run_id, action_taken="skipped", blocking_reasons=sorted(set(blks)))
        skipped += int(bool(blks))
        cands.append({"run_id": rec.run_id, "action": act, "action_taken": act, "eligible_for_cleanup": not blks, "blocking_reasons": sorted(set(blks)), "freed_bytes": fb})
    deny = _red.ChainRedactionContext(lane=lane, lane_salt=f"cleanup-audit-{lane}-v1", chain_root="cleanup-audit").resolve_deny_list()
    ah, bh = len(_red.RuleStructuredScanner(deny_list=deny).scan_record(audit_recs)), len(_red.IndependentByteEntropyScanner(deny_list=deny).scan_record(audit_recs))
    return {"mode": "execute" if eff_exec else "dry_run", "lane": lane, "execute_cleanup": eff_exec, "dry_run": dry_run, "min_age_days": vdays, "evaluated_count": len(cands), "eligible_count": elig, "deleted_count": deleted, "already_absent_count": absent, "skipped_count": skipped, "total_freed_bytes": freed, "audit_log_recorded": bool(eff_audit and eff_exec and (deleted or absent)), "audit_g2_dual_scan": {"passed": not ah and not bh, "scanner_a_hits": ah, "scanner_b_hits": bh}, "candidates": cands}

def compute_ruler_alert_id(lane: str, task: str, run_id: str, ruler_id: str, reason: str) -> str:
    return "ra-" + hashlib.sha256(f"{lane}:{task}:{run_id}:{ruler_id}:{reason}".encode()).hexdigest()[:16]

def emit_ruler_alert(*, alerts_dir: Path, lane: str, task: str, run_id: str, ruler_id: str, ruler_sha256: str | None, reason: str, summary: str, evidence: D, dry_run: bool = False, confined_root: Path | None = None) -> D:
    aid, adir = compute_ruler_alert_id(lane, task, run_id, ruler_id, reason), Path(alerts_dir)
    _ret = lambda act, wr=False, **kw: {"alert_id": aid, "run_id": run_id, "reason": reason, "written": wr, "action": act, **kw}
    if lane in ("research", "research_dev") or task == "rsi_research":
        return _ret("suppressed_rule0_research_lane")
    if confined_root is not None and _c.paths_overlap(adir, _c.DEFAULT_RESEARCH_LAKE_ROOT):
        return _ret("suppressed_cross_lane_alerts_dir")
    doc = {"schema_version": _sch.RULER_ALERT_SCHEMA_VERSION, "alert_id": aid, "created_at": _c.utc_now(), "lane": lane, "task": task, "run_id": run_id, "ruler_id": ruler_id, "ruler_sha256": ruler_sha256 if isinstance(ruler_sha256, str) and len(ruler_sha256) == 64 else None, "reason": reason, "status": "open", "summary": summary[:400], "evidence": {"t0_promotion_path": evidence.get("t0_promotion_path"), "eval_receipts_paths": list(evidence.get("eval_receipts_paths") or []), "external_lb_anchors": list(evidence.get("external_lb_anchors") or []), "candidate_artifacts_root": evidence.get("candidate_artifacts_root")}}
    if errs := _sch.validate_ruler_alert(doc):
        raise ValueError(f"ruler_alert_schema_validation_failed: {errs}")
    if _c.is_regular_file(ap := adir / f"{aid}.json"):
        est = str((_c.read_regular_json(ap) or {}).get("status") or "").strip()
        return _ret("preserved_non_open_status" if est and est != "open" else "already_open_idempotent", existing_status=est or "open")
    if dry_run:
        return _ret("would_emit_alert")
    _c.ensure_private_dir(adir, confined_root=confined_root)
    _c.atomic_write_json(ap, doc, mode=0o600, confined_root=adir)
    return _ret("emitted", True)

def evaluate_and_emit_ruler_alerts_for_run(run_id: str, *, housekeeper_lane: str, state_root: Path, u_local_dir: Path, alerts_dir: Path, confined_root: Path | None = None, dry_run: bool = False) -> list[D]:
    if (jdoc := _c.read_regular_json(Path(state_root) / run_id / "JUDGE.json")) is None:
        return []
    task = str(jdoc.get("task") or "").strip()
    alane, atask = (("research", str((jdoc.get("research") or {}).get("slug") or "rsi_research")) if (housekeeper_lane == "research_dev" or task == "rsi_research") else ("kaggle", str((jdoc.get("kaggle") or {}).get("competition") or "kaggle")) if task == "kaggle" else ("darvin", str(_c.extract_darvin_judge_config(jdoc).get("slug") or "darvin")) if task == "darvin" else (task or housekeeper_lane, task or "unknown"))
    gen = _prl.resolve_u_local_generation(Path(u_local_dir), allow_legacy_flat=True)
    t0p = (Path(gen["payload_dir"]) if gen["ok"] and gen["payload_dir"] else Path(u_local_dir)) / "T0_PROMOTION.json"
    if (t0 := _c.read_regular_json(t0p)) is None:
        return []
    rid = str(t0.get("semantic_ruler_id") or "unknown")
    rsha = rid.split("-")[-1] if "-" in rid and len(rid.split("-")[-1]) == 64 else None
    ev = {"t0_promotion_path": str(t0p), "eval_receipts_paths": [], "external_lb_anchors": [], "candidate_artifacts_root": None}
    return [emit_ruler_alert(alerts_dir=alerts_dir, lane=alane, task=atask, run_id=run_id, ruler_id=rid, ruler_sha256=rsha, reason=rsn, summary=sm, evidence=ev, dry_run=dry_run, confined_root=confined_root) for cond, rsn, sm in ((t0.get("local_vs_lb_divergence") is True, "local_vs_lb_divergence", f"Run {run_id} local vs public LB divergence."), (t0.get("action") == "blocked_unverified", "unverified_receipt_blocked", f"Run {run_id} blocked unverified ({t0.get('reason')}).")) if cond]

def discover_authorized_v2_launch_attempt(*, run_id: str, run_path: Path, state_dir: Path, run_doc: D, judge_doc: D, lane: str) -> D:
    from .u_local import _extract_judge_target_slug
    mroot = Path(run_path).parent / f"{Path(run_path).name}.meta"
    if not _c.is_regular_dir(mroot):
        return {"kind": "legacy"}
    task, jslug, wexit, saw, auth, rej, saw_legacy = str(judge_doc.get("task") or ""), _extract_judge_target_slug(judge_doc), run_doc.get("writer_exited_at"), False, [], [], False
    for sub in sorted(mroot.iterdir(), key=lambda p: p.name):
        if not _c.is_regular_dir(sub) or sub.name.startswith(".") or not (lcp := sub / "u_local_launch.json").exists():
            continue
        saw = True
        if (lcd := _c.read_regular_json(lcp)) is None or not (lv := _c.validate_launch_context(lcd, expected_run_id=run_id, expected_lane=lane, expected_task=task, expected_run_dir=run_path, require_authorized_status=True))[0] or lv[2] is None or lcd.get("attempt_id") != sub.name or (jslug and str(lcd.get("target_slug") or "").strip().lower() not in ("", jslug)):
            rej.append("launch_context_invalid" if lcd is None else str(lv[1] or "launch_context_mismatch"))
            continue
        if (efd := _c.read_regular_json(sub / "u_local_exit.json")) is None:
            rej.append("missing_exit_fact" if not (sub / "u_local_exit.json").exists() else "invalid_exit_fact")
            continue
        if _c.parse_exit_fact_protocol(efd) == "legacy":
            saw_legacy = True
            rej.append("exit_fact_legacy_protocol")
            continue
        if not (ev := _c.validate_exit_fact(efd, expected_run_id=run_id, expected_attempt_id=sub.name, expected_launch_cfg_digest=lv[2], expected_run_dir=run_path, expected_writer_exited_at=wexit, allowed_protocols=frozenset({"shared_v2"})))[0]:
            rej.append(str(ev[1] or "exit_fact_invalid"))
            continue
        auth.append({"attempt_id": sub.name, "meta_dir": sub, "launch_context": lcd, "launch_cfg_digest": lv[2], "exit_fact": efd})
    if not saw:
        return {"kind": "legacy"}
    if len(auth) > 1:
        return {"kind": "v2_ambiguous", "candidate_count": len(auth), "reasons": ["multiple_authorized_v2_attempts"]}
    if not auth:
        return {"kind": "v2_legacy_cli" if saw_legacy else "v2_unauthorized", "reasons": rej or ["no_authorized_v2_attempt"]}
    ch, cand = auth[0], auth[0]["meta_dir"] / "u-local-candidate"
    if not ch["launch_context"].get("auto_u_local"):
        return {"kind": "v2_auto_disabled", "attempt_id": ch["attempt_id"]}
    if not os.access(ch["meta_dir"], os.W_OK) or (cand.exists() and not os.access(cand, os.W_OK)):
        return {"kind": "v2_candidate_not_writable", "attempt_id": ch["attempt_id"]}
    return {"kind": "v2_ready", "attempt_id": ch["attempt_id"], "meta_dir": ch["meta_dir"], "meta_root": mroot, "gen_lock_path": mroot / ".u-local.gen.lock", "candidate_dir": cand, "launch_context": ch["launch_context"], "launch_cfg_digest": ch["launch_cfg_digest"], "exit_fact": ch["exit_fact"], "generation_protocol": "shared_v2"}

def run_housekeeper_tick(*, lane: str = "live", state_root: Path = _c.DEFAULT_STATE_ROOT, live_lake_root: Path = _c.DEFAULT_LIVE_LAKE_ROOT, research_lake_root: Path = _c.DEFAULT_RESEARCH_LAKE_ROOT, transport: _sc.WorkerTransport | None = None, worker_hosts: tuple[str, ...] = DEFAULT_WORKER_HOSTS, extra_protected_run_ids: set[str] | frozenset[str] = frozenset(), bwlimit_kbps: int = 50000, tech_memory_mode: str = "deterministic", llm_endpoint: str | None = None, llm_model: str | None = None, llm_timeout_sec: float = 180.0, run_u_local_enabled: bool = True, dry_run: bool = False, execute_cleanup: bool = False, cleanup_min_age_days: float = HARD_MIN_CLEANUP_AGE_DAYS, allowed_scratch_roots: tuple[Path, ...] = _sc.DEFAULT_ALLOWED_SCRATCH_ROOTS, now_epoch: float | None = None, lock_path: Path | None = None, cleanup_lock_root: Path | None = None, status_path: Path | None = None, audit_log_path: Path | None = None, u_local_root: Path | None = None, process_inspector: Callable[[], list[str]] | None = None, host_scratch_in_use_checker: Callable[[str, str, str], bool | None] | None = None, scratch_deleter: Callable[[str, str, tuple[Path, ...]], tuple[str, int, str | None]] | None = None) -> D:
    from . import u_local as _ul
    _c.validate_lane(lane)
    validate_cleanup_min_age_days(cleanup_min_age_days)
    lake_root = Path(research_lake_root) if lane == "research_dev" else Path(live_lake_root)
    tx = transport or _sc.LocalAndSshTransport(bwlimit_kbps=bwlimit_kbps, allowed_scratch_roots=allowed_scratch_roots)
    eff_lock = Path(lock_path) if lock_path else ((Path(status_path).parent / f".auto_housekeeper_{lane}.lock") if (dry_run and status_path) else (lake_root / ".locks" / f"auto_housekeeper_{lane}.lock"))
    with nonblocking_file_lock(eff_lock, confined_root=eff_lock.parent if lock_path or (dry_run and status_path) else lake_root) as acq:
        if not acq:
            return {"schema": HOUSEKEEPER_STATUS_SCHEMA_VERSION, "status": "skipped_locked", "reason": "previous_housekeeper_tick_running", "lane": lane, "lock_acquired": False}
        started, errors = time.time(), []
        prot_info = discover_active_protected_run_ids(state_root=state_root, transport=tx, worker_hosts=worker_hosts, lane_filter=lane, extra_protected_run_ids=extra_protected_run_ids, process_inspector=process_inspector)
        prot_ids = prot_info["protected_run_ids"]
        rescue = _sc.run_sidecar_archive(state_root=state_root, live_lake_root=live_lake_root, research_lake_root=research_lake_root, transport=tx, protected_run_ids=prot_ids, lane_filter=lane, dry_run=dry_run, write_manifest=not dry_run)
        errors.extend({"stage": "rescue", "run_id": e.get("run_id"), "reason": str(e.get("error") or "rescue_error")} for e in (rescue.get("errors") or []))
        ul_proc, ul_plan, alerts_sum, sroot, ul_reproj, al_emit, al_skip, al_r0 = [], [], [], Path(state_root), 0, 0, 0, 0
        def _emit_alerts(rid: str, pub_dir: Path) -> None:
            nonlocal al_emit, al_skip, al_r0
            for a in evaluate_and_emit_ruler_alerts_for_run(rid, housekeeper_lane=lane, state_root=sroot, u_local_dir=pub_dir, alerts_dir=lake_root / "ruler_alerts", confined_root=lake_root, dry_run=dry_run):
                alerts_sum.append(a)
                al_emit, al_skip, al_r0 = al_emit + int(a["action"] == "emitted"), al_skip + int(a["action"] in ("already_open_idempotent", "preserved_non_open_status")), al_r0 + int(a["action"].startswith("suppressed_"))
        for sdir in (sorted(sroot.iterdir(), key=lambda p: p.name) if (run_u_local_enabled and sroot.is_dir()) else ()):
            if not _c.is_regular_dir(sdir) or (rid := sdir.name) in prot_ids or (rdoc := _c.read_regular_json(sdir / "RUN.json")) is None or (jdoc := _c.read_regular_json(sdir / "JUDGE.json")) is None or _c.infer_lane(rid, jdoc, rdoc) != lane or not _c.verify_run_sealed_exit(sdir, rdoc, jdoc)[0]:
                continue
            rpath = Path(rdoc["run_path"])
            if (disc := discover_authorized_v2_launch_attempt(run_id=rid, run_path=rpath, state_dir=sdir, run_doc=rdoc, judge_doc=jdoc, lane=lane))["kind"] != "v2_ready":
                continue
            pub_dir = rpath / "u-local"
            with _prl.readonly_shared_lock(_c.publish_lock_path(pub_dir)):
                if _prl.publish_state_block_reason(_prl.read_publish_state(pub_dir), check_tree_revoked=True, check_pending_cancelled=True) is not None:
                    continue
            lc, dor = disc["launch_context"], (_ul.discover_protected_darvin_online_receipt(rid, state_root=sroot) if str(jdoc.get("task") or "") == "darvin" else None)
            ext_fp, cur_gen, is_late = _ul.compute_external_receipt_fingerprint(rid, state_root=sroot, darvin_online_receipt_path=dor), _prl.resolve_u_local_generation(pub_dir, allow_legacy_flat=False), False
            if cur_gen["ok"] and cur_gen["payload_dir"] is not None:
                cert = _ul.verify_u_local_candidate_certification(Path(cur_gen["payload_dir"]), run_id=rid, state_root=sroot, expected_lane=lane, expected_task=str(jdoc.get("task") or ""), expected_mode=str(lc.get("tech_memory_mode") or "agent"), launch_context=lc, exit_fact=disc["exit_fact"], expected_external_receipt_digest=ext_fp["digest"], require_v2=True, require_exit_fact=True, check_tree_revoked=True, check_pending_cancelled=True)
                if cert["ok"]:
                    _emit_alerts(rid, pub_dir)
                    continue
                is_late = cert["errors"] == ["settlement_receipt_digest_mismatch"]
            if not os.access(rpath, os.W_OK):
                ul_proc.append({"run_id": rid, "attempt_id": disc["attempt_id"], "status": "blocked:run_dir_not_writable"})
            elif dry_run:
                ul_plan.append({"run_id": rid, "attempt_id": disc["attempt_id"], "action": "would_republish_late_receipt" if is_late else "would_recover_v2_publish"})
            else:
                try:
                    hook_p = disc["meta_dir"] / "post_run_hook.py"
                    if _c.is_regular_file(hook_p) and os.access(hook_p, os.X_OK):
                        cp = subprocess.run([str(hook_p)], capture_output=True, text=True, timeout=240, check=False)
                        hdoc = _c.strict_json_loads(cp.stdout.strip().splitlines()[-1]) if cp.stdout.strip() else {}
                        busy = bool(isinstance(hdoc, dict) and (hdoc.get("lock_busy") is True or hdoc.get("status") == "skipped_in_progress"))
                        reproj = bool(not busy and is_late and (ng := _prl.resolve_u_local_generation(pub_dir, allow_legacy_flat=False).get("generation_id")) and ng != cur_gen.get("generation_id"))
                        ul_reproj += int(reproj)
                        ul_proc.append({"run_id": rid, "attempt_id": disc["attempt_id"], "status": "skipped_in_progress" if busy else ("ok" if cp.returncode == 0 else "failed"), "lock_busy": busy, "reprojected": reproj, "delegated_hook": True})
                        if not busy and cp.returncode == 0:
                            _emit_alerts(rid, pub_dir)
                    else:
                        cdoc = _ul.ensure_shared_u_local_candidate(run_id=rid, candidate_dir=disc["candidate_dir"], gen_lock_path=disc["gen_lock_path"], state_root=sroot, launch_context=lc, exit_fact=disc["exit_fact"], non_blocking=True, darvin_online_receipt_path=dor, publish_run_dir=rpath, publish_handoff_dir=disc["meta_dir"], reproject_from_dir=pub_dir if cur_gen["ok"] else None)
                        reproj = bool(cdoc.get("reprojected") or cdoc.get("reprojected_from_existing_generation"))
                        ul_reproj += int(reproj)
                        ul_proc.append({"run_id": rid, "attempt_id": disc["attempt_id"], "status": cdoc.get("status"), "lock_busy": bool(cdoc.get("lock_busy")), "reused_candidate": bool(cdoc.get("reused_candidate")), "reprojected": reproj})
                        if cdoc.get("status") in ("ok", "degraded") and (cdoc.get("publish_result") or {}).get("ok"):
                            _emit_alerts(rid, pub_dir)
                except Exception as exc:
                    errors.append({"stage": "u_local", "run_id": rid, "reason": type(exc).__name__})
        cleanup = evaluate_and_run_7day_cleanup(discovered_runs=_sc.discover_runs(state_root, transport=tx, protected_run_ids=prot_ids, lane_filter=lane, live_lake_root=live_lake_root, research_lake_root=research_lake_root), lane=lane, lake_root=lake_root, transport=tx, protected_run_ids=prot_ids, allowed_scratch_roots=allowed_scratch_roots, min_age_days=cleanup_min_age_days, execute_cleanup=execute_cleanup, dry_run=dry_run, now_epoch=now_epoch, audit_log_path=audit_log_path, cleanup_lock_root=cleanup_lock_root, host_scratch_in_use_checker=host_scratch_in_use_checker, scratch_deleter=scratch_deleter)
        sdoc: D = {"schema": HOUSEKEEPER_STATUS_SCHEMA_VERSION, "completed_at_utc": _c.utc_now(), "duration_sec": round(time.time() - started, 3), "status": "ok" if not errors else "completed_with_errors", "lane": lane, "dry_run": dry_run, "execute_cleanup": bool(execute_cleanup and not dry_run), "lock_acquired": True, "protected_active_count": len(prot_ids), "protected_run_ids": sorted(prot_ids), "protection_reasons": prot_info["protection_reasons"], "probed_worker_hosts": prot_info["probed_worker_hosts"], "unreachable_worker_hosts": prot_info["unreachable_worker_hosts"], "rescue_totals": rescue["totals"], "newly_rescued_jobs": len(rescue["jobs"]), "u_local_processed_count": len(ul_proc), "u_local_processed": ul_proc, "u_local_reprojected_count": ul_reproj, "u_local_planned_count": len(ul_plan), "u_local_planned": ul_plan, "ruler_alerts_emitted_count": al_emit, "ruler_alerts_skipped_existing_count": al_skip, "ruler_alerts_suppressed_rule0_count": al_r0, "ruler_alerts": alerts_sum, "cleanup_summary": cleanup, "error_count": len(errors), "errors": errors}
        deny = _red.ChainRedactionContext(lane=lane, lane_salt=f"housekeeper-status-{lane}-v1", chain_root="housekeeper-status").resolve_deny_list()
        if _red.RuleStructuredScanner(deny_list=deny).scan_record(sdoc) or _red.IndependentByteEntropyScanner(deny_list=deny).scan_record(sdoc):
            raise ValueError("housekeeper_status_g2_dual_scan_failed")
        sdoc["g2_dual_scan"] = {"scanner_a_hits": 0, "scanner_b_hits": 0, "passed": True}
        if status_path is not None:
            _c.atomic_write_json(Path(status_path), sdoc, mode=0o600, confined_root=Path(status_path).parent)
        elif not dry_run:
            _c.atomic_write_json(lake_root / "HOUSEKEEPER_STATUS.json", sdoc, mode=0o600, confined_root=lake_root)
        return sdoc
