"""Consolidated U-Local state/revocation, tree handoff, version-bound post-run hook, and memory-v2."""

from __future__ import annotations

import contextlib, fcntl, hashlib, importlib, json, os, re, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from board.config import as_dict, finite_float
from board.launcher.store import _atomic_write_json, _file_fingerprint, _hash_file_bytes, _input_fingerprint, _read_json_safe, _safe_resolve_under

U_LOCAL_CURRENT_SCHEMA, PUBLISH_STATE_SCHEMA = "u-local-current-v1", "post-run-publish-state-v1"
CURRENT_POINTER_FILENAME, GENERATIONS_DIRNAME = "CURRENT.json", "generations"
U_LOCAL_LAUNCH_CONTEXT_SCHEMA = "u-local-launch-context-v1"
MEMORY_DELIVERY_MODES, _MEMORY_PARTS = ("manual", "best_selected"), ("delivery", "brief", "tree", "materials", "skills")
_MEMORY_V2_KEYS = frozenset({"memory_sources", "memory_delivery_mode", "context_auto_compact", "context_reset_interval_min", "context_reset_context_tokens", "post_run_save_assets"})
LAUNCH_CFG_DIGEST_KEYS = ("schema", "run_id", "attempt_id", "lane", "line", "task", "target_id", "target_slug", "tech_memory_mode", "explicit_prior_mode", "prior_u_local_dirs", "prior_sources", "frozen_tree_path", "frozen_tree_sha256", "frozen_memory_manifest_path", "frozen_memory_manifest_sha256", "auto_u_local", "save_assets", "update_tree_if_uncontested", "tree_writeback_reserved")
_LAUNCH_CFG_BOOL_KEYS = frozenset({"explicit_prior_mode", "auto_u_local", "save_assets", "update_tree_if_uncontested", "tree_writeback_reserved"})
_RULES_WRITE_BAN = ("no platform submissions", "never submit to kaggle", "do not submit", "do not attempt platform writes", "auto-submission is disabled", "禁止线上提交", "禁止平台提交", "禁用平台提交")
_SAFE_MOUNT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EMPTY_PS = {"revoked": False, "tree_revoked": False, "assets_revoked": False, "pending_cancelled": False, "invalid": False}
_INVALID_PS = {k: True for k in _EMPTY_PS}

is_valid_u_local_artifact_rel_parts = lambda rel_parts, filename: not ("work" in rel_parts or any(part.startswith(".") for part in rel_parts)) and ((len(rel_parts) == 3 and rel_parts[1] == "u-local" and rel_parts[2] == filename) or (len(rel_parts) == 5 and rel_parts[1] == "u-local" and rel_parts[2] == GENERATIONS_DIRNAME and bool(rel_parts[3]) and not any(c in rel_parts[3] for c in (":", "/", "\\")) and rel_parts[4] == filename))
u_local_part_revoked = lambda pub_state, part: bool(isinstance(pub_state, dict) and (pub_state.get("invalid") is True or pub_state.get("revoked") is True or (part == "tree" and pub_state.get("tree_revoked") is True) or (part in ("delivery", "assets") and pub_state.get("assets_revoked") is True)))
normalize_trusted_direction = lambda raw: 1 if raw in (1, "1", "max", "maximize", "higher_is_better") else (-1 if raw in (-1, "-1", "min", "minimize", "lower_is_better") else None)
_norm_opt_path = lambda raw: os.path.normpath(os.path.abspath(txt)) if (txt := str(raw).strip() if raw is not None else "") else None

def _sha256_regular_file(path: Optional[str]) -> Optional[str]:
    if path and (p := Path(path)).is_file() and not p.is_symlink():
        with contextlib.suppress(OSError):
            return _hash_file_bytes(p)
    return None

def extract_kaggle_ruler_spec(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    d, ev = as_dict(doc), as_dict((doc or {}).get("eval") or (doc or {}).get("evaluator") or (doc or {}).get("judge"))
    return {"metric": str(d.get("metric") or ev.get("metric") or "").strip() or None, "direction": normalize_trusted_direction(d.get("direction") if d.get("direction") is not None else ev.get("direction")), "ruler_id": str(d.get("ruler_id") or ev.get("ruler_id") or "").strip() or None, "split_sha256": str(d.get("split_sha256") or ev.get("split_sha256") or "").strip() or None}

def compute_launch_cfg_digest(doc: Dict[str, Any]) -> str:
    if not isinstance(doc, dict):
        raise ValueError("launch_context_not_dict")
    subset: Dict[str, Any] = {}
    for k in LAUNCH_CFG_DIGEST_KEYS:
        if k not in doc:
            raise ValueError(f"launch_context_missing_key:{k}")
        v = doc[k]
        if (k in _LAUNCH_CFG_BOOL_KEYS and not isinstance(v, bool)) or (k == "prior_u_local_dirs" and (not isinstance(v, list) or not all(isinstance(x, str) for x in v))) or (k == "prior_sources" and v is not None and not isinstance(v, list)):
            raise ValueError(f"launch_context_invalid:{k}")
        subset[k] = v
    return hashlib.sha256(json.dumps(subset, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

def sanitize_public_memory_sources(sources: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{**{k: v for k, v in s.items() if not str(k).startswith("_")}, "part_details": {"delivery": {k: v for k, v in as_dict(pd.get("delivery")).items() if k not in ("receipt_path", "baseline_manifest")}, "brief": {k: v for k, v in as_dict(pd.get("brief")).items() if k != "path"}, "tree": {k: v for k, v in as_dict(pd.get("tree")).items() if k not in ("path", "validation_spec")}, "materials": {k: v for k, v in as_dict(pd.get("materials")).items() if k != "base_materials"}, "skills": dict(as_dict(pd.get("skills")))}} for s in (sources or ()) if isinstance(s, dict) and (pd := as_dict(s.get("part_details"))) is not None]

def extract_frozen_memory_context_locks(lp: Dict[str, Any], orig_profile: Optional[Dict[str, Any]], resume_target: Dict[str, Any]) -> Dict[str, Any]:
    post, orig_pr = as_dict(lp.get("post_run")), as_dict((orig_profile or {}).get("post_run"))
    locks: Dict[str, Any] = {"post_run_save_assets": bool(post["save_assets"] if "save_assets" in post else orig_pr["save_assets"])} if ("save_assets" in post or "save_assets" in orig_pr) else {}
    ctx = lp.get("context") if isinstance(lp.get("context"), dict) else ((orig_profile or {}).get("context") if isinstance((orig_profile or {}).get("context"), dict) else None)
    mem = lp.get("memory") if isinstance(lp.get("memory"), dict) else ((orig_profile or {}).get("memory") if isinstance((orig_profile or {}).get("memory"), dict) else None)
    resume_target["has_frozen_memory_context_v2"] = bool(ctx is not None or mem is not None or "save_assets" in post or "save_assets" in orig_pr)
    if not resume_target["has_frozen_memory_context_v2"]:
        return locks
    resume_target.update({"frozen_context": dict(ctx) if isinstance(ctx, dict) else None, "frozen_memory": dict(mem) if isinstance(mem, dict) else None, **({"frozen_memory_bindings": list(orig_profile["memory_bindings"])} if isinstance(orig_profile, dict) and isinstance(orig_profile.get("memory_bindings"), list) else {}), **({"frozen_memory_tree_path": orig_profile["memory_tree_path"]} if isinstance(orig_profile, dict) and isinstance(orig_profile.get("memory_tree_path"), str) and orig_profile["memory_tree_path"] else {})})
    if isinstance(ctx, dict):
        locks.update({"context_auto_compact": bool(ctx.get("auto_compact", True)), **({"context_reset_interval_min": max(0, int(ctx["reset_interval_sec"]) // 60)} if isinstance(ctx.get("reset_interval_sec"), int) else {}), **({"context_reset_context_tokens": max(0, int(ctx["reset_context_tokens"]))} if isinstance(ctx.get("reset_context_tokens"), int) else {})})
    if isinstance(mem, dict):
        locks.update({**({"memory_sources": list(mem["sources"])} if isinstance(mem.get("sources"), list) else {}), **({"memory_delivery_mode": mem["delivery_mode"]} if isinstance(mem.get("delivery_mode"), str) else {})})
    return locks

def u_local_root_for_artifact(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    return p if p.name == "u-local" else (p.parent if p.parent.name == "u-local" else (p.parent.parent.parent if (p.parent.parent.name == GENERATIONS_DIRNAME and p.parent.parent.parent.name == "u-local") else None))

@contextlib.contextmanager
def _shared_lock(lock_path: Path, already_held: bool = False):
    fd = None
    if not already_held and not lock_path.is_symlink() and lock_path.is_file():
        with contextlib.suppress(OSError):
            fd = os.open(str(lock_path), os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_SH)
    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

def resolve_u_local_dir_state(u_local_dir: Path, *, lock_already_held: bool = False) -> Dict[str, Any]:
    udir = Path(u_local_dir)
    _res = lambda ok, lay, pay=None, gid=None, ptr=None, ps=None, err=None: {"ok": ok, "exists": ok or lay != "missing", "layout": lay, "root_dir": udir, "payload_dir": pay, "generation_id": gid, "current_pointer": ptr, "publish_state": (ps if ps is not None else dict(_EMPTY_PS)), "revoked": bool((ps or {}).get("revoked")), "error_code": err}
    if udir.is_symlink() or not udir.is_dir():
        return _res(False, "missing", err="u_local_dir_missing")
    try:
        with _shared_lock(udir.parent / f".{udir.name}.publish.lock", already_held=lock_already_held):
            ps_p, ptr = udir / "PUBLISH_STATE.json", udir / CURRENT_POINTER_FILENAME
            ps = dict(_EMPTY_PS) if not (ps_p.exists() or ps_p.is_symlink()) else (dict(_INVALID_PS) if (ps_p.is_symlink() or not ps_p.is_file() or not isinstance(pdoc := _read_json_safe(ps_p), dict) or pdoc.get("schema") != PUBLISH_STATE_SCHEMA) else ({k: bool(pdoc.get(k) is True) for k in ("revoked", "tree_revoked", "assets_revoked", "pending_cancelled")} | {"invalid": False}))
            if not (ptr.exists() or ptr.is_symlink()):
                return _res(True, "legacy_flat", pay=udir, ps=ps)
            doc = _read_json_safe(ptr) if (ptr.is_file() and not ptr.is_symlink()) else None
            gid = doc.get("generation_id") if isinstance(doc, dict) else None
            if not isinstance(doc, dict) or doc.get("schema") != U_LOCAL_CURRENT_SCHEMA or not isinstance(gid, str) or not gid or gid.startswith(".") or any(c in gid for c in (":", "/", "\\", "..")) or doc.get("generation_rel") != f"{GENERATIONS_DIRNAME}/{gid}":
                return _res(False, "generations_v1", ptr=ptr, ps=ps, err="invalid_current_pointer")
            gens, pay = udir / GENERATIONS_DIRNAME, udir / GENERATIONS_DIRNAME / gid
            if gens.is_symlink() or not gens.is_dir() or pay.is_symlink() or not pay.is_dir():
                return _res(False, "generations_v1", ptr=ptr, ps=ps, err="missing_generation_dir")
            if pay.resolve(strict=True) != (udir.resolve(strict=True) / GENERATIONS_DIRNAME / gid):
                return _res(False, "generations_v1", ptr=ptr, ps=ps, err="generation_path_escaped")
            return _res(True, "generations_v1", pay=pay, gid=gid, ptr=ptr, ps=ps)
    except OSError:
        return _res(False, "error", ps=dict(_INVALID_PS), err="io_error")

def contract_forbids_platform_submission(contract_or_path: Any, rules_path: Optional[Path] = None) -> Optional[str]:
    doc = _read_json_safe(Path(contract_or_path)) if isinstance(contract_or_path, (str, Path)) else (contract_or_path if isinstance(contract_or_path, dict) else None)
    if isinstance(doc, dict) and (doc.get("platform_submissions_disabled") is True or as_dict(doc.get("submission")).get("disabled") is True):
        return str(doc.get("platform_submissions_disabled_reason") or "契约禁止平台提交")
    parts = [*(str(x) for x in (doc.get("rules") or ()) if x), str(doc.get("notes") or ""), str(doc.get("description") or "")] if isinstance(doc, dict) else []
    if rules_path and Path(rules_path).is_file():
        with contextlib.suppress(OSError):
            parts.append(Path(rules_path).read_text(encoding="utf-8", errors="ignore"))
    low = " ".join(parts).lower()
    return next((f"契约规则命中禁投条款: {pat}" for pat in _RULES_WRITE_BAN if pat in low), None)

def verify_published_tree_next_candidate(fp: Optional[Path] = None, *, tree_path: Optional[Path] = None, output_root: Path, gen2_state_dir: Optional[Path] = None, competition: str = "", line: str = "kaggle", expected_target_id: Optional[str] = None, expected_ruler: Optional[Dict[str, Any]] = None, expected_metric: Optional[str] = None, agent_only: bool = False) -> Optional[Dict[str, Any]]:
    _ = (gen2_state_dir, competition, expected_metric, agent_only)
    if not (cand_p := fp or tree_path) or (rp := _safe_resolve_under(cand_p, [output_root], expect="file")) is None:
        return None
    with contextlib.suppress(ValueError, OSError):
        rel, st, udir = rp.relative_to(output_root.resolve()).parts, rp.stat(), u_local_root_for_artifact(rp)
        if not udir or not is_valid_u_local_artifact_rel_parts(rel, "TREE_NEXT.md"):
            return None
        ust = resolve_u_local_dir_state(udir)
        pstate = as_dict(ust.get("publish_state"))
        if not ust["ok"] or ust["revoked"] or u_local_part_revoked(pstate, "tree") or ((pl := str(pstate.get("line") or "").strip().lower()) and pl != line.lower()) or (expected_target_id and (pt := str(pstate.get("target_id") or "").strip()) and pt != expected_target_id) or (ust["payload_dir"] is not None and rp != (Path(ust["payload_dir"]) / "TREE_NEXT.md").resolve()):
            return None
        promo = _read_json_safe(rp.parent / "T0_PROMOTION.json")
        if expected_ruler and (sr := extract_kaggle_ruler_spec(promo)) and any(sr.get(k) is not None and expected_ruler.get(k) is not None and sr[k] != expected_ruler[k] for k in ("metric", "direction", "ruler_id", "split_sha256")):
            return None
        return {"id": f"u-tree:{hashlib.sha1(str(rp).encode()).hexdigest()[:10]}", "run_id": rel[0], "path": str(rp), "u_local_dir": str(udir), "size_bytes": st.st_size, "updated_at": st.st_mtime, "source_label": f"{rel[0]}/u-local/TREE_NEXT.md", "publish_state": pstate or None, "agent_tree_verified": True, "t0_promotion_action": promo.get("action") if isinstance(promo, dict) else None}
    return None

def discover_published_trees(*, competition: str = "", output_root: Path, gen2_state_dir: Optional[Path] = None, gen2_runs: Sequence[Dict[str, Any]] = (), line: str = "kaggle", expected_contract_doc: Optional[Dict[str, Any]] = None, expected_metric: Optional[str] = None, expected_target_id: Optional[str] = None, agent_only: bool = False) -> List[Dict[str, Any]]:
    _ = gen2_runs
    if not output_root or not output_root.is_dir():
        return []
    exp_r, out = extract_kaggle_ruler_spec(expected_contract_doc) if expected_contract_doc else None, []
    for child in sorted(output_root.iterdir(), key=lambda p: p.name, reverse=True):
        if not child.is_dir() or child.is_symlink() or child.name.endswith(".meta") or not (ust := resolve_u_local_dir_state(child / "u-local"))["ok"] or ust["payload_dir"] is None or not (tp := Path(ust["payload_dir"]) / "TREE_NEXT.md").is_file():
            continue
        mf = _read_json_safe(child / "RUN_MANIFEST.json") or _read_json_safe(child / "BOARD_SUMMARY.json") or {}
        if competition and (cm := str(mf.get("competition") or "").strip().lower()) and cm != competition.lower():
            continue
        if cand := verify_published_tree_next_candidate(tp, output_root=output_root, gen2_state_dir=gen2_state_dir, competition=competition, line=line, expected_target_id=expected_target_id, expected_ruler=exp_r, expected_metric=expected_metric, agent_only=agent_only):
            out.append(cand)
    return sorted(out, key=lambda x: (-float(x.get("updated_at") or 0.0), str(x.get("run_id") or "")))

def resolve_kaggle_tree_for_preflight(*, start_mode: str, tree_enabled: bool, tree_enabled_explicit: bool, competition: str, contract_doc: Optional[Dict[str, Any]], resume_target: Optional[Dict[str, Any]], target_tree_path: Optional[str], kaggle_output_root: Path, kaggle_memory_dir: Path, gen2_state_dir: Optional[Path] = None, gen2_runs: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    _ = (tree_enabled_explicit, competition, contract_doc, kaggle_output_root, kaggle_memory_dir, gen2_state_dir, gen2_runs)
    tp, kind = (None, "disabled") if not tree_enabled else ((str(resume_target["original_tree_path"]), "resume_original") if (start_mode == "resume" and isinstance(resume_target, dict) and resume_target.get("original_tree_path")) else ((str(target_tree_path), "static") if (target_tree_path and Path(str(target_tree_path)).is_file()) else (None, "none")))
    return {"tree_path": tp, "path": Path(tp) if tp else None, "tree_source_kind": kind, "tree_source_check": None, "error": None, "warnings": []}

def populate_resume_original_tree_path(*, resume_target: Dict[str, Any], orig_profile: Optional[Dict[str, Any]] = None, lp: Optional[Dict[str, Any]] = None, judge_json: Optional[Dict[str, Any]] = None, locks: Optional[Dict[str, Any]] = None, line: str = "kaggle", kaggle_memory_dir: Optional[Path] = None) -> None:
    _ = (judge_json, locks, line, kaggle_memory_dir)
    if tp := next((t.strip() for src in (orig_profile, lp) if isinstance(src, dict) and isinstance(t := (src.get("memory_tree_path") or as_dict(src.get("startpoint")).get("tree_path")), str) and t.strip()), None):
        resume_target["original_tree_path"] = tp

def ensure_gen_lock_file(meta_root: Path) -> Path:
    meta_root.mkdir(parents=True, exist_ok=True)
    if not (lp := meta_root / ".u-local.gen.lock").exists():
        os.close(os.open(str(lp), os.O_CREAT | os.O_WRONLY, 0o600))
    return lp

def compute_trajectory_ops_version_binding(tops_dir: Optional[Path]) -> Optional[Dict[str, str]]:
    if not tops_dir or (pkg := Path(tops_dir) / "trajectory_ops").is_symlink() or not pkg.is_dir() or not (pkg / "cli.py").is_file() or (pkg / "cli.py").is_symlink():
        return None
    all_py = sorted(pkg.glob("*.py"))
    if any(p.is_symlink() for p in all_py):
        return None
    h = hashlib.sha256()
    with contextlib.suppress(OSError):
        for p in all_py:
            if p.is_file():
                h.update(f"{p.name}\0".encode("utf-8") + p.read_bytes() + b"\0")
        dig = h.hexdigest()
        return {"u_local_contract_version": "v2", "package_sha256": dig, "pkg_sha256": dig, "trajectory_ops_dir": str(Path(tops_dir).resolve())}
    return None

def build_u_local_launch_context(cfg: Dict[str, Any], *, launch_status: str = "pending_start") -> Dict[str, Any]:
    line = str(cfg.get("line") or "kaggle").strip().lower()
    task = str(cfg.get("task") or ("darvin" if line == "darvin" else ("rsi_research" if line == "research" else "kaggle"))).strip().lower()
    rdir_n, mdir_n = os.path.normpath(os.path.abspath(str(cfg["run_dir"]))), os.path.normpath(os.path.abspath(str(cfg["meta_dir"])))
    mroot_n = os.path.normpath(os.path.abspath(str(Path(rdir_n).parent / f"{Path(rdir_n).name}.meta")))
    priors = list(dict.fromkeys(np for p in (cfg.get("prior_u_local_dirs") or ()) if (np := _norm_opt_path(p)) is not None)) if isinstance(cfg.get("prior_u_local_dirs"), list) else []
    rps = cfg.get("prior_sources")
    psrcs = [{"source_id": str(it.get("source_id") or "").strip(), "parts": [str(pt) for pt in (it.get("parts") or ()) if str(pt).strip()], "u_local_dir": _norm_opt_path(it.get("u_local_dir"))} for it in rps if isinstance(it, dict)] if isinstance(rps, list) else None
    ft_n, fm_n = _norm_opt_path(cfg.get("frozen_tree_path") if "frozen_tree_path" in cfg else cfg.get("tree_path")), _norm_opt_path(cfg.get("frozen_memory_manifest_path"))
    doc: Dict[str, Any] = {"schema": U_LOCAL_LAUNCH_CONTEXT_SCHEMA, "run_id": str(cfg["run_id"]), "attempt_id": str(cfg["attempt_id"]), "lane": str(cfg.get("lane") or "live"), "line": line, "task": task, "target_id": str(cfg.get("target_id") or ""), "target_slug": str(cfg.get("target_slug") or ""), "run_dir": rdir_n, "meta_dir": mdir_n, "gen_lock_path": _norm_opt_path(cfg.get("gen_lock_path")) or os.path.join(mroot_n, ".u-local.gen.lock"), "candidate_dir": _norm_opt_path(cfg.get("candidate_dir")) or os.path.join(mdir_n, "u-local-candidate"), "tech_memory_mode": str(cfg.get("tech_memory_mode") or "agent"), "explicit_prior_mode": bool(cfg["explicit_prior_mode"]) if "explicit_prior_mode" in cfg else bool(cfg.get("explicit_memory_mode", False)), "prior_u_local_dirs": priors, "prior_sources": psrcs, "frozen_tree_path": ft_n, "frozen_tree_sha256": _sha256_regular_file(ft_n), "frozen_memory_manifest_path": fm_n, "frozen_memory_manifest_sha256": _sha256_regular_file(fm_n), "auto_u_local": bool(cfg.get("auto_u_local", False)), "save_assets": bool(cfg.get("save_assets", False)), "update_tree_if_uncontested": bool(cfg.get("update_tree_if_uncontested", False)), "tree_writeback_reserved": bool(cfg.get("tree_writeback_reserved", False)), "launch_status": str(launch_status)}
    doc["launch_cfg_digest"] = compute_launch_cfg_digest(doc)
    return doc

def update_u_local_launch_status(launch_ctx_path: Path, launch_status: str) -> bool:
    if isinstance(doc := _read_json_safe(launch_ctx_path), dict):
        doc["launch_status"] = str(launch_status)
        with contextlib.suppress(OSError):
            _atomic_write_json(launch_ctx_path, doc, mode=0o600)
            return True
    return False

_HOOK_TMPL = """#!/usr/bin/env python3
from __future__ import annotations
import fcntl, hashlib, json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path
CFG, TOTAL_BUDGET_SEC = json.loads({cfg_json!r}), 240.0
def _aw(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{{os.getpid()}}")
    with os.fdopen(os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(d, ensure_ascii=False, indent=2) + "\\n")
        fh.flush()
    os.replace(tmp, p)
def _pkg_sha(tops: Path) -> str | None:
    pkg = tops / "trajectory_ops"
    if pkg.is_symlink() or not pkg.is_dir() or not (pkg / "cli.py").is_file() or (pkg / "cli.py").is_symlink():
        return None
    all_py = sorted(pkg.glob("*.py"))
    if any(p.is_symlink() for p in all_py):
        return None
    h = hashlib.sha256()
    for p in all_py:
        if p.is_file():
            h.update(f"{{p.name}}\\0".encode("utf-8") + p.read_bytes() + b"\\0")
    return h.hexdigest()
def _emit_fb(meta: Path, ef_p: Path, ef: dict, st_s: str, *, reuse_ef: bool = False, lock_busy: bool = False, drift: dict | None = None) -> int:
    if not reuse_ef and not ef_p.is_file():
        _aw(ef_p, ef)
    au, sa = bool(CFG.get("auto_u_local")), bool(CFG.get("save_assets", True) and CFG.get("auto_u_local"))
    u_info = {{"attempted": au, "engine": "trajectory_ops_scheme_a", "status": st_s, "contract_version": "unknown", "generation_protocol": ef.get("generation_protocol", "unknown"), "reused_candidate": False, "generation_id": None, "preserved_existing_generation": False, "publish_pending": lock_busy, "lock_busy": lock_busy, "revoked": False, "tree_apply_status": "skipped", "save_assets": sa, "assets_status": "skipped"}}
    rcpt = {{"schema": "rsi-post-run-receipt-v1", "attempt_id": CFG["attempt_id"], "run_id": CFG["run_id"], "status": ef["status"], "phase": ef["phase"], "u_local_contract_version": "unknown", "generation_protocol": u_info["generation_protocol"], "publish_pending": lock_busy, "lock_busy": lock_busy, "reused_candidate": False, "generation_id": None, "preserved_existing_generation": False, "summary": {{"enabled": au, "status": st_s}}, "tree_writeback": {{"enabled": bool(CFG.get("update_tree_if_uncontested")), "status": "skipped"}}, "save_assets": {{"enabled": sa, "status": "skipped"}}, "notify": {{"enabled": bool(CFG.get("notify_on_complete")), "status": "sent" if CFG.get("notify_on_complete") else "skipped"}}, "recorded_at": round(time.time(), 3), **({{"version_binding_drift": drift}} if drift is not None else {{}})}}
    _aw(meta / "post_run_receipt.json", rcpt)
    if CFG.get("notify_on_complete"):
        ev = {{"event_id": f"evt-{{uuid.uuid4().hex[:10]}}", "run_id": CFG["run_id"], "line": CFG["line"], "target_id": CFG["target_id"], "target_name": CFG.get("target_name", ""), "attempt_id": CFG["attempt_id"], "unit_name": CFG["unit_name"], "status": ef["status"], "phase": ef["phase"], "service_result": ef["service_result"], "exit_code": ef["exit_code"], "exit_status": ef["exit_status"], "u_local": u_info, "created_at": round(time.time(), 3), "read": False}}
        _aw(meta / "completion_event.json", ev)
        if ap := CFG.get("alerts_path"):
            p = Path(ap)
            p.parent.mkdir(parents=True, exist_ok=True)
            lfd = os.open(str(p.parent / f".{{p.name}}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(lfd, fcntl.LOCK_EX)
                with os.fdopen(os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev, ensure_ascii=False) + "\\n")
            finally:
                fcntl.flock(lfd, fcntl.LOCK_UN)
                os.close(lfd)
    print(json.dumps(rcpt, ensure_ascii=False))
    return 0
def main() -> int:
    t0, meta, rdir = time.monotonic(), Path(CFG["meta_dir"]), Path(CFG["run_dir"])
    reuse_ef, non_block, env = os.environ.get("RSI_POST_RUN_HOOK_REUSE_EXIT_FACT") == "1", os.environ.get("RSI_POST_RUN_HOOK_NON_BLOCKING") == "1", dict(os.environ)
    sr, ec, es = env.get("SERVICE_RESULT", ""), env.get("EXIT_CODE", ""), env.get("EXIT_STATUS", "")
    if not sr and not es and len(sys.argv) > 1 and sys.argv[1].lstrip("-").isdigit():
        es, ec, sr = sys.argv[1], ec or "exited", "success" if sys.argv[1] == "0" else "exit-code"
        env.update({{"SERVICE_RESULT": sr, "EXIT_CODE": ec, "EXIT_STATUS": es}})
    priv_run = Path(CFG.get("state_root") or "") / CFG["run_id"] / "RUN.json"
    rd = json.loads(priv_run.read_text(encoding="utf-8")) if (priv_run.is_file() and not priv_run.is_symlink()) else {{}}
    phase, wexit, bstop = str(rd.get("phase") or "unknown"), rd.get("writer_exited_at"), (rd["box_stopped"] if isinstance(rd.get("box_stopped"), bool) else None)
    sealed, eok = bool(phase == "sealed" and bool(wexit)), (sr == "success" and es in ("", "0") and ec in ("", "exited"))
    status = "completed" if (eok and sealed) else ("stopped" if (ec == "killed" or es in ("15", "SIGTERM", "143")) else "failed")
    ef_p = Path(CFG.get("exit_fact_path") or (meta / "u_local_exit.json"))
    ef = {{"schema": "u-local-exit-fact-v1", "run_id": CFG["run_id"], "attempt_id": CFG["attempt_id"], "unit_name": CFG["unit_name"], "run_dir": os.path.normpath(os.path.abspath(str(rdir))), "state_root": os.path.normpath(os.path.abspath(str(CFG.get("state_root") or ""))), "service_result": sr, "exit_code": ec, "exit_status": es, "phase": phase, "box_stopped": bstop, "writer_exited_at": wexit, "exit_ok": eok, "verified_sealed": sealed, "status": status, "generation_protocol": "shared_v2", "launch_cfg_digest": CFG.get("launch_cfg_digest"), "recorded_at": round(time.time(), 3)}}
    tops, bound = Path(CFG.get("trajectory_ops_dir") or ""), CFG.get("bound_trajectory_ops") if isinstance(CFG.get("bound_trajectory_ops"), dict) else None
    if bound and bound.get("package_sha256") and CFG.get("auto_u_local") and (actual := _pkg_sha(tops)) != bound.get("package_sha256"):
        return _emit_fb(meta, ef_p, {{**ef, "generation_protocol": "unknown"}}, "blocked:trajectory_ops_version_drifted", reuse_ef=reuse_ef, drift={{"bound": bound, "actual": {{"package_sha256": actual}}}})
    py_bin = next((c for c in (str(CFG.get("python_path") or ""), sys.executable, shutil.which("python3") or "") if c and Path(c).is_file()), sys.executable)
    if (tops / "trajectory_ops" / "cli.py").is_file() and Path(py_bin).is_file():
        env["PYTHONPATH"] = f"{{tops}}:{{env['PYTHONPATH']}}" if env.get("PYTHONPATH") else str(tops)
        rem = max(5.0, TOTAL_BUDGET_SEC - (time.monotonic() - t0))
        cmd = [py_bin, "-B", "-m", "trajectory_ops.cli", "post-run-hook", "--config", "-", "--gen-lock-timeout-sec", f"{{max(1.0, rem - 10.0):.2f}}", "--total-budget-sec", f"{{rem:.2f}}"] + (["--reuse-existing-exit-fact"] if reuse_ef else []) + (["--non-blocking"] if non_block else [])
        try:
            proc = subprocess.run(cmd, input=json.dumps(CFG, ensure_ascii=False), cwd=str(tops), env=env, capture_output=True, text=True, timeout=rem, check=False)
            out_s = (proc.stdout or "").strip()
            doc = next((d for c in (out_s, out_s.splitlines()[-1] if out_s else "") if c.startswith("{{") and isinstance(d := json.loads(c), dict)), None)
            is_busy = bool(isinstance(doc, dict) and (doc.get("lock_busy") is True or doc.get("status") == "skipped_in_progress" or str((doc.get("summary") or {{}}).get("status") or "") in ("blocked:gen_lock_busy", "blocked:gen_lock_busy_timeout")))
            if proc.returncode == 0 and (is_busy or reuse_ef or (meta / "post_run_receipt.json").is_file()):
                if out_s:
                    print(out_s)
                return 0
            fail_r = "blocked:gen_lock_busy" if is_busy else f"rc={{proc.returncode}}"
        except Exception as exc:
            is_busy, fail_r = False, f"error:{{type(exc).__name__}}"
        return _emit_fb(meta, ef_p, ef, fail_r, reuse_ef=reuse_ef, lock_busy=is_busy)
    return _emit_fb(meta, ef_p, {{**ef, "generation_protocol": "unknown"}}, "skipped" if not CFG.get("auto_u_local") else "blocked:trajectory_ops_cli_unavailable", reuse_ef=reuse_ef)
if __name__ == "__main__":
    raise SystemExit(main())
"""

def render_post_run_hook_script(cfg: Dict[str, Any]) -> str:
    frozen = dict(cfg)
    if "bound_trajectory_ops" not in frozen and frozen.get("trajectory_ops_dir") and (binding := compute_trajectory_ops_version_binding(Path(str(frozen["trajectory_ops_dir"])))):
        frozen["bound_trajectory_ops"] = binding
    return _HOOK_TMPL.format(cfg_json=json.dumps(frozen, ensure_ascii=False, sort_keys=True))

def build_target_memory_sources(target: Dict[str, Any], *, output_root: Path, gen2_runs: Sequence[Dict[str, Any]] = (), gen2_state_dir: Optional[Path] = None, competition_tokens: Sequence[str] = ()) -> List[Dict[str, Any]]:
    _ = (output_root, gen2_state_dir)
    line, slug, sps = str(target.get("line") or "kaggle"), str(target.get("slug") or "").lower(), target.get("startpoints") or []
    toks, sp_ids = {t.lower() for t in competition_tokens if t} | ({slug} if slug else set()), [str(sp["id"]) for sp in sps if sp.get("id")]
    metric, rt = next((sp.get("metric") for sp in sps if sp.get("metric")), None), target.get("trees") or target.get("published_trees") or {}
    pub_trees = rt if isinstance(rt, dict) else {str(pt.get("run_id") or ""): pt for pt in rt if isinstance(pt, dict) and pt.get("run_id")}
    sources, seen = [], set()
    for gr in gen2_runs or ():
        if not isinstance(gr, dict) or not (rid := str(gr.get("run_id") or "").strip()) or rid in seen or str(gr.get("line") or "kaggle").lower() != line.lower() or str(gr.get("effective_status") or "").lower() == "running":
            continue
        comp = str(gr.get("competition") or "").lower()
        if not comp or (toks and comp not in toks and not any(t in rid.lower() for t in toks)) or not (rdir := Path(str(gr.get("run_dir") or ""))).is_dir() or (ust := resolve_u_local_dir_state(udir := rdir / "u-local"))["revoked"]:
            continue
        seen.add(rid)
        pdir = Path(ust["payload_dir"]) if (ust["ok"] and ust.get("payload_dir")) else udir
        pstate, bp, nb_dir, pt = ust.get("publish_state"), pdir / "DEV_BRIEF_NEXT.md", pdir / "readonly_notes_bundle", pub_trees.get(rid)
        has_b, has_t = ust["ok"] and bp.is_file() and not bp.is_symlink() and not u_local_part_revoked(pstate, "brief"), bool(pt is not None and not u_local_part_revoked(pstate, "tree"))
        base_mats = [{"mount": _SAFE_MOUNT_RE.sub("-", f"notes-{rid.split('-', 1)[-1]}").strip("-.")[:48] or "prior-notes", "path": str(nb_dir.resolve())}] if (ust["ok"] and nb_dir.is_dir() and not nb_dir.is_symlink() and not u_local_part_revoked(pstate, "materials")) else []
        mats = [m["mount"] for m in base_mats]
        promo = _read_json_safe(pdir / "T0_PROMOTION.json") if (ust["ok"] and (pdir / "T0_PROMOTION.json").is_file() and not u_local_part_revoked(pstate, "delivery")) else None
        pc = as_dict((promo or {}).get("promoted_candidate")) or as_dict(promo)
        has_d, is_u, upd, brel = bool(isinstance(promo, dict) and pc.get("candidate_id")), bool(has_b or has_t or (isinstance(promo, dict) and pc.get("candidate_id")) or base_mats), float(gr.get("updated_at") or 0.0), f"{rid}/u-local/DEV_BRIEF_NEXT.md"
        with contextlib.suppress(OSError):
            upd = max(upd, bp.stat().st_mtime if has_b else 0.0)
        sources.append({
            "source_id": f"run:{rid}", "kind": "u_local_run" if is_u else "completed_run", "run_id": rid, "label": rid if is_u else f"{rid} · 未写回u-local", "updated_at": upd, "startpoint_ids": sp_ids,
            "compatible_by_startpoint": {sid: {"compatible": is_u, "tree_compatible": has_t, "handoff_available": False, "handoff_label": None, "handoff_mount": None, "handoff_skill": None, "reason": None if is_u else "该轮未写回结算/经验树且无可用历史材料"} for sid in sp_ids},
            "available_parts": [p for p, ok in (("delivery", has_d), ("brief", has_b), ("tree", has_t), ("materials", bool(mats))) if ok],
            "part_details": {
                "delivery": {"available": has_d, "verified": bool(has_d and (promo.get("action") == "promote" or promo.get("verified"))), "action": promo.get("action") if has_d else None, "candidate_id": pc.get("candidate_id") if has_d else None, "dev_score": finite_float(pc.get("dev_score")) if has_d else None, "public_lb_score": finite_float(pc.get("public_lb_score")) if has_d else None, "metric": promo.get("metric") or metric if has_d else metric, "direction": normalize_trusted_direction(promo.get("direction")) if has_d else None, "ruler_id": promo.get("semantic_ruler_id") or pc.get("ruler_id") if has_d else None, "artifact_sha": pc.get("artifact_sha") if has_d else None, "entry_sha256": pc.get("entry_sha256") if has_d else None, "reason": None if has_d else "该轮缺少 u-local/T0_PROMOTION.json，不可作为自动交付候选"},
                "brief": {"available": has_b, "source_label": brel if has_b else None, "size_bytes": bp.stat().st_size if has_b else 0, "brief_id": f"u-brief:{hashlib.sha1(brel.encode('utf-8')).hexdigest()[:10]}" if has_b else None, "path": str(bp.resolve()) if has_b else None, "reason": None if has_b else "该轮未写回 u-local/DEV_BRIEF_NEXT.md 结算单"},
                "tree": {"available": has_t, "source_label": pt["source_label"] if has_t and pt else None, "startpoint_ids": sp_ids if has_t else [], "path": pt["path"] if has_t and pt else None, "reason": None if has_t else "该轮未写回已核准的 u-local/TREE_NEXT.md"},
                "materials": {"available": bool(mats), "mounts": mats, "base_materials": base_mats, "reason": None if mats else "该轮无可挂载的历史只读材料"},
                "skills": {"available": False, "names": [], "reason": "该轮无登记的专用 Skill"},
            },
            "handoff_by_startpoint": {},
            "_internal": {"run_dir": str(rdir), "u_local_dir": str(udir.resolve()), "brief_path": str(bp.resolve()) if has_b else None, "tree_path": str(Path(pt["path"]).resolve()) if has_t and pt else None, "base_materials": base_mats},
        })
    return sorted(sources, key=lambda s: (0 if s["kind"] == "u_local_run" else 1, -float(s.get("updated_at") or 0.0), s["run_id"]))

def _load_t_memory_merge(trajectory_ops_dir: Optional[Path]) -> Tuple[Optional[Any], Optional[str]]:
    if trajectory_ops_dir is not None:
        tops = Path(trajectory_ops_dir)
        if not (tops / "trajectory_ops" / "memory_merge.py").is_file():
            return None, "missing_trajectory_ops_memory_merge"
        tops_res = tops.resolve()
        if (ex := sys.modules.get("trajectory_ops")) and (ef := getattr(ex, "__file__", None)) and not Path(ef).resolve().is_relative_to(tops_res):
            for name in [k for k in sys.modules if k == "trajectory_ops" or k.startswith("trajectory_ops.")]:
                sys.modules.pop(name, None)
        if (ts := str(tops_res)) in sys.path:
            sys.path.remove(ts)
        sys.path.insert(0, ts)
    try:
        return importlib.import_module("trajectory_ops.memory_merge"), None
    except Exception as exc:
        return None, f"{type(exc).__name__}:{str(exc)[:160]}"

def merge_trees_via_t(tree_sources: Sequence[Dict[str, Any]], *, expected_lane: str = "live", expected_task: Optional[str] = None, expected_ruler_id: Optional[str] = None, state_root: Optional[Path] = None, allowed_source_roots: Optional[Sequence[Path]] = None, trajectory_ops_dir: Optional[Path] = None, output_dir: Optional[Path] = None, allow_single_source_reuse: bool = True) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    mod, lerr = _load_t_memory_merge(trajectory_ops_dir)
    if mod is None or not callable(getattr(mod, "merge_memory_from_paths", None)):
        return None, f"trajectory_ops_memory_merge_unavailable:{lerr or 'missing_merge_memory_from_paths'}"
    specs = [{**ts, **({"tree_path": str(ts["path"])} if not ts.get("tree_path") and ts.get("path") else {})} for ts in tree_sources if isinstance(ts, dict)]
    try:
        res = mod.merge_memory_from_paths(specs, expected_lane=expected_lane, expected_task=expected_task, expected_ruler_id=expected_ruler_id, state_root=state_root, allowed_source_roots=list(allowed_source_roots) if allowed_source_roots else None, output_dir=output_dir, allow_single_source_reuse=allow_single_source_reuse)
    except Exception as exc:
        return None, f"memory_merge_error:{type(exc).__name__}:{str(exc)[:180]}"
    if not isinstance(res, dict):
        return None, "memory_merge_invalid_result"
    if res.get("status") == "blocked":
        return None, f"memory_merge_blocked:{res.get('blocked_reason') or 'blocked'}" + (f":{res['source_id']}" if res.get("source_id") else "")
    return {**res, "backend": "trajectory_ops.memory_merge.merge_memory_from_paths"}, None

def materialize_merged_bundle_via_t(bundle: Dict[str, Any], out_dir: Path, *, trajectory_ops_dir: Optional[Path] = None, allow_single_source_reuse: bool = True) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    mod, lerr = _load_t_memory_merge(trajectory_ops_dir)
    if mod is None or not callable(getattr(mod, "materialize_merged_memory", None)):
        return None, f"trajectory_ops_materialize_unavailable:{lerr or 'missing_materialize_merged_memory'}"
    try:
        mat = mod.materialize_merged_memory(bundle, Path(out_dir), allow_single_source_reuse=allow_single_source_reuse)
    except Exception as exc:
        return None, f"materialize_merged_memory_failed:{type(exc).__name__}:{str(exc)[:180]}"
    return (mat, None) if isinstance(mat, dict) else (None, "materialize_merged_memory_invalid_result")

def resolve_memory_plan(*, target: Dict[str, Any], startpoint: Dict[str, Any], resolved: Dict[str, Any], sources: Sequence[Dict[str, Any]], trajectory_ops_dir: Optional[Path] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    start_mode, dmode = str(resolved.get("start_mode") or "warm").strip().lower(), str(resolved.get("memory_delivery_mode") or "manual").strip().lower()
    if dmode not in MEMORY_DELIVERY_MODES:
        return None, f"invalid_memory_delivery_mode:{dmode}"
    src_by_id = {str(s["source_id"]): s for s in sources if isinstance(s, dict) and s.get("source_id")}
    norm_sources, summary_sources, bindings, ordered_trees, ordered_briefs, fps, priors, warns, seen_sids, used_mounts = [], [], [], [], [], [], [], [], set(), set()
    for item in (resolved.get("memory_sources") or ()) if isinstance(resolved.get("memory_sources"), list) else ():
        if not isinstance(item, dict):
            return None, "invalid_memory_source_entry"
        sid, raw_parts = str(item.get("source_id") or "").strip(), item.get("parts")
        if not sid or sid in seen_sids or (src := src_by_id.get(sid)) is None or not isinstance(raw_parts, list) or not raw_parts:
            return None, (f"duplicate_or_empty_memory_source:{sid}" if (not sid or sid in seen_sids) else (f"unknown_memory_source:{sid}" if sid not in src_by_id else f"empty_memory_parts:{sid}"))
        parts = list(dict.fromkeys(str(p).strip() for p in raw_parts if str(p).strip()))
        if bad_p := next((p for p in parts if p not in _MEMORY_PARTS), None):
            return None, f"invalid_memory_part:{bad_p}"
        seen_sids.add(sid)
        inter, pd = as_dict(src.get("_internal")), as_dict(src.get("part_details"))
        udir = Path(inter["u_local_dir"]) if inter.get("u_local_dir") else None
        ust = resolve_u_local_dir_state(udir) if udir else {"ok": True, "revoked": False, "publish_state": None}
        if not ust.get("ok") or ust.get("revoked"):
            return None, f"memory_source_revoked:{sid}"
        bnd: Dict[str, Any] = {"source_id": sid, **({"run_id": str(src["run_id"])} if src.get("run_id") else {})}
        bound_parts, miss_reasons = [], {}
        for part in parts:
            if u_local_part_revoked(ust.get("publish_state"), part):
                return None, f"memory_part_revoked:{sid}:{part}"
            if part in ("tree", "brief"):
                raw_p = inter.get(f"{part}_path") or as_dict(pd.get(part)).get("path")
                if not raw_p or not (pp := Path(str(raw_p))).is_file() or pp.is_symlink() or (fp := _file_fingerprint(pp)) is None:
                    return None, f"memory_{part}_unavailable:{sid}"
                fps.append(fp)
                bnd[f"{part}_path"] = (pres := str(pp.resolve()))
                (ordered_trees if part == "tree" else ordered_briefs).append({"source_id": sid, "run_id": src.get("run_id"), "path": pres, "source_label": as_dict(pd.get(part)).get("source_label") or pp.name})
                bound_parts.append(part)
            elif part == "materials":
                mat_entries = []
                for bm in (inter.get("base_materials") or as_dict(pd.get("materials")).get("base_materials") or ()):
                    if isinstance(bm, dict) and bm.get("path") and (mp := Path(str(bm["path"]))).is_dir() and not mp.is_symlink() and (fp := _input_fingerprint(mp, allow_dir=True)) is not None:
                        mname = _SAFE_MOUNT_RE.sub("-", str(bm.get("mount") or f"notes-{sid}")).strip("-.")[:48] or "prior-notes"
                        mname = f"{mname[:42]}-{len(used_mounts) + 1}" if mname in used_mounts else mname
                        used_mounts.add(mname)
                        mat_entries.append({"mount": mname, "path": str(mp.resolve())})
                        fps.append(fp)
                if not mat_entries:
                    return None, f"memory_materials_unavailable:{sid}"
                bnd["materials"] = mat_entries
                bound_parts.append("materials")
            elif part == "skills":
                return None, f"memory_skills_unavailable:{sid}"
            elif part == "delivery":
                if (d_info := as_dict(pd.get("delivery"))).get("available"):
                    bnd["delivery"] = {k: d_info.get(k) for k in ("candidate_id", "artifact_sha", "entry_sha256", "dev_score", "metric", "ruler_id")} | {"direction": normalize_trusted_direction(d_info.get("direction"))}
                    bound_parts.append("delivery")
                else:
                    miss_reasons["delivery"] = str(d_info.get("reason") or "该来源无已验证可复用交付")
                    warns.append(f"{sid} 交付不可用：{miss_reasons['delivery']}")
        if udir and str(udir.resolve()) not in priors:
            priors.append(str(udir.resolve()))
        norm_sources.append({"source_id": sid, "parts": parts})
        bindings.append(bnd)
        summary_sources.append({"source_id": sid, "run_id": src.get("run_id"), "label": src.get("label"), "parts": parts, "bound_parts": bound_parts, "missing_reasons": miss_reasons})
    merged_bundle, mt_info = None, {"backend": "none", "conflict_count": 0, "enabled": False, "mode": "empty", "source_count": 0, "source_ids": [], "volume_count": 0}
    if ordered_trees:
        t_inputs = [{"source_id": e["source_id"], "parts": list(e["parts"]), "run_id": b.get("run_id"), "source_kind": "run_u_local" if src_by_id[e["source_id"]].get("kind") == "u_local_run" else "contract", **({"tree_path": b["tree_path"], **({"u_local_dir": str(ur.resolve())} if (ur := u_local_root_for_artifact(Path(b["tree_path"]))) else {})} if b.get("tree_path") else {}), **({"brief_path": b["brief_path"]} if b.get("brief_path") else {}), **({"materials": list(b["materials"])} if b.get("materials") else {}), **({"ruler_id": rid} if (rid := as_dict(as_dict(src_by_id[e["source_id"]].get("part_details")).get("delivery")).get("ruler_id")) else {})} for e, b in zip(norm_sources, bindings)]
        exp_r, alw_r = next((x.get("ruler_id") for x in t_inputs if x.get("ruler_id")), None), ([Path(target["output_root"])] if target.get("output_root") else None)
        if len(ordered_trees) > 1 or (trajectory_ops_dir and (Path(trajectory_ops_dir) / "trajectory_ops" / "memory_merge.py").is_file()):
            mres, merr = merge_trees_via_t(t_inputs, expected_lane="live", expected_task=str(target.get("line") or "kaggle"), expected_ruler_id=exp_r, allowed_source_roots=alw_r, trajectory_ops_dir=trajectory_ops_dir, allow_single_source_reuse=True)
            if merr or mres is None:
                return None, merr or "memory_merge_failed"
            ccnt, vcnt = len(mres.get("conflicts") or ()), len(mres.get("volumes") or ())
            if not mres.get("single_source_reuse") and mres.get("mode") in ("merged_single_file", "merged_chunked"):
                merged_bundle = mres
                mt_info = {"backend": mres.get("backend") or "trajectory_ops.memory_merge.merge_memory_from_paths", "conflict_count": ccnt, "enabled": True, "mode": str(mres.get("mode")), "source_count": len(ordered_trees), "source_ids": [x["source_id"] for x in ordered_trees], "volume_count": vcnt}
                warns.extend([f"多源经验树合并存在 {ccnt} 处同 ID 异文冲突，已原样保留出处待审阅"] if ccnt > 0 else [])
            else:
                mt_info = {"backend": mres.get("backend") or "single_source", "conflict_count": 0, "enabled": True, "mode": "single_source", "source_count": 1, "source_ids": [ordered_trees[0]["source_id"]], "volume_count": 0}
        else:
            mt_info = {"backend": "single_source", "conflict_count": 0, "enabled": True, "mode": "single_source", "source_count": 1, "source_ids": [ordered_trees[0]["source_id"]], "volume_count": 0}
    direction, downgraded = (normalize_trusted_direction(startpoint.get("direction")) or normalize_trusted_direction(target.get("direction"))), False
    if dmode == "best_selected" and direction is None:
        dmode, downgraded = "manual", True
        warns.append("缺少可信 direction，自动择优已降级为手动起点模式")
    summary = {"mode": start_mode, "delivery_mode": dmode, "delivery_mode_auto_downgraded": downgraded, "direction": direction, "direction_status": "trusted" if direction is not None else "unknown", "direction_warning": startpoint.get("direction_warning"), "sources": summary_sources, "merged_tree": mt_info, "stripped_cache_mounts": [], "warnings": warns, "delivery": {"candidate_id": startpoint.get("candidate_id"), "dev_score": startpoint.get("t0_dev_score"), "fallback_to_startpoint": True, "public_lb_score": None, "reason": "手动起点模式，沿用所选起点代码 (T0)", "source_id": None, "startpoint_id": startpoint.get("id")}}
    return {"memory": {"sources": norm_sources, "delivery_mode": dmode}, "memory_summary": summary, "memory_bindings": bindings, "ordered_trees": ordered_trees, "ordered_briefs": ordered_briefs, "effective_brief_path": ordered_briefs[0]["path"] if ordered_briefs else None, "fingerprints": fps, "prior_u_local_dirs": priors, "merged_bundle": merged_bundle, "single_tree_path": ordered_trees[0]["path"] if len(ordered_trees) == 1 else None, "selected_sources": summary_sources, "explicit_memory_mode": bool(norm_sources) or dmode != "manual"}, None

def prepare_preflight_memory_context(*, target: Dict[str, Any], startpoint: Dict[str, Any], sp_by_id: Optional[Dict[str, Any]] = None, resume_target: Optional[Dict[str, Any]] = None, resolved_map: Dict[str, Any], explicit_keys: Optional[Set[str]] = None, start_mode: str = "new", effective_script_path: Optional[Path] = None, line: str = "kaggle", trajectory_ops_dir: Optional[Path] = None, runner_caps: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    _ = (sp_by_id, effective_script_path, line)
    exp_keys, mem_req, dmode = set(explicit_keys or ()), list(resolved_map.get("memory_sources") or ()), str(resolved_map.get("memory_delivery_mode") or "manual").strip()
    has_non_def = bool(mem_req or dmode != "manual" or (resolved_map.get("context_auto_compact", True) is False) or int(resolved_map.get("context_reset_interval_min") or 0) > 0 or int(resolved_map.get("context_reset_context_tokens") or 0) > 0 or (bool(resolved_map.get("post_run_auto_u_local", True)) and resolved_map.get("post_run_save_assets") is False))
    supports_v2 = bool((runner_caps or {}).get("supports_memory_v2"))
    has_legacy = bool(str(resolved_map.get("dev_brief_id") or "none") != "none" or bool(resolved_map.get("tree_enabled")) or str(resolved_map.get("tree_source_id") or "none") != "none")
    explicit_empty = bool(start_mode != "resume" and not mem_req and ("memory_sources" in exp_keys or start_mode == "greenfield" or (not has_legacy and supports_v2)))
    emit_keys, mplan, out_target, out_sp = False, None, target, startpoint
    if start_mode == "resume":
        if resume_target and resume_target.get("has_frozen_memory_context_v2"):
            emit_keys = True
        elif (exp_keys & _MEMORY_V2_KEYS) and has_non_def:
            return None, "legacy_resume_unsupported_memory_context: 旧轮冻结快照不支持新增 #357 记忆或上下文控制项"
    else:
        if supports_v2:
            emit_keys = True
        elif has_non_def:
            return None, "runner_unsupported_memory_context: 当前运行器版本不支持 #357 记忆/上下文新策略，请先升级运行器"
        if mem_req or dmode == "best_selected" or (explicit_empty and emit_keys):
            mplan, err = resolve_memory_plan(target=out_target, startpoint=out_sp, resolved=resolved_map, sources=out_target.get("memory_sources_internal") or [], trajectory_ops_dir=trajectory_ops_dir)
            if err or mplan is None:
                return None, err or "memory_resolution_failed"
            eff_dm = str((mplan.get("memory") or {}).get("delivery_mode") or "manual")
            if "memory_delivery_mode" in resolved_map or eff_dm != dmode:
                resolved_map["memory_delivery_mode"] = eff_dm
            resolved_map["tree_enabled"] = bool(mplan.get("ordered_trees"))
            if len(mplan.get("ordered_trees") or ()) == 1:
                out_target = {**out_target, "tree_path": mplan["ordered_trees"][0]["path"], "tree_next_meta": {"path": mplan["ordered_trees"][0]["path"]}}
            elif not mplan.get("ordered_trees") and explicit_empty and "dev_brief_id" not in exp_keys:
                resolved_map["dev_brief_id"] = "none"
    return {"target": out_target, "startpoint": out_sp, "emit_memory_context_keys": emit_keys, "memory_plan": mplan}, None

def attach_memory_context_to_profile(profile: Dict[str, Any], *, start_mode: str = "new", resume_target: Optional[Dict[str, Any]] = None, resolved: Optional[Dict[str, Any]] = None, memory_plan: Optional[Dict[str, Any]] = None, meta_dir: Optional[Path] = None) -> Dict[str, Any]:
    res = resolved or {}
    if isinstance(pr := profile.get("post_run"), dict):
        pr["save_assets"] = bool(res.get("post_run_save_assets", True) and pr.get("auto_u_local", True))
    if start_mode == "resume" and isinstance(resume_target, dict):
        profile.update({pk: dict(resume_target[rk]) for rk, pk in (("frozen_context", "context"), ("frozen_memory", "memory")) if isinstance(resume_target.get(rk), dict)})
        if isinstance(resume_target.get("frozen_memory_bindings"), list):
            profile["memory_bindings"] = list(resume_target["frozen_memory_bindings"])
        if resume_target.get("frozen_memory_tree_path"):
            profile["memory_tree_path"] = str(resume_target["frozen_memory_tree_path"])
        return profile
    profile["context"] = {"auto_compact": bool(res.get("context_auto_compact", True)), "reset_interval_sec": max(0, int(res.get("context_reset_interval_min") or 0) * 60), "reset_context_tokens": max(0, int(res.get("context_reset_context_tokens") or 0))}
    if isinstance(memory_plan, dict) and isinstance(memory_plan.get("memory"), dict):
        profile["memory"], profile["memory_bindings"] = dict(memory_plan["memory"]), list(memory_plan.get("memory_bindings") or ())
        if memory_plan.get("merged_bundle") is not None and meta_dir is not None:
            profile["memory_tree_path"] = str((meta_dir / "merged_memory" / "TREE.md").resolve())
    return profile
