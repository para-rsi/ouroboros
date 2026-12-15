"""Published Scheme A `u-local/TREE_NEXT.md` discovery, ruler/sealed validation, and JSON write-ban helpers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from board.io_utils import (
    atomic_write_json_secure as _atomic_write_json_secure,
    read_regular_json_dict as _read_json_safe,
    sha256_regular_file as _sha256_file_safe,
)

_AGENT_TREE_MAX_BYTES = 12_288
U_LOCAL_CURRENT_SCHEMA = "u-local-current-v1"
PUBLISH_STATE_SCHEMA = "post-run-publish-state-v1"
CURRENT_POINTER_FILENAME = "CURRENT.json"
GENERATIONS_DIRNAME = "generations"


def u_local_root_for_artifact(path: Optional[Path]) -> Optional[Path]:
    """Return owning `<run_dir>/u-local` root for a generations or legacy flat artifact path, else None."""
    if path is None:
        return None
    p = Path(path)
    if p.name == "u-local":
        return p
    if p.parent.name == "u-local":
        return p.parent
    if p.parent.parent.name == GENERATIONS_DIRNAME and p.parent.parent.parent.name == "u-local":
        return p.parent.parent.parent
    return None


def is_valid_u_local_artifact_rel_parts(rel_parts: Sequence[str], filename: str) -> bool:
    """Whitelist ONLY (<run_id>, 'u-local', filename) or (<run_id>, 'u-local', 'generations', <gen_id>, filename)."""
    if "work" in rel_parts or any(part.startswith(".") for part in rel_parts):
        return False
    if len(rel_parts) == 3:
        return rel_parts[1] == "u-local" and rel_parts[2] == filename
    if len(rel_parts) == 5:
        gen_id = rel_parts[3]
        return (
            rel_parts[1] == "u-local"
            and rel_parts[2] == GENERATIONS_DIRNAME
            and bool(gen_id)
            and ":" not in gen_id
            and "/" not in gen_id
            and "\\" not in gen_id
            and rel_parts[4] == filename
        )
    return False


def u_local_part_revoked(pub_state: Optional[Dict[str, Any]], part: str) -> bool:
    """Uniform P0-3 revocation predicate matching trajectory-ops and rsi-system-agent."""
    if not isinstance(pub_state, dict):
        return False
    if pub_state.get("invalid") is True or pub_state.get("revoked") is True:
        return True
    if part == "tree" and pub_state.get("tree_revoked") is True:
        return True
    if part in ("delivery", "assets") and pub_state.get("assets_revoked") is True:
        return True
    return False


def _read_publish_state_locked(u_local_dir: Path) -> Dict[str, Any]:
    pub_state_p = u_local_dir / "PUBLISH_STATE.json"
    if not (pub_state_p.exists() or pub_state_p.is_symlink()):
        return {
            "revoked": False,
            "tree_revoked": False,
            "assets_revoked": False,
            "pending_cancelled": False,
            "invalid": False,
        }
    if pub_state_p.is_symlink() or not pub_state_p.is_file():
        return {
            "revoked": True,
            "tree_revoked": True,
            "assets_revoked": True,
            "pending_cancelled": True,
            "invalid": True,
        }
    doc = _read_json_safe(pub_state_p)
    if not isinstance(doc, dict) or doc.get("schema") != PUBLISH_STATE_SCHEMA:
        return {
            "revoked": True,
            "tree_revoked": True,
            "assets_revoked": True,
            "pending_cancelled": True,
            "invalid": True,
        }
    return {
        "revoked": bool(doc.get("revoked") is True),
        "tree_revoked": bool(doc.get("tree_revoked") is True),
        "assets_revoked": bool(doc.get("assets_revoked") is True),
        "pending_cancelled": bool(doc.get("pending_cancelled") is True),
        "invalid": False,
    }


def resolve_u_local_dir_state(u_local_dir: Path, *, lock_already_held: bool = False) -> Dict[str, Any]:
    """Authoritative read-only resolver for `<run_dir>/u-local` (`CURRENT.json` + generations, or legacy flat).

    Fail-closed on corrupt/symlink/escaped `CURRENT.json` (NEVER falls back to legacy flat files).
    Read-only legacy flat fallback ONLY when `CURRENT.json` is genuinely absent.
    """
    udir = Path(u_local_dir)
    empty_ps = {
        "revoked": False,
        "tree_revoked": False,
        "assets_revoked": False,
        "pending_cancelled": False,
        "invalid": False,
    }
    if udir.is_symlink() or not udir.is_dir():
        return {
            "ok": False,
            "layout": "missing",
            "root_dir": udir,
            "payload_dir": None,
            "generation_id": None,
            "current_pointer": None,
            "publish_state": empty_ps,
            "error_code": "u_local_dir_missing",
        }
    lock_p = udir.parent / f".{udir.name}.publish.lock"
    lock_fd: Optional[int] = None
    try:
        if not lock_already_held and lock_p.is_file() and not lock_p.is_symlink():
            lock_fd = os.open(str(lock_p), os.O_RDONLY)
            fcntl.flock(lock_fd, fcntl.LOCK_SH)
        pub_state = _read_publish_state_locked(udir)
        ptr = udir / CURRENT_POINTER_FILENAME
        if ptr.exists() or ptr.is_symlink():
            if ptr.is_symlink() or not ptr.is_file():
                return {
                    "ok": False,
                    "layout": "generations_v1",
                    "root_dir": udir,
                    "payload_dir": None,
                    "generation_id": None,
                    "current_pointer": ptr,
                    "publish_state": pub_state,
                    "error_code": "invalid_current_pointer",
                }
            doc = _read_json_safe(ptr)
            if not isinstance(doc, dict) or doc.get("schema") != U_LOCAL_CURRENT_SCHEMA:
                return {
                    "ok": False,
                    "layout": "generations_v1",
                    "root_dir": udir,
                    "payload_dir": None,
                    "generation_id": None,
                    "current_pointer": ptr,
                    "publish_state": pub_state,
                    "error_code": "invalid_current_pointer",
                }
            gen_id = doc.get("generation_id")
            if (
                not isinstance(gen_id, str)
                or not gen_id
                or gen_id.startswith(".")
                or ":" in gen_id
                or "/" in gen_id
                or "\\" in gen_id
                or ".." in gen_id
                or doc.get("generation_rel") != f"{GENERATIONS_DIRNAME}/{gen_id}"
            ):
                return {
                    "ok": False,
                    "layout": "generations_v1",
                    "root_dir": udir,
                    "payload_dir": None,
                    "generation_id": None,
                    "current_pointer": ptr,
                    "publish_state": pub_state,
                    "error_code": "invalid_current_pointer",
                }
            gens = udir / GENERATIONS_DIRNAME
            payload = gens / gen_id
            if gens.is_symlink() or not gens.is_dir() or payload.is_symlink() or not payload.is_dir():
                return {
                    "ok": False,
                    "layout": "generations_v1",
                    "root_dir": udir,
                    "payload_dir": None,
                    "generation_id": None,
                    "current_pointer": ptr,
                    "publish_state": pub_state,
                    "error_code": "missing_generation_dir",
                }
            try:
                if payload.resolve(strict=True) != (udir.resolve(strict=True) / GENERATIONS_DIRNAME / gen_id):
                    return {
                        "ok": False,
                        "layout": "generations_v1",
                        "root_dir": udir,
                        "payload_dir": None,
                        "generation_id": None,
                        "current_pointer": ptr,
                        "publish_state": pub_state,
                        "error_code": "generation_path_escaped",
                    }
            except OSError:
                return {
                    "ok": False,
                    "layout": "generations_v1",
                    "root_dir": udir,
                    "payload_dir": None,
                    "generation_id": None,
                    "current_pointer": ptr,
                    "publish_state": pub_state,
                    "error_code": "missing_generation_dir",
                }
            return {
                "ok": True,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": payload,
                "generation_id": gen_id,
                "current_pointer": ptr,
                "publish_state": pub_state,
                "error_code": None,
            }
        return {
            "ok": True,
            "layout": "legacy_flat",
            "root_dir": udir,
            "payload_dir": udir,
            "generation_id": None,
            "current_pointer": None,
            "publish_state": pub_state,
            "error_code": None,
        }
    except OSError:
        return {
            "ok": False,
            "layout": "error",
            "root_dir": udir,
            "payload_dir": None,
            "generation_id": None,
            "current_pointer": None,
            "publish_state": {
                "revoked": True,
                "tree_revoked": True,
                "assets_revoked": True,
                "pending_cancelled": True,
                "invalid": True,
            },
            "error_code": "u_local_io_error",
        }
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


def _safe_resolve_under(path: Path, allowed_roots: Sequence[Path], *, expect: str = "file") -> Optional[Path]:
    try:
        raw = Path(path)
        if raw.is_symlink():
            return None
        res = raw.resolve()
        if expect == "file" and not res.is_file():
            return None
        if expect == "dir" and not res.is_dir():
            return None
        for root in allowed_roots:
            try:
                rres = Path(root).resolve()
                if res == rres or res.is_relative_to(rres):
                    return res
            except OSError:
                continue
        return None
    except OSError:
        return None


RULES_WRITE_BAN_PATTERNS = (
    "platform submission disabled",
    "do not attempt platform writes",
    "auto-submission is disabled",
    "禁止线上提交",
    "禁止平台提交",
    "禁用平台提交",
)


def contract_forbids_platform_submission(
    contract_doc: Optional[Dict[str, Any]],
    rules_path: Optional[Path] = None,
    *,
    profile_doc: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Return a non-empty reason when canonical contract/profile JSON flags (or legacy rules.md) disable online submissions.

    Canonical schema contract (G1):
    - Contract JSON (top-level KaggleTask fields only):
      `platform_submissions_disabled`, `online_submit_allowed`, `enable_platform`, `platform_submissions_disabled_reason`.
    - Profile JSON (`profile["submission"]` fields only):
      `platform_submissions_disabled`, `enable_platform`, `platform_submissions_disabled_reason`.
    """
    if isinstance(contract_doc, dict):
        if (
            contract_doc.get("platform_submissions_disabled") is True
            or contract_doc.get("online_submit_allowed") is False
            or contract_doc.get("enable_platform") is False
        ):
            reason = str(contract_doc.get("platform_submissions_disabled_reason") or "").strip()
            return reason or "契约声明 platform_submissions_disabled=true / enable_platform=false"
    if isinstance(profile_doc, dict):
        sub_block = profile_doc.get("submission")
        if isinstance(sub_block, dict) and (
            sub_block.get("platform_submissions_disabled") is True
            or sub_block.get("enable_platform") is False
        ):
            reason = str(sub_block.get("platform_submissions_disabled_reason") or "").strip()
            return reason or "profile.submission 声明禁用线上平台提交"
    if rules_path is not None:
        try:
            rp = Path(rules_path)
            if rp.is_file() and not rp.is_symlink():
                low = rp.read_text(encoding="utf-8", errors="ignore").lower()
                for pat in RULES_WRITE_BAN_PATTERNS:
                    if pat in low:
                        return f"rules.md 声明禁写线上提交 ({pat})"
        except OSError:
            pass
    return None


def extract_kaggle_ruler_spec(contract_or_judge_kaggle: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract canonical evaluation ruler fields (including actual fold/seed/split content hash & direct_zip params)."""
    doc = contract_or_judge_kaggle if isinstance(contract_or_judge_kaggle, dict) else {}
    comp = str(doc.get("competition") or "").strip().lower()
    metric = str(doc.get("metric") or "").strip().lower()
    ctype = str(doc.get("type") or "").strip().lower()
    val_root = str(doc.get("validation_root") or "").strip()
    fixed_split = str(doc.get("fixed_split") or "").strip()
    scorer_ep = str(doc.get("scorer_entrypoint") or "").strip()

    fold: Any = None
    seed: Any = None
    fixed_split_sha256: Optional[str] = None
    direct_zip_params: Optional[Dict[str, Any]] = None

    dz = doc.get("direct_zip")
    if ctype == "direct_zip" and isinstance(dz, dict):
        fold = dz.get("fold")
        seed = dz.get("seed")
        direct_zip_params = {
            "fold": fold,
            "seed": seed,
            "scorer_entrypoint": scorer_ep or None,
        }
        for k in ("validation_script", "tracks", "salts", "tolerance", "max_zip_mb"):
            if k in dz and dz[k] is not None:
                direct_zip_params[k] = dz[k]

    if fixed_split and val_root:
        fs_path = Path(val_root) / fixed_split
        if fs_path.is_file() and not fs_path.is_symlink():
            fixed_split_sha256 = _sha256_file_safe(fs_path)
            fs_doc = _read_json_safe(fs_path)
            if isinstance(fs_doc, dict):
                if fold is None and fs_doc.get("fold") is not None:
                    fold = fs_doc.get("fold")
                if seed is None and fs_doc.get("seed") is not None:
                    seed = fs_doc.get("seed")

    if fold is None and doc.get("fold") is not None:
        fold = doc.get("fold")
    if seed is None and doc.get("seed") is not None:
        seed = doc.get("seed")

    return {
        "competition": comp,
        "metric": metric,
        "competition_type": ctype,
        "validation_root": val_root,
        "fixed_split": fixed_split,
        "fixed_split_sha256": fixed_split_sha256,
        "fold": fold,
        "seed": seed,
        "scorer_entrypoint": scorer_ep,
        "direct_zip_params": direct_zip_params,
    }


def _normalize_target_identity(raw: Any, expected_line: str) -> Optional[str]:
    """Extract canonical competition/slug identity; reject explicit foreign line prefixes like `darvin:foo` for `kaggle`."""
    s = str(raw or "").strip().lower()
    if not s:
        return None
    if ":" in s:
        pref, rest = s.split(":", 1)
        if pref != expected_line.strip().lower():
            return "__FOREIGN_LINE__"
        return rest.strip() or None
    return s


def _find_matching_handoff_file(output_root: Path, run_id_name: str, fp_resolved: Path) -> Optional[Path]:
    """Locate a verified non-symlink `tree_next_handoff.json` under `<output_root>/<run_id>.meta/*/tree_next_handoff.json`."""
    meta_root = output_root.resolve() / f"{run_id_name}.meta"
    if not meta_root.is_dir() or meta_root.is_symlink():
        return None
    try:
        candidates = sorted(meta_root.glob("*/tree_next_handoff.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for hp in candidates:
        hres = _safe_resolve_under(hp, [meta_root], expect="file")
        if hres is None:
            continue
        hdoc = _read_json_safe(hres)
        if not isinstance(hdoc, dict):
            continue
        if str(hdoc.get("run_id") or "").strip() != run_id_name:
            continue
        if hdoc.get("sealed") is not True:
            continue
        tn_raw = str(hdoc.get("tree_next_path") or "").strip()
        if not tn_raw:
            continue
        try:
            if Path(tn_raw).resolve() != fp_resolved:
                continue
        except OSError:
            continue
        return hres
    return None


def _rulers_compatible(src: Dict[str, Any], exp: Dict[str, Any]) -> bool:
    """Strictly verify source JUDGE ruler compatibility against expected startpoint contract ruler."""
    src_metric = str(src.get("metric") or "").strip().lower()
    src_type = str(src.get("competition_type") or "").strip().lower()
    exp_metric = str(exp.get("metric") or "").strip().lower()
    exp_type = str(exp.get("competition_type") or "").strip().lower()

    # Never treat missing authoritative metric or competition_type as compatible
    if not src_metric or not src_type:
        return False
    if exp_metric and src_metric != exp_metric:
        return False
    if exp_type and src_type != exp_type:
        return False

    # Direct-zip parameters check (fold, seed, scorer_entrypoint, etc.)
    if exp_type == "direct_zip" or src_type == "direct_zip":
        if src_type != exp_type:
            return False
        s_dz = src.get("direct_zip_params") or {}
        e_dz = exp.get("direct_zip_params") or {}
        if e_dz:
            if not s_dz:
                return False
            for k in ("fold", "seed", "scorer_entrypoint", "validation_script", "tracks", "salts", "tolerance"):
                if e_dz.get(k) is not None and s_dz.get(k) != e_dz.get(k):
                    return False

    # Fixed-split, fold, seed & actual split file content check (never match two different splits sharing a filename)
    exp_split = str(exp.get("fixed_split") or "").strip()
    src_split = str(src.get("fixed_split") or "").strip()
    if exp_split:
        if not src_split or src_split != exp_split:
            return False
    exp_fold, src_fold = exp.get("fold"), src.get("fold")
    exp_seed, src_seed = exp.get("seed"), src.get("seed")
    if exp_fold is not None and src_fold != exp_fold:
        return False
    if exp_seed is not None and src_seed != exp_seed:
        return False
    if src_fold is not None and exp_fold is not None and src_fold != exp_fold:
        return False
    if src_seed is not None and exp_seed is not None and src_seed != exp_seed:
        return False

    exp_sha = exp.get("fixed_split_sha256")
    src_sha = src.get("fixed_split_sha256")
    if exp_sha and src_sha and src_sha != exp_sha:
        return False
    if exp_sha and not src_sha:
        # Expected split file existed on disk; require source to have matching resolved (fold, seed) or reject
        if exp_fold is None or exp_seed is None or src_fold != exp_fold or src_seed != exp_seed:
            return False

    # If neither fold/seed nor split sha could be resolved, require validation_root match when expected has both
    exp_vr = str(exp.get("validation_root") or "").strip()
    src_vr = str(src.get("validation_root") or "").strip()
    if exp_split and exp_vr and not exp_sha and exp_fold is None and exp_seed is None:
        if src_vr and src_vr != exp_vr:
            return False

    return True


def verify_published_tree_next_candidate(
    *,
    fp: Path,
    output_root: Path,
    gen2_state_dir: Path,
    competition: str,
    line: str = "kaggle",
    expected_ruler: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Strictly verify ONE published `u-local/TREE_NEXT.md` candidate.

    Enforces ALL identity, sealed/writer_exited_at, live U-Local receipt, publication authorization,
    and authoritative JUDGE.json ruler checks BEFORE reading `fp.read_bytes()`!
    """
    comp_low = (competition or "").strip().lower()
    line_low = (line or "kaggle").strip().lower()
    if not comp_low:
        return None
    root_res = output_root.resolve()
    resolved = _safe_resolve_under(fp, [root_res], expect="file")
    if resolved is None:
        return None
    try:
        rel_parts = resolved.relative_to(root_res).parts
    except ValueError:
        return None
    if not is_valid_u_local_artifact_rel_parts(rel_parts, "TREE_NEXT.md"):
        return None

    run_id_name = rel_parts[0]
    run_dir_p = root_res / run_id_name
    u_local_dir = run_dir_p / "u-local"
    if run_dir_p.is_symlink() or u_local_dir.is_symlink():
        return None

    lock_p = run_dir_p / ".u-local.publish.lock"
    lock_fd: Optional[int] = None
    try:
        if lock_p.is_file() and not lock_p.is_symlink():
            lock_fd = os.open(str(lock_p), os.O_RDONLY)
            fcntl.flock(lock_fd, fcntl.LOCK_SH)

        priv_dir = gen2_state_dir / run_id_name
        run_json_p = priv_dir / "RUN.json"
        judge_json_p = priv_dir / "JUDGE.json"

        # 1. Strict sealed producer check (S2): require non-symlink RUN.json with phase=="sealed" AND truthy writer_exited_at
        run_json = _read_json_safe(run_json_p)
        if not isinstance(run_json, dict):
            return None
        r_phase = str(run_json.get("phase") or "").strip().lower()
        if r_phase != "sealed" or not bool(run_json.get("writer_exited_at")):
            return None

        # 1b. Single-versioning CURRENT.json + consumer revocation check (Item #431 v2 §5 / P0-3 / P1-1):
        # inside already-held run_dir/.u-local.publish.lock (LOCK_SH), fail-closed on corrupt CURRENT.json,
        # stale superseded generation, symlink/corrupt PUBLISH_STATE.json, revoked, or tree_revoked.
        u_state = resolve_u_local_dir_state(u_local_dir, lock_already_held=True)
        if not u_state["ok"] or u_state["payload_dir"] is None:
            return None
        if u_local_part_revoked(u_state["publish_state"], "tree"):
            return None
        payload_dir = Path(u_state["payload_dir"])
        if resolved != (payload_dir / "TREE_NEXT.md").resolve():
            return None
        urep_p = payload_dir / "U_REPORT.json"
        pub_meta_p = payload_dir / "PUBLISH_META.json"

        # 2. Strict live U-Local receipt check (S2): status in (ok, degraded), lane == "live", matching run_id
        udoc = _read_json_safe(urep_p)
        if not isinstance(udoc, dict):
            return None
        if udoc.get("status") not in ("ok", "degraded"):
            return None
        if str(udoc.get("lane") or "").strip().lower() != "live":
            return None
        u_rid = str(udoc.get("run_id") or "").strip()
        if not u_rid or u_rid != run_id_name:
            return None
        summary = udoc.get("tech_memory_summary")
        agent_gate = None
        if isinstance(summary, dict) and summary.get("mode_requested") == "agent":
            agent_gate = udoc.get("agent_tree_verification")
            if (
                summary.get("mode_effective") != "agent"
                or summary.get("fallback_used") is not False
                or not isinstance(agent_gate, dict)
                or agent_gate.get("ok") is not True
                or any(
                    not isinstance(agent_gate.get(gate), dict) or agent_gate[gate].get("ok") is not True
                    for gate in ("g2", "g5", "authority")
                )
            ):
                return None

        # 3. Strict publication authorization check (S2): same-run authorization via PUBLISH_META or tree_next_handoff.json
        pmeta = _read_json_safe(pub_meta_p)
        if isinstance(pmeta, dict):
            p_rid = str(pmeta.get("run_id") or "").strip()
            if p_rid and p_rid != run_id_name:
                return None
            if pmeta.get("publish_authorized") is False:
                return None
        handoff_p = _find_matching_handoff_file(root_res, run_id_name, resolved)
        pub_auth_ok = bool(
            (isinstance(pmeta, dict) and pmeta.get("publish_authorized") is True)
            or (handoff_p is not None)
        )
        if not pub_auth_ok:
            return None

        # 4. Strict authoritative JUDGE.json identity & line check (S3): no loose tokens, no foreign line, no contradiction
        judge_json = _read_json_safe(judge_json_p)
        if not isinstance(judge_json, dict):
            return None
        judge_task = str(judge_json.get("task") or "").strip().lower()
        if judge_task != line_low:
            return None
        if line_low == "kaggle":
            k_judge = judge_json.get("kaggle")
            if not isinstance(k_judge, dict):
                return None
            j_comp = str(k_judge.get("competition") or "").strip().lower()
        else:
            d_judge = judge_json.get("darvin")
            if not isinstance(d_judge, dict):
                return None
            j_comp = str(d_judge.get("slug") or "").strip().lower()
        if not j_comp or j_comp != comp_low:
            return None

        # Verify public metadata (PUBLISH_META / U_REPORT) does not contradict JUDGE.json or carry a foreign line
        u_task = str(udoc.get("task") or "").strip().lower()
        if u_task and u_task != line_low:
            return None
        u_comp = _normalize_target_identity(udoc.get("competition"), line_low)
        if u_comp is not None and u_comp != comp_low:
            return None
        if isinstance(pmeta, dict):
            p_line = str(pmeta.get("line") or "").strip().lower()
            if p_line and p_line != line_low:
                return None
            for pk in ("competition", "target_slug", "target_id"):
                pv = _normalize_target_identity(pmeta.get(pk), line_low)
                if (line_low == "darvin" and pk == "target_id" and pmeta.get(pk)
                        and pmeta[pk] == (expected_ruler or {}).get("target_id")):
                    continue  # A manifest target ID can differ from its canonical slug.
                if pv is not None and pv != comp_low:
                    return None

        # 5. Strict ruler check against authoritative JUDGE.json & expected startpoint contract (S3)
        src_metric = ""
        src_type = ""
        if line_low == "kaggle":
            src_ruler = extract_kaggle_ruler_spec(judge_json.get("kaggle"))
            src_metric = src_ruler["metric"]
            src_type = src_ruler["competition_type"]
            if isinstance(pmeta, dict):
                pm_metric = str(pmeta.get("metric") or "").strip().lower()
                pm_type = str(pmeta.get("competition_type") or "").strip().lower()
                pm_split = str(pmeta.get("fixed_split") or "").strip()
                if pm_metric and src_metric and pm_metric != src_metric:
                    return None
                if pm_type and src_type and pm_type != src_type:
                    return None
                if pm_split and src_ruler["fixed_split"] and pm_split != src_ruler["fixed_split"]:
                    return None
            exp_r = expected_ruler if isinstance(expected_ruler, dict) else {}
            if not _rulers_compatible(src_ruler, exp_r):
                return None
        elif agent_gate is not None:
            src_metric = str(d_judge.get("metric") or "").strip().lower()
            expected_metric = str((expected_ruler or {}).get("metric") or "").strip().lower()
            if expected_metric and src_metric != expected_metric:
                return None

        # 6. Safe published_at parsing (G5): skip bad candidate instead of crashing scan
        pub_ts = 0.0
        if isinstance(pmeta, dict) and pmeta.get("published_at") is not None:
            try:
                pub_ts = float(pmeta["published_at"])
            except (ValueError, TypeError):
                return None

        # 7. ONLY NOW (after all identity, authorization, sealed, and ruler checks pass) read TREE_NEXT.md bytes!
        if resolved.is_symlink() or not resolved.is_file():
            return None
        st = resolved.stat()
        if agent_gate is not None and not (0 < st.st_size <= _AGENT_TREE_MAX_BYTES and agent_gate.get("size_bytes") == st.st_size):
            return None
        raw_bytes = resolved.read_bytes()
        if not raw_bytes.strip():
            return None
        digest = hashlib.sha256(raw_bytes).hexdigest() if line_low == "darvin" or agent_gate else None
        if line_low == "darvin" and (
            not handoff_p or (_read_json_safe(handoff_p) or {}).get("tree_next_sha256") != digest
        ):
            return None
        if agent_gate is not None and digest != agent_gate.get("tree_sha256"):
            return None

        fp_paths: List[Path] = [resolved, run_json_p, judge_json_p, urep_p]
        if pub_meta_p.is_file() and not pub_meta_p.is_symlink():
            fp_paths.append(pub_meta_p)
        cur_ptr = u_state.get("current_pointer")
        if cur_ptr is not None and Path(cur_ptr).is_file() and not Path(cur_ptr).is_symlink():
            fp_paths.append(Path(cur_ptr))
        if handoff_p is not None:
            fp_paths.append(handoff_p)

        return {
            "path": resolved,
            "run_id": run_id_name,
            "source_label": str(resolved.relative_to(root_res)),
            "mtime": st.st_mtime,
            "published_at": pub_ts if pub_ts > 0 else st.st_mtime,
            "size_bytes": st.st_size,
            "metric": src_metric or None,
            "competition_type": src_type or None,
            "sealed": True,
            "agent_tree_verified": agent_gate is not None,
            "t0_promotion_action": udoc.get("t0_promotion_action"),
            "fingerprinted_paths": fp_paths,
            "validation_spec": {
                "path": str(resolved),
                "output_root": str(root_res),
                "competition": comp_low,
                "line": line_low,
                "expected_ruler": dict(expected_ruler) if isinstance(expected_ruler, dict) else None,
            },
        }
    except (OSError, ValueError, TypeError):
        return None
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


def discover_published_trees(
    *,
    competition: str,
    comp_tokens: Sequence[str] = (),
    output_root: Path,
    gen2_state_dir: Path,
    gen2_runs: Sequence[Dict[str, Any]] = (),
    line: str = "kaggle",
    expected_metric: Optional[str] = None,
    expected_target_id: Optional[str] = None,
    expected_competition_type: Optional[str] = None,
    expected_fixed_split: Optional[str] = None,
    expected_contract_doc: Optional[Dict[str, Any]] = None,
    agent_only: bool = False,
) -> List[Dict[str, Any]]:
    """List eligible published trees without selecting one.

    Filters strictly by exact line, canonical competition ID, sealed producer `RUN.json` (`phase=="sealed"` &
    `writer_exited_at`), `U_REPORT.json` (`lane=="live"`), same-run publication authorization, and authoritative
    `JUDGE.json` ruler match against the chosen startpoint's contract. Never falls back to legacy `TREE.md`.
    """
    _ = comp_tokens  # Intentionally unused: substring token matching is forbidden (S3)
    if isinstance(expected_contract_doc, dict) and expected_contract_doc:
        expected_ruler = extract_kaggle_ruler_spec(expected_contract_doc)
    else:
        expected_ruler = {
            "competition": (competition or "").strip().lower(),
            "metric": str(expected_metric or "").strip().lower(),
            "target_id": expected_target_id,
            "competition_type": str(expected_competition_type or "").strip().lower(),
            "fixed_split": str(expected_fixed_split or "").strip(),
        }

    u_dirs: List[Path] = []
    if output_root.is_dir():
        u_dirs.extend(output_root.glob("*/u-local"))
    root_res = output_root.resolve()
    for r in gen2_runs:
        if not isinstance(r, dict):
            continue
        rdir_raw = str(r.get("run_dir") or "").strip()
        if not rdir_raw:
            continue
        rdir = _safe_resolve_under(Path(rdir_raw), [root_res], expect="dir")
        if rdir is not None and rdir.parent == root_res:
            u_cand = rdir / "u-local"
            if u_cand.is_dir() and not u_cand.is_symlink():
                u_dirs.append(u_cand)

    unique_paths: Dict[str, Path] = {}
    seen_u_dirs: set[str] = set()
    for u_dir in u_dirs:
        if u_dir.is_symlink() or not u_dir.is_dir():
            continue
        try:
            u_key = str(u_dir.resolve())
        except OSError:
            continue
        if u_key in seen_u_dirs:
            continue
        seen_u_dirs.add(u_key)
        u_state = resolve_u_local_dir_state(u_dir)
        if not u_state["ok"] or u_state["payload_dir"] is None:
            continue
        cand = Path(u_state["payload_dir"]) / "TREE_NEXT.md"
        resolved = _safe_resolve_under(cand, [root_res], expect="file")
        if resolved is not None:
            unique_paths[str(resolved)] = resolved

    entries = []
    for fp in unique_paths.values():
        entry = verify_published_tree_next_candidate(
            fp=fp,
            output_root=root_res,
            gen2_state_dir=gen2_state_dir,
            competition=competition,
            line=line,
            expected_ruler=expected_ruler,
        )
        if entry is None or (agent_only and not entry["agent_tree_verified"]):
            continue
        entries.append(entry)
    return sorted(entries, key=lambda e: (e["published_at"], e["mtime"]), reverse=True)


def discover_latest_published_tree_next(**kwargs) -> Optional[Dict[str, Any]]:
    return next(iter(discover_published_trees(**kwargs)), None)


def resolve_effective_kaggle_tree_path(
    *,
    start_mode: str,
    resume_target: Optional[Dict[str, Any]],
    target_tree_path: Optional[Any],
    kaggle_output_root: Path,
    kaggle_memory_dir: Path,
) -> Optional[Path]:
    """Validate and return the effective read-only tree file for Kaggle preflight/launch."""
    out_res = kaggle_output_root.resolve()
    if start_mode == "resume":
        if resume_target is None or not resume_target.get("run_dir"):
            return None
        rdir = _safe_resolve_under(Path(str(resume_target["run_dir"])), [out_res], expect="dir")
        if rdir is None:
            return None
        # S4: Resume may ONLY use the resumed run's own frozen `<run_dir>/public-config/TREE.md`!
        frozen_tp = _safe_resolve_under(rdir / "public-config" / "TREE.md", [rdir / "public-config"], expect="file")
        return frozen_tp

    if not target_tree_path:
        return None
    tp = _safe_resolve_under(Path(str(target_tree_path)), [out_res], expect="file")
    if tp is None:
        return None
    try:
        rel_parts = tp.relative_to(out_res).parts
    except ValueError:
        return None
    if is_valid_u_local_artifact_rel_parts(rel_parts, "TREE_NEXT.md"):
        return tp
    return None


def resolve_kaggle_tree_for_preflight(
    *,
    start_mode: str,
    tree_enabled: bool,
    tree_enabled_explicit: bool = True,
    competition: str,
    contract_doc: Optional[Dict[str, Any]],
    resume_target: Optional[Dict[str, Any]],
    target_tree_path: Optional[Any],
    kaggle_output_root: Path,
    kaggle_memory_dir: Path,
    gen2_state_dir: Path,
    gen2_runs: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Single source of truth for Kaggle tree resolution shared by preview, checks, fingerprints, profile & start_run.

    - `resume` (S4): strictly uses `<run_dir>/public-config/TREE.md`; fails closed if original run expected a tree
      but its frozen copy is missing; never falls back to mutable legacy `TREE.md` or newer `TREE_NEXT.md`.
    - `warm` / `greenfield` (S3): resolves published `TREE_NEXT.md` strictly against the chosen startpoint's
      `contract_doc` ruler (not the catalog's latest contract), and rejects arbitrary unvalidated external files.
    """
    out: Dict[str, Any] = {
        "tree_enabled": bool(tree_enabled),
        "path": None,
        "fingerprinted_paths": [],
        "validation_spec": None,
        "error": None,
    }
    if not tree_enabled:
        if start_mode == "resume" and resume_target is not None and resume_target.get("frozen_tree_missing"):
            out["error"] = "续跑目标原冻结策略启用了经验树，但轮内冻结副本 public-config/TREE.md 缺失（fail-closed 阻断，禁止借用外部可变树）。"
        return out

    if start_mode == "resume":
        if resume_target is None:
            out["error"] = "续跑目标缺失，无法解析冻结经验树。"
            return out
        if resume_target.get("frozen_tree_missing"):
            out["error"] = "续跑目标原冻结策略启用了经验树，但轮内冻结副本 public-config/TREE.md 缺失（fail-closed 阻断，禁止借用外部可变树）。"
            return out
        frozen_tp = resolve_effective_kaggle_tree_path(
            start_mode="resume",
            resume_target=resume_target,
            target_tree_path=None,
            kaggle_output_root=kaggle_output_root,
            kaggle_memory_dir=kaggle_memory_dir,
        )
        if frozen_tp is None:
            out["error"] = "续跑目标启用了经验树，但轮内冻结副本 public-config/TREE.md 不存在或非法（fail-closed 阻断）。"
            return out
        out["path"] = frozen_tp
        out["fingerprinted_paths"] = [frozen_tp]
        return out

    # Non-resume (warm / greenfield): discover/verify strictly against the selected startpoint's contract ruler!
    expected_ruler = extract_kaggle_ruler_spec(contract_doc) if isinstance(contract_doc, dict) and contract_doc else None
    # If caller explicitly attached a tree path that is NOT an eligible published TREE_NEXT.md, do not silently pass it through!
    if target_tree_path:
        cand = resolve_effective_kaggle_tree_path(
            start_mode=start_mode,
            resume_target=None,
            target_tree_path=target_tree_path,
            kaggle_output_root=kaggle_output_root,
            kaggle_memory_dir=kaggle_memory_dir,
        )
        if cand is not None:
            checked = verify_published_tree_next_candidate(
                fp=cand,
                output_root=kaggle_output_root,
                gen2_state_dir=gen2_state_dir,
                competition=competition,
                line="kaggle",
                expected_ruler=expected_ruler,
            )
            if checked is not None:
                out["path"] = checked["path"]
                out["fingerprinted_paths"] = list(checked.get("fingerprinted_paths") or [checked["path"]])
                out["validation_spec"] = checked.get("validation_spec")
                return out
    out["error"] = "请选择同赛题、同评测口径且已获发布许可的历史树。"
    return out


def populate_resume_original_tree_path(
    *,
    resume_target: Dict[str, Any],
    orig_profile: Optional[Dict[str, Any]],
    lp: Dict[str, Any],
    judge_json: Optional[Dict[str, Any]],
    locks: Dict[str, Any],
    line: str,
    kaggle_memory_dir: Path,
) -> None:
    """Capture original frozen tree state on resume strictly from `<run_dir>/public-config/TREE.md` (S4).

    Never falls back to mutable `memory/competitions/<comp>/TREE.md` or newer published `TREE_NEXT.md`.
    Records `original_tree_source_path` for reference, binds `original_tree_path` ONLY to the frozen copy
    inside `<run_dir>/public-config/TREE.md`, and sets `frozen_tree_missing=True` if a tree was originally
    enabled but its frozen copy is absent.
    """
    _ = (judge_json, kaggle_memory_dir)
    osp = orig_profile.get("startpoint") if (isinstance(orig_profile, dict) and isinstance(orig_profile.get("startpoint"), dict)) else {}
    sp_lp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}

    src_identity = osp.get("tree_path") or sp_lp.get("tree_path")
    if src_identity:
        resume_target["original_tree_source_path"] = str(src_identity)

    orig_enabled_val: Optional[bool] = None
    if "tree_enabled" in osp:
        orig_enabled_val = bool(osp.get("tree_enabled"))
    elif "tree_enabled" in sp_lp:
        orig_enabled_val = bool(sp_lp.get("tree_enabled"))
    elif "tree_enabled" in locks:
        orig_enabled_val = bool(locks.get("tree_enabled"))

    rdir_raw = resume_target.get("run_dir")
    frozen_copy: Optional[Path] = None
    if rdir_raw:
        rdir = Path(str(rdir_raw))
        cand = rdir / "public-config" / "TREE.md"
        if cand.is_file() and not cand.is_symlink():
            try:
                res = cand.resolve()
                if res.is_relative_to((rdir / "public-config").resolve()):
                    frozen_copy = res
            except OSError:
                frozen_copy = None

    if orig_enabled_val is False:
        resume_target["original_tree_path"] = None
        resume_target["frozen_tree_missing"] = False
        locks["tree_enabled"] = False
        return

    if frozen_copy is not None:
        resume_target["original_tree_path"] = str(frozen_copy)
        resume_target["frozen_tree_missing"] = False
        if orig_enabled_val is None:
            locks["tree_enabled"] = True
            locks.setdefault("tree_writeback_enabled", True)
        return

    # Frozen copy is missing!
    if orig_enabled_val is True or bool(src_identity):
        # Original run explicitly enabled/bound a tree, yet its frozen copy is missing -> fail-closed!
        resume_target["original_tree_path"] = None
        resume_target["frozen_tree_missing"] = True
        locks["tree_enabled"] = True
        return

    # Legacy run with tree_enabled unset AND no public-config/TREE.md -> originally had no tree; stay no-tree!
    resume_target["original_tree_path"] = None
    resume_target["frozen_tree_missing"] = False
    if line == "kaggle":
        locks["tree_enabled"] = False


LAUNCH_CFG_DIGEST_KEYS: Tuple[str, ...] = (
    "schema",
    "run_id",
    "attempt_id",
    "lane",
    "line",
    "task",
    "target_id",
    "target_slug",
    "tech_memory_mode",
    "explicit_prior_mode",
    "prior_u_local_dirs",
    "prior_sources",
    "frozen_tree_path",
    "frozen_tree_sha256",
    "frozen_memory_manifest_path",
    "frozen_memory_manifest_sha256",
    "auto_u_local",
    "save_assets",
    "update_tree_if_uncontested",
    "tree_writeback_reserved",
)
_LAUNCH_CFG_BOOL_KEYS = frozenset({
    "explicit_prior_mode",
    "auto_u_local",
    "save_assets",
    "update_tree_if_uncontested",
    "tree_writeback_reserved",
})


def _norm_opt_path(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    txt = str(raw).strip()
    if not txt:
        return None
    return os.path.normpath(os.path.abspath(txt))


def compute_launch_cfg_digest(doc: Dict[str, Any]) -> str:
    """Compute canonical 20-key SHA256 digest matching G1 trajectory-ops u_local_launch.json contract."""
    if not isinstance(doc, dict):
        raise ValueError("launch_context_not_dict")
    subset: Dict[str, Any] = {}
    for k in LAUNCH_CFG_DIGEST_KEYS:
        if k not in doc:
            raise ValueError(f"launch_context_missing_key:{k}")
        val = doc[k]
        if k in _LAUNCH_CFG_BOOL_KEYS:
            if not isinstance(val, bool):
                raise ValueError(f"launch_context_non_bool:{k}")
        elif k == "prior_u_local_dirs":
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError("launch_context_invalid_prior_u_local_dirs")
        elif k == "prior_sources":
            if val is not None and not isinstance(val, list):
                raise ValueError("launch_context_invalid_prior_sources")
        subset[k] = val
    raw = json.dumps(subset, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def ensure_gen_lock_file(meta_root: Path) -> Path:
    """Pre-create stable per-run `<run_dir>.meta/.u-local.gen.lock` (0600) without chmod'ing run_dir."""
    meta_root.mkdir(parents=True, exist_ok=True)
    lock_path = meta_root / ".u-local.gen.lock"
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        pass
    finally:
        os.close(fd)
    return lock_path


def build_u_local_launch_context(
    cfg: Dict[str, Any],
    *,
    launch_status: str = "pending_start",
) -> Dict[str, Any]:
    """Build canonical 0600 `u_local_launch.json` document from the exact same CFG as post_run_hook.py."""
    line = str(cfg.get("line") or "kaggle").strip().lower()
    task = str(cfg.get("task") or ("darvin" if line == "darvin" else ("traffic" if line == "research" else "kaggle"))).strip().lower()
    run_dir_norm = os.path.normpath(os.path.abspath(str(cfg["run_dir"])))
    meta_dir_norm = os.path.normpath(os.path.abspath(str(cfg["meta_dir"])))
    meta_root_norm = os.path.normpath(os.path.abspath(str(Path(run_dir_norm).parent / f"{Path(run_dir_norm).name}.meta")))
    gen_lock_norm = _norm_opt_path(cfg.get("gen_lock_path")) or os.path.normpath(os.path.join(meta_root_norm, ".u-local.gen.lock"))
    cand_dir_norm = _norm_opt_path(cfg.get("candidate_dir")) or os.path.normpath(os.path.join(meta_dir_norm, "u-local-candidate"))

    raw_priors = cfg.get("prior_u_local_dirs")
    prior_dirs_norm: List[str] = []
    if isinstance(raw_priors, list):
        for p in raw_priors:
            np = _norm_opt_path(p)
            if np is not None and np not in prior_dirs_norm:
                prior_dirs_norm.append(np)

    raw_prior_sources = cfg.get("prior_sources")
    prior_sources_norm: Optional[List[Dict[str, Any]]]
    if raw_prior_sources is None:
        prior_sources_norm = None
    elif isinstance(raw_prior_sources, list):
        prior_sources_norm = []
        for item in raw_prior_sources:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("source_id") or "").strip()
            parts = [str(pt) for pt in (item.get("parts") or []) if str(pt).strip()]
            uld = _norm_opt_path(item.get("u_local_dir"))
            prior_sources_norm.append({
                "source_id": sid,
                "parts": parts,
                "u_local_dir": uld,
            })
    else:
        prior_sources_norm = None

    frozen_tree_norm = _norm_opt_path(cfg.get("frozen_tree_path") if "frozen_tree_path" in cfg else cfg.get("tree_path"))
    frozen_tree_sha = _sha256_file_safe(Path(frozen_tree_norm)) if frozen_tree_norm else None
    frozen_man_norm = _norm_opt_path(cfg.get("frozen_memory_manifest_path"))
    frozen_man_sha = _sha256_file_safe(Path(frozen_man_norm)) if frozen_man_norm else None

    doc: Dict[str, Any] = {
        "schema": "u-local-launch-context-v1",
        "run_id": str(cfg["run_id"]),
        "attempt_id": str(cfg["attempt_id"]),
        "lane": str(cfg.get("lane") or "live"),
        "line": line,
        "task": task,
        "target_id": str(cfg.get("target_id") or ""),
        "target_slug": str(cfg.get("target_slug") or ""),
        "run_dir": run_dir_norm,
        "meta_dir": meta_dir_norm,
        "gen_lock_path": gen_lock_norm,
        "candidate_dir": cand_dir_norm,
        "tech_memory_mode": str(cfg.get("tech_memory_mode") or "agent"),
        "explicit_prior_mode": (
            bool(cfg["explicit_prior_mode"])
            if "explicit_prior_mode" in cfg
            else bool(cfg.get("explicit_memory_mode", False))
        ),
        "prior_u_local_dirs": prior_dirs_norm,
        "prior_sources": prior_sources_norm,
        "frozen_tree_path": frozen_tree_norm,
        "frozen_tree_sha256": frozen_tree_sha,
        "frozen_memory_manifest_path": frozen_man_norm,
        "frozen_memory_manifest_sha256": frozen_man_sha,
        "auto_u_local": bool(cfg.get("auto_u_local", False)),
        "save_assets": bool(cfg.get("save_assets", False)),
        "update_tree_if_uncontested": bool(cfg.get("update_tree_if_uncontested", False)),
        "tree_writeback_reserved": bool(cfg.get("tree_writeback_reserved", False)),
        "launch_status": str(launch_status),
    }
    doc["launch_cfg_digest"] = compute_launch_cfg_digest(doc)
    return doc


def update_u_local_launch_status(launch_ctx_path: Path, launch_status: str) -> bool:
    """Atomically update `launch_status` in `<meta_dir>/u_local_launch.json` (0600) preserving digest."""
    doc = _read_json_safe(launch_ctx_path)
    if doc is None:
        return False
    try:
        doc["launch_status"] = str(launch_status)
        _atomic_write_json_secure(launch_ctx_path, doc, mode=0o600)
        return True
    except (OSError, ValueError):
        return False


def build_u_local_publish_recovery_cmd(
    *,
    python_bin: str,
    candidate_dir: Path,
    launch_context_path: Path,
    exit_fact_path: Path,
    state_root: Path,
    run_dir: Path,
    handoff_dir: Path,
    allowed_prior_root: Optional[Path] = None,
    expected_generation_id: Optional[str] = None,
) -> List[str]:
    """Build exact v2 `u-local-publish` recovery CLI command (NEW-P0-4, zero model calls)."""
    cmd = [
        str(python_bin), "-B", "-m", "trajectory_ops.cli", "u-local-publish",
        "--candidate-dir", str(candidate_dir),
        "--launch-context", str(launch_context_path),
        "--exit-fact", str(exit_fact_path),
        "--state-root", str(state_root),
        "--run-dir", str(run_dir),
        "--handoff-dir", str(handoff_dir),
    ]
    if allowed_prior_root is not None:
        cmd.extend(["--allowed-prior-root", str(allowed_prior_root)])
    if expected_generation_id:
        cmd.extend(["--expected-generation-id", str(expected_generation_id)])
    return cmd


def compute_trajectory_ops_version_binding(tops_dir: Optional[Path]) -> Optional[Dict[str, str]]:
    """Compute exact content-bound version identity for a real trajectory-ops package directory."""
    if tops_dir is None:
        return None
    pkg_dir = Path(tops_dir) / "trajectory_ops"
    if not pkg_dir.is_dir() or pkg_dir.is_symlink():
        return None
    all_py = sorted(pkg_dir.glob("*.py"))
    if any(p.is_symlink() for p in all_py):
        return None
    py_files = [p for p in all_py if p.is_file()]
    if len(py_files) < 3 or not (pkg_dir / "cli.py").is_file() or (pkg_dir / "cli.py").is_symlink():
        return None
    h = hashlib.sha256()
    for p in py_files:
        try:
            h.update(f"{p.name}\0".encode("utf-8"))
            h.update(p.read_bytes())
            h.update(b"\0")
        except OSError:
            return None
    return {
        "u_local_contract_version": "v2",
        "package_sha256": h.hexdigest(),
    }


def render_post_run_hook_script(cfg: Dict[str, Any]) -> str:
    """Render a thin, frozen-config, exact-version-bound systemd ExecStopPost hook.

    Delegates all v2 U-Local exit/generation/publish/receipt/alert logic to
    `trajectory_ops.cli post-run-hook` (single implementation in trajectory-ops),
    while keeping minimal fail-closed fallback, version-drift guard, and legacy CLI compat.
    """
    frozen_cfg = dict(cfg)
    if "bound_trajectory_ops" not in frozen_cfg and frozen_cfg.get("trajectory_ops_dir"):
        binding = compute_trajectory_ops_version_binding(Path(str(frozen_cfg["trajectory_ops_dir"])))
        if binding is not None:
            frozen_cfg["bound_trajectory_ops"] = binding
    cfg_json = json.dumps(frozen_cfg, ensure_ascii=False, indent=2)
    return f'''#!/usr/bin/env python3
"""Thin frozen ExecStopPost hook delegating to version-bound trajectory_ops.cli.

Never alters main process exit status, never depends on the running board,
NEVER clears existing verified trees on failure, and NEVER triggers online submission.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

CFG = json.loads({cfg_json!r})
TOTAL_BUDGET_SEC = 240.0


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{{os.getpid()}}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_alert(alerts_path: Path, event: dict) -> None:
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    lfd = os.open(str(alerts_path.parent / f".{{alerts_path.name}}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            fd = os.open(str(alerts_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\\n")
                fh.flush()
        finally:
            fcntl.flock(lfd, fcntl.LOCK_UN)
    finally:
        os.close(lfd)


def _pick_interpreter(preferred: str) -> str:
    for cand in (preferred, sys.executable, shutil.which("python3") or ""):
        if cand and Path(cand).is_file():
            return cand
    return sys.executable


def _inspect_loaded_pkg(py_bin: str, tops_dir: Path, env: dict, timeout_sec: float) -> tuple[str | None, str | None]:
    code = (
        "import importlib.util, json, pathlib; "
        "s = importlib.util.find_spec('trajectory_ops'); "
        "p = str(pathlib.Path(s.origin).parent) if (s and s.origin) else ''; "
        "print(json.dumps({{'pkg_dir': p}}))"
    )
    proc = subprocess.run(
        [str(py_bin), "-B", "-c", code],
        cwd=str(tops_dir), env=env, capture_output=True, text=True,
        timeout=max(1.0, min(5.0, timeout_sec)), check=False, shell=False,
    )
    if proc.returncode != 0:
        return None, None
    info = json.loads((proc.stdout or "").strip())
    raw_dir = str(info.get("pkg_dir") or "").strip()
    if not raw_dir:
        return None, None
    pkg_dir, exp_dir = Path(raw_dir), tops_dir / "trajectory_ops"
    if not pkg_dir.is_dir() or pkg_dir.is_symlink() or not exp_dir.is_dir() or exp_dir.is_symlink():
        return None, raw_dir
    if pkg_dir.resolve() != exp_dir.resolve():
        return None, raw_dir
    all_py = sorted(pkg_dir.glob("*.py"))
    if not (pkg_dir / "cli.py").is_file() or (pkg_dir / "cli.py").is_symlink() or any(p.is_symlink() for p in all_py):
        return None, raw_dir
    h = hashlib.sha256()
    for p in all_py:
        if p.is_file():
            h.update(f"{{p.name}}\\0".encode("utf-8"))
            h.update(p.read_bytes())
            h.update(b"\\0")
    return h.hexdigest(), str(pkg_dir)


def _probe_cli(py_bin: str, tops_dir: Path, env: dict, timeout_sec: float, *, has_launch_ctx: bool) -> tuple[str, dict | None, str | None]:
    try:
        bound = CFG.get("bound_trajectory_ops")
        actual_sha: str | None = None
        if isinstance(bound, dict):
            actual_sha, actual_dir = _inspect_loaded_pkg(py_bin, tops_dir, env, timeout_sec)
            if bound.get("package_sha256") and actual_sha != bound.get("package_sha256"):
                return "unknown", {{"u_local_contract_version": None, "cli_version": None, "package_sha256": actual_sha, "pkg_dir": actual_dir}}, "trajectory_ops_version_drifted"
        proc = subprocess.run(
            [str(py_bin), "-B", "-m", "trajectory_ops.cli", "capabilities"],
            cwd=str(tops_dir), env=env, capture_output=True, text=True,
            timeout=max(1.0, min(5.0, timeout_sec)), check=False, shell=False,
        )
        if proc.returncode == 2:
            if isinstance(bound, dict) and bound.get("u_local_contract_version") not in (None, "legacy"):
                return "unknown", {{"u_local_contract_version": "legacy", "cli_version": None, "package_sha256": actual_sha}}, "trajectory_ops_version_drifted"
            return "legacy", None, None
        if proc.returncode != 0:
            if not has_launch_ctx and not isinstance(bound, dict):
                try:
                    if "capabilities" not in (tops_dir / "trajectory_ops" / "cli.py").read_text(encoding="utf-8", errors="ignore"):
                        return "legacy", None, None
                except OSError:
                    pass
            return "unknown", None, "capabilities_probe_unknown"
        doc = json.loads((proc.stdout or "").strip())
        if not (isinstance(doc, dict) and doc.get("schema") == "trajectory-ops-capabilities-v1" and doc.get("u_local_contract_version") == "v2" and "u_local_shared_candidate_v2" in (doc.get("capabilities") or ())):
            return "unknown", None, "capabilities_probe_unknown"
        if not has_launch_ctx:
            return "unknown", None, "capabilities_probe_unknown"
        if isinstance(bound, dict):
            if bound.get("u_local_contract_version") and doc.get("u_local_contract_version") != bound.get("u_local_contract_version"):
                return "unknown", doc, "trajectory_ops_version_drifted"
            if bound.get("package_sha256") and doc.get("package_sha256") and doc.get("package_sha256") != bound.get("package_sha256"):
                return "unknown", doc, "trajectory_ops_version_drifted"
        return "shared_v2", doc, None
    except Exception:
        return "unknown", None, "capabilities_probe_unknown"


def _new_u_info(gen_proto: str, *, attempted: bool = False, contract_version: str | None = None, status: str = "skipped") -> dict:
    return {{
        "attempted": attempted, "engine": "trajectory_ops_scheme_a", "status": status,
        "contract_version": contract_version, "generation_protocol": gen_proto,
        "reused_candidate": False, "generation_id": None, "preserved_existing_generation": False,
        "publish_pending": False, "revoked": False, "u_local_dir": None, "dev_brief_next_path": None,
        "published_brief_path": None, "prior_u_local_dir": None, "prior_u_local_dirs": [], "tree_next_path": None,
        "tree_apply_status": "skipped", "save_assets": bool(CFG.get("save_assets", True) and CFG.get("auto_u_local")),
        "assets_status": "skipped",
    }}


def _emit_receipt_and_alert(meta_dir: Path, exit_meta: dict, u_local_info: dict, *, version_drift: dict | None = None) -> None:
    receipt = {{
        "schema": "rsi-post-run-receipt-v1", "attempt_id": CFG["attempt_id"], "run_id": CFG["run_id"],
        "status": exit_meta["status"], "phase": exit_meta["phase"],
        "u_local_contract_version": u_local_info.get("contract_version"),
        "generation_protocol": u_local_info.get("generation_protocol"),
        "publish_pending": bool(u_local_info.get("publish_pending", False)),
        "reused_candidate": bool(u_local_info.get("reused_candidate", False)),
        "generation_id": u_local_info.get("generation_id"),
        "preserved_existing_generation": bool(u_local_info.get("preserved_existing_generation", False)),
        "summary": {{"enabled": bool(CFG.get("auto_u_local")), "status": u_local_info["status"]}},
        "tree_writeback": {{"enabled": bool(CFG.get("update_tree_if_uncontested")), "status": u_local_info["tree_apply_status"]}},
        "save_assets": {{"enabled": bool(CFG.get("save_assets", True) and CFG.get("auto_u_local")), "status": u_local_info["assets_status"]}},
        "notify": {{"enabled": bool(CFG.get("notify_on_complete")), "status": "sent" if CFG.get("notify_on_complete") else "skipped"}},
        "recorded_at": round(time.time(), 3),
    }}
    if version_drift is not None:
        receipt["version_binding_drift"] = version_drift
    _atomic_write(meta_dir / "post_run_receipt.json", receipt)
    if CFG.get("notify_on_complete"):
        event = {{
            "event_id": f"evt-{{uuid.uuid4().hex[:10]}}", "run_id": CFG["run_id"], "line": CFG["line"],
            "target_id": CFG["target_id"], "target_name": CFG["target_name"], "attempt_id": CFG["attempt_id"],
            "unit_name": CFG["unit_name"], "status": exit_meta["status"], "phase": exit_meta["phase"],
            "service_result": exit_meta["service_result"], "exit_code": exit_meta["exit_code"], "exit_status": exit_meta["exit_status"],
            "u_local": u_local_info, "created_at": round(time.time(), 3), "read": False,
        }}
        _atomic_write(meta_dir / "completion_event.json", event)
        if CFG.get("alerts_path"):
            _append_alert(Path(CFG["alerts_path"]), event)


def _has_existing_tree(pub_dir: Path) -> bool:
    if not pub_dir.is_dir() or pub_dir.is_symlink():
        return False
    ptr = pub_dir / "CURRENT.json"
    if ptr.exists() or ptr.is_symlink():
        if ptr.is_symlink() or not ptr.is_file():
            return False
        try:
            doc = json.loads(ptr.read_text(encoding="utf-8"))
            gid = doc.get("generation_id") if isinstance(doc, dict) else None
            if not (isinstance(doc, dict) and doc.get("schema") == "u-local-current-v1" and isinstance(gid, str) and gid and doc.get("generation_rel") == f"generations/{{gid}}"):
                return False
            t = pub_dir / "generations" / gid / "TREE_NEXT.md"
            return bool(t.is_file() and not t.is_symlink())
        except Exception:
            return False
    t = pub_dir / "TREE_NEXT.md"
    return bool(t.is_file() and not t.is_symlink())


def _pub_state_blocks_pending(pub_dir: Path) -> bool:
    ps = pub_dir / "PUBLISH_STATE.json"
    if not (ps.exists() or ps.is_symlink()):
        return False
    if ps.is_symlink() or not ps.is_file():
        return True
    try:
        doc = json.loads(ps.read_text(encoding="utf-8"))
    except Exception:
        return True
    if not isinstance(doc, dict) or doc.get("schema") != "post-run-publish-state-v1":
        return True
    return any(doc.get(k) is True for k in ("revoked", "tree_revoked", "pending_cancelled"))


def main() -> int:
    t0 = time.monotonic()
    try:
        run_dir, meta_dir = Path(CFG["run_dir"]), Path(CFG["meta_dir"])
        reuse_ef = os.environ.get("RSI_POST_RUN_HOOK_REUSE_EXIT_FACT") == "1"
        non_blocking = os.environ.get("RSI_POST_RUN_HOOK_NON_BLOCKING") == "1"
        svc_result, exit_code, exit_status = os.environ.get("SERVICE_RESULT", ""), os.environ.get("EXIT_CODE", ""), os.environ.get("EXIT_STATUS", "")
        priv_run = Path(CFG["state_root"]) / CFG["run_id"] / "RUN.json"
        phase, writer_exited_at, box_stopped = "unknown", None, None
        run_json_ok = bool(priv_run.is_file() and not priv_run.is_symlink())
        if run_json_ok:
            try:
                rd = json.loads(priv_run.read_text(encoding="utf-8"))
                phase, writer_exited_at = str(rd.get("phase") or "unknown"), rd.get("writer_exited_at")
                if isinstance(rd.get("box_stopped"), bool):
                    box_stopped = rd["box_stopped"]
            except Exception:
                pass
        launch_ctx_path = Path(CFG.get("launch_context_path") or (meta_dir / "u_local_launch.json"))
        exit_fact_path = Path(CFG.get("exit_fact_path") or (meta_dir / "u_local_exit.json"))
        has_launch_ctx = bool(launch_ctx_path.is_file() and not launch_ctx_path.is_symlink())
        launch_cfg_digest = CFG.get("launch_cfg_digest")
        if not launch_cfg_digest and has_launch_ctx:
            try:
                launch_cfg_digest = json.loads(launch_ctx_path.read_text(encoding="utf-8")).get("launch_cfg_digest")
            except Exception:
                pass
        verified_sealed = bool(run_json_ok and phase == "sealed" and bool(writer_exited_at))
        if reuse_ef:
            if exit_fact_path.is_symlink() or not exit_fact_path.is_file():
                return 0
            try:
                ef_existing = json.loads(exit_fact_path.read_text(encoding="utf-8"))
            except Exception:
                return 0
            if (
                not isinstance(ef_existing, dict)
                or ef_existing.get("schema") != "u-local-exit-fact-v1"
                or ef_existing.get("run_id") != CFG["run_id"]
                or ef_existing.get("attempt_id") != CFG["attempt_id"]
                or ef_existing.get("status") != "completed"
                or ef_existing.get("exit_ok") is not True
                or ef_existing.get("verified_sealed") is not True
                or not verified_sealed
                or (launch_cfg_digest and ef_existing.get("launch_cfg_digest") != launch_cfg_digest)
                or ef_existing.get("writer_exited_at") != writer_exited_at
            ):
                return 0
            svc_result = str(ef_existing.get("service_result") or "success")
            exit_code = str(ef_existing.get("exit_code") or "exited")
            exit_status = str(ef_existing.get("exit_status") or "0")
            exit_ok = True
            status = "completed"
        else:
            exit_ok = (svc_result == "success" and exit_status in ("", "0") and exit_code in ("", "exited"))
            status = "completed" if (exit_ok and verified_sealed) else ("stopped" if (exit_code == "killed" or exit_status in ("15", "SIGTERM", "143")) else "failed")
        exit_meta = {{"status": status, "phase": phase, "service_result": svc_result, "exit_code": exit_code, "exit_status": exit_status, "exit_ok": exit_ok, "verified_sealed": verified_sealed, "writer_exited_at": writer_exited_at, "box_stopped": box_stopped}}

        tops_dir = Path(CFG["trajectory_ops_dir"])
        py_bin = _pick_interpreter(str(CFG.get("python_path") or ""))
        cli_ready = bool((tops_dir / "trajectory_ops" / "cli.py").is_file() and Path(py_bin).is_file())
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{{tops_dir}}:{{env['PYTHONPATH']}}" if env.get("PYTHONPATH") else str(tops_dir)
        should_run = bool(status == "completed" and CFG.get("auto_u_local") is True and run_dir.is_dir() and cli_ready)

        gen_proto, caps, probe_err = ("unknown", None, None)
        if should_run:
            gen_proto, caps, probe_err = _probe_cli(py_bin, tops_dir, env, max(1.0, TOTAL_BUDGET_SEC - (time.monotonic() - t0)), has_launch_ctx=has_launch_ctx)

        # Primary v2 path: delegate ENTIRE exit/candidate/publish/receipt/alert lifecycle to trajectory_ops.cli post-run-hook
        if gen_proto == "shared_v2" and caps is not None and "u_local_post_run_hook_v1" in (caps.get("capabilities") or ()):
            rem = max(5.0, TOTAL_BUDGET_SEC - (time.monotonic() - t0))
            lock_wait = max(1.0, rem - 10.0)
            hook_cmd = [str(py_bin), "-B", "-m", "trajectory_ops.cli", "post-run-hook", "--config", "-", "--gen-lock-timeout-sec", f"{{lock_wait:.2f}}", "--total-budget-sec", f"{{rem:.2f}}"]
            if reuse_ef:
                hook_cmd.append("--reuse-existing-exit-fact")
            if non_blocking:
                hook_cmd.append("--non-blocking")
            try:
                proc = subprocess.run(
                    hook_cmd,
                    input=json.dumps(CFG, ensure_ascii=False), cwd=str(tops_dir), env=env, capture_output=True, text=True, timeout=rem, check=False, shell=False,
                )
                if proc.returncode == 0 and (reuse_ef or (meta_dir / "post_run_receipt.json").is_file()):
                    if reuse_ef and (proc.stdout or "").strip():
                        print((proc.stdout or "").strip())
                    return 0
                fail_reason = f"rc={{proc.returncode}}"
            except Exception as exc:
                fail_reason = f"error:{{type(exc).__name__}}"
            if not reuse_ef and not exit_fact_path.is_file():
                _atomic_write(exit_fact_path, {{"schema": "u-local-exit-fact-v1", "run_id": CFG["run_id"], "attempt_id": CFG["attempt_id"], "unit_name": CFG["unit_name"], "run_dir": os.path.normpath(os.path.abspath(str(run_dir))), "state_root": os.path.normpath(os.path.abspath(str(CFG["state_root"]))), **exit_meta, "generation_protocol": "shared_v2", "launch_cfg_digest": launch_cfg_digest, "recorded_at": round(time.time(), 3)}})
            cand_dir = Path(CFG.get("candidate_dir") or (meta_dir / "u-local-candidate"))
            u_fb = _new_u_info("shared_v2", attempted=True, contract_version="v2", status=fail_reason)
            u_fb["preserved_existing_generation"] = _has_existing_tree(run_dir / "u-local")
            u_fb["publish_pending"] = bool((cand_dir / "U_REPORT.json").is_file() and not _pub_state_blocks_pending(run_dir / "u-local"))
            _emit_receipt_and_alert(meta_dir, exit_meta, u_fb)
            return 0

        # Fallback / non-completed / older-v2 / drift path: always record u_local_exit.json first (never overwrite on reuse)
        if not reuse_ef:
            _atomic_write(exit_fact_path, {{"schema": "u-local-exit-fact-v1", "run_id": CFG["run_id"], "attempt_id": CFG["attempt_id"], "unit_name": CFG["unit_name"], "run_dir": os.path.normpath(os.path.abspath(str(run_dir))), "state_root": os.path.normpath(os.path.abspath(str(CFG["state_root"]))), **exit_meta, "generation_protocol": gen_proto, "launch_cfg_digest": launch_cfg_digest, "recorded_at": round(time.time(), 3)}})
        u_info = _new_u_info(gen_proto)
        version_drift = None

        if should_run:
            u_info["attempted"] = True
            explicit_prior = bool(CFG["explicit_prior_mode"]) if "explicit_prior_mode" in CFG else bool(CFG.get("explicit_memory_mode", False))
            output_root = Path(CFG["output_root"])
            prior_dirs = [str(Path(str(p)).resolve()) for p in (CFG.get("prior_u_local_dirs") or ()) if Path(str(p)).is_dir() and not Path(str(p)).is_symlink() and Path(str(p)).name == "u-local" and Path(str(p)).resolve().is_relative_to(output_root.resolve()) and Path(str(p)).resolve().parent != run_dir.resolve()]
            if not prior_dirs and not explicit_prior and CFG.get("tree_path"):
                src = Path(str(CFG["tree_path"]))
                src_u = src.parent.parent.parent if (src.parent.parent.name == "generations" and src.parent.parent.parent.name == "u-local") else (src.parent if src.parent.name == "u-local" else None)
                if src.name == "TREE_NEXT.md" and src_u is not None and src_u.is_relative_to(output_root.resolve()) and src_u.parent != run_dir:
                    prior_dirs = [str(src_u.resolve())]
            if prior_dirs:
                u_info["prior_u_local_dir"], u_info["prior_u_local_dirs"] = prior_dirs[0], list(prior_dirs)
            frozen_flags = (["--frozen-tree-path", str(CFG["tree_path"])] if (CFG.get("tree_path") and Path(str(CFG["tree_path"])).is_file()) else []) + (["--frozen-memory-manifest", str(CFG["frozen_memory_manifest_path"])] if (CFG.get("frozen_memory_manifest_path") and Path(str(CFG["frozen_memory_manifest_path"])).is_file()) else []) + ["--save-assets" if bool(CFG.get("save_assets", True)) else "--no-save-assets"]

            if gen_proto == "shared_v2" and caps is not None:
                # Older v2 CLI without `post-run-hook` subcommand -> invoke `u-local` v2 directly
                u_info["contract_version"] = "v2"
                cand_dir = Path(CFG.get("candidate_dir") or (meta_dir / "u-local-candidate"))
                glock = Path(CFG.get("gen_lock_path") or (run_dir.parent / f"{{run_dir.name}}.meta" / ".u-local.gen.lock"))
                glock.parent.mkdir(parents=True, exist_ok=True)
                os.close(os.open(str(glock), os.O_RDWR | os.O_CREAT, 0o600))
                rem = max(1.0, TOTAL_BUDGET_SEC - (time.monotonic() - t0))
                tech_mode = os.environ.get("TRAJECTORY_OPS_TECH_MEMORY_MODE", "").strip() or CFG["tech_memory_mode"]
                cmd = [str(py_bin), "-B", "-m", "trajectory_ops.cli", "u-local", "--run-id", str(CFG["run_id"]), "--state-root", str(CFG["state_root"]), "--lane", "live", "--tech-memory-mode", tech_mode, "--output-dir", str(cand_dir), "--launch-context", str(launch_ctx_path), "--exit-fact", str(exit_fact_path), "--gen-lock", str(glock), "--gen-lock-timeout-sec", f"{{max(1.0, rem - 10.0):.2f}}", "--total-budget-sec", f"{{rem:.2f}}", "--publish-run-dir", str(run_dir), "--publish-handoff-dir", str(meta_dir), "--attempt-id", str(CFG["attempt_id"]), *frozen_flags]
                for pd_s in prior_dirs:
                    cmd.extend(["--prior-u-local-dir", pd_s])
                if prior_dirs:
                    cmd.extend(["--allowed-prior-root", str(output_root.resolve())])
                cli_flags = set(caps.get("u_local_flags") or ())
                if explicit_prior:
                    cmd.append("--explicit-prior-mode")
                elif "--no-explicit-prior-mode" in cli_flags:
                    cmd.append("--no-explicit-prior-mode")
                try:
                    proc = subprocess.run(cmd, cwd=str(tops_dir), env=env, capture_output=True, text=True, timeout=max(5.0, rem), check=False, shell=False)
                    out_txt = (proc.stdout or "").strip()
                    cdoc = json.loads(out_txt[out_txt.find("{{"):]) if "{{" in out_txt else {{}}
                    pres = cdoc.get("publish_result") if isinstance(cdoc.get("publish_result"), dict) else {{}}
                    u_info["reused_candidate"], u_info["generation_id"] = bool(cdoc.get("reused_candidate")), cdoc.get("generation_id") or pres.get("generation_id")
                    if proc.returncode == 0 and pres.get("ok") is True:
                        u_info.update({{"status": str(cdoc.get("status") or pres.get("status") or "ok"), "u_local_dir": pres.get("u_local_dir") or str(run_dir / "u-local"), "dev_brief_next_path": pres.get("dev_brief_next_path"), "published_brief_path": pres.get("published_brief_path"), "tree_next_path": pres.get("tree_next_path"), "tree_apply_status": str(pres.get("tree_apply_status") or "skipped"), "assets_status": str(pres.get("assets_status") or "skipped"), "preserved_existing_generation": bool(pres.get("preserved_existing_generation")), "revoked": bool(pres.get("revoked")), "publish_pending": bool(pres.get("publish_pending", False))}})
                    else:
                        busy = bool(cdoc.get("lock_busy") is True or cdoc.get("blocked_reason") == "gen_lock_busy" or pres.get("error_code") == "gen_lock_busy_timeout")
                        blocked_p = _pub_state_blocks_pending(run_dir / "u-local")
                        rev_flag = bool(pres.get("revoked") or cdoc.get("revoked"))
                        pub_p = False if (rev_flag or blocked_p) else bool(pres["publish_pending"] if "publish_pending" in pres else (busy or (cand_dir / "U_REPORT.json").is_file()))
                        u_info.update({{"publish_pending": pub_p, "preserved_existing_generation": bool(pres.get("preserved_existing_generation")), "revoked": rev_flag}})
                        ec = pres.get("error_code") or cdoc.get("blocked_reason") or cdoc.get("error") or cdoc.get("reason")
                        u_info["status"] = f"blocked:{{ec}}" if ec else f"rc={{proc.returncode}}"
                except Exception as exc:
                    u_info.update({{"publish_pending": bool((cand_dir / "U_REPORT.json").is_file() and not _pub_state_blocks_pending(run_dir / "u-local")), "status": f"error:{{type(exc).__name__}}"}})
            elif gen_proto == "legacy":
                # Item #431 v2 §5 / P0-1: legacy hook publisher (back-copying revocation files & double-writing root brief) is retired.
                u_info.update({{"contract_version": "legacy", "status": "blocked:legacy_hook_publisher_retired", "preserved_existing_generation": _has_existing_tree(run_dir / "u-local")}})
            else:
                u_info.update({{"contract_version": "unknown", "status": f"blocked:{{probe_err or 'capabilities_probe_unknown'}}", "preserved_existing_generation": _has_existing_tree(run_dir / "u-local")}})
                if probe_err == "trajectory_ops_version_drifted" and isinstance(caps, dict):
                    version_drift = {{"bound": CFG.get("bound_trajectory_ops"), "actual": {{"u_local_contract_version": caps.get("u_local_contract_version"), "cli_version": caps.get("cli_version"), "package_sha256": caps.get("package_sha256")}}}}

        _emit_receipt_and_alert(meta_dir, exit_meta, u_info, version_drift=version_drift)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
