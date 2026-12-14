"""Published Scheme A `u-local/TREE_NEXT.md` discovery, ruler/sealed validation, and JSON write-ban helpers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_AGENT_TREE_MAX_BYTES = 12_288


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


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


def _sha256_file_safe(path: Path) -> Optional[str]:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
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
    if len(rel_parts) != 3 or rel_parts[1] != "u-local" or rel_parts[2] != "TREE_NEXT.md":
        return None
    if "work" in rel_parts or any(part.startswith(".") for part in rel_parts):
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
        urep_p = u_local_dir / "U_REPORT.json"
        pub_meta_p = u_local_dir / "PUBLISH_META.json"

        # 1. Strict sealed producer check (S2): require non-symlink RUN.json with phase=="sealed" AND truthy writer_exited_at
        run_json = _read_json_safe(run_json_p)
        if not isinstance(run_json, dict):
            return None
        r_phase = str(run_json.get("phase") or "").strip().lower()
        if r_phase != "sealed" or not bool(run_json.get("writer_exited_at")):
            return None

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

    candidates: List[Path] = []
    if output_root.is_dir():
        candidates.extend(output_root.glob("*/u-local/TREE_NEXT.md"))
    root_res = output_root.resolve()
    for r in gen2_runs:
        if not isinstance(r, dict):
            continue
        rdir_raw = str(r.get("run_dir") or "").strip()
        if not rdir_raw:
            continue
        rdir = _safe_resolve_under(Path(rdir_raw), [root_res], expect="dir")
        if rdir is not None and rdir.parent == root_res:
            cand = rdir / "u-local" / "TREE_NEXT.md"
            if cand.is_file() and not cand.is_symlink():
                candidates.append(cand)

    unique_paths: Dict[str, Path] = {}
    for cand in candidates:
        if cand.name != "TREE_NEXT.md":
            continue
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
    if len(rel_parts) == 3 and rel_parts[1] == "u-local" and rel_parts[2] == "TREE_NEXT.md":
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


def render_post_run_hook_script(cfg: Dict[str, Any]) -> str:
    """Render the fault-tolerant systemd ExecStopPost hook script for Item #114 Scheme A `trajectory-ops u-local`."""
    cfg_json = json.dumps(cfg, ensure_ascii=False, indent=2)
    return f'''#!/usr/bin/env python3
"""Controlled systemd ExecStopPost hook: Item #114 Scheme A `trajectory-ops u-local` + completion alert.

Never alters main process exit status, never blocks cleanup, and NEVER triggers any online submission.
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


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{{os.getpid()}}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{{os.getpid()}}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _append_alert(alerts_path: Path, event: dict) -> None:
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = alerts_path.parent / f".{{alerts_path.name}}.lock"
    lfd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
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


def _pick_py311_interpreter(preferred: str) -> str:
    for cand in (preferred, "/home/zengzhitao/miniconda3/bin/python3", shutil.which("python3") or ""):
        if cand and Path(cand).is_file():
            return cand
    return sys.executable


def main() -> int:
    try:
        svc_result = os.environ.get("SERVICE_RESULT", "")
        exit_code = os.environ.get("EXIT_CODE", "")
        exit_status = os.environ.get("EXIT_STATUS", "")
        run_dir = Path(CFG["run_dir"])
        meta_dir = Path(CFG["meta_dir"])
        priv_run_json = Path(CFG["state_root"]) / CFG["run_id"] / "RUN.json"
        phase = "unknown"
        writer_exited_at = None
        if priv_run_json.is_file():
            try:
                rdoc = json.loads(priv_run_json.read_text(encoding="utf-8"))
                phase = str(rdoc.get("phase") or "unknown")
                writer_exited_at = rdoc.get("writer_exited_at")
            except Exception:
                pass

        # Strict positive classification: completed requires ExecMainStatus == 0 AND existing non-symlink RUN.json with phase == "sealed" AND writer_exited_at!
        exit_ok = (svc_result == "success" and exit_status in ("", "0") and exit_code in ("", "exited"))
        run_json_valid = bool(priv_run_json.is_file() and not priv_run_json.is_symlink())
        verified_sealed = bool(run_json_valid and phase == "sealed" and bool(writer_exited_at))
        if exit_ok and verified_sealed:
            status = "completed"
        elif exit_code == "killed" or exit_status in ("15", "SIGTERM", "143"):
            status = "stopped"
        else:
            status = "failed"

        u_local_info = {{
            "attempted": False, "engine": "trajectory_ops_scheme_a", "status": "skipped",
            "u_local_dir": None, "dev_brief_next_path": None, "published_brief_path": None,
            "prior_u_local_dir": None, "prior_u_local_dirs": [], "tree_next_path": None,
            "tree_apply_status": "skipped", "save_assets": bool(CFG.get("save_assets", True) and CFG.get("auto_u_local")),
            "assets_status": "skipped",
        }}
        if status == "completed" and CFG.get("auto_u_local") and run_dir.is_dir():
            tops_dir = Path(CFG["trajectory_ops_dir"])
            py_bin = _pick_py311_interpreter(str(CFG.get("python_path") or ""))
            if (tops_dir / "trajectory_ops" / "cli.py").is_file() and Path(py_bin).is_file():
                u_local_info["attempted"] = True
                stage_out = meta_dir / f"u-local-stage-{{os.getpid()}}-{{uuid.uuid4().hex[:8]}}"
                pub_dir = run_dir / "u-local"
                pub_brief = run_dir / "DEV_BRIEF_NEXT.md"
                pub_lock_file = run_dir / ".u-local.publish.lock"

                def _clear_published_briefs() -> None:
                    for stale in (pub_dir / "DEV_BRIEF_NEXT.md", pub_dir / "TREE_NEXT.md", pub_brief):
                        if stale.exists() or stale.is_symlink():
                            try:
                                stale.unlink()
                            except OSError:
                                pass

                output_root = Path(CFG["output_root"])
                prior_dirs = []
                explicit_priors = CFG.get("prior_u_local_dirs") if isinstance(CFG.get("prior_u_local_dirs"), list) else []
                for raw_pd in explicit_priors:
                    p_cand = Path(str(raw_pd))
                    if p_cand.is_dir() and not p_cand.is_symlink() and p_cand.name == "u-local" and p_cand.is_relative_to(output_root.resolve()) and p_cand.parent != run_dir:
                        ps = str(p_cand.resolve())
                        if ps not in prior_dirs:
                            prior_dirs.append(ps)
                if not prior_dirs and not CFG.get("explicit_memory_mode"):
                    source = Path(CFG["tree_path"]) if CFG.get("tree_path") else None
                    prior_dir = (source.parent if source and source.name == "TREE_NEXT.md"
                                 and source.parent.name == "u-local" and source.is_relative_to(output_root.resolve())
                                 and source.parent.parent != run_dir else None)
                    if prior_dir is not None:
                        prior_dirs.append(str(prior_dir.resolve()))
                tech_mode = os.environ.get("TRAJECTORY_OPS_TECH_MEMORY_MODE", "").strip() or CFG["tech_memory_mode"]
                cmd = [
                    str(py_bin), "-B", "-m", "trajectory_ops.cli", "u-local",
                    "--run-id", str(CFG["run_id"]), "--output-dir", str(stage_out),
                    "--state-root", str(CFG["state_root"]), "--lane", "live",
                    "--tech-memory-mode", tech_mode,
                ]
                if prior_dirs:
                    for pd_s in prior_dirs:
                        cmd.extend(["--prior-u-local-dir", pd_s])
                    cmd.extend(["--allowed-prior-root", str(output_root.resolve())])
                    u_local_info["prior_u_local_dir"] = prior_dirs[0]
                    u_local_info["prior_u_local_dirs"] = list(prior_dirs)
                cli_src = ""
                try:
                    cli_src = (tops_dir / "trajectory_ops" / "cli.py").read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    cli_src = ""
                if "--explicit-prior-mode" in cli_src:
                    if CFG.get("explicit_memory_mode"):
                        cmd.append("--explicit-prior-mode")
                    if CFG.get("tree_path") and Path(str(CFG["tree_path"])).is_file():
                        cmd.extend(["--frozen-tree-path", str(CFG["tree_path"])])
                    if CFG.get("frozen_memory_manifest_path") and Path(str(CFG["frozen_memory_manifest_path"])).is_file():
                        cmd.extend(["--frozen-memory-manifest", str(CFG["frozen_memory_manifest_path"])])
                    cmd.append("--save-assets" if bool(CFG.get("save_assets", True)) else "--no-save-assets")
                    if CFG.get("attempt_id"):
                        cmd.extend(["--attempt-id", str(CFG["attempt_id"])])

                env = dict(os.environ)
                existing_pp = env.get("PYTHONPATH") or ""
                env["PYTHONPATH"] = f"{{tops_dir}}:{{existing_pp}}" if existing_pp else str(tops_dir)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(tops_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=240,  # Leave time for the CLI's 180 s Agent deadline and host fallback.
                        check=False,
                        shell=False,
                    )
                    report_file = stage_out / "U_REPORT.json"
                    stage_brief = stage_out / "DEV_BRIEF_NEXT.md"
                    report_doc = None
                    if report_file.is_file() and not report_file.is_symlink():
                        try:
                            report_doc = json.loads(report_file.read_text(encoding="utf-8"))
                        except Exception:
                            report_doc = None
                    brief_nonempty = bool(
                        stage_brief.is_file()
                        and not stage_brief.is_symlink()
                        and stage_brief.stat().st_size > 0
                    )
                    report_matches_run = bool(
                        isinstance(report_doc, dict)
                        and report_doc.get("status") in ("ok", "degraded")
                        and report_doc.get("lane") == "live"
                        and (not report_doc.get("run_id") or str(report_doc.get("run_id")) == str(CFG["run_id"]))
                    )
                    lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                    try:
                        fcntl.flock(lfd, fcntl.LOCK_EX)
                        if proc.returncode == 0 and report_matches_run and brief_nonempty:
                            judge_meta = {{}}
                            jp = Path(CFG["state_root"]) / CFG["run_id"] / "JUDGE.json"
                            try:
                                raw_jm = json.loads(jp.read_text(encoding="utf-8")) if (jp.is_file() and not jp.is_symlink()) else {{}}
                                judge_meta = raw_jm if isinstance(raw_jm, dict) else {{}}
                            except Exception:
                                pass
                            k_meta = judge_meta.get("kaggle") if isinstance(judge_meta.get("kaggle"), dict) else {{}}
                            d_meta = judge_meta.get("darvin") if isinstance(judge_meta.get("darvin"), dict) else {{}}
                            st_tn = stage_out / "TREE_NEXT.md"
                            tree_present = bool(st_tn.is_file() and not st_tn.is_symlink() and st_tn.stat().st_size > 0)
                            summary = report_doc.get("tech_memory_summary") or {{}}
                            agent_requested = summary.get("mode_requested") == "agent"
                            agent_gate = report_doc.get("agent_tree_verification") or {{}}
                            agent_verified = (
                                tree_present and agent_requested and summary.get("mode_effective") == "agent"
                                and agent_gate.get("ok") is True
                            )
                            pub_auth = bool(
                                tree_present and CFG.get("update_tree_if_uncontested") and CFG.get("tree_writeback_reserved")
                                and (not agent_requested or agent_verified)
                            )
                            save_assets_auth = bool(CFG.get("save_assets", True) and CFG.get("auto_u_local"))
                            pub_meta = {{
                                "schema": "u-local-publish-meta-v1", "run_id": CFG["run_id"], "line": CFG["line"],
                                "target_id": CFG["target_id"], "target_slug": CFG["target_slug"], "competition": CFG["target_slug"],
                                "sealed": bool(verified_sealed), "phase": phase, "writer_exited_at": writer_exited_at,
                                "publish_authorized": pub_auth,
                                "save_assets": save_assets_auth,
                                "metric": k_meta.get("metric") or d_meta.get("metric"), "competition_type": k_meta.get("type"),
                                "round_id": k_meta.get("round_id"), "fixed_split": k_meta.get("fixed_split"),
                                "tree_next_present": tree_present,
                                "published_at": round(time.time(), 3),
                            }}
                            if not save_assets_auth:
                                u_local_info["assets_status"] = "disabled_by_policy"
                            else:
                                u_local_info["assets_status"] = "indexed" if (stage_out / "REUSABLE_ASSETS_MANIFEST.json").is_file() else "none"
                            _atomic_write(stage_out / "PUBLISH_META.json", pub_meta)
                            tmp_pub = run_dir / f".u-local.tmp.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            old_pub = run_dir / f".u-local.old.{{os.getpid()}}.{{uuid.uuid4().hex[:6]}}"
                            if tmp_pub.exists():
                                shutil.rmtree(tmp_pub, ignore_errors=True)
                            shutil.copytree(stage_out, tmp_pub, symlinks=False)
                            if pub_dir.exists():
                                os.replace(pub_dir, old_pub)
                            try:
                                os.replace(tmp_pub, pub_dir)
                            except Exception:
                                if old_pub.exists() and not pub_dir.exists():
                                    os.replace(old_pub, pub_dir)
                                raise
                            finally:
                                if old_pub.exists():
                                    shutil.rmtree(old_pub, ignore_errors=True)
                            _atomic_copy_file(pub_dir / "DEV_BRIEF_NEXT.md", pub_brief)

                            u_local_info["status"] = str(report_doc.get("status"))
                            u_local_info["u_local_dir"] = str(pub_dir)
                            u_local_info["dev_brief_next_path"] = str(pub_dir / "DEV_BRIEF_NEXT.md")
                            u_local_info["published_brief_path"] = str(pub_brief)
                            tree_next = pub_dir / "TREE_NEXT.md"
                            if tree_next.is_file() and not tree_next.is_symlink() and tree_next.stat().st_size > 0:
                                u_local_info["tree_next_path"] = str(tree_next)

                            if pub_auth:
                                handoff = {{
                                    "schema": "scheme-a-tree-next-handoff-v1", "run_id": CFG["run_id"], "line": CFG["line"],
                                    "target_id": CFG["target_id"], "target_slug": CFG["target_slug"],
                                    "sealed": bool(verified_sealed),
                                    "metric": pub_meta.get("metric"), "competition_type": pub_meta.get("competition_type"),
                                    "round_id": pub_meta.get("round_id"), "legacy_tree_path": CFG.get("tree_path"),
                                    "tree_next_path": str(tree_next) if u_local_info.get("tree_next_path") else None,
                                    "t0_promotion_path": str(pub_dir / "T0_PROMOTION.json") if (pub_dir / "T0_PROMOTION.json").is_file() else None,
                                    "u_report_path": str(pub_dir / "U_REPORT.json"),
                                    "note": "Scheme A preserves legacy TREE.md read-only and stages verified TREE_NEXT.md for next warm start.",
                                    "recorded_at": round(time.time(), 3),
                                }}
                                if CFG["line"] == "darvin":
                                    handoff["tree_next_sha256"] = hashlib.sha256(tree_next.read_bytes()).hexdigest()
                                _atomic_write(meta_dir / "tree_next_handoff.json", handoff)
                                u_local_info["tree_apply_status"] = "tree_next_staged_readonly"
                        else:
                            _clear_published_briefs()
                            blocked_reason = report_doc.get("blocked_reason") if isinstance(report_doc, dict) else None
                            u_local_info["status"] = f"blocked:{{blocked_reason}}" if blocked_reason else f"rc={{proc.returncode}}"
                    finally:
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                        os.close(lfd)
                except Exception as exc:
                    try:
                        lfd = os.open(str(pub_lock_file), os.O_RDWR | os.O_CREAT, 0o600)
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_EX)
                            _clear_published_briefs()
                        finally:
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                            os.close(lfd)
                    except OSError:
                        pass
                    u_local_info["status"] = f"error:{{type(exc).__name__}}"
                finally:
                    shutil.rmtree(stage_out, ignore_errors=True)

        post_receipt = {{
            "schema": "rsi-post-run-receipt-v1",
            "attempt_id": CFG["attempt_id"],
            "run_id": CFG["run_id"],
            "status": status,
            "phase": phase,
            "summary": {{"enabled": bool(CFG.get("auto_u_local")), "status": u_local_info["status"]}},
            "tree_writeback": {{"enabled": bool(CFG.get("update_tree_if_uncontested")), "status": u_local_info["tree_apply_status"]}},
            "save_assets": {{"enabled": bool(CFG.get("save_assets", True) and CFG.get("auto_u_local")), "status": u_local_info["assets_status"]}},
            "notify": {{"enabled": bool(CFG.get("notify_on_complete")), "status": "sent" if CFG.get("notify_on_complete") else "skipped"}},
            "recorded_at": round(time.time(), 3),
        }}
        _atomic_write(meta_dir / "post_run_receipt.json", post_receipt)

        if CFG.get("notify_on_complete"):
            event = {{
                "event_id": f"evt-{{uuid.uuid4().hex[:10]}}",
                "run_id": CFG["run_id"],
                "line": CFG["line"],
                "target_id": CFG["target_id"],
                "target_name": CFG["target_name"],
                "attempt_id": CFG["attempt_id"],
                "unit_name": CFG["unit_name"],
                "status": status,
                "phase": phase,
                "service_result": svc_result,
                "exit_code": exit_code,
                "exit_status": exit_status,
                "u_local": u_local_info,
                "created_at": round(time.time(), 3),
                "read": False,
            }}
            _atomic_write(meta_dir / "completion_event.json", event)
            if CFG.get("alerts_path"):
                _append_alert(Path(CFG["alerts_path"]), event)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
