"""Published Scheme A `u-local/TREE_NEXT.md` discovery, ruler/sealed validation, and JSON write-ban helpers."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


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
    """Return a non-empty reason when contract/profile JSON flags (or legacy rules.md) disable online submissions."""
    for label, doc in (("契约", contract_doc), ("profile", profile_doc)):
        if not isinstance(doc, dict):
            continue
        if doc.get("platform_submissions_disabled") is True or doc.get("online_submit_allowed") is False or doc.get("enable_platform") is False:
            reason = str(doc.get("platform_submissions_disabled_reason") or "").strip()
            return reason or f"{label}声明 platform_submissions_disabled=true / enable_platform=false"
        sub_block = doc.get("submission")
        if isinstance(sub_block, dict) and (
            sub_block.get("platform_submissions_disabled") is True
            or sub_block.get("online_submit_allowed") is False
            or sub_block.get("enable_platform") is False
        ):
            reason = str(sub_block.get("platform_submissions_disabled_reason") or "").strip()
            return reason or f"{label} submission 字段声明禁用线上平台提交"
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


def discover_latest_published_tree_next(
    *,
    competition: str,
    comp_tokens: Sequence[str],
    output_root: Path,
    gen2_state_dir: Path,
    gen2_runs: Sequence[Dict[str, Any]] = (),
    line: str = "kaggle",
    expected_metric: Optional[str] = None,
    expected_competition_type: Optional[str] = None,
    expected_fixed_split: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Discover the single latest verified published `u-local/TREE_NEXT.md` for warm start.

    Filters strictly by same competition/target + sealed source run + ruler/startpoint association.
    Never falls back to stale legacy `memory/competitions/<comp>/TREE.md`.
    """
    comp_low = (competition or "").strip().lower()
    exp_metric_low = str(expected_metric or "").strip().lower()
    exp_type_low = str(expected_competition_type or "").strip().lower()
    exp_split = str(expected_fixed_split or "").strip()

    candidates: List[Path] = []
    if output_root.is_dir():
        candidates.extend(output_root.glob("*/u-local/TREE_NEXT.md"))
    for r in gen2_runs:
        if not isinstance(r, dict):
            continue
        rdir_raw = str(r.get("run_dir") or "").strip()
        if not rdir_raw:
            continue
        rdir = _safe_resolve_under(Path(rdir_raw), [output_root], expect="dir")
        if rdir is not None and rdir.parent == output_root.resolve():
            cand = rdir / "u-local" / "TREE_NEXT.md"
            if cand.is_file():
                candidates.append(cand)

    root_res = output_root.resolve()
    valid_files: Dict[str, Path] = {}
    for cand in candidates:
        if cand.name != "TREE_NEXT.md":
            continue
        resolved = _safe_resolve_under(cand, [output_root], expect="file")
        if resolved is None:
            continue
        rel_parts = resolved.relative_to(root_res).parts
        if "work" in rel_parts or any(part.startswith(".") for part in rel_parts):
            continue
        if len(rel_parts) == 3 and rel_parts[1] == "u-local" and rel_parts[2] == "TREE_NEXT.md":
            valid_files[str(resolved)] = resolved

    def _matches_target_value(val: str) -> bool:
        s = (val or "").strip().lower()
        if not s:
            return False
        if s == comp_low or s == f"{line}:{comp_low}":
            return True
        if ":" in s and s.split(":", 1)[1] == comp_low:
            return True
        return any(tok in s for tok in comp_tokens)

    best_entry: Optional[Dict[str, Any]] = None
    best_rank: Tuple[float, float] = (-1.0, -1.0)

    for fp in valid_files.values():
        rel_parts = fp.relative_to(root_res).parts
        run_id_name = rel_parts[0]
        run_dir_p = root_res / run_id_name
        lock_p = run_dir_p / ".u-local.publish.lock"
        lock_fd: Optional[int] = None
        try:
            if lock_p.is_file() and not lock_p.is_symlink():
                lock_fd = os.open(str(lock_p), os.O_RDONLY)
                fcntl.flock(lock_fd, fcntl.LOCK_SH)
            if not fp.is_file() or fp.is_symlink() or not fp.read_bytes().strip():
                continue
            st = fp.stat()

            pub_meta_p = run_dir_p / "u-local" / "PUBLISH_META.json"
            pmeta = _read_json_safe(pub_meta_p) if (pub_meta_p.is_file() and not pub_meta_p.is_symlink()) else None
            urep_p = run_dir_p / "u-local" / "U_REPORT.json"
            udoc = _read_json_safe(urep_p) if (urep_p.is_file() and not urep_p.is_symlink()) else None
            priv_dir = gen2_state_dir / run_id_name
            run_json = _read_json_safe(priv_dir / "RUN.json") if (priv_dir / "RUN.json").is_file() else None
            judge_json = _read_json_safe(priv_dir / "JUDGE.json") if (priv_dir / "JUDGE.json").is_file() else None

            if isinstance(udoc, dict):
                u_rid = str(udoc.get("run_id") or "").strip()
                if (u_rid and u_rid != run_id_name) or udoc.get("status") not in (None, "ok", "degraded"):
                    continue
            if isinstance(pmeta, dict):
                p_rid = str(pmeta.get("run_id") or "").strip()
                if p_rid and p_rid != run_id_name:
                    continue

            meta_matched: Optional[bool] = None
            if isinstance(pmeta, dict):
                p_targets = [
                    str(pmeta.get("competition") or ""),
                    str(pmeta.get("target_slug") or ""),
                    str(pmeta.get("target_id") or ""),
                ]
                if any(x.strip() for x in p_targets):
                    meta_matched = any(_matches_target_value(x) for x in p_targets)
            if meta_matched is None and isinstance(udoc, dict):
                u_comp = str(udoc.get("competition") or udoc.get("task") or "").strip()
                if u_comp and u_comp.lower() not in ("kaggle", "darvin"):
                    meta_matched = _matches_target_value(u_comp)
            if meta_matched is None and isinstance(judge_json, dict):
                j_comp = str(
                    ((judge_json.get("kaggle") or {}).get("competition") if isinstance(judge_json.get("kaggle"), dict) else "")
                    or ((judge_json.get("darvin") or {}).get("slug") if isinstance(judge_json.get("darvin"), dict) else "")
                ).strip()
                if j_comp:
                    meta_matched = _matches_target_value(j_comp)
            if meta_matched is False or (meta_matched is None and not _matches_target_value(run_id_name)):
                continue

            is_sealed = False
            if isinstance(run_json, dict):
                r_phase = str(run_json.get("phase") or "").strip().lower()
                if r_phase == "sealed" or bool(run_json.get("writer_exited_at")):
                    is_sealed = True
                else:
                    continue
            else:
                if isinstance(pmeta, dict) and "sealed" in pmeta:
                    is_sealed = bool(pmeta.get("sealed"))
                elif isinstance(pmeta, dict) and str(pmeta.get("phase") or "").strip().lower() == "sealed":
                    is_sealed = True
                elif isinstance(udoc, dict) and udoc.get("status") in ("ok", "degraded"):
                    is_sealed = True
            if not is_sealed:
                continue

            k_judge = judge_json.get("kaggle") if isinstance(judge_json, dict) and isinstance(judge_json.get("kaggle"), dict) else {}
            src_metric = str(
                (pmeta.get("metric") if isinstance(pmeta, dict) else None)
                or k_judge.get("metric")
                or (udoc.get("metric") if isinstance(udoc, dict) else None)
                or ""
            ).strip().lower()
            src_type = str(
                (pmeta.get("competition_type") if isinstance(pmeta, dict) else None)
                or k_judge.get("type")
                or ""
            ).strip().lower()
            src_split = str(
                (pmeta.get("fixed_split") if isinstance(pmeta, dict) else None)
                or k_judge.get("fixed_split")
                or ""
            ).strip()
            if exp_metric_low and src_metric and src_metric != exp_metric_low:
                continue
            if exp_type_low and src_type and src_type != exp_type_low:
                continue
            if exp_split and src_split and src_split != exp_split:
                continue

            pub_ts = float(pmeta.get("published_at") or 0.0) if isinstance(pmeta, dict) else 0.0
            rank = (pub_ts if pub_ts > 0 else st.st_mtime, st.st_mtime)
            if rank > best_rank:
                best_rank = rank
                best_entry = {
                    "path": fp,
                    "run_id": run_id_name,
                    "source_label": str(fp.relative_to(root_res)),
                    "mtime": st.st_mtime,
                    "published_at": pub_ts if pub_ts > 0 else st.st_mtime,
                    "size_bytes": st.st_size,
                    "metric": src_metric or None,
                    "competition_type": src_type or None,
                    "sealed": True,
                }
        except OSError:
            continue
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
    return best_entry


def resolve_effective_kaggle_tree_path(
    *,
    start_mode: str,
    resume_target: Optional[Dict[str, Any]],
    target_tree_path: Optional[Any],
    kaggle_output_root: Path,
    kaggle_memory_dir: Path,
) -> Optional[Path]:
    """Validate and return the effective read-only tree file for Kaggle preflight/launch."""
    raw_tp = (
        resume_target.get("original_tree_path")
        if (start_mode == "resume" and resume_target is not None and resume_target.get("original_tree_path"))
        else target_tree_path
    )
    if not raw_tp:
        return None
    tp = _safe_resolve_under(Path(str(raw_tp)), [kaggle_output_root, kaggle_memory_dir], expect="file")
    if tp is None:
        return None
    out_res = kaggle_output_root.resolve()
    try:
        rel_parts = tp.relative_to(out_res).parts
        valid_out_tree = (
            (len(rel_parts) == 3 and rel_parts[1] == "u-local" and rel_parts[2] == "TREE_NEXT.md")
            or (start_mode == "resume" and len(rel_parts) == 3 and rel_parts[1] == "public-config" and rel_parts[2] == "TREE.md")
        )
        if not valid_out_tree:
            return None
    except ValueError:
        pass
    return tp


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
    """Capture original frozen tree_path on resume without altering warm/greenfield behavior."""
    if isinstance(orig_profile, dict):
        osp = orig_profile.get("startpoint") if isinstance(orig_profile.get("startpoint"), dict) else {}
        if osp.get("tree_path"):
            resume_target["original_tree_path"] = str(osp["tree_path"])
            return
    sp_lp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}
    if sp_lp.get("tree_path"):
        resume_target["original_tree_path"] = str(sp_lp["tree_path"])
        return
    legacy_tree_unset = "tree_enabled" not in sp_lp and "tree_enabled" not in locks
    if not locks.get("tree_enabled") and not legacy_tree_unset:
        return
    rdir_raw = resume_target.get("run_dir")
    if rdir_raw and (Path(str(rdir_raw)) / "public-config" / "TREE.md").is_file():
        resume_target["original_tree_path"] = str((Path(str(rdir_raw)) / "public-config" / "TREE.md").resolve())
        if legacy_tree_unset:
            locks["tree_enabled"] = True
            locks.setdefault("tree_writeback_enabled", True)
        return
    if line == "kaggle" and isinstance(judge_json, dict) and isinstance(judge_json.get("kaggle"), dict):
        comp_legacy = str(judge_json["kaggle"].get("competition") or "").strip()
        if comp_legacy:
            legacy_tp = _safe_resolve_under(kaggle_memory_dir / comp_legacy / "TREE.md", [kaggle_memory_dir], expect="file")
            if legacy_tp is not None:
                resume_target["original_tree_path"] = str(legacy_tp)
                if legacy_tree_unset:
                    locks["tree_enabled"] = True
                    locks.setdefault("tree_writeback_enabled", True)
