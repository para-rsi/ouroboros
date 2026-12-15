"""Item #357 memory source discovery, multi-source binding resolution, same-ruler delivery selection, and T-merge adapter."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MEMORY_PARTS: Tuple[str, ...] = ("delivery", "brief", "tree", "materials", "skills")
MEMORY_DELIVERY_MODES: Tuple[str, ...] = ("manual", "best_selected")
_SAFE_MOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_LOWER_IS_BETTER_TOKENS = ("rmse", "mae", "mse", "loss", "log_loss", "logloss", "error", "pinball", "brier", "mape", "smape", "nll")


from board.io_utils import read_regular_json_dict as _read_json_safe
from board.launcher.store import _input_fingerprint as _safe_file_fingerprint
from board.tree_handoff import (
    resolve_u_local_dir_state,
    u_local_part_revoked,
    u_local_root_for_artifact,
)


def normalize_trusted_direction(raw_direction: Any) -> Optional[int]:
    """Normalize explicit trusted metric direction to +1 / -1, or None when missing/invalid.

    Never guesses direction from metric name substrings.
    """
    if isinstance(raw_direction, bool) or raw_direction is None:
        return None
    if isinstance(raw_direction, int) and raw_direction in (-1, 1):
        return raw_direction
    if isinstance(raw_direction, str):
        low_d = raw_direction.strip().lower()
        if low_d in ("-1", "min", "minimize", "lower", "lower_is_better", "down"):
            return -1
        if low_d in ("1", "+1", "max", "maximize", "higher", "higher_is_better", "up"):
            return 1
    return None


def _sanitize_mount_name(raw: str, fallback: str = "memory-ref") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.")
    if not cleaned or not _SAFE_MOUNT_RE.match(cleaned):
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", fallback).strip("-.") or "memory-ref"
    return cleaned[:64]


def probe_runner_memory_context_support(
    script_path: Optional[Path],
    *,
    workdir: Optional[Path] = None,
    line: str = "kaggle",
    lock_file: Optional[Path] = None,
) -> Dict[str, bool]:
    """Delegate memory/context capability lookup to unified `resolve_runner_capabilities`."""
    from board.launcher.host import resolve_runner_capabilities

    caps = resolve_runner_capabilities(
        script_path,
        workdir=workdir,
        line=line,
        lock_file=lock_file,
    )
    return {
        "supports_memory_v2": bool(caps["supports_memory_v2"]),
        "supports_context_reset": bool(caps["supports_context_reset"]),
    }


def _extract_public_lb_score(promo_doc: Dict[str, Any], u_report_doc: Optional[Dict[str, Any]]) -> Optional[float]:
    for doc in (promo_doc, u_report_doc or {}):
        if not isinstance(doc, dict):
            continue
        for key in ("public_lb_score", "public_lb_verified_score", "online_score"):
            val = doc.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        for nest_key in ("public_lb_verified", "online_score_verified", "promoted_candidate"):
            nest = doc.get(nest_key)
            if isinstance(nest, dict):
                for sub_k in ("score", "public_lb_score", "public_lb"):
                    val = nest.get(sub_k)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        return float(val)
    return None


def _build_u_local_delivery_info(
    *,
    run_id: str,
    run_dir: Path,
    gen2_state_dir: Path,
    line: str,
    target_metric: Optional[str],
    target_direction: Optional[int] = None,
    u_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read non-sensitive u-local promotion metadata without assuming missing artifacts exist."""
    st = u_state if u_state is not None else resolve_u_local_dir_state(run_dir / "u-local")
    if not st["ok"] or st["payload_dir"] is None:
        return {
            "available": False,
            "verified": False,
            "action": None,
            "candidate_id": None,
            "dev_score": None,
            "public_lb_score": None,
            "metric": target_metric,
            "direction": normalize_trusted_direction(target_direction),
            "ruler_id": None,
            "artifact_sha": None,
            "entry_sha256": None,
            "reason": (
                "该轮 u-local 当前代指针无效或损坏 (CURRENT.json)，已拒绝读取"
                if st.get("layout") == "generations_v1"
                else "该轮缺少 u-local/T0_PROMOTION.json，不可作为自动交付候选"
            ),
        }
    if u_local_part_revoked(st["publish_state"], "delivery"):
        return {
            "available": False,
            "verified": False,
            "action": None,
            "candidate_id": None,
            "dev_score": None,
            "public_lb_score": None,
            "metric": target_metric,
            "direction": normalize_trusted_direction(target_direction),
            "ruler_id": None,
            "artifact_sha": None,
            "entry_sha256": None,
            "reason": "该轮交付/可复用产物已被撤回 (PUBLISH_STATE)",
        }
    ulocal = Path(st["payload_dir"])
    promo = _read_json_safe(ulocal / "T0_PROMOTION.json")
    u_report = _read_json_safe(ulocal / "U_REPORT.json")
    if promo is None:
        return {
            "available": False,
            "verified": False,
            "action": None,
            "candidate_id": None,
            "dev_score": None,
            "public_lb_score": None,
            "metric": target_metric,
            "direction": normalize_trusted_direction(target_direction),
            "ruler_id": None,
            "artifact_sha": None,
            "entry_sha256": None,
            "reason": "该轮缺少 u-local/T0_PROMOTION.json，不可作为自动交付候选",
        }
    action = str(promo.get("action") or "").strip().lower() or None
    pc = promo.get("promoted_candidate") if isinstance(promo.get("promoted_candidate"), dict) else {}
    cand_id = str(pc.get("candidate_id") or "").strip() or None
    dev_score = pc.get("dev_score")
    if not isinstance(dev_score, (int, float)) or isinstance(dev_score, bool):
        prior_t0 = promo.get("prior_t0") if isinstance(promo.get("prior_t0"), dict) else {}
        pt_score = prior_t0.get("dev_score")
        dev_score = float(pt_score) if isinstance(pt_score, (int, float)) and not isinstance(pt_score, bool) else None
    else:
        dev_score = float(dev_score)
    metric = str(promo.get("metric") or pc.get("metric") or target_metric or "").strip() or None
    promo_dir = normalize_trusted_direction(promo.get("direction"))
    direction = promo_dir if promo_dir is not None else normalize_trusted_direction(target_direction)
    ruler_id = str(pc.get("ruler_id") or promo.get("semantic_ruler_id") or "").strip() or None
    art_sha = str(pc.get("artifact_sha") or "").strip() or None
    entry_sha = str(pc.get("entry_sha256") or "").strip() or None
    pub_lb = _extract_public_lb_score(promo, u_report)

    verified = False
    reason: Optional[str] = None
    if action == "promote":
        if not cand_id or dev_score is None or not art_sha or not entry_sha or not ruler_id:
            reason = "晋升记录缺少候选 ID / 完整哈希 / 标尺 ID，不可自动复用"
        elif line == "kaggle":
            promoted_dir = gen2_state_dir / run_id / "host" / "promoted" / cand_id
            if promoted_dir.exists() and not promoted_dir.is_symlink():
                verified = True
            else:
                # Host still re-verifies on preflight; surface honestly if missing locally.
                verified = False
                reason = f"宿主机缺失已封存晋升制品 ({cand_id[:14]})，不可自动切换为工作 T0"
        else:
            verified = True
    elif action == "pending_calibration":
        reason = "晋升状态为待校准 (pending_calibration)，禁止自动晋升"
    elif action == "keep_t0":
        reason = "该轮结论为保留原 T0 (keep_t0)，无新晋升交付"
    else:
        reason = f"晋升状态 {action or 'unknown'} 未获批准"

    return {
        "available": bool(verified),
        "verified": bool(verified),
        "action": action,
        "candidate_id": cand_id,
        "dev_score": dev_score,
        "public_lb_score": pub_lb,
        "metric": metric,
        "direction": direction,
        "ruler_id": ruler_id,
        "artifact_sha": art_sha,
        "entry_sha256": entry_sha,
        "reason": reason,
    }


def _match_run_to_target(run: Dict[str, Any], target: Dict[str, Any]) -> bool:
    if str(run.get("line") or "").lower() != str(target.get("line") or "").lower():
        return False
    slug = str(target.get("slug") or "").strip().lower()
    comp = str(run.get("competition") or "").strip().lower()
    rid = str(run.get("run_id") or "").strip().lower()
    if not slug:
        return False
    if comp == slug:
        return True
    if target.get("line") == "darvin":
        slug_norm = slug.replace("_", "").replace("-", "")
        comp_norm = comp.replace("_", "").replace("-", "")
        rid_norm = rid.replace("_", "").replace("-", "")
        return bool(slug_norm and (slug_norm in comp_norm or slug_norm in rid_norm))
    return False


def build_target_memory_sources(
    target: Dict[str, Any],
    *,
    gen2_runs: Sequence[Dict[str, Any]] = (),
    gen2_state_dir: Path,
    output_root: Path,
) -> List[Dict[str, Any]]:
    """Build unified, deduplicated, same-competition memory_sources for one target (never cross-competition)."""
    line = str(target.get("line") or "kaggle")
    target_metric = str(target.get("metric") or "").strip() or None
    target_direction = normalize_trusted_direction(target.get("direction"))
    startpoints = list(target.get("startpoints") or ())
    sp_ids_all = [str(sp["id"]) for sp in startpoints if sp.get("id")]
    sp_by_id = {str(sp["id"]): sp for sp in startpoints if sp.get("id")}
    trees = dict(target.get("trees") or {})
    briefs = list(target.get("briefs") or ())

    # Index handoffs by source_run so one run stays ONE source per v2 ("同一 run 只算一源")
    handoffs_by_run: Dict[str, Dict[str, Dict[str, Any]]] = {}
    plain_briefs_by_run: Dict[str, Dict[str, Any]] = {}
    for b in briefs:
        src_lbl = str(b.get("source_label") or "")
        run_id = src_lbl.split("/")[0].strip() if "/" in src_lbl else ""
        if not run_id:
            continue
        h = b.get("handoff")
        if isinstance(h, dict) and h.get("task"):
            task_sp_id = "task:" + str(h["task"])
            handoffs_by_run.setdefault(run_id, {})[task_sp_id] = {
                "handoff_id": str(b["id"]).removeprefix("handoff:"),
                "brief_id": str(b["id"]),
                "label": str(b.get("label") or h.get("label") or ""),
                "task_id": task_sp_id,
                "mount": _sanitize_mount_name(str(h.get("mount_name") or ""), fallback=f"handoff-{h['task']}"),
                "public_dir": str(h.get("public_dir") or ""),
                "skill_name": Path(str(h.get("skill") or "")).name if h.get("skill") else "",
                "skill_path": str(h.get("skill") or ""),
                "pins": dict(h.get("pins") or {}),
            }
        else:
            plain_briefs_by_run.setdefault(run_id, b)

    # Index Darvin sealed startpoints by run_id (if embedded in id like word-champ:<run_id>:<cand>)
    sealed_sp_by_run: Dict[str, Dict[str, Any]] = {}
    standalone_sealed_sps: List[Dict[str, Any]] = []
    if line == "darvin":
        for sp in startpoints:
            kind = str(sp.get("kind") or "")
            if kind in ("darvin_sealed_champion", "darvin_sealed_baseline"):
                parts = str(sp.get("id") or "").split(":")
                if kind == "darvin_sealed_champion" and len(parts) >= 3:
                    sealed_sp_by_run[parts[1]] = sp
                else:
                    standalone_sealed_sps.append(sp)

    sources_by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _add_or_get_run_source(run_id: str, *, run_dir: Optional[Path] = None, updated_at: Optional[float] = None) -> Dict[str, Any]:
        sid = f"run:{run_id}"
        if sid in sources_by_id:
            return sources_by_id[sid]
        rdir = run_dir if run_dir is not None else (output_root / run_id)
        brief = plain_briefs_by_run.get(run_id)
        tree = trees.get(run_id)
        sealed_sp = sealed_sp_by_run.get(run_id)
        h_map = handoffs_by_run.get(run_id, {})

        # Unified read-only U-Local resolution under publish LOCK_SH (P0-3 uniform revocation & P1-1 CURRENT.json fail-closed)
        u_state = resolve_u_local_dir_state(rdir / "u-local")
        u_pub_state = u_state["publish_state"]
        u_ptr_corrupt = bool(u_state["layout"] == "generations_v1" and not u_state["ok"])
        u_payload = Path(u_state["payload_dir"]) if (u_state["ok"] and u_state["payload_dir"] is not None) else None

        # 1. Brief part (uniform P0-3 revocation & P1-1 fail-closed CURRENT.json)
        brief_revoked = u_local_part_revoked(u_pub_state, "brief")
        raw_brief_path = str(brief["path"]) if (brief and brief.get("path") and Path(str(brief["path"])).is_file()) else None
        if raw_brief_path is None and u_payload is not None and not brief_revoked:
            cand_bp = u_payload / "DEV_BRIEF_NEXT.md"
            if cand_bp.is_file() and not cand_bp.is_symlink():
                raw_brief_path = str(cand_bp.resolve())
        brief_path = None if (u_ptr_corrupt or brief_revoked) else raw_brief_path
        brief_detail = {
            "available": bool(brief_path),
            "source_label": str((brief or {}).get("source_label") or f"{run_id}/u-local/DEV_BRIEF_NEXT.md") if brief_path else None,
            "size_bytes": int((brief or {}).get("size_bytes") or (Path(brief_path).stat().st_size if brief_path else 0)) if brief_path else 0,
            "brief_id": str((brief or {}).get("id") or "") if brief_path else None,
            "path": brief_path,
            "reason": (
                "该轮 u-local 当前代指针无效或损坏 (CURRENT.json)"
                if u_ptr_corrupt
                else (
                    "该轮结算单已被全局撤回/下架 (PUBLISH_STATE)"
                    if brief_revoked
                    else (None if brief_path else "该轮未写回 u-local/DEV_BRIEF_NEXT.md 结算单")
                )
            ),
        }

        # 2. Tree part (uniform P0-3 revocation & P1-1 fail-closed CURRENT.json)
        tree_revoked = u_local_part_revoked(u_pub_state, "tree")
        raw_tree_path = str(tree["path"]) if (tree and tree.get("path") and Path(str(tree["path"])).is_file()) else None
        tree_path = None if (u_ptr_corrupt or tree_revoked) else raw_tree_path
        tree_sp_ids = list(tree.get("startpoint_ids") or sp_ids_all) if tree_path else []
        tree_detail = {
            "available": bool(tree_path),
            "source_label": f"{run_id}/u-local/TREE_NEXT.md" if tree_path else None,
            "startpoint_ids": tree_sp_ids,
            "path": tree_path,
            "validation_spec": tree.get("validation_spec") if tree else None,
            "reason": (
                "该轮 u-local 当前代指针无效或损坏 (CURRENT.json)"
                if u_ptr_corrupt
                else (
                    "该轮经验树已被撤回/下架 (PUBLISH_STATE)"
                    if tree_revoked and raw_tree_path
                    else (None if tree_path else "该轮未写回已核准的 u-local/TREE_NEXT.md")
                )
            ),
        }

        # 3. Delivery part (sealed Darvin champion takes priority if present, else u-local T0_PROMOTION.json)
        if sealed_sp is not None:
            sc = sealed_sp.get("t0_dev_score")
            has_score = isinstance(sc, (int, float)) and not isinstance(sc, bool)
            sp_conflict = bool(
                sealed_sp.get("direction_conflict") is True
                or sealed_sp.get("direction_source") == "conflict"
            )
            raw_sp_dir = normalize_trusted_direction(sealed_sp.get("raw_direction"))
            sp_dir = raw_sp_dir if raw_sp_dir is not None else normalize_trusted_direction(sealed_sp.get("direction"))
            if sp_dir is None and not sp_conflict:
                sp_dir = target_direction
            deliv_detail = {
                "available": True,
                "verified": bool(has_score),
                "action": "sealed_champion",
                "candidate_id": sealed_sp.get("candidate_id"),
                "dev_score": float(sc) if has_score else None,
                "public_lb_score": None,
                "metric": sealed_sp.get("metric") or target_metric,
                "direction": sp_dir,
                "direction_source": sealed_sp.get("direction_source"),
                "direction_status": "conflict" if sp_conflict else ("trusted" if sp_dir is not None else "unknown"),
                "direction_conflict": sp_conflict,
                "ruler_id": f"darvin:{target.get('slug')}:{sealed_sp.get('metric') or target_metric}",
                "artifact_sha": sealed_sp.get("expected_sha256"),
                "entry_sha256": sealed_sp.get("expected_sha256"),
                "startpoint_id": sealed_sp.get("id"),
                "startpoint_path": sealed_sp.get("startpoint_path"),
                "receipt_path": sealed_sp.get("receipt_path"),
                "reason": None if has_score else "封存冠军缺少实测数字分，仅作显式验封入口，不参与自动排名",
            }
        else:
            deliv_detail = _build_u_local_delivery_info(
                run_id=run_id,
                run_dir=rdir,
                gen2_state_dir=gen2_state_dir,
                line=line,
                target_metric=target_metric,
                target_direction=target_direction,
                u_state=u_state,
            )

        # 4. Materials part (resolved active generation readonly_notes_bundle + per-startpoint handoff mount;
        # global revoke/invalid PUBLISH_STATE blocks materials; tree_revoked/assets_revoked alone do NOT!)
        mat_revoked = u_local_part_revoked(u_pub_state, "materials")
        notes_bundle_dir = (u_payload / "readonly_notes_bundle") if (u_payload is not None and not mat_revoked) else None
        base_materials: List[Dict[str, str]] = []
        if notes_bundle_dir is not None and notes_bundle_dir.is_dir() and not notes_bundle_dir.is_symlink():
            if any(notes_bundle_dir.iterdir()):
                base_materials.append({
                    "path": str(notes_bundle_dir.resolve()),
                    "mount": _sanitize_mount_name(f"notes-{run_id[-8:]}", fallback="notes-bundle"),
                    "label": f"{run_id}/u-local/readonly_notes_bundle",
                })
        handoff_mounts = [] if (u_ptr_corrupt or mat_revoked) else sorted({h["mount"] for h in h_map.values() if h.get("mount")})
        all_mount_labels = [m["mount"] for m in base_materials] + [m for m in handoff_mounts if m not in {x["mount"] for x in base_materials}]
        mat_detail = {
            "available": bool(base_materials or handoff_mounts),
            "mounts": all_mount_labels,
            "base_materials": base_materials,
            "reason": (
                "该轮 u-local 当前代指针无效或损坏 (CURRENT.json)"
                if u_ptr_corrupt
                else (
                    "该轮历史只读材料已被全局撤回/下架 (PUBLISH_STATE)"
                    if mat_revoked
                    else (None if (base_materials or handoff_mounts) else "该轮无可挂载的历史只读材料")
                )
            ),
        }

        # 5. Skills part (registered handoff skill per startpoint; blocked only on global revoke/invalid)
        skills_revoked = u_local_part_revoked(u_pub_state, "skills")
        skill_names = [] if (u_ptr_corrupt or skills_revoked) else sorted({h["skill_name"] for h in h_map.values() if h.get("skill_name")})
        skill_detail = {
            "available": bool(skill_names),
            "names": skill_names,
            "reason": None if skill_names else "该轮无登记的专用 Skill",
        }

        # Compatibility map per startpoint (ruler-strict for trees/handoffs)
        compat_map: Dict[str, Dict[str, Any]] = {}
        for sp_id in sp_ids_all:
            sp_obj = sp_by_id.get(sp_id) or {}
            tree_ok = bool(tree_path and (not tree_sp_ids or sp_id in tree_sp_ids))
            h_for_sp = h_map.get(sp_id)
            has_any_for_sp = bool(
                brief_path or tree_ok or deliv_detail.get("available") or base_materials or h_for_sp
            )
            reason = None
            if tree_path and not tree_ok:
                reason = "经验树评测口径与当前起点不同，不可跨尺带入树"
            elif not has_any_for_sp:
                reason = "该轮未写回结算/经验树且无可用历史材料"
            compat_map[sp_id] = {
                "compatible": True if (brief_path or tree_ok or deliv_detail.get("available") or base_materials or h_for_sp) else False,
                "tree_compatible": tree_ok,
                "handoff_available": bool(h_for_sp),
                "handoff_label": h_for_sp["label"] if h_for_sp else None,
                "handoff_mount": h_for_sp["mount"] if h_for_sp else None,
                "handoff_skill": h_for_sp["skill_name"] if h_for_sp else None,
                "reason": reason,
            }

        avail_parts: List[str] = []
        if deliv_detail.get("available"):
            avail_parts.append("delivery")
        if brief_detail["available"]:
            avail_parts.append("brief")
        if tree_detail["available"]:
            avail_parts.append("tree")
        if mat_detail["available"]:
            avail_parts.append("materials")
        if skill_detail["available"]:
            avail_parts.append("skills")

        label_bits = [run_id]
        if deliv_detail.get("dev_score") is not None:
            label_bits.append(f"DEV {deliv_detail['dev_score']:.5f}")
        if deliv_detail.get("public_lb_score") is not None:
            label_bits.append(f"LB {deliv_detail['public_lb_score']:.5f}")
        if deliv_detail.get("action") == "promote":
            label_bits.append("已晋升")
        elif deliv_detail.get("action") == "sealed_champion":
            label_bits.append("封存冠军")
        elif deliv_detail.get("action") == "pending_calibration":
            label_bits.append("待校准")
        elif deliv_detail.get("action") == "keep_t0":
            label_bits.append("保留原T0")
        if not brief_path and not tree_path and sealed_sp is None:
            label_bits.append("未写回u-local")

        kind = "sealed_startpoint" if (sealed_sp is not None and not brief_path and not tree_path) else (
            "u_local_run" if (brief_path or tree_path) else "completed_run"
        )
        ts = updated_at
        if ts is None and brief_path:
            try:
                ts = Path(brief_path).stat().st_mtime
            except OSError:
                ts = None

        src_obj = {
            "source_id": sid,
            "kind": kind,
            "run_id": run_id,
            "label": " · ".join(label_bits),
            "updated_at": round(float(ts), 3) if isinstance(ts, (int, float)) else None,
            "startpoint_ids": tree_sp_ids if tree_path else list(sp_ids_all),
            "compatible_by_startpoint": compat_map,
            "available_parts": avail_parts,
            "part_details": {
                "delivery": deliv_detail,
                "brief": brief_detail,
                "tree": tree_detail,
                "materials": mat_detail,
                "skills": skill_detail,
            },
            "handoff_by_startpoint": h_map,
        }
        sources_by_id[sid] = src_obj
        order.append(sid)
        return src_obj

    # Collect runs in deterministic order: briefs -> trees -> sealed Darvin champions -> completed gen2_runs
    for run_id in plain_briefs_by_run:
        _add_or_get_run_source(run_id)
    for run_id in trees:
        _add_or_get_run_source(run_id)
    for run_id in sealed_sp_by_run:
        _add_or_get_run_source(run_id)
    for r in gen2_runs:
        if not isinstance(r, dict) or not _match_run_to_target(r, target):
            continue
        rid = str(r.get("run_id") or "").strip()
        if not rid or f"run:{rid}" in sources_by_id:
            continue
        phase = str(r.get("phase") or "").lower()
        eff = str(r.get("effective_status") or "").lower()
        if eff == "running" and phase != "sealed":
            continue
        rdir = Path(str(r.get("run_dir") or (output_root / rid)))
        _add_or_get_run_source(rid, run_dir=rdir, updated_at=r.get("updated_at"))

    # Add standalone Darvin sealed baselines (e.g. PPT322 h4_e)
    for sp in standalone_sealed_sps:
        sp_id = str(sp["id"])
        sid = f"sp:{sp_id}"
        if sid in sources_by_id:
            continue
        sc = sp.get("t0_dev_score")
        has_score = isinstance(sc, (int, float)) and not isinstance(sc, bool)
        sp_dir = normalize_trusted_direction(sp.get("direction"))
        if sp_dir is None:
            sp_dir = target_direction
        deliv_detail = {
            "available": True,
            "verified": bool(has_score),
            "action": "sealed_baseline",
            "candidate_id": sp.get("candidate_id"),
            "dev_score": float(sc) if has_score else None,
            "public_lb_score": None,
            "metric": sp.get("metric") or target_metric,
            "direction": sp_dir,
            "ruler_id": f"darvin:{target.get('slug')}:{sp.get('metric') or target_metric}",
            "artifact_sha": sp.get("expected_sha256"),
            "entry_sha256": sp.get("expected_sha256"),
            "startpoint_id": sp_id,
            "baseline_manifest": sp.get("baseline_manifest"),
            "reason": None if has_score else "封存基线无实测数字分，不参与自动排名",
        }
        compat_map = {
            s: {"compatible": True, "tree_compatible": False, "handoff_available": False, "reason": None}
            for s in sp_ids_all
        }
        sources_by_id[sid] = {
            "source_id": sid,
            "kind": "sealed_startpoint",
            "run_id": None,
            "label": str(sp.get("label") or sp_id),
            "updated_at": None,
            "startpoint_ids": list(sp_ids_all),
            "compatible_by_startpoint": compat_map,
            "available_parts": ["delivery"],
            "part_details": {
                "delivery": deliv_detail,
                "brief": {"available": False, "source_label": None, "size_bytes": 0, "path": None, "reason": "封存基线不含结算简报"},
                "tree": {"available": False, "source_label": None, "startpoint_ids": [], "path": None, "reason": "封存基线不含发布经验树"},
                "materials": {"available": False, "mounts": [], "base_materials": [], "reason": "封存基线不含额外材料"},
                "skills": {"available": False, "names": [], "reason": "封存基线不含专用 Skill"},
            },
            "handoff_by_startpoint": {},
        }
        order.append(sid)

    return [sources_by_id[sid] for sid in order]


def sanitize_public_memory_sources(sources: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip host filesystem paths before sending memory_sources in GET /api/launcher/catalog."""
    out: List[Dict[str, Any]] = []
    for src in sources:
        pd = src.get("part_details") or {}
        deliv = dict(pd.get("delivery") or {})
        deliv.pop("receipt_path", None)
        deliv.pop("baseline_manifest", None)
        brief = {k: v for k, v in (pd.get("brief") or {}).items() if k != "path"}
        tree = {k: v for k, v in (pd.get("tree") or {}).items() if k not in ("path", "validation_spec")}
        mats = {k: v for k, v in (pd.get("materials") or {}).items() if k != "base_materials"}
        skills = dict(pd.get("skills") or {})
        h_pub = {
            sp_id: {
                "handoff_id": h.get("handoff_id"),
                "brief_id": h.get("brief_id"),
                "label": h.get("label"),
                "task_id": h.get("task_id"),
                "mount": h.get("mount"),
                "skill_name": h.get("skill_name"),
            }
            for sp_id, h in (src.get("handoff_by_startpoint") or {}).items()
        }
        out.append({
            "source_id": src["source_id"],
            "kind": src["kind"],
            "run_id": src.get("run_id"),
            "label": src["label"],
            "updated_at": src.get("updated_at"),
            "startpoint_ids": list(src.get("startpoint_ids") or ()),
            "compatible_by_startpoint": dict(src.get("compatible_by_startpoint") or {}),
            "available_parts": list(src.get("available_parts") or ()),
            "part_details": {
                "delivery": deliv,
                "brief": brief,
                "tree": tree,
                "materials": mats,
                "skills": skills,
            },
            "handoff_by_startpoint": h_pub,
        })
    return out


def _load_t_memory_merge(trajectory_ops_dir: Optional[Path]) -> Optional[Any]:
    """Dynamically import T's `trajectory_ops.memory_merge` module from `trajectory_ops_dir`."""
    if trajectory_ops_dir is not None and trajectory_ops_dir.is_dir():
        tops_str = str(trajectory_ops_dir.resolve())
        if tops_str not in sys.path:
            sys.path.insert(0, tops_str)
    try:
        return importlib.import_module("trajectory_ops.memory_merge")
    except Exception:
        return None


def merge_trees_via_t(
    sources: Sequence[Dict[str, Any]],
    *,
    expected_lane: str = "live",
    expected_task: Optional[str] = None,
    expected_ruler_id: Optional[str] = None,
    state_root: Optional[Path] = None,
    allowed_source_roots: Optional[Sequence[Path]] = None,
    trajectory_ops_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    allow_single_source_reuse: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Invoke T's authoritative `trajectory_ops.memory_merge.merge_memory_from_paths` (T/CONTRACT.md §1.1).

    Never re-implements merge logic in B; fails closed when multi-source merge is requested without T's module.
    """
    mod = _load_t_memory_merge(trajectory_ops_dir)
    if mod is None or not callable(getattr(mod, "merge_memory_from_paths", None)):
        tree_srcs = [s for s in sources if s.get("tree_path")]
        if len(tree_srcs) <= 1 and allow_single_source_reuse:
            if not tree_srcs:
                return {
                    "status": "empty",
                    "blocked_reason": None,
                    "mode": "empty",
                    "single_source_reuse": False,
                    "reuse_source_tree_path": None,
                    "tree_markdown": "",
                    "volumes": [],
                    "missing_items": [],
                    "conflicts": [],
                    "dedup_summary": {"total_raw_entries": 0, "unique_entries": 0, "dedup_merged_count": 0, "conflict_count": 0},
                    "manifest": None,
                    "backend": "single_source_direct",
                }, None
            only = tree_srcs[0]
            tp = Path(str(only["tree_path"]))
            txt = tp.read_text(encoding="utf-8", errors="replace") if tp.is_file() else ""
            return {
                "status": "ok",
                "blocked_reason": None,
                "mode": "single_source",
                "single_source_reuse": True,
                "reuse_source_tree_path": str(tp.resolve()) if tp.is_file() else str(tp),
                "tree_markdown": txt,
                "volumes": [],
                "missing_items": [],
                "conflicts": [],
                "dedup_summary": {"total_raw_entries": 0, "unique_entries": 0, "dedup_merged_count": 0, "conflict_count": 0},
                "manifest": None,
                "backend": "single_source_direct",
            }, None
        return None, "trajectory_ops_memory_merge_unavailable: 当前 trajectory-ops 缺少 memory_merge.merge_memory_from_paths，无法执行多源经验树合并"

    try:
        res = mod.merge_memory_from_paths(
            list(sources),
            expected_lane=expected_lane,
            expected_task=expected_task,
            expected_ruler_id=expected_ruler_id,
            state_root=state_root,
            allowed_source_roots=list(allowed_source_roots) if allowed_source_roots else None,
            output_dir=output_dir,
            allow_single_source_reuse=allow_single_source_reuse,
        )
    except Exception as exc:
        return None, f"memory_merge_error:{type(exc).__name__}:{str(exc)[:180]}"

    if not isinstance(res, dict):
        return None, "memory_merge_invalid_result"
    if res.get("status") == "blocked":
        reason = str(res.get("blocked_reason") or "blocked")
        return None, f"memory_merge_blocked:{reason}"
    out = dict(res)
    out["backend"] = "trajectory_ops.memory_merge.merge_memory_from_paths"
    return out, None


def materialize_merged_bundle_via_t(
    merged_bundle: Dict[str, Any],
    output_dir: Path,
    *,
    trajectory_ops_dir: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Atomically write TREE.md, volumes/vol_NNN.md, and MEMORY_MERGE_MANIFEST.json into output_dir."""
    mod = _load_t_memory_merge(trajectory_ops_dir)
    if mod is not None and callable(getattr(mod, "materialize_merged_memory", None)):
        try:
            mat = mod.materialize_merged_memory(merged_bundle, output_dir)
            if isinstance(mat, dict):
                return mat, None
        except Exception as exc:
            return None, f"materialize_merged_memory_failed:{exc}"

    # Pure atomic writer for an already-computed T merge result dict (never alters T's content/manifest!)
    output_dir.mkdir(parents=True, exist_ok=True)
    tree_path = output_dir / "TREE.md"
    tree_path.write_text(str(merged_bundle.get("tree_markdown") or ""), encoding="utf-8")
    vol_paths: List[str] = []
    for vol in merged_bundle.get("volumes") or ():
        rel = str(vol.get("path") or "").strip()
        if not rel or ".." in Path(rel).parts or Path(rel).is_absolute():
            return None, f"invalid_volume_rel_path:{rel}"
        vp = (output_dir / rel).resolve()
        if not vp.is_relative_to(output_dir.resolve()):
            return None, f"forbidden_volume_path:{rel}"
        vp.parent.mkdir(parents=True, exist_ok=True)
        vp.write_text(str(vol.get("content") or ""), encoding="utf-8")
        vol_paths.append(str(vp))
    manifest_path: Optional[Path] = None
    manifest_doc = merged_bundle.get("manifest")
    if isinstance(manifest_doc, dict):
        manifest_path = output_dir / "MEMORY_MERGE_MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "tree_path": str(tree_path.resolve()),
        "manifest_path": str(manifest_path.resolve()) if manifest_path is not None else None,
        "volume_paths": vol_paths,
        "reused_source": False,
    }, None


def resolve_memory_plan(
    *,
    target: Dict[str, Any],
    startpoint: Dict[str, Any],
    start_mode: str,
    memory_sources_req: Sequence[Dict[str, Any]],
    memory_delivery_mode: str = "manual",
    isolate_cache: bool = False,
    trajectory_ops_dir: Optional[Path] = None,
    merged_tree_output_path: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and resolve explicit #357 memory selection into profile.memory, execution memory_bindings & summary."""
    delivery_mode = str(memory_delivery_mode or "manual").strip()
    if delivery_mode not in MEMORY_DELIVERY_MODES:
        return None, f"invalid_memory_delivery_mode:{delivery_mode}"

    catalog_sources = list(target.get("memory_sources_internal") or ())
    src_by_id: Dict[str, Dict[str, Any]] = {}
    for s in catalog_sources:
        src_by_id[str(s["source_id"])] = s
        for _sp_k, _h_v in (s.get("handoff_by_startpoint") or {}).items():
            if isinstance(_h_v, dict) and _h_v.get("handoff_id"):
                src_by_id.setdefault(f"handoff:{_h_v['handoff_id']}", s)
    sp_id = str(startpoint.get("id") or "")
    line = str(target.get("line") or "kaggle")

    norm_sources: List[Dict[str, Any]] = []
    bindings: List[Dict[str, Any]] = []
    summary_sources: List[Dict[str, Any]] = []
    ordered_trees: List[Dict[str, Any]] = []
    ordered_briefs: List[Dict[str, Any]] = []
    prior_u_local_dirs: List[str] = []
    fingerprints: List[Dict[str, Any]] = []
    warnings: List[str] = []
    seen_sids: set[str] = set()
    used_mounts: set[str] = set()

    for entry in memory_sources_req:
        if not isinstance(entry, dict):
            return None, "invalid_memory_source_entry"
        sid = str(entry.get("source_id") or "").strip()
        if not sid or sid in seen_sids:
            return None, f"duplicate_or_empty_memory_source:{sid}"
        if sid not in src_by_id:
            return None, f"unknown_memory_source:{sid}"
        raw_parts = entry.get("parts")
        if not isinstance(raw_parts, list) or not raw_parts:
            return None, f"empty_memory_parts:{sid}"
        parts: List[str] = []
        for p in raw_parts:
            ps = str(p).strip()
            if ps not in MEMORY_PARTS:
                return None, f"invalid_memory_part:{ps}"
            if ps not in parts:
                parts.append(ps)
        seen_sids.add(sid)

        src = src_by_id[sid]
        pd = src.get("part_details") or {}
        compat = (src.get("compatible_by_startpoint") or {}).get(sp_id) or {}
        handoff = (src.get("handoff_by_startpoint") or {}).get(sp_id)

        binding: Dict[str, Any] = {"source_id": sid}
        if src.get("run_id"):
            binding["run_id"] = str(src["run_id"])
        bound_parts: List[str] = []
        missing_reasons: Dict[str, str] = {}

        if "brief" in parts:
            b_info = pd.get("brief") or {}
            if b_info.get("available") and b_info.get("path"):
                bp = Path(str(b_info["path"]))
                if bp.is_file() and not bp.is_symlink():
                    fp = _safe_file_fingerprint(bp)
                    if fp is None:
                        return None, f"memory_fingerprint_failed:{sid}:brief:{bp.name}"
                    binding["brief_path"] = str(bp.resolve())
                    ordered_briefs.append({"source_id": sid, "path": str(bp.resolve()), "label": b_info.get("source_label") or bp.name})
                    bound_parts.append("brief")
                    fingerprints.append(fp)
                    u_root_b = u_local_root_for_artifact(bp)
                    if u_root_b is not None:
                        p_dir = str(u_root_b.resolve())
                        if p_dir not in prior_u_local_dirs:
                            prior_u_local_dirs.append(p_dir)
                        cur_ptr = u_root_b / "CURRENT.json"
                        if cur_ptr.is_file() and not cur_ptr.is_symlink():
                            cfp = _safe_file_fingerprint(cur_ptr)
                            if cfp is None:
                                return None, f"memory_fingerprint_failed:{sid}:brief:CURRENT.json"
                            fingerprints.append(cfp)
                else:
                    return None, f"memory_brief_missing:{sid}"
            else:
                return None, f"memory_brief_unavailable:{sid}:{b_info.get('reason') or '无结算单'}"

        if "tree" in parts:
            t_info = pd.get("tree") or {}
            if not t_info.get("available") or not t_info.get("path"):
                return None, f"memory_tree_unavailable:{sid}:{t_info.get('reason') or '无已核准经验树'}"
            if not compat.get("tree_compatible", True):
                return None, f"memory_tree_ruler_mismatch:{sid}:经验树与当前起点评测口径不一致"
            tp = Path(str(t_info["path"]))
            if not tp.is_file() or tp.is_symlink():
                return None, f"memory_tree_missing:{sid}"
            fp = _safe_file_fingerprint(tp)
            if fp is None:
                return None, f"memory_fingerprint_failed:{sid}:tree:{tp.name}"
            binding["tree_path"] = str(tp.resolve())
            ordered_trees.append({
                "source_id": sid,
                "run_id": src.get("run_id"),
                "path": str(tp.resolve()),
                "source_label": t_info.get("source_label") or tp.name,
                "validation_spec": t_info.get("validation_spec"),
            })
            bound_parts.append("tree")
            fingerprints.append(fp)
            u_root_t = u_local_root_for_artifact(tp)
            if u_root_t is not None:
                p_dir = str(u_root_t.resolve())
                if p_dir not in prior_u_local_dirs:
                    prior_u_local_dirs.append(p_dir)
                cur_ptr = u_root_t / "CURRENT.json"
                if cur_ptr.is_file() and not cur_ptr.is_symlink():
                    cfp = _safe_file_fingerprint(cur_ptr)
                    if cfp is None:
                        return None, f"memory_fingerprint_failed:{sid}:tree:CURRENT.json"
                    fingerprints.append(cfp)

        if "materials" in parts:
            mat_entries: List[Dict[str, str]] = []
            for bm in (pd.get("materials") or {}).get("base_materials") or ():
                mp = Path(str(bm["path"]))
                if mp.is_dir() and not mp.is_symlink():
                    fp = _safe_file_fingerprint(mp)
                    if fp is None:
                        return None, f"memory_fingerprint_failed:{sid}:materials:{mp.name}"
                    mname = _sanitize_mount_name(bm["mount"])
                    if mname in used_mounts:
                        mname = _sanitize_mount_name(f"{mname}-{len(used_mounts)+1}")
                    used_mounts.add(mname)
                    mat_entries.append({"path": str(mp.resolve()), "mount": mname})
                    fingerprints.append(fp)
                    u_root_m = u_local_root_for_artifact(mp)
                    if u_root_m is not None:
                        cur_ptr = u_root_m / "CURRENT.json"
                        if cur_ptr.is_file() and not cur_ptr.is_symlink():
                            cfp = _safe_file_fingerprint(cur_ptr)
                            if cfp is None:
                                return None, f"memory_fingerprint_failed:{sid}:materials:CURRENT.json"
                            fingerprints.append(cfp)
            if handoff and handoff.get("public_dir"):
                hp = Path(str(handoff["public_dir"]))
                if hp.is_dir() and not hp.is_symlink():
                    fp = _safe_file_fingerprint(hp)
                    if fp is None:
                        return None, f"memory_fingerprint_failed:{sid}:materials:{hp.name}"
                    mname = _sanitize_mount_name(handoff["mount"])
                    if mname in used_mounts:
                        mname = _sanitize_mount_name(f"{mname}-{len(used_mounts)+1}")
                    used_mounts.add(mname)
                    mat_entries.append({"path": str(hp.resolve()), "mount": mname})
                    binding["handoff_id"] = str(handoff["handoff_id"])
                    fingerprints.append(fp)
            if not mat_entries:
                return None, f"memory_materials_unavailable:{sid}:当前起点下该来源无可用历史材料"
            binding["materials"] = mat_entries
            bound_parts.append("materials")

        if "skills" in parts:
            skill_paths: List[str] = []
            if handoff and handoff.get("skill_path"):
                sp_dir = Path(str(handoff["skill_path"]))
                if sp_dir.exists() and not sp_dir.is_symlink():
                    fp = _safe_file_fingerprint(sp_dir)
                    if fp is None:
                        return None, f"memory_fingerprint_failed:{sid}:skills:{sp_dir.name}"
                    skill_paths.append(str(sp_dir.resolve()))
                    binding["handoff_id"] = str(handoff["handoff_id"])
                    fingerprints.append(fp)
            if not skill_paths:
                return None, f"memory_skills_unavailable:{sid}:当前起点下该来源无登记专用 Skill"
            binding["skills"] = skill_paths
            bound_parts.append("skills")

        if "delivery" in parts:
            d_info = pd.get("delivery") or {}
            if d_info.get("available"):
                binding["delivery"] = {
                    "candidate_id": d_info.get("candidate_id"),
                    "artifact_sha": d_info.get("artifact_sha"),
                    "entry_sha256": d_info.get("entry_sha256"),
                    "dev_score": d_info.get("dev_score"),
                    "metric": d_info.get("metric"),
                    "direction": normalize_trusted_direction(d_info.get("direction")),
                    "ruler_id": d_info.get("ruler_id"),
                }
                if d_info.get("startpoint_id"):
                    binding["delivery"]["startpoint_id"] = d_info["startpoint_id"]
                if d_info.get("startpoint_path"):
                    binding["delivery"]["startpoint_path"] = d_info["startpoint_path"]
                if d_info.get("receipt_path"):
                    binding["delivery"]["receipt_path"] = d_info["receipt_path"]
                bound_parts.append("delivery")
            else:
                missing_reasons["delivery"] = str(d_info.get("reason") or "该来源无已验证可复用交付")
                warnings.append(f"{sid} 交付不可用：{missing_reasons['delivery']}")

        effective_sid = f"handoff:{binding['handoff_id']}" if binding.get("handoff_id") else sid
        if effective_sid != sid and effective_sid in seen_sids:
            return None, f"duplicate_or_empty_memory_source:{effective_sid}"
        seen_sids.add(effective_sid)
        binding["source_id"] = effective_sid
        if ordered_trees and ordered_trees[-1]["source_id"] == sid:
            ordered_trees[-1]["source_id"] = effective_sid
        if ordered_briefs and ordered_briefs[-1]["source_id"] == sid:
            ordered_briefs[-1]["source_id"] = effective_sid
        src_by_id.setdefault(effective_sid, src)

        norm_sources.append({"source_id": effective_sid, "parts": parts})
        bindings.append(binding)
        summary_sources.append({
            "source_id": effective_sid,
            "run_id": src.get("run_id"),
            "label": src.get("label"),
            "parts": parts,
            "bound_parts": bound_parts,
            "missing_reasons": missing_reasons,
        })

    # Resolve best same-ruler verified delivery using ONLY trusted direction (+1/-1), never guessing!
    base_score = startpoint.get("t0_dev_score")
    base_has_score = isinstance(base_score, (int, float)) and not isinstance(base_score, bool)
    base_metric = str(startpoint.get("metric") or target.get("metric") or "").strip().lower()

    sp_dir_src = str(startpoint.get("direction_source") or "").strip().lower()
    tgt_dir_src = str(target.get("direction_source") or "").strip().lower()
    sp_dir = normalize_trusted_direction(startpoint.get("direction"))
    tgt_dir = normalize_trusted_direction(target.get("direction"))

    direction: Optional[int] = None
    direction_status = "unknown"
    direction_warning: Optional[str] = None

    if sp_dir_src == "conflict" or tgt_dir_src == "conflict":
        direction = None
        direction_status = "conflict"
        direction_warning = str(
            startpoint.get("direction_warning")
            or target.get("direction_warning")
            or "赛题方向声明与锁文件存在冲突，已关闭自动择优"
        )
    elif sp_dir is not None and tgt_dir is not None and sp_dir != tgt_dir:
        direction = None
        direction_status = "conflict"
        direction_warning = f"起点方向 ({sp_dir}) 与赛题方向 ({tgt_dir}) 冲突，已关闭自动择优"
    elif sp_dir is not None:
        direction = sp_dir
        direction_status = "trusted"
    elif tgt_dir is not None:
        direction = tgt_dir
        direction_status = "trusted"
    elif line == "darvin":
        receipt_dirs: set[int] = set()
        for entry in norm_sources:
            if "delivery" not in entry["parts"]:
                continue
            d_info = (src_by_id[entry["source_id"]].get("part_details") or {}).get("delivery") or {}
            if not d_info.get("verified"):
                continue
            d_metric = str(d_info.get("metric") or "").strip().lower()
            if base_metric and d_metric and d_metric != base_metric:
                continue
            dd = normalize_trusted_direction(d_info.get("direction"))
            if dd is not None:
                receipt_dirs.add(dd)
        if len(receipt_dirs) == 1:
            direction = next(iter(receipt_dirs))
            direction_status = "trusted"
        elif len(receipt_dirs) > 1:
            direction = None
            direction_status = "conflict"
            direction_warning = "多个同尺回执的 direction 冲突，已关闭自动择优"
        else:
            direction = None
            direction_status = "unknown"
            direction_warning = str(
                startpoint.get("direction_warning")
                or target.get("direction_warning")
                or "缺少可信 direction 声明（任务/起点/同尺回执均无），已关闭自动择优"
            )
    else:
        direction = None
        direction_status = "unknown"
        direction_warning = str(
            startpoint.get("direction_warning")
            or target.get("direction_warning")
            or "缺少可信 direction 声明（赛题契约与 VALIDATION_LOCK 均未提供），已关闭自动择优"
        )

    if direction is not None and delivery_mode == "best_selected":
        for entry in norm_sources:
            if "delivery" not in entry["parts"]:
                continue
            d_info = (src_by_id[entry["source_id"]].get("part_details") or {}).get("delivery") or {}
            if not d_info.get("verified"):
                continue
            d_metric = str(d_info.get("metric") or "").strip().lower()
            if base_metric and d_metric and d_metric != base_metric:
                continue
            if d_info.get("direction_conflict") is True or d_info.get("direction_source") == "conflict":
                direction = None
                direction_status = "conflict"
                direction_warning = f"交付来源 {entry['source_id']} 存在方向声明冲突，已关闭自动择优"
                break
            dd = normalize_trusted_direction(d_info.get("direction"))
            if dd is not None and dd != direction:
                direction = None
                direction_status = "conflict"
                direction_warning = f"交付来源 {entry['source_id']} 的方向 ({dd}) 与当前任务方向冲突，已关闭自动择优"
                break

    delivery_resolution: Dict[str, Any] = {
        "source_id": None,
        "startpoint_id": sp_id,
        "candidate_id": startpoint.get("candidate_id"),
        "dev_score": float(base_score) if base_has_score else None,
        "public_lb_score": None,
        "fallback_to_startpoint": True,
        "reason": "手动起点模式，沿用所选起点代码 (T0)",
    }
    selected_darvin_startpoint_id: Optional[str] = None
    delivery_mode_auto_downgraded = False

    if delivery_mode == "best_selected" and direction is None:
        delivery_mode = "manual"
        delivery_mode_auto_downgraded = True
        warn_msg = direction_warning or "缺少可信择优方向，已关闭自动择优并切换为手动起点（manual）"
        warnings.append(warn_msg)
        delivery_resolution["reason"] = f"已关闭自动择优并切换为手动起点 (manual)：{warn_msg}"
    elif delivery_mode == "best_selected" and direction is not None:
        eligible: List[Tuple[float, int, Dict[str, Any], Dict[str, Any]]] = []
        skipped_reasons: List[str] = []
        for idx, (entry, binding) in enumerate(zip(norm_sources, bindings)):
            if "delivery" not in entry["parts"]:
                continue
            sid = entry["source_id"]
            d_info = (src_by_id[sid].get("part_details") or {}).get("delivery") or {}
            if not d_info.get("verified"):
                skipped_reasons.append(f"{sid}: {d_info.get('reason') or '未通过验证'}")
                continue
            d_metric = str(d_info.get("metric") or "").strip().lower()
            if base_metric and d_metric and d_metric != base_metric:
                skipped_reasons.append(f"{sid}: 指标口径不同 ({d_metric} != {base_metric})")
                continue
            d_score = d_info.get("dev_score")
            if not isinstance(d_score, (int, float)) or isinstance(d_score, bool):
                skipped_reasons.append(f"{sid}: 缺少实测 DEV 数字分")
                continue
            rank_val = float(d_score) * float(direction)
            eligible.append((rank_val, idx, src_by_id[sid], d_info))

        if eligible:
            # Higher rank_val wins; tie breaks by selection order (smaller idx); baseline wins ties against equal score!
            eligible.sort(key=lambda item: (-item[0], item[1]))
            best_rank, _, best_src, best_d = eligible[0]
            base_rank = float(base_score) * float(direction) if base_has_score else None
            if base_rank is not None and best_rank <= base_rank:
                delivery_resolution = {
                    "source_id": None,
                    "startpoint_id": sp_id,
                    "candidate_id": startpoint.get("candidate_id"),
                    "dev_score": float(base_score),
                    "public_lb_score": None,
                    "fallback_to_startpoint": True,
                    "reason": f"当前起点保底 T0 ({base_score:.5f}) 不低于所选来源最优 ({best_src['source_id']} · {best_d['dev_score']:.5f})，保留原起点",
                }
            else:
                delivery_resolution = {
                    "source_id": best_src["source_id"],
                    "startpoint_id": best_d.get("startpoint_id") or sp_id,
                    "candidate_id": best_d.get("candidate_id"),
                    "dev_score": float(best_d["dev_score"]),
                    "public_lb_score": best_d.get("public_lb_score"),
                    "fallback_to_startpoint": False,
                    "reason": f"按同尺实测 DEV 选中 {best_src['source_id']}（{best_d['dev_score']:.5f}）",
                }
                if line == "darvin" and best_d.get("startpoint_id"):
                    selected_darvin_startpoint_id = str(best_d["startpoint_id"])
        else:
            why = "；".join(skipped_reasons[:3]) if skipped_reasons else "未勾选包含已验证交付的来源"
            delivery_resolution["reason"] = f"无合格同尺已验证交付（{why}），保留当前有效起点"

    # Merge multi-source trees strictly via T's merge_memory_from_paths (preserving volumes & MEMORY_MERGE_MANIFEST.json!)
    merged_tree_info: Dict[str, Any] = {
        "enabled": bool(ordered_trees),
        "source_count": len(ordered_trees),
        "source_ids": [t["source_id"] for t in ordered_trees],
        "conflict_count": 0,
        "conflicts": [],
        "volume_count": 0,
        "mode": "empty" if not ordered_trees else "single_source",
        "path": ordered_trees[0]["path"] if len(ordered_trees) == 1 else None,
        "memory_tree_path": None,
        "backend": "single_source" if len(ordered_trees) == 1 else "none",
    }
    merged_bundle: Optional[Dict[str, Any]] = None
    if len(ordered_trees) >= 1:
        t_sources_input: List[Dict[str, Any]] = []
        for entry, bnd in zip(norm_sources, bindings):
            src_meta = src_by_id[entry["source_id"]]
            d_meta = (src_meta.get("part_details") or {}).get("delivery") or {}
            t_item: Dict[str, Any] = {
                "source_id": entry["source_id"],
                "parts": list(entry["parts"]),
                "run_id": bnd.get("run_id"),
                "label": src_meta.get("label"),
                "source_kind": "run_u_local" if src_meta.get("kind") == "u_local_run" else "contract",
            }
            if bnd.get("tree_path"):
                t_item["tree_path"] = bnd["tree_path"]
                u_root_m = u_local_root_for_artifact(Path(str(bnd["tree_path"])))
                if u_root_m is not None:
                    t_item["u_local_dir"] = str(u_root_m.resolve())
            if bnd.get("brief_path"):
                t_item["brief_path"] = bnd["brief_path"]
            if bnd.get("materials"):
                t_item["materials"] = list(bnd["materials"])
            if d_meta.get("ruler_id"):
                t_item["ruler_id"] = d_meta["ruler_id"]
            t_sources_input.append(t_item)

        exp_ruler = next((s.get("ruler_id") for s in t_sources_input if s.get("ruler_id")), None)
        allowed_roots = [Path(target["output_root"])] if target.get("output_root") else None
        mres, merr = merge_trees_via_t(
            t_sources_input,
            expected_lane="live",
            expected_task=line,
            expected_ruler_id=exp_ruler,
            state_root=None,
            allowed_source_roots=allowed_roots,
            trajectory_ops_dir=trajectory_ops_dir,
            output_dir=merged_tree_output_path.parent if merged_tree_output_path is not None else None,
            allow_single_source_reuse=True,
        )
        if merr or mres is None:
            return None, merr or "memory_merge_failed"
        merged_bundle = mres
        if not mres.get("single_source_reuse") and mres.get("mode") in ("merged_single_file", "merged_chunked"):
            mat = mres.get("materialized") if isinstance(mres.get("materialized"), dict) else {}
            merged_tree_info.update({
                "mode": str(mres.get("mode") or "merged_single_file"),
                "conflict_count": len(mres.get("conflicts") or ()),
                "conflicts": list(mres.get("conflicts") or ()),
                "volume_count": len(mres.get("volumes") or ()),
                "path": mat.get("tree_path"),
                "memory_tree_path": mat.get("tree_path"),
                "manifest_path": mat.get("manifest_path"),
                "backend": mres.get("backend"),
            })
            if merged_tree_info["conflict_count"] > 0:
                warnings.append(f"多源经验树合并存在 {merged_tree_info['conflict_count']} 处同 ID 异文冲突，已原样保留出处待审阅")
            if merged_tree_info["volume_count"] > 0:
                warnings.append(f"多源合并树超过单卷上限，已拆分为 TREE.md 主索引 + {merged_tree_info['volume_count']} 个只读分卷 (volumes/)")
        else:
            reuse_p = mres.get("reuse_source_tree_path") or (ordered_trees[0]["path"] if ordered_trees else None)
            merged_tree_info.update({
                "mode": str(mres.get("mode") or "single_source"),
                "path": reuse_p,
                "memory_tree_path": None,
                "backend": mres.get("backend") or "single_source",
            })

    stripped_cache = (
        list(startpoint.get("carryover_mounts") or ()) + list(startpoint.get("stripped_carryover_mounts") or ())
        if isolate_cache
        else []
    )
    if line == "darvin" and isolate_cache:
        warnings.append("Darvin 当前无共享缓存挂载，仅记录 isolate_cache=true 标记")

    return {
        "memory": {"sources": norm_sources, "delivery_mode": delivery_mode},
        "memory_bindings": bindings,
        "memory_tree_path": merged_tree_info.get("memory_tree_path"),
        "effective_tree_path": merged_tree_info.get("path"),
        "ordered_trees": ordered_trees,
        "ordered_briefs": ordered_briefs,
        "effective_brief_path": ordered_briefs[0]["path"] if ordered_briefs else None,
        "prior_u_local_dirs": prior_u_local_dirs,
        "selected_darvin_startpoint_id": selected_darvin_startpoint_id,
        "fingerprints": fingerprints,
        "memory_summary": {
            "mode": start_mode,
            "delivery_mode": delivery_mode,
            "delivery_mode_auto_downgraded": delivery_mode_auto_downgraded,
            "direction": direction,
            "direction_status": direction_status,
            "direction_warning": direction_warning,
            "sources": summary_sources,
            "delivery": delivery_resolution,
            "merged_tree": {
                "enabled": merged_tree_info["enabled"],
                "mode": merged_tree_info["mode"],
                "source_count": merged_tree_info["source_count"],
                "source_ids": merged_tree_info["source_ids"],
                "conflict_count": merged_tree_info["conflict_count"],
                "volume_count": merged_tree_info["volume_count"],
                "backend": merged_tree_info["backend"],
            },
            "stripped_cache_mounts": stripped_cache,
            "warnings": warnings,
        },
        "merged_bundle": merged_bundle if (merged_bundle and not merged_bundle.get("single_source_reuse")) else None,
    }, None


def extract_frozen_memory_context_locks(
    lp: Dict[str, Any],
    orig_profile: Optional[Dict[str, Any]],
    resume_target: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract frozen #357 memory/context/save_assets locks for new-version resume (no-op for legacy runs)."""
    locks: Dict[str, Any] = {}
    post = lp.get("post_run") if isinstance(lp.get("post_run"), dict) else {}
    orig_pr = orig_profile.get("post_run") if isinstance(orig_profile, dict) and isinstance(orig_profile.get("post_run"), dict) else {}
    if "save_assets" in post:
        locks["post_run_save_assets"] = bool(post["save_assets"])
    elif "save_assets" in orig_pr:
        locks["post_run_save_assets"] = bool(orig_pr["save_assets"])
    ctx_lp = lp.get("context") if isinstance(lp.get("context"), dict) else (
        orig_profile.get("context") if isinstance(orig_profile, dict) and isinstance(orig_profile.get("context"), dict) else None
    )
    mem_lp = lp.get("memory") if isinstance(lp.get("memory"), dict) else (
        orig_profile.get("memory") if isinstance(orig_profile, dict) and isinstance(orig_profile.get("memory"), dict) else None
    )
    has_v2_frozen = bool(ctx_lp is not None or mem_lp is not None or "save_assets" in post or "save_assets" in orig_pr)
    resume_target["has_frozen_memory_context_v2"] = has_v2_frozen
    if not has_v2_frozen:
        return locks
    resume_target["frozen_context"] = dict(ctx_lp) if isinstance(ctx_lp, dict) else None
    resume_target["frozen_memory"] = dict(mem_lp) if isinstance(mem_lp, dict) else None
    if isinstance(orig_profile, dict):
        if isinstance(orig_profile.get("memory_bindings"), list):
            resume_target["frozen_memory_bindings"] = list(orig_profile["memory_bindings"])
        if isinstance(orig_profile.get("memory_tree_path"), str) and orig_profile["memory_tree_path"]:
            resume_target["frozen_memory_tree_path"] = orig_profile["memory_tree_path"]
    if isinstance(ctx_lp, dict):
        locks["context_auto_compact"] = bool(ctx_lp.get("auto_compact", True))
        if isinstance(ctx_lp.get("reset_interval_sec"), int):
            locks["context_reset_interval_min"] = max(0, int(ctx_lp["reset_interval_sec"]) // 60)
        if isinstance(ctx_lp.get("reset_context_tokens"), int):
            locks["context_reset_context_tokens"] = max(0, int(ctx_lp["reset_context_tokens"]))
    if isinstance(mem_lp, dict):
        if isinstance(mem_lp.get("sources"), list):
            locks["memory_sources"] = list(mem_lp["sources"])
        if isinstance(mem_lp.get("delivery_mode"), str):
            locks["memory_delivery_mode"] = mem_lp["delivery_mode"]
    return locks


def prepare_preflight_memory_context(
    *,
    target: Dict[str, Any],
    startpoint: Dict[str, Any],
    sp_by_id: Dict[str, Dict[str, Any]],
    resume_target: Optional[Dict[str, Any]],
    resolved_map: Dict[str, Any],
    explicit_keys: set[str],
    start_mode: str,
    effective_script_path: Path,
    line: str,
    trajectory_ops_dir: Optional[Path],
    runner_caps: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate runner support, explicit-empty vs legacy single-source rules, and resolve #357 memory_plan."""
    eff_caps = (
        runner_caps
        if isinstance(runner_caps, dict)
        else probe_runner_memory_context_support(
            effective_script_path,
            workdir=Path(target["workdir"]),
            line=line,
            lock_file=Path(target["lock_file"]) if target.get("lock_file") else None,
        )
    )
    mem_sources_req = list(resolved_map.get("memory_sources") or ())
    mem_delivery_mode = str(resolved_map.get("memory_delivery_mode") or "manual")
    ctx_auto_compact = bool(resolved_map.get("context_auto_compact", True))
    ctx_interval_sec = max(0, int(resolved_map.get("context_reset_interval_min") or 0) * 60)
    ctx_reset_tokens = max(0, int(resolved_map.get("context_reset_context_tokens") or 0))
    mem_sources_explicit = "memory_sources" in explicit_keys
    has_legacy_single = bool(
        (str(resolved_map.get("dev_brief_id") or "none") != "none")
        or bool(resolved_map.get("tree_enabled"))
        or (str(resolved_map.get("tree_source_id") or "none") != "none")
    )
    explicit_empty = bool(
        start_mode != "resume"
        and not mem_sources_req
        and (mem_sources_explicit or start_mode == "greenfield" or (not has_legacy_single and eff_caps["supports_memory_v2"]))
    )
    has_non_default = bool(
        mem_sources_req
        or mem_delivery_mode != "manual"
        or (ctx_auto_compact is False)
        or ctx_interval_sec > 0
        or ctx_reset_tokens > 0
        or (bool(resolved_map.get("post_run_auto_u_local", True)) and resolved_map.get("post_run_save_assets") is False)
    )
    emit_keys = False
    memory_plan: Optional[Dict[str, Any]] = None
    out_target, out_sp = target, startpoint

    if start_mode == "resume":
        if resume_target and resume_target.get("has_frozen_memory_context_v2"):
            emit_keys = True
        else:
            v2_exp = explicit_keys.intersection({
                "memory_sources", "memory_delivery_mode", "context_auto_compact",
                "context_reset_interval_min", "context_reset_context_tokens", "post_run_save_assets",
            })
            if v2_exp and has_non_default:
                return None, "legacy_resume_unsupported_memory_context: 旧轮冻结快照不支持新增 #357 记忆或上下文控制项"
    else:
        if eff_caps["supports_memory_v2"]:
            emit_keys = True
        elif has_non_default:
            return None, "runner_unsupported_memory_context: 当前运行器版本不支持 #357 记忆/上下文新策略，请先升级运行器"
        if mem_sources_req or mem_delivery_mode == "best_selected" or (explicit_empty and emit_keys):
            memory_plan, mem_err = resolve_memory_plan(
                target=out_target, startpoint=out_sp, start_mode=start_mode,
                memory_sources_req=mem_sources_req, memory_delivery_mode=mem_delivery_mode,
                isolate_cache=bool(resolved_map.get("isolate_cache", start_mode == "greenfield")),
                trajectory_ops_dir=trajectory_ops_dir, merged_tree_output_path=None,
            )
            if mem_err or memory_plan is None:
                return None, mem_err or "memory_resolution_failed"
            eff_dm = str((memory_plan.get("memory") or {}).get("delivery_mode") or "manual")
            if "memory_delivery_mode" in resolved_map or eff_dm != mem_delivery_mode:
                resolved_map["memory_delivery_mode"] = eff_dm
            if memory_plan.get("selected_darvin_startpoint_id") and memory_plan["selected_darvin_startpoint_id"] in sp_by_id:
                out_sp = sp_by_id[memory_plan["selected_darvin_startpoint_id"]]
                resolved_map["startpoint_id"] = out_sp["id"]
            if memory_plan.get("ordered_trees"):
                resolved_map["tree_enabled"] = True
                if len(memory_plan["ordered_trees"]) == 1:
                    st0 = memory_plan["ordered_trees"][0]
                    out_target = {**out_target, "tree_path": st0["path"], "tree_next_meta": {"path": st0["path"], "validation_spec": st0.get("validation_spec")}}
            else:
                resolved_map["tree_enabled"] = False
                if explicit_empty and "dev_brief_id" not in explicit_keys:
                    resolved_map["dev_brief_id"] = "none"

    return {
        "target": out_target,
        "startpoint": out_sp,
        "emit_memory_context_keys": emit_keys,
        "has_non_default_memory_context": has_non_default,
        "memory_plan": memory_plan,
        "ctx_auto_compact": ctx_auto_compact,
    }, None


def attach_memory_context_to_profile(
    profile_doc: Dict[str, Any],
    *,
    start_mode: str,
    resume_target: Optional[Dict[str, Any]],
    resolved: Dict[str, Any],
    memory_plan: Optional[Dict[str, Any]],
    meta_dir: Optional[Path],
) -> None:
    """Attach #357 context, memory, memory_bindings, memory_tree_path, and post_run.save_assets to profile_doc."""
    pr = profile_doc.get("post_run")
    if isinstance(pr, dict):
        pr["save_assets"] = bool(resolved.get("post_run_save_assets", True) and pr.get("auto_u_local", True))
    if start_mode == "resume" and resume_target is not None:
        if resume_target.get("frozen_context") is not None:
            profile_doc["context"] = dict(resume_target["frozen_context"])
        if resume_target.get("frozen_memory") is not None:
            profile_doc["memory"] = dict(resume_target["frozen_memory"])
        if resume_target.get("frozen_memory_bindings") is not None:
            profile_doc["memory_bindings"] = list(resume_target["frozen_memory_bindings"])
        if resume_target.get("frozen_memory_tree_path"):
            profile_doc["memory_tree_path"] = str(resume_target["frozen_memory_tree_path"])
        return
    profile_doc["context"] = {
        "auto_compact": bool(resolved.get("context_auto_compact", True)),
        "reset_interval_sec": max(0, int(resolved.get("context_reset_interval_min") or 0) * 60),
        "reset_context_tokens": max(0, int(resolved.get("context_reset_context_tokens") or 0)),
    }
    if memory_plan is not None:
        profile_doc["memory"] = dict(memory_plan["memory"])
        profile_doc["memory_bindings"] = list(memory_plan["memory_bindings"])
        if memory_plan.get("merged_bundle") is not None and meta_dir is not None:
            profile_doc["memory_tree_path"] = str((meta_dir / "merged_memory" / "TREE.md").resolve())
