"""Multi-source memory tree merge, chunked volumes, materialization, and bundle verification."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from typing import Any, Mapping, Sequence
from . import common as _c, post_run_ledger as _prl

D = dict[str, Any]
MEMORY_MERGE_MANIFEST_SCHEMA, DEFAULT_MAX_TREE_BYTES, MIN_MAX_TREE_BYTES = "memory-merge-manifest-v1", 24_576, 512
VALID_MEMORY_PARTS = frozenset({"delivery", "brief", "tree", "materials", "skills"})
_SET_RE = re.compile(r"^##\s*(?:本轮宿主机结算|上轮宿主机权威结算单|宿主机结算|Host\s+Settlement)", re.I)
_CSET_RE = re.compile(r"^##\s*(?:本轮宿主机结算|上轮宿主机权威结算单|宿主机结算)\b", re.I)
_ID_RES = (re.compile(r"^\s*(?:[-*]|\d+[.)]|#{2,4})\s*\[(?:ID|id)\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9_.:/-]{0,127})\]"), re.compile(r"^\s*(?:[-*]|\d+[.)])\s*`([A-Za-z0-9][A-Za-z0-9_.:/-]{1,127})`(?:\s|$|[:：\-—\[(|])"))

def _ulen(s: str) -> int:
    return len(s.encode("utf-8"))

def _mdigest(m: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in m.items() if k != "manifest_digest_sha256"}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def _parse_tree(text: str) -> tuple[list[str], list[D]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    idx = next((i for i, l in enumerate(lines) if l.strip()), len(lines))
    idx += int(idx < len(lines) and lines[idx].startswith("# "))
    sets, ents, sbuf, ebuf, in_s, cset, sec = [], [], [], [], False, False, None
    def _flush(is_set: bool) -> None:
        nonlocal sbuf, ebuf, in_s, cset
        if is_set:
            if t := "\n".join(sbuf).strip():
                sets.append(t)
            sbuf, in_s, cset = [], False, False
        else:
            if t := "\n".join(ebuf).strip():
                ents.append({"entry_id": next((m.group(1).strip() for p in _ID_RES if (m := p.match(t.splitlines()[0]))), None), "section": sec, "raw_text": t, "normalized": re.sub(r"\s+", " ", t)})
            ebuf = []
    for ln in lines[idx:]:
        st = ln.strip()
        if st == "<!-- gen2-host-section-end -->":
            if in_s:
                _flush(True)
        elif ln.startswith("## "):
            _flush(in_s)
            if _SET_RE.match(ln):
                in_s, cset = True, bool(_CSET_RE.match(ln))
                sbuf.append(ln)
            else:
                sec = ln[3:].strip()
                ebuf.extend([ln] if _ID_RES[0].match(ln) else [])
        elif in_s:
            _flush(True) if (cset and not st and len(sbuf) > 1) else sbuf.append(ln)
        elif not st:
            _flush(False)
        else:
            if ln.startswith(("### ", "- ", "* ")):
                _flush(False)
            ebuf.append(ln)
    if in_s:
        _flush(True)
    _flush(False)
    return sets, ents

def _render_item(it: Mapping[str, Any]) -> str:
    return f"{it['raw_text']}（来源: `{', '.join(it['source_ids'])}`）" if not it.get("conflict") else "\n".join([f"### [冲突: `{it['entry_id']}`]（涉及来源: {', '.join(f'`{s}`' for s in it['source_ids'])}）", *(f"- 来源 {', '.join(f'`{s}`' for s in v['source_ids'])}：\n{v['raw_text']}" for v in it["variants"])])

def _merge_materials(sources: Sequence[Mapping[str, Any]]) -> list[D]:
    by_rel: dict[str, dict[str, D]] = {}
    for src in sources:
        sid = str(src["source_id"])
        for m in (src.get("materials") or []):
            if isinstance(m, Mapping):
                mnt = str(m.get("mount") or sid)
                for f in (m.get("files") or []):
                    if isinstance(f, Mapping) and (rel := str(f.get("rel_path") or "").strip()) and (sha := str(f.get("sha256") or "").strip()):
                        v = by_rel.setdefault(rel, {}).setdefault(sha, {"sha256": sha, "size_bytes": int(f.get("size_bytes") or 0), "source_ids": [], "mounts": []})
                        v["source_ids"], v["mounts"] = list(dict.fromkeys([*v["source_ids"], sid])), list(dict.fromkeys([*v["mounts"], mnt]))
    return [{"rel_path": r, "conflict": False, **vs[0]} if len(vs := list(bm.values())) == 1 else {"rel_path": r, "conflict": True, "source_ids": list(dict.fromkeys(s for v in vs for s in v["source_ids"])), "variants": vs} for r, bm in by_rel.items()]

def _chunk_volumes(msrcs: list[D], sets: list[tuple[str, str]], items: list[D], miss: list[D], confs: list[D], max_tb: int, max_vb: int) -> tuple[str, list[D]]:
    blks = [(f"## 宿主机结算（来源: `{s}`）\n\n{t}", [s], False) for s, t in sets] + [(_render_item(i), list(i["source_ids"]), bool(i["conflict"])) for i in items]
    vols, cur_p, cur_s, cur_e, cur_c, cur_b = [], [], [], 0, 0, 0
    def _fl() -> None:
        nonlocal cur_p, cur_s, cur_e, cur_c, cur_b
        if cur_p:
            txt = f"# 合并记忆分卷 {len(vols) + 1:03d}\n\n" + "\n\n".join(cur_p) + "\n"
            raw = txt.encode("utf-8")
            vols.append({"path": f"volumes/vol_{len(vols) + 1:03d}.md", "content": txt, "sha256": _c.sha256_bytes(raw), "bytes": len(raw), "source_ids": list(dict.fromkeys(cur_s)), "entry_count": cur_e, "conflict_count": cur_c})
            cur_p, cur_s, cur_e, cur_c, cur_b = [], [], 0, 0, 0
    for txt, sids, is_c in blks:
        chunks = [txt]
        if _ulen(txt) > max_vb - 256:
            chunks, buf = [], []
            for ln in txt.splitlines():
                if buf and _ulen("\n".join([*buf, ln])) > max_vb - 512:
                    chunks.append("\n".join(buf))
                    buf = [ln]
                else:
                    buf.append(ln)
            chunks.extend(["\n".join(buf)] if buf else [])
        for ch in chunks:
            if cur_p and cur_b + _ulen(ch) + 2 > max_vb:
                _fl()
            cur_p.append(ch)
            cur_s.extend(sids)
            cur_e, cur_c, cur_b = cur_e + 1, cur_c + int(is_c), cur_b + _ulen(ch) + 2
    _fl()
    lines = ["# 多源合并技术记忆索引（分卷只读模式）", "", "- 来源序列：" + ", ".join(f"`{s['source_id']}`({s['status']})" for s in msrcs), f"- 分卷数量：`{len(vols)}`", "", "## 分卷目录", *(f"- [{v['path']}]({v['path']}) (`{v['bytes']}`B, entries=`{v['entry_count']}`, conflicts=`{v['conflict_count']}`)" for v in vols)] + (["", "## 缺失资料事实反馈", *(f"- `{m['source_id']}` 缺 `{m['part']}`：`{m['reason']}`" for m in miss)] if miss else []) + (["", "## 同 ID 冲突摘要", *(f"- `{c['entry_id']}`：{', '.join(c['sources'])}" for c in confs[:32])] if confs else [])
    md = "\n".join(lines) + "\n"
    return ("\n".join(["# 多源合并记忆索引", "", *(f"- [{v['path']}]({v['path']})" for v in vols)]) + "\n" if _ulen(md) > max_tb else md), vols

def merge_memory_sources(sources: Sequence[Mapping[str, Any]], *, expected_lane: str = "live", expected_task: str | None = None, expected_ruler_id: str | None = None, max_tree_bytes: int = DEFAULT_MAX_TREE_BYTES, max_volume_bytes: int | None = None) -> D:
    eff_vol = max_tree_bytes if max_volume_bytes is None else max_volume_bytes
    if rsn := next((r for b, r in ((expected_lane != "live", "unsupported_lane"), (expected_task in _prl.UNSUPPORTED_MEMORY_TASKS, "unsupported_task"), (not isinstance(max_tree_bytes, int) or isinstance(max_tree_bytes, bool) or max_tree_bytes < MIN_MAX_TREE_BYTES, "invalid_max_tree_bytes"), (not isinstance(eff_vol, int) or isinstance(eff_vol, bool) or eff_vol < MIN_MAX_TREE_BYTES, "invalid_max_volume_bytes")) if b), None):
        return {"status": "blocked", "blocked_reason": rsn}
    seen, msrcs, miss, active, obs_r, obs_t = set(), [], [], [], [], set()
    for raw in sources:
        if not isinstance(raw, Mapping) or not (sid := str(raw.get("source_id") or "").strip()) or sid in seen:
            return {"status": "blocked", "blocked_reason": "invalid_source_entry" if not isinstance(raw, Mapping) else ("missing_source_id" if not sid else "duplicate_source_id")}
        seen.add(sid)
        sl, st, rp = raw.get("lane"), raw.get("task"), raw.get("parts")
        if err := next((e for b, e in ((sl is not None and str(sl) != "live", "unsupported_lane"), (st is not None and str(st) in _prl.UNSUPPORTED_MEMORY_TASKS, "unsupported_task"), (expected_task is not None and st is not None and str(st) != expected_task, "task_mismatch"), (rp is not None and not isinstance(rp, (list, tuple)), "invalid_parts")) if b), None):
            return {"status": "blocked", "blocked_reason": err, "source_id": sid}
        obs_t.update([str(st).strip()] if st is not None and str(st).strip() else [])
        parts = ["tree"] if rp is None else [str(p).strip() for p in rp if str(p).strip()]
        if bad_p := next((p for p in parts if p not in VALID_MEMORY_PARTS), None):
            return {"status": "blocked", "blocked_reason": f"invalid_part:{bad_p}", "source_id": sid}
        miss.extend({"source_id": sid, "part": str(mp.get("part") or "unknown"), "reason": str(mp.get("reason") or "missing"), "detail": str(mp.get("detail") or "")} for mp in (raw.get("missing_parts") or []) if isinstance(mp, Mapping))
        rid, skind = str(raw.get("semantic_ruler_id") or raw.get("ruler_id") or "").strip() or None, str(raw.get("source_kind") or "run_u_local")
        base_ms = {"source_id": sid, "run_id": str(raw["run_id"]).strip() if raw.get("run_id") else None, "source_kind": skind, "parts": parts, "semantic_ruler_id": rid, "brief_path": str(raw["brief_path"]) if raw.get("brief_path") else None, "brief_sha256": str(raw["brief_sha256"]) if raw.get("brief_sha256") else None}
        if "tree" not in parts:
            msrcs.append({**base_ms, "tree_path": None, "tree_sha256": None, "status": "non_tree_source"})
            continue
        if raw.get("revoked") is True:
            return {"status": "blocked", "blocked_reason": "source_tree_revoked", "source_id": sid}
        ttext = raw.get("tree_text") if raw.get("tree_text") is not None else raw.get("tree_markdown")
        if not isinstance(ttext, str) or not ttext.strip():
            mr = str(raw.get("missing_tree_reason") or "missing_tree_next")
            if not any(m["source_id"] == sid and m["part"] == "tree" for m in miss):
                miss.append({"source_id": sid, "part": "tree", "reason": mr, "detail": "Selected source has no published tree."})
            msrcs.append({**base_ms, "tree_path": None, "tree_sha256": None, "status": "no_u_local" if mr == "missing_u_local" else "missing_tree"})
            continue
        if expected_ruler_id is not None and rid != expected_ruler_id:
            return {"status": "blocked", "blocked_reason": "ruler_missing" if not rid else "ruler_mismatch", "source_id": sid}
        obs_r.append(rid)
        tp, tsha = (str(raw["tree_path"]) if raw.get("tree_path") else None), (str(raw["tree_sha256"]) if raw.get("tree_sha256") else _c.sha256_bytes(ttext.encode("utf-8")))
        msrcs.append({**base_ms, "tree_path": tp, "tree_sha256": tsha, "status": "contract" if skind == "contract" else "ok"})
        active.append({"source_id": sid, "tree_text": ttext, "tree_path": tp, "tree_sha256": tsha})
    if len({r for r in obs_r if r}) > 1:
        return {"status": "blocked", "blocked_reason": "ruler_mismatch"}
    sets, raws = [], []
    for at in active:
        ss, es = _parse_tree(at["tree_text"])
        sets.extend((at["source_id"], s) for s in ss)
        raws.extend({**e, "source_id": at["source_id"]} for e in es)
    by_id, by_norm, items, dedup = {}, {}, [], 0
    for e in raws:
        eid, norm, sid = e["entry_id"], e["normalized"], e["source_id"]
        if eid and (rec := by_id.get(eid)) is not None:
            if (sv := next((v for v in rec["variants"] if v["normalized"] == norm), None)) is not None:
                sv["source_ids"], rec["source_ids"], dedup = list(dict.fromkeys([*sv["source_ids"], sid])), list(dict.fromkeys([*rec["source_ids"], sid])), dedup + 1
            else:
                rec["conflict"], rec["source_ids"] = True, list(dict.fromkeys([*rec["source_ids"], sid]))
                rec["variants"].append({"raw_text": e["raw_text"], "normalized": norm, "source_ids": [sid]})
        elif not eid and (rec := by_norm.get(norm)) is not None:
            rec["source_ids"], dedup = list(dict.fromkeys([*rec["source_ids"], sid])), dedup + 1
        else:
            rec = {"entry_id": eid, "raw_text": e["raw_text"], "normalized": norm, "source_ids": [sid], "conflict": False, "variants": [{"raw_text": e["raw_text"], "normalized": norm, "source_ids": [sid]}] if eid else []}
            (by_id if eid else by_norm)[eid or norm] = rec
            items.append(rec)
    confs, mats = [{"entry_id": i["entry_id"], "sources": list(i["source_ids"])} for i in items if i["conflict"]], _merge_materials(sources)
    dsum, sreuse = {"total_raw_entries": len(raws), "unique_entries": len(items), "dedup_merged_count": dedup, "conflict_count": len(confs)}, (len(active) == 1)
    rpath, rsha = (active[0]["tree_path"], active[0]["tree_sha256"]) if sreuse else (None, None)
    if not sources:
        tmd, vols, mode, status = "", [], "empty", "empty"
    elif not active:
        tmd, vols, mode, status = "\n".join(["# 多源记忆摘要（所选来源均无可用经验树）", "", "- 来源序列（未隐式补抓近轮）：" + ", ".join(f"`{s['source_id']}`({s['status']})" for s in msrcs)] + (["", "## 缺失资料事实反馈", *(f"- `{m['source_id']}` 缺 `{m['part']}`：`{m['reason']}`" for m in miss)] if miss else [])) + "\n", [], "merged_single_file", "ok"
    else:
        body = ["# 多源合并技术记忆（按选择顺序）", "", "- 来源序列：" + ", ".join(f"`{s['source_id']}`({s['status']})" for s in msrcs), f"- 合并统计：原始条目 `{len(raws)}`，去重合并 `{dedup}`，保留条目 `{len(items)}`，同 ID 冲突 `{len(confs)}`。"] + (["", "## 缺失资料事实反馈", *(f"- `{m['source_id']}` 缺 `{m['part']}`：`{m['reason']}`" for m in miss)] if miss else []) + [x for sid, stxt in sets for x in ("", f"## 宿主机结算（来源: `{sid}`）", "", stxt)] + (["", "## 合并技术记忆条目", *(x for it in items for x in ("", _render_item(it)))] if items else [])
        cand, status = "\n".join(body) + "\n", "ok"
        tmd, vols, mode = (cand, [], "single_source" if sreuse else "merged_single_file") if _ulen(cand) <= max_tree_bytes else (*_chunk_volumes(msrcs, sets, items, miss, confs, max_tree_bytes, eff_vol), "merged_chunked")
    traw = tmd.encode("utf-8")
    man = {"schema": MEMORY_MERGE_MANIFEST_SCHEMA, "lane": expected_lane, "task": expected_task or (next(iter(obs_t)) if len(obs_t) == 1 else None), "expected_ruler_id": expected_ruler_id, "mode": mode, "tree_file": "TREE.md", "tree_sha256": _c.sha256_bytes(traw), "tree_bytes": len(traw), "max_tree_bytes": max_tree_bytes, "single_source_reuse": sreuse, "reuse_source_tree_path": rpath, "sources": msrcs, "volumes": [{k: v[k] for k in ("path", "sha256", "bytes", "source_ids", "entry_count", "conflict_count")} for v in vols], "missing_items": miss, "conflicts": confs, "dedup_summary": dsum, "materials": mats}
    man["manifest_digest_sha256"] = _mdigest(man)
    return {"status": status, "blocked_reason": None, "mode": mode, "auto_backfill_forbidden": True, "single_source_reuse": sreuse, "reuse_source_tree_path": rpath, "reuse_source_tree_sha256": rsha, "tree_markdown": tmd, "volumes": vols, "materials_merged": mats, "missing_items": miss, "conflicts": confs, "dedup_summary": dsum, "manifest": man}

def materialize_merged_memory(merge_result: Mapping[str, Any], output_dir: Path, *, allow_single_source_reuse: bool = True) -> D:
    if (st := str(merge_result.get("status") or "")) == "blocked":
        raise ValueError(f"Cannot materialize blocked merge result: {merge_result.get('blocked_reason')}")
    if st == "empty":
        return {"reused_source": False, "empty": True, "tree_path": None, "manifest_path": None, "volume_paths": []}
    if allow_single_source_reuse and merge_result.get("single_source_reuse") and merge_result.get("reuse_source_tree_path"):
        return {"reused_source": True, "empty": False, "tree_path": str(merge_result["reuse_source_tree_path"]), "manifest_path": None, "volume_paths": []}
    _c.validate_no_symlink_ancestors(out := Path(output_dir))
    _c.ensure_private_dir(out)
    vpaths = []
    for v in merge_result.get("volumes") or []:
        _c.assert_confined_to(vp := out / v["path"], out, allow_missing_leaf=True)
        _c.atomic_write_text(vp, str(v["content"]))
        vpaths.append(str(vp))
    _c.atomic_write_text(tp := out / "TREE.md", str(merge_result.get("tree_markdown") or ""))
    _c.atomic_write_json(mp := out / "MEMORY_MERGE_MANIFEST.json", merge_result["manifest"])
    return {"reused_source": False, "empty": False, "tree_path": str(tp), "manifest_path": str(mp), "volume_paths": vpaths}

def merge_memory_from_paths(source_specs: Sequence[Mapping[str, Any]], *, expected_lane: str = "live", expected_task: str | None = None, expected_ruler_id: str | None = None, state_root: Path | None = None, allowed_source_roots: Sequence[Path] | None = None, require_sealed_if_state_root: bool = True, max_tree_bytes: int = DEFAULT_MAX_TREE_BYTES, max_volume_bytes: int | None = None, output_dir: Path | None = None, allow_single_source_reuse: bool = True) -> D:
    if expected_lane != "live" or expected_task in _prl.UNSUPPORTED_MEMORY_TASKS:
        return {"status": "blocked", "blocked_reason": "unsupported_lane" if expected_lane != "live" else "unsupported_task"}
    roots, loaded = (tuple(Path(r) for r in allowed_source_roots) if allowed_source_roots else None), []
    _ok_r = lambda p: not roots or _c.confined_in_any(p, roots, allow_missing_leaf=False)
    for raw in source_specs:
        if not isinstance(raw, Mapping) or not (sid := str(raw.get("source_id") or "").strip()):
            return {"status": "blocked", "blocked_reason": "invalid_source_entry" if not isinstance(raw, Mapping) else "missing_source_id"}
        parts = ["tree"] if raw.get("parts") is None else [str(p).strip() for p in raw["parts"] if str(p).strip()]
        run_id, skind, mparts = (str(raw["run_id"]).strip() if raw.get("run_id") else None), str(raw.get("source_kind") or "run_u_local"), []
        udir = Path(raw["u_local_dir"]) if raw.get("u_local_dir") else (Path(raw["u_local_root"]) if raw.get("u_local_root") else None)
        tp, bp = (Path(raw["tree_path"]) if raw.get("tree_path") else None), (Path(raw["brief_path"]) if raw.get("brief_path") else None)
        if udir is None and tp is not None and tp.name == "TREE_NEXT.md" and (tp.parent / "U_REPORT.json").exists():
            udir = _prl.resolve_u_local_root_for_artifact(tp)
        rid, sl, st = str(raw.get("semantic_ruler_id") or raw.get("ruler_id") or "").strip() or None, (str(raw["lane"]) if raw.get("lane") is not None else None), (str(raw["task"]) if raw.get("task") is not None else None)
        ttext = tsha = bsha = mtree = None
        rev, grev, pdir = False, False, udir
        if udir is not None:
            if not udir.exists():
                mtree = "missing_u_local" if "tree" in parts else None
            elif not _c.is_regular_dir(udir) or not _ok_r(udir):
                return {"status": "blocked", "blocked_reason": "source_u_local_symlink_rejected" if not _c.is_regular_dir(udir) else "source_outside_allowed_roots", "source_id": sid}
            else:
                with _prl.readonly_shared_lock(_c.publish_lock_path(udir)):
                    ps, gen = _prl.read_publish_state(udir), _prl.resolve_u_local_generation(udir, allow_legacy_flat=True)
                    grev, rev = bool(ps.get("revoked") or ps.get("invalid_state_file")), bool(ps.get("revoked") or ps.get("invalid_state_file") or ("tree" in parts and ps.get("tree_revoked")))
                    if not gen["ok"] and ((udir / "CURRENT.json").exists() or (udir / "CURRENT.json").is_symlink()):
                        return {"status": "blocked", "blocked_reason": f"source_current_pointer_invalid:{gen.get('error_code')}", "source_id": sid}
                    pdir = Path(gen["payload_dir"]) if gen["ok"] and gen["payload_dir"] else udir
                    tp, bp = tp or ((pdir / "TREE_NEXT.md") if "tree" in parts and (pdir / "TREE_NEXT.md").exists() else None), bp or ((pdir / "DEV_BRIEF_NEXT.md") if "brief" in parts and (pdir / "DEV_BRIEF_NEXT.md").exists() else None)
                    if _c.is_regular_file(pdir / "U_REPORT.json"):
                        if (urep := _c.read_regular_json(pdir / "U_REPORT.json")) is None or urep.get("status") not in ("ok", "degraded"):
                            return {"status": "blocked", "blocked_reason": "source_u_report_invalid" if urep is None else "source_u_report_not_ok", "source_id": sid}
                        sl, st, run_id, rid = str(urep.get("lane") or ""), str(urep.get("task") or ""), run_id or (str(urep["run_id"]).strip() if urep.get("run_id") else None), rid or (str(urep["semantic_ruler_id"]).strip() if urep.get("semantic_ruler_id") else None)
                    if not rid and isinstance(t0 := _c.read_regular_json(pdir / "T0_PROMOTION.json"), dict) and t0.get("semantic_ruler_id"):
                        rid = str(t0["semantic_ruler_id"]).strip()
                    if "tree" in parts and isinstance(pm := _c.read_regular_json(pdir / "PUBLISH_META.json"), dict) and pm.get("publish_authorized") is False:
                        mtree, tp = "tree_not_publish_authorized", None
        if "tree" in parts and not rev and mtree is None:
            if tp is None or not tp.exists():
                mtree = "missing_u_local" if (udir is None and tp is None) else "missing_tree_next"
            elif not _c.is_regular_file(tp) or not _ok_r(tp):
                return {"status": "blocked", "blocked_reason": "source_tree_symlink_rejected" if not _c.is_regular_file(tp) else "source_outside_allowed_roots", "source_id": sid}
            else:
                ou = udir or _prl.resolve_u_local_root_for_artifact(tp)
                with _prl.readonly_shared_lock(_c.publish_lock_path(ou)):
                    ps2 = _prl.read_publish_state(ou)
                    if ps2.get("tree_revoked") or ps2.get("revoked") or ps2.get("invalid_state_file"):
                        rev = True
                    else:
                        ttext, tsha = (rb := tp.read_bytes()).decode("utf-8"), _c.sha256_bytes(rb)
        if state_root is not None and require_sealed_if_state_root and "tree" in parts and ttext is not None and skind == "run_u_local" and run_id:
            try:
                sd = Path(state_root) / _c.validate_single_segment(run_id, "run_id")
                if _c.is_regular_file(sd / "RUN.json") and not (se := _c.verify_run_sealed_exit(sd, _c.read_json_object(sd / "RUN.json"), _c.read_regular_json(sd / "JUDGE.json") or {}))[0]:
                    return {"status": "blocked", "blocked_reason": f"source_run_unsealed:{se[1]}", "source_id": sid}
            except Exception:
                return {"status": "blocked", "blocked_reason": "source_state_verification_failed", "source_id": sid}
        if "brief" in parts:
            if grev or bp is None or not _c.is_regular_file(bp):
                mparts.append({"part": "brief", "reason": "revoked" if grev else "missing_brief", "detail": "Unavailable."})
                bp = None
            elif not _ok_r(bp):
                return {"status": "blocked", "blocked_reason": "source_outside_allowed_roots", "source_id": sid}
            else:
                bsha = _c.sha256_file(bp)
        rmats = []
        if "materials" in parts:
            mspecs = list(raw["materials"]) if isinstance(raw.get("materials"), list) else ([{"path": str(pdir / sub), "mount": f"prior-{sid}"} for sub in ("readonly_notes_bundle", "materials") if pdir is not None and (pdir / sub).is_dir()][:1])
            mparts.extend([{"part": "materials", "reason": "missing_materials", "detail": "No materials directory."}] if not mspecs else [])
            for ms in mspecs:
                if isinstance(ms, Mapping) and ms.get("path") and _c.is_regular_dir(mp := Path(ms["path"])) and _ok_r(mp):
                    rmats.append({"mount": str(ms.get("mount") or f"prior-{sid}"), "path": str(mp), "files": [{"rel_path": fp.relative_to(mp).as_posix(), "sha256": _c.sha256_file(fp), "size_bytes": fp.stat().st_size} for fp in sorted(mp.rglob("*")) if _c.is_regular_file(fp)]})
                elif isinstance(ms, Mapping) and isinstance(ms.get("files"), list):
                    rmats.append(dict(ms))
        loaded.append({"source_id": sid, "run_id": run_id, "source_kind": skind, "parts": parts, "lane": sl, "task": st, "semantic_ruler_id": rid, "revoked": rev, "tree_text": ttext, "tree_path": str(tp) if tp else None, "tree_sha256": tsha, "brief_path": str(bp) if bp else None, "brief_sha256": bsha, "missing_tree_reason": mtree, "missing_parts": mparts, "materials": rmats})
    res = merge_memory_sources(loaded, expected_lane=expected_lane, expected_task=expected_task, expected_ruler_id=expected_ruler_id, max_tree_bytes=max_tree_bytes, max_volume_bytes=max_volume_bytes)
    if output_dir is not None and res.get("status") == "ok":
        res["materialized"] = materialize_merged_memory(res, Path(output_dir), allow_single_source_reuse=allow_single_source_reuse)
    return res

def verify_merged_memory_bundle(tree_path: Path, *, manifest_path: Path | None = None, expected_sources: Sequence[Mapping[str, Any]] | None = None, expected_trees: Mapping[str, tuple[Path | str, str | None]] | None = None, expected_ruler_id: str | None = None, expected_lane: str = "live", expected_task: str | None = None, allowed_roots: Sequence[Path] | None = None) -> D:
    tp = Path(tree_path) / "TREE.md" if Path(tree_path).is_dir() else Path(tree_path)
    mp = Path(manifest_path) if manifest_path is not None else (tp.parent / "MEMORY_MERGE_MANIFEST.json")
    if msg := next((m for b, m in ((not _c.is_regular_file(tp), "tree_path_missing_or_symlink"), (not _c.is_regular_file(mp), "manifest_missing_or_symlink"), (bool(allowed_roots) and not (_c.confined_in_any(tp, allowed_roots) and _c.confined_in_any(mp, allowed_roots)), "bundle_outside_allowed_roots")) if b), None):
        return {"ok": False, "errors": [msg], "volumes": {}}
    if (man := _c.read_regular_json(mp)) is None:
        return {"ok": False, "errors": ["manifest_invalid_json"], "volumes": {}}
    tb = tp.read_bytes()
    errs = [m for bad, m in ((man.get("schema") != MEMORY_MERGE_MANIFEST_SCHEMA, "manifest_schema_mismatch"), (man.get("lane") != expected_lane or man.get("lane") != "live", "manifest_lane_invalid"), (expected_task is not None and man.get("task") not in (None, expected_task), "manifest_task_mismatch"), (man.get("mode") not in ("single_source", "merged_single_file", "merged_chunked"), f"manifest_mode_invalid:{man.get('mode')}"), (man.get("manifest_digest_sha256") != _mdigest(man), "manifest_digest_mismatch"), (tp.name != man.get("tree_file"), "tree_filename_mismatch"), (_c.sha256_bytes(tb) != man.get("tree_sha256"), "tree_sha256_mismatch"), (len(tb) != man.get("tree_bytes"), "tree_bytes_mismatch"), (not isinstance(man.get("max_tree_bytes"), int) or len(tb) > man["max_tree_bytes"], "tree_exceeds_max_bytes"), (expected_ruler_id is not None and man.get("expected_ruler_id") != expected_ruler_id, "manifest_expected_ruler_mismatch")) if bad]
    vvols, rvols = {}, (man.get("volumes") if isinstance(man.get("volumes"), list) else [])
    errs.extend(["chunked_mode_missing_volumes"] if man.get("mode") == "merged_chunked" and not rvols else [])
    for v in rvols:
        rel = str(v.get("path") or "") if isinstance(v, dict) else ""
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            errs.append(f"volume_unsafe_path:{rel}")
            continue
        try:
            _c.assert_confined_to(vp := tp.parent / rel, tp.parent, allow_missing_leaf=False)
        except ValueError:
            errs.append(f"volume_escape_or_symlink:{rel}")
            continue
        if not _c.is_regular_file(vp) or _c.sha256_bytes(vr := vp.read_bytes()) != v.get("sha256") or len(vr) != v.get("bytes"):
            errs.append(f"volume_missing_or_symlink:{rel}" if not _c.is_regular_file(vp) else f"volume_sha_or_size_mismatch:{rel}")
        else:
            vvols[rel] = vp.resolve()
    msrcs = man.get("sources") if isinstance(man.get("sources"), list) else []
    if expected_sources is not None and [str(s.get("source_id") or "") for s in msrcs if isinstance(s, dict)] != [str(s.get("source_id") or "") for s in expected_sources]:
        errs.append("sources_order_or_membership_mismatch")
    def _chk(sp: Path, esha: Any, sid: str, mc: str) -> None:
        is_ul = sp.parent.name == "u-local" or (sp.parent.parent.name == _prl.GENERATIONS_DIRNAME and sp.parent.parent.parent.name == "u-local")
        ur = _prl.resolve_u_local_root_for_artifact(sp) if is_ul else sp.parent
        with _prl.readonly_shared_lock(_c.publish_lock_path(ur)):
            ps = _prl.read_publish_state(ur)
            gi = _prl.resolve_u_local_generation(ur, allow_legacy_flat=True) if is_ul else None
            err = f"source_tree_revoked:{sid}" if (ps.get("invalid_state_file") or ps.get("tree_revoked") or ps.get("revoked")) else f"source_tree_invalid_generation:{sid}" if (is_ul and (not gi["ok"] or gi["payload_dir"] is None)) else f"{mc}:{sid}" if not _c.is_regular_file(sp) else f"source_tree_generation_mismatch:{sid}" if (is_ul and sp.resolve(strict=True) != (Path(gi["payload_dir"]) / sp.name).resolve(strict=True)) else f"source_tree_drift:{sid}" if _c.sha256_file(sp) != esha else None
        errs.extend([err] if err else [])
    seen_s = set()
    for s in msrcs:
        if not isinstance(s, dict) or not (sid := str(s.get("source_id") or "")) or sid in seen_s:
            errs.append(f"manifest_duplicate_or_empty_source_id:{s.get('source_id') if isinstance(s, dict) else ''}")
            continue
        seen_s.add(sid)
        sst = str(s.get("status") or "")
        if sst == "non_tree_source" and (s.get("tree_path") is not None or s.get("tree_sha256") is not None):
            errs.append(f"non_tree_source_has_tree:{sid}")
        elif sst in ("ok", "contract"):
            if expected_ruler_id is not None and s.get("semantic_ruler_id") != expected_ruler_id:
                errs.append(f"source_ruler_mismatch:{sid}")
            if expected_trees is not None and sid in expected_trees:
                etp, esr = expected_trees[sid]
                if esr is not None and s.get("semantic_ruler_id") != esr:
                    errs.append(f"expected_tree_ruler_mismatch:{sid}")
                _chk(Path(etp), s.get("tree_sha256"), sid, "expected_tree_missing")
            elif isinstance(s.get("tree_path"), str) and s["tree_path"]:
                _chk(Path(s["tree_path"]), s.get("tree_sha256"), sid, "source_tree_missing_on_disk")
    if expected_trees is not None:
        by_id_m = {str(s.get("source_id") or ""): s for s in msrcs if isinstance(s, dict)}
        errs.extend(f"expected_tree_source_{'missing_in_manifest' if sid not in by_id_m else 'not_active'}:{sid}" for sid in expected_trees if sid not in by_id_m or by_id_m[sid].get("status") not in ("ok", "contract"))
    return {"ok": not errs, "errors": errs, "conflict_count": int((man.get("dedup_summary") or {}).get("conflict_count") or 0), "volumes": vvols, "manifest": man}
