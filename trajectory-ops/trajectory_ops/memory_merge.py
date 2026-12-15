"""Pure deterministic multi-source memory merge, volume chunking, and manifest verification (#357 T).

Contract guarantees (`T/CONTRACT.md` v1 & `K/CONTRACT.md` d86e6a21):
- Preserves the COMPLETE ordered `memory.sources` sequence in `MEMORY_MERGE_MANIFEST.json`, including
  non-tree sources (`status="non_tree_source"`); tree validation runs only on tree-selected sources.
- Never backfills recent runs when `sources == []` (explicit empty returns `status="empty"`).
- Keeps Host settlement sections strictly segregated per source in selection order.
- Extracts explicit exact IDs only (zero similarity rewriting, zero LLM rewriting):
  - Same ID + identical normalized text -> deduplicated while preserving all `source_id`s in order.
  - Same ID + different text -> preserved side-by-side in an explicit `[冲突: <id>]` block.
  - No explicit ID -> preserved by `(source_id, position)`, with exact-text dedup preserving provenance.
- Enforces UTF-8 byte cap `max_tree_bytes` on `TREE.md`; when exceeded, splits full verbatim content into
  relative `volumes/vol_001.md`... and makes `TREE.md` a bounded master index with relative volume links
  matching K/D's `/inputs/gen2/volumes/vol_001.md` mount layout.
- Never leaks private Host absolute paths into `TREE.md` or `volumes/vol_NNN.md`.
- Pure-stdlib 6-step manifest verification allows K/D to verify without importing `trajectory_ops` in `gen2_thin`.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
from typing import Any, Mapping, Sequence

from .common import (
    assert_confined_to,
    atomic_write_json,
    atomic_write_text,
    canonical_json_bytes,
    ensure_private_dir,
    publish_directory_generation,
    read_json_object,
    sha256_bytes,
    sha256_file,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .post_run_ledger import (
    GENERATIONS_DIRNAME,
    UNSUPPORTED_MEMORY_TASKS,
    publish_lock_path,
    read_publish_state,
    readonly_shared_lock,
    resolve_u_local_generation,
    resolve_u_local_root_for_artifact,
)

MEMORY_MERGE_MANIFEST_SCHEMA = "memory-merge-manifest-v1"
DEFAULT_MAX_TREE_BYTES = 24_576
MIN_MAX_TREE_BYTES = 512
VALID_MEMORY_PARTS: frozenset[str] = frozenset({"delivery", "brief", "tree", "materials", "skills"})

_SETTLEMENT_HEADING_RE = re.compile(
    r"^##\s*(?:本轮宿主机结算|上轮宿主机权威结算单|宿主机结算|Verified Standings|Verified Score Markers)\b",
    re.IGNORECASE,
)
_COMPACT_SETTLEMENT_HEADING_RE = re.compile(
    r"^##\s*(?:本轮宿主机结算|上轮宿主机权威结算单|宿主机结算)\b",
    re.IGNORECASE,
)
_EXPLICIT_COMMENT_ID_RE = re.compile(r"<!--\s*entry-id\s*:\s*([A-Za-z0-9][A-Za-z0-9_.:/-]{0,127})\s*-->")
_EXPLICIT_BRACKET_ID_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)]|#{2,3})\s*\[(?:ID|id)\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9_.:/-]{0,127})\]"
)
_EXPLICIT_BACKTICK_ID_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])\s*`([A-Za-z0-9][A-Za-z0-9_.:/-]{1,127})`(?:\s|$|[:：\-—\[(|])"
)
_TOP_ITEM_START_RE = re.compile(r"^(?:[-*]\s+|\d+[.)]\s+|#{2,3}\s+)")


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _normalize_text_for_dedup(text: str) -> str:
    return " ".join(text.strip().split())


def _extract_explicit_entry_id(block: str) -> str | None:
    m = _EXPLICIT_COMMENT_ID_RE.search(block)
    if m:
        return m.group(1).strip()
    first_line = block.splitlines()[0] if block.splitlines() else ""
    m = _EXPLICIT_BRACKET_ID_RE.match(first_line)
    if m:
        return m.group(1).strip()
    m = _EXPLICIT_BACKTICK_ID_RE.match(first_line)
    if m:
        return m.group(1).strip()
    return None


def _parse_tree_markdown(text: str) -> dict[str, Any]:
    """Parse a TREE.md / TREE_NEXT.md into title, per-source settlement blocks, and ordered body entries."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    title: str | None = None
    settlement_blocks: list[str] = []
    entries: list[dict[str, Any]] = []

    idx = 0
    n = len(lines)
    # Skip leading blanks and grab H1 title if present
    while idx < n and not lines[idx].strip():
        idx += 1
    if idx < n and lines[idx].startswith("# "):
        title = lines[idx].strip()
        idx += 1

    current_section: str | None = None
    in_settlement = False
    compact_settlement = False
    settlement_buf: list[str] = []
    entry_buf: list[str] = []

    def _flush_settlement() -> None:
        nonlocal settlement_buf
        cleaned = "\n".join(settlement_buf).strip()
        if cleaned:
            settlement_blocks.append(cleaned)
        settlement_buf = []

    def _flush_entry() -> None:
        nonlocal entry_buf
        cleaned = "\n".join(entry_buf).strip()
        if cleaned:
            eid = _extract_explicit_entry_id(cleaned)
            entries.append(
                {
                    "entry_id": eid,
                    "section": current_section,
                    "raw_text": cleaned,
                    "normalized": _normalize_text_for_dedup(cleaned),
                }
            )
        entry_buf = []

    while idx < n:
        line = lines[idx]
        stripped = line.strip()

        if stripped == "<!-- gen2-host-section-end -->":
            if in_settlement:
                _flush_settlement()
                in_settlement = False
                compact_settlement = False
            idx += 1
            continue

        if line.startswith("## "):
            if in_settlement:
                _flush_settlement()
                in_settlement = False
                compact_settlement = False
            else:
                _flush_entry()
            if _SETTLEMENT_HEADING_RE.match(line):
                in_settlement = True
                compact_settlement = bool(_COMPACT_SETTLEMENT_HEADING_RE.match(line))
                settlement_buf.append(line)
            else:
                current_section = line[3:].strip()
                # If the heading itself carries an explicit [ID: ...], treat heading+body as one entry
                if _EXPLICIT_BRACKET_ID_RE.match(line):
                    entry_buf.append(line)
            idx += 1
            continue

        if in_settlement:
            if compact_settlement and not stripped and len(settlement_buf) > 1:
                _flush_settlement()
                in_settlement = False
                compact_settlement = False
                idx += 1
                continue
            settlement_buf.append(line)
            idx += 1
            continue

        # Body content outside Host settlement
        if not stripped:
            _flush_entry()
            idx += 1
            continue

        if _EXPLICIT_COMMENT_ID_RE.fullmatch(stripped):
            _flush_entry()
            entry_buf.append(line)
            idx += 1
            continue

        if _TOP_ITEM_START_RE.match(line):
            # If previous buffer only contains an entry-id comment, attach this item to it
            if entry_buf and all(_EXPLICIT_COMMENT_ID_RE.fullmatch(x.strip()) for x in entry_buf if x.strip()):
                entry_buf.append(line)
            else:
                _flush_entry()
                entry_buf.append(line)
            idx += 1
            continue

        entry_buf.append(line)
        idx += 1

    if in_settlement:
        _flush_settlement()
    else:
        _flush_entry()

    return {
        "title": title,
        "settlement_blocks": settlement_blocks,
        "entries": entries,
    }


def _compute_manifest_digest(manifest_without_digest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest_without_digest.items() if k != "manifest_digest_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _merge_materials_entries(sources: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically merge material file inventories across sources in selection order.

    - Same `(rel_path, sha256)` across multiple sources -> deduplicated preserving all `source_ids` and `mounts`.
    - Same `rel_path` with different `sha256` -> marked `conflict=True` with all variants kept side-by-side.
    """
    by_rel: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []

    for src in sources:
        sid = str(src["source_id"])
        mats = src.get("materials") or []
        if not isinstance(mats, list):
            continue
        for m in mats:
            if not isinstance(m, Mapping):
                continue
            mount = str(m.get("mount") or sid)
            files = m.get("files") or []
            if not isinstance(files, list):
                continue
            for f in files:
                if not isinstance(f, Mapping):
                    continue
                rel = str(f.get("rel_path") or "").strip()
                sha = str(f.get("sha256") or "").strip()
                size = int(f.get("size_bytes") or 0)
                if not rel or not sha:
                    continue
                if rel not in by_rel:
                    by_rel[rel] = []
                    order.append(rel)
                by_rel[rel].append(
                    {
                        "source_id": sid,
                        "mount": mount,
                        "rel_path": rel,
                        "sha256": sha,
                        "size_bytes": size,
                    }
                )

    merged: list[dict[str, Any]] = []
    for rel in order:
        rows = by_rel[rel]
        by_sha: dict[str, dict[str, Any]] = {}
        sha_order: list[str] = []
        for r in rows:
            sha = r["sha256"]
            if sha not in by_sha:
                sha_order.append(sha)
                by_sha[sha] = {
                    "sha256": sha,
                    "size_bytes": r["size_bytes"],
                    "source_ids": [r["source_id"]],
                    "mounts": [r["mount"]],
                }
            else:
                if r["source_id"] not in by_sha[sha]["source_ids"]:
                    by_sha[sha]["source_ids"].append(r["source_id"])
                if r["mount"] not in by_sha[sha]["mounts"]:
                    by_sha[sha]["mounts"].append(r["mount"])

        if len(sha_order) == 1:
            only = by_sha[sha_order[0]]
            merged.append(
                {
                    "rel_path": rel,
                    "conflict": False,
                    "sha256": only["sha256"],
                    "size_bytes": only["size_bytes"],
                    "source_ids": only["source_ids"],
                    "mounts": only["mounts"],
                }
            )
        else:
            all_sids: list[str] = []
            for sha in sha_order:
                for sid in by_sha[sha]["source_ids"]:
                    if sid not in all_sids:
                        all_sids.append(sid)
            merged.append(
                {
                    "rel_path": rel,
                    "conflict": True,
                    "source_ids": all_sids,
                    "variants": [by_sha[sha] for sha in sha_order],
                }
            )
    return merged


def _split_oversized_block(block: str, max_bytes: int) -> list[str]:
    """Split a single block larger than `max_bytes` along line boundaries without dropping text."""
    if _utf8_len(block) <= max_bytes:
        return [block]
    lines = block.splitlines()
    parts: list[str] = []
    cur: list[str] = []
    cur_bytes = 0
    budget = max(256, max_bytes - 160)
    for ln in lines:
        ln_bytes = _utf8_len(ln) + 1
        if ln_bytes > budget:
            # Split long single line safely on UTF-8 character boundary
            if cur:
                parts.append("\n".join(cur))
                cur = []
                cur_bytes = 0
            seg = ""
            for ch in ln:
                if _utf8_len(seg + ch) > budget:
                    parts.append(seg)
                    seg = ch
                else:
                    seg += ch
            if seg:
                parts.append(seg)
            continue
        if cur and cur_bytes + ln_bytes > budget:
            parts.append("\n".join(cur))
            cur = [ln]
            cur_bytes = ln_bytes
        else:
            cur.append(ln)
            cur_bytes += ln_bytes
    if cur:
        parts.append("\n".join(cur))
    return parts


def _render_entry_block(item: dict[str, Any]) -> str:
    if item["conflict"]:
        lines = [f"### [冲突: `{item['entry_id']}`]（按选择顺序并列保留）"]
        for v in item["variants"]:
            src_list = ", ".join(v["source_ids"])
            lines.append(f"- **[来源: {src_list}]**")
            for subline in v["raw_text"].splitlines():
                lines.append(f"  {subline}")
        return "\n".join(lines)

    src_list = ", ".join(item["source_ids"])
    raw = item["raw_text"]
    sec = item.get("section")
    prefix = f"[{sec}] " if sec else ""
    if raw.startswith(("- ", "* ")) or re.match(r"^\d+[.)]\s+", raw):
        first, sep, rest = raw.partition("\n")
        tagged_first = f"{first} （来源: `{src_list}`）"
        return f"{tagged_first}{sep}{rest}" if sep else tagged_first
    return f"- {prefix}{raw} （来源: `{src_list}`）"


def _build_chunked_volumes_and_index(
    *,
    manifest_sources: list[dict[str, Any]],
    settlement_sections: list[tuple[str, str]],
    merged_items: list[dict[str, Any]],
    missing_items: list[dict[str, Any]],
    conflicts_meta: list[dict[str, Any]],
    max_tree_bytes: int,
    max_volume_bytes: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Pack full settlements and entries into `volumes/vol_NNN.md` and emit a bounded master `TREE.md`."""
    # Construct unit blocks with provenance metadata
    units: list[dict[str, Any]] = []
    for sid, stext in settlement_sections:
        header = f"## 宿主机结算（来源: `{sid}`）\n\n{stext}"
        for part_idx, chunk_txt in enumerate(_split_oversized_block(header, max_volume_bytes), start=1):
            label = chunk_txt if part_idx == 1 else f"## 宿主机结算续段 {part_idx}（来源: `{sid}`）\n\n{chunk_txt}"
            units.append(
                {
                    "text": label,
                    "source_ids": [sid],
                    "is_entry": False,
                    "is_conflict": False,
                    "entry_id": None,
                }
            )

    for item in merged_items:
        rendered = _render_entry_block(item)
        for part_idx, chunk_txt in enumerate(_split_oversized_block(rendered, max_volume_bytes), start=1):
            txt = chunk_txt if part_idx == 1 else f"<!-- 续段 {part_idx} -->\n{chunk_txt}"
            units.append(
                {
                    "text": txt,
                    "source_ids": list(item["source_ids"]),
                    "is_entry": part_idx == 1,
                    "is_conflict": bool(item["conflict"] and part_idx == 1),
                    "entry_id": item.get("entry_id"),
                }
            )

    volumes: list[dict[str, Any]] = []
    conflict_to_vol: dict[str, str] = {}
    cur_blocks: list[str] = []
    cur_sids: list[str] = []
    cur_entries = 0
    cur_conflicts = 0
    cur_conflict_ids: list[str] = []

    def _finalize_volume() -> None:
        nonlocal cur_blocks, cur_sids, cur_entries, cur_conflicts, cur_conflict_ids
        if not cur_blocks:
            return
        vnum = len(volumes) + 1
        rel_path = f"volumes/vol_{vnum:03d}.md"
        v_header = f"# 合并记忆分卷 {vnum:03d}\n\n"
        content = v_header + "\n\n".join(cur_blocks) + "\n"
        raw = content.encode("utf-8")
        volumes.append(
            {
                "path": rel_path,
                "content": content,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "source_ids": list(cur_sids),
                "entry_count": cur_entries,
                "conflict_count": cur_conflicts,
            }
        )
        for cid in cur_conflict_ids:
            conflict_to_vol.setdefault(cid, rel_path)
        cur_blocks = []
        cur_sids = []
        cur_entries = 0
        cur_conflicts = 0
        cur_conflict_ids = []

    vol_overhead = 64
    for u in units:
        candidate = "\n\n".join([*cur_blocks, u["text"]]) + "\n"
        if cur_blocks and _utf8_len(candidate) + vol_overhead > max_volume_bytes:
            _finalize_volume()
        cur_blocks.append(u["text"])
        for sid in u["source_ids"]:
            if sid not in cur_sids:
                cur_sids.append(sid)
        if u["is_entry"]:
            cur_entries += 1
        if u["is_conflict"]:
            cur_conflicts += 1
            if u["entry_id"]:
                cur_conflict_ids.append(u["entry_id"])
    _finalize_volume()

    # Build bounded master TREE.md index using relative `volumes/vol_NNN.md` links (zero Host private paths!)
    idx_lines: list[str] = [
        "# 多源合并技术记忆（分卷索引）",
        "",
        f"- 合并模式：`merged_chunked`（主索引上限 `{max_tree_bytes}` 字节，完整正文见同级相对路径 `volumes/`）",
        f"- 来源序列（共 `{len(manifest_sources)}` 个）："
        + ", ".join(f"`{s['source_id']}`({s['status']})" for s in manifest_sources),
    ]
    if missing_items:
        idx_lines.extend(["", "## 缺失资料事实反馈"])
        for mi in missing_items:
            idx_lines.append(f"- `{mi['source_id']}` 缺 `{mi['part']}`：`{mi['reason']}`")

    if conflicts_meta:
        idx_lines.extend(["", "## 同 ID 冲突摘要（均并列保留，未改写）"])
        for cm in conflicts_meta:
            vref = conflict_to_vol.get(cm["entry_id"], "volumes/vol_001.md")
            srcs = ", ".join(cm["sources"])
            idx_lines.append(f"- `{cm['entry_id']}`（来源: `{srcs}`）-> `{vref}`")

    idx_lines.extend(
        [
            "",
            "## 分卷目录（相对路径，容器内位于 `/inputs/gen2/volumes/`）",
            "",
            "| 分卷 | 包含来源 | 条目数 | 冲突数 | 字节数 | SHA256(前12位) |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for v in volumes:
        srcs = ", ".join(v["source_ids"]) if v["source_ids"] else "none"
        idx_lines.append(
            f"| `{v['path']}` | `{srcs}` | {v['entry_count']} | {v['conflict_count']} | {v['bytes']} | `{v['sha256'][:12]}` |"
        )

    master_text = "\n".join(idx_lines) + "\n"
    # Guarantee master index strictly respects max_tree_bytes even with tiny test caps
    if _utf8_len(master_text) > max_tree_bytes:
        compact_lines = [
            "# 多源合并技术记忆（分卷索引）",
            f"- sources: {len(manifest_sources)} | volumes: {len(volumes)} | conflicts: {len(conflicts_meta)} | missing: {len(missing_items)}",
            "",
        ]
        for v in volumes:
            row = f"- `{v['path']}` bytes={v['bytes']} sha={v['sha256'][:12]}\n"
            if _utf8_len("\n".join(compact_lines) + "\n" + row) <= max_tree_bytes:
                compact_lines.append(row.rstrip("\n"))
        master_text = "\n".join(compact_lines) + "\n"
    return master_text, volumes


def merge_memory_sources(
    sources: Sequence[Mapping[str, Any]],
    *,
    expected_lane: str = "live",
    expected_task: str | None = None,
    expected_ruler_id: str | None = None,
    max_tree_bytes: int = DEFAULT_MAX_TREE_BYTES,
    max_volume_bytes: int | None = None,
) -> dict[str, Any]:
    """Pure in-memory deterministic merge of ordered memory sources (zero filesystem writes)."""
    if expected_lane != "live":
        return {"status": "blocked", "blocked_reason": "unsupported_lane"}
    if expected_task in UNSUPPORTED_MEMORY_TASKS:
        return {"status": "blocked", "blocked_reason": "unsupported_task"}
    if not isinstance(max_tree_bytes, int) or isinstance(max_tree_bytes, bool) or max_tree_bytes < MIN_MAX_TREE_BYTES:
        return {"status": "blocked", "blocked_reason": "invalid_max_tree_bytes"}
    eff_vol_bytes = max_volume_bytes if max_volume_bytes is not None else max_tree_bytes
    if not isinstance(eff_vol_bytes, int) or isinstance(eff_vol_bytes, bool) or eff_vol_bytes < MIN_MAX_TREE_BYTES:
        return {"status": "blocked", "blocked_reason": "invalid_max_volume_bytes"}

    # Explicit empty selection: NEVER implicitly backfill recent runs!
    if not sources:
        empty_manifest: dict[str, Any] = {
            "schema": MEMORY_MERGE_MANIFEST_SCHEMA,
            "lane": expected_lane,
            "task": expected_task,
            "expected_ruler_id": expected_ruler_id,
            "mode": "empty",
            "tree_file": "TREE.md",
            "tree_sha256": sha256_bytes(b""),
            "tree_bytes": 0,
            "max_tree_bytes": max_tree_bytes,
            "single_source_reuse": False,
            "reuse_source_tree_path": None,
            "sources": [],
            "volumes": [],
            "missing_items": [],
            "conflicts": [],
            "dedup_summary": {
                "total_raw_entries": 0,
                "unique_entries": 0,
                "dedup_merged_count": 0,
                "conflict_count": 0,
            },
            "materials": [],
        }
        empty_manifest["manifest_digest_sha256"] = _compute_manifest_digest(empty_manifest)
        return {
            "status": "empty",
            "blocked_reason": None,
            "mode": "empty",
            "auto_backfill_forbidden": True,
            "single_source_reuse": False,
            "reuse_source_tree_path": None,
            "reuse_source_tree_sha256": None,
            "tree_markdown": "",
            "volumes": [],
            "materials_merged": [],
            "missing_items": [],
            "conflicts": [],
            "dedup_summary": empty_manifest["dedup_summary"],
            "manifest": empty_manifest,
        }

    # Validate source list, uniqueness, lane/task, and tree-only ruler compatibility
    seen_sids: set[str] = set()
    manifest_sources: list[dict[str, Any]] = []
    missing_items: list[dict[str, Any]] = []
    active_tree_sources: list[dict[str, Any]] = []
    observed_tree_rulers: list[tuple[str, str | None]] = []
    observed_tasks: set[str] = set()

    for raw_src in sources:
        if not isinstance(raw_src, Mapping):
            return {"status": "blocked", "blocked_reason": "invalid_source_entry"}
        sid = str(raw_src.get("source_id") or "").strip()
        if not sid:
            return {"status": "blocked", "blocked_reason": "missing_source_id"}
        if sid in seen_sids:
            return {"status": "blocked", "blocked_reason": "duplicate_source_id", "source_id": sid}
        seen_sids.add(sid)

        src_lane = raw_src.get("lane")
        if src_lane is not None and str(src_lane) != "live":
            return {"status": "blocked", "blocked_reason": "unsupported_lane", "source_id": sid}
        src_task = raw_src.get("task")
        if src_task is not None and str(src_task) in UNSUPPORTED_MEMORY_TASKS:
            return {"status": "blocked", "blocked_reason": "unsupported_task", "source_id": sid}
        if expected_task is not None and src_task is not None and str(src_task) != expected_task:
            return {"status": "blocked", "blocked_reason": "task_mismatch", "source_id": sid}
        if src_task is not None and str(src_task).strip():
            observed_tasks.add(str(src_task).strip())

        raw_parts = raw_src.get("parts")
        if raw_parts is None:
            parts = ["tree"]
        elif isinstance(raw_parts, (list, tuple)):
            parts = [str(p).strip() for p in raw_parts if str(p).strip()]
        else:
            return {"status": "blocked", "blocked_reason": "invalid_parts", "source_id": sid}
        for p in parts:
            if p not in VALID_MEMORY_PARTS:
                return {"status": "blocked", "blocked_reason": f"invalid_part:{p}", "source_id": sid}

        for mp in raw_src.get("missing_parts") or []:
            if isinstance(mp, Mapping):
                missing_items.append(
                    {
                        "source_id": sid,
                        "part": str(mp.get("part") or "unknown"),
                        "reason": str(mp.get("reason") or "missing"),
                        "detail": str(mp.get("detail") or ""),
                    }
                )

        run_id = str(raw_src["run_id"]).strip() if raw_src.get("run_id") else None
        src_kind = str(raw_src.get("source_kind") or "run_u_local")
        ruler_id = (
            str(raw_src.get("semantic_ruler_id") or raw_src.get("ruler_id") or "").strip() or None
        )
        brief_path = str(raw_src["brief_path"]) if raw_src.get("brief_path") else None
        brief_sha = str(raw_src["brief_sha256"]) if raw_src.get("brief_sha256") else None

        wants_tree = "tree" in parts
        tree_text = raw_src.get("tree_text")
        tree_path = str(raw_src["tree_path"]) if raw_src.get("tree_path") else None
        tree_sha = str(raw_src["tree_sha256"]) if raw_src.get("tree_sha256") else None

        def _manifest_source_entry(
            status: str,
            *,
            m_tree_path: str | None = None,
            m_tree_sha256: str | None = None,
        ) -> dict[str, Any]:
            return {
                "source_id": sid,
                "run_id": run_id,
                "source_kind": src_kind,
                "parts": parts,
                "semantic_ruler_id": ruler_id,
                "tree_path": m_tree_path,
                "tree_sha256": m_tree_sha256,
                "brief_path": brief_path,
                "brief_sha256": brief_sha,
                "status": status,
            }

        if not wants_tree:
            # Non-tree source: preserved verbatim in `manifest["sources"]`, NOT validated as a tree!
            manifest_sources.append(_manifest_source_entry("non_tree_source"))
            continue

        if raw_src.get("revoked") is True:
            return {"status": "blocked", "blocked_reason": "source_tree_revoked", "source_id": sid}

        if not isinstance(tree_text, str) or not tree_text.strip():
            miss_reason = str(raw_src.get("missing_tree_reason") or "missing_tree_next")
            if not any(m["source_id"] == sid and m["part"] == "tree" for m in missing_items):
                missing_items.append(
                    {
                        "source_id": sid,
                        "part": "tree",
                        "reason": miss_reason,
                        "detail": "Selected source has no published tree.",
                    }
                )
            manifest_sources.append(
                _manifest_source_entry("no_u_local" if miss_reason == "missing_u_local" else "missing_tree")
            )
            continue

        # Tree-selected source with actual tree text -> enforce ruler checks
        if expected_ruler_id is not None:
            if not ruler_id:
                return {"status": "blocked", "blocked_reason": "ruler_missing", "source_id": sid}
            if ruler_id != expected_ruler_id:
                return {
                    "status": "blocked",
                    "blocked_reason": "ruler_mismatch",
                    "source_id": sid,
                    "expected_ruler_id": expected_ruler_id,
                    "source_ruler_id": ruler_id,
                }
        observed_tree_rulers.append((sid, ruler_id))

        eff_tree_sha = tree_sha or sha256_bytes(tree_text.encode("utf-8"))
        manifest_sources.append(
            _manifest_source_entry(
                "contract" if src_kind == "contract" else "ok",
                m_tree_path=tree_path,
                m_tree_sha256=eff_tree_sha,
            )
        )
        active_tree_sources.append(
            {
                "source_id": sid,
                "run_id": run_id,
                "tree_path": tree_path,
                "tree_sha256": eff_tree_sha,
                "tree_text": tree_text,
            }
        )

    # Cross-source ruler consistency when >=2 active tree sources exist (even if expected_ruler_id wasn't passed)
    if len(observed_tree_rulers) >= 2:
        non_null_rulers = {r for _, r in observed_tree_rulers if r}
        missing_ruler_sids = [sid for sid, r in observed_tree_rulers if not r]
        if non_null_rulers and missing_ruler_sids:
            return {
                "status": "blocked",
                "blocked_reason": "ruler_missing",
                "source_id": missing_ruler_sids[0],
            }
        if len(non_null_rulers) > 1:
            return {
                "status": "blocked",
                "blocked_reason": "ruler_mismatch",
                "observed_rulers": sorted(non_null_rulers),
            }

    materials_merged = _merge_materials_entries(sources)

    # Merge trees: preserve selection order, separate settlements per source, exact-ID dedup/conflict
    settlement_sections: list[tuple[str, str]] = []
    merged_items: list[dict[str, Any]] = []
    index_by_id: dict[str, int] = {}
    index_by_norm_no_id: dict[str, int] = {}
    total_raw_entries = 0
    dedup_merged_count = 0

    def _new_merged_item(entry_id: str | None, sec: str, raw_txt: str, norm: str, sid: str) -> dict[str, Any]:
        return {
            "entry_id": entry_id,
            "section": sec,
            "conflict": False,
            "raw_text": raw_txt,
            "normalized": norm,
            "source_ids": [sid],
            "variants": [{"normalized": norm, "raw_text": raw_txt, "source_ids": [sid]}],
        }

    for tsrc in active_tree_sources:
        sid = tsrc["source_id"]
        parsed = _parse_tree_markdown(tsrc["tree_text"])
        if parsed["settlement_blocks"]:
            settlement_sections.append((sid, "\n\n".join(parsed["settlement_blocks"])))
        for ent in parsed["entries"]:
            total_raw_entries += 1
            eid = ent["entry_id"]
            norm = ent["normalized"]
            raw_txt = ent["raw_text"]
            sec = ent["section"]

            if eid is not None:
                if eid not in index_by_id:
                    index_by_id[eid] = len(merged_items)
                    merged_items.append(_new_merged_item(eid, sec, raw_txt, norm, sid))
                else:
                    existing = merged_items[index_by_id[eid]]
                    matched_variant = None
                    for v in existing["variants"]:
                        if v["normalized"] == norm:
                            matched_variant = v
                            break
                    if matched_variant is not None:
                        if sid not in matched_variant["source_ids"]:
                            matched_variant["source_ids"].append(sid)
                        if sid not in existing["source_ids"]:
                            existing["source_ids"].append(sid)
                        dedup_merged_count += 1
                    else:
                        existing["conflict"] = True
                        if sid not in existing["source_ids"]:
                            existing["source_ids"].append(sid)
                        existing["variants"].append(
                            {"normalized": norm, "raw_text": raw_txt, "source_ids": [sid]}
                        )
            else:
                if norm in index_by_norm_no_id:
                    existing = merged_items[index_by_norm_no_id[norm]]
                    if sid not in existing["source_ids"]:
                        existing["source_ids"].append(sid)
                    dedup_merged_count += 1
                else:
                    index_by_norm_no_id[norm] = len(merged_items)
                    merged_items.append(_new_merged_item(None, sec, raw_txt, norm, sid))

    conflicts_meta = [
        {"entry_id": it["entry_id"], "sources": list(it["source_ids"])}
        for it in merged_items
        if it["conflict"]
    ]
    dedup_summary = {
        "total_raw_entries": total_raw_entries,
        "unique_entries": len(merged_items),
        "dedup_merged_count": dedup_merged_count,
        "conflict_count": len(conflicts_meta),
    }

    single_source_reuse = len(active_tree_sources) == 1
    reuse_path = active_tree_sources[0]["tree_path"] if single_source_reuse else None
    reuse_sha = active_tree_sources[0]["tree_sha256"] if single_source_reuse else None

    # Render merged markdown
    if not active_tree_sources:
        lines = [
            "# 多源记忆摘要（所选来源均无可用经验树）",
            "",
            "- 来源序列（未隐式补抓近轮）：" + ", ".join(f"`{s['source_id']}`({s['status']})" for s in manifest_sources),
        ]
        if missing_items:
            lines.extend(["", "## 缺失资料事实反馈"])
            for mi in missing_items:
                lines.append(f"- `{mi['source_id']}` 缺 `{mi['part']}`：`{mi['reason']}`")
        tree_md = "\n".join(lines) + "\n"
        volumes: list[dict[str, Any]] = []
        mode = "merged_single_file"
    else:
        body_lines: list[str] = [
            "# 多源合并技术记忆（按选择顺序）",
            "",
            "- 来源序列：" + ", ".join(f"`{s['source_id']}`({s['status']})" for s in manifest_sources),
            f"- 合并统计：原始条目 `{total_raw_entries}`，去重合并 `{dedup_merged_count}`，保留条目 `{len(merged_items)}`，同 ID 冲突 `{len(conflicts_meta)}`。",
        ]
        if missing_items:
            body_lines.extend(["", "## 缺失资料事实反馈"])
            for mi in missing_items:
                body_lines.append(f"- `{mi['source_id']}` 缺 `{mi['part']}`：`{mi['reason']}`")

        for sid, stext in settlement_sections:
            body_lines.extend(["", f"## 宿主机结算（来源: `{sid}`）", "", stext])

        if merged_items:
            body_lines.extend(["", "## 合并技术记忆条目"])
            for it in merged_items:
                body_lines.append("")
                body_lines.append(_render_entry_block(it))

        candidate_md = "\n".join(body_lines) + "\n"
        if _utf8_len(candidate_md) <= max_tree_bytes:
            tree_md = candidate_md
            volumes = []
            mode = "single_source" if single_source_reuse else "merged_single_file"
        else:
            tree_md, volumes = _build_chunked_volumes_and_index(
                manifest_sources=manifest_sources,
                settlement_sections=settlement_sections,
                merged_items=merged_items,
                missing_items=missing_items,
                conflicts_meta=conflicts_meta,
                max_tree_bytes=max_tree_bytes,
                max_volume_bytes=eff_vol_bytes,
            )
            mode = "merged_chunked"

    tree_raw = tree_md.encode("utf-8")
    manifest_volumes = [
        {
            "path": v["path"],
            "sha256": v["sha256"],
            "bytes": v["bytes"],
            "source_ids": v["source_ids"],
            "entry_count": v["entry_count"],
            "conflict_count": v["conflict_count"],
        }
        for v in volumes
    ]
    effective_task = expected_task
    if effective_task is None and len(observed_tasks) == 1:
        effective_task = next(iter(observed_tasks))
    manifest: dict[str, Any] = {
        "schema": MEMORY_MERGE_MANIFEST_SCHEMA,
        "lane": expected_lane,
        "task": effective_task,
        "expected_ruler_id": expected_ruler_id,
        "mode": mode,
        "tree_file": "TREE.md",
        "tree_sha256": sha256_bytes(tree_raw),
        "tree_bytes": len(tree_raw),
        "max_tree_bytes": max_tree_bytes,
        "single_source_reuse": single_source_reuse,
        "reuse_source_tree_path": reuse_path,
        "sources": manifest_sources,
        "volumes": manifest_volumes,
        "missing_items": missing_items,
        "conflicts": conflicts_meta,
        "dedup_summary": dedup_summary,
        "materials": materials_merged,
    }
    manifest["manifest_digest_sha256"] = _compute_manifest_digest(manifest)

    return {
        "status": "ok",
        "blocked_reason": None,
        "mode": mode,
        "auto_backfill_forbidden": True,
        "single_source_reuse": single_source_reuse,
        "reuse_source_tree_path": reuse_path,
        "reuse_source_tree_sha256": reuse_sha,
        "tree_markdown": tree_md,
        "volumes": volumes,
        "materials_merged": materials_merged,
        "missing_items": missing_items,
        "conflicts": conflicts_meta,
        "dedup_summary": dedup_summary,
        "manifest": manifest,
    }


def materialize_merged_memory(
    merge_result: Mapping[str, Any],
    output_dir: Path,
    *,
    allow_single_source_reuse: bool = True,
) -> dict[str, Any]:
    """Atomically write `TREE.md`, optional `volumes/vol_NNN.md`, and `MEMORY_MERGE_MANIFEST.json`.

    Never overwrites existing output directory if staging fails.
    """
    status = str(merge_result.get("status") or "")
    if status == "blocked":
        raise ValueError(f"Cannot materialize blocked merge result: {merge_result.get('blocked_reason')}")
    if status == "empty":
        return {
            "reused_source": False,
            "empty": True,
            "tree_path": None,
            "manifest_path": None,
            "volume_paths": [],
        }

    if allow_single_source_reuse and merge_result.get("single_source_reuse") and merge_result.get("reuse_source_tree_path"):
        return {
            "reused_source": True,
            "empty": False,
            "tree_path": str(merge_result["reuse_source_tree_path"]),
            "manifest_path": None,
            "volume_paths": [],
        }

    out = Path(output_dir)
    ensure_private_dir(out.parent)
    staging = out.parent / f".staging_memmerge_{out.name}_{os.getpid()}_{secrets.token_hex(4)}"
    ensure_private_dir(staging, confined_root=out.parent)
    try:
        atomic_write_text(staging / "TREE.md", str(merge_result["tree_markdown"]), mode=0o600, confined_root=staging)
        vol_rels: list[str] = []
        for vol in merge_result.get("volumes") or []:
            rel = str(vol["path"])
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ValueError(f"Unsafe volume relative path: {rel!r}")
            vpath = staging / rel
            assert_confined_to(vpath, staging, allow_missing_leaf=True)
            atomic_write_text(vpath, str(vol["content"]), mode=0o600, confined_root=staging)
            vol_rels.append(rel)
        atomic_write_json(
            staging / "MEMORY_MERGE_MANIFEST.json",
            dict(merge_result["manifest"]),
            mode=0o600,
            confined_root=staging,
        )
        publish_directory_generation(
            staging,
            out,
            confined_root=out.parent,
            required_existing_marker="MEMORY_MERGE_MANIFEST.json",
            expected_marker_identity={"schema": MEMORY_MERGE_MANIFEST_SCHEMA},
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "reused_source": False,
        "empty": False,
        "tree_path": str(out / "TREE.md"),
        "manifest_path": str(out / "MEMORY_MERGE_MANIFEST.json"),
        "volume_paths": [str(out / r) for r in vol_rels],
    }


def _check_path_allowed(path: Path, allowed_roots: Sequence[Path] | None) -> bool:
    if path.is_symlink():
        return False
    if not allowed_roots:
        return True
    for root in allowed_roots:
        try:
            assert_confined_to(path, Path(root), allow_missing_leaf=False)
            return True
        except ValueError:
            continue
    return False


def _scan_materials_dir(mat_path: Path, allowed_roots: Sequence[Path] | None) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not mat_path.exists():
        return None, "missing_materials_path"
    if mat_path.is_symlink():
        return None, "materials_symlink_rejected"
    if not _check_path_allowed(mat_path, allowed_roots):
        return None, "materials_outside_allowed_roots"
    files: list[dict[str, Any]] = []
    if mat_path.is_file():
        files.append(
            {
                "rel_path": mat_path.name,
                "sha256": sha256_file(mat_path),
                "size_bytes": mat_path.stat().st_size,
            }
        )
        return files, None
    if mat_path.is_dir():
        for root, dirnames, filenames in os.walk(mat_path, followlinks=False):
            dirnames.sort()
            filenames.sort()
            rp = Path(root)
            for fn in filenames:
                fp = rp / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = str(fp.relative_to(mat_path))
                files.append(
                    {
                        "rel_path": rel,
                        "sha256": sha256_file(fp),
                        "size_bytes": fp.stat().st_size,
                    }
                )
        return files, None
    return None, "materials_not_file_or_dir"


def merge_memory_from_paths(
    sources: Sequence[Mapping[str, Any]],
    *,
    expected_lane: str = "live",
    expected_task: str | None = None,
    expected_ruler_id: str | None = None,
    state_root: Path | None = None,
    allowed_source_roots: Sequence[Path] | None = None,
    max_tree_bytes: int = DEFAULT_MAX_TREE_BYTES,
    max_volume_bytes: int | None = None,
    output_dir: Path | None = None,
    allow_single_source_reuse: bool = True,
    require_sealed_if_state_root: bool = True,
) -> dict[str, Any]:
    """Host-side entrypoint for B: safely reads source paths, verifies real rulers/state/revocation, merges, and optionally materializes."""
    if expected_lane != "live":
        return {"status": "blocked", "blocked_reason": "unsupported_lane"}
    if expected_task in UNSUPPORTED_MEMORY_TASKS:
        return {"status": "blocked", "blocked_reason": "unsupported_task"}

    allowed_roots_tuple = tuple(Path(r) for r in allowed_source_roots) if allowed_source_roots else None
    resolved_sources: list[dict[str, Any]] = []

    for raw_src in sources:
        if not isinstance(raw_src, Mapping):
            return {"status": "blocked", "blocked_reason": "invalid_source_entry"}
        sid = str(raw_src.get("source_id") or "").strip()
        if not sid:
            return {"status": "blocked", "blocked_reason": "missing_source_id"}

        raw_parts = raw_src.get("parts")
        parts = ["tree"] if raw_parts is None else [str(p).strip() for p in raw_parts if str(p).strip()]
        run_id = str(raw_src["run_id"]).strip() if raw_src.get("run_id") else None
        src_kind = str(raw_src.get("source_kind") or "run_u_local")
        missing_parts: list[dict[str, str]] = []

        u_dir_raw = raw_src.get("u_local_dir")
        tree_path_raw = raw_src.get("tree_path")
        brief_path_raw = raw_src.get("brief_path")

        u_dir: Path | None = Path(u_dir_raw) if u_dir_raw else None
        tree_path: Path | None = Path(tree_path_raw) if tree_path_raw else None
        brief_path: Path | None = Path(brief_path_raw) if brief_path_raw else None

        if u_dir is None and tree_path is not None and tree_path.name == "TREE_NEXT.md" and (tree_path.parent / "U_REPORT.json").exists():
            u_dir = resolve_u_local_root_for_artifact(tree_path)
        # Determine source metadata (ruler, lane, task, revocation, publish_authorized) under shared lock when u-local exists
        ruler_id = str(raw_src.get("semantic_ruler_id") or raw_src.get("ruler_id") or "").strip() or None
        src_lane = str(raw_src.get("lane")) if raw_src.get("lane") is not None else None
        src_task = str(raw_src.get("task")) if raw_src.get("task") is not None else None
        tree_text: str | None = None
        tree_sha: str | None = None
        brief_sha: str | None = None
        missing_tree_reason: str | None = None
        revoked = False
        global_revoked = False

        if u_dir is not None:
            if not u_dir.exists():
                if "tree" in parts:
                    missing_tree_reason = "missing_u_local"
            elif u_dir.is_symlink() or not u_dir.is_dir():
                return {"status": "blocked", "blocked_reason": "source_u_local_symlink_rejected", "source_id": sid}
            elif not _check_path_allowed(u_dir, allowed_roots_tuple):
                return {"status": "blocked", "blocked_reason": "source_outside_allowed_roots", "source_id": sid}
            else:
                lock_p = u_dir.parent / f".{u_dir.name}.publish.lock"
                with readonly_shared_lock(lock_p):
                    pub_state = read_publish_state(u_dir)
                    global_revoked = bool(pub_state.get("revoked") or pub_state.get("invalid_state_file"))
                    if global_revoked or ("tree" in parts and pub_state.get("tree_revoked")):
                        revoked = True

                    gen = resolve_u_local_generation(u_dir, allow_legacy_flat=True)
                    if not gen["ok"]:
                        if (u_dir / "CURRENT.json").exists() or (u_dir / "CURRENT.json").is_symlink():
                            return {
                                "status": "blocked",
                                "blocked_reason": f"source_current_pointer_invalid:{gen.get('error_code')}",
                                "source_id": sid,
                            }
                        payload_dir = u_dir
                    else:
                        payload_dir = Path(gen["payload_dir"])

                    if tree_path is None and "tree" in parts:
                        cand_tree = payload_dir / "TREE_NEXT.md"
                        if cand_tree.exists():
                            tree_path = cand_tree
                    if brief_path is None and "brief" in parts:
                        cand_brief = payload_dir / "DEV_BRIEF_NEXT.md"
                        if cand_brief.exists():
                            brief_path = cand_brief

                    urep_p = payload_dir / "U_REPORT.json"
                    if urep_p.is_file() and not urep_p.is_symlink():
                        try:
                            urep = read_json_object(urep_p)
                        except Exception:
                            return {"status": "blocked", "blocked_reason": "source_u_report_invalid", "source_id": sid}
                        src_lane = str(urep.get("lane") or "")
                        src_task = str(urep.get("task") or "")
                        if urep.get("status") not in ("ok", "degraded"):
                            return {"status": "blocked", "blocked_reason": "source_u_report_not_ok", "source_id": sid}
                        if not run_id and isinstance(urep.get("run_id"), str) and urep["run_id"].strip():
                            run_id = urep["run_id"].strip()
                        if not ruler_id and isinstance(urep.get("semantic_ruler_id"), str) and urep["semantic_ruler_id"].strip():
                            ruler_id = urep["semantic_ruler_id"].strip()

                    t0p_p = payload_dir / "T0_PROMOTION.json"
                    if not ruler_id and t0p_p.is_file() and not t0p_p.is_symlink():
                        try:
                            t0p = read_json_object(t0p_p)
                            if isinstance(t0p.get("semantic_ruler_id"), str) and t0p["semantic_ruler_id"].strip():
                                ruler_id = t0p["semantic_ruler_id"].strip()
                        except Exception:
                            pass

                    pub_meta_p = payload_dir / "PUBLISH_META.json"
                    if "tree" in parts and pub_meta_p.is_file() and not pub_meta_p.is_symlink():
                        try:
                            pmeta = read_json_object(pub_meta_p)
                            if pmeta.get("publish_authorized") is False:
                                missing_tree_reason = "tree_not_publish_authorized"
                                tree_path = None
                        except Exception:
                            pass

                    if "tree" in parts and not revoked and missing_tree_reason is None and tree_path is not None:
                        if not tree_path.exists():
                            missing_tree_reason = "missing_tree_next"
                        elif tree_path.is_symlink() or not tree_path.is_file():
                            return {"status": "blocked", "blocked_reason": "source_tree_symlink_rejected", "source_id": sid}
                        elif not _check_path_allowed(tree_path, allowed_roots_tuple):
                            return {"status": "blocked", "blocked_reason": "source_outside_allowed_roots", "source_id": sid}
                        else:
                            raw_bytes = tree_path.read_bytes()
                            tree_text = raw_bytes.decode("utf-8")
                            tree_sha = sha256_bytes(raw_bytes)
        elif "tree" in parts and tree_path is not None:
            # Direct tree path without U_REPORT (e.g. contract tree or standalone TREE_NEXT.md)
            if not tree_path.exists():
                missing_tree_reason = "missing_tree_next"
            elif tree_path.is_symlink() or not tree_path.is_file():
                return {"status": "blocked", "blocked_reason": "source_tree_symlink_rejected", "source_id": sid}
            elif not _check_path_allowed(tree_path, allowed_roots_tuple):
                return {"status": "blocked", "blocked_reason": "source_outside_allowed_roots", "source_id": sid}
            else:
                owner_u = resolve_u_local_root_for_artifact(tree_path)
                with readonly_shared_lock(owner_u.parent / f".{owner_u.name}.publish.lock"):
                    pub_state = read_publish_state(owner_u)
                    if pub_state.get("tree_revoked") or pub_state.get("revoked") or pub_state.get("invalid_state_file"):
                        revoked = True
                    else:
                        raw_bytes = tree_path.read_bytes()
                        tree_text = raw_bytes.decode("utf-8")
                        tree_sha = sha256_bytes(raw_bytes)
        elif "tree" in parts:
            missing_tree_reason = "missing_u_local" if u_dir_raw is None else "missing_tree_next"

        # Optional state_root sealed verification for run_u_local tree sources
        if (
            state_root is not None
            and require_sealed_if_state_root
            and "tree" in parts
            and tree_text is not None
            and src_kind == "run_u_local"
            and run_id
        ):
            try:
                validate_single_segment(run_id, "run_id")
                sdir = Path(state_root) / run_id
                if (sdir / "RUN.json").is_file():
                    rdoc = read_json_object(sdir / "RUN.json")
                    jdoc = read_json_object(sdir / "JUDGE.json") if (sdir / "JUDGE.json").is_file() else {}
                    ok_s, err_s = verify_run_sealed_exit(sdir, rdoc, jdoc)
                    if not ok_s:
                        return {
                            "status": "blocked",
                            "blocked_reason": f"source_run_unsealed:{err_s}",
                            "source_id": sid,
                        }
            except Exception:
                return {"status": "blocked", "blocked_reason": "source_state_verification_failed", "source_id": sid}

        # Check brief
        if "brief" in parts:
            if global_revoked:
                missing_parts.append(
                    {
                        "part": "brief",
                        "reason": "revoked",
                        "detail": "Selected source is globally revoked in PUBLISH_STATE.json.",
                    }
                )
            elif brief_path is not None and brief_path.is_file() and not brief_path.is_symlink():
                if not _check_path_allowed(brief_path, allowed_roots_tuple):
                    return {"status": "blocked", "blocked_reason": "source_outside_allowed_roots", "source_id": sid}
                brief_sha = sha256_file(brief_path)
            else:
                missing_parts.append(
                    {
                        "part": "brief",
                        "reason": "missing_brief",
                        "detail": "Selected source has no DEV_BRIEF_NEXT.md.",
                    }
                )
                brief_path = None

        # Check materials
        resolved_mats: list[dict[str, Any]] = []
        raw_mats = raw_src.get("materials")
        if "materials" in parts:
            mat_specs = list(raw_mats) if isinstance(raw_mats, list) else []
            if not mat_specs and u_dir is not None and (u_dir / "readonly_notes_bundle").is_dir():
                mat_specs = [{"path": str(u_dir / "readonly_notes_bundle"), "mount": f"prior-{sid}"}]
            if not mat_specs:
                missing_parts.append(
                    {
                        "part": "materials",
                        "reason": "missing_materials",
                        "detail": "Selected source has no materials directory.",
                    }
                )
            for ms in mat_specs:
                if not isinstance(ms, Mapping) or not ms.get("path"):
                    continue
                mp = Path(str(ms["path"]))
                mount = str(ms.get("mount") or sid)
                scanned, err = _scan_materials_dir(mp, allowed_roots_tuple)
                if err is not None:
                    missing_parts.append({"part": "materials", "reason": err, "detail": mount})
                else:
                    resolved_mats.append({"path": str(mp), "mount": mount, "files": scanned or []})

        resolved_sources.append(
            {
                "source_id": sid,
                "run_id": run_id,
                "source_kind": src_kind,
                "parts": parts,
                "lane": src_lane,
                "task": src_task,
                "semantic_ruler_id": ruler_id,
                "tree_path": str(tree_path.resolve()) if (tree_path is not None and tree_text is not None) else None,
                "tree_sha256": tree_sha,
                "tree_text": tree_text,
                "missing_tree_reason": missing_tree_reason,
                "revoked": revoked,
                "brief_path": str(brief_path.resolve()) if (brief_path is not None and brief_sha is not None) else None,
                "brief_sha256": brief_sha,
                "materials": resolved_mats,
                "missing_parts": missing_parts,
            }
        )

    res = merge_memory_sources(
        resolved_sources,
        expected_lane=expected_lane,
        expected_task=expected_task,
        expected_ruler_id=expected_ruler_id,
        max_tree_bytes=max_tree_bytes,
        max_volume_bytes=max_volume_bytes,
    )
    if output_dir is not None and res["status"] in ("ok", "empty"):
        res["materialized"] = materialize_merged_memory(
            res,
            Path(output_dir),
            allow_single_source_reuse=allow_single_source_reuse,
        )
    return res


def verify_merged_memory_bundle(
    tree_path: Path,
    *,
    manifest_path: Path | None = None,
    expected_sources: Sequence[Mapping[str, Any]] | None = None,
    expected_trees: Mapping[str, tuple[Path | str, str | None]] | None = None,
    expected_ruler_id: str | None = None,
    expected_lane: str = "live",
    expected_task: str | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Host-side verifier equivalent to K/D's 6-step pure-stdlib verification contract."""
    tp = Path(tree_path)
    mp = Path(manifest_path) if manifest_path is not None else (tp.parent / "MEMORY_MERGE_MANIFEST.json")
    errors: list[str] = []

    if tp.is_symlink() or not tp.is_file():
        return {"ok": False, "errors": ["tree_path_missing_or_symlink"], "volumes": {}}
    if mp.is_symlink() or not mp.is_file():
        return {"ok": False, "errors": ["manifest_missing_or_symlink"], "volumes": {}}
    if allowed_roots:
        allowed_tuple = tuple(Path(r) for r in allowed_roots)
        if not _check_path_allowed(tp, allowed_tuple) or not _check_path_allowed(mp, allowed_tuple):
            return {"ok": False, "errors": ["bundle_outside_allowed_roots"], "volumes": {}}

    try:
        manifest = read_json_object(mp)
    except Exception:
        return {"ok": False, "errors": ["manifest_invalid_json"], "volumes": {}}

    if manifest.get("schema") != MEMORY_MERGE_MANIFEST_SCHEMA:
        errors.append("manifest_schema_mismatch")
    if manifest.get("lane") != expected_lane or manifest.get("lane") != "live":
        errors.append("manifest_lane_invalid")
    if expected_task is not None and manifest.get("task") not in (None, expected_task):
        errors.append("manifest_task_mismatch")
    mode = str(manifest.get("mode") or "")
    if mode not in ("single_source", "merged_single_file", "merged_chunked"):
        errors.append(f"manifest_mode_invalid:{mode}")

    expected_digest = _compute_manifest_digest(manifest)
    if manifest.get("manifest_digest_sha256") != expected_digest:
        errors.append("manifest_digest_mismatch")

    # Step 3: Tree & volume bytes/SHA256 verification
    if tp.name != manifest.get("tree_file"):
        errors.append("tree_filename_mismatch")
    actual_tree_bytes = tp.read_bytes()
    if sha256_bytes(actual_tree_bytes) != manifest.get("tree_sha256"):
        errors.append("tree_sha256_mismatch")
    if len(actual_tree_bytes) != manifest.get("tree_bytes"):
        errors.append("tree_bytes_mismatch")
    max_tb = manifest.get("max_tree_bytes")
    if not isinstance(max_tb, int) or len(actual_tree_bytes) > max_tb:
        errors.append("tree_exceeds_max_bytes")

    verified_volumes: dict[str, Path] = {}
    raw_vols = manifest.get("volumes")
    if not isinstance(raw_vols, list):
        errors.append("manifest_volumes_invalid")
        raw_vols = []
    if mode == "merged_chunked" and not raw_vols:
        errors.append("chunked_mode_missing_volumes")

    for v in raw_vols:
        if not isinstance(v, dict):
            errors.append("volume_entry_invalid")
            continue
        rel = str(v.get("path") or "")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            errors.append(f"volume_unsafe_path:{rel}")
            continue
        vpath = tp.parent / rel
        try:
            assert_confined_to(vpath, tp.parent, allow_missing_leaf=False)
        except ValueError:
            errors.append(f"volume_escape_or_symlink:{rel}")
            continue
        if not vpath.is_file() or vpath.is_symlink():
            errors.append(f"volume_missing_or_symlink:{rel}")
            continue
        vraw = vpath.read_bytes()
        if sha256_bytes(vraw) != v.get("sha256") or len(vraw) != v.get("bytes"):
            errors.append(f"volume_sha_or_size_mismatch:{rel}")
            continue
        verified_volumes[rel] = vpath.resolve()

    # Step 4 & 5 & 6: Source order (full sequence including non-tree!), source drift, ruler match, revocation
    m_sources = manifest.get("sources")
    if not isinstance(m_sources, list):
        errors.append("manifest_sources_invalid")
        m_sources = []

    if expected_sources is not None:
        exp_ids = [str(s.get("source_id") or "") for s in expected_sources]
        act_ids = [str(s.get("source_id") or "") for s in m_sources if isinstance(s, dict)]
        if act_ids != exp_ids:
            errors.append("sources_order_or_membership_mismatch")

    if expected_ruler_id is not None and manifest.get("expected_ruler_id") != expected_ruler_id:
        errors.append("manifest_expected_ruler_mismatch")

    def _verify_manifest_source_tree(tree_p: Path, *, expected_sha: Any, sid: str, missing_code: str) -> None:
        is_u_local_tree = (
            tree_p.parent.name == "u-local"
            or (tree_p.parent.parent.name == GENERATIONS_DIRNAME and tree_p.parent.parent.parent.name == "u-local")
        )
        if is_u_local_tree:
            u_root = resolve_u_local_root_for_artifact(tree_p)
            with readonly_shared_lock(publish_lock_path(u_root)):
                pstate = read_publish_state(u_root)
                if pstate.get("invalid_state_file") or pstate.get("tree_revoked") or pstate.get("revoked"):
                    errors.append(f"source_tree_revoked:{sid}")
                    return
                gen_info = resolve_u_local_generation(u_root, allow_legacy_flat=True)
                if not gen_info["ok"] or gen_info["payload_dir"] is None:
                    errors.append(f"source_tree_invalid_generation:{sid}")
                    return
                if not tree_p.is_file() or tree_p.is_symlink():
                    errors.append(f"{missing_code}:{sid}")
                    return
                expected_active = Path(gen_info["payload_dir"]) / tree_p.name
                try:
                    if tree_p.resolve(strict=True) != expected_active.resolve(strict=True):
                        errors.append(f"source_tree_generation_mismatch:{sid}")
                        return
                except OSError:
                    errors.append(f"{missing_code}:{sid}")
                    return
                if sha256_file(tree_p) != expected_sha:
                    errors.append(f"source_tree_drift:{sid}")
            return

        if not tree_p.is_file() or tree_p.is_symlink():
            errors.append(f"{missing_code}:{sid}")
        elif sha256_file(tree_p) != expected_sha:
            errors.append(f"source_tree_drift:{sid}")
        else:
            pstate = read_publish_state(tree_p.parent)
            if pstate.get("invalid_state_file") or pstate.get("tree_revoked") or pstate.get("revoked"):
                errors.append(f"source_tree_revoked:{sid}")

    seen_manifest_sids: set[str] = set()
    for s in m_sources:
        if not isinstance(s, dict):
            errors.append("manifest_source_entry_invalid")
            continue
        sid = str(s.get("source_id") or "")
        if not sid or sid in seen_manifest_sids:
            errors.append(f"manifest_duplicate_or_empty_source_id:{sid}")
            continue
        seen_manifest_sids.add(sid)

        s_status = str(s.get("status") or "")
        if s_status == "non_tree_source":
            if s.get("tree_path") is not None or s.get("tree_sha256") is not None:
                errors.append(f"non_tree_source_has_tree:{sid}")
            continue

        if s_status in ("ok", "contract"):
            if expected_ruler_id is not None:
                sr = s.get("semantic_ruler_id")
                if not isinstance(sr, str) or sr != expected_ruler_id:
                    errors.append(f"source_ruler_mismatch:{sid}")
            stree_raw = s.get("tree_path")
            if expected_trees is not None and sid in expected_trees:
                exp_tp, exp_sr = expected_trees[sid]
                exp_tp_p = Path(exp_tp)
                if exp_sr is not None and s.get("semantic_ruler_id") != exp_sr:
                    errors.append(f"expected_tree_ruler_mismatch:{sid}")
                _verify_manifest_source_tree(
                    exp_tp_p,
                    expected_sha=s.get("tree_sha256"),
                    sid=sid,
                    missing_code="expected_tree_missing",
                )
            elif isinstance(stree_raw, str) and stree_raw:
                _verify_manifest_source_tree(
                    Path(stree_raw),
                    expected_sha=s.get("tree_sha256"),
                    sid=sid,
                    missing_code="source_tree_missing_on_disk",
                )

    if expected_trees is not None:
        m_by_id = {str(s.get("source_id") or ""): s for s in m_sources if isinstance(s, dict)}
        for sid in expected_trees:
            if sid not in m_by_id:
                errors.append(f"expected_tree_source_missing_in_manifest:{sid}")
            elif m_by_id[sid].get("status") not in ("ok", "contract"):
                errors.append(f"expected_tree_source_not_active:{sid}")

    conflict_count = int((manifest.get("dedup_summary") or {}).get("conflict_count") or 0)
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "conflict_count": conflict_count,
        "volumes": verified_volumes,
        "manifest": manifest,
    }
