"""Strictly read-only inspector for Gen 2 run bundles and Launcher pre-launch resource packs."""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from board.gen2 import _is_within_root, _read_json_safe, discover_gen2_run_dirs, resolve_gen2_run_dir_fast

MAX_BUNDLE_FILE_BYTES = 262144  # 256 KB hard cap
MAX_SCAN_DEPTH = 4
MAX_ITEMS_PER_SECTION = 120

_TEXT_EXTS = {
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".py",
    ".ts",
    ".js",
    ".sh",
    ".toml",
    ".cfg",
    ".ini",
    ".csv",
    ".jsonl",
    ".ipynb",
}
_TEXT_NAMES = {"dockerfile", "makefile", "license", "notice", "sha256sums", "readme"}
_FORBIDDEN_EXACT = {
    "accounts.json",
    "platform_config.json",
    "models.json",
    "pi-chatgpt-subscription.json",
}
_FORBIDDEN_EXTS = {".env", ".key", ".pem", ".p12"}
_FORBIDDEN_SUBSTRS = ("secret", "token", "credential", "password", "truth")
_SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "blobs",
    "site-packages",
}
_SUMMARY_ONLY_DIR_NAMES = {
    "kaggle-input",
    "kaggle-models",
    "kaggle-kernels",
    "official",
    "extra-open-data",
    "eval-v2-input",
    "local-py311-wheels",
    "runtime",
    "screenshots",
    "assets",
    "outputs",
}


def _is_forbidden_name(name: str) -> bool:
    low = (name or "").strip().lower()
    if not low:
        return True
    if low in _FORBIDDEN_EXACT:
        return True
    if Path(low).suffix in _FORBIDDEN_EXTS:
        return True
    return any(tok in low for tok in _FORBIDDEN_SUBSTRS)


def _is_readable_text_file(path: Path) -> bool:
    low = path.name.lower()
    if _is_forbidden_name(low) or low.endswith(".lock"):
        return False
    if path.suffix.lower() in _TEXT_EXTS:
        return True
    stem = low.split(".")[0]
    return low in _TEXT_NAMES or stem in _TEXT_NAMES


def _extract_skill_name(skill_md: Path) -> str:
    fallback = skill_md.parent.name
    try:
        with skill_md.open("rb") as fh:
            raw = fh.read(1024)
        text = raw.decode("utf-8", errors="replace")
    except OSError:
        return fallback
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:25]:
            s = line.strip()
            if s == "---":
                break
            if s.lower().startswith("name:"):
                val = s.split(":", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return fallback


def _extract_md_title(path: Path) -> Optional[str]:
    if path.suffix.lower() != ".md":
        return None
    try:
        with path.open("rb") as fh:
            raw = fh.read(512)
        text = raw.decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            title = s.lstrip("#").strip()
            if title:
                return title[:100]
    return None


def _item_sort_key(item: Dict[str, Any]) -> Tuple[int, int, str]:
    rel = str(item.get("rel_path") or "").lower()
    kind = str(item.get("kind") or "file")
    if kind == "dir_summary":
        return (4, 0, rel)
    if not item.get("readable", False):
        return (3, 0, rel)
    is_md = rel.endswith(".md")
    if (
        rel.endswith("skill.md")
        or rel.startswith("past-research/")
        or rel.startswith("dr")
        or rel.startswith("docs/")
        or rel.startswith("references/")
        or "research" in rel
        or rel.endswith("tree.md")
        or rel.endswith("goal.md")
        or rel.endswith("opening.md")
        or "dev_brief" in rel
    ):
        return (0, 0 if is_md else 1, rel)
    if is_md:
        return (1, 0, rel)
    return (2, 0, rel)


def _make_file_entry(root: Path, fpath: Path) -> Optional[Dict[str, Any]]:
    if _is_forbidden_name(fpath.name) or fpath.name.lower().endswith(".lock"):
        return None
    try:
        st = fpath.stat()
        rel = fpath.relative_to(root).as_posix()
    except (OSError, ValueError):
        return None
    readable = _is_readable_text_file(fpath)
    is_md = fpath.suffix.lower() == ".md"
    title: Optional[str] = None
    if readable and is_md:
        if fpath.name.lower() == "skill.md":
            title = f"Skill: {_extract_skill_name(fpath)}"
        else:
            title = _extract_md_title(fpath)
    return {
        "rel_path": rel,
        "name": fpath.name,
        "kind": "file",
        "size_bytes": int(st.st_size),
        "mtime": float(st.st_mtime),
        "readable": readable,
        "is_markdown": is_md,
        "title": title,
    }


def _make_dir_summary_entry(root: Path, dpath: Path) -> Optional[Dict[str, Any]]:
    try:
        rel = dpath.relative_to(root).as_posix()
        children = [
            c.name
            for c in dpath.iterdir()
            if not c.name.startswith(".") and not _is_forbidden_name(c.name)
        ]
    except (OSError, ValueError):
        return None
    children.sort(key=str.lower)
    return {
        "rel_path": rel,
        "name": dpath.name,
        "kind": "dir_summary",
        "size_bytes": None,
        "mtime": None,
        "readable": False,
        "is_markdown": False,
        "title": f"目录摘要 · {len(children)} 项",
        "child_count": len(children),
        "dir_children": children[:20],
    }


def _scan_dir_items(
    root: Path,
    *,
    max_depth: int = MAX_SCAN_DEPTH,
    max_items: int = MAX_ITEMS_PER_SECTION,
    summary_dirs: bool = False,
) -> Tuple[List[Dict[str, Any]], bool]:
    if not root.is_dir():
        return [], False
    try:
        resolved_root = root.resolve(strict=True)
    except OSError:
        return [], False

    items: List[Dict[str, Any]] = []
    truncated = False
    queue: deque[Tuple[Path, int]] = deque([(resolved_root, 0)])
    visited_real: Set[Path] = set()

    while queue:
        cur, depth = queue.popleft()
        try:
            real_cur = cur.resolve(strict=True)
        except OSError:
            continue
        if real_cur in visited_real or not _is_within_root(real_cur, resolved_root):
            continue
        visited_real.add(real_cur)

        try:
            children = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue

        for child in children:
            cname = child.name
            if cname.startswith("."):
                continue
            if child.is_symlink():
                try:
                    real_child = child.resolve(strict=True)
                except OSError:
                    continue
                if not _is_within_root(real_child, resolved_root):
                    continue
            if child.is_dir():
                low_name = cname.lower()
                if low_name in _SKIP_DIR_NAMES:
                    continue
                if summary_dirs and low_name in _SUMMARY_ONLY_DIR_NAMES:
                    entry = _make_dir_summary_entry(resolved_root, child)
                    if entry is not None:
                        items.append(entry)
                    continue
                if depth + 1 < max_depth:
                    queue.append((child, depth + 1))
                elif summary_dirs:
                    entry = _make_dir_summary_entry(resolved_root, child)
                    if entry is not None:
                        items.append(entry)
            elif child.is_file():
                entry = _make_file_entry(resolved_root, child)
                if entry is not None:
                    items.append(entry)

    items.sort(key=_item_sort_key)
    if len(items) > max_items:
        items = items[:max_items]
        truncated = True
    return items, truncated


def _validate_rel_path(rel_path: str) -> Optional[str]:
    rp = (rel_path or "").strip()
    if not rp or rp.startswith("/") or "\\" in rp or "\x00" in rp:
        return None
    parts = Path(rp).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    if any(p.startswith(".") for p in parts):
        return None
    return Path(*parts).as_posix()


def _read_safe_text_file(
    root: Path,
    rel_path: str,
    *,
    allowed_roots: Sequence[Path],
    max_bytes: int = MAX_BUNDLE_FILE_BYTES,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    clean_rel = _validate_rel_path(rel_path)
    if clean_rel is None:
        return None, "invalid_path"

    try:
        resolved_root = root.resolve(strict=True)
        resolved_allowed = [Path(ar).resolve(strict=True) for ar in allowed_roots if Path(ar).exists()]
    except OSError:
        return None, "forbidden_path"

    if not any(_is_within_root(resolved_root, ar) for ar in resolved_allowed):
        return None, "forbidden_path"

    raw_cand = resolved_root / clean_rel
    if not raw_cand.exists():
        return None, "file_not_found"
    try:
        cand = raw_cand.resolve(strict=True)
    except OSError:
        return None, "file_not_found"

    if not _is_within_root(cand, resolved_root):
        return None, "forbidden_path"
    if not any(_is_within_root(cand, ar) for ar in resolved_allowed):
        return None, "forbidden_path"
    if not cand.is_file():
        return None, "file_not_found"
    if _is_forbidden_name(cand.name):
        return None, "forbidden_path"
    if not _is_readable_text_file(cand):
        return None, "binary_file_not_readable"

    try:
        st = cand.stat()
        cap = max(1024, min(int(max_bytes), MAX_BUNDLE_FILE_BYTES))
        with cand.open("rb") as fh:
            raw = fh.read(cap + 1)
        truncated = len(raw) > cap
        if truncated:
            raw = raw[:cap]
        content = raw.decode("utf-8", errors="replace")
        return (
            {
                "rel_path": clean_rel,
                "name": cand.name,
                "size_bytes": int(st.st_size),
                "truncated": truncated,
                "updated_at": float(st.st_mtime),
                "lines": len(content.splitlines()),
                "is_markdown": cand.suffix.lower() == ".md",
                "content": content,
            },
            None,
        )
    except OSError:
        return None, "read_error"


def _resolve_gen2_run_dir(
    run_id: str,
    roots: Sequence[str],
    state_dir: Optional[Path] = None,
    known_run_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], List[Path], Optional[str]]:
    rid = (run_id or "").strip()
    if not rid or "/" in rid or "\\" in rid or ".." in rid or "\x00" in rid:
        return None, [], "invalid_run_id"

    allowed_roots = [Path(r).resolve() for r in roots if r and Path(r).exists()]
    if state_dir is not None and state_dir.exists():
        allowed_roots.append(state_dir.resolve())

    target_dir = resolve_gen2_run_dir_fast(
        rid,
        allowed_roots,
        state_dir=state_dir,
        known_run_dir=known_run_dir,
    )
    if target_dir is None:
        discovered = discover_gen2_run_dirs(roots, state_dir=state_dir)
        for rdir, _pdir in discovered:
            parsed_id = None
            for fname in ("LIVE_STATUS.json", "BOARD_SUMMARY.json", "RUN_MANIFEST.json"):
                doc = _read_json_safe(rdir / fname)
                if doc and doc.get("run_id"):
                    parsed_id = str(doc["run_id"])
                    break
            if rid in {rdir.name, parsed_id}:
                target_dir = rdir.resolve()
                break

    if target_dir is None:
        return None, allowed_roots, "run_not_found"
    if not any(_is_within_root(target_dir, ar) for ar in allowed_roots):
        return None, allowed_roots, "forbidden_path"
    return target_dir, allowed_roots, None


def _build_run_sections(
    run_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[Path, Sequence[Path], Optional[Set[str]]]]]:
    sections: List[Dict[str, Any]] = []
    root_map: Dict[str, Tuple[Path, Sequence[Path], Optional[Set[str]]]] = {}

    dir_specs = [
        ("skills", "核心 Skills (public-skills)", "skills", run_dir / "public-skills", 3),
        ("research", "深度调研 (dr)", "research", run_dir / "dr", 4),
        ("facts", "公开事实与诊断 (public-facts)", "facts", run_dir / "public-facts", 3),
        ("config", "上下文与配置 (public-config)", "config", run_dir / "public-config", 3),
        ("extensions", "Pi 扩展 (public-extensions)", "extensions", run_dir / "public-extensions", 2),
    ]
    for sec_id, label, category, sub_dir, depth in dir_specs:
        if sub_dir.is_dir() and _is_within_root(sub_dir, run_dir):
            items, truncated = _scan_dir_items(sub_dir, max_depth=depth, summary_dirs=True)
            sections.append(
                {
                    "id": sec_id,
                    "label": label,
                    "category": category,
                    "enabled": True,
                    "summary": f"{len(items)} 项" if items else "目录为空",
                    "truncated": truncated,
                    "items": items,
                }
            )
            root_map[sec_id] = (sub_dir, [run_dir], None)
        else:
            sections.append(
                {
                    "id": sec_id,
                    "label": label,
                    "category": category,
                    "enabled": False,
                    "summary": "该轮次未挂载或目录不存在",
                    "truncated": False,
                    "items": [],
                }
            )

    # Curated top-level docs/receipts + NOTES.md + u-local published briefs
    run_doc_candidates: List[Path] = []
    try:
        for child in sorted(run_dir.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith(".") or not child.is_file():
                continue
            if child.is_symlink():
                try:
                    if not _is_within_root(child.resolve(strict=True), run_dir):
                        continue
                except OSError:
                    continue
            run_doc_candidates.append(child)
    except OSError:
        pass

    for extra_rel in (
        "work/NOTES.md",
        "trajectory/NOTES.md",
        "u-local/DEV_BRIEF_NEXT.md",
        "u-local/TREE_NEXT.md",
    ):
        cand = run_dir / extra_rel
        if cand.is_file():
            try:
                if _is_within_root(cand.resolve(strict=True), run_dir):
                    run_doc_candidates.append(cand)
            except OSError:
                pass

    run_doc_items: List[Dict[str, Any]] = []
    seen_rel: Set[str] = set()
    for fpath in run_doc_candidates:
        entry = _make_file_entry(run_dir, fpath)
        if entry is None or entry["rel_path"] in seen_rel:
            continue
        seen_rel.add(entry["rel_path"])
        run_doc_items.append(entry)
    run_doc_items.sort(key=_item_sort_key)

    sections.append(
        {
            "id": "run_docs",
            "label": "运行文档与回执 (run_docs)",
            "category": "docs",
            "enabled": bool(run_doc_items),
            "summary": f"{len(run_doc_items)} 项" if run_doc_items else "无顶层文档",
            "truncated": False,
            "items": run_doc_items,
        }
    )
    if run_doc_items:
        allowed_doc_rels = {it["rel_path"] for it in run_doc_items}
        root_map["run_docs"] = (run_dir, [run_dir], allowed_doc_rels)

    return sections, root_map


def inspect_gen2_run_bundle(
    run_id: str,
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    known_run_dir: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    run_dir, _allowed, err = _resolve_gen2_run_dir(
        run_id,
        roots,
        state_dir=state_dir,
        known_run_dir=known_run_dir,
    )
    if err or run_dir is None:
        return None, err

    sections, _ = _build_run_sections(run_dir)
    skills_detected: List[str] = []
    skills_dir = run_dir / "public-skills"
    if skills_dir.is_dir():
        for it in sections[0].get("items", []):
            if str(it.get("name") or "").lower() == "skill.md":
                sp = (skills_dir / it["rel_path"]).resolve()
                if _is_within_root(sp, skills_dir) and sp.is_file():
                    skills_detected.append(_extract_skill_name(sp))

    research_count = 0
    total_files = 0
    for sec in sections:
        sec_items = sec.get("items") or []
        total_files += len(sec_items)
        if sec.get("id") in ("research", "facts"):
            research_count += sum(
                1 for it in sec_items if it.get("readable") and it.get("is_markdown")
            )

    return (
        {
            "mode": "run",
            "run_id": run_id,
            "title": run_id,
            "subtitle": str(run_dir),
            "skills_detected": skills_detected,
            "research_count": research_count,
            "total_files": total_files,
            "sections": sections,
        },
        None,
    )


def read_gen2_run_bundle_file(
    run_id: str,
    section_id: str,
    rel_path: str,
    roots: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
    known_run_dir: Optional[Path] = None,
    max_bytes: int = MAX_BUNDLE_FILE_BYTES,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    run_dir, allowed_roots, err = _resolve_gen2_run_dir(
        run_id,
        roots,
        state_dir=state_dir,
        known_run_dir=known_run_dir,
    )
    if err or run_dir is None:
        return None, err

    sec_key = (section_id or "").strip()
    _sections, root_map = _build_run_sections(run_dir)
    if sec_key not in root_map:
        return None, "section_not_found"

    sec_root, sec_allowed, whitelist_rels = root_map[sec_key]
    clean_rel = _validate_rel_path(rel_path)
    if clean_rel is None:
        return None, "invalid_path"
    if whitelist_rels is not None and clean_rel not in whitelist_rels:
        return None, "forbidden_path"

    combined_allowed = list(allowed_roots) + list(sec_allowed)
    data, read_err = _read_safe_text_file(
        sec_root,
        clean_rel,
        allowed_roots=combined_allowed,
        max_bytes=max_bytes,
    )
    if read_err or data is None:
        return None, read_err
    data["section"] = sec_key
    data["run_id"] = run_id
    return data, None


def _coerce_opt_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


def _build_darvin_curated_items(
    workdir: Path,
    *,
    sealed_manifest: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    items: List[Dict[str, Any]] = []
    allowed_rels: Set[str] = set()
    try:
        resolved_wd = workdir.resolve(strict=True)
    except OSError:
        return items, allowed_rels

    doc_exts = {".md", ".txt", ".json"}
    try:
        for child in sorted(resolved_wd.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_file() or child.name.startswith("."):
                continue
            if child.suffix.lower() not in doc_exts and child.name.lower() not in _TEXT_NAMES:
                continue
            entry = _make_file_entry(resolved_wd, child)
            if entry is not None and entry["rel_path"] not in allowed_rels:
                items.append(entry)
                allowed_rels.add(entry["rel_path"])
    except OSError:
        pass

    for sub_name, depth in (("research_outputs", 3), ("docs", 2)):
        sub_dir = resolved_wd / sub_name
        if sub_dir.is_dir() and _is_within_root(sub_dir, resolved_wd):
            sub_items, _ = _scan_dir_items(sub_dir, max_depth=depth, max_items=40, summary_dirs=True)
            for it in sub_items:
                prefixed = dict(it)
                prefixed["rel_path"] = f"{sub_name}/{it['rel_path']}"
                if prefixed["rel_path"] not in allowed_rels:
                    items.append(prefixed)
                    if prefixed.get("kind") == "file":
                        allowed_rels.add(prefixed["rel_path"])

    if sealed_manifest is not None and sealed_manifest.is_file():
        try:
            sm_res = sealed_manifest.resolve(strict=True)
            if _is_within_root(sm_res, resolved_wd):
                entry = _make_file_entry(resolved_wd, sm_res)
                if entry is not None and entry["rel_path"] not in allowed_rels:
                    items.append(entry)
                    allowed_rels.add(entry["rel_path"])
        except OSError:
            pass

    items.sort(key=_item_sort_key)
    return items, allowed_rels


def _resolve_launcher_sections(
    launcher_mgr: Any,
    *,
    gen2_runs: Sequence[Dict[str, Any]],
    default_skills_dir: Path,
    target_id: str,
    startpoint_id: Optional[str] = None,
    default_skills: Optional[bool] = None,
    tree_enabled: Optional[bool] = None,
    dev_brief_id: Optional[str] = None,
    tree_source_id: Optional[str] = None,
    isolate_cache: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Tuple[Path, Sequence[Path], Optional[Set[str]]]], Optional[str]]:
    tid = (target_id or "").strip()
    if not tid:
        return None, [], {}, "invalid_target_id"

    reg = launcher_mgr._build_internal_registry(gen2_runs=gen2_runs)
    target = reg.get("targets", {}).get(tid)
    if target is None:
        return None, [], {}, "target_not_found"

    startpoints = list(target.get("startpoints") or ())
    defaults = target.get("defaults") or {}
    sp_id = (startpoint_id or "").strip() or str(defaults.get("startpoint_id") or "")
    sp = next((s for s in startpoints if s.get("id") == sp_id), None)
    if sp_id and sp is None:
        return None, [], {}, "invalid_startpoint_id"

    eff_default_skills = _coerce_opt_bool(default_skills, bool(defaults.get("default_skills", True)))
    eff_tree_enabled = _coerce_opt_bool(tree_enabled, bool(defaults.get("tree_enabled", False)))
    isolated = _coerce_opt_bool(isolate_cache, bool(defaults.get("isolate_cache", False)))
    eff_brief_id = (dev_brief_id or "").strip() or str(defaults.get("dev_brief_id") or "none")

    sections: List[Dict[str, Any]] = []
    root_map: Dict[str, Tuple[Path, Sequence[Path], Optional[Set[str]]]] = {}

    brief_obj = next((b for b in target.get("briefs", ()) if b["id"] == eff_brief_id), None)
    if eff_brief_id != "none" and not brief_obj:
        return None, [], {}, "invalid_dev_brief_id"
    handoff = (brief_obj or {}).get("handoff")
    if handoff:
        if "task:" + handoff["task"] != sp_id:
            return None, [], {}, "incompatible_solver_handoff"
        for section, folder in (("handoff", Path(handoff["public_dir"])), ("handoff_skill", Path(handoff["skill"]))):
            items, truncated = _scan_dir_items(folder, max_depth=2, summary_dirs=False)
            pins = handoff.get("pins") or {}
            items = [it for it in items if str(folder / it["rel_path"]) in pins]
            sections.append({"id": section, "label": folder.name, "category": "research", "enabled": True,
                             "summary": f"{len(items)} 项只读材料", "truncated": truncated, "items": items})
            root_map[section] = (folder, [folder], {it["rel_path"] for it in items})

    # When no operator override exists, follow each runner's frozen default.
    if default_skills_dir == Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.0"):
        version = "2.0.2" if target["line"] == "kaggle" else "2.0.1"
        default_skills_dir = default_skills_dir.parent / f"rsi-skills-{version}" / "skills"

    # 1. Default methodology skills pack
    if eff_default_skills:
        if default_skills_dir.is_dir():
            sk_items, sk_trunc = _scan_dir_items(default_skills_dir, max_depth=4, summary_dirs=False)
            sections.append(
                {
                    "id": "skills",
                    "label": f"核心方法论 Skills ({default_skills_dir.name})",
                    "category": "skills",
                    "enabled": True,
                    "summary": f"{len(sk_items)} 项",
                    "truncated": sk_trunc,
                    "items": sk_items,
                }
            )
            root_map["skills"] = (default_skills_dir, [default_skills_dir], None)
        else:
            sections.append(
                {
                    "id": "skills",
                    "label": "核心方法论 Skills",
                    "category": "skills",
                    "enabled": False,
                    "summary": f"未找到技能包目录 ({default_skills_dir})",
                    "truncated": False,
                    "items": [],
                }
            )
    else:
        sections.append(
            {
                "id": "skills",
                "label": "核心方法论 Skills",
                "category": "skills",
                "enabled": False,
                "summary": "已关闭 default_skills（--no-default-skills）",
                "truncated": False,
                "items": [],
            }
        )

    # 2. Competition knowledge tree (TREE.md)
    raw_tree = target.get("tree_path")
    if brief_obj:
        tree_source_id = brief_obj["source_label"].split("/")[0]
    if tree_source_id and tree_source_id != "none":
        tree = target.get("trees", {}).get(tree_source_id, {})
        raw_tree = tree.get("path") if not tree.get("startpoint_ids") or sp_id in tree["startpoint_ids"] else None
    tree_path = Path(str(raw_tree)) if raw_tree else None
    if eff_tree_enabled and tree_path is not None and tree_path.is_file():
        tree_root = tree_path.parent
        entry = _make_file_entry(tree_root, tree_path)
        tr_items, tr_trunc = ([entry] if entry else []), False
        sections.append(
            {
                "id": "tree",
                "label": f"竞赛知识树 ({tree_path.name})",
                "category": "tree",
                "enabled": True,
                "summary": f"{len(tr_items)} 项",
                "truncated": tr_trunc,
                "items": tr_items,
            }
        )
        root_map["tree"] = (tree_root, [tree_root], {tree_path.name})
    else:
        sections.append(
            {
                "id": "tree",
                "label": "竞赛知识树 (TREE.md)",
                "category": "tree",
                "enabled": False,
                "summary": "已关闭 tree_enabled" if not eff_tree_enabled else "当前目标暂无 TREE.md",
                "truncated": False,
                "items": [],
            }
        )

    # 3. Outer-loop U-Local DEV_BRIEF_NEXT.md
    if brief_obj is not None and brief_obj.get("path"):
        bp = Path(str(brief_obj["path"]))
        if bp.is_file():
            entry = _make_file_entry(bp.parent, bp)
            b_items = [entry] if entry is not None else []
            sections.append(
                {
                    "id": "dev_brief",
                    "label": "外循环调研简报 (DEV_BRIEF)",
                    "category": "research",
                    "enabled": bool(b_items),
                    "summary": brief_obj.get("label") or bp.name,
                    "truncated": False,
                    "items": b_items,
                }
            )
            if b_items:
                root_map["dev_brief"] = (bp.parent, [bp.parent], {b_items[0]["rel_path"]})
        else:
            sections.append(
                {
                    "id": "dev_brief",
                    "label": "外循环调研简报 (DEV_BRIEF)",
                    "category": "research",
                    "enabled": False,
                    "summary": "所选简报文件不存在",
                    "truncated": False,
                    "items": [],
                }
            )
    else:
        avail_cnt = len(target.get("briefs") or ())
        sections.append(
            {
                "id": "dev_brief",
                "label": "外循环调研简报 (DEV_BRIEF)",
                "category": "research",
                "enabled": False,
                "summary": f"未挂载（当前可选 {avail_cnt} 份历史简报）",
                "truncated": False,
                "items": [],
            }
        )

    # 4. Kaggle contract & task dir vs Darvin refs
    task_dir = Path(str(sp["task_dir"])) if (sp and sp.get("task_dir")) else None
    contract_doc: Optional[Dict[str, Any]] = None
    if task_dir is not None and task_dir.is_dir():
        contract_doc = _read_json_safe(task_dir / "kaggle_contract.json")
        tc_items, tc_trunc = _scan_dir_items(task_dir, max_depth=1, summary_dirs=False)
        sections.append(
            {
                "id": "task_contract",
                "label": f"任务契约与评测 ({task_dir.name})",
                "category": "contract",
                "enabled": True,
                "summary": f"{len(tc_items)} 项（已脱敏过滤凭据与真值）",
                "truncated": tc_trunc,
                "items": tc_items,
            }
        )
        root_map["task_contract"] = (task_dir, [task_dir], None)

    # 5. Startpoint seed (t0 or baseline dir/file)
    seed_path: Optional[Path] = None
    if sp is not None:
        if sp.get("kind") == "kaggle_task_contract" and task_dir is not None:
            cand_t0 = task_dir / "t0"
            if cand_t0.exists():
                seed_path = cand_t0
        elif sp.get("startpoint_path"):
            seed_path = Path(str(sp["startpoint_path"]))
        elif sp.get("baseline_dir"):
            seed_path = Path(str(sp["baseline_dir"]))

    if seed_path is not None and seed_path.exists():
        if seed_path.is_dir():
            sp_items, sp_trunc = _scan_dir_items(seed_path, max_depth=3, summary_dirs=True)
            sections.append(
                {
                    "id": "startpoint_seed",
                    "label": f"起点代码 ({sp.get('round_id') or seed_path.name})",
                    "category": "startpoint",
                    "enabled": True,
                    "summary": f"{len(sp_items)} 项",
                    "truncated": sp_trunc,
                    "items": sp_items,
                }
            )
            root_map["startpoint_seed"] = (seed_path, [seed_path], None)
        elif seed_path.is_file():
            entry = _make_file_entry(seed_path.parent, seed_path)
            sp_items = [entry] if entry is not None else []
            sections.append(
                {
                    "id": "startpoint_seed",
                    "label": f"起点代码 ({seed_path.name})",
                    "category": "startpoint",
                    "enabled": bool(sp_items),
                    "summary": "1 项" if sp_items else "不可读文件",
                    "truncated": False,
                    "items": sp_items,
                }
            )
            if sp_items:
                root_map["startpoint_seed"] = (seed_path.parent, [seed_path.parent], {sp_items[0]["rel_path"]})

    # 6. Kaggle readonly mounts (past-research, docs, r*-outer-u, public-sota + asset summaries)
    if isinstance(contract_doc, dict) and isinstance(contract_doc.get("readonly"), dict):
        allowlist = (
            set(str(x) for x in (sp.get("public_data_allowlist") or ()))
            if (isolated and sp and sp.get("kind") == "kaggle_clean_seed")
            else None
        )
        for mount_key, raw_path in sorted(contract_doc["readonly"].items()):
            mkey = str(mount_key).strip()
            if not mkey or (allowlist is not None and mkey not in allowlist) or (isolated and mkey in (sp or {}).get("carryover_mounts", ())):
                continue
            mpath = Path(str(raw_path))
            sec_id = f"ro:{mkey}"
            if mpath.is_dir():
                ro_items, ro_trunc = _scan_dir_items(mpath, max_depth=3, summary_dirs=True)
                sections.append(
                    {
                        "id": sec_id,
                        "label": f"只读资源包 ({mkey})",
                        "category": "research",
                        "enabled": True,
                        "summary": f"{len(ro_items)} 项（调研/文档/先例可点开，大模型/数据目录只展示摘要）",
                        "truncated": ro_trunc,
                        "items": ro_items,
                    }
                )
                root_map[sec_id] = (mpath, [mpath], None)
            else:
                sections.append(
                    {
                        "id": sec_id,
                        "label": f"只读资源包 ({mkey})",
                        "category": "research",
                        "enabled": False,
                        "summary": f"目录不存在 ({mpath})",
                        "truncated": False,
                        "items": [],
                    }
                )

    # 7. Darvin reference docs & deep research outputs inside target workdir
    if target.get("line") == "darvin" and target.get("workdir"):
        wd = Path(str(target["workdir"]))
        if wd.is_dir():
            b_manifest = Path(str(sp["baseline_manifest"])) if (sp and sp.get("baseline_manifest")) else None
            d_items, d_allowed = _build_darvin_curated_items(wd, sealed_manifest=b_manifest)
            if d_items:
                sections.append(
                    {
                        "id": "darvin_refs",
                        "label": f"Darvin 调研与基线文档 ({wd.name})",
                        "category": "research",
                        "enabled": True,
                        "summary": f"{len(d_items)} 项",
                        "truncated": False,
                        "items": d_items,
                    }
                )
                root_map["darvin_refs"] = (wd, [wd], d_allowed)

    return target, sections, root_map, None


def inspect_launcher_bundle(
    launcher_mgr: Any,
    *,
    gen2_runs: Sequence[Dict[str, Any]],
    default_skills_dir: Path,
    target_id: str,
    startpoint_id: Optional[str] = None,
    default_skills: Optional[bool] = None,
    tree_enabled: Optional[bool] = None,
    dev_brief_id: Optional[str] = None,
    tree_source_id: Optional[str] = None,
    isolate_cache: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    target, sections, _root_map, err = _resolve_launcher_sections(
        launcher_mgr,
        gen2_runs=gen2_runs,
        default_skills_dir=default_skills_dir,
        target_id=target_id,
        startpoint_id=startpoint_id,
        default_skills=default_skills,
        tree_enabled=tree_enabled,
        dev_brief_id=dev_brief_id,
        tree_source_id=tree_source_id,
        isolate_cache=isolate_cache,
    )
    if err or target is None:
        return None, err

    if "skills" in _root_map:
        default_skills_dir = _root_map["skills"][0]
    skills_detected: List[str] = []
    skills_sec = next((s for s in sections if s.get("id") == "skills" and s.get("enabled")), None)
    if skills_sec is not None and default_skills_dir.is_dir():
        for it in skills_sec.get("items") or []:
            if str(it.get("name") or "").lower() == "skill.md":
                sp = (default_skills_dir / it["rel_path"]).resolve()
                if _is_within_root(sp, default_skills_dir) and sp.is_file():
                    skills_detected.append(_extract_skill_name(sp))

    research_count = 0
    total_files = 0
    for sec in sections:
        sec_items = sec.get("items") or []
        total_files += len(sec_items)
        if sec.get("category") in ("research", "tree"):
            research_count += sum(
                1 for it in sec_items if it.get("readable") and it.get("is_markdown")
            )

    return (
        {
            "mode": "launcher",
            "target_id": target["id"],
            "title": f"{target['name']} · 发车资源包预览",
            "subtitle": f"{target['line'].upper()} · 起点 {startpoint_id or (target.get('defaults') or {}).get('startpoint_id') or '-'}",
            "skills_detected": skills_detected,
            "research_count": research_count,
            "total_files": total_files,
            "sections": sections,
        },
        None,
    )


def read_launcher_bundle_file(
    launcher_mgr: Any,
    *,
    gen2_runs: Sequence[Dict[str, Any]],
    default_skills_dir: Path,
    target_id: str,
    section_id: str,
    rel_path: str,
    startpoint_id: Optional[str] = None,
    default_skills: Optional[bool] = None,
    tree_enabled: Optional[bool] = None,
    dev_brief_id: Optional[str] = None,
    tree_source_id: Optional[str] = None,
    isolate_cache: Optional[bool] = None,
    max_bytes: int = MAX_BUNDLE_FILE_BYTES,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    _target, _sections, root_map, err = _resolve_launcher_sections(
        launcher_mgr,
        gen2_runs=gen2_runs,
        default_skills_dir=default_skills_dir,
        target_id=target_id,
        startpoint_id=startpoint_id,
        default_skills=default_skills,
        tree_enabled=tree_enabled,
        dev_brief_id=dev_brief_id,
        tree_source_id=tree_source_id,
        isolate_cache=isolate_cache,
    )
    if err:
        return None, err

    sec_key = (section_id or "").strip()
    if sec_key not in root_map:
        return None, "section_not_found"

    sec_root, sec_allowed, whitelist_rels = root_map[sec_key]
    clean_rel = _validate_rel_path(rel_path)
    if clean_rel is None:
        return None, "invalid_path"
    if whitelist_rels is not None and clean_rel not in whitelist_rels:
        return None, "forbidden_path"

    data, read_err = _read_safe_text_file(
        sec_root,
        clean_rel,
        allowed_roots=sec_allowed,
        max_bytes=max_bytes,
    )
    if read_err or data is None:
        return None, read_err
    data["section"] = sec_key
    data["target_id"] = target_id
    return data, None
