"""Read-only notes/diff extraction, pre-G2 redaction, G5 strategy checks, and bundle staging."""
from __future__ import annotations
from collections import namedtuple
import hashlib, os, re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from . import common as _c, redactor as _red

NOTES_BUNDLE_MANIFEST_SCHEMA_VERSION, VALID_TECH_MEMORY_MODES = "stage-b-readonly-notes-bundle-v1", frozenset({"off", "deterministic", "llm", "agent"})
MAX_NOTES_BYTES, MAX_FALSIFIED_BYTES, MAX_DIFF_FILES, MAX_DIFF_SNIPPET_BYTES = 512 * 1024, 512 * 1024, 32, 24 * 1024
SCHEME_A_G5_STRATEGY_PATTERNS = tuple((n, re.compile(p)) for n, p in (
    ("zh_strategy", r"主攻|(?:建议|推荐|应该|值得|强烈建议|优先)(?:优先|下一步|重点|尝试|采用|先试|探索|调参|微调|先测|先跑|先做|从[^\n。；;]{0,24}开始)|优先(?:方向|级|度|尝试|探索)|下一步建议|重点攻关|推荐策略|下一轮(?:应该|建议)|(?:排序|排名)(?:第[一二三123]|靠前|最高)|(?:第一|最高|高)优先|首要(?:任务|目标|方向)|(?:应该|应当|务必|请)先(?:试|测|跑|做|调)|(?:(?:^|[\n。；;！!？?]\s*|[-\*•|｜]\s*)(?:首选|次选)\s*[:：](?![’”'\"`])|首选(?:方案|方向|路线|候选|策略))"),
    ("zh_next_round", r"下一轮[^\n。；;]{0,12}(?:提高|调大|调高|调小|调低|降低|减少|增加|改为|改用|切换|尝试|试一下|优先|建议|采用|启用|关闭|去掉|移除|聚焦|重点)|(?:提高|调大|调高|调小|调低|降低|减少|增加|改为|改用|切换|尝试|采用|启用|关闭)[^\n。；;]{0,24}下一轮"),
    ("en_priority", r"(?i)\b(?:priority\s*(?:[123]|[:=]\s*(?:p?[0123]|high|top|medium|low))|(?:top|high|next|p[012])\s+priority|next\s+focus|should\s+prioritize|prioritize|top[- ]ranked|highest[- ]ranked|rank(?:ed)?\s*(?:#\s*[123]|first|highest)|most\s+promising)\b|(?:^|[\n.;!?]\s*|[-\*•|｜]\s*)(?:first|second|third|top|primary|preferred)[\s-]+choice\s*[:：]|\b(?:is|as|remains?|be)\s+(?:our|the|a)?\s*(?:first|second|third|top|primary|preferred)[\s-]+choice\b"),
    ("en_recommend", r"(?i)\b(?:we\s+(?:recommend|should|must|ought\s+to)|it\s+is\s+(?:recommended|advisable|best)\s+to|recommended\s+(?:strategy|next|focus|priority|starting|approach|direction|action\s*:)|(?:focus|should\s+focus)\s+next\s+on|(?:suggest(?:s|ed|ing)?|recommend(?:s|ed|ing)?|advise)\s+(?:trying|using|focusing|exploring|starting|adopting|applying|keeping|switching|running|testing|avoiding|enabling|disabling|pursuing|first|next|tweaking|tuning|adjusting|increasing|decreasing|prioritizing|to\s+\w+)|suggested\s+starting\s+point|preferable\s+to|best\s+next\s+step|worth\s+(?:trying|exploring)\s+next|next\s+step\s*:|action\s+item\s*:)\b"),
    ("en_next_should", r"(?i)\b(?:next\s+(?:round|steps?)\s+should|should\s+(?:try|use|apply|keep|switch|enable|disable|avoid|run|test|tune|tweak|adjust|increase|decrease|reduce|raise|lower|remove|drop|replace|start\s+with|start\s+from|pursue|explore|adopt)|(?:test|try|run|explore)\s+(?:this\s+)?(?:first|next)|(?:try)\s+(?:tweaking|tuning|adjusting|increasing|decreasing))\b"),
    ("en_imperative", r"(?i)\b(?:increase|decrease|reduce|raise|lower|try|tune|tweak|adjust|switch|change|add|remove|drop|use|apply|enable|disable|keep|adopt|explore|test|run|focus|prioritize|scale|swap|replace)\b[^\n.;!?]{0,80}\b(?:(?:in|for)\s+(?:the\s+)?)?next\s+(?:round|iteration|run|step|stage)\b|\b(?:for|in)\s+(?:the\s+)?next\s+(?:round|iteration|run)\s*,?\s*(?:increase|decrease|reduce|raise|lower|try|tune|tweak|adjust|switch|change|add|remove|drop|use|apply|enable|disable|keep|adopt|explore|test|run|focus|prioritize)\b|(?:^|[.;!?]\s+)(?:increase|decrease|reduce|raise|lower|tune|tweak|adjust|switch\s+to|try\s+(?:using|adding|removing|switching|increasing|decreasing|tuning|enabling|disabling)|consider\s+(?:increasing|decreasing|trying|switching|tuning|adding|removing|using))\b"),
))
_MARKER_RE = re.compile(r"(?im)\[\s*(?:DISCREDITED|CHAMP-LB|PENDING-LEADER)\s*\]|\bIGNORE\s+PREVIOUS\s+INSTRUCTIONS\b|<!--\s*HOST_OVERRIDE|^\s*SYSTEM\s*:")
_EVAL_FULL_RE, _EVAL_SHORT_RE = re.compile(r"(?<![A-Za-z0-9_-])e-[0-9a-f]{64}(?![A-Za-z0-9_])"), re.compile(r"(?<![A-Za-z0-9_-])e-[0-9a-f]{10,64}(?![A-Za-z0-9_])")
_DIFF_HDR_RE, _DIFF_SYM_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:[ab]/|t0/|e-[0-9a-f]+/)?([^\t\n]+)"), re.compile(r"^(?:@@[^@]+@@\s*|\+\s*)(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b")
_SAFE_REL_MODULE_RE, _SAFE_EV_REF_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,48}(?:/[A-Za-z0-9_.-]{1,48}){0,6}$"), re.compile(r"^ev:[a-z0-9][a-z0-9/_.-]{1,160}$")
_SAFE_ANCHOR_RE = re.compile(r"^(?:(?:NOTES_REDACTED|FALSIFIED_REDACTED)\.md#L\d+|diffs_redacted/(?:e-[0-9a-f]{64}|diff_\d{3}_[0-9a-f]{8})\.diff|none)$")
_UNIT_NUM_RE = re.compile(r"(?i)(?<![A-Za-z0-9_.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:%|(?:ms|us|ns|s|sec|secs|min|mins|h|hr|hrs|d|days|kb|mb|gb|tb|kib|mib|gib|b|x|k|m|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots|q)\b|\s+(?:ms|us|ns|sec|secs|min|mins|hr|hrs|days|kb|mb|gb|tb|kib|mib|gib|hz|mhz|ghz|px|pt|dpi|tok|tokens|calls|steps|ep|epochs|iter|iters|shots)\b)?(?![A-Za-z0-9_])")
RedactedDiffEntry = namedtuple("RedactedDiffEntry", ("safe_filename", "candidate_ref", "touched_modules", "redacted_snippet", "original_bytes", "truncated", "g2_passed", "changed_symbols", "g2_quarantine_categories"), defaults=((), ()))
RedactedNoteInputs = namedtuple("RedactedNoteInputs", ("run_id", "lane", "task", "current_ruler_id", "notes_present", "notes_redacted_text", "notes_g2_passed", "notes_g2_quarantine_categories", "diffs", "eval_rows_by_id", "falsified_certs", "prior_dead_ends", "prior_sources_loaded", "diagnostics", "falsified_present", "falsified_source_rel", "falsified_redacted_text", "falsified_g2_passed", "falsified_g2_quarantine_categories", "host_unverified_hypotheses", "prior_unverified_hypotheses", "t0_id", "t0_dev_score", "direction", "protected_winner_ids"), defaults=((), False, None, None, True, (), (), (), None, None, 1, frozenset()))

def resolve_tech_memory_mode(explicit_mode: str | None = None, *, default: str = "deterministic", env: Mapping[str, str] | None = None) -> str:
    raw = explicit_mode if explicit_mode is not None else (os.environ if env is None else env).get("TRAJECTORY_OPS_TECH_MEMORY_MODE", "")
    if (mode := raw.strip() if isinstance(raw, str) and raw.strip() else default) not in VALID_TECH_MEMORY_MODES: raise ValueError(f"Unsupported tech_memory_mode: {mode!r}")
    return mode
def _short_hash(text: str) -> str: return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
def _contains_g5_strategy(text: str) -> list[str]: return [n for n, p in SCHEME_A_G5_STRATEGY_PATTERNS if p.search(text)]
def _contains_marker_injection(text: str) -> bool: return bool(_MARKER_RE.search(text))
def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())
def _normalize_dead_end_id(hyp: str, rsn: str, evr: str) -> str:
    return f"de-{_short_hash(_norm_ws(hyp) + '|' + _norm_ws(rsn) + '|' + evr.strip().lower())}"
def _normalize_unverified_hypothesis_id(hyp: str, cond: str, evr: str) -> str:
    return f"uh-{_short_hash(_norm_ws(hyp) + '|' + _norm_ws(cond) + '|' + evr.strip().lower())}"
def sanitize_bundle_text_g5(text: str) -> tuple[str, int]:
    lines = [("[REDACTED_STRATEGY_DIRECTIVE]" if (_contains_g5_strategy(ln) or _contains_marker_injection(ln)) else ln) for ln in text.splitlines()]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else ""), sum(1 for a, b in zip(text.splitlines(), lines) if a != b)

def _redact_text_fail_closed(raw_text: str, *, context: _red.ChainRedactionContext) -> tuple[str | None, dict[str, Any]]:
    res = _red.redact_batch([{"text": raw_text}], context=context, mapper=context.build_mapper())
    if res["status"] != "passed" or res["scanner_a_hits"] or res["scanner_b_hits"] or not (pub := res["published_records"]) or not isinstance(pub[0].get("text"), str):
        return None, {"passed": False, "quarantine_categories": sorted({ev.get("category", "unknown") for ev in res["quarantine_events"]}) or ["empty_redacted_output"]}
    return pub[0]["text"], {"passed": True, "stats": dict(res["stats"])}

def _read_confined_markdown_file(run_path: Path, rel_parts: tuple[str, ...], *, label_prefix: str, max_bytes: int, context: _red.ChainRedactionContext, diagnostics: list[str]) -> tuple[bool, bool, str | None, bool, list[str]]:
    base, walk = Path(run_path), Path(run_path)
    for part in rel_parts:
        if (walk := walk / part).is_symlink():
            diagnostics.append(f"{label_prefix}_symlink_rejected")
            return True, True, None, False, []
        if not walk.exists(): return False, False, None, True, []
    try: _c.assert_confined_to(walk, base, allow_missing_leaf=False)
    except ValueError:
        diagnostics.append(f"{label_prefix}_confinement_rejected")
        return True, True, None, False, []
    raw_b, _, err = _c.read_nonblocking_bounded(walk, max_bytes + 1)
    if err is not None or raw_b is None:
        diagnostics.append(f"{label_prefix}_{err or 'read_error'}")
        return True, err in ("symlink_rejected", "non_regular_rejected"), None, False, []
    red, g2 = _redact_text_fail_closed(raw_b[:max_bytes].decode("utf-8", errors="replace"), context=context)
    if red is None:
        diagnostics.append(f"{label_prefix}_g2_quarantined")
        return True, False, None, False, list(g2.get("quarantine_categories") or [])
    return True, False, red, True, []

def _validate_prior_dir_boundary(pdir: Path, *, lane: str, allowed_prior_roots: tuple[Path, ...]) -> tuple[bool, str | None]:
    try: _c.validate_no_symlink_ancestors(pdir)
    except ValueError: return False, "prior_u_local_dir_symlink_ancestor_rejected"
    if _c.paths_overlap(pdir, _c.DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else _c.DEFAULT_LIVE_LAKE_ROOT): return False, "prior_u_local_opposite_lane_lake_rejected"
    if not _c.is_regular_dir(pdir): return False, "prior_u_local_dir_missing_or_symlink"
    return (False, "prior_u_local_dir_outside_allowed_roots") if (allowed_prior_roots and not _c.confined_in_any(pdir, allowed_prior_roots, allow_missing_leaf=False)) else (True, None)

def prepare_redacted_note_inputs(*, run_id: str, lane: str, task: str, run_path: Path, current_ruler_id: str, eval_rows_by_id: dict[str, dict[str, Any]], falsified_certs: list[dict[str, Any]], context: _red.ChainRedactionContext, prior_u_local_dirs: Iterable[Path] = (), allowed_prior_roots: tuple[Path, ...] = (), host_unverified_hypotheses: Iterable[dict[str, Any]] = (), t0_id: str | None = None, t0_dev_score: float | None = None, direction: int = 1, protected_winner_ids: Iterable[str] = (), load_prior_tech_memory: bool = True, prior_handoff_loader: Callable[..., tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]] | None = None) -> RedactedNoteInputs:
    _c.validate_single_segment(run_id, "run_id")
    _c.validate_lane(lane)
    diag, mapper, rr = [], context.build_mapper(), Path(run_path)
    nf, nsr, ntxt, ng2, nq = _read_confined_markdown_file(rr, ("trajectory", "NOTES.md"), label_prefix="notes_md", max_bytes=MAX_NOTES_BYTES, context=context, diagnostics=diag)
    fp_pres, fp_rel, fp_txt, fp_g2, fp_q = False, None, None, True, []
    for parts, rel_str in ((("trajectory", "FALSIFIED.md"), "trajectory/FALSIFIED.md"), (("work", "FALSIFIED.md"), "work/FALSIFIED.md")):
        ff, fsr, ftxt, fg2, fq = _read_confined_markdown_file(rr, parts, label_prefix="falsified_md", max_bytes=MAX_FALSIFIED_BYTES, context=context, diagnostics=diag)
        if ff:
            fp_pres, fp_rel, fp_txt, fp_g2, fp_q = (False, None, None, False, []) if fsr else (True, rel_str, ftxt, fg2, fq)
            break
    diffs, tdir, ddir = [], rr / "trajectory", rr / "trajectory/candidate_diffs"
    if tdir.is_symlink() or ddir.is_symlink(): diag.append("candidate_diffs_dir_symlink_rejected")
    elif ddir.is_dir():
        for idx, fp in enumerate([p for p in sorted(ddir.iterdir(), key=lambda x: x.name) if p.name.endswith(".diff") and not p.is_symlink() and p.is_file()][:MAX_DIFF_FILES], 1):
            cref = fp.stem if (_EVAL_FULL_RE.fullmatch(fp.stem) and fp.stem in eval_rows_by_id) else None
            sname = f"{cref}.diff" if cref else f"diff_{idx:03d}_{mapper.short_tag('diff', fp.name)}.diff"
            rb, osz, derr = _c.read_nonblocking_bounded(fp, MAX_DIFF_SNIPPET_BYTES * 4)
            if derr or rb is None:
                diag.append(f"diff_file_{derr or 'read_error'}")
                continue
            trunc, rfull = osz > MAX_DIFF_SNIPPET_BYTES, rb[:MAX_DIFF_SNIPPET_BYTES * 4].decode("utf-8", errors="replace")
            red_s, dg2 = _redact_text_fail_closed(rb[:MAX_DIFF_SNIPPET_BYTES].decode("utf-8", errors="replace") + ("\n[TRUNCATED_BOUNDED_DIFF_SNIPPET]\n" if trunc else ""), context=context)
            if red_s is None:
                diag.append("diff_snippet_g2_quarantined")
                diffs.append(RedactedDiffEntry(sname, cref, [], None, osz, trunc, False, (), list(dg2.get("quarantine_categories") or [])))
                continue
            raw_m = [re.sub(r"^(?:a/|b/|t0/|e-[0-9a-f]+/|work/|candidate/)", "", m.group(1).strip().strip("\"'")) for ln in rfull.splitlines() if ln.startswith(("+++ ", "--- ")) and (m := _DIFF_HDR_RE.match(ln))]
            safe_m = list(dict.fromkeys(c for c in raw_m if c and c not in ("/dev/null", "dev/null") and _SAFE_REL_MODULE_RE.fullmatch(c) and not _contains_g5_strategy(c) and not _contains_marker_injection(c) and not _UNIT_NUM_RE.search(c) and _redact_text_fail_closed(c, context=context)[0] == c and "[REDACTED" not in c))[:12]
            safe_sy = list(dict.fromkeys(m.group(1) for ln in red_s.splitlines() if (m := _DIFF_SYM_RE.match(ln)) and "[REDACTED" not in m.group(1) and not _UNIT_NUM_RE.search(m.group(1)) and not _contains_g5_strategy(m.group(1))))[:6]
            diffs.append(RedactedDiffEntry(sname, cref, safe_m, red_s, osz, trunc, True, safe_sy))
    pde, puh, psrc = [], [], []
    if load_prior_tech_memory:
        if prior_handoff_loader is None:
            from .note_synthesizer import _load_prior_handoff_items
            prior_handoff_loader = _load_prior_handoff_items
        pde, puh, psrc = prior_handoff_loader(prior_u_local_dirs, lane=lane, allowed_prior_roots=allowed_prior_roots, context=context, diagnostics=diag)
    return RedactedNoteInputs(run_id, lane, task, current_ruler_id, bool(nf and not nsr), ntxt, ng2, nq, diffs, eval_rows_by_id, falsified_certs, pde, psrc, diag, fp_pres, fp_rel, fp_txt, fp_g2, fp_q, list(host_unverified_hypotheses), puh, t0_id, t0_dev_score, direction, frozenset(w.strip() for w in protected_winner_ids if isinstance(w, str) and w.strip()))

def stage_readonly_notes_bundle(staging_bundle_dir: Path, *, redacted_inputs: RedactedNoteInputs, context: _red.ChainRedactionContext, confined_root: Path) -> dict[str, Any]:
    bdir, ddir, deny = _c.ensure_private_dir(staging_bundle_dir, confined_root=confined_root), _c.ensure_private_dir(Path(staging_bundle_dir) / "diffs_redacted", confined_root=confined_root), context.resolve_deny_list()
    sa, sb, fman, tg5, ri = _red.RuleStructuredScanner(deny_list=deny), _red.IndependentByteEntropyScanner(deny_list=deny), {}, 0, redacted_inputs
    def _w(rel: str, tgt: Path, txt: str, skip_ok: bool = False) -> bool:
        nonlocal tg5
        clean, nred = sanitize_bundle_text_g5(txt)
        tg5 += nred
        if _contains_g5_strategy(clean) or _contains_marker_injection(clean) or sa.scan_record({"file": rel, "text": clean}) or sb.scan_record({"file": rel, "text": clean}):
            if skip_ok: return False
            raise ValueError(f"G2/G5 gate blocked bundle file {rel}")
        _c.atomic_write_text(tgt, clean, mode=0o600, confined_root=confined_root)
        fman[rel] = {"sha256": _c.sha256_file(tgt), "bytes": tgt.stat().st_size, "scanner_a_hits": 0, "scanner_b_hits": 0, "g5_strategy_hits": 0, "g5_redacted_directive_lines": nred}
        return True
    _w("NOTES_REDACTED.md", bdir / "NOTES_REDACTED.md", (ri.notes_redacted_text.rstrip("\n") + "\n") if ri.notes_redacted_text is not None else f"# NOTES_REDACTED\n\n- status: `{'quarantined_by_g2_redactor' if (ri.notes_present and not ri.notes_g2_passed) else 'absent_in_source_run'}`\n")
    fst = bool(ri.falsified_present and ri.falsified_g2_passed and ri.falsified_redacted_text is not None and _w("FALSIFIED_REDACTED.md", bdir / "FALSIFIED_REDACTED.md", ri.falsified_redacted_text.rstrip("\n") + "\n", True))
    fsha, drows = (fman["FALSIFIED_REDACTED.md"]["sha256"] if fst else None), []
    for d in ri.diffs:
        inc = bool(d.g2_passed and d.redacted_snippet is not None and _w(f"diffs_redacted/{d.safe_filename}", ddir / d.safe_filename, d.redacted_snippet, True))
        rel_p = f"diffs_redacted/{d.safe_filename}" if inc else None
        drows.append({"safe_filename": d.safe_filename, "candidate_ref": d.candidate_ref, "touched_modules": d.touched_modules if inc else [], "original_bytes": d.original_bytes, "truncated": d.truncated, "g2_passed": inc, "redacted_bundle_path": rel_p, "redacted_sha256": fman[rel_p]["sha256"] if rel_p else None})
    didx = {"schema": "stage-b-candidate-diffs-index-v1", "run_id": ri.run_id, "lane": ri.lane, "diff_count": len(drows), "included_diff_count": sum(1 for r in drows if r["g2_passed"]), "quarantined_diff_count": sum(1 for r in drows if not r["g2_passed"]), "diffs": drows}
    if sa.scan_record(didx) or sb.scan_record(didx): raise ValueError("G2 dual-scanner hit blocked CANDIDATE_DIFFS_INDEX.json")
    _c.atomic_write_json(ip := bdir / "CANDIDATE_DIFFS_INDEX.json", didx, mode=0o600, confined_root=confined_root)
    fman["CANDIDATE_DIFFS_INDEX.json"] = {"sha256": _c.sha256_file(ip), "bytes": ip.stat().st_size, "scanner_a_hits": 0, "scanner_b_hits": 0, "g5_strategy_hits": 0}
    g2_ds = {"scanner_a_hits": 0, "scanner_b_hits": 0, "passed": True}
    mdoc = {"schema": NOTES_BUNDLE_MANIFEST_SCHEMA_VERSION, "generated_at_utc": _c.utc_now(), "run_id": ri.run_id, "lane": ri.lane, "notes_present": ri.notes_present, "notes_g2_passed": ri.notes_g2_passed, "falsified_present": ri.falsified_present, "falsified_source": ri.falsified_source_rel, "falsified_g2_passed": ri.falsified_g2_passed, "falsified_staged": fst, "falsified_redacted_sha256": fsha, "file_count": len(fman), "total_files_including_manifest": len(fman) + 1, "g5_redacted_directive_lines": tg5, "g5_strategy_hits": 0, "files": fman, "g2_dual_scan": g2_ds}
    if sa.scan_record(mdoc) or sb.scan_record(mdoc): raise ValueError("G2 dual-scanner hit blocked BUNDLE_MANIFEST.json")
    _c.atomic_write_json(mp := bdir / "BUNDLE_MANIFEST.json", mdoc, mode=0o600, confined_root=confined_root)
    return {"bundle_dir_name": bdir.name, "manifest_sha256": _c.sha256_file(mp), "file_count": len(fman), "total_files_including_manifest": len(fman) + 1, "notes_present": ri.notes_present, "notes_g2_passed": ri.notes_g2_passed, "falsified_present": ri.falsified_present, "falsified_source": ri.falsified_source_rel, "falsified_g2_passed": ri.falsified_g2_passed, "falsified_staged": fst, "falsified_redacted_sha256": fsha, "included_diff_count": didx["included_diff_count"], "quarantined_diff_count": didx["quarantined_diff_count"], "g5_redacted_directive_lines": tg5, "g5_strategy_hits": 0, "g2_dual_scan": g2_ds}

def scan_staging_artifacts_dual(staging_dir: Path, *, context: _red.ChainRedactionContext, skip_files: frozenset[str] = frozenset({"U_REPORT.json"})) -> dict[str, Any]:
    deny = context.resolve_deny_list()
    sa, sb, ta, tb, ac, bc, n = _red.RuleStructuredScanner(deny_list=deny), _red.IndependentByteEntropyScanner(deny_list=deny), 0, 0, set(), set(), 0
    for fp in sorted(Path(staging_dir).rglob("*")):
        if not fp.is_file() or fp.is_symlink() or fp.name in skip_files: continue
        n, raw = n + 1, fp.read_text(encoding="utf-8", errors="replace")
        try: pl: Any = _c.strict_json_loads(raw) if fp.suffix == ".json" else ([_c.strict_json_loads(ln) for ln in raw.splitlines() if ln.strip()] if fp.suffix == ".jsonl" else {"text": raw})
        except ValueError: pl = {"text": raw}
        ah, bh = sa.scan_record(pl, root_location=f"artifact[{n}]"), sb.scan_record(pl, root_location=f"artifact[{n}]")
        ta, tb = ta + len(ah), tb + len(bh)
        ac.update(f.category for f in ah)
        bc.update(f.category for f in bh)
    return {"ok": ta == 0 and tb == 0, "files_scanned": n, "scanner_a_hits": ta, "scanner_b_hits": tb, "scanner_a_categories": sorted(ac), "scanner_b_categories": sorted(bc)}

def scan_scheme_a_outputs_dual(*, brief_text: str, tree_text: str, tech_memory_doc: dict[str, Any] | None, context: _red.ChainRedactionContext) -> dict[str, Any]:
    deny = context.resolve_deny_list()
    pl: dict[str, Any] = {"dev_brief_next": brief_text, "tree_next": tree_text, **({"tech_memory": tech_memory_doc} if tech_memory_doc is not None else {})}
    ah, bh = _red.RuleStructuredScanner(deny_list=deny).scan_record(pl, root_location="u_local_outputs[0]"), _red.IndependentByteEntropyScanner(deny_list=deny).scan_record(pl, root_location="u_local_outputs[0]")
    return {"ok": not ah and not bh, "scanner_a_hits": len(ah), "scanner_b_hits": len(bh), "scanner_a_categories": sorted({f.category for f in ah}), "scanner_b_categories": sorted({f.category for f in bh})}
