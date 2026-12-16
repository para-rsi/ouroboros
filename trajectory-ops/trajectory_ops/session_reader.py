"""Unified multi-generation parent session reader for redaction, tracing, and U-Local synthesis."""
from __future__ import annotations
from collections import namedtuple
from pathlib import Path
import re
from typing import Any, Iterator
from . import common as _c, redactor as _red

GENERATION_LEDGER_SCHEMA, DEFAULT_CHUNK_SIZE, MAX_SIGNALS_PER_GENERATION, MAX_SNIPPET_CHARS = "generation-ledger-v1", 1000, 8, 240
_EVAL_ID_RE = re.compile(r"\be-[0-9a-f]{64}\b")
_FAIL_RE = re.compile(r"(?i)\b(?:error|failed|failure|exception|traceback|timeout|oom|falsified|rejected|invalid|exit[_ ]?code[:= ]+[1-9])\b|(?:失败|报错|异常|超时|证伪|拒绝|内存溢出)")
_OK_RE = re.compile(r"(?i)\b(?:scored|promoted|delivered|delivery_ready|verified|best|improved|completed|converged|passed)\b|(?:通过|已验证|完成|改进|提升|收束|提交)")
GenerationSpan = namedtuple("GenerationSpan", ("generation", "session_id", "start_line", "line_count", "missing", "source_relpath"))
ParentSessionPlan = namedtuple("ParentSessionPlan", ("source_kind", "files", "session_index_path", "session_index_present", "legacy_single_file", "generations", "incomplete", "missing_generations", "anomalies"), defaults=((), None, False, False, (), False, (), ()))
ParentSessionRecord = namedtuple("ParentSessionRecord", ("global_line_no", "global_record_index", "generation", "session_id", "gen_line_no", "event_id", "source_relpath", "record"))

def _first_ts_key(path: Path, run_path: Path) -> tuple[str, str]:
    rel = str(path.relative_to(run_path))
    try:
        with path.open("rb") as fh:
            for raw in fh:
                if raw.strip():
                    obj = _c.strict_json_loads(raw.decode("utf-8"))
                    return (str(obj.get("timestamp") or obj.get("ts") or ""), rel) if isinstance(obj, dict) else ("~", rel)
    except Exception: pass
    return "~", rel

def inspect_parent_session(run_path: Path | None, *, expected_run_id: str | None = None) -> ParentSessionPlan:
    if run_path is None or not _c.is_regular_dir(rp := Path(run_path)): return ParentSessionPlan("missing")
    traj_f, idx_f = rp / "trajectory/pi-session.jsonl", rp / "trajectory/session-index.json"
    if _c.is_regular_file(traj_f):
        if not idx_f.exists(): return ParentSessionPlan("archived_legacy", files=(traj_f,), legacy_single_file=True)
        anom, miss, spans, doc = [], [], [], None
        if not _c.is_regular_file(idx_f): anom.append("session_index_symlink_or_nonregular")
        else:
            try: doc = _c.read_json_object(idx_f)
            except Exception: anom.append("session_index_invalid_json")
        if isinstance(doc, dict):
            if expected_run_id and doc.get("run_id") not in (None, "", expected_run_id): anom.append("session_index_run_id_mismatch")
            if not isinstance(raw_g := doc.get("generations"), list): anom.append("session_index_generations_not_list")
            else:
                pg, pe = -1, 0
                for pos, g in enumerate(raw_g):
                    gn = g.get("generation") if isinstance(g, dict) else None
                    if not isinstance(gn, int) or isinstance(gn, bool) or gn < 0:
                        anom.append(f"session_index_generation_invalid:{pos}")
                        continue
                    if gn != pg + 1: anom.append(f"session_index_generation_gap_or_order:{gn}")
                    pg, im, sl, lc = gn, bool(g.get("missing", False)), int(g.get("start_line") or 0), int(g.get("line_count") or 0)
                    if im: miss.append(gn)
                    elif sl < 1 or lc < 0: anom.append(f"session_index_invalid_range:gen{gn}")
                    elif lc > 0:
                        if sl <= pe: anom.append(f"session_index_overlapping_range:gen{gn}")
                        if pe > 0 and sl > pe + 1: anom.append(f"session_index_line_gap_before:gen{gn}")
                        pe = max(pe, sl + lc - 1)
                    spans.append(GenerationSpan(gn, str(g.get("session_id") or f"gen-{gn}"), sl, lc, im, "trajectory/pi-session.jsonl"))
                if not spans: anom.append("session_index_empty_generations")
        return ParentSessionPlan("archived_indexed", (traj_f,), idx_f if _c.is_regular_file(idx_f) else None, True, False, tuple(spans), bool(anom or miss), tuple(sorted(set(miss))), tuple(dict.fromkeys(anom)))
    if _c.is_regular_file(idx_f): return ParentSessionPlan("archived_indexed", (), idx_f, True, False, (), True, (), ("session_index_present_but_pi_session_missing",))
    if _c.is_regular_dir(ws := rp / "work/.pi/sessions") and (found := [p for p in ws.rglob("*.jsonl") if _c.is_regular_file(p)]):
        ordered = tuple(sorted(found, key=lambda p: _first_ts_key(p, rp)))
        return ParentSessionPlan("work_sessions", ordered, legacy_single_file=(len(ordered) == 1))
    return ParentSessionPlan("missing")

def iter_parent_session_chunks(run_path: Path | None, *, expected_run_id: str | None = None, chunk_size: int = DEFAULT_CHUNK_SIZE, max_lines: int | None = None, plan_out: dict[str, Any] | None = None) -> Iterator[tuple[list[ParentSessionRecord], int]]:
    eff, plan = max(1, int(chunk_size)), inspect_parent_session(run_path, expected_run_id=expected_run_id)
    anom, inc, miss = list(plan.anomalies), bool(plan.incomplete), list(plan.missing_generations)
    if plan_out is not None:
        plan_out.update(source_kind=plan.source_kind, session_index_present=plan.session_index_present, legacy_single_file=plan.legacy_single_file, files=[str(f) for f in plan.files], session_index_path=str(plan.session_index_path) if plan.session_index_path else None, incomplete=inc, missing_generations=miss, anomalies=anom, total_lines=0, total_records=0, generations_seen=[])
    if not plan.files: return
    idx_spans = [s for s in plan.generations if not s.missing and s.line_count > 0]
    si = gline = grecs = cbad = cgl = 0
    chunk, seen, unidx, rp, cg, csid = [], {}, False, (Path(run_path) if run_path else None), -1, "gen-0"
    for fi, fp in enumerate(plan.files):
        rel = str(fp.relative_to(rp)) if rp else fp.name
        if plan.source_kind == "work_sessions": cg, csid, cgl = fi, fp.stem, 0
        try:
            with fp.open("rb") as fh:
                for raw in fh:
                    if max_lines is not None and gline >= max_lines: break
                    gline += 1
                    if not raw.strip(): continue
                    try:
                        if not isinstance(obj := _c.strict_json_loads(raw.decode("utf-8")), dict): raise ValueError("not dict")
                    except (UnicodeDecodeError, ValueError):
                        cbad += 1
                        continue
                    if plan.source_kind == "archived_indexed" and idx_spans:
                        while si < len(idx_spans) and gline > idx_spans[si].start_line + idx_spans[si].line_count - 1: si += 1
                        sp = idx_spans[si] if si < len(idx_spans) and gline >= idx_spans[si].start_line else None
                        gen, sid, gl = (sp.generation, sp.session_id, gline - sp.start_line + 1) if sp else (idx_spans[-1].generation + 1, "unindexed", gline)
                        unidx = unidx or sp is None
                    else:
                        if obj.get("type") == "session" and isinstance(obj.get("id"), str) and obj["id"].strip():
                            cg, cgl, csid = (cg + 1 if plan.source_kind != "work_sessions" else cg), (0 if plan.source_kind != "work_sessions" else cgl), obj["id"].strip()
                        elif cg < 0: cg = 0
                        cgl += 1
                        gen, sid, gl = max(0, cg), csid, cgl
                    seen.setdefault(gen, sid)
                    chunk.append(ParentSessionRecord(gline, grecs, gen, sid, gl, obj["id"] if isinstance(obj.get("id"), str) and obj["id"] else None, rel, obj))
                    grecs += 1
                    if len(chunk) >= eff:
                        yield chunk, cbad
                        chunk, cbad = [], 0
        except OSError:
            anom.append(f"session_file_read_error:{rel}")
            inc = True
    if chunk or cbad: yield chunk, cbad
    if plan.source_kind == "archived_indexed" and idx_spans:
        for sp in idx_spans:
            if max_lines is None and sp.start_line + sp.line_count - 1 > gline:
                anom.append(f"generation_range_exceeds_file:gen{sp.generation}")
                inc = True
        if unidx:
            anom.append("unindexed_lines_in_archive")
            inc = True
    if plan_out is not None:
        plan_out.update(incomplete=inc, missing_generations=sorted(set(miss)), anomalies=list(dict.fromkeys(anom)), total_lines=gline, total_records=grecs, generations_seen=[{"generation": g, "session_id": s} for g, s in sorted(seen.items())])

def extract_per_generation_facts(run_path: Path | None, *, context: _red.ChainRedactionContext, eval_rows_by_id: dict[str, dict[str, Any]], certs: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (), expected_run_id: str | None = None, chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    plan, pstats, mapper = inspect_parent_session(run_path, expected_run_id=expected_run_id), {}, context.build_mapper()
    _b = lambda g, sid, sl, ic, m: {"generation": g, "session_id": sid, "start_line": sl, "indexed_line_count": ic, "missing": m, "actual_records": 0, "first_global_line": None, "last_global_line": None, "eval_refs": {}, "raw_failures": [], "raw_outcomes": []}
    buckets, tbad = {sp.generation: _b(sp.generation, sp.session_id, sp.start_line, sp.line_count, sp.missing) for sp in plan.generations}, 0
    for chunk, bad in iter_parent_session_chunks(run_path, expected_run_id=expected_run_id, chunk_size=chunk_size, plan_out=pstats):
        tbad += bad
        for it in chunk:
            b = buckets.setdefault(it.generation, _b(it.generation, it.session_id, it.global_line_no, None, False))
            b["actual_records"], b["first_global_line"], b["last_global_line"] = b["actual_records"] + 1, b["first_global_line"] or it.global_line_no, it.global_line_no
            msg = it.record.get("message") if isinstance(it.record.get("message"), dict) else {}
            c = msg.get("content")
            parts = ([c] if isinstance(c, str) else [bl[k] for bl in c if isinstance(bl, dict) for k in ("text", "content") if isinstance(bl.get(k), str)] if isinstance(c, list) else []) + [v.strip() for k in ("error", "reason", "status", "summary", "text", "customType") if isinstance(v := it.record.get(k), str) and v.strip()] + ([f"{k}={v.strip()}" for k in ("status", "error", "reason", "job_id") if isinstance(v := it.record["details"].get(k), str) and v.strip()] if isinstance(it.record.get("details"), dict) else [])
            prev = " ".join(" ".join(parts).split())[:MAX_SNIPPET_CHARS]
            for eid in _EVAL_ID_RE.findall(f"{prev} {it.record}" if "e-" in str(it.record) else prev):
                if eid in eval_rows_by_id and eid not in b["eval_refs"]:
                    er = eval_rows_by_id[eid]
                    b["eval_refs"][eid] = {"eval_id": eid, "state": er.get("state"), "delivery_passed": bool(er.get("delivery_passed")), "ruler_id": er.get("ruler_id"), "global_line_no": it.global_line_no, "gen_line_no": it.gen_line_no, "event_id": it.event_id}
            if prev:
                sig = {"global_line_no": it.global_line_no, "gen_line_no": it.gen_line_no, "event_id": it.event_id, "role": str(msg.get("role") or it.record.get("type") or ""), "text": prev}
                if (it.record.get("isError") is True or msg.get("isError") is True or msg.get("stopReason") in ("error", "aborted") or _FAIL_RE.search(prev)) and len(b["raw_failures"]) < MAX_SIGNALS_PER_GENERATION: b["raw_failures"].append(sig)
                elif _OK_RE.search(prev) and len(b["raw_outcomes"]) < MAX_SIGNALS_PER_GENERATION: b["raw_outcomes"].append(sig)
    cbe: dict[str, list[dict[str, Any]]] = {}
    for c in certs:
        if isinstance(c, dict) and (ent := str(c.get("entity_id") or "")):
            cbe.setdefault(ent, []).append({"cert_id": c.get("cert_id"), "claim_kind": c.get("claim_kind"), "falsified_hypothesis_code": c.get("falsified_hypothesis_code")})
    gout, red_ok = [], True
    for gnum in sorted(buckets):
        b, rf, ro = buckets[gnum], [], []
        for rl, tgt in ((b["raw_failures"], rf), (b["raw_outcomes"], ro)):
            if rl:
                if (res := _red.redact_batch(rl, context=context, mapper=mapper))["status"] == "passed": tgt.extend(res["published_records"])
                else: red_ok = False
        erefs = list(b["eval_refs"].values())
        gout.append({**{k: b[k] for k in ("generation", "session_id", "start_line", "indexed_line_count", "first_global_line", "last_global_line")}, "missing": bool(b["missing"]), "actual_records": int(b["actual_records"]), "authoritative_eval_refs": erefs, "authoritative_cert_refs": [cr for er in erefs for cr in cbe.get(er["eval_id"], ())], "redacted_failures": rf, "redacted_outcomes": ro})
    return {"schema": GENERATION_LEDGER_SCHEMA, "contains_raw_conversation": False, "source_kind": pstats.get("source_kind", plan.source_kind), "session_index_present": bool(pstats.get("session_index_present", plan.session_index_present)), "legacy_single_file": bool(pstats.get("legacy_single_file", plan.legacy_single_file)), "generation_count": len(gout), "total_lines_read": int(pstats.get("total_lines", 0)), "total_records_read": int(pstats.get("total_records", 0)), "total_bad_lines": tbad, "incomplete": bool(pstats.get("incomplete", plan.incomplete)), "missing_generations": list(pstats.get("missing_generations", plan.missing_generations)), "anomalies": list(pstats.get("anomalies", plan.anomalies)), "g2_redaction_passed": red_ok, "generations": gout}
