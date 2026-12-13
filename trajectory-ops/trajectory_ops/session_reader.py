"""Unified multi-generation parent session reader for redaction, tracing, and U-Local synthesis.

Aligns with K/CONTRACT.md `## T`:
- Archived runs: `trajectory/pi-session.jsonl` + optional `trajectory/session-index.json`
  `{run_id, generations: [{generation: 0.., session_id, start_line: 1.., line_count, missing: bool}]}`.
- Never double-reads `work/.pi/sessions/` when `trajectory/pi-session.jsonl` exists.
- Streams in bounded chunks without 3000/5000 hard truncation so >5000-line multi-gen runs remain
  fully traceable from generation 0 through the final generation.
- Marks `incomplete=True` whenever any generation has `missing=True` or line ranges are anomalous
  (never silently skips missing generations).
- Legacy single-file runs (only `trajectory/pi-session.jsonl` without `session-index.json`) and
  unarchived runs (`work/.pi/sessions/**/*.jsonl`) remain backward-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterator

from .common import read_json_object, strict_json_loads
from .redactor import ChainRedactionContext, redact_batch

GENERATION_LEDGER_SCHEMA = "generation-ledger-v1"
DEFAULT_CHUNK_SIZE = 1000
MAX_SIGNALS_PER_GENERATION = 8
MAX_SNIPPET_CHARS = 240

_EVAL_ID_RE = re.compile(r"\be-[0-9a-f]{64}\b")
_FAILURE_HINT_RE = re.compile(
    r"(?i)\b(?:error|failed|failure|exception|traceback|timeout|oom|falsified|rejected|invalid|exit[_ ]?code[:= ]+[1-9])\b"
    r"|(?:失败|报错|异常|超时|证伪|拒绝|内存溢出)"
)
_OUTCOME_HINT_RE = re.compile(
    r"(?i)\b(?:scored|promoted|delivered|delivery_ready|verified|best|improved|completed|converged|passed)\b"
    r"|(?:通过|已验证|完成|改进|提升|收束|提交)"
)


@dataclass(frozen=True)
class GenerationSpan:
    generation: int
    session_id: str
    start_line: int  # 1-based inclusive; 0 if missing/empty
    line_count: int
    missing: bool
    source_relpath: str


@dataclass(frozen=True)
class ParentSessionPlan:
    source_kind: str  # "archived_indexed" | "archived_legacy" | "work_sessions" | "missing"
    files: tuple[Path, ...]
    session_index_path: Path | None
    session_index_present: bool
    legacy_single_file: bool
    generations: tuple[GenerationSpan, ...]
    incomplete: bool
    missing_generations: tuple[int, ...]
    anomalies: tuple[str, ...]


@dataclass(frozen=True)
class ParentSessionRecord:
    global_line_no: int       # 1-based line across parent trajectory stream
    global_record_index: int  # 0-based valid dict record index
    generation: int
    session_id: str
    gen_line_no: int          # 1-based line within generation
    event_id: str | None
    source_relpath: str
    record: dict[str, Any]


def _first_record_sort_key(path: Path, run_path: Path) -> tuple[str, str]:
    rel = str(path.relative_to(run_path))
    try:
        with path.open("rb") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                obj = strict_json_loads(raw.decode("utf-8"))
                if isinstance(obj, dict):
                    ts = obj.get("timestamp") or obj.get("ts") or ""
                    return (str(ts), rel)
                break
    except Exception:
        pass
    return ("~", rel)


def inspect_parent_session(
    run_path: Path | None,
    *,
    expected_run_id: str | None = None,
) -> ParentSessionPlan:
    """Inspect parent session archive & optional `session-index.json` without double-reading."""
    if run_path is None or not Path(run_path).is_dir() or Path(run_path).is_symlink():
        return ParentSessionPlan(
            source_kind="missing",
            files=(),
            session_index_path=None,
            session_index_present=False,
            legacy_single_file=False,
            generations=(),
            incomplete=False,
            missing_generations=(),
            anomalies=(),
        )

    rp = Path(run_path)
    traj_dir = rp / "trajectory"
    traj_file = traj_dir / "pi-session.jsonl"
    idx_file = traj_dir / "session-index.json"

    if traj_file.is_file() and not traj_file.is_symlink():
        # Archive exists: NEVER also read work/.pi/sessions/!
        if idx_file.exists():
            anomalies: list[str] = []
            missing_gens: list[int] = []
            spans: list[GenerationSpan] = []
            incomplete = False
            if idx_file.is_symlink() or not idx_file.is_file():
                anomalies.append("session_index_symlink_or_nonregular")
                incomplete = True
            else:
                try:
                    idx_doc = read_json_object(idx_file)
                except Exception:
                    anomalies.append("session_index_invalid_json")
                    incomplete = True
                    idx_doc = None
                if isinstance(idx_doc, dict):
                    idx_rid = idx_doc.get("run_id")
                    if expected_run_id and isinstance(idx_rid, str) and idx_rid and idx_rid != expected_run_id:
                        anomalies.append("session_index_run_id_mismatch")
                        incomplete = True
                    raw_gens = idx_doc.get("generations")
                    if not isinstance(raw_gens, list):
                        anomalies.append("session_index_generations_not_list")
                        incomplete = True
                    else:
                        prev_gen = -1
                        prev_end = 0
                        for pos, g in enumerate(raw_gens):
                            if not isinstance(g, dict):
                                anomalies.append(f"session_index_entry_invalid:{pos}")
                                incomplete = True
                                continue
                            gen_num = g.get("generation")
                            if not isinstance(gen_num, int) or isinstance(gen_num, bool) or gen_num < 0:
                                anomalies.append(f"session_index_generation_invalid:{pos}")
                                incomplete = True
                                continue
                            if gen_num != prev_gen + 1:
                                anomalies.append(f"session_index_generation_gap_or_order:{gen_num}")
                                incomplete = True
                            prev_gen = gen_num
                            sid = str(g.get("session_id") or f"gen-{gen_num}")
                            is_missing = bool(g.get("missing", False))
                            start_line = int(g.get("start_line") or 0)
                            line_count = int(g.get("line_count") or 0)
                            if is_missing:
                                missing_gens.append(gen_num)
                                incomplete = True
                            else:
                                if start_line < 1 or line_count < 0:
                                    anomalies.append(f"session_index_invalid_range:gen{gen_num}")
                                    incomplete = True
                                elif line_count > 0:
                                    if start_line <= prev_end:
                                        anomalies.append(f"session_index_overlapping_range:gen{gen_num}")
                                        incomplete = True
                                    if prev_end > 0 and start_line > prev_end + 1:
                                        anomalies.append(f"session_index_line_gap_before:gen{gen_num}")
                                        incomplete = True
                                    prev_end = max(prev_end, start_line + line_count - 1)
                            spans.append(
                                GenerationSpan(
                                    generation=gen_num,
                                    session_id=sid,
                                    start_line=start_line,
                                    line_count=line_count,
                                    missing=is_missing,
                                    source_relpath="trajectory/pi-session.jsonl",
                                )
                            )
                        if not spans:
                            anomalies.append("session_index_empty_generations")
                            incomplete = True
            return ParentSessionPlan(
                source_kind="archived_indexed",
                files=(traj_file,),
                session_index_path=idx_file if idx_file.is_file() and not idx_file.is_symlink() else None,
                session_index_present=True,
                legacy_single_file=False,
                generations=tuple(spans),
                incomplete=incomplete,
                missing_generations=tuple(sorted(set(missing_gens))),
                anomalies=tuple(dict.fromkeys(anomalies)),
            )

        return ParentSessionPlan(
            source_kind="archived_legacy",
            files=(traj_file,),
            session_index_path=None,
            session_index_present=False,
            legacy_single_file=True,
            generations=(),
            incomplete=False,
            missing_generations=(),
            anomalies=(),
        )

    # No trajectory/pi-session.jsonl: check if orphan session-index.json exists (missing archive!)
    if idx_file.is_file() and not idx_file.is_symlink():
        return ParentSessionPlan(
            source_kind="archived_indexed",
            files=(),
            session_index_path=idx_file,
            session_index_present=True,
            legacy_single_file=False,
            generations=(),
            incomplete=True,
            missing_generations=(),
            anomalies=("session_index_present_but_pi_session_missing",),
        )

    # Fallback: unarchived work/.pi/sessions/**/*.jsonl (read ALL files in deterministic chronological order)
    ws = rp / "work/.pi/sessions"
    if ws.is_dir() and not ws.is_symlink():
        found = [p for p in ws.rglob("*.jsonl") if p.is_file() and not p.is_symlink()]
        if found:
            ordered = sorted(found, key=lambda p: _first_record_sort_key(p, rp))
            return ParentSessionPlan(
                source_kind="work_sessions",
                files=tuple(ordered),
                session_index_path=None,
                session_index_present=False,
                legacy_single_file=(len(ordered) == 1),
                generations=(),
                incomplete=False,
                missing_generations=(),
                anomalies=(),
            )

    return ParentSessionPlan(
        source_kind="missing",
        files=(),
        session_index_path=None,
        session_index_present=False,
        legacy_single_file=False,
        generations=(),
        incomplete=False,
        missing_generations=(),
        anomalies=(),
    )


def iter_parent_session_chunks(
    run_path: Path | None,
    *,
    expected_run_id: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_lines: int | None = None,
    plan_out: dict[str, Any] | None = None,
) -> Iterator[tuple[list[ParentSessionRecord], int]]:
    """Stream all parent session records in fixed-size chunks with generation & global line offsets.

    If `plan_out` dict is supplied, populates post-read integrity stats (`incomplete`, `anomalies`,
    `total_lines`, `total_records`, `missing_generations`, `generations_seen`).
    """
    eff_chunk = max(1, int(chunk_size))
    plan = inspect_parent_session(run_path, expected_run_id=expected_run_id)
    anomalies = list(plan.anomalies)
    incomplete = bool(plan.incomplete)
    missing_gens = list(plan.missing_generations)

    if plan_out is not None:
        plan_out.update(
            {
                "source_kind": plan.source_kind,
                "session_index_present": plan.session_index_present,
                "legacy_single_file": plan.legacy_single_file,
                "files": [str(f) for f in plan.files],
                "session_index_path": str(plan.session_index_path) if plan.session_index_path else None,
                "incomplete": incomplete,
                "missing_generations": missing_gens,
                "anomalies": anomalies,
                "total_lines": 0,
                "total_records": 0,
                "generations_seen": [],
            }
        )

    if not plan.files:
        return

    # Build fast range lookup for indexed archive
    indexed_spans: list[GenerationSpan] = [s for s in plan.generations if not s.missing and s.line_count > 0]
    span_idx = 0

    def _lookup_indexed_span(line_no: int) -> GenerationSpan | None:
        nonlocal span_idx
        while span_idx < len(indexed_spans):
            sp = indexed_spans[span_idx]
            end_line = sp.start_line + sp.line_count - 1
            if line_no < sp.start_line:
                return None
            if sp.start_line <= line_no <= end_line:
                return sp
            span_idx += 1
        return None

    global_line = 0
    global_rec_idx = 0
    chunk: list[ParentSessionRecord] = []
    chunk_bad = 0
    seen_gens: dict[int, str] = {}
    unindexed_nonempty_seen = False

    rp = Path(run_path) if run_path is not None else None
    cur_legacy_gen = -1
    cur_legacy_sid = "gen-0"
    cur_legacy_gen_line = 0

    for file_idx, fp in enumerate(plan.files):
        rel = str(fp.relative_to(rp)) if rp is not None else fp.name
        if plan.source_kind == "work_sessions":
            cur_legacy_gen = file_idx
            cur_legacy_sid = fp.stem
            cur_legacy_gen_line = 0
        try:
            with fp.open("rb") as fh:
                for raw in fh:
                    if max_lines is not None and global_line >= max_lines:
                        break
                    global_line += 1
                    if not raw.strip():
                        continue
                    try:
                        obj = strict_json_loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        chunk_bad += 1
                        continue
                    if not isinstance(obj, dict):
                        chunk_bad += 1
                        continue

                    if plan.source_kind == "archived_indexed" and indexed_spans:
                        sp = _lookup_indexed_span(global_line)
                        if sp is not None:
                            gen = sp.generation
                            sid = sp.session_id
                            gen_line = global_line - sp.start_line + 1
                        else:
                            unindexed_nonempty_seen = True
                            gen = indexed_spans[-1].generation + 1
                            sid = "unindexed"
                            gen_line = global_line
                    else:
                        if obj.get("type") == "session" and isinstance(obj.get("id"), str) and obj["id"].strip():
                            if plan.source_kind != "work_sessions":
                                cur_legacy_gen += 1
                                cur_legacy_gen_line = 0
                            cur_legacy_sid = obj["id"].strip()
                        elif cur_legacy_gen < 0:
                            cur_legacy_gen = 0
                        cur_legacy_gen_line += 1
                        gen = max(0, cur_legacy_gen)
                        sid = cur_legacy_sid
                        gen_line = cur_legacy_gen_line

                    seen_gens.setdefault(gen, sid)
                    ev_id = obj.get("id") if isinstance(obj.get("id"), str) and obj.get("id") else None
                    chunk.append(
                        ParentSessionRecord(
                            global_line_no=global_line,
                            global_record_index=global_rec_idx,
                            generation=gen,
                            session_id=sid,
                            gen_line_no=gen_line,
                            event_id=ev_id,
                            source_relpath=rel,
                            record=obj,
                        )
                    )
                    global_rec_idx += 1
                    if len(chunk) >= eff_chunk:
                        yield chunk, chunk_bad
                        chunk = []
                        chunk_bad = 0
        except OSError:
            anomalies.append(f"session_file_read_error:{rel}")
            incomplete = True

    if chunk or chunk_bad:
        yield chunk, chunk_bad

    # Post-stream range verification against session-index.json
    if plan.source_kind == "archived_indexed" and indexed_spans:
        for sp in indexed_spans:
            expected_end = sp.start_line + sp.line_count - 1
            if expected_end > global_line and max_lines is None:
                anomalies.append(f"generation_range_exceeds_file:gen{sp.generation}")
                incomplete = True
        if unindexed_nonempty_seen:
            anomalies.append("unindexed_lines_in_archive")
            incomplete = True

    if plan_out is not None:
        plan_out.update(
            {
                "incomplete": incomplete,
                "missing_generations": sorted(set(missing_gens)),
                "anomalies": list(dict.fromkeys(anomalies)),
                "total_lines": global_line,
                "total_records": global_rec_idx,
                "generations_seen": [
                    {"generation": g, "session_id": sid} for g, sid in sorted(seen_gens.items())
                ],
            }
        )


def _extract_record_text_preview(rec: dict[str, Any]) -> str:
    parts: list[str] = []
    msg = rec.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict):
                    if isinstance(blk.get("text"), str):
                        parts.append(blk["text"])
                    elif isinstance(blk.get("content"), str):
                        parts.append(blk["content"])
    for key in ("error", "reason", "status", "summary", "text", "customType"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    details = rec.get("details")
    if isinstance(details, dict):
        for key in ("status", "error", "reason", "job_id"):
            val = details.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}={val.strip()}")
    joined = " ".join(" ".join(parts).split())
    return joined[:MAX_SNIPPET_CHARS]


def extract_per_generation_facts(
    run_path: Path | None,
    *,
    context: ChainRedactionContext,
    eval_rows_by_id: dict[str, dict[str, Any]],
    certs: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    expected_run_id: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Extract G2-redacted per-generation outcomes, failures, and authoritative receipt refs.

    Covers every generation across the full trajectory (>5000 lines, chunked) without injecting
    raw historical conversation into new sessions.
    """
    plan = inspect_parent_session(run_path, expected_run_id=expected_run_id)
    plan_stats: dict[str, Any] = {}
    mapper = context.build_mapper()

    # Pre-seed all indexed generations (including missing ones so missing gens are never dropped!)
    gen_buckets: dict[int, dict[str, Any]] = {}
    for sp in plan.generations:
        gen_buckets[sp.generation] = {
            "generation": sp.generation,
            "session_id": sp.session_id,
            "start_line": sp.start_line,
            "indexed_line_count": sp.line_count,
            "missing": sp.missing,
            "actual_records": 0,
            "first_global_line": None,
            "last_global_line": None,
            "eval_refs": {},  # eval_id -> first anchor dict
            "raw_failures": [],
            "raw_outcomes": [],
        }

    total_bad = 0
    for chunk, bad in iter_parent_session_chunks(
        run_path,
        expected_run_id=expected_run_id,
        chunk_size=chunk_size,
        max_lines=None,
        plan_out=plan_stats,
    ):
        total_bad += bad
        for item in chunk:
            bucket = gen_buckets.get(item.generation)
            if bucket is None:
                bucket = {
                    "generation": item.generation,
                    "session_id": item.session_id,
                    "start_line": item.global_line_no,
                    "indexed_line_count": None,
                    "missing": False,
                    "actual_records": 0,
                    "first_global_line": item.global_line_no,
                    "last_global_line": item.global_line_no,
                    "eval_refs": {},
                    "raw_failures": [],
                    "raw_outcomes": [],
                }
                gen_buckets[item.generation] = bucket

            bucket["actual_records"] += 1
            if bucket["first_global_line"] is None:
                bucket["first_global_line"] = item.global_line_no
            bucket["last_global_line"] = item.global_line_no

            preview = _extract_record_text_preview(item.record)
            # Authoritative eval_id traceability in this generation
            raw_blob = preview
            if "e-" in str(item.record):
                raw_blob = f"{preview} {item.record}"
            for eid in _EVAL_ID_RE.findall(raw_blob):
                if eid in eval_rows_by_id and eid not in bucket["eval_refs"]:
                    erow = eval_rows_by_id[eid]
                    bucket["eval_refs"][eid] = {
                        "eval_id": eid,
                        "state": erow.get("state"),
                        "delivery_passed": bool(erow.get("delivery_passed")),
                        "ruler_id": erow.get("ruler_id"),
                        "global_line_no": item.global_line_no,
                        "gen_line_no": item.gen_line_no,
                        "event_id": item.event_id,
                    }

            if not preview:
                continue
            msg = item.record.get("message") if isinstance(item.record.get("message"), dict) else {}
            role = str(msg.get("role") or item.record.get("type") or "")
            is_err_flag = bool(
                item.record.get("isError") is True
                or msg.get("isError") is True
                or str(msg.get("stopReason") or "") in ("error", "aborted")
            )
            if (is_err_flag or _FAILURE_HINT_RE.search(preview)) and len(bucket["raw_failures"]) < MAX_SIGNALS_PER_GENERATION:
                bucket["raw_failures"].append(
                    {
                        "global_line_no": item.global_line_no,
                        "gen_line_no": item.gen_line_no,
                        "event_id": item.event_id,
                        "role": role,
                        "text": preview,
                    }
                )
            elif _OUTCOME_HINT_RE.search(preview) and len(bucket["raw_outcomes"]) < MAX_SIGNALS_PER_GENERATION:
                bucket["raw_outcomes"].append(
                    {
                        "global_line_no": item.global_line_no,
                        "gen_line_no": item.gen_line_no,
                        "event_id": item.event_id,
                        "role": role,
                        "text": preview,
                    }
                )

    # Index certs by entity_id for authoritative receipt attachment
    certs_by_entity: dict[str, list[dict[str, Any]]] = {}
    for c in certs:
        if not isinstance(c, dict):
            continue
        ent = str(c.get("entity_id") or "")
        if ent:
            certs_by_entity.setdefault(ent, []).append(
                {
                    "cert_id": c.get("cert_id"),
                    "claim_kind": c.get("claim_kind"),
                    "falsified_hypothesis_code": c.get("falsified_hypothesis_code"),
                }
            )

    # Redact all extracted signal texts through G2 hard redactor (zero secret/path leakage!)
    generations_out: list[dict[str, Any]] = []
    redaction_all_passed = True
    for gnum in sorted(gen_buckets.keys()):
        b = gen_buckets[gnum]
        redacted_failures: list[dict[str, Any]] = []
        redacted_outcomes: list[dict[str, Any]] = []
        if b["raw_failures"]:
            res_f = redact_batch(b["raw_failures"], context=context, mapper=mapper)
            if res_f["status"] == "passed":
                redacted_failures = res_f["published_records"]
            else:
                redaction_all_passed = False
        if b["raw_outcomes"]:
            res_o = redact_batch(b["raw_outcomes"], context=context, mapper=mapper)
            if res_o["status"] == "passed":
                redacted_outcomes = res_o["published_records"]
            else:
                redaction_all_passed = False

        eval_refs = list(b["eval_refs"].values())
        cert_refs: list[dict[str, Any]] = []
        for er in eval_refs:
            cert_refs.extend(certs_by_entity.get(er["eval_id"], []))

        generations_out.append(
            {
                "generation": gnum,
                "session_id": b["session_id"],
                "start_line": b["start_line"],
                "indexed_line_count": b["indexed_line_count"],
                "missing": bool(b["missing"]),
                "actual_records": int(b["actual_records"]),
                "first_global_line": b["first_global_line"],
                "last_global_line": b["last_global_line"],
                "authoritative_eval_refs": eval_refs,
                "authoritative_cert_refs": cert_refs,
                "redacted_failures": redacted_failures,
                "redacted_outcomes": redacted_outcomes,
            }
        )

    return {
        "schema": GENERATION_LEDGER_SCHEMA,
        "contains_raw_conversation": False,
        "source_kind": plan_stats.get("source_kind", plan.source_kind),
        "session_index_present": bool(plan_stats.get("session_index_present", plan.session_index_present)),
        "legacy_single_file": bool(plan_stats.get("legacy_single_file", plan.legacy_single_file)),
        "generation_count": len(generations_out),
        "total_lines_read": int(plan_stats.get("total_lines", 0)),
        "total_records_read": int(plan_stats.get("total_records", 0)),
        "total_bad_lines": total_bad,
        "incomplete": bool(plan_stats.get("incomplete", plan.incomplete)),
        "missing_generations": list(plan_stats.get("missing_generations", plan.missing_generations)),
        "anomalies": list(plan_stats.get("anomalies", plan.anomalies)),
        "g2_redaction_passed": redaction_all_passed,
        "generations": generations_out,
    }
