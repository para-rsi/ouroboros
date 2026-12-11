"""Module 5c: Independent legacy `disk3` historical pool extractor (P1-7, post-Codex hardened).

Hardening implemented (Must-Fix #9 + Quick-Fix #1, #3):
- Confines `source_root` strictly inside `allowed_legacy_roots` (default `/mnt/disk3/zengzhitao/`,
  never touching live disk4 or active runs; configurable for offline test fixtures).
- Rejects `max_files <= 0`, `max_lines_per_file <= 0`, or empty candidate lists; sets explicit `truncated=True`
  whenever file or line sampling caps are hit.
- Strict JSON decoding (`strict_json_loads`) rejects `NaN`/`Infinity` as bad lines.
- Atomic staging generation publish with scoped `0700/0600` permissions (no cross-tree chmod).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import Any

from .common import (
    DEFAULT_RESEARCH_LAKE_ROOT,
    assert_confined_to,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_private_dir,
    paths_overlap,
    publish_directory_generation,
    strict_json_loads,
    validate_lane,
)
from .redactor import ChainRedactionContext, LaneDenyList, redact_batch

LEGACY_TAXONOMY_SCHEMA_VERSION = "stage-b-legacy-taxonomy-v1"
LEGACY_SUMMARY_SCHEMA_VERSION = "stage-b-legacy-pool-summary-v1"
DEFAULT_ALLOWED_LEGACY_ROOTS: tuple[Path, ...] = (Path("/mnt/disk3/zengzhitao"),)

FAILURE_TAXONOMY_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "timeout_or_deadline",
        "command_or_eval_timeout",
        re.compile(r"(?i)\b(?:timed?\s*out|timeoutexpired|deadline\s+exceeded|sigterm|killed\s+after\s+\d+s)\b"),
    ),
    (
        "oom_or_gpu_memory",
        "cuda_or_host_oom",
        re.compile(r"(?i)(?:out\s+of\s+memory|cuda\s+oom|memoryerror|exit\s*code\s*137|killed\s*\(oom\))"),
    ),
    (
        "schema_or_format_error",
        "submission_or_json_schema_mismatch",
        re.compile(r"(?i)(?:jsondecodeerror|schema\s+(?:error|mismatch|invalid)|missing\s+columns?|nan\s+in\s+submission|invalid\s+submission)"),
    ),
    (
        "import_or_env_dependency",
        "missing_python_module_or_binary",
        re.compile(r"(?i)(?:modulenotfounderror|importerror|no\s+module\s+named|command\s+not\s+found)"),
    ),
    (
        "file_or_path_missing",
        "missing_artifact_or_dataset_path",
        re.compile(r"(?i)(?:filenotfounderror|no\s+such\s+file\s+or\s+directory|permissionerror)"),
    ),
    (
        "network_or_proxy_error",
        "network_dns_or_proxy_failure",
        re.compile(r"(?i)(?:connectionerror|connection\s+refused|proxyerror|sslerror|http\s*(?:429|500|502|503|504))"),
    ),
    (
        "subprocess_nonzero_exit",
        "shell_or_script_nonzero_exit",
        re.compile(r"(?i)(?:exited\s+with\s+(?:code|status)\s+[1-9]|returncode\s*[=:]\s*[1-9]|traceback\s+\(most\s+recent\s+call\s+last\))"),
    ),
    (
        "validation_or_metric_error",
        "cv_split_or_metric_computation_error",
        re.compile(r"(?i)(?:valueerror|keyerror|assertionerror|nan\s+loss|inf\s+score|zero\s*division)"),
    ),
)


def _extract_searchable_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _extract_searchable_strings(item, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_searchable_strings(v, out)


def extract_legacy_disk3_pool(
    source_root: Path,
    *,
    output_dir: Path,
    lane: str = "live",
    lane_salt: str = "stage-b-legacy-live-salt-v1",
    deny_list_path: Path | None = None,
    deny_list: LaneDenyList | None = None,
    allowed_legacy_roots: tuple[Path, ...] = DEFAULT_ALLOWED_LEGACY_ROOTS,
    max_files: int = 10,
    max_lines_per_file: int = 400,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Read-only scan of confined legacy `disk3` `rollout-*.jsonl` -> G2 hard redaction -> observation taxonomy only."""
    validate_lane(lane)
    if lane != "live":
        raise ValueError("Legacy disk3 historical pool belongs strictly to the 'live' lane (forbidden on research_dev)")
    if not isinstance(max_files, int) or isinstance(max_files, bool) or max_files <= 0:
        raise ValueError(f"max_files must be a positive integer, got {max_files!r}")
    if not isinstance(max_lines_per_file, int) or isinstance(max_lines_per_file, bool) or max_lines_per_file <= 0:
        raise ValueError(f"max_lines_per_file must be a positive integer, got {max_lines_per_file!r}")

    source_root = Path(source_root)
    output_dir = Path(output_dir)

    if not source_root.is_dir() or source_root.is_symlink():
        raise FileNotFoundError(f"Legacy source root missing or symlink: {source_root}")

    # Must-Fix #9: Confine source_root inside allowed legacy pool roots & forbid overlap with output/research!
    confined_ok = False
    for aroot in allowed_legacy_roots:
        try:
            assert_confined_to(source_root, Path(aroot), allow_missing_leaf=False)
            confined_ok = True
            break
        except Exception:
            continue
    if not confined_ok:
        raise ValueError(
            f"Legacy source_root escapes allowed legacy pool roots {[str(r) for r in allowed_legacy_roots]}: {source_root}"
        )
    if paths_overlap(output_dir, source_root) or paths_overlap(output_dir, DEFAULT_RESEARCH_LAKE_ROOT):
        raise ValueError("Legacy pool output_dir must not overlap source_root or research_dev lake root")

    all_candidates = [
        p
        for p in sorted(source_root.rglob("rollout-*.jsonl"))
        if p.is_file() and not p.is_symlink()
    ]
    if not all_candidates:
        raise ValueError(f"No legacy rollout-*.jsonl files found under {source_root}")

    files_truncated = len(all_candidates) > max_files
    candidates = all_candidates[:max_files]

    taxonomy_records: list[dict[str, Any]] = []
    category_totals: dict[str, int] = {}
    pitfall_totals: dict[str, int] = {}

    files_passed = 0
    files_quarantined = 0
    total_input_lines = 0
    total_input_bytes = 0
    total_scanner_a_hits = 0
    total_scanner_b_hits = 0
    total_redaction_ops = 0
    any_file_lines_truncated = False
    quarantined_file_reports: list[dict[str, Any]] = []

    for f_idx, rpath in enumerate(candidates):
        chain_root = f"legacy-rollout-{f_idx}"
        ctx = ChainRedactionContext(
            lane=lane,
            lane_salt=lane_salt,
            chain_root=chain_root,
            deny_list_path=deny_list_path,
            deny_list=deny_list,
        )
        mapper = ctx.build_mapper()
        anon_rollout_id = mapper.map_id("run", rpath.name)

        records: list[Any] = []
        file_lines = 0
        file_bytes = 0
        bad_lines = 0
        with rpath.open("rb") as fh:
            for raw in fh:
                if file_lines >= max_lines_per_file:
                    any_file_lines_truncated = True
                    break
                file_lines += 1
                file_bytes += len(raw)
                if not raw.strip():
                    continue
                try:
                    decoded = raw.decode("utf-8")
                    obj = strict_json_loads(decoded)
                    if isinstance(obj, dict):
                        records.append(obj)
                    else:
                        bad_lines += 1
                except (UnicodeDecodeError, ValueError):
                    bad_lines += 1

        total_input_lines += file_lines
        total_input_bytes += file_bytes

        red = redact_batch(records, context=ctx, mapper=mapper)
        total_scanner_a_hits += int(red["scanner_a_hits"])
        total_scanner_b_hits += int(red["scanner_b_hits"])
        st = red["stats"]
        total_redaction_ops += (
            int(st.get("dropped_opaque_fields", 0))
            + int(st.get("dropped_metadata_fields", 0))
            + int(st.get("pattern_redactions", 0))
            + int(st.get("ip_redactions", 0))
            + int(st.get("path_redactions", 0))
            + int(st.get("deny_list_redactions", 0))
        )

        if red["status"] != "passed" or bad_lines > 0:
            files_quarantined += 1
            quarantined_file_reports.append(
                {
                    "anon_rollout_id": anon_rollout_id,
                    "bad_lines": bad_lines,
                    "scanner_a_hits": red["scanner_a_hits"],
                    "scanner_b_hits": red["scanner_b_hits"],
                    "unknown_carrier_count": red["unknown_carrier_count"],
                }
            )
            continue

        files_passed += 1
        per_file_counts: dict[tuple[str, str], int] = {}
        for pub_rec in red["published_records"]:
            texts: list[str] = []
            _extract_searchable_strings(pub_rec, texts)
            joined = "\n".join(texts)
            for cat, pitfall, pat in FAILURE_TAXONOMY_RULES:
                if pat.search(joined):
                    per_file_counts[(cat, pitfall)] = per_file_counts.get((cat, pitfall), 0) + 1

        for (cat, pitfall), cnt in sorted(per_file_counts.items()):
            category_totals[cat] = category_totals.get(cat, 0) + cnt
            pitfall_totals[pitfall] = pitfall_totals.get(pitfall, 0) + cnt
            taxonomy_records.append(
                {
                    "schema": LEGACY_TAXONOMY_SCHEMA_VERSION,
                    "asset": "legacy_failure_observation",
                    "lane": lane,
                    "level": "observation",
                    "rm_eligible": False,
                    "mixed_with_gen2": False,
                    "anon_rollout_id": anon_rollout_id,
                    "failure_category": cat,
                    "pitfall_pattern": pitfall,
                    "occurrence_count": cnt,
                    "redaction_verified": True,
                    "scanner_a_hits": 0,
                    "scanner_b_hits": 0,
                }
            )

    top_pitfalls = [
        {"pitfall_pattern": k, "count": v}
        for k, v in sorted(pitfall_totals.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    summary: dict[str, Any] = {
        "schema": LEGACY_SUMMARY_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": lane,
        "dry_run": dry_run,
        "eval_pairs_generated": 0,
        "mixed_with_gen2": False,
        "total_files_available": len(all_candidates),
        "files_discovered": len(candidates),
        "truncated": bool(files_truncated or any_file_lines_truncated),
        "files_truncated": files_truncated,
        "lines_truncated": any_file_lines_truncated,
        "files_passed_redaction": files_passed,
        "files_quarantined": files_quarantined,
        "total_input_lines": total_input_lines,
        "total_input_bytes": total_input_bytes,
        "total_scanner_a_hits": total_scanner_a_hits,
        "total_scanner_b_hits": total_scanner_b_hits,
        "total_redaction_ops": total_redaction_ops,
        "taxonomy_entry_count": len(taxonomy_records),
        "failure_category_counts": category_totals,
        "top_pitfall_patterns": top_pitfalls,
        "quarantined_files": quarantined_file_reports,
    }

    if not dry_run:
        ensure_private_dir(output_dir.parent)
        staging = output_dir.parent / f".staging_legacy_{output_dir.name}_{os.getpid()}_{secrets.token_hex(4)}"
        ensure_private_dir(staging, confined_root=output_dir.parent)
        try:
            atomic_write_jsonl(
                staging / "LEGACY_FAILURE_TAXONOMY.jsonl",
                taxonomy_records,
                mode=0o600,
                confined_root=staging,
            )
            atomic_write_json(
                staging / "LEGACY_POOL_SUMMARY.json",
                summary,
                mode=0o600,
                confined_root=staging,
            )
            publish_directory_generation(staging, output_dir, confined_root=output_dir.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    return summary
