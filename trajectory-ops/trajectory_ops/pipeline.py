"""Module 5d: L1 lightweight on-demand redacted cache & Stage B L2 frozen views pipeline (post-Codex hardened).

Hardening implemented (Must-Fix #2, #3, #8, #9, #10, #11, #12, #13, #14 + Quick-Fix #1):
- Must-Fix #2/#3: G6 Research arm gate before reading any research_dev run; `allow_l2` enforced across ALL
  L2 surfaces (SFT, eval_pair, observation_lesson).
- Must-Fix #8: Sealed exit check (`verify_run_sealed_exit`) before reading trajectories/evals.
- Must-Fix #9/#14: Full cache key `(l0_receipt_sha, redactor_version, policy_hash, salt_fingerprint,
  deny_list_sha, lane, chain_root)`; strict `ARCHIVED.json` lane/run/job/SHA verification; SFT reads ONLY
  manifest-registered subagents (zero glob); atomic staging generation publish with scoped `0700/0600`.
- Must-Fix #10: SFT links closed ONLY with verified archived child session + terminal corroboration; real
  parent/child timestamp ordering; real decision-boundary cut before first posterior eval return (zero
  posterior leakage); connected-component family grouping across task, `resumed_from` chains, & shared artifacts.
- Must-Fix #11: Strictly positive frozen threshold `max(JUDGE.min_effect, T0_PROMOTION.epsilon_dev) > 0`;
  real disk artifact byte verification via `verify_promoted_identity_on_disk`; real traced session fork
  `prefix_ref` required for Process RM `eval_pair`s (untraced pairs stay in candidate-level selector regression).
- Must-Fix #12/#13: Mandatory lane-bound Rule 0 config wired into BOTH L1 redactor and L2 Rule 0 gate;
  `DualRaterAudit` required for RM freeze evaluation.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import Any, Iterable

from .common import (
    DEFAULT_LIVE_LAKE_ROOT,
    DEFAULT_RESEARCH_LAKE_ROOT,
    DEFAULT_STATE_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_bytes,
    ensure_private_dir,
    extract_darvin_judge_config,
    infer_lane,
    paths_overlap,
    publish_directory_generation,
    read_json_object,
    sha256_file,
    strict_json_loads,
    validate_lane,
    validate_single_segment,
    verify_run_sealed_exit,
)
from .receipts import (
    inspect_run_receipts,
    resolve_resumed_from_chain,
    verify_promoted_identity_on_disk,
)
from .redactor import (
    ChainRedactionContext,
    LaneDenyList,
    METADATA_DROP_KEYS,
    OPAQUE_DROP_KEYS,
    SECRET_KEY_SUFFIXES,
    redact_batch,
)
from .rule0 import Rule0Firewall, Rule0LaneConfig, load_rule0_config
from .rulers import backtrack_run_eval_rulers, can_join_eval_rows
from .schemas import (
    DualRaterAudit,
    compute_stable_eval_pair_id,
    evaluate_rm_freeze_status,
    is_eval_pair_active,
    project_lesson_to_cross_problem_view,
    validate_eval_pair,
    validate_observation_lesson,
    validate_sft_dataset_splits,
    validate_sft_sample,
)
from .session_reader import DEFAULT_CHUNK_SIZE, inspect_parent_session, iter_parent_session_chunks
from .sidecar import ARCHIVE_SCHEMA_VERSION
from .u_local import ResearchArmGate, _extract_direction_and_metric, validate_research_arm_gate

REDACTOR_VERSION = "g2-hard-redactor-v2.1"
L1_MANIFEST_SCHEMA_VERSION = "stage-b-l1-cache-v2"
L2_STAGE_B_MANIFEST_SCHEMA_VERSION = "stage-b-l2-summary-v2"
PSEUDO_NOISE_THRESHOLD_FLOOR: float = 1e-6

_RAW_FORBIDDEN_BYTES_MARKERS: tuple[bytes, ...] = (
    b'"thinkingSignature"',
    b'"thinking_signature"',
    b'"encrypted_content"',
    b'"creator_user_id"',
    b'"creator_account_id"',
    b'"recent_log_lines"',
    b"PRIVATE KEY-----",
)

_EVAL_ID_RE = re.compile(r"\be-[0-9a-f]{64}\b")


def _compute_redactor_policy_hash() -> str:
    payload = {
        "redactor_version": REDACTOR_VERSION,
        "opaque_keys": sorted(OPAQUE_DROP_KEYS),
        "metadata_keys": sorted(METADATA_DROP_KEYS),
        "secret_suffixes": list(SECRET_KEY_SUFFIXES),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:24]


def _find_parent_session_file(run_path: Path) -> Path | None:
    plan = inspect_parent_session(run_path)
    return plan.files[0] if plan.files else None


def _parse_epoch_ts(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


def _discover_verified_l0_subagents(
    l0_subagents_root: Path | None,
    *,
    lane: str,
    run_id: str,
    max_subagent_jobs: int,
) -> list[dict[str, Any]]:
    """Must-Fix #14: Strictly verify ARCHIVED.json lane/run_id/job_id and session.jsonl disk SHA256."""
    if l0_subagents_root is None:
        return []
    run_sub_dir = Path(l0_subagents_root) / lane / run_id
    if not run_sub_dir.is_dir() or run_sub_dir.is_symlink():
        return []

    verified: list[dict[str, Any]] = []
    for child in sorted(run_sub_dir.iterdir(), key=lambda p: p.name):
        if len(verified) >= max(0, int(max_subagent_jobs)):
            break
        if not child.is_dir() or child.is_symlink():
            continue
        rec_path = child / "ARCHIVED.json"
        sess_path = child / "session.jsonl"
        if not rec_path.is_file() or rec_path.is_symlink() or not sess_path.is_file() or sess_path.is_symlink():
            continue
        try:
            arch = read_json_object(rec_path)
        except Exception:
            continue
        if (
            arch.get("schema") != ARCHIVE_SCHEMA_VERSION
            or arch.get("lane") != lane
            or arch.get("run_id") != run_id
            or arch.get("job_id") != child.name
        ):
            continue
        files_map = arch.get("files")
        if not isinstance(files_map, dict) or not isinstance(files_map.get("session.jsonl"), dict):
            continue
        expected_sha = files_map["session.jsonl"].get("sha256")
        if not isinstance(expected_sha, str) or sha256_file(sess_path) != expected_sha:
            continue

        pl = arch.get("parent_link") if isinstance(arch.get("parent_link"), dict) else {}
        found_done = pl.get("found_done") is True
        ctp = pl.get("child_terminal_proof") if isinstance(pl.get("child_terminal_proof"), dict) else {}
        bound_ok = ctp.get("job_id_bound")
        if bound_ok is None:
            bound_ok = arch.get("meta_valid") is True
        corroborated = bool(pl.get("child_terminal_corroborated") is True and bound_ok)
        verified.append(
            {
                "job_id": child.name,
                "job_dir": child,
                "receipt_path": rec_path,
                "receipt_sha256": sha256_file(rec_path),
                "session_path": sess_path,
                "session_sha256": expected_sha,
                "terminal_verified": bool(found_done or corroborated),
            }
        )
    return verified


def _compute_l0_receipt_sha(
    parent_sessions: Path | tuple[Path, ...] | list[Path] | None,
    verified_jobs: list[dict[str, Any]],
    *,
    session_index_path: Path | None = None,
) -> str:
    inventory: list[list[str]] = []
    if isinstance(parent_sessions, Path):
        p_files = [parent_sessions]
    elif isinstance(parent_sessions, (list, tuple)):
        p_files = list(parent_sessions)
    else:
        p_files = []
    for pf in p_files:
        if pf is not None and pf.is_file():
            inventory.append(["parent_session", pf.name, sha256_file(pf)])
    if session_index_path is not None and session_index_path.is_file() and not session_index_path.is_symlink():
        inventory.append(["parent_session_index", session_index_path.name, sha256_file(session_index_path)])
    for j in sorted(verified_jobs, key=lambda x: x["job_id"]):
        inventory.append(["subagent_archived_receipt", j["job_id"], j["receipt_sha256"], j["session_sha256"]])
    return hashlib.sha256(canonical_json_bytes(inventory)).hexdigest()


def _read_jsonl_records_strict(path: Path, *, max_lines: int | None = None) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    bad_lines = 0
    count = 0
    with path.open("rb") as fh:
        for raw in fh:
            if max_lines is not None and count >= max_lines:
                break
            count += 1
            if not raw.strip():
                continue
            try:
                obj = strict_json_loads(raw.decode("utf-8"))
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    bad_lines += 1
            except (UnicodeDecodeError, ValueError):
                bad_lines += 1
    return records, bad_lines


def _verify_zero_raw_markers(records: list[Any]) -> list[str]:
    blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records).encode("utf-8")
    return [m.decode("ascii") for m in _RAW_FORBIDDEN_BYTES_MARKERS if m in blob]


def _compute_deny_list_sha(deny_list: LaneDenyList | None, deny_list_path: Path | None) -> str:
    if deny_list is not None:
        payload = {"lane": deny_list.lane, "terms": deny_list.terms, "regexes": [p.pattern for p in deny_list._extra_regexes]}
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:24]
    if deny_list_path is not None and Path(deny_list_path).is_file():
        return sha256_file(Path(deny_list_path))[:24]
    return "none"


def build_or_load_l1_cache(
    run_id: str,
    *,
    lane: str,
    l1_root: Path,
    state_root: Path = DEFAULT_STATE_ROOT,
    l0_subagents_root: Path | None = None,
    lane_salt: str = "stage-b-l1-cache-salt-v1",
    redactor_version: str = REDACTOR_VERSION,
    deny_list_path: Path | None = None,
    deny_list: LaneDenyList | None = None,
    max_lines_per_session: int | None = None,
    max_subagent_jobs: int = 16,
    dry_run: bool = False,
) -> dict[str, Any]:
    """On-demand L1 cache keyed by `(l0_receipt_sha, redactor_version, policy_hash, salt_fingerprint, deny_list_sha, lane, chain_root)`."""
    validate_single_segment(run_id, "run_id")
    validate_lane(lane)
    state_root = Path(state_root)
    state_dir = state_root / run_id
    run_doc = read_json_object(state_dir / "RUN.json")
    judge_doc = read_json_object(state_dir / "JUDGE.json") if (state_dir / "JUDGE.json").is_file() else {}
    inferred = infer_lane(run_id, judge_doc, run_doc)
    if inferred != lane:
        raise ValueError(f"Cross-lane L1 cache build blocked: run {run_id} belongs to {inferred!r}, not {lane!r}")

    # Must-Fix #8: Refuse reading unsealed runs!
    sealed_ok, sealed_err = verify_run_sealed_exit(state_dir, run_doc, judge_doc)
    if not sealed_ok:
        raise ValueError(f"Unsealed run rejected for L1 cache ({run_id}): {sealed_err}")

    run_path = Path(run_doc["run_path"])
    parent_plan = inspect_parent_session(run_path, expected_run_id=run_id)
    verified_jobs = _discover_verified_l0_subagents(
        l0_subagents_root,
        lane=lane,
        run_id=run_id,
        max_subagent_jobs=max_subagent_jobs,
    )

    chain_root = f"chain-{lane}-{run_id}"
    l0_receipt_sha = _compute_l0_receipt_sha(
        parent_plan.files,
        verified_jobs,
        session_index_path=parent_plan.session_index_path,
    )
    policy_hash = _compute_redactor_policy_hash()
    salt_fingerprint = hashlib.sha256(f"{lane}:{lane_salt}:{chain_root}".encode("utf-8")).hexdigest()[:24]
    deny_list_sha = _compute_deny_list_sha(deny_list, deny_list_path)

    # Must-Fix #14: Full 7-tuple cache key (policy/salt/deny-list changes invalidate cache!)
    cache_key = {
        "l0_receipt_sha": l0_receipt_sha,
        "redactor_version": redactor_version,
        "policy_hash": policy_hash,
        "salt_fingerprint": salt_fingerprint,
        "deny_list_sha": deny_list_sha,
        "lane": lane,
        "chain_root": chain_root,
    }
    cache_key_sha = hashlib.sha256(canonical_json_bytes(cache_key)).hexdigest()

    run_cache_dir = Path(l1_root) / lane / run_id
    manifest_path = run_cache_dir / "L1_MANIFEST.json"

    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            existing = read_json_object(manifest_path)
            if (
                existing.get("schema") == L1_MANIFEST_SCHEMA_VERSION
                and existing.get("status") == "passed"
                and existing.get("cache_key") == cache_key
                and existing.get("cache_key_sha") == cache_key_sha
            ):
                files_ok = True
                for rel_name, expected_sha in (existing.get("cached_files_sha256") or {}).items():
                    fp = run_cache_dir / rel_name
                    if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != expected_sha:
                        files_ok = False
                        break
                if files_ok:
                    return {**existing, "cache_hit": True, "rebuilt": False}
        except Exception:
            pass

    ctx = ChainRedactionContext(
        lane=lane,
        lane_salt=lane_salt,
        chain_root=chain_root,
        deny_list_path=deny_list_path,
        deny_list=deny_list,
    )
    mapper = ctx.build_mapper()

    parent_redacted: list[dict[str, Any]] = []
    subagents_redacted: dict[str, dict[str, Any]] = {}
    total_scanner_a = 0
    total_scanner_b = 0
    total_unknown = 0
    total_raw_markers = 0
    total_bad_lines = 0
    quarantined_reason: str | None = None

    parent_plan_stats: dict[str, Any] = {}
    if parent_plan.files:
        for chunk_items, p_bad in iter_parent_session_chunks(
            run_path,
            expected_run_id=run_id,
            chunk_size=DEFAULT_CHUNK_SIZE,
            max_lines=max_lines_per_session,
            plan_out=parent_plan_stats,
        ):
            total_bad_lines += p_bad
            raw_chunk = [it.record for it in chunk_items]
            p_res = redact_batch(raw_chunk, context=ctx, mapper=mapper)
            total_scanner_a += int(p_res["scanner_a_hits"])
            total_scanner_b += int(p_res["scanner_b_hits"])
            total_unknown += int(p_res["unknown_carrier_count"])
            raw_hits = _verify_zero_raw_markers(p_res["published_records"])
            total_raw_markers += len(raw_hits)
            if p_bad > 0 or p_res["status"] != "passed" or raw_hits:
                quarantined_reason = "parent_session_failed_g2_redaction_gate"
                break
            for it, pub_rec in zip(chunk_items, p_res["published_records"]):
                if isinstance(pub_rec, dict):
                    enriched = dict(pub_rec)
                    enriched["_generation"] = it.generation
                    enriched["_global_line_no"] = it.global_line_no
                    enriched["_gen_line_no"] = it.gen_line_no
                    enriched["_gen_session_ref"] = mapper.map_id("session", it.session_id)
                    parent_redacted.append(enriched)
                else:
                    parent_redacted.append(pub_rec)
    elif parent_plan.incomplete:
        parent_plan_stats = {
            "source_kind": parent_plan.source_kind,
            "session_index_present": parent_plan.session_index_present,
            "incomplete": True,
            "missing_generations": list(parent_plan.missing_generations),
            "anomalies": list(parent_plan.anomalies),
            "total_lines": 0,
            "generations_seen": [],
        }

    if quarantined_reason is None:
        for job_info in verified_jobs:
            c_recs, c_bad = _read_jsonl_records_strict(job_info["session_path"], max_lines=max_lines_per_session)
            total_bad_lines += c_bad
            c_res = redact_batch(c_recs, context=ctx, mapper=mapper)
            total_scanner_a += int(c_res["scanner_a_hits"])
            total_scanner_b += int(c_res["scanner_b_hits"])
            total_unknown += int(c_res["unknown_carrier_count"])
            c_raw_hits = _verify_zero_raw_markers(c_res["published_records"])
            total_raw_markers += len(c_raw_hits)
            mapped_jid = mapper.map_id("job", job_info["job_id"])
            if c_bad > 0 or c_res["status"] != "passed" or c_raw_hits:
                quarantined_reason = f"subagent_session_failed_g2_redaction_gate:{mapped_jid}"
                break
            first_ts = None
            for cr in c_res["published_records"]:
                ts_val = _parse_epoch_ts(cr.get("timestamp") or cr.get("ts"))
                if ts_val is not None:
                    first_ts = ts_val
                    break
            subagents_redacted[mapped_jid] = {
                "records": c_res["published_records"],
                "terminal_verified": job_info["terminal_verified"],
                "first_ts": first_ts,
                "record_count": len(c_res["published_records"]),
            }

    if quarantined_reason is not None:
        # Must-Fix #14: Do NOT destroy any previously valid L1 cache on failed rebuild!
        return {
            "schema": L1_MANIFEST_SCHEMA_VERSION,
            "status": "quarantined",
            "quarantined_reason": quarantined_reason,
            "run_id": run_id,
            "lane": lane,
            "cache_key": cache_key,
            "cache_key_sha": cache_key_sha,
            "cache_hit": False,
            "rebuilt": False,
            "scanner_a_hits": total_scanner_a,
            "scanner_b_hits": total_scanner_b,
            "unknown_carrier_count": total_unknown,
            "raw_marker_hits": total_raw_markers,
            "bad_lines": total_bad_lines,
            "verified_subagents": {},
            "cached_files_sha256": {},
        }

    verified_subagents_meta: dict[str, dict[str, Any]] = {}
    cached_files_sha: dict[str, str] = {}
    manifest: dict[str, Any] = {
        "schema": L1_MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "passed",
        "run_id": run_id,
        "lane": lane,
        "cache_key": cache_key,
        "cache_key_sha": cache_key_sha,
        "cache_hit": False,
        "rebuilt": True,
        "parent_record_count": len(parent_redacted),
        "parent_source_kind": parent_plan_stats.get("source_kind", parent_plan.source_kind),
        "parent_session_index_present": bool(parent_plan_stats.get("session_index_present", parent_plan.session_index_present)),
        "parent_incomplete": bool(parent_plan_stats.get("incomplete", parent_plan.incomplete)),
        "parent_missing_generations": list(parent_plan_stats.get("missing_generations", parent_plan.missing_generations)),
        "parent_anomalies": list(parent_plan_stats.get("anomalies", parent_plan.anomalies)),
        "parent_total_lines": int(parent_plan_stats.get("total_lines", 0)),
        "parent_generations_count": len(parent_plan_stats.get("generations_seen") or []),
        "subagent_session_count": len(subagents_redacted),
        "scanner_a_hits": total_scanner_a,
        "scanner_b_hits": total_scanner_b,
        "unknown_carrier_count": total_unknown,
        "raw_marker_hits": total_raw_markers,
        "bad_lines": total_bad_lines,
        "verified_subagents": verified_subagents_meta,
        "cached_files_sha256": cached_files_sha,
    }

    if not dry_run:
        # Must-Fix #14: Atomic generation swap via sibling staging dir + scoped 0700/0600!
        ensure_private_dir(run_cache_dir.parent)
        staging_dir = run_cache_dir.parent / f".staging_l1_{run_id}_{os.getpid()}_{secrets.token_hex(4)}"
        ensure_private_dir(staging_dir, confined_root=run_cache_dir.parent)
        try:
            if parent_redacted:
                p_out = staging_dir / "parent_session.redacted.jsonl"
                atomic_write_jsonl(p_out, parent_redacted, mode=0o600, confined_root=staging_dir)
                cached_files_sha["parent_session.redacted.jsonl"] = sha256_file(p_out)
            if subagents_redacted:
                sub_out_dir = ensure_private_dir(staging_dir / "subagents", confined_root=staging_dir)
                for mapped_jid, info in sorted(subagents_redacted.items()):
                    rel = f"subagents/{mapped_jid}.redacted.jsonl"
                    c_out = sub_out_dir / f"{mapped_jid}.redacted.jsonl"
                    atomic_write_jsonl(c_out, info["records"], mode=0o600, confined_root=staging_dir)
                    c_sha = sha256_file(c_out)
                    cached_files_sha[rel] = c_sha
                    verified_subagents_meta[mapped_jid] = {
                        "rel_path": rel,
                        "sha256": c_sha,
                        "terminal_verified": bool(info["terminal_verified"]),
                        "first_ts": info["first_ts"],
                        "record_count": info["record_count"],
                    }
            atomic_write_json(staging_dir / "L1_MANIFEST.json", manifest, mode=0o600, confined_root=staging_dir)
            publish_directory_generation(staging_dir, run_cache_dir, confined_root=run_cache_dir.parent)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
    else:
        for mapped_jid, info in sorted(subagents_redacted.items()):
            verified_subagents_meta[mapped_jid] = {
                "rel_path": f"subagents/{mapped_jid}.redacted.jsonl",
                "sha256": None,
                "terminal_verified": bool(info["terminal_verified"]),
                "first_ts": info["first_ts"],
                "record_count": info["record_count"],
            }

    return manifest


def _infer_domain_id(run_id: str, judge_doc: dict[str, Any]) -> str:
    task = str(judge_doc.get("task") or "unknown")
    if task == "kaggle":
        comp = str((judge_doc.get("kaggle") or {}).get("competition") or run_id)
    elif task == "darvin":
        dcfg = extract_darvin_judge_config(judge_doc)
        comp = str(dcfg.get("slug") or dcfg.get("competition") or run_id)
    elif task == "rsi_research":
        comp = str((judge_doc.get("research") or {}).get("slug") or run_id)
    else:
        comp = run_id
    dom_hash = hashlib.sha256(f"{task}:{comp}".encode("utf-8")).hexdigest()[:12]
    return f"dom_{task}_{dom_hash}"


def _compute_connected_family_ids(
    run_ids: list[str],
    *,
    state_root: Path,
) -> dict[str, str]:
    """Must-Fix #10: Union-Find connected-component family grouping across task, `resumed_from` chains, & shared artifacts."""
    parent: dict[str, str] = {rid: rid for rid in run_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    key_owners: dict[str, str] = {}

    def register_key(key: str, rid: str) -> None:
        if key in key_owners:
            union(key_owners[key], rid)
        else:
            key_owners[key] = rid

    for rid in run_ids:
        sd = state_root / rid
        jdoc = read_json_object(sd / "JUDGE.json") if (sd / "JUDGE.json").is_file() else {}
        rdoc = read_json_object(sd / "RUN.json") if (sd / "RUN.json").is_file() else {}

        # 1) Task/competition domain
        register_key(f"domain:{_infer_domain_id(rid, jdoc)}", rid)

        # 2) Resumed-from chain root & all ancestor segments
        chain = resolve_resumed_from_chain(rid, state_root=state_root)
        for seg in chain:
            register_key(f"chain:{seg}", rid)

        # 3) T0 & all promoted eval artifact SHAs
        t0 = rdoc.get("t0") if isinstance(rdoc.get("t0"), dict) else {}
        t0_sha = (t0.get("identity") or {}).get("sha256") if isinstance(t0.get("identity"), dict) else None
        if isinstance(t0_sha, str) and t0_sha:
            register_key(f"art:{t0_sha}", rid)
        ev_dir = sd / "host/eval"
        if ev_dir.is_dir():
            for ef in sorted(ev_dir.glob("*.json")):
                try:
                    edoc = read_json_object(ef)
                    asha = (edoc.get("identity") or {}).get("sha256")
                    if isinstance(asha, str) and asha:
                        register_key(f"art:{asha}", rid)
                except Exception:
                    continue

    # Map each connected component to a stable deterministic family_id
    comp_members: dict[str, list[str]] = {}
    for rid in run_ids:
        comp_members.setdefault(find(rid), []).append(rid)

    family_by_run: dict[str, str] = {}
    for root_id, members in comp_members.items():
        # Include the domain key of the root so single-run families still have stable family IDs
        doms = sorted(
            {
                _infer_domain_id(m, read_json_object(state_root / m / "JUDGE.json"))
                for m in members
                if (state_root / m / "JUDGE.json").is_file()
            }
        )
        fam_hash = hashlib.sha256(canonical_json_bytes({"domains": doms, "members": sorted(members)})).hexdigest()[:12]
        fam_id = f"fam_{fam_hash}"
        for m in members:
            family_by_run[m] = fam_id
    return family_by_run


def _assign_group_split(family_id: str) -> str:
    bucket = int(hashlib.sha256(family_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket < 7:
        return "train"
    if bucket < 9:
        return "valid"
    return "test"


def _is_posterior_eval_return_record(rec: dict[str, Any]) -> bool:
    """Detect posterior evaluation/scoring return toolResults that MUST NOT leak into an SFT decision prefix."""
    msg = rec.get("message")
    if not isinstance(msg, dict):
        return False
    if msg.get("role") != "toolResult":
        return False
    tname = str(msg.get("toolName") or "").lower()
    if any(tok in tname for tok in ("eval", "score", "grade", "submit", "seal")):
        return True
    blob = json.dumps(msg, ensure_ascii=False)
    if '"dev_score"' in blob or "dev_score=" in blob or "FINAL_SELECTION_RECEIPT" in blob:
        return True
    return False


def _build_sft_sample_from_l1(
    run_id: str,
    *,
    lane: str,
    family_id: str,
    l1_run_dir: Path,
    l1_manifest: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Build a read-only SFT quality sample with strict child archive closure & pre-posterior decision cut (Must-Fix #10/#14)."""
    link_stats = {"total_starts_in_prefix": 0, "closed_verified_links": 0, "unclosed_or_uncached_links": 0}
    if "parent_session.redacted.jsonl" not in (l1_manifest.get("cached_files_sha256") or {}):
        return None, link_stats
    p_file = l1_run_dir / "parent_session.redacted.jsonl"
    if not p_file.is_file() or p_file.is_symlink():
        return None, link_stats
    parent_recs = [strict_json_loads(line) for line in p_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(parent_recs) < 2:
        return None, link_stats

    # Must-Fix #14: Read ONLY verified subagents explicitly registered in L1_MANIFEST.json (ZERO glob!)
    verified_subagents: dict[str, dict[str, Any]] = dict(l1_manifest.get("verified_subagents") or {})

    # Collect parent-session `subagent_done` job_ids
    parent_done_jobs: set[str] = set()
    for rec in parent_recs:
        if rec.get("type") == "custom_message" and rec.get("customType") == "subagent_done":
            det = rec.get("details")
            if isinstance(det, dict) and isinstance(det.get("job_id"), str):
                parent_done_jobs.add(det["job_id"])

    # Must-Fix #10: Cut decision prefix BEFORE the first posterior evaluation/scoring feedback after an assistant turn!
    seen_assistant = False
    posterior_start = len(parent_recs) - 1
    for idx, rec in enumerate(parent_recs):
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else None
        if msg is not None and msg.get("role") == "assistant":
            seen_assistant = True
        elif seen_assistant and _is_posterior_eval_return_record(rec):
            posterior_start = idx
            break
    if posterior_start < 1:
        return None, link_stats

    prefix_recs = parent_recs[:posterior_start]
    # Double-check prefix contains ZERO posterior eval returns
    if any(_is_posterior_eval_return_record(r) for r in prefix_recs):
        return None, link_stats

    anon_chain_hash = hashlib.sha256(f"{lane}:{run_id}".encode("utf-8")).hexdigest()[:12]
    parent_sess_ref = f"ev:l1/{lane}/chain_{anon_chain_hash}/parent"
    chain_ref = f"ev:l1/{lane}/chain_{anon_chain_hash}"

    start_calls: dict[str, tuple[int, float | None]] = {}
    tree_links: list[dict[str, Any]] = []
    role_mask: list[dict[str, Any]] = []

    for idx, rec in enumerate(prefix_recs):
        rtype = rec.get("type")
        rec_ts = _parse_epoch_ts(rec.get("timestamp") or rec.get("ts"))
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else None
        if rtype == "custom_message":
            role_mask.append({"index": idx, "role": "custom_message", "trainable": False})
            continue
        if msg is not None:
            role = str(msg.get("role") or "")
            if role in ("system", "user", "assistant", "toolResult"):
                role_mask.append({"index": idx, "role": role, "trainable": role == "assistant"})
            if role == "assistant" and isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "toolCall"
                        and item.get("name") == "subagent_start"
                        and isinstance(item.get("id"), str)
                    ):
                        start_calls[item["id"]] = (idx, rec_ts)
            elif role == "toolResult":
                tcid = msg.get("toolCallId")
                details = msg.get("details")
                if (
                    isinstance(tcid, str)
                    and tcid in start_calls
                    and isinstance(details, dict)
                    and isinstance(details.get("job_id"), str)
                ):
                    jid = details["job_id"]
                    trig_idx, trig_ts = start_calls[tcid]
                    link_stats["total_starts_in_prefix"] += 1
                    sub_meta = verified_subagents.get(jid)
                    # Must-Fix #10: Closed ONLY when verified archived child session exists AND terminal state corroborated!
                    if (
                        sub_meta is not None
                        and trig_idx < idx
                        and (sub_meta.get("terminal_verified") is True or jid in parent_done_jobs)
                    ):
                        child_ts = sub_meta.get("first_ts")
                        ts_ok = True
                        if trig_ts is not None and child_ts is not None and float(trig_ts) > float(child_ts):
                            ts_ok = False
                        if ts_ok:
                            link_obj: dict[str, Any] = {
                                "parent_session": parent_sess_ref,
                                "child_session_ref": f"ev:l1/{lane}/chain_{anon_chain_hash}/sub_{jid}",
                                "tool_call_id": tcid,
                                "job_id": jid,
                                "trigger_index": trig_idx,
                                "child_first_index": idx,
                                "child_closed": True,
                            }
                            if trig_ts is not None and child_ts is not None:
                                link_obj["trigger_ts"] = float(trig_ts)
                                link_obj["child_first_ts"] = float(child_ts)
                            tree_links.append(link_obj)
                            link_stats["closed_verified_links"] += 1
                        else:
                            link_stats["unclosed_or_uncached_links"] += 1
                    else:
                        link_stats["unclosed_or_uncached_links"] += 1

    if not any(rm["trainable"] for rm in role_mask):
        return None, link_stats

    spans: list[dict[str, Any]] = [{"session": parent_sess_ref, "from_idx": 0, "to_idx": posterior_start}]
    proof: list[str] = [f"ev:l1/{lane}/manifest_{l1_manifest['cache_key_sha'][:16]}"]
    for link in tree_links:
        proof.append(link["child_session_ref"])

    sample = {
        "schema_version": "v1",
        "asset": "sft_sample",
        "lane": lane,
        "sample_id": f"sft-{lane}-{anon_chain_hash}",
        "chain_ref": chain_ref,
        "family_id": family_id,
        "split": _assign_group_split(family_id),
        "spans": spans,
        "tree_links": tree_links,
        "role_mask": role_mask,
        "prefix_max_index": posterior_start - 1,
        "posterior_start_index": posterior_start,
        "prefix_contains_posterior_eval": False,
        "proof": list(dict.fromkeys(proof)),
    }
    if validate_sft_sample(sample):
        return None, link_stats
    return sample, link_stats


def _index_candidate_decision_events(
    parent_session_or_run_path: Path | None,
    *,
    expected_run_id: str | None = None,
) -> dict[str, int]:
    """Trace each candidate's `eval_id` back to its originating assistant decision event index across ALL generations & lines."""
    if parent_session_or_run_path is None:
        return {}
    target = Path(parent_session_or_run_path)
    eval_to_decision_idx: dict[str, int] = {}
    last_assistant_idx = 0

    if target.is_dir() and not target.is_symlink():
        for chunk_items, _bad in iter_parent_session_chunks(
            target,
            expected_run_id=expected_run_id,
            chunk_size=DEFAULT_CHUNK_SIZE,
            max_lines=None,
        ):
            for it in chunk_items:
                rec = it.record
                msg = rec.get("message") if isinstance(rec.get("message"), dict) else None
                if msg is not None and msg.get("role") == "assistant":
                    last_assistant_idx = it.global_record_index
                blob = json.dumps(rec, ensure_ascii=False)
                for eid in _EVAL_ID_RE.findall(blob):
                    if eid not in eval_to_decision_idx:
                        eval_to_decision_idx[eid] = last_assistant_idx
        return eval_to_decision_idx

    if not target.is_file() or target.is_symlink():
        return {}
    try:
        with target.open("rb") as fh:
            for idx, raw in enumerate(fh):
                if not raw.strip():
                    continue
                try:
                    rec = strict_json_loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(rec, dict):
                    continue
                msg = rec.get("message") if isinstance(rec.get("message"), dict) else None
                if msg is not None and msg.get("role") == "assistant":
                    last_assistant_idx = idx
                blob = raw.decode("utf-8", errors="ignore")
                for eid in _EVAL_ID_RE.findall(blob):
                    if eid not in eval_to_decision_idx:
                        eval_to_decision_idx[eid] = last_assistant_idx
    except OSError:
        return {}
    return eval_to_decision_idx


def _eval_pair_canonical_key(pair: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """Stable canonical identity key `(run_id, ruler_id, chosen_eval_id, rejected_eval_id)` across legacy & new pair_ids."""
    if not isinstance(pair, dict):
        return None
    ch = pair.get("chosen") if isinstance(pair.get("chosen"), dict) else {}
    rj = pair.get("rejected") if isinstance(pair.get("rejected"), dict) else {}
    rid = str(ch.get("run_id") or rj.get("run_id") or "").strip()
    ruler_id = str(pair.get("ruler_id") or "").strip()
    ch_id = str(ch.get("eval_id") or "").strip()
    rj_id = str(rj.get("eval_id") or "").strip()
    if not (rid and ruler_id and ch_id and rj_id):
        return None
    return (rid, ruler_id, ch_id, rj_id)


def _resolve_latest_u_local_dir(run_id: str, u_local_root: Path | None) -> Path | None:
    """Resolve the newest valid U-Local snapshot dir for `run_id`, preferring isolated `_reprojections` when newer/equal."""
    if u_local_root is None:
        return None
    root = Path(u_local_root)
    base_dir = root / run_id
    base_t0p = base_dir / "T0_PROMOTION.json"
    base_exists = base_t0p.is_file() and not base_t0p.is_symlink()

    reproj_root = root / "_reprojections" / run_id
    reproj_dir: Path | None = None
    if reproj_root.is_dir() and not reproj_root.is_symlink():
        latest_ptr = reproj_root / "LATEST.json"
        if latest_ptr.is_file() and not latest_ptr.is_symlink():
            try:
                ptr_doc = read_json_object(latest_ptr)
                rev = ptr_doc.get("reprojection_rev")
                if isinstance(rev, str) and rev.strip():
                    validate_single_segment(rev.strip(), "reprojection_rev")
                    cand = reproj_root / rev.strip()
                    cand_t0p = cand / "T0_PROMOTION.json"
                    if cand_t0p.is_file() and not cand_t0p.is_symlink():
                        reproj_dir = cand
            except Exception:
                reproj_dir = None
        if reproj_dir is None:
            # Fallback: scan rev_* dirs if LATEST.json absent
            best_mtime = -1.0
            for child in sorted(reproj_root.iterdir(), key=lambda p: p.name):
                if not child.is_dir() or child.is_symlink() or not child.name.startswith("rev_"):
                    continue
                cand_t0p = child / "T0_PROMOTION.json"
                if cand_t0p.is_file() and not cand_t0p.is_symlink():
                    try:
                        mt = cand_t0p.stat().st_mtime
                    except OSError:
                        continue
                    if mt >= best_mtime:
                        best_mtime = mt
                        reproj_dir = child

    if reproj_dir is None:
        return base_dir if base_exists else None
    if not base_exists:
        return reproj_dir

    # Prefer isolated re-projection whenever its T0_PROMOTION is newer or equal (computed_at_utc or mtime)
    try:
        reproj_t0p = reproj_dir / "T0_PROMOTION.json"
        base_doc = read_json_object(base_t0p)
        reproj_doc = read_json_object(reproj_t0p)
        base_ts = _parse_epoch_ts(base_doc.get("computed_at_utc"))
        reproj_ts = _parse_epoch_ts(reproj_doc.get("computed_at_utc"))
        if base_ts is not None and reproj_ts is not None:
            return reproj_dir if reproj_ts >= base_ts else base_dir
        return reproj_dir if reproj_t0p.stat().st_mtime >= base_t0p.stat().st_mtime else base_dir
    except Exception:
        return reproj_dir


def _load_t0_promotion(run_id: str, u_local_root: Path | None) -> dict[str, Any] | None:
    """Read regular non-symlink `T0_PROMOTION.json` for `run_id` from the latest U-Local snapshot (incl. isolated re-projections)."""
    eff_dir = _resolve_latest_u_local_dir(run_id, u_local_root)
    if eff_dir is None:
        return None
    t0p = eff_dir / "T0_PROMOTION.json"
    if not t0p.is_file() or t0p.is_symlink():
        return None
    try:
        doc = read_json_object(t0p)
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _read_positive_float_field(mapping: dict[str, Any] | None, keys: tuple[str, ...]) -> float:
    if not isinstance(mapping, dict):
        return 0.0
    best = 0.0
    for k in keys:
        val = mapping.get(k)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = abs(float(val))
            if fv > best:
                best = fv
        elif isinstance(val, str):
            try:
                fv = abs(float(val))
                if fv > best:
                    best = fv
            except ValueError:
                pass
    return best


def _extract_noise_floor_and_zero_noise_flag(
    judge_doc: dict[str, Any] | None,
    t0_promo: dict[str, Any] | None,
    *,
    min_effect: float,
    eps: float,
) -> tuple[float, bool]:
    """Compute effective noise floor and explicit exact-zero-noise official declaration."""
    noise_keys = ("effective_noise_floor", "empirical_noise_floor", "noise_band", "external_noise_band")
    task_cfg: dict[str, Any] | None = None
    if isinstance(judge_doc, dict):
        task = str(judge_doc.get("task") or "")
        if task == "kaggle" and isinstance(judge_doc.get("kaggle"), dict):
            task_cfg = judge_doc["kaggle"]
        elif task == "darvin":
            task_cfg = extract_darvin_judge_config(judge_doc)
        elif task == "rsi_research" and isinstance(judge_doc.get("research"), dict):
            task_cfg = judge_doc["research"]

    promo_floor = _read_positive_float_field(t0_promo, (*noise_keys, "effective_threshold", "min_effect", "epsilon_dev"))
    judge_floor = _read_positive_float_field(judge_doc, noise_keys)
    task_floor = _read_positive_float_field(task_cfg, noise_keys)
    effective_noise_floor = max(abs(float(min_effect)), abs(float(eps)), promo_floor, judge_floor, task_floor)

    exact_zero_noise = bool(
        (isinstance(t0_promo, dict) and t0_promo.get("exact_zero_noise_official") is True)
        or (isinstance(judge_doc, dict) and judge_doc.get("exact_zero_noise_official") is True)
        or (isinstance(task_cfg, dict) and task_cfg.get("exact_zero_noise_official") is True)
    )
    return effective_noise_floor, exact_zero_noise


def _evaluate_l2_pair_run_eligibility(
    run_id: str,
    *,
    t0_promo: dict[str, Any] | None,
    judge_doc: dict[str, Any] | None,
    min_effect: float,
    eps: float,
) -> tuple[bool, list[str], float, bool]:
    """Fail-closed L2 eval_pair admission check (Item #193 Step 1)."""
    reasons: list[str] = []
    effective_noise_floor, exact_zero_noise = _extract_noise_floor_and_zero_noise_flag(
        judge_doc,
        t0_promo,
        min_effect=min_effect,
        eps=eps,
    )

    if isinstance(judge_doc, dict) and (
        judge_doc.get("stale_ruler_invalidated") is True or judge_doc.get("ruler_status") == "stale_ruler_invalidated"
    ):
        reasons.append("stale_ruler_invalidated")

    if t0_promo is None:
        reasons.append("missing_t0_promotion")
    else:
        promo_rid = t0_promo.get("run_id")
        if isinstance(promo_rid, str) and promo_rid and promo_rid != run_id:
            reasons.append("t0_promotion_run_id_mismatch")
        if (
            t0_promo.get("stale_ruler_invalidated") is True
            or t0_promo.get("ruler_status") == "stale_ruler_invalidated"
        ):
            reasons.append("stale_ruler_invalidated")
        promo_cand = t0_promo.get("promoted_candidate")
        if t0_promo.get("local_vs_lb_divergence") is True or (
            isinstance(promo_cand, dict) and promo_cand.get("local_vs_lb_divergence") is True
        ):
            reasons.append("local_vs_lb_divergence")
        action = str(t0_promo.get("action") or "").strip()
        if action != "promote":
            reasons.append(f"promotion_action_{action or 'missing'}")

    if effective_noise_floor <= 0.0:
        reasons.append("zero_or_missing_noise_floor")
    elif effective_noise_floor <= PSEUDO_NOISE_THRESHOLD_FLOOR and not exact_zero_noise:
        reasons.append("pseudo_threshold_1e6_uncalibrated")

    dedup_reasons = list(dict.fromkeys(reasons))
    return (len(dedup_reasons) == 0), dedup_reasons, effective_noise_floor, exact_zero_noise


def _resolve_frozen_epsilon_dev(
    run_id: str,
    *,
    u_local_root: Path | None,
    explicit_epsilon_dev: float | None,
) -> float:
    """Read frozen `T0_PROMOTION.epsilon_dev` if available (Must-Fix #11)."""
    if explicit_epsilon_dev is not None:
        return abs(float(explicit_epsilon_dev))
    doc = _load_t0_promotion(run_id, u_local_root)
    if doc is not None:
        val = doc.get("epsilon_dev")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return abs(float(val))
        if isinstance(val, str):
            try:
                return abs(float(val))
            except ValueError:
                pass
    return 0.0


def _build_eval_pairs_for_run(
    run_id: str,
    *,
    lane: str,
    domain_id: str,
    state_root: Path,
    u_local_root: Path | None = None,
    epsilon_dev: float | None = None,
) -> dict[str, Any]:
    """Fail-closed L2 eval_pair builder: requires promoted/calibrated T0_PROMOTION, effective noise floor > 1e-6 (unless exact zero-noise), verified disk bytes, and traced fork prefix."""
    state_dir = state_root / run_id
    host_dir = state_dir / "host"
    run_doc = read_json_object(state_dir / "RUN.json")
    judge_doc = read_json_object(state_dir / "JUDGE.json")
    run_path = Path(run_doc["run_path"])
    direction, _metric, min_effect = _extract_direction_and_metric(judge_doc, run_doc)
    eps = _resolve_frozen_epsilon_dev(run_id, u_local_root=u_local_root, explicit_epsilon_dev=epsilon_dev)
    t0_promo = _load_t0_promotion(run_id, u_local_root)

    eligible, skip_reasons, threshold, _exact_zero_noise = _evaluate_l2_pair_run_eligibility(
        run_id,
        t0_promo=t0_promo,
        judge_doc=judge_doc,
        min_effect=min_effect,
        eps=eps,
    )
    if not eligible:
        return {
            "process_rm_pairs": [],
            "selector_regression_pairs": [],
            "skipped_zero_threshold": "zero_or_missing_noise_floor" in skip_reasons,
            "skip_reasons": skip_reasons,
            "skip_reason": ";".join(skip_reasons),
            "disk_verification_failures": 0,
            "untraced_fork_prefix_count": 0,
        }

    t0_info = run_doc.get("t0") if isinstance(run_doc.get("t0"), dict) else {}
    t0_id = str(t0_info.get("id") or f"t0-{run_id}")

    ruler_rep = backtrack_run_eval_rulers(run_id, state_root=state_root)
    rows = ruler_rep["rows"]
    run_hash = hashlib.sha256(f"{lane}:{run_id}".encode("utf-8")).hexdigest()[:12]

    # Must-Fix #11: Verify real disk artifact bytes for every candidate!
    disk_verified_map: dict[str, bool] = {}
    disk_failures = 0
    for r in rows:
        eid = str(r["eval_id"])
        ident = r.get("identity")
        if isinstance(ident, dict):
            ver = verify_promoted_identity_on_disk(host_dir, eid, ident)
            ok_disk = bool(ver.get("verified"))
        else:
            ok_disk = False
        disk_verified_map[eid] = ok_disk
        if not ok_disk and r.get("join_allowed"):
            disk_failures += 1

    # Trace candidate decision events across ALL generations & lines in parent session for real fork `prefix_ref`
    eval_decision_idx = _index_candidate_decision_events(run_path, expected_run_id=run_id)

    process_rm_pairs: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    selector_reg_pairs: list[dict[str, Any]] = []
    untraced_fork_count = 0

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            ok, _reason = can_join_eval_rows(a, b, require_allow_l2=True, require_primary_rsi=(lane == "research_dev"))
            if not ok:
                continue
            ea, eb = str(a["eval_id"]), str(b["eval_id"])
            if not (disk_verified_map.get(ea) and disk_verified_map.get(eb)):
                continue

            sa, sb = float(a["dev_score"]), float(b["dev_score"])
            diff = (sa - sb) * direction
            if diff >= threshold:
                chosen, rejected, gain = a, b, diff
            elif -diff >= threshold:
                chosen, rejected, gain = b, a, -diff
            else:
                continue

            ch_id = str(chosen["eval_id"])
            rj_id = str(rejected["eval_id"])
            sel_entry = {
                "run_id": run_id,
                "lane": lane,
                "domain_id": domain_id,
                "direction": direction,
                "threshold_used": threshold,
                "score_delta": round(gain, 10),
                "chosen_eval_id": ch_id,
                "chosen_dev_score": float(chosen["dev_score"]),
                "rejected_eval_id": rj_id,
                "rejected_dev_score": float(rejected["dev_score"]),
            }
            selector_reg_pairs.append(sel_entry)

            # Real traced fork prefix required for Process RM `eval_pair`!
            idx_ch = eval_decision_idx.get(ch_id)
            idx_rj = eval_decision_idx.get(rj_id)
            if idx_ch is None or idx_rj is None:
                untraced_fork_count += 1
                continue

            fork_idx = min(idx_ch, idx_rj)
            stable_pid = compute_stable_eval_pair_id(run_id, str(chosen["ruler_id"]), ch_id, rj_id)
            if stable_pid in seen_pair_ids:
                continue

            pair = {
                "schema_version": "v1",
                "asset": "eval_pair",
                "lane": lane,
                "kind": "eval",
                "pair_id": stable_pid,
                "eligibility_status": "active",
                "domain_id": domain_id,
                "prefix_ref": f"ev:l1/{lane}/r_{run_hash}/event_{fork_idx}",
                "t0_id": t0_id,
                "ruler_id": str(chosen["ruler_id"]),
                "direction": direction,
                "threshold_used": threshold,
                "score_delta": round(gain, 10),
                "chosen": {
                    "eval_id": ch_id,
                    "run_id": str(chosen["run_id"]),
                    "artifact_sha": str(chosen["artifact_sha"]),
                    "disk_bytes_verified": True,
                    "dev_score": float(chosen["dev_score"]),
                    "state": "scored",
                    "delivery_passed": True,
                    "allow_seat_pair": True,
                },
                "rejected": {
                    "eval_id": rj_id,
                    "run_id": str(rejected["run_id"]),
                    "artifact_sha": str(rejected["artifact_sha"]),
                    "disk_bytes_verified": True,
                    "dev_score": float(rejected["dev_score"]),
                    "state": "scored",
                    "delivery_passed": True,
                    "allow_seat_pair": True,
                },
                "proof": [
                    f"ev:eval/{ch_id}",
                    f"ev:eval/{rj_id}",
                ],
            }
            if not validate_eval_pair(pair):
                seen_pair_ids.add(stable_pid)
                process_rm_pairs.append(pair)

    return {
        "process_rm_pairs": process_rm_pairs,
        "selector_regression_pairs": selector_reg_pairs,
        "skipped_zero_threshold": False,
        "skip_reasons": [],
        "skip_reason": None,
        "disk_verification_failures": disk_failures,
        "untraced_fork_prefix_count": untraced_fork_count,
    }


def quarantine_eval_pairs(
    eval_pairs_path: Path,
    *,
    u_local_root: Path | None = None,
    state_root: Path | None = None,
    run_ids: Iterable[str] | None = None,
    invalidated_ruler_ids: Iterable[str] = (),
    output_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently & non-destructively mark ineligible eval_pairs as quarantined or stale_ruler_invalidated.

    Original rows and eval/LB facts are never deleted; downstream L2/RM readers skip any row whose
    `eligibility_status != "active"`.
    """
    src_path = Path(eval_pairs_path)
    if not src_path.is_file() or src_path.is_symlink():
        raise FileNotFoundError(f"eval_pairs.jsonl not found or is symlink: {src_path}")

    eff_u_local_root = Path(u_local_root) if u_local_root is not None else None
    if eff_u_local_root is None:
        # Infer standard `<stage_b>/l2/<lane>/eval_pairs.jsonl` -> `<stage_b>/u_local`
        candidate_u = src_path.parent.parent.parent / "u_local"
        if candidate_u.is_dir() and not candidate_u.is_symlink():
            eff_u_local_root = candidate_u

    target_run_ids = {str(r).strip() for r in run_ids if str(r).strip()} if run_ids is not None else None
    invalid_rulers = {str(r).strip() for r in invalidated_ruler_ids if str(r).strip()}

    raw_lines = [ln for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    updated_rows: list[dict[str, Any]] = []
    t0_cache: dict[str, dict[str, Any] | None] = {}
    judge_cache: dict[str, dict[str, Any] | None] = {}

    newly_quarantined = 0
    already_quarantined = 0
    active_count = 0
    quarantined_by_reason: dict[str, int] = {}
    quarantined_pair_ids: list[str] = []

    for raw in raw_lines:
        row = strict_json_loads(raw)
        if not isinstance(row, dict):
            raise ValueError("eval_pairs.jsonl contains non-object JSON line")

        ch = row.get("chosen") if isinstance(row.get("chosen"), dict) else {}
        rj = row.get("rejected") if isinstance(row.get("rejected"), dict) else {}
        rid = str(ch.get("run_id") or rj.get("run_id") or "").strip()
        ruler_id = str(row.get("ruler_id") or "").strip()

        if not row.get("pair_id") and rid and ruler_id and ch.get("eval_id") and rj.get("eval_id"):
            row["pair_id"] = compute_stable_eval_pair_id(rid, ruler_id, str(ch["eval_id"]), str(rj["eval_id"]))

        if target_run_ids is not None and rid not in target_run_ids:
            if is_eval_pair_active(row):
                active_count += 1
            else:
                already_quarantined += 1
            updated_rows.append(row)
            continue

        if rid not in t0_cache:
            t0_cache[rid] = _load_t0_promotion(rid, eff_u_local_root) if rid else None
        t0_promo = t0_cache[rid]

        if rid not in judge_cache:
            jdoc: dict[str, Any] | None = None
            if state_root is not None and rid:
                jp = Path(state_root) / rid / "JUDGE.json"
                if jp.is_file() and not jp.is_symlink():
                    try:
                        jdoc = read_json_object(jp)
                    except Exception:
                        jdoc = None
            judge_cache[rid] = jdoc
        judge_doc = judge_cache[rid]

        pair_thresh = float(row.get("threshold_used") or 0.0)
        pair_delta = abs(float(row.get("score_delta") or 0.0))
        _elig, reasons, eff_floor, exact_zero_noise = _evaluate_l2_pair_run_eligibility(
            rid,
            t0_promo=t0_promo,
            judge_doc=judge_doc,
            min_effect=pair_thresh,
            eps=0.0,
        )
        if (
            (ruler_id and ruler_id in invalid_rulers)
            or row.get("eligibility_status") == "stale_ruler_invalidated"
            or row.get("stale_ruler_invalidated") is True
        ) and "stale_ruler_invalidated" not in reasons:
            reasons.insert(0, "stale_ruler_invalidated")
        if max(pair_thresh, eff_floor) <= PSEUDO_NOISE_THRESHOLD_FLOOR and not exact_zero_noise:
            if "pseudo_threshold_1e6_uncalibrated" not in reasons:
                reasons.append("pseudo_threshold_1e6_uncalibrated")
        if eff_floor > 0.0 and pair_delta + 1e-12 < eff_floor:
            if "below_effective_noise_floor" not in reasons:
                reasons.append("below_effective_noise_floor")

        if reasons:
            target_status = "stale_ruler_invalidated" if "stale_ruler_invalidated" in reasons else "quarantined"
            target_reason = ";".join(reasons)
            prev_status = row.get("eligibility_status")
            prev_reason = row.get("quarantine_reason")
            already_marked_same = (
                prev_status == target_status
                and prev_reason == target_reason
                and (target_status != "stale_ruler_invalidated" or row.get("stale_ruler_invalidated") is True)
            )
            row["eligibility_status"] = target_status
            row["quarantine_reason"] = target_reason
            if target_status == "stale_ruler_invalidated":
                row["ruler_status"] = "stale_ruler_invalidated"
                row["stale_ruler_invalidated"] = True
            if already_marked_same:
                already_quarantined += 1
            else:
                newly_quarantined += 1
            for rsn in reasons:
                quarantined_by_reason[rsn] = quarantined_by_reason.get(rsn, 0) + 1
            quarantined_pair_ids.append(str(row.get("pair_id") or ""))
        else:
            if not is_eval_pair_active(row):
                already_quarantined += 1
            else:
                active_count += 1

        updated_rows.append(row)

    dst_path = Path(output_path) if output_path is not None else src_path
    written = False
    if not dry_run and (dst_path != src_path or newly_quarantined > 0):
        ensure_private_dir(dst_path.parent)
        atomic_write_jsonl(dst_path, updated_rows, mode=0o600, confined_root=dst_path.parent)
        written = True

    return {
        "schema": "stage-b-quarantine-pairs-v1",
        "source_path": str(src_path),
        "output_path": str(dst_path),
        "dry_run": dry_run,
        "written": written,
        "total_rows": len(updated_rows),
        "active_pairs": active_count,
        "newly_quarantined": newly_quarantined,
        "already_quarantined": already_quarantined,
        "quarantined_by_reason": quarantined_by_reason,
        "quarantined_pair_ids": quarantined_pair_ids,
    }


def _extract_observation_lessons_for_run(
    run_id: str,
    *,
    lane: str,
    domain_id: str,
    state_root: Path,
    receipt: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract deterministic observation-level lessons strictly using `CONDITION_KEY_ENUM` & same-lane `ev_ref`."""
    ruler_rep = backtrack_run_eval_rulers(run_id, state_root=state_root)
    run_hash = hashlib.sha256(f"{lane}:{run_id}".encode("utf-8")).hexdigest()[:12]
    lessons: list[dict[str, Any]] = []

    def add_lesson(tag: str, conds: list[str], effect: str, note: str, suffix: str) -> None:
        lid = f"obs-{lane}-{hashlib.sha256(f'{run_id}:{tag}:{suffix}'.encode()).hexdigest()[:12]}"
        item = {
            "schema_version": "v1",
            "asset": "observation_lesson",
            "lane": lane,
            "level": "observation",
            "lesson_id": lid,
            "domain_id": domain_id,
            "mechanism_tag": tag,
            "condition_keys": sorted(set(conds)),
            "effect_sign": effect,
            "ev_ref": f"ev:obs/{lane}/r_{run_hash}/{suffix}",
            "sanitized_single_domain_note": note[:300],
        }
        if not validate_observation_lesson(item, stage_b_observation_only=True):
            lessons.append(item)

    summary = ruler_rep["summary"]
    task = ruler_rep["task"]
    task_key = f"task_{task}"

    if summary["scored_eligible_count"] > 0:
        add_lesson(
            "delivery_contract_preflight",
            [task_key, "delivery_ready_verified", "semantic_ruler_bound"],
            "positive",
            "Verified scored candidates passed host delivery contract under frozen semantic ruler.",
            "delivery_ok",
        )

    if summary["invalid_legacy_fields_count"] > 0:
        add_lesson(
            "artifact_hash_binding",
            [task_key, "legacy_hex_field_pollution_detected"],
            "negative",
            "Eval metadata contained legacy single-hex ruler fields; semantic ruler fallback prevented misjoin.",
            "legacy_ruler",
        )

    if task == "kaggle" and (receipt.get("trajectory_receipt") or {}).get("divergences"):
        add_lesson(
            "cache_invalidation",
            ["task_kaggle", "trajectory_receipt_diverged_from_seal"],
            "negative",
            "Trajectory selection receipt diverged from protected host SEAL; authoritative host seal required.",
            "traj_div",
        )

    if task == "rsi_research" and receipt.get("status") == "verified_matched":
        add_lesson(
            "validation_split_alignment",
            ["task_rsi_research", "official_grade_matched_seal"],
            "positive",
            "Offline blind official grade matched promoted seal artifact hash cleanly.",
            "grade_match",
        )

    return lessons


def run_selector_offline_regression(selector_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Offline selector regression checking frozen-direction dev ranking consistency & MDE sensitivity."""
    total = len(selector_pairs)
    correct = 0
    gt_005 = 0
    gt_010 = 0
    for p in selector_pairs:
        direction = int(p["direction"])
        ch = float(p["chosen_dev_score"])
        rj = float(p["rejected_dev_score"])
        gain = (ch - rj) * direction
        if gain > 0:
            correct += 1
        if gain > 0.005:
            gt_005 += 1
        if gain > 0.01:
            gt_010 += 1
    return {
        "schema": "stage-b-selector-regression-v2",
        "total_selector_pairs": total,
        "selector_ranking_agreement_count": correct,
        "selector_ranking_agreement_rate": (correct / total) if total else None,
        "sensitivity_delta_gt_0_005": gt_005,
        "sensitivity_delta_gt_0_01": gt_010,
    }


def build_stage_b_pipeline(
    run_ids: list[str],
    *,
    lane: str,
    output_root: Path,
    state_root: Path = DEFAULT_STATE_ROOT,
    l0_subagents_root: Path | None = None,
    u_local_root: Path | None = None,
    rule0_config_path: Path | None = None,
    rule0_config: Rule0LaneConfig | None = None,
    allow_empty_rule0_for_tests: bool = False,
    research_arm_gate: ResearchArmGate | None = None,
    research_mounted_paths: Iterable[Path] = (),
    allow_fixture_preregistration: bool = False,
    lane_salt: str = "stage-b-pipeline-salt-v1",
    redactor_version: str = REDACTOR_VERSION,
    epsilon_dev: float | None = None,
    dual_rater_audit: DualRaterAudit | None = None,
    max_subagent_jobs: int = 64,
    max_lines_per_session: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run end-to-end hardened Stage B L1 cache + L2 frozen views with full G2/G4/G6 & atomic publish gates."""
    validate_lane(lane)
    state_root = Path(state_root)
    output_root = Path(output_root)

    if not run_ids:
        raise ValueError("build_stage_b_pipeline requires at least one run_id")

    # Must-Fix #9: Output root MUST NOT overlap state_root or opposite lane's lake root!
    opposite_lake = DEFAULT_RESEARCH_LAKE_ROOT if lane == "live" else DEFAULT_LIVE_LAKE_ROOT
    if paths_overlap(output_root, state_root):
        raise ValueError("output_root must not overlap state_root")
    if paths_overlap(output_root, opposite_lake):
        raise ValueError(f"Cross-lane output_root overlaps opposite lane lake root: {opposite_lake}")

    # Must-Fix #13: Mandatory lane-bound Rule 0 config wired into BOTH L1 & L2!
    if rule0_config is not None:
        if rule0_config.lane != lane:
            raise ValueError(f"Cross-lane Rule0LaneConfig blocked: {rule0_config.lane!r} != {lane!r}")
        r0_cfg = rule0_config
    elif rule0_config_path is not None:
        r0_cfg = load_rule0_config(rule0_config_path, expected_lane=lane)
    elif allow_empty_rule0_for_tests:
        r0_cfg = Rule0LaneConfig(lane=lane)
    else:
        raise ValueError("Rule 0 per-lane private config is mandatory (no silent empty default bypass)")

    firewall = Rule0Firewall(r0_cfg)
    shared_deny_list = r0_cfg.to_lane_deny_list()

    l1_root = output_root / "l1"
    l2_root = output_root / "l2" / lane
    eff_u_local_root = Path(u_local_root) if u_local_root is not None else (output_root / "u_local")

    # Pre-validate every run_id BEFORE reading or building anything (lane, sealed exit, G6 Research arm gate!)
    validated_runs: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    g6_gate_results: dict[str, dict[str, Any]] = {}
    blocked_l2_runs: list[dict[str, Any]] = []

    for rid in run_ids:
        validate_single_segment(rid, "run_id")
        state_dir = state_root / rid
        judge_doc = read_json_object(state_dir / "JUDGE.json")
        run_doc = read_json_object(state_dir / "RUN.json")
        inferred = infer_lane(rid, judge_doc, run_doc)
        if inferred != lane:
            raise ValueError(f"Cross-lane run {rid} ({inferred}) rejected in {lane} pipeline")
        if paths_overlap(output_root, Path(run_doc["run_path"])):
            raise ValueError(f"output_root must not overlap source run_path for {rid}")

        # Must-Fix #8: Sealed exit gate BEFORE reading trajectories!
        sealed_ok, sealed_err = verify_run_sealed_exit(state_dir, run_doc, judge_doc)
        if not sealed_ok:
            raise ValueError(f"Unsealed run rejected ({rid}): {sealed_err}")

        # Must-Fix #2: G6 Research arm gate on build-stage-b BEFORE reading any trajectory/eval!
        if lane == "research_dev" or judge_doc.get("task") == "rsi_research":
            g6 = validate_research_arm_gate(
                research_arm_gate,
                output_dir=output_root,
                mounted_paths=research_mounted_paths,
                state_dir=state_dir,
                judge_doc=judge_doc,
                run_doc=run_doc,
                allow_fixture_override=allow_fixture_preregistration,
            )
            g6_gate_results[rid] = g6
            if not g6["ok"]:
                raise PermissionError(f"G6 research gate blocked build-stage-b for {rid}: {g6['blocked_reason']}")

        receipt = inspect_run_receipts(rid, state_root=state_root)
        validated_runs.append((rid, judge_doc, run_doc, receipt))

    # Must-Fix #10: Connected-component family grouping across task, resumed_from chains, and shared artifacts!
    family_by_run = _compute_connected_family_ids([r[0] for r in validated_runs], state_root=state_root)

    l1_results: list[dict[str, Any]] = []
    sft_samples: list[dict[str, Any]] = []
    sft_total_starts = 0
    sft_closed_links = 0
    sft_unclosed_or_uncached = 0
    all_process_rm_pairs: list[dict[str, Any]] = []
    all_selector_pairs: list[dict[str, Any]] = []
    zero_threshold_runs: list[str] = []
    skipped_eval_pair_reasons: dict[str, int] = {}
    skipped_eval_pair_runs: list[dict[str, Any]] = []
    total_disk_ver_failures = 0
    total_untraced_fork_pairs = 0
    raw_single_lessons: list[dict[str, Any]] = []

    for rid, judge_doc, _run_doc, receipt in validated_runs:
        domain_id = _infer_domain_id(rid, judge_doc)
        family_id = family_by_run[rid]

        # Must-Fix #3: Enforce `allow_l2` across ALL L2 surfaces (SFT, eval_pair, observation_lesson)!
        allow_l2 = bool(receipt.get("allow_l2", True))
        if not allow_l2:
            blocked_l2_runs.append(
                {
                    "run_id": rid,
                    "reason": f"receipt_denied_allow_l2:{receipt.get('status')}",
                    "allow_examiner_diagnostic": bool(receipt.get("allow_examiner_diagnostic", False)),
                }
            )
            continue

        l1_res = build_or_load_l1_cache(
            rid,
            lane=lane,
            l1_root=l1_root,
            state_root=state_root,
            l0_subagents_root=l0_subagents_root,
            lane_salt=lane_salt,
            redactor_version=redactor_version,
            deny_list=shared_deny_list,
            max_lines_per_session=max_lines_per_session,
            max_subagent_jobs=max_subagent_jobs,
            dry_run=dry_run,
        )
        l1_results.append(l1_res)

        if not dry_run and l1_res["status"] == "passed":
            sft, lstats = _build_sft_sample_from_l1(
                rid,
                lane=lane,
                family_id=family_id,
                l1_run_dir=l1_root / lane / rid,
                l1_manifest=l1_res,
            )
            sft_total_starts += lstats["total_starts_in_prefix"]
            sft_closed_links += lstats["closed_verified_links"]
            sft_unclosed_or_uncached += lstats["unclosed_or_uncached_links"]
            if sft is not None:
                sft_samples.append(sft)

        pair_res = _build_eval_pairs_for_run(
            rid,
            lane=lane,
            domain_id=domain_id,
            state_root=state_root,
            u_local_root=eff_u_local_root,
            epsilon_dev=epsilon_dev,
        )
        if pair_res["skipped_zero_threshold"]:
            zero_threshold_runs.append(rid)
        if pair_res.get("skip_reasons"):
            for rsn in pair_res["skip_reasons"]:
                skipped_eval_pair_reasons[rsn] = skipped_eval_pair_reasons.get(rsn, 0) + 1
            skipped_eval_pair_runs.append(
                {
                    "run_id": rid,
                    "reason": pair_res.get("skip_reason"),
                    "reasons": list(pair_res["skip_reasons"]),
                }
            )
        total_disk_ver_failures += int(pair_res["disk_verification_failures"])
        total_untraced_fork_pairs += int(pair_res["untraced_fork_prefix_count"])
        all_process_rm_pairs.extend(pair_res["process_rm_pairs"])
        all_selector_pairs.extend(pair_res["selector_regression_pairs"])

        run_lessons = _extract_observation_lessons_for_run(
            rid,
            lane=lane,
            domain_id=domain_id,
            state_root=state_root,
            receipt=receipt,
        )
        raw_single_lessons.extend(run_lessons)

    sft_validation = validate_sft_dataset_splits(sft_samples)
    if not sft_validation["ok"]:
        raise RuntimeError(f"SFT quality validation failed: {sft_validation}")

    selector_reg = run_selector_offline_regression(all_selector_pairs)

    # Item #193 P1 #1: Preserve existing quarantined / stale_ruler_invalidated rows from prior `eval_pairs.jsonl`
    # without deleting them OR resurrecting any matching pair as `active`, and transition previously active pairs
    # belonging to newly rejected runs to quarantined/stale_ruler_invalidated!
    skipped_reasons_by_run: dict[str, list[str]] = {
        str(item["run_id"]): list(item.get("reasons") or [])
        for item in skipped_eval_pair_runs
        if isinstance(item.get("run_id"), str)
    }
    preserved_quarantined_pairs: list[dict[str, Any]] = []
    quarantined_pair_ids: set[str] = set()
    quarantined_canonical_keys: set[tuple[str, str, str, str]] = set()
    existing_eval_pairs_path = l2_root / "eval_pairs.jsonl"
    if existing_eval_pairs_path.is_file() and not existing_eval_pairs_path.is_symlink():
        try:
            for raw_ln in existing_eval_pairs_path.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                old_row = strict_json_loads(raw_ln)
                if not isinstance(old_row, dict):
                    continue
                ckey = _eval_pair_canonical_key(old_row)
                old_pid = str(old_row.get("pair_id") or "").strip()
                old_rid = ckey[0] if ckey is not None else ""
                if not is_eval_pair_active(old_row):
                    if (ckey and ckey in quarantined_canonical_keys) or (old_pid and old_pid in quarantined_pair_ids):
                        continue
                    preserved_quarantined_pairs.append(old_row)
                    if old_pid:
                        quarantined_pair_ids.add(old_pid)
                    if ckey is not None:
                        quarantined_canonical_keys.add(ckey)
                elif old_rid and old_rid in skipped_reasons_by_run:
                    reasons = skipped_reasons_by_run[old_rid]
                    if (ckey and ckey in quarantined_canonical_keys) or (old_pid and old_pid in quarantined_pair_ids):
                        continue
                    revoked = dict(old_row)
                    target_status = "stale_ruler_invalidated" if "stale_ruler_invalidated" in reasons else "quarantined"
                    revoked["eligibility_status"] = target_status
                    revoked["quarantine_reason"] = ";".join(reasons)
                    if target_status == "stale_ruler_invalidated":
                        revoked["ruler_status"] = "stale_ruler_invalidated"
                        revoked["stale_ruler_invalidated"] = True
                    preserved_quarantined_pairs.append(revoked)
                    if old_pid:
                        quarantined_pair_ids.add(old_pid)
                    if ckey is not None:
                        quarantined_canonical_keys.add(ckey)
        except Exception:
            pass

    active_new_pairs: list[dict[str, Any]] = []
    seen_active_keys: set[tuple[str, str, str, str]] = set()
    seen_active_pids: set[str] = set()
    resurrected_blocked_count = 0
    for pair in all_process_rm_pairs:
        ckey = _eval_pair_canonical_key(pair)
        pid = str(pair.get("pair_id") or "").strip()
        if (pid and pid in quarantined_pair_ids) or (ckey is not None and ckey in quarantined_canonical_keys):
            resurrected_blocked_count += 1
            continue
        if (pid and pid in seen_active_pids) or (ckey is not None and ckey in seen_active_keys):
            continue
        if pid:
            seen_active_pids.add(pid)
        if ckey is not None:
            seen_active_keys.add(ckey)
        active_new_pairs.append(pair)

    merged_eval_pairs = [*preserved_quarantined_pairs, *active_new_pairs]
    rm_freeze = evaluate_rm_freeze_status(merged_eval_pairs, dual_rater_audit=dual_rater_audit)

    # Rule 0 single-card + session-cumulative cross-field/cross-card filter
    single_lessons_passed: list[dict[str, Any]] = []
    cross_lessons_passed: list[dict[str, Any]] = []
    rule0_blocked_single = 0
    rule0_blocked_cross = 0

    for les in raw_single_lessons:
        chk_s = firewall.check_card(les, lane=lane)
        if chk_s["status"] == "passed":
            single_lessons_passed.append(les)
            cross_card = project_lesson_to_cross_problem_view(les)
            chk_c = firewall.check_card(cross_card, lane=lane)
            if chk_c["status"] == "passed":
                cross_lessons_passed.append(cross_card)
            else:
                rule0_blocked_cross += 1
        else:
            rule0_blocked_single += 1

    cumulative_cross_check = firewall.check_cumulative_session(cross_lessons_passed, lane=lane)
    if cumulative_cross_check["status"] != "passed":
        rule0_blocked_cross += len(cross_lessons_passed)
        cross_lessons_passed = []

    validated_count = sum(1 for x in single_lessons_passed if x.get("level") == "validated")
    cross_free_text_fields = sum(
        1
        for x in cross_lessons_passed
        if "sanitized_single_domain_note" in x or "domain_id" in x or "finding" in x
    )

    sft_manifest = {
        "schema": "stage-b-sft-manifest-v2",
        "lane": lane,
        "sample_count": len(sft_samples),
        "total_starts_in_prefix": sft_total_starts,
        "closed_verified_tree_links": sft_closed_links,
        "unclosed_or_uncached_tree_links": sft_unclosed_or_uncached,
        "family_components": family_by_run,
        "validation": sft_validation,
    }

    lessons_manifest = {
        "schema": "stage-b-lessons-manifest-v2",
        "lane": lane,
        "rule0_config_sha256": r0_cfg.config_sha256(),
        "single_domain_observation_count": len(single_lessons_passed),
        "cross_problem_recall_count": len(cross_lessons_passed),
        "validated_count": validated_count,
        "cross_problem_free_text_fields": cross_free_text_fields,
        "rule0_blocked_single": rule0_blocked_single,
        "rule0_blocked_cross": rule0_blocked_cross,
        "cumulative_cross_check_status": cumulative_cross_check["status"],
    }

    summary = {
        "schema": L2_STAGE_B_MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": lane,
        "dry_run": dry_run,
        "run_ids": list(run_ids),
        "g6_gate_results": g6_gate_results if g6_gate_results else None,
        "blocked_l2_runs": blocked_l2_runs,
        "l1_summary": {
            "runs_processed": len(l1_results),
            "runs_passed": sum(1 for x in l1_results if x["status"] == "passed"),
            "runs_quarantined": sum(1 for x in l1_results if x["status"] != "passed"),
            "cache_hits": sum(1 for x in l1_results if x.get("cache_hit")),
            "total_scanner_a_hits": sum(int(x.get("scanner_a_hits", 0)) for x in l1_results),
            "total_scanner_b_hits": sum(int(x.get("scanner_b_hits", 0)) for x in l1_results),
            "total_raw_marker_hits": sum(int(x.get("raw_marker_hits", 0)) for x in l1_results),
        },
        "sft_manifest": sft_manifest,
        "eval_pair_audit": {
            "process_rm_eval_pairs": len(active_new_pairs),
            "preserved_quarantined_pairs": len(preserved_quarantined_pairs),
            "resurrected_quarantined_blocked": resurrected_blocked_count,
            "selector_regression_pairs": len(all_selector_pairs),
            "zero_threshold_diagnostic_runs": zero_threshold_runs,
            "skipped_runs_by_reason": skipped_eval_pair_reasons,
            "skipped_runs": skipped_eval_pair_runs,
            "disk_verification_failures": total_disk_ver_failures,
            "untraced_fork_prefix_pairs": total_untraced_fork_pairs,
        },
        "selector_regression": selector_reg,
        "rm_freeze_status": rm_freeze,
        "lessons_manifest": lessons_manifest,
    }

    if not dry_run:
        # Must-Fix #9/#14: Atomic staging generation swap for L2 (scoped 0700/0600, zero in-place overwrite!)
        ensure_private_dir(l2_root.parent)
        l2_staging = l2_root.parent / f".staging_l2_{lane}_{os.getpid()}_{secrets.token_hex(4)}"
        ensure_private_dir(l2_staging, confined_root=l2_root.parent)
        try:
            atomic_write_jsonl(l2_staging / "sft_samples.jsonl", sft_samples, mode=0o600, confined_root=l2_staging)
            atomic_write_json(l2_staging / "SFT_MANIFEST.json", sft_manifest, mode=0o600, confined_root=l2_staging)
            atomic_write_jsonl(l2_staging / "eval_pairs.jsonl", merged_eval_pairs, mode=0o600, confined_root=l2_staging)
            atomic_write_json(l2_staging / "SELECTOR_REGRESSION.json", selector_reg, mode=0o600, confined_root=l2_staging)
            atomic_write_json(l2_staging / "RM_FREEZE_STATUS.json", rm_freeze, mode=0o600, confined_root=l2_staging)
            atomic_write_jsonl(
                l2_staging / "observation_lessons_single_domain.jsonl",
                single_lessons_passed,
                mode=0o600,
                confined_root=l2_staging,
            )
            atomic_write_jsonl(
                l2_staging / "observation_lessons_cross_problem.jsonl",
                cross_lessons_passed,
                mode=0o600,
                confined_root=l2_staging,
            )
            atomic_write_json(l2_staging / "LESSONS_MANIFEST.json", lessons_manifest, mode=0o600, confined_root=l2_staging)
            atomic_write_json(l2_staging / "STAGE_B_SUMMARY.json", summary, mode=0o600, confined_root=l2_staging)
            publish_directory_generation(l2_staging, l2_root, confined_root=l2_root.parent)
        finally:
            if l2_staging.exists():
                shutil.rmtree(l2_staging, ignore_errors=True)

    return summary
