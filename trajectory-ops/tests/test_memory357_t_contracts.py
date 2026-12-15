"""Comprehensive #357 T contract tests: pure merge, multi-gen >5000 lines, post-run assets/revocation, housekeeper."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import sys
from typing import Any

from trajectory_ops.agent_tree import load_prior_tree
from trajectory_ops.auto_housekeeper import resolve_run_explicit_memory_policy, run_housekeeper_tick
from trajectory_ops.cli import main as cli_main
from trajectory_ops.common import sha256_file
from trajectory_ops.memory_merge import (
    merge_memory_from_paths,
    merge_memory_sources,
    verify_merged_memory_bundle,
)
from trajectory_ops.post_run_ledger import (
    list_selectable_reusable_assets,
    read_publish_state,
    record_attempt_post_run_receipt,
    revoke_post_run_publication,
)
from trajectory_ops.redactor import ChainRedactionContext, redact_batch
from trajectory_ops.session_reader import (
    inspect_parent_session,
    iter_parent_session_chunks,
)
from trajectory_ops.u_local import run_u_local

from tests._helpers import u_local_payload_dir as _u_payload, write_json
from tests.test_g1_sidecar import FakeWorkerTransport
from tests.test_u_local_g5_g6 import _build_synthetic_kaggle_run


def _write_json(path: Path, obj: Any) -> None:
    write_json(path, obj, ensure_ascii=False)


def _pure_stdlib_verify_merged_memory(
    tree_path: Path,
    profile_sources: list[dict[str, Any]],
    trees: dict[str, tuple[Path, str]],
    *,
    task: str,
) -> dict[str, Any]:
    """Independent zero-T-dependency stdlib verifier implementing T/CONTRACT.md §2 & K/CONTRACT.md d86e6a21."""
    assert not tree_path.is_symlink() and tree_path.is_file()
    manifest_path = tree_path.parent / "MEMORY_MERGE_MANIFEST.json"
    assert not manifest_path.is_symlink() and manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "memory-merge-manifest-v1"
    assert manifest["lane"] == "live"
    assert manifest["task"] in (None, task)
    assert manifest["mode"] in ("single_source", "merged_single_file", "merged_chunked")

    payload = {k: v for k, v in manifest.items() if k != "manifest_digest_sha256"}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert manifest["manifest_digest_sha256"] == digest

    raw_tree = tree_path.read_bytes()
    assert tree_path.name == manifest["tree_file"]
    assert hashlib.sha256(raw_tree).hexdigest() == manifest["tree_sha256"]
    assert len(raw_tree) == manifest["tree_bytes"] <= manifest["max_tree_bytes"]

    vols_out: dict[str, Path] = {}
    for v in manifest["volumes"]:
        rel = v["path"]
        assert not rel.startswith("/") and ".." not in Path(rel).parts
        vp = tree_path.parent / rel
        assert not vp.is_symlink() and vp.is_file()
        assert vp.resolve().is_relative_to(tree_path.parent.resolve())
        vraw = vp.read_bytes()
        assert hashlib.sha256(vraw).hexdigest() == v["sha256"] and len(vraw) == v["bytes"]
        vols_out[rel] = vp.resolve()

    assert [s["source_id"] for s in manifest["sources"]] == [s["source_id"] for s in profile_sources]
    by_id = {s["source_id"]: s for s in manifest["sources"]}
    for sid, (orig_path, expected_ruler) in trees.items():
        row = by_id[sid]
        assert row["status"] in ("ok", "contract")
        assert row["semantic_ruler_id"] == expected_ruler
        assert hashlib.sha256(orig_path.read_bytes()).hexdigest() == row["tree_sha256"]
        ps = orig_path.parent / "PUBLISH_STATE.json"
        if ps.is_file():
            pdoc = json.loads(ps.read_text(encoding="utf-8"))
            assert not pdoc.get("tree_revoked") and not pdoc.get("revoked")

    return {
        "conflict_count": int(manifest["dedup_summary"]["conflict_count"]),
        "volumes": vols_out,
    }


def _make_fake_u_local(
    root: Path,
    run_id: str,
    *,
    ruler_id: str,
    tree_md: str | None,
    brief_md: str | None = "# Brief\n- verified\n",
    task: str = "kaggle",
    lane: str = "live",
    publish_authorized: bool = True,
    materials: dict[str, str] | None = None,
) -> Path:
    udir = root / run_id / "u-local"
    udir.mkdir(parents=True, exist_ok=True)
    _write_json(
        udir / "U_REPORT.json",
        {
            "schema": "stage-b-u-local-v1",
            "status": "ok",
            "run_id": run_id,
            "lane": lane,
            "task": task,
            "semantic_ruler_id": ruler_id,
        },
    )
    _write_json(
        udir / "T0_PROMOTION.json",
        {
            "schema": "stage-b-t0-promotion-v1",
            "run_id": run_id,
            "lane": lane,
            "task": task,
            "action": "keep_t0",
            "semantic_ruler_id": ruler_id,
        },
    )
    _write_json(
        udir / "PUBLISH_META.json",
        {
            "schema": "u-local-publish-meta-v1",
            "run_id": run_id,
            "publish_authorized": publish_authorized,
        },
    )
    if tree_md is not None:
        (udir / "TREE_NEXT.md").write_text(tree_md, encoding="utf-8")
    if brief_md is not None:
        (udir / "DEV_BRIEF_NEXT.md").write_text(brief_md, encoding="utf-8")
    if materials:
        mdir = udir / "readonly_notes_bundle"
        mdir.mkdir(parents=True, exist_ok=True)
        for rel, content in materials.items():
            fp = mdir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
    return udir


def test_mixed_sources_two_trees_plus_non_tree_dedup_conflict_and_stdlib_verify(tmp_path: Path) -> None:
    """K/T alignment: full memory.sources order (2 trees + non-tree), same-ID conflict, dedup provenance, materials, stdlib verify."""
    ruler = "ruler-v1-" + ("a" * 64)
    u_a = _make_fake_u_local(
        tmp_path / "runs",
        "gen2-q-3557",
        ruler_id=ruler,
        tree_md=(
            "# TREE A\n\n"
            "## 本轮宿主机结算\n"
            "- 轮次 `gen2-q-3557`，标尺 `qmetric`。\n"
            "- **晋升宿主机核验候选**（`promote`）。\n\n"
            "- `exp-shared` 固定边界：双方向均需相位归零。\n"
            "- `exp-conflict` 结论版本 A：宽度 35 导致额外 10.5 门开销。\n"
            "- 无ID共同发现：bank-0 标签压缩节省 3 门。\n"
            "- 无ID仅A发现：盐 777 存在固定基线偏差。\n"
        ),
        materials={"notes.md": "same-content\n", "diff.patch": "version-A\n"},
    )
    u_b_nontree = _make_fake_u_local(
        tmp_path / "runs",
        "gen2-q-handoff351",
        ruler_id=ruler,
        tree_md=None,
        brief_md="# Handoff 351 Brief\n",
        materials={"notes.md": "same-content\n", "kit.txt": "extra-material\n"},
    )
    u_c = _make_fake_u_local(
        tmp_path / "runs",
        "gen2-q-f67c",
        ruler_id=ruler,
        tree_md=(
            "# TREE C\n\n"
            "## 本轮宿主机结算\n"
            "- 轮次 `gen2-q-f67c`，标尺 `qmetric`。\n"
            "- **保留原 T0**（`pending_calibration`）。\n\n"
            "- `exp-shared` 固定边界：双方向均需相位归零。\n"
            "- `exp-conflict` 结论版本 C：新调度使宽度 35 净节省 4 门。\n"
            "- 无ID共同发现：bank-0 标签压缩节省 3 门。\n"
            "- 无ID仅C发现：DQI 窗口 126 依赖 252 个 CCZ。\n"
        ),
        materials={"diff.patch": "version-C\n"},
    )

    profile_sources = [
        {"source_id": "src-3557", "run_id": "gen2-q-3557", "parts": ["tree", "brief", "materials"], "u_local_dir": str(u_a)},
        {"source_id": "src-handoff351", "run_id": "gen2-q-handoff351", "parts": ["brief", "materials"], "u_local_dir": str(u_b_nontree)},
        {"source_id": "src-f67c", "run_id": "gen2-q-f67c", "parts": ["tree", "materials"], "u_local_dir": str(u_c)},
    ]

    merged_out_dir = tmp_path / "merged"
    res = merge_memory_from_paths(
        profile_sources,
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
        allowed_source_roots=[tmp_path / "runs"],
        output_dir=merged_out_dir,
    )
    assert res["status"] == "ok"
    assert res["mode"] == "merged_single_file"
    assert res["single_source_reuse"] is False

    # Full sequence preserved INCLUDING non-tree middle source!
    msources = res["manifest"]["sources"]
    assert [s["source_id"] for s in msources] == ["src-3557", "src-handoff351", "src-f67c"]
    assert msources[0]["status"] == "ok"
    assert msources[1]["status"] == "non_tree_source"
    assert msources[1]["tree_path"] is None and msources[1]["tree_sha256"] is None
    assert msources[2]["status"] == "ok"

    # Settlements segregated per source, exact-ID dedup & conflict preserved side-by-side, zero Host path leak
    tree_md = (merged_out_dir / "TREE.md").read_text(encoding="utf-8")
    assert "## 宿主机结算（来源: `src-3557`）" in tree_md
    assert "## 宿主机结算（来源: `src-f67c`）" in tree_md
    assert "### [冲突: `exp-conflict`]" in tree_md
    assert "结论版本 A" in tree_md and "结论版本 C" in tree_md
    assert "（来源: `src-3557, src-f67c`）" in tree_md
    assert res["dedup_summary"]["conflict_count"] == 1
    assert res["dedup_summary"]["dedup_merged_count"] == 2  # exp-shared + 无ID共同发现
    assert str(tmp_path) not in tree_md  # Zero Host private path leak!

    # Materials merged: notes.md deduped with 2 sources; diff.patch flagged as conflict with both variants
    mats_by_rel = {m["rel_path"]: m for m in res["materials_merged"]}
    assert mats_by_rel["notes.md"]["conflict"] is False
    assert mats_by_rel["notes.md"]["source_ids"] == ["src-3557", "src-handoff351"]
    assert mats_by_rel["diff.patch"]["conflict"] is True
    assert len(mats_by_rel["diff.patch"]["variants"]) == 2

    # Both T verifier and zero-T-dependency stdlib verifier pass!
    trees_map = {
        "src-3557": (u_a / "TREE_NEXT.md", ruler),
        "src-f67c": (u_c / "TREE_NEXT.md", ruler),
    }
    t_ver = verify_merged_memory_bundle(
        merged_out_dir / "TREE.md",
        expected_sources=profile_sources,
        expected_trees=trees_map,
        expected_ruler_id=ruler,
        expected_task="kaggle",
        allowed_roots=[merged_out_dir],
    )
    assert t_ver["ok"] is True
    assert t_ver["conflict_count"] == 1

    stdlib_ver = _pure_stdlib_verify_merged_memory(
        merged_out_dir / "TREE.md",
        profile_sources,
        trees_map,
        task="kaggle",
    )
    assert stdlib_ver["conflict_count"] == 1
    assert stdlib_ver["volumes"] == {}

    # Counterexample: source tree drift after merge is caught!
    (u_c / "TREE_NEXT.md").write_text("# Tampered after merge\n", encoding="utf-8")
    drift_ver = verify_merged_memory_bundle(
        merged_out_dir / "TREE.md",
        expected_sources=profile_sources,
        expected_trees=trees_map,
        expected_ruler_id=ruler,
        expected_task="kaggle",
    )
    assert drift_ver["ok"] is False
    assert any("source_tree_drift:src-f67c" in e for e in drift_ver["errors"])


def test_chunked_volumes_relative_links_and_tamper_rejection(tmp_path: Path) -> None:
    """Oversized merge splits into relative volumes/vol_NNN.md matching /inputs/gen2/volumes/ and verifies cleanly."""
    ruler = "ruler-v1-" + ("b" * 64)
    entries_a = "\n".join(f"- `id-a-{i:02d}` 实验记录 A-{i:02d}：" + ("细节数据" * 20) for i in range(12))
    entries_b = "\n".join(f"- `id-b-{i:02d}` 实验记录 B-{i:02d}：" + ("补充观测" * 20) for i in range(12))
    entries_b += "\n- `id-a-00` 冲突版本 B：覆盖原观测结果。\n"

    u_a = _make_fake_u_local(tmp_path / "runs", "run-a", ruler_id=ruler, tree_md=f"# A\n\n{entries_a}\n")
    u_b = _make_fake_u_local(tmp_path / "runs", "run-b", ruler_id=ruler, tree_md=f"# B\n\n{entries_b}\n")
    sources = [
        {"source_id": "run-a", "run_id": "run-a", "parts": ["tree"], "u_local_dir": str(u_a)},
        {"source_id": "run-b", "run_id": "run-b", "parts": ["tree"], "u_local_dir": str(u_b)},
    ]

    out_dir = tmp_path / "chunked"
    res = merge_memory_from_paths(
        sources,
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
        max_tree_bytes=1600,
        max_volume_bytes=2000,
        output_dir=out_dir,
    )
    assert res["status"] == "ok"
    assert res["mode"] == "merged_chunked"
    tree_bytes = (out_dir / "TREE.md").read_bytes()
    assert len(tree_bytes) <= 1600
    tree_txt = tree_bytes.decode("utf-8")
    assert "volumes/vol_001.md" in tree_txt
    assert str(tmp_path) not in tree_txt
    assert len(res["volumes"]) >= 2

    # All entries from both A and B + conflict preserved verbatim across volumes
    all_vol_text = "\n".join((out_dir / v["path"]).read_text(encoding="utf-8") for v in res["volumes"])
    assert "id-a-00" in all_vol_text and "冲突版本 B" in all_vol_text
    assert "id-b-11" in all_vol_text

    # Pure-stdlib verifier returns relative volume map matching K/D `/inputs/gen2/volumes/` copy layout
    trees_map = {"run-a": (u_a / "TREE_NEXT.md", ruler), "run-b": (u_b / "TREE_NEXT.md", ruler)}
    sver = _pure_stdlib_verify_merged_memory(out_dir / "TREE.md", sources, trees_map, task="kaggle")
    assert sver["conflict_count"] == 1
    assert "volumes/vol_001.md" in sver["volumes"]
    assert sver["volumes"]["volumes/vol_001.md"].is_file()

    # Tampering a volume breaks verification
    first_vol = out_dir / "volumes/vol_001.md"
    first_vol.write_text(first_vol.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    bad_ver = verify_merged_memory_bundle(out_dir / "TREE.md", expected_sources=sources, expected_ruler_id=ruler)
    assert bad_ver["ok"] is False
    assert any("volume_sha_or_size_mismatch:volumes/vol_001.md" in e for e in bad_ver["errors"])


def test_ruler_mismatch_empty_no_backfill_missing_feedback_and_research_block(tmp_path: Path) -> None:
    """Negative & boundary tests: ruler mismatch, missing ruler, empty=no backfill, ffaa missing feedback, research/traffic blocked."""
    ruler_1 = "ruler-v1-" + ("1" * 64)
    ruler_2 = "ruler-v1-" + ("2" * 64)
    u_ok = _make_fake_u_local(tmp_path / "runs", "run-3557", ruler_id=ruler_1, tree_md="# 3557\n- `c1` ok\n")
    u_bad_ruler = _make_fake_u_local(tmp_path / "runs", "run-other-ruler", ruler_id=ruler_2, tree_md="# Other\n- `c2` diff\n")

    # 1. Empty sources -> status="empty", NEVER backfills u_ok!
    empty_res = merge_memory_from_paths([], expected_lane="live", expected_task="kaggle", expected_ruler_id=ruler_1)
    assert empty_res["status"] == "empty"
    assert empty_res["mode"] == "empty"
    assert empty_res["auto_backfill_forbidden"] is True
    assert empty_res["reuse_source_tree_path"] is None

    # 2. Ruler mismatch blocked
    mm = merge_memory_from_paths(
        [
            {"source_id": "3557", "parts": ["tree"], "u_local_dir": str(u_ok)},
            {"source_id": "other", "parts": ["tree"], "u_local_dir": str(u_bad_ruler)},
        ],
        expected_lane="live",
        expected_ruler_id=ruler_1,
    )
    assert mm["status"] == "blocked"
    assert mm["blocked_reason"] == "ruler_mismatch"

    # 3. Missing ruler when expected_ruler_id required -> blocked (no silent match)
    standalone = tmp_path / "runs" / "no_ruler_tree.md"
    standalone.write_text("# No ruler\n- fact\n", encoding="utf-8")
    mr = merge_memory_from_paths(
        [{"source_id": "standalone", "parts": ["tree"], "tree_path": str(standalone)}],
        expected_lane="live",
        expected_ruler_id=ruler_1,
    )
    assert mr["status"] == "blocked"
    assert mr["blocked_reason"] == "ruler_missing"

    # 4. 3557 (has tree) + ffaa (no u-local) -> single_source_reuse for 3557 + factual missing feedback for ffaa
    mixed_missing = merge_memory_from_paths(
        [
            {"source_id": "3557", "parts": ["tree", "brief"], "u_local_dir": str(u_ok)},
            {"source_id": "ffaa", "parts": ["tree", "brief", "materials"], "u_local_dir": str(tmp_path / "runs/run-ffaa/u-local")},
        ],
        expected_lane="live",
        expected_ruler_id=ruler_1,
        output_dir=tmp_path / "reused_out",
    )
    assert mixed_missing["status"] == "ok"
    assert mixed_missing["single_source_reuse"] is True
    assert mixed_missing["materialized"]["reused_source"] is True
    assert Path(mixed_missing["materialized"]["tree_path"]).resolve() == (u_ok / "TREE_NEXT.md").resolve()
    assert [s["source_id"] for s in mixed_missing["manifest"]["sources"]] == ["3557", "ffaa"]
    assert any(m["source_id"] == "ffaa" and m["part"] == "tree" and m["reason"] == "missing_u_local" for m in mixed_missing["missing_items"])

    # 5. Pure research & traffic rejected
    assert merge_memory_sources([], expected_lane="research_dev")["blocked_reason"] == "unsupported_lane"
    assert merge_memory_sources([], expected_lane="live", expected_task="rsi_research")["blocked_reason"] == "unsupported_task"
    assert merge_memory_sources([], expected_lane="live", expected_task="traffic")["blocked_reason"] == "unsupported_task"


def test_multi_gen_over_5000_lines_traceability_no_double_read_and_missing_gen(tmp_path: Path) -> None:
    """Multi-gen >5000 lines: gen 0 failure & gen 2 winner past line 5500 both traceable; no double-read; missing gen flagged."""
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    traj_dir = run_path / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)

    # Build 3 generations totaling 6,020 lines (> 5,000!)
    lines: list[str] = []
    # Gen 0: lines 1..10 (contains t0_eid + failure signal + numeric reset_context_tokens)
    lines.append(json.dumps({"type": "session", "id": "sid-gen0", "timestamp": "2026-12-14T00:00:01Z"}))
    lines.append(json.dumps({
        "id": "ev-g0-1",
        "message": {"role": "assistant", "content": f"Testing baseline {t0_eid} with context"},
        "context": {"reset_context_tokens": 120000},
    }))
    lines.append(json.dumps({
        "id": "ev-g0-2",
        "isError": True,
        "message": {"role": "toolResult", "content": f"OOM failure during feature run for {t0_eid}"},
    }))
    for k in range(7):
        lines.append(json.dumps({"id": f"ev-g0-pad-{k}", "message": {"role": "assistant", "content": f"gen0 step {k}"}}))
    g0_count = len(lines)

    # Gen 1: lines 11..5810 (5,800 filler lines pushing Gen 2 far past 5,000!)
    g1_start = len(lines) + 1
    lines.append(json.dumps({"type": "session", "id": "sid-gen1", "timestamp": "2026-12-14T01:00:01Z"}))
    for k in range(5799):
        lines.append(json.dumps({"id": f"ev-g1-{k}", "message": {"role": "assistant", "content": f"gen1 iter {k}"}}))
    g1_count = 5800

    # Gen 2: lines 5811..5820 (contains best_eid & completed outcome well past line 5,000!)
    g2_start = len(lines) + 1
    lines.append(json.dumps({"type": "session", "id": "sid-gen2", "timestamp": "2026-12-14T02:00:01Z"}))
    lines.append(json.dumps({
        "id": "ev-g2-win",
        "message": {"role": "assistant", "content": f"Verified improved candidate {best_eid} passed delivery"},
    }))
    for k in range(8):
        lines.append(json.dumps({"id": f"ev-g2-pad-{k}", "message": {"role": "assistant", "content": f"gen2 step {k}"}}))
    g2_count = 10

    (traj_dir / "pi-session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(
        traj_dir / "session-index.json",
        {
            "run_id": run_id,
            "generations": [
                {"generation": 0, "session_id": "sid-gen0", "start_line": 1, "line_count": g0_count, "missing": False},
                {"generation": 1, "session_id": "sid-gen1", "start_line": g1_start, "line_count": g1_count, "missing": False},
                {"generation": 2, "session_id": "sid-gen2", "start_line": g2_start, "line_count": g2_count, "missing": False},
            ],
        },
    )

    # Plant decoy unarchived session in work/.pi/sessions/ to prove ZERO double-reading!
    decoy_dir = run_path / "work/.pi/sessions"
    decoy_dir.mkdir(parents=True, exist_ok=True)
    (decoy_dir / "decoy.jsonl").write_text(
        json.dumps({"id": "decoy-never-read", "message": {"role": "assistant", "content": "DECOY_SENTINEL"}}) + "\n",
        encoding="utf-8",
    )

    plan = inspect_parent_session(run_path, expected_run_id=run_id)
    assert plan.source_kind == "archived_indexed"
    assert plan.incomplete is False
    assert len(plan.files) == 1 and plan.files[0].name == "pi-session.jsonl"

    # 1. Chunked session reader ingests ALL 5,820 records across 3 generations with zero double-read!
    all_items = []
    for chunk_items, bad_count in iter_parent_session_chunks(run_path, expected_run_id=run_id):
        assert bad_count == 0
        all_items.extend(chunk_items)
    assert len(all_items) == len(lines)
    t0_line = next(it.global_line_no for it in all_items if t0_eid in json.dumps(it.record))
    best_line = next(it.global_line_no for it in all_items if best_eid in json.dumps(it.record))
    assert t0_line < 10
    assert best_line > 5800
    assert not any("DECOY_SENTINEL" in json.dumps(it.record) for it in all_items)

    # 2. G2 redaction preserves numeric reset_context_tokens on gen 0 records!
    ctx = ChainRedactionContext(lane="live", lane_salt="multi-gen-salt-01", chain_root=run_id)
    red = redact_batch([all_items[1].record], context=ctx)
    assert red["status"] == "passed"
    assert red["published_records"][0]["context"]["reset_context_tokens"] == 120000

    # 3. U-Local writes GENERATION_LEDGER.json covering gen 0 failure & gen 2 winner, with zero raw conversation dump
    u_out = tmp_path / "u_out"
    urep = run_u_local(run_id, output_dir=u_out, state_root=state_root, expected_lane="live")
    assert urep["status"] == "ok"
    assert urep["generation_coverage"]["generation_count"] == 3
    assert urep["generation_coverage"]["total_lines_read"] == len(lines)
    assert urep["generation_coverage"]["incomplete"] is False
    u_out_p = _u_payload(u_out)
    ledger = json.loads((u_out_p / "GENERATION_LEDGER.json").read_text(encoding="utf-8"))
    assert ledger["contains_raw_conversation"] is False
    assert len(ledger["generations"]) == 3
    assert any(r["eval_id"] == t0_eid for r in ledger["generations"][0]["authoritative_eval_refs"])
    assert len(ledger["generations"][0]["redacted_failures"]) >= 1
    assert any(r["eval_id"] == best_eid for r in ledger["generations"][2]["authoritative_eval_refs"])
    assert len(ledger["generations"][2]["redacted_outcomes"]) >= 1
    brief = (u_out_p / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert "## 多代轨迹覆盖摘要" in brief
    assert "sid-gen0" in brief and "sid-gen2" in brief

    # 4. Missing generation in session-index.json MUST mark incomplete=True (never silent skip!)
    _write_json(
        traj_dir / "session-index.json",
        {
            "run_id": run_id,
            "generations": [
                {"generation": 0, "session_id": "sid-gen0", "start_line": 1, "line_count": g0_count, "missing": False},
                {"generation": 1, "session_id": "sid-gen1-lost", "start_line": 0, "line_count": 0, "missing": True},
                {"generation": 2, "session_id": "sid-gen2", "start_line": g2_start, "line_count": g2_count, "missing": False},
            ],
        },
    )
    u_out_inc = tmp_path / "u_out_inc"
    urep_inc = run_u_local(run_id, output_dir=u_out_inc, state_root=state_root, expected_lane="live")
    assert urep_inc["status"] == "ok"
    assert urep_inc["generation_coverage"]["incomplete"] is True
    assert urep_inc["generation_coverage"]["missing_generations"] == [1]
    assert "parent_session_generations_incomplete" in (_u_payload(u_out_inc) / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")


def test_post_run_save_assets_unverified_guard_revocation_and_no_overwrite_on_failure(tmp_path: Path, monkeypatch) -> None:
    """Tests save_assets=False, unverified promotion guard, revocation traceability, and preserving old verified tree on failure."""
    state_root, run_id, t0_eid, best_eid = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    run_json_sha_before = sha256_file(state_root / run_id / "RUN.json")
    seal_json_sha_before = sha256_file(state_root / run_id / "host/SEAL.json")

    # 1. save_assets=False leaves selectable assets empty without deleting original evidence
    out_no_assets = tmp_path / "u_no_assets"
    rep_no = run_u_local(
        run_id,
        output_dir=out_no_assets,
        state_root=state_root,
        expected_lane="live",
        save_assets=False,
        attempt_id="att-001",
    )
    assert rep_no["status"] == "ok"
    assert rep_no["save_assets_enabled"] is False
    assert rep_no["selectable_for_next_run"] is False
    am_no = json.loads((_u_payload(out_no_assets) / "REUSABLE_ASSETS_MANIFEST.json").read_text(encoding="utf-8"))
    assert am_no["manifest_role"] == "candidate_index_only"
    assert am_no["save_assets_enabled"] is False
    assert am_no["selectable_for_next_run"] is False
    assert am_no["assets"] == []
    assert am_no["unselected_candidate_count"] >= 1
    assert list_selectable_reusable_assets(out_no_assets)["selectable"] is False
    # Original host promoted evidence intact!
    assert (state_root / run_id / "host/promoted" / best_eid / "sub.csv").is_file()

    # 2. save_assets=True on promoted run marks ONLY promoted candidate as is_promoted_t0=True
    out_yes = tmp_path / "u_yes_assets"
    rep_yes = run_u_local(
        run_id,
        output_dir=out_yes,
        state_root=state_root,
        expected_lane="live",
        save_assets=True,
        attempt_id="att-002",
    )
    assert rep_yes["status"] == "ok"
    sel = list_selectable_reusable_assets(out_yes, expected_ruler_id=rep_yes["semantic_ruler_id"])
    assert sel["selectable"] is True
    by_cid = {a["candidate_id"]: a for a in sel["assets"]}
    assert by_cid[best_eid]["is_promoted_t0"] is True
    assert by_cid[best_eid]["promotion_verified"] is True
    assert by_cid[t0_eid]["is_promoted_t0"] is False
    assert by_cid[t0_eid]["selection_role"] == "verified_candidate_only"

    # 3. Per-attempt receipt + revocation traceability (tree & assets revoked; frozen RUN/SEAL untouched!)
    rec_path = record_attempt_post_run_receipt(
        tmp_path / "meta",
        run_id=run_id,
        attempt_id="att-002",
        auto_u_local={"requested": True, "status": "ok"},
        tree_writeback={"requested": True, "status": "staged"},
        save_assets={"requested": True, "status": "saved"},
        notify={"requested": True, "status": "sent"},
        executor="board_hook",
    )
    assert rec_path.is_file()
    rev_res = revoke_post_run_publication(out_yes, target="all", reason="operator_unlist_test", attempt_id="att-002")
    assert rev_res["ok"] is True
    assert read_publish_state(out_yes)["tree_revoked"] is True
    assert read_publish_state(out_yes)["assets_revoked"] is True
    assert (out_yes / "REVOCATION_LEDGER.jsonl").is_file()
    # Frozen run files and original evidence untouched
    assert sha256_file(state_root / run_id / "RUN.json") == run_json_sha_before
    assert sha256_file(state_root / run_id / "host/SEAL.json") == seal_json_sha_before
    assert (_u_payload(out_yes) / "TREE_NEXT.md").is_file()
    # Selectable assets & merge refuse revoked publication!
    assert list_selectable_reusable_assets(out_yes)["reason"] == "assets_revoked"
    rev_merge = merge_memory_from_paths(
        [{"source_id": run_id, "parts": ["tree"], "u_local_dir": str(out_yes)}],
        expected_lane="live",
        expected_ruler_id=rep_yes["semantic_ruler_id"],
    )
    assert rev_merge["status"] == "blocked"
    assert rev_merge["blocked_reason"] == "source_tree_revoked"

    # 4. Unverified candidate (missing verified Public LB -> pending_calibration) MUST NOT masquerade as promoted!
    for owner in (run_path, state_root / run_id / "host"):
        co = json.loads((owner / "FINAL_CLOSEOUT.json").read_text(encoding="utf-8"))
        co["winner_public_lb"] = {}
        co["submissions"] = []
        _write_json(owner / "FINAL_CLOSEOUT.json", co)
        dl = json.loads((owner / "DELIVERY.json").read_text(encoding="utf-8"))
        dl["closeout"] = co
        _write_json(owner / "DELIVERY.json", dl)
    out_unver = tmp_path / "u_unver"
    rep_unver = run_u_local(run_id, output_dir=out_unver, state_root=state_root, expected_lane="live", save_assets=True)
    assert rep_unver["t0_promotion_action"] == "pending_calibration"
    sel_unver = list_selectable_reusable_assets(out_unver)
    assert sel_unver["selectable"] is True
    assert all(a["is_promoted_t0"] is False and a["promotion_verified"] is False for a in sel_unver["assets"])

    # 5. Failure never overwrites previously published verified agent TREE_NEXT.md!
    (run_path / "trajectory/candidate_diffs").mkdir(parents=True, exist_ok=True)
    (run_path / "trajectory/NOTES.md").write_text("- 局部实验验证 0.7123。\n", encoding="utf-8")
    good_agent = tmp_path / "good_agent.py"
    good_agent.write_text(
        "import sys\nfrom pathlib import Path\n"
        "prompt = sys.stdin.read()\n"
        "settlement = prompt.split('## 本轮宿主机结算\\n', 1)[1].split('\\n\\n', 1)[0]\n"
        "Path(sys.argv[1]).write_text('# 稳定已核验旧树\\n\\n## 本轮宿主机结算\\n' + settlement + '\\n\\n- 局部实验验证 0.7123（NOTES_REDACTED.md#L1）。\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    out_agent = tmp_path / "u_agent_keep"
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(good_agent), "{last_message_path}"]))
    ok_rep = run_u_local(run_id, output_dir=out_agent, state_root=state_root, expected_lane="live", tech_memory_mode="agent")
    assert ok_rep["status"] == "ok" and ok_rep["agent_tree_verification"]["ok"] is True
    verified_old_tree = (_u_payload(out_agent) / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "稳定已核验旧树" in verified_old_tree

    # Now re-run with a failing agent -> MUST NOT overwrite verified_old_tree!
    bad_agent = tmp_path / "bad_agent.py"
    bad_agent.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
    monkeypatch.setenv("TRAJECTORY_OPS_AGENT_CMD", shlex.join([sys.executable, str(bad_agent), "{last_message_path}"]))
    fail_rep = run_u_local(run_id, output_dir=out_agent, state_root=state_root, expected_lane="live", tech_memory_mode="agent")
    assert fail_rep["status"] == "degraded"
    assert fail_rep["tech_memory_summary"].get("preserved_existing_verified_tree") is True
    assert (_u_payload(out_agent) / "TREE_NEXT.md").read_text(encoding="utf-8") == verified_old_tree


def test_agent_multi_prior_load_and_housekeeper_explicit_policy(tmp_path: Path) -> None:
    """Multi-prior agent loading merges in order; housekeeper respects explicit empty sources & post_run flags without backfill."""
    state_root, run_id, _t0, _best = _build_synthetic_kaggle_run(tmp_path)
    run_path = tmp_path / "runs" / run_id
    ruler = "ruler-v1-" + ("c" * 64)

    # 1. Agent load_prior_tree merges 2 prior u-local trees in order (not just taking the first!)
    p1 = _make_fake_u_local(tmp_path / "priors", "r1", ruler_id=ruler, tree_md="# P1\n- `k1` from prior one\n")
    p2 = _make_fake_u_local(tmp_path / "priors", "r2", ruler_id=ruler, tree_md="# P2\n- `k2` from prior two\n")
    ctx = ChainRedactionContext(lane="live", lane_salt="test-salt-123456", chain_root="chain-test")
    merged_prior, src_label = load_prior_tree(
        run_path=tmp_path / "empty_run",
        task="kaggle",
        state_root=state_root,
        prior_dirs=[p1, p2],
        allowed_prior_roots=(tmp_path / "priors",),
        context=ctx,
        expected_ruler_id=ruler,
    )
    assert src_label == "prior_u_local/MERGED_TREES"
    assert merged_prior is not None
    assert "from prior one" in merged_prior and "from prior two" in merged_prior

    # 2. Housekeeper explicit empty memory.sources=[] MUST NOT backfill older sibling u-local!
    lake = tmp_path / "lake"
    u_local_root = lake / "u_local" / "live"
    scratch_root = tmp_path / "local_scratch"
    rj_cur = json.loads((state_root / run_id / "RUN.json").read_text(encoding="utf-8"))
    rj_cur["scratch"] = str(scratch_root / f"gen2-{run_id}")
    _write_json(state_root / run_id / "RUN.json", rj_cur)
    # Seed an older sibling run in state_root + u_local_root for the SAME competition
    older_id = "gen2-synth-kag-r0"
    _write_json(state_root / older_id / "JUDGE.json", json.loads((state_root / run_id / "JUDGE.json").read_text()))
    _write_json(
        state_root / older_id / "RUN.json",
        {
            "run_id": older_id,
            "run_path": str(tmp_path / "runs" / older_id),
            "scratch": str(scratch_root / f"gen2-{older_id}"),
            "phase": "sealed",
            "box_stopped": True,
            "writer_exited_at": 1796600000.0,
        },
    )
    old_u = u_local_root / older_id
    old_u.mkdir(parents=True, exist_ok=True)
    _write_json(old_u / "U_REPORT.json", {"schema": "stage-b-u-local-v1", "status": "ok", "run_id": older_id, "lane": "live", "task": "kaggle"})
    (old_u / "TREE_NEXT.md").write_text("# Older sibling should NOT be backfilled\n", encoding="utf-8")

    # Write explicit empty memory policy & save_assets=False into current run's RUN_MANIFEST.json
    _write_json(
        run_path / "RUN_MANIFEST.json",
        {
            "run_id": run_id,
            "memory": {"sources": [], "delivery_mode": "manual"},
            "post_run": {"auto_u_local": True, "save_assets": False},
        },
    )
    pol = resolve_run_explicit_memory_policy(run_id, state_root=state_root, u_local_root=u_local_root)
    assert pol["explicit_memory"] is True
    assert pol["prior_u_local_dirs"] == []
    assert pol["explicit_save_assets"] is False

    hk_status = run_housekeeper_tick(
        lane="live",
        state_root=state_root,
        live_lake_root=lake,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        u_local_root=u_local_root,
    )
    assert hk_status["status"] == "ok"
    proc = [p for p in hk_status["u_local_processed"] if p["run_id"] == run_id]
    assert len(proc) == 1
    assert proc[0]["prior_run_id"] is None  # Zero implicit backfill!
    gen_urep = json.loads((_u_payload(u_local_root / run_id) / "U_REPORT.json").read_text(encoding="utf-8"))
    assert gen_urep["explicit_prior_mode"] is True
    assert gen_urep["save_assets_enabled"] is False
    assert (gen_urep.get("tech_memory_summary") or {}).get("prior_sources_loaded", []) == []

    # 3. Housekeeper respects explicit post_run.auto_u_local=False (U:53 interlock: no tree or assets created!)
    state_root2, run_id2, _, _ = _build_synthetic_kaggle_run(tmp_path / "case_off")
    run_path2 = tmp_path / "case_off" / "runs" / run_id2
    rj2 = json.loads((state_root2 / run_id2 / "RUN.json").read_text(encoding="utf-8"))
    rj2["scratch"] = str(scratch_root / f"gen2-{run_id2}")
    _write_json(state_root2 / run_id2 / "RUN.json", rj2)
    _write_json(
        run_path2 / "RUN_MANIFEST.json",
        {
            "run_id": run_id2,
            "memory": {"sources": [], "delivery_mode": "manual"},
            "post_run": {"auto_u_local": False, "save_assets": False},
        },
    )
    lake2 = tmp_path / "case_off" / "lake"
    u_local_root2 = lake2 / "u_local" / "live"
    hk_off = run_housekeeper_tick(
        lane="live",
        state_root=state_root2,
        live_lake_root=lake2,
        transport=FakeWorkerTransport(running_by_host={"gpu16": set()}),
        worker_hosts=("gpu16",),
        allowed_scratch_roots=(scratch_root,),
        process_inspector=lambda: [],
        host_scratch_in_use_checker=lambda _h, _s, _r: False,
        u_local_root=u_local_root2,
    )
    assert hk_off["status"] == "ok"
    assert hk_off["u_local_processed_count"] == 0
    assert not (u_local_root2 / run_id2).exists()


def test_cli_merge_memory_and_post_run_revoke(tmp_path: Path, capsys) -> None:
    """CLI end-to-end check for `merge-memory` (--verify-tree) and `post-run-revoke`."""
    ruler = "ruler-v1-" + ("d" * 64)
    u1 = _make_fake_u_local(tmp_path / "runs", "r1", ruler_id=ruler, tree_md="# R1\n- `x1` alpha\n")
    u2 = _make_fake_u_local(tmp_path / "runs", "r2", ruler_id=ruler, tree_md="# R2\n- `x2` beta\n")
    spec = tmp_path / "sources.json"
    _write_json(
        spec,
        {
            "expected_lane": "live",
            "expected_task": "kaggle",
            "expected_ruler_id": ruler,
            "sources": [
                {"source_id": "r1", "parts": ["tree"], "u_local_dir": str(u1)},
                {"source_id": "r2", "parts": ["tree"], "u_local_dir": str(u2)},
            ],
        },
    )
    out = tmp_path / "cli_merged"
    assert cli_main(["merge-memory", "--sources-json", str(spec), "--output-dir", str(out)]) == 0
    out_doc = json.loads(capsys.readouterr().out)
    assert out_doc["status"] == "ok"
    assert (out / "TREE.md").is_file() and (out / "MEMORY_MERGE_MANIFEST.json").is_file()

    assert cli_main(["merge-memory", "--verify-tree", str(out / "TREE.md"), "--sources-json", str(spec)]) == 0
    ver_doc = json.loads(capsys.readouterr().out)
    assert ver_doc["ok"] is True

    assert cli_main(["post-run-revoke", "--u-local-dir", str(u2), "--target", "tree", "--reason", "cli_test"]) == 0
    rev_doc = json.loads(capsys.readouterr().out)
    assert rev_doc["ok"] is True and rev_doc["publish_state"]["tree_revoked"] is True

    # Re-verifying after revoking u2 MUST fail with exit code 2!
    assert cli_main(["merge-memory", "--verify-tree", str(out / "TREE.md"), "--sources-json", str(spec)]) == 2
    ver_after = json.loads(capsys.readouterr().out)
    assert ver_after["ok"] is False
    assert any("source_tree_revoked:r2" in e for e in ver_after["errors"])


def test_f2_verify_merged_memory_generations_revocation_and_corrupt_pointer(tmp_path: Path, capsys) -> None:
    """F2 regression: both CLI --verify-tree and expected_trees enforce owning u-local root revocation & CURRENT.json for generations/<gen_id>/TREE_NEXT.md."""
    ruler = "ruler-v1-" + ("e" * 64)
    u1 = tmp_path / "runs" / "gen2-r1" / "u-local"
    gen_id = "att1-0123456789abcdef"
    gen_dir = u1 / "generations" / gen_id
    gen_dir.mkdir(parents=True)
    tree_p = gen_dir / "TREE_NEXT.md"
    tree_p.write_text("# Gen1 Tree\n- `c1` verified\n", encoding="utf-8")
    _write_json(gen_dir / "U_REPORT.json", {"run_id": "gen2-r1", "lane": "live", "task": "kaggle", "status": "ok", "semantic_ruler_id": ruler})
    _write_json(gen_dir / "PUBLISH_META.json", {"run_id": "gen2-r1", "lane": "live", "task": "kaggle", "publish_authorized": True, "sealed": True})
    _write_json(u1 / "CURRENT.json", {"schema": "u-local-current-v1", "generation_id": gen_id, "generation_rel": f"generations/{gen_id}"})
    u2 = _make_fake_u_local(tmp_path / "runs", "gen2-r2", ruler_id=ruler, tree_md="# R2 Tree\n- `c2` verified\n")

    spec = tmp_path / "sources_gen.json"
    _write_json(
        spec,
        {
            "expected_lane": "live",
            "expected_task": "kaggle",
            "expected_ruler_id": ruler,
            "sources": [
                {"source_id": "run:gen2-r1", "run_id": "gen2-r1", "parts": ["tree"], "u_local_dir": str(u1)},
                {"source_id": "run:gen2-r2", "run_id": "gen2-r2", "parts": ["tree"], "u_local_dir": str(u2)},
            ],
        },
    )
    out = tmp_path / "merged_gen"
    assert cli_main(["merge-memory", "--sources-json", str(spec), "--output-dir", str(out)]) == 0
    capsys.readouterr()

    exp_sources = [
        {"source_id": "run:gen2-r1", "run_id": "gen2-r1", "parts": ["tree"]},
        {"source_id": "run:gen2-r2", "run_id": "gen2-r2", "parts": ["tree"]},
    ]
    exp_trees = {
        "run:gen2-r1": (tree_p, ruler),
        "run:gen2-r2": (u2 / "TREE_NEXT.md", ruler),
    }

    # Before revocation: both CLI --verify-tree and direct expected_trees pass.
    assert cli_main(["merge-memory", "--verify-tree", str(out / "TREE.md"), "--sources-json", str(spec)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    v_ok = verify_merged_memory_bundle(
        out / "TREE.md",
        expected_sources=exp_sources,
        expected_trees=exp_trees,
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
    )
    assert v_ok["ok"] is True

    # Revoke tree at owning u-local root: BOTH entrypoints MUST fail with source_tree_revoked.
    assert cli_main(["post-run-revoke", "--u-local-dir", str(u1), "--target", "tree", "--reason", "f2_test"]) == 0
    capsys.readouterr()
    assert cli_main(["merge-memory", "--verify-tree", str(out / "TREE.md"), "--sources-json", str(spec)]) == 2
    v_cli_rev = json.loads(capsys.readouterr().out)
    assert v_cli_rev["ok"] is False
    assert any("source_tree_revoked:run:gen2-r1" in e for e in v_cli_rev["errors"])
    v_exp_rev = verify_merged_memory_bundle(
        out / "TREE.md",
        expected_sources=exp_sources,
        expected_trees=exp_trees,
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
    )
    assert v_exp_rev["ok"] is False
    assert any("source_tree_revoked:run:gen2-r1" in e for e in v_exp_rev["errors"])

    # Clear revocation and corrupt CURRENT.json: BOTH entrypoints MUST fail closed (no fallback).
    (u1 / "PUBLISH_STATE.json").unlink()
    (u1 / "CURRENT.json").write_text("{corrupt", encoding="utf-8")
    assert cli_main(["merge-memory", "--verify-tree", str(out / "TREE.md"), "--sources-json", str(spec)]) == 2
    v_cli_bad = json.loads(capsys.readouterr().out)
    assert v_cli_bad["ok"] is False
    assert any("source_tree_invalid_generation:run:gen2-r1" in e for e in v_cli_bad["errors"])
    v_exp_bad = verify_merged_memory_bundle(
        out / "TREE.md",
        expected_sources=exp_sources,
        expected_trees=exp_trees,
        expected_lane="live",
        expected_task="kaggle",
        expected_ruler_id=ruler,
    )
    assert v_exp_bad["ok"] is False
    assert any("source_tree_invalid_generation:run:gen2-r1" in e for e in v_exp_bad["errors"])

