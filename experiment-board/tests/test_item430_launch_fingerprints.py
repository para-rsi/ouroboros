"""Item #430-1: Minimal behavioral regressions for unified fingerprints & v1.1.0 launch capabilities."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from board.contract import CONTRACT_FILE_PATH
from board.launcher import LauncherManager
from board.launcher.memory import _safe_file_fingerprint
from board.launcher.store import _file_fingerprint, _verify_input_fingerprints
from tests.test_launcher import _build_fixture_env
from tests.test_memory357_board import _write_published_ulocal_run


def _install_contract(mgr: LauncherManager) -> None:
    pkg = mgr.kaggle_repo_dir / "packaging"
    pkg.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONTRACT_FILE_PATH, pkg / "board_contract.v1.json")


def _stub_v110_preflight(
    mgr: LauncherManager,
    *,
    purity_memory_v2: int = 1,
    effective_timeouts: dict[str, int] | None = None,
    seen_profiles: list[dict] | None = None,
) -> None:
    orig_runner = mgr._runner

    def _runner(cmd, **kwargs):
        if "--preflight-only" in cmd:
            if seen_profiles is not None:
                seen_profiles.append(json.loads(Path(cmd[cmd.index("--profile") + 1]).read_text(encoding="utf-8")))
            res = orig_runner(cmd, **kwargs)
            doc = json.loads(res.stdout)
            doc.update({
                "contract_schema": "rsi-board-contract/v1",
                "contract_version": "1.1.0",
                "producer_version": "0.1.7",
                "capabilities": {
                    "lifecycle_v2": 1,
                    "quota_routing_v2": 1,
                    "purity_memory_v2": purity_memory_v2,
                    "timeouts_v2": 1,
                    "live_board_precedence_v2": 1,
                    "final_selection_v2": 1,
                },
            })
            if effective_timeouts is not None:
                doc["effective_timeouts"] = effective_timeouts
            res.stdout = json.dumps(doc)
            return res
        return orig_runner(cmd, **kwargs)

    mgr._runner = _runner


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("unchanged", None),
        ("file_mtime", "changed:TREE_NEXT.md"),
        ("file_delete", "missing:DEV_BRIEF_NEXT.md"),
        ("dir_mtime", "changed:readonly_notes_bundle"),
        ("dir_child_symlink", "changed:readonly_notes_bundle"),
        ("dir_symlink", "missing:readonly_notes_bundle"),
        ("parent_symlink", "changed:DEV_BRIEF_NEXT.md"),
    ],
)
def test_unified_fingerprint_drift_and_legacy_compat(tmp_path: Path, mutation: str, expected: str | None) -> None:
    """Covers mtime, deletion, symlink swaps, nested dir symlink, and legacy stored fingerprints without kind/tree_sha256."""
    ulocal = tmp_path / "u-local"
    notes = ulocal / "readonly_notes_bundle"
    nested = notes / "sub"
    nested.mkdir(parents=True)
    brief, tree, child = ulocal / "DEV_BRIEF_NEXT.md", ulocal / "TREE_NEXT.md", nested / "note.md"
    brief.write_text("# Brief\n", encoding="utf-8")
    tree.write_text("# Tree\n", encoding="utf-8")
    child.write_text("v1\n", encoding="utf-8")

    fp_brief = _safe_file_fingerprint(brief)
    fp_tree = _safe_file_fingerprint(tree)
    fp_notes = _safe_file_fingerprint(notes)
    fp_file_only = _file_fingerprint(tree)
    assert fp_brief and fp_tree and fp_notes and fp_file_only
    fps = [
        fp_brief,
        fp_tree,
        fp_notes,
        {k: v for k, v in fp_file_only.items() if k != "kind"},
        {k: v for k, v in fp_notes.items() if k != "tree_sha256"},
    ]

    if mutation == "file_mtime":
        st = tree.stat()
        os.utime(tree, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    elif mutation == "file_delete":
        brief.unlink()
    elif mutation == "dir_mtime":
        st = notes.stat()
        os.utime(notes, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    elif mutation == "dir_child_symlink":
        st = notes.stat()
        ext = tmp_path / "ext.md"
        ext.write_text("v1\n", encoding="utf-8")
        child.unlink()
        child.symlink_to(ext)
        os.utime(notes, ns=(st.st_atime_ns, st.st_mtime_ns))
    elif mutation == "dir_symlink":
        other_d = tmp_path / "other_dir"
        other_d.mkdir()
        shutil.rmtree(notes)
        notes.symlink_to(other_d, target_is_directory=True)
    elif mutation == "parent_symlink":
        alt = tmp_path / "u-local-alt"
        shutil.copytree(ulocal, alt)
        shutil.rmtree(ulocal)
        ulocal.symlink_to(alt, target_is_directory=True)

    assert _verify_input_fingerprints(fps) == expected


@pytest.mark.parametrize(
    "drift_kind,exp_code,exp_err",
    [
        ("unchanged", 200, None),
        ("dir_child_inplace", 409, "plan_inputs_drifted:changed:readonly_notes_bundle"),
        ("deep_subdir_inplace", 409, "plan_inputs_drifted:changed:readonly_notes_bundle"),
        ("brief_edit", 409, "plan_inputs_drifted:changed:DEV_BRIEF_NEXT.md"),
    ],
)
def test_preflight_to_start_memory_sources_fingerprints(
    tmp_path: Path, drift_kind: str, exp_code: int, exp_err: str | None
) -> None:
    """End-to-end memory_sources (files + nested materials dir): unchanged starts 200; shallow/deep edit or brief edit -> 409."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    _install_contract(mgr)

    contract_doc = json.loads(next(mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json")).read_text(encoding="utf-8"))
    prior_rid = "gen2-ntl-prior-fp-001"
    rdir = _write_published_ulocal_run(
        output_root=mgr.kaggle_output_root,
        state_root=mgr.gen2_state_dir,
        run_id=prior_rid,
        competition="name-that-llm",
        kaggle_contract=contract_doc,
        brief_text="# Prior Brief\n",
        tree_text="# Prior Tree\n",
        materials_file="lesson.md",
    )
    deep_file = rdir / "u-local" / "readonly_notes_bundle" / "sub" / "deep" / "note.md"
    deep_file.parent.mkdir(parents=True)
    deep_file.write_text("deep-v1\n", encoding="utf-8")
    payload = {
        "line": "kaggle",
        "target_id": "kaggle:name-that-llm",
        "overrides": {
            "memory_sources": [{"source_id": f"run:{prior_rid}", "parts": ["brief", "tree", "materials"]}],
            "memory_delivery_mode": "manual",
        },
    }
    pf, err, code = mgr.preflight(payload, machines=fx["machines"], cockpit_available=True)
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True

    notes = rdir / "u-local" / "readonly_notes_bundle"
    if drift_kind == "dir_child_inplace":
        st = notes.stat()
        (notes / "lesson.md").write_text("tampered\n", encoding="utf-8")
        os.utime(notes, ns=(st.st_atime_ns, st.st_mtime_ns))
    elif drift_kind == "deep_subdir_inplace":
        st_root, st_sub, st_deep = notes.stat(), deep_file.parent.parent.stat(), deep_file.parent.stat()
        deep_file.write_text("deep-v2\n", encoding="utf-8")
        os.utime(deep_file.parent, ns=(st_deep.st_atime_ns, st_deep.st_mtime_ns))
        os.utime(deep_file.parent.parent, ns=(st_sub.st_atime_ns, st_sub.st_mtime_ns))
        os.utime(notes, ns=(st_root.st_atime_ns, st_root.st_mtime_ns))
    elif drift_kind == "brief_edit":
        (rdir / "u-local" / "DEV_BRIEF_NEXT.md").write_text("# Edited\n", encoding="utf-8")

    job, serr, scode = mgr.start_run(
        {"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert scode == exp_code and serr == exp_err
    if exp_code == 200:
        assert job is not None


def test_preflight_fails_closed_when_bound_materials_subdir_unreadable(tmp_path: Path) -> None:
    """NEW-3: Unreadable subdir in bound materials MUST reject preflight rather than emit a fingerprint-less launchable plan."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    _install_contract(mgr)

    contract_doc = json.loads(next(mgr.kaggle_tasks_dir.glob("*/kaggle_contract.json")).read_text(encoding="utf-8"))
    prior_rid = "gen2-ntl-prior-fp-unreadable"
    rdir = _write_published_ulocal_run(
        output_root=mgr.kaggle_output_root,
        state_root=mgr.gen2_state_dir,
        run_id=prior_rid,
        competition="name-that-llm",
        kaggle_contract=contract_doc,
        brief_text="# Prior Brief\n",
        tree_text="# Prior Tree\n",
        materials_file="lesson.md",
    )
    locked_sub = rdir / "u-local" / "readonly_notes_bundle" / "locked_sub"
    locked_sub.mkdir()
    (locked_sub / "secret.md").write_text("v1\n", encoding="utf-8")
    os.chmod(locked_sub, 0o000)
    try:
        pf, err, code = mgr.preflight(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "overrides": {
                    "memory_sources": [{"source_id": f"run:{prior_rid}", "parts": ["brief", "tree", "materials"]}],
                    "memory_delivery_mode": "manual",
                },
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
    finally:
        os.chmod(locked_sub, 0o700)
    assert pf is None and code == 400 and err == f"memory_fingerprint_failed:run:{prior_rid}:materials:readonly_notes_bundle"


def test_new_path_zero_python_source_reads_and_single_frozen_wire_profile(tmp_path: Path, monkeypatch) -> None:
    """New Kaggle (v1.1.0 contract) & Darvin (>=0.1.5 lock) never read .py literals and freeze one wire profile."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    _install_contract(mgr)
    for lock in tmp_path.rglob("gen2_thin.lock.json"):
        lock.write_text(json.dumps({"version": "0.1.7"}), encoding="utf-8")

    seen_pf_profiles: list[dict] = []
    _stub_v110_preflight(
        mgr,
        effective_timeouts={"score_timeout": 1800, "delivery_timeout": 420},
        seen_profiles=seen_pf_profiles,
    )

    real_read_text = Path.read_text

    def _forbid_py_read(self: Path, *args, **kwargs):
        if self.suffix == ".py" and str(tmp_path) in str(self):
            raise AssertionError(f"new path must not read Python source literal: {self}")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _forbid_py_read)

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True)
    for tid in ("kaggle:name-that-llm", "darvin:word_delivery"):
        t = next(item for item in cat["targets"] if item["id"] == tid)
        assert t["capabilities"]["supports_memory_v2"] is True
        assert t["capabilities"]["supports_pool_routing"] is True

    for line, tid in (("kaggle", "kaggle:name-that-llm"), ("darvin", "darvin:word_delivery")):
        seen_pf_profiles.clear()
        pf, err, code = mgr.preflight({"line": line, "target_id": tid}, machines=fx["machines"], cockpit_available=True)
        assert code == 200 and err is None and pf is not None and pf["can_start"] is True
        assert pf["effective_timeouts"] == {"score_timeout": 1800, "delivery_timeout": 420, "source": "host_preflight"}
        assert {
            p["key"]: p["value"] for p in pf["resolved_params"] if p["key"] in ("score_timeout", "delivery_timeout")
        } == {"score_timeout": 1800, "delivery_timeout": 420}
        job, serr, scode = mgr.start_run(
            {"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True},
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert scode == 200 and serr is None and job is not None
        written_profile = json.loads(Path(job["launch_profile_path"]).read_text(encoding="utf-8"))
        assert written_profile == seen_pf_profiles[-1]


def test_host_preflight_v110_missing_purity_memory_capability_fails_closed(tmp_path: Path) -> None:
    """Versioned Host preflight with purity_memory_v2=0 blocks non-default #357 memory/context controls."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    _install_contract(mgr)
    _stub_v110_preflight(mgr, purity_memory_v2=0)

    pf, err, code = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"context_reset_interval_min": 30}},
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is False
    assert any("host_capability_unsupported:purity_memory_v2" in e for e in pf["errors"])
