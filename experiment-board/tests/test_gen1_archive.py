"""Tests for Gen 1 frozen archive snapshot and lean Gen 2 directory discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.discovery import discover_disk_runs
from board.gen1_archive import SCHEMA_VERSION, export_gen1_archive, load_gen1_archive
from board.gen2 import discover_gen2_run_dirs


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _make_gen1_run(root: Path, batch: str = "rsi-demo", name: str = "comp-r1", comp: str = "obscura") -> Path:
    rdir = root / batch / name
    exp = rdir / "live" / "001"
    exp.mkdir(parents=True, exist_ok=True)
    _write_json(
        rdir / "CONFIG.json",
        {
            "task": {"name": comp, "primary_metric": "rmse", "metric_mode": "min"},
            "mid_submissions": {"t0_public_score": 1.12},
        },
    )
    _write_json(
        rdir / "STATE.json",
        {
            "run_id": name,
            "status": "completed",
            "phase": "done",
            "competition": comp,
            "started_epoch": 1700000000.0,
            "last_activity_epoch": 1700003600.0,
        },
    )
    _write_json(
        rdir / "live" / "MID_FEEDBACK.json",
        {
            "competition": comp,
            "items": [
                {
                    "task_id": "t1",
                    "candidate": "c1",
                    "phase": "scored",
                    "public_score": 1.037,
                    "submission_status": "complete",
                    "submission_ref": "9000001",
                }
            ],
        },
    )
    _write_json(
        rdir / "control" / "MID_LEDGER.json",
        {
            "competition": comp,
            "max_mid": 3,
            "items": {
                "t1": {
                    "task_id": "t1",
                    "candidate": "c1",
                    "phase": "scored",
                    "public_score": 1.037,
                    "submission_status": "complete",
                    "submission_ref": "9000001",
                }
            },
        },
    )
    (rdir / "gpu.env").write_text("REMOTE_GPU_LABEL=gpu16\nREMOTE_GPU_INDICES=0\n", encoding="utf-8")
    return rdir


def test_export_load_and_store_serves_frozen_gen1_without_scanning(tmp_path: Path) -> None:
    gen1_root = tmp_path / "gen1-root"
    gen2_root = tmp_path / "gen2-root"
    _make_gen1_run(gen1_root, batch="rsi-demo", name="obscura-r1", comp="obscura")
    _write_json(
        gen2_root / "gen2-runs" / "g2-r1" / "BOARD_SUMMARY.json",
        {"schema": "gen2-thin-board-v1", "run_id": "g2-r1", "competition": "name-that-llm", "phase": "sealed"},
    )

    arch_path = tmp_path / "archive" / "gen1_runs_snapshot.json"
    exported = export_gen1_archive(
        [str(gen1_root)],
        arch_path,
        systemd_discoverer=lambda: [],
        disk_discoverer=discover_disk_runs,
        now=1700005000.0,
    )
    assert exported["schema"] == SCHEMA_VERSION
    assert exported["run_count"] == 1
    assert exported["competition_count"] == 1
    assert exported["competitions"]["obscura"]["best_score"] == 1.037

    loaded = load_gen1_archive(arch_path)
    assert loaded is not None
    runs, disc_map, meta = loaded
    assert meta["frozen"] is True
    assert meta["run_count"] == 1
    assert meta["competition_count"] == 1
    assert len(runs) == 1
    assert len(disc_map) == 1
    for slot in (runs[0].get("gpu_binding") or {}).get("slots") or []:
        assert "live" not in slot

    # Inject a "live" slot into JSON on disk -> load works cleanly and frozen store never rescans Gen 1
    def _forbid_systemd() -> Any:
        raise AssertionError("systemd_discoverer must not be called when gen1_archive_path is active")

    def _forbid_disk(_roots: Any) -> Any:
        raise AssertionError("disk_discoverer must not be called when gen1_archive_path is active")

    cockpit_calls = [0]

    def _fake_cockpit(_url: str, _timeout: float) -> Dict[str, Any]:
        cockpit_calls[0] += 1
        return {
            "machines": [
                {
                    "id": "gpu16",
                    "name": "GPU16",
                    "current": True,
                    "probe": {
                        "status": "online",
                        "gpus": [{"index": 0, "memory_used_mb": 1000, "memory_total_mb": 24000, "utilization_pct": 12}],
                    },
                }
            ]
        }

    cfg = BoardConfig(
        roots=[str(gen1_root)],
        gen2_roots=[str(gen2_root)],
        gen2_state_dir=tmp_path / "empty-g2-state",
        gen1_archive_path=arch_path,
        portfolio_dir=None,
        egguo_registry_path=None,
        benchmark_cache_path=None,
        standings_history_path=None,
        summary_cache_path=None,
        harvest_jobs_path=None,
        mlebench_source_dir=None,
        mlebench_data_dir=None,
        shared_gpu_sched_path=tmp_path / "no-sched.json",
        legacy_gpu_sched_path=None,
        enable_live_kaggle=False,
        enable_auto_summary=False,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=_forbid_systemd,
        disk_discoverer=_forbid_disk,
        cockpit_fetcher=_fake_cockpit,
        clock=lambda: 1700006000.0,
    )

    assert store._effective_gen2_roots() == [str(gen2_root)]

    ov = store.get_overview(window="all")
    assert ov["gen1_archive"]["frozen"] is True
    assert ov["gen1_archive"]["run_count"] == 1
    assert len(ov["runs"]) == 1
    assert len(ov["gen2_runs"]) == 1
    assert ov["cockpit_gpu_available"] is True
    assert cockpit_calls[0] >= 1

    cmp_doc = store.get_compare(window="all")
    assert len(cmp_doc["competitions"]) == 1
    evo_doc = store.get_evolution(window="all")
    assert evo_doc["lines_summary"]["kaggle_gen1_runs"] == 1
    health = store.get_health()
    assert health["run_count"] == 1 and health["cockpit_gpu_available"] is True


def test_config_from_env_archive_overrides_and_gen2_skip_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_arch = tmp_path / "custom.json"
    monkeypatch.delenv("RSI_BOARD_GEN1_ARCHIVE_PATH", raising=False)
    monkeypatch.setattr("board.config.DEFAULT_GEN1_ARCHIVE_PATH", custom_arch)
    assert BoardConfig.from_env().gen1_archive_path is None

    custom_arch.write_text("{}", encoding="utf-8")
    assert BoardConfig.from_env().gen1_archive_path == custom_arch

    monkeypatch.setenv("RSI_BOARD_GEN1_ARCHIVE_PATH", str(custom_arch))
    assert BoardConfig.from_env().gen1_archive_path == custom_arch

    monkeypatch.setenv("RSI_BOARD_GEN1_ARCHIVE_PATH", "live")
    assert BoardConfig.from_env().gen1_archive_path is None

    monkeypatch.setenv("RSI_BOARD_GEN1_ARCHIVE_PATH", "0")
    assert BoardConfig.from_env().gen1_archive_path is None

    # discover_gen2_run_dirs skips archives/staging/alias trees & tolerates unreadable entries
    disk4 = tmp_path / "disk4"
    _write_json(disk4 / "archives" / "r-arch" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "r-arch", "phase": "sealed"})
    _write_json(disk4 / "approved-public-assets" / "r-pub" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "r-pub", "phase": "sealed"})
    _write_json(disk4 / "trajectory-lake" / "r-lake" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "r-lake", "phase": "sealed"})
    _write_json(disk4 / "kaggle-submit-staging-demo" / "r-stg" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "r-stg", "phase": "sealed"})
    _write_json(disk4 / "gen2-unified-alias-xyz" / "r-alias" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "r-alias", "phase": "sealed"})
    _write_json(disk4 / "darvin-rsi" / "d-r1" / "BOARD_SUMMARY.json", {"schema": "gen2-thin-board-v1", "run_id": "d-r1", "phase": "sealed"})

    broken = disk4 / "broken-dir-link"
    broken.symlink_to(tmp_path / "nonexistent-target")

    orig_is_dir = Path.is_dir

    def _flaky_is_dir(self: Path) -> bool:
        if self.name == "unreadable-child":
            raise PermissionError("simulated EACCES")
        return orig_is_dir(self)

    (disk4 / "unreadable-child").mkdir()
    monkeypatch.setattr(Path, "is_dir", _flaky_is_dir)

    found = discover_gen2_run_dirs([str(disk4)], state_dir=None)
    assert [r.name for r, _ in found] == ["d-r1"]
