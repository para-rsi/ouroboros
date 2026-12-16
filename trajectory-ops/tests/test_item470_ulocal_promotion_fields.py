"""Regression test for Item #470: T0_PROMOTION.json includes direction and allow_live_export."""
from __future__ import annotations

import json
from pathlib import Path

from conftest import make_kaggle_run
from trajectory_ops.u_local import run_u_local


def test_t0_promotion_emits_direction_and_allow_live_export(tmp_path: Path) -> None:
    fx = make_kaggle_run(tmp_path, "gen2-item470-promo", t0_lb=0.80, win_lb=0.85)
    out = tmp_path / "u_local_out"
    res = run_u_local(
        fx["run_id"],
        output_dir=out,
        state_root=fx["state_root"],
        expected_lane="live",
        tech_memory_mode="off",
    )
    assert res["status"] == "ok"
    cur = json.loads((out / "CURRENT.json").read_text(encoding="utf-8"))
    t0_doc = json.loads((out / cur["generation_rel"] / "T0_PROMOTION.json").read_text(encoding="utf-8"))
    assert t0_doc["lane"] == "live"
    assert t0_doc["allow_live_export"] is True
    assert t0_doc["direction"] == 1
    assert t0_doc["action"] == "promote"
