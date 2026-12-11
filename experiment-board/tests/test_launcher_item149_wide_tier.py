"""Regression & boundary tests for Item #149: 24020 launcher wide-tier GPU borrow alignment."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from board.launcher import LauncherManager, _PARAM_BY_KEY
from board.launcher.schema import _summarize_4016_borrow_pool
from tests.test_launcher import _build_fixture_env

_WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def test_wide_tier_schema_and_catalog_metadata(tmp_path: Path) -> None:
    bi = _PARAM_BY_KEY["gpu_borrow_allow_idle_serving"]
    assert "纯空 → 自用 → 他人" in bi["label"]
    assert "util<65%" in bi["label"]
    assert "4–6G+1.5G" in bi["label"]
    assert "孤儿显存" in bi["help"] and "扎堆" in bi["help"]

    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog()
    k_target = next(t for t in cat["targets"] if t["line"] == "kaggle")
    caps = k_target["capabilities"]
    assert caps["borrow_min_free_large_gib"] == 12.0
    assert caps["borrow_min_free_small_gib"] == 8.0
    assert caps["borrow_large_gpu_threshold_gib"] == 40.0
    assert caps["borrow_max_util_pct"] == 65.0
    # Dedicated mode defaults remain unchanged!
    assert k_target["defaults"]["gpu_borrow_mode"] == "dedicated"
    assert k_target["defaults"]["min_free_gib"] >= 16


def test_preflight_wide_tier_borrow_min_free_80g_vs_24g_and_dedicated_unchanged(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. cpu_dynamic_borrow defaults to min_free_gib = 12 GiB regardless of CPU container host (gpu16 OR gpu224)
    for cpu_host in ("gpu16", "gpu224"):
        p_def, err_def, c_def = mgr.preflight(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": cpu_host},
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert c_def == 200 and err_def is None and p_def is not None
        assert p_def["can_start"] is True
        assert p_def["launch_profile_preview"]["resources"]["min_free_gib"] == 12.0

    # 2. Explicit 8.0 GiB passes (allows 24G candidate cards >=8G while Host still enforces >=12G on 80G cards)
    p_8, err_8, c_8 = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": "gpu16", "min_free_gib": 8.0},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_8 == 200 and err_8 is None and p_8 is not None
    assert p_8["can_start"] is True
    assert p_8["launch_profile_preview"]["resources"]["min_free_gib"] == 8.0
    gpu_chk_8 = next(c for c in p_8["checks"] if c["id"] == "gpu_capacity")
    assert "80G ≥12 GiB / 24G ≥8 GiB" in gpu_chk_8["detail"]

    # 3. Below 8.0 GiB (7.9 GiB) fails closed on ANY CPU host
    p_low, err_low, c_low = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow", "worker": "gpu16", "min_free_gib": 7.9},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_low == 200 and err_low is None and p_low is not None
    assert p_low["can_start"] is False
    chk_low = next(c for c in p_low["checks"] if c["id"] == "gpu_borrow_min_free_floor")
    assert chk_low["status"] == "fail"

    # 4. Dedicated mode remains unchanged: default >=16 GiB & contract floor still enforced
    p_ded_low, err_dl, c_dl = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "dedicated", "worker": "auto", "min_free_gib": 12},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_dl == 200 and err_dl is None and p_ded_low is not None
    assert p_ded_low["can_start"] is False
    assert any(c["id"] == "gpu_min_free_contract" and c["status"] == "fail" for c in p_ded_low["checks"])


def test_4016_pool_summary_wide_tier_three_tiers_and_hard_rejects() -> None:
    machines = [
        {
            "machine_id": "local",
            "name": "GPU16",
            "status": "online",
            "gpus": [
                # 1. Pure empty (0 procs, <2G, util<5) -> 纯空卡
                {"index": 0, "memory_total_mb": 81920, "memory_used_mb": 500, "utilization_pct": 0, "processes": []},
                # 2. Orphan VRAM (0 procs, >=2G) -> 不可拼/忙卡
                {"index": 1, "memory_total_mb": 81920, "memory_used_mb": 2048, "utilization_pct": 0, "processes": []},
                # 3. Bad card #2 -> excluded
                {"index": 2, "memory_total_mb": 81920, "memory_used_mb": 0, "utilization_pct": 0, "processes": []},
                # 4. Self-owned util=64, free=12.0 GiB -> 自用可拼
                {
                    "index": 3, "memory_total_mb": 81920, "memory_used_mb": 81920 - 12 * 1024, "utilization_pct": 64,
                    "processes": [{"owner": "zengzhitao", "used_memory_mb": 69000}],
                },
                # 5. Self-owned util=65 -> 不可拼/忙卡 (high_util)
                {
                    "index": 4, "memory_total_mb": 81920, "memory_used_mb": 20000, "utilization_pct": 65,
                    "processes": [{"owner": "zengzhitao", "used_memory_mb": 20000}],
                },
                # 6. Self-owned free=11.9 GiB -> 不可拼/忙卡 (below_share_free_floor)
                {
                    "index": 5, "memory_total_mb": 81920, "memory_used_mb": 81920 - int(11.9 * 1024), "utilization_pct": 10,
                    "processes": [{"owner": "zengzhitao", "used_memory_mb": 69000}],
                },
                # 7. Crowded 4 processes -> 不可拼/忙卡 (crowded_processes)
                {
                    "index": 6, "memory_total_mb": 81920, "memory_used_mb": 20000, "utilization_pct": 10,
                    "processes": [{"owner": "zengzhitao"} for _ in range(4)],
                },
                # 8. Unknown / other owner util=20, free=40G -> 他人可拼 (fail-closed)
                {
                    "index": 7, "memory_total_mb": 81920, "memory_used_mb": 40960, "utilization_pct": 20,
                    "processes": [{"owner": "", "user": "root"}],
                },
            ],
        }
    ]
    summary = _summarize_4016_borrow_pool(machines)
    assert "80G 借卡池 7 卡有效" in summary
    assert "纯空卡 1 张" in summary
    assert "自用可拼 1 张" in summary
    assert "他人可拼 1 张" in summary
    assert "不可拼/忙卡 4 张" in summary

    # Codex Finding #4: When Cockpit cache omits `processes` (board/cache.py format), used>=2G / busy cards MUST fail-closed as 不可拼!
    stripped_machines = [
        {
            "machine_id": "gpu81",
            "name": "GPU81",
            "status": "online",
            "gpus": [
                {"index": 0, "memory_total_mb": 81920, "memory_used_mb": 100, "utilization_pct": 0, "busy": False},
                {"index": 1, "memory_total_mb": 81920, "memory_used_mb": 39500, "utilization_pct": 0, "busy": True},
                {"index": 2, "memory_total_mb": 81920, "memory_used_mb": 3000, "utilization_pct": 0, "busy": False},
            ],
        }
    ]
    stripped_sum = _summarize_4016_borrow_pool(stripped_machines)
    assert "纯空卡 1 张" in stripped_sum
    assert "自用可拼 0 张" in stripped_sum
    assert "他人可拼 0 张" in stripped_sum
    assert "不可拼/忙卡 2 张" in stripped_sum
    assert "2 张缺进程明细已按不可拼 fail-closed" in stripped_sum


def test_frontend_wide_tier_min_free_defaults_and_validation_via_node() -> None:
    launcher_url = (_WEB_DIR / "js" / "launcher.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ applyGpuBorrowMode, applyNamedTemplate, getBorrowDefaultMinFree, getBorrowMinFreeFloor, validateGpuBorrowMinFree }} from {json.dumps(launcher_url)};

const target = {{
  id: "kaggle:name-that-llm",
  line: "kaggle",
  capabilities: {{
    supports_dynamic_gpu_borrow: true,
    min_free_gib_floor: 16,
    borrow_min_free_large_gib: 12,
    borrow_min_free_small_gib: 8,
  }},
  supported_params: ["worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib", "gpu_borrow_mode", "gpu_borrow_allow_idle_serving"],
  defaults: {{ worker: "auto", gpu_enabled: true, gpus: 1, gpu_indices: "", min_free_gib: 16, gpu_borrow_mode: "dedicated", gpu_borrow_allow_idle_serving: false }},
  startpoints: [{{ id: "sp1", min_free_gib: 16 }}],
}};

const st = {{
  line: "kaggle",
  targetId: target.id,
  mode: "default",
  values: {{ ...target.defaults, min_free_gib: 24 }},
  overrides: {{ min_free_gib: 24 }},
  unlockedInDefault: new Set(["min_free_gib"]),
}};

// Switch dedicated -> cpu_dynamic_borrow (default=12, floor=8, independent of CPU host worker!)
assert.equal(applyGpuBorrowMode(st, target, "cpu_dynamic_borrow"), true);
assert.equal(getBorrowDefaultMinFree(st, target), 12);
assert.equal(getBorrowMinFreeFloor(st, target), 8);
assert.equal(st.values.min_free_gib, 12);
assert.equal(validateGpuBorrowMinFree(st, target).ok, true);

// 8.0 GiB passes on any CPU host; 7.9 GiB fails closed
st.overrides.min_free_gib = 8;
st.values.min_free_gib = 8;
assert.equal(validateGpuBorrowMinFree(st, target).ok, true);

st.overrides.min_free_gib = 7.9;
st.values.min_free_gib = 7.9;
const rLow = validateGpuBorrowMinFree(st, target);
assert.equal(rLow.ok, false);
assert.equal(rLow.floor, 8);

// Switch back to dedicated -> restores prior dedicated min_free_gib=24
assert.equal(applyGpuBorrowMode(st, target, "dedicated"), true);
assert.equal(st.values.min_free_gib, 24);
assert.equal(st.overrides.min_free_gib, 24);

// Codex Finding #7: Loading a manual borrow template (no saved dedicated state) and switching back to dedicated restores defaults cleanly!
const stTpl = {{
  catalog: {{ targets: [target] }},
  line: "kaggle",
  targetId: target.id,
  mode: "default",
  values: {{ ...target.defaults }},
  overrides: {{}},
  unlockedInDefault: new Set(),
}};
assert.equal(
  applyNamedTemplate(stTpl, {{
    id: "tpl-borrow",
    name: "manual-borrow",
    line: "kaggle",
    target_id: target.id,
    mode: "manual",
    values: {{ gpu_borrow_mode: "cpu_dynamic_borrow", gpu_enabled: false, gpus: 0, gpu_indices: "", min_free_gib: 12 }},
    overrides: {{ gpu_borrow_mode: "cpu_dynamic_borrow", gpus: 0, gpu_indices: "", min_free_gib: 12 }},
  }}),
  true
);
assert.equal(applyGpuBorrowMode(stTpl, target, "dedicated"), true);
assert.equal(stTpl.values.gpu_enabled, true);
assert.equal(stTpl.values.gpus, 1);
assert.equal(stTpl.values.gpu_indices, "");
assert.equal(stTpl.values.min_free_gib, 16);
assert.equal(stTpl.overrides.gpus, undefined);
assert.equal(stTpl.overrides.gpu_indices, undefined);
assert.equal(stTpl.overrides.min_free_gib, undefined);
console.log("ITEM149_NODE_OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"node failed: {res.stdout}\n{res.stderr}"
    assert "ITEM149_NODE_OK" in res.stdout
