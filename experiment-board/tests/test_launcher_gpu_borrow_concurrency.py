"""Regression & boundary tests for dynamic multi-host multi-GPU borrow concurrency in 24020 launcher."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from board.launcher import LauncherManager, _PARAM_BY_KEY
from tests.test_launcher import _build_fixture_env

_WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def test_gpu_borrow_concurrency_schema_and_catalog_defaults(tmp_path: Path) -> None:
    meta = _PARAM_BY_KEY["gpu_borrow_max_concurrent_jobs"]
    assert meta["label"] == "动态借卡并发任务数（多机多卡）"
    assert meta["type"] == "number"
    assert meta["default"] == 1
    assert meta["min"] == 1 and meta["max"] == 8
    assert meta["lines"] == ["kaggle"]

    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    cat = mgr.get_catalog()
    k_target = next(t for t in cat["targets"] if t["line"] == "kaggle")
    assert k_target["defaults"]["gpu_borrow_max_concurrent_jobs"] == 1
    assert "gpu_borrow_max_concurrent_jobs" in k_target["supported_params"]


def test_preflight_gpu_borrow_concurrency_valid_bounds_and_non_borrow(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Default omitted in cpu_dynamic_borrow resolves to 1
    p_def, err_def, c_def = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "cpu_dynamic_borrow"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_def == 200 and err_def is None and p_def is not None
    assert p_def["can_start"] is True
    assert p_def["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == 1
    gpu_chk_1 = next(c for c in p_def["checks"] if c["id"] == "gpu_capacity")
    assert "并发上限 1 任务" in gpu_chk_1["detail"]

    # 2. Valid 2 and 4 in cpu_dynamic_borrow pass and flow into launch_profile.resources
    for n in (2, 4, 8):
        p_ok, err_ok, c_ok = mgr.preflight(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "overrides": {
                    "gpu_borrow_mode": "cpu_dynamic_borrow",
                    "gpu_borrow_max_concurrent_jobs": n,
                },
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert c_ok == 200 and err_ok is None and p_ok is not None
        assert p_ok["can_start"] is True
        assert p_ok["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == n
        gpu_chk = next(c for c in p_ok["checks"] if c["id"] == "gpu_capacity")
        assert f"并发上限 {n} 任务" in gpu_chk["detail"]

    # 3. Invalid 0 / 9 / float / bool fail closed with HTTP 400
    for bad_val in (0, 9, -1, 2.5, True):
        p_bad, err_bad, c_bad = mgr.preflight(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "overrides": {
                    "gpu_borrow_mode": "cpu_dynamic_borrow",
                    "gpu_borrow_max_concurrent_jobs": bad_val,
                },
            },
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert c_bad == 400 and p_bad is None and err_bad is not None
        assert "gpu_borrow_max_concurrent_jobs" in err_bad

    # 4. Non-borrow (dedicated) mode: default 1 passes (marked inactive), >1 fails closed HTTP 400
    p_ded_1, err_ded_1, c_ded_1 = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "dedicated"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_ded_1 == 200 and err_ded_1 is None and p_ded_1 is not None
    assert p_ded_1["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == 1
    assert not any(p["key"] == "gpu_borrow_max_concurrent_jobs" for p in p_ded_1.get("resolved_params", ()))

    p_ded_bad, err_ded_bad, c_ded_bad = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"gpu_borrow_mode": "dedicated", "gpu_borrow_max_concurrent_jobs": 2},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_ded_bad == 400 and p_ded_bad is None
    assert err_ded_bad == "gpu_borrow_max_concurrent_jobs_requires_cpu_dynamic_borrow"

    # 5. Darvin target without dynamic borrow rejects gpu_borrow_max_concurrent_jobs with HTTP 400
    darvin_target = next(t for t in mgr.get_catalog()["targets"] if t["line"] == "darvin")
    p_darv, err_darv, c_darv = mgr.preflight(
        {
            "line": "darvin",
            "target_id": darvin_target["id"],
            "overrides": {"gpu_borrow_max_concurrent_jobs": 2},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_darv == 400 and p_darv is None
    assert err_darv == "dynamic_gpu_borrow_not_supported:gpu_borrow_max_concurrent_jobs"


def test_frontend_launcher_js_concurrency_control_visibility_and_reset() -> None:
    js_path = (_WEB_DIR / "js" / "launcher.js").resolve()
    script = f"""
import {{ createInitialLauncherState, applyGpuBorrowMode, renderLauncher }} from {json.dumps(js_path.as_uri())};
const target = {{
  id: "kaggle:name-that-llm",
  line: "kaggle",
  name: "name-that-llm",
  slug: "name-that-llm",
  capabilities: {{
    gpu_policy: "required",
    multi_gpu: true,
    max_gpus: 4,
    min_free_gib_floor: 16,
    supports_dynamic_gpu_borrow: true,
    borrow_min_free_large_gib: 12,
    borrow_min_free_small_gib: 8,
  }},
  supported_params: ["worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib", "gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs"],
  defaults: {{
    worker: "auto",
    gpu_enabled: true,
    gpus: 1,
    gpu_indices: "",
    min_free_gib: 16,
    gpu_borrow_mode: "dedicated",
    gpu_borrow_allow_idle_serving: false,
    gpu_borrow_max_concurrent_jobs: 1,
  }},
  startpoints: [{{ id: "sp1", label: "T0", min_free_gib: 16 }}],
  resumable_runs: [],
  dev_briefs: [],
}};
const st = createInitialLauncherState();
st.catalog = {{
  lines: [{{ id: "kaggle", label: "Kaggle", enabled: true }}],
  targets: [target],
  param_schema: [
    {{ key: "gpu_borrow_mode", label: "选卡与借卡模式", group: "compute_gpu", type: "select", default: "dedicated", tier: "essential" }},
    {{ key: "gpu_borrow_allow_idle_serving", label: "允许宽档共享拼卡", group: "compute_gpu", type: "boolean", default: false, tier: "essential" }},
    {{ key: "gpu_borrow_max_concurrent_jobs", label: "动态借卡并发任务数（多机多卡）", group: "compute_gpu", type: "number", default: 1, min: 1, max: 8, tier: "essential" }},
  ],
  param_groups: [{{ id: "compute_gpu", label: "机器与显卡", order: 3 }}],
  machines: {{ available: true, items: [] }},
}};
st.line = "kaggle";
st.targetId = target.id;
st.values = {{ ...target.defaults }};

const renderHtml = () => {{
  const box = {{ __lnBound: true, innerHTML: "", addEventListener() {{}} }};
  renderLauncher(box, st, {{ applyHtml(c, h) {{ c.innerHTML = h; }} }}, Date.now() / 1000);
  return box.innerHTML;
}};

const htmlDedicated = renderHtml();
if (htmlDedicated.includes("data-ln-borrow-concurrency")) {{
  throw new Error("concurrency control must be hidden in dedicated mode");
}}

applyGpuBorrowMode(st, target, "cpu_dynamic_borrow");
st.overrides.gpu_borrow_max_concurrent_jobs = 3;
st.values.gpu_borrow_max_concurrent_jobs = 3;
const htmlBorrow = renderHtml();
if (!htmlBorrow.includes("data-ln-borrow-concurrency")) {{
  throw new Error("concurrency control must be rendered in cpu_dynamic_borrow mode");
}}
if (!htmlBorrow.includes("动态借卡并发任务数（多机多卡）")) {{
  throw new Error("missing Chinese concurrency label");
}}
if (!htmlBorrow.includes("并发上限 <strong>3</strong> 任务")) {{
  throw new Error("header summary missing concurrency count");
}}

applyGpuBorrowMode(st, target, "dedicated");
if (st.overrides.gpu_borrow_max_concurrent_jobs !== undefined || st.values.gpu_borrow_max_concurrent_jobs !== 1) {{
  throw new Error("switching back to dedicated did not reset gpu_borrow_max_concurrent_jobs to 1");
}}
console.log("FRONTEND_OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FRONTEND_OK" in res.stdout


def test_p1_4_resume_frozen_concurrency_3_ui_lock_and_preflight_drift_rejection(tmp_path: Path) -> None:
    """P1 #4: Resuming a run frozen at gpu_borrow_max_concurrent_jobs=3 locks/syncs UI to 3 and rejects explicit 1 drift."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Create a resumable Kaggle run frozen at gpu_borrow_mode=cpu_dynamic_borrow, gpu_borrow_max_concurrent_jobs=3
    rid = "gen2-ntl-auto-20261210-120000-r3ab"
    run_dir = mgr.kaggle_output_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    priv_dir = mgr.gen2_state_dir / rid
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "RUN.json").write_text(
        json.dumps({
            "run_id": rid,
            "run_path": str(run_dir),
            "task": "kaggle",
            "phase": "exited",
            "writer_exited_at": 1765350000.0,
            "box_stopped": True,
            "host": "gpu16",
            "session_id": "sess-1",
        }),
        encoding="utf-8",
    )
    (priv_dir / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )
    (priv_dir / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "mode": "live",
            "dry_run": False,
            "worker": "gpu16",
            "gpu": False,
            "gpus": 0,
            "gpu_borrow_mode": "cpu_dynamic_borrow",
            "gpu_borrow_allow_idle_serving": False,
            "gpu_borrow_max_concurrent_jobs": 3,
        }),
        encoding="utf-8",
    )

    cat = mgr.get_catalog()
    k_target = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    res_item = next(r for r in k_target["resumable_runs"] if r["run_id"] == rid)
    assert res_item["gpu_borrow_mode"] == "cpu_dynamic_borrow"
    assert res_item["gpu_borrow_max_concurrent_jobs"] == 3

    # 1. Explicit override = 1 on resume of frozen 3 -> MUST fail resume_policy_drift (never silently emit 3)
    p_drift_ov, err_dov, c_dov = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "start_mode": "resume",
                "resume_run_id": rid,
                "gpu_borrow_max_concurrent_jobs": 1,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_dov == 200 and err_dov is None and p_drift_ov is not None
    assert p_drift_ov["can_start"] is False
    assert any(c["id"] == "resume_policy_drift" and c["status"] == "fail" and "gpu_borrow_max_concurrent_jobs" in c["detail"] for c in p_drift_ov["checks"])

    # 2. Manual mode sending values.gpu_borrow_max_concurrent_jobs = 1 on resume of frozen 3 -> MUST ALSO fail drift
    p_drift_val, err_dval, c_dval = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "mode": "manual",
            "values": {
                "start_mode": "resume",
                "resume_run_id": rid,
                "gpu_borrow_mode": "cpu_dynamic_borrow",
                "gpu_borrow_max_concurrent_jobs": 1,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_dval == 200 and err_dval is None and p_drift_val is not None
    assert p_drift_val["can_start"] is False
    assert any(c["id"] == "resume_policy_drift" and c["status"] == "fail" and "gpu_borrow_max_concurrent_jobs" in c["detail"] for c in p_drift_val["checks"])

    # 3. Clean resume with no conflicting override emits frozen 3 cleanly
    p_ok, err_ok, c_ok = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": rid},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_ok == 200 and err_ok is None and p_ok is not None
    assert p_ok["launch_profile_preview"]["resources"]["gpu_borrow_max_concurrent_jobs"] == 3
    assert not any(c["id"] == "resume_policy_drift" for c in p_ok["checks"])

    # 4. Frontend JS: resume mode locks & syncs selector to frozen 3, and explicit override=1 stays in payload
    js_path = (_WEB_DIR / "js" / "launcher.js").resolve()
    script = f"""
import {{ createInitialLauncherState, applyStartModePreset, buildPreflightPayload, renderLauncher }} from {json.dumps(js_path.as_uri())};
const target = {{
  id: "kaggle:name-that-llm",
  line: "kaggle",
  name: "name-that-llm",
  slug: "name-that-llm",
  capabilities: {{
    gpu_policy: "required",
    multi_gpu: true,
    max_gpus: 4,
    min_free_gib_floor: 16,
    supports_dynamic_gpu_borrow: true,
    supports_resume: true,
    borrow_min_free_large_gib: 12,
    borrow_min_free_small_gib: 8,
  }},
  supported_params: ["start_mode", "resume_run_id", "worker", "gpu_enabled", "gpus", "gpu_indices", "min_free_gib", "gpu_borrow_mode", "gpu_borrow_allow_idle_serving", "gpu_borrow_max_concurrent_jobs"],
  defaults: {{
    start_mode: "warm",
    resume_run_id: "",
    worker: "auto",
    gpu_enabled: true,
    gpus: 1,
    gpu_indices: "",
    min_free_gib: 16,
    gpu_borrow_mode: "dedicated",
    gpu_borrow_allow_idle_serving: false,
    gpu_borrow_max_concurrent_jobs: 1,
  }},
  startpoints: [{{ id: "sp1", label: "T0", min_free_gib: 16 }}],
  resumable_runs: [{{
    run_id: {json.dumps(rid)},
    phase: "exited",
    worker: "gpu16",
    label: "resumable-3",
    gpu_borrow_mode: "cpu_dynamic_borrow",
    gpu_borrow_allow_idle_serving: false,
    gpu_borrow_max_concurrent_jobs: 3,
  }}],
  dev_briefs: [],
}};
const st = createInitialLauncherState();
st.catalog = {{
  lines: [{{ id: "kaggle", label: "Kaggle", enabled: true }}],
  targets: [target],
  param_schema: [
    {{ key: "start_mode", label: "启动方式", group: "task_start", type: "select", default: "warm", tier: "essential" }},
    {{ key: "resume_run_id", label: "接续运行", group: "task_start", type: "select", default: "", tier: "essential" }},
    {{ key: "gpu_borrow_mode", label: "选卡与借卡模式", group: "compute_gpu", type: "select", default: "dedicated", tier: "essential" }},
    {{ key: "gpu_borrow_allow_idle_serving", label: "允许宽档共享拼卡", group: "compute_gpu", type: "boolean", default: false, tier: "essential" }},
    {{ key: "gpu_borrow_max_concurrent_jobs", label: "动态借卡并发任务数（多机多卡）", group: "compute_gpu", type: "number", default: 1, min: 1, max: 8, tier: "essential" }},
  ],
  param_groups: [{{ id: "compute_gpu", label: "机器与显卡", order: 3 }}],
  machines: {{ available: true, items: [] }},
}};
st.line = "kaggle";
st.targetId = target.id;
st.values = {{ ...target.defaults }};

st.overrides.resume_run_id = {json.dumps(rid)};
applyStartModePreset(st, target, "resume");
const box = {{ __lnBound: true, innerHTML: "", addEventListener() {{}} }};
renderLauncher(box, st, {{ applyHtml(c, h) {{ c.innerHTML = h; }} }}, Date.now() / 1000);
if (!box.innerHTML.includes("并发上限 <strong>3</strong> 任务")) {{
  throw new Error("resume UI did not sync to frozen concurrency 3");
}}
if (!box.innerHTML.includes('data-ln-borrow-concurrency="1" aria-label="动态借卡并发任务数（多机多卡）" disabled')) {{
  throw new Error("resume UI concurrency selector must be disabled/locked to frozen run");
}}
if (!box.innerHTML.includes('<option value="3" selected>3 任务（多机多卡并发）</option>')) {{
  throw new Error("resume UI dropdown did not select frozen value 3");
}}

// Explicit 1 override in resume mode is preserved in preflight payload (never dropped as falsy/default)
st.overrides.gpu_borrow_max_concurrent_jobs = 1;
const payload = buildPreflightPayload(st);
if (payload.overrides.gpu_borrow_max_concurrent_jobs !== 1) {{
  throw new Error("explicit concurrency=1 override must not be dropped from preflight payload");
}}
console.log("P1_4_FRONTEND_OK");
"""
    res2 = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"node failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    assert "P1_4_FRONTEND_OK" in res2.stdout
