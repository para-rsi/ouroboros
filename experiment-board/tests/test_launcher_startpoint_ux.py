"""Tests for the redesigned Launcher Startpoint & Inheritance UX and word_329 brief isolation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tests.test_launcher import _build_fixture_env


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEB_DIR = _REPO_ROOT / "web"


def test_catalog_startpoint_metadata_tree_source_and_word329_brief_isolation(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]

    # Add readonly mounts (public + carryover), t0_entry, fixed_split to Kaggle contract
    tdir: Path = fx["task_dir"]
    c_path = tdir / "kaggle_contract.json"
    c_doc = json.loads(c_path.read_text(encoding="utf-8"))
    c_doc["t0_entry"] = "baseline_model.ipynb"
    c_doc["fixed_split"] = "fixed_split.json"
    c_doc["readonly"] = {
        "ntl-public": str(tmp_path / "ro-public"),
        "ntl-history": str(tmp_path / "ro-history"),
        "ntl-prev-round": str(tmp_path / "ro-prev-round"),
    }
    c_path.write_text(json.dumps(c_doc), encoding="utf-8")

    # Add Darvin word_delivery vs word_329 briefs and verify strict token isolation
    darvin_out = mgr.darvin_output_root
    wd_brief_dir = darvin_out / "darvin-word-delivery-gen2-20261208-040000-r4champ" / "u-local"
    wd_brief_dir.mkdir(parents=True, exist_ok=True)
    (wd_brief_dir / "DEV_BRIEF_NEXT.md").write_text("# Word Delivery Brief\n", encoding="utf-8")

    w329_brief_dir = darvin_out / "darvin-word329-gen2-20261209-170031-25f6" / "u-local"
    w329_brief_dir.mkdir(parents=True, exist_ok=True)
    (w329_brief_dir / "DEV_BRIEF_NEXT.md").write_text("# Word 329 Brief\n", encoding="utf-8")

    # Ensure token sets are isolated
    w329_tokens = mgr._competition_tokens("word_329")
    assert "word_delivery" not in w329_tokens and "word-delivery" not in w329_tokens
    assert "word_329" in w329_tokens and "word329" in w329_tokens

    wd_briefs = mgr._discover_readonly_briefs("word_delivery", line="darvin")
    w329_briefs = mgr._discover_readonly_briefs("word_329", line="darvin")
    assert len(wd_briefs) == 1 and "darvin-word-delivery" in wd_briefs[0]["source_label"]
    assert len(w329_briefs) == 1 and "darvin-word329" in w329_briefs[0]["source_label"]
    assert all("DEV_BRIEF.md" not in b["label"] for b in wd_briefs + w329_briefs)

    # Check catalog startpoint additive fields & published TREE_NEXT source label
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True, gen2_runs=fx["gen2_runs"])
    ntl = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl["tree_available"] is False
    assert ntl["tree_source_label"] is None
    assert all("DEV_BRIEF.md" not in b["label"] for b in ntl["dev_briefs"])

    warm_sp = next(sp for sp in ntl["startpoints"] if sp["kind"] == "kaggle_task_contract")
    clean_sp = next(sp for sp in ntl["startpoints"] if sp["kind"] == "kaggle_clean_seed")
    assert warm_sp["t0_entry"] == "baseline_model.ipynb"
    assert warm_sp["fixed_split"] == "fixed_split.json"
    assert warm_sp["metric"] == "official_balanced_accuracy"
    assert warm_sp["readonly_mounts"] == ["ntl-history", "ntl-prev-round", "ntl-public"]
    assert warm_sp["stripped_carryover_mounts"] == []

    assert clean_sp["t0_entry"] == "baseline_model.ipynb"
    assert clean_sp["readonly_mounts"] == ["ntl-public"]
    assert clean_sp["stripped_carryover_mounts"] == ["ntl-history", "ntl-prev-round"]

    # Check schema group & plain-Chinese labels
    grp0 = next(g for g in cat["param_groups"] if g["id"] == "task_start")
    assert grp0["label"] == "任务标识与镜像"
    sp_param = next(p for p in cat["param_schema"] if p["key"] == "startpoint_id")
    assert sp_param["label"] == "初始代码与规则包"


def test_frontend_startpoint_panel_modes_preview_and_tree_linkage_via_node() -> None:
    launcher_url = (_WEB_DIR / "js" / "launcher.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";

class FakeElement {{
  constructor(attrs = {{}}, props = {{}}) {{
    this._attrs = attrs;
    Object.assign(this, props);
  }}
  matches(sel) {{
    if (sel === "[data-ln-input]") return Object.prototype.hasOwnProperty.call(this._attrs, "data-ln-input");
    return false;
  }}
  getAttribute(k) {{
    return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null;
  }}
}}
globalThis.Element = FakeElement;
globalThis.window = {{ scrollTo() {{}} }};

const {{
  STARTPOINT_PANEL_KEYS,
  applyStartModePreset,
  buildPreflightPayload,
  createInitialLauncherState,
  renderLauncher,
  renderStartpointPanel,
}} = await import({json.dumps(launcher_url)});

const kaggleTarget = {{
  id: "kaggle:enveda",
  line: "kaggle",
  name: "enveda",
  slug: "enveda",
  metric: "mrr25",
  tree_available: true,
  tree_source_label: "来自 gen2-enveda-180e/u-local/TREE_NEXT.md",
  capabilities: {{
    supports_greenfield: true,
    supports_resume: true,
    clean_startpoint_id: "clean:enveda-v3",
    warm_startpoint_id: "task:enveda-v3",
    resume_mode_label: "原地续跑 (--resume · 锁定原策略)",
  }},
  supported_params: [
    "start_mode", "startpoint_id", "resume_run_id", "dev_brief_id",
    "tree_enabled", "tree_writeback_enabled", "isolate_cache",
    "run_label", "seconds", "worker",
  ],
  defaults: {{
    start_mode: "warm",
    startpoint_id: "task:enveda-v3",
    resume_run_id: "gen2-enveda-1",
    dev_brief_id: "none",
    tree_enabled: true,
    tree_writeback_enabled: true,
    isolate_cache: false,
    run_label: "",
    seconds: 21600,
    worker: "auto",
  }},
  startpoints: [
    {{
      id: "task:enveda-v3",
      label: "enveda-v3（最新） · T0=0.623",
      kind: "kaggle_task_contract",
      startpoint_kind: "history_carryover",
      t0_entry: "enveda-0531.ipynb",
      t0_dev_score: 0.623,
      metric: "mrr25",
      fixed_split: "fixed_split.json",
      readonly_mounts: ["enveda-public", "enveda-history"],
      stripped_carryover_mounts: [],
      has_valid_seed: true,
      platform_submissions_disabled: false,
    }},
    {{
      id: "clean:enveda-v3",
      label: "空白起步骨架 · enveda",
      kind: "kaggle_clean_seed",
      startpoint_kind: "clean_skeleton",
      t0_entry: "enveda-0531.ipynb",
      t0_dev_score: null,
      metric: "mrr25",
      fixed_split: "fixed_split.json",
      readonly_mounts: ["enveda-public"],
      stripped_carryover_mounts: ["enveda-history"],
      has_valid_seed: true,
      platform_submissions_disabled: false,
    }},
  ],
  dev_briefs: [
    {{ id: "u-brief:1", label: "gen2-enveda-1 (2.0 KB · u-local/DEV_BRIEF_NEXT.md)", source_label: "gen2-enveda-1/u-local/DEV_BRIEF_NEXT.md" }},
  ],
  resumable_runs: [
    {{ run_id: "gen2-enveda-1", phase: "fault", worker: "gpu03", resume_kind: "inplace_resume", label: "gen2-enveda-1 (fault, gpu03 · 原地续跑)" }},
  ],
}};

const darvinNoTreeTarget = {{
  id: "darvin:obstacle270",
  line: "darvin",
  name: "obstacle270",
  slug: "obstacle270",
  metric: "dev_obstacle_f1_1m",
  tree_available: false,
  tree_source_label: null,
  capabilities: {{
    supports_greenfield: true,
    supports_resume: true,
    clean_startpoint_id: "darvin-clean:obstacle270",
    warm_startpoint_id: "darvin-default:obstacle270",
  }},
  supported_params: ["start_mode", "startpoint_id", "resume_run_id", "tree_enabled", "tree_writeback_enabled", "isolate_cache", "seconds"],
  defaults: {{ start_mode: "warm", startpoint_id: "darvin-default:obstacle270", resume_run_id: "", tree_enabled: false, tree_writeback_enabled: true, isolate_cache: false, seconds: 3600 }},
  startpoints: [
    {{ id: "darvin-default:obstacle270", label: "obstacle270 默认起点", kind: "darvin_default", startpoint_kind: "history_carryover", t0_entry: "dev", has_valid_seed: true }},
    {{ id: "darvin-clean:obstacle270", label: "obstacle270 空白骨架", kind: "darvin_clean_seed", startpoint_kind: "clean_skeleton", t0_entry: "candidate.json", has_valid_seed: true }},
  ],
  dev_briefs: [],
  resumable_runs: [],
}};

const paramSchema = [
  {{ key: "start_mode", label: "启动方式", group: "task_start", type: "select", default: "warm", tier: "essential", cli_flag: "startpoint.mode" }},
  {{ key: "startpoint_id", label: "初始代码与规则包", group: "task_start", type: "select", default: "", tier: "essential", cli_flag: "startpoint.startpoint_id" }},
  {{ key: "resume_run_id", label: "要接续的历史运行", group: "task_start", type: "select", default: "", tier: "essential", cli_flag: "startpoint.resume_run_dir" }},
  {{ key: "dev_brief_id", label: "带入单场复盘笔记", group: "task_start", type: "select", default: "none", tier: "essential", cli_flag: "startpoint.dev_brief_next_path" }},
  {{ key: "tree_enabled", label: "带入赛题长期经验树", group: "task_start", type: "boolean", default: true, tier: "essential", cli_flag: "startpoint.tree_enabled" }},
  {{ key: "tree_writeback_enabled", label: "完赛后更新经验树", group: "task_start", type: "boolean", default: true, tier: "standard", cli_flag: "startpoint.tree_writeback_enabled" }},
  {{ key: "isolate_cache", label: "屏蔽历史参考目录与旧缓存", group: "task_start", type: "boolean", default: false, tier: "standard", cli_flag: "startpoint.isolate_cache" }},
  {{ key: "run_label", label: "自定义轮次后缀", group: "task_start", type: "string", default: "", tier: "standard", cli_flag: "run_id" }},
  {{ key: "seconds", label: "运行时长", group: "time_budget", type: "number", default: 21600, tier: "essential", cli_flag: "--seconds" }},
  {{ key: "worker", label: "目标计算节点", group: "compute_gpu", type: "select", default: "auto", tier: "essential", cli_flag: "--worker" }},
];

const catalog = {{
  lines: [{{ id: "kaggle", label: "Kaggle 实盘", enabled: true }}, {{ id: "darvin", label: "Darvin 实盘", enabled: true }}],
  targets: [kaggleTarget, darvinNoTreeTarget],
  param_groups: [
    {{ id: "task_start", label: "任务标识与镜像", order: 1 }},
    {{ id: "time_budget", label: "时间与预算", order: 2 }},
    {{ id: "compute_gpu", label: "机器与显卡", order: 3 }},
  ],
  param_schema: paramSchema,
  view_presets: {{
    essential: ["start_mode", "startpoint_id", "resume_run_id", "dev_brief_id", "tree_enabled", "seconds", "worker"],
    standard: ["start_mode", "startpoint_id", "resume_run_id", "dev_brief_id", "tree_enabled", "tree_writeback_enabled", "isolate_cache", "run_label", "seconds", "worker"],
    all: paramSchema.map((p) => p.key),
  }},
}};

// 1. Warm mode rendering: shows Startpoint panel directly (no "覆盖此项"), hides resume_run_id, shows preview + tree source
const st = createInitialLauncherState();
st.catalog = catalog;
st.line = "kaggle";
st.targetId = "kaggle:enveda";
st.values = {{ ...kaggleTarget.defaults }};
st.view = {{ byLine: {{ kaggle: {{ preset: "essential", visibleKeys: null, savedViews: [], activeSavedViewId: null }}, darvin: {{ preset: "essential", visibleKeys: null, savedViews: [], activeSavedViewId: null }} }} }};

let renderedHtml = "";
const handlers = {{
  applyHtml: (_c, h) => {{ renderedHtml = h; }},
  rerender: () => {{ renderLauncher(container, st, handlers, 1796800000); }},
}};
const listeners = {{}};
const container = {{
  __lnDelegated: false,
  addEventListener: (ev, fn) => {{ listeners[ev] = fn; }},
  querySelector: (sel) => (sel === ".ln-page" ? {{}} : null),
}};

renderLauncher(container, st, handlers, 1796800000);
assert.match(renderedHtml, /起点与历史继承/);
assert.match(renderedHtml, /基于已有起点开新轮/);
assert.match(renderedHtml, /从零重跑（无历史）/);
assert.match(renderedHtml, /接续中断的运行/);
assert.match(renderedHtml, /enveda-0531\\.ipynb/);
assert.match(renderedHtml, /enveda-history/);
assert.match(renderedHtml, /来自 gen2-enveda-180e\\/u-local\\/TREE_NEXT\\.md/);
assert.match(renderedHtml, /可选 1 份/);
assert.doesNotMatch(renderedHtml, /data-ln-unlock="startpoint_id"/);
assert.doesNotMatch(renderedHtml, /data-ln-input="resume_run_id"/);
// No duplicate startpoint controls in lower form grid
const gridPart = renderedHtml.split('class="ln-groups-wrap"')[1] || "";
assert.doesNotMatch(gridPart, /data-ln-input="startpoint_id"/);
assert.doesNotMatch(gridPart, /data-ln-input="tree_enabled"/);

// 2. Greenfield mode: locks clean_skeleton, hides resume_run_id, shows stripped carryover mounts, active startpoint keys in payload
assert.equal(applyStartModePreset(st, kaggleTarget, "greenfield"), true);
const gfHtml = renderStartpointPanel(st, kaggleTarget);
assert.match(gfHtml, /从零重跑自动锁定空白骨架/);
assert.match(gfHtml, /已剥离 enveda-history/);
assert.doesNotMatch(gfHtml, /data-ln-input="resume_run_id"/);
const gfPayload = buildPreflightPayload(st);
assert.equal(gfPayload.overrides.start_mode, "greenfield");
assert.equal(gfPayload.overrides.startpoint_id, "clean:enveda-v3");
assert.ok(gfPayload.visible_keys.includes("tree_writeback_enabled"));
assert.ok(gfPayload.visible_keys.includes("isolate_cache"));
assert.ok(!gfPayload.visible_keys.includes("resume_run_id"));

// 3. Resume mode: auto-selects first resumable run, freezes startpoint/tree/isolate, includes resume_run_id in visible_keys
st.overrides.startpoint_id = "task:enveda-v3";
assert.equal(applyStartModePreset(st, kaggleTarget, "resume"), true);
assert.equal(st.overrides.resume_run_id, "gen2-enveda-1");
assert.equal(st.overrides.startpoint_id, undefined);
const resHtml = renderStartpointPanel(st, kaggleTarget);
assert.match(resHtml, /data-ln-input="resume_run_id"/);
assert.match(resHtml, /原配置已冻结锁定/);
const resPayload = buildPreflightPayload(st);
assert.ok(resPayload.visible_keys.includes("resume_run_id"));

// 4. Kaggle tree_enabled=false via change event does NOT clobber tree_writeback_enabled
assert.equal(applyStartModePreset(st, kaggleTarget, "warm"), true);
st.values.tree_writeback_enabled = true;
delete st.overrides.tree_writeback_enabled;
listeners.change({{
  target: new FakeElement({{ "data-ln-input": "tree_enabled", "data-ln-type": "boolean" }}, {{ checked: false }}),
}});
assert.equal(st.overrides.tree_enabled, false);
assert.equal(st.values.tree_writeback_enabled, true);
assert.equal(st.overrides.tree_writeback_enabled, undefined);

// 5. Darvin target without published tree disables tree_enabled checkbox, and turning tree_enabled off syncs writeback off
st.line = "darvin";
st.targetId = "darvin:obstacle270";
st.values = {{ ...darvinNoTreeTarget.defaults }};
st.overrides = {{}};
const darHtml = renderStartpointPanel(st, darvinNoTreeTarget);
assert.match(darHtml, /本赛题暂无已发布经验树/);
assert.match(darHtml, /data-ln-input="tree_enabled"[^>]*disabled/);
listeners.change({{
  target: new FakeElement({{ "data-ln-input": "tree_enabled", "data-ln-type": "boolean" }}, {{ checked: false }}),
}});
assert.equal(st.values.tree_writeback_enabled, false);

console.log("FRONTEND_STARTPOINT_UX_TESTS_OK");
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"node test failed: {res.stdout}\n{res.stderr}"
    assert "FRONTEND_STARTPOINT_UX_TESTS_OK" in res.stdout
