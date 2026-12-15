"""Offline coverage for Route B launch controls and preflight policy."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from board.launcher.host import _host_profile_payload
from tests.test_launcher import _build_fixture_env


_NTL = "kaggle:name-that-llm"
_PPT = "darvin:ppt322"
_DR_PROVIDERS = ["chatgpt_dr", "chatgpt_pro", "gemini_dr", "gemini_chat"]
_BATCH_PARAMS = {"batch_llm_endpoint", "batch_llm_model", "batch_llm_max_requests", "batch_llm_max_cost_usd"}


def _preflight(fx, target_id=_NTL, **overrides):
    return fx["mgr"].preflight(
        {"line": target_id.split(":")[0], "target_id": target_id, "overrides": overrides},
        machines=fx["machines"], cockpit_available=True, gen2_runs=fx["gen2_runs"],
    )


def _plan(fx, target_id=_NTL, **overrides):
    pf, error, code = _preflight(fx, target_id, **overrides)
    assert code == 200 and pf is not None, error
    return pf


def _catalog(fx):
    return fx["mgr"].get_catalog(gen2_runs=fx["gen2_runs"], machines=fx["machines"], cockpit_available=True)


def _target(catalog, target_id=_NTL):
    return next(target for target in catalog["targets"] if target["id"] == target_id)


def _checks(plan):
    return {c["id"]: c for c in plan["checks"]}


def test_tool_budgets_and_dr_allowlist(tmp_path):
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    catalog = _catalog(fx)
    schema = {p["key"]: p for p in catalog["param_schema"]}
    for key, values in {
        "l1_max_calls_per_run": (200, 0, 1000),
        "alt_worker_max_calls": (10, 1, 30),
        "dr_max_per_run": (10, 0, 50),
    }.items():
        assert (schema[key]["default"], schema[key]["min"], schema[key]["max"]) == values
        for target in catalog["targets"]:
            assert target["defaults"][key] == values[0]

    for key in ("dr_default_provider", "dr_allowed_providers"):
        assert [o["value"] for o in schema[key]["options"]] == _DR_PROVIDERS

    lp = _plan(fx)["launch_profile_preview"]
    assert lp["network"]["l1_search"]["max_calls_per_run"] == 200
    assert lp["alt_worker"]["max_calls_per_run"] == 10
    l3 = lp["network"]["l3_dr"]
    assert lp["network_research"]["l3_dr"] == l3
    assert l3["max_per_run"] == 10
    assert l3["default_provider"] == _DR_PROVIDERS[0]
    assert l3["allowed_providers"] == _DR_PROVIDERS
    assert l3["allow_follow_up"] is True

    assert _preflight(fx, _PPT, dr_allowed_providers=["gemini_chat"])[2] == 400
    for provider in _DR_PROVIDERS[:-1]:
        pf = _plan(fx, _PPT, dr_default_provider=provider, dr_allowed_providers=[provider], dr_allow_follow_up=False,
                   alt_worker_max_calls=30, dr_max_per_run=50, l1_max_calls_per_run=1000)
        profile = pf["launch_profile_preview"]
        l3 = profile["network"]["l3_dr"]
        assert (l3["default_provider"], l3["allowed_providers"], l3["allow_follow_up"]) == (provider, [provider], False)
        assert l3["max_per_run"] == 50
        assert profile["alt_worker"]["max_calls_per_run"] == 30
        assert profile["network"]["l1_search"]["max_calls_per_run"] == 1000

    for old, canonical in (("chatgpt", "chatgpt_dr"), ("gemini", "gemini_dr")):
        lp = _plan(fx, dr_default_provider=old, dr_allowed_providers=[old])["launch_profile_preview"]
        assert lp["network"]["l3_dr"]["default_provider"] == canonical
        assert lp["network"]["l3_dr"]["allowed_providers"] == [canonical]

    for bad in ("instant", "chatgpt_instant", "chatgpt_chat", "both"):
        for overrides in ({"dr_default_provider": bad}, {"dr_allowed_providers": [bad]}):
            pf, error, code = _preflight(fx, enable_dr=False, **overrides)
            assert pf is None and code == 400 and error.startswith("invalid_option:dr_")
    for allowed, error_expected in (
        ([], "dr_allowed_providers_requires_at_least_one"),
        (["gemini_chat"], "dr_default_provider_not_in_allowed_providers"),
    ):
        assert _preflight(fx, dr_allowed_providers=allowed) == (None, error_expected, 400)

    disabled = _plan(fx, enable_dr=False)
    assert disabled["launch_profile_preview"]["network"]["l3_dr"]["enabled"] is False
    assert {"dr_default_provider", "dr_allowed_providers", "dr_allow_follow_up", "dr_max_per_run",
            "dr_max_per_day", "dr_timeout", "dr_min_remaining"}.isdisjoint(
        p["key"] for p in disabled["resolved_params"]
    )


def test_ntl_submission_defaults_accounts_and_parallel_warning(tmp_path):
    fx = _build_fixture_env(tmp_path, main_account_in_platform=True)
    contract = fx["task_dir"] / "kaggle_contract.json"
    rules_path = fx["task_dir"] / "rules.md"
    doc = json.loads(contract.read_text())

    # 1. Unmigrated banned contract (even with legacy NTL round_id/reason) MUST stay banned fail-closed.
    doc.update(
        round_id="ntl-oot15-v2.1",
        platform_submissions_disabled=True,
        online_submit_allowed=False,
        enable_platform=False,
        platform_submissions_disabled_reason=(
            "Default online_submit=false for ntl-oot15-v2; requires explicit owner approval before enabling lilac1996."
        ),
    )
    contract.write_text(json.dumps(doc), encoding="utf-8")
    rules_path.write_text("Do not attempt platform writes until explicitly authorized by owner.", encoding="utf-8")
    banned_target = _target(_catalog(fx))
    assert banned_target["capabilities"]["platform_submissions_disabled"] is True
    assert banned_target["startpoints"][0]["test_pool"] is False
    assert _preflight(fx, enable_platform=True, submission_accounts=["aodiwang"])[2] == 400
    # Read-only / local eval mode continues to pass on banned contracts.
    ro_plan = _plan(fx)
    assert ro_plan["launch_profile_preview"]["submission"]["enabled"] is False
    assert ro_plan["launch_profile_preview"]["submission"]["accounts"] == []

    # 2. Migrated contract (explicitly lifts ban + clean rules.md) honors contract allowlist without expanding test_pool to type_c.
    doc.update(platform_submissions_disabled=False, online_submit_allowed=True, enable_platform=True)
    doc.pop("platform_submissions_disabled_reason", None)
    contract.write_text(json.dumps(doc), encoding="utf-8")
    rules_path.write_text("# Rules\nPure single-doc evaluation.\n", encoding="utf-8")
    policy = fx["mgr"].gen2_state_dir / fx["active_run_dir"].name / "LAUNCH_POLICY.json"
    policy.write_text(json.dumps({"submission": {"effective_enabled": True, "accounts": ["aodiwang"]}}))

    target = _target(_catalog(fx))
    assert target["defaults"]["enable_platform"] is False
    assert target["capabilities"]["platform_submissions_disabled"] is False
    assert target["startpoints"][0]["test_pool"] is False
    assert target["defaults"]["submission_accounts"] == []
    assert [a["account"] for a in target["account_pool"] if a["enabled"]] == [
        "aodiwang", "maqiancheng93", "lilac1996", "zhitaoz",
    ]
    assert target["account_pool"][0]["active_runs"] == [fx["active_run_dir"].name]
    default = _plan(fx)
    assert default["launch_profile_preview"]["submission"]["accounts"] == []
    assert default["launch_profile_preview"]["submission"]["enabled"] is False
    assert "parallel_submission_account" not in _checks(default)

    selected = _plan(fx, enable_platform=True, submission_accounts=["lilac1996", "aodiwang"])
    assert selected["launch_profile_preview"]["submission"]["accounts"] == ["lilac1996", "aodiwang"]
    warn = _checks(selected)["parallel_submission_account"]
    assert warn["status"] == "warn" and "aodiwang" in warn["detail"] and fx["active_run_dir"].name in warn["detail"]

    for overrides in ({"submission_accounts": []}, {"enable_platform": False}):
        sub = _plan(fx, **overrides)["launch_profile_preview"]["submission"]
        assert sub["enabled"] is False and sub["accounts"] == []

    denied = _plan(fx, enable_platform=True, submission_accounts=["zhitaoz"])
    assert denied["can_start"] is False and _checks(denied)["main_account_guard"]["status"] == "fail"

    # 3. shm_gib uses schema default (32) with no competition-name special-case (e.g. enveda).
    from board.launcher.schema import _PARAM_BY_KEY
    enveda_doc = {**doc, "competition": "enveda-CASMI26-molecule-id-mass-spectra", "round_id": "enveda-demo"}
    enveda_dir = fx["task_dir"].parent / "enveda-demo"
    enveda_dir.mkdir(parents=True, exist_ok=True)
    (enveda_dir / "kaggle_contract.json").write_text(json.dumps(enveda_doc), encoding="utf-8")
    (enveda_dir / "platform_config.json").write_text((fx["task_dir"] / "platform_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (enveda_dir / "rules.md").write_text("# Enveda Rules\n", encoding="utf-8")
    enveda_target = _target(_catalog(fx), "kaggle:enveda-CASMI26-molecule-id-mass-spectra")
    assert enveda_target["defaults"]["shm_gib"] == int(_PARAM_BY_KEY["shm_gib"]["default"]) == 32


def test_warm_brief_defaults_and_parallel_readonly_paths(tmp_path):
    fx = _build_fixture_env(tmp_path)
    root = fx["mgr"].kaggle_output_root

    def brief(run_id, stamp, report, t0=None):
        d = root / run_id / "u-local"
        d.mkdir(parents=True)
        (d / "PUBLISH_META.json").write_text(json.dumps({"run_id": run_id, "competition": "name-that-llm"}))
        (d / "U_REPORT.json").write_text(json.dumps({"run_id": run_id, **report}))
        if t0 is not None:
            (d / "T0_PROMOTION.json").write_text(json.dumps(t0))
        p = d / "DEV_BRIEF_NEXT.md"
        p.write_text("# Published brief\n")
        os.utime(p, (stamp, stamp))
        return p

    older = brief("gen2-ntl-older", 1796600000, {"status": "ok", "t0_promotion_action": "keep_t0"},
                  {"action": "keep_t0", "prior_t0": {"dev_score": 0.93}})
    brief("gen2-ntl-tied", 1796700000, {"status": "ok", "lockbox_score": 0.72})
    newest = brief("gen2-ntl-newest", 1796700000, {"status": "ok", "lockbox_score": 0.81})
    brief("gen2-ntl-blocked", 1796800000, {"status": "blocked", "lockbox_score": 0.99})
    target = _target(_catalog(fx))
    briefs = target["dev_briefs"]
    assert target["defaults"]["dev_brief_id"] == "none"
    assert _plan(fx)["launch_profile_preview"]["startpoint"]["dev_brief_next_path"] is None
    assert [Path(b["source_label"]).parts[0] for b in briefs] == [newest.parents[1].name, "gen2-ntl-tied", older.parents[1].name]
    assert "锁箱分 0.81" in briefs[0]["label"] and " UTC" in briefs[0]["label"] and " B" in briefs[0]["label"]
    assert "保留原 T0" in briefs[-1]["label"] and "T0 Dev 分 0.93" in briefs[-1]["label"]

    plans = [_plan(fx, dev_brief_id=briefs[0]["id"], worker="gpu03", gpu_indices=str(gpu)) for gpu in (5, 6)]
    profiles = [pf["launch_profile_preview"] for pf in plans]
    assert profiles[0]["run_dir"] != profiles[1]["run_dir"]
    assert all(lp["startpoint"]["dev_brief_next_path"] == str(newest) for lp in profiles)
    assert all(pf["can_start"] and not pf["tree_writeback_auto_downgraded"] for pf in plans)
    assert all(_checks(pf)["readonly_history_parallel"]["status"] == "pass" for pf in plans)
    assert _plan(fx, dev_brief_id=briefs[-1]["id"])["launch_profile_preview"]["startpoint"]["dev_brief_next_path"] == str(older)

    for overrides in ({"start_mode": "greenfield"}, {"dev_brief_id": "none"}):
        assert _plan(fx, **overrides)["launch_profile_preview"]["startpoint"]["dev_brief_next_path"] is None


def test_asset_and_batch_profile_controls_and_inactive_parameters(tmp_path):
    fx = _build_fixture_env(tmp_path)
    inactive = _plan(fx)
    lp = inactive["launch_profile_preview"]
    assert lp["asset_controls"] == {"automatic_enabled": False, "allow_remote_fetch": False}
    assert lp["batch_llm"] == {
        "enabled": False, "endpoint_url": "http://172.28.4.3:4000/v1/chat/completions",
        "model": "qwen4-35b-a3b", "api_key_file": "", "max_requests_per_run": 500,
        "max_tokens_per_run": 2000000, "max_cost_usd": 5.0, "max_concurrency": 4, "timeout_sec": 120,
    }
    assert (_BATCH_PARAMS | {"asset_auto_enabled", "asset_allow_remote_fetch"}).isdisjoint(
        p["key"] for p in inactive["resolved_params"]
    )

    (fx["task_dir"] / "asset_policy.json").write_text('{"approved": {}}')
    assert _target(_catalog(fx))["startpoints"][0]["asset_policy_available"] is True
    active = _plan(fx, asset_allow_remote_fetch=False)
    assert active["launch_profile_preview"]["asset_controls"] == {"automatic_enabled": True, "allow_remote_fetch": False}
    assert {"asset_auto_enabled", "asset_allow_remote_fetch"} <= {p["key"] for p in active["resolved_params"]}
    manual = _plan(fx, asset_auto_enabled=False)
    assert manual["launch_profile_preview"]["asset_controls"]["automatic_enabled"] is False
    assert "asset_allow_remote_fetch" not in {p["key"] for p in manual["resolved_params"]}

    enabled = _plan(fx, _NTL, batch_llm_enabled=True, batch_llm_max_requests=50000, batch_llm_max_cost_usd=0.1)
    lp = enabled["launch_profile_preview"]
    assert "asset_controls" in lp
    assert lp["batch_llm"]["enabled"] is True and lp["batch_llm"]["api_key_file"] == ""
    assert lp["batch_llm"]["max_requests_per_run"] == 50000
    assert lp["batch_llm"]["max_cost_usd"] == 0.1
    assert _BATCH_PARAMS <= {p["key"] for p in enabled["resolved_params"]}

    assert _preflight(fx, batch_llm_max_requests=50001)[2] == 400
    assert _preflight(fx, batch_llm_max_cost_usd=0.01)[2] == 400


def test_darvin_serializes_a_runner_payload_without_dropping_an_enabled_batch_request(tmp_path):
    fx = _build_fixture_env(tmp_path)
    disabled = _plan(fx, _PPT)["launch_profile_preview"]
    assert "batch_llm" not in disabled
    wire = _host_profile_payload(disabled)
    assert "network" not in wire and "batch_llm" not in wire
    assert wire["network_research"] == disabled["network"]
    assert _preflight(fx, _PPT, batch_llm_enabled=True)[2] == 400
    enabled = dict(disabled, batch_llm={"enabled": True})
    assert _host_profile_payload(enabled)["batch_llm"] == enabled["batch_llm"]


def test_launcher_controls_have_live_frontend_linkage(tmp_path):
    fx = _build_fixture_env(tmp_path)
    (fx["task_dir"] / "asset_policy.json").write_text('{"approved": {}}')
    url = (Path(__file__).resolve().parents[1] / "web/js/launcher.js").as_uri()
    script = """
import assert from "node:assert/strict";
const [moduleUrl, catalogJson] = process.argv.slice(2);
const { buildPreflightPayload, createInitialLauncherState, renderLauncher } = await import(moduleUrl);
class FakeElement {
  constructor(attrs, props) { this.attrs = attrs; Object.assign(this, props); }
  matches(sel) { return Object.hasOwn(this.attrs, sel.slice(1, -1)); }
  getAttribute(key) { return this.attrs[key] ?? null; }
}
globalThis.Element = FakeElement;
const state = createInitialLauncherState();
state.catalog = JSON.parse(catalogJson);
state.line = "kaggle";
state.targetId = "kaggle:name-that-llm";
const target = state.catalog.targets.find(t => t.id === state.targetId);
state.values = { ...target.defaults };
state.view = { byLine: { kaggle: { preset: "all", visibleKeys: null, savedViews: [] } } };
const listeners = {};
const container = {
  addEventListener: (event, handler) => { listeners[event] = handler; },
  querySelector: (selector) => selector === ".ln-page" ? {} : null,
};
let html = "";
const handlers = {
  applyHtml: (_, content) => { html = content; },
  rerender: () => renderLauncher(container, state, handlers, 1796800000),
};
const change = (attrs, props) => listeners.change({ target: new FakeElement(attrs, props) });
const toggleParam = (key, checked) =>
  change({ "data-ln-input": key, "data-ln-type": "boolean" }, { checked });
const toggleProvider = (key, checked) => change({ "data-ln-toggle-dr-provider": key }, { checked });

handlers.rerender();
assert.doesNotMatch(html, /data-ln-input="enable_platform"[^>]*checked/);
assert.match(html, /data-ln-input="alt_worker_enabled"[^>]*checked/);
assert.doesNotMatch(html, /data-ln-toggle-acct="aodiwang"[^>]*checked/);
assert.match(html, /data-ln-toggle-acct="zhitaoz"/);
assert.doesNotMatch(html, /option[^>]*value="(?:chatgpt_)?instant"/i);
assert.match(html, /data-ln-input="asset_allow_remote_fetch"[^>]*checked/);
assert.doesNotMatch(html, /data-ln-input="batch_llm_model"/);

toggleProvider("chatgpt_dr", false);
assert.equal(buildPreflightPayload(state).overrides.dr_default_provider, "chatgpt_pro");
toggleProvider("gemini_dr", false);
toggleProvider("gemini_chat", false);
toggleProvider("chatgpt_pro", false);
assert.deepEqual(buildPreflightPayload(state).overrides.dr_allowed_providers, ["chatgpt_pro"]);
assert.match(html, /至少保留一个 L3 调研通道/);
change({ "data-ln-input": "dr_default_provider", "data-ln-type": "select" }, { value: "gemini_chat" });
assert.deepEqual(buildPreflightPayload(state).overrides.dr_allowed_providers, ["chatgpt_pro", "gemini_chat"]);
toggleParam("enable_dr", false);
assert.doesNotMatch(html, /data-ln-toggle-dr-provider/);

toggleParam("enable_platform", false);
assert.equal(buildPreflightPayload(state).overrides.enable_platform, false);
toggleParam("asset_auto_enabled", false);
assert.doesNotMatch(html, /data-ln-input="asset_allow_remote_fetch"/);
toggleParam("batch_llm_enabled", true);
assert.match(html, /data-ln-unlock="batch_llm_model"/);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-", url, json.dumps(_catalog(fx), ensure_ascii=False)],
        input=script, text=True, capture_output=True, timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
