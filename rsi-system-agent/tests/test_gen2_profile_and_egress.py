"""Comprehensive tests for Item #122 Stage 1:
- Unified gen2-profile/v1 schema, purity_tag, task timeouts, DEV_BRIEF.md redline
- egress_gate P0 fail-closed allowlist, default telemetry blocklist, custom proxy_url, private-IP & DNS fail-closed
- DisabledDRAdapter (zero /health probes), LAUNCH_POLICY.json resume drift rejection, BoundedWebSearch
- Dynamic OPENING.md rendering & exact parity with --preflight-only opening_md_preview
- Greenfield physical isolation & parallel TREE.md anti-dual-write
- Kaggle multi-account ordered fallback & main account zhitaoz explicit ack gate
"""

from __future__ import annotations

from dataclasses import asdict
import ipaddress
import json
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import urllib.request

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops import run_preflight, run_routing
from integrations.gen2_thin.deep_research import DeepResearchError, DisabledDRAdapter
from integrations.gen2_thin.egress_gate import (
    DEFAULT_BLOCKED_DOMAINS,
    DEFAULT_DIRECT_DOMAINS,
    EgressGate,
    parse_proxy_url,
    resolve_route,
)
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.platform import Submissions
from integrations.gen2_thin.profile import (
    SCHEMA_VERSION,
    filter_greenfield_readonly,
    parse_profile,
    resolve_task_timeouts,
    validate_dev_brief_next_path,
    validate_resume_policy,
    validate_submission_accounts,
)
from integrations.gen2_thin.service import Host
from scripts import gen2_run
from test_gen2_thin_ops import fixture_task


def _base_kaggle_profile(**overrides) -> dict:
    doc = {
        "schema_version": SCHEMA_VERSION,
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "google-verifiable-quantum-circuit-compilation",
            "contract_path": "/tmp/fake/kaggle_contract.json",
            "platform_config_path": "/tmp/fake/platform_config.json",
            "rules_path": "/tmp/fake/rules.md",
        },
        "startpoint": {
            "mode": "greenfield",
            "startpoint_id": None,
            "startpoint_path": None,
            "resume_run_dir": None,
            "tree_enabled": False,
            "tree_path": None,
            "tree_writeback_enabled": False,
            "dev_brief_next_path": None,
            "isolate_cache": True,
        },
        "resources": {
            "worker": "gpu16",
            "gpu_enabled": True,
            "gpus": 1,
            "gpu_indices": None,
            "min_free_gib": 16.0,
            "cpus": 16,
            "memory_gib": 64,
            "shm_gib": 16,
            "pids": 1024,
            "image_profile": "full",
            "frozen_snapshot": False,
        },
        "timing_budget": {
            "seconds": 3600,
            "seal_buffer": 600,
            "early_finish": "deny",
        },
        "model_routing": {
            "auth_mode": "subscription",
            "model": "gpt-6.2-astra",
            "thinking": "high",
            "subagent_enabled": False,
        },
        "network_research": {
            "l1_search": {"enabled": True, "max_calls_per_run": 30, "search_env_file": "/tmp/fake/search.env"},
            "l2_egress": {"enabled": False, "allowed_domains": [], "blocked_domains": []},
            "l3_dr": {"enabled": False},
        },
        "submission": {
            "enabled": True,
            "accounts": ["maqiancheng93", "aodiwang"],
            "allow_main_account_explicit_ack": False,
        },
        "post_run": {
            "auto_u_local": True,
            "update_tree_if_uncontested": True,
            "notify_on_complete": True,
        },
    }
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(doc.get(key), dict):
            doc[key] = {**doc[key], **val}
        else:
            doc[key] = val
    return doc


# ==============================================================================
# 1. Profile Schema, Purity Tags, Timeouts & DEV_BRIEF.md Hard Redline
# ==============================================================================

def test_profile_schema_defaults_timeouts_and_strict_fail_closed():
    parsed = parse_profile(_base_kaggle_profile())
    assert parsed["schema_version"] == "gen2-profile/v1"
    assert parsed["line"] == "kaggle-live"
    assert parsed["purity_tag"] == "greenfield_pure"
    # Empirical task-level timeout table: Quantum gets 1200s (never blind CLI default 600s)
    assert parsed["timing_budget"]["score_timeout"] == 1200
    assert parsed["timing_budget"]["delivery_timeout"] == 120
    # Default quota_limit=0 (429-only subscription quota handling)
    assert parsed["model_routing"]["quota_limit"] == 0.0
    # L1 enabled, L2 disabled, L3 DisabledDRAdapter
    assert parsed["network_research"]["l1_search"]["enabled"] is True
    assert parsed["network_research"]["l2_egress"]["enabled"] is False
    assert parsed["network_research"]["l3_dr"]["adapter"] == "DisabledDRAdapter"
    assert "mobile.events.data.microsoft.com" in parsed["network_research"]["l2_egress"]["effective_blocked_domains"]

    # Enveda & NTL empirical timeouts
    assert resolve_task_timeouts("enveda-CASMI26-molecule-id-mass-spectra")["score_timeout"] == 900
    assert resolve_task_timeouts("name-that-llm")["score_timeout"] == 900

    # Unknown top-level key rejected
    bad_top = _base_kaggle_profile()
    bad_top["surprise_field"] = 123
    with pytest.raises(ValueError, match="unknown field"):
        parse_profile(bad_top)

    # Unknown nested key rejected
    bad_nested = _base_kaggle_profile(startpoint={"bogus_key": True})
    with pytest.raises(ValueError, match="unknown field"):
        parse_profile(bad_nested)

    # Missing required block rejected
    missing = _base_kaggle_profile()
    del missing["submission"]
    with pytest.raises(ValueError, match="missing required"):
        parse_profile(missing)

    # Wrong schema_version rejected
    with pytest.raises(ValueError, match="unsupported schema_version"):
        parse_profile(_base_kaggle_profile(schema_version="gen2-profile/v99"))

    # Bool masquerading as int rejected
    with pytest.raises(ValueError, match="must be an integer"):
        parse_profile(_base_kaggle_profile(timing_budget={"seconds": True, "seal_buffer": 600}))

    # L2 egress enabled with empty allowed_domains rejected fail-closed
    with pytest.raises(ValueError, match="non-empty allowed_domains"):
        parse_profile(_base_kaggle_profile(network_research={
            "l1_search": {"enabled": True},
            "l2_egress": {"enabled": True, "allowed_domains": []},
            "l3_dr": {"enabled": False},
        }))


def test_purity_tag_greenfield_pure_vs_custom_hybrid_vs_warm_and_dev_brief_redline():
    # Pure greenfield (including optional clean skeleton)
    p_pure = parse_profile(_base_kaggle_profile())
    assert p_pure["purity_tag"] == "greenfield_pure"
    assert p_pure["warnings"] == []

    p_skel = parse_profile(_base_kaggle_profile(startpoint={
        "startpoint_path": "/mnt/zt/disk4/clean-skeleton",
        "startpoint_kind": "clean_skeleton",
    }))
    assert p_skel["purity_tag"] == "greenfield_pure"

    # Greenfield downgraded to custom_hybrid when user re-attaches TREE.md, DEV_BRIEF_NEXT, old candidate, or isolate_cache=False
    for tweak, expected_reason in [
        ({"tree_enabled": True, "tree_path": "/tmp/TREE.md"}, "tree_attached"),
        ({"dev_brief_next_path": "/tmp/DEV_BRIEF_NEXT.md"}, "dev_brief_next_attached"),
        ({"startpoint_path": "/mnt/zt/disk4/prior-r16/cand"}, "historical_startpoint_attached"),
        ({"isolate_cache": False}, "isolate_cache=false"),
    ]:
        p_hyb = parse_profile(_base_kaggle_profile(startpoint=tweak))
        assert p_hyb["purity_tag"] == "custom_hybrid"
        assert any("custom_hybrid" in w and expected_reason in w for w in p_hyb["warnings"])

    # Warm carryover
    p_warm = parse_profile(_base_kaggle_profile(startpoint={
        "mode": "warm",
        "tree_enabled": True,
        "tree_path": "/tmp/TREE.md",
        "tree_writeback_enabled": False,
        "dev_brief_next_path": "/tmp/DEV_BRIEF_NEXT.md",
        "isolate_cache": False,
    }))
    assert p_warm["purity_tag"] == "warm_carryover"

    # Resume requires resume_run_dir
    with pytest.raises(ValueError, match="resume_run_dir"):
        parse_profile(_base_kaggle_profile(startpoint={"mode": "resume", "resume_run_dir": None}))
    p_res = parse_profile(_base_kaggle_profile(startpoint={"mode": "resume", "resume_run_dir": "/mnt/zt/disk4/run-1"}))
    assert p_res["purity_tag"] == "resume"

    # HARD REDLINE: contract DEV_BRIEF.md rejected in ALL modes
    for mode in ("warm", "greenfield", "resume"):
        sp = {"mode": mode, "dev_brief_next_path": "/home/zengzhitao/.local/state/gen2-tasks/quantum-r16b/DEV_BRIEF.md"}
        if mode == "resume":
            sp["resume_run_dir"] = "/mnt/zt/disk4/run-1"
        with pytest.raises(ValueError, match="contract_dev_brief_forbidden"):
            parse_profile(_base_kaggle_profile(startpoint=sp))

    # Only None or DEV_BRIEF_NEXT.md allowed
    assert validate_dev_brief_next_path(None) is None
    assert validate_dev_brief_next_path("/tmp/outer-u/DEV_BRIEF_NEXT.md") == "/tmp/outer-u/DEV_BRIEF_NEXT.md"
    with pytest.raises(ValueError, match="contract_dev_brief_forbidden"):
        validate_dev_brief_next_path("/tmp/task/DEV_BRIEF.md")
    with pytest.raises(ValueError, match="DEV_BRIEF_NEXT.md"):
        validate_dev_brief_next_path("/tmp/task/other_brief.md")

    # Greenfield readonly mount filter strips carryover/pre-pause mounts
    kept, excluded = filter_greenfield_readonly({
        "quantum-public": "/mnt/zt/disk4/quantum-public-r16",
        "r16-pre-pause-work": "/mnt/zt/disk4/quantum-r16-pre-pause-work",
        "ntl-r6e-carryover": "/mnt/zt/disk4/ntl-r6e-carryover",
    })
    assert list(kept.keys()) == ["quantum-public"]
    assert set(excluded) == {"r16-pre-pause-work", "ntl-r6e-carryover"}


# ==============================================================================
# 2. egress_gate P0 Security Boundary Closure
# ==============================================================================

def test_egress_gate_fail_closed_allowlist_telemetry_private_ip_dns_and_proxy_url(tmp_path):
    global_resolve = lambda host, port, **kw: [(None, None, None, None, ("104.18.26.120", 0))]
    dns_fail = lambda host, port, **kw: (_ for _ in ()).throw(OSError("DNS lookup failed"))
    dns_empty = lambda host, port, **kw: []

    # 1. Empty or None allowed_domains MUST fail closed
    for empty_allow in (None, (), []):
        with pytest.raises(PermissionError, match="refused"):
            resolve_route("pypi.org", 443, allowed_domains=empty_allow, resolve=global_resolve)

    # 2. Built-in default telemetry blocklist blocks onnxruntime telemetry EVEN IF allowlisted
    assert "mobile.events.data.microsoft.com" in DEFAULT_BLOCKED_DOMAINS
    with pytest.raises(PermissionError, match="blocked"):
        resolve_route(
            "mobile.events.data.microsoft.com",
            443,
            allowed_domains=("mobile.events.data.microsoft.com", "*.microsoft.com"),
            resolve=global_resolve,
        )

    # 3. Private / loopback / link-local / metadata / ULA / CGNAT literal IPs & DNS answers refused
    private_ips = (
        "127.0.0.1", "127.1.2.3",
        "10.0.0.1", "10.255.255.254",
        "172.16.0.1", "172.31.255.254",
        "192.168.0.1", "192.168.1.100",
        "169.254.169.254", "100.64.0.1",
        "::1", "fc00::1", "fd12:3456::1", "fe80::1", "::ffff:127.0.0.1",
    )
    for bad_ip in private_ips:
        with pytest.raises(PermissionError):
            resolve_route(bad_ip, 443, allowed_domains=(bad_ip,), resolve=global_resolve)
        rebind = lambda host, port, _ip=bad_ip, **kw: [(None, None, None, None, (_ip, 0))]
        with pytest.raises(PermissionError):
            resolve_route("pypi.org", 443, allowed_domains=("pypi.org",), resolve=rebind)

    # 4. DNS OSError or empty DNS answer MUST fail closed (never forward unverified host to upstream proxy!)
    with pytest.raises(PermissionError, match="DNS"):
        resolve_route("pypi.org", 443, allowed_domains=("pypi.org",), resolve=dns_fail)
    with pytest.raises(PermissionError, match="DNS"):
        resolve_route("mirrors.tuna.tsinghua.edu.cn", 443, allowed_domains=("mirrors.tuna.tsinghua.edu.cn",), resolve=dns_fail)
    with pytest.raises(PermissionError):
        resolve_route("pypi.org", 443, allowed_domains=("pypi.org",), resolve=dns_empty)

    # 5. Valid allowlisted public domain passes after global DNS verification
    r_ok = resolve_route("pypi.org", 443, allowed_domains=("pypi.org",), resolve=global_resolve)
    assert r_ok.mode == "proxy_17891" and r_ok.host == "pypi.org"

    # 6. Custom upstream proxy_url validation
    assert parse_proxy_url("http://127.0.0.1:17891") == ("http", "127.0.0.1", 17891)
    assert parse_proxy_url("https://proxy.example.com:8443") == ("https", "proxy.example.com", 8443)
    for bad_url in (
        "",
        "socks5://127.0.0.1:1080",
        "ftp://127.0.0.1:21",
        "http://127.0.0.1",  # missing port
        "http://127.0.0.1:17890",  # reserved for Codex
        "http://127.0.0.1:17891\r\nX-Inject: 1",  # CRLF injection
        "http://127.0.0.1:17891 /path",  # whitespace
        "http://user:pass@127.0.0.1:17891",  # embedded credentials
        "http://127.0.0.1:17891/path",  # path
    ):
        with pytest.raises(ValueError):
            parse_proxy_url(bad_url)

    # 7. EgressGate live socket test: empty domains -> 403, telemetry domain -> 403, custom proxy_url stored cleanly
    with tempfile.TemporaryDirectory(prefix="g2e-p0-", dir="/tmp") as sdir:
        esock = Path(sdir) / "egress.sock"
        gate = EgressGate(
            esock,
            domains=[],
            proxy_url="http://127.0.0.1:17891",
            denied=frozenset(),
            resolve=global_resolve,
            audit_log=tmp_path / "audit.jsonl",
        )
        assert gate.proxy_url == "http://127.0.0.1:17891"
        assert "mobile.events.data.microsoft.com" in gate.blocked_domains
        with serve(gate):
            with socket.socket(socket.AF_UNIX) as cs:
                cs.connect(str(esock))
                cs.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
                resp = cs.recv(1024).decode("utf-8")
                assert resp.startswith("HTTP/1.1 403")


def test_egress_disabled_by_default_no_socket_in_launch_controls():
    _, args = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live"])
    controls = gen2_run.resolve_launch_controls(args)
    assert controls["network_research"]["l2_egress"]["enabled"] is False
    assert controls["network_research"]["l2_egress"]["socket_created"] is False


@pytest.fixture
def live_kaggle_launch(tmp_path, monkeypatch):
    monkeypatch.setattr("integrations.gen2_ops.control_plane.current_host", lambda: "gpu16")
    binding = fixture_task(tmp_path)
    binding.root.chmod(0o700)
    budget = gen2_run.fixture_budget()
    contract = {
        **asdict(binding.task), "online_tools": ["web_search"], "auth_mode": "subscription",
        "pi_api": "openai-responses", "env_root": str(gen2_run.LOCAL / "item256-test-env"),
        "model_budget": budget, "model": budget["pricing"]["model"],
        "context_window": budget["pricing"]["context_window"],
    }
    contract_path = tmp_path / "contract.json"
    rules_path = tmp_path / "rules.md"
    platform_path = tmp_path / "platform.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    rules_path.write_text("# Fixture competition rules\n", encoding="utf-8")
    platform_path.write_text(json.dumps({"allowed_accounts": ["approved-test"], "allow_test_account_final": True}), encoding="utf-8")
    for path in (contract_path, rules_path, platform_path):
        path.chmod(0o600)

    profile = _base_kaggle_profile(
        target={"competition_or_board": "contest", "contract_path": str(contract_path),
                "platform_config_path": str(platform_path), "rules_path": str(rules_path)},
        startpoint={"mode": "warm", "isolate_cache": False},
        model_routing={"model": contract["model"]},
        network_research={"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}},
        submission={"enabled": False, "accounts": []},
        alt_worker={"enabled": False},
    )
    argv = [
        "--task", "kaggle", "--mode", "live", "--kaggle-contract", str(contract_path),
        "--rules", str(rules_path), "--auth-mode", "subscription", "--disable-dr", "--no-alt-worker",
        "--run-dir", str(tmp_path / "never-created-run"),
    ]
    return profile, argv


def test_live_cli_requires_both_network_controls_before_preflight_or_launch(live_kaggle_launch, monkeypatch, capsys):
    _, argv = live_kaggle_launch
    _, args = gen2_run.parse_and_validate_args([*argv, "--preflight-only"])
    out = gen2_run.preflight_only(args)
    assert out["ok"] is False
    assert any("--search-env-file" in error and "24020" in error for error in out["errors"])
    assert any("--egress-allow-public" in error and "24020" in error for error in out["errors"])

    def unexpected_snapshot(*args, **kwargs):
        pytest.fail("live launch reached snapshot creation")

    monkeypatch.setattr(gen2_run, "create_host_snapshot", unexpected_snapshot)
    monkeypatch.setattr(sys, "argv", ["gen2_run.py", *argv, "--frozen-snapshot"])
    with pytest.raises(SystemExit) as exc:
        gen2_run.main()
    assert exc.value.code == 1
    assert "--disable-egress" in capsys.readouterr().err
    assert not args.run_dir.exists()


def test_live_cli_can_explicitly_disable_search_and_egress(live_kaggle_launch):
    _, argv = live_kaggle_launch
    _, args = gen2_run.parse_and_validate_args([*argv, "--disable-search", "--disable-egress", "--preflight-only"])
    out = gen2_run.preflight_only(args)
    assert out["ok"] is True, out["errors"]
    network = out["resolved_policy"]["network_research"]
    assert network["l1_search"]["effective_enabled"] is False
    assert network["l2_egress"]["enabled"] is False


def test_live_profile_requires_search_env_file_when_enabled(live_kaggle_launch, tmp_path):
    profile, _ = live_kaggle_launch
    profile["network_research"]["l1_search"] = {"enabled": True}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    _, args = gen2_run.parse_and_validate_args(["--profile", str(path), "--preflight-only"])
    out = gen2_run.preflight_only(args)
    assert out["ok"] is False
    assert any("search_env_file is missing" in error for error in out["errors"])


def test_profile_asset_policy_uses_cli_validation_and_frozen_contents(live_kaggle_launch, tmp_path):
    profile, _ = live_kaggle_launch
    policy_path = tmp_path / "asset_policy.json"
    profile["asset_policy"] = str(policy_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    _, args = gen2_run.parse_and_validate_args(["--profile", str(profile_path), "--preflight-only"])
    assert args.asset_policy == policy_path
    missing = gen2_run.preflight_only(args)
    assert not missing["ok"] and "asset_policy invalid" in missing["errors"][0]

    contents = {"approved": {}, "denied": ["unapproved-fixture"]}
    policy_path.write_text(json.dumps(contents), encoding="utf-8")
    policy_path.chmod(0o644)
    public = gen2_run.preflight_only(args)
    assert not public["ok"] and "private_env_file_unavailable" in public["errors"][0]

    policy_path.chmod(0o600)
    out = gen2_run.preflight_only(args)
    assert out["ok"] is True, out["errors"]
    receipt = gen2_run.frozen_policy(args, tmp_path, resume=False, resolved_vision=False)
    assert out["resolved_policy"]["asset_policy"] == receipt["asset_policy"] == {
        "enabled": True, "asset_policy_path": str(policy_path),
    }
    assert receipt["assets"] == contents


def test_automatic_assets_preflight_preview_is_live_and_shared_only(live_kaggle_launch, tmp_path, monkeypatch):
    profile, argv = live_kaggle_launch
    policy_path = tmp_path / "asset_policy.json"
    policy_path.write_text(json.dumps({"automatic": {"enabled": True, "classes": {"model": {}}}}))
    policy_path.chmod(0o600)
    _, args = gen2_run.parse_and_validate_args([
        *argv, "--asset-policy", str(policy_path), "--disable-search", "--disable-egress", "--preflight-only",
    ])
    blocked = gen2_run.preflight_only(args)
    assert any("automatic assets require" in error for error in blocked["errors"])
    monkeypatch.setattr(run_preflight, "is_shared_disk_path", lambda path, **_: path == args.run_dir)
    prepared = gen2_run.preflight_only(args)
    assert prepared["ok"], prepared["errors"]
    assert prepared["resolved_policy"]["asset_policy"]["automatic"] is True
    assert any(mount["container_path"] == "/assets" for mount in prepared["mounted_readonly_files"])
    assert "--kaggle-ref" in prepared["opening_md_preview"]
    assert not (args.run_dir / "_asset_delivery").exists()

    args._profile = {**parse_profile(profile), "line": "rsi-research"}
    closed = gen2_run.resolve_launch_controls(args)
    assert closed["automatic_asset_rules"] is None and not closed["asset_enabled"]


def test_profile_final_override_keeps_mid_authorized(live_kaggle_launch, tmp_path):
    profile, _ = live_kaggle_launch
    profile["submission"].update(enabled=True, accounts=["approved-test"])
    path = tmp_path / "profile.json"

    def preflight_platform():
        path.write_text(json.dumps(profile), encoding="utf-8")
        _, args = gen2_run.parse_and_validate_args(["--profile", str(path), "--preflight-only"])
        out = gen2_run.preflight_only(args)
        assert out["ok"] is True, out["errors"]
        return out["resolved_policy"]["platform_policy"]

    assert preflight_platform()["final_allowed"] is True
    profile["submission"]["allow_test_account_final"] = False
    policy = preflight_platform()
    assert policy["mid_allowed"] is True and policy["final_allowed"] is False


# ==============================================================================
# 3. DisabledDRAdapter + LAUNCH_POLICY.json Resume Drift + BoundedWebSearch
# ==============================================================================

def test_disabled_dr_adapter_never_touches_health_and_blocks_submits(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("DisabledDRAdapter must NEVER probe HTTP /health")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)

    run = tmp_path / "run"
    priv = tmp_path / "priv"
    run.mkdir()
    priv.mkdir(mode=0o700)
    dr = DisabledDRAdapter(run, priv, reason="l3_dr_disabled_by_launch_policy")
    assert dr.enabled is False
    assert dr.gateway_health_url is None
    assert dr.list_jobs()["enabled"] is False
    assert dr.list_jobs()["jobs"] == []

    with pytest.raises(DeepResearchError) as exc_info:
        dr.submit("quantum compilation survey")
    assert exc_info.value.error_code == "dr_disabled"
    assert exc_info.value.http_status == 403

    # Wired into Host: dispatch("dr.submit") returns clean 403 structured error without probing /health
    dummy_evals = SimpleNamespace(rows=lambda: [], status=lambda cid: {})
    dummy_submit = SimpleNamespace(status=lambda: {"jobs": [], "circuit_breaker": {"open": False}}, bridge=None)
    dummy_assets = SimpleNamespace(search=lambda q: {"matches": 0})
    host = Host(run, priv, dummy_evals, dummy_submit, dummy_assets, time.time() + 3600, 1, live=True, dr=dr)
    res = host.dispatch("dr.submit", {"topic": "anything", "provider": "auto"})
    assert res["ok"] is False and res["error_code"] == "dr_disabled" and res["http_status"] == 403
    dr.close()


def test_launch_policy_freeze_and_resume_drift_rejection(tmp_path):
    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)

    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json.dumps(_base_kaggle_profile()), encoding="utf-8")
    _, args1 = gen2_run.parse_and_validate_args(["--profile", str(prof_path)])
    pol1 = gen2_run.frozen_policy(args1, priv, resume=False, resolved_vision=True)
    assert (priv / "LAUNCH_POLICY.json").is_file()
    assert pol1["sockets"]["egress_sock"] is False
    assert pol1["adapters"]["l3_dr"] == "DisabledDRAdapter"
    assert pol1["submission"]["accounts"] == ["maqiancheng93", "aodiwang"]

    # Identical resume profile succeeds (transition from greenfield -> resume allowed)
    prof_resume = _base_kaggle_profile(startpoint={
        "mode": "resume",
        "resume_run_dir": str(tmp_path / "run-1"),
    })
    res_path = tmp_path / "profile_resume.json"
    res_path.write_text(json.dumps(prof_resume), encoding="utf-8")
    _, args_res = gen2_run.parse_and_validate_args(["--profile", str(res_path)])
    gen2_run.frozen_policy(args_res, priv, resume=True, resolved_vision=True)

    # Drifted resume profiles MUST fail closed
    for label, override in [
        ("l3_dr_enabled", {"network_research": {"l1_search": {"enabled": True, "max_calls_per_run": 30, "search_env_file": "/tmp/fake/search.env"}, "l2_egress": {"enabled": False}, "l3_dr": {"enabled": True, "max_per_run": 5}}}),
        ("l2_egress_enabled", {"network_research": {"l1_search": {"enabled": True, "max_calls_per_run": 30, "search_env_file": "/tmp/fake/search.env"}, "l2_egress": {"enabled": True, "allowed_domains": ["pypi.org"]}, "l3_dr": {"enabled": False}}}),
        ("accounts_changed", {"submission": {"enabled": True, "accounts": ["aodiwang"], "allow_main_account_explicit_ack": False}}),
        ("quota_limit_changed", {"model_routing": {"quota_limit": 90}}),
        ("timeout_changed", {"timing_budget": {"seconds": 3600, "seal_buffer": 600, "early_finish": "deny", "score_timeout": 600}}),
        ("tree_writeback_changed", {"startpoint": {"mode": "resume", "resume_run_dir": str(tmp_path / "run-1"), "tree_writeback_enabled": True}}),
    ]:
        drifted = _base_kaggle_profile(**override)
        if "mode" not in drifted["startpoint"] or drifted["startpoint"]["mode"] != "resume":
            drifted["startpoint"]["mode"] = "resume"
            drifted["startpoint"]["resume_run_dir"] = str(tmp_path / "run-1")
        dp = tmp_path / f"drift_{label}.json"
        dp.write_text(json.dumps(drifted), encoding="utf-8")
        _, args_drift = gen2_run.parse_and_validate_args(["--profile", str(dp)])
        with pytest.raises(ValueError, match="resume policy differs"):
            gen2_run.frozen_policy(args_drift, priv, resume=True, resolved_vision=True)


def test_bounded_web_search_enforces_max_calls_per_run(tmp_path):
    class _FakeFetch:
        def post_json(self, url, body, headers):
            return {"results": [{"title": "Hit", "content": "Snippet", "url": "https://example.org/doc"}]}

    env_file = tmp_path / "search.env"
    env_file.write_text("TAVILY_API_KEY=test-key-123\n", encoding="utf-8")
    env_file.chmod(0o600)
    ws = gen2_run.BoundedWebSearch(env_file, max_calls_per_run=2, fetch=_FakeFetch())
    assert ws.search("tavily", "q1")["ok"] is True
    assert ws.search("tavily", "q2")["ok"] is True
    r3 = ws.search("tavily", "q3")
    assert r3["ok"] is False and r3["error_code"] == "search_quota_exhausted" and r3["http_status"] == 429


# ==============================================================================
# 4. Dynamic OPENING.md Rendering & Exact Parity with --preflight-only
# ==============================================================================

def test_dynamic_opening_capabilities_and_greenfield_omissions():
    deadline = 1800000000.0
    # Clean greenfield: no tree, no dev_brief, no search, no dr, no egress
    p_clean = opening(
        rules="# Rules",
        deadline=deadline,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="run.py",
        has_gm_memo=True,
        has_dev_brief=False,
        has_search=False,
        has_dr=False,
        has_egress=False,
    )
    assert "TREE.md" not in p_clean
    assert "DEV_BRIEF.md" not in p_clean
    assert "rsi search" not in p_clean
    assert "rsi dr" not in p_clean
    assert "127.0.0.1:17888" not in p_clean
    assert "rsi submit" not in p_clean

    # Enable L1 search + L3 DR + L2 egress + tree + dev_brief + platform
    p_full = opening(
        rules="# Rules",
        deadline=deadline,
        has_tree=True,
        has_platform=True,
        artifact="candidate",
        entry="run.py",
        has_gm_memo=True,
        has_dev_brief=True,
        has_search=True,
        has_dr=True,
        has_egress=True,
    )
    assert "/inputs/gen2/TREE.md" in p_full
    assert "/inputs/gen2/DEV_BRIEF.md" in p_full
    assert "rsi search --provider tavily|serper" in p_full
    assert "rsi dr submit" in p_full
    assert "127.0.0.1:17888" in p_full
    assert "rsi submit --candidate" in p_full


@pytest.mark.parametrize("tree_state", ["no_tree", "tree_only", "tree_and_notes"])
def test_preflight_only_parity_with_render_run_opening_and_no_disk_mutations(live_kaggle_launch, tmp_path, tree_state):
    _profile, argv = live_kaggle_launch
    tree = tmp_path / "TREE.md"
    tree.write_text("# Prior Tree\n\n`NOTES_REDACTED.md#L2`\n", encoding="utf-8")
    notes = tmp_path / "readonly_notes_bundle"
    has_notes = tree_state == "tree_and_notes"
    if tree_state != "tree_only":
        notes.mkdir()
        (notes / "NOTES_REDACTED.md").write_text("# Notes\nAnchor text\n", encoding="utf-8")
    search_env = tmp_path / "search.env"
    search_env.write_text("TAVILY_API_KEY=super-secret-value-never-print\n", encoding="utf-8")
    search_env.chmod(0o600)

    run_dir = tmp_path / "never-created-run"
    state_root = tmp_path / "never-created-state"
    _, args = gen2_run.parse_and_validate_args([
        *argv,
        "--state-root", str(state_root),
        "--disable-search",
        "--disable-egress",
        *(["--tree", str(tree)] if tree_state != "no_tree" else []),
        "--no-tree-writeback",
        "--no-default-skills",
        "--preflight-only",
    ])
    fixed_now = 1796600000.0
    out = gen2_run.preflight_only(args, clock=lambda: fixed_now)
    assert out["ok"] is True, out["errors"]
    assert not run_dir.exists()
    assert not state_root.exists()
    assert out["resolved_policy"]["startpoint"]["tree_enabled"] is (tree_state != "no_tree")
    assert out["resolved_policy"]["startpoint"]["tree_writeback_enabled"] is False
    assert out["resolved_policy"]["sockets"]["egress_sock"] is False
    assert out["resolved_policy"]["adapters"]["l3_dr"] == "DisabledDRAdapter"
    assert "super-secret-value-never-print" not in json.dumps(out)
    mounts = {row["container_path"]: row["host_path"] for row in out["mounted_readonly_files"]}
    assert mounts.get("/inputs/gen2/prior-notes") == (str(notes) if has_notes else None)
    assert not any(path.startswith("/inputs/tools/prior-art") for path in mounts)
    assert ("/inputs/gen2/prior-notes/" in out["opening_md_preview"]) is has_notes
    assert "gemini_chat" not in out["opening_md_preview"]

    # Exact parity with render_run_opening
    raw_contract = gen2_run.load_contract(gen2_run.private_file(args.kaggle_contract))
    task = gen2_run.KaggleTask(**raw_contract)
    binding = task.binding(validate_private=gen2_run.private_directory)
    expected = gen2_run.render_run_opening(
        rules=args.rules.read_text(encoding="utf-8"),
        deadline=fixed_now + args.seconds - args.seal_buffer,
        started_at=fixed_now,
        has_tree=tree_state != "no_tree",
        has_prior_notes=has_notes,
        has_platform=False,
        artifact="candidate" if binding.t0.is_dir() else binding.t0.name,
        entry=binding.task.t0_entry,
        has_gm_memo=True,
        has_dev_brief=False,
        subagent_info=None,
        has_async_runtime=bool(gen2_run.resolve_runtime_extensions()),
        early_finish=args.early_finish,
        has_search=False,
        has_dr=False,
        has_egress=False,
        has_gpu_borrow=True,
        eval_needs_oof=task.type in ("csv", "type_c"),
        eval_needs_test_pred=task.type in ("csv", "type_c"),
        type_c=task.type_c,
        task_round_id=task.round_id,
    )
    assert out["opening_md_preview"] == expected


@pytest.mark.parametrize("research_line", [False, True])
def test_discussions_mounts_and_opening_only_for_live_kaggle(live_kaggle_launch, tmp_path, monkeypatch, research_line):
    profile, argv = live_kaggle_launch
    runtime = tmp_path / "rsi-skills-2.0.2"
    prior_art = runtime / "tools/prior-art"
    for name in ("deep71", "farid-kaggle-solutions"):
        (prior_art / "data" / name).mkdir(parents=True)
    for name in ("prior_art_search.py", "README.md"):
        (prior_art / name).touch()
    db = tmp_path / "corpus.sqlite"
    db.touch()
    monkeypatch.setattr(run_routing, "DEFAULT_DISCUSSIONS_2026_SQLITE", db)
    for name in gen2_run.DEFAULT_CORE_SKILLS_2_0:
        skill = runtime / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"# {name}\n", encoding="utf-8")
    (runtime / "GOAL.md").write_text("# GOAL\n\n争取真实提升。\n", encoding="utf-8")

    _, args = gen2_run.parse_and_validate_args([
        *argv, "--disable-search", "--disable-egress", "--default-skills-dir", str(runtime / "skills"),
        "--subagent-model", "subagent-2", "--preflight-only",
    ])
    profile["network_research"]["l3_dr"]["enabled"] = True
    args._profile = parse_profile(profile)
    if research_line:
        args._profile["line"] = "rsi-research"
    result = gen2_run.preflight_only(args)
    assert result["ok"], result["errors"]
    mounts = {row["container_path"]: row["host_path"] for row in result["mounted_readonly_files"]}
    prior_art_mounts = {path: host for path, host in mounts.items() if path.startswith("/inputs/tools/prior-art")}
    opening = result["opening_md_preview"]
    assert "围绕旧起点连续多轮无净增时，停止微调" in opening.split("##", 1)[0]
    assert "`subagent_start(isolate_workdir=true)` 在干净目录做一次不依赖旧起点的独立原型验证" in opening.split("##", 1)[0]
    if research_line:
        assert prior_art_mounts == {}
        assert result["resolved_policy"]["adapters"]["l3_dr"] == "DisabledDRAdapter"
        assert all(marker not in opening for marker in ("gemini_chat", "chatgpt_pro", "rsi dr", "联网检索"))
        assert not any("rsi-public-research" in path for path in mounts)
    else:
        assert prior_art_mounts == {
            f"/inputs/tools/prior-art/{path}": str(prior_art / path)
            for path in ("prior_art_search.py", "README.md", "data/deep71", "data/farid-kaggle-solutions")
        } | {"/inputs/tools/prior-art/data/discussions2026.sqlite": str(db)}
        assert result["resolved_policy"]["adapters"]["l3_dr"] == "DeepResearchManager"
        assert "`chatgpt_pro` / `gemini_chat` 零上下文纯长思考盲问" in opening
        assert "破平台期仅附题面、数据与评测口径，勿附旧方案" in opening


# ==============================================================================
# 5. Parallel TREE.md Anti-Dual-Write
# ==============================================================================

def test_no_tree_writeback_allows_ro_tree_but_blocks_writeback(tmp_path):
    tree = tmp_path / "TREE.md"
    tree.write_text("# Tree\n", encoding="utf-8")
    _, args = gen2_run.parse_and_validate_args([
        "--task", "kaggle",
        "--tree", str(tree),
        "--tree-writeback", str(tree),
        "--no-tree-writeback",
    ])
    assert args.tree == tree
    assert args.tree_writeback is None
    controls = gen2_run.resolve_launch_controls(args)
    assert controls["startpoint"]["tree_enabled"] is True
    assert controls["startpoint"]["tree_writeback_enabled"] is False
    assert controls["effective_tree_writeback"] is None


# ==============================================================================
# 6. Kaggle Multi-Account Selection & zhitaoz Explicit Ack Gate
# ==============================================================================

def test_zhitaoz_main_account_explicit_ack_gate_and_disabled_accounts():
    # Empty accounts or enabled=False disables submission cleanly
    res_off = validate_submission_accounts([], enabled=True)
    assert res_off["effective_enabled"] is False
    res_off2 = validate_submission_accounts(["aodiwang"], enabled=False)
    assert res_off2["effective_enabled"] is False

    # Test accounts pass without ack
    res_test = validate_submission_accounts(["maqiancheng93", "aodiwang"], enabled=True)
    assert res_test["effective_enabled"] is True
    assert res_test["accounts"] == ["maqiancheng93", "aodiwang"]
    assert res_test["includes_main_account"] is False

    # Main account zhitaoz (any case) WITHOUT ack MUST fail closed!
    for accts in (["zhitaoz"], ["ZhiTaoZ"], ["aodiwang", "ZHITAOZ"]):
        with pytest.raises(ValueError, match="main_account_requires_explicit_ack"):
            validate_submission_accounts(accts, enabled=True, allow_main_account_explicit_ack=False)
        with pytest.raises(ValueError, match="main_account_requires_explicit_ack"):
            parse_profile(_base_kaggle_profile(submission={
                "enabled": True,
                "accounts": accts,
                "allow_main_account_explicit_ack": False,
            }))

    # With explicit ack=True -> allowed!
    res_ack = validate_submission_accounts(["aodiwang", "ZhiTaoZ"], enabled=True, allow_main_account_explicit_ack=True)
    assert res_ack["effective_enabled"] is True
    assert res_ack["accounts"] == ["aodiwang", "zhitaoz"]
    assert res_ack["includes_main_account"] is True

    # CLI --submit-accounts zhitaoz without --allow-main-account-explicit-ack fails closed in resolve_launch_controls
    _, cli_no_ack = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--enable-platform", "--submit-accounts", "zhitaoz",
    ])
    with pytest.raises(ValueError, match="main_account_requires_explicit_ack"):
        gen2_run.resolve_launch_controls(cli_no_ack)

    _, cli_with_ack = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live", "--enable-platform",
        "--submit-accounts", "aodiwang,zhitaoz", "--allow-main-account-explicit-ack",
    ])
    ctrl_ack = gen2_run.resolve_launch_controls(cli_with_ack)
    assert ctrl_ack["submission"]["accounts"] == ["aodiwang", "zhitaoz"]
    assert ctrl_ack["submission"]["effective_enabled"] is True


def test_submissions_multi_account_ordered_fallback_and_account_recording(tmp_path):
    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)
    now = 1000.0

    class _FakeEvals:
        def status(self, cid):
            return {
                "id": cid,
                "state": "scored",
                "delivery": {"delivery_ready": True},
                "identity": {"kind": "file", "sha256": "a" * 64, "entry": "sub.csv"},
                "test_pred": "evidence/e1/test.csv",
            }

    class _FakeBridge:
        def __init__(self, quotas):
            self.quotas = quotas
            self.enqueued = []
            self.host = priv / "host"
            self.host.mkdir(parents=True, exist_ok=True)
            self.policy = SimpleNamespace(selected_account="maqiancheng93", reserve_final=1)
            self.task = SimpleNamespace(metric="auc")
            self.write_blocked = None

        def quota_status(self, account):
            return self.quotas[account]

        def enqueue(self, cid, action, identity, test_pred, *, account=None):
            job_id = f"plat-{account}-{cid}"
            self.enqueued.append((cid, action, account))
            return {"status": "queued", "id": job_id}

        def tick(self, readonly=False):
            return None

        def submission_status(self):
            return {
                "items": [
                    {"id": f"plat-{acct}-{cid}", "phase": "submitted", "ref": f"ref-{acct}", "account": acct}
                    for cid, _act, acct in self.enqueued
                ]
            }

        def public_results(self):
            return {}

    # Case 1: Primary account (maqiancheng93) has daily quota exhausted (remaining=1 <= reserve_final=1)
    # -> falls back automatically to secondary account (aodiwang) and records account + fallback history!
    bridge = _FakeBridge({
        "maqiancheng93": {"status": "ready", "remaining_today": 1, "submissions_disabled": False},
        "aodiwang": {"status": "ready", "remaining_today": 5, "submissions_disabled": False},
    })
    subs = Submissions(
        priv,
        _FakeEvals(),
        research_end=now + 600,
        submission_end=now + 1200,
        bridge=bridge,
        clock=lambda: now,
        account_order=("maqiancheng93", "aodiwang"),
    )
    req = subs.request("e-001", "mid")
    assert req["state"] == "queued"
    subs.tick()
    assert bridge.enqueued == [("e-001", "mid", "aodiwang")]
    st = subs.status()
    assert st["account_order"] == ["maqiancheng93", "aodiwang"]
    assert st["jobs"][0]["account"] == "aodiwang"
    assert st["jobs"][0]["account_fallback_attempts"][0]["account"] == "maqiancheng93"
    assert "daily_quota_exhausted" in st["jobs"][0]["account_fallback_attempts"][0]["reason"]

    # Case 2: All accounts exhausted -> fails cleanly with all_accounts_quota_exhausted_or_unavailable
    priv2 = tmp_path / "priv2"
    priv2.mkdir(mode=0o700)
    bridge2 = _FakeBridge({
        "maqiancheng93": {"status": "ready", "remaining_today": 0, "submissions_disabled": False},
        "aodiwang": {"status": "quota_unavailable", "remaining_today": 0, "submissions_disabled": False},
    })
    subs2 = Submissions(
        priv2,
        _FakeEvals(),
        research_end=now + 600,
        submission_end=now + 1200,
        bridge=bridge2,
        clock=lambda: now,
        account_order=("maqiancheng93", "aodiwang"),
    )
    subs2.request("e-002", "mid")
    subs2.tick()
    assert bridge2.enqueued == []
    st2 = subs2.status()
    assert st2["jobs"][0]["phase"] == "failed"
    assert st2["jobs"][0]["failure"] == "all_accounts_quota_exhausted_or_unavailable"
    assert len(st2["jobs"][0]["account_fallback_attempts"]) == 2


def test_gen2_run_rejects_retired_traffic_task_and_tolerates_legacy_null_resume_field(tmp_path):
    with pytest.raises(SystemExit):
        gen2_run.parse_and_validate_args(["--task", "traffic"])

    _, args_missing = gen2_run.parse_and_validate_args(["--preflight-only", "--no-default-skills"])
    assert args_missing.task is None
    pf = gen2_run.preflight_only(args_missing)
    assert pf["ok"] is False
    assert any("missing --task" in e for e in pf["errors"])

    _, args_kaggle = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live"])
    current_lp = gen2_run.build_launch_policy(args_kaggle, resolved_vision=False)
    assert "traffic_dev_public" not in current_lp
    legacy_frozen = {**current_lp, "traffic_dev_public": None}
    gen2_run._compare_resume_launch_policy(legacy_frozen, current_lp)
