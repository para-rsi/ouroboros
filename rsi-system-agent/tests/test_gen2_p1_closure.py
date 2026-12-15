"""Regression tests closing Codex P1 & P2 findings on rsi-system-agent."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin._gpu import GpuContract
from integrations.gen2_ops.kaggle_account import KaggleProcess, _sdk
from integrations.gen2_ops.kaggle_bridge import PlatformRejected
from integrations.gen2_thin.boundary import private_directory_readonly
from integrations.gen2_thin.egress_gate import EgressGate, format_proxy_url, resolve_route
from integrations.gen2_thin.model_relay import serve
from integrations.gen2_thin.platform import Submissions, closeout_platform
from integrations.gen2_thin.profile import parse_profile
from integrations.gen2_thin.snapshot import create_host_snapshot
from integrations.gen2_ops import kaggle_runtime
from scripts import gen2_run


def test_p1_1_p2_2_egress_pins_validated_ip_and_respects_explicit_empty_lists(tmp_path: Path) -> None:
    # 1. Proxy CONNECT uses validated global IP (prevents upstream proxy DNS rebinding!)
    seen_connects: list[str] = []

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(5)
    proxy_port = srv_sock.getsockname()[1]

    def _fake_upstream() -> None:
        conn, _ = srv_sock.accept()
        with conn:
            data = conn.recv(4096).decode("ascii", errors="replace")
            first_line = data.splitlines()[0] if data else ""
            seen_connects.append(first_line)
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            time.sleep(0.05)

    t = threading.Thread(target=_fake_upstream, daemon=True)
    t.start()
    try:
        global_resolve = lambda host, port, **kw: [(None, None, None, None, ("104.18.26.120", 0))]
        route = resolve_route("pypi.org", 443, allowed_domains=("pypi.org",), resolve=global_resolve)
        assert route.mode == "proxy_17891" and str(route.ip) == "104.18.26.120"

        with tempfile.TemporaryDirectory(prefix="g2e-pin-", dir="/tmp") as sdir:
            esock = Path(sdir) / "egress.sock"
            gate = EgressGate(
                esock,
                domains=("pypi.org",),
                direct_domains=(),
                proxy_url=f"http://127.0.0.1:{proxy_port}",
                denied=frozenset(),
                resolve=global_resolve,
            )
            with serve(gate):
                with socket.socket(socket.AF_UNIX) as cs:
                    cs.connect(str(esock))
                    cs.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
                    resp = cs.recv(1024).decode("ascii", errors="replace")
                    assert resp.startswith("HTTP/1.1 200")
        t.join(timeout=2)
        assert seen_connects == ["CONNECT 104.18.26.120:443 HTTP/1.1"]
    finally:
        srv_sock.close()

    # 2. Explicit empty allowed_domains MUST NOT fall back to legacy `domains`!
    egress_file = tmp_path / "egress.json"
    egress_file.write_text(
        json.dumps({"allowed_domains": [], "domains": ["pypi.org"], "direct_domains": []}),
        encoding="utf-8",
    )
    egress_file.chmod(0o600)
    _, args = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live", "--egress-policy", str(egress_file)])
    with pytest.raises(ValueError, match="non-empty"):
        gen2_run.resolve_launch_controls(args)

    # 3. Explicit direct_domains: [] preserved + IPv6 proxy URL keeps brackets (P2-2)
    egress_file2 = tmp_path / "egress2.json"
    egress_file2.write_text(
        json.dumps({"allowed_domains": ["pypi.org"], "direct_domains": [], "proxy_url": "http://[::1]:17891"}),
        encoding="utf-8",
    )
    egress_file2.chmod(0o600)
    _, args2 = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live", "--egress-policy", str(egress_file2)])
    ctrl2 = gen2_run.resolve_launch_controls(args2)
    assert ctrl2["network_research"]["l2_egress"]["direct_domains"] == []
    assert ctrl2["network_research"]["l2_egress"]["proxy_url"] == "http://[::1]:17891"
    assert format_proxy_url("http", "::1", 17891) == "http://[::1]:17891"


def test_p1_4_host_main_account_gate_before_token_read_and_alias_owner_check(tmp_path: Path) -> None:
    # Even if token_file does NOT exist, alias mapped to real owner `zhitaoz` MUST be rejected BEFORE touching token_file!
    accts_file = tmp_path / "accounts.json"
    accts_file.write_text(
        json.dumps(
            {
                "accounts": {
                    "alias_to_main": {"owner": "zhitaoz", "token_file": "/nonexistent/never-read.token"},
                    "test_a": {"owner": "test_a", "role": "test", "token_file": str(tmp_path / "test_a.token")},
                }
            }
        ),
        encoding="utf-8",
    )
    accts_file.chmod(0o600)
    tok_a = tmp_path / "test_a.token"
    tok_a.write_text("VALID_TEST_TOKEN\n", encoding="utf-8")
    tok_a.chmod(0o600)

    proc_no_ack = KaggleProcess(
        Path(sys.executable),
        tmp_path,
        accts_file,
        outbox=tmp_path / "outbox",
        allowed_accounts=["zhitaoz", "alias_to_main", "test_a"],
        allow_main_account_explicit_ack=False,
    )
    with pytest.raises(PlatformRejected, match="main_account_requires_explicit_ack"):
        proc_no_ack.credentials("zhitaoz")
    with pytest.raises(PlatformRejected, match="main_account_requires_explicit_ack"):
        proc_no_ack.credentials("alias_to_main")
    with pytest.raises(PlatformRejected, match="kaggle_account_not_allowed"):
        proc_no_ack.credentials("unauthorized_acct")
    assert proc_no_ack.credentials("test_a") == "VALID_TEST_TOKEN"

    # _apply_account_order_to_task_dict also blocks alias resolving to zhitaoz without explicit ack
    base_task = {"account_policy": {"accounts": {"zhitaoz": "main", "test_a": "test"}, "selected_account": "test_a"}}
    with pytest.raises(ValueError, match="main_account_requires_explicit_ack"):
        gen2_run._apply_account_order_to_task_dict(
            base_task,
            ["alias_to_main"],
            judge_config={"accounts_file": str(accts_file)},
            allow_main_account_explicit_ack=False,
        )


def test_p1_6_p1_7_p1_8_readonly_private_dir_snapshot_self_guard_budget_gpu_and_l1_online_tools(tmp_path: Path) -> None:
    # P1-6: private_directory_readonly NEVER creates missing directory!
    missing_dir = tmp_path / "never-created-private"
    with pytest.raises(ValueError, match="not found"):
        private_directory_readonly(missing_dir)
    assert not missing_dir.exists()

    # P1-7: create_host_snapshot MUST NOT delete its own source if repo_root is inside run_dir/_host_snapshot!
    run_dir = tmp_path / "run-snap"
    snap_dir = run_dir / "_host_snapshot"
    (snap_dir / "scripts").mkdir(parents=True)
    marker = snap_dir / "scripts" / "gen2_run.py"
    marker.write_text("# frozen\n", encoding="utf-8")
    meta = create_host_snapshot(snap_dir, run_dir)
    assert marker.is_file()
    assert meta["snapshot_path"] == str(snap_dir.resolve())

    # P1-8: Profile budget caps tighten RequestBudget config; GPU contract honors profile min_free_gib/gpus
    _, args = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live", "--min-free-gib", "40", "--gpus", "2"])
    args._profile_max_requests = 50
    args._profile_max_cost_usd = "12.5"
    args._profile_account_max_cost_usd = "20.0"
    capped = gen2_run._apply_profile_budget_caps(
        {"max_requests": 200, "max_cost_usd": "50.0", "account_max_cost_usd": "100.0"},
        args,
    )
    assert capped["max_requests"] == 50
    assert capped["max_cost_usd"] == "12.5"
    assert capped["account_max_cost_usd"] == "20.0"

    eff_gpu = gen2_run._resolve_gpu_contract(GpuContract(min_free_gib=16.0, gpu_count=1), args)
    assert eff_gpu.min_free_gib == 40.0 and eff_gpu.gpu_count == 2

    # P1-8: Profile L1 search respects contract online_tools (forces OFF if web_search not authorized)
    search_env = tmp_path / "search.env"
    search_env.write_text("TAVILY_API_KEY=x\n", encoding="utf-8")
    search_env.chmod(0o600)
    prof = parse_profile(
        {
            "schema_version": "gen2-profile/v1",
            "line": "kaggle-live",
            "target": {
                "competition_or_board": "demo",
                "contract_path": "/tmp/c.json",
                "platform_config_path": "/tmp/p.json",
                "rules_path": "/tmp/r.md",
            },
            "startpoint": {"mode": "greenfield", "isolate_cache": True},
            "resources": {"worker": "gpu16"},
            "timing_budget": {"seconds": 3600, "seal_buffer": 600},
            "model_routing": {"auth_mode": "subscription", "model": "gpt-6.2-astra"},
            "network_research": {
                "l1_search": {"enabled": True, "max_calls_per_run": 10, "search_env_file": str(search_env)},
                "l2_egress": {"enabled": False},
                "l3_dr": {"enabled": False},
            },
            "submission": {"enabled": False, "accounts": [], "allow_main_account_explicit_ack": False},
            "post_run": {"auto_u_local": False, "update_tree_if_uncontested": False, "notify_on_complete": False},
        }
    )
    _, args_p = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "live"])
    gen2_run.apply_profile_to_args(args_p, prof)
    no_web_task = SimpleNamespace(online_tools=())
    ctrl_no_web = gen2_run.resolve_launch_controls(args_p, task=no_web_task)
    assert ctrl_no_web["network_research"]["l1_search"]["effective_enabled"] is False
    yes_web_task = SimpleNamespace(online_tools=("web_search",))
    ctrl_yes_web = gen2_run.resolve_launch_controls(args_p, task=yes_web_task)
    assert ctrl_yes_web["network_research"]["l1_search"]["effective_enabled"] is True


def test_p2_1_p2_6_multi_account_final_resolution_no_main_fallback_and_sigterm_stop_event(tmp_path: Path) -> None:
    priv = tmp_path / "priv"
    priv.mkdir(mode=0o700)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    now = 1000.0

    class _FakeEvals:
        def rows(self):
            return [
                {
                    "id": "e-1",
                    "state": "scored",
                    "dev_score": 0.9,
                    "delivery": {"delivery_ready": True},
                    "identity": {"kind": "file", "sha256": "b" * 64, "entry": "sub.csv"},
                    "test_pred": None,
                }
            ]

    class _FakeBridge:
        def __init__(self) -> None:
            self.host = priv / "host"
            self.host.mkdir(parents=True, exist_ok=True)
            self.policy = SimpleNamespace(
                selected_account="test_a",
                accounts={"test_a": "test", "test_b": "test", "zhitaoz": "main"},
                reserve_final=1,
            )
            self.task = SimpleNamespace(competition="demo", metric="auc")
            self.enqueued = []
            self.write_blocked = None

        def find_same_account_attempt(self, account, sha):
            return None

        def quota_status(self, account):
            if account == "test_a":
                return {"status": "ready", "remaining_today": 0, "submissions_disabled": False}
            return {"status": "ready", "remaining_today": 3, "submissions_disabled": False}

        def enqueue(self, cid, action, identity, test_pred, *, account=None):
            self.enqueued.append((cid, action, account))
            return {"status": "queued", "id": f"fin-{account}"}

        def submission_status(self):
            return {"items": []}

        def confirm_final(self):
            return None

    class _FakeHost:
        def __init__(self) -> None:
            self.private = priv
            self.run = run_dir
            self.evals = _FakeEvals()
            self.direction = 1
            self.phase = "research"

        def public_scores(self):
            return {}

        def heartbeat(self):
            return None

    # P2-1: FINAL dynamically picks ready secondary test account `test_b` when `test_a` is exhausted!
    bridge = _FakeBridge()
    subs = Submissions(
        priv,
        _FakeEvals(),
        research_end=now + 100,
        submission_end=now + 600,
        bridge=bridge,
        clock=lambda: now,
        account_order=("test_a", "test_b"),
    )
    host = _FakeHost()
    t0 = {"id": "t0", "dev_score": 0.5, "identity": {"sha256": "0" * 64}}
    _, closeout = closeout_platform(
        host,
        bridge,
        subs,
        t0,
        "kaggle",
        final_slots=1,
        submission_end=now + 600,
        allow_test_account_final=True,
        mid_readback_budget_sec=0.0,
        clock=lambda: now,
    )
    assert closeout["account"] == "test_b"
    assert closeout["final_action"] == "enqueued_final"
    assert bridge.enqueued == [("e-1", "final", "test_b")]

    # P2-6: When stop_event is set (SIGTERM), closeout skips new FINAL enqueue & returns immediately without waiting!
    bridge2 = _FakeBridge()
    stop_ev = threading.Event()
    stop_ev.set()
    t_start = time.monotonic()
    _, closeout_stop = closeout_platform(
        host,
        bridge2,
        subs,
        t0,
        "kaggle",
        final_slots=1,
        submission_end=now + 7200,
        allow_test_account_final=True,
        mid_readback_budget_sec=180.0,
        clock=lambda: now,
        stop_event=stop_ev,
    )
    assert time.monotonic() - t_start < 1.0
    assert closeout_stop["final_action"] == "skipped_owner_stop_requested"
    assert bridge2.enqueued == []
    assert host.phase == "sealed"


def test_item128_p0_enveda_write_ban_p1_2_greenfield_p1_6_dr_lock_p1_7_alt_worker(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import pytest

    # P0: Enveda write-ban rejects enable_platform=True fail-closed in Host resolve_launch_controls
    rules_file = tmp_path / "rules.md"
    rules_file.write_text("# Enveda\n- Platform Submission Disabled (do not attempt platform writes)\n", encoding="utf-8")
    _, args_enveda = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--enable-platform", "--submit-accounts", "lilac1996",
        "--rules", str(rules_file),
    ])
    banned_task = SimpleNamespace(
        online_tools=("web_search",),
        platform_submissions_disabled=True,
        online_submit_allowed=False,
        platform_submissions_disabled_reason="enveda-r2 offline only",
        accounts=SimpleNamespace(selected_account="lilac1996"),
    )
    with pytest.raises(ValueError, match="platform_submissions_disabled_by_contract"):
        gen2_run.resolve_launch_controls(args_enveda, task=banned_task)

    # Default enable_platform=False passes cleanly
    _, args_enveda_off = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "live",
        "--rules", str(rules_file),
    ])
    ctrl_off = gen2_run.resolve_launch_controls(args_enveda_off, task=banned_task)
    assert ctrl_off["submission"]["effective_enabled"] is False
    assert ctrl_off["submission"]["platform_submissions_disabled"] is True

    # P1-2: Greenfield without isolated clean seed fails closed (NEVER silently falls back to hot T0)
    hot_root = tmp_path / "hot_contract"
    hot_t0 = hot_root / "t0"
    hot_t0.mkdir(parents=True)
    (hot_t0 / "candidate.py").write_text("print('hot')\n", encoding="utf-8")
    fake_binding = SimpleNamespace(t0=hot_t0, root=hot_root)
    with pytest.raises(ValueError, match="kaggle_greenfield_missing_independent_clean_seed"):
        gen2_run._enforce_kaggle_greenfield_seed({"mode": "greenfield", "startpoint_path": None}, fake_binding)
    with pytest.raises(ValueError, match="kaggle_greenfield_startpoint_inside_hot_t0"):
        gen2_run._enforce_kaggle_greenfield_seed({"mode": "greenfield", "startpoint_path": str(hot_t0)}, fake_binding)
    clean_dir = tmp_path / "clean_seed"
    clean_dir.mkdir()
    (clean_dir / "candidate.py").write_text("# clean\n", encoding="utf-8")
    seed_p, is_isolated = gen2_run._enforce_kaggle_greenfield_seed(
        {"mode": "greenfield", "startpoint_path": str(clean_dir)}, fake_binding
    )
    assert is_isolated is True and seed_p == clean_dir.resolve()

    # L3 DR rejects an invalid default or a default outside the configured run allowlist.
    with pytest.raises(ValueError, match="dr_provider_not_allowed"):
        gen2_run.resolve_dr_providers("both", ("chatgpt_dr",))
    with pytest.raises(ValueError, match="dr_provider_not_allowed"):
        gen2_run.resolve_dr_providers("gemini", ("chatgpt_dr",))
    assert gen2_run.resolve_dr_providers("gemini", ("gemini_dr",)) == ("gemini_dr", ["gemini_dr"])

    # P1-7: alt-worker strictly locked to controlled Phanthy models + 127.0.0.1:8789 + controlled key dir
    with pytest.raises(ValueError, match="locked to"):
        gen2_run._enforce_locked_alt_worker_cfg({"model": "gpt-5", "origin": "http://127.0.0.1:8789"})
    with pytest.raises(ValueError, match="locked to"):
        gen2_run._enforce_locked_alt_worker_cfg({"model": "agy-claude-opus", "origin": "http://127.0.0.1:8789"})
    with pytest.raises(ValueError, match="locked to"):
        gen2_run._enforce_locked_alt_worker_cfg(
            {"model": "claude-opus-5-5", "accepted_upstream_models": ["claude-fable-5-2"], "origin": "http://127.0.0.1:8789"}
        )
    with pytest.raises(ValueError, match="locked to"):
        gen2_run._enforce_locked_alt_worker_cfg({"model": "claude-fable-5-2", "origin": "http://127.0.0.1:9999"})
    with pytest.raises(ValueError, match="controlled host role credential dirs"):
        gen2_run._enforce_locked_alt_worker_cfg(
            {"model": "claude-fable-5-2", "origin": "http://127.0.0.1:8789", "key_file": str(tmp_path / "other.key")},
            check_key_dir=True,
        )

    # claude-opus-5-5 is permitted as an explicit controlled alt-worker model
    role_key_dir = tmp_path / ".config" / "phanthy-local-api"
    role_key_dir.mkdir(parents=True)
    role_key_file = role_key_dir / "api-key"
    role_key_file.write_text("phanthy-test-key\n", encoding="utf-8")
    opus_cfg = gen2_run._enforce_locked_alt_worker_cfg(
        {"enabled": True, "model": "claude-opus-5-5", "origin": "http://127.0.0.1:8789", "key_file": str(role_key_file)},
        check_key_dir=False,
    )
    assert opus_cfg["model"] == "claude-opus-5-5"
    assert opus_cfg["accepted_upstream_models"] == ["claude-opus-5-5"]
    opus_route = gen2_run.resolve_alt_worker_route({"alt_worker": opus_cfg}, run_id="r-opus")
    assert opus_route is not None and opus_route["model"] == "claude-opus-5-5"
    assert opus_route["pricing"].accepted_models == ("claude-opus-5-5",)

    contract_file = tmp_path / "contract.json"
    contract_file.write_text("{}", encoding="utf-8")
    prof_doc = {
        "schema_version": "gen2-profile/v1",
        "line": "kaggle-live",
        "target": {
            "competition_or_board": "name-that-llm",
            "contract_path": str(contract_file),
            "rules_path": str(rules_file),
            "mode": "live",
        },
        "startpoint": {"mode": "warm", "startpoint_id": "t0", "startpoint_path": str(clean_dir), "tree_enabled": False},
        "resources": {"worker": "gpu16", "gpu_enabled": True, "gpus": 1, "cpus": 8, "memory_gib": 32, "shm_gib": 8, "pids": 512, "image_profile": "full"},
        "timing_budget": {"seconds": 1800, "seal_buffer": 120, "early_finish": "allow", "score_timeout": 300, "delivery_timeout": 120, "max_cost_usd": 10},
        "model_routing": {"auth_mode": "subscription", "model": "gpt-6.2-astra", "thinking": "high"},
        "network_research": {"l1_search": {"enabled": False}, "l2_egress": {"enabled": False}, "l3_dr": {"enabled": False}},
        "alt_worker": {"enabled": True, "model": "claude-opus-5-5", "max_calls_per_run": 4},
        "submission": {"enabled": False, "accounts": []},
        "post_run": {"auto_u_local": True, "update_tree_if_uncontested": False, "notify_on_complete": True},
    }
    parsed_prof = parse_profile(prof_doc)
    assert parsed_prof["alt_worker"]["model"] == "claude-opus-5-5"
    assert parsed_prof["alt_worker"]["accepted_upstream_models"] == ["claude-opus-5-5"]


def test_disabled_contract_or_rules_never_auto_authorized_by_competition_name():
    # Original unmigrated NTL-shaped banned contract & rules MUST stay forbidden regardless of name/round_id/reason/pool.
    banned_task = {
        "competition": "name-that-llm",
        "round_id": "ntl-oot15-v2.1",
        "type": "type_c",
        "platform_submissions_disabled": True,
        "online_submit_allowed": False,
        "enable_platform": False,
        "platform_submissions_disabled_reason": (
            "Default online_submit=false for ntl-oot15-v2; requires explicit owner approval before enabling lilac1996."
        ),
    }
    banned_rules = (
        "# Rules\n"
        "- **Online Submission Default**: `enable_platform=false` / `online_submit_allowed=false` by default in this "
        "task contract (do not attempt platform writes until explicitly authorized by owner).\n"
        "Keep the ruler unchanged.\n"
    )
    profile = {
        "line": "kaggle-live",
        "startpoint": {"mode": "warm"},
        "submission": {"effective_enabled": True, "accounts": ["aodiwang"]},
    }
    assert gen2_run._contract_forbids_platform_submission(banned_task, profile=profile, rules_text=banned_rules)
    assert gen2_run._contract_forbids_platform_submission(
        banned_task, profile={**profile, "startpoint": {"mode": "greenfield"}}, rules_text=banned_rules,
    )
    # Even if contract flags are cleared, write-ban prose in rules.md still fails closed.
    migrated_task = {
        "competition": "name-that-llm",
        "round_id": "ntl-oot15-v2.1",
        "type": "type_c",
        "platform_submissions_disabled": False,
        "online_submit_allowed": True,
        "enable_platform": True,
    }
    assert gen2_run._contract_forbids_platform_submission(migrated_task, profile=profile, rules_text=banned_rules)
    # Migrated contract + clean rules allows submissions under explicit profile authorization (and still respects profile ban).
    clean_rules = "# Rules\nKeep the ruler unchanged.\n"
    assert gen2_run._contract_forbids_platform_submission(migrated_task, profile=profile, rules_text=clean_rules) is None
    assert gen2_run._contract_forbids_platform_submission(
        migrated_task,
        profile={**profile, "submission": {**profile["submission"], "platform_submissions_disabled": True}},
        rules_text=clean_rules,
    )
    assert gen2_run._contract_forbids_platform_submission(
        {**migrated_task, "workspace_snapshot": "snap-1"}, profile=profile, rules_text=clean_rules,
    )


def test_ntl_route_b_uses_ordered_pool_and_rejects_unavailable_accounts(tmp_path, monkeypatch):
    pool_path = tmp_path / "pool.json"
    test_paths = {name: tmp_path / f"{name}.token" for name in ("aodiwang", "maqiancheng93", "lilac1996")}
    for path in test_paths.values():
        path.touch(mode=0o600)
    pool_path.write_text(json.dumps({"accounts": [
        {"name": "wangaodi", "owner": "aodiwang", "token_file": str(test_paths["aodiwang"])},
        {"name": "maqiancheng", "owner": "maqiancheng93", "token_file": str(test_paths["maqiancheng93"])},
        {"owner": "lilac1996", "token_file": str(test_paths["lilac1996"]), "exclude_competitions": ["name-that-llm"]},
        {"owner": "disabled", "enabled": False},
        {"owner": "zhitaoz", "token_file": str(test_paths["aodiwang"])},
        {"owner": "alias_main", "role": "main", "token_file": str(test_paths["aodiwang"])},
    ]}))
    pool_path.chmod(0o600)
    monkeypatch.setattr(kaggle_runtime, "DEFAULT_KAGGLE_POOL_PATH", pool_path)
    checked_paths = []

    def private_file(path):
        checked_paths.append(Path(path))
        return Path(path)

    monkeypatch.setattr(kaggle_runtime, "private_file", private_file)
    legacy_platform = {"allowed_accounts": ["lilac1996"]}
    requested = ["maqiancheng93", "aodiwang"]
    selected = gen2_run._submission_pool(legacy_platform, requested, "name-that-llm")
    assert list(selected) == requested
    assert checked_paths == [test_paths[name] for name in requested]

    task = {"account_policy": {"accounts": {"lilac1996": "test"}, "selected_account": "lilac1996"}}
    bound = gen2_run._apply_account_order_to_task_dict(
        task, requested, judge_config={"allowed_accounts": list(selected)}, account_profiles=selected,
    )
    assert bound["account_policy"]["selected_account"] == "maqiancheng93"
    assert bound["account_policy"]["accounts"]["zhitaoz"] == "main"
    assert legacy_platform["allowed_accounts"] == ["lilac1996"]

    for acct in ("lilac1996", "disabled", "zhitaoz", "alias_main", "unknown"):
        with pytest.raises(ValueError, match=f"kaggle_account_not_allowed:{acct}"):
            gen2_run._submission_pool(legacy_platform, [acct], "name-that-llm")

    profile = {"line": "kaggle-live", "startpoint": {"mode": "warm"},
               "submission": {"effective_enabled": True, "accounts": requested}}
    direct = {"competition": "demo", "type": "direct_zip"}
    platform = dict(legacy_platform, accounts_file="provisioned")
    assert gen2_run._bind_submission_pool(dict(direct, type="type_c"), profile, platform, requested) is None
    assert gen2_run._bind_submission_pool(dict(direct, workspace_snapshot="snap"), profile, platform, requested) is None
    assert list(gen2_run._bind_submission_pool(direct, profile, platform, requested)) == requested
    assert platform["allowed_accounts"] == requested


def test_profile_relay_only_exposes_selected_routes():
    budget = dict(gen2_run.fixture_budget(), allowed_models=["gen2-fixture", "one", "two"], subagent_model="one")
    args = SimpleNamespace(_profile={"line": "kaggle-live"}, task="kaggle", resume=False,
                           no_subagent=True, subagent_model=None)
    disabled = gen2_run._apply_profile_budget_caps(budget, args)
    assert disabled["allowed_models"] == ["gen2-fixture"] and disabled["subagent_model"] is None
    args.no_subagent = False
    args.subagent_model = "two"
    assert gen2_run._apply_profile_budget_caps(budget, args)["subagent_model"] == "two"
    args.subagent_model = "unapproved"
    with pytest.raises(ValueError, match="not_in_contract"):
        gen2_run._apply_profile_budget_caps(budget, args)
    assert budget["subagent_model"] == "one"
