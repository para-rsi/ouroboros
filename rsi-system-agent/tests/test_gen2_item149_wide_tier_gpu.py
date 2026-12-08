"""Boundary & regression tests for Item #149: unified wide-tier 3-priority GPU borrowing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin import cli
from integrations.gen2_thin._gpu import Card, GpuContract, GpuLedger
from integrations.gen2_thin.executor import opening
from integrations.gen2_thin.gpu_runner import (
    DEFAULT_RESERVE_GIB,
    DEFAULT_SELF_USER,
    EMPTY_USED_THRESHOLD_MIB,
    LARGE_GPU_THRESHOLD_MIB,
    MAX_SHARE_PROCESSES,
    NON_ALLOCATOR_OVERHEAD_MIB,
    SHARE_MAX_UTIL_PCT,
    SHARE_MIN_FREE_LARGE_MIB,
    SHARE_MIN_FREE_SMALL_MIB,
    TIER_EMPTY,
    TIER_OTHER_SHARED,
    TIER_SELF_SHARED,
    GpuJobRunner,
    GpuProcess,
    RawGpuCard,
    classify_card,
    parse_probe_output,
    rank_eligible_cards,
)
from integrations.gen2_thin.profile import parse_profile, validate_resume_policy
from integrations.gen2_thin.service import Host, HostSocket
from tests.test_gen2_gpu_runner import _FakeDocker, _card, _wait_job
from tests.test_gen2_item145_dynamic_borrow import _base_kaggle_profile


def test_empty_vs_orphan_vram_and_orphan_util_boundaries() -> None:
    # 0 procs + 2047 MiB (<2 GiB) + util=4 (<5%) -> Tier 1 empty (2 GiB reserve, 0 overhead)
    c_empty = _card("gpu16", 0, "GPU-empty", total_mib=81920, used_mib=2047, free_mib=81920 - 2047, util_pct=4)
    r_empty = classify_card(c_empty, need_gb=10, allow_idle_serving=False)
    assert r_empty["eligible"] is True
    assert r_empty["tier"] == TIER_EMPTY
    assert r_empty["tier_name"] == "empty"
    assert r_empty["reserve_mib"] == 2 * 1024
    assert r_empty["non_allocator_overhead_mib"] == 0

    # 0 procs + 2048 MiB (==2.0 GiB) -> hard-rejected orphan_vram even with allow_idle_serving=True & allow_active_share=True
    c_orphan = _card("gpu16", 1, "GPU-orphan", total_mib=81920, used_mib=2048, free_mib=81920 - 2048, util_pct=0)
    r_orphan = classify_card(c_orphan, need_gb=1, allow_idle_serving=True, allow_active_share=True)
    assert r_orphan["eligible"] is False
    assert r_orphan["tier"] is None
    assert r_orphan["reason"] == "orphan_vram"
    assert r_orphan["status"] == "orphan_vram"

    # 0 procs + used < 2 GiB + util=5 -> hard-rejected orphan_util (never empty or self_shared!)
    c_orphan_u = _card("gpu16", 3, "GPU-orphan-u", total_mib=81920, used_mib=100, free_mib=81820, util_pct=5)
    r_orphan_u = classify_card(c_orphan_u, need_gb=1, allow_idle_serving=True, allow_active_share=True)
    assert r_orphan_u["eligible"] is False
    assert r_orphan_u["tier"] is None
    assert r_orphan_u["reason"] == "orphan_util"


def test_util_64_vs_65_boundary() -> None:
    p_self = GpuProcess(pid=101, process_name="python3", used_mib=20000, user=DEFAULT_SELF_USER)
    p_other = GpuProcess(pid=102, process_name="python3", used_mib=20000, user="wangxinghong")

    # util=64 (<65) -> eligible for both self_shared and other_shared
    r_self_64 = classify_card(
        _card("gpu16", 0, "GPU-s64", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=64, processes=(p_self,)),
        need_gb=10, allow_idle_serving=True,
    )
    assert r_self_64["eligible"] is True and r_self_64["tier"] == TIER_SELF_SHARED

    r_other_64 = classify_card(
        _card("gpu16", 1, "GPU-o64", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=64, processes=(p_other,)),
        need_gb=10, allow_idle_serving=True,
    )
    assert r_other_64["eligible"] is True and r_other_64["tier"] == TIER_OTHER_SHARED

    # util=65 (>=65) -> hard-rejected high_util even for self_user and even with allow_active_share=True
    for idx, proc in ((3, p_self), (4, p_other)):
        r_65 = classify_card(
            _card("gpu16", idx, f"GPU-u65-{idx}", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=65, processes=(proc,)),
            need_gb=1, allow_idle_serving=True, allow_active_share=True,
        )
        assert r_65["eligible"] is False
        assert r_65["tier"] is None
        assert r_65["reason"] == "high_util"


def test_free_vram_floor_80g_12_vs_11_9_and_24g_8_vs_7_9() -> None:
    p_self = GpuProcess(pid=201, process_name="python3", used_mib=10000, user="zengzhitao")

    # 80G (>=40 GiB) card: 12.0 GiB (12288 MiB) passes; 11.9 GiB (12185 MiB) hard-rejected below_share_free_floor
    free_12_0 = 12 * 1024
    free_11_9 = int(11.9 * 1024)
    r_80_ok = classify_card(
        _card("gpu52", 0, "GPU-80-ok", total_mib=81920, used_mib=81920 - free_12_0, free_mib=free_12_0, util_pct=20, processes=(p_self,)),
        need_gb=2, allow_idle_serving=True,
    )
    assert r_80_ok["eligible"] is True and r_80_ok["tier"] == TIER_SELF_SHARED
    assert r_80_ok["usable_mib"] == free_12_0 - 4096 - NON_ALLOCATOR_OVERHEAD_MIB

    r_80_low = classify_card(
        _card("gpu52", 1, "GPU-80-low", total_mib=81920, used_mib=81920 - free_11_9, free_mib=free_11_9, util_pct=20, processes=(p_self,)),
        need_gb=2, allow_idle_serving=True, allow_active_share=True,
    )
    assert r_80_low["eligible"] is False
    assert r_80_low["tier"] is None
    assert r_80_low["reason"] == "below_share_free_floor"

    # 24G (<40 GiB) card: 8.0 GiB (8192 MiB) passes; 7.9 GiB (8089 MiB) hard-rejected below_share_free_floor
    free_8_0 = 8 * 1024
    free_7_9 = int(7.9 * 1024)
    r_24_ok = classify_card(
        _card("gpu224", 0, "GPU-24-ok", total_mib=24576, used_mib=24576 - free_8_0, free_mib=free_8_0, util_pct=15, processes=(p_self,), model="NVIDIA GeForce RTX 3090"),
        need_gb=2, allow_idle_serving=True,
    )
    assert r_24_ok["eligible"] is True and r_24_ok["tier"] == TIER_SELF_SHARED
    assert r_24_ok["usable_mib"] == free_8_0 - 4096 - NON_ALLOCATOR_OVERHEAD_MIB

    r_24_low = classify_card(
        _card("gpu224", 1, "GPU-24-low", total_mib=24576, used_mib=24576 - free_7_9, free_mib=free_7_9, util_pct=15, processes=(p_self,), model="NVIDIA GeForce RTX 3090"),
        need_gb=2, allow_idle_serving=True, allow_active_share=True,
    )
    assert r_24_low["eligible"] is False
    assert r_24_low["tier"] is None
    assert r_24_low["reason"] == "below_share_free_floor"


def test_three_tier_priority_self_before_other_and_unknown_owner_fail_closed() -> None:
    p_self = GpuProcess(pid=301, process_name="python3", used_mib=50000, user="zengzhitao")
    p_other = GpuProcess(pid=302, process_name="sglang", used_mib=15000, user="dengshiwei", container_name="h3-sglang-tp4")
    p_unknown = GpuProcess(pid=303, process_name="python3", used_mib=15000, user="", container_owner="")
    p_root_no_owner = GpuProcess(pid=304, process_name="python3", used_mib=15000, user="root", container_owner="")
    p_root_self_label = GpuProcess(pid=305, process_name="python3", used_mib=15000, user="root", container_owner="zengzhitao")
    p_numeric_uid = GpuProcess(pid=306, process_name="python3", used_mib=15000, user="1001", container_owner="")

    # Tier 1 empty (even with less total free than an 80G card, still ranks #1)
    c_empty = classify_card(
        _card("gpu03", 0, "GPU-t1", total_mib=81920, used_mib=500, free_mib=81420, util_pct=0),
        need_gb=10, allow_idle_serving=True,
    )
    # Tier 2 self_shared (only 25G free, less than Tier 3's 65G free, MUST rank ahead of Tier 3!)
    c_self = classify_card(
        _card("gpu16", 0, "GPU-t2-self", total_mib=81920, used_mib=56920, free_mib=25000, util_pct=30, processes=(p_self,)),
        need_gb=10, allow_idle_serving=True,
    )
    # Tier 3 other_shared (65G free, other user)
    c_other = classify_card(
        _card("gpu52", 0, "GPU-t3-other", total_mib=81920, used_mib=16920, free_mib=65000, util_pct=0, processes=(p_other,)),
        need_gb=10, allow_idle_serving=True,
    )
    # Unknown / root / numeric UID owners ALL fail-closed into Tier 3 (6 GiB reserve + 1.5 GiB overhead)
    for tag, proc in (("unk", p_unknown), ("root", p_root_no_owner), ("uid", p_numeric_uid)):
        c_fc = classify_card(
            _card("gpu81", 0, f"GPU-{tag}", total_mib=81920, used_mib=16920, free_mib=65000, util_pct=5, processes=(proc,)),
            need_gb=10, allow_idle_serving=True,
        )
        assert c_fc["tier"] == TIER_OTHER_SHARED, f"{tag} must fail-closed to Tier 3"
        assert c_fc["tier_name"] == "other_shared"
        assert c_fc["reserve_mib"] == 6 * 1024
        assert c_fc["non_allocator_overhead_mib"] == NON_ALLOCATOR_OVERHEAD_MIB

    # Mixed card (zengzhitao + other) -> Tier 3 other_shared
    c_mixed = classify_card(
        _card("gpu81", 1, "GPU-mixed", total_mib=81920, used_mib=30000, free_mib=51920, util_pct=10, processes=(p_self, p_other)),
        need_gb=10, allow_idle_serving=True,
    )
    assert c_mixed["tier"] == TIER_OTHER_SHARED

    # Root container with user-writable container_owner="zengzhitao" MUST fail-closed to Tier 3 (anti-spoofing!)
    c_root_self = classify_card(
        _card("gpu81", 2, "GPU-root-self", total_mib=81920, used_mib=16920, free_mib=65000, util_pct=10, processes=(p_root_self_label,)),
        need_gb=10, allow_idle_serving=True,
    )
    assert c_root_self["tier"] == TIER_OTHER_SHARED
    assert c_root_self["reserve_mib"] == 6 * 1024

    # Strict 3-tier ranking: Tier 1 (empty) -> Tier 2 (self_shared) -> Tier 3 (other_shared)
    ranked = rank_eligible_cards([c_other, c_self, c_empty])
    assert [c["gpu_uuid"] for c in ranked] == ["GPU-t1", "GPU-t2-self", "GPU-t3-other"]


def test_crowded_processes_hard_reject() -> None:
    procs_3 = tuple(
        GpuProcess(pid=400 + i, process_name="python3", used_mib=5000, user="zengzhitao")
        for i in range(MAX_SHARE_PROCESSES)
    )
    procs_4 = tuple(
        GpuProcess(pid=400 + i, process_name="python3", used_mib=5000, user="zengzhitao")
        for i in range(MAX_SHARE_PROCESSES + 1)
    )
    r_3 = classify_card(
        _card("gpu16", 0, "GPU-3p", total_mib=81920, used_mib=15000, free_mib=66920, util_pct=20, processes=procs_3),
        need_gb=10, allow_idle_serving=True,
    )
    assert r_3["eligible"] is True and r_3["tier"] == TIER_SELF_SHARED

    r_4 = classify_card(
        _card("gpu16", 1, "GPU-4p", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=10, processes=procs_4),
        need_gb=10, allow_idle_serving=True, allow_active_share=True,
    )
    assert r_4["eligible"] is False
    assert r_4["tier"] is None
    assert r_4["reason"] == "crowded_processes"


def test_probe_v2_parses_linux_user_and_docker_owner_and_legacy_fails_closed() -> None:
    raw_v2 = "\n".join([
        "0, GPU-v2-0, NVIDIA A100-SXM4-80GB, 81920, 20000, 61920, 18",
        "1, GPU-v2-1, NVIDIA A100-SXM4-80GB, 81920, 39000, 42920, 0",
        "===APPS===",
        "APPS_OK",
        "GPU-v2-0, 1001, /usr/bin/python3, 19800",
        "GPU-v2-1, 2002, sgl_diffusion::scheduler, 38900",
        "===PROC===",
        "PROC_V2",
        "1001\tzengzhitao\t\tgen2-box-1\tgen2-dev:full\tpython3\x1ftrain.py",
        "2002\troot\tdengshiwei\th3-sglang-tp4\tsglang:latest\tpython3\x1f-m\x1fsglang.launch_server",
    ])
    cards = parse_probe_output("gpu81", raw_v2)
    assert len(cards) == 2
    assert cards[0].processes[0].effective_owner() == "zengzhitao"
    # Root container with untrusted label MUST fail-closed to "root" (never trusting Docker labels for self-ownership)
    assert cards[1].processes[0].effective_owner() == "root"

    cls0 = classify_card(cards[0], need_gb=10, allow_idle_serving=True)
    cls1 = classify_card(cards[1], need_gb=10, allow_idle_serving=True)
    assert cls0["tier"] == TIER_SELF_SHARED and cls0["tier_name"] == "self_shared"
    assert cls1["tier"] == TIER_OTHER_SHARED and cls1["tier_name"] == "other_shared"
    assert cls0["processes_summary"]["owners"] == ["zengzhitao"]
    assert cls1["processes_summary"]["owners"] == ["root"]

    # Legacy 4-column PROC output (no PROC_V2 header) fails closed as unknown owner -> Tier 3
    raw_legacy = "\n".join([
        "0, GPU-leg, NVIDIA A100-SXM4-80GB, 81920, 20000, 61920, 5",
        "===APPS===",
        "APPS_OK",
        "GPU-leg, 3003, python3, 19000",
        "===PROC===",
        "3003\tmybox\tgen2-dev:full\tpython3\x1ftrain.py",
    ])
    leg_cards = parse_probe_output("gpu16", raw_legacy)
    assert leg_cards[0].processes[0].effective_owner() == ""
    cls_leg = classify_card(leg_cards[0], need_gb=10, allow_idle_serving=True)
    assert cls_leg["tier"] == TIER_OTHER_SHARED
    assert cls_leg["processes_summary"]["unknown_owner_count"] == 1


def test_dedicated_mode_unchanged_and_legacy_policy_and_cli_compat(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # 1. Dedicated GpuContract remains unchanged (empty cards only, <2 GiB used/foreign)
    contract = GpuContract(min_free_gib=16.0, gpu_count=1)
    assert contract.eligible(Card(0, "GPU-0", "NVIDIA A100", 81920, 81000, 0)) is True
    assert contract.eligible(Card(1, "GPU-1", "NVIDIA A100", 81920, 60000, 20000)) is False
    assert contract.eligible(Card(2, "GPU-2", "NVIDIA A100", 81920, 79000, 0)) is False  # >2 GiB used

    # 2. Profile defaults: dedicated stays min_free_gib=16.0; cpu_dynamic_borrow defaults to 12.0 regardless of CPU worker
    p_ded = parse_profile(_base_kaggle_profile(tmp_path))
    assert p_ded["resources"]["gpu_borrow_mode"] == "dedicated"
    assert p_ded["resources"]["min_free_gib"] == 16.0

    p_dyn80 = parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", worker="gpu16"))
    assert p_dyn80["resources"]["min_free_gib"] == 12.0

    p_dyn24 = parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", worker="gpu224"))
    assert p_dyn24["resources"]["min_free_gib"] == 12.0

    p_dyn_8 = parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", worker="gpu16", min_free_gib=8.0))
    assert p_dyn_8["resources"]["min_free_gib"] == 8.0

    with pytest.raises(ValueError, match="min_free_gib"):
        parse_profile(_base_kaggle_profile(tmp_path, gpu_borrow_mode="cpu_dynamic_borrow", worker="gpu16", min_free_gib=7.9))

    # 3. Historical pre-Item-#145 LAUNCH_POLICY.json still passes validate_resume_policy
    old_policy = {"mode": "live", "dry_run": False, "worker": "gpu16", "adapters": {"eval": "Local"}}
    cur_policy = {
        "mode": "live", "dry_run": False, "worker": "gpu16",
        "gpu_borrow_mode": "dedicated", "gpu_borrow_allow_idle_serving": False,
        "adapters": {"eval": "Local", "gpu_borrow": "GpuJobRunner"},
    }
    validate_resume_policy(old_policy, cur_policy)

    # 4. Fine-grained CLI flags (--allow-self-share --no-allow-other-share) work alongside legacy --allow-idle-serving
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    p_other = GpuProcess(pid=701, process_name="python3", used_mib=20000, user="wangxinghong")
    c_other = _card("gpu16", 3, "GPU-other-3", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=15, processes=(p_other,))
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})
    host = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=True, gpu_borrow_allow_idle_serving=False)
    host.gpu_runner.configure_runtime(enabled=True, default_allow_idle_serving=False, ledger=GpuLedger(tmp_path / "s.json"))
    host.gpu_runner._local_host = "gpu16"
    host.gpu_runner._probe_host_fn = lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_other] if h == "gpu16" else []}
    sock = tmp_path / "h.sock"
    srv = HostSocket(sock, host)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # --allow-self-share --no-allow-other-share rejects other_shared card
        rc1 = cli.main(["gpu", "probe", "--mem-gib", "10", "--allow-self-share", "--no-allow-other-share", "--hosts", "gpu16"], sock_path=str(sock))
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["eligible_count"] == 0
        assert out1["cards"][0]["reason"] == "other_shared_disabled"

        # Legacy --allow-idle-serving opens both self_shared & other_shared under wide-tier guardrails
        rc2 = cli.main(["gpu", "probe", "--mem-gib", "10", "--allow-idle-serving", "--hosts", "gpu16"], sock_path=str(sock))
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["eligible_count"] == 1
        assert out2["recommended"]["tier"] == TIER_OTHER_SHARED
        assert out2["recommended"]["reserve_mib"] == 6 * 1024
    finally:
        host.gpu_runner.close()
        srv.shutdown()
        srv.server_close()

    # 5. OPENING.md accurately documents wide-tier 3-priority policy and buffers
    txt = opening(
        rules="# R", deadline=time.time() + 3600, has_tree=False, has_platform=False,
        artifact="candidate.py", entry="candidate.py",
        has_gpu_borrow=True, gpu_borrow_mode="cpu_dynamic_borrow", gpu_borrow_allow_idle_serving=True,
    )
    assert "self_shared" in txt and "other_shared" in txt
    assert "orphan_vram" in txt and "crowded_processes" in txt and "below_share_free_floor" in txt
    assert ">=4 GiB + 1.5 GiB" in txt and ">=6 GiB + 1.5 GiB" in txt


def test_codex_finding1_rejects_caller_self_user_override_and_docker_label_spoof(tmp_path: Path) -> None:
    run_dir, priv_dir = tmp_path / "run", tmp_path / "priv"
    (run_dir / "work").mkdir(parents=True)
    priv_dir.mkdir(parents=True)
    p_other = GpuProcess(pid=801, process_name="python3", used_mib=20000, user="wangxinghong", container_owner="zengzhitao")
    c_other = _card("gpu16", 3, "GPU-spoof", total_mib=81920, used_mib=20000, free_mib=61920, util_pct=15, processes=(p_other,))
    dummy_evals = SimpleNamespace(rows=lambda: [])
    dummy_submit = SimpleNamespace(bridge=None, status=lambda: {})
    dummy_assets = SimpleNamespace(mounts=lambda: {})
    host = Host(run_dir, priv_dir, dummy_evals, dummy_submit, dummy_assets, time.time() + 600, 1, live=True)
    host.gpu_runner.configure_runtime(enabled=True, ledger=GpuLedger(tmp_path / "s.json"))
    host.gpu_runner._local_host = "gpu16"
    host.gpu_runner._probe_host_fn = lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_other] if h == "gpu16" else []}

    # Caller cannot pass self_user via gpu.probe or gpu.run RPC
    with pytest.raises(ValueError, match="self_user"):
        host.dispatch("gpu.probe", {"need_gb": 5, "hosts": ["gpu16"], "self_user": "wangxinghong"})
    with pytest.raises(ValueError, match="self_user"):
        host.dispatch("gpu.run", {"need_gb": 5, "hosts": ["gpu16"], "self_user": "wangxinghong", "cmd": ["python3", "a.py"]})

    # Even with forged container_owner="zengzhitao", real OS user "wangxinghong" stays Tier 3 other_shared
    cls = classify_card(c_other, need_gb=5, allow_idle_serving=True)
    assert cls["tier"] == TIER_OTHER_SHARED and cls["reserve_mib"] == 6 * 1024


def test_codex_finding2_malformed_apps_line_fails_closed_as_telemetry_unknown() -> None:
    malformed_cases = [
        "0, GPU-m1, NVIDIA A100, 81920, 100, 81820, 0\n===APPS===\nAPPS_OK\nGPU-m1, [N/A], python3, 12000\n===PROC===\nPROC_V2\n",
        "0, GPU-m2, NVIDIA A100, 81920, 100, 81820, 0\n===APPS===\nAPPS_OK\n[Insufficient Permissions]\n===PROC===\nPROC_V2\n",
        "0, GPU-m3, NVIDIA A100, 81920, 100, 81820, 0\n===APPS===\nAPPS_OK\nGPU-m3, 12345\n===PROC===\nPROC_V2\n",
        "0, GPU-m4, NVIDIA A100, 81920, 100, 81820, 0\n===APPS===\nAPPS_OK\nFailed to initialize NVML\n===PROC===\nPROC_V2\n",
    ]
    for raw in malformed_cases:
        cards = parse_probe_output("gpu16", raw)
        assert len(cards) == 1
        assert cards[0].apps_known is False
        cls = classify_card(cards[0], need_gb=1, allow_idle_serving=True, allow_active_share=True)
        assert cls["eligible"] is False
        assert cls["tier"] is None
        assert cls["reason"] == "telemetry_unknown"


def test_codex_finding3_min_free_gib_wiring_per_candidate_card_size(tmp_path: Path) -> None:
    p_self = GpuProcess(pid=901, process_name="python3", used_mib=10000, user="zengzhitao")
    c_80_11_9 = _card("gpu16", 0, "GPU-80-119", total_mib=81920, used_mib=81920 - int(11.9 * 1024), free_mib=int(11.9 * 1024), util_pct=10, processes=(p_self,))
    c_80_18 = _card("gpu16", 1, "GPU-80-18", total_mib=81920, used_mib=81920 - 18 * 1024, free_mib=18 * 1024, util_pct=10, processes=(p_self,))
    c_24_8 = _card("gpu224", 0, "GPU-24-8", total_mib=24576, used_mib=24576 - 8 * 1024, free_mib=8 * 1024, util_pct=10, processes=(p_self,), model="RTX 3090")

    # Runner with min_free_gib=8.0: 80G card STILL enforces >=12G (11.9G rejected), while 24G card accepts 8.0G!
    r8 = GpuJobRunner(
        tmp_path / "r8", tmp_path / "p8",
        default_allow_idle_serving=True, min_free_gib=8.0,
        ledger=GpuLedger(tmp_path / "s8.json"), local_host="gpu16",
        probe_host_fn=lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_80_11_9, c_80_18] if h == "gpu16" else [c_24_8]},
    )
    p8_80 = r8.probe(need_gb=2, hosts=["gpu16"], enforce_shared=False)
    by_id = {c["gpu_uuid"]: c for c in p8_80["cards"]}
    assert by_id["GPU-80-119"]["reason"] == "below_share_free_floor"
    assert by_id["GPU-80-18"]["eligible"] is True

    p8_24 = r8.probe(need_gb=2, hosts=["gpu224"], enforce_shared=False)
    assert p8_24["cards"][0]["eligible"] is True

    # Runner configured with stricter min_free_gib=20.0 (wired from 24020/profile) rejects 18G free card!
    r20 = GpuJobRunner(
        tmp_path / "r20", tmp_path / "p20",
        default_allow_idle_serving=True, min_free_gib=20.0,
        ledger=GpuLedger(tmp_path / "s20.json"), local_host="gpu16",
        probe_host_fn=lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_80_18]},
    )
    p20 = r20.probe(need_gb=2, hosts=["gpu16"], enforce_shared=False)
    assert p20["cards"][0]["eligible"] is False
    assert p20["cards"][0]["reason"] == "below_share_free_floor"


def test_codex_finding5_legacy_resume_scope_and_oom_retry_never_crosses_unauthorized_tier(tmp_path: Path) -> None:
    # 1. Legacy LAUNCH_POLICY.json with allow_idle_serving=True (no gpu_borrow_share_scope) normalizes to idle_serving_only
    legacy_pol = {"mode": "live", "dry_run": False, "worker": "gpu16", "gpu_borrow_mode": "cpu_dynamic_borrow", "gpu_borrow_allow_idle_serving": True}
    resumed_ok = {**legacy_pol, "gpu_borrow_share_scope": "idle_serving_only"}
    validate_resume_policy(legacy_pol, resumed_ok)
    with pytest.raises(ValueError, match="gpu_borrow_share_scope"):
        validate_resume_policy(legacy_pol, {**legacy_pol, "gpu_borrow_share_scope": "wide_tier"})

    # legacy_idle_serving_only=True allows idle serving (<5% + serving) but rejects active/non-serving other cards
    p_srv = GpuProcess(pid=1, process_name="sgl_diffusion::scheduler", used_mib=30000, container_name="h3-sglang-tp4", user="root")
    p_train = GpuProcess(pid=2, process_name="python3", used_mib=30000, user="wangxinghong")
    c_srv = _card("gpu81", 0, "GPU-srv", total_mib=81920, used_mib=30000, free_mib=51920, util_pct=0, processes=(p_srv,))
    c_train = _card("gpu81", 1, "GPU-trn", total_mib=81920, used_mib=30000, free_mib=51920, util_pct=15, processes=(p_train,))
    assert classify_card(c_srv, need_gb=10, allow_idle_serving=True, legacy_idle_serving_only=True)["eligible"] is True
    r_trn = classify_card(c_train, need_gb=10, allow_idle_serving=True, legacy_idle_serving_only=True)
    assert r_trn["eligible"] is False and r_trn["reason"] == "legacy_idle_serving_only"

    # 2. OOM retry with allow_self_share=True, allow_other_share=False NEVER jumps into unauthorized Tier 3 other card!
    p_self = GpuProcess(pid=3, process_name="python3", used_mib=50000, user="zengzhitao")
    c_self_25 = _card("gpu16", 0, "GPU-self-25", total_mib=81920, used_mib=56920, free_mib=25000, util_pct=10, processes=(p_self,))
    c_other_65 = _card("gpu16", 1, "GPU-other-65", total_mib=81920, used_mib=16920, free_mib=65000, util_pct=5, processes=(p_train,))
    fake = _FakeDocker("gpu16", [{"rc": 1, "log": "torch.OutOfMemoryError: CUDA out of memory\n"}])
    runner = GpuJobRunner(
        tmp_path / "oom_r", tmp_path / "oom_p",
        ledger=GpuLedger(tmp_path / "oom_s.json"),
        probe_host_fn=lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_self_25, c_other_65] if h == "gpu16" else []},
        docker_factory=lambda h, _i, _p: fake,
        local_host="gpu16",
        sleep=lambda _: None,
    )
    sub = runner.submit({
        "need_gb": 10, "hosts": ["gpu16"], "max_retries": 2,
        "allow_self_share": True, "allow_other_share": False,
        "cmd": ["python3", "train.py"],
    })
    rec = _wait_job(runner, sub["job_id"])
    assert rec["state"] == "failed" and rec["error_code"] == "no_eligible_gpu"
    assert len(rec["attempts"]) == 1
    assert rec["attempts"][0]["gpu_uuid"] == "GPU-self-25"

    # 3. Direct rank_eligible_cards max_tier guard filters Tier 3 even if marked eligible
    cls_other = classify_card(c_other_65, need_gb=10, allow_idle_serving=True)
    cls_self = classify_card(c_self_25, need_gb=10, allow_idle_serving=True)
    ranked = rank_eligible_cards([cls_self, cls_other], min_preferred_usable_mib=30 * 1024, max_tier=TIER_SELF_SHARED)
    assert [c["gpu_uuid"] for c in ranked] == ["GPU-self-25"]


def test_codex_finding6_prestart_second_admission_allocator_cap_precision_6656_vs_6651(tmp_path: Path) -> None:
    """When adjusted_usable=6656 MiB on 81920 MiB card, floor(0.0812*81920)=6651 MiB < need=6656 MiB -> must reject & release slot!"""
    from integrations.gen2_thin._gpu import TargetBusy

    ledger = GpuLedger(tmp_path / "cap_sched.json")
    # Pre-seed an active borrow slot holding 1024 MiB so fresh usable (7680 MiB) drops to adjusted_usable=6656 MiB!
    p_self = GpuProcess(pid=4, process_name="python3", used_mib=68608, user="zengzhitao")
    # free_mib = 13312 (13.0 GiB) -> fresh usable = 13312 - 4096 - 1536 = 7680 MiB (>= 6656 MiB, so fresh_cls passes!)
    c_card = _card("gpu16", 0, "GPU-cap-exact", total_mib=81920, used_mib=81920 - 13312, free_mib=13312, util_pct=10, processes=(p_self,))
    prior_slot, _, _ = ledger.reserve_borrow_slot(
        host="gpu16", gpu_index=0, gpu_uuid="GPU-cap-exact",
        job_id="prior-job", run_id="prior-run", container_name="prior-box",
        fresh_usable_mib=7680, requested_budget_mib=1024, need_mib=1024, expires_at=time.time() + 600,
    )
    runner = GpuJobRunner(
        tmp_path / "cap_r", tmp_path / "cap_p",
        default_allow_idle_serving=True,
        ledger=ledger,
        probe_host_fn=lambda h, **kw: {"host": h, "ok": True, "error": None, "cards": [c_card]},
        local_host="gpu16",
    )
    chosen = classify_card(c_card, need_gb=6.5, allow_idle_serving=True)
    assert chosen["eligible"] is True  # Without concurrent slot, 7680 MiB passes
    spec = {
        "need_gb": 6.5,  # 6656 MiB
        "reserve_gb": None,
        "max_gb": None,
        "allow_idle_serving": True,
        "allow_active_share": False,
        "allow_self_share": None,
        "allow_other_share": None,
        "legacy_idle_serving_only": False,
    }
    with pytest.raises(TargetBusy, match=r"cap=6651MiB < need=6656MiB"):
        runner._fresh_card_and_reserve(
            job_id="gjob-captest",
            container_name="gen2-gpu-captest",
            chosen=chosen,
            spec=spec,
            expires_at=time.time() + 600,
        )
    # Verify rejected slot was cleanly released (only prior_slot remains!)
    _, slots = ledger.snapshot()
    assert [s["slot_id"] for s in slots] == [prior_slot]
