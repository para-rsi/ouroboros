"""Tests for gpu224 (6x RTX 3090 24G) Gen 2 pool registration, VRAM tier guard, and Docker 24 compat."""

from pathlib import Path
from subprocess import CompletedProcess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness import gpu_switch, presets
from gen2_harness.gpu_switch import GpuSwitch
from gen2_harness.host_handoff import (
    DEFAULT_WORKER_ORDER,
    SITES,
    HostHandoff,
    choose_worker_site,
    cockpit_probe,
    select_worker_sites,
    site_matches_gpu_contract,
)
from integrations.gen2_ops.gpu_ledger import GpuContract
from integrations.gen2_thin.boundary import mount_arg
from integrations.gen2_thin.box import Docker
import scripts.gen2_run as gen2_run


def test_gpu224_registered_as_24g_rtx3090_tier():
    assert "gpu224" in SITES
    site = SITES["gpu224"]
    assert site.hostname == "gpu224"
    assert site.ip == "172.27.128.224"
    assert site.gpu_count == 6
    assert site.vram_gib == 24
    assert site.vram_tier == "24g"
    assert "3090" in site.gpu_model
    assert site.cuda == "12.4"
    # Default priority order preserves H100 (gpu52) -> A100 (gpu81/gpu16/gpu03) before 24G (gpu224).
    assert DEFAULT_WORKER_ORDER == ("gpu52", "gpu81", "gpu16", "gpu03", "gpu224")
    assert list(SITES.keys())[-1] == "gpu224"


def test_current_host_maps_m7_model_gpu16_to_gpu224(monkeypatch):
    monkeypatch.setattr(presets.socket, "gethostname", lambda: "m7-model-gpu16")
    assert presets.current_host() == "gpu224"
    monkeypatch.setattr(presets.socket, "gethostname", lambda: "ucloud-wlcb-gpu-016")
    assert presets.current_host() == "gpu16"
    monkeypatch.setattr(presets.socket, "gethostname", lambda: "ucloud-wlcb-gpu-052")
    assert presets.current_host() == "gpu52"
    monkeypatch.setattr(presets.socket, "gethostname", lambda: "ucloud-wlcb-gpu-081")
    assert presets.current_host() == "gpu81"


def test_vram_tier_filtering_protects_large_models_and_allows_small_or_cpu():
    # >= 40G / 80G large-model workloads must never include gpu224
    for min_gib in (40, 48, 80):
        eligible = [s.hostname for s in select_worker_sites(min_free_gib=min_gib)]
        assert "gpu224" not in eligible
        assert eligible == ["gpu52", "gpu81", "gpu16", "gpu03"]
        assert not site_matches_gpu_contract(SITES["gpu224"], min_free_gib=min_gib)

    # <= 24G workloads include gpu224 at lowest priority after H100/A100
    eligible_small = [s.hostname for s in select_worker_sites(min_free_gib=16)]
    assert eligible_small == ["gpu52", "gpu81", "gpu16", "gpu03", "gpu224"]

    # Explicit 3090 allowlist targets gpu224 only
    assert [s.hostname for s in select_worker_sites(min_free_gib=16, gpu_model_allowlist=("3090",))] == ["gpu224"]
    # Explicit H100 allowlist excludes gpu224
    assert [s.hostname for s in select_worker_sites(min_free_gib=16, gpu_model_allowlist=("H100",))] == ["gpu52"]


def test_choose_worker_site_priority_and_auto_fallback():
    all_80g_busy_224_free = {
        "gpu52": [dict(index=0, model="NVIDIA H100", used_mib=70000, free_mib=11920)],
        "gpu81": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu16": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu03": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu224": [dict(index=i, model="NVIDIA GeForce RTX 3090", used_mib=11, free_mib=24565) for i in range(6)],
    }
    # Large 40G/80G model gets None rather than mis-scheduling onto 24G gpu224
    assert choose_worker_site(all_80g_busy_224_free, min_free_gib=40) is None
    assert choose_worker_site(all_80g_busy_224_free, min_free_gib=80) is None

    # Small 16G/20G model automatically falls back to idle gpu224
    assert choose_worker_site(all_80g_busy_224_free, min_free_gib=16) == "gpu224"
    assert choose_worker_site(all_80g_busy_224_free, min_free_gib=20, gpu_count=2) == "gpu224"

    # When H100 (gpu52) and A100 (gpu81) are free, original priority H100 -> A100 is preserved
    h100_and_a100_free = {
        **all_80g_busy_224_free,
        "gpu52": [dict(index=0, model="NVIDIA H100", used_mib=10, free_mib=81910)],
        "gpu81": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=10, free_mib=81910)],
    }
    assert choose_worker_site(h100_and_a100_free, min_free_gib=16) == "gpu52"
    a100_free = {
        **all_80g_busy_224_free,
        "gpu81": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=10, free_mib=81910)],
        "gpu16": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=10, free_mib=81910)],
    }
    assert choose_worker_site(a100_free, min_free_gib=16) == "gpu81"

    # CPU-only workload can auto-schedule onto gpu224 when it is the online host
    assert choose_worker_site({"gpu224": all_80g_busy_224_free["gpu224"]}, min_free_gib=80, gpu=False) == "gpu224"


def test_host_handoff_never_downgrades_80g_to_24g_but_allows_small_vram(tmp_path):
    root = tmp_path / "run1"
    root.mkdir()
    inv_only_224_free = {
        "gpu52": [dict(index=0, model="NVIDIA H100", used_mib=70000, free_mib=11920)],
        "gpu16": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu03": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu81": [dict(index=0, model="NVIDIA A100-SXM4-80GB", used_mib=70000, free_mib=11920)],
        "gpu224": [dict(index=0, model="NVIDIA GeForce RTX 3090", used_mib=11, free_mib=24565)],
    }
    # Default 80G-origin handoff from gpu52 must not downgrade to 24G gpu224
    handoff_80g = HostHandoff(root, "gpu52", 0, probe=lambda: inv_only_224_free, shared_root=tmp_path)
    assert handoff_80g.request("oom")["status"] == "no_free_gpu_in_cluster"

    # Explicit >=40G requirement also never targets gpu224
    handoff_40g = HostHandoff(root, "gpu52", 0, probe=lambda: inv_only_224_free, shared_root=tmp_path, min_free_gib=40)
    assert handoff_40g.request("oom")["status"] == "no_free_gpu_in_cluster"

    # Small 16G requirement CAN hand off to gpu224
    handoff_16g = HostHandoff(root, "gpu52", 0, probe=lambda: inv_only_224_free, shared_root=tmp_path, min_free_gib=16)
    res = handoff_16g.request("contended")
    assert res["status"] == "handoff_scheduled"
    assert res["target_host"] == "gpu224"
    assert res["target_gpu_index"] == 0


def test_gpu_switch_handles_24g_rtx3090_without_false_contention(tmp_path, monkeypatch):
    gpu_rows = [
        "0, GPU-3090-0, NVIDIA GeForce RTX 3090, 24576, 24565",
        "1, GPU-3090-1, NVIDIA GeForce RTX 3090, 24576, 24565",
    ]

    def fake_smi(command, *, text, timeout, stderr):
        if command[1].startswith("--query-gpu="):
            return "\n".join(gpu_rows)
        return ""

    monkeypatch.setattr(gpu_switch.subprocess, "check_output", fake_smi)
    monkeypatch.delenv("RSI_GPU_ALLOWED_INDICES", raising=False)
    scheduler = tmp_path / "sched.json"
    scheduler.write_text('{"reservations": {}}')
    with GpuSwitch(0, "gpu224", leases=tmp_path / "leases", scheduler=scheduler, claim_idle=True) as sw:
        st = sw.status()
        assert st["gpu_contention"] is False
        assert st["available_free_gpus"] == [1]


def test_gen2_run_worker_cli_and_resolve_worker_tier_guard():
    parser = gen2_run.build_parser()
    parsed = parser.parse_args(["--worker", "gpu224", "--gpu", "--min-free-gib", "16"])
    assert parsed.worker == "gpu224"
    parsed_auto = parser.parse_args(["--worker", "auto", "--gpu", "--min-free-gib", "40"])
    assert parsed_auto.worker == "auto"

    # Explicit --worker gpu224 rejected for >=40G GPU contract
    with pytest.raises(ValueError, match="does not satisfy GPU contract"):
        gen2_run.resolve_worker("gpu224", contract=GpuContract(40), gpu=True)

    # Explicit --worker gpu224 accepted for <=24G GPU contract or CPU-only
    assert gen2_run.resolve_worker("gpu224", contract=GpuContract(16), gpu=True) == "gpu224"
    assert gen2_run.resolve_worker("gpu224", contract=GpuContract(80), gpu=False) == "gpu224"

    # --worker auto excludes gpu224 for 40G tasks, selects gpu224 for 16G when 80G hosts are busy
    inv = {
        "gpu52": [dict(index=0, model="NVIDIA H100", used_mib=70000, free_mib=11920)],
        "gpu224": [dict(index=0, model="NVIDIA GeForce RTX 3090", used_mib=11, free_mib=24565)],
    }
    with pytest.raises(ValueError, match="no eligible worker available"):
        gen2_run.resolve_worker("auto", contract=GpuContract(40), gpu=True, probe=lambda: inv)
    assert gen2_run.resolve_worker("auto", contract=GpuContract(16), gpu=True, probe=lambda: inv) == "gpu224"


def test_docker24_compat_mount_arg_and_image_rootfs_verification(monkeypatch):
    # mount_arg supports omitting bind-recursive=readonly for Docker 24.0.4
    assert "bind-recursive=readonly" in mount_arg("/mnt/zt/disk4", "/inputs", True, recursive_readonly=True)
    arg24 = mount_arg("/mnt/zt/disk4", "/inputs", True, recursive_readonly=False)
    assert "readonly,bind-propagation=rprivate" in arg24
    assert "bind-recursive" not in arg24

    # Docker.supports_bind_recursive detects Docker 24.0.4 vs 29.5.3
    d24 = Docker("gen2-dev:full", ssh=("ssh", "zengzhitao@172.27.128.224"))
    monkeypatch.setattr(d24, "read", lambda args, timeout=15: CompletedProcess(args, 0, "24.0.4\n", ""))
    assert d24.supports_bind_recursive() is False

    d29 = Docker("gen2-dev:full", ssh=("ssh", "zengzhitao@172.28.4.81"))
    monkeypatch.setattr(d29, "read", lambda args, timeout=15: CompletedProcess(args, 0, "29.5.3\n", ""))
    assert d29.supports_bind_recursive() is True

    # verify_worker_image accepts Docker 24 config digest when RootFS layers match GPU16 verified image
    layers = ("sha256:layer1", "sha256:layer2")
    manifest = {"image_id": "sha256:bc0669ad05ca"}
    remote_ok = SimpleNamespace(
        image="gen2-dev:full",
        image_profile="full",
        verify_image=lambda: "sha256:db50d916c1fd",
        image_rootfs_layers=lambda: layers,
    )
    local_ref = SimpleNamespace(
        verify_image=lambda: "sha256:bc0669ad05ca",
        image_rootfs_layers=lambda: layers,
    )
    assert gen2_run.verify_worker_image(remote_ok, manifest, worker="gpu224", local_docker=local_ref) == "sha256:db50d916c1fd"

    # Tampered layers are still rejected
    remote_bad = SimpleNamespace(
        image="gen2-dev:full",
        image_profile="full",
        verify_image=lambda: "sha256:badbadbad",
        image_rootfs_layers=lambda: ("sha256:tampered",),
    )
    with pytest.raises(ValueError, match="frozen image receipt"):
        gen2_run.verify_worker_image(remote_bad, manifest, worker="gpu224", local_docker=local_ref)


def test_cockpit_probe_parses_five_machines_including_gpu224(monkeypatch):
    payload = {
        "machines": [
            {"machine_id": "local", "name": "GPU16", "last_probe": {"status": "online", "gpus": [{"index": 0, "name": "NVIDIA A100-SXM4-80GB", "memory_used_mb": 100, "memory_total_mb": 81920}]}},
            {"machine_id": "gpu224", "name": "GPU224", "last_probe": {"status": "online", "hostname": "m7-model-gpu16", "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "memory_used_mb": 11, "memory_total_mb": 24576}]}},
        ]
    }
    import io, json
    from gen2_harness import host_handoff

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(host_handoff, "build_opener", lambda *a, **kw: SimpleNamespace(open=lambda url, timeout=3: _Resp(json.dumps(payload).encode())))
    inv = cockpit_probe("http://127.0.0.1:4016/api/simple/machines")
    assert set(inv) == {"gpu16", "gpu224"}
    assert inv["gpu224"][0]["free_mib"] == 24565
    assert "3090" in inv["gpu224"][0]["model"]
