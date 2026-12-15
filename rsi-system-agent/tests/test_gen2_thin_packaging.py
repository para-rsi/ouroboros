"""Offline purity and packaging tests for the standalone gen2_thin v0.1.1 pure-plumbing wheel."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_gen2_thin_wheel import EXCLUDED_MODULES, build_release


def test_gen2_thin_wheel_excludes_business_modules_and_passes_isolated_import(tmp_path):
    out_dir = tmp_path / "release-v0.1.7"
    manifest = build_release(out_dir)

    assert manifest["version"] == "0.1.7"
    assert manifest["purity_check"]["ok"] is True
    assert manifest["purity_check"]["leaks"] == []
    assert manifest["purity_check"]["loaded_count"] >= 25

    wheel_path = out_dir / manifest["wheel_filename"]
    assert wheel_path.is_file()
    manifest_path = out_dir / "MANIFEST.json"
    assert manifest_path.is_file()
    parsed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert parsed_manifest["wheel_sha256"] == manifest["wheel_sha256"]

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        forbidden_tokens = (
            "Zero NIST",
            "ntl-oot15",
            "name-that-llm",
            "S_state",
            "S_speed",
            "S_flow",
            "by_regime",
            "by_corridor",
            "prior_t0_acceptance",
            "围绕旧起点连续多轮无净增",
            "选方向、破局构想或关键挑刺",
            "破平台期仅附题面",
        )
        for member in sorted(names):
            if member.endswith((".py", ".ts", ".mjs")):
                text = zf.read(member).decode("utf-8", errors="ignore")
                for token in forbidden_tokens:
                    assert token not in text, f"Forbidden single-task/prescription token {token!r} found in {member}"
    for excluded in EXCLUDED_MODULES:
        assert f"gen2_thin/{excluded}" not in names
    assert "gen2_thin/quota_routing.py" in names
    assert "gen2_thin/pi_extensions/async-runtime.ts" in names
    assert "gen2_thin/pi_extensions/director.mjs" in names
    assert "gen2_thin/pi_extensions/async-subagent.ts" in names
    assert "gen2_thin/pi_extensions/headless-compaction.ts" in names
    assert "gen2_thin/pi_extensions/output-truncation.ts" in names


def test_gen2_thin_wheel_runtime_plumbing_smoke_without_gen2_ops_or_kaggle(tmp_path):
    out_dir = tmp_path / "release-smoke"
    manifest = build_release(out_dir)
    wheel_path = out_dir / manifest["wheel_filename"]
    work_tmp = tmp_path / "sandbox-smoke"
    work_tmp.mkdir()

    script = f"""
import json, pathlib, sys
sys.path.insert(0, {str(wheel_path)!r})
root = pathlib.Path({str(work_tmp)!r})

from gen2_thin._contracts import artifact_hash, verify_delivery
from gen2_thin._errors import SubmitCircuitBreakerError, SubscriptionAuthError, is_subscription_auth_error
from gen2_thin._gpu import Card, GpuContract, GpuLedger, SITES
from gen2_thin._host import identifier, locked, read_object, redact_text, write_object
from gen2_thin.box import Docker, Limits
from gen2_thin.executor import Pi
from gen2_thin.model_budget import Pricing, RequestBudget
from gen2_thin.telemetry_export import PiTelemetryExporter

# 1. Verify gpu224 24G tier & GpuLedger lease claim/release cycle
assert "gpu224" in SITES and SITES["gpu224"].vram_gib == 24
ledger = GpuLedger(root / "sched.json")
card = Card(0, "GPU-1111", "NVIDIA GeForce RTX 3090", 24576, 24000, 0)
lease = ledger.claim("gpu224", "smoke-run", 12345, 9999999999.0, GpuContract(min_free_gib=20.0), lambda: {{0: card}}, container_name="gen2-smoke-box")
assert lease["gpu_index"] == 0 and lease["active"] is True
assert ledger.release_container(lease, lambda cid: "removed") is True
assert lease["active"] is False

# 2. Verify SQLite WAL budget + Pi telemetry export
pricing_doc = {{"model": "gpt-6.2-sol", "context_window": 200000, "max_output_tokens": 16384, "input_per_million": "1.0", "output_per_million": "2.0"}}
budget = RequestBudget(
    root / "budget.sqlite",
    "darvin-smoke-01",
    9999999999.0,
    max_requests=5,
    max_cost_usd="2.00",
    account="smoke",
    account_max_cost_usd="2.00",
    account_max_in_flight=2,
    max_in_flight=2,
    pricing=pricing_doc,
)
ticket = budget.reserve(1000, "smoke")
budget.settle(ticket, budget.pricing.price(1000, 500, 200, 0))
telem_dir = root / "pi-sessions"
exporter = PiTelemetryExporter("darvin-smoke-01", run_dir=root / "run", export_dir=telem_dir)
assert exporter.record({{
    "timestamp": 1796620000.0,
    "request_started_at": 1796619999.0,
    "path": "/v1/responses",
    "status": 200,
    "stream_complete": True,
    "upstream_mode": "gateway",
    "requested_model": "gpt-6.2-sol",
    "upstream_model": "gpt-6.2-sol",
    "upstream_response_id": "resp_smoke_1",
    "usage": {{"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 500}},
}}) is True
out_file = telem_dir / "darvin-smoke-01.jsonl"
assert out_file.is_file() and (out_file.stat().st_mode & 0o777) == 0o600

# 3. Verify artifact hashing and zero business module leaks
art = root / "cand.json"
art.write_text('{{"ok": true}}\\n', encoding="utf-8")
sha = artifact_hash(art)
verify_delivery(art, {{"kind": "file", "sha256": sha, "entry": "cand.json", "entry_sha256": __import__("gen2_thin._contracts", fromlist=["digest"]).digest(art)}})

# 4. Verify no business/gen2_ops/kaggle modules were imported
bad = [m for m in sys.modules if m.startswith(("integrations", "gen2_harness", "kaggle", "rsi_agent", "scripts"))]
assert not bad, f"Unexpected leaked modules: {{bad}}"
print(json.dumps({{"ok": True, "budget_requests": budget.status()["requests"], "sha": sha}}))
"""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", script], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, f"Standalone smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["budget_requests"] == 1
