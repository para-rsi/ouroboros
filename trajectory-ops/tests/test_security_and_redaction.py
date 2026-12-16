"""Security invariants: path confinement, atomic I/O, flock, and G2 dual-scanner redaction."""
from __future__ import annotations
import base64
import fcntl
import json
import os
import stat
from pathlib import Path
import pytest
from trajectory_ops.common import (
    append_private_jsonl, assert_confined_to, atomic_write_json, bounded_file_lock,
    file_lock, nonblocking_file_lock, paths_overlap, read_nonblocking_bounded,
    shared_file_lock, validate_no_symlink_ancestors, validate_single_segment,
)
from trajectory_ops.redactor import (
    ChainRedactionContext, IndependentByteEntropyScanner, LaneDenyList,
    RuleStructuredScanner, ScanFinding, dry_run_redact_jsonl_sample,
    is_valid_ss58_address, make_synthetic_ss58, redact_batch,
)


def test_path_confinement_symlinks_traversal_and_nonblocking_fifo(tmp_path: Path) -> None:
    root = tmp_path / "confined"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")
    link = root / "escape"
    link.symlink_to(outside)

    assert assert_confined_to(root / "ok/file.txt", root, allow_missing_leaf=True) == (root / "ok/file.txt")
    with pytest.raises(ValueError):
        assert_confined_to(root / "../outside/secret.txt", root)
    with pytest.raises(ValueError):
        assert_confined_to(link / "secret.txt", root)
    with pytest.raises(ValueError):
        validate_no_symlink_ancestors(link / "secret.txt")
    with pytest.raises(ValueError):
        validate_single_segment("../bad", "run_id")
    assert validate_single_segment("gen2-ok_1.0", "run_id") == "gen2-ok_1.0"
    assert paths_overlap(root, root / "sub") is True
    assert paths_overlap(root, outside) is False

    fifo = tmp_path / "pipe.fifo"
    os.mkfifo(fifo)
    data, _, err = read_nonblocking_bounded(fifo, 1024)
    assert data is None and err == "non_regular_rejected"
    data_s, _, err_s = read_nonblocking_bounded(link, 1024)
    assert data_s is None and err_s == "symlink_rejected"


def test_atomic_writes_private_permissions_and_flock_contention(tmp_path: Path) -> None:
    out = tmp_path / "priv/state.json"
    atomic_write_json(out, {"ok": True}, mode=0o600, confined_root=tmp_path)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert stat.S_IMODE(out.parent.stat().st_mode) == 0o700

    jl = tmp_path / "priv/log.jsonl"
    append_private_jsonl(jl, {"seq": 1}, confined_root=tmp_path)
    append_private_jsonl(jl, {"seq": 2}, confined_root=tmp_path)
    assert [json.loads(ln)["seq"] for ln in jl.read_text(encoding="utf-8").splitlines()] == [1, 2]

    lock_p = tmp_path / "locks/job.lock"
    with file_lock(lock_p, confined_root=tmp_path) as acq:
        assert acq is True
        with nonblocking_file_lock(lock_p, confined_root=tmp_path) as acq_nb:
            assert acq_nb is False
        with bounded_file_lock(lock_p, timeout_sec=0.05, confined_root=tmp_path) as acq_to:
            assert acq_to is False
    with shared_file_lock(lock_p, confined_root=tmp_path) as acq_sh:
        assert acq_sh is True


def test_g2_redaction_dual_scanners_ss58_base64_and_cross_lane_deny(tmp_path: Path) -> None:
    ss58 = make_synthetic_ss58(b"\x11" * 32, prefix=42)
    assert is_valid_ss58_address(ss58) is True
    assert is_valid_ss58_address(ss58[:-1] + ("1" if ss58[-1] != "1" else "2")) is False

    live_deny_file = tmp_path / "live_deny.json"
    live_deny_file.write_text(json.dumps({
        "schema": "rule0-lane-config-v1", "lane": "live", "terms": ["SecretCompAlpha"],
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        LaneDenyList.from_file(live_deny_file, expected_lane="research_dev")

    ctx = ChainRedactionContext(
        lane="live", lane_salt="live-salt-202612", chain_root="chain-a",
        deny_list_path=live_deny_file,
    )
    b64_secret = base64.b64encode(b"sk-proj-AbCdEfGhIjKlMnOpQrStUvWx").decode("ascii")
    rec = {
        "type": "toolCall",
        "id": "call_raw_99",
        "job_id": "job_raw_123",
        "thinkingSignature": "opaque_sig_drop_me",
        "api_key": "sk-proj-1234567890abcdefghij",
        "nested_cred": {"username": "alice", "key": "kag_secret_1234567890"},
        "sha256": "a" * 64,
        "recent_log_lines": [json.dumps({"type": "turn", "status": "ok", "api_key": "drop"}), "{bad_trunc"],
        "text": (
            f"IP 172.28.4.16 path /home/bob/data email a@b.co addr {ss58} "
            f"b64 {b64_secret} term SecretCompAlpha"
        ),
        "embedded": json.dumps({"authorization": "Bearer xyz1234567890", "note": "ok"}),
    }
    res = redact_batch([rec], context=ctx)
    assert res["status"] == "passed"
    assert res["scanner_a_hits"] == 0 and res["scanner_b_hits"] == 0
    pub = res["published_records"][0]
    assert "thinkingSignature" not in pub and "api_key" not in pub
    assert "key" not in pub["nested_cred"]
    assert pub["sha256"] == "a" * 64
    assert pub["job_id"].startswith("job_") and pub["id"].startswith("tc_")
    assert len(pub["parsed_recent_events"]) == 1
    assert ss58 not in pub["text"] and "172.28.4.16" not in pub["text"]
    assert "/home/bob" not in pub["text"] and "SecretCompAlpha" not in pub["text"]
    assert "Bearer" not in pub["embedded"]

    # Both independent scanners catch unredacted leaks & produce frozen ScanFinding dicts
    raw_leak = {"text": f"sk-proj-1234567890abcdefghij {ss58} 192.168.1.9 SecretCompAlpha"}
    fa = RuleStructuredScanner(deny_list=ctx.resolve_deny_list()).scan_record(raw_leak)
    fb = IndependentByteEntropyScanner(deny_list=ctx.resolve_deny_list()).scan_record(raw_leak)
    assert len(fa) >= 4 and len(fb) >= 4
    assert isinstance(fa[0], ScanFinding) and "category" in fa[0].__dict__

    # Unknown content block or binary bytes triggers fail-closed quarantine
    qres = redact_batch([{"content": [{"type": "mystery_block", "data": "x"}]}], context=ctx)
    assert qres["status"] == "quarantined" and qres["published_records"] == []

    # dry_run_redact_jsonl_sample flags corrupt lines fail-closed
    sample = tmp_path / "sample.jsonl"
    sample.write_text('{"text": "clean"}\n{broken\n', encoding="utf-8")
    dres = dry_run_redact_jsonl_sample(sample, context=ctx)
    assert dres["status"] == "quarantined" and dres["bad_line_count"] == 1
