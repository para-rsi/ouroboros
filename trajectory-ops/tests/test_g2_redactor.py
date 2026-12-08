"""G2 test suite: 72 synthetic canaries (100% recall), 120 legit SHAs (<=1% FP),
Codex Must-Fix #5/#6/#7 regressions (independent dual scanners, zero plaintext in quarantine,
deterministic dynamic keys, cross-lane mapper enforcement, parent_session_id), and real read-only dry-run.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from trajectory_ops.redactor import (
    ChainIdMapper,
    ChainRedactionContext,
    IndependentByteEntropyScanner,
    RuleStructuredScanner,
    dry_run_redact_jsonl_sample,
    is_valid_ss58_address,
    make_synthetic_ss58,
    redact_batch,
)


def _build_synthetic_canaries(deny_term: str) -> list[tuple[str, dict[str, Any], str]]:
    """Return 72 synthetic canary test cases covering all G2 + Codex Must-Fix #5/#6/#7 vectors."""
    cases: list[tuple[str, dict[str, Any], str]] = []

    def add(name: str, rec: dict[str, Any], needle: str) -> None:
        cases.append((name, rec, needle))

    # 1-6: OpenAI / Anthropic / vendor sk-* & pk-*
    add("openai_sk_proj", {"text": "use key sk-proj-AbCdEf1234567890XyZwVuTsRq"}, "sk-proj-AbCdEf1234567890XyZwVuTsRq")
    add("anthropic_sk_ant", {"text": "ANTHROPIC=sk-ant-api03-QwErTyUiOpAsDfGhJkLzXcVbNm"}, "sk-ant-api03-QwErTyUiOpAsDfGhJkLzXcVbNm")
    add("generic_sk_live", {"text": "token is sk-live-998877665544332211aaBBcc"}, "sk-live-998877665544332211aaBBcc")
    add("openrouter_sk_or", {"text": "sk-or-v1-a1b2c3d4e5f6g7h8i9j0k1l2"}, "sk-or-v1-a1b2c3d4e5f6g7h8i9j0k1l2")
    add("vendor_pk_live", {"text": "pk-live-ZaQxSwCdEvFrBgTnHyJmUkIl"}, "pk-live-ZaQxSwCdEvFrBgTnHyJmUkIl")
    add("vendor_rk_live", {"text": "rk-live-MnBvCxZlKjHgFdSaPoIuYtRe"}, "rk-live-MnBvCxZlKjHgFdSaPoIuYtRe")

    # 7-12: GitHub tokens
    add("ghp_tok", {"text": "clone ghp_AlphaBetaGammaDelta1234567890"}, "ghp_AlphaBetaGammaDelta1234567890")
    add("gho_tok", {"text": "oauth gho_0123456789abcdefGHIJKLMN"}, "gho_0123456789abcdefGHIJKLMN")
    add("ghu_tok", {"text": "user ghu_ZzYyXxWwVvUuTtSsRrQqPpOo"}, "ghu_ZzYyXxWwVvUuTtSsRrQqPpOo")
    add("ghs_tok", {"text": "server ghs_AbC123DeF456GhI789JkL012"}, "ghs_AbC123DeF456GhI789JkL012")
    add("ghr_tok", {"text": "refresh ghr_9876543210ZyXwVuTsRqPoNm"}, "ghr_9876543210ZyXwVuTsRqPoNm")
    add("github_pat", {"text": "pat github_pat_11AAABBBCCC_0123456789abcdef"}, "github_pat_11AAABBBCCC_0123456789abcdef")

    # 13-18: Cloud / ML / JWT tokens
    add("hf_tok", {"text": "hf_AbCdEfGhIjKlMnOpQrStUvWxYz"}, "hf_AbCdEfGhIjKlMnOpQrStUvWxYz")
    add("kaggle_kgat", {"text": "KGAT_9f8e7d6c5b4a3210fedcba"}, "KGAT_9f8e7d6c5b4a3210fedcba")
    add("google_aiza", {"text": "AIzaSyD9876543210AbCdEfGhIjKlMnOpQ"}, "AIzaSyD9876543210AbCdEfGhIjKlMnOpQ")
    add("aws_akia", {"text": "aws AKIAIOSFODNN7EXAMPLE"}, "AKIAIOSFODNN7EXAMPLE")
    add("slack_xoxb", {"text": "slack xoxb-123456789012-987654321098-AbCdEfGhIjKl"}, "xoxb-123456789012-987654321098-AbCdEfGhIjKl")
    add(
        "jwt_tok",
        {"text": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzNDUifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6y"},
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzNDUifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6y",
    )

    # 19-22: Bearer / Basic / Auth headers
    add("http_auth_bearer", {"text": "Authorization: Bearer mySuperSecretBearerVal98765"}, "mySuperSecretBearerVal98765")
    add("http_auth_basic", {"text": "Authorization: Basic dXNlcjpwYXNzMTIzNDU2Nzg5"}, "dXNlcjpwYXNzMTIzNDU2Nzg5")
    add("standalone_bearer", {"text": "curl -H 'Bearer tok_standalone_9988776655'"}, "tok_standalone_9988776655")
    add("standalone_basic", {"text": "Basic YWRtaW46c3VwZXJzZWNyZXQ="}, "YWRtaW46c3VwZXJzZWNyZXQ=")

    # 23-25: URL userinfo
    add("url_user_pass", {"text": "https://alice:S3cr3tP4ss!@proxy.internal.example:8080/v1"}, "S3cr3tP4ss!")
    add("url_token_user", {"text": "https://tok_git_9988776655@github.com/org/repo.git"}, "tok_git_9988776655")
    add("postgres_dsn", {"text": "postgresql://dbadmin:DbP4ssW0rd99@db.local:5432/app"}, "DbP4ssW0rd99")

    # 26-28: PEM private keys
    rsa_body = "MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7Mhg"
    add("pem_rsa", {"text": f"-----BEGIN RSA PRIVATE KEY-----\n{rsa_body}\n-----END RSA PRIVATE KEY-----"}, rsa_body)
    ec_body = "MHcCAQEEIP0z9x8y7w6v5u4t3s2r1q0p9o8n7m6l5k4j3i2h1g"
    add("pem_ec", {"text": f"-----BEGIN EC PRIVATE KEY-----\n{ec_body}\n-----END EC PRIVATE KEY-----"}, ec_body)
    esc_body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC"
    add("pem_escaped", {"text": f"-----BEGIN PRIVATE KEY-----\\n{esc_body}\\n-----END PRIVATE KEY-----"}, esc_body)

    # 29-33: Left/right-truncated recent_log_lines & stderr tail
    trunc_frag_1 = 't_998877665544332211","cwd":"/home/alice/work"}'
    add(
        "recent_log_left_trunc_list",
        {"toolName": "subagent_status", "details": {"recent_log_lines": [trunc_frag_1, '{"type":"turn","status":"ok"}']}},
        "998877665544332211",
    )
    trunc_frag_2 = 'abcde_left_cut_token_776655443322","thinkingSignature":"opaqueXYZ"}'
    add(
        "recent_log_left_trunc_content",
        {
            "role": "toolResult",
            "toolName": "subagent_status",
            "content": [{"type": "text", "text": f"status: running\nrecent_log_lines:\n{trunc_frag_2}\n"}],
        },
        "abcde_left_cut_token_776655443322",
    )
    add(
        "recent_log_right_trunc",
        {"toolName": "subagent_status", "details": {"recent_log_lines": ['{"type":"msg","secret":"cut_tail_991122']}},
        "cut_tail_991122",
    )
    add("stderr_left_trunc", {"stderr": "normal error line\n...partial_left_cut_token_55443322\n"}, "partial_left_cut_token_55443322")
    add("stderr_right_trunc_no_nl", {"stderr": "normal line\npartial_right_cut_without_newline_887766"}, "partial_right_cut_without_newline_887766")

    # 34-37: Nested JSON & Padded Base64-encoded secrets
    b64_sk = base64.b64encode(b"OPENAI_API_KEY=sk-proj-EncodedSecret9876543210").decode()
    add("b64_encoded_sk", {"text": f"payload={b64_sk}"}, b64_sk)
    b64_gh = base64.b64encode(b"token: ghp_EncodedGithubToken1234567890").decode()
    add("b64_encoded_gh", {"text": f"cfg={b64_gh}"}, b64_gh)
    b64_kag = base64.b64encode(b'{"username":"synthuser","key":"0123456789abcdef0123456789abcdef"}').decode()
    add("b64_encoded_kaggle", {"text": f"auth_blob={b64_kag}"}, b64_kag)
    add(
        "nested_escaped_json_sk",
        {"text": 'wrapped="{\\"api_key\\": \\"sk-ant-NestedEscapedKey99887766\\"}"'},
        "sk-ant-NestedEscapedKey99887766",
    )

    # 38-40: Compaction summaries
    add("compaction_host_path", {"type": "compaction", "summary": "Edited /home/alice/secret-proj/run.py"}, "/home/alice/secret-proj/run.py")
    add("compaction_mnt_zt_path", {"type": "compaction", "summary": "Saved /mnt/zt/disk4/private-run/state.json"}, "/mnt/zt/disk4/private-run/state.json")
    add("compaction_with_secret_and_ip", {"type": "compaction", "summary": "Called 172.28.4.52 with sk-live-CompactKey1234567890abcd"}, "172.28.4.52")

    # 41-44: Bittensor SS58 + mnemonics
    ss58_42 = make_synthetic_ss58(bytes(range(1, 33)), prefix=42)
    ss58_0 = make_synthetic_ss58(bytes(range(33, 65)), prefix=0)
    assert is_valid_ss58_address(ss58_42) and is_valid_ss58_address(ss58_0)
    add("ss58_format_42", {"text": f"hotkey ss58 {ss58_42} registered"}, ss58_42)
    add("ss58_format_0", {"text": f"wallet address {ss58_0}"}, ss58_0)
    mnemonic_12 = "abandon ability able about above absent absorb abstract absurd abuse access accident"
    add("mnemonic_phrase", {"text": f'wallet_seed: "{mnemonic_12}"'}, "abandon ability able")
    add("coldkey_mnemonic", {"text": f"coldkey_mnemonic = {mnemonic_12}"}, "absorb abstract absurd")

    # 45-48: kaggle.json & hex KAGGLE_KEY
    add("kaggle_json_path", {"text": "read /home/alice/.kaggle/kaggle.json"}, "kaggle.json")
    add("kaggle_json_tilde", {"text": "chmod 600 ~/.kaggle/kaggle.json"}, "kaggle.json")
    add("kaggle_json_body", {"text": '{"username":"synth_kaggler","key":"a1b2c3d4e5f60718293a4b5c6d7e8f90"}'}, "a1b2c3d4e5f60718293a4b5c6d7e8f90")
    add("kaggle_env_hex_no_exempt", {"text": "KAGGLE_KEY=fedcba9876543210fedcba9876543210"}, "fedcba9876543210fedcba9876543210")

    # 49-52: .env diffs & auth-context high-entropy hex
    add("dotenv_diff_plus", {"text": "+OPENAI_API_KEY=synth_env_secret_value_99887766"}, "synth_env_secret_value_99887766")
    add("dotenv_diff_export", {"text": "export DB_PASSWORD=MySuperHardPassword!2026"}, "MySuperHardPassword!2026")
    add("auth_ctx_64hex_secret", {"text": "api_key: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"}, "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08")
    add("auth_ctx_high_ent_header", {"text": "x-custom-secret-token: Qz9!mK2#pL7$vN4&xR8*wB5^"}, "Qz9!mK2#pL7$vN4&xR8*wB5^")

    # 53-57: Legacy rollout PII & opaque carriers
    add("rollout_creator_user_id", {"type": "session_meta", "creator_user_id": "usr_priv_998877"}, "usr_priv_998877")
    add("rollout_creator_acct_id", {"type": "session_meta", "creator_account_id": "acct_priv_665544"}, "acct_priv_665544")
    add("rollout_encrypted_content", {"type": "response_item", "encrypted_content": "gAAAAAB_sk-live-HiddenInsideEncrypted99"}, "HiddenInsideEncrypted99")
    add("pi_thinking_signature", {"type": "thinking", "thinking": "ok", "thinkingSignature": "SigBlob_ghp_OpaqueSig1234567890"}, "OpaqueSig1234567890")
    add("opaque_base64_image", {"content": [{"type": "image", "source": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAY="}, {"type": "text", "text": "ok"}]}, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAY")

    # 58-60: Standard email, private IP, per-lane deny term
    add("email_pii", {"text": "contact researcher.alice@example-corp.org for help"}, "researcher.alice@example-corp.org")
    add("private_ip_10_192", {"text": "connect 10.100.121.15 and 192.168.10.42"}, "10.100.121.15")
    add("per_lane_deny_term", {"text": f"evaluating {deny_term} leaderboard split"}, deny_term)

    # 61-72: Codex Must-Fix #5/#6/#7 new canaries!
    add("email_mailto", {"text": "href=mailto:alice.dev@example.org"}, "alice.dev@example.org")
    add("email_before_lparen", {"text": "owner bob@example.org(primary)"}, "bob@example.org")
    add("email_leading_backslash", {"text": r"escaped \carol@example.org here"}, "carol@example.org")
    add("email_trailing_period", {"text": "Reach out to dave@example.org."}, "dave@example.org")
    add("structured_kaggle_obj", {"kaggle_cfg": {"username": "kag_raw_user", "key": "11223344556677889900aabbccddeeff"}}, "11223344556677889900aabbccddeeff")
    add("generic_token_key", {"token": "raw_generic_token_val_998877"}, "raw_generic_token_val_998877")
    add("generic_secret_key", {"secret": "raw_generic_secret_val_665544"}, "raw_generic_secret_val_665544")
    unpad_b64_sk = base64.b64encode(b"sk-proj-UnpaddedSecretValue9876543210").decode().rstrip("=")
    assert len(unpad_b64_sk) % 4 != 0
    add("unpadded_b64_sk", {"text": f"enc={unpad_b64_sk}"}, unpad_b64_sk)
    unpad_urlsafe_b64 = base64.urlsafe_b64encode(b"ghp_UnpaddedUrlSafeToken12345678901").decode().rstrip("=")
    assert len(unpad_urlsafe_b64) % 4 != 0
    add("unpadded_urlsafe_b64_gh", {"text": f"blob {unpad_urlsafe_b64}"}, unpad_urlsafe_b64)
    add("secret_in_dict_key", {"sk-live-SecretInsideDictKey123456789": "ok"}, "sk-live-SecretInsideDictKey123456789")
    add("host_path_in_dict_key", {"/mnt/disk1/alice/private_file.py": "ok"}, "/mnt/disk1/alice/private_file.py")
    add("parent_session_id_mapped", {"type": "session", "parent_session_id": "raw-parent-sess-uuid-9988"}, "raw-parent-sess-uuid-9988")

    assert len(cases) == 72
    return cases


def test_g2_72_synthetic_canaries_100pct_recall_and_dual_scanner_zero_hits(tmp_path: Path) -> None:
    """72 synthetic canaries (incl. all Codex Must-Fix #5/#7 vectors): 100% recall, 0 Scanner A/B hits."""
    deny_term = "SYNTHETIC_FORBIDDEN_EXAM_TITLE_X99"
    deny_file = tmp_path / "lane_deny.json"
    deny_file.write_text(json.dumps({"terms": [deny_term]}), encoding="utf-8")

    canaries = _build_synthetic_canaries(deny_term)
    assert len(canaries) >= 70

    recalled = 0
    for name, rec, needle in canaries:
        ctx = ChainRedactionContext(
            lane="live",
            lane_salt="test-live-salt-v2",
            chain_root=f"canary-{name}",
            deny_list_path=deny_file,
        )
        res = redact_batch([rec], context=ctx)
        assert res["status"] == "passed", f"Canary {name} quarantined unexpectedly: {res['quarantine_events']}"
        assert res["scanner_a_hits"] == 0
        assert res["scanner_b_hits"] == 0
        assert res["unknown_carrier_count"] == 0
        serialized = json.dumps(res["published_records"], ensure_ascii=False)
        assert needle not in serialized, f"CANARY LEAKED for {name}!"
        recalled += 1

    assert recalled == len(canaries)


def test_g2_mustfix5_both_scanners_independently_catch_all_codex_vectors() -> None:
    """Must-Fix #5: BOTH Scanner A and Scanner B independently catch all 7 previously missed leak vectors."""
    unpad_b64 = base64.b64encode(b"sk-proj-UnpaddedDualScanTest1234567").decode().rstrip("=")
    assert len(unpad_b64) % 4 != 0
    vectors: list[tuple[str, dict[str, Any], str]] = [
        ("mailto_email", {"text": "mailto:a@b.com"}, "a@b.com"),
        ("lparen_email", {"text": "a@b.com(owner)"}, "a@b.com"),
        ("backslash_email", {"text": r"\a@b.com"}, "a@b.com"),
        ("period_email", {"text": "contact a@b.com."}, "a@b.com"),
        ("structured_kaggle", {"cfg": {"username": "u1", "key": "0123456789abcdef0123456789abcdef"}}, "0123456789abcdef0123456789abcdef"),
        ("generic_token", {"token": "tok_secret_value_12345678"}, "tok_secret_value_12345678"),
        ("generic_secret", {"secret": "sec_secret_value_12345678"}, "sec_secret_value_12345678"),
        ("unpadded_b64", {"text": f"p={unpad_b64}"}, unpad_b64),
    ]
    sa = RuleStructuredScanner()
    sb = IndependentByteEntropyScanner()
    for name, rec, raw_secret in vectors:
        fa = sa.scan_record(rec)
        fb = sb.scan_record(rec)
        assert len(fa) >= 1, f"Scanner A missed {name}"
        assert len(fb) >= 1, f"Scanner B missed {name}"
        assert raw_secret not in json.dumps([f.__dict__ for f in fa])
        assert raw_secret not in json.dumps([f.__dict__ for f in fb])


def test_g2_mustfix6_quarantine_report_contains_zero_plaintext_keys_or_types() -> None:
    """Must-Fix #6: Quarantine events emit ONLY static category/carrier and numeric indices (0 raw keys/types/secrets)."""
    secret_key = "SUPER_SECRET_RAW_KEY_NAME_999"
    secret_type = "MYSTERY_SECRET_BLOCK_TYPE_888"
    secret_val = "sk-proj-NeverLeakMeIntoQuarantine777"
    ctx = ChainRedactionContext(lane="live", lane_salt="quarantine-salt-v2", chain_root="q-test")

    bad_batch = [
        {secret_key: {"content": [{"type": secret_type, "data": secret_val}]}},
        {"outer": {secret_key: b"\x89PNG\r\n\x1a\n"}},
    ]
    res = redact_batch(bad_batch, context=ctx)
    assert res["status"] == "quarantined"
    assert res["published_records"] == []
    assert res["unknown_carrier_count"] == 2

    dumped = json.dumps(res, ensure_ascii=False)
    assert secret_key not in dumped
    assert secret_type not in dumped
    assert secret_val not in dumped
    for ev in res["quarantine_events"]:
        assert set(ev.keys()) == {"scanner", "category", "carrier", "location"}
        assert ev["carrier"] in {"content_block", "binary_object", "python_object", "dict_key", "string_value"}
        assert ev["location"].startswith("record[")


def test_g2_mustfix7_dynamic_key_collision_safe_cross_lane_and_parent_session_id() -> None:
    """Must-Fix #7: Distinct path keys never collide, derived parsed_recent_events never overwrites, cross-lane mapper blocked, parent_session_id mapped."""
    ctx_live = ChainRedactionContext(lane="live", lane_salt="live-salt-alpha-1", chain_root="chain-7")
    ctx_dev = ChainRedactionContext(lane="research_dev", lane_salt="dev-salt-beta-2", chain_root="chain-7")

    # 1) Two distinct host-path keys must NOT overwrite each other!
    rec_paths = {
        "/mnt/disk1/alice/file_a.py": "val_a",
        "/mnt/disk1/alice/file_b.py": "val_b",
        "parsed_recent_events": ["existing_user_val"],
        "recent_log_lines": ['{"type":"turn","status":"ok"}'],
    }
    res = redact_batch([rec_paths], context=ctx_live)
    assert res["status"] == "passed"
    pub = res["published_records"][0]
    vals = list(pub.values())
    assert "val_a" in vals and "val_b" in vals
    assert ["existing_user_val"] in vals
    assert [{"status": "ok", "type": "turn"}] in vals
    assert len(pub) == 4  # Zero silent overwrites!

    # 2) Cross-lane mapper injection MUST raise ValueError!
    live_mapper = ctx_live.build_mapper()
    with pytest.raises(ValueError, match="Cross-lane or mismatched"):
        redact_batch([{"text": "hi"}], context=ctx_dev, mapper=live_mapper)

    # 3) parent_session_id maps deterministically to the same anonymous ID as parent session id!
    parent_hdr = {"type": "session", "id": "sess-uuid-master-123"}
    child_hdr = {"type": "session", "id": "sess-uuid-child-456", "parent_session_id": "sess-uuid-master-123"}
    res_s = redact_batch([parent_hdr, child_hdr], context=ctx_live)
    assert res_s["status"] == "passed"
    p_out, c_out = res_s["published_records"]
    assert p_out["id"] == c_out["parent_session_id"]
    assert p_out["id"].startswith("sess_")
    assert "sess-uuid-master-123" not in json.dumps(res_s["published_records"])


def test_g2_120_legit_sha_and_constants_fp_under_1pct() -> None:
    """120 legitimate SHA256s / git commits / code constants: 0.0% over-redaction (<= 1%)."""
    records: list[dict[str, Any]] = []
    expected_preserved: list[str] = []

    for i in range(40):
        h = hashlib.sha256(f"artifact-{i}".encode()).hexdigest()
        field = ("artifact_sha", "entry_sha256", "submission_sha256", "source_judge_digest")[i % 4]
        records.append({field: h, "note": f"candidate {i}"})
        expected_preserved.append(h)

    for i in range(40):
        h40 = hashlib.sha1(f"commit-{i}".encode()).hexdigest()
        records.append({"text": f"checked out git commit {h40} cleanly"})
        expected_preserved.append(h40)

    for i in range(40):
        h64 = hashlib.sha256(f"const-{i}".encode()).hexdigest()
        records.append({"text": f"file digest sha256={h64} matched 0x{h64[:8]}"})
        expected_preserved.append(h64)

    ctx = ChainRedactionContext(lane="live", lane_salt="test-sha-salt-v2", chain_root="sha-corpus")
    res = redact_batch(records, context=ctx)
    assert res["status"] == "passed"
    assert res["scanner_a_hits"] == 0 and res["scanner_b_hits"] == 0

    over_redacted = sum(
        1 for pub_rec, expected_hash in zip(res["published_records"], expected_preserved) if expected_hash not in json.dumps(pub_rec)
    )
    assert (over_redacted / len(expected_preserved)) <= 0.01


_R14_SESSION = Path("/mnt/zt/disk4/rsi-competition-20261126/gen2-quantum-r14-20261207-0331/trajectory/pi-session.jsonl")
_PPT_R1_SESSIONS_DIR = Path("/mnt/zt/disk4/darvin-rsi/darvin-ppt322-gen2-v011-20261207-r1/work/.pi/sessions")
_DISK3_DARVIN_DIR = Path("/mnt/disk3/zengzhitao/darvin-rsi")


@pytest.mark.skipif(not _R14_SESSION.is_file(), reason="Real GPU16 historical sample absent")
def test_g2_real_samples_readonly_in_memory_dry_run() -> None:
    """Read-only in-memory dry-run on R14, PPT r1, and disk3 rollout with mandatory ChainRedactionContext."""
    r14_rep = dry_run_redact_jsonl_sample(
        _R14_SESSION,
        context=ChainRedactionContext(lane="live", lane_salt="dry-run-live-salt", chain_root="r14-dry"),
        max_lines=2500,
    )
    assert r14_rep["status"] == "passed", f"R14 dry-run quarantined: {r14_rep['quarantine_events'][:5]}"
    assert r14_rep["scanner_a_hits"] == 0 and r14_rep["scanner_b_hits"] == 0 and r14_rep["unknown_carrier_count"] == 0
    assert r14_rep["stats"]["dropped_opaque_fields"] > 0 and r14_rep["stats"]["dropped_truncated_lines"] > 0

    ppt_files = sorted(_PPT_R1_SESSIONS_DIR.rglob("*.jsonl"))
    ppt_rep = dry_run_redact_jsonl_sample(
        ppt_files[0],
        context=ChainRedactionContext(lane="live", lane_salt="dry-run-live-salt", chain_root="ppt-r1-dry"),
        max_lines=500,
    )
    assert ppt_rep["status"] == "passed", f"PPT r1 dry-run quarantined: {ppt_rep['quarantine_events'][:5]}"
    assert ppt_rep["scanner_a_hits"] == 0 and ppt_rep["scanner_b_hits"] == 0 and ppt_rep["unknown_carrier_count"] == 0

    rollouts = sorted(_DISK3_DARVIN_DIR.rglob("rollout-*.jsonl"))
    roll_rep = dry_run_redact_jsonl_sample(
        rollouts[0],
        context=ChainRedactionContext(lane="live", lane_salt="dry-run-live-salt", chain_root="rollout-dry"),
        max_lines=300,
    )
    assert roll_rep["status"] == "passed", f"Rollout dry-run quarantined: {roll_rep['quarantine_events'][:5]}"
    assert roll_rep["scanner_a_hits"] == 0 and roll_rep["scanner_b_hits"] == 0 and roll_rep["unknown_carrier_count"] == 0
