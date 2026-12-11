from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from integrations.gen2_ops.live_quota_and_submit import AccountAuthority, LiveQuotaView, SubmissionGate


class LiveQuotaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = datetime(2026, 12, 5, 15, tzinfo=timezone.utc).timestamp()
        self.fake_credential = "synthetic-value-420042"
        self.target = {"gpu": {"name": "NVIDIA T4", "count": 2, "vram_mib_each": 15360,
                               "mount": "/host/.kaggle/kaggle.json"},
                       "packages": {"torch": ">=2.6.0,<2.7", "python": "3.11.*"},
                       "kaggle_key": self.fake_credential}
        self.quota = {"competition": "demo", "checked_epoch": self.now - 12, "pool_mode": True,
                      "used_today": 15, "remaining_today": 1, "api_key": self.fake_credential,
                      "pool_accounts": [
                          {"name": "fixture-account", "used_today": 2, "remaining_today": 3,
                           "cookie": self.fake_credential, "config_path": "/host/.kaggle/kaggle.json"},
                          {"name": "other", "used_today": 13, "remaining_today": 7},
                      ]}
        self.ledger = {"competition": "demo", "items": {
            "a": {"phase": "score_wait", "account_name": "fixture-account", "submission_ref": 123},
            "same": {"phase": "score_wait", "account_name": "fixture-account", "submission_ref": 123},
            "b": {"phase": "kernel_wait", "account_name": "fixture-account"},
            "c": {"phase": "score_wait", "account_name": "other", "submission_ref": 456},
            "d": {"phase": "scored", "account_name": "fixture-account"},
        }}

    def view(self, account="fixture-account"):
        for name, content in (("target", self.target), ("quota", self.quota), ("ledger", self.ledger)):
            (self.root / f"{name}.json").write_text(json.dumps(content))
        return LiveQuotaView(competition="demo", account=account, authority=AccountAuthority(
                                 {"fixture-account": "test"}, {"quota-credential": "fixture-account"}),
                             target_path=self.root / "target.json", quota_path=self.root / "quota.json",
                             mid_ledger_path=self.root / "ledger.json")

    def test_projects_only_current_account_and_safe_environment_fields(self):
        view = self.view().read(now=self.now)
        self.assertEqual(view["target"]["gpu"], {"name": "NVIDIA T4", "count": 2, "vram_mib_each": 15360})
        self.assertEqual(view["quota"], {
            "date_utc": "2026-12-05", "status": "current", "used_today": 2, "remaining_today": 3,
            "in_flight": 1, "in_flight_scope": "run", "checked_epoch": self.now - 12, "age_seconds": 12,
        })
        body = json.dumps(view)
        for secret in (self.fake_credential, "kaggle.json", "fixture-account", "other"):
            self.assertNotIn(secret, body)
        self.assertNotIn("pool_accounts", body)

    def test_authoritative_account_inflight_overrides_scoped_ledger(self):
        self.quota["pool_accounts"][0]["in_flight"] = 4
        result = self.view().read(now=self.now)
        self.assertEqual(result["quota"]["in_flight"], 4)
        self.assertEqual(result["quota"]["in_flight_scope"], "account")

    def test_expired_snapshot_does_not_invent_available_quota(self):
        result = self.view().read(now=self.now + 86400)
        self.assertEqual(result["quota"]["status"], "stale")
        self.assertIsNone(result["quota"]["used_today"])
        self.assertIsNone(result["quota"]["remaining_today"])

    def test_configured_quota_fallback_is_not_treated_as_live_usage(self):
        self.quota["source"] = "config_fallback"
        result = self.view().read(now=self.now)
        self.assertEqual(result["quota"]["status"], "unavailable")
        self.assertIsNone(result["quota"]["used_today"])
        self.assertIsNone(result["quota"]["remaining_today"])

    def test_legacy_collection_failure_has_age_without_an_account(self):
        self.quota = {'status': 'quota_unavailable', 'competition': 'demo', 'checked_epoch': self.now - 19}
        result = self.view().read(now=self.now)['quota']
        self.assertEqual(result['status'], 'unavailable')
        self.assertIsNone(result['remaining_today'])
        self.assertEqual(result['checked_epoch'], self.now - 19)
        self.assertEqual(result['age_seconds'], 19)

    def test_rejects_wrong_account_and_credential_like_target_values(self):
        with self.assertRaises(PermissionError):
            self.view(account="absent").read(now=self.now)
        self.target["packages"]["kaggle"] = "/host/.kaggle/kaggle.json"
        with self.assertRaises(ValueError) as exc:
            self.view().read(now=self.now)
        self.assertNotIn("kaggle.json", str(exc.exception))


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.control = root / "control"
        self.delivery = root / "delivery"
        self.artifact = self.delivery / "demo-1" / "submission.csv"
        self.artifact.parent.mkdir(parents=True)
        self.artifact.write_bytes(b"id,label\n1,2\n")
        (self.control / "validated").mkdir(parents=True)
        (self.control / "approvals").mkdir()
        self.receipt = {"competition": "demo", "candidate_id": "demo-1", "artifact_filename": "submission.csv",
                        "artifact_sha256": hashlib.sha256(self.artifact.read_bytes()).hexdigest(),
                        "valid": True, "compliance": "passed", "blacklisted": False}
        self.request_path = self.control / "submit" / "demo-1" / "SUBMIT_REQUEST.json"

    def gate(self, role="test"):
        (self.control / "validated" / "demo-1.json").write_text(json.dumps(self.receipt))
        return SubmissionGate(competition="demo", account=f"fixture-{role}",
                              authority=AccountAuthority({"fixture-test": "test", "fixture-main": "main"},
                                                         {"test-key": "fixture-test", "main-key": "fixture-main"}),
                              control_root=self.control, delivery_root=self.delivery)

    def approve(self, **extra):
        lock = {key: self.receipt[key] for key in ("competition", "candidate_id", "artifact_sha256")}
        lock.update(approved=True, account_role="main", account="fixture-main")
        lock.update(extra)
        (self.control / "approvals" / "demo-1.json").write_text(json.dumps(lock))

    def test_verified_test_account_requests_are_idempotent(self):
        gate = self.gate()
        request = gate.request_submission("demo-1")
        self.assertEqual(json.loads(self.request_path.read_text()), request)
        self.assertEqual(gate.request_submission("demo-1"), request)
        verified, frozen = gate.verify_staged_request("demo-1", account="fixture-test", credential_ref="test-key")
        self.assertEqual(verified, {**request, "account": "fixture-test", "targets": {}, "credential_ref": "test-key"})
        self.assertNotEqual(frozen, self.artifact)
        self.assertEqual(frozen.read_bytes(), self.artifact.read_bytes())
        self.assertEqual(frozen.stat().st_mode & 0o222, 0)
        self.assertEqual(request["artifact_sha256"], self.receipt["artifact_sha256"])

    def test_tampered_delivery_fails_even_with_matching_declared_digest(self):
        gate = self.gate()
        self.artifact.write_bytes(b"changed")
        with self.assertRaises(PermissionError):
            gate.request_submission("demo-1")
        self.assertFalse(self.request_path.exists())

    def test_rechecks_artifact_and_compliance_at_delivery_handoff(self):
        gate = self.gate()
        gate.request_submission("demo-1")
        self.artifact.write_bytes(b"mutated after request")
        with self.assertRaises(PermissionError):
            gate.verify_staged_request("demo-1", account="fixture-test", credential_ref="test-key")

    def test_blacklist_and_incomplete_compliance_fail_closed(self):
        for field, value in (("blacklisted", True), ("compliance", "pending"), ("valid", "true")):
            with self.subTest(field=field):
                original = self.receipt[field]
                self.receipt[field] = value
                with self.assertRaises(PermissionError):
                    self.gate().request_submission("demo-1")
                self.assertFalse(self.request_path.exists())
                self.receipt[field] = original

    def test_main_account_requires_literal_human_lock_for_this_digest(self):
        gate = self.gate("main")
        with self.assertRaises(PermissionError):
            gate.request_submission("demo-1")
        for wrong in ({"approved": "true"}, {"artifact_sha256": "e" * 64},
                      {"candidate_id": "someone-else"}, {"account_role": "test"},
                      {"account": "other-main"}):
            with self.subTest(wrong=wrong), self.assertRaises(PermissionError):
                self.approve(**wrong)
                gate.request_submission("demo-1")
        self.assertFalse(self.request_path.exists())
        self.approve()
        self.assertEqual(gate.request_submission("demo-1")["account_role"], "main")
        self.approve(approved=False)
        with self.assertRaises(PermissionError):
            gate.verify_staged_request("demo-1", account="fixture-main", credential_ref="main-key")

    def test_escaped_delivery_path_cannot_be_staged(self):
        outside = self.delivery.parent / "external.csv"
        self.artifact.rename(outside)
        self.artifact.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.gate().request_submission("demo-1")

    @staticmethod
    def platform(role="test"):
        adapter = Mock(spec_set=["push_kernel", "consume_budget", "submit", "account", "credential_ref",
                                 "account_role"], account=f"fixture-{role}", credential_ref=f"{role}-key",
                       account_role="test")
        adapter.consume_budget.return_value = True
        adapter.submit.side_effect = lambda request, _: {'send_id': request['send_id'], 'receipt_ref': 'local-stub'}
        return adapter

    def test_platform_failover_requires_current_approval_for_the_final_account(self):
        gate = self.gate()
        gate.request_submission("demo-1")
        platform = self.platform("main")
        for approval in (None, {"account": "other-main"}, {"approved": False}):
            if approval is not None:
                self.approve(**approval)
            with self.subTest(approval=approval), self.assertRaises(PermissionError):
                gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
            self.assertEqual(platform.mock_calls, [])

        self.approve()
        gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        final = platform.submit.call_args.args[0]
        self.assertEqual((final["account"], final["account_role"]), ("fixture-main", "main"))
        self.assertEqual(platform.consume_budget.call_args.args[0], final)

    def test_role_claim_alias_and_main_credentials_cannot_bypass_approval(self):
        gate = self.gate()
        gate.request_submission("demo-1")
        platform = self.platform('main')
        platform.account = "  FIXTURE-MAIN  "
        with self.assertRaisesRegex(PermissionError, "approval lock"):
            gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        self.approve(account="  Fixture-Main  ")
        platform.account = "fixture-test"
        with self.assertRaisesRegex(PermissionError, "different Host account"):
            gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        platform.account = "new-account"
        with self.assertRaisesRegex(PermissionError, "absent from the Host registry"):
            gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        self.assertEqual(platform.mock_calls, [])
        platform.account = "  FIXTURE-MAIN  "
        platform.credential_ref = " MAIN-KEY "
        gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        self.assertEqual(platform.submit.call_args.args[0]["account_role"], "main")

    def test_host_account_registry_snapshots_configuration_and_rejects_alias_conflicts(self):
        roles = {"fixture-test": "test"}
        credentials = {"test-key": "fixture-test"}
        authority = AccountAuthority(roles, credentials)
        roles["fixture-test"] = "main"
        credentials.clear()
        self.assertEqual(authority.role(" FIXTURE-TEST "), "test")
        self.assertEqual(authority.verify_credential("fixture-test", " TEST-KEY "), "test-key")
        with self.assertRaises(ValueError):
            AccountAuthority({"account": "test", " ACCOUNT ": "main"}, {"key": "account"})

    def test_platform_never_consumes_budget_for_changed_bytes_or_nonprivate_targets(self):
        gate = self.gate()
        gate.request_submission("demo-1")
        platform = self.platform()
        for resource in ("notebook", "dataset", "model"):
            for metadata in ({}, {"is_private": False}, {"is_private": "true"}, {"is_private": 1}):
                with self.subTest(resource=resource, metadata=metadata), self.assertRaises(PermissionError):
                    gate.consume_staged_request("demo-1", send_id="fixture-send", targets={resource: metadata}, platform=platform)
        self.artifact.write_bytes(b"changed before handoff")
        with self.assertRaises(PermissionError):
            gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        self.assertEqual(platform.mock_calls, [])

    def test_declared_nonprivate_target_cannot_be_staged(self):
        self.receipt["targets"] = {"dataset": {"is_private": False}}
        with self.assertRaises(PermissionError):
            self.gate().request_submission("demo-1")
        self.assertFalse(self.request_path.exists())

    def test_platform_upload_uses_validated_copy_when_original_changes_after_gate(self):
        gate = self.gate()
        gate.request_submission("demo-1")
        platform = self.platform()
        original = self.artifact.read_bytes()
        def consume(_):
            self.artifact.write_bytes(b"changed after handoff")
            return True

        def submit(request, frozen):
            self.assertEqual((request["artifact_sha256"], frozen.read_bytes(), frozen.stat().st_mode & 0o222),
                             (hashlib.sha256(original).hexdigest(), original, 0))
            return {'send_id': request['send_id'], 'receipt_ref': 'local-stub'}

        platform.consume_budget.side_effect = consume
        platform.submit.side_effect = submit
        result = gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        self.assertEqual(result['receipt_ref'], 'local-stub')
        platform.push_kernel.assert_not_called()

    def type_c_gate(self):
        self.receipt["artifact_type"] = "type_c"
        self.receipt["targets"] = {"notebook": {"ref": "fixture-main/private-kernel", "is_private": True}}
        gate = self.gate()
        gate.request_submission("demo-1")
        return gate

    def test_type_c_submit_is_bound_to_the_kernel_version_pushed_from_the_frozen_bytes(self):
        gate = self.type_c_gate()
        self.approve()
        platform = self.platform("main")
        original = self.artifact.read_bytes()

        def push(request, frozen):
            self.assertEqual(frozen.read_bytes(), original)
            self.assertEqual(request["account"], "fixture-main")
            self.artifact.write_bytes(b"changed during mock push")
            return {"kernel": "fixture-main/private-kernel", "kernel_version": 17}

        platform.push_kernel.side_effect = push
        gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        final, frozen = platform.submit.call_args.args
        self.assertEqual(final["kernel"], "fixture-main/private-kernel")
        self.assertEqual(final["kernel_version"], 17)
        self.assertEqual(final["artifact_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(frozen, platform.push_kernel.call_args.args[1])
        self.assertEqual(frozen.read_bytes(), original)

    def test_type_c_checks_push_identity_and_revocation_before_budget_or_submit(self):
        gate = self.type_c_gate()
        invalid = ({"kernel": "fixture-main/wrong-kernel", "kernel_version": 17},
                   {"kernel": "fixture-main/private-kernel", "kernel_version": True})
        for index, result in enumerate(invalid):
            with self.subTest(result=result):
                self.approve()
                platform = self.platform("main")
                platform.push_kernel.return_value = result
                with self.assertRaises(ValueError):
                    gate.consume_staged_request("demo-1", send_id=f"invalid-{index}", platform=platform)
                platform.consume_budget.assert_not_called()
                platform.submit.assert_not_called()

        def revoke(*_):
            self.approve(approved=False)
            return {"kernel": "fixture-main/private-kernel", "kernel_version": 17}

        platform = self.platform("main")
        platform.push_kernel.side_effect = revoke
        with self.assertRaises(PermissionError):
            gate.consume_staged_request("demo-1", send_id="fixture-send", platform=platform)
        platform.push_kernel.assert_called_once()
        platform.consume_budget.assert_not_called()
        platform.submit.assert_not_called()
