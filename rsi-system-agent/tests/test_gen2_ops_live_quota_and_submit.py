from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from integrations.gen2_ops.live_quota_and_submit import LiveQuotaView, SubmissionGate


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
        return LiveQuotaView(competition="demo", account=account, account_role="test",
                             target_path=self.root / "target.json", quota_path=self.root / "quota.json",
                             mid_ledger_path=self.root / "ledger.json")

    def test_projects_only_current_account_and_safe_environment_fields(self):
        view = self.view().read(now=self.now)
        self.assertEqual(view["target"]["gpu"], {"name": "NVIDIA T4", "count": 2, "vram_mib_each": 15360})
        self.assertEqual(view["quota"], {
            "date_utc": "2026-12-05", "status": "current", "used_today": 2, "remaining_today": 3,
            "in_flight": 1, "in_flight_scope": "run",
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

    def test_rejects_wrong_account_and_credential_like_target_values(self):
        with self.assertRaises(ValueError):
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
        return SubmissionGate(competition="demo", account_role=role,
                              control_root=self.control, delivery_root=self.delivery)

    def approve(self, **extra):
        lock = {key: self.receipt[key] for key in ("competition", "candidate_id", "artifact_sha256")}
        lock.update(approved=True, account_role="main")
        lock.update(extra)
        (self.control / "approvals" / "demo-1.json").write_text(json.dumps(lock))

    def test_verified_test_account_requests_are_idempotent(self):
        gate = self.gate()
        request = gate.request_submission("demo-1")
        self.assertEqual(json.loads(self.request_path.read_text()), request)
        self.assertEqual(gate.request_submission("demo-1"), request)
        self.assertEqual(gate.verify_staged_request("demo-1"), (request, self.artifact))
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
            gate.verify_staged_request("demo-1")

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
                      {"candidate_id": "someone-else"}, {"account_role": "test"}):
            with self.subTest(wrong=wrong), self.assertRaises(PermissionError):
                self.approve(**wrong)
                gate.request_submission("demo-1")
        self.assertFalse(self.request_path.exists())
        self.approve()
        self.assertEqual(gate.request_submission("demo-1")["account_role"], "main")
        self.approve(approved=False)
        with self.assertRaises(PermissionError):
            gate.verify_staged_request("demo-1")

    def test_escaped_delivery_path_cannot_be_staged(self):
        outside = self.delivery.parent / "external.csv"
        self.artifact.rename(outside)
        self.artifact.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.gate().request_submission("demo-1")
