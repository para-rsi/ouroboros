import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from integrations.gen2_ops.help_bridge import HelpBridge, redact_text, validate_redaction


class HelpBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = Path(__file__).resolve().parents[1] / "scripts" / "check_help_requests.py"

    def run_cli(self, *args):
        return subprocess.run(["/usr/bin/python3", "-I", "-S", str(self.script), *map(str, args)],
                              capture_output=True, text=True, check=False)

    def test_existing_cli_discovers_both_layouts_without_site_packages(self):
        new = self.root / "new-harness"
        old = self.root / "old-competition"
        (old / "run").mkdir(parents=True)
        for run, task in ((new, "new-task"), (old, "old-task")):
            bridge = HelpBridge(run)
            request = bridge.request_help(task_id=task, invocation=1, reason="missing input")
            self.assertTrue(request["created"])
        checked = self.run_cli("--json", new, old)
        self.assertEqual(checked.returncode, 0)
        view = json.loads(checked.stdout)
        self.assertEqual({row["task_id"] for row in view["open_requests"]}, {"new-task", "old-task"})
        self.assertTrue((new / "control" / "HELP_REQUESTS.jsonl").is_file())
        self.assertTrue((old / "run" / "control" / "HELP_REQUESTS.jsonl").is_file())

    def test_credentials_sanitized_before_storage_and_probe(self):
        bridge = HelpBridge(self.root)
        secret = "synthetic-value-123456789"
        request = bridge.request_help(
            task_id="cleanup", invocation=4, reason=f"missing primary account Authorization: Bearer {secret}",
            unblock_steps=f"Cookie: sid={secret}", evidence_refs=[f"https://example.test/?token={secret}"],
        )
        self.assertTrue(request["requires_boss_approval"])
        stored = (self.root / "control" / "HELP_REQUESTS.jsonl").read_text()
        self.assertNotIn(secret, stored)
        self.assertIn("[REDACTED]", stored)
        self.assertFalse(validate_redaction(f"Authorization: Bearer {secret}"))
        self.assertTrue(validate_redaction(redact_text(f"Authorization: Bearer {secret}")))

    def test_boss_lock_ignores_unapproved_resolution_and_accepts_legacy_cli(self):
        bridge = HelpBridge(self.root)
        rid = bridge.request_help(task_id="blocked", invocation=1, reason="primary account")["request_id"]
        rejected = self.run_cli("--resolve", self.root, "--id", rid, "--resolution", "done")
        self.assertEqual(rejected.returncode, 2)
        path = self.root / "control" / "HELP_REQUESTS.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"request_id": rid, "status": "resolved", "boss_approved": "true"}) + "\n")
        self.assertFalse(bridge.check_unblock(rid)["can_resume"])
        allowed = self.run_cli("--resolve", self.root, "--id", rid, "--boss-approved",
                               "--resume-hint", "use the approved input")
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(bridge.check_unblock(rid), {
            "status": "resolved", "can_resume": True, "requires_boss_approval": True,
            "resume_hint": "use the approved input",
        })

    def test_duplicate_open_is_idempotent_and_dismissed_stays_blocked(self):
        bridge = HelpBridge(self.root)
        kwargs = {"task_id": "one", "invocation": 2, "reason": "scorer unavailable"}
        first = bridge.request_help(**kwargs)
        second = bridge.request_help(**kwargs)
        self.assertEqual(first["request_id"], second["request_id"])
        self.assertFalse(second["created"])
        dismiss = self.run_cli("--resolve", self.root, "--id", first["request_id"], "--status", "dismissed")
        self.assertEqual(dismiss.returncode, 0)
        self.assertFalse(bridge.check_unblock(first["request_id"])["can_resume"])
        self.assertFalse(bridge.request_help(**kwargs)["created"])
        self.assertEqual(bridge.check_unblock(first["request_id"])["status"], "dismissed")

    def test_missing_invalid_and_corrupt_inputs_do_not_unlock(self):
        bridge = HelpBridge(self.root)
        self.assertEqual(bridge.check_unblock("missing")["status"], "missing")
        with self.assertRaises(ValueError):
            bridge.request_help(task_id="../other", invocation=1, reason="test")
        path = self.root / "control"
        path.mkdir()
        (path / "HELP_REQUESTS.jsonl").write_text("{broken")
        with self.assertRaises(ValueError):
            bridge.check_unblock("help-one-1")
        with self.assertRaises(ValueError):
            bridge.request_help(task_id="one", invocation=1, reason="test")
