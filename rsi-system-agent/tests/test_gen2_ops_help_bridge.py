from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from integrations.gen2_ops.help_bridge import HelpBridge, _protocol, redact_text, validate_redaction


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
        for run, task in ((new, "new-task"), (old / "run", "old-task")):
            bridge = HelpBridge(run)
            request = bridge.request_help(task_id=task, invocation=1, reason="missing input")
            self.assertTrue(request["created"])
        checked = self.run_cli("--json", new, old)
        self.assertEqual(checked.returncode, 0)
        view = json.loads(checked.stdout)
        self.assertEqual({row["task_id"] for row in view["open_requests"]}, {"new-task", "old-task"})
        self.assertTrue((new / "control" / "HELP_REQUESTS.jsonl").is_file())
        self.assertTrue((old / "run" / "control" / "HELP_REQUESTS.jsonl").is_file())

    def test_nested_legacy_ledger_is_never_used_by_a_bound_run(self):
        legacy = HelpBridge(self.root / "run")
        request = legacy.request_help(task_id="same", invocation=1, reason="missing input")
        rid = request["request_id"]
        self.assertEqual(self.run_cli("--resolve", self.root / "run", "--id", rid).returncode, 0)
        legacy_path = self.root / "run" / "control" / "HELP_REQUESTS.jsonl"
        original = legacy_path.read_bytes()

        bridge = HelpBridge(self.root)
        self.assertEqual(bridge.check_unblock(rid)["status"], "missing")
        current = bridge.request_help(task_id="same", invocation=1, reason="missing input")
        self.assertEqual(current["request_id"], rid)
        self.assertTrue(current["created"])
        self.assertFalse(bridge.check_unblock(rid)["can_resume"])
        self.assertEqual(legacy_path.read_bytes(), original)

    def test_control_ledger_and_lock_symlinks_cannot_cross_run_boundaries(self):
        other = HelpBridge(self.root / "other")
        rid = other.request_help(task_id="same", invocation=1, reason="missing input")["request_id"]
        self.assertEqual(self.run_cli("--resolve", other.run_root, "--id", rid).returncode, 0)
        external = other.run_root / "control"
        original = {p.name: p.read_bytes() for p in external.iterdir()}
        for name in ("control", "HELP_REQUESTS.jsonl", "HELP_REQUESTS.lock"):
            with self.subTest(name=name):
                bridge = HelpBridge(self.root / name / "bound")
                control = bridge.run_root / "control"
                if name == "control":
                    control.parent.mkdir(parents=True)
                    control.symlink_to(external, target_is_directory=True)
                else:
                    control.mkdir(parents=True)
                    (control / name).symlink_to(external / name)
                with self.assertRaises(ValueError):
                    bridge.check_unblock(rid)
                with self.assertRaises(ValueError):
                    bridge.request_help(task_id="same", invocation=1, reason="missing input")
                self.assertEqual({p.name: p.read_bytes() for p in external.iterdir()}, original)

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

    def test_legacy_kaggle_json_key_is_redacted_at_write_and_operator_hint_read(self):
        bridge = HelpBridge(self.root)
        secret = "masked-demo-legacy-value"
        fragment = json.dumps({"username": "fixture-account", "key": secret})
        rid = bridge.request_help(
            task_id="config", invocation=1, reason="x" * 349 + "\n" + fragment,
            unblock_steps=fragment, evidence_refs=[fragment],
        )["request_id"]
        ledger = self.root / "control" / "HELP_REQUESTS.jsonl"
        stored = ledger.read_text()
        self.assertNotIn(secret, stored)
        self.assertNotIn(secret[:8], stored)
        self.assertEqual(json.loads(stored)["evidence_refs"],
                         ['{"username": "fixture-account", "key": "[REDACTED]"}'])
        redacted = redact_text(fragment)
        self.assertEqual(redacted, redact_text(redacted))

        # The operator may also edit the append-only ledger by hand.
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"request_id": rid, "status": "resolved", "resume_hint": fragment}) + "\n")
        result = bridge.check_unblock(rid)
        self.assertTrue(result["can_resume"])
        self.assertNotIn(secret, result["resume_hint"])
        self.assertIn("[REDACTED]", result["resume_hint"])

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

    def test_new_blockers_require_fresh_approvals_and_only_the_current_id_can_resume(self):
        bridge = HelpBridge(self.root)
        kwargs = {"task_id": "same", "invocation": 1}
        ordinary = bridge.request_help(**kwargs, reason="missing input")["request_id"]
        self.assertEqual(self.run_cli("--resolve", self.root, "--id", ordinary).returncode, 0)
        self.assertTrue(bridge.check_unblock(ordinary)["can_resume"])

        first = bridge.request_help(**kwargs, reason="network whitelist for mirror A")["request_id"]
        self.assertNotEqual(first, ordinary)
        self.assertFalse(bridge.check_unblock(ordinary)["can_resume"])
        self.assertFalse(bridge.check_unblock(first)["can_resume"])
        approved = self.run_cli("--resolve", self.root, "--id", first, "--boss-approved",
                                "--resume-hint", "approval for mirror A")
        self.assertEqual(approved.returncode, 0, approved.stderr)
        self.assertTrue(bridge.check_unblock(first)["can_resume"])

        second = bridge.request_help(**kwargs, reason="primary account")["request_id"]
        self.assertNotEqual(second, first)
        self.assertFalse(bridge.check_unblock(first)["can_resume"])
        self.assertIsNone(bridge.check_unblock(first)["resume_hint"])
        self.assertFalse(bridge.check_unblock(second)["can_resume"])
        for wrong in (ordinary, first, kwargs["task_id"]):
            self.assertEqual(self.run_cli("--resolve", self.root, "--id", wrong, "--boss-approved").returncode, 2)
        self.assertEqual(self.run_cli("--resolve", self.root, "--id", second).returncode, 2)
        self.assertEqual(self.run_cli("--resolve", self.root, "--id", second, "--boss-approved").returncode, 0)
        self.assertTrue(bridge.check_unblock(second)["can_resume"])
        self.assertFalse(bridge.check_unblock(first)["can_resume"])

    def test_active_help_follows_task_across_invocations(self):
        bridge = HelpBridge(self.root)
        blocked = bridge.request_help(task_id='current', invocation=1, reason='missing inputs')
        bridge.request_help(task_id='other', invocation=2, reason='unrelated')
        state = bridge.current_unblock(task_id='current', invocation=4)
        self.assertEqual(state['request_id'], blocked['request_id'])
        self.assertFalse(state['can_resume'])
        ledger = bridge.run_root / 'control/HELP_REQUESTS.jsonl'
        _protocol().resolve_help_request(ledger, blocked['request_id'], resume_hint='prepared fixture')
        state = bridge.current_unblock(task_id='current', invocation=7)
        self.assertTrue(state['can_resume'])
        self.assertEqual(state['resume_hint'], 'prepared fixture')
        bridge.mark_resumed(blocked['request_id'])
        self.assertIsNone(bridge.current_unblock(task_id='current'))

    def test_concurrent_duplicate_uses_full_untruncated_blocker_and_shared_lock(self):
        reason = "network whitelist " + "x" * 500 + "A"
        kwargs = {"task_id": "same", "invocation": 2, "reason": reason}

        def open_request(_):
            return HelpBridge(self.root).request_help(**kwargs)

        with ThreadPoolExecutor(max_workers=6) as workers:
            requests = list(workers.map(open_request, range(6)))
        self.assertEqual(sum(request["created"] for request in requests), 1)
        self.assertEqual(len({request["request_id"] for request in requests}), 1)
        changed = HelpBridge(self.root).request_help(**(kwargs | {"reason": reason[:-1] + "B"}))
        self.assertTrue(changed["created"])
        self.assertNotEqual(changed["request_id"], requests[0]["request_id"])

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
