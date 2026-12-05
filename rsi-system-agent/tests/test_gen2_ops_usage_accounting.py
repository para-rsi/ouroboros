import json
from pathlib import Path
import tempfile
import unittest

from integrations.gen2_ops.usage_accounting import UsageSource, reconcile_cost, scan_workspace, write_backfill


def write_jsonl(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def usage_row(inp, out, cache=0):
    return {"input_tokens": inp, "output_tokens": out, "cached_input_tokens": cache}


def token_event(total, last):
    return {"type": "event_msg", "payload": {"type": "token_count",
            "info": {"total_token_usage": total, "last_token_usage": last}}}


class AccountingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.codex = UsageSource("director", self.root / "director", "codex", ledger_owners=("director-1",))
        self.pi = UsageSource("pi", self.root / "pi", "pi")
        self.u = UsageSource("u-tree", self.root / "u", "codex", phase="post_round_u")
        self.cost = {"schema_version": 1, "model_requests": 2, "input_tokens": 35, "output_tokens": 7,
                     "cost_usd": None, "requests": [
                         {"owner": "director-1", "protocol": "codex_subscription", "usage": usage_row(25, 5, 5)},
                         {"owner": "some-task", "protocol": "responses", "usage": usage_row(10, 2)},
                     ]}

    def codex_rollout(self, source, *events, directory="sessions"):
        file = source.workspace / f".agent-home/{directory}/2026/12/05/rollout-fixture.jsonl"
        write_jsonl(file, {"type": "session_meta", "payload": {"id": "session-fixture"}}, *events)
        return file

    def pi_transcript(self, directory="pi-sessions"):
        file = self.pi.workspace / f".agent-home/{directory}/ws/pi.jsonl"
        write_jsonl(
            file,
            {"type": "session", "id": "pi-session"},
            {"type": "message", "id": "assistant-1", "timestamp": "2026-12-05T08:00:00.000Z",
             "message": {"role": "assistant", "usage": {
                 "input": 20, "output": 5, "cacheRead": 10, "cacheWrite": 3, "reasoning": 2,
                 "cost": {"total": 0.025, "totalFromProvider": True},
             }}},
            {"type": "message", "message": {"role": "user", "usage": {"input": 500, "output": 500}}},
        )

    def test_codex_cumulative_records_and_archive_duplicates_count_once(self):
        events = (
            token_event(usage_row(25, 5, 5), usage_row(25, 5, 5)),
            {"type": "token_usage_record", "payload": {"thread_token_usage": usage_row(100, 20, 50)}},
            token_event(usage_row(100, 20, 50), usage_row(75, 15, 45)),
        )
        self.codex_rollout(self.codex, *events)
        self.codex_rollout(self.codex, *events[:1], directory="archived_sessions")
        report = scan_workspace(self.codex)
        self.assertEqual((report["files"], report["sessions"], report["model_calls"]), (2, 1, 2))
        self.assertEqual((report["input_tokens"], report["output_tokens"], report["cached_input_tokens"]),
                         (100, 20, 50))

    def test_codex_last_usage_fallback_and_compaction_reset(self):
        self.codex_rollout(self.u, token_event(None, usage_row(4, 5)), token_event(None, usage_row(7, 5)))
        self.assertEqual(scan_workspace(self.u)["input_tokens"], 11)
        self.codex_rollout(self.u, token_event(usage_row(100, 20), None), token_event(usage_row(0, 0), None),
                           token_event(usage_row(10, 2), None))
        self.assertEqual(scan_workspace(self.u)["input_tokens"], 110)

    def test_pi_cache_counts_are_inclusive_and_cost_keeps_provenance(self):
        self.pi_transcript()
        self.pi_transcript("pi-sessions/archive")
        report = scan_workspace(self.pi)
        self.assertEqual((report["files"], report["sessions"], report["model_calls"]), (2, 1, 1))
        self.assertEqual((report["input_tokens"], report["output_tokens"]), (33, 5))
        self.assertEqual(report["reasoning_output_tokens"], 2)
        self.assertEqual(report["provider_reported_cost_usd"], 0.025)
        self.assertIsNone(report["estimated_cost_usd"])

    def test_backfill_combines_partial_legacy_codex_pi_and_post_round_u(self):
        self.codex_rollout(self.codex, token_event(usage_row(100, 20), None))
        self.pi_transcript()
        self.codex_rollout(self.u, token_event(usage_row(15, 2), None))
        sources = [self.codex, self.pi, self.u]
        result = reconcile_cost(self.cost, sources)
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (158, 29))
        self.assertEqual(result["requests"], self.cost["requests"])
        self.assertEqual(result["model_requests"], 2)
        self.assertEqual(result["isolated_usage"]["observed_by_phase"]["post_round_u"]["input_tokens"], 15)
        self.assertEqual(reconcile_cost(result, sources), result)

    def test_gateway_and_fully_covered_native_usage_do_not_double_count(self):
        self.codex_rollout(self.codex, token_event(usage_row(25, 5), None))
        self.pi_transcript()
        gateway = UsageSource("pi", self.pi.workspace, "pi", gateway_metered=True, ledger_owners=("some-task",))
        result = reconcile_cost(self.cost, [self.codex, gateway])
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual([x["reconciliation"] for x in result["isolated_usage"]["sources"]],
                         ["already_recorded", "covered_by_gateway"])

    def test_incomplete_log_is_reported_without_backfill(self):
        path = self.codex_rollout(self.codex, token_event(usage_row(100, 20), None))
        with path.open("a", encoding="utf-8") as stream:
            stream.write('{"incomplete":')
        result = reconcile_cost(self.cost, [self.codex, self.u])
        self.assertEqual(result["input_tokens"], 35)
        self.assertEqual([row["reconciliation"] for row in result["isolated_usage"]["sources"]],
                         ["incomplete_transcript", "no_usage_observed"])

    def test_existing_coverage_must_be_comparable_and_unique(self):
        self.codex_rollout(self.codex, token_event(usage_row(100, 20), None))
        gateway_owner = UsageSource("director", self.codex.workspace, "codex", ledger_owners=("some-task",))
        result = reconcile_cost(self.cost, [gateway_owner])
        self.assertEqual(result["isolated_usage"]["sources"][0]["reconciliation"], "ledger_coverage_unresolved")
        with self.assertRaises(ValueError):
            reconcile_cost(self.cost, [self.codex, self.codex])

    def test_backfill_output_keeps_source_bytes_unchanged(self):
        source = self.root / "run" / "COST.json"
        source.parent.mkdir()
        source.write_text(json.dumps(self.cost))
        target = self.root / "report" / "COST.json"
        original = source.read_bytes()
        self.pi_transcript()
        result = write_backfill(source, target, [self.pi])
        self.assertEqual(json.loads(target.read_bytes()), result)
        self.assertEqual(source.read_bytes(), original)
        with self.assertRaises(ValueError):
            write_backfill(source, source, [self.pi])
